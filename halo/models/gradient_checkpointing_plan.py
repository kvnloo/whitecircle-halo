"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
# Single-GPU runtime relaxation budget: additive fragmentation cap preserving >= 5.5 GiB (and >= 6%) free headroom.
DYNAMIC_SINGLE_GPU_BUDGET_FRACTION = 0.93
DYNAMIC_SINGLE_GPU_MIN_FREE_BYTES = 6 * 2**30
_DYNAMIC_ADDITIVE_BUDGET_FRACTION = 0.94
_DYNAMIC_ADDITIVE_MIN_FREE_BYTES = int(5.5 * 2**30)
# Compute-per-byte priority weight for O(S^2) full-attention layers in hybrid sliding+full models.
_FULL_ATTN_RECOMPUTE_WEIGHT = 2.5
_LAYER_TYPE_ATTRS = ("layer_type", "attention_type", "block_type")
# Closed-loop Step-3 calibration clamps and conservative safety buffer above empirical activation scale.
_STEP3_SCALE_MIN = 0.55
_STEP3_SCALE_MAX = 1.0
_STEP3_SCALE_BUFFER = 0.05
# Conservative per-call saved-activation delta when disabling MoE expert_replay (~232 MiB/call at N=16384).
_REPLAY_OFF_BYTES_PER_TOKEN_CALL = int(14.5 * 1024)
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set), ``per_layer_recompute_bytes`` is the summed recompute delta per physical layer across all loop passes (empty
    when not recorded), and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL
    buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    per_layer_recompute_bytes: tuple[int, ...] = ()
    per_call_recompute_bytes: tuple[tuple[int, ...], ...] = ()
    coat_bf16_saved_bytes: int = 0
    coat_fp32_saved_bytes: int = 0


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)
    layer_passes: tuple[int, ...] = ()


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak_for_mask(
    step: StepMemory,
    checkpointed: Sequence[bool],
    passes_per_layer: Sequence[int] | None = None,
) -> int:
    """Predict peak allocated bytes for an arbitrary per-layer checkpointing mask.

    When ``step.per_layer_recompute_bytes`` was measured per physical layer (summed over all loop passes), each
    uncheckpointed layer contributes its exact measured net activation delta; otherwise each uncheckpointed call
    contributes ``layer_recompute_bytes - layer_input_bytes``, weighted by ``passes_per_layer``.
    """
    num_layers = len(checkpointed)
    passes = passes_per_layer if passes_per_layer is not None and len(passes_per_layer) == num_layers else (1,) * num_layers
    if len(step.per_layer_recompute_bytes) == num_layers:
        extra = sum(
            max(layer_bytes - step.layer_input_bytes * passes[i], 0)
            for i, (is_ckpt, layer_bytes) in enumerate(zip(checkpointed, step.per_layer_recompute_bytes, strict=True))
            if not is_ckpt
        )
    else:
        uncheckpointed_calls = sum(p for is_ckpt, p in zip(checkpointed, passes, strict=True) if not is_ckpt)
        extra = uncheckpointed_calls * (step.layer_recompute_bytes - step.layer_input_bytes)
    any_ckpt = any(checkpointed)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (0 if any_ckpt else step.layer_recompute_bytes)
    return max(head_phase, backward, step.peak)


def predict_peak(
    step: StepMemory,
    num_layers: int,
    every_n_layers: int,
    passes_per_layer: Sequence[int] | None = None,
) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward (multiplied by its loop passes when looped), and with no layer checkpointed the backward
    loses its recompute; the optimizer phase, after the activations are freed, is the same under every policy."""
    mask = tuple(every_n_layers != CHECKPOINTING_OFF and i % every_n_layers == 0 for i in range(num_layers))
    return predict_peak_for_mask(step, mask, passes_per_layer=passes_per_layer)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def dynamic_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """VRAM budget for runtime dynamic checkpointing relaxation on a single GPU.

    Uses an additive allocator fragmentation gap ``max(reserved_peak - peak, 0)`` (accurate under
    ``expandable_segments:True`` where reserved overhead is a bounded slab rather than proportional to total GPU
    capacity) while preserving at least ``5.5 GiB`` and ``6%`` of total device VRAM free.
    """
    if ep_group_size > 1:
        return plan_budget_bytes(step, total_device_bytes, ep_group_size)
    device_cap = min(
        int(total_device_bytes * _DYNAMIC_ADDITIVE_BUDGET_FRACTION),
        total_device_bytes - _DYNAMIC_ADDITIVE_MIN_FREE_BYTES,
    )
    reserve_gap = max(step.reserved_peak - step.peak, 0)
    return max(device_cap - step.non_torch_bytes - reserve_gap, 0)


def full_attention_layer_indices(model: torch.nn.Module) -> frozenset[int]:
    """Return physical layer indices using global ``full_attention`` on hybrid sliding+full models.

    Returns an empty set for uniform models (all-full or all-sliding) so non-hybrid architectures stay neutral.
    """
    layers = plan_layers(model)
    if len(layers) < 2:
        return frozenset()

    full_indices: list[int] = []
    non_full_seen = False
    for idx, layer in enumerate(layers):
        ltype = None
        for attr in _LAYER_TYPE_ATTRS:
            val = getattr(layer, attr, None)
            if isinstance(val, str):
                ltype = val
                break
        if ltype is not None:
            if ltype == "full_attention":
                full_indices.append(idx)
            else:
                non_full_seen = True
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "sliding_window"):
            if getattr(attn, "sliding_window", None) is None:
                full_indices.append(idx)
            else:
                non_full_seen = True

    if full_indices and non_full_seen:
        return frozenset(full_indices)

    base = base_transformers_model(model)
    cfg = getattr(base, "config", None)
    text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    layer_types = getattr(text_cfg, "layer_types", None)
    if isinstance(layer_types, Sequence) and not isinstance(layer_types, str) and len(layer_types) == len(layers):
        full_cfg = frozenset(i for i, t in enumerate(layer_types) if t == "full_attention")
        if 0 < len(full_cfg) < len(layers):
            return full_cfg
    return frozenset()


def resolve_policy(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    floor_index: int = 0,
    passes_per_layer: Sequence[int] | None = None,
) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k, passes_per_layer=passes_per_layer)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def resolve_layer_mask(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    passes_per_layer: Sequence[int] | None = None,
) -> tuple[tuple[bool, ...], int]:
    """Greedy per-layer checkpointing mask maximizing recompute calls eliminated within ``budget_bytes``.

    Tries disabling checkpointing on all layers first (gaining the zero-recompute backward peak reduction); otherwise
    greedily uncheckpoints layers prioritized by highest loop pass count (3x recompute saved per looped layer) and
    lowest activation cost.
    """
    if num_layers <= 0:
        return (), step.peak
    all_off = (False,) * num_layers
    pred_off = predict_peak_for_mask(step, all_off, passes_per_layer=passes_per_layer)
    if pred_off <= budget_bytes:
        return all_off, pred_off

    passes = passes_per_layer if passes_per_layer is not None and len(passes_per_layer) == num_layers else (1,) * num_layers
    costs = (
        step.per_layer_recompute_bytes
        if len(step.per_layer_recompute_bytes) == num_layers
        else tuple(step.layer_recompute_bytes * passes[i] for i in range(num_layers))
    )
    # Prioritize layers with the lowest activation bytes per effective recompute call eliminated (breaking ties by
    # higher loop pass count), maximizing total recompute calls eliminated within budget.
    order = sorted(range(num_layers), key=lambda i: (costs[i] / max(passes[i], 1), -passes[i], i))
    mask = [True] * num_layers
    current_pred = predict_peak_for_mask(step, mask, passes_per_layer=passes_per_layer)
    for idx in order:
        mask[idx] = False
        pred = predict_peak_for_mask(step, mask, passes_per_layer=passes_per_layer)
        if pred <= budget_bytes:
            current_pred = pred
        else:
            mask[idx] = True
    return tuple(mask), current_pred


# Pass-aware checkpointing constants: on looped models where Pass 1+ carry MessageGate activations (~1.7x Pass 0),
# fallback relative weight used only when per-call StepMemoryProbe readings were not collected.
_LATE_PASS_FALLBACK_WEIGHT = 1.7
# Headroom cushions for relaxing COAT at 0/N ckpt:
# - full COAT -> "off" keeps >= 2 GiB below budget_bytes when device size is unknown; when single-GPU
#   total_device_bytes is known, allows up to 93% of usable device VRAM minus Step-2 allocator reserve
#   overhead (and at least 2 GiB below usable VRAM), matching DYNAMIC_SINGLE_GPU_BUDGET_FRACTION while
#   Step 3+ runtime tightening (95.5% reserved ceiling) provides a 2-stage safety net.
# - full COAT -> "fp32_only" allows up to 97% of (total_device_bytes - non_torch_bytes) because Step-2
#   predicted_peak already over-predicts steady-state 0/N allocated peak by ~3-6 GiB and Step 3+ runtime
#   tightening guards reserved memory at 95.5% of total_device_bytes.
_COAT_RELAX_OFF_MARGIN_BYTES = 2 * 2**30
_COAT_RELAX_FP32_ONLY_MARGIN_BYTES = 2 * 2**30
_COAT_OFF_DEVICE_FRACTION = DYNAMIC_SINGLE_GPU_BUDGET_FRACTION
_COAT_FP32_ONLY_DEVICE_FRACTION = 0.97
# Budget-capped partial BF16 COAT skipping ("bf16_skip:<bytes>"): skips FP8 packing of BF16 activations up to
# available headroom when full "fp32_only" does not fit, leaving headroom below the ceiling for allocator overhead.
_COAT_BF16_SKIP_HEADROOM_BYTES = 2 * 2**30
_COAT_BF16_SKIP_MIN_BYTES = int(1.5 * 2**30)
# Step-2 full-ckpt COAT probe sums every packed tensor across forward boundaries + 48 layer recomputes (~18% are
# boundary or non-coincident tensors not simultaneously live at steady-state 0/N peak: measured 15.55/18.96 = 0.82).
_COAT_MEASURED_PEAK_COINCIDENCE = 0.85


def _resolved_per_call_costs(
    step: StepMemory,
    passes: Sequence[int],
) -> tuple[tuple[int, ...], ...]:
    """Return measured (or weighted-fallback) recompute bytes per ``(phys_layer, pass_idx)`` invocation."""
    num_layers = len(passes)
    if (
        len(step.per_call_recompute_bytes) == num_layers
        and all(len(c) == passes[i] for i, c in enumerate(step.per_call_recompute_bytes))
    ):
        return step.per_call_recompute_bytes
    has_per_layer = len(step.per_layer_recompute_bytes) == num_layers
    out: list[tuple[int, ...]] = []
    for i, p_count in enumerate(passes):
        layer_total = step.per_layer_recompute_bytes[i] if has_per_layer else step.layer_recompute_bytes * p_count
        if p_count <= 1:
            out.append((layer_total,))
        else:
            # Weight Pass 0 at 1.0 and Pass 1..P-1 at 1.7 while preserving the exact per-layer sum.
            denom = 1.0 + _LATE_PASS_FALLBACK_WEIGHT * (p_count - 1)
            p0 = int(round(layer_total / denom))
            p_late = max((layer_total - p0) // (p_count - 1), 0)
            rem = max(layer_total - p0 - p_late * (p_count - 1), 0)
            out.append((p0, *(p_late + (1 if k < rem else 0) for k in range(p_count - 1))))
    return tuple(out)


def predict_peak_for_pass_mask(
    step: StepMemory,
    pass_mask: Sequence[Sequence[bool]],
    *,
    scale: float = 1.0,
) -> int:
    """Predict peak allocated bytes for a pass-aware ``(phys_layer, pass_idx)`` checkpointing mask."""
    passes = tuple(len(layer_flags) for layer_flags in pass_mask)
    call_costs = _resolved_per_call_costs(step, passes)
    extra = 0
    any_ckpt = False
    for layer_flags, layer_costs in zip(pass_mask, call_costs, strict=True):
        for is_ckpt, call_bytes in zip(layer_flags, layer_costs, strict=True):
            if is_ckpt:
                any_ckpt = True
            else:
                net = max(call_bytes - step.layer_input_bytes, 0)
                extra += net if scale == 1.0 else int(net * scale)
    head_phase = step.head_phase_peak + extra
    recompute_drop = step.layer_recompute_bytes if scale == 1.0 else int(step.layer_recompute_bytes * scale)
    backward = step.backward_peak + extra - (0 if any_ckpt else recompute_drop)
    return max(head_phase, backward, step.peak)


def resolve_pass_mask(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    passes_per_layer: Sequence[int] | None = None,
    *,
    full_attn_layers: frozenset[int] = frozenset(),
    scale: float = 1.0,
) -> tuple[tuple[tuple[bool, ...], ...], int]:
    """Greedy pass-aware ``(phys_layer, pass_idx)`` checkpointing schedule maximizing recompute saved per byte.

    On hybrid sliding+full models, ``full_attn_layers`` receive higher recompute compute weight so ``O(S^2)`` full
    attention invocations are uncheckpointed first; among equal-weight calls, Pass 0 (lighter) precedes Pass 1/2.
    """
    if num_layers <= 0:
        return (), step.peak
    passes = (
        tuple(passes_per_layer)
        if passes_per_layer is not None and len(passes_per_layer) == num_layers
        else (1,) * num_layers
    )
    all_off = tuple((False,) * p for p in passes)
    pred_off = predict_peak_for_pass_mask(step, all_off, scale=scale)
    if pred_off <= budget_bytes:
        return all_off, pred_off

    call_costs = _resolved_per_call_costs(step, passes)
    calls: list[tuple[float, int, int]] = []
    for i in range(num_layers):
        weight = _FULL_ATTN_RECOMPUTE_WEIGHT if i in full_attn_layers else 1.0
        for p in range(passes[i]):
            net = max(call_costs[i][p] - step.layer_input_bytes, 0) if full_attn_layers else call_costs[i][p]
            calls.append((net / weight, p, i))
    calls.sort()

    mask = [[True] * p for p in passes]
    current_pred = predict_peak_for_pass_mask(step, mask, scale=scale)
    for _, pass_idx, layer_idx in calls:
        mask[layer_idx][pass_idx] = False
        pred = predict_peak_for_pass_mask(step, mask, scale=scale)
        if pred <= budget_bytes:
            current_pred = pred
        else:
            mask[layer_idx][pass_idx] = True
    return tuple(tuple(row) for row in mask), current_pred


def calibrate_step3_activation_scale(
    *,
    full_ckpt_peak: int,
    step2_predicted_peak: int,
    step3_actual_alloc_peak: int,
) -> float:
    """Estimate empirical Step-3 / Step-2 activation scale (clamped with a conservative buffer)."""
    pred_delta = step2_predicted_peak - full_ckpt_peak
    if pred_delta <= 0:
        return 1.0
    actual_delta = max(step3_actual_alloc_peak - full_ckpt_peak, 0)
    raw = actual_delta / pred_delta
    if raw >= 0.92:
        return 1.0
    return max(_STEP3_SCALE_MIN, min(_STEP3_SCALE_MAX, raw + _STEP3_SCALE_BUFFER))


def resolve_step3_zero_ckpt_pareto(
    step: StepMemory,
    *,
    step3_reserved_peak: int,
    total_device_bytes: int,
    current_comp_override: str | None,
    compress_mode: str | None,
    num_tokens: int,
    total_calls: int,
    replay_active: bool,
    replay_auto: bool,
) -> tuple[bool | None, str | None]:
    """Closed-loop Step-3 Pareto refinement for ``0/N`` ckpt using measured Step-3 reserved VRAM.

    Returns ``(new_replay_override, new_comp_override)`` where ``new_replay_override=False`` disables MoE
    expert-only replay (~6–15 ms/GiB, strictly ahead of BF16 COAT skip ~4.3 ms/GiB) and ``new_comp_override``
    relaxes COAT (e.g. ``fp32_only -> "off"`` once true Step-3 headroom confirms safety).
    """
    usable_dev = max(total_device_bytes - step.non_torch_bytes, 0)
    safe_reserved = min(
        int(usable_dev * _DYNAMIC_ADDITIVE_BUDGET_FRACTION),
        usable_dev - _DYNAMIC_ADDITIVE_MIN_FREE_BYTES,
    )
    if step3_reserved_peak >= safe_reserved:
        return (None, current_comp_override)

    # 1. If Step 3 ran with expert_replay=True under auto mode, check if disabling replay beats current bf16_skip.
    if replay_active and replay_auto and num_tokens >= 16384 and total_calls > 0:
        cur_skip_bytes = 0
        if (
            isinstance(current_comp_override, str)
            and current_comp_override.startswith("bf16_skip:")
            and current_comp_override[10:].isdigit()
        ):
            cur_skip_bytes = int(int(current_comp_override[10:]) * _COAT_MEASURED_PEAK_COINCIDENCE)
        elif current_comp_override == "fp32_only":
            cur_skip_bytes = int(step.coat_bf16_saved_bytes * _COAT_MEASURED_PEAK_COINCIDENCE)

        base_reserved = max(step3_reserved_peak - cur_skip_bytes, step.reserved_peak)
        replay_off_cost = total_calls * num_tokens * _REPLAY_OFF_BYTES_PER_TOKEN_CALL
        if base_reserved + replay_off_cost <= safe_reserved:
            rem = safe_reserved - (base_reserved + replay_off_cost)
            new_comp: str | None = None
            extra_bf16 = int(step.coat_bf16_saved_bytes * _COAT_MEASURED_PEAK_COINCIDENCE)
            extra_fp32 = int(step.coat_fp32_saved_bytes * _COAT_MEASURED_PEAK_COINCIDENCE)
            if compress_mode is None:
                new_comp = current_comp_override
            elif rem >= extra_bf16 + extra_fp32:
                new_comp = "off"
            elif extra_bf16 > 0 and rem >= extra_bf16:
                new_comp = "fp32_only"
            elif rem >= _COAT_BF16_SKIP_MIN_BYTES:
                skip_b = int(rem / _COAT_MEASURED_PEAK_COINCIDENCE)
                if step.coat_bf16_saved_bytes > 0:
                    skip_b = min(skip_b, step.coat_bf16_saved_bytes - 1)
                if skip_b >= _COAT_BF16_SKIP_MIN_BYTES:
                    new_comp = f"bf16_skip:{skip_b}"
            return (False, new_comp)

    # 2. Otherwise (e.g. 2048x5 on fp32_only), check if true Step-3 reserved peak comfortably fits COAT "off".
    if compress_mode is not None and current_comp_override == "fp32_only":
        extra_fp32 = int(step.coat_fp32_saved_bytes * _COAT_MEASURED_PEAK_COINCIDENCE)
        if extra_fp32 > 0 and step3_reserved_peak + extra_fp32 <= safe_reserved:
            return (None, "off")

    return (None, current_comp_override)


def resolve_runtime_compression_override(
    step: StepMemory,
    budget_bytes: int,
    predicted_peak: int,
    *,
    any_ckpt: bool,
    compress_mode: str | None,
    passes_per_layer: Sequence[int] | None = None,
    total_device_bytes: int | None = None,
) -> str | None:
    """Decide whether to relax COAT (``'off'``, ``'fp32_only'``, or ``'bf16_skip:<bytes>'``) when ``0/N`` ckpt fits.

    Uses exact Step-2 measured ``(coat_bf16_saved_bytes, coat_fp32_saved_bytes)`` when available (falling back
    to conservative activation-ratio estimates otherwise). All three relaxation tiers scale cleanly with
    ``total_device_bytes - step.non_torch_bytes`` and Step-2 allocator reserve overhead (falling back to
    ``budget_bytes`` when device size is omitted or on multi-GPU EP), with Step 3+ runtime tightening at
    95.5% reserved VRAM as the 2-stage safety net.
    """
    if any_ckpt or compress_mode is None:
        return None
    has_measured = step.coat_bf16_saved_bytes > 0 or step.coat_fp32_saved_bytes > 0
    if has_measured:
        extra_bf16 = int(step.coat_bf16_saved_bytes * _COAT_MEASURED_PEAK_COINCIDENCE)
        extra_fp32 = int(step.coat_fp32_saved_bytes * _COAT_MEASURED_PEAK_COINCIDENCE)
    else:
        total_passes = sum(passes_per_layer) if passes_per_layer else max(len(step.per_layer_recompute_bytes), 1)
        total_act = sum(step.per_layer_recompute_bytes) or (step.layer_recompute_bytes * total_passes)
        extra_bf16 = int(0.6 * total_act)
        extra_fp32 = int(0.6 * total_act)

    reserve_overhead = max(step.reserved_peak - step.peak, 0)
    estimated_raw_peak = predicted_peak + extra_bf16 + extra_fp32
    if total_device_bytes is not None and total_device_bytes > step.non_torch_bytes:
        usable_device_bytes = total_device_bytes - step.non_torch_bytes
        off_ceiling = min(
            int(usable_device_bytes * _COAT_OFF_DEVICE_FRACTION) - reserve_overhead,
            usable_device_bytes - max(_COAT_RELAX_OFF_MARGIN_BYTES, reserve_overhead),
        )
        if estimated_raw_peak <= off_ceiling:
            return "off"
    elif estimated_raw_peak + _COAT_RELAX_OFF_MARGIN_BYTES <= budget_bytes:
        return "off"
    estimated_fp32_only_peak = predicted_peak + extra_bf16
    if extra_bf16 > 0:
        if total_device_bytes is not None and total_device_bytes > step.non_torch_bytes:
            fp32_only_ceiling = max(
                budget_bytes,
                int((total_device_bytes - step.non_torch_bytes) * _COAT_FP32_ONLY_DEVICE_FRACTION),
            )
            if estimated_fp32_only_peak <= fp32_only_ceiling:
                return "fp32_only"
            skip_ceiling = fp32_only_ceiling
        else:
            if estimated_fp32_only_peak + _COAT_RELAX_FP32_ONLY_MARGIN_BYTES <= budget_bytes:
                return "fp32_only"
            skip_ceiling = budget_bytes
        # Budget-capped partial BF16 COAT skip: reclaim spare VRAM headroom when full "fp32_only" does not fit.
        headroom = max(_COAT_BF16_SKIP_HEADROOM_BYTES, reserve_overhead)
        available = skip_ceiling - predicted_peak - headroom
        if available >= _COAT_BF16_SKIP_MIN_BYTES:
            skip_budget = int(available / _COAT_MEASURED_PEAK_COINCIDENCE)
            if step.coat_bf16_saved_bytes > 0:
                skip_budget = min(skip_budget, step.coat_bf16_saved_bytes - 1)
            if skip_budget >= _COAT_BF16_SKIP_MIN_BYTES:
                return f"bf16_skip:{skip_budget}"
    return None


def make_pass_selective_checkpoint(
    base_checkpoint: Callable,
    pass_mask: tuple[bool, ...],
) -> Callable:
    """Wrap a layer's ``_gradient_checkpointing_func`` to checkpoint only passes where ``pass_mask[p]`` is True.

    Safe across CUDA Graph capture (no D2H syncs; counter advances strictly once per forward pass) and
    ``use_reentrant=True/False``. Attach ``_halo_reset_pass_counter`` for deterministic step-start reset.
    """
    n_passes = len(pass_mask)
    pass_counter = [0]

    @functools.wraps(base_checkpoint)
    def pass_selective(function: Callable, *args, **kwargs):
        p = pass_counter[0]
        pass_counter[0] = (p + 1) % n_passes
        if pass_mask[p]:
            return base_checkpoint(function, *args, **kwargs)
        return function(*args, **kwargs)

    def _reset() -> None:
        pass_counter[0] = 0

    pass_selective._halo_reset_pass_counter = _reset  # type: ignore[attr-defined]
    pass_selective._halo_pass_mask = pass_mask  # type: ignore[attr-defined]
    return pass_selective


def reset_pass_checkpoint_counters(model: torch.nn.Module | None) -> None:
    """Reset per-layer pass-selective checkpoint counters to pass 0 before a fresh forward pass or graph capture."""
    if model is None:
        return
    for layer in plan_layers(model):
        fn = getattr(layer, "_gradient_checkpointing_func", None)
        reset_fn = getattr(fn, "_halo_reset_pass_counter", None)
        if reset_fn is not None:
            reset_fn()


def apply_pass_checkpointing_mask(
    model: torch.nn.Module,
    pass_mask: Sequence[Sequence[bool]],
) -> int:
    """Apply a pass-aware ``(phys_layer, pass_idx)`` checkpointing mask without modifying model forward code.

    Layers with uniform flags (all True / all False) run with zero wrapper overhead; looped layers with mixed
    pass masks (e.g. Pass 0 off, Pass 1 & 2 on) wrap ``_gradient_checkpointing_func`` cleanly without double-wrapping.
    Returns the total number of checkpointed effective layer invocations.
    """
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    if len(layers) != len(pass_mask):
        raise ValueError(f"Expected pass_mask of length {len(layers)}, got {len(pass_mask)}")
    ckpt_calls = 0
    for layer, flags in zip(layers, pass_mask, strict=True):
        flags_t = tuple(bool(f) for f in flags)
        # Preserve the original base checkpoint function once so repeated tighten/relax never double-wraps.
        if not hasattr(layer, "_halo_base_ckpt_func"):
            layer._halo_base_ckpt_func = getattr(layer, "_gradient_checkpointing_func", None)
        base_fn = layer._halo_base_ckpt_func

        if not any(flags_t):
            layer.gradient_checkpointing = False
            if base_fn is not None:
                layer._gradient_checkpointing_func = base_fn
            layer._halo_ckpt_pass_mask = None
        elif all(flags_t):
            layer.gradient_checkpointing = True
            if base_fn is not None:
                layer._gradient_checkpointing_func = base_fn
            layer._halo_ckpt_pass_mask = None
            ckpt_calls += len(flags_t)
        else:
            if base_fn is None:
                raise RuntimeError(
                    f"Layer {type(layer).__name__} has no _gradient_checkpointing_func for pass-selective checkpointing."
                )
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = make_pass_selective_checkpoint(base_fn, flags_t)
            layer._halo_ckpt_pass_mask = flags_t
            ckpt_calls += sum(flags_t)
    return ckpt_calls


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)


def apply_checkpointing_mask(model: torch.nn.Module, checkpointed: Sequence[bool]) -> int:
    """Set per-layer ``gradient_checkpointing`` flags directly without replacing scoped checkpoint functions."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    if len(layers) != len(checkpointed):
        raise ValueError(f"Expected mask of length {len(layers)}, got {len(checkpointed)}")
    for layer, flag in zip(layers, checkpointed, strict=True):
        layer.gradient_checkpointing = bool(flag)
    return sum(layer.gradient_checkpointing for layer in layers)
