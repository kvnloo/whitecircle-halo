"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import functools
import logging
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.kernels.moe_expert_replay import set_moe_memory_probe_active
from halo.kernels.sm120_dense_adapter import (
    register_act_compress_context_provider,
    register_compacted_ce_provider,
    register_runtime_decoder_gc_installer,
    register_static_tensor_hook,
)
from halo.models.activation_compression import (
    activation_compression_context,
    estimate_compressed_bytes,
    invalidate_static_storage_ptrs,
    register_static_tensor,
    set_runtime_compression_override,
    snapshot_and_reset_coat_savings,
    start_coat_savings_probe,
    stop_coat_savings_probe,
)
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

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
    *,
    scale: float = 1.0,
) -> int:
    """Predict peak allocated bytes for an arbitrary per-layer checkpointing mask.

    When ``step.per_layer_recompute_bytes`` was measured per physical layer (summed over all loop passes), each
    uncheckpointed layer contributes its exact measured net activation delta (scaled by ``scale``); otherwise each
    uncheckpointed call contributes ``(layer_recompute_bytes - layer_input_bytes) * scale``, weighted by
    ``passes_per_layer``.
    """
    num_layers = len(checkpointed)
    passes = (
        passes_per_layer if passes_per_layer is not None and len(passes_per_layer) == num_layers else (1,) * num_layers
    )
    if len(step.per_layer_recompute_bytes) == num_layers:
        extra = sum(
            (
                max(layer_bytes - step.layer_input_bytes * passes[i], 0)
                if scale == 1.0
                else int(max(layer_bytes - step.layer_input_bytes * passes[i], 0) * scale)
            )
            for i, (is_ckpt, layer_bytes) in enumerate(zip(checkpointed, step.per_layer_recompute_bytes, strict=True))
            if not is_ckpt
        )
    else:
        uncheckpointed_calls = sum(p for is_ckpt, p in zip(checkpointed, passes, strict=True) if not is_ckpt)
        per_call_net = max(step.layer_recompute_bytes - step.layer_input_bytes, 0)
        extra = uncheckpointed_calls * (per_call_net if scale == 1.0 else int(per_call_net * scale))
    any_ckpt = any(checkpointed)
    head_phase = step.head_phase_peak + extra
    recompute_drop = step.layer_recompute_bytes if scale == 1.0 else int(step.layer_recompute_bytes * scale)
    backward = step.backward_peak + extra - (0 if any_ckpt else recompute_drop)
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
    *,
    full_attn_layers: frozenset[int] = frozenset(),
    scale: float = 1.0,
) -> tuple[tuple[bool, ...], int]:
    """Greedy per-layer checkpointing mask maximizing recompute calls eliminated within ``budget_bytes``.

    Tries disabling checkpointing on all layers first (gaining the zero-recompute backward peak reduction); otherwise
    greedily uncheckpoints layers prioritized by ``O(S^2)`` full-attention priority (on hybrid models), highest loop
    pass count, and lowest activation cost.
    """
    if num_layers <= 0:
        return (), step.peak
    all_off = (False,) * num_layers
    pred_off = predict_peak_for_mask(step, all_off, passes_per_layer=passes_per_layer, scale=scale)
    if pred_off <= budget_bytes:
        return all_off, pred_off

    passes = (
        passes_per_layer if passes_per_layer is not None and len(passes_per_layer) == num_layers else (1,) * num_layers
    )
    costs = (
        step.per_layer_recompute_bytes
        if len(step.per_layer_recompute_bytes) == num_layers
        else tuple(step.layer_recompute_bytes * passes[i] for i in range(num_layers))
    )
    # Prioritize O(S^2) full-attention layers and lowest activation bytes per effective recompute call eliminated.
    order = sorted(
        range(num_layers),
        key=lambda i: (
            (costs[i] / (_FULL_ATTN_RECOMPUTE_WEIGHT if i in full_attn_layers else 1.0)) / max(passes[i], 1),
            -passes[i],
            i,
        ),
    )
    mask = [True] * num_layers
    current_pred = predict_peak_for_mask(step, mask, passes_per_layer=passes_per_layer, scale=scale)
    for idx in order:
        mask[idx] = False
        pred = predict_peak_for_mask(step, mask, passes_per_layer=passes_per_layer, scale=scale)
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
    if len(step.per_call_recompute_bytes) == num_layers and all(
        len(c) == passes[i] for i, c in enumerate(step.per_call_recompute_bytes)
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
    step3_allocated_peak: int,
    step3_reserved_peak: int | None = None,
    total_device_bytes: int,
    current_comp_override: str | None,
    compress_mode: str | None,
    num_tokens: int,
    total_calls: int,
    replay_active: bool,
    replay_auto: bool,
) -> tuple[bool | None, str | None]:
    """Closed-loop Step-3 Pareto refinement for ``0/N`` ckpt, from the measured Step-3 allocated VRAM plus the
    allocator allowance a ``bf16_skip`` budget leaves: the reserved peak moves with allocation timing between
    identical runs, the allocated peak does not.

    ``step3_reserved_peak`` is the measured reading, and it only vetoes: a reserved peak above the allocated peak
    plus the allowance means the allocator holds more than the allowance covers, so nothing is relaxed.

    Returns ``(new_replay_override, new_comp_override)`` where ``new_replay_override=False`` disables MoE
    expert-only replay (~6–15 ms/GiB, strictly ahead of BF16 COAT skip ~4.3 ms/GiB) and ``new_comp_override``
    relaxes COAT (e.g. ``fp32_only -> "off"`` once true Step-3 headroom confirms safety).
    """
    usable_dev = max(total_device_bytes - step.non_torch_bytes, 0)
    safe_reserved = min(
        int(usable_dev * _DYNAMIC_ADDITIVE_BUDGET_FRACTION),
        usable_dev - _DYNAMIC_ADDITIVE_MIN_FREE_BYTES,
    )
    reserved_estimate = step3_allocated_peak + _COAT_BF16_SKIP_HEADROOM_BYTES
    if reserved_estimate >= safe_reserved or (step3_reserved_peak or 0) > reserved_estimate:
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

        base_reserved = max(reserved_estimate - cur_skip_bytes, step.reserved_peak)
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

    # 2. Otherwise (for example a run already on fp32_only), check if true Step-3 reserved peak comfortably fits COAT "off".
    if compress_mode is not None and current_comp_override == "fp32_only":
        extra_fp32 = int(step.coat_fp32_saved_bytes * _COAT_MEASURED_PEAK_COINCIDENCE)
        if extra_fp32 > 0 and reserved_estimate + extra_fp32 <= safe_reserved:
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


# Conservative compressed/uncompressed activation ratio for FP8 E4M3 COAT on standard HF decoders
# (BF16 >= 1 MiB tensors compress ~0.516x while smaller tensors & FlashAttn LSE stay uncompressed).
_STANDARD_DECODER_FP8_ACT_SCALE = 0.58
_RUNTIME_TIGHTEN_RESERVED_FRACTION = 0.955


@dataclass(frozen=True)
class _MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return max((total - free) - torch.cuda.memory_reserved(), 0)


_RUNTIME_CUDA_MEMORY = _MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class _StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta (global max and summed per physical layer across loop passes), a
    checkpoint's input size and the peak before the optimizer step. transformers checkpoints a layer's ``forward``,
    inside its module hooks, so only the checkpointed function runs again in the recompute. Early stop is off for the
    step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: _MemoryReader):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        layers = plan_layers(model)
        self._per_layer_recompute: list[int] = [0] * len(layers)
        self._micro_layer_recompute: list[int] = [0] * len(layers)
        self._fwd_call_count: list[int] = [0] * len(layers)
        self._micro_call_recompute: list[list[int]] = [[] for _ in layers]
        self._per_call_recompute: list[list[int]] = [[] for _ in layers]
        self._coat_bf16_saved = 0
        self._coat_fp32_saved = 0
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for layer_idx, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(layer_idx, checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        start_coat_savings_probe()
        set_moe_memory_probe_active(True)
        reader.reset_peak()

    def reset_measurement_window(self) -> None:
        """Reset peak and COAT counters right before Step 2 forward begins (after Step 1 optimizer step)."""
        self._head_phase_peak = 0
        self._backward_peak = None
        self._recompute.clear()
        self._layer_input = 0
        self._in_backward_recompute = False
        for i in range(len(self._per_layer_recompute)):
            self._per_layer_recompute[i] = 0
            self._micro_layer_recompute[i] = 0
            self._fwd_call_count[i] = 0
            self._micro_call_recompute[i].clear()
            self._per_call_recompute[i].clear()
        self._coat_bf16_saved = 0
        self._coat_fp32_saved = 0
        start_coat_savings_probe()
        self._reader.reset_peak()

    def _flush_micro_recompute(self, *, stop_coat: bool = False) -> None:
        for i, val in enumerate(self._micro_layer_recompute):
            if val > self._per_layer_recompute[i]:
                self._per_layer_recompute[i] = val
            self._micro_layer_recompute[i] = 0
            self._fwd_call_count[i] = 0
            micro_calls = self._micro_call_recompute[i]
            if micro_calls:
                dest = self._per_call_recompute[i]
                if len(dest) < len(micro_calls):
                    dest.extend([0] * (len(micro_calls) - len(dest)))
                for p_idx, p_val in enumerate(micro_calls):
                    if p_val > dest[p_idx]:
                        dest[p_idx] = p_val
                micro_calls.clear()
        bf16_saved, fp32_saved = stop_coat_savings_probe() if stop_coat else snapshot_and_reset_coat_savings()
        if bf16_saved > self._coat_bf16_saved:
            self._coat_bf16_saved = bf16_saved
        if fp32_saved > self._coat_fp32_saved:
            self._coat_fp32_saved = fp32_saved

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        set_moe_memory_probe_active(False)
        self._flush_micro_recompute(stop_coat=True)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        per_call = (
            tuple(tuple(row) for row in self._per_call_recompute)
            if all(len(row) > 0 for row in self._per_call_recompute)
            else ()
        )
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
            per_layer_recompute_bytes=tuple(self._per_layer_recompute),
            per_call_recompute_bytes=per_call,
            coat_bf16_saved_bytes=self._coat_bf16_saved,
            coat_fp32_saved_bytes=self._coat_fp32_saved,
        )

    def _measuring(self, layer_idx: int, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            if self._in_backward_recompute:
                self._flush_micro_recompute()
                self._in_backward_recompute = False
            pass_idx = self._fwd_call_count[layer_idx]
            self._fwd_call_count[layer_idx] = pass_idx + 1
            return checkpoint(functools.partial(self._measure, layer_idx, pass_idx, function), *args, **kwargs)

        return measuring

    def _measure(self, layer_idx: int, pass_idx: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            if self._in_backward_recompute:
                self._flush_micro_recompute()
                self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = estimate_compressed_bytes(args[0])
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        delta = max(self._reader.allocated() - start, 0)
        self._recompute.append(delta)
        self._micro_layer_recompute[layer_idx] += delta
        micro_calls = self._micro_call_recompute[layer_idx]
        if len(micro_calls) <= pass_idx:
            micro_calls.extend([0] * (pass_idx + 1 - len(micro_calls)))
        micro_calls[pass_idx] += delta
        return output


def resolve_decoder_gc_and_compression(
    reading: StepMemory,
    num_layers: int,
    total_device_bytes: int,
    ep_group_size: int = 1,
    *,
    full_attn_layers: frozenset[int] = frozenset(),
    allow_act_compress: bool = True,
) -> tuple[tuple[bool, ...], int, str | None, int, float]:
    """Select selective GC mask and optional FP8 activation compression for a standard (non-looped) HF decoder.

    Returns ``(mask, predicted_peak, compress_override, budget_bytes, eff_scale)``. When ``0/N`` checkpointing fits
    in uncompressed BF16, keeps ``compress_override="off"`` (zero pack/unpack overhead); otherwise, when
    ``allow_act_compress`` allows FP8 COAT and FP8 uncheckpoints strictly more layers, enables ``"fp8"``.
    """
    budget = dynamic_budget_bytes(reading, total_device_bytes, ep_group_size)
    mask_raw, pred_raw = resolve_layer_mask(reading, num_layers, budget, full_attn_layers=full_attn_layers, scale=1.0)
    if not any(mask_raw):
        return mask_raw, pred_raw, ("off" if allow_act_compress else None), budget, 1.0
    if allow_act_compress:
        mask_fp8, pred_fp8 = resolve_layer_mask(
            reading,
            num_layers,
            budget,
            full_attn_layers=full_attn_layers,
            scale=_STANDARD_DECODER_FP8_ACT_SCALE,
        )
        if sum(mask_fp8) < sum(mask_raw):
            return mask_fp8, pred_fp8, "fp8", budget, _STANDARD_DECODER_FP8_ACT_SCALE
    return mask_raw, pred_raw, ("off" if allow_act_compress else None), budget, 1.0


def _first_output_tensor(out: Any) -> torch.Tensor | None:
    if isinstance(out, torch.Tensor):
        return out
    last_h = getattr(out, "last_hidden_state", None)
    if isinstance(last_h, torch.Tensor):
        return last_h
    if isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, torch.Tensor):
                return item
    if isinstance(out, dict):
        for v in out.values():
            if isinstance(v, torch.Tensor):
                return v
    return None


def _queue_end_of_backward(out_tensor: torch.Tensor | None, callback: Callable[[], None]) -> None:
    if out_tensor is None or not out_tensor.requires_grad:
        return
    fired = [False]

    def _on_grad(_g: torch.Tensor) -> None:
        if fired[0]:
            return
        fired[0] = True
        torch.autograd.Variable._execution_engine.queue_callback(callback)

    out_tensor.register_hook(_on_grad)


def install_runtime_decoder_gc_controller(backbone: torch.nn.Module) -> bool:
    """Install standalone Step-2 VRAM-budgeted selective GC + FP8 COAT compression on a standard HF decoder.

    Automatically stays dormant when ``DynamicCheckpointingControllerCallback`` (``HaloSFTTrainer``) is attached,
    when ``HALO_DYNAMIC_CKPT=0``, on CPU, or when not all decoder layers begin with ``gradient_checkpointing=True``.
    """
    if getattr(backbone, "_halo_runtime_gc_controller_installed", False):
        return False
    if not env_flag("HALO_DYNAMIC_CKPT", True):
        return False
    layers = plan_layers(backbone)
    if not layers:
        return False

    orig_forward = backbone.forward
    state: dict[str, Any] = {
        "step": 0,
        "probe": None,
        "reading": None,
        "mask": None,
        "comp_mode": None,
        "budget": 0,
        "pred": 0,
        "scale": 1.0,
        "full_attn": frozenset(),
        "step3_calibrated": False,
        "total_device_bytes": 0,
        "measured_tokens": 0,
    }

    def _arm_step2_probe() -> None:
        if getattr(backbone, "_halo_has_dynamic_ckpt_callback", False) or state["probe"] is not None:
            return
        live_layers = plan_layers(backbone)
        if not live_layers or not all(layer.gradient_checkpointing for layer in live_layers):
            return
        if not torch.cuda.is_available():
            return
        invalidate_static_storage_ptrs(backbone)
        state["probe"] = _StepMemoryProbe(backbone, _RUNTIME_CUDA_MEMORY)

    def _finish_step2_probe() -> None:
        probe = state["probe"]
        state["probe"] = None
        if probe is None:
            return
        probe.mark_backward_end()
        reading = probe.close()
        if reading is None:
            return
        dev = next((p.device for p in backbone.parameters() if p.is_cuda), None)
        total_dev = (
            torch.cuda.get_device_properties(dev).total_memory
            if dev is not None
            else torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        )
        full_attn = full_attention_layer_indices(backbone)
        allow_coat = env_flag("HALO_ACT_COMPRESS", True)
        mask, pred, comp_mode, budget, eff_scale = resolve_decoder_gc_and_compression(
            reading,
            len(layers),
            total_dev,
            1,
            full_attn_layers=full_attn,
            allow_act_compress=allow_coat,
        )
        state["reading"] = reading
        state["mask"] = mask
        state["comp_mode"] = comp_mode
        state["budget"] = budget
        state["pred"] = pred
        state["scale"] = eff_scale
        state["full_attn"] = full_attn
        state["total_device_bytes"] = total_dev
        apply_checkpointing_mask(backbone, mask)
        if comp_mode == "fp8":
            set_runtime_compression_override(backbone, None)
            backbone._halo_decoder_act_compress_fp8 = True  # type: ignore[attr-defined]
        else:
            set_runtime_compression_override(backbone, comp_mode)
            backbone._halo_decoder_act_compress_fp8 = False  # type: ignore[attr-defined]
        gib = 2**30
        logger.info(
            "Runtime decoder selective GC (Step 2): uncheckpointed %d/%d layers, act_compress=%s, "
            "pred %.2f GiB vs %.2f GiB budget (full-ckpt peak %.2f GiB, reserved %.2f GiB).",
            sum(1 for f in mask if not f),
            len(layers),
            comp_mode,
            pred / gib,
            budget / gib,
            reading.peak / gib,
            reading.reserved_peak / gib,
        )

    def _finish_step3_calibration() -> None:
        if state["step3_calibrated"] or state["reading"] is None or state["mask"] is None:
            return
        state["step3_calibrated"] = True
        reading: StepMemory = state["reading"]
        mask: tuple[bool, ...] = state["mask"]
        if not any(mask):
            return
        total_dev = state["total_device_bytes"]
        reserved_peak = _RUNTIME_CUDA_MEMORY.reserved_peak()
        ceiling = int(total_dev * _RUNTIME_TIGHTEN_RESERVED_FRACTION)
        if reserved_peak > ceiling:
            return
        step3_alloc = _RUNTIME_CUDA_MEMORY.peak()
        res_scale = calibrate_step3_activation_scale(
            full_ckpt_peak=reading.peak,
            step2_predicted_peak=state["pred"],
            step3_actual_alloc_peak=step3_alloc,
        )
        if res_scale < 1.0:
            new_scale = state["scale"] * res_scale
            step3_gap = max(reserved_peak - step3_alloc, 0)
            step3_reading = StepMemory(
                peak=reading.peak,
                head_phase_peak=reading.head_phase_peak,
                backward_peak=reading.backward_peak,
                layer_recompute_bytes=reading.layer_recompute_bytes,
                layer_input_bytes=reading.layer_input_bytes,
                reserved_peak=reading.peak + step3_gap,
                non_torch_bytes=reading.non_torch_bytes,
                per_layer_recompute_bytes=reading.per_layer_recompute_bytes,
                per_call_recompute_bytes=reading.per_call_recompute_bytes,
                coat_bf16_saved_bytes=reading.coat_bf16_saved_bytes,
                coat_fp32_saved_bytes=reading.coat_fp32_saved_bytes,
            )
            step3_budget = dynamic_budget_bytes(step3_reading, total_dev, 1)
            new_mask, new_pred = resolve_layer_mask(
                reading,
                len(layers),
                step3_budget,
                full_attn_layers=state["full_attn"],
                scale=new_scale,
            )
            old_unckpt = sum(1 for f in mask if not f)
            new_unckpt = sum(1 for f in new_mask if not f)
            if new_unckpt >= old_unckpt + 2 or (not any(new_mask) and any(mask)):
                state["mask"] = new_mask
                state["pred"] = new_pred
                state["budget"] = step3_budget
                state["scale"] = new_scale
                apply_checkpointing_mask(backbone, new_mask)
                gib = 2**30
                logger.info(
                    "Runtime decoder Step-3 calibration (scale=%.3f, actual %.2f/%.2f GiB): "
                    "relaxed uncheckpointed %d->%d/%d layers (pred %.2f vs %.2f GiB).",
                    new_scale,
                    step3_alloc / gib,
                    reserved_peak / gib,
                    old_unckpt,
                    new_unckpt,
                    len(layers),
                    new_pred / gib,
                    step3_budget / gib,
                )

    def _check_runtime_tighten(num_tokens: int) -> None:
        mask: tuple[bool, ...] | None = state["mask"]
        reading: StepMemory | None = state["reading"]
        total_dev = state["total_device_bytes"]
        if mask is None or reading is None or total_dev <= 0:
            return
        if state["measured_tokens"] > 0 and num_tokens > state["measured_tokens"]:
            scale_t = num_tokens / state["measured_tokens"]
            scaled = StepMemory(
                peak=reading.peak,
                head_phase_peak=reading.head_phase_peak,
                backward_peak=reading.backward_peak,
                layer_recompute_bytes=int(reading.layer_recompute_bytes * scale_t),
                layer_input_bytes=reading.layer_input_bytes,
                reserved_peak=reading.reserved_peak,
                non_torch_bytes=reading.non_torch_bytes,
                per_layer_recompute_bytes=tuple(int(b * scale_t) for b in reading.per_layer_recompute_bytes),
            )
            new_mask, _ = resolve_layer_mask(
                scaled, len(layers), state["budget"], full_attn_layers=state["full_attn"], scale=state["scale"]
            )
            tightened = tuple(old or new for old, new in zip(mask, new_mask, strict=True))
            if tightened != mask:
                state["mask"] = tightened
                apply_checkpointing_mask(backbone, tightened)
            state["measured_tokens"] = num_tokens
            return
        ceiling = int(total_dev * _RUNTIME_TIGHTEN_RESERVED_FRACTION)
        if any(not f for f in mask) and _RUNTIME_CUDA_MEMORY.reserved_peak() > ceiling:
            unckpt = [i for i, flag in enumerate(mask) if not flag]
            costs = (
                reading.per_layer_recompute_bytes
                if len(reading.per_layer_recompute_bytes) == len(layers)
                else (reading.layer_recompute_bytes,) * len(layers)
            )
            unckpt.sort(key=lambda i: (-costs[i], i))
            updated = list(mask)
            for idx in unckpt[: max(2, len(unckpt) // 4)]:
                updated[idx] = True
            state["mask"] = tuple(updated)
            apply_checkpointing_mask(backbone, state["mask"])

    def _infer_tokens(args: tuple, kwargs: dict[str, Any]) -> int:
        for t in (kwargs.get("input_ids"), kwargs.get("inputs_embeds")):
            if isinstance(t, torch.Tensor) and t.ndim >= 2:
                return int(t.shape[0] * t.shape[1])
        if args and isinstance(args[0], torch.Tensor) and args[0].ndim >= 2:
            return int(args[0].shape[0] * args[0].shape[1])
        return 0

    def wrapped_forward(self, *args, **kwargs):
        if not self.training or not torch.is_grad_enabled() or torch.compiler.is_compiling():
            return orig_forward(*args, **kwargs)

        has_external = getattr(self, "_halo_has_dynamic_ckpt_callback", False)
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        num_tokens = _infer_tokens(args, kwargs)

        if not has_external and not capturing and torch.cuda.is_available():
            state["step"] += 1
            step_idx = state["step"]
            if step_idx == 2 and state["probe"] is not None:
                torch.cuda.empty_cache()
                state["probe"].reset_measurement_window()
                state["measured_tokens"] = num_tokens
            elif step_idx == 3 and state["reading"] is not None:
                torch.cuda.empty_cache()
                _RUNTIME_CUDA_MEMORY.reset_peak()
            elif step_idx >= 4 and state["reading"] is not None:
                _check_runtime_tighten(num_tokens)

        use_coat = (
            getattr(self, "_halo_decoder_act_compress_fp8", False)
            and getattr(self, "_halo_act_compress_override", None) != "off"
            and env_flag("HALO_ACT_COMPRESS", True)
            and any(not getattr(layer, "gradient_checkpointing", False) for layer in layers)
        )
        if use_coat:
            with activation_compression_context(self, max(num_tokens, 1), mode="fp8"):
                out = orig_forward(*args, **kwargs)
        else:
            out = orig_forward(*args, **kwargs)

        if not has_external and not capturing and torch.cuda.is_available():
            step_idx = state["step"]
            out_t = _first_output_tensor(out)
            if step_idx == 1:
                _queue_end_of_backward(out_t, _arm_step2_probe)
            elif step_idx == 2 and state["probe"] is not None:
                _queue_end_of_backward(out_t, _finish_step2_probe)
            elif step_idx == 3 and not state["step3_calibrated"] and state["reading"] is not None:
                _queue_end_of_backward(out_t, _finish_step3_calibration)
        return out

    backbone.forward = types.MethodType(wrapped_forward, backbone)  # type: ignore[method-assign]
    backbone._halo_runtime_gc_controller_installed = True  # type: ignore[attr-defined]
    return True


def _compacted_softcap_ce_proxy(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Linear,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    return_token_accuracy: bool = False,
    precomputed_targets: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from halo.models.families.inkling2 import _compacted_chunked_softcap_ce  # noqa: PLC0415

    return _compacted_chunked_softcap_ce(
        hidden_states,
        lm_head,
        labels,
        shift_labels=shift_labels,
        softcap=softcap,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
        return_token_accuracy=return_token_accuracy,
        precomputed_targets=precomputed_targets,
    )


def _prepare_compacted_targets_proxy(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    device: torch.device,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | float | None,
):
    from halo.models.families.inkling2 import _prepare_compacted_targets  # noqa: PLC0415

    return _prepare_compacted_targets(
        labels,
        shift_labels,
        device=device,
        ignore_index=ignore_index,
        num_items_in_batch=num_items_in_batch,
    )


register_static_tensor_hook(register_static_tensor)
register_act_compress_context_provider(activation_compression_context)
register_runtime_decoder_gc_installer(install_runtime_decoder_gc_controller)
register_compacted_ce_provider(_compacted_softcap_ce_proxy, _prepare_compacted_targets_proxy)
