"""Plan which decoder invocations to checkpoint and which of their SDPA outputs to retain."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts, noop_context_fn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.kernels.coat_actcomp import COAT_DEFAULT_GROUP_SIZE, preserve_coat_checkpoint_input
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.introspection.loops import layer_passes as config_layer_passes
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Recomputing attention grows faster with sequence length than the memory needed to save its output.
SELECTIVE_SDPA_MIN_SEQUENCE_LENGTH = 4096
SELECTIVE_SDPA_RESERVE_BYTES = 3 * 2**30
_SDPA_SAVE_OPS = frozenset(
    {
        torch.ops.aten._scaled_dot_product_flash_attention.default,
        torch.ops.aten._scaled_dot_product_efficient_attention.default,
        torch.ops.aten._scaled_dot_product_cudnn_attention.default,
        torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
    }
)
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed. Multi-rank non-EP runs keep
# headroom for NCCL and FSDP2 collective buffers; a single non-EP GPU has neither, so it can fill closer to
# the device ceiling while keeping a >=10% unpacked safety margin. Unpacked runs carry an extra headroom
# margin over packed runs because variable padding and allocator fragmentation fluctuate more across steps.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
UNPACKED_DENSE_BUDGET_FRACTION = 0.80
UNPACKED_EP_BUDGET_FRACTION = 0.70
SINGLE_GPU_DENSE_BUDGET_FRACTION = 0.92
SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION = 0.90
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)
_INVOCATION_BASE_FUNC_ATTR = "_invocation_checkpoint_base"
_INVOCATION_RESET_HOOK_ATTR = "_invocation_checkpoint_reset_hook"
_CHECKPOINT_ONLY_KWARGS = frozenset(
    {"use_reentrant", "preserve_rng_state", "determinism_check", "context_fn", "debug", "early_stop"}
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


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
    max_tokens_per_micro_batch: int | None = None
    attn_implementation: str = ""
    preserve_rng_state: bool = True
    world_size: int | None = None


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION
    checkpointed_invocations: int | None = None


@dataclass(frozen=True)
class InvocationCheckpointingPlan:
    """Per-invocation checkpointing schedule for a decoder stack whose layers may execute multiple passes per forward.
    ``invocation_checkpoints`` holds one boolean per forward call in execution order (True checkpoints that call)."""

    layer_passes: tuple[int, ...]
    invocation_checkpoints: tuple[bool, ...]
    predicted_peak_bytes: int
    budget_bytes: int

    @property
    def total_invocations(self) -> int:
        return len(self.invocation_checkpoints)

    @property
    def checkpointed_invocations(self) -> int:
        return sum(self.invocation_checkpoints)

    @property
    def skipped_invocations(self) -> int:
        return self.total_invocations - self.checkpointed_invocations


class _InvocationCursor:
    """Mutable per-layer forward pass index reset at the start of every backbone forward."""

    __slots__ = ("index",)

    def __init__(self) -> None:
        self.index = 0


def _validate_layer_passes(passes: Sequence[int]) -> tuple[int, ...]:
    validated = tuple(passes)
    if not validated or any(not isinstance(count, int) or isinstance(count, bool) or count < 1 for count in validated):
        raise ValueError(f"layer_passes must be a non-empty sequence of positive integers, got {passes!r}.")
    return validated


def _ceil_scale(value: int, numerator: int, denominator: int) -> int:
    return -(-value * numerator // denominator)


def _unwrap_checkpoint_func(layer: GradientCheckpointingLayer) -> Callable | None:
    func = getattr(layer, "_gradient_checkpointing_func", None)
    if func is None:
        return None
    base = getattr(func, _INVOCATION_BASE_FUNC_ATTR, None)
    if base is not None:
        layer._gradient_checkpointing_func = base
        return base
    return func


def _clear_invocation_wrappers(model: torch.nn.Module, layers: Sequence[GradientCheckpointingLayer]) -> None:
    for layer in layers:
        _unwrap_checkpoint_func(layer)
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is not None:
        handle = getattr(backbone, _INVOCATION_RESET_HOOK_ATTR, None)
        if handle is not None:
            handle.remove()
            delattr(backbone, _INVOCATION_RESET_HOOK_ATTR)


def _wrap_invocation_checkpoint(
    base_func: Callable, schedule: tuple[bool, ...], cursor: _InvocationCursor
) -> Callable:
    """Wrap a layer's installed checkpoint function to checkpoint only passes marked True in ``schedule``, preserving
    ``__wrapped__`` and scoped-checkpoint markers on ``base_func``."""
    period = len(schedule)

    @functools.wraps(base_func)
    def invocation_checkpoint(function: Callable, *args, **kwargs):
        pass_idx = cursor.index % period
        cursor.index = pass_idx + 1
        if schedule[pass_idx]:
            return base_func(function, *args, **kwargs)
        if kwargs:
            forward_kwargs = {key: value for key, value in kwargs.items() if key not in _CHECKPOINT_ONLY_KWARGS}
            return function(*args, **forward_kwargs)
        return function(*args)

    setattr(invocation_checkpoint, _INVOCATION_BASE_FUNC_ATTR, base_func)
    return invocation_checkpoint


def _sdpa_save_policy(_context, op, *args, **_kwargs) -> CheckpointPolicy:
    if op in _SDPA_SAVE_OPS and args[0].dtype in (torch.float16, torch.bfloat16):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


_SDPA_CONTEXTS = functools.partial(create_selective_checkpoint_contexts, _sdpa_save_policy)


def _wrap_selective_sdpa_checkpoint(base: Callable, max_batch_size: int, max_length: int) -> Callable:
    @functools.wraps(base)
    def selective_checkpoint(function: Callable, hidden_states: torch.Tensor, *args, **kwargs):
        if (
            hidden_states.ndim != 3
            or hidden_states.shape[0] > max_batch_size
            or not SELECTIVE_SDPA_MIN_SEQUENCE_LENGTH <= hidden_states.shape[1] <= max_length
            or hidden_states.dtype not in (torch.float16, torch.bfloat16)
        ):
            return base(function, hidden_states, *args, **kwargs)
        # CUDA Graph capture has its own allocator pool. Preserve input precision there without retaining SDPA output.
        if kwargs.get("preserve_rng_state", True):
            kwargs["context_fn"] = _SDPA_CONTEXTS
        with preserve_coat_checkpoint_input(hidden_states):
            return base(function, hidden_states, *args, **kwargs)

    return selective_checkpoint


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
        if ctx.max_tokens_per_micro_batch is None:
            reasons.append(
                "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
                "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
            )
        elif ctx.max_tokens_per_micro_batch <= 0:
            reasons.append(
                f"max_tokens_per_micro_batch must be positive to budget unpacked rows, got "
                f"{ctx.max_tokens_per_micro_batch}"
            )
    if not ctx.packed_rows and ctx.attn_implementation == "eager":
        reasons.append(
            "eager attention saves the quadratic attention matrices, so activation memory does not scale linearly "
            "in tokens and the token-linear extrapolation would under-price a longer micro-batch"
        )
    if not ctx.preserve_rng_state:
        reasons.append(
            "gradient_checkpointing_kwargs sets preserve_rng_state=False: skipping recomputation changes RNG "
            "consumption, so dropout masks and losses would drift from the fully checkpointed run"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.layer_passes:
        if len(ctx.layer_passes) != ctx.num_layers or any(count < 1 for count in ctx.layer_passes):
            reasons.append(
                f"layer_passes has {len(ctx.layer_passes)} entries (each must be >= 1 and match "
                f"num_layers={ctx.num_layers})"
            )
    elif ctx.looped_layers:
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


def build_invocation_order(passes: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Forward execution order of ``(layer_index, pass_index)`` pairs. Contiguous spans with ``passes > 1`` run
    pass-major (all layers in the span for pass 0, then pass 1, ...), matching looped-decoder forwards."""
    validated = _validate_layer_passes(passes)
    order: list[tuple[int, int]] = []
    index = 0
    while index < len(validated):
        if validated[index] == 1:
            order.append((index, 0))
            index += 1
            continue
        end = index
        while end < len(validated) and validated[end] > 1:
            end += 1
        max_passes = max(validated[index:end])
        for pass_idx in range(max_passes):
            for layer_idx in range(index, end):
                if pass_idx < validated[layer_idx]:
                    order.append((layer_idx, pass_idx))
        index = end
    return tuple(order)


def build_per_layer_schedules(
    passes: Sequence[int], invocation_checkpoints: Sequence[bool]
) -> tuple[tuple[bool, ...], ...]:
    """Map a flat execution-order checkpoint mask onto each unique decoder layer's per-pass boolean schedule."""
    validated = _validate_layer_passes(passes)
    order = build_invocation_order(validated)
    if len(invocation_checkpoints) != len(order):
        raise ValueError(
            f"invocation_checkpoints has {len(invocation_checkpoints)} entries, expected {len(order)} for "
            f"layer_passes={validated}."
        )
    per_layer: list[list[bool]] = [[False] * count for count in validated]
    for (layer_idx, pass_idx), should_checkpoint in zip(order, invocation_checkpoints, strict=True):
        per_layer[layer_idx][pass_idx] = bool(should_checkpoint)
    return tuple(tuple(schedule) for schedule in per_layer)


def scale_step_memory_for_tokens(
    step: StepMemory,
    *,
    measured_tokens: int,
    max_tokens: int,
    static_bytes: int | None = None,
) -> StepMemory:
    """Scale token-proportional activation readings conservatively from ``measured_tokens`` up to ``max_tokens`` so
    an unpacked step measured on a shorter batch still prices the largest micro-batch safely. Never scales down."""
    if measured_tokens <= 0 or max_tokens <= 0:
        raise ValueError(f"measured_tokens ({measured_tokens}) and max_tokens ({max_tokens}) must both be positive.")
    if static_bytes is not None and static_bytes < 0:
        raise ValueError(f"static_bytes must be non-negative, got {static_bytes}.")
    if max_tokens <= measured_tokens:
        return step
    base = 0 if static_bytes is None else min(static_bytes, step.peak, step.head_phase_peak, step.backward_peak)
    peak = base + _ceil_scale(step.peak - base, max_tokens, measured_tokens)
    head_phase_peak = base + _ceil_scale(step.head_phase_peak - base, max_tokens, measured_tokens)
    backward_peak = base + _ceil_scale(step.backward_peak - base, max_tokens, measured_tokens)
    recompute = _ceil_scale(step.layer_recompute_bytes, max_tokens, measured_tokens)
    layer_input = step.layer_input_bytes * max_tokens // measured_tokens
    reserved_peak = _ceil_scale(peak, max(step.reserved_peak, step.peak), max(step.peak, 1))
    return StepMemory(
        peak=peak,
        head_phase_peak=head_phase_peak,
        backward_peak=backward_peak,
        layer_recompute_bytes=recompute,
        layer_input_bytes=layer_input,
        reserved_peak=reserved_peak,
        non_torch_bytes=step.non_torch_bytes,
    )


def predict_invocation_peak(step: StepMemory, total_invocations: int, checkpointed_invocations: int) -> int:
    """Predict peak allocated bytes when ``checkpointed_invocations`` of ``total_invocations`` forward layer calls
    remain checkpointed. Every uncheckpointed invocation retains ``layer_recompute_bytes - layer_input_bytes`` extra
    through forward and backward; when none are checkpointed, backward drops its recompute spike."""
    if total_invocations < 0:
        raise ValueError(f"total_invocations must be non-negative, got {total_invocations}.")
    if not 0 <= checkpointed_invocations <= total_invocations:
        raise ValueError(
            f"checkpointed_invocations ({checkpointed_invocations}) must be within [0, {total_invocations}]."
        )
    per_invocation_delta = max(step.layer_recompute_bytes - step.layer_input_bytes, 0)
    extra = (total_invocations - checkpointed_invocations) * per_invocation_delta
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed_invocations == 0 else 0)
    return max(head_phase, backward, step.peak)


def predict_peak(
    step: StepMemory,
    num_layers: int,
    every_n_layers: int,
    *,
    layer_passes: Sequence[int] | None = None,
) -> int:
    """A layer invocation that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more
    through the forward and the backward, and with no invocation checkpointed the backward loses its recompute; the
    optimizer phase, after the activations are freed, is the same under every policy."""
    if layer_passes is not None:
        validated = _validate_layer_passes(layer_passes)
        if len(validated) != num_layers:
            raise ValueError(f"layer_passes length ({len(validated)}) must match num_layers ({num_layers}).")
        total_invocations = sum(validated)
        checkpointed = (
            0
            if every_n_layers == CHECKPOINTING_OFF
            else sum(count for index, count in enumerate(validated) if index % every_n_layers == 0)
        )
        return predict_invocation_peak(step, total_invocations, checkpointed)
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    return predict_invocation_peak(step, num_layers, checkpointed)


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


def plan_budget_bytes(
    step: StepMemory,
    total_device_bytes: int,
    ep_group_size: int,
    *,
    packed_rows: bool = True,
    world_size: int | None = None,
) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    if ep_group_size > 1:
        fraction = EP_BUDGET_FRACTION if packed_rows else UNPACKED_EP_BUDGET_FRACTION
    elif world_size == 1:
        fraction = SINGLE_GPU_DENSE_BUDGET_FRACTION if packed_rows else SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION
    else:
        fraction = DENSE_BUDGET_FRACTION if packed_rows else UNPACKED_DENSE_BUDGET_FRACTION
    device_share = max(int(total_device_bytes * fraction) - step.non_torch_bytes, 0)
    return device_share * step.peak // max(step.reserved_peak, step.peak, 1)


def resolve_selective_sdpa_layer_limit(
    step: StepMemory, *, layers: int, per_layer_bytes: int, budget_bytes: int, total_device_bytes: int
) -> int:
    """Cap saved layers by both the allocated budget and the device bytes above peak reservations."""
    allocated_headroom = budget_bytes - step.peak
    reserved_headroom = total_device_bytes - step.non_torch_bytes - step.reserved_peak
    headroom = min(allocated_headroom, reserved_headroom) - SELECTIVE_SDPA_RESERVE_BYTES
    return min(layers, max(headroom, 0) // per_layer_bytes)


def selective_sdpa_layer_bytes(
    *, batch_size: int, seq_len: int, heads: int, head_dim: int, hidden_size: int, coat: bool
) -> int:
    """Budget native SDPA's half-precision output, FP32 LSE and any restored BF16 checkpoint input bytes."""
    # Native flash pads head width to eight; memory-efficient SDPA pads LSE to 32 queries.
    output = 2 * batch_size * heads * seq_len * (-(-head_dim // 8) * 8)
    lse = 4 * batch_size * heads * (-(-seq_len // 32) * 32)
    # A packed group holds one byte per element and one FP32 scale. Smaller groups only shrink the delta.
    input_delta = batch_size * seq_len * (hidden_size - 4 * (hidden_size // COAT_DEFAULT_GROUP_SIZE)) if coat else 0
    return output + lse + input_delta


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def resolve_invocation_plan(
    step: StepMemory,
    layer_passes: Sequence[int],
    budget_bytes: int,
    *,
    min_checkpointed_invocations: int = 0,
    measured_tokens: int | None = None,
    max_tokens: int | None = None,
    static_bytes: int | None = None,
) -> InvocationCheckpointingPlan:
    """Resolve the fewest checkpointed forward invocations (at least ``min_checkpointed_invocations``) whose predicted
    peak fits ``budget_bytes``. Keeps the latest invocations uncheckpointed so backward frees their activations before
    recomputing earlier checkpointed calls; falls back to full checkpointing when nothing lighter fits."""
    validated = _validate_layer_passes(layer_passes)
    total = sum(validated)
    if min_checkpointed_invocations < 0:
        raise ValueError(f"min_checkpointed_invocations must be non-negative, got {min_checkpointed_invocations}.")
    if (measured_tokens is None) != (max_tokens is None):
        raise ValueError("measured_tokens and max_tokens must either both be set or both be None.")
    effective_step = (
        scale_step_memory_for_tokens(
            step,
            measured_tokens=measured_tokens,
            max_tokens=max_tokens,
            static_bytes=static_bytes,
        )
        if measured_tokens is not None and max_tokens is not None
        else step
    )
    floor = min(min_checkpointed_invocations, total)
    chosen = total
    chosen_peak = predict_invocation_peak(effective_step, total, total)
    for checkpointed in range(floor, total + 1):
        predicted = predict_invocation_peak(effective_step, total, checkpointed)
        if predicted <= budget_bytes or checkpointed == total:
            chosen = checkpointed
            chosen_peak = predicted
            break
    # Checkpointing the earliest ``chosen`` invocations leaves the latest ``total - chosen`` uncheckpointed, so
    # backward frees tail activations before any earlier invocation recomputes.
    invocation_checkpoints = (True,) * chosen + (False,) * (total - chosen)
    return InvocationCheckpointingPlan(
        layer_passes=validated,
        invocation_checkpoints=invocation_checkpoints,
        predicted_peak_bytes=chosen_peak,
        budget_bytes=budget_bytes,
    )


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


def invocation_recompute_floor(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], total_invocations: int
) -> int:
    """Minimum checkpointed invocations enforced after an unfinished run with the same fingerprint. Steps up by at
    least one eighth of the invocations (clamped to full checkpointing) so a relaunch never replays an OOM."""
    if total_invocations <= 0:
        raise ValueError(f"total_invocations must be positive, got {total_invocations}.")
    if (
        record is None
        or record.finished
        or record.checkpointed_invocations is None
        or fingerprint_mismatches(record.fingerprint, fingerprint)
    ):
        return 0
    if not 0 <= record.checkpointed_invocations <= total_invocations:
        raise ValueError(
            f"The checkpointing plan record names checkpointed_invocations={record.checkpointed_invocations}, "
            f"outside [0, {total_invocations}]."
        )
    step = max(1, total_invocations // 8)
    return min(record.checkpointed_invocations + step, total_invocations)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def selective_sdpa_checkpoint_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """Checkpointed layers whose installed torch checkpoint accepts an independent selective context."""
    layers = []
    for layer in plan_layers(model):
        if not layer.gradient_checkpointing:
            continue
        base = inspect.unwrap(layer._gradient_checkpointing_func)
        if isinstance(base, functools.partial) and base.func is checkpoint:
            options = base.keywords
            if (
                options.get("use_reentrant") is False
                and options.get("context_fn", noop_context_fn) is noop_context_fn
                and not options.get("debug")
            ):
                layers.append(layer)
    return layers


def apply_selective_sdpa_checkpointing(
    layers: Sequence[GradientCheckpointingLayer], *, max_batch_size: int, max_length: int
) -> None:
    """Keep the original checkpoint configuration while selectively saving SDPA outputs in these layers."""
    for layer in layers:
        layer._gradient_checkpointing_func = _wrap_selective_sdpa_checkpoint(
            layer._gradient_checkpointing_func, max_batch_size, max_length
        )


def resolve_layer_passes(model: torch.nn.Module) -> tuple[int, ...]:
    """Per-decoder-layer forward call counts for ``model``: read from its config when declared, else 1 per layer."""
    layers = plan_layers(model)
    if not layers:
        return ()
    config = getattr(base_transformers_model(model), "config", None)
    passes = config_layer_passes(config) if config is not None else ()
    return passes if len(passes) == len(layers) else (1,) * len(layers)


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    _clear_invocation_wrappers(model, layers)
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)


def apply_invocation_plan(model: torch.nn.Module, plan: InvocationCheckpointingPlan) -> int:
    """Apply a per-invocation checkpointing schedule idempotently without replacing installed scoped checkpoint
    functions. Uniform layers move only ``gradient_checkpointing``; layers with mixed checkpoint/keep passes wrap
    their installed ``_gradient_checkpointing_func`` and reset cursors before each backbone forward. Returns the
    total number of checkpointed invocations per forward."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    if len(layers) != len(plan.layer_passes):
        raise ValueError(
            f"{type(model).__name__} has {len(layers)} text decoder layers, but plan.layer_passes has "
            f"{len(plan.layer_passes)} entries."
        )
    schedules = build_per_layer_schedules(plan.layer_passes, plan.invocation_checkpoints)
    _clear_invocation_wrappers(model, layers)
    cursors: list[_InvocationCursor] = []
    for layer, schedule in zip(layers, schedules, strict=True):
        if all(schedule):
            layer.gradient_checkpointing = True
        elif not any(schedule):
            layer.gradient_checkpointing = False
        else:
            base_func = getattr(layer, "_gradient_checkpointing_func", None)
            if base_func is None:
                raise RuntimeError(
                    f"{type(layer).__name__} has no _gradient_checkpointing_func installed; enable gradient "
                    "checkpointing before applying a mixed per-invocation plan."
                )
            cursor = _InvocationCursor()
            cursors.append(cursor)
            layer._gradient_checkpointing_func = _wrap_invocation_checkpoint(base_func, schedule, cursor)
            layer.gradient_checkpointing = True
    if cursors:
        backbone = backbone_with_layers(base_transformers_model(model))
        if backbone is not None:

            def _reset_cursors(_module, _args) -> None:
                if not in_backward_pass():
                    for cursor in cursors:
                        cursor.index = 0

            setattr(backbone, _INVOCATION_RESET_HOOK_ATTR, backbone.register_forward_pre_hook(_reset_cursors))
    return plan.checkpointed_invocations
