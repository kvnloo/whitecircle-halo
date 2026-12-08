"""The gradient-checkpointing plan: which text decoder layers or looped invocations a run checkpoints, chosen from a
fully checkpointed step and optionally refined at step 3 from deterministic allocated peak with a reserved-peak veto."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import coat_lazy_norm_enabled, single_gpu_budget_fraction
from halo.kernels.coat_actcomp import (
    is_coat_actcomp_context_active,
    preserve_coat_checkpoint_input,
)
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.introspection.loops import layer_passes as config_layer_passes
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed. Multi-rank non-EP runs keep
# headroom for NCCL and FSDP2 collective buffers; a single non-EP GPU has neither, so it can fill closer to
# the device ceiling while keeping the fixed allocator headroom floor intact. Multi-GPU unpacked runs carry an
# extra headroom margin over packed runs because variable padding and allocator fragmentation fluctuate more.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
UNPACKED_DENSE_BUDGET_FRACTION = 0.80
UNPACKED_EP_BUDGET_FRACTION = 0.70
SINGLE_GPU_DENSE_BUDGET_FRACTION = 0.94
SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION = 0.94
# Fixed allocator headroom left above deterministic allocated peaks (capped proportionally on small synthetic totals).
ALLOCATOR_HEADROOM_BYTES = 2 * 2**30
ALLOCATOR_HEADROOM_MAX_SHARE = 0.05
# Emergency reserved-VRAM ceiling above which Step-3 safety tightening re-checkpoints layers.
RUNTIME_TIGHTEN_RESERVED_FRACTION = 0.97
# Closed-loop Step-3 activation-scale clamps and conservative buffer above the empirical ratio.
STEP3_SCALE_MIN = 0.55
# Lower clamp used only when lazy centered-norm COAT references are active on top of COAT FP8 compression.
STEP3_LAZY_NORM_COAT_SCALE_MIN = 0.40
STEP3_SCALE_MAX = 1.0
STEP3_SCALE_BUFFER = 0.01
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)
_LAYER_TYPE_ATTRS = ("layer_type", "attention_type", "block_type")
_INVOCATION_BASE_FUNC_ATTR = "_invocation_checkpoint_base"
_INVOCATION_RESET_HOOK_ATTR = "_invocation_checkpoint_reset_hook"
_COAT_INPUT_GUARD_ATTR = "_coat_checkpoint_input_guarded"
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


@dataclass(frozen=True)
class Step3RefinementResult:
    """Outcome of closed-loop Step-3 refinement sized from deterministic allocated peak with a reserved-peak veto."""

    plan: InvocationCheckpointingPlan
    disable_coat: bool
    action: Literal["keep", "relax", "disable_coat", "veto", "tighten"]
    scale: float
    allocated_budget_bytes: int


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


def _first_floating_checkpoint_input(
    layer: GradientCheckpointingLayer, args: tuple, kwargs: dict
) -> torch.Tensor | None:
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.dtype == torch.bfloat16:
            return arg
    for key in ("hidden_states", "inputs_embeds"):
        val = kwargs.get(key)
        if isinstance(val, torch.Tensor) and val.dtype == torch.bfloat16:
            return val
    return None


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
            if args and isinstance(args[0], torch.Tensor):
                with preserve_coat_checkpoint_input(args[0]):
                    return base_func(function, *args, **kwargs)
            return base_func(function, *args, **kwargs)
        if kwargs:
            forward_kwargs = {key: value for key, value in kwargs.items() if key not in _CHECKPOINT_ONLY_KWARGS}
            return function(*args, **forward_kwargs)
        return function(*args)

    setattr(invocation_checkpoint, _INVOCATION_BASE_FUNC_ATTR, base_func)
    return invocation_checkpoint


def _budget_fraction(ep_group_size: int, *, packed_rows: bool, world_size: int | None) -> float:
    if ep_group_size > 1:
        return EP_BUDGET_FRACTION if packed_rows else UNPACKED_EP_BUDGET_FRACTION
    if world_size == 1:
        override = single_gpu_budget_fraction()
        if override is not None:
            return override
        return SINGLE_GPU_DENSE_BUDGET_FRACTION if packed_rows else SINGLE_GPU_UNPACKED_DENSE_BUDGET_FRACTION
    return DENSE_BUDGET_FRACTION if packed_rows else UNPACKED_DENSE_BUDGET_FRACTION


def _mask_for_checkpointed_count(
    passes: tuple[int, ...],
    checkpointed: int,
    full_attn_layers: frozenset[int],
) -> tuple[bool, ...]:
    total = sum(passes)
    if checkpointed <= 0:
        return (False,) * total
    if checkpointed >= total:
        return (True,) * total
    priority = build_invocation_priority_order(passes, full_attn_layers=full_attn_layers)
    uncheckpointed = set(priority[: total - checkpointed])
    return tuple(idx not in uncheckpointed for idx in range(total))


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


def full_attention_layer_indices(model: torch.nn.Module) -> frozenset[int]:
    """Physical text decoder layer indices using global ``full_attention`` on hybrid sliding+full models.

    Returns an empty set for uniform architectures (all-full or all-sliding) so non-hybrid models stay neutral.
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


def build_invocation_priority_order(
    passes: Sequence[int],
    *,
    full_attn_layers: frozenset[int] = frozenset(),
) -> tuple[int, ...]:
    """Execution-order invocation indices ordered from highest to lowest priority for skipping checkpointing.

    On hybrid sliding+full models, ``full_attention`` invocations are uncheckpointed first (tail-to-head) to eliminate
    quadratic attention recomputation per byte; on uniform models, invocations run strictly tail-to-head so backward
    frees tail activations before earlier invocations recompute.
    """
    order = build_invocation_order(passes)
    if not full_attn_layers:
        return tuple(range(len(order) - 1, -1, -1))
    full_positions = [pos for pos in range(len(order) - 1, -1, -1) if order[pos][0] in full_attn_layers]
    other_positions = [pos for pos in range(len(order) - 1, -1, -1) if order[pos][0] not in full_attn_layers]
    return tuple(full_positions + other_positions)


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


def adjust_step_memory_for_freed_static_bytes(step: StepMemory, freed_bytes: int) -> StepMemory:
    """Adjust a measured ``StepMemory`` after freeing ``freed_bytes`` of static GPU allocations (such as moving
    frozen backward ``W^T`` weights to pinned host streaming slots) while preserving allocator reserve headroom."""
    if freed_bytes <= 0:
        return step
    return replace(
        step,
        peak=max(step.peak - freed_bytes, 0),
        head_phase_peak=max(step.head_phase_peak - freed_bytes, 0),
        backward_peak=max(step.backward_peak - freed_bytes, 0),
        reserved_peak=max(step.reserved_peak - freed_bytes, 0),
    )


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


def scale_allocated_peak_for_tokens(
    allocated_peak: int,
    *,
    measured_tokens: int,
    max_tokens: int,
    static_bytes: int = 0,
) -> int:
    """Conservatively scale a measured allocated peak from ``measured_tokens`` up to ``max_tokens`` (never down)."""
    if measured_tokens <= 0 or max_tokens <= 0:
        raise ValueError(f"measured_tokens ({measured_tokens}) and max_tokens ({max_tokens}) must both be positive.")
    if static_bytes < 0:
        raise ValueError(f"static_bytes must be non-negative, got {static_bytes}.")
    if max_tokens <= measured_tokens:
        return allocated_peak
    base = min(static_bytes, allocated_peak)
    return base + _ceil_scale(allocated_peak - base, max_tokens, measured_tokens)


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


def effective_allocator_headroom_bytes(
    usable_device_bytes: int,
    allocator_headroom_bytes: int = ALLOCATOR_HEADROOM_BYTES,
) -> int:
    """Fixed allocator headroom capped proportionally on small synthetic device totals."""
    if usable_device_bytes <= 0 or allocator_headroom_bytes <= 0:
        return 0
    return min(allocator_headroom_bytes, int(usable_device_bytes * ALLOCATOR_HEADROOM_MAX_SHARE))


def safe_reserved_ceiling_bytes(
    total_device_bytes: int,
    non_torch_bytes: int,
    ep_group_size: int = 1,
    *,
    packed_rows: bool = True,
    world_size: int | None = None,
) -> int:
    """Maximum safe allocator-reserved bytes after subtracting non-allocator device memory."""
    fraction = _budget_fraction(ep_group_size, packed_rows=packed_rows, world_size=world_size)
    usable = max(total_device_bytes - non_torch_bytes, 0)
    return int(usable * fraction)


def single_gpu_allocated_budget_bytes(
    step: StepMemory,
    total_device_bytes: int,
    *,
    packed_rows: bool = True,
    allocator_headroom_bytes: int = ALLOCATOR_HEADROOM_BYTES,
) -> int:
    """Deterministic single-GPU allocated-memory budget with an independent reserved-peak safety clamp.

    Stays completely invariant to caching-allocator reserve jitter within ``allocator_headroom_bytes`` so identical
    runs select the exact same layer count, while clamping if measured fragmentation exceeds the allowance.
    """
    usable = max(total_device_bytes - step.non_torch_bytes, 0)
    safe_reserved = safe_reserved_ceiling_bytes(
        total_device_bytes, step.non_torch_bytes, ep_group_size=1, packed_rows=packed_rows, world_size=1
    )
    headroom = effective_allocator_headroom_bytes(usable, allocator_headroom_bytes)
    reserve_gap = max(step.reserved_peak - step.peak, 0)
    return max(safe_reserved - max(headroom, reserve_gap), 0)


def plan_budget_bytes(
    step: StepMemory,
    total_device_bytes: int,
    ep_group_size: int,
    *,
    packed_rows: bool = True,
    world_size: int | None = None,
) -> int:
    """The budget fraction net of the memory outside the allocator, using a deterministic allocated-peak allowance on
    single non-EP GPUs and the measured allocated-to-reserved ratio on multi-GPU layouts."""
    if world_size == 1 and ep_group_size <= 1:
        return single_gpu_allocated_budget_bytes(step, total_device_bytes, packed_rows=packed_rows)
    fraction = _budget_fraction(ep_group_size, packed_rows=packed_rows, world_size=world_size)
    device_share = max(int(total_device_bytes * fraction) - step.non_torch_bytes, 0)
    return device_share * step.peak // max(step.reserved_peak, step.peak, 1)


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
    full_attn_layers: frozenset[int] = frozenset(),
) -> InvocationCheckpointingPlan:
    """Resolve the fewest checkpointed forward invocations (at least ``min_checkpointed_invocations``) whose predicted
    peak fits ``budget_bytes``. Prioritizes uncheckpointing ``full_attn_layers`` first (tail-to-head) on hybrid models,
    and otherwise keeps the latest invocations uncheckpointed; falls back to full checkpointing if nothing fits."""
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
    invocation_checkpoints = _mask_for_checkpointed_count(validated, chosen, full_attn_layers)
    return InvocationCheckpointingPlan(
        layer_passes=validated,
        invocation_checkpoints=invocation_checkpoints,
        predicted_peak_bytes=chosen_peak,
        budget_bytes=budget_bytes,
    )


def calibrate_step3_activation_scale(
    *,
    full_ckpt_peak: int,
    step2_predicted_peak: int,
    step3_actual_alloc_peak: int,
    activation_base_peak: int | None = None,
    head_phase_peak: int | None = None,
    expected_activation_delta: int | None = None,
    retained_input_bytes: int = 0,
    min_scale: float = STEP3_SCALE_MIN,
) -> float:
    """Empirical Step-3 / Step-2 activation scale derived strictly from deterministic allocated peaks.

    Refuses to scale down when a larger head, backward, or optimizer peak masks activation growth, and upper-bounds
    the ratio from ``head_phase_peak`` over the predicted layer-activation delta so non-layer peaks cannot depress
    the calibrated scale.
    """
    activation_base = full_ckpt_peak if activation_base_peak is None else activation_base_peak
    if step3_actual_alloc_peak <= activation_base:
        return STEP3_SCALE_MAX
    baseline = (
        activation_base if head_phase_peak is None or head_phase_peak <= 0 else min(head_phase_peak, activation_base)
    )
    pred_delta = (
        expected_activation_delta if expected_activation_delta is not None else step2_predicted_peak - activation_base
    )
    if pred_delta <= 0:
        return STEP3_SCALE_MAX
    actual_delta = max(step3_actual_alloc_peak - baseline, 0) + max(retained_input_bytes, 0)
    raw = actual_delta / pred_delta
    if raw >= STEP3_SCALE_MAX - STEP3_SCALE_BUFFER:
        return STEP3_SCALE_MAX
    return max(min_scale, min(STEP3_SCALE_MAX, raw + STEP3_SCALE_BUFFER))


def _is_backward_recompute_dominated(step: StepMemory) -> bool:
    """Whether Step 2's backward peak sits strictly above ``head_phase_peak`` by at most one recompute spike."""
    return (
        step.layer_recompute_bytes > 0
        and step.backward_peak > step.head_phase_peak
        and step.backward_peak - step.layer_recompute_bytes <= step.head_phase_peak
    )


def _calibrate_step3_scale(
    step2_step: StepMemory,
    step2_plan: InvocationCheckpointingPlan,
    *,
    step3_allocated_peak: int,
    step3_backward_peak: int | None,
    min_scale: float = STEP3_SCALE_MIN,
) -> float:
    """Calibrate per-layer activation scale anchored on the Step-2 backward baseline without its uncompressed
    recompute spike when backward-recompute-dominated, keeping head/forward-dominated peaks and optimizer-masked
    readings conservatively anchored."""
    if step2_plan.skipped_invocations <= 0:
        return STEP3_SCALE_MAX
    step2_act_base = max(step2_step.head_phase_peak, step2_step.backward_peak)
    recomp_dominated = _is_backward_recompute_dominated(step2_step)
    step2_bwd_base = (
        max(step2_step.backward_peak - step2_step.layer_recompute_bytes, 0) if recomp_dominated else step2_act_base
    )
    active_slots = step2_plan.skipped_invocations + (
        1 if recomp_dominated and step2_plan.checkpointed_invocations > 0 else 0
    )
    if step3_backward_peak is not None:
        calib_peak = step3_backward_peak
        calib_base = step2_bwd_base
        expected_delta = active_slots * step2_step.layer_recompute_bytes
        retained_inputs = step2_plan.skipped_invocations * step2_step.layer_input_bytes
    elif step2_step.peak > step2_act_base:
        # Whole-step peak includes the optimizer phase, which can hide activation growth without a pre-opt reading.
        calib_peak = step3_allocated_peak
        calib_base = step2_step.peak
        expected_delta = step2_plan.skipped_invocations * max(
            step2_step.layer_recompute_bytes - step2_step.layer_input_bytes, 0
        )
        retained_inputs = 0
    else:
        calib_peak = step3_allocated_peak
        calib_base = step2_bwd_base
        expected_delta = active_slots * step2_step.layer_recompute_bytes
        retained_inputs = step2_plan.skipped_invocations * step2_step.layer_input_bytes
    return calibrate_step3_activation_scale(
        full_ckpt_peak=step2_step.peak,
        step2_predicted_peak=step2_plan.predicted_peak_bytes,
        step3_actual_alloc_peak=calib_peak,
        activation_base_peak=calib_base,
        head_phase_peak=step2_step.head_phase_peak,
        expected_activation_delta=expected_delta,
        retained_input_bytes=retained_inputs,
        min_scale=min_scale,
    )


def resolve_step3_refinement(
    step2_step: StepMemory,
    step2_plan: InvocationCheckpointingPlan,
    *,
    step3_allocated_peak: int,
    step3_reserved_peak: int,
    total_device_bytes: int,
    non_torch_bytes: int,
    ep_group_size: int = 1,
    packed_rows: bool = True,
    world_size: int | None = 1,
    min_checkpointed_invocations: int = 0,
    full_attn_layers: frozenset[int] = frozenset(),
    coat_active: bool = False,
    coat_mode: str = "auto",
    uncompressed_layer_recompute_bytes: int | None = None,
    raw_step3_allocated_peak: int | None = None,
    step3_backward_peak: int | None = None,
    allocator_headroom_bytes: int = ALLOCATOR_HEADROOM_BYTES,
    baseline_reserve_gap_bytes: int = 0,
    lazy_norm_coat_active: bool = False,
) -> Step3RefinementResult:
    """Closed-loop Step-3 planner refinement sized strictly from deterministic ``step3_allocated_peak`` with an
    independent ``step3_reserved_peak`` safety veto.

    ``step3_reserved_peak`` never sizes the budget or activation scale: it only vetoes relaxation when allocator
    fragmentation exceeds the fixed allowance (or safe ceiling) and triggers safety tightening if reserved VRAM
    approaches device capacity.
    """
    usable = max(total_device_bytes - non_torch_bytes, 0)
    safe_reserved = safe_reserved_ceiling_bytes(
        total_device_bytes, non_torch_bytes, ep_group_size, packed_rows=packed_rows, world_size=world_size
    )
    headroom = effective_allocator_headroom_bytes(usable, allocator_headroom_bytes)
    allocated_budget = max(safe_reserved - headroom, 0)
    tighten_ceiling = int(usable * RUNTIME_TIGHTEN_RESERVED_FRACTION)

    # 1. Independent emergency tighten guard: re-checkpoint layers if reserved VRAM approaches device capacity.
    if step3_reserved_peak > tighten_ceiling and step2_plan.skipped_invocations > 0:
        add_ckpt = max(2, step2_plan.skipped_invocations // 4)
        new_ckpt = min(step2_plan.checkpointed_invocations + add_ckpt, step2_plan.total_invocations)
        tightened = InvocationCheckpointingPlan(
            layer_passes=step2_plan.layer_passes,
            invocation_checkpoints=_mask_for_checkpointed_count(step2_plan.layer_passes, new_ckpt, full_attn_layers),
            predicted_peak_bytes=predict_invocation_peak(step2_step, step2_plan.total_invocations, new_ckpt),
            budget_bytes=allocated_budget,
        )
        return Step3RefinementResult(
            plan=tightened,
            disable_coat=False,
            action="tighten",
            scale=1.0,
            allocated_budget_bytes=allocated_budget,
        )

    # 2. Independent reserved-peak safety veto: block relaxation if Step-3 allocator overhead exceeds the fixed
    #    allowance (beyond any pre-existing reserve gap inherited from a Step-2 static weight offload) or if either
    #    the projected or measured reserved peak reaches the safe ceiling.
    raw_alloc = step3_allocated_peak if raw_step3_allocated_peak is None else raw_step3_allocated_peak
    measured_gap = max(step3_reserved_peak - raw_alloc, 0)
    inherited_gap = max(baseline_reserve_gap_bytes, 0)
    effective_headroom = max(headroom, measured_gap) if inherited_gap > 0 else headroom
    allocated_budget = max(safe_reserved - effective_headroom, 0)
    if (
        step3_allocated_peak + effective_headroom >= safe_reserved
        or measured_gap > headroom + inherited_gap
        or step3_reserved_peak > safe_reserved
    ):
        return Step3RefinementResult(
            plan=step2_plan,
            disable_coat=False,
            action="veto",
            scale=1.0,
            allocated_budget_bytes=allocated_budget,
        )

    floor = min(max(min_checkpointed_invocations, 0), step2_plan.total_invocations)

    # 3. Deterministic allocated-peak relaxation: calibrate activation scale and re-solve if layers remain checkpointed.
    effective_lazy_norm_coat = bool(coat_active and lazy_norm_coat_active and coat_lazy_norm_enabled())
    scale_min = STEP3_LAZY_NORM_COAT_SCALE_MIN if effective_lazy_norm_coat else STEP3_SCALE_MIN
    scale = STEP3_SCALE_MAX
    candidate_plan = step2_plan
    compressed_recompute = step2_step.layer_recompute_bytes
    relaxed = False
    if step2_plan.checkpointed_invocations > floor:
        scale = _calibrate_step3_scale(
            step2_step,
            step2_plan,
            step3_allocated_peak=step3_allocated_peak,
            step3_backward_peak=step3_backward_peak,
            min_scale=scale_min,
        )
        calibrated_recompute = max(
            int(math.ceil(step2_step.layer_recompute_bytes * scale)),
            step2_step.layer_input_bytes,
        )
        recompute_reduction = (
            max(step2_step.layer_recompute_bytes - calibrated_recompute, 0)
            if _is_backward_recompute_dominated(step2_step)
            else 0
        )
        calibrated_step = replace(
            step2_step,
            layer_recompute_bytes=calibrated_recompute,
            backward_peak=max(step2_step.backward_peak - recompute_reduction, 0),
        )
        refined = resolve_invocation_plan(
            calibrated_step,
            step2_plan.layer_passes,
            allocated_budget,
            min_checkpointed_invocations=floor,
            full_attn_layers=full_attn_layers,
        )
        compressed_recompute = calibrated_recompute
        if (
            refined.checkpointed_invocations < step2_plan.checkpointed_invocations
            and refined.predicted_peak_bytes <= allocated_budget
        ):
            candidate_plan = refined
            relaxed = True

    # 4. At 0/N checkpointed with auto-COAT active, release COAT if uncompressed activations fit deterministically
    #    inside ``allocated_budget`` (keeping full ``effective_headroom >= ALLOCATOR_HEADROOM_BYTES`` below
    #    ``safe_reserved``).
    if (
        candidate_plan.checkpointed_invocations == 0
        and coat_active
        and coat_mode == "auto"
        and uncompressed_layer_recompute_bytes is not None
    ):
        if not relaxed and compressed_recompute >= uncompressed_layer_recompute_bytes:
            scale = _calibrate_step3_scale(
                step2_step,
                step2_plan,
                step3_allocated_peak=step3_allocated_peak,
                step3_backward_peak=step3_backward_peak,
                min_scale=scale_min,
            )
            compressed_recompute = max(
                int(math.ceil(step2_step.layer_recompute_bytes * scale)),
                step2_step.layer_input_bytes,
            )
        per_inv_delta = max(uncompressed_layer_recompute_bytes - compressed_recompute, 0)
        extra_uncompressed = candidate_plan.total_invocations * per_inv_delta
        base_coat_peak = (
            max(candidate_plan.predicted_peak_bytes, step3_allocated_peak) if relaxed else step3_allocated_peak
        )
        recompute_increase = max(uncompressed_layer_recompute_bytes - step2_step.layer_recompute_bytes, 0)
        uncompressed_step = replace(
            step2_step,
            layer_recompute_bytes=uncompressed_layer_recompute_bytes,
            backward_peak=step2_step.backward_peak + recompute_increase,
        )
        step2_uncompressed_peak = predict_invocation_peak(uncompressed_step, candidate_plan.total_invocations, 0)
        uncompressed_peak = max(base_coat_peak + extra_uncompressed, step2_uncompressed_peak)
        if uncompressed_peak <= allocated_budget:
            released = replace(
                candidate_plan,
                predicted_peak_bytes=uncompressed_peak,
                budget_bytes=allocated_budget,
            )
            return Step3RefinementResult(
                plan=released,
                disable_coat=True,
                action="disable_coat",
                scale=scale,
                allocated_budget_bytes=allocated_budget,
            )

    if relaxed:
        return Step3RefinementResult(
            plan=candidate_plan,
            disable_coat=False,
            action="relax",
            scale=scale,
            allocated_budget_bytes=allocated_budget,
        )

    return Step3RefinementResult(
        plan=step2_plan,
        disable_coat=False,
        action="keep",
        scale=scale,
        allocated_budget_bytes=allocated_budget,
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


_prev_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_prev_layer_call)
def _call_preserving_coat_checkpoint_input(self, *args, **kwargs):
    """Protect every checkpointed layer's BF16 input at the shared call boundary when COAT hooks are active
    (covers packed plans, unpacked plans, and forced COAT with the planner off)."""
    if (
        self.gradient_checkpointing
        and self.training
        and torch.is_grad_enabled()
        and is_coat_actcomp_context_active()
        and not in_backward_pass()
        and not hasattr(getattr(self, "_gradient_checkpointing_func", None), _INVOCATION_BASE_FUNC_ATTR)
    ):
        first_input = _first_floating_checkpoint_input(self, args, kwargs)
        if first_input is not None:
            with preserve_coat_checkpoint_input(first_input):
                return _prev_layer_call(self, *args, **kwargs)
    return _prev_layer_call(self, *args, **kwargs)


if not getattr(GradientCheckpointingLayer.__call__, _COAT_INPUT_GUARD_ATTR, False):
    setattr(_call_preserving_coat_checkpoint_input, _COAT_INPUT_GUARD_ATTR, True)
    GradientCheckpointingLayer.__call__ = _call_preserving_coat_checkpoint_input
