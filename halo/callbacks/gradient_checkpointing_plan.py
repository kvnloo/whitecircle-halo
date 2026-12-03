"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's. Also the
dynamic single-GPU VRAM-budgeted checkpointing controller that eliminates unnecessary recompute on roomy runs (looped
and standard models alike) while tightening smoothly on long-context / ``batch=max`` points."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.hardware import detect_gpu_model
from halo.kernels.sm120_ht_vjp_moe import (
    get_runtime_moe_expert_replay_override,
    moe_expert_replay_is_auto,
    set_moe_memory_probe_active,
    set_runtime_moe_expert_replay_override,
    should_use_moe_expert_replay,
)
from halo.models.activation_compression import (
    estimate_compressed_bytes,
    invalidate_static_storage_ptrs,
    resolve_compression_mode,
    set_runtime_compression_override,
    snapshot_and_reset_coat_savings,
    start_coat_savings_probe,
    stop_coat_savings_probe,
)
from halo.models.gradient_checkpointing import apply_op_sac_to_layers, in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_mask,
    apply_checkpointing_policy,
    apply_pass_checkpointing_mask,
    calibrate_step3_activation_scale,
    candidate_policies,
    dynamic_budget_bytes,
    fingerprint_mismatches,
    full_attention_layer_indices,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    reject_unplannable_run,
    reset_pass_checkpoint_counters,
    resolve_layer_mask,
    resolve_pass_mask,
    resolve_policy,
    resolve_runtime_compression_override,
    resolve_step3_zero_ckpt_pareto,
)
from halo.models.introspection.loops import is_looped, layer_passes
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6
# Runtime safety ceiling for the dynamic controller: if reserved VRAM exceeds this share, re-checkpoint more layers.
_RUNTIME_TIGHTEN_RESERVED_FRACTION = 0.955


@dataclass(frozen=True)
class MemoryReader:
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


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta (global max and summed per physical layer across loop passes), a
    checkpoint's input size and the peak before the optimizer step. transformers checkpoints a layer's ``forward``,
    inside its module hooks, so only the checkpointed function runs again in the recompute. Early stop is off for the
    step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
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


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    payload = [
        local.peak,
        local.head_phase_peak,
        local.backward_peak,
        local.layer_recompute_bytes,
        -local.layer_input_bytes,
        ratio,
        local.non_torch_bytes,
        *local.per_layer_recompute_bytes,
    ]
    reduced = rank_max(payload)
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = reduced[:7]
    per_layer = tuple(reduced[7:])
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch, per_layer)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    layers = plan_layers(model)
    passes = layer_passes(model.config) if is_looped(model.config) else ()
    if len(passes) != len(layers):
        passes = ()
    return PlanContext(
        num_layers=len(layers),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
        layer_passes=passes,
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        passes = self.context.layer_passes or None
        every_n, predicted = resolve_policy(
            world, self.context.num_layers, budget, self.floor_index, passes_per_layer=passes
        )
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


class DynamicCheckpointingControllerCallback(TrainerCallback):
    """Runtime VRAM-budget-aware activation checkpointing relaxation for single-GPU SFT runs (no YAML edits).

    Measures Step 2 fully checkpointed (preserving exact OOM ceiling on fit probes and ``batch=max``), prices every
    physical layer accurately across loop passes via :class:`StepMemoryProbe`, relaxes as many layers as comfortably
    fit inside the device VRAM budget from Step 3 onward, falls back to non-reentrant op-level SAC or full
    checkpointing when headroom is tight, and dynamically re-tightens if a subsequent batch has more tokens or
    reserved memory crosses the safety ceiling.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        layer_passes_tuple: tuple[int, ...],
        total_device_bytes: int,
        ep_group_size: int = 1,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.num_layers = num_layers
        self.layer_passes = layer_passes_tuple if len(layer_passes_tuple) == num_layers else (1,) * num_layers
        self.total_device_bytes = total_device_bytes
        self.ep_group_size = ep_group_size
        self.reader = reader
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._reading: StepMemory | None = None
        self._budget_bytes: int = 0
        self._mask: tuple[bool, ...] | None = None
        self._pass_mask: tuple[tuple[bool, ...], ...] | None = None
        self._has_mixed_pass_ckpt: bool = False
        self._pass_aware: bool = any(p > 1 for p in self.layer_passes) and env_flag("HALO_PASS_AWARE_CKPT", True)
        self._full_attn_layers: frozenset[int] = frozenset()
        self._step2_predicted: int = 0
        self._step3_calibrated: bool = False
        self._measured_tokens: int = 0
        self._tightened_for_tokens: int = 0

    def on_batch_tokens(self, num_tokens: int, model) -> None:
        """Called before forward in training: track Step 2's token count and re-tighten before forward if a later
        micro-batch is larger (variable-length / unpacked datasets)."""
        if self._steps_begun == MEASURE_STEP:
            if num_tokens > self._measured_tokens:
                self._measured_tokens = num_tokens
            return
        if self._reading is None or (self._mask is None and self._pass_mask is None) or self._measured_tokens <= 0:
            return
        if num_tokens <= max(self._measured_tokens, self._tightened_for_tokens):
            return
        scale = num_tokens / self._measured_tokens
        scaled = replace(
            self._reading,
            layer_recompute_bytes=int(self._reading.layer_recompute_bytes * scale),
            per_layer_recompute_bytes=tuple(int(b * scale) for b in self._reading.per_layer_recompute_bytes),
            per_call_recompute_bytes=tuple(
                tuple(int(b * scale) for b in row) for row in self._reading.per_call_recompute_bytes
            ),
        )
        # Always revert any COAT or expert-replay relaxation when a micro-batch grows beyond the measured token count.
        set_runtime_compression_override(model, None)
        set_runtime_moe_expert_replay_override(None)
        if self._pass_mask is not None:
            new_pm, _ = resolve_pass_mask(
                scaled,
                self.num_layers,
                self._budget_bytes,
                passes_per_layer=self.layer_passes,
                full_attn_layers=self._full_attn_layers,
            )
            tightened_pm = tuple(
                tuple(old or new for old, new in zip(old_row, new_row, strict=True))
                for old_row, new_row in zip(self._pass_mask, new_pm, strict=True)
            )
            if tightened_pm != self._pass_mask:
                self._pass_mask = tightened_pm
                self._mask = tuple(any(row) for row in tightened_pm)
                self._has_mixed_pass_ckpt = any(any(row) and not all(row) for row in tightened_pm)
                apply_pass_checkpointing_mask(model, tightened_pm)
        elif self._mask is not None:
            new_mask, _ = resolve_layer_mask(
                scaled, self.num_layers, self._budget_bytes, passes_per_layer=self.layer_passes
            )
            # Monotonic tightening only: never relax further on an unexpectedly large micro-batch.
            tightened = tuple(old or new for old, new in zip(self._mask, new_mask, strict=True))
            if tightened != self._mask:
                self._mask = tightened
                apply_checkpointing_mask(model, tightened)
        self._tightened_for_tokens = num_tokens

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self._has_mixed_pass_ckpt and model is not None:
            reset_pass_checkpoint_counters(model)
        if self._reading is None and self._steps_begun == MEASURE_STEP and model is not None:
            # Refresh cached parameter/buffer/lazy-weight storage pointers after Step 1 populated lazy caches.
            invalidate_static_storage_ptrs(model)
            layers = plan_layers(model)
            if layers and all(layer.gradient_checkpointing for layer in layers):
                # Drop Step-1 warmup/compile fragmentation before resetting peak stats so reserved/peak reflects
                # steady-state Step 2 instead of Step 1's oversized caching-allocator segments.
                if self.reader is CUDA_MEMORY and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._probe = StepMemoryProbe(model, self.reader)
        elif (
            self._steps_begun == MEASURE_STEP + 1
            and self._reading is not None
            and not self._step3_calibrated
        ):
            # Reset peak stats before Step 3 (eager warmup of Step-2's relaxed plan) so on_step_end reads Step 3's
            # true steady-state allocated & reserved peak before Step-4 CUDA Graph capture.
            if self.reader is CUDA_MEMORY and torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.reader.reset_peak()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is not None:
            reading, self._probe = self._probe.close(), None
            if reading is None or model is None:
                return
            self._reading = reading
            self._full_attn_layers = full_attention_layer_indices(model)
            self._budget_bytes = dynamic_budget_bytes(reading, self.total_device_bytes, self.ep_group_size)
            if self._pass_aware:
                pass_mask, predicted = resolve_pass_mask(
                    reading,
                    self.num_layers,
                    self._budget_bytes,
                    passes_per_layer=self.layer_passes,
                    full_attn_layers=self._full_attn_layers,
                )
                self._pass_mask = pass_mask
                self._mask = tuple(any(row) for row in pass_mask)
                self._has_mixed_pass_ckpt = any(any(row) and not all(row) for row in pass_mask)
                ckpt_calls = apply_pass_checkpointing_mask(model, pass_mask)
                any_ckpt = ckpt_calls > 0
                all_ckpt = all(all(row) for row in pass_mask)
            else:
                mask, predicted = resolve_layer_mask(
                    reading, self.num_layers, self._budget_bytes, passes_per_layer=self.layer_passes
                )
                self._mask = mask
                apply_checkpointing_mask(model, mask)
                ckpt_calls = sum(p for flag, p in zip(mask, self.layer_passes, strict=True) if flag)
                any_ckpt = any(mask)
                all_ckpt = all(mask)
            self._step2_predicted = predicted

            sac_layers = 0
            compress_mode = resolve_compression_mode(self._measured_tokens) if self._measured_tokens > 0 else None
            runtime_comp_override = resolve_runtime_compression_override(
                reading,
                self._budget_bytes,
                predicted,
                any_ckpt=any_ckpt,
                compress_mode=compress_mode,
                passes_per_layer=self.layer_passes,
                total_device_bytes=self.total_device_bytes if self.ep_group_size <= 1 else None,
            )
            if runtime_comp_override is not None:
                set_runtime_compression_override(model, runtime_comp_override)
            elif all_ckpt:
                # Tight regime: only enable TorchTitan op-level SAC on non-reentrant layers when ample headroom exists.
                total_act = sum(reading.per_layer_recompute_bytes) or (
                    reading.layer_recompute_bytes * sum(self.layer_passes)
                )
                headroom = self._budget_bytes - reading.backward_peak
                if headroom >= int(0.35 * total_act):
                    sac_layers = apply_op_sac_to_layers(plan_layers(model))
            if is_global_main_process():
                gib = 2**30
                ckpt_layers = sum(self._mask) if self._mask is not None else 0
                total_calls = sum(self.layer_passes)
                sac_note = f", op-level SAC on {sac_layers} layers" if sac_layers else ""
                eff_comp = runtime_comp_override if runtime_comp_override is not None else compress_mode
                if isinstance(eff_comp, str) and eff_comp.startswith("bf16_skip:") and eff_comp[10:].isdigit():
                    eff_comp_display = f"bf16_skip({int(eff_comp[10:]) / gib:.2f}GiB)"
                else:
                    eff_comp_display = eff_comp
                comp_note = f", act_compress={eff_comp_display}" if eff_comp_display else ""
                coat_note = (
                    f", coat_saved=({reading.coat_bf16_saved_bytes / gib:.2f}B/{reading.coat_fp32_saved_bytes / gib:.2f}F GiB)"
                    if (reading.coat_bf16_saved_bytes > 0 or reading.coat_fp32_saved_bytes > 0)
                    else ""
                )
                pass_note = ""
                if self._pass_mask is not None and any_ckpt and not all_ckpt:
                    max_p = max(self.layer_passes)
                    per_p = [
                        f"P{p}={sum(1 for row in self._pass_mask if len(row) > 1 and p < len(row) and row[p])}/"
                        f"{sum(1 for row in self._pass_mask if len(row) > 1 and p < len(row))}"
                        for p in range(max_p)
                    ]
                    pass_note = f", pass-aware {' '.join(per_p)}"
                logger.info(
                    f"Dynamic checkpointing at step {state.global_step}: checkpointing {ckpt_calls}/{total_calls} "
                    f"effective layer calls ({ckpt_layers}/{self.num_layers} physical layers"
                    f"{pass_note}{sac_note}{comp_note}{coat_note}), "
                    f"predicted peak {predicted / gib:.2f} GiB vs {self._budget_bytes / gib:.2f} GiB budget "
                    f"(measured full-ckpt peak {reading.peak / gib:.2f} GiB, reserved {reading.reserved_peak / gib:.2f} GiB)."
                )
            return

        # Step-3 closed-loop calibration (runs once before Step-4 CUDA Graph capture): corrects Step-2's reentrant
        # recompute over-prediction using measured Step-3 allocated & reserved peaks, unlocking spare VRAM via
        # global-first uncheckpointing (tight regimes) or joint expert_replay=False / COAT "off" Pareto relaxation.
        if model is None or (self._mask is None and self._pass_mask is None):
            return
        active_override = getattr(model, "_halo_act_compress_override", None)
        replay_override = get_runtime_moe_expert_replay_override()
        any_currently_ckpt = (
            any(any(row) for row in self._pass_mask) if self._pass_mask is not None else any(self._mask or ())
        )
        all_currently_ckpt = (
            all(all(row) for row in self._pass_mask) if self._pass_mask is not None else all(self._mask or ())
        )
        reserved_peak = self.reader.reserved_peak()
        ceiling = int(self.total_device_bytes * _RUNTIME_TIGHTEN_RESERVED_FRACTION)

        if (
            self._steps_begun == MEASURE_STEP + 1
            and not self._step3_calibrated
            and self._reading is not None
            and self.ep_group_size <= 1
            and reserved_peak <= ceiling
        ):
            self._step3_calibrated = True
            step3_alloc = self.reader.peak()
            gib = 2**30
            if any_currently_ckpt and self._pass_mask is not None:
                scale = calibrate_step3_activation_scale(
                    full_ckpt_peak=self._reading.peak,
                    step2_predicted_peak=self._step2_predicted,
                    step3_actual_alloc_peak=step3_alloc,
                )
                if scale < 1.0:
                    step3_gap = max(reserved_peak - step3_alloc, 0)
                    step3_reading = replace(self._reading, reserved_peak=self._reading.peak + step3_gap)
                    step3_budget = dynamic_budget_bytes(step3_reading, self.total_device_bytes, self.ep_group_size)
                    new_pm, new_pred = resolve_pass_mask(
                        self._reading,
                        self.num_layers,
                        step3_budget,
                        passes_per_layer=self.layer_passes,
                        full_attn_layers=self._full_attn_layers,
                        scale=scale,
                    )
                    old_calls = sum(sum(row) for row in self._pass_mask)
                    new_calls = sum(sum(row) for row in new_pm)
                    if new_calls < old_calls:
                        self._budget_bytes = step3_budget
                        self._pass_mask = new_pm
                        self._mask = tuple(any(row) for row in new_pm)
                        self._has_mixed_pass_ckpt = any(any(row) and not all(row) for row in new_pm)
                        apply_pass_checkpointing_mask(model, new_pm)
                        if is_global_main_process():
                            logger.info(
                                f"Step-3 closed-loop calibration (scale={scale:.3f}, actual "
                                f"{step3_alloc / gib:.2f}/{reserved_peak / gib:.2f} GiB): relaxed checkpointing "
                                f"{old_calls}->{new_calls}/{sum(self.layer_passes)} calls "
                                f"(pred {new_pred / gib:.2f} vs {step3_budget / gib:.2f} GiB budget)."
                            )
                        return
            elif not any_currently_ckpt:
                compress_mode = (
                    resolve_compression_mode(self._measured_tokens) if self._measured_tokens > 0 else None
                )
                replay_active = (
                    should_use_moe_expert_replay(self._measured_tokens) if self._measured_tokens > 0 else False
                )
                new_replay_ov, new_comp_ov = resolve_step3_zero_ckpt_pareto(
                    self._reading,
                    step3_reserved_peak=reserved_peak,
                    total_device_bytes=self.total_device_bytes,
                    current_comp_override=active_override,
                    compress_mode=compress_mode,
                    num_tokens=self._measured_tokens,
                    total_calls=sum(self.layer_passes),
                    replay_active=replay_active,
                    replay_auto=moe_expert_replay_is_auto(),
                )
                changed = False
                if new_replay_ov is False and replay_override is not False:
                    set_runtime_moe_expert_replay_override(False)
                    changed = True
                if new_comp_ov != active_override:
                    set_runtime_compression_override(model, new_comp_ov)
                    changed = True
                if changed:
                    if is_global_main_process():
                        logger.info(
                            f"Step-3 Pareto calibration (actual {step3_alloc / gib:.2f}/{reserved_peak / gib:.2f} GiB): "
                            f"expert_replay_override={new_replay_ov}, act_compress={new_comp_ov!r}."
                        )
                    return

        # Runtime safety guard on steps 3+: if reserved memory approaches device capacity, first revert any
        # relaxed COAT override (off / fp32_only / bf16_skip:<bytes>) back to full COAT, next re-enable
        # expert_replay if relaxed, and finally tighten checkpointing if still above ceiling.
        if (not all_currently_ckpt or active_override is not None or replay_override is False) and (
            reserved_peak > ceiling
        ):
            if active_override is not None:
                set_runtime_compression_override(model, None)
                if is_global_main_process():
                    gib = 2**30
                    logger.warning(
                        f"Dynamic checkpointing step {state.global_step} "
                        f"(reserved {reserved_peak / gib:.2f} GiB > {ceiling / gib:.2f} GiB): "
                        f"reverting act_compress override {active_override!r} -> full COAT."
                    )
                return
            if replay_override is False:
                set_runtime_moe_expert_replay_override(None)
                if is_global_main_process():
                    gib = 2**30
                    logger.warning(
                        f"Dynamic checkpointing step {state.global_step} "
                        f"(reserved {reserved_peak / gib:.2f} GiB > {ceiling / gib:.2f} GiB): "
                        f"re-enabling MoE expert_replay."
                    )
                return
            if self._pass_mask is not None:
                unckpt_calls: list[tuple[int, int, int]] = []
                per_call = self._reading.per_call_recompute_bytes if self._reading is not None else ()
                for i, row in enumerate(self._pass_mask):
                    for p, flag in enumerate(row):
                        if not flag:
                            cost = (
                                per_call[i][p]
                                if len(per_call) == self.num_layers and p < len(per_call[i])
                                else (p + 1)
                            )
                            unckpt_calls.append((-cost, -p, i))
                unckpt_calls.sort()
                updated_pm = [list(row) for row in self._pass_mask]
                for _, neg_p, idx in unckpt_calls[: max(3, len(unckpt_calls) // 4)]:
                    updated_pm[idx][-neg_p] = True
                self._pass_mask = tuple(tuple(row) for row in updated_pm)
                self._mask = tuple(any(row) for row in self._pass_mask)
                self._has_mixed_pass_ckpt = any(any(row) and not all(row) for row in self._pass_mask)
                ckpt_calls = apply_pass_checkpointing_mask(model, self._pass_mask)
                if is_global_main_process():
                    gib = 2**30
                    logger.warning(
                        f"Dynamic checkpointing tightened at step {state.global_step} "
                        f"(reserved {reserved_peak / gib:.2f} GiB > {ceiling / gib:.2f} GiB): "
                        f"now checkpointing {ckpt_calls}/{sum(self.layer_passes)} effective calls."
                    )
            elif self._mask is not None:
                unckpt = [i for i, flag in enumerate(self._mask) if not flag]
                costs = (
                    self._reading.per_layer_recompute_bytes
                    if self._reading and len(self._reading.per_layer_recompute_bytes) == self.num_layers
                    else tuple(self.layer_passes)
                )
                unckpt.sort(key=lambda i: (-costs[i], i))
                updated = list(self._mask)
                for idx in unckpt[: max(2, len(unckpt) // 4)]:
                    updated[idx] = True
                self._mask = tuple(updated)
                apply_checkpointing_mask(model, self._mask)
                if is_global_main_process():
                    gib = 2**30
                    logger.warning(
                        f"Dynamic checkpointing tightened at step {state.global_step} "
                        f"(reserved {reserved_peak / gib:.2f} GiB > {ceiling / gib:.2f} GiB): "
                        f"now checkpointing {sum(self._mask)}/{self.num_layers} layers."
                    )

    def on_train_end(self, args, state, control, model=None, **kwargs):
        set_runtime_moe_expert_replay_override(None)


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)
