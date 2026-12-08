"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
refine at step 3 from deterministic allocated peak with a reserved-peak veto, and record the plan in ``output_dir``."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import (
    coat_actcomp_mode,
    coat_lazy_norm_enabled,
    gradient_checkpointing_plan_auto,
    gradient_checkpointing_step3_refine,
    muse_stream_wt_pcie_mode,
)
from halo.hardware import detect_gpu_model
from halo.kernels.coat_actcomp import (
    get_lazy_centered_norm_hit_count,
    should_enable_coat_actcomp,
    warm_coat_actcomp_kernels,
)
from halo.kernels.sm120_dense_lowp import activate_sm120_wt_pcie_streaming
from halo.kernels.sm120_wt_stream import is_sm120_wt_streaming_active, should_enable_sm120_wt_streaming
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    InvocationCheckpointingPlan,
    PlanContext,
    StepMemory,
    adjust_step_memory_for_freed_static_bytes,
    apply_checkpointing_policy,
    apply_invocation_plan,
    candidate_policies,
    fingerprint_mismatches,
    full_attention_layer_indices,
    invocation_recompute_floor,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    refusal_reasons,
    reject_unplannable_run,
    resolve_invocation_plan,
    resolve_layer_passes,
    resolve_policy,
    resolve_step3_refinement,
    scale_allocated_peak_for_tokens,
    scale_step_memory_for_tokens,
)
from halo.models.introspection.loops import is_looped
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, has_process_group, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]
    reserved: Callable[[], int] | None = None


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return max((total - free) - torch.cuda.memory_reserved(), 0)


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
    torch.cuda.memory_reserved,
)


def _uses_invocation_plan(context: PlanContext) -> bool:
    """Looped decoders and unpacked runs resolve per-invocation schedules; packed non-looped runs keep the coarse
    ``every_n_layers`` policy ladder."""
    return bool(context.layer_passes) and (
        context.looped_layers or any(count > 1 for count in context.layer_passes) or not context.packed_rows
    )


def _infer_batch_tokens(args: tuple, kwargs: dict[str, Any]) -> int:
    for candidate in (kwargs.get("input_ids"), kwargs.get("inputs_embeds"), args[0] if args else None):
        if isinstance(candidate, torch.Tensor) and candidate.ndim >= 2:
            return int(candidate.shape[0] * candidate.shape[1])
    return 0


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self.static_bytes = reader.allocated()
        self.measured_tokens: int | None = None
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = args[0].untyped_storage().nbytes()
                if args[0].ndim >= 2:
                    tokens = int(args[0].shape[0] * args[0].shape[1])
                    self.measured_tokens = max(self.measured_tokens or 0, tokens)
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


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


def restore_invocation_recompute_floor(output_dir: str, fingerprint: dict, total_invocations: int) -> int:
    """COLLECTIVE: minimum checkpointed invocations enforced by an unfinished per-invocation plan record in
    ``output_dir``. Each rank reads its own node's copy and the world takes the highest floor."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: invocation_recompute_floor(record, fingerprint, total_invocations))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least {world_floor}/{total_invocations} "
                f"invocations. Delete the file on every node to plan without that floor."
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
    passes = resolve_layer_passes(model)
    max_length = getattr(training_config, "max_length", None)
    batch_size = getattr(training_config, "per_device_train_batch_size", None)
    max_tokens = (
        batch_size * max_length
        if isinstance(max_length, int) and max_length > 0 and isinstance(batch_size, int) and batch_size > 0
        else None
    )
    return PlanContext(
        num_layers=len(passes),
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
        max_tokens_per_micro_batch=max_tokens,
        attn_implementation=str(getattr(model.config, "_attn_implementation", "") or ""),
        preserve_rng_state=bool(gc_kwargs.get("preserve_rng_state", True)),
        world_size=parallelism_config.world_size,
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    fingerprint = {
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
    passes = resolve_layer_passes(model)
    if any(count > 1 for count in passes):
        fingerprint["layer_passes"] = list(passes)
    return fingerprint


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure step :data:`MEASURE_STEP` fully checkpointed, apply a budget-fit selective checkpointing + COAT plan,
    and optionally run one closed-loop Step-3 refinement sized from deterministic allocated peak with a reserved-peak
    safety veto. The record is written unfinished and train end marks it finished."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
        allow_coat_actcomp: bool = False,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.allow_coat_actcomp = allow_coat_actcomp
        self.coat_actcomp_active: bool = allow_coat_actcomp and coat_actcomp_mode() == "on"
        self.plan: GradientCheckpointingPlan | None = None
        self.invocation_plan: InvocationCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._step2_effective_step: StepMemory | None = None
        self._step2_uncompressed_recompute: int | None = None
        self._step2_wt_stream_freed_bytes: int = 0
        self._full_attn_layers: frozenset[int] = frozenset()
        self._awaiting_step3_refine = False
        self._step3_active = False
        self._step3_static_bytes = 0
        self._step3_baseline_reserve_gap = 0
        self._step3_backward_peak: int | None = None
        self._step3_measured_tokens = 0
        self._step3_lazy_norm_hits_start = 0
        self._step3_token_hook: Any = None

    @property
    def is_settled(self) -> bool:
        """Whether Step-2 planning and any scheduled Step-3 refinement have finished mutating checkpointing or COAT."""
        return (
            getattr(self, "plan", None) is not None
            and not getattr(self, "_awaiting_step3_refine", False)
            and not getattr(self, "_step3_active", False)
        )

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.coat_actcomp_active and torch.cuda.is_available():
            warm_coat_actcomp_kernels(torch.device("cuda", torch.cuda.current_device()))

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)
            return
        if self._awaiting_step3_refine:
            self._awaiting_step3_refine = False
            self._step3_active = True
            self._step3_static_bytes = self.reader.allocated()
            self._step3_baseline_reserve_gap = (
                max(self.reader.reserved() - self._step3_static_bytes, 0)
                if self._step2_wt_stream_freed_bytes > 0 and self.reader.reserved is not None
                else 0
            )
            self._step3_backward_peak = None
            self._step3_measured_tokens = 0
            self._step3_lazy_norm_hits_start = get_lazy_centered_norm_hit_count()
            self._install_step3_token_hook(model)
            self.reader.reset_peak()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()
        elif self._step3_active:
            self._step3_backward_peak = self.reader.peak()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._step3_active:
            self._step3_active = False
            self._remove_step3_token_hook()
            self._run_step3_refinement(args, state, model)
            return
        if self._probe is None:
            return
        probe = self._probe
        reading, self._probe = probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        if _uses_invocation_plan(self.context):
            self._apply_invocation_step_plan(args, state, model, world, probe)
        else:
            self._apply_layer_step_plan(args, state, model, world)

    def on_train_end(self, args, state, control, **kwargs):
        self._remove_step3_token_hook()
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))

    def _install_step3_token_hook(self, model) -> None:
        self._remove_step3_token_hook()
        if not isinstance(model, torch.nn.Module):
            return
        backbone = backbone_with_layers(base_transformers_model(model))
        if backbone is None:
            return

        def _capture_tokens(_module, hook_args, hook_kwargs) -> None:
            if not in_backward_pass():
                tokens = _infer_batch_tokens(hook_args, hook_kwargs)
                if tokens > self._step3_measured_tokens:
                    self._step3_measured_tokens = tokens

        self._step3_token_hook = backbone.register_forward_pre_hook(_capture_tokens, with_kwargs=True)

    def _remove_step3_token_hook(self) -> None:
        if self._step3_token_hook is not None:
            self._step3_token_hook.remove()
            self._step3_token_hook = None

    def _maybe_activate_wt_pcie_streaming(
        self, model, *, need_ckpt: int, predicted_peak_bytes: int, budget_bytes: int
    ) -> int:
        if (
            not isinstance(model, torch.nn.Module)
            or self.context.world_size != 1
            or get_global_world_size() != 1
            or self.context.looped_layers
            or self.context.pp_size > 1
            or self.context.torch_compile
            or is_sm120_wt_streaming_active(model)
        ):
            return 0
        if not should_enable_sm120_wt_streaming(
            muse_stream_wt_pcie_mode(),
            need_ckpt=need_ckpt,
            predicted_peak_bytes=predicted_peak_bytes,
            budget_bytes=budget_bytes,
        ):
            return 0
        return activate_sm120_wt_pcie_streaming(model)

    def _apply_layer_step_plan(self, args, state, model, world: StepMemory) -> None:
        effective_world = world
        budget = plan_budget_bytes(
            effective_world,
            self.total_device_bytes,
            self.context.ep_group_size,
            world_size=self.context.world_size,
        )
        every_n, predicted = resolve_policy(effective_world, self.context.num_layers, budget, self.floor_index)
        wt_saved = self._maybe_activate_wt_pcie_streaming(
            model,
            need_ckpt=0 if every_n == CHECKPOINTING_OFF else (self.context.num_layers + every_n - 1) // every_n,
            predicted_peak_bytes=predicted,
            budget_bytes=budget,
        )
        if wt_saved > 0:
            effective_world = adjust_step_memory_for_freed_static_bytes(effective_world, wt_saved)
            budget = plan_budget_bytes(
                effective_world,
                self.total_device_bytes,
                self.context.ep_group_size,
                world_size=self.context.world_size,
            )
            every_n, predicted = resolve_policy(effective_world, self.context.num_layers, budget, self.floor_index)
        if self.allow_coat_actcomp and not self.coat_actcomp_active:
            need_ckpt = 0 if every_n == CHECKPOINTING_OFF else 1
            if should_enable_coat_actcomp(
                coat_actcomp_mode(),
                need_ckpt=need_ckpt,
                predicted_peak_bytes=predicted,
                budget_bytes=budget,
            ):
                # Cap Step-2 relaxation at the measured uncompressed budget until COAT savings are measured live.
                self.coat_actcomp_active = True
                if torch.cuda.is_available():
                    warm_coat_actcomp_kernels(torch.device("cuda", torch.cuda.current_device()))
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gb = 1e9
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            wt_note = f", PCIe W^T stream=ON (-{wt_saved / gb:.2f} GB)" if wt_saved > 0 else ""
            coat_note = ", COAT FP8 actcomp=ON" if self.coat_actcomp_active else ""
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}"
                f"{wt_note}{coat_note}), predicted peak {predicted / gb:.2f} GB allocated against a "
                f"{budget / gb:.2f} GB budget (fully checkpointed: peak {world.peak / gb:.2f} GB, reserved "
                f"{world.reserved_peak / gb:.2f} GB, one layer's activations "
                f"{world.layer_recompute_bytes / gb:.3f} GB)."
            )

    def _apply_invocation_step_plan(self, args, state, model, world: StepMemory, probe: StepMemoryProbe) -> None:
        budget_step = world
        if not self.context.packed_rows and self.context.max_tokens_per_micro_batch is not None:
            world_measured_tokens, world_static_bytes = rank_min([probe.measured_tokens or 0, probe.static_bytes])
            if world_measured_tokens > 0:
                budget_step = scale_step_memory_for_tokens(
                    world,
                    measured_tokens=world_measured_tokens,
                    max_tokens=self.context.max_tokens_per_micro_batch,
                    static_bytes=world_static_bytes,
                )
        budget = plan_budget_bytes(
            budget_step,
            self.total_device_bytes,
            self.context.ep_group_size,
            packed_rows=self.context.packed_rows,
            world_size=self.context.world_size,
        )
        full_attn = full_attention_layer_indices(model)
        inv_plan = resolve_invocation_plan(
            budget_step,
            self.context.layer_passes,
            budget,
            min_checkpointed_invocations=self.floor_index,
            full_attn_layers=full_attn,
        )
        wt_saved = self._maybe_activate_wt_pcie_streaming(
            model,
            need_ckpt=inv_plan.checkpointed_invocations,
            predicted_peak_bytes=inv_plan.predicted_peak_bytes,
            budget_bytes=budget,
        )
        if wt_saved > 0:
            budget_step = adjust_step_memory_for_freed_static_bytes(budget_step, wt_saved)
            budget = plan_budget_bytes(
                budget_step,
                self.total_device_bytes,
                self.context.ep_group_size,
                packed_rows=self.context.packed_rows,
                world_size=self.context.world_size,
            )
            inv_plan = resolve_invocation_plan(
                budget_step,
                self.context.layer_passes,
                budget,
                min_checkpointed_invocations=self.floor_index,
                full_attn_layers=full_attn,
            )
        effective_step = budget_step
        uncompressed_recompute = None if self.coat_actcomp_active else budget_step.layer_recompute_bytes
        if (
            self.allow_coat_actcomp
            and not self.coat_actcomp_active
            and should_enable_coat_actcomp(
                coat_actcomp_mode(),
                need_ckpt=inv_plan.checkpointed_invocations,
                predicted_peak_bytes=inv_plan.predicted_peak_bytes,
                budget_bytes=budget,
            )
        ):
            # Cap Step-2 relaxation at the measured uncompressed budget; Step 3 measures actual COAT savings before
            # uncheckpointing additional layers.
            self.coat_actcomp_active = True
            if torch.cuda.is_available():
                warm_coat_actcomp_kernels(torch.device("cuda", torch.cuda.current_device()))
        summary_every_n = CHECKPOINTING_OFF if inv_plan.checkpointed_invocations == 0 else 1
        self.plan = GradientCheckpointingPlan(
            every_n_layers=summary_every_n,
            fingerprint=self.context.fingerprint,
            checkpointed_invocations=inv_plan.checkpointed_invocations,
        )
        self.invocation_plan = inv_plan
        self._step2_effective_step = effective_step
        self._step2_uncompressed_recompute = uncompressed_recompute
        self._step2_wt_stream_freed_bytes = wt_saved
        self._full_attn_layers = full_attn
        agree_plan(self.plan)
        apply_invocation_plan(model, inv_plan)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        self._awaiting_step3_refine = gradient_checkpointing_step3_refine() and (
            inv_plan.checkpointed_invocations > self.floor_index
            or inv_plan.skipped_invocations > 0
            or self.coat_actcomp_active
        )
        if is_global_main_process():
            gb = 1e9
            floor = f", floored at {self.floor_index}/{inv_plan.total_invocations}" if self.floor_index else ""
            wt_note = f", PCIe W^T stream=ON (-{wt_saved / gb:.2f} GB)" if wt_saved > 0 else ""
            coat_note = ", COAT FP8 actcomp=ON" if self.coat_actcomp_active else ""
            full_note = f", {len(full_attn)} full-attn prioritized" if full_attn else ""
            logger.info(
                f"Checkpointing plan at step {state.global_step}: {inv_plan.checkpointed_invocations}/"
                f"{inv_plan.total_invocations} invocations checkpointed ({inv_plan.skipped_invocations} skipped"
                f"{floor}{wt_note}{coat_note}{full_note}), predicted peak {inv_plan.predicted_peak_bytes / gb:.2f} GB "
                f"allocated against a {budget / gb:.2f} GB budget (fully checkpointed: peak {world.peak / gb:.2f} GB, "
                f"reserved {world.reserved_peak / gb:.2f} GB, one invocation's activations "
                f"{world.layer_recompute_bytes / gb:.3f} GB)."
            )

    def _run_step3_refinement(self, args, state, model) -> None:
        if self._step2_effective_step is None or self.invocation_plan is None:
            return
        has_bwd_mark = self._step3_backward_peak is not None
        raw_bwd = self._step3_backward_peak if has_bwd_mark else 0
        raw_alloc, world_bwd, step3_reserved, step3_non_torch = rank_max(
            [self.reader.peak(), raw_bwd, self.reader.reserved_peak(), self.reader.non_torch()]
        )
        local_lazy_norm_coat = (
            self.coat_actcomp_active
            and coat_lazy_norm_enabled()
            and get_lazy_centered_norm_hit_count() > self._step3_lazy_norm_hits_start
        )
        world_has_bwd_i, world_lazy_norm_i = rank_min([int(has_bwd_mark), int(local_lazy_norm_coat)])
        world_has_bwd = bool(world_has_bwd_i)
        world_lazy_norm_coat = bool(world_lazy_norm_i)
        scaled_alloc = raw_alloc
        scaled_bwd: int | None = world_bwd if world_has_bwd else None
        if not self.context.packed_rows and self.context.max_tokens_per_micro_batch is not None:
            world_tokens, world_static = rank_min([self._step3_measured_tokens, self._step3_static_bytes])
            if world_tokens <= 0:
                # Without a token observation on unpacked rows, block relaxation by pricing above ceiling while still
                # letting the independent reserved-peak emergency tighten guard act if needed.
                scaled_alloc = self.total_device_bytes
                scaled_bwd = self.total_device_bytes if world_has_bwd else None
            else:
                scaled_alloc = scale_allocated_peak_for_tokens(
                    raw_alloc,
                    measured_tokens=world_tokens,
                    max_tokens=self.context.max_tokens_per_micro_batch,
                    static_bytes=world_static,
                )
                if world_has_bwd:
                    scaled_bwd = scale_allocated_peak_for_tokens(
                        world_bwd,
                        measured_tokens=world_tokens,
                        max_tokens=self.context.max_tokens_per_micro_batch,
                        static_bytes=world_static,
                    )
        result = resolve_step3_refinement(
            self._step2_effective_step,
            self.invocation_plan,
            step3_allocated_peak=scaled_alloc,
            step3_reserved_peak=step3_reserved,
            total_device_bytes=self.total_device_bytes,
            non_torch_bytes=step3_non_torch,
            ep_group_size=self.context.ep_group_size,
            packed_rows=self.context.packed_rows,
            world_size=self.context.world_size,
            min_checkpointed_invocations=self.floor_index,
            full_attn_layers=self._full_attn_layers,
            coat_active=self.coat_actcomp_active,
            coat_mode=coat_actcomp_mode(),
            uncompressed_layer_recompute_bytes=self._step2_uncompressed_recompute,
            raw_step3_allocated_peak=raw_alloc,
            step3_backward_peak=scaled_bwd,
            baseline_reserve_gap_bytes=self._step3_baseline_reserve_gap,
            lazy_norm_coat_active=world_lazy_norm_coat,
        )
        if result.action in ("keep", "veto"):
            if result.action == "veto" and is_global_main_process():
                gb = 1e9
                logger.info(
                    f"Step-3 refinement vetoed at step {state.global_step} "
                    f"(allocated {raw_alloc / gb:.2f} GB, reserved {step3_reserved / gb:.2f} GB): "
                    f"keeping {self.invocation_plan.checkpointed_invocations}/{self.invocation_plan.total_invocations} "
                    f"checkpointed."
                )
            return
        old_ckpt = self.invocation_plan.checkpointed_invocations
        old_checkpoints = self.invocation_plan.invocation_checkpoints
        self.invocation_plan = result.plan
        if result.disable_coat:
            self.coat_actcomp_active = False
        summary_every_n = CHECKPOINTING_OFF if result.plan.checkpointed_invocations == 0 else 1
        self.plan = GradientCheckpointingPlan(
            every_n_layers=summary_every_n,
            fingerprint=self.context.fingerprint,
            checkpointed_invocations=result.plan.checkpointed_invocations,
        )
        agree_plan(self.plan)
        if result.action in ("relax", "tighten") or result.plan.invocation_checkpoints != old_checkpoints:
            apply_invocation_plan(model, result.plan)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gb = 1e9
            logger.info(
                f"Step-3 refinement ({result.action}, scale={result.scale:.3f}) at step {state.global_step}: "
                f"{old_ckpt}->{result.plan.checkpointed_invocations}/{result.plan.total_invocations} invocations "
                f"checkpointed, COAT={'ON' if self.coat_actcomp_active else 'OFF'} "
                f"(allocated {raw_alloc / gb:.2f} GB, reserved {step3_reserved / gb:.2f} GB, "
                f"budget {result.allocated_budget_bytes / gb:.2f} GB)."
            )


def is_coat_actcomp_active(trainer: Any) -> bool:
    """Whether COAT FP8 saved-activation compression is active for ``trainer``'s current step.

    ``off`` returns False, ``on`` returns True when the trainer declares ``SUPPORTS_COAT_ACTCOMP``, and ``auto``
    returns True only while a :class:`GradientCheckpointingPlanCallback` on ``trainer`` has activated COAT.
    """
    if not getattr(type(trainer), "SUPPORTS_COAT_ACTCOMP", False):
        return False
    mode = coat_actcomp_mode()
    if mode == "off":
        return False
    if mode == "on":
        return True
    handler = getattr(trainer, "callback_handler", None)
    callbacks = getattr(handler, "callbacks", ()) if handler is not None else ()
    return any(
        isinstance(callback, GradientCheckpointingPlanCallback) and getattr(callback, "coat_actcomp_active", False)
        for callback in callbacks
    )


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
    if _uses_invocation_plan(context):
        floor_index = restore_invocation_recompute_floor(
            training_config.output_dir, fingerprint, sum(context.layer_passes)
        )
    else:
        floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    allow_coat = bool(getattr(trainer_cls, "SUPPORTS_COAT_ACTCOMP", False)) and coat_actcomp_mode() != "off"
    return GradientCheckpointingPlanCallback(
        context,
        total_device_bytes=total_device_bytes,
        floor_index=floor_index,
        allow_coat_actcomp=allow_coat,
    )


def maybe_build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback | None:
    """COLLECTIVE when CUDA and a process group are active: build the planner callback implicitly for eligible CUDA
    SFT runs when ``HALO_GRADIENT_CHECKPOINTING_PLAN`` is enabled, returning ``None`` quietly on ineligible runs."""
    if not torch.cuda.is_available() or not isinstance(model, torch.nn.Module):
        return None
    eligible = (
        gradient_checkpointing_plan_auto()
        and bool(getattr(training_config, "gradient_checkpointing", False))
        and getattr(trainer_cls, "LOSS_READS_LOGITS", None) is False
    )
    if eligible:
        context = build_plan_context(
            training_config,
            model,
            parallelism_config,
            trainer_cls,
            packed_rows=packed_rows,
            multimodal_rows=multimodal_rows,
        )
        eligible = not refusal_reasons(context)
    if has_process_group():
        eligible = bool(rank_min([int(eligible)])[0])
    if not eligible:
        return None
    return build_gradient_checkpointing_plan_callback(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
