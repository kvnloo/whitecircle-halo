"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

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
from halo.env import coat_actcomp_mode, gradient_checkpointing_plan_auto, skip_checkpoint_attention_recompute
from halo.hardware import detect_gpu_model
from halo.kernels.coat_actcomp import (
    coat_compressed_layer_bytes,
    should_enable_coat_actcomp,
    warm_coat_actcomp_kernels,
)
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    SELECTIVE_SDPA_MIN_SEQUENCE_LENGTH,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    apply_invocation_plan,
    apply_selective_sdpa_checkpointing,
    candidate_policies,
    fingerprint_mismatches,
    invocation_recompute_floor,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    refusal_reasons,
    reject_unplannable_run,
    resolve_invocation_plan,
    resolve_layer_passes,
    resolve_policy,
    resolve_selective_sdpa_layer_limit,
    scale_step_memory_for_tokens,
    selective_sdpa_checkpoint_layers,
    selective_sdpa_layer_bytes,
)
from halo.models.introspection.loops import is_looped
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


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


def _uses_invocation_plan(context: PlanContext) -> bool:
    """Looped decoders and unpacked runs resolve per-invocation schedules; packed non-looped runs keep the coarse
    ``every_n_layers`` policy ladder."""
    return bool(context.layer_passes) and (
        context.looped_layers or any(count > 1 for count in context.layer_passes) or not context.packed_rows
    )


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
        allow_coat_actcomp: bool = False,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.allow_coat_actcomp = allow_coat_actcomp
        self.coat_actcomp_active: bool = allow_coat_actcomp and coat_actcomp_mode() == "on"
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._pending_sdpa_plan: GradientCheckpointingPlan | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self._pending_sdpa_plan is not None or (self.plan is None and self._steps_begun == MEASURE_STEP):
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        probe = self._probe
        reading, self._probe = probe.close(), None
        if self._pending_sdpa_plan is not None:
            self.plan, self._pending_sdpa_plan = self._pending_sdpa_plan, None
            if reading is not None and probe.measured_tokens:
                self._apply_selective_sdpa(model, reading, probe.measured_tokens, probe.static_bytes)
            return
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
        if self._can_measure_selective_sdpa(model):
            # Keep CUDA Graph capture pending while measuring the chosen checkpoint layout.
            self._pending_sdpa_plan, self.plan = self.plan, None

    def _can_measure_selective_sdpa(self, model) -> bool:
        fingerprint = self.context.fingerprint
        return (
            self.context.world_size == 1
            and not self.floor_index
            and fingerprint.get("model_type") == "qwen3"
            and self.context.attn_implementation == "sdpa"
            and (fingerprint.get("max_length") or 0) >= SELECTIVE_SDPA_MIN_SEQUENCE_LENGTH
            and bool(fingerprint.get("per_device_train_batch_size"))
            and skip_checkpoint_attention_recompute()
            and base_transformers_model(model).config.attention_dropout == 0
            and bool(selective_sdpa_checkpoint_layers(model))
        )

    def _apply_selective_sdpa(self, model, step: StepMemory, measured_tokens: int, static_bytes: int) -> None:
        fingerprint = self.context.fingerprint
        seq_len, batch_size = fingerprint["max_length"], fingerprint["per_device_train_batch_size"]
        step = scale_step_memory_for_tokens(
            step, measured_tokens=measured_tokens, max_tokens=batch_size * seq_len, static_bytes=static_bytes
        )
        budget = plan_budget_bytes(
            step,
            self.total_device_bytes,
            self.context.ep_group_size,
            packed_rows=self.context.packed_rows,
            world_size=self.context.world_size,
        )
        config = base_transformers_model(model).config
        per_layer = selective_sdpa_layer_bytes(
            batch_size=batch_size,
            seq_len=seq_len,
            heads=config.num_attention_heads,
            head_dim=config.head_dim,
            hidden_size=config.hidden_size,
            coat=self.coat_actcomp_active,
        )
        layers = selective_sdpa_checkpoint_layers(model)
        limit = resolve_selective_sdpa_layer_limit(
            step,
            layers=len(layers),
            per_layer_bytes=per_layer,
            budget_bytes=budget,
            total_device_bytes=self.total_device_bytes,
        )
        if limit:
            apply_selective_sdpa_checkpointing(layers[:limit], max_batch_size=batch_size, max_length=seq_len)
        if is_global_main_process():
            logger.info(f"Selective SDPA checkpointing: {limit}/{len(layers)} layers ({per_layer / 1e9:.3f} GB each).")

    def _apply_layer_step_plan(self, args, state, model, world: StepMemory) -> None:
        budget = plan_budget_bytes(
            world,
            self.total_device_bytes,
            self.context.ep_group_size,
            world_size=self.context.world_size,
        )
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        if self.allow_coat_actcomp and not self.coat_actcomp_active:
            need_ckpt = 0 if every_n == CHECKPOINTING_OFF else 1
            if should_enable_coat_actcomp(
                coat_actcomp_mode(),
                need_ckpt=need_ckpt,
                predicted_peak_bytes=predicted,
                budget_bytes=budget,
            ):
                self.coat_actcomp_active = True
                if torch.cuda.is_available():
                    warm_coat_actcomp_kernels(torch.device("cuda", torch.cuda.current_device()))
                comp_recompute, transient_margin = coat_compressed_layer_bytes(
                    world.layer_recompute_bytes, world.layer_input_bytes
                )
                compressed_world = replace(
                    world,
                    layer_recompute_bytes=comp_recompute,
                    head_phase_peak=world.head_phase_peak + transient_margin,
                )
                every_n, predicted = resolve_policy(
                    compressed_world, self.context.num_layers, budget, self.floor_index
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
            coat_note = ", COAT FP8 actcomp=ON" if self.coat_actcomp_active else ""
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}"
                f"{coat_note}), predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB "
                f"budget (fully checkpointed: peak {world.peak / gib:.2f} GiB, reserved "
                f"{world.reserved_peak / gib:.2f} GiB, one layer's activations "
                f"{world.layer_recompute_bytes / gib:.3f} GiB)."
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
        inv_plan = resolve_invocation_plan(
            budget_step,
            self.context.layer_passes,
            budget,
            min_checkpointed_invocations=self.floor_index,
        )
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
            self.coat_actcomp_active = True
            if torch.cuda.is_available():
                warm_coat_actcomp_kernels(torch.device("cuda", torch.cuda.current_device()))
            comp_recompute, transient_margin = coat_compressed_layer_bytes(
                budget_step.layer_recompute_bytes, budget_step.layer_input_bytes
            )
            compressed_step = replace(
                budget_step,
                layer_recompute_bytes=comp_recompute,
                head_phase_peak=budget_step.head_phase_peak + transient_margin,
            )
            inv_plan = resolve_invocation_plan(
                compressed_step,
                self.context.layer_passes,
                budget,
                min_checkpointed_invocations=self.floor_index,
            )
        summary_every_n = CHECKPOINTING_OFF if inv_plan.checkpointed_invocations == 0 else 1
        self.plan = GradientCheckpointingPlan(
            every_n_layers=summary_every_n,
            fingerprint=self.context.fingerprint,
            checkpointed_invocations=inv_plan.checkpointed_invocations,
        )
        agree_plan(self.plan)
        apply_invocation_plan(model, inv_plan)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gb = 1e9
            floor = f", floored at {self.floor_index}/{inv_plan.total_invocations}" if self.floor_index else ""
            coat_note = ", COAT FP8 actcomp=ON" if self.coat_actcomp_active else ""
            logger.info(
                f"Checkpointing plan at step {state.global_step}: {inv_plan.checkpointed_invocations}/"
                f"{inv_plan.total_invocations} invocations checkpointed ({inv_plan.skipped_invocations} skipped"
                f"{floor}{coat_note}), predicted peak {inv_plan.predicted_peak_bytes / gb:.2f} GB allocated against a "
                f"{budget / gb:.2f} GB budget (fully checkpointed: peak {world.peak / gb:.2f} GB, reserved "
                f"{world.reserved_peak / gb:.2f} GB, one invocation's activations "
                f"{world.layer_recompute_bytes / gb:.3f} GB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        plan = self.plan or self._pending_sdpa_plan
        if plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(plan, finished=True))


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
