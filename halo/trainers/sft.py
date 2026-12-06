"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import inspect
import logging
import weakref
from collections.abc import Mapping
from functools import cached_property
from typing import ClassVar, NamedTuple

import datasets
import torch
from transformers import Trainer
from trl import SFTTrainer
from trl.trainer.utils import entropy_from_logits

from halo.callbacks.gradient_checkpointing_plan import (
    DynamicCheckpointingControllerCallback,
    GradientCheckpointingPlanCallback,
)
from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.env import env_flag, host_prologue_overlap_enabled
from halo.kernels.logprobs import (
    LABEL_IGNORE_INDEX,
    register_cpu_mask_all_ones,
    register_cpu_precompacted_labels,
    register_cpu_scalar_shadow,
)
from halo.kernels.sm120_nvfp4_grouped_mm import register_frozen_banks_order
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.loops import layer_passes
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.runtime.ranks import get_global_world_size, is_global_main_process, is_multi_rank_run
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.batch_lookahead import BatchLookahead, supports_batch_lookahead
from halo.trainers.metrics import world_metrics as _world_metrics_mod
from halo.trainers.metrics.token_metrics import _CpuBatchMeta, count_attended_tokens
from halo.trainers.metrics.world_metrics import WorldMetrics

_ORIG_WORLD_STATES = _world_metrics_mod._world_states

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")


class _StagedBatch(NamedTuple):
    """A host batch copied to the device ahead of the step that trains it, with what ``_prepare_inputs`` installs then."""

    batch: Mapping
    prepared: Mapping
    meta: _CpuBatchMeta | None
    mask_attended: tuple[weakref.ref, int | None] | None


def _hand_trl_a_row_stand_in(ctor_args: tuple, kwargs: dict) -> tuple[tuple, dict, torch.utils.data.Dataset | None]:
    """``(ctor_args, kwargs, rows)``: a map-style torch dataset of collated rows (the token mix) swapped for a one-row
    ``datasets.Dataset`` of its first row, and the dataset to restore after the base init, else ``rows`` None. TRL
    type-checks ``train_dataset`` against the ``datasets`` classes before it reads ``skip_prepare_dataset``, under
    which it reads only the first row's keys."""
    rows = get_ctor_arg(ctor_args, kwargs, "train_dataset", _CTOR_POSITIONS)
    if not isinstance(rows, torch.utils.data.Dataset) or isinstance(
        rows, datasets.Dataset | torch.utils.data.IterableDataset
    ):
        return ctor_args, kwargs, None
    training_args = get_ctor_config(ctor_args, kwargs, _CTOR_POSITIONS)
    if not (getattr(training_args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise ValueError(
            f"train_dataset is a map-style {type(rows).__name__} of collated rows, which TRL's dataset preparation "
            "cannot map over. Pass it with dataset_kwargs={'skip_prepare_dataset': True}, as disable_trl_dataset_prep "
            "sets."
        )
    stand_in = datasets.Dataset.from_list([rows[0]])
    if "train_dataset" in kwargs:
        return ctor_args, {**kwargs, "train_dataset": stand_in}, rows
    slot = _CTOR_POSITIONS["train_dataset"]
    return (*ctor_args[:slot], stand_in, *ctor_args[slot + 1 :]), kwargs, rows


def _replace_chunked_nll_loss_type(training_args) -> None:
    """TRL defaults an unset ``loss_type`` to ``chunked_nll`` when ``use_liger_kernel`` is off, whose forward projects
    ``lm_head`` itself: it skips the family's head transform, the router aux loss and the logits a subclass's loss
    reads."""
    if training_args is None or getattr(training_args, "loss_type", None) != "chunked_nll":
        return
    if is_global_main_process():
        logger.warning(
            "Setting loss_type to 'nll': TRL's 'chunked_nll' replaces the model's forward with its own lm_head "
            "projection, which skips the family's head transform and the router aux loss."
        )
    training_args.loss_type = "nll"


@torch.no_grad()
def _record_loss_metrics(
    metrics: WorldMetrics,
    outputs,
    inputs,
    labels,
    cp_shard: tuple[int, int] | None,
    *,
    training: bool,
    attended_override: int | None = None,
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss."""
    logits = getattr(outputs, "logits", None)
    if labels is not None and logits is not None:
        if cp_shard is not None:
            shift_logits, shift_labels = cp_shift_against_full_labels(logits, labels, *cp_shard)
        else:
            # Prompt-learning adapters prepend virtual-token logits the labels do not cover.
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        tokens = mask.sum()
        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
        metrics.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)
    elif (labels is not None or inputs.get("shift_labels") is not None) and getattr(
        outputs, "token_accuracy", None
    ) is not None:
        precomputed_tokens = getattr(outputs, "_num_valid_tokens", None) if cp_shard is None else None
        if precomputed_tokens is not None:
            tokens = precomputed_tokens
            if isinstance(tokens, int):
                accuracy = outputs.token_accuracy
                weighted = accuracy * tokens if tokens > 0 else (accuracy * 0 if torch.is_tensor(accuracy) else 0.0)
            else:
                accuracy = torch.as_tensor(outputs.token_accuracy, device=tokens.device)
                weighted = torch.where(tokens > 0, accuracy * tokens, accuracy.new_zeros(()))
        else:
            if labels is not None:
                targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
            else:
                targets = inputs["shift_labels"]
            tokens = (targets != LABEL_IGNORE_INDEX).sum()
            accuracy = torch.as_tensor(outputs.token_accuracy, device=tokens.device)
            # where, not a bare product: an all-ignored micro-batch (tokens == 0) must never turn a NaN accuracy into NaN.
            weighted = torch.where(tokens > 0, accuracy * tokens, accuracy.new_zeros(()))
        metrics.fraction("mean_token_accuracy", weighted, tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    if attended_override is not None:
        attended: torch.Tensor | int = attended_override
    else:
        attention_mask = inputs.get("attention_mask")
        attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
    metrics.sum("attended_tokens", attended * int(training))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        # mean(): a family whose aux loss arrives per layer must still record one value.
        metrics.fraction("aux_loss", aux_loss.detach().mean(), 1)

    mtp_split = getattr(outputs, "mtp_loss_split", None)
    if mtp_split is not None:
        metrics.fraction("ntp_ce", mtp_split.next_token_sum, mtp_split.next_token_targets)
        metrics.fraction("mtp_ce", mtp_split.head_sum, mtp_split.head_targets)

    acceptance = getattr(outputs, "mtp_acceptance", None)
    if acceptance is not None:
        metrics.fraction(MTP_ACCEPTANCE_TV, acceptance.overlap_sum, acceptance.positions)
        metrics.fraction(MTP_ACCEPTANCE_GREEDY, acceptance.greedy_sum, acceptance.positions)
        metrics.fraction(MTP_TOP1, acceptance.top1_sum, acceptance.positions)
        metrics.sum(MTP_SCORED_POSITIONS, acceptance.positions)


def _try_fast_single_rank_flush(metrics: WorldMetrics) -> dict[str, float] | None:
    """Zero-overhead single-rank depth-1 metric flush (1 stacked D2H read, 0 Neumaier/cat/pin_memory kernels).

    Falls back to ``WorldMetrics.flush()`` whenever multi-rank, multi-microbatch, mocked ``_world_states``, or
    non-trivial metric kinds are present."""
    if is_multi_rank_run() or _world_metrics_mod._world_states is not _ORIG_WORLD_STATES:
        return None
    if type(metrics) is not WorldMetrics:
        return None
    records = metrics._records
    if not records:
        return {}
    simple_kinds = ("fraction", "sum", "mean", "max")
    for kind, rows in records.values():
        if kind not in simple_kinds or len(rows) != 1:
            return None
    gpu_tensors: list[torch.Tensor] = []
    for _kind, rows in records.values():
        for val in rows[0]:
            if torch.is_tensor(val):
                if val.numel() != 1:
                    return None
                gpu_tensors.append(val.detach().reshape(()).to(torch.float64))
    if gpu_tensors:
        dev = gpu_tensors[0].device
        if any(t.device != dev for t in gpu_tensors):
            return None
        read_iter = iter(torch.stack(gpu_tensors).tolist())
    else:
        read_iter = iter(())
    world: dict[str, float] = {}
    for key, (kind, rows) in records.items():
        vals = tuple(next(read_iter) if torch.is_tensor(v) else float(v) for v in rows[0])
        if kind == "fraction":
            num, den = vals
            world[key] = num / den if den else 0.0
        elif kind == "mean":
            weighted, weight = vals
            if weight:
                world[key] = weighted / weight
        else:
            world[key] = vals[0]
    metrics._records = {}
    return world


class DistributedSFTTrainer(DistributedTrainerMixin, SFTTrainer):
    SUPPORTS_CP = True
    SUPPORTS_HYBRID_CP = True
    # Canonical last-stage loss; the PP-incompatible knobs are rejected in _split_pipeline_stage.
    PP_REFUSAL = None
    SUPPORTS_LOWP_PRECISION = True
    SUPPORTS_NATIVE_LOWP = True
    # Forwards with ``labels``, so ``*ForCausalLM.forward`` folds the router aux loss into outputs.loss.
    ROUTER_AUX_LOSS_ADDED_BY = "model_forward"
    # False lets loss-only eval take Liger's fused-CE ``skip_logits`` path; a subclass whose loss reads
    # ``outputs.logits`` must flip it (lce_forward returns None there, and raises without labels).
    LOSS_READS_LOGITS: ClassVar[bool] = False
    # False for a subclass whose own loss records none of the loss metrics below: their per-log flush would be a
    # world collective carrying nothing.
    RECORDS_LOSS_METRICS: ClassVar[bool] = True
    # The running epoch's train loader, the lookahead over its iterator, and the batch staged on the device for the
    # next optimizer step: all ``None`` outside an epoch or off the single-GPU path.
    _epoch_loader = None
    _batch_lookahead: BatchLookahead | None = None
    _staged_batch: _StagedBatch | None = None

    def __init__(self, *args, **kwargs):
        _replace_chunked_nll_loss_type(get_ctor_config(args, kwargs, _CTOR_POSITIONS))
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        collator = get_ctor_arg(args, kwargs, "data_collator", _CTOR_POSITIONS)
        reject_cp_packed_collator(collator, is_cp_mode=self.parallelism_config.is_cp_mode)
        args, kwargs, rows = _hand_trl_a_row_stand_in(args, kwargs)
        super().__init__(*args, **kwargs)
        if rows is not None:
            # Every loader reads the dataset from here at train time; the base init kept the stand-in.
            self.train_dataset = rows
        # On the model the base built, so a model id handed to the constructor is checked too.
        reject_multi_document_collator(collator, getattr(self.model, "config", None))
        if self.parallelism_config.is_cp_mode:
            # The CP loss is its own mean: HF's num_items_in_batch scaling would inflate it cp_size x.
            self.model_accepts_loss_kwargs = False
        args_obj = getattr(self, "args", None)
        gc_enabled_initial = (
            bool(getattr(args_obj, "gradient_checkpointing", False)) if args_obj is not None else False
        )
        gc_kwargs_initial = (
            dict(getattr(args_obj, "gradient_checkpointing_kwargs", None) or {}) if args_obj is not None else {}
        )
        self._configure_distributed_modes()
        if self.model is not None:
            # Re-register frozen-bank layer order on the model's final device after Trainer placement so single-GPU
            # CPU->CUDA .to(device) buffer identities match at Step 1 forward.
            register_frozen_banks_order(
                bank
                for mod in self.model.modules()
                if hasattr(mod, "frozen_expert_banks")
                for bank in mod.frozen_expert_banks()
            )
        self._dynamic_ckpt_callback = self._maybe_attach_dynamic_checkpointing(gc_enabled_initial, gc_kwargs_initial)

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

    def _maybe_attach_dynamic_checkpointing(
        self, gc_enabled_initial: bool, gc_kwargs_initial: dict
    ) -> DynamicCheckpointingControllerCallback | None:
        """Attach runtime VRAM-budget-aware checkpointing relaxation on single-GPU CUDA SFT runs when no explicit
        plan or per-layer schedule was configured."""
        args_obj = getattr(self, "args", None)
        if args_obj is None:
            return None
        if not env_flag("HALO_DYNAMIC_CKPT", True):
            return None
        if not torch.cuda.is_available() or getattr(args_obj, "use_cpu", False):
            return None
        if get_global_world_size() != 1:
            return None
        if self.parallelism_config.pp_size > 1 or self.SYNCS_TO_EXTERNAL_GENERATOR:
            return None
        if getattr(args_obj, "auto_find_batch_size", False) or getattr(args_obj, "torch_compile", False):
            return None
        if "every_n_layers" in gc_kwargs_initial or gc_kwargs_initial.get("offload", False):
            return None
        existing = getattr(self.callback_handler, "callbacks", ())
        if any(
            isinstance(cb, (GradientCheckpointingPlanCallback, DynamicCheckpointingControllerCallback))
            for cb in existing
        ):
            return None
        layers = plan_layers(self.model)
        if not layers:
            return None
        if not (gc_enabled_initial or any(layer.gradient_checkpointing for layer in layers)):
            return None
        total_device_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        base_config = getattr(base_transformers_model(self.model), "config", None)
        passes = layer_passes(base_config) if base_config is not None else ()
        callback = DynamicCheckpointingControllerCallback(
            num_layers=len(layers),
            layer_passes_tuple=passes,
            total_device_bytes=total_device_bytes,
            ep_group_size=self.parallelism_config.ep_group_size,
        )
        self.add_callback(callback)
        return callback

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        dynamic_ckpt = getattr(self, "_dynamic_ckpt_callback", None)
        if dynamic_ckpt is not None and self.model.training and "input_ids" in inputs:
            dynamic_ckpt.on_batch_tokens(inputs["input_ids"].numel(), model)
        config = self.parallelism_config
        cp_shard = (self.cp_config.cp_rank, config.cp_size) if config.is_cp_mode else None
        if cp_shard is not None:
            self._pad_to_cp_multiple(inputs)
        # Set aside: HF pops the labels under a label smoother or a compute_loss_func.
        labels = inputs.get("labels")
        if cp_shard is not None:
            # No num_items_in_batch: per-token loss scaling is wrong under CP.
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
        else:
            self._add_trl_forward_inputs(inputs, prediction_loss_only)
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                loss, outputs = Trainer.compute_loss(
                    self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
            loss = self._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"],
            outputs,
            inputs,
            labels,
            cp_shard,
            training=training,
            attended_override=self._lookup_cpu_mask_attended(inputs) if training and cp_shard is None else None,
        )
        return (loss, outputs) if return_outputs else loss

    def get_train_dataloader(self):
        """Keep single-GPU CUDA SFT batches on pinned host memory until ``_prepare_inputs`` so token/mask/compaction
        metadata runs on CPU before async H2D transfer instead of triggering per-step CUDA syncs."""
        loader = super().get_train_dataloader()
        if (
            self.parallelism_config.world_size == 1
            and not self._needs_custom_dataloader()
            and not self.is_deepspeed_enabled
            and torch.cuda.is_available()
            and not getattr(self.args, "use_cpu", False)
            and getattr(self.args, "n_gpu", 1) <= 1
            and getattr(loader, "device", None) is not None
        ):
            loader.device = None
        return loader

    def _run_epoch(self, model, epoch, train_dataloader, *args, **kwargs):
        """The epoch's train loader is what the step lookahead draws its count from; it and the lookahead last the epoch."""
        self._epoch_loader = train_dataloader
        try:
            return super()._run_epoch(model, epoch, train_dataloader, *args, **kwargs)
        finally:
            self._epoch_loader = None
            self._batch_lookahead = None
            self._staged_batch = None

    def time_batch_fetches(self, epoch_iterator):
        """The epoch iterator, each batch's fetch wait booked to the step that trains it: under the prologue overlap on
        one GPU a :class:`BatchLookahead` where the epoch's loader allows a draw ahead, else the plain timed iterator."""
        lookahead = self._batch_lookahead
        if lookahead is None or lookahead.source is not epoch_iterator:
            lookahead = self._batch_lookahead = self._build_lookahead(epoch_iterator)
        return lookahead if lookahead is not None else super().time_batch_fetches(epoch_iterator)

    def _build_lookahead(self, epoch_iterator):
        """A :class:`BatchLookahead` over ``epoch_iterator`` under the prologue overlap on one GPU, ``None`` without
        it or for a loader a draw ahead would change."""
        loader = self._epoch_loader
        if loader is None or self.parallelism_config.world_size != 1 or not host_prologue_overlap_enabled():
            return None
        if not supports_batch_lookahead(loader):
            return None
        return BatchLookahead(
            epoch_iterator,
            epoch_batches=len(loader),
            step_batches=self.args.gradient_accumulation_steps,
            report=self._add_data_wait,
            stage=self._stage_batch,
        )

    def training_step(self, model, inputs, num_items_in_batch=None):
        """The inherited step; behind its queued kernels, a micro-batch that ends an optimizer step draws the next
        step's batches."""
        loss = super().training_step(model, inputs, num_items_in_batch)
        if self.accelerator.sync_gradients:
            self._draw_next_step()
        return loss

    def _draw_next_step(self):
        """Draw and stage the next optimizer step's batches while the GPU still runs this step's. The run's last step
        draws nothing."""
        lookahead = self._batch_lookahead
        if lookahead is not None and self.state.global_step + 1 < self.state.max_steps:
            lookahead.fill()

    def _stage_batch(self, batch):
        """Copy ``batch`` to the device for the step that trains it and set aside what ``_prepare_inputs`` installs for
        that step. Pinned host tensors only: an unpinned copy waits for the queued kernels to finish. A failure is
        left to the step that trains the batch, which raises it preparing the batch itself."""
        if not isinstance(batch, Mapping) or not all(
            tensor.is_cuda or tensor.is_pinned() for tensor in batch.values() if isinstance(tensor, torch.Tensor)
        ):
            return
        installed = getattr(self, "_cpu_batch_meta", None), getattr(self, "_cpu_mask_attended", None)
        try:
            prepared = self._prepare_inputs(batch)
        except Exception:
            return
        self._staged_batch = _StagedBatch(batch, prepared, self._cpu_batch_meta, self._cpu_mask_attended)
        self._cpu_batch_meta, self._cpu_mask_attended = installed

    def _prepare_input(self, data):
        """Transfer single-GPU host batch tensors asynchronously via pinned memory when targeting CUDA."""
        if isinstance(data, torch.Tensor):
            device = self.args.device
            if not self.is_deepspeed_enabled and getattr(device, "type", None) == "cuda" and not data.is_cuda:
                if data.is_pinned():
                    return data.to(device=device, non_blocking=True)
                if data.numel() * data.element_size() <= 4 * 1024 * 1024:
                    return data.pin_memory().to(device=device, non_blocking=True)
                return data.to(device=device, non_blocking=True)
            return super()._prepare_input(data)
        return super()._prepare_input(data)

    def _get_num_items_in_batch(self, batch_samples: list, device: torch.device) -> torch.Tensor | int | None:
        """Compute single-GPU ``num_items_in_batch`` on CPU and register its host shadow so compacted CE skips ``.item()``."""
        if (
            self._has_compacted_fp32_ce
            and self.args.world_size == 1
            and self.args.n_gpu <= 1
            and (self.get_tp_size() * self.get_cp_size() * self.get_sp_size() == 1)
            and len(batch_samples) > 0
            and isinstance(batch_samples[0], Mapping)
            and "labels" in batch_samples[0]
            and (self.model_accepts_loss_kwargs or self.compute_loss_func is not None)
        ):
            try:
                labels_for_count = [
                    batch["shift_labels"]
                    if "shift_labels" in batch
                    else batch["labels"][..., 1:]
                    if self._loss_shifts_labels
                    else batch["labels"]
                    for batch in batch_samples
                ]
                if all(isinstance(lbl, torch.Tensor) and not lbl.is_cuda for lbl in labels_for_count):
                    total_cpu = sum(int(lbl.ne(LABEL_IGNORE_INDEX).sum().item()) for lbl in labels_for_count)
                    out = torch.tensor(total_cpu, dtype=torch.long)
                    out = out.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else out.to(device)
                    register_cpu_scalar_shadow(out, float(total_cpu))
                    return out
            except (TypeError, AttributeError):
                pass
        return super()._get_num_items_in_batch(batch_samples, device)

    def _prepare_inputs(self, inputs):
        """Precompute single-GPU token/attention metadata and label compaction on CPU before H2D transfer. A batch
        staged ahead is served from its device copy and installs what the staging set aside for it."""
        staged = self._staged_batch
        if staged is not None and staged.batch is inputs:
            self._staged_batch = None
            self._cpu_batch_meta, self._cpu_mask_attended = staged.meta, staged.mask_attended
            return staged.prepared
        cpu_precompute = (
            getattr(self.model, "training", False)
            and isinstance(inputs, Mapping)
            and self.parallelism_config.world_size == 1
            and not self.parallelism_config.is_cp_mode
            and isinstance(inputs.get("input_ids"), torch.Tensor)
            and not inputs["input_ids"].is_cuda
        )
        if not cpu_precompute:
            return super()._prepare_inputs(inputs)

        attended_raw = count_attended_tokens(inputs)
        attended_tokens = int(attended_raw.item()) if isinstance(attended_raw, torch.Tensor) else int(attended_raw)
        mask = inputs.get("attention_mask")
        mask_all_ones: bool | None = None
        if mask is not None and isinstance(mask, torch.Tensor) and not mask.is_cuda:
            if (
                mask.shape == inputs["input_ids"].shape
                and sum(1 for k, v in inputs.items() if k.endswith("input_ids") and isinstance(v, torch.Tensor)) == 1
            ):
                mask_attended = attended_tokens
                mask_all_ones = bool((mask == 1).all().item())
            else:
                mask_attended = int(mask.sum().item())
                mask_all_ones = bool((mask == 1).all().item())
        elif mask is None:
            mask_attended = inputs["input_ids"].numel()
        else:
            mask_attended = None

        out_cnt = self._extract_output_token_count(inputs)
        output_tokens = int(out_cnt.item()) if isinstance(out_cnt, torch.Tensor) else out_cnt
        tree_lengths = self._tree_node_lengths(inputs)
        doc_lengths = None if tree_lengths is not None else self._extract_document_lengths(inputs)

        compacted_cpu: tuple[torch.Tensor | None, int, bool] | None = None
        labels_cpu = inputs.get("labels")
        if (
            self._has_compacted_fp32_ce
            and "shift_labels" not in inputs
            and isinstance(labels_cpu, torch.Tensor)
            and not labels_cpu.is_cuda
            and labels_cpu.ndim >= 2
        ):
            shift_valid = labels_cpu[..., 1:] != LABEL_IGNORE_INDEX
            n_active = int(shift_valid.sum().item())
            all_valid = n_active == shift_valid.numel()
            valid_idx_cpu = None if all_valid else torch.nonzero(shift_valid.reshape(-1), as_tuple=False).squeeze(-1)
            compacted_cpu = (valid_idx_cpu, n_active, all_valid)

        prepared = super()._prepare_inputs(inputs)
        if isinstance(prepared, Mapping):
            prep_ids = prepared.get("input_ids")
            if isinstance(prep_ids, torch.Tensor):
                self._cpu_batch_meta = _CpuBatchMeta(
                    input_ids_ref=weakref.ref(prep_ids),
                    attended_tokens=attended_tokens,
                    output_tokens=output_tokens,
                    doc_lengths=doc_lengths,
                    tree_lengths=tree_lengths,
                )
                self._cpu_mask_attended = (weakref.ref(prep_ids), mask_attended)
            if mask_all_ones is not None:
                prep_mask = prepared.get("attention_mask")
                if isinstance(prep_mask, torch.Tensor):
                    register_cpu_mask_all_ones(prep_mask, mask_all_ones)
            if compacted_cpu is not None:
                prep_labels = prepared.get("labels")
                if isinstance(prep_labels, torch.Tensor):
                    valid_idx_cpu, n_active, all_valid = compacted_cpu
                    if valid_idx_cpu is not None and prep_labels.is_cuda:
                        valid_idx_dev = valid_idx_cpu.pin_memory().to(prep_labels.device, non_blocking=True)
                    elif valid_idx_cpu is not None:
                        valid_idx_dev = valid_idx_cpu.to(prep_labels.device)
                    else:
                        valid_idx_dev = None
                    register_cpu_precompacted_labels(prep_labels, valid_idx_dev, n_active, all_valid)
        return prepared

    def _lookup_cpu_mask_attended(self, inputs) -> int | None:
        cached = getattr(self, "_cpu_mask_attended", None)
        if cached is None or not isinstance(inputs, Mapping):
            return None
        ref, val = cached
        if val is None or ref() is not inputs.get("input_ids"):
            return None
        return val

    @property
    def _has_compacted_fp32_ce(self) -> bool:
        """Whether the wrapped model installs Halo's exact-FP32 compacted chunked LM head (which consumes
        ``skip_logits``/``return_token_accuracy`` without enabling Liger's BF16 FLCE). Cached by ``id(model)`` so
        ``base_transformers_model`` never walks the compiled submodule tree on every step."""
        model = getattr(self, "model", None)
        if not isinstance(model, torch.nn.Module):
            return False
        cached = getattr(self, "_compacted_fp32_ce_cache", None)
        model_id = id(model)
        if cached is not None and cached[0] == model_id:
            return cached[1]
        if not env_flag("HALO_COMPACTED_FP32_CE", True):
            result = False
        else:
            base = base_transformers_model(model)
            result = bool(getattr(getattr(base, "forward", None), "_halo_compacted_fp32_ce", False))
        self._compacted_fp32_ce_cache = (model_id, result)
        return result

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger or Halo's exact-FP32 compacted head, the skip-logits verdict, token accuracy and DFT's token scaling."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel or (not self.LOSS_READS_LOGITS and self._has_compacted_fp32_ce):
            inputs["skip_logits"] = (
                self.model.training
                or self.args.prediction_loss_only
                or (
                    self.compute_metrics is None
                    and self.preprocess_logits_for_metrics is None
                    and prediction_loss_only is not False
                )
            )
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = self.args.loss_type == "dft"

    def _pad_to_cp_multiple(self, inputs) -> None:
        """Pad sequence columns in place to a multiple of ``cp_size``, with the tokenizer's pad id (never vocabulary
        token 0) on ``input_ids`` and the ignore index on ``labels``."""
        cp_size = self.parallelism_config.cp_size
        labels = inputs.get("labels")
        if labels is None or labels.shape[1] % cp_size == 0:
            return
        pad_len = cp_size - labels.shape[1] % cp_size
        pad_token_id = resolve_tokenizer(self.processing_class).pad_token_id
        if pad_token_id is None:
            raise ValueError(
                "Context parallelism pads every sequence to a multiple of "
                "context_parallel_size and needs the tokenizer's pad_token_id; the "
                "processing_class passed to the trainer has none. Set one (commonly the "
                "EOS token) rather than padding with vocabulary token 0."
            )
        fills = {"input_ids": pad_token_id, "labels": LABEL_IGNORE_INDEX, "attention_mask": 0, "position_ids": 0}
        for key, fill in fills.items():
            if key in inputs:
                inputs[key] = torch.nn.functional.pad(inputs[key], (0, pad_len), value=fill)

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        cached_coef = getattr(self, "_router_aux_loss_coef_cache", None)
        model_id = id(model)
        if cached_coef is not None and cached_coef[0] == model_id:
            coef = cached_coef[1]
        else:
            coef = require_router_aux_loss_coef(base_transformers_model(model).config)
            self._router_aux_loss_coef_cache = (model_id, coef)
        weighted = coef * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
        # The factor Trainer.compute_loss multiplies a loss by on the num_items_in_batch path.
        if not self.args.average_tokens_across_devices:
            hf_loss_scale = 1
        elif self.args.n_gpu > 1:
            hf_loss_scale = self.args.n_gpu
        else:
            hf_loss_scale = self.accelerator.num_processes // self.get_tp_size()
        return loss - forward_added * hf_loss_scale + target

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Fold the deferred loss-metric sums into ``_metrics`` before the base trainer averages them."""
        if not getattr(self, "_emitting_deferred_log", False):
            self._drain_loss_metrics()
        super().log(logs, start_time)

    def _drain_loss_metrics(self):
        """COLLECTIVE outside PP. A window with no loss forward anywhere emits nothing rather than a 0.0 accuracy. PP
        records nothing here, so it skips the flush, as does a subclass with :attr:`RECORDS_LOSS_METRICS` off."""
        if self._pp_runner is not None or not self.RECORDS_LOSS_METRICS:
            return
        mode = "train" if self.model.training else "eval"
        metrics = self._loss_metrics[mode]
        world = _try_fast_single_rank_flush(metrics)
        if world is None:
            world = metrics.flush()
        if not world:
            return
        # Every rank records its whole batch, which the ranks of a TP/ETP/CP group share.
        attended = int(world.pop("attended_tokens")) // self.parallelism_config.non_dp_replication_factor
        self._total_train_tokens += attended
        self._metrics[mode]["num_attended_tokens_seen"] = [self._total_train_tokens]
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    @cached_property
    def _forward_accepts_skip_logits(self) -> bool:
        """Whether forward was patched with Liger ``lce_forward``; read at the first eval step, so both the class-level
        patch and TRL's instance-level re-application are visible."""
        model = self._top_level_model()
        try:
            return "skip_logits" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Route loss-only eval through Liger's fused CE rather than materialize full ``[B, S, vocab]`` fp32 logits;
        every other clause names a consumer that still needs real logits."""
        if (
            prediction_loss_only
            and not self.LOSS_READS_LOGITS
            and not self.parallelism_config.is_cp_mode
            and (self.args.use_liger_kernel or self._has_compacted_fp32_ce)
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and (self._forward_accepts_skip_logits or self._has_compacted_fp32_ce)
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
