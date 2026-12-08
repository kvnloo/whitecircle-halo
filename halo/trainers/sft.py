"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import inspect
import logging
from collections.abc import Mapping
from functools import cached_property
from typing import ClassVar

import datasets
import torch
from accelerate.utils import DistributedType
from transformers import Trainer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
from trl import SFTTrainer
from trl.trainer.utils import entropy_from_logits

from halo.callbacks.gradient_checkpointing_plan import is_coat_actcomp_active
from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.env import cuda_graph_sft_enabled, muse_chunked_ce_enabled, muse_vision_cpu_offload_enabled
from halo.kernels.coat_actcomp import coat_actcomp_context
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.introspection.module_tree import media_module_names
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.models.upstream.muse_glimmer import (
    install_frozen_vision_residency,
    install_muse_chunked_loss,
    muse_single_pass_lm_head_scale,
)
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.cuda_graph_runner import build_cuda_graph_runner, supports_cuda_graph_for_trainer
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")
_UNSET = object()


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
    metrics: WorldMetrics, outputs, inputs, labels, cp_shard: tuple[int, int] | None, *, training: bool
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss."""
    chunked_metrics = getattr(outputs, "chunked_loss_metrics", None)
    logits = getattr(outputs, "logits", None)
    if chunked_metrics is not None:
        correct, entropy, tokens = chunked_metrics
        metrics.fraction("mean_token_accuracy", correct, tokens)
        metrics.fraction("entropy", entropy, tokens)
    elif labels is not None and logits is not None:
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
    # Wraps training steps in COAT FP8 saved-activation hooks when the checkpointing plan activates them.
    SUPPORTS_COAT_ACTCOMP: ClassVar[bool] = True
    # Direct opt-in: a subclass overriding compute_loss (e.g. self-distillation) must not inherit SFT graph capture.
    SUPPORTS_CUDA_GRAPH_SFT: ClassVar[bool] = True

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
        self._configure_distributed_modes()
        self._install_muse_optimizations()

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
        self._cuda_graph_runner = None
        self._cuda_graph_runner_checked = False

    def _uses_pinned_host_train_batches(self) -> bool:
        """Keep single-GPU CUDA-Graph SFT batches as pinned CPU tensors so token/mask/attention-FLOPs checks run on
        host with zero CUDA syncs and graph replay performs one async pinned H2D DMA straight into static buffers."""
        return (
            torch.cuda.is_available()
            and cuda_graph_sft_enabled()
            and self.parallelism_config.world_size == 1
            and getattr(self.args, "n_gpu", 1) <= 1
            and not self._needs_custom_dataloader()
            and supports_cuda_graph_for_trainer(self, base_trainer_cls=DistributedSFTTrainer)
        )

    def get_train_dataloader(self):
        if not self._uses_pinned_host_train_batches():
            return super().get_train_dataloader()
        saved = self.accelerator.__dict__.get("device_placement", _UNSET)
        self.accelerator.device_placement = False
        try:
            return super().get_train_dataloader()
        finally:
            if saved is _UNSET:
                self.accelerator.__dict__.pop("device_placement", None)
            else:
                self.accelerator.device_placement = saved

    def _get_num_items_in_batch(self, batch_samples, device):
        if (
            self._uses_pinned_host_train_batches()
            and batch_samples
            and isinstance(batch_samples[0], Mapping)
            and isinstance(batch_samples[0].get("labels"), torch.Tensor)
            and not batch_samples[0]["labels"].is_cuda
            and self.get_tp_size() * self.get_cp_size() * self.get_sp_size() == 1
        ):
            return super()._get_num_items_in_batch(batch_samples, torch.device("cpu"))
        return super()._get_num_items_in_batch(batch_samples, device)

    def _ensure_cuda_graph_runner(self):
        if not self._cuda_graph_runner_checked:
            self._cuda_graph_runner_checked = True
            if supports_cuda_graph_for_trainer(self, base_trainer_cls=DistributedSFTTrainer):
                self._cuda_graph_runner = build_cuda_graph_runner(self)
        return self._cuda_graph_runner

    def _resolve_eager_muse_single_pass_scale(self, num_items_in_batch) -> float | None:
        """Exact incoming ``grad_loss`` for eager single-GPU SFT, or ``None`` when another scaling path applies."""
        if (
            type(self).compute_loss is not DistributedSFTTrainer.compute_loss
            or type(self).training_step is not DistributedTrainerMixin.training_step
            or self.parallelism_config.is_cp_mode
            or self.accelerator.num_processes != 1
            or getattr(self.args, "n_gpu", 1) > 1
            or getattr(self.args, "fp16", False)
            or getattr(self.args, "torch_compile", False)
            or getattr(self.args, "optim", "") in ("lomo", "adalomo")
            or getattr(self.accelerator, "scaler", None) is not None
            or getattr(self.accelerator, "distributed_type", DistributedType.NO) != DistributedType.NO
            or self.is_deepspeed_enabled
            or self.label_smoother is not None
            or self.compute_loss_func is not None
        ):
            return None
        flag = getattr(self, "loss_is_scaled_for_ga", None)
        loss_is_scaled_for_ga = (
            bool(flag)
            if flag is not None
            else bool(getattr(self, "model_accepts_loss_kwargs", False) and num_items_in_batch is not None)
        )
        acc_ga = max(1, int(getattr(self.accelerator, "gradient_accumulation_steps", 1)))
        trainer_ga = (
            1 if loss_is_scaled_for_ga else max(1, int(getattr(self, "current_gradient_accumulation_steps", 1)))
        )
        if acc_ga > 1 and trainer_ga > 1:
            return None
        return 1.0 / (acc_ga * trainer_ga)

    def _run_training_step(self, model, inputs, num_items_in_batch=None):
        runner = self._ensure_cuda_graph_runner()
        eager = super()._run_training_step

        def _eager_step():
            step_num_items = (
                num_items_in_batch.to(self.args.device, non_blocking=True)
                if isinstance(num_items_in_batch, torch.Tensor)
                and not num_items_in_batch.is_cuda
                and getattr(self.args, "device", None) is not None
                and self.args.device.type == "cuda"
                else num_items_in_batch
            )
            with (
                coat_actcomp_context(model, enabled=is_coat_actcomp_active(self)),
                muse_single_pass_lm_head_scale(
                    self._resolve_eager_muse_single_pass_scale(step_num_items), guaranteed=True
                ),
            ):
                return eager(model, inputs, step_num_items)

        if runner is None:
            return _eager_step()
        loss = runner.step(
            model,
            inputs,
            num_items_in_batch=num_items_in_batch,
            eager_step=_eager_step,
        )
        self._fullstep_result = runner.last_fullstep_result
        return loss

    def _forward_sft_loss(
        self,
        model,
        inputs,
        *,
        num_items_in_batch=None,
        record_metrics: bool = False,
        accumulation_divisor: torch.Tensor | None = None,
    ):
        """Non-CP SFT forward + router aux-loss weighting, shared by eager ``compute_loss`` and CUDA Graph capture."""
        tree_plan = inputs.get(TREE_ATTENTION_KEY)
        with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
            loss, outputs = Trainer.compute_loss(
                self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
            )
        loss = self._weigh_router_aux_loss(
            model, loss, outputs, num_items_in_batch, accumulation_divisor=accumulation_divisor
        )
        if record_metrics:
            training = self.model.training
            _record_loss_metrics(
                self._loss_metrics["train" if training else "eval"],
                outputs,
                inputs,
                inputs.get("labels"),
                None,
                training=training,
            )
        return loss, outputs

    def _install_muse_optimizations(self) -> None:
        if (
            not isinstance(getattr(self.model, "config", None), MuseGlimmerConfig)
            or self.accelerator.num_processes != 1
            or self.args.n_gpu > 1
            or self.args.torch_compile
            or self.is_model_parallel
            or self._fsdp_wrapped
            or self.is_fsdp_enabled
            or self.is_deepspeed_enabled
        ):
            return
        model = base_transformers_model(self.model)
        if (
            not isinstance(model, MuseGlimmerForConditionalGeneration)
            or getattr(model, "is_quantized", False)
            or hasattr(model, "_hf_hook")
        ):
            return
        if (
            not self.LOSS_READS_LOGITS
            and self.args.loss_type == "nll"
            and not self.args.use_liger_kernel
            and muse_chunked_ce_enabled()
        ):
            install_muse_chunked_loss(model)
        if muse_vision_cpu_offload_enabled():
            backbone = model.model
            media = tuple(backbone.get_submodule(name) for name in media_module_names(backbone))
            install_frozen_vision_residency(backbone, media)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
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
            loss, outputs = self._forward_sft_loss(
                model, inputs, num_items_in_batch=num_items_in_batch, record_metrics=False
            )
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"], outputs, inputs, labels, cp_shard, training=training
        )
        return (loss, outputs) if return_outputs else loss

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger, the skip-logits verdict, token accuracy and DFT's token scaling."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel:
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

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch, *, accumulation_divisor=None):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        weighted = require_router_aux_loss_coef(base_transformers_model(model).config) * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        if model.training:
            divisor = (
                self.current_gradient_accumulation_steps if accumulation_divisor is None else accumulation_divisor
            )
            if isinstance(divisor, torch.Tensor):
                divisor = divisor.to(dtype=weighted.dtype)
            target = weighted / divisor
        else:
            target = weighted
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
        world = self._loss_metrics[mode].flush()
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
            and self.args.use_liger_kernel
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and self._forward_accepts_skip_logits
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
