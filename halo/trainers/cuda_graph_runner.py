"""Static-shape CUDA Graph forward+backward and full-step capture/replay runner for eligible single-GPU SFT runs."""

from __future__ import annotations

import contextlib
import functools
import inspect
import logging
import os
import traceback
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint
import transformers.masking_utils as masking_utils
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from torch.distributed.tensor import DTensor
from transformers import Trainer
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.trainer_callback import TrainerCallback
from trl.trainer.utils import entropy_from_logits

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback, is_coat_actcomp_active
from halo.env import (
    cuda_graph_min_free_gb,
    cuda_graph_sft_enabled,
    deferred_metric_logging_enabled,
    fullstep_cuda_graph_enabled,
    fused_lora_dropout_enabled,
)
from halo.kernels.coat_actcomp import coat_actcomp_context, warm_coat_actcomp_kernels
from halo.kernels.fused_lora import is_capture_safe_lora_dropout_module
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_dropout import (
    load_lora_dropout_rng_state,
    lora_dropout_rng_state,
    preserve_lora_dropout_seed_counter,
    warm_lora_dropout_kernels,
)
from halo.kernels.sm120_dense_lowp import preserve_sm120_sr_seed_counter
from halo.kernels.sm120_wt_stream import is_sm120_wt_streaming_active, join_sm120_wt_copy_streams
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.introspection.module_tree import media_module_names
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.upstream.muse_glimmer import muse_single_pass_lm_head_scale, static_muse_chunked_loss
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.parallelism.grad_norm import clip_coefficient, is_clipping_enabled, local_grad_norm_sq

logger = logging.getLogger(__name__)

# Natural eager steps per shape before capture so FA4/cuBLAS/Triton kernels, optimizer states, and one-shot guards settle.
DEFAULT_WARMUP_STEPS = 2
# Side-stream warmup iterations immediately preceding stream capture on static buffers.
SIDE_STREAM_WARMUP_STEPS = 2
# Cap on distinct cached shapes so variable-length datasets never exhaust device memory.
MAX_CACHED_SHAPES = 8

# Batch keys supported by static-shape capture; any extra tensor key (e.g. pixel_values, image_grid_thw) stays eager
# so multimodal and multi-document varlen batches fall back cleanly. Single-document batch-1 cu_seq_lens_{q,k} are
# validated against [0, seq_len] before acceptance.
_ALLOWED_GRAPH_INPUT_KEYS = frozenset(
    {"input_ids", "attention_mask", "labels", "position_ids", "shift_labels", "cu_seq_lens_q", "cu_seq_lens_k"}
)
# Optimizers that fuse weight updates into backward via per-step learning_rate kwargs are incompatible with replay.
_GRAPH_UNSAFE_OPTIMS = frozenset({"lomo", "adalomo"})
# Reusable pinned staging slots and scalar count for 1-step deferred metric logging.
_PINNED_LOG_SLOTS = 4
# Deferred scalar layout: tr_loss, grad_norm, acc_num, acc_den, entropy_num, input_tokens_delta, output_tokens_delta.
_DEFERRED_SCALAR_COUNT = 7
# Decimal gigabyte divisor for VRAM headroom reporting and thresholds.
_DECIMAL_GB = 1_000_000_000


class GraphEligibility(NamedTuple):
    """Static eligibility verdict for CUDA Graph SFT capture."""

    eligible: bool
    reason: str


class GraphShapeKey(NamedTuple):
    """Cache key for a captured static-shape forward+backward graph pair or full-step mega-graph."""

    batch_size: int
    seq_len: int
    has_mask: bool
    has_shift_labels: bool
    has_num_items: bool
    num_items_dtype: torch.dtype | None
    loss_is_scaled_for_ga: bool
    has_single_doc_varlen: bool = False
    has_varlen_max_lengths: bool = False


@dataclass
class _StaticLossMetrics:
    """Device-resident scalar metric buffers written by the captured forward graph."""

    acc_num: torch.Tensor | None = None
    acc_den: torch.Tensor | None = None
    entropy_num: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None


class FullStepResult(NamedTuple):
    """Device-resident outputs produced by one single-launch full-step CUDA mega-graph replay."""

    loss: torch.Tensor
    grad_norm: torch.Tensor
    skip: torch.Tensor
    acc_num: torch.Tensor | None
    acc_den: torch.Tensor | None
    entropy_num: torch.Tensor | None
    aux_loss: torch.Tensor | None
    attended_tokens: int


@dataclass
class _CapturedGraph:
    """Captured forward+backward pair or single full-step mega-graph and its fixed static buffers."""

    key: GraphShapeKey
    pool: Any
    fwd_graph: Any
    bwd_graph: Any
    static_inputs: dict[str, torch.Tensor]
    static_num_items: torch.Tensor | None
    static_loss_scale: torch.Tensor
    static_ga_divisor: torch.Tensor
    cached_ga_steps: int
    checkpoint_signature: tuple[tuple[bool, Callable | None], ...]
    static_loss: torch.Tensor
    static_metrics: _StaticLossMetrics
    grad_params: list[nn.Parameter]
    grad_buffers: list[torch.Tensor]
    static_scalar_kwargs: dict[str, int] | None = None
    mega_graph: Any = None
    opt_plan: Any = None
    static_grad_norm: torch.Tensor | None = None
    static_skip: torch.Tensor | None = None
    static_grad_scale: torch.Tensor | None = None
    max_grad_norm: float = 0.0
    coat_active: bool = False
    wt_stream_active: bool = False


@dataclass
class _PendingDeferredLog:
    """One logging window queued for 1-step-deferred host read via pinned async D2H copy."""

    step: int
    epoch: float | None
    window_steps: int
    learning_rate: float | None
    start_time: float | None
    has_grad_norm: bool
    has_token_acc: bool
    has_entropy: bool
    attended_tokens: int
    flos_delta: float
    pinned_scalars: torch.Tensor
    copied_event: torch.cuda.Event | None
    settle_verdict: tuple[int, Any] | None
    input_tokens_cpu: torch.Tensor | int | None = None
    output_tokens_cpu: torch.Tensor | int | None = None


def _to_f64_scalar(
    value: torch.Tensor | int | float | None,
    *,
    device: torch.device,
    zero: torch.Tensor,
    present: bool = True,
) -> torch.Tensor:
    if not present or value is None:
        return zero
    if isinstance(value, torch.Tensor):
        return value.detach().reshape(()).to(device=device, dtype=torch.float64)
    return torch.tensor(float(value), device=device, dtype=torch.float64)


class DeferredScalarLogger:
    """1-step deferred scalar loss/grad_norm/metric logger using reusable pinned async D2H staging.

    Eliminates per-step ``.item()`` / ``cudaStreamSynchronize`` stalls between ``optimizer.step()`` and the next
    step's graph launch while preserving exact ``step``, ``epoch``, ``loss``, ``grad_norm``, ``mean_token_accuracy``,
    ``entropy``, ``total_loss_scalar``, token counter deltas, and ``NonFiniteStepGuardMixin`` semantics.
    """

    def __init__(self, *, max_depth: int = 1) -> None:
        self._max_depth = max(1, max_depth)
        self._queue: deque[_PendingDeferredLog] = deque()
        self._free_pinned: list[torch.Tensor] = []
        self._free_events: list[torch.cuda.Event] = []
        self._zero_f64: dict[int, torch.Tensor] = {}

    @property
    def pending_count(self) -> int:
        return len(self._queue)

    def can_defer(self, trainer: Any, tr_loss: torch.Tensor) -> bool:
        """Whether this logging window may defer its host read by one step."""
        if not deferred_metric_logging_enabled():
            return False
        pc = getattr(trainer, "parallelism_config", None)
        if pc is not None and pc.world_size != 1:
            return False
        if not isinstance(tr_loss, torch.Tensor):
            return False
        control = getattr(trainer, "control", None)
        return not (
            control is not None and (control.should_evaluate or control.should_save or control.should_training_stop)
        )

    def enqueue(
        self,
        *,
        tr_loss: torch.Tensor,
        grad_norm: torch.Tensor | float | None,
        token_acc_num: torch.Tensor | float | None,
        token_acc_den: torch.Tensor | float | None,
        entropy_num: torch.Tensor | float | None = None,
        step: int,
        epoch: float | None,
        window_steps: int,
        learning_rate: float | None,
        start_time: float | None,
        attended_tokens: int,
        input_tokens_delta: torch.Tensor | int,
        output_tokens_delta: torch.Tensor | int,
        flos_delta: float,
        settle_verdict: tuple[int, Any] | None = None,
    ) -> None:
        """Queue an async D2H copy of this window's device scalars and zero ``tr_loss`` without syncing."""
        use_cuda = tr_loss.is_cuda
        device = tr_loss.device
        has_grad_norm = grad_norm is not None
        has_token_acc = token_acc_num is not None and token_acc_den is not None
        has_entropy = entropy_num is not None and token_acc_den is not None

        if use_cuda:
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
            zero = self._zero_f64.get(dev_idx)
            if zero is None:
                zero = torch.zeros((), device=device, dtype=torch.float64)
                self._zero_f64[dev_idx] = zero
        else:
            zero = torch.zeros((), device=device, dtype=torch.float64)

        input_tokens_cpu: torch.Tensor | int | None = None
        if not (isinstance(input_tokens_delta, torch.Tensor) and input_tokens_delta.is_cuda):
            input_tokens_cpu = (
                input_tokens_delta.detach().clone()
                if isinstance(input_tokens_delta, torch.Tensor)
                else int(input_tokens_delta)
            )
        output_tokens_cpu: torch.Tensor | int | None = None
        if not (isinstance(output_tokens_delta, torch.Tensor) and output_tokens_delta.is_cuda):
            output_tokens_cpu = (
                output_tokens_delta.detach().clone()
                if isinstance(output_tokens_delta, torch.Tensor)
                else int(output_tokens_delta)
            )

        loss_t = _to_f64_scalar(tr_loss, device=device, zero=zero)
        gn_t = _to_f64_scalar(grad_norm, device=device, zero=zero, present=has_grad_norm)
        acc_n_t = _to_f64_scalar(token_acc_num, device=device, zero=zero, present=has_token_acc)
        acc_d_t = _to_f64_scalar(token_acc_den, device=device, zero=zero, present=has_token_acc or has_entropy)
        ent_n_t = _to_f64_scalar(entropy_num, device=device, zero=zero, present=has_entropy)
        in_tok_t = (
            zero if input_tokens_cpu is not None else _to_f64_scalar(input_tokens_delta, device=device, zero=zero)
        )
        out_tok_t = (
            zero if output_tokens_cpu is not None else _to_f64_scalar(output_tokens_delta, device=device, zero=zero)
        )
        packed = torch.stack((loss_t, gn_t, acc_n_t, acc_d_t, ent_n_t, in_tok_t, out_tok_t))
        pinned = self._acquire_pinned(use_cuda)
        pinned.copy_(packed, non_blocking=use_cuda)

        copied_event: torch.cuda.Event | None = None
        if use_cuda:
            copied_event = self._free_events.pop() if self._free_events else torch.cuda.Event()
            copied_event.record(torch.cuda.current_stream(device))

        tr_loss.zero_()

        self._queue.append(
            _PendingDeferredLog(
                step=step,
                epoch=epoch,
                window_steps=window_steps,
                learning_rate=learning_rate,
                start_time=start_time,
                has_grad_norm=has_grad_norm,
                has_token_acc=has_token_acc,
                has_entropy=has_entropy,
                attended_tokens=attended_tokens,
                flos_delta=flos_delta,
                pinned_scalars=pinned,
                copied_event=copied_event,
                settle_verdict=settle_verdict,
                input_tokens_cpu=input_tokens_cpu,
                output_tokens_cpu=output_tokens_cpu,
            )
        )

    def flush_ready(self, emit_fn: Callable[[dict[str, Any]], None]) -> int:
        """Flush any queued entries whose CUDA D2H event has already completed (zero blocking)."""
        flushed = 0
        while self._queue:
            head = self._queue[0]
            if head.copied_event is not None and not head.copied_event.query():
                break
            self._emit_entry(self._queue.popleft(), emit_fn)
            flushed += 1
        return flushed

    def flush_if_full(self, emit_fn: Callable[[dict[str, Any]], None]) -> int:
        """Ensure queue stays below ``max_depth`` by flushing the oldest entry."""
        flushed = 0
        while len(self._queue) >= self._max_depth:
            self._emit_entry(self._queue.popleft(), emit_fn)
            flushed += 1
        return flushed

    def flush_all(self, emit_fn: Callable[[dict[str, Any]], None]) -> int:
        """Synchronously drain all pending deferred logs in FIFO order."""
        flushed = 0
        while self._queue:
            self._emit_entry(self._queue.popleft(), emit_fn)
            flushed += 1
        return flushed

    def _acquire_pinned(self, use_cuda: bool) -> torch.Tensor:
        if self._free_pinned:
            return self._free_pinned.pop()
        return torch.empty((_DEFERRED_SCALAR_COUNT,), dtype=torch.float64, pin_memory=use_cuda)

    def _release_pinned(self, buf: torch.Tensor) -> None:
        if len(self._free_pinned) < _PINNED_LOG_SLOTS:
            self._free_pinned.append(buf)

    def _emit_entry(self, entry: _PendingDeferredLog, emit_fn: Callable[[dict[str, Any]], None]) -> None:
        if entry.copied_event is not None:
            entry.copied_event.synchronize()
            if len(self._free_events) < _PINNED_LOG_SLOTS:
                self._free_events.append(entry.copied_event)
        vals = entry.pinned_scalars.tolist()
        self._release_pinned(entry.pinned_scalars)

        tr_loss_scalar, grad_norm_scalar, acc_num, acc_den, ent_num, input_tokens_delta, output_tokens_delta = vals
        payload = {
            "step": entry.step,
            "epoch": entry.epoch,
            "window_steps": entry.window_steps,
            "learning_rate": entry.learning_rate,
            "start_time": entry.start_time,
            "tr_loss_scalar": float(tr_loss_scalar),
            "grad_norm": float(grad_norm_scalar) if entry.has_grad_norm else None,
            "mean_token_accuracy": (float(acc_num) / float(acc_den) if acc_den > 0.0 else 0.0)
            if entry.has_token_acc
            else None,
            "entropy": (float(ent_num) / float(acc_den) if acc_den > 0.0 else 0.0) if entry.has_entropy else None,
            "attended_tokens": entry.attended_tokens,
            "input_tokens_delta": (
                int(entry.input_tokens_cpu) if entry.input_tokens_cpu is not None else round(float(input_tokens_delta))
            ),
            "output_tokens_delta": (
                int(entry.output_tokens_cpu)
                if entry.output_tokens_cpu is not None
                else round(float(output_tokens_delta))
            ),
            "flos_delta": entry.flos_delta,
            "settle_verdict": entry.settle_verdict,
        }
        emit_fn(payload)


def _module_dropout(module: nn.Module) -> float:
    """The module's own non-zero dropout rate: a dropout layer's ``p`` or an attention block's ``attention_dropout``."""
    if isinstance(module, nn.modules.dropout._DropoutNd) and module.p > 0:
        return float(module.p)
    attn_drop = getattr(module, "attention_dropout", None)
    if isinstance(attn_drop, (int, float)) and attn_drop > 0:
        return float(attn_drop)
    return 0.0


def _iter_model_configs(config: Any) -> Iterator[tuple[str, Any]]:
    """Yield the root config and any text sub-config once each (media sub-configs never execute in text graphs)."""
    if config is None:
        return
    seen: set[int] = set()
    candidates: list[tuple[str, Any]] = [("config", config)]
    get_text = getattr(config, "get_text_config", None)
    if callable(get_text):
        with contextlib.suppress(Exception):
            text_cfg = get_text()
            if text_cfg is not None:
                candidates.append(("config.text_config", text_cfg))
    text_sub = getattr(config, "text_config", None)
    if text_sub is not None:
        candidates.append(("config.text_config", text_sub))
    for label, cfg in candidates:
        if id(cfg) not in seen:
            seen.add(id(cfg))
            yield label, cfg


def _config_dropout(config: Any) -> tuple[str, float] | None:
    """The first non-zero dropout field on ``config`` or its composite sub-configs."""
    for label, cfg in _iter_model_configs(config):
        for field in ("attention_dropout", "hidden_dropout", "dropout", "resid_pdrop", "embd_pdrop", "attn_pdrop"):
            value = getattr(cfg, field, None)
            if isinstance(value, (int, float)) and value > 0:
                return f"{label}.{field}", float(value)
    return None


def _media_submodule_ids(model: nn.Module) -> set[int]:
    """Module IDs belonging to composite media towers/projectors that text-only CUDA graphs never execute."""
    media_ids: set[int] = set()
    for name in media_module_names(model):
        with contextlib.suppress(AttributeError):
            root = model.get_submodule(name)
            for submodule in root.modules():
                media_ids.add(id(submodule))
    return media_ids


def _active_checkpoint_modules(model: nn.Module) -> set[int]:
    """Module IDs that actively checkpoint their own forward pass, excluding delegating container backbones and
    composite media subgraphs (vision/audio towers never execute in static text-only CUDA graphs).

    HF ``PreTrainedModel.gradient_checkpointing_enable()`` sets ``gradient_checkpointing=True`` on container backbones
    (such as ``MuseGlimmerTextModel`` or ``Qwen3Model``) whose checkpointing is delegated entirely to
    ``GradientCheckpointingLayer`` children. When a checkpointing plan later disables every decoder layer's flag, the
    container flag stays ``True`` without checkpointing anything, so non-layer ancestors of
    ``GradientCheckpointingLayer`` and untouched media blocks are excluded.
    """
    delegating_containers: set[int] = set()
    media_ids = _media_submodule_ids(model)

    def _mark_gc_ancestors(module: nn.Module) -> bool:
        has_gc_descendant = False
        for child in module.children():
            if _mark_gc_ancestors(child):
                has_gc_descendant = True
        if has_gc_descendant and not isinstance(module, GradientCheckpointingLayer):
            delegating_containers.add(id(module))
        return has_gc_descendant or isinstance(module, GradientCheckpointingLayer)

    _mark_gc_ancestors(model)
    return {
        id(module)
        for module in model.modules()
        if module is not model
        and getattr(module, "gradient_checkpointing", False)
        and id(module) not in delegating_containers
        and id(module) not in media_ids
    }


def _dropout_checkpointing_conflict(model: nn.Module) -> str | None:
    """Why non-zero dropout on ``model`` cannot be captured, else None.

    CUDA graph capture supports the CUDA Philox RNG natively, so ``F.dropout`` in an uncheckpointed forward replays
    correctly with the offset advancing per replay (autograd saves the mask the backward graph reads back). Inside a
    gradient-checkpointed region PyTorch's ``F.dropout`` would redraw a mismatched mask on backward recompute unless
    handled by our stateless Philox4x32-7 ``RecomputeScope`` LoRA dropout path
    (:func:`~halo.kernels.fused_lora.is_capture_safe_lora_dropout_module`). Any other non-zero dropout module or
    config-level dropout field inside an active checkpointed module is rejected.
    """
    active_ckpt = _active_checkpoint_modules(model)
    checkpointed = [name for name, module in model.named_modules() if id(module) in active_ckpt]
    if not checkpointed:
        return None
    config_hit = _config_dropout(getattr(model, "config", None))
    if config_hit is not None:
        return (
            f"{config_hit[0]}={config_hit[1]} applies inside gradient-checkpointed layer {checkpointed[0]} "
            "(dropout recompute in a captured backward cannot reproduce the forward's mask)"
        )

    def walk(
        module: nn.Module, prefix: str, inside_checkpoint: bool, enclosing_lora: PeftLoraLinear | None
    ) -> str | None:
        for child_name, child in module.named_children():
            name = f"{prefix}.{child_name}" if prefix else child_name
            child_inside = inside_checkpoint or (id(child) in active_ckpt)
            child_lora = child if isinstance(child, PeftLoraLinear) else enclosing_lora
            if child_inside:
                rate = _module_dropout(child)
                if rate > 0 and not (
                    enclosing_lora is not None and is_capture_safe_lora_dropout_module(enclosing_lora, child)
                ):
                    return (
                        f"{name} dropout rate {rate} sits inside a gradient-checkpointed module (dropout recompute "
                        "in a captured backward cannot reproduce the forward's mask)"
                    )
            hit = walk(child, name, child_inside, child_lora)
            if hit is not None:
                return hit
        return None

    return walk(model, "", False, None)


def _has_mtp_hooks(model: nn.Module) -> bool:
    """Whether any submodule carries an MTP head forward hook."""
    for module in model.modules():
        if getattr(module, "_mtp_head", None) is not None or type(module).__name__.endswith("MTPHead"):
            return True
    return False


def _is_ep_moe_layer(module: nn.Module) -> bool:
    """Structural EP-layer check (avoids importing Triton-backed EP compute modules at load time)."""
    return (
        hasattr(module, "ep_config")
        and hasattr(module, "ep_size")
        and hasattr(module, "expert_tp_size")
        and hasattr(module, "_use_grouped_mm")
    )


def _ep_layer_ineligibility(model: nn.Module) -> str | None:
    """Reason an EP layer on ``model`` cannot run inside a static CUDA graph, else None."""
    for name, module in model.named_modules():
        if _is_ep_moe_layer(module):
            if module.ep_size > 1 or module.expert_tp_size > 1:
                return f"EP layer {name} has ep_size={module.ep_size}, expert_tp_size={module.expert_tp_size}"
            if not getattr(module, "_use_grouped_mm", False):
                return f"EP1 layer {name} runs dynamic per-expert loop (grouped_mm=False)"
            if getattr(module, BALANCING_BIASES_ATTR, None) is not None:
                return f"EP1 layer {name} has active bias-update balancing"
            if getattr(module, "_capture_routing", False) or getattr(module, "_forced_topk_indices", None) is not None:
                return f"EP1 layer {name} has routing capture/replay active"
    return None


def _is_contiguous_positions(position_ids: torch.Tensor, seq_len: int) -> bool:
    """Whether ``position_ids`` is strictly ``0..seq_len-1`` on every row (no packed-document restarts)."""
    if position_ids.ndim != 2 or position_ids.shape[1] != seq_len:
        return False
    expected = torch.arange(seq_len, device=position_ids.device, dtype=position_ids.dtype)
    return bool((position_ids == expected).all())


def _is_full_attention_mask(attention_mask: torch.Tensor, batch_size: int, seq_len: int) -> bool:
    """Whether ``attention_mask`` is a 2D unpadded all-ones mask matching ``(batch_size, seq_len)``."""
    return attention_mask.ndim == 2 and attention_mask.shape == (batch_size, seq_len) and bool(attention_mask.all())


def _is_single_doc_cu_seq_lens(cu_seq_lens: Any, seq_len: int) -> bool:
    """Whether ``cu_seq_lens`` is a 1-document int32 tensor ``[0, seq_len]``."""
    if not isinstance(cu_seq_lens, torch.Tensor):
        return False
    if cu_seq_lens.ndim != 1 or cu_seq_lens.numel() != 2 or cu_seq_lens.dtype != torch.int32:
        return False
    return cu_seq_lens.tolist() == [0, seq_len]


def _is_matching_seq_len_scalar(value: Any, seq_len: int) -> bool:
    """Whether an optional ``max_length_{q,k}`` metadata value is a Python int equal to ``seq_len``."""
    return isinstance(value, int) and not isinstance(value, bool) and value == seq_len


def _accepts_position_ids(model: nn.Module) -> bool:
    """Whether ``model.forward`` accepts a ``position_ids`` keyword argument."""
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False
    return "position_ids" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _has_any_grad(params: list[nn.Parameter]) -> bool:
    return any(param.grad is not None for param in params)


def _vram_headroom_insufficient_reason(
    device: torch.device,
    *,
    min_free_gb: float,
    include_peak_delta: bool,
    observed_peak_delta_bytes: int | None = None,
    mem_get_info: Callable[[Any], tuple[int, int]] | None = None,
    memory_allocated: Callable[[Any], int] | None = None,
    memory_reserved: Callable[[Any], int] | None = None,
    max_memory_allocated: Callable[[Any], int] | None = None,
    empty_cache: Callable[[], None] | None = None,
) -> str | None:
    """Reason free GPU memory is too tight for a private CUDA graph pool, else None.

    Checks ``free + reclaimable_cached`` against ``peak_activation_delta + min_free_gb`` (decimal GB). Prefers
    ``observed_peak_delta_bytes`` captured directly across a matching warmup step before callbacks reset CUDA peak
    stats; falls back to live ``max_memory_allocated - memory_allocated`` when ``include_peak_delta`` is True.
    When total available memory is sufficient but fragmented inside the default caching allocator, calls
    ``empty_cache()`` once so the private graph pool can reserve contiguous blocks cleanly.
    """
    if min_free_gb <= 0.0:
        return None
    if mem_get_info is None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        mem_get_info = torch.cuda.mem_get_info
    if memory_allocated is None:
        memory_allocated = torch.cuda.memory_allocated
    if memory_reserved is None:
        memory_reserved = torch.cuda.memory_reserved
    if max_memory_allocated is None:
        max_memory_allocated = torch.cuda.max_memory_allocated
    if empty_cache is None:
        empty_cache = torch.cuda.empty_cache

    min_free_bytes = int(min_free_gb * _DECIMAL_GB)
    free_bytes, _total_bytes = mem_get_info(device)
    alloc_bytes = int(memory_allocated(device))
    reserved_bytes = int(memory_reserved(device))
    reclaimable_bytes = max(0, reserved_bytes - alloc_bytes)
    avail_bytes = int(free_bytes) + reclaimable_bytes
    live_peak_delta = max(0, int(max_memory_allocated(device)) - alloc_bytes) if include_peak_delta else 0
    peak_delta_bytes = max(int(observed_peak_delta_bytes or 0), live_peak_delta)
    required_bytes = peak_delta_bytes + min_free_bytes

    if avail_bytes < required_bytes:
        return (
            f"free VRAM too tight for CUDA graph pool ({avail_bytes / _DECIMAL_GB:.2f} GB available < "
            f"{required_bytes / _DECIMAL_GB:.2f} GB required; peak_delta={peak_delta_bytes / _DECIMAL_GB:.2f} GB + "
            f"min_free={min_free_gb:.2f} GB)"
        )
    if int(free_bytes) < required_bytes:
        if empty_cache is torch.cuda.empty_cache and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.current_stream(device).synchronize()
        empty_cache()
        free_after, _ = mem_get_info(device)
        if int(free_after) < required_bytes:
            return (
                f"free VRAM too tight for CUDA graph pool after cache release "
                f"({int(free_after) / _DECIMAL_GB:.2f} GB free < {required_bytes / _DECIMAL_GB:.2f} GB required)"
            )
    return None


def resolve_cuda_graph_eligibility(
    model: nn.Module,
    training_args: Any,
    parallelism_config: Any,
    *,
    fsdp_wrapped: bool = False,
    qlora_grad_sync: bool = False,
    accelerator: Any = None,
    label_smoother: Any = None,
    compute_loss_func: Any = None,
    require_cuda: bool = True,
    checkpointing_plan_pending: bool = False,
) -> GraphEligibility:
    """Determine whether a single-GPU SFT run satisfies all zero-drift CUDA Graph capture preconditions."""
    if not cuda_graph_sft_enabled():
        return GraphEligibility(False, "disabled via HALO_CUDA_GRAPH_SFT=0")
    if require_cuda and not torch.cuda.is_available():
        return GraphEligibility(False, "CUDA is not available")
    if is_multi_rank_run():
        return GraphEligibility(False, "multi-rank run (world_size > 1)")
    if parallelism_config is not None:
        if getattr(parallelism_config, "world_size", 1) > 1 or getattr(parallelism_config, "stage_world_size", 1) > 1:
            return GraphEligibility(False, "distributed parallelism active (world_size > 1)")
        if getattr(parallelism_config, "has_ep_group", False):
            return GraphEligibility(False, "multi-rank Expert Parallelism active")
        if getattr(parallelism_config, "is_cp_mode", False):
            return GraphEligibility(False, "Context Parallelism active")
        if getattr(parallelism_config, "is_tp_mode", False):
            return GraphEligibility(False, "Tensor Parallelism active")
        if getattr(parallelism_config, "is_pp_mode", False):
            return GraphEligibility(False, "Pipeline Parallelism active")
    if fsdp_wrapped:
        return GraphEligibility(False, "FSDP2 wrapping active")
    if qlora_grad_sync:
        return GraphEligibility(False, "QLoRA distributed grad sync active")
    if getattr(training_args, "n_gpu", 1) > 1:
        return GraphEligibility(False, "DataParallel (n_gpu > 1) active")
    if getattr(training_args, "torch_compile", False):
        return GraphEligibility(False, "full-model torch_compile is enabled")
    if getattr(training_args, "packing", False) or getattr(training_args, "padding_free", False):
        return GraphEligibility(False, "packing or padding_free produces dynamic sequence layouts")
    if getattr(training_args, "activation_offloading", False):
        return GraphEligibility(False, "activation_offloading is enabled")
    if getattr(training_args, "fp16", False):
        return GraphEligibility(False, "fp16 dynamic loss scaling is incompatible with static graph replay")
    optim_value = str(getattr(training_args, "optim", "") or "").lower()
    if any(token in optim_value for token in _GRAPH_UNSAFE_OPTIMS):
        return GraphEligibility(False, f"optimizer {optim_value!r} updates weights inside backward")
    if accelerator is not None:
        if getattr(accelerator, "scaler", None) is not None:
            return GraphEligibility(False, "GradScaler active on accelerator")
        dist_type = str(getattr(accelerator, "distributed_type", "") or "").upper()
        if "DEEPSPEED" in dist_type or "FSDP" in dist_type:
            return GraphEligibility(False, f"accelerator distributed_type={dist_type}")
    if label_smoother is not None or compute_loss_func is not None:
        return GraphEligibility(False, "custom label_smoother or compute_loss_func active")
    if _has_mtp_hooks(model):
        return GraphEligibility(False, "MTP head hooks active")

    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        return GraphEligibility(False, "model has no trainable parameters")
    devices: set[torch.device] = set()
    for param in trainable:
        if isinstance(param, DTensor):
            return GraphEligibility(False, "model holds DTensor parameters")
        if param.device.type == "meta":
            return GraphEligibility(False, "model holds meta parameters")
        if require_cuda and param.device.type != "cuda":
            return GraphEligibility(False, f"trainable parameter on non-CUDA device {param.device}")
        devices.add(param.device)
    if len(devices) > 1:
        return GraphEligibility(False, f"trainable parameters span multiple devices: {sorted(map(str, devices))}")

    if not checkpointing_plan_pending:
        dropout_conflict = _dropout_checkpointing_conflict(model)
        if dropout_conflict is not None:
            return GraphEligibility(False, f"dropout inside gradient checkpointing ({dropout_conflict})")

    ep_reason = _ep_layer_ineligibility(model)
    if ep_reason is not None:
        return GraphEligibility(False, ep_reason)

    return GraphEligibility(True, "eligible")


def resolve_batch_graph_key(
    inputs: Mapping[str, Any],
    *,
    num_items_in_batch: torch.Tensor | int | float | None,
    loss_is_scaled_for_ga: bool,
) -> tuple[GraphShapeKey | None, bool]:
    """Derive the static ``GraphShapeKey`` for ``inputs`` and whether an all-ones ``attention_mask`` can be dropped.

    Returns ``(None, False)`` when the batch is not static-shape graph-safe (e.g. padded rows, packed document
    restarts, or multimodal tensor keys like ``pixel_values``), causing the caller to fall back cleanly to eager.
    """
    if not isinstance(inputs, Mapping):
        return None, False
    input_ids = inputs.get("input_ids")
    labels = inputs.get("labels")
    if not isinstance(input_ids, torch.Tensor) or not isinstance(labels, torch.Tensor):
        return None, False
    if input_ids.ndim != 2 or labels.shape != input_ids.shape:
        return None, False
    batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if batch_size < 1 or seq_len < 1:
        return None, False

    for key, value in inputs.items():
        if isinstance(value, torch.Tensor) and key not in _ALLOWED_GRAPH_INPUT_KEYS:
            return None, False

    attention_mask = inputs.get("attention_mask")
    drop_mask = False
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor):
            return None, False
        if not _is_full_attention_mask(attention_mask, batch_size, seq_len):
            return None, False
        drop_mask = True

    position_ids = inputs.get("position_ids")
    if position_ids is not None:
        if not isinstance(position_ids, torch.Tensor):
            return None, False
        if position_ids.shape not in ((1, seq_len), (batch_size, seq_len)):
            return None, False
        if not _is_contiguous_positions(position_ids, seq_len):
            return None, False

    shift_labels = inputs.get("shift_labels")
    if shift_labels is not None and (
        not isinstance(shift_labels, torch.Tensor) or shift_labels.shape != input_ids.shape
    ):
        return None, False

    cu_q = inputs.get("cu_seq_lens_q")
    cu_k = inputs.get("cu_seq_lens_k")
    max_q = inputs.get("max_length_q")
    max_k = inputs.get("max_length_k")
    has_any_varlen = any(v is not None for v in (cu_q, cu_k, max_q, max_k))
    has_single_doc_varlen = False
    has_varlen_max_lengths = False
    if has_any_varlen:
        if batch_size != 1 or not (
            _is_single_doc_cu_seq_lens(cu_q, seq_len) and _is_single_doc_cu_seq_lens(cu_k, seq_len)
        ):
            return None, False
        if (max_q is None) != (max_k is None):
            return None, False
        if max_q is not None and not (
            _is_matching_seq_len_scalar(max_q, seq_len) and _is_matching_seq_len_scalar(max_k, seq_len)
        ):
            return None, False
        has_single_doc_varlen = True
        has_varlen_max_lengths = max_q is not None

    has_num_items = num_items_in_batch is not None
    if isinstance(num_items_in_batch, torch.Tensor):
        if num_items_in_batch.numel() != 1:
            return None, False
        num_items_dtype: torch.dtype | None = num_items_in_batch.dtype
    elif has_num_items:
        num_items_dtype = torch.float32
    else:
        num_items_dtype = None

    return (
        GraphShapeKey(
            batch_size=batch_size,
            seq_len=seq_len,
            has_mask=False,
            has_shift_labels=shift_labels is not None,
            has_num_items=has_num_items,
            num_items_dtype=num_items_dtype,
            loss_is_scaled_for_ga=loss_is_scaled_for_ga,
            has_single_doc_varlen=has_single_doc_varlen,
            has_varlen_max_lengths=has_varlen_max_lengths,
        ),
        drop_mask,
    )


def _wrap_checkpoint_no_rng(orig_func: Callable) -> Callable:
    """Wrap a gradient-checkpointing function for CUDA Graph capture: force ``preserve_rng_state=False`` (CPU-side
    ``get_rng_state``/``set_rng_state`` is invalid in capture) and ensure a :class:`RecomputeScope` wraps both passes
    so fused Philox LoRA dropout replays the exact pass-1 GPU seed snapshot during backward recompute."""
    scoped = orig_func if getattr(orig_func, "_ep_scoped", False) else scoped_checkpoint_func(orig_func)

    @functools.wraps(scoped)
    def _wrapped(function: Callable, *args, **kwargs):
        kwargs["preserve_rng_state"] = False
        return scoped(function, *args, **kwargs)

    return _wrapped


def _crosses_cpu_cuda(device_a: torch.device, device_b: torch.device) -> bool:
    types = {device_a.type, device_b.type}
    return "cpu" in types and "cuda" in types


@contextlib.contextmanager
def _host_copy_watchdog() -> Iterator[None]:
    """Raise at the first CPU<->CUDA copy involving an unpinned CPU tensor, traceback pointing at its call site.

    Diagnosis-only helper invoked after a pinned-copy capture failure to localize the offending op; never active during
    normal capture or replay.
    """
    orig_copy = torch.Tensor.copy_
    orig_to = torch.Tensor.to
    orig_cuda = torch.Tensor.cuda
    orig_cpu = torch.Tensor.cpu

    def raise_if_unpinned(cpu_tensor: torch.Tensor, other_device: torch.device, op: str) -> None:
        if not cpu_tensor.is_pinned():
            raise RuntimeError(
                f"unpinned CPU<->CUDA copy in {op}: cpu tensor shape {tuple(cpu_tensor.shape)} "
                f"dtype {cpu_tensor.dtype} -> device {other_device}"
            )

    def checking_copy(self, src, non_blocking=False):
        if _crosses_cpu_cuda(self.device, src.device):
            cpu_tensor = self if self.device.type == "cpu" else src
            raise_if_unpinned(cpu_tensor, src.device if self.device.type == "cpu" else self.device, "Tensor.copy_")
        return orig_copy(self, src, non_blocking=non_blocking)

    def checking_to(self, *args, **kwargs):
        result = orig_to(self, *args, **kwargs)
        if self.device.type != result.device.type and _crosses_cpu_cuda(self.device, result.device):
            cpu_tensor = self if self.device.type == "cpu" else result
            raise_if_unpinned(cpu_tensor, result.device if self.device.type == "cpu" else self.device, "Tensor.to")
        return result

    def checking_cuda(self, *args, **kwargs):
        if self.device.type == "cpu":
            raise_if_unpinned(self, torch.device("cuda"), "Tensor.cuda")
        return orig_cuda(self, *args, **kwargs)

    def checking_cpu(self):
        if self.device.type == "cuda":
            raise RuntimeError(f"CUDA->CPU copy in Tensor.cpu: tensor shape {tuple(self.shape)} dtype {self.dtype}")
        return orig_cpu(self)

    torch.Tensor.copy_ = checking_copy
    torch.Tensor.to = checking_to
    torch.Tensor.cuda = checking_cuda
    torch.Tensor.cpu = checking_cpu
    try:
        with static_muse_chunked_loss(True):
            yield
    finally:
        torch.Tensor.copy_ = orig_copy
        torch.Tensor.to = orig_to
        torch.Tensor.cuda = orig_cuda
        torch.Tensor.cpu = orig_cpu


@contextlib.contextmanager
def _graph_capture_context(model: nn.Module) -> Iterator[None]:
    """Suppress host-syncing guards proved redundant before capture (unpacked positions, zero-dropout checkpoint RNG)."""
    saved_ckpt_funcs: list[tuple[nn.Module, Callable]] = []
    for module in model.modules():
        orig = getattr(module, "_gradient_checkpointing_func", None)
        if orig is not None:
            saved_ckpt_funcs.append((module, orig))
            module._gradient_checkpointing_func = _wrap_checkpoint_no_rng(orig)

    orig_torch_checkpoint = torch_checkpoint.checkpoint
    torch_checkpoint.checkpoint = _wrap_checkpoint_no_rng(orig_torch_checkpoint)

    has_packed_finder = hasattr(masking_utils, "find_packed_sequence_indices")
    orig_find_packed = getattr(masking_utils, "find_packed_sequence_indices", None)
    if has_packed_finder:
        masking_utils.find_packed_sequence_indices = lambda position_ids: None
    try:
        with static_muse_chunked_loss(True):
            yield
    finally:
        if has_packed_finder:
            masking_utils.find_packed_sequence_indices = orig_find_packed
        torch_checkpoint.checkpoint = orig_torch_checkpoint
        for module, orig in saved_ckpt_funcs:
            module._gradient_checkpointing_func = orig


@torch.no_grad()
def _compute_static_loss_metrics(outputs: Any, labels: torch.Tensor | None) -> _StaticLossMetrics:
    """Compute detached scalar SFT metrics on device inside the captured forward graph (zero host syncs)."""
    result = _StaticLossMetrics()
    chunked_metrics = getattr(outputs, "chunked_loss_metrics", None)
    logits = getattr(outputs, "logits", None)
    if chunked_metrics is not None:
        correct, entropy, tokens = chunked_metrics
        device = correct.device if isinstance(correct, torch.Tensor) else None
        result.acc_num = correct.detach() if isinstance(correct, torch.Tensor) else correct
        result.entropy_num = entropy.detach() if isinstance(entropy, torch.Tensor) else entropy
        result.acc_den = (
            tokens.detach()
            if isinstance(tokens, torch.Tensor)
            else torch.tensor(float(tokens), device=device, dtype=torch.float32)
        )
    elif labels is not None and logits is not None:
        shift_logits = logits[:, logits.size(1) - labels.size(1) : -1]
        shift_labels = labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        result.acc_den = mask.sum()
        result.acc_num = ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum()
        result.entropy_num = (entropy_from_logits(shift_logits) * mask).sum()
    elif labels is not None and getattr(outputs, "token_accuracy", None) is not None:
        tokens = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
        accuracy = torch.as_tensor(outputs.token_accuracy, device=tokens.device, dtype=torch.float32)
        result.acc_den = tokens.to(torch.float32)
        result.acc_num = torch.where(tokens > 0, accuracy * result.acc_den, accuracy.new_zeros(()))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        result.aux_loss = aux_loss.detach().mean()
    return result


def _record_replayed_loss_metrics(
    metrics: WorldMetrics, static_metrics: _StaticLossMetrics, *, attended_tokens: int
) -> None:
    """Clone replayed scalar metric tensors into ``WorldMetrics`` so later replays never overwrite pending records."""
    if static_metrics.acc_num is not None and static_metrics.acc_den is not None:
        den = static_metrics.acc_den.detach().clone()
        metrics.fraction("mean_token_accuracy", static_metrics.acc_num.detach().clone(), den)
        if static_metrics.entropy_num is not None:
            metrics.fraction("entropy", static_metrics.entropy_num.detach().clone(), den)
    metrics.sum("attended_tokens", attended_tokens)
    if static_metrics.aux_loss is not None:
        metrics.fraction("aux_loss", static_metrics.aux_loss.detach().clone(), 1)


def _prepare_grad_buffers_for_replay(grad_params: list[nn.Parameter], grad_buffers: list[torch.Tensor]) -> None:
    """Bind persistent static gradient buffers before replay, preserving accumulated gradients across microbatches."""
    if not grad_params:
        return
    if all(param.grad is buf for param, buf in zip(grad_params, grad_buffers, strict=True)):
        return
    if all(param.grad is None for param in grad_params):
        torch._foreach_zero_(grad_buffers)
        for param, buf in zip(grad_params, grad_buffers, strict=True):
            param.grad = buf
        return
    # Mixed state (e.g. an earlier microbatch in the same accumulation window fell back to eager).
    for param, buf in zip(grad_params, grad_buffers, strict=True):
        if param.grad is None:
            buf.zero_()
        elif param.grad is not buf:
            buf.copy_(param.grad)
        param.grad = buf


def _acquire_pinned_stage(
    staging: dict[tuple[str, int], list[tuple[Any, torch.Tensor]]], key: tuple[str, int], like: torch.Tensor
) -> tuple[Any, torch.Tensor]:
    """Acquire an event-guarded pinned CPU buffer safe to overwrite without racing any in-flight H2D DMA."""
    slots = staging.setdefault(key, [])
    for idx, (ev, buf) in enumerate(slots):
        if ev.query():
            slots.pop(idx)
            if buf.shape == like.shape and buf.dtype == like.dtype:
                return ev, buf
            return ev, torch.empty_like(like, device="cpu").pin_memory()
    if len(slots) < _PINNED_LOG_SLOTS:
        return torch.cuda.Event(), torch.empty_like(like, device="cpu").pin_memory()
    ev, buf = slots.pop(0)
    ev.synchronize()
    if buf.shape != like.shape or buf.dtype != like.dtype:
        buf = torch.empty_like(like, device="cpu").pin_memory()
    return ev, buf


def _staged_copy_(
    dst: torch.Tensor,
    src: torch.Tensor,
    *,
    staging: dict[tuple[str, int], list[tuple[Any, torch.Tensor]]] | None,
    stage_key: tuple[str, int],
) -> None:
    """``dst.copy_(src)`` on CUDA, routed through an event-guarded pinned staging buffer when ``src`` is pageable."""
    if src.device.type == "cpu" and dst.device.type == "cuda" and staging is not None and not src.is_pinned():
        ev, stage = _acquire_pinned_stage(staging, stage_key, src)
        stage.copy_(src)
        dst.copy_(stage, non_blocking=True)
        ev.record(torch.cuda.current_stream(dst.device))
        staging[stage_key].append((ev, stage))
        return
    dst.copy_(src, non_blocking=dst.device.type == "cuda")


def _copy_static_inputs(
    static_inputs: dict[str, torch.Tensor],
    inputs: Mapping[str, Any],
    *,
    static_num_items: torch.Tensor | None,
    num_items_in_batch: torch.Tensor | int | float | None,
    pinned_staging: dict[tuple[str, int], list[tuple[Any, torch.Tensor]]] | None = None,
) -> None:
    """Copy incoming microbatch tensors into fixed-address static buffers ahead of graph replay."""
    for key in ("input_ids", "labels", "shift_labels"):
        if key in static_inputs:
            _staged_copy_(
                static_inputs[key], inputs[key], staging=pinned_staging, stage_key=(key, id(static_inputs[key]))
            )
    if static_num_items is not None and num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            src = (
                num_items_in_batch
                if num_items_in_batch.dtype == static_num_items.dtype
                else num_items_in_batch.to(dtype=static_num_items.dtype)
            )
            _staged_copy_(static_num_items, src, staging=pinned_staging, stage_key=("num_items", id(static_num_items)))
        else:
            static_num_items.fill_(num_items_in_batch)


def _trainer_callbacks(trainer: Any) -> tuple[Any, ...]:
    handler = getattr(trainer, "callback_handler", None)
    callbacks = getattr(handler, "callbacks", ())
    if isinstance(callbacks, Mapping):
        return tuple(callbacks.values())
    return tuple(callbacks or ())


def _stepped_optimizer(optimizer: Any) -> Any:
    return getattr(optimizer, "optimizer", optimizer)


def _checkpointing_plan_pending(trainer: Any) -> bool:
    """Whether an active auto checkpointing-plan callback can still mutate layer flags or COAT state (through Step-2
    planning and any scheduled Step-3 refinement)."""
    return any(
        isinstance(callback, GradientCheckpointingPlanCallback) and not callback.is_settled
        for callback in _trainer_callbacks(trainer)
    )


def _has_active_pre_optimizer_step_hook(trainer: Any, optimizer: Any) -> bool:
    """Whether any callback overrides ``on_pre_optimizer_step`` (other than a settled checkpointing-plan callback) or
    the optimizer carries per-instance step pre-hooks that must run strictly between backward and ``optimizer.step``."""
    for callback in _trainer_callbacks(trainer):
        if isinstance(callback, GradientCheckpointingPlanCallback) and callback.is_settled:
            continue
        method = getattr(type(callback), "on_pre_optimizer_step", None)
        if method is not None and method is not TrainerCallback.on_pre_optimizer_step:
            return True
    per_opt_pre_hooks = getattr(optimizer, "_optimizer_step_pre_hooks", None)
    return bool(per_opt_pre_hooks)


def _checkpointing_signature(model: nn.Module) -> tuple[tuple[bool, Callable | None], ...]:
    """The model's mutable text-path checkpoint flags and installed checkpoint functions in stable module order."""
    media_ids = _media_submodule_ids(model)
    return tuple(
        (bool(module.gradient_checkpointing), getattr(module, "_gradient_checkpointing_func", None))
        for module in model.modules()
        if id(module) not in media_ids
        and (hasattr(module, "gradient_checkpointing") or hasattr(module, "_gradient_checkpointing_func"))
    )


def _same_checkpointing_signature(
    left: tuple[tuple[bool, Callable | None], ...], right: tuple[tuple[bool, Callable | None], ...]
) -> bool:
    return len(left) == len(right) and all(
        left_flag == right_flag and left_func is right_func
        for (left_flag, left_func), (right_flag, right_func) in zip(left, right, strict=True)
    )


@contextlib.contextmanager
def _preserve_moe_router_counters(trainer: Any) -> Iterator[None]:
    """Undo router-counter writes made by graph-capture warm-up forwards, keeping counter addresses stable."""
    snapshots: list[tuple[list[torch.Tensor | None], Callable[[list[torch.Tensor | None]], None]]] = []
    for callback in _trainer_callbacks(trainer):
        snapshot = getattr(callback, "snapshot_router_counters", None)
        restore = getattr(callback, "restore_router_counters", None)
        if callable(snapshot) and callable(restore):
            snapshots.append((snapshot(), restore))
    try:
        with static_muse_chunked_loss(True):
            yield
    finally:
        for snapshot, restore in snapshots:
            restore(snapshot)


class CudaGraphSftRunner:
    """Manages static-shape CUDA Graph forward+backward and full-step capture, replay, and automatic eager fallback."""

    def __init__(
        self,
        trainer: Any,
        *,
        warmup_steps: int = DEFAULT_WARMUP_STEPS,
        side_stream_warmup_steps: int = SIDE_STREAM_WARMUP_STEPS,
        max_cached_shapes: int = MAX_CACHED_SHAPES,
    ) -> None:
        self._trainer = trainer
        self._warmup_steps = warmup_steps
        self._side_stream_warmup_steps = side_stream_warmup_steps
        self._max_cached_shapes = max_cached_shapes

        self._graphs: dict[GraphShapeKey, _CapturedGraph] = {}
        self._shape_counts: dict[GraphShapeKey, int] = {}
        self._shape_peak_deltas: dict[GraphShapeKey, int] = {}
        self._failed_keys: set[GraphShapeKey] = set()
        self._static_grads: dict[int, torch.Tensor] = {}
        self._pinned_staging: dict[tuple[str, int], list[tuple[Any, torch.Tensor]]] = {}
        self._accepts_pos_ids: dict[int, bool] = {}
        self._checkpoint_modules: dict[int, tuple[nn.Module, ...]] = {}
        self._trained_model_id: int | None = None
        self._deferred_zero_grad_params: list[nn.Parameter] | None = None
        self._last_fullstep_entry: _CapturedGraph | None = None

        self.replay_steps: int = 0
        self.fullstep_replay_steps: int = 0
        self.eager_steps: int = 0
        self.capture_count: int = 0
        self.capture_failures: int = 0
        self.last_fullstep_result: FullStepResult | None = None

    @property
    def cached_shapes(self) -> tuple[GraphShapeKey, ...]:
        return tuple(self._graphs.keys())

    def mark_fullstep_grads_deferred(self) -> bool:
        """Defer ``model.zero_grad()`` after a full-step mega-graph replay; cleared lazily before any non-replay path."""
        entry = self._last_fullstep_entry
        if entry is None:
            return False
        self._deferred_zero_grad_params = entry.grad_params
        return True

    def flush_deferred_zero_grad(self) -> None:
        """Clear deferred full-step static gradient bindings before eager, capture, eval, save, or shutdown."""
        params, self._deferred_zero_grad_params = self._deferred_zero_grad_params, None
        self._last_fullstep_entry = None
        if params is not None:
            for param in params:
                param.grad = None

    def invalidate_train_mode(self) -> None:
        """Force the next replay to call ``model.train()`` (e.g. after evaluation or checkpointing)."""
        self._trained_model_id = None

    def reset(self) -> None:
        """Release all captured CUDA graphs and persistent static gradient buffers."""
        self.flush_deferred_zero_grad()
        self._graphs.clear()
        self._shape_counts.clear()
        self._shape_peak_deltas.clear()
        self._failed_keys.clear()
        self._static_grads.clear()
        self._pinned_staging.clear()
        self._checkpoint_modules.clear()
        self._trained_model_id = None
        self.last_fullstep_result = None

    def step(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        *,
        num_items_in_batch: torch.Tensor | int | float | None,
        eager_step: Callable[[], torch.Tensor],
    ) -> torch.Tensor:
        """Run one SFT training microbatch via cached CUDA Graph replay, capture after warmup, or eager fallback."""
        self.last_fullstep_result = None
        loss_is_scaled_for_ga = self._resolve_loss_is_scaled_for_ga(num_items_in_batch)
        key, drop_mask = resolve_batch_graph_key(
            inputs,
            num_items_in_batch=num_items_in_batch,
            loss_is_scaled_for_ga=loss_is_scaled_for_ga,
        )
        if key is None or key in self._failed_keys:
            self.flush_deferred_zero_grad()
            self.eager_steps += 1
            return eager_step()

        checkpoint_signature = self._fast_checkpointing_signature(model)
        coat_active = is_coat_actcomp_active(self._trainer)
        wt_stream_active = is_sm120_wt_streaming_active(model)
        entry = self._graphs.get(key)
        if entry is not None and (
            not _same_checkpointing_signature(entry.checkpoint_signature, checkpoint_signature)
            or entry.coat_active != coat_active
            or entry.wt_stream_active != wt_stream_active
            or (entry.mega_graph is not None and not self._can_use_fullstep())
        ):
            self.flush_deferred_zero_grad()
            del self._graphs[key]
            entry = None
        if entry is not None:
            return self._replay(entry, model, inputs, num_items_in_batch=num_items_in_batch)

        self.flush_deferred_zero_grad()
        if len(self._graphs) >= self._max_cached_shapes:
            self.eager_steps += 1
            return eager_step()

        seen = self._shape_counts.get(key, 0) + 1
        self._shape_counts[key] = seen
        if seen <= self._warmup_steps:
            self.eager_steps += 1
            return self._run_warmup_eager_step(key, model, eager_step)

        trainable = [param for param in model.parameters() if param.requires_grad]
        # Only capture on microbatch 0 (no pre-existing grads) so warmup never perturbs accumulated gradients.
        if _checkpointing_plan_pending(self._trainer):
            self.eager_steps += 1
            return self._run_warmup_eager_step(key, model, eager_step)
        if _has_any_grad(trainable):
            self.eager_steps += 1
            return eager_step()

        # Re-checked at capture time: an auto checkpointing plan settles (and mutates layer flags) after the runner
        # was built, so the build-time eligibility scan cannot see the final checkpointed layout.
        dropout_conflict = _dropout_checkpointing_conflict(model)
        if dropout_conflict is not None:
            self._failed_keys.add(key)
            if is_global_main_process():
                logger.warning(f"CUDA Graph capture disabled for this shape: dropout conflict: {dropout_conflict}")
            self.eager_steps += 1
            return eager_step()

        vram_reason = self._check_vram_headroom(trainable[0].device, key=key)
        if vram_reason is not None:
            self._failed_keys.add(key)
            if is_global_main_process():
                logger.warning(
                    f"CUDA Graph capture skipped for batch={key.batch_size}, seq={key.seq_len}: {vram_reason}"
                )
            self.eager_steps += 1
            return eager_step()

        entry = self._try_capture(
            key,
            model,
            inputs,
            trainable=trainable,
            num_items_in_batch=num_items_in_batch,
            drop_mask=drop_mask,
            coat_active=coat_active,
        )
        if entry is None:
            self.eager_steps += 1
            return eager_step()

        self._graphs[key] = entry
        self.capture_count += 1
        return self._replay(entry, model, inputs, num_items_in_batch=num_items_in_batch)

    def _fast_checkpointing_signature(self, model: nn.Module) -> tuple[tuple[bool, Callable | None], ...]:
        """Compute :func:`_checkpointing_signature` over cached text-path checkpoint-capable modules instead of walking
        the full module tree every step."""
        model_id = id(model)
        modules = self._checkpoint_modules.get(model_id)
        if modules is None:
            media_ids = _media_submodule_ids(model)
            modules = tuple(
                module
                for module in model.modules()
                if id(module) not in media_ids
                and (hasattr(module, "gradient_checkpointing") or hasattr(module, "_gradient_checkpointing_func"))
            )
            self._checkpoint_modules[model_id] = modules
        return tuple(
            (
                bool(getattr(module, "gradient_checkpointing", False)),
                getattr(module, "_gradient_checkpointing_func", None),
            )
            for module in modules
        )

    def _can_use_fullstep(self) -> bool:
        """Whether this step qualifies for single-launch full-step mega-graph capture (including optimizer step)."""
        if not fullstep_cuda_graph_enabled():
            return False
        trainer = self._trainer
        args = getattr(trainer, "args", None)
        if args is None or getattr(args, "gradient_accumulation_steps", 1) != 1:
            return False
        if max(1, int(getattr(trainer, "current_gradient_accumulation_steps", 1))) != 1:
            return False
        if not getattr(getattr(trainer, "accelerator", None), "sync_gradients", True):
            return False
        if getattr(trainer, "_materializing_optimizer_state", False):
            return False
        opt = _stepped_optimizer(getattr(trainer, "optimizer", None))
        if opt is None or not hasattr(opt, "build_cuda_graph_plan"):
            return False
        return not _has_active_pre_optimizer_step_hook(trainer, opt)

    def _run_warmup_eager_step(
        self, key: GraphShapeKey, model: nn.Module, eager_step: Callable[[], torch.Tensor]
    ) -> torch.Tensor:
        """Run one eager warmup step and record its live peak activation delta before callbacks reset peak stats."""
        device = next((p.device for p in model.parameters() if p.requires_grad), None)
        can_sample_cuda = device is not None and device.type == "cuda" and torch.cuda.is_available()
        before_alloc = int(torch.cuda.memory_allocated(device)) if can_sample_cuda else 0
        out = eager_step()
        if can_sample_cuda:
            peak_after = int(torch.cuda.max_memory_allocated(device))
            delta = max(0, peak_after - before_alloc)
            if delta > self._shape_peak_deltas.get(key, 0):
                self._shape_peak_deltas[key] = delta
        return out

    def _check_vram_headroom(self, device: torch.device, *, key: GraphShapeKey | None = None) -> str | None:
        """Verify free device memory can host this shape's graph pool overhead without risking OOM."""
        observed = self._shape_peak_deltas.get(key) if key is not None else None
        return _vram_headroom_insufficient_reason(
            device,
            min_free_gb=cuda_graph_min_free_gb(),
            include_peak_delta=not self._graphs,
            observed_peak_delta_bytes=observed,
        )

    def _resolve_loss_is_scaled_for_ga(self, num_items_in_batch: Any) -> bool:
        trainer = self._trainer
        flag = getattr(trainer, "loss_is_scaled_for_ga", None)
        if flag is not None:
            return bool(flag)
        return bool(
            (getattr(trainer, "model_accepts_loss_kwargs", False) and num_items_in_batch is not None)
            or getattr(trainer, "compute_loss_func", None) is not None
        )

    def _model_accepts_position_ids(self, model: nn.Module) -> bool:
        model_id = id(model)
        if model_id not in self._accepts_pos_ids:
            self._accepts_pos_ids[model_id] = _accepts_position_ids(model)
        return self._accepts_pos_ids[model_id]

    def _build_static_inputs(
        self,
        model: nn.Module,
        prepared_inputs: Mapping[str, Any],
        key: GraphShapeKey,
        *,
        drop_mask: bool,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
        static: dict[str, torch.Tensor] = {
            "input_ids": prepared_inputs["input_ids"].detach().to(device=device).contiguous().clone(),
            "labels": prepared_inputs["labels"].detach().to(device=device).contiguous().clone(),
        }
        scalar_kwargs: dict[str, int] = {}
        if key.has_shift_labels:
            static["shift_labels"] = prepared_inputs["shift_labels"].detach().to(device=device).contiguous().clone()
        if "position_ids" in prepared_inputs and isinstance(prepared_inputs["position_ids"], torch.Tensor):
            static["position_ids"] = prepared_inputs["position_ids"].detach().to(device=device).contiguous().clone()
        elif self._model_accepts_position_ids(model):
            # Constant [1, seq_len] positions match transformers' cache_position.unsqueeze(0) without per-step allocs.
            static["position_ids"] = torch.arange(key.seq_len, device=device, dtype=torch.long).unsqueeze(0)
        if key.has_single_doc_varlen:
            cu_seq_lens = torch.tensor([0, key.seq_len], device=device, dtype=torch.int32)
            static["cu_seq_lens_q"] = cu_seq_lens
            static["cu_seq_lens_k"] = cu_seq_lens
            for name in ("max_length_q", "max_length_k"):
                if prepared_inputs.get(name) is not None:
                    scalar_kwargs[name] = int(prepared_inputs[name])
        if not drop_mask and "attention_mask" in prepared_inputs and prepared_inputs["attention_mask"] is not None:
            static["attention_mask"] = (
                prepared_inputs["attention_mask"].detach().to(device=device).contiguous().clone()
            )
        return static, scalar_kwargs

    def _resolve_single_pass_lm_head_scale(self, static_loss_scale: torch.Tensor) -> torch.Tensor | None:
        """Return ``static_loss_scale`` when ``_forward_and_scale`` guarantees it is the exact incoming ``grad_loss``."""
        trainer = self._trainer
        args = getattr(trainer, "args", None)
        acc = getattr(trainer, "accelerator", None)
        if (
            getattr(args, "n_gpu", 1) > 1
            or getattr(args, "fp16", False)
            or getattr(acc, "num_processes", 1) != 1
            or getattr(acc, "scaler", None) is not None
            or getattr(trainer, "label_smoother", None) is not None
            or getattr(trainer, "compute_loss_func", None) is not None
        ):
            return None
        return static_loss_scale

    def _forward_and_scale(
        self,
        model: nn.Module,
        static_inputs: dict[str, torch.Tensor],
        *,
        static_scalar_kwargs: Mapping[str, int] | None = None,
        static_num_items: torch.Tensor | None,
        static_loss_scale: torch.Tensor,
        static_ga_divisor: torch.Tensor,
        loss_is_scaled_for_ga: bool,
    ) -> tuple[torch.Tensor, _StaticLossMetrics]:
        trainer = self._trainer
        call_inputs: dict[str, Any] = {**static_inputs, "use_cache": False}
        if static_scalar_kwargs:
            call_inputs.update(static_scalar_kwargs)
        trainer._add_trl_forward_inputs(call_inputs, None)
        single_pass_scale = self._resolve_single_pass_lm_head_scale(static_loss_scale)
        with (
            trainer.compute_loss_context_manager(),
            muse_single_pass_lm_head_scale(single_pass_scale, guaranteed=True),
        ):
            loss, outputs = trainer._forward_sft_loss(
                model,
                call_inputs,
                num_items_in_batch=static_num_items,
                record_metrics=False,
                accumulation_divisor=static_ga_divisor,
            )
            if loss.dtype != torch.float32:
                loss = loss.float()
            if not loss_is_scaled_for_ga:
                loss = loss * static_loss_scale
        static_metrics = _compute_static_loss_metrics(outputs, static_inputs.get("labels"))
        return loss, static_metrics

    def _record_fullstep_capture_body(
        self,
        *,
        model: nn.Module,
        static_inputs: dict[str, torch.Tensor],
        static_scalar_kwargs: Mapping[str, int] | None = None,
        static_num_items: torch.Tensor | None,
        static_loss_scale: torch.Tensor,
        static_ga_divisor: torch.Tensor,
        loss_is_scaled_for_ga: bool,
        grad_buffers: list[torch.Tensor],
        opt_plan: Any,
        static_grad_norm: torch.Tensor,
        static_skip: torch.Tensor,
        static_grad_scale: torch.Tensor | None,
        max_grad_norm: float,
        device: torch.device,
        require_capturing: bool = True,
    ) -> tuple[torch.Tensor, _StaticLossMetrics]:
        """Record one complete step (zero grads -> fwd -> bwd -> grad norm/clip -> on-device optimizer) inside an
        active CUDA stream capture. Refuses to execute when ``require_capturing=True`` and stream capture is inactive
        so capture can never mutate live weights before ``mega_graph.replay()``."""
        if require_capturing and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            raise RuntimeError(
                "Full-step CUDA mega-graph capture body requires an active CUDA stream capture; refusing eager "
                "execution to prevent double optimizer updates."
            )
        if grad_buffers:
            torch._foreach_zero_(grad_buffers)
        captured_loss, static_metrics = self._forward_and_scale(
            model,
            static_inputs,
            static_scalar_kwargs=static_scalar_kwargs,
            static_num_items=static_num_items,
            static_loss_scale=static_loss_scale,
            static_ga_divisor=static_ga_divisor,
            loss_is_scaled_for_ga=loss_is_scaled_for_ga,
        )
        captured_loss.backward()
        join_sm120_wt_copy_streams(device)
        total_norm = local_grad_norm_sq(grad_buffers, device=device).sqrt()
        static_grad_norm.copy_(total_norm)
        static_skip.copy_(torch.isfinite(total_norm).logical_not())
        if static_grad_scale is not None:
            static_grad_scale.copy_(clip_coefficient(max_grad_norm, total_norm))
        opt_plan.record_step()
        return captured_loss, static_metrics

    def _try_capture(
        self,
        key: GraphShapeKey,
        model: nn.Module,
        inputs: Mapping[str, Any],
        *,
        trainable: list[nn.Parameter],
        num_items_in_batch: torch.Tensor | int | float | None,
        drop_mask: bool,
        coat_active: bool = False,
    ) -> _CapturedGraph | None:
        trainer = self._trainer
        device = trainable[0].device
        if coat_active and device.type == "cuda" and torch.cuda.is_available():
            warm_coat_actcomp_kernels(device)
        if fused_lora_dropout_enabled() and device.type == "cuda" and torch.cuda.is_available():
            for warm_dtype in dict.fromkeys((torch.bfloat16, trainable[0].dtype)):
                warm_lora_dropout_kernels(device, dtype=warm_dtype)
        ga_steps = max(1, int(getattr(trainer, "current_gradient_accumulation_steps", 1)))
        want_fullstep = self._can_use_fullstep()
        max_grad_norm = float(getattr(getattr(trainer, "args", None), "max_grad_norm", 0.0) or 0.0)
        optimizer = _stepped_optimizer(getattr(trainer, "optimizer", None))
        model.train()
        if hasattr(trainer.optimizer, "train") and callable(trainer.optimizer.train):
            trainer.optimizer.train()

        prepared_inputs = trainer._prepare_inputs(dict(inputs))
        static_inputs, static_scalar_kwargs = self._build_static_inputs(
            model, prepared_inputs, key, drop_mask=drop_mask, device=device
        )

        static_num_items: torch.Tensor | None = None
        if key.has_num_items:
            if isinstance(num_items_in_batch, torch.Tensor):
                static_num_items = num_items_in_batch.detach().to(device=device).clone()
            else:
                static_num_items = torch.tensor(num_items_in_batch, device=device, dtype=torch.float32)

        scale_val = 1.0 if key.loss_is_scaled_for_ga else (1.0 / ga_steps)
        static_loss_scale = torch.tensor(scale_val, device=device, dtype=torch.float32)
        static_ga_divisor = torch.tensor(float(ga_steps), device=device, dtype=torch.float32)

        # Drain and flush default-stream cached blocks before switching to a fresh capture_stream: CUDACachingAllocator
        # segregates free blocks by stream, so unreleased eager-step or offloaded-W^T segments would double-reserve.
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.current_stream(device).synchronize()
            torch.cuda.empty_cache()

        capture_stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        fwd_graph = None
        bwd_graph = None
        mega_graph = None
        opt_plan = None
        static_grad_norm: torch.Tensor | None = None
        static_skip: torch.Tensor | None = None
        static_grad_scale: torch.Tensor | None = None
        grad_params: list[nn.Parameter] = []
        grad_buffers: list[torch.Tensor] = []
        newly_allocated_grad_pids: list[int] = []
        loss = None
        captured_loss = None

        try:
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with (
                _graph_capture_context(model),
                coat_actcomp_context(model, enabled=coat_active),
                torch.random.fork_rng(devices=[device]),
            ):
                with (
                    torch.cuda.stream(capture_stream),
                    _preserve_moe_router_counters(trainer),
                    preserve_sm120_sr_seed_counter(device),
                    preserve_lora_dropout_seed_counter(device),
                ):
                    # Pass 1 on side stream discovers active trainable parameters receiving gradients (e.g. text LoRA
                    # adapters on a VLM composite while frozen vision weights stay untouched).
                    loss, _ = self._forward_and_scale(
                        model,
                        static_inputs,
                        static_scalar_kwargs=static_scalar_kwargs,
                        static_num_items=static_num_items,
                        static_loss_scale=static_loss_scale,
                        static_ga_divisor=static_ga_divisor,
                        loss_is_scaled_for_ga=key.loss_is_scaled_for_ga,
                    )
                    loss.backward()
                    grad_params = [param for param in trainable if param.grad is not None]
                    grad_buffers = []
                    for param in grad_params:
                        pid = id(param)
                        buf = self._static_grads.get(pid)
                        if buf is None or buf.shape != param.shape or buf.dtype != param.dtype:
                            buf = torch.zeros_like(param)
                            self._static_grads[pid] = buf
                            newly_allocated_grad_pids.append(pid)
                        param.grad = buf
                        grad_buffers.append(buf)
                    if grad_buffers:
                        torch._foreach_zero_(grad_buffers)

                    if want_fullstep and optimizer is not None and grad_buffers:
                        # static_skip starts True until the first replay writes the live finiteness verdict; capture
                        # itself never executes (enforced by _record_fullstep_capture_body).
                        static_grad_norm = torch.zeros((), device=device, dtype=torch.float32)
                        static_skip = torch.ones((), device=device, dtype=torch.bool)
                        static_grad_scale = (
                            torch.ones((), device=device, dtype=torch.float32)
                            if is_clipping_enabled(max_grad_norm)
                            else None
                        )
                        opt_plan = optimizer.build_cuda_graph_plan(
                            grad_scale_buf=static_grad_scale,
                            skip_buf=static_skip,
                        )
                        if opt_plan is None:
                            static_grad_norm = static_skip = static_grad_scale = None

                    # Additional side-stream warmup passes prime AccumulateGrad in-place add_ kernels, FA4 Sm120
                    # forward/backward kernels, grad-norm, skipped AdamWBF16 launch (zero writes), and allocator pools.
                    w_skip_true = torch.ones((), device=device, dtype=torch.bool) if opt_plan is not None else None
                    for _ in range(max(1, self._side_stream_warmup_steps)):
                        loss, _ = self._forward_and_scale(
                            model,
                            static_inputs,
                            static_scalar_kwargs=static_scalar_kwargs,
                            static_num_items=static_num_items,
                            static_loss_scale=static_loss_scale,
                            static_ga_divisor=static_ga_divisor,
                            loss_is_scaled_for_ga=key.loss_is_scaled_for_ga,
                        )
                        loss.backward()
                        if opt_plan is not None:
                            w_norm = local_grad_norm_sq(grad_buffers, device=device).sqrt()
                            if static_grad_scale is not None:
                                _ = clip_coefficient(max_grad_norm, w_norm)
                            opt_plan.record_step(skip_override=w_skip_true)
                        if grad_buffers:
                            torch._foreach_zero_(grad_buffers)

                # Release default-pool activations retained by side-stream warmup before allocating the private CUDA
                # graph pool so tight single-GPU memory budgets (e.g. 4k-32k checkpointed runs) never double-allocate.
                del loss
                loss = None
                if device.type == "cuda" and torch.cuda.is_available():
                    capture_stream.synchronize()
                    torch.cuda.empty_cache()

                # Outer stream guard ensures a failed capture_end() never leaks capture_stream as active.
                with torch.cuda.stream(capture_stream):
                    if opt_plan is not None and static_grad_norm is not None and static_skip is not None:
                        mega_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            mega_graph, pool=pool, stream=capture_stream, capture_error_mode="thread_local"
                        ):
                            captured_loss, static_metrics = self._record_fullstep_capture_body(
                                model=model,
                                static_inputs=static_inputs,
                                static_scalar_kwargs=static_scalar_kwargs,
                                static_num_items=static_num_items,
                                static_loss_scale=static_loss_scale,
                                static_ga_divisor=static_ga_divisor,
                                loss_is_scaled_for_ga=key.loss_is_scaled_for_ga,
                                grad_buffers=grad_buffers,
                                opt_plan=opt_plan,
                                static_grad_norm=static_grad_norm,
                                static_skip=static_skip,
                                static_grad_scale=static_grad_scale,
                                max_grad_norm=max_grad_norm,
                                device=device,
                                require_capturing=True,
                            )
                    else:
                        fwd_graph = torch.cuda.CUDAGraph()
                        bwd_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            fwd_graph, pool=pool, stream=capture_stream, capture_error_mode="thread_local"
                        ):
                            captured_loss, static_metrics = self._forward_and_scale(
                                model,
                                static_inputs,
                                static_scalar_kwargs=static_scalar_kwargs,
                                static_num_items=static_num_items,
                                static_loss_scale=static_loss_scale,
                                static_ga_divisor=static_ga_divisor,
                                loss_is_scaled_for_ga=key.loss_is_scaled_for_ga,
                            )
                        with torch.cuda.graph(
                            bwd_graph, pool=pool, stream=capture_stream, capture_error_mode="thread_local"
                        ):
                            captured_loss.backward()
                            join_sm120_wt_copy_streams(device)

            torch.cuda.current_stream(device).wait_stream(capture_stream)
            static_loss = captured_loss.detach()
            captured_loss = None
            # Clear parameter grads so the immediately following replay starts cleanly from microbatch 0.
            for param in trainable:
                param.grad = None
            if is_global_main_process():
                kind = "single full-step CUDA mega-graph" if mega_graph is not None else "SFT CUDA graph pair"
                logger.info(
                    f"Captured {kind} for batch={key.batch_size}, seq={key.seq_len} "
                    f"({len(grad_params)} trainable grad buffers)"
                )
            return _CapturedGraph(
                key=key,
                pool=pool,
                fwd_graph=fwd_graph,
                bwd_graph=bwd_graph,
                static_inputs=static_inputs,
                static_scalar_kwargs=static_scalar_kwargs,
                static_num_items=static_num_items,
                static_loss_scale=static_loss_scale,
                static_ga_divisor=static_ga_divisor,
                cached_ga_steps=ga_steps,
                checkpoint_signature=_checkpointing_signature(model),
                static_loss=static_loss,
                static_metrics=static_metrics,
                grad_params=grad_params,
                grad_buffers=grad_buffers,
                mega_graph=mega_graph,
                opt_plan=opt_plan,
                static_grad_norm=static_grad_norm,
                static_skip=static_skip,
                static_grad_scale=static_grad_scale,
                max_grad_norm=max_grad_norm,
                coat_active=coat_active,
                wt_stream_active=is_sm120_wt_streaming_active(model),
            )
        except Exception as exc:
            self.capture_failures += 1
            self._failed_keys.add(key)
            for param in trainable:
                param.grad = None
            diagnosis = ""
            if "pinned" in str(exc):
                diagnosis = self._diagnose_host_copy(
                    model,
                    static_inputs,
                    static_scalar_kwargs=static_scalar_kwargs,
                    static_num_items=static_num_items,
                    static_loss_scale=static_loss_scale,
                    static_ga_divisor=static_ga_divisor,
                    loss_is_scaled_for_ga=key.loss_is_scaled_for_ga,
                )
                for param in trainable:
                    param.grad = None
            # Release every provisional static buffer and graph handle before emptying cache for eager retry.
            for pid in newly_allocated_grad_pids:
                self._static_grads.pop(pid, None)
            grad_buffers.clear()
            del (
                fwd_graph,
                bwd_graph,
                mega_graph,
                opt_plan,
                pool,
                capture_stream,
                static_inputs,
                static_num_items,
                static_loss_scale,
                static_ga_divisor,
                static_grad_norm,
                static_skip,
                static_grad_scale,
                loss,
                captured_loss,
            )
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            if is_global_main_process():
                logger.warning(
                    f"CUDA Graph capture fell back to eager for batch={key.batch_size}, seq={key.seq_len}: "
                    f"{type(exc).__name__}: {exc}{diagnosis}"
                )
            return None

    def _diagnose_host_copy(
        self,
        model: nn.Module,
        static_inputs: dict[str, torch.Tensor],
        *,
        static_scalar_kwargs: Mapping[str, int] | None = None,
        static_num_items: torch.Tensor | None,
        static_loss_scale: torch.Tensor,
        static_ga_divisor: torch.Tensor,
        loss_is_scaled_for_ga: bool,
    ) -> str:
        """Re-run a pinned-copy capture failure's forward under :func:`_host_copy_watchdog` and name the exact copy."""
        try:
            with _host_copy_watchdog():
                self._forward_and_scale(
                    model,
                    static_inputs,
                    static_scalar_kwargs=static_scalar_kwargs,
                    static_num_items=static_num_items,
                    static_loss_scale=static_loss_scale,
                    static_ga_divisor=static_ga_divisor,
                    loss_is_scaled_for_ga=loss_is_scaled_for_ga,
                )
        except RuntimeError as copy_exc:
            frames = traceback.format_tb(copy_exc.__traceback__)
            site = "".join(frames[-4:]).strip().replace("\n", " ; ")
            return f" | host-copy diagnosis: {copy_exc} at {site}"
        except Exception:
            return " | host-copy diagnosis: rerun failed before reaching the copy"
        return " | host-copy diagnosis: no unpinned copy in the forward — check the backward pass"

    def _replay(
        self,
        entry: _CapturedGraph,
        model: nn.Module,
        inputs: Mapping[str, Any],
        *,
        num_items_in_batch: torch.Tensor | int | float | None,
    ) -> torch.Tensor:
        trainer = self._trainer
        model_id = id(model)
        if not model.training or self._trained_model_id != model_id:
            model.train()
            self._trained_model_id = model_id
        if hasattr(trainer.optimizer, "train") and callable(trainer.optimizer.train):
            trainer.optimizer.train()

        _copy_static_inputs(
            entry.static_inputs,
            inputs,
            static_num_items=entry.static_num_items,
            num_items_in_batch=num_items_in_batch,
            pinned_staging=self._pinned_staging,
        )
        ga_steps = max(1, int(getattr(trainer, "current_gradient_accumulation_steps", 1)))
        if ga_steps != entry.cached_ga_steps:
            entry.static_ga_divisor.fill_(float(ga_steps))
            if not entry.key.loss_is_scaled_for_ga:
                entry.static_loss_scale.fill_(1.0 / ga_steps)
            entry.cached_ga_steps = ga_steps

        if entry.mega_graph is not None and entry.opt_plan is not None:
            if self._deferred_zero_grad_params is entry.grad_params:
                self._deferred_zero_grad_params = None
            else:
                if self._deferred_zero_grad_params is not None:
                    self.flush_deferred_zero_grad()
                for param, buf in zip(entry.grad_params, entry.grad_buffers, strict=True):
                    if param.grad is not buf:
                        param.grad = buf
            entry.opt_plan.prepare_next_step()
            entry.mega_graph.replay()
            entry.opt_plan.commit_host_step(record_skip_rollback=True)
            self._last_fullstep_entry = entry
            self.fullstep_replay_steps += 1
            self.replay_steps += 1
            self.last_fullstep_result = FullStepResult(
                loss=entry.static_loss,
                grad_norm=entry.static_grad_norm,
                skip=entry.static_skip,
                acc_num=entry.static_metrics.acc_num,
                acc_den=entry.static_metrics.acc_den,
                entropy_num=entry.static_metrics.entropy_num,
                aux_loss=entry.static_metrics.aux_loss,
                attended_tokens=entry.key.batch_size * entry.key.seq_len,
            )
            return entry.static_loss.detach()

        self.flush_deferred_zero_grad()
        _prepare_grad_buffers_for_replay(entry.grad_params, entry.grad_buffers)
        entry.fwd_graph.replay()
        entry.bwd_graph.replay()

        if getattr(trainer, "RECORDS_LOSS_METRICS", False):
            _record_replayed_loss_metrics(
                trainer._loss_metrics["train"],
                entry.static_metrics,
                attended_tokens=entry.key.batch_size * entry.key.seq_len,
            )
        self.replay_steps += 1
        return entry.static_loss.detach().clone()


def supports_cuda_graph_for_trainer(trainer: Any, *, base_trainer_cls: type) -> bool:
    """Whether ``trainer``'s class directly opts into SFT CUDA Graph capture without overriding ``compute_loss``."""
    return (
        bool(vars(type(trainer)).get("SUPPORTS_CUDA_GRAPH_SFT", False))
        and type(trainer).compute_loss is base_trainer_cls.compute_loss
    )


def build_cuda_graph_runner(
    trainer: Any,
    *,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
    side_stream_warmup_steps: int = SIDE_STREAM_WARMUP_STEPS,
    max_cached_shapes: int = MAX_CACHED_SHAPES,
) -> CudaGraphSftRunner | None:
    """Build a :class:`CudaGraphSftRunner` when ``trainer`` satisfies all single-GPU static CUDA Graph gates."""
    eligibility = resolve_cuda_graph_eligibility(
        trainer.model,
        trainer.args,
        getattr(trainer, "parallelism_config", None),
        fsdp_wrapped=bool(getattr(trainer, "_fsdp_wrapped", False)),
        qlora_grad_sync=bool(getattr(trainer, "_qlora_grad_sync", False)),
        accelerator=getattr(trainer, "accelerator", None),
        label_smoother=getattr(trainer, "label_smoother", None),
        compute_loss_func=getattr(trainer, "compute_loss_func", None),
        checkpointing_plan_pending=_checkpointing_plan_pending(trainer),
    )
    if not eligibility.eligible:
        if is_global_main_process():
            log_fn = logger.info if "dropout inside gradient checkpointing" in eligibility.reason else logger.debug
            log_fn(f"SFT CUDA Graph runner inactive: {eligibility.reason}")
        return None
    if is_global_main_process():
        logger.info("SFT static CUDA Graph runner armed (single-GPU, zero-drift safety gates passed)")
    return CudaGraphSftRunner(
        trainer,
        warmup_steps=warmup_steps,
        side_stream_warmup_steps=side_stream_warmup_steps,
        max_cached_shapes=max_cached_shapes,
    )


_LORA_DROPOUT_RNG_HOOK_ATTR = "_halo_lora_dropout_rng_hook"


def _lora_dropout_rng_sidecar_path(trainer: Any, directory: str) -> str:
    world_size = int(getattr(getattr(trainer, "args", None), "world_size", 1) or 1)
    if world_size <= 1:
        return os.path.join(directory, "rng_state_lora_dropout.pth")
    process_index = int(getattr(getattr(trainer, "args", None), "process_index", 0) or 0)
    return os.path.join(directory, f"rng_state_lora_dropout_{process_index}.pth")


def install_lora_dropout_rng_checkpoint_hooks() -> None:
    """Idempotently wrap ``Trainer._save_rng_state`` / ``_load_rng_state`` to persist and restore per-device Philox
    LoRA dropout seed counters alongside rank-local RNG sidecars (``rng_state_lora_dropout*.pth``)."""
    orig_save = Trainer._save_rng_state
    orig_load = Trainer._load_rng_state
    if getattr(orig_save, _LORA_DROPOUT_RNG_HOOK_ATTR, False):
        return

    @functools.wraps(orig_save)
    def _save_with_lora_dropout(self, output_dir: str) -> None:
        orig_save(self, output_dir)
        state = lora_dropout_rng_state()
        if state:
            os.makedirs(output_dir, exist_ok=True)
            torch.save(state, _lora_dropout_rng_sidecar_path(self, output_dir))

    @functools.wraps(orig_load)
    def _load_with_lora_dropout(self, checkpoint: str | None) -> None:
        orig_load(self, checkpoint)
        if not checkpoint:
            return
        sidecar = _lora_dropout_rng_sidecar_path(self, checkpoint)
        if os.path.isfile(sidecar):
            load_lora_dropout_rng_state(torch.load(sidecar, weights_only=True))

    setattr(_save_with_lora_dropout, _LORA_DROPOUT_RNG_HOOK_ATTR, True)
    setattr(_load_with_lora_dropout, _LORA_DROPOUT_RNG_HOOK_ATTR, True)
    Trainer._save_rng_state = _save_with_lora_dropout
    Trainer._load_rng_state = _load_with_lora_dropout


install_lora_dropout_rng_checkpoint_hooks()
