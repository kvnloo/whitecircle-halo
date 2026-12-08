"""Bound the logits and frozen media weights of an unsharded Muse Glimmer training forward."""

import contextlib
import math
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from functools import wraps

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerCausalLMOutputWithPast,
    MuseGlimmerForConditionalGeneration,
)
from trl.trainer.utils import entropy_from_logits

from halo.env import (
    muse_fused_triton_ce_enabled,
    muse_lm_head_nvfp4_bwd_enabled,
    muse_loss_chunk_rows,
    muse_single_pass_lm_head_enabled,
)
from halo.kernels.coat_actcomp import is_coat_actcomp_context_active
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_ce import (
    muse_fused_softcap_ce_inplace,
    muse_fused_softcap_ce_split_nvfp4_sr,
    muse_lm_head_add_target_rows,
    resolve_muse_ce_grad_scale,
    supports_muse_fused_triton_ce,
    warm_muse_fused_ce_kernels,
)
from halo.kernels.sm120_dense_lowp import (
    evict_sm120_nvfp4_bwd_weight,
    get_or_build_sm120_nvfp4_bwd_weight,
    quack_nvfp4_mm,
    supports_sm120_nvfp4_bwd_only_weight,
)
from halo.kernels.sm120_wt_stream import notify_sm120_wt_backward_start
from halo.models.head_transform import HeadTransform, resolve_head_transform_spec

# Bound the working set of the head, softcap and fp32 cross-entropy, not just one logits tensor.
_DEFAULT_LOGIT_TILE_ELEMENTS = 48 * 1024 * 1024
_LOGIT_TILE_ELEMENTS = _DEFAULT_LOGIT_TILE_ELEMENTS
# Single-buffer byte cap for the fused in-place Triton CE path: 420 MB stays >= 284 MB below the stock 249-row
# PyTorch multi-buffer working set while yielding 1,024 aligned rows in BF16 (512 in FP32) at V=202,048.
_FUSED_LOGIT_TILE_BYTES = 420_000_000
_FUSED_MAX_CHUNK_ROWS = 1024
_FUSED_ROW_ALIGNMENT = 128
_static_loss_local = threading.local()
_single_pass_scale_local = threading.local()


@dataclass(frozen=True)
class _NVFP4ChunkScratch:
    """Persistent per-device chunk scratch reused across chunks and CUDA Graph capture/replay."""

    max_chunk: int
    vocab_size: int
    hidden_dim: int
    out_dtype: torch.dtype
    q_buf: torch.Tensor
    sf_buf: torch.Tensor
    pts_buf: torch.Tensor
    row_m_buf: torch.Tensor
    row_log_d_buf: torch.Tensor
    row_amax_buf: torch.Tensor
    target_coeff_buf: torch.Tensor
    argmax_idx_buf: torch.Tensor
    argmax_coeff_buf: torch.Tensor
    dh_smooth_buf: torch.Tensor


_NVFP4ScratchKey = tuple[int, int, int, torch.dtype]
_nvfp4_chunk_scratch_cache: dict[torch.device, dict[_NVFP4ScratchKey, _NVFP4ChunkScratch]] = {}


def _get_or_alloc_nvfp4_chunk_scratch(
    device: torch.device,
    max_chunk: int,
    vocab_size: int,
    hidden_dim: int,
    out_dtype: torch.dtype,
) -> _NVFP4ChunkScratch | None:
    """Return persistent NVFP4 chunk scratch pinned per shape bucket so resizing for a larger chunk never frees a
    buffer held by an already-captured smaller-shape CUDA Graph; returns ``None`` on capture miss."""
    per_device = _nvfp4_chunk_scratch_cache.get(device)
    key: _NVFP4ScratchKey = (max_chunk, vocab_size, hidden_dim, out_dtype)
    if per_device is not None:
        exact = per_device.get(key)
        if exact is not None:
            return exact
        for cached in per_device.values():
            if (
                cached.max_chunk >= max_chunk
                and cached.vocab_size == vocab_size
                and cached.hidden_dim == hidden_dim
                and cached.out_dtype == out_dtype
            ):
                return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    rk = (vocab_size + 63) // 64
    max_rm = (max_chunk + 127) // 128
    try:
        scratch = _NVFP4ChunkScratch(
            max_chunk=max_chunk,
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            out_dtype=out_dtype,
            q_buf=torch.empty((max_chunk, rk * 32), device=device, dtype=torch.uint8),
            sf_buf=torch.empty((max_rm, rk, 32, 4, 4), device=device, dtype=torch.float8_e4m3fn),
            pts_buf=torch.empty((1,), device=device, dtype=torch.float32),
            row_m_buf=torch.empty((max_chunk,), device=device, dtype=torch.float32),
            row_log_d_buf=torch.empty((max_chunk,), device=device, dtype=torch.float32),
            row_amax_buf=torch.empty((max_chunk,), device=device, dtype=torch.float32),
            target_coeff_buf=torch.empty((max_chunk,), device=device, dtype=torch.float32),
            argmax_idx_buf=torch.empty((max_chunk,), device=device, dtype=torch.int64),
            argmax_coeff_buf=torch.empty((max_chunk,), device=device, dtype=torch.float32),
            dh_smooth_buf=torch.empty((max_chunk, hidden_dim), device=device, dtype=out_dtype),
        )
    except torch.OutOfMemoryError:
        return None
    _nvfp4_chunk_scratch_cache.setdefault(device, {})[key] = scratch
    return scratch


def _clear_nvfp4_chunk_scratch(device: torch.device | None = None) -> None:
    if device is None:
        _nvfp4_chunk_scratch_cache.clear()
    elif not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        _nvfp4_chunk_scratch_cache.pop(device, None)


def _identity_saved_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _bypass_coat_saved_tensors_hooks():
    """Bypass only active innermost COAT hooks so custom and disabled saved-tensor hooks stay intact."""
    return (
        torch.autograd.graph.saved_tensors_hooks(_identity_saved_tensor, _identity_saved_tensor)
        if is_coat_actcomp_context_active()
        else contextlib.nullcontext()
    )


@contextlib.contextmanager
def static_muse_chunked_loss(enabled: bool = True) -> Iterator[None]:
    """Use the static-shape (zero-sync, uncompacted) chunked CE path inside CUDA Graph warmup and capture."""
    prev = getattr(_static_loss_local, "enabled", False)
    _static_loss_local.enabled = bool(enabled)
    try:
        yield
    finally:
        _static_loss_local.enabled = prev


@contextlib.contextmanager
def muse_single_pass_lm_head_scale(
    scale: float | int | torch.Tensor | None,
    *,
    guaranteed: bool = False,
) -> Iterator[None]:
    """Declare the exact incoming ``grad_loss`` multiplier for single-pass frozen-head ``dH`` computation.

    Set ``guaranteed=True`` only when the caller owns both forward and backward and guarantees ``grad_loss == scale``
    by construction (skipping fallback saves and value checks so CUDA Graph capture stays sync-free and saves only
    ``dH``). With ``guaranteed=False`` (default), backward verifies ``grad_loss`` and falls back to exact two-pass
    recomputation on any mismatch. Pass ``None`` to opt out completely.
    """
    prev = getattr(_single_pass_scale_local, "spec", None)
    _single_pass_scale_local.spec = None if scale is None else (scale, bool(guaranteed))
    try:
        yield
    finally:
        _single_pass_scale_local.spec = prev


def _use_static_chunked_loss(tensor: torch.Tensor) -> bool:
    if getattr(_static_loss_local, "enabled", False):
        return True
    return tensor.is_cuda and torch.cuda.is_current_stream_capturing()


def _resolve_single_pass_grad_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    denominator: int | float | torch.Tensor,
) -> tuple[torch.Tensor, bool] | None:
    """Return ``(expected_grad, guaranteed)`` on ``hidden.device`` when single-pass is eligible."""
    if not muse_single_pass_lm_head_enabled():
        return None
    if not torch.is_grad_enabled() or not hidden.requires_grad or weight.requires_grad:
        return None
    if torch.is_tensor(denominator):
        if denominator.requires_grad or denominator.ndim != 0:
            return None
    elif isinstance(denominator, bool) or not isinstance(denominator, (int, float)):
        return None
    spec = getattr(_single_pass_scale_local, "spec", None)
    if spec is None:
        return None
    scale, guaranteed = spec
    if scale is None or isinstance(scale, bool):
        return None
    capturing = hidden.is_cuda and torch.cuda.is_current_stream_capturing()
    if not guaranteed and capturing:
        return None
    loss_dtype = (
        torch.promote_types(torch.float32, denominator.dtype) if torch.is_tensor(denominator) else torch.float32
    )
    if not loss_dtype.is_floating_point:
        return None
    if torch.is_tensor(scale):
        if scale.requires_grad or scale.ndim != 0 or not scale.is_floating_point():
            return None
        if scale.device != hidden.device:
            if capturing:
                return None
            return scale.detach().to(device=hidden.device, dtype=loss_dtype), guaranteed
        resolved = scale.detach() if scale.dtype == loss_dtype else scale.detach().to(dtype=loss_dtype)
        return resolved, guaranteed
    if isinstance(scale, (int, float)):
        fscale = float(scale)
        if not math.isfinite(fscale):
            return None
        return hidden.new_full((), fscale, dtype=loss_dtype), guaranteed
    return None


@dataclass
class _ChunkedMuseOutput(MuseGlimmerCausalLMOutputWithPast):
    chunked_loss_metrics: tuple[torch.Tensor, torch.Tensor, int | torch.Tensor] | None = None


def _resolve_linear_output_dtype(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    autocast: bool,
    autocast_dtype: torch.dtype,
) -> torch.dtype:
    return autocast_dtype if autocast else torch.promote_types(hidden.dtype, weight.dtype)


def _is_supported_fused_transform(transform: HeadTransform) -> bool:
    if not isinstance(transform, HeadTransform) or type(transform).scale_logits is not HeadTransform.scale_logits:
        return False
    if transform.logit_scale is not None and not math.isfinite(float(transform.logit_scale)):
        return False
    return transform.softcap is None or (math.isfinite(float(transform.softcap)) and float(transform.softcap) > 0.0)


def _can_use_fused_triton_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    denominator: int | float | torch.Tensor,
    transform: HeadTransform,
    *,
    autocast: bool,
    autocast_dtype: torch.dtype,
) -> bool:
    if not muse_fused_triton_ce_enabled():
        return False
    if torch.is_tensor(denominator):
        if denominator.requires_grad or denominator.ndim != 0:
            return False
    elif (
        isinstance(denominator, bool)
        or not isinstance(denominator, (int, float))
        or not math.isfinite(float(denominator))
    ):
        return False
    if not _is_supported_fused_transform(transform):
        return False
    out_dtype = _resolve_linear_output_dtype(hidden, weight, autocast=autocast, autocast_dtype=autocast_dtype)
    return supports_muse_fused_triton_ce(hidden, weight, targets, out_dtype)


def _resolve_chunk_rows(weight: torch.Tensor, out_dtype: torch.dtype, *, use_fused_triton: bool) -> int:
    vocab_size = max(1, int(weight.shape[0]))
    override = muse_loss_chunk_rows()
    if override is not None:
        return override
    # Preserve explicit test overrides of _LOGIT_TILE_ELEMENTS.
    if not use_fused_triton or _LOGIT_TILE_ELEMENTS != _DEFAULT_LOGIT_TILE_ELEMENTS:
        return max(1, _LOGIT_TILE_ELEMENTS // vocab_size)
    row_bytes = vocab_size * max(1, out_dtype.itemsize)
    budget_rows = max(1, _FUSED_LOGIT_TILE_BYTES // row_bytes)
    capped = min(_FUSED_MAX_CHUNK_ROWS, budget_rows)
    if capped >= _FUSED_ROW_ALIGNMENT:
        return (capped // _FUSED_ROW_ALIGNMENT) * _FUSED_ROW_ALIGNMENT
    return capped


def _run_fused_triton_ce_chunks(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    transform: HeadTransform,
    chunk_rows: int,
    *,
    out_dtype: torch.dtype,
    grad_scale: torch.Tensor | None = None,
    need_metrics: bool = False,
    need_hidden_grad: bool = False,
    need_weight_grad: bool = False,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Run chunked ``hidden @ weight.T`` + in-place fused Triton CE, reusing one ``[min(N, chunk_rows), V]`` buffer."""
    num_rows = targets.numel()
    compute_grad = need_hidden_grad or need_weight_grad
    grad_hidden = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype) if need_hidden_grad else None
    grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight_grad else None
    if num_rows == 0:
        total = hidden.new_zeros((), dtype=torch.float32) if need_metrics else None
        hits = targets.new_zeros(()) if need_metrics else None
        entropy = hidden.new_empty((0,), dtype=torch.float32) if need_metrics else None
        return total, hits, entropy, grad_hidden, None if grad_weight is None else grad_weight.to(weight.dtype)

    weight_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
    max_chunk = min(num_rows, chunk_rows)
    vocab_size = int(weight.shape[0])
    hidden_dim = int(weight.shape[1])
    nvfp4_enabled = muse_lm_head_nvfp4_bwd_enabled()
    if not nvfp4_enabled or need_weight_grad:
        evict_sm120_nvfp4_bwd_weight(weight)
        _clear_nvfp4_chunk_scratch(hidden.device)
    w_bwd_nvfp4 = (
        get_or_build_sm120_nvfp4_bwd_weight(weight)
        if (
            nvfp4_enabled
            and need_hidden_grad
            and not need_weight_grad
            and grad_scale is not None
            and out_dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and supports_sm120_nvfp4_bwd_only_weight(weight)
        )
        else None
    )
    nvfp4_scratch = (
        _get_or_alloc_nvfp4_chunk_scratch(hidden.device, max_chunk, vocab_size, hidden_dim, out_dtype)
        if w_bwd_nvfp4 is not None
        else None
    )
    raw_buf = torch.empty((max_chunk, vocab_size), device=hidden.device, dtype=out_dtype)
    loss_all = hidden.new_empty((num_rows,), dtype=torch.float32) if need_metrics else None
    loss_scratch = None if need_metrics else hidden.new_empty((max_chunk,), dtype=torch.float32)
    hits_all = targets.new_empty((num_rows,), dtype=torch.int64) if need_metrics else None
    entropy = hidden.new_empty((num_rows,), dtype=torch.float32) if need_metrics else None
    if w_bwd_nvfp4 is not None and nvfp4_scratch is not None:
        assert grad_hidden is not None and grad_scale is not None
        with torch.no_grad():
            for i in range(0, num_rows, chunk_rows):
                end = min(i + chunk_rows, num_rows)
                m = end - i
                rm = (m + 127) // 128
                rows = hidden[i:end]
                rows_c = rows if rows.dtype == out_dtype else rows.to(out_dtype)
                raw_view = raw_buf[:m]
                torch.mm(rows_c, weight_c.t(), out=raw_view)
                muse_fused_softcap_ce_split_nvfp4_sr(
                    raw_view,
                    targets[i:end],
                    grad_scale=grad_scale,
                    logit_scale=transform.logit_scale,
                    softcap=transform.softcap,
                    ignore_index=LABEL_IGNORE_INDEX,
                    return_entropy=need_metrics,
                    return_hits=need_metrics,
                    loss_out=loss_all[i:end] if loss_all is not None else loss_scratch[:m],
                    entropy_out=entropy[i:end] if entropy is not None else None,
                    hits_out=hits_all[i:end] if hits_all is not None else None,
                    q_out=nvfp4_scratch.q_buf[:m],
                    sf_out=nvfp4_scratch.sf_buf[:rm],
                    pts_out=nvfp4_scratch.pts_buf,
                    row_m_out=nvfp4_scratch.row_m_buf[:m],
                    row_log_d_out=nvfp4_scratch.row_log_d_buf[:m],
                    row_amax_out=nvfp4_scratch.row_amax_buf[:m],
                    target_coeff_out=nvfp4_scratch.target_coeff_buf[:m],
                    argmax_idx_out=nvfp4_scratch.argmax_idx_buf[:m],
                    argmax_coeff_out=nvfp4_scratch.argmax_coeff_buf[:m],
                )
                dh_smooth = quack_nvfp4_mm(
                    nvfp4_scratch.q_buf[:m],
                    nvfp4_scratch.sf_buf[:rm],
                    nvfp4_scratch.pts_buf,
                    w_bwd_nvfp4,
                    out_dtype=out_dtype,
                    out=nvfp4_scratch.dh_smooth_buf[:m],
                )
                muse_lm_head_add_target_rows(
                    dh_smooth,
                    weight_c,
                    targets[i:end],
                    nvfp4_scratch.target_coeff_buf[:m],
                    argmax_idx=nvfp4_scratch.argmax_idx_buf[:m],
                    argmax_coeff=nvfp4_scratch.argmax_coeff_buf[:m],
                    out=grad_hidden[i:end],
                    ignore_index=LABEL_IGNORE_INDEX,
                )
    else:
        with torch.no_grad():
            for i in range(0, num_rows, chunk_rows):
                end = min(i + chunk_rows, num_rows)
                m = end - i
                rows = hidden[i:end]
                rows_c = rows if rows.dtype == out_dtype else rows.to(out_dtype)
                raw_view = raw_buf[:m]
                torch.mm(rows_c, weight_c.t(), out=raw_view)
                muse_fused_softcap_ce_inplace(
                    raw_view,
                    targets[i:end],
                    grad_scale=grad_scale,
                    logit_scale=transform.logit_scale,
                    softcap=transform.softcap,
                    ignore_index=LABEL_IGNORE_INDEX,
                    compute_grad=compute_grad,
                    return_entropy=need_metrics,
                    return_hits=need_metrics,
                    loss_out=loss_all[i:end] if loss_all is not None else loss_scratch[:m],
                    entropy_out=entropy[i:end] if entropy is not None else None,
                    hits_out=hits_all[i:end] if hits_all is not None else None,
                )
                if grad_hidden is not None:
                    if grad_hidden.dtype == out_dtype:
                        torch.mm(raw_view, weight_c, out=grad_hidden[i:end])
                    else:
                        grad_hidden[i:end] = torch.mm(raw_view, weight_c)
                if grad_weight is not None:
                    grad_weight.addmm_(raw_view.t().float(), rows_c.float())
    del raw_buf, loss_scratch
    total = loss_all.sum() if loss_all is not None else None
    hits = hits_all.sum().to(dtype=targets.dtype) if hits_all is not None else None
    return total, hits, entropy, grad_hidden, None if grad_weight is None else grad_weight.to(weight.dtype)


def _chunked_muse_loss_backward(
    hidden,
    weight,
    targets,
    denominator,
    transform,
    chunk_rows,
    autocast,
    autocast_dtype,
    grad_loss,
    *,
    need_hidden_grad: bool,
    need_weight_grad: bool,
):
    if not need_hidden_grad and not need_weight_grad:
        return None, None
    use_fused = (
        grad_loss is not None
        and (not torch.is_tensor(grad_loss) or grad_loss.ndim == 0)
        and _can_use_fused_triton_ce(
            hidden, weight, targets, denominator, transform, autocast=autocast, autocast_dtype=autocast_dtype
        )
    )
    if use_fused:
        out_dtype = _resolve_linear_output_dtype(hidden, weight, autocast=autocast, autocast_dtype=autocast_dtype)
        grad_scale = resolve_muse_ce_grad_scale(grad_loss, denominator, hidden.device)
        _, _, _, grad_hidden, grad_weight = _run_fused_triton_ce_chunks(
            hidden,
            weight,
            targets,
            transform,
            chunk_rows,
            out_dtype=out_dtype,
            grad_scale=grad_scale,
            need_metrics=False,
            need_hidden_grad=need_hidden_grad,
            need_weight_grad=need_weight_grad,
        )
        return grad_hidden, grad_weight

    grad_hidden = torch.empty_like(hidden) if need_hidden_grad else None
    grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight_grad else None
    device_type = hidden.device.type
    weight_compute = weight
    for i in range(0, targets.numel(), chunk_rows):
        end = i + chunk_rows
        rows, labels = hidden[i:end], targets[i:end]
        with torch.autocast(device_type, enabled=autocast, dtype=autocast_dtype):
            raw = F.linear(rows, weight)
        # Bypass only active innermost COAT hooks for this transient 1-tile recompute.
        with torch.enable_grad(), _bypass_coat_saved_tensors_hooks():
            raw.requires_grad_()
            logits = transform.scale_logits(raw)
            loss = (
                F.cross_entropy(logits.float(), labels, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / denominator
            )
            (grad_raw,) = torch.autograd.grad(loss, raw, grad_loss)
        del raw, logits, loss
        with torch.autocast(device_type, enabled=False):
            if grad_hidden is not None:
                weight_compute = weight_compute.to(grad_raw.dtype)
                grad_hidden[i:end] = grad_raw @ weight_compute
            if grad_weight is not None:
                # Round the projection inputs as in the forward, but the accumulated weight gradient only once.
                grad_weight.addmm_(grad_raw.T.float(), rows.to(grad_raw.dtype).float())
    return grad_hidden, None if grad_weight is None else grad_weight.to(weight.dtype)


class _ChunkedMuseLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, denominator, transform, chunk_rows):
        ctx.save_for_backward(hidden, weight, targets)
        ctx.denominator, ctx.transform, ctx.chunk_rows = denominator, transform, chunk_rows
        ctx.autocast = torch.is_autocast_enabled(hidden.device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(hidden.device.type)
        if _can_use_fused_triton_ce(
            hidden,
            weight,
            targets,
            denominator,
            transform,
            autocast=ctx.autocast,
            autocast_dtype=ctx.autocast_dtype,
        ):
            out_dtype = _resolve_linear_output_dtype(
                hidden, weight, autocast=ctx.autocast, autocast_dtype=ctx.autocast_dtype
            )
            total, hits, entropy, _, _ = _run_fused_triton_ce_chunks(
                hidden,
                weight,
                targets,
                transform,
                chunk_rows,
                out_dtype=out_dtype,
                need_metrics=True,
                need_hidden_grad=False,
                need_weight_grad=False,
            )
            ctx.mark_non_differentiable(hits, entropy)
            return total / denominator, hits, entropy

        total = hidden.new_zeros((), dtype=torch.float32)
        hits = targets.new_zeros(())
        entropies = []
        for i in range(0, targets.numel(), chunk_rows):
            end = i + chunk_rows
            labels = targets[i:end]
            logits = transform.scale_logits(F.linear(hidden[i:end], weight))
            total.add_(F.cross_entropy(logits.float(), labels, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"))
            valid = labels != LABEL_IGNORE_INDEX
            hits.add_(((logits.argmax(dim=-1) == labels) & valid).sum())
            ent = entropy_from_logits(logits)
            entropies.append(torch.where(valid, ent, ent.new_zeros(())))
            del logits
        entropy = torch.cat(entropies) if entropies else total.new_empty(0)
        ctx.mark_non_differentiable(hits, entropy)
        return total / denominator, hits, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, _grad_hits, _grad_entropy):
        hidden, weight, targets = ctx.saved_tensors
        notify_sm120_wt_backward_start(hidden.device)
        grad_hidden, grad_weight = _chunked_muse_loss_backward(
            hidden,
            weight,
            targets,
            ctx.denominator,
            ctx.transform,
            ctx.chunk_rows,
            ctx.autocast,
            ctx.autocast_dtype,
            grad_loss,
            need_hidden_grad=ctx.needs_input_grad[0],
            need_weight_grad=ctx.needs_input_grad[1],
        )
        return grad_hidden, grad_weight, None, None, None, None


class _SinglePassChunkedMuseLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, denominator, transform, chunk_rows, expected_grad, guaranteed):
        device_type = hidden.device.type
        autocast = torch.is_autocast_enabled(device_type)
        autocast_dtype = torch.get_autocast_dtype(device_type)
        if _can_use_fused_triton_ce(
            hidden,
            weight,
            targets,
            denominator,
            transform,
            autocast=autocast,
            autocast_dtype=autocast_dtype,
        ):
            out_dtype = _resolve_linear_output_dtype(hidden, weight, autocast=autocast, autocast_dtype=autocast_dtype)
            grad_scale = resolve_muse_ce_grad_scale(expected_grad, denominator, hidden.device)
            total, hits, entropy, grad_hidden, _ = _run_fused_triton_ce_chunks(
                hidden,
                weight,
                targets,
                transform,
                chunk_rows,
                out_dtype=out_dtype,
                grad_scale=grad_scale,
                need_metrics=True,
                need_hidden_grad=True,
                need_weight_grad=False,
            )
        else:
            total = hidden.new_zeros((), dtype=torch.float32)
            hits = targets.new_zeros(())
            entropies = []
            grad_hidden = torch.empty_like(hidden)
            weight_compute = weight
            for i in range(0, targets.numel(), chunk_rows):
                end = i + chunk_rows
                rows, labels = hidden[i:end], targets[i:end]
                raw = F.linear(rows, weight)
                # Apply expected_grad / denominator before the BF16 softcap/CE backward cast and grad_raw @ weight GEMM
                # so saved dH matches _ChunkedMuseLoss bit-for-bit across arbitrary scales and denominators.
                with (
                    torch.autocast(device_type, enabled=False),
                    torch.enable_grad(),
                    _bypass_coat_saved_tensors_hooks(),
                ):
                    raw_leaf = raw.detach().requires_grad_()
                    logits = transform.scale_logits(raw_leaf)
                    chunk_sum = F.cross_entropy(
                        logits.float(), labels, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
                    )
                    chunk_loss = chunk_sum / denominator
                    (grad_raw,) = torch.autograd.grad(chunk_loss, raw_leaf, expected_grad)
                total.add_(chunk_sum.detach())
                logits_detached = logits.detach()
                del raw, raw_leaf, logits, chunk_sum, chunk_loss
                with torch.autocast(device_type, enabled=False):
                    weight_compute = weight_compute.to(grad_raw.dtype)
                    grad_hidden[i:end] = grad_raw @ weight_compute
                del grad_raw
                valid = labels != LABEL_IGNORE_INDEX
                hits.add_(((logits_detached.argmax(dim=-1) == labels) & valid).sum())
                ent = entropy_from_logits(logits_detached)
                entropies.append(torch.where(valid, ent, ent.new_zeros(())))
                del logits_detached
            entropy = torch.cat(entropies) if entropies else total.new_empty(0)
        ctx.guaranteed = guaranteed
        ctx.expected_grad = expected_grad
        ctx.expected_grad_version = expected_grad._version
        if guaranteed:
            ctx.save_for_backward(grad_hidden)
        else:
            ctx.denominator, ctx.transform, ctx.chunk_rows = denominator, transform, chunk_rows
            ctx.autocast = autocast
            ctx.autocast_dtype = autocast_dtype
            ctx.save_for_backward(grad_hidden, hidden, weight, targets)
        ctx.mark_non_differentiable(hits, entropy)
        return total / denominator, hits, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, _grad_hits, _grad_entropy):
        if not ctx.needs_input_grad[0] or grad_loss is None:
            return None, None, None, None, None, None, None, None
        expected_grad = ctx.expected_grad
        if ctx.guaranteed:
            (grad_hidden,) = ctx.saved_tensors
            if expected_grad._version != ctx.expected_grad_version:
                raise RuntimeError(
                    "Single-pass Muse LM-head expected_grad tensor was modified by an inplace operation between "
                    "forward and backward. Mutate device loss-scale buffers only before forward or pass None to "
                    "muse_single_pass_lm_head_scale for _ChunkedMuseLoss fallback."
                )
            if grad_loss.shape != expected_grad.shape or grad_loss.dtype != expected_grad.dtype:
                raise RuntimeError(
                    "Single-pass Muse LM-head backward received a grad_loss whose shape or dtype "
                    f"({tuple(grad_loss.shape)}, {grad_loss.dtype}) differs from the declared expected_grad "
                    f"({tuple(expected_grad.shape)}, {expected_grad.dtype})."
                )
            notify_sm120_wt_backward_start(grad_hidden.device)
            return grad_hidden, None, None, None, None, None, None, None
        grad_hidden, hidden, weight, targets = ctx.saved_tensors
        notify_sm120_wt_backward_start(hidden.device)
        if (
            expected_grad._version == ctx.expected_grad_version
            and grad_loss.shape == expected_grad.shape
            and grad_loss.dtype == expected_grad.dtype
            and torch.equal(grad_loss, expected_grad)
        ):
            return grad_hidden, None, None, None, None, None, None, None
        fallback_grad_hidden, _ = _chunked_muse_loss_backward(
            hidden,
            weight,
            targets,
            ctx.denominator,
            ctx.transform,
            ctx.chunk_rows,
            ctx.autocast,
            ctx.autocast_dtype,
            grad_loss,
            need_hidden_grad=True,
            need_weight_grad=False,
        )
        return fallback_grad_hidden, None, None, None, None, None, None, None


def _apply_chunked_muse_loss(
    active_hidden: torch.Tensor,
    weight: torch.Tensor,
    active_targets: torch.Tensor,
    denominator: int | float | torch.Tensor,
    transform: HeadTransform,
    chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    resolved = _resolve_single_pass_grad_loss(active_hidden, weight, denominator)
    if resolved is not None:
        expected_grad, guaranteed = resolved
        # Exclude saved dH only when COAT owns the innermost saved_tensors_hooks so custom/disabled hooks stay intact.
        with _bypass_coat_saved_tensors_hooks():
            return _SinglePassChunkedMuseLoss.apply(
                active_hidden, weight, active_targets, denominator, transform, chunk_rows, expected_grad, guaranteed
            )
    return _ChunkedMuseLoss.apply(active_hidden, weight, active_targets, denominator, transform, chunk_rows)


def _chunked_causal_loss(hidden, weight, labels, transform: HeadTransform, num_items_in_batch=None):
    targets = labels[:, 1:]
    device_type = hidden.device.type
    autocast = torch.is_autocast_enabled(device_type)
    autocast_dtype = torch.get_autocast_dtype(device_type)
    out_dtype = _resolve_linear_output_dtype(hidden, weight, autocast=autocast, autocast_dtype=autocast_dtype)
    if _use_static_chunked_loss(hidden):
        flat_hidden = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        flat_targets = targets.reshape(-1)
        tokens = (flat_targets != LABEL_IGNORE_INDEX).sum()
        denominator = tokens if num_items_in_batch is None else num_items_in_batch
        if torch.is_tensor(denominator) and denominator.device != hidden.device:
            denominator = denominator.to(hidden.device)
        use_fused = _can_use_fused_triton_ce(
            flat_hidden, weight, flat_targets, denominator, transform, autocast=autocast, autocast_dtype=autocast_dtype
        )
        chunk_rows = _resolve_chunk_rows(weight, out_dtype, use_fused_triton=use_fused)
        loss, hits, entropy = _apply_chunked_muse_loss(
            flat_hidden, weight, flat_targets, denominator, transform, chunk_rows
        )
        return loss, (hits, entropy.reshape(targets.shape).sum(), tokens)
    batch, positions = torch.where(targets != LABEL_IGNORE_INDEX)
    active_targets = targets[batch, positions]
    active_hidden = hidden[batch, positions]
    tokens = active_targets.numel()
    denominator = tokens if num_items_in_batch is None else num_items_in_batch
    if torch.is_tensor(denominator) and denominator.device != hidden.device:
        denominator = denominator.to(hidden.device)
    use_fused = _can_use_fused_triton_ce(
        active_hidden, weight, active_targets, denominator, transform, autocast=autocast, autocast_dtype=autocast_dtype
    )
    chunk_rows = _resolve_chunk_rows(weight, out_dtype, use_fused_triton=use_fused)
    loss, hits, entropy = _apply_chunked_muse_loss(
        active_hidden, weight, active_targets, denominator, transform, chunk_rows
    )
    # Match the stock metric's reduction over the shifted grid, including its zeros and its dtype.
    shifted_entropy = entropy.new_zeros(targets.shape)
    shifted_entropy[batch, positions] = entropy
    return loss, (hits, shifted_entropy.sum(), tokens)


def install_muse_chunked_loss(model: MuseGlimmerForConditionalGeneration) -> None:
    """Use the compacted NLL only for ordinary labeled training forwards with a stock output projection."""
    head = model.lm_head
    if type(head) is not nn.Linear or head.bias is not None:
        return
    stock_forward = model.forward
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if muse_fused_triton_ce_enabled() and _is_supported_fused_transform(transform) and head.weight.is_cuda:
        warm_muse_fused_ce_kernels(
            head.weight.device,
            dtype=head.weight.dtype,
            vocab_size=head.out_features,
            logit_scale=transform.logit_scale,
            softcap=transform.softcap,
        )

    @wraps(stock_forward)
    def forward(*args, labels=None, **kwargs):
        return_dict = kwargs.get("return_dict")
        if (
            not model.training
            or labels is None
            or args
            or not (model.config.return_dict if return_dict is None else return_dict)
            or any(key in kwargs for key in ("logits_to_keep", "shift_labels", "ignore_index", "past_key_values"))
        ):
            if labels is not None:
                kwargs["labels"] = labels
            return stock_forward(*args, **kwargs)

        kwargs.pop("return_dict", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        outputs = model.model(**kwargs)
        loss, metrics = _chunked_causal_loss(
            outputs.last_hidden_state, head.weight, labels, transform, num_items_in_batch
        )
        return _ChunkedMuseOutput(
            loss=loss,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            chunked_loss_metrics=metrics,
        )

    model.forward = forward


def install_frozen_vision_residency(backbone: nn.Module, media_modules: tuple[nn.Module, ...]) -> None:
    """Move an entirely frozen media subgraph at the forward boundary, after Trainer's device placement."""
    if any(param.requires_grad for module in media_modules for param in module.parameters()):
        return
    cpu = torch.device("cpu")

    def place_vision(_module, _args, kwargs):
        pixels = kwargs.get("pixel_values")
        if pixels is None:
            pixels = kwargs.get("pixel_values_videos")
        device = cpu if pixels is None else pixels.device
        moved = False
        for module in media_modules:
            first_param = next(module.parameters(), None)
            if first_param is not None and first_param.device != device:
                module.to(device)
                moved = True
        if moved and device == cpu and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            torch.cuda.empty_cache()

    backbone.register_forward_pre_hook(place_vision, with_kwargs=True)
