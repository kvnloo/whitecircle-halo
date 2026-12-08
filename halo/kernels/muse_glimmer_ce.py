"""Zero-sync fused Triton softcap cross-entropy, shift-invariant online entropy, argmax, and in-place ``dRaw``
for Muse Glimmer's chunked LM head, preserving eager BF16 rounding boundaries."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_TARGET_DTYPES = (torch.int64, torch.int32)
_MIN_BLOCK_SIZE = 128
_MAX_BLOCK_SIZE = 4096

_warmed_ce_variants: set[tuple[int, torch.dtype, int, bool, bool]] = set()


def _resolve_block_size(vocab_size: int) -> tuple[int, int]:
    """Return ``(BLOCK_SIZE, num_warps)`` for a row of width ``vocab_size``."""
    block_size = min(_MAX_BLOCK_SIZE, max(_MIN_BLOCK_SIZE, triton.next_power_of_2(max(1, int(vocab_size)))))
    num_warps = 8 if block_size >= 2048 else 4
    return block_size, num_warps


def _normalize_transform_params(
    logit_scale: float | None,
    softcap: float | None,
) -> tuple[bool, float, bool, float]:
    """Normalize optional ``logit_scale`` and ``softcap`` into ``(has_scale, scale_f, has_cap, cap_f)``."""
    scale_f = 1.0 if logit_scale is None else float(logit_scale)
    has_scale = logit_scale is not None and scale_f != 1.0
    if softcap is not None and float(softcap) > 0.0:
        has_cap = True
        cap_f = float(softcap)
    else:
        has_cap = False
        cap_f = 0.0
    return has_scale, scale_f, has_cap, cap_f


@triton.jit(
    debug=True,
    do_not_specialize=[
        "n_cols",
        "stride_x_row",
        "stride_y",
        "ignore_index",
        "logit_scale",
        "softcap",
    ],
)
def _muse_softcap_ce_inplace_kernel(
    x_ptr,
    y_ptr,
    grad_scale_ptr,
    loss_ptr,
    entropy_ptr,
    hit_ptr,
    stride_x_row,
    stride_x_col,
    stride_y,
    n_cols,
    ignore_index,
    logit_scale,
    softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    RETURN_ENTROPY: tl.constexpr,
    RETURN_HITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Per-row fused logit scaling + softcap + online FP32 softmax CE + shift-invariant entropy + argmax + in-place
    ``dRaw``, reading the 0-d ``grad_scale_ptr`` on device so CUDA Graph capture stays zero-sync."""
    zero_i64 = tl.zeros((), dtype=tl.int64)
    zero_f = tl.zeros((), dtype=tl.float32)
    row = tl.program_id(0).to(tl.int64)
    stride_row_i64 = zero_i64 + stride_x_row
    stride_col_i64 = zero_i64 + stride_x_col
    stride_y_i64 = zero_i64 + stride_y
    n_cols_i64 = zero_i64 + n_cols
    ignore_i64 = zero_i64 + ignore_index
    scale_f32 = (zero_f + logit_scale).to(tl.float32)
    cap_f32 = (zero_f + softcap).to(tl.float32)
    dtype = x_ptr.dtype.element_ty

    row_ptr = x_ptr + row * stride_row_i64
    y = tl.load(y_ptr + row * stride_y_i64).to(tl.int64)

    if y == ignore_i64:
        tl.store(loss_ptr + row, zero_f)
        if RETURN_ENTROPY:
            tl.store(entropy_ptr + row, zero_f)
        if RETURN_HITS:
            tl.store(hit_ptr + row, zero_i64)
        if COMPUTE_GRAD:
            zero_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.float32).to(dtype)
            for col0 in range(0, n_cols, BLOCK_SIZE):
                offs = (zero_i64 + col0) + tl.arange(0, BLOCK_SIZE).to(tl.int64)
                mask = offs < n_cols_i64
                tl.store(row_ptr + offs * stride_col_i64, zero_vec, mask=mask)
    else:
        in_bounds = (y >= 0) & (y < n_cols_i64)
        tl.device_assert(in_bounds, "muse_fused_softcap_ce_inplace target out of bounds")
        target_raw = tl.load(row_ptr + y * stride_col_i64, mask=in_bounds, other=0.0).to(tl.float32)
        target_xs = (target_raw * scale_f32).to(dtype).to(tl.float32) if HAS_LOGIT_SCALE else target_raw
        if HAS_SOFTCAP:
            target_u = tl.math.div_rn(target_xs, cap_f32).to(dtype).to(tl.float32)
            target_t = tanh(target_u).to(dtype).to(tl.float32)
            target_logit = (target_t * cap_f32).to(dtype).to(tl.float32)
        else:
            target_logit = target_xs

        m = tl.full((), float("-inf"), dtype=tl.float32)
        d = zero_f
        w_ent = zero_f
        argmax_idx = zero_i64

        for col0 in range(0, n_cols, BLOCK_SIZE):
            offs = (zero_i64 + col0) + tl.arange(0, BLOCK_SIZE).to(tl.int64)
            mask = offs < n_cols_i64
            x_raw = tl.load(row_ptr + offs * stride_col_i64, mask=mask, other=0.0).to(tl.float32)
            x_s = (x_raw * scale_f32).to(dtype).to(tl.float32) if HAS_LOGIT_SCALE else x_raw
            if HAS_SOFTCAP:
                u = tl.math.div_rn(x_s, cap_f32).to(dtype).to(tl.float32)
                t = tanh(u).to(dtype).to(tl.float32)
                z = (t * cap_f32).to(dtype).to(tl.float32)
            else:
                z = x_s
            # Re-mask tail lanes AFTER softcap so padded lanes never become finite -softcap.
            z_masked = tl.where(mask, z, float("-inf"))
            block_max = tl.max(z_masked, axis=0)
            if RETURN_HITS:
                is_max = mask & (z == block_max)
                first_idx = tl.min(tl.where(is_max, offs, n_cols_i64), axis=0)
                argmax_idx = tl.where(block_max > m, first_idx, argmax_idx)
            m_new = tl.maximum(m, block_max)
            has_finite_max = m_new > float("-inf")
            delta = tl.where(d > 0.0, m_new - m, 0.0)
            alpha = tl.exp(-delta)
            shifted = tl.where(mask & has_finite_max, z_masked - m_new, float("-inf"))
            probs_unnorm = tl.where(mask & has_finite_max, tl.exp(shifted), 0.0)
            if RETURN_ENTROPY:
                diff = tl.where(probs_unnorm > 0.0, m_new - z, 0.0)
                w_ent = alpha * (w_ent + delta * d) + tl.sum(probs_unnorm * diff, axis=0)
            d = d * alpha + tl.sum(probs_unnorm, axis=0)
            m = m_new

        log_d = tl.log(d)
        ce = (m - target_logit) + log_d
        tl.store(loss_ptr + row, ce)
        if RETURN_ENTROPY:
            tl.store(entropy_ptr + row, log_d + w_ent / d)
        if RETURN_HITS:
            tl.store(hit_ptr + row, (argmax_idx == y).to(tl.int64))

        if COMPUTE_GRAD:
            row_scale = tl.load(grad_scale_ptr).to(tl.float32)
            for col0 in range(0, n_cols, BLOCK_SIZE):
                offs = (zero_i64 + col0) + tl.arange(0, BLOCK_SIZE).to(tl.int64)
                mask = offs < n_cols_i64
                ptrs = row_ptr + offs * stride_col_i64
                x_raw = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
                x_s = (x_raw * scale_f32).to(dtype).to(tl.float32) if HAS_LOGIT_SCALE else x_raw
                if HAS_SOFTCAP:
                    u = tl.math.div_rn(x_s, cap_f32).to(dtype).to(tl.float32)
                    t = tanh(u).to(dtype).to(tl.float32)
                    z = (t * cap_f32).to(dtype).to(tl.float32)
                else:
                    z = x_s
                prob = tl.exp((z - m) - log_d)
                dz = (tl.where(offs == y, prob - 1.0, prob) * row_scale).to(dtype).to(tl.float32)
                if HAS_SOFTCAP:
                    dt = (dz * cap_f32).to(dtype).to(tl.float32)
                    du = (dt * (1.0 - t * t)).to(dtype).to(tl.float32)
                    dxs = tl.math.div_rn(du, cap_f32).to(dtype).to(tl.float32)
                else:
                    dxs = dz
                draw = (dxs * scale_f32).to(dtype) if HAS_LOGIT_SCALE else dxs.to(dtype)
                tl.store(ptrs, draw, mask=mask)


def supports_muse_fused_triton_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    out_dtype: torch.dtype,
) -> bool:
    """Whether the inputs qualify for :func:`muse_fused_softcap_ce_inplace` on CUDA."""
    return (
        hidden.is_cuda
        and weight.is_cuda
        and targets.is_cuda
        and hidden.device == weight.device == targets.device
        and weight.ndim == 2
        and weight.shape[0] > 0
        and hidden.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and out_dtype in _SUPPORTED_DTYPES
        and targets.dtype in _SUPPORTED_TARGET_DTYPES
    )


def resolve_muse_ce_grad_scale(
    grad_loss: torch.Tensor | float | int,
    denominator: torch.Tensor | float | int,
    device: torch.device,
) -> torch.Tensor:
    """Compute a 0-d FP32 device ``grad_loss / denominator`` scalar with zero host syncs; guards ``denominator == 0``
    to ``0.0`` so all-ignored batches never produce NaN or Inf gradients."""
    if torch.is_tensor(denominator):
        if denominator.ndim != 0:
            raise ValueError(f"resolve_muse_ce_grad_scale expects a 0-d denominator, got shape {denominator.shape}.")
        denom_dev = denominator if denominator.device == device else denominator.to(device)
        promote_dtype = torch.promote_types(torch.float32, denom_dev.dtype)
        denom_f = denom_dev.to(dtype=promote_dtype)
    else:
        grad_dtype = grad_loss.dtype if torch.is_tensor(grad_loss) else torch.float32
        promote_dtype = torch.promote_types(torch.float32, grad_dtype)
        denom_f = torch.full((), float(denominator), device=device, dtype=promote_dtype)

    if torch.is_tensor(grad_loss):
        if grad_loss.ndim != 0:
            raise ValueError(f"resolve_muse_ce_grad_scale expects a 0-d grad_loss, got shape {grad_loss.shape}.")
        grad_f = grad_loss.to(device=device, dtype=promote_dtype)
    else:
        grad_f = torch.full((), float(grad_loss), device=device, dtype=promote_dtype)

    zero = torch.zeros((), device=device, dtype=promote_dtype)
    return torch.where(denom_f != 0, grad_f / denom_f, zero).to(dtype=torch.float32)


def muse_softcap_ce_reference(
    raw: torch.Tensor,
    targets: torch.Tensor,
    *,
    grad_scale: torch.Tensor | float | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    compute_grad: bool = True,
    return_entropy: bool = True,
    return_hits: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch reference matching :func:`muse_fused_softcap_ce_inplace` across dtypes, rounding boundaries,
    shift-invariant entropy, argmax tie-breaking, ignored rows, and zero denominators."""
    if raw.ndim != 2 or targets.ndim != 1 or raw.shape[0] != targets.shape[0]:
        raise ValueError(
            f"muse_softcap_ce_reference expects raw [C, V] and targets [C], got {tuple(raw.shape)} and "
            f"{tuple(targets.shape)}."
        )
    n_rows, n_cols = raw.shape
    if n_cols == 0:
        raise ValueError("muse_softcap_ce_reference requires non-empty vocabulary dimension V > 0.")

    device = raw.device
    dtype = raw.dtype
    if n_rows == 0:
        empty_loss = torch.empty((0,), device=device, dtype=torch.float32)
        empty_hits = torch.empty((0,), device=device, dtype=torch.int64) if return_hits else None
        empty_ent = torch.empty((0,), device=device, dtype=torch.float32) if return_entropy else None
        empty_grad = torch.empty_like(raw) if compute_grad else None
        return empty_loss, empty_hits, empty_ent, empty_grad

    has_scale, scale_f, has_cap, cap_f = _normalize_transform_params(logit_scale, softcap)
    if (has_scale and not math.isfinite(scale_f)) or (has_cap and not math.isfinite(cap_f)):
        raise ValueError(
            f"muse_softcap_ce_reference requires finite logit_scale and softcap, got {logit_scale!r} and {softcap!r}."
        )

    x_raw = raw.float()
    x_s = (x_raw * scale_f).to(dtype).float() if has_scale else x_raw
    if has_cap:
        u = (x_s / cap_f).to(dtype).float()
        t = torch.tanh(u).to(dtype).float()
        z = (t * cap_f).to(dtype).float()
    else:
        t = None
        z = x_s

    targets_i64 = targets.to(torch.int64)
    valid = targets_i64 != int(ignore_index)
    if bool((valid & ((targets_i64 < 0) | (targets_i64 >= n_cols))).any().item()):
        raise IndexError(
            f"muse_softcap_ce_reference target out of bounds for vocabulary size {n_cols} "
            f"(ignore_index={ignore_index})."
        )
    safe_y = torch.where(valid, targets_i64, 0)

    m = z.max(dim=-1).values
    exp_z = torch.exp(z - m.unsqueeze(-1))
    d = exp_z.sum(dim=-1)
    log_d = torch.log(d)
    target_z = z.gather(1, safe_y.unsqueeze(1)).squeeze(1)
    loss = torch.where(valid, (m - target_z) + log_d, torch.zeros_like(log_d))

    entropy: torch.Tensor | None = None
    if return_entropy:
        diff = torch.where(exp_z > 0.0, m.unsqueeze(-1) - z, torch.zeros_like(z))
        w_ent = (exp_z * diff).sum(dim=-1)
        entropy = torch.where(valid, log_d + w_ent / d, torch.zeros_like(log_d))

    hits: torch.Tensor | None = None
    if return_hits:
        hits = ((z.argmax(dim=-1) == targets_i64) & valid).to(torch.int64)

    d_raw: torch.Tensor | None = None
    if compute_grad:
        if grad_scale is None:
            raise ValueError("muse_softcap_ce_reference requires grad_scale when compute_grad=True.")
        scale_t = (
            grad_scale.to(device=device, dtype=torch.float32)
            if torch.is_tensor(grad_scale)
            else torch.full((), float(grad_scale), device=device, dtype=torch.float32)
        )
        prob = torch.exp((z - m.unsqueeze(-1)) - log_d.unsqueeze(-1))
        one_hot = F.one_hot(safe_y, num_classes=n_cols).to(torch.float32)
        dz = ((prob - one_hot) * scale_t).to(dtype).float()
        if has_cap and t is not None:
            dt = (dz * cap_f).to(dtype).float()
            du = (dt * (1.0 - t * t)).to(dtype).float()
            dxs = (du / cap_f).to(dtype).float()
        else:
            dxs = dz
        draw_valid = (dxs * scale_f).to(dtype) if has_scale else dxs.to(dtype)
        d_raw = torch.where(valid.unsqueeze(-1), draw_valid, draw_valid.new_zeros(()))

    return loss, hits, entropy, d_raw


def muse_fused_softcap_ce_inplace(
    raw: torch.Tensor,
    targets: torch.Tensor,
    *,
    grad_scale: torch.Tensor | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    compute_grad: bool = True,
    return_entropy: bool = True,
    return_hits: bool = True,
    loss_out: torch.Tensor | None = None,
    entropy_out: torch.Tensor | None = None,
    hits_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run the fused zero-sync Triton softcap + CE + online entropy + argmax kernel on CUDA, overwriting ``raw``
    in-place with ``dRaw`` when ``compute_grad=True``."""
    if not raw.is_cuda or not targets.is_cuda or raw.device != targets.device:
        raise RuntimeError(
            "muse_fused_softcap_ce_inplace requires CUDA tensors on the same device; "
            f"got raw={raw.device}, targets={targets.device}."
        )
    if raw.ndim != 2 or targets.ndim != 1 or raw.shape[0] != targets.shape[0]:
        raise ValueError(
            f"muse_fused_softcap_ce_inplace expects raw [C, V] and targets [C], got {tuple(raw.shape)} and "
            f"{tuple(targets.shape)}."
        )
    if raw.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"muse_fused_softcap_ce_inplace does not support raw dtype {raw.dtype}.")
    if targets.dtype not in _SUPPORTED_TARGET_DTYPES:
        raise ValueError(f"muse_fused_softcap_ce_inplace does not support target dtype {targets.dtype}.")

    n_rows, n_cols = raw.shape
    if n_cols == 0:
        raise ValueError("muse_fused_softcap_ce_inplace requires non-empty vocabulary dimension V > 0.")

    device = raw.device
    loss_buf = loss_out if loss_out is not None else torch.empty((n_rows,), device=device, dtype=torch.float32)
    ent_buf = (
        entropy_out
        if entropy_out is not None
        else (torch.empty((n_rows,), device=device, dtype=torch.float32) if return_entropy else None)
    )
    hit_buf = (
        hits_out
        if hits_out is not None
        else (torch.empty((n_rows,), device=device, dtype=torch.int64) if return_hits else None)
    )
    if (
        loss_buf.device != device
        or loss_buf.shape != (n_rows,)
        or loss_buf.dtype != torch.float32
        or not loss_buf.is_contiguous()
    ):
        raise ValueError(
            f"loss_out must be contiguous float32 of shape ({n_rows},) on {device}, "
            f"got {loss_buf.shape}/{loss_buf.dtype} on {loss_buf.device}."
        )
    if return_entropy and (
        ent_buf is None
        or ent_buf.device != device
        or ent_buf.shape != (n_rows,)
        or ent_buf.dtype != torch.float32
        or not ent_buf.is_contiguous()
    ):
        raise ValueError(f"entropy_out must be contiguous float32 of shape ({n_rows},) on {device}.")
    if return_hits and (
        hit_buf is None
        or hit_buf.device != device
        or hit_buf.shape != (n_rows,)
        or hit_buf.dtype != torch.int64
        or not hit_buf.is_contiguous()
    ):
        raise ValueError(f"hits_out must be contiguous int64 of shape ({n_rows},) on {device}.")

    if n_rows == 0:
        return loss_buf, hit_buf if return_hits else None, ent_buf if return_entropy else None

    if compute_grad:
        if grad_scale is None or not torch.is_tensor(grad_scale):
            raise ValueError(
                "muse_fused_softcap_ce_inplace requires a 0-d device grad_scale tensor when compute_grad=True."
            )
        if grad_scale.ndim != 0 or grad_scale.device != device:
            raise ValueError(
                f"grad_scale must be a 0-d tensor on {device}, got shape {grad_scale.shape} on {grad_scale.device}."
            )
        scale_ptr = grad_scale if grad_scale.dtype == torch.float32 else grad_scale.to(dtype=torch.float32)
    else:
        scale_ptr = loss_buf

    has_scale, scale_f, has_cap, cap_f = _normalize_transform_params(logit_scale, softcap)
    block_size, num_warps = _resolve_block_size(n_cols)
    _muse_softcap_ce_inplace_kernel[(n_rows,)](
        raw,
        targets,
        scale_ptr,
        loss_buf,
        ent_buf if ent_buf is not None else loss_buf,
        hit_buf if hit_buf is not None else targets,
        raw.stride(0),
        raw.stride(1),
        targets.stride(0),
        n_cols,
        int(ignore_index),
        scale_f,
        cap_f,
        HAS_LOGIT_SCALE=has_scale,
        HAS_SOFTCAP=has_cap,
        COMPUTE_GRAD=bool(compute_grad),
        RETURN_ENTROPY=bool(return_entropy),
        RETURN_HITS=bool(return_hits),
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return loss_buf, hit_buf if return_hits else None, ent_buf if return_entropy else None


def warm_muse_fused_ce_kernels(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    vocab_size: int = 202_048,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> bool:
    """Precompile the forward, single-pass, and backward Triton CE variants before training or CUDA Graph capture."""
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return False
    if dtype not in _SUPPORTED_DTYPES or vocab_size <= 0:
        return False
    has_scale, scale_f, has_cap, cap_f = _normalize_transform_params(logit_scale, softcap)
    block_size, _ = _resolve_block_size(vocab_size)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sig = (dev_idx, dtype, block_size, has_scale, has_cap)
    if sig in _warmed_ce_variants:
        return True
    cols = min(int(vocab_size), block_size)
    with torch.no_grad():
        raw = torch.zeros((4, cols), device=device, dtype=dtype)
        targets = torch.zeros((4,), device=device, dtype=torch.int64)
        grad_scale = torch.ones((), device=device, dtype=torch.float32)
        for compute_grad, return_entropy, return_hits in (
            (True, True, True),
            (False, True, True),
            (True, False, False),
        ):
            muse_fused_softcap_ce_inplace(
                raw,
                targets,
                grad_scale=grad_scale if compute_grad else None,
                logit_scale=scale_f if has_scale else None,
                softcap=cap_f if has_cap else None,
                compute_grad=compute_grad,
                return_entropy=return_entropy,
                return_hits=return_hits,
            )
    _warmed_ce_variants.add(sig)
    return True
