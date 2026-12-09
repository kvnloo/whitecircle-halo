"""Zero-sync fused Triton softcap cross-entropy, shift-invariant online entropy, argmax, and in-place ``dRaw``
for Muse Glimmer's chunked LM head, preserving eager BF16 rounding boundaries."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import muse_lm_head_nvfp4_bwd_enabled, sm120_dense_lowp_bwd_sr
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.sm120_dense_lowp import (
    _FP4_E2M1_MAX,
    _FP8_E4M3_MAX,
    _NVFP4_K_ALIGN,
    _NVFP4_PTS_MIN,
    _SF_ROW_TILE,
    _pack_e2m1x2_rn,
    _sr_e2m1_f32,
    get_sm120_sr_seed_counter,
    is_sm120_cuda_device,
    preserve_sm120_sr_seed_counter,
    warm_sm120_nvfp4_bwd_gemm,
)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_TARGET_DTYPES = (torch.int64, torch.int32)
_MIN_BLOCK_SIZE = 128
_MAX_BLOCK_SIZE = 4096
_SPLIT_PASS1_MAX_BLOCK_SIZE = 2048
_TARGET_ROW_ADD_BLOCK_H = 1024
MUSE_CE_SPLIT_TOP_K = 8

_warmed_ce_variants: set[tuple[int, torch.dtype, int, bool, bool]] = set()
_warmed_split_nvfp4_variants: set[tuple[int, torch.dtype, int, bool, bool, bool, bool]] = set()


def _can_use_inv_softcap(dtype: torch.dtype, cap_f: float) -> bool:
    """Whether ``x * float32(1 / cap)`` matches ``div_rn(x, cap)`` after rounding to ``dtype`` for all finite values."""
    if not (math.isfinite(cap_f) and cap_f > 0.0):
        return False
    # Exact powers of two have exact reciprocals in IEEE 754; BF16 cap=20.0 is exhaustively bit-exact across all BF16s.
    return math.frexp(cap_f)[0] == 0.5 or (dtype == torch.bfloat16 and cap_f == 20.0)


def _resolve_block_size(vocab_size: int) -> tuple[int, int]:
    """Return ``(BLOCK_SIZE, num_warps)`` for a row of width ``vocab_size``."""
    block_size = min(_MAX_BLOCK_SIZE, max(_MIN_BLOCK_SIZE, triton.next_power_of_2(max(1, int(vocab_size)))))
    num_warps = 8 if block_size >= 2048 else 4
    return block_size, num_warps


def _resolve_split_pass1_block_size(vocab_size: int) -> tuple[int, int]:
    """Return ``(BLOCK_SIZE, num_warps)`` keeping split-CE Pass 1 at ``<= 64`` regs with 128-bit vectorized loads."""
    block_size = min(
        _SPLIT_PASS1_MAX_BLOCK_SIZE, max(_MIN_BLOCK_SIZE, triton.next_power_of_2(max(1, int(vocab_size))))
    )
    num_warps = 8 if block_size >= 1024 else 4
    return block_size, num_warps


@triton.jit
def _fast_tanh_f32(x):
    """Hardware approximate FP32 ``tanh`` (``MUFU.TANH``) for vectorized softcap blocks."""
    return tl.inline_asm_elementwise(
        asm="tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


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


@triton.jit(debug=True, do_not_specialize=["n_rows", "n_cols", "stride_y", "ignore_index"])
def _muse_ce_check_target_bounds_kernel(
    y_ptr,
    stride_y,
    n_rows,
    n_cols,
    ignore_index,
    BLOCK_M: tl.constexpr,
):
    """Zero-sync 1-CTA device bounds check for non-ignored targets so Pass-1/Pass-2 stay ``debug=False``."""
    zero_i64 = tl.zeros((), dtype=tl.int64)
    n_rows_i64 = zero_i64 + n_rows
    n_cols_i64 = zero_i64 + n_cols
    ignore_i64 = zero_i64 + ignore_index
    sy = zero_i64 + stride_y
    offs_blk = tl.arange(0, BLOCK_M).to(tl.int64)
    for r0 in range(0, n_rows, BLOCK_M):
        idx = (zero_i64 + r0) + offs_blk
        mask = idx < n_rows_i64
        y = tl.load(y_ptr + idx * sy, mask=mask, other=ignore_i64).to(tl.int64)
        ok = (~mask) | (y == ignore_i64) | ((y >= 0) & (y < n_cols_i64))
        tl.device_assert(ok, "muse_fused_softcap_ce_split_nvfp4_sr target out of bounds")


@triton.jit(
    do_not_specialize=[
        "n_cols",
        "stride_x_row",
        "stride_x_col",
        "stride_y",
        "stride_topk_idx_row",
        "stride_topk_idx_k",
        "stride_topk_coeff_row",
        "stride_topk_coeff_k",
        "ignore_index",
        "logit_scale",
        "softcap",
        "inv_softcap",
    ],
)
def _muse_softcap_ce_split_pass1_kernel(
    x_ptr,
    y_ptr,
    grad_scale_ptr,
    loss_ptr,
    entropy_ptr,
    hit_ptr,
    row_m_ptr,
    row_log_d_ptr,
    row_amax_ptr,
    target_coeff_ptr,
    topk_idx_ptr,
    topk_coeff_ptr,
    stride_x_row,
    stride_x_col,
    stride_y,
    stride_topk_idx_row,
    stride_topk_idx_k,
    stride_topk_coeff_row,
    stride_topk_coeff_k,
    n_cols,
    ignore_index,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    USE_INV_CAP: tl.constexpr,
    RETURN_ENTROPY: tl.constexpr,
    RETURN_HITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Exact target + top-8 split Pass 1: exact forward CE/entropy/hits, online top-8 off-target ``(idx, coeff)``,
    exact ``row_amax`` excluding target and top-8, per-row ``(m, log_d)`` metadata, and exact signed
    ``target_coeff = (p_y - 1) * eff_scale * s'_y``."""
    zero_i64 = tl.zeros((), dtype=tl.int64)
    zero_i32 = tl.zeros((), dtype=tl.int32)
    neg1_i32 = tl.full((), -1, dtype=tl.int32)
    zero_f = tl.zeros((), dtype=tl.float32)
    row = tl.program_id(0).to(tl.int64)
    stride_row_i64 = zero_i64 + stride_x_row
    stride_col_i64 = zero_i64 + stride_x_col
    stride_y_i64 = zero_i64 + stride_y
    stride_ti_row = zero_i64 + stride_topk_idx_row
    stride_ti_k = zero_i64 + stride_topk_idx_k
    stride_tc_row = zero_i64 + stride_topk_coeff_row
    stride_tc_k = zero_i64 + stride_topk_coeff_k
    n_cols_i64 = zero_i64 + n_cols
    ignore_i64 = zero_i64 + ignore_index
    scale_f32 = (zero_f + logit_scale).to(tl.float32)
    cap_f32 = (zero_f + softcap).to(tl.float32)
    inv_cap_f32 = (zero_f + inv_softcap).to(tl.float32)
    dtype = x_ptr.dtype.element_ty
    idx_dtype = topk_idx_ptr.dtype.element_ty
    neg1_idx = neg1_i32.to(idx_dtype)

    row_ptr = x_ptr + row * stride_row_i64
    y = tl.load(y_ptr + row * stride_y_i64).to(tl.int64)

    if y == ignore_i64:
        tl.store(loss_ptr + row, zero_f)
        if RETURN_ENTROPY:
            tl.store(entropy_ptr + row, zero_f)
        if RETURN_HITS:
            tl.store(hit_ptr + row, zero_i64)
        tl.store(row_m_ptr + row, zero_f)
        tl.store(row_log_d_ptr + row, zero_f)
        tl.store(row_amax_ptr + row, zero_f)
        tl.store(target_coeff_ptr + row, zero_f)
        idx_base = topk_idx_ptr + row * stride_ti_row
        coeff_base = topk_coeff_ptr + row * stride_tc_row
        for k in tl.static_range(8):
            tl.store(idx_base + k * stride_ti_k, neg1_idx)
            tl.store(coeff_base + k * stride_tc_k, zero_f)
    else:
        in_bounds = (y >= 0) & (y < n_cols_i64)
        target_raw = tl.load(row_ptr + y * stride_col_i64, mask=in_bounds, other=0.0).to(tl.float32)
        target_xs = (target_raw * scale_f32).to(dtype).to(tl.float32) if HAS_LOGIT_SCALE else target_raw
        if HAS_SOFTCAP:
            target_u = (
                ((target_xs * inv_cap_f32) if USE_INV_CAP else tl.math.div_rn(target_xs, cap_f32))
                .to(dtype)
                .to(tl.float32)
            )
            target_t = tanh(target_u).to(dtype).to(tl.float32)
            target_logit = (target_t * cap_f32).to(dtype).to(tl.float32)
        else:
            target_t = zero_f
            target_logit = target_xs

        m = tl.full((), float("-inf"), dtype=tl.float32)
        d = zero_f
        u_max = zero_f
        w_ent = zero_f
        argmax_idx = zero_i64
        v0 = zero_f
        v1 = zero_f
        v2 = zero_f
        v3 = zero_f
        v4 = zero_f
        v5 = zero_f
        v6 = zero_f
        v7 = zero_f
        i0 = neg1_i32
        i1 = neg1_i32
        i2 = neg1_i32
        i3 = neg1_i32
        i4 = neg1_i32
        i5 = neg1_i32
        i6 = neg1_i32
        i7 = neg1_i32
        block_size_i32 = tl.full((), BLOCK_SIZE, dtype=tl.int32)
        one_i32 = tl.full((), 1, dtype=tl.int32)
        eight_i32 = tl.full((), 8, dtype=tl.int32)

        for col0 in range(0, n_cols, BLOCK_SIZE):
            local_offs = tl.arange(0, BLOCK_SIZE)
            offs = (zero_i64 + col0) + local_offs.to(tl.int64)
            mask = offs < n_cols_i64
            x_raw = tl.load(row_ptr + offs * stride_col_i64, mask=mask, other=0.0).to(tl.float32)
            x_s = (x_raw * scale_f32).to(dtype).to(tl.float32) if HAS_LOGIT_SCALE else x_raw
            if HAS_SOFTCAP:
                u_cap = ((x_s * inv_cap_f32) if USE_INV_CAP else tl.math.div_rn(x_s, cap_f32)).to(dtype).to(tl.float32)
                t = _fast_tanh_f32(u_cap).to(dtype).to(tl.float32)
                z = (t * cap_f32).to(dtype).to(tl.float32)
            else:
                t = zero_f
                z = x_s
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

            off_target = mask & (offs != y)
            smooth_unnorm = tl.where(
                off_target,
                probs_unnorm * tl.maximum(1.0 - t * t, 0.0) if HAS_SOFTCAP else probs_unnorm,
                0.0,
            )

            v0 = v0 * alpha
            v1 = v1 * alpha
            v2 = v2 * alpha
            v3 = v3 * alpha
            v4 = v4 * alpha
            v5 = v5 * alpha
            v6 = v6 * alpha
            v7 = v7 * alpha
            u_max = u_max * alpha

            blk_max = tl.max(smooth_unnorm, axis=0)
            if blk_max > v7:
                rem = smooth_unnorm
                rem_max = blk_max
                it = zero_i32
                while (rem_max > v7) & (it < eight_i32):
                    first_loc = tl.min(tl.where(rem == rem_max, local_offs, block_size_i32), axis=0)
                    cand_idx = (zero_i32 + col0).to(tl.int32) + first_loc
                    u_max = tl.maximum(u_max, v7)
                    c_v = rem_max
                    c_i = cand_idx

                    gt0 = c_v > v0
                    nv0 = tl.where(gt0, c_v, v0)
                    ni0 = tl.where(gt0, c_i, i0)
                    c_v = tl.where(gt0, v0, c_v)
                    c_i = tl.where(gt0, i0, c_i)
                    v0 = nv0
                    i0 = ni0

                    gt1 = c_v > v1
                    nv1 = tl.where(gt1, c_v, v1)
                    ni1 = tl.where(gt1, c_i, i1)
                    c_v = tl.where(gt1, v1, c_v)
                    c_i = tl.where(gt1, i1, c_i)
                    v1 = nv1
                    i1 = ni1

                    gt2 = c_v > v2
                    nv2 = tl.where(gt2, c_v, v2)
                    ni2 = tl.where(gt2, c_i, i2)
                    c_v = tl.where(gt2, v2, c_v)
                    c_i = tl.where(gt2, i2, c_i)
                    v2 = nv2
                    i2 = ni2

                    gt3 = c_v > v3
                    nv3 = tl.where(gt3, c_v, v3)
                    ni3 = tl.where(gt3, c_i, i3)
                    c_v = tl.where(gt3, v3, c_v)
                    c_i = tl.where(gt3, i3, c_i)
                    v3 = nv3
                    i3 = ni3

                    gt4 = c_v > v4
                    nv4 = tl.where(gt4, c_v, v4)
                    ni4 = tl.where(gt4, c_i, i4)
                    c_v = tl.where(gt4, v4, c_v)
                    c_i = tl.where(gt4, i4, c_i)
                    v4 = nv4
                    i4 = ni4

                    gt5 = c_v > v5
                    nv5 = tl.where(gt5, c_v, v5)
                    ni5 = tl.where(gt5, c_i, i5)
                    c_v = tl.where(gt5, v5, c_v)
                    c_i = tl.where(gt5, i5, c_i)
                    v5 = nv5
                    i5 = ni5

                    gt6 = c_v > v6
                    nv6 = tl.where(gt6, c_v, v6)
                    ni6 = tl.where(gt6, c_i, i6)
                    c_v = tl.where(gt6, v6, c_v)
                    c_i = tl.where(gt6, i6, c_i)
                    v6 = nv6
                    i6 = ni6

                    v7 = c_v
                    i7 = c_i

                    rem = tl.where(local_offs == first_loc, zero_f, rem)
                    rem_max = tl.max(rem, axis=0)
                    it = it + one_i32
                u_max = tl.maximum(u_max, rem_max)
            else:
                u_max = tl.maximum(u_max, blk_max)

        log_d = tl.log(d)
        ce = (m - target_logit) + log_d
        tl.store(loss_ptr + row, ce)
        if RETURN_ENTROPY:
            tl.store(entropy_ptr + row, log_d + w_ent / d)
        if RETURN_HITS:
            tl.store(hit_ptr + row, (argmax_idx == y).to(tl.int64))

        row_scale = tl.load(grad_scale_ptr).to(tl.float32)
        eff_scale = (row_scale * scale_f32) if HAS_LOGIT_SCALE else row_scale
        row_amax = (u_max / d) * tl.abs(eff_scale)
        target_sp = tl.maximum(1.0 - target_t * target_t, 0.0) if HAS_SOFTCAP else 1.0
        target_prob = tl.exp(target_logit - m) / d
        target_coeff = (target_prob - 1.0) * eff_scale * target_sp
        inv_d_eff = eff_scale / d

        tl.store(row_m_ptr + row, m)
        tl.store(row_log_d_ptr + row, log_d)
        tl.store(row_amax_ptr + row, row_amax)
        tl.store(target_coeff_ptr + row, target_coeff)

        idx_base = topk_idx_ptr + row * stride_ti_row
        coeff_base = topk_coeff_ptr + row * stride_tc_row
        tl.store(idx_base + 0 * stride_ti_k, i0.to(idx_dtype))
        tl.store(idx_base + 1 * stride_ti_k, i1.to(idx_dtype))
        tl.store(idx_base + 2 * stride_ti_k, i2.to(idx_dtype))
        tl.store(idx_base + 3 * stride_ti_k, i3.to(idx_dtype))
        tl.store(idx_base + 4 * stride_ti_k, i4.to(idx_dtype))
        tl.store(idx_base + 5 * stride_ti_k, i5.to(idx_dtype))
        tl.store(idx_base + 6 * stride_ti_k, i6.to(idx_dtype))
        tl.store(idx_base + 7 * stride_ti_k, i7.to(idx_dtype))
        tl.store(coeff_base + 0 * stride_tc_k, tl.where(i0 >= 0, v0 * inv_d_eff, zero_f))
        tl.store(coeff_base + 1 * stride_tc_k, tl.where(i1 >= 0, v1 * inv_d_eff, zero_f))
        tl.store(coeff_base + 2 * stride_tc_k, tl.where(i2 >= 0, v2 * inv_d_eff, zero_f))
        tl.store(coeff_base + 3 * stride_tc_k, tl.where(i3 >= 0, v3 * inv_d_eff, zero_f))
        tl.store(coeff_base + 4 * stride_tc_k, tl.where(i4 >= 0, v4 * inv_d_eff, zero_f))
        tl.store(coeff_base + 5 * stride_tc_k, tl.where(i5 >= 0, v5 * inv_d_eff, zero_f))
        tl.store(coeff_base + 6 * stride_tc_k, tl.where(i6 >= 0, v6 * inv_d_eff, zero_f))
        tl.store(coeff_base + 7 * stride_tc_k, tl.where(i7 >= 0, v7 * inv_d_eff, zero_f))


@triton.jit(do_not_specialize=["n_rows"])
def _muse_ce_finalize_nvfp4_pts_kernel(
    row_amax_ptr,
    pts_out_ptr,
    seed_counter_ptr,
    n_rows,
    inv_denom,
    min_pts,
    INC_SEED: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Finalize chunk-global NVFP4 ``per_tensor_scale`` from Pass-1 ``row_amax`` (zero atomics, zero memset,
    NaN-preserving) and advance the device SR seed counter deterministically."""
    zero_i64 = tl.zeros((), dtype=tl.int64)
    n_rows_i64 = zero_i64 + n_rows
    max_vec = tl.zeros((BLOCK_M,), dtype=tl.float32)
    offs_blk = tl.arange(0, BLOCK_M).to(tl.int64)
    for r0 in range(0, n_rows, BLOCK_M):
        idx = (zero_i64 + r0) + offs_blk
        mask = idx < n_rows_i64
        vals = tl.load(row_amax_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        is_nan = (max_vec != max_vec) | (vals != vals)
        max_vec = tl.where(is_nan, max_vec + vals, tl.maximum(max_vec, vals))
    any_nan = tl.sum((max_vec != max_vec).to(tl.int32), axis=0) > 0
    global_amax = tl.max(max_vec, axis=0)
    pts_val = tl.where(any_nan, tl.sum(max_vec, axis=0), tl.maximum(global_amax * inv_denom, min_pts))
    tl.store(pts_out_ptr, pts_val)
    if INC_SEED:
        tl.store(seed_counter_ptr, tl.load(seed_counter_ptr) + 1)


@triton.jit(
    do_not_specialize=[
        "M",
        "K",
        "RK",
        "stride_xm",
        "stride_xk",
        "stride_y",
        "stride_topk_idx_row",
        "stride_topk_idx_k",
        "ignore_index",
        "logit_scale",
        "softcap",
        "inv_softcap",
    ],
)
def _muse_softcap_d_smooth_to_nvfp4_sr_kernel(
    x_ptr,
    y_ptr,
    topk_idx_ptr,
    grad_scale_ptr,
    row_m_ptr,
    row_log_d_ptr,
    pts_ptr,
    q_ptr,
    sf_ptr,
    sr_seed_ptr,
    M,
    K,
    RK,
    stride_xm,
    stride_xk,
    stride_y,
    stride_topk_idx_row,
    stride_topk_idx_k,
    ignore_index,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    USE_INV_CAP: tl.constexpr,
    USE_SR: tl.constexpr,
    TOP_K: tl.constexpr = 8,
    CONTIGUOUS_K: tl.constexpr = True,
    CONTIGUOUS_TOPK_ROW: tl.constexpr = True,
    ALIGNED_XM: tl.constexpr = False,
    ALIGNED_K64: tl.constexpr = True,
):
    """Fused Pass 2: compute smooth ``dRaw_smooth = p * eff_scale * s'`` in registers excluding target and top-K
    indices, emitting SM120 blocked-SF NVFP4-SR ``(q_u8, sf_fp8)`` directly without materializing BF16 ``dRaw``."""
    zero_i64 = tl.zeros((), dtype=tl.int64)
    zero_f = tl.zeros((), dtype=tl.float32)
    pid_m = tl.program_id(0).to(tl.int64)
    rk_idx = tl.program_id(1).to(tl.int64)
    m_i64 = zero_i64 + M
    k_i64 = zero_i64 + K
    rk_i64 = zero_i64 + RK
    sxm = tl.multiple_of((zero_i64 + stride_xm), 8) if ALIGNED_XM else (zero_i64 + stride_xm)
    sxk = zero_i64 + stride_xk
    sy = zero_i64 + stride_y
    stride_ti_row = zero_i64 + stride_topk_idx_row
    stride_ti_k = zero_i64 + stride_topk_idx_k
    ignore_i64 = zero_i64 + ignore_index
    k_half_i64 = rk_i64 * 32

    scale_f32 = (zero_f + logit_scale).to(tl.float32)
    cap_f32 = (zero_f + softcap).to(tl.float32)
    inv_cap_f32 = (zero_f + inv_softcap).to(tl.float32)
    dtype = x_ptr.dtype.element_ty

    inv_pts = 1.0 / tl.load(pts_ptr).to(tl.float32)
    row_scale = tl.load(grad_scale_ptr).to(tl.float32)
    eff_scale = (row_scale * scale_f32) if HAS_LOGIT_SCALE else row_scale
    sr_seed = tl.load(sr_seed_ptr) if USE_SR else 0

    offs_r32 = tl.arange(0, 32).to(tl.int64)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k16 = tl.arange(0, 16)
    offs_k4 = tl.arange(0, 4)

    rows_i64 = pid_m * 32 + offs_r32
    m_mask = rows_i64 < m_i64
    cols_i64 = rk_idx * 64 + offs_k64.to(tl.int64)
    cols_i32 = (rk_idx * 64).to(tl.int32) + offs_k64

    y_vec = tl.load(y_ptr + rows_i64 * sy, mask=m_mask, other=ignore_i64).to(tl.int64)
    row_valid = m_mask & (y_vec != ignore_i64)
    row_m = tl.load(row_m_ptr + rows_i64, mask=row_valid, other=0.0).to(tl.float32)
    row_log_d = tl.load(row_log_d_ptr + rows_i64, mask=row_valid, other=0.0).to(tl.float32)

    if CONTIGUOUS_K:
        x_ptrs = x_ptr + rows_i64[:, None] * sxm + (rk_idx * 64) + offs_k64[None, :]
    else:
        x_ptrs = x_ptr + rows_i64[:, None] * sxm + cols_i64[None, :] * sxk

    if ALIGNED_K64:
        load_mask = row_valid[:, None]
    else:
        k_mask = cols_i64 < k_i64
        load_mask = row_valid[:, None] & k_mask[None, :]
    x_raw = tl.load(x_ptrs, mask=load_mask, other=0.0).to(tl.float32)

    x_s = (x_raw * scale_f32).to(dtype).to(tl.float32) if HAS_LOGIT_SCALE else x_raw
    if HAS_SOFTCAP:
        u_cap = ((x_s * inv_cap_f32) if USE_INV_CAP else tl.math.div_rn(x_s, cap_f32)).to(dtype).to(tl.float32)
        t = _fast_tanh_f32(u_cap).to(dtype).to(tl.float32)
        z = (t * cap_f32).to(dtype).to(tl.float32)
        sp = tl.maximum(1.0 - t * t, 0.0)
    else:
        z = x_s
        sp = 1.0
    prob = tl.exp((z - row_m[:, None]) - row_log_d[:, None])
    off_target_mask = load_mask & (cols_i64[None, :] != y_vec[:, None])
    for k in tl.static_range(TOP_K):
        if CONTIGUOUS_TOPK_ROW:
            k_ptrs = topk_idx_ptr + k * stride_ti_k + rows_i64
        else:
            k_ptrs = topk_idx_ptr + rows_i64 * stride_ti_row + k * stride_ti_k
        k_vec = tl.load(k_ptrs, mask=row_valid, other=-1).to(tl.int32)
        off_target_mask = off_target_mask & (cols_i32[None, :] != k_vec[:, None])
    d_smooth = tl.where(off_target_mask, prob * eff_scale * sp, 0.0)

    x_blk = tl.reshape(d_smooth, [32, 4, 16])
    amax = tl.max(tl.abs(x_blk), axis=2)
    sc_raw = amax * (inv_pts / 6.0)
    sc_clamped = tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
    sc_fp8 = sc_clamped.to(tl.float8e4nv)
    inv_sc = inv_pts / sc_fp8.to(tl.float32)
    x_scaled = tl.reshape(x_blk * inv_sc[:, :, None], [32, 64])

    if USE_SR:
        x_lo, x_hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
        x0, x2 = tl.split(tl.reshape(x_lo, [32, 16, 2]))
        x1, x3 = tl.split(tl.reshape(x_hi, [32, 16, 2]))
        quad_id64 = rows_i64[:, None] * (rk_i64 * 16) + (rk_idx * 16 + offs_k16.to(tl.int64))[None, :]
        q_lo32 = (quad_id64 & 0xFFFFFFFF).to(tl.int32)
        q_hi32 = ((quad_id64 >> 32) & 0xFFFFFFFF).to(tl.int32)
        u0, u1, u2, u3 = tl.rand4x(sr_seed ^ (q_hi32 * -1640531527), q_lo32, n_rounds=7)
        lo = tl.reshape(tl.join(_sr_e2m1_f32(x0, u0), _sr_e2m1_f32(x2, u2)), [32, 32])
        hi = tl.reshape(tl.join(_sr_e2m1_f32(x1, u1), _sr_e2m1_f32(x3, u3)), [32, 32])
    else:
        lo, hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))

    q_u8 = _pack_e2m1x2_rn(lo, hi)
    q_ptrs = q_ptr + rows_i64[:, None] * k_half_i64 + (rk_idx * 32) + offs_k32[None, :]
    tl.store(q_ptrs, q_u8, mask=m_mask[:, None])

    rm_idx = pid_m // 4
    r4 = pid_m % 4
    sf_base = (rm_idx * rk_i64 + rk_idx) * 512 + r4 * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None] * 16 + offs_k4[None, :]
    sc_out = tl.where(m_mask[:, None], sc_fp8, tl.zeros((32, 4), dtype=tl.float8e4nv))
    tl.store(sf_ptrs, sc_out)


@triton.jit(
    do_not_specialize=[
        "vocab_size",
        "hidden_dim",
        "stride_dh_row",
        "stride_dh_col",
        "stride_out_row",
        "stride_out_col",
        "stride_w_row",
        "stride_w_col",
        "stride_y",
        "stride_topk_idx_row",
        "stride_topk_idx_k",
        "stride_topk_coeff_row",
        "stride_topk_coeff_k",
        "ignore_index",
    ],
)
def _muse_lm_head_add_target_rows_kernel(
    dh_in_ptr,
    out_ptr,
    w_ptr,
    y_ptr,
    target_coeff_ptr,
    topk_idx_ptr,
    topk_coeff_ptr,
    vocab_size,
    hidden_dim,
    stride_dh_row,
    stride_dh_col,
    stride_out_row,
    stride_out_col,
    stride_w_row,
    stride_w_col,
    stride_y,
    stride_topk_idx_row,
    stride_topk_idx_k,
    stride_topk_coeff_row,
    stride_topk_coeff_k,
    ignore_index,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Exact target + top-K row gather-add: ``out[i] = dh_in[i] + c_y * W[y_i] + sum_k c_k * W[idx_{i,k}]`` on
    valid rows and exact ``0.0`` on ignored rows, using 64-bit offsets across ``V * H``."""
    zero_i64 = tl.zeros((), dtype=tl.int64)
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    vocab_i64 = zero_i64 + vocab_size
    h_i64 = zero_i64 + hidden_dim
    ignore_i64 = zero_i64 + ignore_index
    stride_w_row_i64 = zero_i64 + stride_w_row
    stride_w_col_i64 = zero_i64 + stride_w_col
    stride_ti_row = zero_i64 + stride_topk_idx_row
    stride_ti_k = zero_i64 + stride_topk_idx_k
    stride_tc_row = zero_i64 + stride_topk_coeff_row
    stride_tc_k = zero_i64 + stride_topk_coeff_k
    offs = col_blk * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = offs < h_i64

    out_dtype = out_ptr.dtype.element_ty
    out_ptrs = out_ptr + row * (zero_i64 + stride_out_row) + offs * (zero_i64 + stride_out_col)
    y = tl.load(y_ptr + row * (zero_i64 + stride_y)).to(tl.int64)
    if y == ignore_i64:
        tl.store(out_ptrs, tl.zeros((BLOCK_H,), dtype=tl.float32).to(out_dtype), mask=mask)
    else:
        in_bounds = (y >= 0) & (y < vocab_i64)
        coeff = tl.load(target_coeff_ptr + row).to(tl.float32)
        dh_cur = tl.load(
            dh_in_ptr + row * (zero_i64 + stride_dh_row) + offs * (zero_i64 + stride_dh_col),
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        w_row = tl.load(
            w_ptr + y * stride_w_row_i64 + offs * stride_w_col_i64,
            mask=mask & in_bounds,
            other=0.0,
        ).to(tl.float32)
        acc = dh_cur + coeff * w_row
        idx_base = topk_idx_ptr + row * stride_ti_row
        coeff_base = topk_coeff_ptr + row * stride_tc_row
        for k in tl.static_range(TOP_K):
            k_idx = tl.load(idx_base + k * stride_ti_k).to(tl.int64)
            if (k_idx >= 0) & (k_idx < vocab_i64) & (k_idx != y):
                k_coeff = tl.load(coeff_base + k * stride_tc_k).to(tl.float32)
                w_k = tl.load(
                    w_ptr + k_idx * stride_w_row_i64 + offs * stride_w_col_i64,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                acc = acc + k_coeff * w_k
        tl.store(out_ptrs, acc.to(out_dtype), mask=mask)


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


def muse_softcap_ce_split_reference(
    raw: torch.Tensor,
    targets: torch.Tensor,
    *,
    grad_scale: torch.Tensor | float,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_entropy: bool = True,
    return_hits: bool = True,
    top_k: int = 0,
):
    """Pure-PyTorch exact target (+ top-K off-target) split reference returning
    ``(loss, hits, entropy, d_raw_smooth, target_coeff, row_amax)`` when ``top_k == 0``, or with trailing
    ``(topk_idx, topk_coeff)`` when ``top_k > 0``. ``row_amax`` strictly excludes target and all top-K indices."""
    if raw.ndim != 2 or targets.ndim != 1 or raw.shape[0] != targets.shape[0]:
        raise ValueError(
            f"muse_softcap_ce_split_reference expects raw [C, V] and targets [C], got {tuple(raw.shape)} and "
            f"{tuple(targets.shape)}."
        )
    if top_k < 0:
        raise ValueError(f"muse_softcap_ce_split_reference requires top_k >= 0, got {top_k}.")
    n_rows, n_cols = raw.shape
    if n_cols == 0:
        raise ValueError("muse_softcap_ce_split_reference requires non-empty vocabulary dimension V > 0.")

    device = raw.device
    dtype = raw.dtype
    acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    if n_rows == 0:
        empty_loss = torch.empty((0,), device=device, dtype=acc_dtype)
        empty_hits = torch.empty((0,), device=device, dtype=torch.int64) if return_hits else None
        empty_ent = torch.empty((0,), device=device, dtype=acc_dtype) if return_entropy else None
        empty_smooth = torch.empty((0, n_cols), device=device, dtype=acc_dtype)
        empty_coeff = torch.empty((0,), device=device, dtype=acc_dtype)
        empty_amax = torch.empty((0,), device=device, dtype=acc_dtype)
        if top_k > 0:
            return (
                empty_loss,
                empty_hits,
                empty_ent,
                empty_smooth,
                empty_coeff,
                empty_amax,
                torch.empty((0, top_k), device=device, dtype=torch.int32),
                torch.empty((0, top_k), device=device, dtype=acc_dtype),
            )
        return empty_loss, empty_hits, empty_ent, empty_smooth, empty_coeff, empty_amax

    has_scale, scale_f, has_cap, cap_f = _normalize_transform_params(logit_scale, softcap)
    if (has_scale and not math.isfinite(scale_f)) or (has_cap and not math.isfinite(cap_f)):
        raise ValueError(
            f"muse_softcap_ce_split_reference requires finite logit_scale and softcap, got {logit_scale!r} and "
            f"{softcap!r}."
        )

    x_raw = raw.to(acc_dtype)
    if dtype == torch.float64:
        x_s = (x_raw * scale_f) if has_scale else x_raw
        if has_cap:
            t = torch.tanh(x_s / cap_f)
            z = t * cap_f
        else:
            t = None
            z = x_s
    else:
        x_s = (x_raw * scale_f).to(dtype).to(acc_dtype) if has_scale else x_raw
        if has_cap:
            u = (x_s / cap_f).to(dtype).to(acc_dtype)
            t = torch.tanh(u).to(dtype).to(acc_dtype)
            z = (t * cap_f).to(dtype).to(acc_dtype)
        else:
            t = None
            z = x_s

    targets_i64 = targets.to(torch.int64)
    valid = targets_i64 != int(ignore_index)
    if bool((valid & ((targets_i64 < 0) | (targets_i64 >= n_cols))).any().item()):
        raise IndexError(
            f"muse_softcap_ce_split_reference target out of bounds for vocabulary size {n_cols} "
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

    scale_t = (
        grad_scale.to(device=device, dtype=acc_dtype)
        if torch.is_tensor(grad_scale)
        else torch.full((), float(grad_scale), device=device, dtype=acc_dtype)
    )
    eff_scale = (scale_t * scale_f) if has_scale else scale_t
    prob = torch.exp((z - m.unsqueeze(-1)) - log_d.unsqueeze(-1))
    if has_cap and t is not None:
        sp = (1.0 - t * t).clamp(min=0.0)
        target_t = t.gather(1, safe_y.unsqueeze(1)).squeeze(1)
        target_sp = (1.0 - target_t * target_t).clamp(min=0.0)
    else:
        sp = torch.ones_like(prob)
        target_sp = torch.ones_like(log_d)

    col_idx = torch.arange(n_cols, device=device, dtype=torch.int64).unsqueeze(0)
    off_target = valid.unsqueeze(-1) & (col_idx != safe_y.unsqueeze(-1))
    smooth_mag = torch.where(off_target, prob * sp, torch.zeros_like(prob))
    target_prob = torch.exp(target_z - m) / d
    target_coeff = torch.where(valid, (target_prob - 1.0) * eff_scale * target_sp, torch.zeros_like(log_d))

    if top_k > 0:
        k_take = min(top_k, n_cols)
        top_vals, top_pos = torch.topk(smooth_mag, k=k_take, dim=-1, largest=True, sorted=True)
        slot_valid = valid.unsqueeze(-1) & (top_vals > 0.0)
        idx_take = torch.where(slot_valid, top_pos.to(torch.int32), torch.full_like(top_pos, -1, dtype=torch.int32))
        coeff_take = torch.where(slot_valid, top_vals * eff_scale, torch.zeros_like(top_vals))
        if k_take < top_k:
            pad_n = top_k - k_take
            topk_idx = torch.cat([idx_take, torch.full((n_rows, pad_n), -1, device=device, dtype=torch.int32)], dim=-1)
            topk_coeff = torch.cat([coeff_take, torch.zeros((n_rows, pad_n), device=device, dtype=acc_dtype)], dim=-1)
        else:
            topk_idx = idx_take
            topk_coeff = coeff_take
        excl_mask = off_target.clone()
        row_arange = torch.arange(n_rows, device=device, dtype=torch.int64)
        for k in range(k_take):
            k_col = top_pos[:, k]
            k_ok = slot_valid[:, k]
            excl_mask[row_arange[k_ok], k_col[k_ok]] = False
        d_raw_smooth = torch.where(excl_mask, prob * eff_scale * sp, torch.zeros_like(prob))
        row_amax = d_raw_smooth.abs().amax(dim=-1)
        return loss, hits, entropy, d_raw_smooth, target_coeff, row_amax, topk_idx, topk_coeff

    d_raw_smooth = torch.where(off_target, prob * eff_scale * sp, torch.zeros_like(prob))
    row_amax = d_raw_smooth.abs().amax(dim=-1)
    return loss, hits, entropy, d_raw_smooth, target_coeff, row_amax


def muse_lm_head_add_target_rows_reference(
    dh_smooth: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    target_coeff: torch.Tensor,
    *,
    topk_idx: torch.Tensor | None = None,
    topk_coeff: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Pure-PyTorch exact target + top-K row correction on valid rows and exact ``0.0`` on ignored rows."""
    dst_dtype = dh_smooth.dtype if out_dtype is None else out_dtype
    acc_dtype = torch.float64 if dst_dtype == torch.float64 else torch.float32
    if dh_smooth.shape[0] == 0:
        return torch.empty(dh_smooth.shape, device=dh_smooth.device, dtype=dst_dtype)
    targets_i64 = targets.to(torch.int64)
    valid = targets_i64 != int(ignore_index)
    safe_y = torch.where(valid, targets_i64, 0)
    w_rows = weight.index_select(0, safe_y).to(acc_dtype)
    out = dh_smooth.to(acc_dtype) + target_coeff.to(acc_dtype).unsqueeze(-1) * w_rows
    if (topk_idx is None) != (topk_coeff is None):
        raise ValueError("muse_lm_head_add_target_rows_reference requires both topk_idx and topk_coeff together.")
    if topk_idx is not None and topk_coeff is not None:
        if topk_idx.ndim != 2 or topk_coeff.shape != topk_idx.shape or topk_idx.shape[0] != dh_smooth.shape[0]:
            raise ValueError(
                f"Incompatible top-K shapes for muse_lm_head_add_target_rows_reference: "
                f"topk_idx={tuple(topk_idx.shape)}, topk_coeff={tuple(topk_coeff.shape)}, rows={dh_smooth.shape[0]}."
            )
        vocab_size = weight.shape[0]
        zeros_row = torch.zeros_like(target_coeff, dtype=acc_dtype)
        for k in range(topk_idx.shape[1]):
            k_i64 = topk_idx[:, k].to(torch.int64)
            has_k = valid & (k_i64 != targets_i64) & (k_i64 >= 0) & (k_i64 < vocab_size)
            safe_k = torch.where(has_k, k_i64, 0)
            w_k = weight.index_select(0, safe_k).to(acc_dtype)
            out = out + torch.where(has_k, topk_coeff[:, k].to(acc_dtype), zeros_row).unsqueeze(-1) * w_k
    out = torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))
    return out.to(dst_dtype)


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


def muse_fused_softcap_ce_split_nvfp4_sr(
    raw: torch.Tensor,
    targets: torch.Tensor,
    *,
    grad_scale: torch.Tensor,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    use_sr: bool | None = None,
    return_entropy: bool = True,
    return_hits: bool = True,
    loss_out: torch.Tensor | None = None,
    entropy_out: torch.Tensor | None = None,
    hits_out: torch.Tensor | None = None,
    q_out: torch.Tensor | None = None,
    sf_out: torch.Tensor | None = None,
    pts_out: torch.Tensor | None = None,
    row_m_out: torch.Tensor | None = None,
    row_log_d_out: torch.Tensor | None = None,
    row_amax_out: torch.Tensor | None = None,
    target_coeff_out: torch.Tensor | None = None,
    topk_idx_out: torch.Tensor | None = None,
    topk_coeff_out: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Run exact target + top-8 split CE Pass 1 (exact BF16 forward + online top-8 + clean ``row_amax`` excluding
    target and top-8), zero-atomic ``per_tensor_scale`` finalization, and fused Pass 2 emitting SM120 blocked-SF
    NVFP4-SR ``(q_u8, sf_fp8, pts)`` directly from registers without writing BF16 ``dRaw`` to HBM."""
    if not raw.is_cuda or not targets.is_cuda or raw.device != targets.device:
        raise RuntimeError(
            "muse_fused_softcap_ce_split_nvfp4_sr requires CUDA tensors on the same device; "
            f"got raw={raw.device}, targets={targets.device}."
        )
    if raw.ndim != 2 or targets.ndim != 1 or raw.shape[0] != targets.shape[0]:
        raise ValueError(
            f"muse_fused_softcap_ce_split_nvfp4_sr expects raw [C, V] and targets [C], got {tuple(raw.shape)} and "
            f"{tuple(targets.shape)}."
        )
    if raw.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"muse_fused_softcap_ce_split_nvfp4_sr does not support raw dtype {raw.dtype}.")
    if targets.dtype not in _SUPPORTED_TARGET_DTYPES:
        raise ValueError(f"muse_fused_softcap_ce_split_nvfp4_sr does not support target dtype {targets.dtype}.")
    if not torch.is_tensor(grad_scale) or grad_scale.ndim != 0 or grad_scale.device != raw.device:
        raise ValueError("muse_fused_softcap_ce_split_nvfp4_sr requires a 0-d device grad_scale tensor on raw.device.")

    n_rows, n_cols = int(raw.shape[0]), int(raw.shape[1])
    if n_cols == 0:
        raise ValueError("muse_fused_softcap_ce_split_nvfp4_sr requires non-empty vocabulary dimension V > 0.")
    if n_cols >= (1 << 31):
        raise ValueError(f"muse_fused_softcap_ce_split_nvfp4_sr requires vocabulary size < 2^31, got {n_cols}.")

    device = raw.device
    rm = (n_rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    rk = (n_cols + _NVFP4_K_ALIGN - 1) // _NVFP4_K_ALIGN
    k_half_pad = rk * 32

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
    q_buf = q_out if q_out is not None else torch.empty((n_rows, k_half_pad), device=device, dtype=torch.uint8)
    sf_buf = (
        sf_out if sf_out is not None else torch.empty((rm, rk, 32, 4, 4), device=device, dtype=torch.float8_e4m3fn)
    )
    pts_buf = pts_out if pts_out is not None else torch.empty((1,), device=device, dtype=torch.float32)
    row_m_buf = row_m_out if row_m_out is not None else torch.empty((n_rows,), device=device, dtype=torch.float32)
    row_log_d_buf = (
        row_log_d_out if row_log_d_out is not None else torch.empty((n_rows,), device=device, dtype=torch.float32)
    )
    row_amax_buf = (
        row_amax_out if row_amax_out is not None else torch.empty((n_rows,), device=device, dtype=torch.float32)
    )
    target_coeff_buf = (
        target_coeff_out
        if target_coeff_out is not None
        else torch.empty((n_rows,), device=device, dtype=torch.float32)
    )
    # Column-major (stride (1, M)) keeps top-K row loads unit-stride coalesced in Pass 2 while exposing [M, K] shape.
    topk_idx_buf = (
        topk_idx_out
        if topk_idx_out is not None
        else torch.empty((MUSE_CE_SPLIT_TOP_K, n_rows), device=device, dtype=torch.int32).transpose(0, 1)
    )
    topk_coeff_buf = (
        topk_coeff_out
        if topk_coeff_out is not None
        else torch.empty((MUSE_CE_SPLIT_TOP_K, n_rows), device=device, dtype=torch.float32).transpose(0, 1)
    )
    if (
        topk_idx_buf.device != device
        or topk_idx_buf.shape != (n_rows, MUSE_CE_SPLIT_TOP_K)
        or topk_idx_buf.dtype not in _SUPPORTED_TARGET_DTYPES
    ):
        raise ValueError(
            f"topk_idx_out must have shape ({n_rows}, {MUSE_CE_SPLIT_TOP_K}) and int32/int64 dtype on {device}, "
            f"got {tuple(topk_idx_buf.shape)}/{topk_idx_buf.dtype} on {topk_idx_buf.device}."
        )
    if (
        topk_coeff_buf.device != device
        or topk_coeff_buf.shape != (n_rows, MUSE_CE_SPLIT_TOP_K)
        or topk_coeff_buf.dtype != torch.float32
    ):
        raise ValueError(
            f"topk_coeff_out must have shape ({n_rows}, {MUSE_CE_SPLIT_TOP_K}) and float32 dtype on {device}, "
            f"got {tuple(topk_coeff_buf.shape)}/{topk_coeff_buf.dtype} on {topk_coeff_buf.device}."
        )

    if n_rows == 0:
        pts_buf.fill_(_NVFP4_PTS_MIN)
        return (
            loss_buf,
            hit_buf if return_hits else None,
            ent_buf if return_entropy else None,
            q_buf,
            sf_buf,
            pts_buf,
            target_coeff_buf,
            topk_idx_buf,
            topk_coeff_buf,
        )

    scale_ptr = grad_scale if grad_scale.dtype == torch.float32 else grad_scale.to(dtype=torch.float32)
    has_scale, scale_f, has_cap, cap_f = _normalize_transform_params(logit_scale, softcap)
    use_inv_cap = has_cap and _can_use_inv_softcap(raw.dtype, cap_f)
    inv_cap_f = (1.0 / cap_f) if use_inv_cap else 0.0
    sr_enabled = sm120_dense_lowp_bwd_sr() if use_sr is None else bool(use_sr)
    seed_counter = get_sm120_sr_seed_counter(device)

    p1_block, p1_warps = _resolve_split_pass1_block_size(n_cols)
    _muse_ce_check_target_bounds_kernel[(1,)](
        targets,
        targets.stride(0),
        n_rows,
        n_cols,
        int(ignore_index),
        BLOCK_M=1024,
        num_warps=4,
    )
    _muse_softcap_ce_split_pass1_kernel[(n_rows,)](
        raw,
        targets,
        scale_ptr,
        loss_buf,
        ent_buf if ent_buf is not None else loss_buf,
        hit_buf if hit_buf is not None else targets,
        row_m_buf,
        row_log_d_buf,
        row_amax_buf,
        target_coeff_buf,
        topk_idx_buf,
        topk_coeff_buf,
        raw.stride(0),
        raw.stride(1),
        targets.stride(0),
        topk_idx_buf.stride(0),
        topk_idx_buf.stride(1),
        topk_coeff_buf.stride(0),
        topk_coeff_buf.stride(1),
        n_cols,
        int(ignore_index),
        scale_f,
        cap_f,
        inv_cap_f,
        HAS_LOGIT_SCALE=has_scale,
        HAS_SOFTCAP=has_cap,
        USE_INV_CAP=use_inv_cap,
        RETURN_ENTROPY=bool(return_entropy),
        RETURN_HITS=bool(return_hits),
        BLOCK_SIZE=p1_block,
        num_warps=p1_warps,
    )

    inv_denom = 1.0 / (_FP8_E4M3_MAX * _FP4_E2M1_MAX)
    _muse_ce_finalize_nvfp4_pts_kernel[(1,)](
        row_amax_buf,
        pts_buf,
        seed_counter,
        n_rows,
        inv_denom,
        _NVFP4_PTS_MIN,
        INC_SEED=sr_enabled,
        BLOCK_M=1024,
        num_warps=4,
    )

    contiguous_k = raw.stride(1) == 1
    contiguous_topk_row = topk_idx_buf.stride(0) == 1
    aligned_xm = (
        contiguous_k
        and raw.element_size() in (2, 4)
        and (raw.data_ptr() % 16 == 0)
        and (raw.stride(0) % 8 == 0)
        and (raw.stride(0) < (1 << 31))
    )
    aligned_k64 = (n_cols % _NVFP4_K_ALIGN) == 0
    _muse_softcap_d_smooth_to_nvfp4_sr_kernel[(rm * 4, rk)](
        raw,
        targets,
        topk_idx_buf,
        scale_ptr,
        row_m_buf,
        row_log_d_buf,
        pts_buf,
        q_buf,
        sf_buf,
        seed_counter,
        n_rows,
        n_cols,
        rk,
        raw.stride(0),
        raw.stride(1),
        targets.stride(0),
        topk_idx_buf.stride(0),
        topk_idx_buf.stride(1),
        int(ignore_index),
        scale_f,
        cap_f,
        inv_cap_f,
        HAS_LOGIT_SCALE=has_scale,
        HAS_SOFTCAP=has_cap,
        USE_INV_CAP=use_inv_cap,
        USE_SR=sr_enabled,
        TOP_K=MUSE_CE_SPLIT_TOP_K,
        CONTIGUOUS_K=contiguous_k,
        CONTIGUOUS_TOPK_ROW=contiguous_topk_row,
        ALIGNED_XM=aligned_xm,
        ALIGNED_K64=aligned_k64,
        num_warps=8,
        num_stages=1,
    )
    return (
        loss_buf,
        hit_buf if return_hits else None,
        ent_buf if return_entropy else None,
        q_buf,
        sf_buf,
        pts_buf,
        target_coeff_buf,
        topk_idx_buf,
        topk_coeff_buf,
    )


def muse_lm_head_add_target_rows(
    dh_smooth: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    target_coeff: torch.Tensor,
    *,
    topk_idx: torch.Tensor | None = None,
    topk_coeff: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> torch.Tensor:
    """Apply exact BF16 target + top-K row correction on valid rows and exact ``0.0`` on ignored rows."""
    if not dh_smooth.is_cuda or not weight.is_cuda or not targets.is_cuda or not target_coeff.is_cuda:
        raise RuntimeError("muse_lm_head_add_target_rows requires CUDA tensors.")
    if dh_smooth.ndim != 2 or weight.ndim != 2 or targets.ndim != 1 or target_coeff.ndim != 1:
        raise ValueError(
            "muse_lm_head_add_target_rows expects dh_smooth [M, H], weight [V, H], targets [M], target_coeff [M]."
        )
    n_rows, hidden_dim = int(dh_smooth.shape[0]), int(dh_smooth.shape[1])
    vocab_size = int(weight.shape[0])
    if int(weight.shape[1]) != hidden_dim or int(targets.shape[0]) != n_rows or int(target_coeff.shape[0]) != n_rows:
        raise ValueError(
            f"Incompatible shapes for muse_lm_head_add_target_rows: dh_smooth={tuple(dh_smooth.shape)}, "
            f"weight={tuple(weight.shape)}, targets={tuple(targets.shape)}, target_coeff={tuple(target_coeff.shape)}."
        )
    if (topk_idx is None) != (topk_coeff is None):
        raise ValueError("muse_lm_head_add_target_rows requires both topk_idx and topk_coeff together.")
    if topk_idx is not None and topk_coeff is not None:
        if (
            not topk_idx.is_cuda
            or not topk_coeff.is_cuda
            or topk_idx.device != dh_smooth.device
            or topk_coeff.device != dh_smooth.device
        ):
            raise RuntimeError("muse_lm_head_add_target_rows requires topk_idx and topk_coeff on dh_smooth.device.")
        if topk_idx.ndim != 2 or topk_coeff.shape != topk_idx.shape or int(topk_idx.shape[0]) != n_rows:
            raise ValueError(
                f"Incompatible top-K shapes for muse_lm_head_add_target_rows: "
                f"topk_idx={tuple(topk_idx.shape)}, topk_coeff={tuple(topk_coeff.shape)}, rows={n_rows}."
            )
        top_k = int(topk_idx.shape[1])
        ti_ptr, ti_sr, ti_sk = topk_idx, topk_idx.stride(0), topk_idx.stride(1)
        tc_ptr, tc_sr, tc_sk = topk_coeff, topk_coeff.stride(0), topk_coeff.stride(1)
    else:
        top_k = 0
        ti_ptr, ti_sr, ti_sk = targets, 0, 0
        tc_ptr, tc_sr, tc_sk = target_coeff, 0, 0
    dst = out if out is not None else torch.empty_like(dh_smooth)
    if n_rows == 0 or hidden_dim == 0:
        return dst
    grid = (n_rows, triton.cdiv(hidden_dim, _TARGET_ROW_ADD_BLOCK_H))
    _muse_lm_head_add_target_rows_kernel[grid](
        dh_smooth,
        dst,
        weight,
        targets,
        target_coeff,
        ti_ptr,
        tc_ptr,
        vocab_size,
        hidden_dim,
        dh_smooth.stride(0),
        dh_smooth.stride(1),
        dst.stride(0),
        dst.stride(1),
        weight.stride(0),
        weight.stride(1),
        targets.stride(0),
        ti_sr,
        ti_sk,
        tc_sr,
        tc_sk,
        int(ignore_index),
        TOP_K=top_k,
        BLOCK_H=_TARGET_ROW_ADD_BLOCK_H,
        num_warps=4,
    )
    return dst


def warm_muse_split_nvfp4_ce_kernels(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    vocab_size: int = 202_048,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> bool:
    """Precompile exact target + top-8 split NVFP4-SR CE kernels and the SM120 QuACK NVFP4 GEMM before capture."""
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
        or dtype != torch.bfloat16
        or vocab_size <= 0
        or vocab_size % _NVFP4_K_ALIGN != 0
        or not is_sm120_cuda_device(device)
    ):
        return False
    has_scale, scale_f, has_cap, cap_f = _normalize_transform_params(logit_scale, softcap)
    use_inv_cap = has_cap and _can_use_inv_softcap(dtype, cap_f)
    p1_block, _ = _resolve_split_pass1_block_size(vocab_size)
    sr_enabled = sm120_dense_lowp_bwd_sr()
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sig = (dev_idx, dtype, p1_block, has_scale, has_cap, use_inv_cap, sr_enabled)
    if sig in _warmed_split_nvfp4_variants:
        return True
    cols = max(_NVFP4_K_ALIGN, min(int(vocab_size), p1_block))
    cols = (cols // _NVFP4_K_ALIGN) * _NVFP4_K_ALIGN
    with torch.no_grad(), preserve_sm120_sr_seed_counter(device):
        raw = torch.zeros((4, cols), device=device, dtype=dtype)
        targets = torch.zeros((4,), device=device, dtype=torch.int64)
        grad_scale = torch.ones((), device=device, dtype=torch.float32)
        dh_smooth = torch.zeros((4, 128), device=device, dtype=dtype)
        w_dummy = torch.zeros((cols, 128), device=device, dtype=dtype)
        for return_entropy, return_hits in ((True, True), (False, False)):
            _, _, _, _, _, _, coeff, topk_idx, topk_coeff = muse_fused_softcap_ce_split_nvfp4_sr(
                raw,
                targets,
                grad_scale=grad_scale,
                logit_scale=scale_f if has_scale else None,
                softcap=cap_f if has_cap else None,
                use_sr=sr_enabled,
                return_entropy=return_entropy,
                return_hits=return_hits,
            )
            muse_lm_head_add_target_rows(
                dh_smooth, w_dummy, targets, coeff, topk_idx=topk_idx, topk_coeff=topk_coeff, out=dh_smooth
            )
        warm_sm120_nvfp4_bwd_gemm(device, out_dtype=dtype)
    _warmed_split_nvfp4_variants.add(sig)
    return True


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
    if muse_lm_head_nvfp4_bwd_enabled():
        warm_muse_split_nvfp4_ce_kernels(
            device,
            dtype=dtype,
            vocab_size=vocab_size,
            logit_scale=scale_f if has_scale else None,
            softcap=cap_f if has_cap else None,
        )
    return True
