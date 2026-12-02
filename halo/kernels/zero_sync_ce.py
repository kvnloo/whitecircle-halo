"""Zero-sync fixed-capacity compacted chunked linear cross-entropy for static-shape CUDA Graph capture and replay.
Skips ignored padding rows on GPU via device-predicated BF16 and ``SWIZZLE_32_4_4`` MXFP8 W8A16 GEMMs while
computing exact fp32 online softmax, optional softcap, optional DFT token scaling, and token accuracy."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator

import torch
import torch.nn.functional as F

from halo.kernels.sm120_dense_lowp import (
    get_or_build_sm120_mxfp8_weight,
    restore_offloaded_sm120_weight,
    supports_sm120_mxfp8_lm_head,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

# Thread-local nesting counter set during CUDA Graph side-stream warmup and capture so warmup
# precompiles the exact zero-sync Triton kernels captured inside ``torch.cuda.graph``.
_scope_state = threading.local()
_warmed_ce_variants: set[tuple[int, torch.dtype, int, int, bool, bool, bool, bool, bool]] = set()


def _scope_depth() -> int:
    return int(getattr(_scope_state, "depth", 0))


@contextlib.contextmanager
def zero_sync_ce_scope() -> Iterator[None]:
    """Force zero-sync masked chunked cross-entropy inside this thread (nestable)."""
    _scope_state.depth = _scope_depth() + 1
    try:
        yield
    finally:
        _scope_state.depth = max(0, _scope_depth() - 1)


def is_zero_sync_ce_active() -> bool:
    """Whether callers must avoid ``torch.nonzero`` / D2H syncs in causal-LM loss evaluation."""
    if _scope_depth() > 0:
        return True
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


if _HAS_TRITON:

    @triton.jit
    def _pure_tanh(x):
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit(do_not_specialize=["n_rows", "ignore_index"])
    def _compact_indices_kernel(
        labels_ptr,
        pos_ptr,
        n_valid_ptr,
        src_idx_ptr,
        compact_labels_ptr,
        n_rows,
        ignore_index,
        BLOCK_T: tl.constexpr,
    ):
        """Scatter valid token positions into ``[0, n_valid)`` and zero-fill ``[n_valid, T)`` with zero atomics."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        n_rows_i64 = zero_i64 + n_rows
        ignore_i64 = zero_i64 + ignore_index
        offs = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        mask = offs < n_rows_i64
        y = tl.load(labels_ptr + offs, mask=mask, other=ignore_i64).to(tl.int64)
        p = tl.load(pos_ptr + offs, mask=mask, other=0).to(tl.int64)
        n_valid = tl.load(n_valid_ptr).to(tl.int64)

        is_valid = mask & (y != ignore_i64)
        dst = p - 1
        tl.store(src_idx_ptr + dst, offs.to(tl.int32), mask=is_valid)
        tl.store(compact_labels_ptr + dst, y, mask=is_valid)

        is_tail = mask & (offs >= n_valid)
        tl.store(src_idx_ptr + offs, tl.zeros((BLOCK_T,), dtype=tl.int32), mask=is_tail)
        tl.store(compact_labels_ptr + offs, tl.zeros((BLOCK_T,), dtype=tl.int64), mask=is_tail)

    @triton.jit(do_not_specialize=["row_offset", "hidden_size", "stride_in_row", "stride_out_row"])
    def _gather_chunk_hidden_kernel(
        hidden_ptr,
        src_idx_ptr,
        n_valid_ptr,
        out_ptr,
        row_offset,
        hidden_size,
        stride_in_row,
        stride_out_row,
        ZERO_TAIL: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Gather ``[m_rows, H]`` compacted hidden states; skips tail rows when ``ZERO_TAIL=False``."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        global_row = zero_i64 + row_offset + row
        h_i64 = zero_i64 + hidden_size
        sin_i64 = zero_i64 + stride_in_row
        sout_i64 = zero_i64 + stride_out_row
        n_valid = tl.load(n_valid_ptr).to(tl.int64)
        out_base = out_ptr + row * sout_i64

        if global_row < n_valid:
            src_row = tl.load(src_idx_ptr + global_row).to(tl.int64)
            in_base = hidden_ptr + src_row * sin_i64
            for col0 in range(0, hidden_size, BLOCK_H):
                offs = (zero_i64 + col0) + tl.arange(0, BLOCK_H).to(tl.int64)
                mask = offs < h_i64
                val = tl.load(in_base + offs, mask=mask, other=0.0)
                tl.store(out_base + offs, val, mask=mask)
        elif ZERO_TAIL:
            zero_vec = tl.zeros((BLOCK_H,), dtype=tl.float32).to(out_ptr.dtype.element_ty)
            for col0 in range(0, hidden_size, BLOCK_H):
                offs = (zero_i64 + col0) + tl.arange(0, BLOCK_H).to(tl.int64)
                mask = offs < h_i64
                tl.store(out_base + offs, zero_vec, mask=mask)

    @triton.jit(do_not_specialize=["row_offset", "hidden_size", "stride_in_row", "stride_out_row"])
    def _scatter_chunk_grad_kernel(
        grad_chunk_ptr,
        src_idx_ptr,
        n_valid_ptr,
        grad_out_ptr,
        row_offset,
        hidden_size,
        stride_in_row,
        stride_out_row,
        BLOCK_H: tl.constexpr,
    ):
        """Scatter active chunk ``dH`` rows back to their original token positions."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        global_row = zero_i64 + row_offset + row
        h_i64 = zero_i64 + hidden_size
        sin_i64 = zero_i64 + stride_in_row
        sout_i64 = zero_i64 + stride_out_row
        n_valid = tl.load(n_valid_ptr).to(tl.int64)
        if global_row < n_valid:
            dst_row = tl.load(src_idx_ptr + global_row).to(tl.int64)
            in_base = grad_chunk_ptr + row * sin_i64
            out_base = grad_out_ptr + dst_row * sout_i64
            for col0 in range(0, hidden_size, BLOCK_H):
                offs = (zero_i64 + col0) + tl.arange(0, BLOCK_H).to(tl.int64)
                mask = offs < h_i64
                val = tl.load(in_base + offs, mask=mask, other=0.0)
                tl.store(out_base + offs, val, mask=mask)

    @triton.jit(do_not_specialize=["row_offset", "n_rows", "n_cols", "stride_x_row"])
    def _masked_ce_compacted_inplace_kernel(
        x_ptr,
        y_ptr,
        loss_ptr,
        hit_ptr,
        n_valid_ptr,
        stride_x_row,
        row_offset,
        n_rows,
        n_cols,
        softcap,
        HAS_SOFTCAP: tl.constexpr,
        USE_TOKEN_SCALING: tl.constexpr,
        ZERO_TAIL_RAW: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        RETURN_HITS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Online fp32 compacted cross-entropy and in-place logit gradient with device-side ``idx >= n_valid`` skip."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        row = tl.program_id(0).to(tl.int64)
        global_row = zero_i64 + row_offset + row
        stride_i64 = zero_i64 + stride_x_row
        n_cols_i64 = zero_i64 + n_cols
        n_valid = tl.load(n_valid_ptr).to(tl.int64)
        row_ptr = x_ptr + row * stride_i64

        if global_row >= n_valid:
            tl.store(loss_ptr + row, 0.0)
            if RETURN_HITS:
                tl.store(hit_ptr + row, 0.0)
            if COMPUTE_GRAD and ZERO_TAIL_RAW:
                zero_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.float32).to(x_ptr.dtype.element_ty)
                for col0 in range(0, n_cols, BLOCK_SIZE):
                    offs = (zero_i64 + col0) + tl.arange(0, BLOCK_SIZE).to(tl.int64)
                    mask = offs < n_cols_i64
                    tl.store(row_ptr + offs, zero_vec, mask=mask)
        else:
            y = tl.load(y_ptr + row).to(tl.int64)
            target_val = tl.load(row_ptr + y).to(tl.float32)
            target_logit = softcap * _pure_tanh(target_val / softcap) if HAS_SOFTCAP else target_val

            m = float("-inf")
            d = 0.0
            argmax_idx = tl.zeros((), dtype=tl.int64)
            for col0 in range(0, n_cols, BLOCK_SIZE):
                offs = (zero_i64 + col0) + tl.arange(0, BLOCK_SIZE).to(tl.int64)
                mask = offs < n_cols_i64
                x = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    x = softcap * _pure_tanh(x / softcap)
                # Re-mask tail lanes AFTER softcap so padded lanes never become finite -softcap.
                x = tl.where(mask, x, float("-inf"))
                block_max = tl.max(x, axis=0)
                if RETURN_HITS:
                    is_max = x == block_max
                    first_idx = tl.min(tl.where(is_max, offs, n_cols_i64), axis=0)
                    argmax_idx = tl.where(block_max > m, first_idx, argmax_idx)
                m_new = tl.maximum(m, block_max)
                d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
                m = m_new

            lse = m + tl.log(d)
            ce = lse - target_logit
            scale = tl.exp(-ce) if USE_TOKEN_SCALING else 1.0
            tl.store(loss_ptr + row, ce * scale)
            if RETURN_HITS:
                tl.store(hit_ptr + row, (argmax_idx == y).to(tl.float32))

            if COMPUTE_GRAD:
                for col0 in range(0, n_cols, BLOCK_SIZE):
                    offs = (zero_i64 + col0) + tl.arange(0, BLOCK_SIZE).to(tl.int64)
                    mask = offs < n_cols_i64
                    x_raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    if HAS_SOFTCAP:
                        t = _pure_tanh(x_raw / softcap)
                        logit = softcap * t
                    else:
                        logit = x_raw
                    prob = tl.exp(logit - lse)
                    dx = tl.where(offs == y, prob - 1.0, prob) * scale
                    if HAS_SOFTCAP:
                        dx = dx * (1.0 - t * t)
                    tl.store(row_ptr + offs, dx.to(x_ptr.dtype.element_ty), mask=mask)

    @triton.jit(
        do_not_specialize=[
            "m_rows",
            "n_out",
            "k_dim",
            "row_offset",
            "stride_am",
            "stride_ak",
            "stride_bk",
            "stride_bn",
            "stride_cm",
            "stride_cn",
        ]
    )
    def _predicated_bf16_mm_kernel(
        a_ptr,
        b_ptr,
        bias_ptr,
        c_ptr,
        n_valid_ptr,
        m_rows,
        n_out,
        k_dim,
        row_offset,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        """Device-predicated BF16/FP16 GEMM that returns immediately for M-tiles beyond ``*n_valid_ptr``."""
        zero_i64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        m_i64 = zero_i64 + m_rows
        n_i64 = zero_i64 + n_out
        k_i64 = zero_i64 + k_dim
        row_off_i64 = zero_i64 + row_offset

        num_pid_m = (m_i64 + BLOCK_M - 1) // BLOCK_M
        num_pid_n = (n_i64 + BLOCK_N - 1) // BLOCK_N
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        n_valid = tl.load(n_valid_ptr).to(tl.int64)
        if row_off_i64 + pid_m * BLOCK_M >= n_valid:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        m_mask = (offs_m < m_i64) & (row_off_i64 + offs_m < n_valid)
        n_mask = offs_n < n_i64

        sam = zero_i64 + stride_am
        sak = zero_i64 + stride_ak
        sbk = zero_i64 + stride_bk
        sbn = zero_i64 + stride_bn
        scm = zero_i64 + stride_cm
        scn = zero_i64 + stride_cn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            offs_k = (zero_i64 + k0) + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = offs_k < k_i64
            a = tl.load(
                a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + offs_k[:, None] * sbk + offs_n[None, :] * sbn,
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)

        if HAS_BIAS:
            bias_val = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias_val[None, :]

        tl.store(
            c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit(
        do_not_specialize=[
            "m_rows",
            "n_out",
            "k_dim",
            "n_pad",
            "k_pad",
            "rk_total",
            "row_offset",
            "stride_am",
            "stride_ak",
            "stride_cm",
            "stride_cn",
        ]
    )
    def _predicated_mxfp8_mm_kernel(
        a_ptr,
        qw_ptr,
        sf_ptr,
        bias_ptr,
        c_ptr,
        n_valid_ptr,
        m_rows,
        n_out,
        k_dim,
        n_pad,
        k_pad,
        rk_total,
        row_offset,
        stride_am,
        stride_ak,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        """Device-predicated ``SWIZZLE_32_4_4`` MXFP8 W8A16 GEMM skipping M-tiles beyond ``*n_valid_ptr``.

        Fixed ``BLOCK_N=128, BLOCK_K=64`` aligns with ``(rm, rk, 32, 4, 4)`` E8M0 scale tiles (32-element MX blocks)
        so each K-step reads two adjacent E8M0 bytes per row, halves weight HBM traffic, and keeps activations BF16.
        """
        BLOCK_N: tl.constexpr = 128
        BLOCK_K: tl.constexpr = 64

        zero_i64 = tl.zeros((), dtype=tl.int64)
        pid = tl.program_id(0).to(tl.int64)
        m_i64 = zero_i64 + m_rows
        n_i64 = zero_i64 + n_out
        k_i64 = zero_i64 + k_dim
        n_pad_i64 = zero_i64 + n_pad
        k_pad_i64 = zero_i64 + k_pad
        rk_i64 = zero_i64 + rk_total
        sf_k_pad = k_pad_i64 // 32
        row_off_i64 = zero_i64 + row_offset

        num_pid_m = (m_i64 + BLOCK_M - 1) // BLOCK_M
        num_pid_n = (n_i64 + BLOCK_N - 1) // BLOCK_N
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        n_valid = tl.load(n_valid_ptr).to(tl.int64)
        if row_off_i64 + pid_m * BLOCK_M >= n_valid:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n_local = tl.arange(0, BLOCK_N).to(tl.int64)
        offs_n = pid_n * BLOCK_N + offs_n_local
        m_mask = (offs_m < m_i64) & (row_off_i64 + offs_m < n_valid)
        n_mask = offs_n < n_i64
        n_pad_mask = offs_n < n_pad_i64

        r4 = offs_n_local // 32
        r32 = offs_n_local % 32
        offs_2 = tl.arange(0, 2).to(tl.int64)

        sam = zero_i64 + stride_am
        sak = zero_i64 + stride_ak
        scm = zero_i64 + stride_cm
        scn = zero_i64 + stride_cn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            k0_i64 = zero_i64 + k0
            kb0 = k0_i64 // 32
            rk_idx = kb0 // 4
            k4_base = kb0 % 4

            sf_base = (pid_n * rk_i64 + rk_idx) * 512 + r32[:, None] * 16 + r4[:, None] * 4 + k4_base
            sf_offs = sf_base + offs_2[None, :]
            sf_mask = n_pad_mask[:, None] & ((kb0 + offs_2[None, :]) < sf_k_pad)
            codes = tl.load(sf_ptr + sf_offs, mask=sf_mask, other=0).to(tl.int32)
            scales = (codes << 23).to(tl.float32, bitcast=True)

            offs_k = k0_i64 + tl.arange(0, BLOCK_K).to(tl.int64)
            k_mask = offs_k < k_i64
            q_mask = n_pad_mask[:, None] & (offs_k[None, :] < k_pad_i64)
            q_tile = tl.load(qw_ptr + offs_n[:, None] * k_pad_i64 + offs_k[None, :], mask=q_mask, other=0.0)
            w_tile = tl.reshape(
                tl.reshape(q_tile.to(tl.float32), [BLOCK_N, 2, 32]) * scales[:, :, None],
                [BLOCK_N, BLOCK_K],
            ).to(a_ptr.dtype.element_ty)

            a_tile = tl.load(
                a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a_tile, tl.trans(w_tile), acc)

        if HAS_BIAS:
            bias_val = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bias_val[None, :]

        tl.store(
            c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


def _predicated_bf16_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    transpose_b: bool,
    n_valid: torch.Tensor,
    row_offset: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch ``_predicated_bf16_mm_kernel`` for ``a @ b^T (+ bias)`` or ``a @ b`` skipping rows ``>= n_valid``."""
    m_rows, k_dim = a.shape
    if transpose_b:
        n_out = b.shape[0]
        stride_bk, stride_bn = b.stride(1), b.stride(0)
    else:
        n_out = b.shape[1]
        stride_bk, stride_bn = b.stride(0), b.stride(1)
    out = torch.empty((m_rows, n_out), device=a.device, dtype=a.dtype)
    block_m, block_n, block_k = 64, 128, 64
    grid = (((m_rows + block_m - 1) // block_m) * ((n_out + block_n - 1) // block_n),)
    _predicated_bf16_mm_kernel[grid](
        a,
        b,
        bias if bias is not None else a,
        out,
        n_valid,
        m_rows,
        n_out,
        k_dim,
        row_offset,
        a.stride(0),
        a.stride(1),
        stride_bk,
        stride_bn,
        out.stride(0),
        out.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_SIZE_M=8,
        num_warps=8,
        num_stages=2,
    )
    return out


def _predicated_mxfp8_mm(
    a: torch.Tensor,
    q_w: torch.Tensor,
    sf_w_u8: torch.Tensor,
    n_out: int,
    *,
    n_valid: torch.Tensor,
    row_offset: int,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch ``_predicated_mxfp8_mm_kernel`` for ``a @ dequant(q_w, sf_w)^T (+ bias)`` skipping rows ``>= n_valid``."""
    m_rows, _ = a.shape
    n_pad, k_pad = q_w.shape
    rk_total = sf_w_u8.shape[1]
    dst = out if out is not None else torch.empty((m_rows, n_out), device=a.device, dtype=a.dtype)
    block_m, block_n = 64, 128
    grid = (((m_rows + block_m - 1) // block_m) * ((n_out + block_n - 1) // block_n),)
    _predicated_mxfp8_mm_kernel[grid](
        a,
        q_w,
        sf_w_u8,
        bias if bias is not None else a,
        dst,
        n_valid,
        m_rows,
        n_out,
        a.shape[1],
        n_pad,
        k_pad,
        rk_total,
        row_offset,
        a.stride(0),
        a.stride(1),
        dst.stride(0),
        dst.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=block_m,
        GROUP_SIZE_M=8,
        num_warps=8,
        num_stages=2,
    )
    return dst


def sm120_mxfp8_w8a16_mm(
    a: torch.Tensor,
    q_w: torch.Tensor,
    sf_w: torch.Tensor,
    n_out: int,
    *,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute W8A16 ``SWIZZLE_32_4_4`` MXFP8 GEMM on all ``a.shape[0]`` rows (for eager already-compacted chunks)."""
    n_valid = torch.tensor(a.shape[0], device=a.device, dtype=torch.int64)
    return _predicated_mxfp8_mm(
        a,
        q_w,
        sf_w.view(torch.uint8),
        n_out,
        n_valid=n_valid,
        row_offset=0,
        bias=bias,
        out=out,
    )


def _compact_indices_pytorch(
    flat_labels: torch.Tensor, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch zero-sync fixed-capacity compaction: ``(compact_src_idx [T], compact_labels [T], n_valid [])``."""
    total_rows = flat_labels.shape[0]
    device = flat_labels.device
    valid = flat_labels != ignore_index
    pos = valid.to(torch.int64).cumsum(dim=0)
    n_valid = pos[-1]
    t_idx = torch.arange(total_rows, device=device, dtype=torch.int64)
    dst = torch.where(valid, pos - 1, total_rows)

    src_buf = torch.zeros((total_rows + 1,), device=device, dtype=torch.int64)
    src_buf.scatter_(0, dst, t_idx)
    lbl_buf = torch.zeros((total_rows + 1,), device=device, dtype=torch.int64)
    lbl_buf.scatter_(0, dst, torch.where(valid, flat_labels.to(torch.int64), 0))
    return src_buf[:total_rows], lbl_buf[:total_rows], n_valid


def _compact_indices_triton(
    flat_labels: torch.Tensor, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton zero-sync fixed-capacity compaction: ``(compact_src_idx [T], compact_labels [T], n_valid [])``."""
    total_rows = flat_labels.shape[0]
    device = flat_labels.device
    labels_contig = flat_labels.contiguous()
    valid = labels_contig != ignore_index
    pos = valid.to(torch.int32).cumsum(dim=0)
    n_valid = pos[-1].to(torch.int64)

    compact_src_idx = torch.empty((total_rows,), device=device, dtype=torch.int32)
    compact_labels = torch.empty((total_rows,), device=device, dtype=torch.int64)
    block_t = 256
    grid = ((total_rows + block_t - 1) // block_t,)
    _compact_indices_kernel[grid](
        labels_contig,
        pos,
        n_valid,
        compact_src_idx,
        compact_labels,
        total_rows,
        int(ignore_index),
        BLOCK_T=block_t,
    )
    return compact_src_idx, compact_labels, n_valid


def _resolve_compute_dtype(hidden: torch.Tensor) -> torch.dtype:
    if torch.is_autocast_enabled(hidden.device.type):
        return torch.get_autocast_dtype(hidden.device.type)
    return hidden.dtype


def warm_zero_sync_ce_kernels(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    hidden_size: int = 1024,
    vocab_size: int = 4096,
    has_bias: bool = False,
    has_softcap: bool = False,
    use_token_scaling: bool = False,
    zero_tail_raw: bool = False,
    use_mxfp8: bool = False,
) -> bool:
    """Precompile all shape-polymorphic zero-sync compaction, masked CE, and predicated GEMM Triton kernels before
    training or CUDA Graph capture."""
    if not (_HAS_TRITON and device.type == "cuda") or torch.cuda.is_current_stream_capturing():
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    block_h = min(1024, max(128, triton.next_power_of_2(max(1, int(hidden_size)))))
    block_size = min(4096, max(128, triton.next_power_of_2(max(1, int(vocab_size)))))
    num_warps = 8 if block_size >= 2048 else 4
    sig = (dev_idx, dtype, block_h, block_size, has_bias, has_softcap, use_token_scaling, zero_tail_raw, use_mxfp8)
    if sig in _warmed_ce_variants:
        return True
    with torch.no_grad():
        h_gather = torch.zeros((4, block_h), device=device, dtype=dtype)
        h_c_gather = torch.empty((4, block_h), device=device, dtype=dtype)
        labels_4 = torch.zeros((4,), device=device, dtype=torch.long)
        src_idx, compact_lbls, n_valid = _compact_indices_triton(labels_4, -100)
        _gather_chunk_hidden_kernel[(4,)](
            h_gather,
            src_idx,
            n_valid,
            h_c_gather,
            0,
            block_h,
            h_gather.stride(0),
            h_c_gather.stride(0),
            ZERO_TAIL=zero_tail_raw,
            BLOCK_H=block_h,
        )
        _scatter_chunk_grad_kernel[(4,)](
            h_c_gather,
            src_idx,
            n_valid,
            h_gather,
            0,
            block_h,
            h_c_gather.stride(0),
            h_gather.stride(0),
            BLOCK_H=block_h,
        )

        # Warm the exact masked CE inplace kernel variant (matching runtime BLOCK_SIZE and num_warps).
        ce_cols = min(max(1, int(vocab_size)), block_size)
        raw_ce = torch.zeros((4, ce_cols), device=device, dtype=dtype)
        loss_1d = torch.empty((4,), device=device, dtype=torch.float32)
        hit_1d = torch.empty((4,), device=device, dtype=torch.float32)
        softcap_f = 30.0 if has_softcap else 0.0
        for return_hits in (False, True):
            _masked_ce_compacted_inplace_kernel[(4,)](
                raw_ce,
                compact_lbls,
                loss_1d,
                hit_1d if return_hits else loss_1d,
                n_valid,
                raw_ce.stride(0),
                0,
                4,
                ce_cols,
                softcap_f,
                HAS_SOFTCAP=has_softcap,
                USE_TOKEN_SCALING=use_token_scaling,
                ZERO_TAIL_RAW=zero_tail_raw,
                COMPUTE_GRAD=True,
                RETURN_HITS=return_hits,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )

        h_mm = torch.zeros((128, 128), device=device, dtype=dtype)
        w_mm = torch.zeros((128, 128), device=device, dtype=dtype)
        b_mm = torch.zeros((128,), device=device, dtype=dtype) if has_bias else None
        n_valid_mm = torch.tensor(128, device=device, dtype=torch.int64)
        if dtype in (torch.bfloat16, torch.float16):
            _predicated_bf16_mm(h_mm, w_mm, transpose_b=True, n_valid=n_valid_mm, row_offset=0, bias=b_mm)
            _predicated_bf16_mm(h_mm, w_mm, transpose_b=False, n_valid=n_valid_mm, row_offset=0, bias=None)
        if use_mxfp8 and dtype == torch.bfloat16:
            q_w = torch.zeros((128, 128), device=device, dtype=torch.float8_e4m3fn)
            sf_w = torch.full((1, 1, 32, 4, 4), 127, device=device, dtype=torch.uint8)
            _predicated_mxfp8_mm(h_mm, q_w, sf_w, 128, n_valid=n_valid_mm, row_offset=0, bias=b_mm)
            if has_bias:
                _predicated_mxfp8_mm(h_mm, q_w, sf_w, 128, n_valid=n_valid_mm, row_offset=0, bias=None)
    _warmed_ce_variants.add(sig)
    return True


class _ZeroSyncChunkedLinearCE(torch.autograd.Function):
    """Static-shape zero-sync compacted chunked ``lm_head`` + masked cross-entropy sum with device-predicated
    BF16 / ``SWIZZLE_32_4_4`` MXFP8 GEMMs and strict fp32 multi-chunk ``dW``/``dBias`` accumulation."""

    @staticmethod
    def forward(
        ctx,
        flat_hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        flat_targets: torch.Tensor,
        ignore_index: int,
        softcap: float | None,
        return_token_accuracy: bool,
        use_token_scaling: bool,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens, hidden_size = flat_hidden.shape
        vocab_size = weight.shape[0]
        device = flat_hidden.device
        compute_dtype = _resolve_compute_dtype(flat_hidden)
        need_hidden_grad = ctx.needs_input_grad[0]
        need_weight_grad = ctx.needs_input_grad[1]
        need_bias_grad = bias is not None and ctx.needs_input_grad[2]
        need_grad = need_hidden_grad or need_weight_grad or need_bias_grad

        if num_tokens == 0:
            zero_loss = flat_hidden.new_zeros((), dtype=torch.float32)
            zero_hits = flat_hidden.new_zeros((), dtype=torch.float32)
            ctx.mark_non_differentiable(zero_hits)
            ctx.hidden_dtype = flat_hidden.dtype
            ctx.weight_dtype = weight.dtype
            ctx.bias_dtype = bias.dtype if bias is not None else None
            ctx.save_for_backward(
                torch.zeros_like(flat_hidden) if need_hidden_grad else None,
                torch.zeros_like(weight, dtype=torch.float32) if need_weight_grad else None,
                torch.zeros_like(bias, dtype=torch.float32) if need_bias_grad else None,
            )
            return zero_loss, zero_hits

        h_compute = flat_hidden if flat_hidden.dtype == compute_dtype else flat_hidden.to(compute_dtype)
        if not h_compute.is_contiguous():
            h_compute = h_compute.contiguous()
        b_compute = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))

        use_triton = _HAS_TRITON and flat_hidden.is_cuda
        frozen_mxfp8 = None
        if (
            use_triton
            and not need_weight_grad
            and weight.dtype == compute_dtype
            and supports_sm120_mxfp8_lm_head(h_compute, weight)
        ):
            frozen_mxfp8 = get_or_build_sm120_mxfp8_weight(weight)
        use_mxfp8 = frozen_mxfp8 is not None

        if not use_mxfp8 and weight.untyped_storage().nbytes() == 0:
            restore_offloaded_sm120_weight(weight)
        w_compute = None if use_mxfp8 else (weight if weight.dtype == compute_dtype else weight.to(compute_dtype))

        grad_hidden = (
            torch.zeros(flat_hidden.shape, device=device, dtype=compute_dtype) if need_hidden_grad else None
        )
        # Accumulate multi-chunk weight/bias grads in fp32 so repeated bf16 additions never drift.
        multi_chunk = num_tokens > chunk_rows
        acc_dtype = (
            torch.float32 if multi_chunk and compute_dtype in (torch.bfloat16, torch.float16) else compute_dtype
        )
        grad_weight = torch.zeros_like(weight, dtype=acc_dtype) if need_weight_grad else None
        grad_bias = torch.zeros_like(bias, dtype=acc_dtype) if need_bias_grad else None

        total_loss = flat_hidden.new_zeros((), dtype=torch.float32)
        total_hits = flat_hidden.new_zeros((), dtype=torch.float32) if return_token_accuracy else None

        has_softcap = softcap is not None
        softcap_f = float(softcap) if has_softcap else 0.0

        if use_triton:
            compact_src_idx, compact_labels, n_valid = _compact_indices_triton(flat_targets, ignore_index)
            block_size = min(4096, max(128, triton.next_power_of_2(vocab_size)))
            num_warps = 8 if block_size >= 2048 else 4
            block_h = min(1024, max(128, triton.next_power_of_2(hidden_size)))
            use_predicated_mxfp8 = use_mxfp8
            use_predicated_bf16 = (not use_mxfp8) and compute_dtype in (torch.bfloat16, torch.float16)
            use_predicated = use_predicated_mxfp8 or use_predicated_bf16
            zero_tail_h = need_weight_grad or not use_predicated
            zero_tail_raw = need_weight_grad or need_bias_grad or not use_predicated

            sf_fwd_u8 = frozen_mxfp8.fwd.scale.view(torch.uint8) if frozen_mxfp8 is not None else None
            sf_bwd_u8 = frozen_mxfp8.bwd_t.scale.view(torch.uint8) if frozen_mxfp8 is not None else None

            for start in range(0, num_tokens, chunk_rows):
                end = min(start + chunk_rows, num_tokens)
                m_rows = end - start

                h_c = torch.empty((m_rows, hidden_size), device=device, dtype=compute_dtype)
                _gather_chunk_hidden_kernel[(m_rows,)](
                    h_compute,
                    compact_src_idx,
                    n_valid,
                    h_c,
                    start,
                    hidden_size,
                    h_compute.stride(0),
                    h_c.stride(0),
                    ZERO_TAIL=zero_tail_h,
                    BLOCK_H=block_h,
                )
                c_targets = compact_labels[start:end]

                if use_predicated_mxfp8 and frozen_mxfp8 is not None and sf_fwd_u8 is not None:
                    raw = _predicated_mxfp8_mm(
                        h_c,
                        frozen_mxfp8.fwd.qdata,
                        sf_fwd_u8,
                        vocab_size,
                        n_valid=n_valid,
                        row_offset=start,
                        bias=b_compute,
                    )
                elif use_predicated_bf16 and w_compute is not None:
                    raw = _predicated_bf16_mm(
                        h_c,
                        w_compute,
                        transpose_b=True,
                        n_valid=n_valid,
                        row_offset=start,
                        bias=b_compute,
                    )
                else:
                    raw = F.linear(h_c, w_compute, b_compute)
                if raw.stride(-1) != 1:
                    raw = raw.contiguous()

                loss_1d = torch.empty((m_rows,), device=device, dtype=torch.float32)
                hit_1d = torch.empty((m_rows,), device=device, dtype=torch.float32) if return_token_accuracy else loss_1d

                _masked_ce_compacted_inplace_kernel[(m_rows,)](
                    raw,
                    c_targets,
                    loss_1d,
                    hit_1d,
                    n_valid,
                    raw.stride(0),
                    start,
                    m_rows,
                    vocab_size,
                    softcap_f,
                    HAS_SOFTCAP=has_softcap,
                    USE_TOKEN_SCALING=use_token_scaling,
                    ZERO_TAIL_RAW=zero_tail_raw,
                    COMPUTE_GRAD=need_grad,
                    RETURN_HITS=return_token_accuracy,
                    BLOCK_SIZE=block_size,
                    num_warps=num_warps,
                )

                total_loss = total_loss + loss_1d.sum()
                if total_hits is not None:
                    total_hits = total_hits + hit_1d.sum()

                if grad_hidden is not None:
                    if use_predicated_mxfp8 and frozen_mxfp8 is not None and sf_bwd_u8 is not None:
                        dh_c = _predicated_mxfp8_mm(
                            raw,
                            frozen_mxfp8.bwd_t.qdata,
                            sf_bwd_u8,
                            hidden_size,
                            n_valid=n_valid,
                            row_offset=start,
                            bias=None,
                        )
                    elif use_predicated_bf16 and w_compute is not None:
                        dh_c = _predicated_bf16_mm(
                            raw,
                            w_compute,
                            transpose_b=False,
                            n_valid=n_valid,
                            row_offset=start,
                            bias=None,
                        )
                    else:
                        dh_c = torch.mm(raw, w_compute)
                    if not dh_c.is_contiguous():
                        dh_c = dh_c.contiguous()
                    _scatter_chunk_grad_kernel[(m_rows,)](
                        dh_c,
                        compact_src_idx,
                        n_valid,
                        grad_hidden,
                        start,
                        hidden_size,
                        dh_c.stride(0),
                        grad_hidden.stride(0),
                        BLOCK_H=block_h,
                    )
                    del dh_c
                if grad_weight is not None:
                    grad_weight.add_(torch.mm(raw.t(), h_c))
                if grad_bias is not None:
                    grad_bias.add_(raw.float().sum(dim=0).to(acc_dtype))
                del h_c, raw, loss_1d, hit_1d
        else:
            compact_src_idx, compact_labels, n_valid = _compact_indices_pytorch(flat_targets, ignore_index)
            grad_hidden_pad = (
                torch.zeros((num_tokens + 1, hidden_size), device=device, dtype=compute_dtype)
                if grad_hidden is not None
                else None
            )
            for start in range(0, num_tokens, chunk_rows):
                end = min(start + chunk_rows, num_tokens)
                row_ids = torch.arange(start, end, device=device, dtype=torch.int64)
                active_row = row_ids < n_valid
                active_f = active_row.to(torch.float32)

                src_c = compact_src_idx[start:end]
                y_c = compact_labels[start:end]
                h_c = h_compute.index_select(0, src_c) * active_row.unsqueeze(-1).to(compute_dtype)

                raw_f = F.linear(h_c, w_compute, b_compute).float()
                if has_softcap:
                    t_val = torch.tanh(raw_f / softcap_f)
                    logits = t_val * softcap_f
                else:
                    t_val = None
                    logits = raw_f

                lse = torch.logsumexp(logits, dim=-1)
                target_logit = logits.gather(1, y_c.unsqueeze(1)).squeeze(1)
                ce = lse - target_logit
                scale = torch.exp(-ce) if use_token_scaling else None
                row_loss = (ce * scale if scale is not None else ce) * active_f
                total_loss = total_loss + row_loss.sum()

                if total_hits is not None:
                    row_hit = (logits.argmax(dim=-1) == y_c).to(torch.float32) * active_f
                    total_hits = total_hits + row_hit.sum()

                if need_grad:
                    probs = torch.exp(logits - lse.unsqueeze(-1))
                    probs.scatter_add_(
                        1,
                        y_c.unsqueeze(1),
                        torch.full((end - start, 1), -1.0, device=device, dtype=torch.float32),
                    )
                    if scale is not None:
                        probs = probs * scale.unsqueeze(-1)
                    if has_softcap and t_val is not None:
                        probs = probs * (1.0 - t_val * t_val)
                    d_logits_f = probs * active_f.unsqueeze(-1)
                    d_logits = d_logits_f.to(compute_dtype)
                    if grad_hidden_pad is not None:
                        dh_c = torch.mm(d_logits, w_compute)
                        dst_c = torch.where(active_row, src_c, num_tokens)
                        grad_hidden_pad.index_copy_(0, dst_c, dh_c)
                    if grad_weight is not None:
                        grad_weight.add_(torch.mm(d_logits.t(), h_c))
                    if grad_bias is not None:
                        grad_bias.add_(d_logits.float().sum(dim=0).to(acc_dtype))
                    del probs, d_logits_f, d_logits
                del raw_f, logits
            if grad_hidden_pad is not None:
                grad_hidden = grad_hidden_pad[:num_tokens]

        hits_out = total_hits if total_hits is not None else flat_hidden.new_zeros((), dtype=torch.float32)
        ctx.mark_non_differentiable(hits_out)
        ctx.hidden_dtype = flat_hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(grad_hidden, grad_weight, grad_bias)
        return total_loss, hits_out

    @staticmethod
    def backward(ctx, grad_loss_sum: torch.Tensor | None, _grad_hits: torch.Tensor | None):
        if grad_loss_sum is None:
            return None, None, None, None, None, None, None, None, None
        grad_hidden, grad_weight, grad_bias = ctx.saved_tensors
        scale_fp32 = grad_loss_sum.float()

        d_hidden = None
        if grad_hidden is not None:
            d_hidden = (grad_hidden * scale_fp32.to(grad_hidden.dtype)).to(ctx.hidden_dtype)
        d_weight = None
        if grad_weight is not None:
            d_weight = (grad_weight * scale_fp32.to(grad_weight.dtype)).to(ctx.weight_dtype)
        d_bias = None
        if grad_bias is not None:
            d_bias = (grad_bias * scale_fp32.to(grad_bias.dtype)).to(ctx.bias_dtype)
        return d_hidden, d_weight, d_bias, None, None, None, None, None, None


def zero_sync_chunked_linear_ce(
    flat_hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    flat_targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    softcap: float | None = None,
    return_token_accuracy: bool = False,
    use_token_scaling: bool = False,
    chunk_rows: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unnormalized masked CE loss sum and correct-token count with zero host syncs."""
    return _ZeroSyncChunkedLinearCE.apply(
        flat_hidden,
        weight,
        bias,
        flat_targets,
        int(ignore_index),
        softcap,
        bool(return_token_accuracy),
        bool(use_token_scaling),
        int(chunk_rows),
    )
