"""Spill-free LoRAFusion backward kernels: single-read wide-``dY`` ``dH + dB`` with register-fused scaling and
grouped multi-branch Philox backward ``dX`` + base fan-in accumulation. Capture-safe on CUDA with exact CPU
fallbacks and zero persistent device memory."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from halo.env import (
    muse_grouped_philox_fanin_enabled,
    muse_lorafusion_bwd_enabled,
    muse_lorafusion_bwd_min_dy_bytes,
)
from halo.kernels.lora_dropout import (
    PHILOX_CHUNK,
    PHILOX_GROUP,
    cpu_philox_mask,
    dropout_inv_keep,
    philox_dropout_keep4x,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

_LORAFUSION_MAX_RANK = 64
_LORAFUSION_BLOCK_M = 64
_LORAFUSION_DY_BLOCK_M_WIDE_RANK = 32
_LORAFUSION_BLOCK_N = 128
_LORAFUSION_REDUCE_BLOCK_ROW = 64
_LORAFUSION_TARGET_CTAS = 256
_LORAFUSION_MAX_SPLIT_M = 32
# Keep FP32 dH partial buffers inside the GPU L2 cache budget; wider shapes route to cuBLAS split-K.
_LORAFUSION_MAX_DH_PART_BYTES = 96 * 10**6
_DX_FANIN_BLOCK_M = 32
_DX_FANIN_BLOCK_R = 32
# 4 groups/CTA (1024 elems/CTA, 2 elems/thread/chunk at 4 warps) keeps multi-branch Philox 1D fallback STACK:0.
_FANIN_1D_GROUPS_PER_CTA = 4
_MAX_GROUP_BRANCHES = 4
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Warmed compile signatures so load-time warmup compiles each reachable variant once.
_warmed_b2_sigs: set[tuple] = set()
_warmed_fanin_sigs: set[tuple] = set()


def has_lora_bwd_fusion_triton() -> bool:
    """Whether the Triton backend for LoRAFusion backward kernels is importable."""
    return _HAS_TRITON


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _choose_split_m(
    n_rows: int, block_m: int, n_col_blocks: int, *, target_ctas: int = 256, max_splits: int = 32
) -> tuple[int, int]:
    """Return ``(split_m, m_chunk)`` with ``split_m * m_chunk >= n_rows`` and every split non-empty."""
    n_m_tiles = math.ceil(n_rows / block_m)
    if n_m_tiles <= 1:
        return 1, max(block_m, n_rows)
    desired = max(1, math.ceil(target_ctas / max(1, n_col_blocks)))
    split_m = min(max_splits, n_m_tiles, desired)
    tiles_per_split = math.ceil(n_m_tiles / split_m)
    m_chunk = tiles_per_split * block_m
    actual_splits = math.ceil(n_rows / m_chunk)
    return actual_splits, m_chunk


def _resolve_dy_group_n(r_pad: int, n_out: int, lora_dtype: torch.dtype) -> tuple[int, int]:
    """Select ``(g_n, group_n)`` along output columns for wide-``dY`` ``dH + dB`` fusion.
    Wide-rank tiles (``r_pad >= 64``) pin ``G_N=1`` so the ``[BLOCK_N, R_PAD]`` accumulator stays spill-free."""
    del lora_dtype
    if r_pad >= 64:
        return 1, _LORAFUSION_BLOCK_N
    g_n = 2 if n_out > _LORAFUSION_BLOCK_N else 1
    return g_n, g_n * _LORAFUSION_BLOCK_N


def _resolve_dy_block_m(r_pad: int, g_n: int, lora_dtype: torch.dtype) -> int:
    """Select ``BLOCK_M`` so wide-rank tiles stay spill-free (``STACK:0``) within SMEM limits."""
    del g_n, lora_dtype
    if r_pad >= 64:
        return _LORAFUSION_DY_BLOCK_M_WIDE_RANK
    return _LORAFUSION_BLOCK_M


def _resolve_dy_num_stages(r_pad: int, g_n: int, *, direct_dh: bool, lora_dtype: torch.dtype) -> int:
    """Select pipeline stages so direct-``dH`` wide-rank and FP32 variants fit SM120 shared memory cleanly."""
    if r_pad >= 64 and ((direct_dh and g_n == 2) or lora_dtype == torch.float32):
        return 1
    return 2


if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "N",
            "N_out",
            "R",
            "M_CHUNK",
            "stride_dym",
            "stride_hm",
            "stride_bn",
            "stride_dh_s",
            "stride_dh_m",
            "stride_db_s",
            "stride_db_n",
        ]
    )
    def _muse_lora_bwd_dy_dh_db_kernel(
        dy_ptr,
        h_ptr,
        b_ptr,
        dh_out_ptr,
        db_out_ptr,
        scaling,
        N,
        N_out,
        R,
        M_CHUNK,
        stride_dym,
        stride_hm,
        stride_bn,
        stride_dh_s,
        stride_dh_m,
        stride_db_s,
        stride_db_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        G_N: tl.constexpr,
        R_PAD: tl.constexpr,
        DIRECT_DH: tl.constexpr,
        DIRECT_DB: tl.constexpr,
        ALIGNED_DYM: tl.constexpr = False,
        ALIGNED_BN: tl.constexpr = False,
        ALIGNED_N8: tl.constexpr = False,
        ALIGNED_R8: tl.constexpr = False,
    ):
        """Single-read wide-``dY`` kernel emitting direct/partial ``dH`` and atomic-free split-M ``dB`` with fused
        scaling."""
        pid_s = tl.cast(tl.program_id(0), tl.int64)
        pid_g = tl.cast(tl.program_id(1), tl.int64)

        n_i64 = tl.cast(N, tl.int64)
        m_chunk_i64 = tl.cast(M_CHUNK, tl.int64)
        m_start = pid_s * m_chunk_i64
        m_end = tl.minimum(m_start + m_chunk_i64, n_i64)
        m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

        sdym = tl.multiple_of(tl.cast(stride_dym, tl.int64), 8) if ALIGNED_DYM else tl.cast(stride_dym, tl.int64)
        sbn = tl.multiple_of(tl.cast(stride_bn, tl.int64), 8) if ALIGNED_BN else tl.cast(stride_bn, tl.int64)
        shm = tl.multiple_of(tl.cast(stride_hm, tl.int64), 8) if ALIGNED_R8 else tl.cast(stride_hm, tl.int64)
        n_out_lim = tl.multiple_of(tl.cast(N_out, tl.int64), 8) if ALIGNED_N8 else tl.cast(N_out, tl.int64)
        r_lim = tl.multiple_of(tl.cast(R, tl.int64), 8) if ALIGNED_R8 else tl.cast(R, tl.int64)
        sdh_s = tl.cast(stride_dh_s, tl.int64)
        sdh_m = tl.cast(stride_dh_m, tl.int64)
        sdb_s = tl.cast(stride_db_s, tl.int64)
        sdb_n = tl.cast(stride_db_n, tl.int64)

        n_base0 = pid_g * (G_N * BLOCK_N)
        col_len = n_out_lim - n_base0
        dy_slice_ptr = dy_ptr + n_base0
        b_slice_ptr = b_ptr + n_base0 * sbn
        local_n0 = tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask0 = local_n0 < col_len
        offs_r = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = offs_r < r_lim

        b0 = tl.load(
            b_slice_ptr + local_n0[:, None] * sbn + offs_r[None, :],
            mask=n_mask0[:, None] & r_mask[None, :],
            other=0.0,
        )
        db0 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

        if G_N == 2:
            local_n1 = BLOCK_N + local_n0
            n_mask1 = local_n1 < col_len
            b1 = tl.load(
                b_slice_ptr + local_n1[:, None] * sbn + offs_r[None, :],
                mask=n_mask1[:, None] & r_mask[None, :],
                other=0.0,
            )
            db1 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

        dh_base = dh_out_ptr if DIRECT_DH else (dh_out_ptr + pid_g * sdh_s)

        for it in range(m_iters):
            offs_m = m_start + tl.cast(it, tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = offs_m < m_end

            h_tile = tl.load(
                h_ptr + offs_m[:, None] * shm + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            dy0 = tl.load(
                dy_slice_ptr + offs_m[:, None] * sdym + local_n0[None, :],
                mask=m_mask[:, None] & n_mask0[None, :],
                other=0.0,
            )
            db0 = tl.dot(tl.trans(dy0), h_tile, db0, input_precision="ieee", out_dtype=tl.float32)
            dh_acc = tl.dot(dy0, b0, input_precision="ieee", out_dtype=tl.float32)

            if G_N == 2:
                dy1 = tl.load(
                    dy_slice_ptr + offs_m[:, None] * sdym + local_n1[None, :],
                    mask=m_mask[:, None] & n_mask1[None, :],
                    other=0.0,
                )
                db1 = tl.dot(tl.trans(dy1), h_tile, db1, input_precision="ieee", out_dtype=tl.float32)
                dh_acc = tl.dot(dy1, b1, dh_acc, input_precision="ieee", out_dtype=tl.float32)

            dh_val = (dh_acc * scaling).to(dh_out_ptr.dtype.element_ty) if DIRECT_DH else dh_acc
            tl.store(
                dh_base + offs_m[:, None] * sdh_m + offs_r[None, :],
                dh_val,
                mask=m_mask[:, None] & r_mask[None, :],
            )

        db_base = (db_out_ptr if DIRECT_DB else (db_out_ptr + pid_s * sdb_s)) + n_base0 * sdb_n
        db0_out = (db0 * scaling).to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db0
        tl.store(
            db_base + local_n0[:, None] * sdb_n + offs_r[None, :],
            db0_out,
            mask=n_mask0[:, None] & r_mask[None, :],
        )
        if G_N == 2:
            db1_out = (db1 * scaling).to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db1
            tl.store(
                db_base + local_n1[:, None] * sdb_n + offs_r[None, :],
                db1_out,
                mask=n_mask1[:, None] & r_mask[None, :],
            )

    @triton.jit(
        do_not_specialize=[
            "N",
            "N_OUT",
            "R",
            "N_DH_BLOCKS",
            "SPLIT_N",
            "SPLIT_M",
            "stride_dhp_g",
            "stride_dhp_m",
            "stride_dho_m",
            "stride_dbp_s",
            "stride_dbp_n",
            "stride_dbo_n",
        ]
    )
    def _muse_reduce_dh_db_kernel(
        dh_part_ptr,
        dh_out_ptr,
        db_part_ptr,
        db_out_ptr,
        scaling,
        N,
        N_OUT,
        R,
        N_DH_BLOCKS,
        SPLIT_N,
        SPLIT_M,
        stride_dhp_g,
        stride_dhp_m,
        stride_dho_m,
        stride_dbp_s,
        stride_dbp_n,
        stride_dbo_n,
        BLOCK_ROW: tl.constexpr,
        R_PAD: tl.constexpr,
        REDUCE_DH: tl.constexpr,
        REDUCE_DB: tl.constexpr,
    ):
        """Single-launch atomic-free FP32 reduction of ``dH`` and ``dB`` partials with register-fused scaling."""
        pid = tl.cast(tl.program_id(0), tl.int64)
        r_i64 = tl.cast(R, tl.int64)
        offs_r = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = offs_r < r_i64
        n_dh_blocks_i64 = tl.cast(N_DH_BLOCKS, tl.int64)

        if REDUCE_DH:  # noqa: SIM102
            if pid < n_dh_blocks_i64:
                offs_m = pid * BLOCK_ROW + tl.arange(0, BLOCK_ROW).to(tl.int64)
                m_mask = offs_m < tl.cast(N, tl.int64)
                sdhp_g = tl.cast(stride_dhp_g, tl.int64)
                sdhp_m = tl.cast(stride_dhp_m, tl.int64)
                sdho_m = tl.cast(stride_dho_m, tl.int64)

                acc = tl.zeros((BLOCK_ROW, R_PAD), dtype=tl.float32)
                for g in range(SPLIT_N):
                    acc += tl.load(
                        dh_part_ptr + tl.cast(g, tl.int64) * sdhp_g + offs_m[:, None] * sdhp_m + offs_r[None, :],
                        mask=m_mask[:, None] & r_mask[None, :],
                        other=0.0,
                    )

                dh_scaled = (acc * scaling).to(dh_out_ptr.dtype.element_ty)
                tl.store(
                    dh_out_ptr + offs_m[:, None] * sdho_m + offs_r[None, :],
                    dh_scaled,
                    mask=m_mask[:, None] & r_mask[None, :],
                )
                return

        if REDUCE_DB:
            db_blk = pid - n_dh_blocks_i64
            offs_n = db_blk * BLOCK_ROW + tl.arange(0, BLOCK_ROW).to(tl.int64)
            n_mask = offs_n < tl.cast(N_OUT, tl.int64)
            sdbp_s = tl.cast(stride_dbp_s, tl.int64)
            sdbp_n = tl.cast(stride_dbp_n, tl.int64)
            sdbo_n = tl.cast(stride_dbo_n, tl.int64)

            acc = tl.zeros((BLOCK_ROW, R_PAD), dtype=tl.float32)
            for s in range(SPLIT_M):
                acc += tl.load(
                    db_part_ptr + tl.cast(s, tl.int64) * sdbp_s + offs_n[:, None] * sdbp_n + offs_r[None, :],
                    mask=n_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )

            db_scaled = (acc * scaling).to(db_out_ptr.dtype.element_ty)
            tl.store(
                db_out_ptr + offs_n[:, None] * sdbo_n + offs_r[None, :],
                db_scaled,
                mask=n_mask[:, None] & r_mask[None, :],
            )

    @triton.jit
    def _lora_dx_4subtile_dot(
        dh_ptr,
        wa_ptr,
        m_offs,
        m_mask,
        k0,
        k1,
        k2,
        k3,
        r_dim,
        r_dim_i64,
        k_dim_i64,
        BLOCK_M: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Compute four contiguous ``[BLOCK_M, CHUNK]`` FP32 ``dH @ W_A`` subtiles."""
        p0 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p1 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p2 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p3 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        for r_start in range(0, r_dim, BLOCK_R):
            r_offs = tl.cast(r_start, tl.int64) + tl.arange(0, BLOCK_R).to(tl.int64)
            r_mask = r_offs < r_dim_i64
            dh = tl.load(
                dh_ptr + m_offs[:, None] * r_dim_i64 + r_offs[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            r_base = r_offs[:, None] * k_dim_i64
            w0 = tl.load(wa_ptr + r_base + k0[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            p0 = tl.dot(dh, w0, acc=p0, input_precision="ieee")
            w1 = tl.load(wa_ptr + r_base + k1[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            p1 = tl.dot(dh, w1, acc=p1, input_precision="ieee")
            w2 = tl.load(wa_ptr + r_base + k2[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            p2 = tl.dot(dh, w2, acc=p2, input_precision="ieee")
            w3 = tl.load(wa_ptr + r_base + k3[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            p3 = tl.dot(dh, w3, acc=p3, input_precision="ieee")
        return p0, p1, p2, p3

    @triton.jit
    def _lora_dx_4subtile_dot_acc(
        dh_ptr,
        wa_ptr,
        m_offs,
        m_mask,
        k0,
        k1,
        k2,
        k3,
        r_dim,
        r_dim_i64,
        k_dim_i64,
        acc0,
        acc1,
        acc2,
        acc3,
        BLOCK_R: tl.constexpr,
    ):
        """Accumulate ``dH @ W_A`` directly into four FP32 subtiles when dropout is inactive."""
        for r_start in range(0, r_dim, BLOCK_R):
            r_offs = tl.cast(r_start, tl.int64) + tl.arange(0, BLOCK_R).to(tl.int64)
            r_mask = r_offs < r_dim_i64
            dh = tl.load(
                dh_ptr + m_offs[:, None] * r_dim_i64 + r_offs[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            r_base = r_offs[:, None] * k_dim_i64
            w0 = tl.load(wa_ptr + r_base + k0[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            acc0 = tl.dot(dh, w0, acc=acc0, input_precision="ieee")
            w1 = tl.load(wa_ptr + r_base + k1[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            acc1 = tl.dot(dh, w1, acc=acc1, input_precision="ieee")
            w2 = tl.load(wa_ptr + r_base + k2[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            acc2 = tl.dot(dh, w2, acc=acc2, input_precision="ieee")
            w3 = tl.load(wa_ptr + r_base + k3[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            acc3 = tl.dot(dh, w3, acc=acc3, input_precision="ieee")
        return acc0, acc1, acc2, acc3

    @triton.jit
    def _apply_branch_philox_acc(
        acc0,
        acc1,
        acc2,
        acc3,
        p0,
        p1,
        p2,
        p3,
        seed_ptr,
        m_offs,
        pid_g,
        k_groups,
        c_offs,
        p_prob,
        ik,
        CHUNK: tl.constexpr,
    ):
        """Apply one branch's Philox4x32-7 keep mask and accumulate into FP32 subtiles without keeping ``q_id``
        live across ``tl.dot`` loops."""
        if p_prob > 0.0:
            seed_i32 = tl.load(seed_ptr).to(tl.int32)
            q_id = (m_offs[:, None] * k_groups + pid_g) * CHUNK + c_offs[None, :]
            k0, k1, k2, k3 = philox_dropout_keep4x(seed_i32, q_id, p_prob)
            acc0 += tl.where(k0, p0 * ik, 0.0)
            acc1 += tl.where(k1, p1 * ik, 0.0)
            acc2 += tl.where(k2, p2 * ik, 0.0)
            acc3 += tl.where(k3, p3 * ik, 0.0)
        else:
            acc0 += p0
            acc1 += p1
            acc2 += p2
            acc3 += p3
        return acc0, acc1, acc2, acc3

    @triton.jit(do_not_specialize=["m_rows", "k_dim", "r0", "r1", "r2", "r3"])
    def _muse_grouped_philox_bwd_dx_fanin_kernel(
        dx_out_ptr,
        dxb0_ptr,
        dxb1_ptr,
        dxb2_ptr,
        dxb3_ptr,
        dh0_ptr,
        wa0_ptr,
        seed0_ptr,
        r0,
        p0,
        ik0,
        dh1_ptr,
        wa1_ptr,
        seed1_ptr,
        r1,
        p1,
        ik1,
        dh2_ptr,
        wa2_ptr,
        seed2_ptr,
        r2,
        p2,
        ik2,
        dh3_ptr,
        wa3_ptr,
        seed3_ptr,
        r3,
        p3,
        ik3,
        m_rows,
        k_dim,
        N_BASE: tl.constexpr,
        N_LORA: tl.constexpr,
        USE_DROPOUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_R: tl.constexpr,
        ALIGNED_K8: tl.constexpr = False,
        ALIGNED_R8: tl.constexpr = False,
    ):
        """Fused Tensor Core ``dx_out = sum_i(dX_base_i) + sum_b(philox_mask(seed_b) * (dH_b @ W_A_b))`` for
        2..4 sibling projections sharing one input ``X``. Requires ``k_dim % (4 * CHUNK) == 0``."""
        pid_m = tl.cast(tl.program_id(0), tl.int64)
        pid_g = tl.cast(tl.program_id(1), tl.int64)

        m_rows_i64 = tl.cast(m_rows, tl.int64)
        k_dim_i64 = tl.multiple_of(tl.cast(k_dim, tl.int64), 8) if ALIGNED_K8 else tl.cast(k_dim, tl.int64)
        k_groups = k_dim_i64 // (4 * CHUNK)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < m_rows_i64
        c_offs = tl.arange(0, CHUNK).to(tl.int64)

        k_base = pid_g * (4 * CHUNK) + c_offs
        k0 = k_base
        k1 = k_base + CHUNK
        k2 = k_base + 2 * CHUNK
        k3 = k_base + 3 * CHUNK

        acc0 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)

        if N_LORA >= 1:
            r0_i64 = tl.multiple_of(tl.cast(r0, tl.int64), 8) if ALIGNED_R8 else tl.cast(r0, tl.int64)
            if USE_DROPOUT:
                b0_0, b0_1, b0_2, b0_3 = _lora_dx_4subtile_dot(
                    dh0_ptr, wa0_ptr, m_offs, m_mask, k0, k1, k2, k3, r0, r0_i64, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
                )
                acc0, acc1, acc2, acc3 = _apply_branch_philox_acc(
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    b0_0,
                    b0_1,
                    b0_2,
                    b0_3,
                    seed0_ptr,
                    m_offs,
                    pid_g,
                    k_groups,
                    c_offs,
                    p0,
                    ik0,
                    CHUNK,
                )
            else:
                acc0, acc1, acc2, acc3 = _lora_dx_4subtile_dot_acc(
                    dh0_ptr,
                    wa0_ptr,
                    m_offs,
                    m_mask,
                    k0,
                    k1,
                    k2,
                    k3,
                    r0,
                    r0_i64,
                    k_dim_i64,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    BLOCK_R,
                )

        if N_LORA >= 2:
            r1_i64 = tl.multiple_of(tl.cast(r1, tl.int64), 8) if ALIGNED_R8 else tl.cast(r1, tl.int64)
            if USE_DROPOUT:
                b1_0, b1_1, b1_2, b1_3 = _lora_dx_4subtile_dot(
                    dh1_ptr, wa1_ptr, m_offs, m_mask, k0, k1, k2, k3, r1, r1_i64, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
                )
                acc0, acc1, acc2, acc3 = _apply_branch_philox_acc(
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    b1_0,
                    b1_1,
                    b1_2,
                    b1_3,
                    seed1_ptr,
                    m_offs,
                    pid_g,
                    k_groups,
                    c_offs,
                    p1,
                    ik1,
                    CHUNK,
                )
            else:
                acc0, acc1, acc2, acc3 = _lora_dx_4subtile_dot_acc(
                    dh1_ptr,
                    wa1_ptr,
                    m_offs,
                    m_mask,
                    k0,
                    k1,
                    k2,
                    k3,
                    r1,
                    r1_i64,
                    k_dim_i64,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    BLOCK_R,
                )

        if N_LORA >= 3:
            r2_i64 = tl.multiple_of(tl.cast(r2, tl.int64), 8) if ALIGNED_R8 else tl.cast(r2, tl.int64)
            if USE_DROPOUT:
                b2_0, b2_1, b2_2, b2_3 = _lora_dx_4subtile_dot(
                    dh2_ptr, wa2_ptr, m_offs, m_mask, k0, k1, k2, k3, r2, r2_i64, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
                )
                acc0, acc1, acc2, acc3 = _apply_branch_philox_acc(
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    b2_0,
                    b2_1,
                    b2_2,
                    b2_3,
                    seed2_ptr,
                    m_offs,
                    pid_g,
                    k_groups,
                    c_offs,
                    p2,
                    ik2,
                    CHUNK,
                )
            else:
                acc0, acc1, acc2, acc3 = _lora_dx_4subtile_dot_acc(
                    dh2_ptr,
                    wa2_ptr,
                    m_offs,
                    m_mask,
                    k0,
                    k1,
                    k2,
                    k3,
                    r2,
                    r2_i64,
                    k_dim_i64,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    BLOCK_R,
                )

        if N_LORA >= 4:
            r3_i64 = tl.multiple_of(tl.cast(r3, tl.int64), 8) if ALIGNED_R8 else tl.cast(r3, tl.int64)
            if USE_DROPOUT:
                b3_0, b3_1, b3_2, b3_3 = _lora_dx_4subtile_dot(
                    dh3_ptr, wa3_ptr, m_offs, m_mask, k0, k1, k2, k3, r3, r3_i64, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
                )
                acc0, acc1, acc2, acc3 = _apply_branch_philox_acc(
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    b3_0,
                    b3_1,
                    b3_2,
                    b3_3,
                    seed3_ptr,
                    m_offs,
                    pid_g,
                    k_groups,
                    c_offs,
                    p3,
                    ik3,
                    CHUNK,
                )
            else:
                acc0, acc1, acc2, acc3 = _lora_dx_4subtile_dot_acc(
                    dh3_ptr,
                    wa3_ptr,
                    m_offs,
                    m_mask,
                    k0,
                    k1,
                    k2,
                    k3,
                    r3,
                    r3_i64,
                    k_dim_i64,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    BLOCK_R,
                )

        # Materialize one [BLOCK_M, CHUNK] int64 offset matrix at a time to keep register pressure spill-free.
        row_base = m_offs[:, None] * k_dim_i64
        out_ty = dx_out_ptr.dtype.element_ty

        dx0 = row_base + k0[None, :]
        acc0 += tl.load(dxb0_ptr + dx0, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 2:
            acc0 += tl.load(dxb1_ptr + dx0, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 3:
            acc0 += tl.load(dxb2_ptr + dx0, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 4:
            acc0 += tl.load(dxb3_ptr + dx0, mask=m_mask[:, None], other=0.0).to(tl.float32)
        tl.store(dx_out_ptr + dx0, acc0.to(out_ty), mask=m_mask[:, None])

        dx1 = row_base + k1[None, :]
        acc1 += tl.load(dxb0_ptr + dx1, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 2:
            acc1 += tl.load(dxb1_ptr + dx1, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 3:
            acc1 += tl.load(dxb2_ptr + dx1, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 4:
            acc1 += tl.load(dxb3_ptr + dx1, mask=m_mask[:, None], other=0.0).to(tl.float32)
        tl.store(dx_out_ptr + dx1, acc1.to(out_ty), mask=m_mask[:, None])

        dx2 = row_base + k2[None, :]
        acc2 += tl.load(dxb0_ptr + dx2, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 2:
            acc2 += tl.load(dxb1_ptr + dx2, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 3:
            acc2 += tl.load(dxb2_ptr + dx2, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 4:
            acc2 += tl.load(dxb3_ptr + dx2, mask=m_mask[:, None], other=0.0).to(tl.float32)
        tl.store(dx_out_ptr + dx2, acc2.to(out_ty), mask=m_mask[:, None])

        dx3 = row_base + k3[None, :]
        acc3 += tl.load(dxb0_ptr + dx3, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 2:
            acc3 += tl.load(dxb1_ptr + dx3, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 3:
            acc3 += tl.load(dxb2_ptr + dx3, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if N_BASE >= 4:
            acc3 += tl.load(dxb3_ptr + dx3, mask=m_mask[:, None], other=0.0).to(tl.float32)
        tl.store(dx_out_ptr + dx3, acc3.to(out_ty), mask=m_mask[:, None])

    @triton.jit(do_not_specialize=["numel"])
    def _muse_grouped_philox_bwd_dx_fanin_1d_kernel(
        dx_out_ptr,
        dxb0_ptr,
        dxb1_ptr,
        dxb2_ptr,
        dxb3_ptr,
        ddrop0_ptr,
        seed0_ptr,
        p0,
        ik0,
        ddrop1_ptr,
        seed1_ptr,
        p1,
        ik1,
        ddrop2_ptr,
        seed2_ptr,
        p2,
        ik2,
        ddrop3_ptr,
        seed3_ptr,
        p3,
        ik3,
        numel,
        N_BASE: tl.constexpr,
        N_LORA: tl.constexpr,
        USE_DROPOUT: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
        CHUNK: tl.constexpr,
        ALIGNED_N8: tl.constexpr = False,
    ):
        """1D fallback fusing ``dx_out = sum_i(dX_base_i) + sum_b(philox_mask(seed_b) * d_drop_b)`` for arbitrary
        widths or FP32 compute."""
        pid = tl.cast(tl.program_id(0), tl.int64)
        numel_i64 = tl.multiple_of(tl.cast(numel, tl.int64), 8) if ALIGNED_N8 else tl.cast(numel, tl.int64)
        g_offs = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)[:, None].to(tl.int64)
        c_offs = tl.arange(0, CHUNK)[None, :].to(tl.int64)
        q_id = g_offs * CHUNK + c_offs
        base = g_offs * (4 * CHUNK) + c_offs

        offs0 = base
        offs1 = base + CHUNK
        offs2 = base + 2 * CHUNK
        offs3 = base + 3 * CHUNK
        m0 = offs0 < numel_i64
        m1 = offs1 < numel_i64
        m2 = offs2 < numel_i64
        m3 = offs3 < numel_i64

        acc0 = tl.load(dxb0_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
        acc1 = tl.load(dxb0_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
        acc2 = tl.load(dxb0_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
        acc3 = tl.load(dxb0_ptr + offs3, mask=m3, other=0.0).to(tl.float32)

        if N_BASE >= 2:
            acc0 += tl.load(dxb1_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
            acc1 += tl.load(dxb1_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
            acc2 += tl.load(dxb1_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
            acc3 += tl.load(dxb1_ptr + offs3, mask=m3, other=0.0).to(tl.float32)
        if N_BASE >= 3:
            acc0 += tl.load(dxb2_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
            acc1 += tl.load(dxb2_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
            acc2 += tl.load(dxb2_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
            acc3 += tl.load(dxb2_ptr + offs3, mask=m3, other=0.0).to(tl.float32)
        if N_BASE >= 4:
            acc0 += tl.load(dxb3_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
            acc1 += tl.load(dxb3_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
            acc2 += tl.load(dxb3_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
            acc3 += tl.load(dxb3_ptr + offs3, mask=m3, other=0.0).to(tl.float32)

        if N_LORA >= 1:
            d0 = tl.load(ddrop0_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
            d1 = tl.load(ddrop0_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
            d2 = tl.load(ddrop0_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
            d3 = tl.load(ddrop0_ptr + offs3, mask=m3, other=0.0).to(tl.float32)
            if USE_DROPOUT:
                if p0 > 0.0:
                    s0 = tl.load(seed0_ptr).to(tl.int32)
                    k0, k1, k2, k3 = philox_dropout_keep4x(s0, q_id, p0)
                    acc0 += tl.where(k0, d0 * ik0, 0.0)
                    acc1 += tl.where(k1, d1 * ik0, 0.0)
                    acc2 += tl.where(k2, d2 * ik0, 0.0)
                    acc3 += tl.where(k3, d3 * ik0, 0.0)
                else:
                    acc0 += d0
                    acc1 += d1
                    acc2 += d2
                    acc3 += d3
            else:
                acc0 += d0
                acc1 += d1
                acc2 += d2
                acc3 += d3

        if N_LORA >= 2:
            d0 = tl.load(ddrop1_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
            d1 = tl.load(ddrop1_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
            d2 = tl.load(ddrop1_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
            d3 = tl.load(ddrop1_ptr + offs3, mask=m3, other=0.0).to(tl.float32)
            if USE_DROPOUT:
                if p1 > 0.0:
                    s1 = tl.load(seed1_ptr).to(tl.int32)
                    k0, k1, k2, k3 = philox_dropout_keep4x(s1, q_id, p1)
                    acc0 += tl.where(k0, d0 * ik1, 0.0)
                    acc1 += tl.where(k1, d1 * ik1, 0.0)
                    acc2 += tl.where(k2, d2 * ik1, 0.0)
                    acc3 += tl.where(k3, d3 * ik1, 0.0)
                else:
                    acc0 += d0
                    acc1 += d1
                    acc2 += d2
                    acc3 += d3
            else:
                acc0 += d0
                acc1 += d1
                acc2 += d2
                acc3 += d3

        if N_LORA >= 3:
            d0 = tl.load(ddrop2_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
            d1 = tl.load(ddrop2_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
            d2 = tl.load(ddrop2_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
            d3 = tl.load(ddrop2_ptr + offs3, mask=m3, other=0.0).to(tl.float32)
            if USE_DROPOUT:
                if p2 > 0.0:
                    s2 = tl.load(seed2_ptr).to(tl.int32)
                    k0, k1, k2, k3 = philox_dropout_keep4x(s2, q_id, p2)
                    acc0 += tl.where(k0, d0 * ik2, 0.0)
                    acc1 += tl.where(k1, d1 * ik2, 0.0)
                    acc2 += tl.where(k2, d2 * ik2, 0.0)
                    acc3 += tl.where(k3, d3 * ik2, 0.0)
                else:
                    acc0 += d0
                    acc1 += d1
                    acc2 += d2
                    acc3 += d3
            else:
                acc0 += d0
                acc1 += d1
                acc2 += d2
                acc3 += d3

        if N_LORA >= 4:
            d0 = tl.load(ddrop3_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
            d1 = tl.load(ddrop3_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
            d2 = tl.load(ddrop3_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
            d3 = tl.load(ddrop3_ptr + offs3, mask=m3, other=0.0).to(tl.float32)
            if USE_DROPOUT:
                if p3 > 0.0:
                    s3 = tl.load(seed3_ptr).to(tl.int32)
                    k0, k1, k2, k3 = philox_dropout_keep4x(s3, q_id, p3)
                    acc0 += tl.where(k0, d0 * ik3, 0.0)
                    acc1 += tl.where(k1, d1 * ik3, 0.0)
                    acc2 += tl.where(k2, d2 * ik3, 0.0)
                    acc3 += tl.where(k3, d3 * ik3, 0.0)
                else:
                    acc0 += d0
                    acc1 += d1
                    acc2 += d2
                    acc3 += d3
            else:
                acc0 += d0
                acc1 += d1
                acc2 += d2
                acc3 += d3

        out_ty = dx_out_ptr.dtype.element_ty
        tl.store(dx_out_ptr + offs0, acc0.to(out_ty), mask=m0)
        tl.store(dx_out_ptr + offs1, acc1.to(out_ty), mask=m1)
        tl.store(dx_out_ptr + offs2, acc2.to(out_ty), mask=m2)
        tl.store(dx_out_ptr + offs3, acc3.to(out_ty), mask=m3)


def supports_muse_lorafusion_bwd_dy_dh_db(
    grad_out_2d: torch.Tensor,
    h: torch.Tensor | None,
    lora_b_weight: torch.Tensor,
    *,
    lora_dtype: torch.dtype,
    lora_b_dtype: torch.dtype,
    compute_dh: bool = True,
    compute_db: bool = True,
    enforce_l2_gate: bool = True,
) -> bool:
    """Whether ``(dH, dW_B)`` qualifies for single-read wide-``dY`` Triton fusion on CUDA."""
    if not (muse_lorafusion_bwd_enabled() and _HAS_TRITON and grad_out_2d.is_cuda):
        return False
    if not (compute_dh and compute_db) or h is None:
        return False
    if not (h.is_cuda and lora_b_weight.is_cuda):
        return False
    if grad_out_2d.ndim != 2 or h.ndim != 2 or lora_b_weight.ndim != 2:
        return False
    n_rows, n_out = int(grad_out_2d.shape[0]), int(grad_out_2d.shape[1])
    rank = int(lora_b_weight.shape[1])
    if n_rows <= 0 or n_out <= 0 or rank < 1 or rank > _LORAFUSION_MAX_RANK:
        return False
    if int(h.shape[0]) != n_rows or int(h.shape[1]) != rank or int(lora_b_weight.shape[0]) != n_out:
        return False
    if lora_dtype not in _SUPPORTED_DTYPES or lora_b_dtype not in _SUPPORTED_DTYPES:
        return False
    r_pad = max(16, _next_power_of_2(rank))
    _, group_n = _resolve_dy_group_n(r_pad, n_out, lora_dtype)
    split_n = math.ceil(n_out / group_n)
    if enforce_l2_gate:
        min_dy_bytes = muse_lorafusion_bwd_min_dy_bytes()
        if min_dy_bytes > 0:
            # Keep L2-resident dY tensors and narrow low-occupancy grids on cuBLAS instead of spilling FP32 partials.
            dy_bytes = n_rows * n_out * lora_dtype.itemsize
            if dy_bytes < min_dy_bytes or split_n * _LORAFUSION_MAX_SPLIT_M < _LORAFUSION_TARGET_CTAS:
                return False
    dh_part_bytes = split_n * n_rows * rank * 4
    return not (split_n > 1 and dh_part_bytes > _LORAFUSION_MAX_DH_PART_BYTES)


def _eager_lora_bwd_dy_dh_db(
    grad_out_2d: torch.Tensor,
    h: torch.Tensor | None,
    lora_b_weight: torch.Tensor,
    scaling: float,
    *,
    lora_dtype: torch.dtype,
    lora_b_dtype: torch.dtype,
    compute_dh: bool,
    compute_db: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    g_lora = grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype)
    grad_h: torch.Tensor | None = None
    if compute_dh:
        w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
        grad_h = torch.mm(g_lora, w_b)
        if scaling != 1.0:
            grad_h.mul_(scaling)
    grad_w_b: torch.Tensor | None = None
    if compute_db and h is not None:
        h_lora = h if h.dtype == lora_dtype else h.to(lora_dtype)
        h_scaled = h_lora if scaling == 1.0 else h_lora * scaling
        grad_w_b = torch.mm(g_lora.t(), h_scaled)
        if grad_w_b.dtype != lora_b_dtype:
            grad_w_b = grad_w_b.to(lora_b_dtype)
    return grad_h, grad_w_b


def fused_lora_bwd_dy_dh_db(
    grad_out_2d: torch.Tensor,
    h: torch.Tensor | None,
    lora_b_weight: torch.Tensor,
    scaling: float,
    *,
    lora_dtype: torch.dtype,
    lora_b_dtype: torch.dtype,
    compute_dh: bool = True,
    compute_db: bool = True,
    split_m_override: int | None = None,
    enforce_l2_gate: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute ``dH = scaling * (dY @ W_B)`` and ``dW_B = scaling * (dY^T @ h)`` in a single wide-``dY`` HBM pass
    on CUDA when eligible, falling back cleanly to exact cuBLAS/CPU ``torch.mm`` otherwise."""
    if not compute_dh and not compute_db:
        return None, None

    if not supports_muse_lorafusion_bwd_dy_dh_db(
        grad_out_2d,
        h,
        lora_b_weight,
        lora_dtype=lora_dtype,
        lora_b_dtype=lora_b_dtype,
        compute_dh=compute_dh,
        compute_db=compute_db,
        enforce_l2_gate=enforce_l2_gate,
    ):
        return _eager_lora_bwd_dy_dh_db(
            grad_out_2d,
            h,
            lora_b_weight,
            scaling,
            lora_dtype=lora_dtype,
            lora_b_dtype=lora_b_dtype,
            compute_dh=compute_dh,
            compute_db=compute_db,
        )

    assert h is not None
    dy_c = (
        grad_out_2d
        if (grad_out_2d.dtype == lora_dtype and grad_out_2d.stride(-1) == 1)
        else grad_out_2d.to(lora_dtype).contiguous()
    )
    h_c = h if (h.dtype == lora_dtype and h.stride(-1) == 1) else h.to(lora_dtype).contiguous()
    b_c = (
        lora_b_weight
        if (lora_b_weight.dtype == lora_dtype and lora_b_weight.stride(-1) == 1)
        else lora_b_weight.to(lora_dtype).contiguous()
    )

    n_rows, n_out = int(dy_c.shape[0]), int(dy_c.shape[1])
    rank = int(b_c.shape[1])
    r_pad = max(16, _next_power_of_2(rank))
    block_n = _LORAFUSION_BLOCK_N
    g_n, group_n = _resolve_dy_group_n(r_pad, n_out, lora_dtype)
    block_m = _resolve_dy_block_m(r_pad, g_n, lora_dtype)
    split_n = math.ceil(n_out / group_n)
    if split_m_override is not None:
        split_m = max(1, int(split_m_override))
        m_chunk = max(block_m, math.ceil(math.ceil(n_rows / block_m) / split_m) * block_m)
    else:
        split_m, m_chunk = _choose_split_m(
            n_rows,
            block_m,
            split_n,
            target_ctas=_LORAFUSION_TARGET_CTAS,
            max_splits=_LORAFUSION_MAX_SPLIT_M,
        )

    direct_dh = split_n == 1
    direct_db = split_m == 1

    dh_out = torch.empty((n_rows, rank), device=dy_c.device, dtype=lora_dtype)
    db_out = torch.empty((n_out, rank), device=dy_c.device, dtype=lora_b_dtype)
    dh_buf = dh_out if direct_dh else torch.empty((split_n, n_rows, rank), device=dy_c.device, dtype=torch.float32)
    db_buf = db_out if direct_db else torch.empty((split_m, n_out, rank), device=dy_c.device, dtype=torch.float32)

    elem_ok = dy_c.element_size() in (2, 4)
    aligned_dym = (
        elem_ok and (dy_c.data_ptr() % 16 == 0) and (dy_c.stride(0) % 8 == 0) and (dy_c.stride(0) < (1 << 31))
    )
    aligned_bn = elem_ok and (b_c.data_ptr() % 16 == 0) and (b_c.stride(0) % 8 == 0) and (b_c.stride(0) < (1 << 31))
    aligned_n8 = elem_ok and (n_out % 8 == 0) and (n_out < (1 << 31))
    aligned_r8 = (
        elem_ok
        and (rank % 8 == 0)
        and (rank < (1 << 31))
        and (h_c.data_ptr() % 16 == 0)
        and (h_c.stride(0) % 8 == 0)
        and (h_c.stride(0) < (1 << 31))
    )

    _muse_lora_bwd_dy_dh_db_kernel[(split_m, split_n)](
        dy_c,
        h_c,
        b_c,
        dh_buf,
        db_buf,
        float(scaling),
        n_rows,
        n_out,
        rank,
        m_chunk,
        dy_c.stride(0),
        h_c.stride(0),
        b_c.stride(0),
        dh_buf.stride(0) if not direct_dh else 0,
        dh_buf.stride(1) if not direct_dh else dh_buf.stride(0),
        db_buf.stride(0) if not direct_db else 0,
        db_buf.stride(1) if not direct_db else db_buf.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        G_N=g_n,
        R_PAD=r_pad,
        DIRECT_DH=direct_dh,
        DIRECT_DB=direct_db,
        ALIGNED_DYM=aligned_dym,
        ALIGNED_BN=aligned_bn,
        ALIGNED_N8=aligned_n8,
        ALIGNED_R8=aligned_r8,
        num_warps=8,
        num_stages=_resolve_dy_num_stages(r_pad, g_n, direct_dh=direct_dh, lora_dtype=lora_dtype),
    )

    reduce_dh = not direct_dh
    reduce_db = not direct_db
    if reduce_dh or reduce_db:
        block_row = _LORAFUSION_REDUCE_BLOCK_ROW
        dh_blocks = math.ceil(n_rows / block_row) if reduce_dh else 0
        db_blocks = math.ceil(n_out / block_row) if reduce_db else 0
        _muse_reduce_dh_db_kernel[(dh_blocks + db_blocks,)](
            dh_buf,
            dh_out,
            db_buf,
            db_out,
            float(scaling),
            n_rows,
            n_out,
            rank,
            dh_blocks,
            split_n,
            split_m,
            dh_buf.stride(0) if reduce_dh else 0,
            dh_buf.stride(1) if reduce_dh else 0,
            dh_out.stride(0),
            db_buf.stride(0) if reduce_db else 0,
            db_buf.stride(1) if reduce_db else 0,
            db_out.stride(0),
            BLOCK_ROW=block_row,
            R_PAD=r_pad,
            REDUCE_DH=reduce_dh,
            REDUCE_DB=reduce_db,
            num_warps=4,
        )
    return dh_out, db_out


def grouped_philox_lora_bwd_dx_fanin(
    dx_bases: Sequence[torch.Tensor],
    grad_h_list: Sequence[torch.Tensor],
    lora_a_weights: Sequence[torch.Tensor],
    dropout_ps: Sequence[float],
    seed_snaps: Sequence[torch.Tensor | None],
    *,
    lora_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``dx_out = sum_i(dx_bases[i]) + sum_b(philox_mask(seed_snaps[b], p_b) * (grad_h_list[b] @ W_A[b]))``
    in place into ``dx_bases[0]`` via one spill-free Triton kernel on CUDA (or exact FP32 accumulation on CPU)."""
    n_base = len(dx_bases)
    n_lora = len(grad_h_list)
    if n_base < 1 or n_base > _MAX_GROUP_BRANCHES:
        raise ValueError(
            f"grouped_philox_lora_bwd_dx_fanin expects 1..{_MAX_GROUP_BRANCHES} base tensors, got {n_base}"
        )
    if not (len(lora_a_weights) == len(dropout_ps) == len(seed_snaps) == n_lora) or n_lora > _MAX_GROUP_BRANCHES:
        raise ValueError(f"grouped_philox_lora_bwd_dx_fanin expects 0..{_MAX_GROUP_BRANCHES} matched LoRA branches")

    dx0 = dx_bases[0]
    m_rows, k_dim = int(dx0.shape[0]), int(dx0.shape[1])
    if m_rows == 0 or k_dim == 0:
        return dx0

    use_dropout = any(p > 0.0 for p in dropout_ps)
    if use_dropout:
        for idx, p_val in enumerate(dropout_ps):
            if p_val > 0.0 and seed_snaps[idx] is None:
                raise ValueError(f"Missing seed_snap for LoRA branch {idx} with dropout_p={p_val}")

    dx_c = [t if t.is_contiguous() else t.contiguous() for t in dx_bases]
    gh_c = [t if (t.dtype == lora_dtype and t.is_contiguous()) else t.to(lora_dtype).contiguous() for t in grad_h_list]
    wa_c = [
        t if (t.dtype == lora_dtype and t.is_contiguous()) else t.to(lora_dtype).contiguous() for t in lora_a_weights
    ]

    if dx0.is_cuda and _HAS_TRITON and muse_grouped_philox_fanin_enabled():
        p_ik = [dropout_inv_keep(dropout_ps[i]) if i < n_lora else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]
        # Valid dummy pointers for inactive branches (never dereferenced because N_BASE / N_LORA / p_b guard them).
        dummy_f = dx_c[0]
        first_seed = next((s for s in seed_snaps if s is not None), dummy_f)
        seeds = [seed_snaps[i] if (i < n_lora and seed_snaps[i] is not None) else first_seed for i in range(4)]
        dxb_args = [dx_c[i] if i < n_base else dummy_f for i in range(_MAX_GROUP_BRANCHES)]
        dh_args = [gh_c[i] if i < n_lora else dummy_f for i in range(_MAX_GROUP_BRANCHES)]
        wa_args = [wa_c[i] if i < n_lora else dummy_f for i in range(_MAX_GROUP_BRANCHES)]
        r_args = [int(wa_c[i].shape[0]) if i < n_lora else 0 for i in range(_MAX_GROUP_BRANCHES)]

        if (
            k_dim % PHILOX_GROUP == 0
            and dx_c[0].dtype in _SUPPORTED_DTYPES
            and lora_dtype in (torch.bfloat16, torch.float16)
        ):
            elem_ok = dx_c[0].element_size() in (2, 4)
            aligned_k8 = (
                elem_ok
                and (k_dim % 8 == 0)
                and (k_dim < (1 << 31))
                and all(t.data_ptr() % 16 == 0 for t in dx_c)
                and all(w.element_size() in (2, 4) and (w.data_ptr() % 16 == 0) for w in wa_c)
            )
            aligned_r8 = (
                elem_ok
                and n_lora > 0
                and all(
                    (int(wa_c[i].shape[0]) % 8 == 0)
                    and (int(wa_c[i].shape[0]) < (1 << 31))
                    and (gh_c[i].data_ptr() % 16 == 0)
                    for i in range(n_lora)
                )
            )
            grid = (math.ceil(m_rows / _DX_FANIN_BLOCK_M), k_dim // PHILOX_GROUP)
            _muse_grouped_philox_bwd_dx_fanin_kernel[grid](
                dx_c[0],
                dxb_args[0],
                dxb_args[1],
                dxb_args[2],
                dxb_args[3],
                dh_args[0],
                wa_args[0],
                seeds[0],
                r_args[0],
                p_ik[0][0],
                p_ik[0][1],
                dh_args[1],
                wa_args[1],
                seeds[1],
                r_args[1],
                p_ik[1][0],
                p_ik[1][1],
                dh_args[2],
                wa_args[2],
                seeds[2],
                r_args[2],
                p_ik[2][0],
                p_ik[2][1],
                dh_args[3],
                wa_args[3],
                seeds[3],
                r_args[3],
                p_ik[3][0],
                p_ik[3][1],
                m_rows,
                k_dim,
                N_BASE=n_base,
                N_LORA=n_lora,
                USE_DROPOUT=use_dropout,
                BLOCK_M=_DX_FANIN_BLOCK_M,
                CHUNK=PHILOX_CHUNK,
                BLOCK_R=_DX_FANIN_BLOCK_R,
                ALIGNED_K8=aligned_k8,
                ALIGNED_R8=aligned_r8,
                num_warps=8 if n_lora >= 2 else 4,
                num_stages=2,
            )
            if dx_c[0] is not dx0:
                dx0.copy_(dx_c[0])
            return dx0

        ddrop_list = [torch.mm(gh_c[i], wa_c[i]) for i in range(n_lora)]
        ddrop_args = [ddrop_list[i] if i < n_lora else dummy_f for i in range(_MAX_GROUP_BRANCHES)]
        numel = m_rows * k_dim
        aligned_n8 = (
            dx_c[0].element_size() in (2, 4)
            and (numel % 8 == 0)
            and (numel < (1 << 31))
            and all(t.data_ptr() % 16 == 0 for t in dx_c)
            and all(d.element_size() in (2, 4) and (d.data_ptr() % 16 == 0) for d in ddrop_list)
        )
        grid_1d = (math.ceil(numel / (_FANIN_1D_GROUPS_PER_CTA * PHILOX_GROUP)),)
        _muse_grouped_philox_bwd_dx_fanin_1d_kernel[grid_1d](
            dx_c[0],
            dxb_args[0],
            dxb_args[1],
            dxb_args[2],
            dxb_args[3],
            ddrop_args[0],
            seeds[0],
            p_ik[0][0],
            p_ik[0][1],
            ddrop_args[1],
            seeds[1],
            p_ik[1][0],
            p_ik[1][1],
            ddrop_args[2],
            seeds[2],
            p_ik[2][0],
            p_ik[2][1],
            ddrop_args[3],
            seeds[3],
            p_ik[3][0],
            p_ik[3][1],
            numel,
            N_BASE=n_base,
            N_LORA=n_lora,
            USE_DROPOUT=use_dropout,
            GROUPS_PER_CTA=_FANIN_1D_GROUPS_PER_CTA,
            CHUNK=PHILOX_CHUNK,
            ALIGNED_N8=aligned_n8,
            num_warps=4,
        )
        if dx_c[0] is not dx0:
            dx0.copy_(dx_c[0])
        return dx0

    acc = dx_c[0].float()
    for dxb in dx_c[1:]:
        acc = acc + dxb.float()
    for idx in range(n_lora):
        part = torch.mm(gh_c[idx], wa_c[idx]).float()
        if dropout_ps[idx] > 0.0:
            snap = seed_snaps[idx]
            assert snap is not None
            part = part * cpu_philox_mask(int(snap.item()), m_rows, k_dim, dropout_ps[idx], acc.device)
        acc = acc + part
    dx0.copy_(acc.to(dx0.dtype))
    return dx0


def warm_muse_lora_bwd_kernels(
    device: torch.device,
    *,
    lora_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    ranks: Sequence[int],
    out_widths: Sequence[int],
    in_features_set: Sequence[int],
    grouped_layouts: Sequence[tuple[int, int, bool]],
) -> None:
    """Precompile reachable ``B2`` single-read ``dH + dB`` and grouped Philox ``dX`` fan-in Triton kernels ahead of
    CUDA Graph capture without perturbing training RNG state."""
    if not (_HAS_TRITON and device.type == "cuda" and torch.cuda.is_available()):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    if lora_dtype not in _SUPPORTED_DTYPES or weight_dtype not in _SUPPORTED_DTYPES:
        return

    dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())

    with torch.no_grad():
        if muse_lorafusion_bwd_enabled():
            for rank in sorted({int(r) for r in ranks if 1 <= int(r) <= _LORAFUSION_MAX_RANK}):
                r_pad = max(16, _next_power_of_2(rank))
                aligned_r8 = (rank % 8 == 0) and (rank < (1 << 31))
                for n_out in sorted({int(w) for w in out_widths if int(w) > 0}):
                    g_n, group_n = _resolve_dy_group_n(r_pad, n_out, lora_dtype)
                    block_m = _resolve_dy_block_m(r_pad, g_n, lora_dtype)
                    direct_dh = math.ceil(n_out / group_n) == 1
                    aligned_n8 = (n_out % 8 == 0) and (n_out < (1 << 31))
                    sig = (dev_idx, lora_dtype, weight_dtype, r_pad, g_n, block_m, direct_dh, aligned_n8, aligned_r8)
                    if sig in _warmed_b2_sigs:
                        continue
                    base_w = (group_n if direct_dh else (group_n * 2)) if aligned_n8 else (group_n - 2)
                    w_probe = max(16, base_w)
                    w_b = torch.zeros((w_probe, rank), device=device, dtype=lora_dtype)
                    for split_m in (1, 2):
                        m_probe = block_m * split_m
                        dy = torch.zeros((m_probe, w_probe), device=device, dtype=lora_dtype)
                        h = torch.zeros((m_probe, rank), device=device, dtype=lora_dtype)
                        fused_lora_bwd_dy_dh_db(
                            dy,
                            h,
                            w_b,
                            2.0,
                            lora_dtype=lora_dtype,
                            lora_b_dtype=weight_dtype,
                            split_m_override=split_m,
                            enforce_l2_gate=False,
                        )
                    _warmed_b2_sigs.add(sig)

        if muse_grouped_philox_fanin_enabled() and grouped_layouts:
            warm_seed = torch.ones((1,), dtype=torch.int32, device=device)
            r_warm = next((int(r) for r in ranks if int(r) >= 1), 16)
            for k_dim in sorted({int(k) for k in in_features_set if int(k) > 0}):
                aligned_2d = (k_dim % PHILOX_GROUP == 0) and lora_dtype in (torch.bfloat16, torch.float16)
                k_probe = PHILOX_GROUP if aligned_2d else (128 if k_dim % 8 == 0 else 62)
                for n_base, n_lora, use_dropout in sorted(set(grouped_layouts)):
                    if not (1 <= n_base <= _MAX_GROUP_BRANCHES and 0 <= n_lora <= _MAX_GROUP_BRANCHES):
                        continue
                    sig = (
                        dev_idx,
                        lora_dtype,
                        aligned_2d,
                        k_probe % 8 == 0,
                        r_warm % 8 == 0,
                        n_base,
                        n_lora,
                        use_dropout,
                    )
                    if sig in _warmed_fanin_sigs:
                        continue
                    dx_bases = [torch.zeros((4, k_probe), device=device, dtype=lora_dtype) for _ in range(n_base)]
                    dh_list = [torch.zeros((4, r_warm), device=device, dtype=lora_dtype) for _ in range(n_lora)]
                    wa_list = [torch.zeros((r_warm, k_probe), device=device, dtype=lora_dtype) for _ in range(n_lora)]
                    ps = [0.05 if use_dropout else 0.0 for _ in range(n_lora)]
                    snaps: list[torch.Tensor | None] = [warm_seed if use_dropout else None for _ in range(n_lora)]
                    grouped_philox_lora_bwd_dx_fanin(dx_bases, dh_list, wa_list, ps, snaps, lora_dtype=lora_dtype)
                    _warmed_fanin_sigs.add(sig)
