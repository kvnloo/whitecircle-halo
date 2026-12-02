"""Blackwell ``sm_120`` (and ``sm_100+``) persistent fused W4A16 (NVFP4) and W8A16 (MXFP8) grouped GEMM kernels.

Reads :class:`~halo.kernels.lowp.frozen_bank.FrozenExpertBank` tensors directly in their release layout
(``[E, N, K // 2]`` uint8 NVFP4 nibbles + ``[E, N, K // 16]`` e4m3 block scales + ``[E]`` fp32 global scale,
or ``[E, N, K]`` e4m3 MXFP8 + ``[E, N, K // 32]`` e8m0 block scales) and decodes weights on the fly inside
the GEMM mainloop using Blackwell PTX 9.2 hardware conversion (``cvt.rn.bf16x2.e2m1x2``):

- Zero HBM BF16 weight materialization (eliminates ``8.11x`` GDDR7 weight write/read amplification).
- Bit-exact BF16 weight dequantization matching ``Inkling2LoopDequantizeExperts`` and ``dequantize_bank_triton``
  (0 weight diffs across all NVFP4 and MXFP8 layers).
- Zero weight transposition or extra VRAM for backward ``dgrad`` (reads the exact same ``[E, N, K//2]`` / ``[E, N, K]``
  contiguous buffers directly in both forward ``Y = X @ W^T`` and backward ``dX = dY @ W``).
- Forward computes ``C^T = W @ A^T`` so ``W`` stays untransposed in registers (``ldmatrix`` 8-16, 0 spills, 2 CTAs/SM);
  backward uses ``BLOCK_K=128, num_warps=4`` when ``K % 128 == 0`` (2x wider contiguous weight/scale bursts, half the
  ``dY`` re-reads, 4x MMA density/warp, 0 spills, 2 CTAs/SM).
- Zero D2H synchronizations (reads ``offs`` on device inside a fixed persistent grid; CUDA-Graph safe).
- Skips ``m_e == 0`` empty experts completely (zero weight bytes read for inactive experts).
- Optional fused ``A_idx`` token gather in forward (eliminates ``MoEGatherPermute`` HBM copy).
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

_BLOCK_ALIGN = 64


@functools.lru_cache(maxsize=8)
def _device_sm_info(device_index: int) -> tuple[int, int, int]:
    """Cached ``(major, minor, sm_count)`` for CUDA ``device_index``."""
    props = torch.cuda.get_device_properties(device_index)
    return props.major, props.minor, props.multi_processor_count


def is_blackwell_cuda_device(device: torch.device | int | None = None) -> bool:
    """Whether ``device`` (or current CUDA device) is Blackwell (``sm_100+`` / ``sm_120``)."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    elif device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        return False
    major, _, _ = _device_sm_info(idx)
    return major >= 10


def supports_sm120_frozen_grouped_mm(
    mat_a: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    out_features: int,
    in_features: int,
) -> bool:
    """Whether the fused on-the-fly Blackwell W4A16/W8A16 grouped GEMM handles this call."""
    if os.environ.get("HALO_SM120_FUSED_NVFP4", "1").strip() == "0":
        return False
    if offs is None or mat_a.ndim != 2 or not mat_a.is_cuda or mat_a.dtype != torch.bfloat16:
        return False
    if quant_format not in ("nvfp4", "mxfp8"):
        return False
    if out_features % _BLOCK_ALIGN != 0 or in_features % _BLOCK_ALIGN != 0:
        return False
    return is_blackwell_cuda_device(mat_a.device)


@triton.jit
def _decode_e2m1_pair_bf16(packed_u8):
    """Blackwell PTX 9.2 hardware decode: 1 packed uint8 -> (lo_bf16, hi_bf16).

    Low nibble maps to low lane (even ``k``), high nibble to high lane (odd ``k``), matching Halo's NVFP4 layout.
    """
    lo, hi = tl.inline_asm_elementwise(
        asm="""{
            .reg .b8 byte_val;
            .reg .b32 bf16pair;
            cvt.u8.u32 byte_val, $2;
            cvt.rn.bf16x2.e2m1x2 bf16pair, byte_val;
            mov.b32 {$0, $1}, bf16pair;
        }""",
        constraints="=h,=h,r",
        args=[packed_u8.to(tl.uint32)],
        dtype=(tl.bfloat16, tl.bfloat16),
        is_pure=True,
        pack=1,
    )
    return lo, hi


@triton.jit
def _e8m0_to_bf16(code_u8):
    """Exact E8M0 uint8 -> bf16 power-of-two scale (both share exponent bias 127; 0 -> 2^-127, 255 -> NaN)."""
    c16 = code_u8.to(tl.uint16)
    bits = tl.where(c16 == 0, 0x0040, tl.where(c16 == 255, 0x7FC0, c16 << 7))
    return bits.to(tl.bfloat16, bitcast=True)


@triton.jit
def _persistent_nvfp4_fwd_kernel(
    a_ptr,
    a_idx_ptr,
    w_data_ptr,
    w_scales_ptr,
    w_global_ptr,
    c_ptr,
    offs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    USE_A_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Forward ``C[s_e:e_e, :] = A[idx_or_row, :] @ dequant(W[e])^T`` computed as ``C^T = W @ A^T``."""
    pid = tl.program_id(0)
    num_n_tiles: tl.constexpr = N // BLOCK_N
    W_K: tl.constexpr = K // 2
    S_K: tl.constexpr = K // 16
    tile_cursor = 0
    next_tile = pid

    offs_k = tl.arange(0, BLOCK_K)
    offs_k_half = tl.arange(0, BLOCK_K // 2)
    offs_sk = tl.arange(0, BLOCK_K // 16)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            expert_end_tile = tile_cursor + num_m_tiles * num_n_tiles

            if next_tile < expert_end_tile:
                g_scale = tl.load(w_global_ptr + e).to(tl.float32)
                e_i64 = tl.full((), e, tl.int64)
                w_e_base = w_data_ptr + e_i64 * (N * W_K)
                s_e_base = w_scales_ptr + e_i64 * (N * S_K)

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    group_tiles = num_m_tiles * GROUP_SIZE_N
                    group_id = local_tile // group_tiles
                    first_n = group_id * GROUP_SIZE_N
                    group_size_n = tl.minimum(num_n_tiles - first_n, GROUP_SIZE_N)
                    in_group = local_tile - group_id * group_tiles
                    pid_m = in_group // group_size_n
                    pid_n = first_n + (in_group % group_size_n)

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    m_mask = offs_m < m_len

                    out_row_idx = (m_start + offs_m).to(tl.int64)
                    if USE_A_IDX:
                        a_row_idx = tl.load(a_idx_ptr + out_row_idx, mask=m_mask, other=0).to(tl.int64)
                    else:
                        a_row_idx = out_row_idx

                    a_ptrs = a_ptr + a_row_idx[:, None] * K + offs_k[None, :].to(tl.int64)
                    w_ptrs = w_e_base + offs_n[:, None].to(tl.int64) * W_K + offs_k_half[None, :].to(tl.int64)
                    s_ptrs = s_e_base + offs_n[:, None].to(tl.int64) * S_K + offs_sk[None, :].to(tl.int64)

                    acc_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                    for _k0 in tl.range(0, K, BLOCK_K, num_stages=NUM_STAGES):
                        a_tile = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                        packed = tl.load(w_ptrs)
                        sc_raw = tl.load(s_ptrs)

                        lo, hi = _decode_e2m1_pair_bf16(packed)
                        w_unpacked = tl.reshape(tl.join(lo, hi), [BLOCK_N, BLOCK_K // 16, 16])
                        # Bit-exact match to dequantize_bank_triton / Inkling2LoopDequantizeExperts:
                        # bf16(e2m1_f32 * (e4m3_scale_f32 * g_scale)).
                        sc_f32 = sc_raw.to(tl.float32) * g_scale
                        w_deq = tl.reshape(
                            (w_unpacked.to(tl.float32) * sc_f32[:, :, None]).to(tl.bfloat16),
                            [BLOCK_N, BLOCK_K],
                        )
                        acc_t = tl.dot(w_deq, tl.trans(a_tile), acc_t)

                        a_ptrs += BLOCK_K
                        w_ptrs += BLOCK_K // 2
                        s_ptrs += BLOCK_K // 16

                    c_ptrs = c_ptr + out_row_idx[:, None] * N + offs_n[None, :].to(tl.int64)
                    tl.store(c_ptrs, tl.trans(acc_t).to(tl.bfloat16), mask=m_mask[:, None])
                    next_tile += NUM_PROGS

            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _persistent_nvfp4_bwd_kernel(
    dy_ptr,
    w_data_ptr,
    w_scales_ptr,
    w_global_ptr,
    dx_ptr,
    offs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Backward dgrad ``dX[s_e:e_e, :] = dY[s_e:e_e, :] @ dequant(W[e])`` reading ``[E, N, K//2]`` directly."""
    pid = tl.program_id(0)
    num_k_tiles: tl.constexpr = K // BLOCK_K
    W_K: tl.constexpr = K // 2
    S_K: tl.constexpr = K // 16
    tile_cursor = 0
    next_tile = pid

    offs_n_blk = tl.arange(0, BLOCK_N)
    offs_k_half = tl.arange(0, BLOCK_K // 2)
    offs_sk = tl.arange(0, BLOCK_K // 16)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            expert_end_tile = tile_cursor + num_m_tiles * num_k_tiles

            if next_tile < expert_end_tile:
                g_scale = tl.load(w_global_ptr + e).to(tl.float32)
                e_i64 = tl.full((), e, tl.int64)
                w_e_base = w_data_ptr + e_i64 * (N * W_K)
                s_e_base = w_scales_ptr + e_i64 * (N * S_K)

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    group_tiles = num_m_tiles * GROUP_SIZE_K
                    group_id = local_tile // group_tiles
                    first_k = group_id * GROUP_SIZE_K
                    group_size_k = tl.minimum(num_k_tiles - first_k, GROUP_SIZE_K)
                    in_group = local_tile - group_id * group_tiles
                    pid_m = in_group // group_size_k
                    pid_k = first_k + (in_group % group_size_k)

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
                    m_mask = offs_m < m_len
                    row_idx = (m_start + offs_m).to(tl.int64)

                    dy_ptrs = dy_ptr + row_idx[:, None] * N + offs_n_blk[None, :].to(tl.int64)
                    w_ptrs = (
                        w_e_base
                        + offs_n_blk[:, None].to(tl.int64) * W_K
                        + (pid_k * (BLOCK_K // 2) + offs_k_half)[None, :].to(tl.int64)
                    )
                    s_ptrs = (
                        s_e_base
                        + offs_n_blk[:, None].to(tl.int64) * S_K
                        + (pid_k * (BLOCK_K // 16) + offs_sk)[None, :].to(tl.int64)
                    )

                    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
                    for _n0 in tl.range(0, N, BLOCK_N, num_stages=NUM_STAGES):
                        dy_tile = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0)
                        packed = tl.load(w_ptrs)
                        sc_raw = tl.load(s_ptrs)

                        lo, hi = _decode_e2m1_pair_bf16(packed)
                        w_unpacked = tl.reshape(tl.join(lo, hi), [BLOCK_N, BLOCK_K // 16, 16])
                        sc_f32 = sc_raw.to(tl.float32) * g_scale
                        w_deq = tl.reshape(
                            (w_unpacked.to(tl.float32) * sc_f32[:, :, None]).to(tl.bfloat16),
                            [BLOCK_N, BLOCK_K],
                        )
                        acc = tl.dot(dy_tile, w_deq, acc)

                        dy_ptrs += BLOCK_N
                        w_ptrs += BLOCK_N * W_K
                        s_ptrs += BLOCK_N * S_K

                    dx_ptrs = dx_ptr + row_idx[:, None] * K + offs_k[None, :].to(tl.int64)
                    tl.store(dx_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None])
                    next_tile += NUM_PROGS

            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _persistent_mxfp8_fwd_kernel(
    a_ptr,
    a_idx_ptr,
    w_data_ptr,
    w_scales_ptr,
    c_ptr,
    offs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    USE_A_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Forward ``C[s_e:e_e, :] = A[idx_or_row, :] @ dequant(W[e])^T`` computed as ``C^T = W @ A^T``."""
    pid = tl.program_id(0)
    num_n_tiles: tl.constexpr = N // BLOCK_N
    S_K: tl.constexpr = K // 32
    tile_cursor = 0
    next_tile = pid

    offs_k = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // 32)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            expert_end_tile = tile_cursor + num_m_tiles * num_n_tiles

            if next_tile < expert_end_tile:
                e_i64 = tl.full((), e, tl.int64)
                w_e_base = w_data_ptr + e_i64 * (N * K)
                s_e_base = w_scales_ptr + e_i64 * (N * S_K)

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    group_tiles = num_m_tiles * GROUP_SIZE_N
                    group_id = local_tile // group_tiles
                    first_n = group_id * GROUP_SIZE_N
                    group_size_n = tl.minimum(num_n_tiles - first_n, GROUP_SIZE_N)
                    in_group = local_tile - group_id * group_tiles
                    pid_m = in_group // group_size_n
                    pid_n = first_n + (in_group % group_size_n)

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    m_mask = offs_m < m_len

                    out_row_idx = (m_start + offs_m).to(tl.int64)
                    if USE_A_IDX:
                        a_row_idx = tl.load(a_idx_ptr + out_row_idx, mask=m_mask, other=0).to(tl.int64)
                    else:
                        a_row_idx = out_row_idx

                    a_ptrs = a_ptr + a_row_idx[:, None] * K + offs_k[None, :].to(tl.int64)
                    w_ptrs = w_e_base + offs_n[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
                    s_ptrs = s_e_base + offs_n[:, None].to(tl.int64) * S_K + offs_sk[None, :].to(tl.int64)

                    acc_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                    for _k0 in tl.range(0, K, BLOCK_K, num_stages=NUM_STAGES):
                        a_tile = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                        w_fp8 = tl.load(w_ptrs).to(tl.bfloat16)
                        sc = _e8m0_to_bf16(tl.load(s_ptrs))
                        w_deq = tl.reshape(
                            tl.reshape(w_fp8, [BLOCK_N, BLOCK_K // 32, 32]) * sc[:, :, None], [BLOCK_N, BLOCK_K]
                        )
                        acc_t = tl.dot(w_deq, tl.trans(a_tile), acc_t)

                        a_ptrs += BLOCK_K
                        w_ptrs += BLOCK_K
                        s_ptrs += BLOCK_K // 32

                    c_ptrs = c_ptr + out_row_idx[:, None] * N + offs_n[None, :].to(tl.int64)
                    tl.store(c_ptrs, tl.trans(acc_t).to(tl.bfloat16), mask=m_mask[:, None])
                    next_tile += NUM_PROGS

            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _persistent_mxfp8_bwd_kernel(
    dy_ptr,
    w_data_ptr,
    w_scales_ptr,
    dx_ptr,
    offs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Backward dgrad ``dX[s_e:e_e, :] = dY[s_e:e_e, :] @ dequant(W[e])`` reading ``[E, N, K]`` directly."""
    pid = tl.program_id(0)
    num_k_tiles: tl.constexpr = K // BLOCK_K
    S_K: tl.constexpr = K // 32
    tile_cursor = 0
    next_tile = pid

    offs_n_blk = tl.arange(0, BLOCK_N)
    offs_k_blk = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // 32)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            expert_end_tile = tile_cursor + num_m_tiles * num_k_tiles

            if next_tile < expert_end_tile:
                e_i64 = tl.full((), e, tl.int64)
                w_e_base = w_data_ptr + e_i64 * (N * K)
                s_e_base = w_scales_ptr + e_i64 * (N * S_K)

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    group_tiles = num_m_tiles * GROUP_SIZE_K
                    group_id = local_tile // group_tiles
                    first_k = group_id * GROUP_SIZE_K
                    group_size_k = tl.minimum(num_k_tiles - first_k, GROUP_SIZE_K)
                    in_group = local_tile - group_id * group_tiles
                    pid_m = in_group // group_size_k
                    pid_k = first_k + (in_group % group_size_k)

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_k = pid_k * BLOCK_K + offs_k_blk
                    m_mask = offs_m < m_len
                    row_idx = (m_start + offs_m).to(tl.int64)

                    dy_ptrs = dy_ptr + row_idx[:, None] * N + offs_n_blk[None, :].to(tl.int64)
                    w_ptrs = w_e_base + offs_n_blk[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
                    s_ptrs = (
                        s_e_base
                        + offs_n_blk[:, None].to(tl.int64) * S_K
                        + (pid_k * (BLOCK_K // 32) + offs_sk)[None, :].to(tl.int64)
                    )

                    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
                    for _n0 in tl.range(0, N, BLOCK_N, num_stages=NUM_STAGES):
                        dy_tile = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0)
                        w_fp8 = tl.load(w_ptrs).to(tl.bfloat16)
                        sc = _e8m0_to_bf16(tl.load(s_ptrs))
                        w_deq = tl.reshape(
                            tl.reshape(w_fp8, [BLOCK_N, BLOCK_K // 32, 32]) * sc[:, :, None], [BLOCK_N, BLOCK_K]
                        )
                        acc = tl.dot(dy_tile, w_deq, acc)

                        dy_ptrs += BLOCK_N
                        w_ptrs += BLOCK_N * K
                        s_ptrs += BLOCK_N * S_K

                    dx_ptrs = dx_ptr + row_idx[:, None] * K + offs_k[None, :].to(tl.int64)
                    tl.store(dx_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None])
                    next_tile += NUM_PROGS

            tile_cursor = expert_end_tile
        m_start = m_end


def _pick_fwd_block_n(out_features: int) -> int:
    return 128 if out_features % 128 == 0 else 64


def _pick_bwd_block_k_and_warps(in_features: int) -> tuple[int, int]:
    """Use ``BLOCK_K=128, num_warps=4`` whenever ``K % 128 == 0`` (2x wider weight/scale bursts, half ``dY``
    re-reads, 0 spills, 2 CTAs/SM on ``sm_120``); fall back to ``BLOCK_K=64, num_warps=8`` for odd 64-multiples."""
    if in_features % 128 == 0:
        return 128, 4
    return 64, 8


@torch.library.custom_op("halo::sm120_frozen_grouped_mm_fwd", mutates_args=())
def _sm120_frozen_grouped_mm_fwd_op(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    quant_format: str,
) -> torch.Tensor:
    num_experts, out_features, data_k = w_data.shape
    in_features = data_k * (2 if quant_format == "nvfp4" else 1)
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    out = torch.empty((total_m, out_features), dtype=mat_a.dtype, device=mat_a.device)
    if total_m == 0:
        return out

    mat_a_c = mat_a.contiguous()
    w_data_c = w_data.contiguous()
    w_scales_c = w_scales.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    use_a_idx = a_idx is not None
    a_idx_c = a_idx.contiguous() if use_a_idx else offs_c

    dev_idx = mat_a.device.index if mat_a.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    # 2 concurrent persistent CTAs per SM: 33-42 KiB SMEM/CTA and <=209 regs @ 4 warps fit 2 CTAs/SM on sm_120.
    num_progs = num_sms * 2
    block_n = _pick_fwd_block_n(out_features)

    if quant_format == "nvfp4":
        assert w_global is not None
        w_global_c = w_global.float().contiguous()
        _persistent_nvfp4_fwd_kernel[(num_progs,)](
            mat_a_c,
            a_idx_c,
            w_data_c,
            w_scales_c,
            w_global_c,
            out,
            offs_c,
            N=out_features,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            USE_A_IDX=use_a_idx,
            BLOCK_M=64,
            BLOCK_N=block_n,
            BLOCK_K=64,
            GROUP_SIZE_N=4,
            NUM_STAGES=3,
            num_warps=4,
            num_stages=3,
        )
    else:
        _persistent_mxfp8_fwd_kernel[(num_progs,)](
            mat_a_c,
            a_idx_c,
            w_data_c,
            w_scales_c,
            out,
            offs_c,
            N=out_features,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            USE_A_IDX=use_a_idx,
            BLOCK_M=64,
            BLOCK_N=block_n,
            BLOCK_K=64,
            GROUP_SIZE_N=4,
            NUM_STAGES=3,
            num_warps=4,
            num_stages=3,
        )
    return out


@_sm120_frozen_grouped_mm_fwd_op.register_fake
def _sm120_frozen_grouped_mm_fwd_fake(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    quant_format: str,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    return torch.empty((total_m, w_data.shape[1]), dtype=mat_a.dtype, device=mat_a.device)


@torch.library.custom_op("halo::sm120_frozen_grouped_mm_bwd", mutates_args=())
def _sm120_frozen_grouped_mm_bwd_op(
    grad_output: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
) -> torch.Tensor:
    num_experts, out_features, data_k = w_data.shape
    in_features = data_k * (2 if quant_format == "nvfp4" else 1)
    total_m = grad_output.shape[0]
    grad_a = torch.empty((total_m, in_features), dtype=grad_output.dtype, device=grad_output.device)
    if total_m == 0:
        return grad_a

    dy_c = grad_output.contiguous()
    w_data_c = w_data.contiguous()
    w_scales_c = w_scales.contiguous()
    offs_c = offs.to(torch.int32).contiguous()

    dev_idx = grad_output.device.index if grad_output.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    # 2 concurrent persistent CTAs per SM: 32-42 KiB SMEM/CTA and <=252 regs @ 4 warps fit 2 CTAs/SM on sm_120.
    num_progs = num_sms * 2
    block_k, num_warps = _pick_bwd_block_k_and_warps(in_features)

    if quant_format == "nvfp4":
        assert w_global is not None
        w_global_c = w_global.float().contiguous()
        _persistent_nvfp4_bwd_kernel[(num_progs,)](
            dy_c,
            w_data_c,
            w_scales_c,
            w_global_c,
            grad_a,
            offs_c,
            N=out_features,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=block_k,
            GROUP_SIZE_K=4,
            NUM_STAGES=3,
            num_warps=num_warps,
            num_stages=3,
        )
    else:
        _persistent_mxfp8_bwd_kernel[(num_progs,)](
            dy_c,
            w_data_c,
            w_scales_c,
            grad_a,
            offs_c,
            N=out_features,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=block_k,
            GROUP_SIZE_K=4,
            NUM_STAGES=3,
            num_warps=num_warps,
            num_stages=3,
        )
    return grad_a


@_sm120_frozen_grouped_mm_bwd_op.register_fake
def _sm120_frozen_grouped_mm_bwd_fake(
    grad_output: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
) -> torch.Tensor:
    in_features = w_data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    return torch.empty((grad_output.shape[0], in_features), dtype=grad_output.dtype, device=grad_output.device)


def sm120_frozen_grouped_mm_fwd(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
    *,
    a_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Blackwell on-the-fly NVFP4/MXFP8 grouped GEMM forward (with optional ``a_idx`` gather)."""
    return torch.ops.halo.sm120_frozen_grouped_mm_fwd(
        mat_a, w_data, w_scales, w_global, offs, a_idx, quant_format
    )


def sm120_frozen_grouped_mm_bwd(
    grad_output: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
) -> torch.Tensor:
    """Fused Blackwell on-the-fly NVFP4/MXFP8 grouped GEMM input gradient (reads ``[E, N, K//2]`` directly)."""
    return torch.ops.halo.sm120_frozen_grouped_mm_bwd(
        grad_output, w_data, w_scales, w_global, offs, quant_format
    )
