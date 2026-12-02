"""Blackwell ``sm_120`` (and ``sm_100+``) persistent fused NVFP4/MXFP8 grouped GEMM kernels.

Two execution engines for :class:`~halo.kernels.lowp.frozen_bank.FrozenExpertBank`:

1. **Stage 2a (Bit-Exact W4A16 / W8A16 Persistent Triton):**
   Reads ``[E, N, K // 2]`` uint8 NVFP4 or ``[E, N, K]`` e4m3 MXFP8 directly with Blackwell PTX 9.2
   ``cvt.rn.bf16x2.e2m1x2`` in-register decode, bit-exact BF16 weight parity (0 diffs vs HF
   ``Inkling2LoopDequantizeExperts`` and Halo ``dequantize_bank_triton``), zero extra VRAM, zero D2H syncs.

2. **Stage 2b (Native Blackwell ``sm_120`` W4A4 ``MmaMXF4NVF4Op`` via ``quack`` + Fused Triton Quantizer):**
   - Single-launch zero-sync Triton kernel (``_quantize_varlen_nvfp4_kernel``) fuses optional ``A_idx`` token gather,
     per-expert ``global_scale`` normalization, Blackwell PTX 9.2 ``cvt.rn.satfinite.e2m1x2.f32`` (RN in forward,
     exact unbiased Philox stochastic rounding in backward), and direct ``(1, rm, rk, 32, 4, 4)`` blocked-SF packing.
   - Dispatches directly into ``quack.gemm_interface.gemm`` native ``MmaMXF4NVF4Op`` FP4 Tensor Cores (``554 / 467 TFLOPS``
     at 4x, ``0.324 / 0.200 ms`` at 1x).
   - Backward ``dX = dY @ W`` lazily builds chunked transposed ``W_T`` NVFP4 banks (guarded by free VRAM headroom
     ``HALO_NVFP4_W4A4_MIN_FREE_GIB``, default ``18.0 GiB``) and falls back cleanly to zero-VRAM W4A16 Triton when tight.
   - Controlled by ``HALO_NVFP4_W4A4`` (or alias ``HALO_SM120_W4A4``): ``bwd_only`` (default: bit-exact
     W4A16 fwd + SR W4A4 bwd), ``full`` (W4A4 fwd RN + SR W4A4 bwd), ``fwd_only``, or ``off`` / ``0``.
"""

from __future__ import annotations

import functools
import os
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_BLOCK_ALIGN = 64
_W4A4_OUT_ALIGN = 128
_W4A4_IN_ALIGN = 64

# Weakref-finalized per-bank W4A4 caches keyed by id(bank.data) so frozen dataclasses stay immutable.
_W4A4_FWD_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_W4A4_BWD_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = {}
_SR_SEED_COUNTERS: dict[int, torch.Tensor] = {}


@functools.lru_cache(maxsize=8)
def _device_sm_info(device_index: int) -> tuple[int, int, int]:
    """Cached ``(major, minor, sm_count)`` for CUDA ``device_index``."""
    props = torch.cuda.get_device_properties(device_index)
    return props.major, props.minor, props.multi_processor_count


@functools.lru_cache(maxsize=1)
def _has_quack_nvfp4() -> bool:
    """Whether ``quack`` blockscaled NVFP4 ``gemm`` is importable."""
    try:
        import quack.gemm_interface  # noqa: F401
        from quack.blockscaled.operand import BlockScaledOperand, NVFP4  # noqa: F401
        from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig  # noqa: F401
    except Exception:
        return False
    return True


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


def _w4a4_mode() -> str:
    raw = os.environ.get("HALO_NVFP4_W4A4", os.environ.get("HALO_SM120_W4A4", "bwd_only")).strip().lower()
    if raw in ("0", "false", "off", "no", "none"):
        return "off"
    if raw in ("1", "true", "full", "both"):
        return "full"
    if raw in ("fwd", "fwd_only", "forward"):
        return "fwd"
    if raw in ("bwd", "bwd_only", "backward"):
        return "bwd"
    return "off"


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


def supports_sm120_w4a4_fwd(
    mat_a: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    out_features: int,
    in_features: int,
) -> bool:
    """Whether native Blackwell ``MmaMXF4NVF4Op`` W4A4 handles this NVFP4 forward call."""
    if _w4a4_mode() not in ("full", "fwd"):
        return False
    if quant_format != "nvfp4" or not _has_quack_nvfp4():
        return False
    if out_features % _W4A4_OUT_ALIGN != 0 or in_features % _W4A4_IN_ALIGN != 0:
        return False
    return supports_sm120_frozen_grouped_mm(mat_a, offs, quant_format, out_features, in_features)


def supports_sm120_w4a4_bwd(
    grad_output: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    out_features: int,
    in_features: int,
) -> bool:
    """Whether native Blackwell ``MmaMXF4NVF4Op`` W4A4 SR handles this NVFP4 backward dgrad call."""
    if _w4a4_mode() not in ("full", "bwd"):
        return False
    if quant_format != "nvfp4" or not _has_quack_nvfp4():
        return False
    # Backward contracts over out_features (K_bwd) and produces in_features (N_bwd).
    if in_features % _W4A4_OUT_ALIGN != 0 or out_features % _W4A4_IN_ALIGN != 0:
        return False
    return supports_sm120_frozen_grouped_mm(grad_output, offs, quant_format, out_features, in_features)


# ---------------------------------------------------------------------------
# Hardware PTX 9.2 NVFP4 encode / decode & exact unbiased stochastic rounding
# ---------------------------------------------------------------------------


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
def _pack_e2m1x2_rn(lo_f32, hi_f32):
    """Blackwell PTX 9.2 hardware RN pack: (lo_f32 -> low nibble [3:0], hi_f32 -> high nibble [7:4])."""
    packed_u32 = tl.inline_asm_elementwise(
        asm="""{
            .reg .b8 out_b8;
            cvt.rn.satfinite.e2m1x2.f32 out_b8, $2, $1;
            cvt.u32.u8 $0, out_b8;
        }""",
        constraints="=r,f,f",
        args=[lo_f32, hi_f32],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return packed_u32.to(tl.uint8)


@triton.jit
def _sr_e2m1_f32(x, rand_u):
    """Exact unbiased stochastic rounding onto E2M1 grid ``{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}``."""
    ax = tl.abs(x)
    step = tl.where(ax < 2.0, 0.5, tl.where(ax < 4.0, 1.0, 2.0))
    lo = tl.floor(ax / step) * step
    prob = (ax - lo) / step
    q_mag = tl.where(ax >= 6.0, 6.0, tl.where(rand_u < prob, lo + step, lo))
    return tl.where(x < 0.0, -q_mag, q_mag)


@triton.jit
def _e8m0_to_bf16(code_u8):
    """Exact E8M0 uint8 -> bf16 power-of-two scale (both share exponent bias 127; 0 -> 2^-127, 255 -> NaN)."""
    c16 = code_u8.to(tl.uint16)
    bits = tl.where(c16 == 0, 0x0040, tl.where(c16 == 255, 0x7FC0, c16 << 7))
    return bits.to(tl.bfloat16, bitcast=True)


# ---------------------------------------------------------------------------
# Stage 2b Fused NVFP4 Quantizers (Direct sm_120 Blocked-SF Writer)
# ---------------------------------------------------------------------------


@triton.jit
def _quantize_varlen_nvfp4_kernel(
    a_ptr,
    a_idx_ptr,
    g_ratio_ptr,
    pts_a_ptr,
    qa_ptr,
    sfa_ptr,
    offs_ptr,
    sr_seed_ptr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    USE_A_IDX: tl.constexpr,
    USE_G_RATIO: tl.constexpr,
    USE_SR: tl.constexpr,
):
    """Single-launch zero-sync varlen_m NVFP4 quantizer + direct ``sm_120`` ``(1, rm, rk, 32, 4, 4)`` blocked-SF writer."""
    pid = tl.program_id(0)
    RK: tl.constexpr = K // 64
    K_HALF: tl.constexpr = K // 2
    tile_cursor = 0
    next_tile = pid

    inv_pts_a = 1.0 / tl.load(pts_a_ptr).to(tl.float32)
    sr_seed = tl.load(sr_seed_ptr) if USE_SR else 0

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, 32)
            expert_end_tile = tile_cursor + num_m_tiles * RK
            if next_tile < expert_end_tile:
                g_ratio = tl.load(g_ratio_ptr + e).to(tl.float32) if USE_G_RATIO else 1.0
                base_rm = (m_start // 128) + e

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    pid_m = local_tile // RK
                    rk_idx = local_tile % RK

                    r_local = pid_m * 32 + offs_r32
                    m_mask = r_local < m_len
                    out_row = (m_start + r_local).to(tl.int64)
                    if USE_A_IDX:
                        src_row = tl.load(a_idx_ptr + out_row, mask=m_mask, other=0).to(tl.int64)
                    else:
                        src_row = out_row

                    a_ptrs = a_ptr + src_row[:, None] * K + (rk_idx * 64 + offs_k64)[None, :].to(tl.int64)
                    x = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                    if USE_G_RATIO:
                        x = x * g_ratio

                    x_blk = tl.reshape(x, [32, 4, 16])
                    amax = tl.max(tl.abs(x_blk), axis=2)
                    sc_raw = amax * (inv_pts_a / 6.0)
                    sc_clamped = tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
                    sc_fp8 = sc_clamped.to(tl.float8e4nv)
                    inv_sc = inv_pts_a / sc_fp8.to(tl.float32)
                    x_scaled = x_blk * inv_sc[:, :, None]

                    if USE_SR:
                        elem_id = ((m_start + r_local)[:, None] * K + (rk_idx * 64 + offs_k64)[None, :]).to(tl.int32)
                        u = tl.rand(sr_seed, elem_id)
                        x_scaled = _sr_e2m1_f32(tl.reshape(x_scaled, [32, 64]), u)
                    else:
                        x_scaled = tl.reshape(x_scaled, [32, 64])

                    x_pairs = tl.reshape(x_scaled, [32, 32, 2])
                    lo, hi = tl.split(x_pairs)
                    q_u8 = _pack_e2m1x2_rn(lo, hi)

                    qa_ptrs = qa_ptr + out_row[:, None] * K_HALF + (rk_idx * 32 + offs_k32)[None, :].to(tl.int64)
                    tl.store(qa_ptrs, q_u8, mask=m_mask[:, None])

                    rm_idx = (base_rm + (pid_m // 4)).to(tl.int64)
                    r4 = (pid_m % 4).to(tl.int64)
                    sf_base = (rm_idx * RK + rk_idx) * 512 + r4 * 4
                    sf_ptrs = sfa_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
                    sc_out = tl.where(m_mask[:, None], sc_fp8, tl.zeros((32, 4), dtype=tl.float8e4nv))
                    tl.store(sf_ptrs, sc_out)

                    next_tile += NUM_PROGS
            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _quantize_3d_nvfp4_blocked_kernel(
    x_ptr,
    g_ptr,
    q_ptr,
    sf_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
):
    """Quantize ``[C, M, K]`` bf16 directly into NVFP4 packed bytes + ``sm_120`` ``(C, M//128, K//64, 32, 4, 4)`` SF."""
    e = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    rk_idx = tl.program_id(2).to(tl.int64)

    RM: tl.constexpr = M // 128
    RK: tl.constexpr = K // 64
    K_HALF: tl.constexpr = K // 2

    inv_g = 1.0 / tl.load(g_ptr + e).to(tl.float32)

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)

    rows = (pid_m * 32 + offs_r32).to(tl.int64)
    x_ptrs = x_ptr + (e * M + rows[:, None]) * K + (rk_idx * 64 + offs_k64)[None, :].to(tl.int64)
    x = tl.load(x_ptrs).to(tl.float32)

    x_blk = tl.reshape(x, [32, 4, 16])
    amax = tl.max(tl.abs(x_blk), axis=2)
    sc_raw = amax * (inv_g / 6.0)
    sc_clamped = tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
    sc_fp8 = sc_clamped.to(tl.float8e4nv)
    inv_sc = inv_g / sc_fp8.to(tl.float32)
    x_scaled = tl.reshape(x_blk * inv_sc[:, :, None], [32, 32, 2])
    lo, hi = tl.split(x_scaled)
    q_u8 = _pack_e2m1x2_rn(lo, hi)

    q_ptrs = q_ptr + (e * M + rows[:, None]) * K_HALF + (rk_idx * 32 + offs_k32)[None, :].to(tl.int64)
    tl.store(q_ptrs, q_u8)

    rm_idx = (pid_m // 4).to(tl.int64)
    r4 = (pid_m % 4).to(tl.int64)
    sf_base = ((e * RM + rm_idx) * RK + rk_idx) * 512 + r4 * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
    tl.store(sf_ptrs, sc_fp8)


# ---------------------------------------------------------------------------
# Stage 2a Bit-Exact Persistent W4A16 / W8A16 Triton Kernels
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Stage 2b W4A4 Bank Cache Builders (Weakref-Finalized, VRAM-Headroom Guarded)
# ---------------------------------------------------------------------------


def get_or_build_w4a4_fwd_cache(
    w_data: torch.Tensor, w_scales: torch.Tensor, w_global: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(sfb_blocked, g_max, g_ratio)`` for an NVFP4 bank, building lazily once outside stream capture."""
    key = id(w_data)
    cached = _W4A4_FWD_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

    with torch.no_grad():
        sfb_blocked = pack_scale_2d_to_blocked_contig(w_scales.contiguous())
        g_f32 = w_global.float().contiguous()
        g_max = g_f32.max().clamp(min=1e-12).reshape(1).contiguous()
        g_ratio = (g_f32 / g_max).contiguous()
    entry = (sfb_blocked, g_max, g_ratio)
    _W4A4_FWD_CACHE[key] = entry
    weakref.finalize(w_data, _W4A4_FWD_CACHE.pop, key, None)
    return entry


def get_or_build_w4a4_bwd_cache(
    bank,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio)`` for W4A4 backward ``dX = dY @ W``.

    Built lazily once outside stream capture if allocating ``W_T`` preserves at least
    ``HALO_NVFP4_W4A4_MIN_FREE_GIB`` (default ``18.0 GiB``) of free GPU memory; otherwise returns ``None`` so
    backward cleanly falls back to zero-VRAM W4A16 Triton.
    """
    key = id(bank.data)
    if key in _W4A4_BWD_CACHE:
        return _W4A4_BWD_CACHE[key]
    if torch.cuda.is_current_stream_capturing():
        return None

    device = bank.data.device
    num_experts = bank.num_experts
    out_features = bank.out_features
    in_features = bank.in_features
    needed_bytes = num_experts * in_features * (out_features // 2 + out_features // 16)
    min_free_gib = float(os.environ.get("HALO_NVFP4_W4A4_MIN_FREE_GIB", "18.0"))
    min_free_bytes = int(min_free_gib * (1024**3))
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes - needed_bytes < min_free_bytes:
        _W4A4_BWD_CACHE[key] = None
        weakref.finalize(bank.data, _W4A4_BWD_CACHE.pop, key, None)
        return None

    with torch.no_grad():
        wt_data = torch.empty((num_experts, in_features, out_features // 2), dtype=torch.uint8, device=device)
        sfb_t = torch.empty(
            (num_experts, in_features // 128, out_features // 64, 32, 4, 4),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        wt_g_all = torch.empty((num_experts,), dtype=torch.float32, device=device)
        chunk = 16
        for lo in range(0, num_experts, chunk):
            hi = min(lo + chunk, num_experts)
            c = hi - lo
            w_bf16 = bank.dequantize_linear(lo, hi)
            wt_bf16 = w_bf16.transpose(1, 2).contiguous()
            del w_bf16
            g_c = (wt_bf16.abs().amax(dim=(1, 2)).float() / (448.0 * 6.0)).clamp(min=1e-12)
            wt_g_all[lo:hi] = g_c
            _quantize_3d_nvfp4_blocked_kernel[(c, in_features // 32, out_features // 64)](
                wt_bf16,
                g_c,
                wt_data[lo:hi],
                sfb_t[lo:hi],
                M=in_features,
                K=out_features,
                num_warps=4,
                num_stages=2,
            )
            del wt_bf16
        wt_g_max = wt_g_all.max().clamp(min=1e-12).reshape(1).contiguous()
        wt_g_ratio = (wt_g_all / wt_g_max).contiguous()
    entry = (wt_data, sfb_t, wt_g_max, wt_g_ratio)
    _W4A4_BWD_CACHE[key] = entry
    weakref.finalize(bank.data, _W4A4_BWD_CACHE.pop, key, None)
    return entry


def _get_sr_seed_counter(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    counter = _SR_SEED_COUNTERS.get(idx)
    if counter is None:
        counter = torch.tensor([1], dtype=torch.int32, device=device)
        _SR_SEED_COUNTERS[idx] = counter
    return counter


# ---------------------------------------------------------------------------
# Custom Ops (torch.compile & CUDA-Graph Safe)
# ---------------------------------------------------------------------------


def _pick_fwd_block_n(out_features: int) -> int:
    return 128 if out_features % 128 == 0 else 64


def _pick_bwd_block_k_and_warps(in_features: int) -> tuple[int, int]:
    """Use ``BLOCK_K=128, num_warps=4`` whenever ``K % 128 == 0`` (2x wider weight/scale bursts, half ``dY``
    re-reads, 0 spills, 2 CTAs/SM on ``sm_120``); fall back to ``BLOCK_K=64, num_warps=8`` for odd 64-multiples."""
    if in_features % 128 == 0:
        return 128, 4
    return 64, 8


@torch.library.custom_op("halo::sm120_w4a4_grouped_mm_fwd", mutates_args=())
def _sm120_w4a4_grouped_mm_fwd_op(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
) -> torch.Tensor:
    import quack.gemm_interface as gi
    from quack.blockscaled.operand import BlockScaledOperand, NVFP4

    num_experts, out_features, half_k = w_data.shape
    in_features = half_k * 2
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    if total_m == 0:
        return torch.empty((0, out_features), dtype=mat_a.dtype, device=mat_a.device)

    mat_a_c = mat_a.contiguous()
    w_data_c = w_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))
    use_a_idx = a_idx is not None
    a_idx_c = a_idx.contiguous() if use_a_idx else offs_c

    dev_idx = mat_a.device.index if mat_a.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4

    pts_a = (mat_a_c.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-12).reshape(1)
    qa_u8 = torch.empty((total_m, half_k), dtype=torch.uint8, device=mat_a.device)
    total_padded_rm = (total_m + 127) // 128 + (num_experts - 1)
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, in_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=mat_a.device,
    )
    _quantize_varlen_nvfp4_kernel[(num_progs,)](
        mat_a_c,
        a_idx_c,
        g_ratio,
        pts_a,
        qa_u8,
        sfa_blocked,
        offs_c,
        offs_c,
        K=in_features,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=num_progs,
        USE_A_IDX=use_a_idx,
        USE_G_RATIO=True,
        USE_SR=False,
        num_warps=4,
        num_stages=2,
    )

    op_a = BlockScaledOperand(
        qdata=qa_u8.view(NVFP4.qdata_dtype),
        scale=sfa_blocked,
        format=NVFP4,
        per_tensor_scale=pts_a,
        orig_dtype=mat_a_c.dtype,
        quant_dim=-1,
    )
    op_b = BlockScaledOperand(
        qdata=w_data_c.view(NVFP4.qdata_dtype),
        scale=sfb_blocked,
        format=NVFP4,
        per_tensor_scale=g_max,
        orig_dtype=mat_a_c.dtype,
        quant_dim=-1,
    ).mT
    return gi.gemm(
        op_a,
        op_b,
        cu_seqlens_m=cu_seqlens_m,
        out_dtype=mat_a_c.dtype,
        tuned=True,
    )


@_sm120_w4a4_grouped_mm_fwd_op.register_fake
def _sm120_w4a4_grouped_mm_fwd_fake(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    return torch.empty((total_m, w_data.shape[1]), dtype=mat_a.dtype, device=mat_a.device)


@torch.library.custom_op("halo::sm120_w4a4_grouped_mm_bwd", mutates_args=())
def _sm120_w4a4_grouped_mm_bwd_op(
    grad_output: torch.Tensor,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    import quack.gemm_interface as gi
    from quack.blockscaled.operand import BlockScaledOperand, NVFP4

    num_experts, in_features, half_n = wt_data.shape
    out_features = half_n * 2
    total_m = grad_output.shape[0]
    if total_m == 0:
        return torch.empty((0, in_features), dtype=grad_output.dtype, device=grad_output.device)

    dy_c = grad_output.contiguous()
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = grad_output.device.index if grad_output.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4

    seed_counter = _get_sr_seed_counter(grad_output.device)
    seed_counter.add_(1)

    pts_dy = (dy_c.abs().amax().float() / (448.0 * 6.0)).clamp(min=1e-12).reshape(1)
    qdy_u8 = torch.empty((total_m, half_n), dtype=torch.uint8, device=grad_output.device)
    total_padded_rm = (total_m + 127) // 128 + (num_experts - 1)
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=grad_output.device,
    )
    _quantize_varlen_nvfp4_kernel[(num_progs,)](
        dy_c,
        offs_c,
        wt_g_ratio,
        pts_dy,
        qdy_u8,
        sfa_blocked,
        offs_c,
        seed_counter,
        K=out_features,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=num_progs,
        USE_A_IDX=False,
        USE_G_RATIO=True,
        USE_SR=True,
        num_warps=4,
        num_stages=2,
    )

    op_a = BlockScaledOperand(
        qdata=qdy_u8.view(NVFP4.qdata_dtype),
        scale=sfa_blocked,
        format=NVFP4,
        per_tensor_scale=pts_dy,
        orig_dtype=dy_c.dtype,
        quant_dim=-1,
    )
    op_b = BlockScaledOperand(
        qdata=wt_data_c.view(NVFP4.qdata_dtype),
        scale=sfb_t_blocked,
        format=NVFP4,
        per_tensor_scale=wt_g_max,
        orig_dtype=dy_c.dtype,
        quant_dim=-1,
    ).mT
    return gi.gemm(
        op_a,
        op_b,
        cu_seqlens_m=cu_seqlens_m,
        out_dtype=dy_c.dtype,
        tuned=True,
    )


@_sm120_w4a4_grouped_mm_bwd_op.register_fake
def _sm120_w4a4_grouped_mm_bwd_fake(
    grad_output: torch.Tensor,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((grad_output.shape[0], wt_data.shape[1]), dtype=grad_output.dtype, device=grad_output.device)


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
    """Fused Blackwell NVFP4/MXFP8 grouped GEMM forward (W4A4 ``MmaMXF4NVF4Op`` or bit-exact W4A16/W8A16)."""
    if (
        w_global is not None
        and supports_sm120_w4a4_fwd(mat_a, offs, quant_format, w_data.shape[1], w_data.shape[2] * 2)
    ):
        cached = get_or_build_w4a4_fwd_cache(w_data, w_scales, w_global)
        if cached is not None:
            sfb_blocked, g_max, g_ratio = cached
            return torch.ops.halo.sm120_w4a4_grouped_mm_fwd(
                mat_a, w_data, sfb_blocked, g_max, g_ratio, offs, a_idx
            )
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
    *,
    bank=None,
) -> torch.Tensor:
    """Fused Blackwell NVFP4/MXFP8 grouped GEMM dgrad (SR W4A4 ``MmaMXF4NVF4Op`` or bit-exact W4A16/W8A16)."""
    if (
        bank is not None
        and supports_sm120_w4a4_bwd(grad_output, offs, quant_format, w_data.shape[1], w_data.shape[2] * 2)
    ):
        cached = get_or_build_w4a4_bwd_cache(bank)
        if cached is not None:
            wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio = cached
            return torch.ops.halo.sm120_w4a4_grouped_mm_bwd(
                grad_output, wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio, offs
            )
    return torch.ops.halo.sm120_frozen_grouped_mm_bwd(
        grad_output, w_data, w_scales, w_global, offs, quant_format
    )
