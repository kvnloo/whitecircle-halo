"""SM120 dense NVFP4/MXFP8 quantizers and frozen linear/``lm_head`` GEMM helpers via ``quack``.

Provides single-pass zero-memset 2D blocked quantizers (4/6 forward, unbiased Philox-SR backward,
and MXFP8) plus cached frozen weight pairs for dense attention base projections and ``lm_head``.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from halo.env import env_int, env_str
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _device_sm_info,
    _e4m3_sr_nonneg,
    _launch_absmax_i32,
    _pack_e2m1x2,
    _quantize_nvfp4_46_tile,
    _sr_e2m1_f32,
)

try:
    import quack.gemm as _quack_gemm
    import quack.gemm_interface as _quack_gi
    from quack.blockscaled.operand import (
        MXFP8_E4M3 as _QUACK_MXFP8_E4M3,
    )
    from quack.blockscaled.operand import (
        NVFP4 as _QUACK_NVFP4,
    )
    from quack.blockscaled.operand import (
        BlockScaledOperand as _QuackBlockScaledOperand,
    )

    _HAS_QUACK_BLOCKSCALED = True
except Exception:
    _quack_gemm = None
    _quack_gi = None
    _QUACK_MXFP8_E4M3 = None
    _QUACK_NVFP4 = None
    _QuackBlockScaledOperand = None
    _HAS_QUACK_BLOCKSCALED = False

_VALID_MODES = ("off", "mxfp8", "nvfp4", "mxfp8_fwd_nvfp4_bwd", "nvfp4_fwd_mxfp8_bwd")
_DENSE_LOWP_MIN_FREE_VRAM_BYTES = 4 * (1024**3)
_LM_HEAD_CHUNK_ROWS = 1024
_LM_HEAD_LARGE_CHUNK_ROWS = 2048
_LM_HEAD_LARGE_CHUNK_MIN_FREE_VRAM_BYTES = 6 * (1024**3)
_LM_HEAD_PAD_OUT_MULTIPLE = 64

_dense_lowp_weight_cache: dict[tuple[int, str, int], tuple[tuple, DenseLowpWeightPair]] = {}
_dense_sr_seed_counters: dict[tuple[str, int], torch.Tensor] = {}


def _next_sr_seed_counter(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    key = (device.type, idx)
    counter = _dense_sr_seed_counters.get(key)
    if counter is None:
        counter = torch.tensor([1], dtype=torch.int32, device=device)
        _dense_sr_seed_counters[key] = counter
    else:
        counter.add_(1)
    return counter


def dense_lowp_mode() -> str:
    mode = env_str("HALO_DENSE_LOWP_MODE", "off").strip().lower()
    return mode if mode in _VALID_MODES else "off"


def dense_lowp_min_tokens() -> int:
    return env_int("HALO_DENSE_LOWP_MIN_TOKENS", 4096)


def lm_head_lowp_mode() -> str:
    mode = env_str("HALO_LM_HEAD_LOWP_MODE", "mxfp8").strip().lower()
    return mode if mode in _VALID_MODES else "off"


def lm_head_lowp_min_tokens() -> int:
    return env_int("HALO_LM_HEAD_LOWP_MIN_TOKENS", 1024)


@dataclass(frozen=True)
class ColfaxDenseConfig:
    """Optional explicit SM120 ``quack.gemm.gemm`` schedule (e.g., Colfax STATIC g=188 / swizzle)."""

    tile_m: int = 128
    tile_n: int = 128
    pingpong: bool = True
    persistent: bool = True
    is_dynamic_persistent: bool = True
    max_swizzle_size: int = 8


@dataclass(frozen=True)
class DenseLowpWeightPair:
    """Cached pre-quantized frozen weight operands for forward (``[N, K]``) and backward (``[K, N]``)."""

    mode: str
    fwd_fmt: str
    bwd_fmt: str
    n_out: int
    k_in: int
    op_w_fwd: Any
    op_wt_bwd: Any
    n_pad: int = 0


# ---------------------------------------------------------------------------
# 1. Single-Pass Zero-Memset 2D SM120 Blocked Quantizers (STACK:0 LOCAL:0)
# ---------------------------------------------------------------------------


@triton.jit
def _e8m0_rceil_scale_and_inv(amax_f32):
    """Exact MXFP8 power-of-two E8M0 scale ``2^(code - 127) >= amax / 448`` and its reciprocal."""
    scaled = amax_f32 * (1.0 / 448.0)
    is_zero = scaled <= 0.0
    bits = scaled.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    has_mant = (bits & 0x7FFFFF) != 0
    code = tl.where(is_zero, 0, tl.minimum(tl.maximum(exp + tl.where(has_mant, 1, 0), 1), 254))
    safe_code = tl.where(is_zero, 127, code)
    inv_scale = tl.where(is_zero, 0.0, ((254 - safe_code) << 23).to(tl.float32, bitcast=True))
    return code.to(tl.uint8), inv_scale


@triton.jit(do_not_specialize=["M", "K", "K_PAD", "RM", "RK", "stride_xm", "stride_xk"])
def _quantize_2d_mxfp8_blocked_kernel(
    x_ptr,
    q_ptr,
    sf_ptr,
    M,
    K,
    K_PAD,
    RM,
    RK,
    stride_xm,
    stride_xk,
    CONTIG_K: tl.constexpr = False,
    ALIGNED_XM: tl.constexpr = False,
    ALIGNED_K8: tl.constexpr = False,
):
    """Single-pass 2D BF16 -> MXFP8 E4M3 + ``sm_120`` ``(RM, RK, 32, 4, 4)`` E8M0 blocked SF writer."""
    pid_m = tl.program_id(0).to(tl.int64)
    rk_idx = tl.program_id(1).to(tl.int64)
    rm_idx = pid_m // 4
    r4_idx = pid_m % 4

    offs_r32 = tl.arange(0, 32).to(tl.int64)
    offs_k128 = tl.arange(0, 128)
    offs_k4 = tl.arange(0, 4).to(tl.int64)

    rows = pid_m * 32 + offs_r32
    cols = rk_idx * 128 + offs_k128.to(tl.int64)
    m_mask = rows < M.to(tl.int64)
    k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_K8 else K.to(tl.int64)
    k_mask = cols < k_lim

    if CONTIG_K:
        sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_XM else stride_xm.to(tl.int64)
        x_ptrs = x_ptr + rows[:, None] * sxm + (rk_idx * 128) + offs_k128[None, :]
    else:
        x_ptrs = x_ptr + rows[:, None] * stride_xm.to(tl.int64) + cols[None, :] * stride_xk.to(tl.int64)
    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

    x_blk = tl.reshape(x_f32, [32, 4, 32])
    amax = tl.max(tl.abs(x_blk), axis=2)
    code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
    q_f32 = tl.reshape(x_blk * inv_scale[:, :, None], [32, 128])
    q_fp8 = tl.minimum(tl.maximum(q_f32, -448.0), 448.0).to(tl.float8e4nv)

    k_pad_aligned = RK.to(tl.int64) * 128
    q_ptrs = q_ptr + rows[:, None] * k_pad_aligned + (rk_idx * 128) + offs_k128[None, :]
    tl.store(q_ptrs, q_fp8, mask=m_mask[:, None])

    sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4_idx * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None] * 16 + offs_k4[None, :]
    sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
    tl.store(sf_ptrs, sc_out)


@triton.jit(do_not_specialize=["M", "K", "K_HALF_PAD", "RM", "RK", "stride_xm", "stride_xk"])
def _quantize_2d_nvfp4_fwd_blocked_kernel(
    x_ptr,
    amax_i32_ptr,
    pts_out_ptr,
    q_ptr,
    sf_ptr,
    M,
    K,
    K_HALF_PAD,
    RM,
    RK,
    stride_xm,
    stride_xk,
    SCALE_MODE: tl.constexpr,
    USE_PTX: tl.constexpr = True,
):
    """Single-pass 2D BF16 -> 4/6 NVFP4 + ``sm_120`` ``(RM, RK, 32, 4, 4)`` E4M3 blocked SF writer."""
    pid_m = tl.program_id(0)
    rk_idx = tl.program_id(1).to(tl.int64)
    rm_idx = (pid_m // 4).to(tl.int64)
    r4_idx = (pid_m % 4).to(tl.int64)

    amax_global = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    # 4/6 candidate scales at amax_y / 4.0 require PTS_DIV = 4.0 headroom so E4M3 never clamps at 448.0.
    pts = tl.maximum(amax_global * (1.00001 / (448.0 * 4.0)), 1e-12)
    if pid_m == 0 and rk_idx == 0:
        tl.store(pts_out_ptr, pts)
    inv_pts = 1.0 / pts

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)

    rows = (pid_m * 32 + offs_r32).to(tl.int64)
    cols = rk_idx * 64 + offs_k64.to(tl.int64)
    m_mask = rows < M.to(tl.int64)
    k_mask = cols < K.to(tl.int64)

    x_ptrs = x_ptr + rows[:, None] * stride_xm.to(tl.int64) + cols[None, :] * stride_xk.to(tl.int64)
    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

    y_blk = tl.reshape(x_f32, [32, 4, 16]) * inv_pts
    amax_y = tl.max(tl.abs(y_blk), axis=2)
    q_u8, sc_fp8 = _quantize_nvfp4_46_tile(y_blk, amax_y, SCALE_MODE, USE_PTX)

    q_ptrs = q_ptr + rows[:, None] * K_HALF_PAD.to(tl.int64) + (rk_idx * 32 + offs_k32.to(tl.int64))[None, :]
    tl.store(q_ptrs, q_u8, mask=m_mask[:, None])

    sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4_idx * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
    zero_fp8 = tl.zeros((32, 4), dtype=tl.float32).to(tl.float8e4nv)
    tl.store(sf_ptrs, tl.where(m_mask[:, None], sc_fp8, zero_fp8))


@triton.jit(do_not_specialize=["M", "K", "K_HALF_PAD", "RM", "RK", "stride_xm", "stride_xk"])
def _quantize_2d_nvfp4_bwd_sr_blocked_kernel(
    x_ptr,
    amax_i32_ptr,
    pts_out_ptr,
    sr_seed_ptr,
    q_ptr,
    sf_ptr,
    M,
    K,
    K_HALF_PAD,
    RM,
    RK,
    stride_xm,
    stride_xk,
    USE_PTX: tl.constexpr = True,
):
    """Single-pass 2D BF16 -> unbiased Philox-SR NVFP4 + ``sm_120`` ``(RM, RK, 32, 4, 4)`` E4M3 SF writer."""
    pid_m = tl.program_id(0)
    rk_idx = tl.program_id(1).to(tl.int64)
    rm_idx = (pid_m // 4).to(tl.int64)
    r4_idx = (pid_m % 4).to(tl.int64)

    amax_global = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    pts = tl.maximum(amax_global * (1.00001 / (448.0 * 6.0)), 1e-12)
    if pid_m == 0 and rk_idx == 0:
        tl.store(pts_out_ptr, pts)
    inv_pts = 1.0 / pts
    sr_seed = tl.load(sr_seed_ptr)

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)

    rows = (pid_m * 32 + offs_r32).to(tl.int64)
    cols = rk_idx * 64 + offs_k64.to(tl.int64)
    m_mask = rows < M.to(tl.int64)
    k_mask = cols < K.to(tl.int64)

    x_ptrs = x_ptr + rows[:, None] * stride_xm.to(tl.int64) + cols[None, :] * stride_xk.to(tl.int64)
    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

    y_blk = tl.reshape(x_f32, [32, 4, 16]) * inv_pts
    amax_y = tl.max(tl.abs(y_blk), axis=2)

    # Exact unclipped Philox-SR on E2M1 nibbles + independent Philox-SR on E4M3 block scales -> E[q(x)] == x.
    sc_f32 = tl.minimum(amax_y * (1.0 / 6.0), 448.0)
    inv_sc = tl.where(sc_f32 > 1e-30, 1.0 / sc_f32, 0.0)
    x_scaled = tl.reshape(y_blk * inv_sc[:, :, None], [32, 64])

    elem_id = (rows[:, None] * (RK.to(tl.int64) * 64) + cols[None, :]).to(tl.int32)
    u_val = tl.rand(sr_seed, elem_id)
    x_sr = _sr_e2m1_f32(x_scaled, u_val)
    lo, hi = tl.split(tl.reshape(x_sr, [32, 32, 2]))
    q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)

    sf_seed = sr_seed ^ 0x5E3779B9
    sf_id = (rows[:, None] * (RK.to(tl.int64) * 4) + (rk_idx * 4 + offs_k4.to(tl.int64))[None, :]).to(tl.int32)
    u_sf = tl.rand(sf_seed, sf_id)
    sc_fp8 = _e4m3_sr_nonneg(sc_f32, u_sf)

    q_ptrs = q_ptr + rows[:, None] * K_HALF_PAD.to(tl.int64) + (rk_idx * 32 + offs_k32.to(tl.int64))[None, :]
    tl.store(q_ptrs, q_u8, mask=m_mask[:, None])

    sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4_idx * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
    zero_fp8 = tl.zeros((32, 4), dtype=tl.float32).to(tl.float8e4nv)
    tl.store(sf_ptrs, tl.where(m_mask[:, None], sc_fp8, zero_fp8))


# ---------------------------------------------------------------------------
# 2. Python Wrappers & Cached Frozen Weight Banks
# ---------------------------------------------------------------------------


def quantize_2d_mxfp8_blocked(x: torch.Tensor):
    """Quantize 2D ``[M, K]`` tensor into a ``quack`` ``BlockScaledOperand(MXFP8_E4M3)`` in 1 launch."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for quantize_2d_mxfp8_blocked")
    m_rows, k_cols = x.shape
    rm = (m_rows + 127) // 128
    rk = (k_cols + 127) // 128
    k_pad = rk * 128
    q = torch.empty((m_rows, k_pad), device=x.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x.device, dtype=torch.uint8)
    contig_k = x.stride(1) == 1
    aligned_xm = contig_k and (x.data_ptr() % 16 == 0) and (x.stride(0) % 8 == 0)
    aligned_k8 = (k_cols % 8) == 0
    _quantize_2d_mxfp8_blocked_kernel[(rm * 4, rk)](
        x,
        q,
        sf,
        m_rows,
        k_cols,
        k_pad,
        rm,
        rk,
        x.stride(0),
        x.stride(1),
        CONTIG_K=contig_k,
        ALIGNED_XM=aligned_xm,
        ALIGNED_K8=aligned_k8,
        num_warps=4,
    )
    return _QuackBlockScaledOperand(q, sf.view(torch.float8_e8m0fnu), _QUACK_MXFP8_E4M3)


def quantize_2d_nvfp4_fwd_blocked(x: torch.Tensor, *, scale_mode: int = 1):
    """Quantize 2D ``[M, K]`` tensor into a ``quack`` ``BlockScaledOperand(NVFP4)`` using 4/6 scaling."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for quantize_2d_nvfp4_fwd_blocked")
    if not x.is_contiguous():
        x = x.contiguous()
    m_rows, k_cols = x.shape
    rm = (m_rows + 127) // 128
    rk = (k_cols + 63) // 64
    k_half_pad = rk * 32
    dev_idx = x.device.index if x.device.index is not None else 0
    _, _, num_sms = _device_sm_info(dev_idx) if x.is_cuda else (0, 0, 1)
    amax_i32 = _launch_absmax_i32(x, num_sms)
    pts = torch.empty((1,), device=x.device, dtype=torch.float32)
    q_u8 = torch.empty((m_rows, k_half_pad), device=x.device, dtype=torch.uint8)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x.device, dtype=torch.float8_e4m3fn)
    _quantize_2d_nvfp4_fwd_blocked_kernel[(rm * 4, rk)](
        x,
        amax_i32,
        pts,
        q_u8,
        sf,
        m_rows,
        k_cols,
        k_half_pad,
        rm,
        rk,
        x.stride(0),
        x.stride(1),
        SCALE_MODE=scale_mode,
        USE_PTX=x.is_cuda,
        num_warps=4,
        num_stages=2,
    )
    return _QuackBlockScaledOperand(
        qdata=q_u8.view(_QUACK_NVFP4.qdata_dtype),
        scale=sf,
        format=_QUACK_NVFP4,
        per_tensor_scale=pts,
        orig_dtype=x.dtype,
        quant_dim=-1,
    )


def quantize_2d_nvfp4_bwd_sr_blocked(x: torch.Tensor):
    """Quantize 2D ``[M, K]`` gradient into an unbiased Philox-SR ``BlockScaledOperand(NVFP4)``."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for quantize_2d_nvfp4_bwd_sr_blocked")
    if not x.is_contiguous():
        x = x.contiguous()
    m_rows, k_cols = x.shape
    rm = (m_rows + 127) // 128
    rk = (k_cols + 63) // 64
    k_half_pad = rk * 32
    dev_idx = x.device.index if x.device.index is not None else 0
    _, _, num_sms = _device_sm_info(dev_idx) if x.is_cuda else (0, 0, 1)
    amax_i32 = _launch_absmax_i32(x, num_sms)
    pts = torch.empty((1,), device=x.device, dtype=torch.float32)
    seed_counter = _next_sr_seed_counter(x.device)
    q_u8 = torch.empty((m_rows, k_half_pad), device=x.device, dtype=torch.uint8)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x.device, dtype=torch.float8_e4m3fn)
    _quantize_2d_nvfp4_bwd_sr_blocked_kernel[(rm * 4, rk)](
        x,
        amax_i32,
        pts,
        seed_counter,
        q_u8,
        sf,
        m_rows,
        k_cols,
        k_half_pad,
        rm,
        rk,
        x.stride(0),
        x.stride(1),
        USE_PTX=x.is_cuda,
        num_warps=4,
        num_stages=2,
    )
    return _QuackBlockScaledOperand(
        qdata=q_u8.view(_QUACK_NVFP4.qdata_dtype),
        scale=sf,
        format=_QUACK_NVFP4,
        per_tensor_scale=pts,
        orig_dtype=x.dtype,
        quant_dim=-1,
    )


def _split_mode(mode: str) -> tuple[str, str]:
    if mode == "mxfp8":
        return "mxfp8", "mxfp8"
    if mode == "nvfp4":
        return "nvfp4", "nvfp4"
    if mode == "mxfp8_fwd_nvfp4_bwd":
        return "mxfp8", "nvfp4"
    if mode == "nvfp4_fwd_mxfp8_bwd":
        return "nvfp4", "mxfp8"
    raise ValueError(f"Unsupported dense lowp mode: {mode!r}")


def _padded_out_features(n_out: int, pad_out_multiple: int) -> int | None:
    """Return aligned ``n_pad >= n_out`` (divisible by 8 for TMA) or ``None`` if padding disallowed."""
    if (n_out % 8) == 0:
        return n_out
    if pad_out_multiple <= 1:
        return None
    eff_mult = max(8, pad_out_multiple)
    if (eff_mult % 8) != 0:
        eff_mult = ((eff_mult + 7) // 8) * 8
    return ((n_out + eff_mult - 1) // eff_mult) * eff_mult


def get_dense_lowp_weight_pair(
    w: torch.Tensor,
    *,
    mode: str,
    min_free_vram_bytes: int = _DENSE_LOWP_MIN_FREE_VRAM_BYTES,
    pad_out_multiple: int = 1,
) -> DenseLowpWeightPair | None:
    """Return cached ``DenseLowpWeightPair`` for frozen 2D BF16 weight ``w [N, K]``, or ``None``."""
    if mode == "off" or not _HAS_QUACK_BLOCKSCALED:
        return None
    if not w.is_cuda or w.dtype != torch.bfloat16 or w.requires_grad or w.dim() != 2 or hasattr(w, "_local_tensor"):
        return None
    dev_idx = w.device.index if w.device.index is not None else torch.cuda.current_device()
    major, _, _ = _device_sm_info(dev_idx)
    if major < 10:
        return None
    n_out, k_in = w.shape
    if n_out < 128 or k_in < 128 or (k_in % 8) != 0:
        return None
    n_pad = _padded_out_features(n_out, pad_out_multiple)
    if n_pad is None:
        return None
    cache_key = (id(w), mode, n_pad)
    version_key = (w.data_ptr(), w._version, n_out, k_in, w.device)
    cached = _dense_lowp_weight_cache.get(cache_key)
    if cached is not None and cached[0] == version_key:
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    free_bytes, _ = torch.cuda.mem_get_info(w.device)
    if free_bytes < min_free_vram_bytes:
        return None
    fwd_fmt, bwd_fmt = _split_mode(mode)
    try:
        with torch.no_grad():
            w_det = w.detach().contiguous()
            wt_det = w_det.t().contiguous()
            w_fwd_src = torch.nn.functional.pad(w_det, (0, 0, 0, n_pad - n_out)) if n_pad > n_out else w_det
            op_w_fwd = (
                quantize_2d_nvfp4_fwd_blocked(w_fwd_src).mT
                if fwd_fmt == "nvfp4"
                else quantize_2d_mxfp8_blocked(w_fwd_src).mT
            )
            op_wt_bwd = (
                quantize_2d_nvfp4_fwd_blocked(wt_det).mT
                if bwd_fmt == "nvfp4"
                else quantize_2d_mxfp8_blocked(wt_det).mT
            )
    except Exception:
        return None
    pair = DenseLowpWeightPair(
        mode=mode,
        fwd_fmt=fwd_fmt,
        bwd_fmt=bwd_fmt,
        n_out=n_out,
        k_in=k_in,
        op_w_fwd=op_w_fwd,
        op_wt_bwd=op_wt_bwd,
        n_pad=n_pad,
    )
    _dense_lowp_weight_cache[cache_key] = (version_key, pair)
    weakref.finalize(w, _dense_lowp_weight_cache.pop, cache_key, None)
    return pair


def _run_blockscaled_dense_gemm(
    op_a,
    op_b_t,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Execute 2D dense SM120 blockscaled GEMM via ``quack`` default or explicit Colfax schedule."""
    if colfax_cfg is None:
        return _quack_gi.gemm(op_a, op_b_t, out_dtype=out_dtype, tuned=False)
    # Explicit Colfax schedule path via quack.gemm.gemm (B passed as (N, K_storage)).
    a_q = op_a.qdata
    b_q = op_b_t.qdata.mT
    m_rows = a_q.shape[0]
    n_cols = b_q.shape[0]
    out = torch.empty((m_rows, n_cols), device=a_q.device, dtype=out_dtype)
    alpha: float | torch.Tensor = 1.0
    if op_a.per_tensor_scale is not None and op_b_t.per_tensor_scale is not None:
        alpha = (op_a.per_tensor_scale * op_b_t.per_tensor_scale).reshape(1)
    elif op_a.per_tensor_scale is not None:
        alpha = op_a.per_tensor_scale.reshape(1)
    elif op_b_t.per_tensor_scale is not None:
        alpha = op_b_t.per_tensor_scale.reshape(1)
    _quack_gemm.gemm(
        a_q,
        b_q,
        out,
        None,
        None,
        colfax_cfg.tile_m,
        colfax_cfg.tile_n,
        1,
        1,
        pingpong=colfax_cfg.pingpong,
        persistent=colfax_cfg.persistent,
        is_dynamic_persistent=colfax_cfg.is_dynamic_persistent,
        max_swizzle_size=colfax_cfg.max_swizzle_size,
        alpha=alpha,
        SFA=op_a.scale,
        SFB=op_b_t.scale,
        bs_format_a=op_a.format.name,
        bs_format_b=op_b_t.format.name,
    )
    return out


def dense_lowp_mm_fwd(
    x_2d: torch.Tensor,
    pair: DenseLowpWeightPair,
    *,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Compute ``x_2d @ w^T`` using ``pair.fwd_fmt`` (4/6 NVFP4 or MXFP8); zero-copy slices padded ``N``."""
    op_x = quantize_2d_nvfp4_fwd_blocked(x_2d) if pair.fwd_fmt == "nvfp4" else quantize_2d_mxfp8_blocked(x_2d)
    out = _run_blockscaled_dense_gemm(op_x, pair.op_w_fwd, out_dtype=x_2d.dtype, colfax_cfg=colfax_cfg)
    if pair.n_pad > pair.n_out:
        return out[:, : pair.n_out]
    return out


def dense_lowp_mm_bwd(
    dy_2d: torch.Tensor,
    pair: DenseLowpWeightPair,
    *,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Compute ``dy_2d @ w`` using ``pair.bwd_fmt`` (unbiased Philox-SR NVFP4 or MXFP8)."""
    op_dy = quantize_2d_nvfp4_bwd_sr_blocked(dy_2d) if pair.bwd_fmt == "nvfp4" else quantize_2d_mxfp8_blocked(dy_2d)
    return _run_blockscaled_dense_gemm(op_dy, pair.op_wt_bwd, out_dtype=dy_2d.dtype, colfax_cfg=colfax_cfg)


class _DenseLowpLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, pair: DenseLowpWeightPair, colfax_cfg: ColfaxDenseConfig | None):
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        out = dense_lowp_mm_fwd(x_2d, pair, colfax_cfg=colfax_cfg)
        ctx.pair = pair
        ctx.colfax_cfg = colfax_cfg
        ctx.x_shape = x_shape
        return out.reshape(*x_shape[:-1], pair.n_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        dy_2d = grad_out.reshape(-1, ctx.pair.n_out)
        dx_2d = dense_lowp_mm_bwd(dy_2d, ctx.pair, colfax_cfg=ctx.colfax_cfg)
        return dx_2d.reshape(ctx.x_shape), None, None


def _resolve_lm_head_chunk_rows(n_active: int, base_chunk_rows: int, free_bytes: int | None) -> int:
    """Choose ``lm_head`` chunk size from ``(n_active, free_bytes)``: 2048 when ``>= 2048`` & ``>= 6 GiB`` free."""
    if free_bytes is None or n_active <= base_chunk_rows:
        return base_chunk_rows
    if n_active >= _LM_HEAD_LARGE_CHUNK_ROWS and free_bytes >= _LM_HEAD_LARGE_CHUNK_MIN_FREE_VRAM_BYTES:
        return max(base_chunk_rows, _LM_HEAD_LARGE_CHUNK_ROWS)
    if free_bytes >= _DENSE_LOWP_MIN_FREE_VRAM_BYTES:
        return max(base_chunk_rows, _LM_HEAD_CHUNK_ROWS)
    return base_chunk_rows


def get_lm_head_lowp_weight_pair(
    w: torch.Tensor,
    n_active: int,
    *,
    base_chunk_rows: int = 512,
) -> tuple[DenseLowpWeightPair | None, int]:
    """Return ``(pair, eff_chunk_rows)`` for frozen ``lm_head`` (zero-pads ``V``; ``cr=2048`` when free ``>= 6 GiB``)."""
    mode = lm_head_lowp_mode()
    if mode == "off" or n_active < lm_head_lowp_min_tokens():
        return None, base_chunk_rows
    pair = get_dense_lowp_weight_pair(
        w,
        mode=mode,
        min_free_vram_bytes=_DENSE_LOWP_MIN_FREE_VRAM_BYTES,
        pad_out_multiple=_LM_HEAD_PAD_OUT_MULTIPLE,
    )
    if pair is None:
        return None, base_chunk_rows
    free_bytes = (
        torch.cuda.mem_get_info(w.device)[0]
        if (n_active > base_chunk_rows and w.is_cuda and not torch.cuda.is_current_stream_capturing())
        else None
    )
    return pair, _resolve_lm_head_chunk_rows(n_active, base_chunk_rows, free_bytes)


def dense_lowp_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    mode: str | None = None,
    min_tokens: int | None = None,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Frozen 2D linear accelerated with SM120 NVFP4/MXFP8 when ``M >= min_tokens``, else BF16."""
    eff_mode = dense_lowp_mode() if mode is None else mode
    eff_min = dense_lowp_min_tokens() if min_tokens is None else min_tokens
    m_rows = x.numel() // x.shape[-1] if x.numel() > 0 else 0
    if eff_mode == "off" or m_rows < eff_min:
        return torch.nn.functional.linear(x, weight)
    pair = get_dense_lowp_weight_pair(weight, mode=eff_mode)
    if pair is None:
        return torch.nn.functional.linear(x, weight)
    return _DenseLowpLinearFn.apply(x, pair, colfax_cfg)


__all__ = [
    "ColfaxDenseConfig",
    "DenseLowpWeightPair",
    "dense_lowp_linear",
    "dense_lowp_min_tokens",
    "dense_lowp_mm_bwd",
    "dense_lowp_mm_fwd",
    "dense_lowp_mode",
    "get_dense_lowp_weight_pair",
    "get_lm_head_lowp_weight_pair",
    "lm_head_lowp_min_tokens",
    "lm_head_lowp_mode",
    "quantize_2d_mxfp8_blocked",
    "quantize_2d_nvfp4_bwd_sr_blocked",
    "quantize_2d_nvfp4_fwd_blocked",
]
