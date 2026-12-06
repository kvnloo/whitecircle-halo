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

from halo.env import (
    env_int,
    env_str,
    inkling_dense_fwd_nvfp4_min_tokens,
    inkling_dense_fwd_nvfp4_mode,
    inkling_dense_fwd_nvfp4_scope,
    lm_head_nvfp4_bwd_min_tokens,
)
from halo.kernels.jit_cache import cached_free_vram_bytes
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _device_sm_info,
    _e4m3_ceil_positive,
    _e4m3_sr_nonneg,
    _fwht16_rht_f32,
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

_VALID_MODES = (
    "off",
    "mxfp8",
    "nvfp4",
    "nvfp4_rht16",
    "mxfp8_fwd_nvfp4_bwd",
    "nvfp4_fwd_mxfp8_bwd",
    "nvfp4_rht16_fwd_mxfp8_bwd",
    "bf16_fwd_mxfp8_bwd",
    "bf16_fwd_nvfp4_bwd",
    "nvfp4_fwd_bf16_bwd",
    "nvfp4_rht16_fwd_bf16_bwd",
)
_VALID_DENSE_NVFP4_PROJ_MODES = ("off", "o_proj", "qkv", "all", "bwd", "o_proj_qkv_bwd")
_DENSE_NVFP4_MIN_DIM = 2048
_QKV_SKIP_EDGE_VISITS = 4
_LM_HEAD_BWD_ONLY_MIN_TOKENS = 512
_DENSE_LOWP_MIN_FREE_VRAM_BYTES = 4 * (1024**3)
_LM_HEAD_CHUNK_ROWS = 1024
_LM_HEAD_LARGE_CHUNK_ROWS = 2048
_LM_HEAD_LARGE_CHUNK_MIN_FREE_VRAM_BYTES = 6 * (1024**3)
_LM_HEAD_PAD_OUT_MULTIPLE = 64

_dense_lowp_weight_cache: dict[tuple[int, str, int], tuple[tuple, DenseLowpWeightPair]] = {}
_lm_head_bf16_pad_cache: dict[tuple[int, int], tuple[tuple, torch.Tensor]] = {}
_dense_sr_seed_counters: dict[tuple[str, int], torch.Tensor] = {}


def _ensure_sr_seed_counter(device: torch.device) -> torch.Tensor:
    """Return (creating if needed) the persistent 1-element GPU int32 Philox seed counter."""
    idx = device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else -1)
    key = (device.type, idx)
    counter = _dense_sr_seed_counters.get(key)
    if counter is None:
        counter = torch.tensor([1], dtype=torch.int32, device=device)
        _dense_sr_seed_counters[key] = counter
    return counter


def _next_sr_seed_counter(device: torch.device) -> torch.Tensor:
    counter = _ensure_sr_seed_counter(device)
    counter.add_(1)
    return counter


def dense_lowp_mode() -> str:
    mode = env_str("HALO_DENSE_LOWP_MODE", "off").strip().lower()
    return mode if mode in _VALID_MODES else "off"


def dense_lowp_min_tokens() -> int:
    return env_int("HALO_DENSE_LOWP_MIN_TOKENS", 4096)


def dense_nvfp4_proj_mode() -> str:
    """Frozen dense attention projection NVFP4 mode (default ``"bwd"``)."""
    mode = env_str("HALO_DENSE_NVFP4_PROJ", "bwd").strip().lower()
    return mode if mode in _VALID_DENSE_NVFP4_PROJ_MODES else "bwd"


def dense_nvfp4_min_tokens() -> int:
    """Minimum token count ``M`` at which forward ``HALO_DENSE_NVFP4_PROJ`` modes activate (default ``4096``)."""
    return env_int("HALO_DENSE_NVFP4_MIN_TOKENS", 4096)


def dense_nvfp4_bwd_min_tokens() -> int:
    """Minimum token count ``M`` at which ``qkv`` backward-only NVFP4 activates (``o_proj`` starts at ``2048``; default ``1024``)."""
    return env_int("HALO_DENSE_NVFP4_BWD_MIN_TOKENS", 1024)


def resolve_dense_proj_pair_mode(
    role: str,
    m_rows: int,
    *,
    mxfp8_enabled: bool,
    mxfp8_min_tokens: int,
    n_out: int | None = None,
    k_in: int | None = None,
) -> str | None:
    """Resolve ``DenseLowpWeightPair`` mode for frozen dense projection ``role`` (``"qkv"``/``"o_proj"``/``"other"``).

    Returns ``None`` when ``HALO_DENSE_NVFP4_PROJ`` does not apply (including narrow projections like ``kv_1024``
    with ``min(n_out, k_in) < 2048`` where quant overhead exceeds NVFP4 GEMM savings).
    """
    proj_mode = dense_nvfp4_proj_mode()
    if proj_mode == "off" or role not in ("qkv", "o_proj"):
        return None
    if (n_out is not None and n_out < _DENSE_NVFP4_MIN_DIM) or (k_in is not None and k_in < _DENSE_NVFP4_MIN_DIM):
        return None
    fwd_min = dense_nvfp4_min_tokens()
    if proj_mode == "bwd":
        bwd_min = min(fwd_min, dense_nvfp4_bwd_min_tokens())
        if m_rows >= fwd_min:
            base_fmt = "mxfp8" if (mxfp8_enabled and m_rows >= mxfp8_min_tokens) else "bf16"
            return f"{base_fmt}_fwd_nvfp4_bwd"
        if m_rows < bwd_min:
            return None
        if role == "qkv":
            return "bf16_fwd_nvfp4_bwd"
        if m_rows >= 2048 and mxfp8_enabled:
            return "bf16_fwd_mxfp8_bwd"
        return None
    if m_rows < fwd_min:
        return None
    base_fmt = "mxfp8" if (mxfp8_enabled and m_rows >= mxfp8_min_tokens) else "bf16"
    if proj_mode == "all":
        return "nvfp4"
    if proj_mode == "o_proj":
        return "nvfp4" if role == "o_proj" else None
    if proj_mode == "qkv":
        return "nvfp4" if role == "qkv" else None
    if proj_mode == "o_proj_qkv_bwd":
        return "nvfp4" if role == "o_proj" else f"{base_fmt}_fwd_nvfp4_bwd"
    return None


@dataclass(frozen=True)
class DenseFwdCallSite:
    """One wide dense projection call's place in an Inkling forward: whether its layer loops, which pass of the looped
    layers it runs in, and its ordinal among the forward's layer calls. ``loop_pass`` and ``visit`` are ``None`` when
    no attention forward recorded the call."""

    is_interior: bool = True
    loop_pass: int | None = None
    loop_passes: int = 1
    visit: int | None = None
    visits: int = 1


def _scope_upgrades(scope: str, role: str, site: DenseFwdCallSite) -> bool:
    """Whether ``HALO_INKLING_DENSE_FWD_NVFP4_SCOPE`` takes the forward NVFP4 upgrade for a ``role`` projection called
    at ``site``. ``core_all``, ``core_qkv`` and ``qkv_skip4`` refuse a call site that cannot place the call."""
    if scope == "qkv_skip4":
        if site.visit is None:
            raise ValueError(
                "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE=qkv_skip4 needs the call's ordinal among the forward's layer "
                "calls, which only the looped model's attention forward records"
            )
        if site.visits <= 2 * _QKV_SKIP_EDGE_VISITS:
            raise ValueError(
                f"HALO_INKLING_DENSE_FWD_NVFP4_SCOPE=qkv_skip4 skips {_QKV_SKIP_EDGE_VISITS} layer calls at each end "
                f"and needs more than {2 * _QKV_SKIP_EDGE_VISITS} per forward; this model makes {site.visits}"
            )
        return role == "qkv" and _QKV_SKIP_EDGE_VISITS <= site.visit < site.visits - _QKV_SKIP_EDGE_VISITS
    if scope in ("core_all", "core_qkv"):
        if not site.is_interior:
            return False
        if site.loop_pass is None:
            raise ValueError(
                f"HALO_INKLING_DENSE_FWD_NVFP4_SCOPE={scope} needs the call's loop pass, which only the looped "
                "model's attention forward records"
            )
        if site.loop_passes < 3:
            raise ValueError(
                f"HALO_INKLING_DENSE_FWD_NVFP4_SCOPE={scope} takes the passes between a loop's first and last and "
                f"needs at least 3; this model loops {site.loop_passes} times"
            )
        return 0 < site.loop_pass < site.loop_passes - 1 and (scope == "core_all" or role == "qkv")
    if scope == "qkv_interior":
        return role == "qkv" and site.is_interior
    if scope == "qkv":
        return role == "qkv"
    if scope == "o":
        return role == "o_proj"
    if scope == "interior":
        return site.is_interior
    return True


def resolve_inkling_dense_proj_pair_mode(
    role: str,
    m_rows: int,
    *,
    mxfp8_enabled: bool,
    mxfp8_min_tokens: int,
    n_out: int | None = None,
    k_in: int | None = None,
    site: DenseFwdCallSite | None = None,
) -> str | None:
    """Resolve ``DenseLowpWeightPair`` mode for Inkling dense attention projections.

    When ``HALO_INKLING_DENSE_FWD_NVFP4`` is ``plain`` or ``rht16``, upgrades eligible wide
    (``min(n_out, k_in) >= 2048``) forward projections at ``m_rows >= HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS``
    where ``HALO_INKLING_DENSE_FWD_NVFP4_SCOPE`` takes the ``role`` projection at ``site``, while preserving
    backward precision from ``HALO_DENSE_NVFP4_PROJ`` / ``HALO_DENSE_MXFP8``.
    """
    base_mode = resolve_dense_proj_pair_mode(
        role,
        m_rows,
        mxfp8_enabled=mxfp8_enabled,
        mxfp8_min_tokens=mxfp8_min_tokens,
        n_out=n_out,
        k_in=k_in,
    )
    fwd_nvfp4 = inkling_dense_fwd_nvfp4_mode()
    if fwd_nvfp4 == "off" or role not in ("qkv", "o_proj"):
        return base_mode
    if (n_out is not None and n_out < _DENSE_NVFP4_MIN_DIM) or (k_in is not None and k_in < _DENSE_NVFP4_MIN_DIM):
        return base_mode
    if m_rows < inkling_dense_fwd_nvfp4_min_tokens():
        return base_mode
    site = site if site is not None else DenseFwdCallSite()
    if not _scope_upgrades(inkling_dense_fwd_nvfp4_scope(), role, site):
        return base_mode

    # Preserve exact backward format selected by baseline policy (matching cuda_graph_decoder fallback).
    if base_mode is not None:
        _, bwd_fmt = _split_mode(base_mode)
    elif mxfp8_enabled and m_rows >= mxfp8_min_tokens:
        bwd_fmt = "mxfp8"
    else:
        bwd_fmt = "bf16"

    fwd_tag = "nvfp4_rht16" if fwd_nvfp4 == "rht16" else "nvfp4"
    if bwd_fmt == "nvfp4":
        return fwd_tag
    if bwd_fmt == "mxfp8":
        return f"{fwd_tag}_fwd_mxfp8_bwd"
    return f"{fwd_tag}_fwd_bf16_bwd"


def lm_head_lowp_mode() -> str:
    mode = env_str("HALO_LM_HEAD_LOWP_MODE", "mxfp8_fwd_nvfp4_bwd").strip().lower()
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
    if CONTIG_K and ALIGNED_XM and not ALIGNED_K8:
        if (rk_idx + 1) * 128 <= K.to(tl.int64):
            x_f32 = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        else:
            x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    else:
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


@triton.jit(do_not_specialize=["n_elements"])
def _dense_absmax_i32_kernel(
    x_ptr,
    out_i32_ptr,
    sr_seed_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    ALIGNED_N8: tl.constexpr = False,
    BUMP_SEED: tl.constexpr = False,
):
    """Vectorized ``LDG.E.128`` single-pass absmax into int32 bitcast slot (+ optional fused Philox seed bump)."""
    pid = tl.program_id(0).to(tl.int64)
    if BUMP_SEED and pid == 0:
        tl.atomic_add(sr_seed_ptr, 1)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
    n_el = tl.multiple_of(n_elements.to(tl.int64), 8) if ALIGNED_N8 else n_elements.to(tl.int64)
    vec_max = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    base = pid * BLOCK_SIZE
    offs_blk = tl.arange(0, BLOCK_SIZE)
    while base < n_el:
        offs = base + offs_blk.to(tl.int64)
        vals = tl.load((x_ptr + base) + offs_blk, mask=offs < n_el, other=0.0).to(tl.float32)
        vec_max = tl.maximum(vec_max, tl.abs(vals))
        base += stride
    local_max = tl.max(vec_max, axis=0)
    tl.atomic_max(out_i32_ptr, local_max.to(tl.int32, bitcast=True))


@triton.jit(do_not_specialize=["M", "K", "stride_xm"])
def _dense_absmax_i32_2d_kernel(
    x_ptr,
    out_i32_ptr,
    sr_seed_ptr,
    M,
    K,
    stride_xm,
    BLOCK_K: tl.constexpr,
    ALIGNED_XM: tl.constexpr = False,
    ALIGNED_K8: tl.constexpr = False,
    BUMP_SEED: tl.constexpr = False,
):
    """Strided-row 2D vectorized ``LDG.E.128`` absmax (+ optional fused Philox seed bump) with zero contiguous copy."""
    pid_m = tl.program_id(0).to(tl.int64)
    if BUMP_SEED and pid_m == 0:
        tl.atomic_add(sr_seed_ptr, 1)
    row_stride = tl.num_programs(0).to(tl.int64)
    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_XM else stride_xm.to(tl.int64)
    k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_K8 else K.to(tl.int64)
    m_lim = M.to(tl.int64)
    offs_k_base = tl.arange(0, BLOCK_K).to(tl.int64)
    vec_max = tl.zeros((BLOCK_K,), dtype=tl.float32)
    row = pid_m
    while row < m_lim:
        row_ptr = x_ptr + row * sxm
        k0 = 0
        while k0 < k_lim:
            offs_k = k0 + offs_k_base
            vals = tl.load(row_ptr + offs_k, mask=offs_k < k_lim, other=0.0).to(tl.float32)
            vec_max = tl.maximum(vec_max, tl.abs(vals))
            k0 += BLOCK_K
        row += row_stride
    local_max = tl.max(vec_max, axis=0)
    tl.atomic_max(out_i32_ptr, local_max.to(tl.int32, bitcast=True))


def _launch_dense_absmax_i32(
    x: torch.Tensor,
    num_sms: int,
    *,
    sr_seed_ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized ``LDG.E.128`` absmax (+ optional fused in-kernel Philox seed bump for 0-extra-launch bwd)."""
    if not x.is_contiguous() and (x.ndim != 2 or x.stride(1) != 1):
        x = x.contiguous()
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=x.device)
    n_elements = x.numel()
    bump_seed = sr_seed_ptr is not None
    seed_arg = sr_seed_ptr if sr_seed_ptr is not None else amax_i32
    if n_elements > 0:
        if x.is_contiguous():
            block_size = 4096
            num_progs = min(max(num_sms * 4, 1), triton.cdiv(n_elements, block_size))
            aligned_n8 = (x.data_ptr() % 16 == 0) and (n_elements % 8 == 0)
            _dense_absmax_i32_kernel[(num_progs,)](
                x,
                amax_i32,
                seed_arg,
                n_elements,
                BLOCK_SIZE=block_size,
                ALIGNED_N8=aligned_n8,
                BUMP_SEED=bump_seed,
                num_warps=8,
            )
        else:
            m_rows, k_cols = x.shape
            num_progs = min(max(num_sms * 4, 1), m_rows)
            aligned_xm = (x.stride(1) == 1) and (x.data_ptr() % 16 == 0) and (x.stride(0) % 8 == 0)
            aligned_k8 = (k_cols % 8) == 0
            _dense_absmax_i32_2d_kernel[(num_progs,)](
                x,
                amax_i32,
                seed_arg,
                m_rows,
                k_cols,
                x.stride(0),
                BLOCK_K=2048,
                ALIGNED_XM=aligned_xm,
                ALIGNED_K8=aligned_k8,
                BUMP_SEED=bump_seed,
                num_warps=8,
            )
    elif bump_seed:
        sr_seed_ptr.add_(1)
    return amax_i32


@triton.jit(do_not_specialize=["M", "K", "RM", "RK", "stride_xm", "stride_xk"])
def _dense_rht16_absmax_i32_2d_kernel(
    x_ptr,
    out_i32_ptr,
    M,
    K,
    RM,
    RK,
    stride_xm,
    stride_xk,
    CONTIG_K: tl.constexpr = False,
    ALIGNED_XM: tl.constexpr = False,
    ALIGNED_K8: tl.constexpr = False,
):
    """Compute exact global ``absmax((X * s_bent) @ H_16)`` in 1 pass without materializing rotated ``X``."""
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    m_blocks = RM.to(tl.int64) * 4
    rk_lim = RK.to(tl.int64)
    m_lim = M.to(tl.int64)
    k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_K8 else K.to(tl.int64)
    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if (CONTIG_K and ALIGNED_XM) else stride_xm.to(tl.int64)

    offs_r32 = tl.arange(0, 32).to(tl.int64)
    offs_k64 = tl.arange(0, 64)
    local_max = tl.zeros((), dtype=tl.float32)

    pid_m = pid
    while pid_m < m_blocks:
        rows = pid_m * 32 + offs_r32
        m_mask = rows < m_lim
        for rk_idx in range(rk_lim):
            cols = rk_idx * 64 + offs_k64.to(tl.int64)
            k_mask = cols < k_lim
            if CONTIG_K:
                x_ptrs = x_ptr + rows[:, None] * sxm + (rk_idx * 64) + offs_k64[None, :]
            else:
                x_ptrs = x_ptr + rows[:, None] * sxm + cols[None, :] * stride_xk.to(tl.int64)
            if CONTIG_K and ALIGNED_XM and not ALIGNED_K8:
                if (rk_idx + 1) * 64 <= k_lim:
                    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                else:
                    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            x_rot = _fwht16_rht_f32(tl.reshape(x_f32, [32, 4, 16]))
            blk_max = tl.max(tl.max(tl.max(tl.abs(x_rot), axis=2), axis=1), axis=0)
            local_max = tl.maximum(local_max, blk_max)
        pid_m += num_progs
    tl.atomic_max(out_i32_ptr, local_max.to(tl.int32, bitcast=True))


def _launch_dense_rht16_absmax_i32(x: torch.Tensor, num_sms: int) -> torch.Tensor:
    """Compute exact global ``absmax`` of RHT16-rotated ``x [M, K]``."""
    if x.stride(1) != 1:
        x = x.contiguous()
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=x.device)
    if x.numel() == 0:
        return amax_i32
    m_rows, k_cols = x.shape
    rm = (m_rows + 127) // 128
    rk = (k_cols + 63) // 64
    num_progs = min(max(num_sms * 4, 1), rm * 4)
    contig_k = x.stride(1) == 1
    aligned_xm = contig_k and (x.data_ptr() % 16 == 0) and (x.stride(0) % 8 == 0)
    aligned_k8 = (k_cols % 8) == 0
    _dense_rht16_absmax_i32_2d_kernel[(num_progs,)](
        x,
        amax_i32,
        m_rows,
        k_cols,
        rm,
        rk,
        x.stride(0),
        x.stride(1),
        CONTIG_K=contig_k,
        ALIGNED_XM=aligned_xm,
        ALIGNED_K8=aligned_k8,
        num_warps=4,
    )
    return amax_i32


@triton.jit(do_not_specialize=["M", "K", "K_HALF_PAD", "RM", "RK", "stride_xm", "stride_xk", "stride_gm"])
def _quantize_2d_nvfp4_fwd_blocked_kernel(
    x_ptr,
    g_ptr,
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
    stride_gm,
    SCALE_MODE: tl.constexpr,
    USE_PTX: tl.constexpr = True,
    CONTIG_K: tl.constexpr = False,
    GATED: tl.constexpr = False,
    USE_RHT: tl.constexpr = False,
    ALIGNED_XM: tl.constexpr = False,
    ALIGNED_K8: tl.constexpr = False,
    RK_PER_CTA: tl.constexpr = 1,
):
    """Single-pass 2D BF16 -> 4/6 NVFP4 (optional SigmoidGate & RHT16) + ``(RM, RK, 32, 4, 4)`` E4M3 SF writer."""
    pid_m = tl.program_id(0).to(tl.int64)
    rk_base = tl.program_id(1).to(tl.int64) * RK_PER_CTA
    rm_idx = pid_m // 4
    r4_idx = pid_m % 4

    amax_global = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    # 4/6 candidate scales at amax_y / 4.0 require PTS_DIV = 4.0 headroom so E4M3 never clamps at 448.0.
    pts = tl.maximum(amax_global * (1.00001 / (448.0 * 4.0)), 1e-12)
    if pid_m == 0 and rk_base == 0:
        tl.store(pts_out_ptr, pts)
    inv_pts = 1.0 / pts

    offs_r32 = tl.arange(0, 32).to(tl.int64)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)

    rows = pid_m * 32 + offs_r32
    m_mask = rows < M.to(tl.int64)
    k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_K8 else K.to(tl.int64)
    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if (CONTIG_K and ALIGNED_XM) else stride_xm.to(tl.int64)
    sgm = tl.multiple_of(stride_gm.to(tl.int64), 8) if (GATED and CONTIG_K and ALIGNED_XM) else stride_gm.to(tl.int64)
    k_half_aligned = RK.to(tl.int64) * 32
    zero_fp8 = tl.zeros((32, 4), dtype=tl.float32).to(tl.float8e4nv)

    for r_sub in tl.static_range(RK_PER_CTA):
        rk_idx = rk_base + r_sub
        if rk_idx < RK.to(tl.int64):
            cols = rk_idx * 64 + offs_k64.to(tl.int64)
            k_mask = cols < k_lim

            if CONTIG_K:
                x_ptrs = x_ptr + rows[:, None] * sxm + (rk_idx * 64) + offs_k64[None, :]
            else:
                x_ptrs = x_ptr + rows[:, None] * sxm + cols[None, :] * stride_xk.to(tl.int64)
            if CONTIG_K and ALIGNED_XM and not ALIGNED_K8:
                if (rk_idx + 1) * 64 <= K.to(tl.int64):
                    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                else:
                    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            if GATED:
                g_ptrs = g_ptr + rows[:, None] * sgm + (rk_idx * 64) + offs_k64[None, :]
                g_raw = tl.load(g_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                x_f32 = (x_f32 * tl.sigmoid(g_raw.to(tl.float32))).to(x_ptr.dtype.element_ty).to(tl.float32)

            x_blk = tl.reshape(x_f32, [32, 4, 16])
            if USE_RHT:
                x_blk = _fwht16_rht_f32(x_blk)
            y_blk = x_blk * inv_pts
            amax_y = tl.max(tl.abs(y_blk), axis=2)
            q_u8, sc_fp8 = _quantize_nvfp4_46_tile(y_blk, amax_y, SCALE_MODE, USE_PTX)

            q_ptrs = q_ptr + rows[:, None] * k_half_aligned + (rk_idx * 32) + offs_k32[None, :]
            tl.store(q_ptrs, q_u8, mask=m_mask[:, None])

            sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4_idx * 4
            sf_ptrs = sf_ptr + sf_base + offs_r32[:, None] * 16 + offs_k4[None, :]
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
    USE_E4M3_CEIL: tl.constexpr = True,
    USE_PTX: tl.constexpr = True,
    CONTIG_K: tl.constexpr = False,
    ALIGNED_XM: tl.constexpr = False,
    ALIGNED_K8: tl.constexpr = False,
    RK_PER_CTA: tl.constexpr = 1,
):
    """Single-pass 2D BF16 -> unbiased ``Philox4_32_7`` SR NVFP4 + ``sm_120`` ``(RM, RK, 32, 4, 4)`` E4M3 SF writer."""
    pid_m = tl.program_id(0).to(tl.int64)
    rk_base = tl.program_id(1).to(tl.int64) * RK_PER_CTA
    rm_idx = pid_m // 4
    r4_idx = pid_m % 4

    amax_global = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    pts = tl.maximum(amax_global * (1.00001 / (448.0 * 6.0)), 1e-12)
    if pid_m == 0 and rk_base == 0:
        tl.store(pts_out_ptr, pts)
    inv_pts = 1.0 / pts
    sr_seed = tl.load(sr_seed_ptr)

    offs_r32 = tl.arange(0, 32).to(tl.int64)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k16 = tl.arange(0, 16)
    offs_k4 = tl.arange(0, 4)

    rows = pid_m * 32 + offs_r32
    m_mask = rows < M.to(tl.int64)
    k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_K8 else K.to(tl.int64)
    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if (CONTIG_K and ALIGNED_XM) else stride_xm.to(tl.int64)
    k_half_aligned = RK.to(tl.int64) * 32
    zero_fp8 = tl.zeros((32, 4), dtype=tl.float32).to(tl.float8e4nv)

    for r_sub in tl.static_range(RK_PER_CTA):
        rk_idx = rk_base + r_sub
        if rk_idx < RK.to(tl.int64):
            cols = rk_idx * 64 + offs_k64.to(tl.int64)
            k_mask = cols < k_lim

            if CONTIG_K:
                x_ptrs = x_ptr + rows[:, None] * sxm + (rk_idx * 64) + offs_k64[None, :]
            else:
                x_ptrs = x_ptr + rows[:, None] * sxm + cols[None, :] * stride_xk.to(tl.int64)
            if CONTIG_K and ALIGNED_XM and not ALIGNED_K8:
                if (rk_idx + 1) * 64 <= K.to(tl.int64):
                    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                else:
                    x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

            y_blk = tl.reshape(x_f32, [32, 4, 16]) * inv_pts
            amax_y = tl.max(tl.abs(y_blk), axis=2)

            if USE_E4M3_CEIL:
                sc_fp8 = _e4m3_ceil_positive(amax_y * (1.0 / 6.0))
                inv_sc = 1.0 / sc_fp8.to(tl.float32)
            else:
                sc_f32 = tl.minimum(amax_y * (1.0 / 6.0), 448.0)
                inv_sc = tl.where(sc_f32 > 1e-30, 1.0 / sc_f32, 0.0)

            # 4x-vectorized Philox4_32_7: 1 rand4x per 4 elements (5.7x fewer IMAD/LOP3 ops than scalar tl.rand!).
            x_scaled = tl.reshape(y_blk * inv_sc[:, :, None], [32, 64])
            x_lo, x_hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
            x0, x2 = tl.split(tl.reshape(x_lo, [32, 16, 2]))
            x1, x3 = tl.split(tl.reshape(x_hi, [32, 16, 2]))
            quad_id = (rows[:, None] * (RK.to(tl.int64) * 16) + (rk_idx * 16 + offs_k16.to(tl.int64))[None, :]).to(
                tl.int32
            )
            u0, u1, u2, u3 = tl.rand4x(sr_seed, quad_id, n_rounds=7)
            lo = tl.reshape(tl.join(_sr_e2m1_f32(x0, u0), _sr_e2m1_f32(x2, u2)), [32, 32])
            hi = tl.reshape(tl.join(_sr_e2m1_f32(x1, u1), _sr_e2m1_f32(x3, u3)), [32, 32])
            q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)

            if not USE_E4M3_CEIL:
                sf_seed = sr_seed ^ 0x5E3779B9
                sf_id = (rows[:, None] * (RK.to(tl.int64) * 4) + (rk_idx * 4 + offs_k4.to(tl.int64))[None, :]).to(
                    tl.int32
                )
                u_sf = tl.rand(sf_seed, sf_id, n_rounds=7)
                sc_fp8 = _e4m3_sr_nonneg(sc_f32, u_sf)

            q_ptrs = q_ptr + rows[:, None] * k_half_aligned + (rk_idx * 32) + offs_k32[None, :]
            tl.store(q_ptrs, q_u8, mask=m_mask[:, None])

            sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4_idx * 4
            sf_ptrs = sf_ptr + sf_base + offs_r32[:, None] * 16 + offs_k4[None, :]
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


def quantize_2d_nvfp4_fwd_blocked(
    x: torch.Tensor,
    *,
    scale_mode: int = 1,
    rk_per_cta: int = 1,
    use_rht: bool = False,
):
    """Quantize 2D ``[M, K]`` tensor into a ``quack`` ``BlockScaledOperand(NVFP4)`` using 4/6 scaling (+ optional RHT16)."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for quantize_2d_nvfp4_fwd_blocked")
    if x.stride(1) != 1:
        x = x.contiguous()
    m_rows, k_cols = x.shape
    rm = (m_rows + 127) // 128
    rk = (k_cols + 63) // 64
    k_half_pad = rk * 32
    dev_idx = x.device.index if x.device.index is not None else 0
    _, _, num_sms = _device_sm_info(dev_idx) if x.is_cuda else (0, 0, 1)
    amax_i32 = _launch_dense_rht16_absmax_i32(x, num_sms) if use_rht else _launch_dense_absmax_i32(x, num_sms)
    pts = torch.empty((1,), device=x.device, dtype=torch.float32)
    q_u8 = torch.empty((m_rows, k_half_pad), device=x.device, dtype=torch.uint8)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x.device, dtype=torch.float8_e4m3fn)
    contig_k = x.stride(1) == 1
    aligned_xm = contig_k and (x.data_ptr() % 16 == 0) and (x.stride(0) % 8 == 0)
    aligned_k8 = (k_cols % 8) == 0
    eff_rk = rk_per_cta if (rk_per_cta > 1 and rk >= rk_per_cta) else 1
    _quantize_2d_nvfp4_fwd_blocked_kernel[(rm * 4, triton.cdiv(rk, eff_rk))](
        x,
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
        x.stride(0),
        SCALE_MODE=scale_mode,
        USE_PTX=x.is_cuda,
        CONTIG_K=contig_k,
        GATED=False,
        USE_RHT=use_rht,
        ALIGNED_XM=aligned_xm,
        ALIGNED_K8=aligned_k8,
        RK_PER_CTA=eff_rk,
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


@triton.jit(do_not_specialize=["M", "K", "RM", "RK", "RK_CHUNK"])
def _fused_dense_nvfp4_amax_lora_kernel(
    x_ptr,
    g_ptr,
    a0_ptr,
    a1_ptr,
    a2_ptr,
    a3_ptr,
    amax_ptr,
    scale_ptr,
    pts_ptr,
    q_ptr,
    sf_ptr,
    h_out_ptr,
    M,
    K,
    R_EACH,
    RM,
    RK,
    RK_CHUNK,
    stride_xm,
    stride_gm,
    stride_a0r,
    stride_a1r,
    stride_a2r,
    stride_a3r,
    stride_hs,
    stride_hm,
    N_LORA: tl.constexpr,
    R_PAD: tl.constexpr,
    GATED: tl.constexpr,
    USE_RHT: tl.constexpr,
    QUANT: tl.constexpr,
    DIRECT_H: tl.constexpr,
    ALIGNED_8: tl.constexpr,
    K_DIV_64: tl.constexpr,
    M_DIV_32: tl.constexpr,
    USE_PTX: tl.constexpr,
):
    """Single-read LoRA-A + amax (+ RHT16 + 4/6 NVFP4 quant when ``QUANT=True``), supporting up to 4 LoRA pointers."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_sk = tl.program_id(1).to(tl.int64)

    rk_start = pid_sk * RK_CHUNK.to(tl.int64)
    rk_end = tl.minimum(rk_start + RK_CHUNK.to(tl.int64), RK.to(tl.int64))
    rk_iters = tl.maximum(rk_end - rk_start, 0)

    offs_r32 = tl.arange(0, 32).to(tl.int64)
    offs_k64 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 16), 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)
    offs_re = tl.arange(0, R_PAD)

    rows = pid_m * 32 + offs_r32
    m_mask = rows < M.to(tl.int64)
    re_mask = offs_re < R_EACH
    re64 = offs_re[:, None].to(tl.int64)

    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_8 else stride_xm.to(tl.int64)
    sgm = tl.multiple_of(stride_gm.to(tl.int64), 8) if (GATED and ALIGNED_8) else stride_gm.to(tl.int64)
    sa0 = tl.multiple_of(stride_a0r.to(tl.int64), 8) if ALIGNED_8 else stride_a0r.to(tl.int64)
    shm = tl.multiple_of(stride_hm.to(tl.int64), 8) if ALIGNED_8 else stride_hm.to(tl.int64)
    if N_LORA > 1:
        sa1 = tl.multiple_of(stride_a1r.to(tl.int64), 8) if ALIGNED_8 else stride_a1r.to(tl.int64)
    if N_LORA > 2:
        sa2 = tl.multiple_of(stride_a2r.to(tl.int64), 8) if ALIGNED_8 else stride_a2r.to(tl.int64)
    if N_LORA > 3:
        sa3 = tl.multiple_of(stride_a3r.to(tl.int64), 8) if ALIGNED_8 else stride_a3r.to(tl.int64)

    h0 = tl.zeros((32, R_PAD), dtype=tl.float32)
    if N_LORA > 1:
        h1 = tl.zeros((32, R_PAD), dtype=tl.float32)
    if N_LORA > 2:
        h2 = tl.zeros((32, R_PAD), dtype=tl.float32)
    if N_LORA > 3:
        h3 = tl.zeros((32, R_PAD), dtype=tl.float32)

    local_max = tl.zeros((), dtype=tl.float32)
    if QUANT:
        amax_scale = tl.load(scale_ptr).to(tl.float32, bitcast=True)
        pts = tl.maximum(amax_scale * (1.00001 / (448.0 * 4.0)), 1e-12)
        if pid_m == 0 and pid_sk == 0:
            tl.store(pts_ptr, pts)
        inv_pts = 1.0 / pts
        rm_idx = pid_m // 4
        r4_idx = pid_m % 4
        k_half_aligned = RK.to(tl.int64) * 32
        zero_fp8 = tl.zeros((32, 4), dtype=tl.float32).to(tl.float8e4nv)

    for it in range(rk_iters):
        rk_idx = rk_start + it
        cols = rk_idx * 64 + offs_k64.to(tl.int64)
        if K_DIV_64 and M_DIV_32:
            x_raw = tl.load(x_ptr + rows[:, None] * sxm + cols[None, :])
            if GATED:
                g_raw = tl.load(g_ptr + rows[:, None] * sgm + cols[None, :])
        elif K_DIV_64:
            x_raw = tl.load(x_ptr + rows[:, None] * sxm + cols[None, :], mask=m_mask[:, None], other=0.0)
            if GATED:
                g_raw = tl.load(g_ptr + rows[:, None] * sgm + cols[None, :], mask=m_mask[:, None], other=0.0)
        else:
            k_mask = cols < K.to(tl.int64)
            ld_mask = k_mask[None, :] if M_DIV_32 else (m_mask[:, None] & k_mask[None, :])
            x_raw = tl.load(x_ptr + rows[:, None] * sxm + cols[None, :], mask=ld_mask, other=0.0)
            if GATED:
                g_raw = tl.load(g_ptr + rows[:, None] * sgm + cols[None, :], mask=ld_mask, other=0.0)
        if GATED:
            x_raw = (x_raw.to(tl.float32) * tl.sigmoid(g_raw.to(tl.float32))).to(x_ptr.dtype.element_ty)

        ak_mask = re_mask[:, None] if K_DIV_64 else (re_mask[:, None] & (cols < K.to(tl.int64))[None, :])
        a_tile = tl.load(a0_ptr + re64 * sa0 + cols[None, :], mask=ak_mask, other=0.0)
        h0 = tl.dot(x_raw, tl.trans(a_tile), h0, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 1:
            a_tile = tl.load(a1_ptr + re64 * sa1 + cols[None, :], mask=ak_mask, other=0.0)
            h1 = tl.dot(x_raw, tl.trans(a_tile), h1, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 2:
            a_tile = tl.load(a2_ptr + re64 * sa2 + cols[None, :], mask=ak_mask, other=0.0)
            h2 = tl.dot(x_raw, tl.trans(a_tile), h2, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 3:
            a_tile = tl.load(a3_ptr + re64 * sa3 + cols[None, :], mask=ak_mask, other=0.0)
            h3 = tl.dot(x_raw, tl.trans(a_tile), h3, input_precision="ieee", out_dtype=tl.float32)

        x_blk = tl.reshape(x_raw.to(tl.float32), [32, 4, 16])
        if USE_RHT:
            x_blk = _fwht16_rht_f32(x_blk)
        local_max = tl.maximum(local_max, tl.max(tl.max(tl.max(tl.abs(x_blk), axis=2), axis=1), axis=0))
        if QUANT:
            y_blk = x_blk * inv_pts
            amax_y = tl.max(tl.abs(y_blk), axis=2)
            q_u8, sc_fp8 = _quantize_nvfp4_46_tile(y_blk, amax_y, 1, USE_PTX)
            q_ptrs = q_ptr + rows[:, None] * k_half_aligned + (rk_idx * 32) + offs_k32[None, :]
            if M_DIV_32:
                tl.store(q_ptrs, q_u8)
            else:
                tl.store(q_ptrs, q_u8, mask=m_mask[:, None])
            sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4_idx * 4
            sf_ptrs = sf_ptr + sf_base + offs_r32[:, None] * 16 + offs_k4[None, :]
            sc_out = sc_fp8 if M_DIV_32 else tl.where(m_mask[:, None], sc_fp8, zero_fp8)
            tl.store(sf_ptrs, sc_out)

    h_base = h_out_ptr if DIRECT_H else (h_out_ptr + pid_sk * stride_hs.to(tl.int64))
    hm_mask = re_mask[None, :] if M_DIV_32 else (m_mask[:, None] & re_mask[None, :])
    tl.store(
        h_base + rows[:, None] * shm + offs_re[None, :],
        h0.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h0,
        mask=hm_mask,
    )
    if N_LORA > 1:
        tl.store(
            h_base + rows[:, None] * shm + (R_EACH + offs_re)[None, :],
            h1.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h1,
            mask=hm_mask,
        )
    if N_LORA > 2:
        tl.store(
            h_base + rows[:, None] * shm + (2 * R_EACH + offs_re)[None, :],
            h2.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h2,
            mask=hm_mask,
        )
    if N_LORA > 3:
        tl.store(
            h_base + rows[:, None] * shm + (3 * R_EACH + offs_re)[None, :],
            h3.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h3,
            mask=hm_mask,
        )
    tl.atomic_max(amax_ptr, local_max.to(tl.int32, bitcast=True))


@triton.jit(do_not_specialize=["M", "C", "stride_hs", "stride_hm", "stride_om"])
def _reduce_dense_lora_splits_kernel(
    h_buf_ptr,
    h_out_ptr,
    M,
    C,
    SK,
    stride_hs,
    stride_hm,
    stride_om,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reduce ``[SK, M, C]`` FP32 split-K LoRA-A partial sums into ``[M, C]``."""
    pid_r = tl.program_id(0).to(tl.int64)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    cols = tl.arange(0, BLOCK_C).to(tl.int64)
    mask = (rows < M.to(tl.int64))[:, None] & (cols < C.to(tl.int64))[None, :]
    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for s in range(SK):
        acc += tl.load(
            h_buf_ptr + s * stride_hs.to(tl.int64) + rows[:, None] * stride_hm.to(tl.int64) + cols[None, :],
            mask=mask,
            other=0.0,
        )
    tl.store(
        h_out_ptr + rows[:, None] * stride_om.to(tl.int64) + cols[None, :],
        acc.to(h_out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _prepare_delayed_nvfp4_amax_kernel(amax_ptr, snapshot_ptr):
    """Snapshot previous call's amax with 1.25x headroom, then reset next-step accumulator."""
    previous = tl.load(amax_ptr).to(tl.float32, bitcast=True)
    tl.store(snapshot_ptr, (previous * 1.25).to(tl.int32, bitcast=True))
    tl.store(amax_ptr, 0)


_dense_delayed_amax_cache: dict[
    tuple[int, int, int, bool, bool], tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor]
] = {}


def _fused_dense_nvfp4_quant_and_lora_a_impl(
    x: torch.Tensor,
    a_cs: list[torch.Tensor],
    *,
    gate: torch.Tensor | None,
    cache_weight: torch.Tensor | None,
    amax_mode: str,
    use_rht: bool,
) -> tuple[Any, torch.Tensor]:
    x_c = x if x.stride(1) == 1 else x.contiguous()
    m_rows, k_cols = x_c.shape
    n_lora = len(a_cs)
    ranks = [a.shape[0] for a in a_cs]
    r_tot = sum(ranks)
    rm = triton.cdiv(m_rows, 128)
    rk = triton.cdiv(k_cols, 64)
    k_half_pad = rk * 32
    q = torch.empty((m_rows, k_half_pad), device=x_c.device, dtype=torch.uint8)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x_c.device, dtype=torch.float8_e4m3fn)

    if m_rows == 0:
        pts = torch.ones((1,), device=x_c.device, dtype=torch.float32)
        h_empty = torch.empty((0, r_tot), device=x_c.device, dtype=x_c.dtype)
        op = _QuackBlockScaledOperand(
            qdata=q.view(_QUACK_NVFP4.qdata_dtype),
            scale=sf,
            format=_QUACK_NVFP4,
            per_tensor_scale=pts,
            orig_dtype=x_c.dtype,
            quant_dim=-1,
        )
        return op, h_empty

    g_c = (gate if gate.stride(1) == 1 else gate.contiguous()) if gate is not None else x_c
    r_each = ranks[0]
    r_pad = max(16, triton.next_power_of_2(r_each))
    m_blocks = rm * 4
    target_sk = 1 if m_blocks >= 192 else (2 if m_blocks >= 96 else 4)
    split_k = min(target_sk, rk)
    rk_chunk = triton.cdiv(rk, split_k)
    actual_sk = triton.cdiv(rk, rk_chunk)
    direct_h = actual_sk == 1

    h_fast = torch.empty((m_rows, r_tot), device=x_c.device, dtype=x_c.dtype)
    h_buf = h_fast if direct_h else torch.empty((actual_sk, m_rows, r_tot), device=x_c.device, dtype=torch.float32)
    h_row_stride = h_buf.stride(1) if not direct_h else h_buf.stride(0)
    pts = torch.empty((1,), device=x_c.device, dtype=torch.float32)

    use_delayed = amax_mode == "delayed" and cache_weight is not None
    cache_key = (id(cache_weight), m_rows, k_cols, gate is not None, use_rht) if use_delayed else None
    cached = _dense_delayed_amax_cache.get(cache_key) if cache_key is not None else None
    if cached is not None and cached[0]() is not cache_weight:
        cached = None
    if use_delayed and cached is None and x_c.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm fused dense NVFP4 delayed amax outside CUDA Graph capture")
    if cached is None:
        amax_i32 = torch.zeros((1,), device=x_c.device, dtype=torch.int32)
        scale_i32 = amax_i32
    else:
        amax_i32 = cached[1]
        scale_i32 = torch.empty_like(amax_i32)
        _prepare_delayed_nvfp4_amax_kernel[(1,)](amax_i32, scale_i32)

    a0 = a_cs[0]
    a1 = a_cs[1] if n_lora > 1 else a0
    a2 = a_cs[2] if n_lora > 2 else a0
    a3 = a_cs[3] if n_lora > 3 else a0
    aligned_8 = (
        (x_c.data_ptr() % 16 == 0)
        and (x_c.stride(0) % 8 == 0)
        and (g_c.data_ptr() % 16 == 0)
        and (g_c.stride(0) % 8 == 0)
        and all((a.data_ptr() % 16 == 0) and (a.stride(0) % 8 == 0) for a in a_cs)
        and (h_row_stride % 8 == 0)
        and (k_cols % 8 == 0)
    )
    _fused_dense_nvfp4_amax_lora_kernel[(m_blocks, actual_sk)](
        x_c,
        g_c,
        a0,
        a1,
        a2,
        a3,
        amax_i32,
        scale_i32,
        pts,
        q,
        sf,
        h_buf,
        m_rows,
        k_cols,
        r_each,
        rm,
        rk,
        rk_chunk,
        x_c.stride(0),
        g_c.stride(0),
        a0.stride(0),
        a1.stride(0),
        a2.stride(0),
        a3.stride(0),
        h_buf.stride(0) if not direct_h else 0,
        h_row_stride,
        N_LORA=n_lora,
        R_PAD=r_pad,
        GATED=gate is not None,
        USE_RHT=use_rht,
        QUANT=cached is not None,
        DIRECT_H=direct_h,
        ALIGNED_8=aligned_8,
        K_DIV_64=(k_cols % 64 == 0),
        # Four 32-row programs fill one 128-row scale tile, so only a full tile count launches no padded program.
        M_DIV_32=(m_rows % 128 == 0),
        USE_PTX=x_c.is_cuda,
        num_warps=4 if (r_pad <= 32 and n_lora <= 2) else 8,
        num_stages=1,
    )
    if not direct_h:
        block_r_red = 64
        _reduce_dense_lora_splits_kernel[(triton.cdiv(m_rows, block_r_red), 1)](
            h_buf,
            h_fast,
            m_rows,
            r_tot,
            actual_sk,
            h_buf.stride(0),
            h_buf.stride(1),
            h_fast.stride(0),
            BLOCK_R=block_r_red,
            BLOCK_C=max(16, triton.next_power_of_2(r_tot)),
            num_warps=4,
        )
    if cached is None:
        _quantize_2d_nvfp4_fwd_blocked_kernel[(m_blocks, rk)](
            x_c,
            g_c,
            amax_i32,
            pts,
            q,
            sf,
            m_rows,
            k_cols,
            k_half_pad,
            rm,
            rk,
            x_c.stride(0),
            x_c.stride(1),
            g_c.stride(0),
            SCALE_MODE=1,
            USE_PTX=x_c.is_cuda,
            CONTIG_K=True,
            GATED=gate is not None,
            USE_RHT=use_rht,
            ALIGNED_XM=(x_c.data_ptr() % 16 == 0 and x_c.stride(0) % 8 == 0),
            ALIGNED_K8=(k_cols % 8) == 0,
            RK_PER_CTA=1,
            num_warps=4,
            num_stages=2,
        )
        if use_delayed and cache_key is not None and cache_weight is not None:
            _dense_delayed_amax_cache[cache_key] = (weakref.ref(cache_weight), amax_i32)
            weakref.finalize(cache_weight, _dense_delayed_amax_cache.pop, cache_key, None)
    operand = _QuackBlockScaledOperand(
        qdata=q.view(_QUACK_NVFP4.qdata_dtype),
        scale=sf,
        format=_QUACK_NVFP4,
        per_tensor_scale=pts,
        orig_dtype=x_c.dtype,
        quant_dim=-1,
    )
    return operand, h_fast


def fused_dense_nvfp4_quant_and_lora_a(
    x: torch.Tensor,
    a: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    cache_weight: torch.Tensor | None = None,
    amax_mode: str = "exact",
    use_rht: bool = False,
) -> tuple[Any, torch.Tensor]:
    """Fuse 4/6 NVFP4 (optional RHT16 & SigmoidGate) activation quantization with BF16 LoRA-A."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for fused NVFP4 forward")
    if amax_mode not in ("exact", "delayed"):
        raise ValueError(f"Unknown dense NVFP4 amax mode: {amax_mode}")
    if x.dtype != torch.bfloat16 or a.dtype != x.dtype:
        raise ValueError("Fused dense NVFP4 requires BF16 inputs and LoRA-A weights")
    if gate is not None and (gate.dtype != x.dtype or gate.shape != x.shape):
        raise ValueError("Fused gated dense NVFP4 requires BF16 gate matching the input shape")
    if a.shape[1] != x.shape[1]:
        raise ValueError("Fused dense NVFP4 LoRA-A requires matching K")
    a_c = a if a.stride(1) == 1 else a.contiguous()
    r_tot = a_c.shape[0]
    if r_tot <= 64:
        return _fused_dense_nvfp4_quant_and_lora_a_impl(
            x, [a_c], gate=gate, cache_weight=cache_weight, amax_mode=amax_mode, use_rht=use_rht
        )
    op, h_fast = _fused_dense_nvfp4_quant_and_lora_a_impl(
        x, [a_c[:64]], gate=gate, cache_weight=cache_weight, amax_mode=amax_mode, use_rht=use_rht
    )
    x_eff = (x.float() * torch.sigmoid(gate.float())).to(x.dtype) if gate is not None else x
    h_tail = torch.mm(x_eff, a_c[64:].t())
    return op, torch.cat((h_fast, h_tail), dim=-1)


def fused_dense_nvfp4_quant_and_lora_a_ptrs(
    x: torch.Tensor,
    a_weights: tuple[torch.Tensor, ...] | list[torch.Tensor],
    *,
    cache_weight: torch.Tensor | None = None,
    amax_mode: str = "exact",
    use_rht: bool = False,
) -> tuple[Any, torch.Tensor]:
    """Zero-cat multi-pointer 4/6 NVFP4 (+ optional RHT16) quant + LoRA-A for up to 4 adapters."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for fused NVFP4 forward")
    n_lora = len(a_weights)
    if n_lora == 1:
        return fused_dense_nvfp4_quant_and_lora_a(
            x, a_weights[0], cache_weight=cache_weight, amax_mode=amax_mode, use_rht=use_rht
        )
    ranks = tuple(a.shape[0] for a in a_weights)
    r_each = ranks[0]
    r_tot = sum(ranks)
    if (
        n_lora > 4
        or r_tot > 64
        or any(rk != r_each for rk in ranks)
        or (r_each & (r_each - 1)) != 0
        or any(a.dtype != x.dtype or a.shape[1] != x.shape[1] for a in a_weights)
    ):
        a_cat = torch.cat(list(a_weights), dim=0)
        return fused_dense_nvfp4_quant_and_lora_a(
            x, a_cat, cache_weight=cache_weight, amax_mode=amax_mode, use_rht=use_rht
        )
    a_cs = [a if a.stride(1) == 1 else a.contiguous() for a in a_weights]
    return _fused_dense_nvfp4_quant_and_lora_a_impl(
        x, a_cs, gate=None, cache_weight=cache_weight, amax_mode=amax_mode, use_rht=use_rht
    )


def apply_rht16(x: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch block-16 Bent-Sign RHT along the last dimension matching ``_fwht16_rht_f32``."""
    k = x.shape[-1]
    pad = (-k) % 16
    x_f = x.float()
    if pad:
        x_f = torch.nn.functional.pad(x_f, (0, pad))
    idx = torch.arange(16, device=x.device)
    bent = ((idx & 1) & ((idx >> 1) & 1)) ^ (((idx >> 2) & 1) & ((idx >> 3) & 1))
    sign16 = torch.where(bent != 0, -1.0, 1.0).to(dtype=torch.float32, device=x.device)
    v = x_f.reshape(-1, 16) * sign16.unsqueeze(0)
    for _ in range(4):
        a = v[:, 0::2]
        b = v[:, 1::2]
        v = torch.cat((a + b, a - b), dim=1)
    out = (v * 0.25).reshape(*x_f.shape[:-1], x_f.shape[-1])
    if pad:
        out = out[..., :k]
    return out.to(x.dtype)


def quantize_2d_nvfp4_bwd_sr_blocked(x: torch.Tensor, *, use_e4m3_ceil: bool = True, rk_per_cta: int = 1):
    """Quantize 2D ``[M, K]`` gradient into an unbiased Philox-SR ``BlockScaledOperand(NVFP4)``."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for quantize_2d_nvfp4_bwd_sr_blocked")
    if x.stride(1) != 1:
        x = x.contiguous()
    m_rows, k_cols = x.shape
    rm = (m_rows + 127) // 128
    rk = (k_cols + 63) // 64
    k_half_pad = rk * 32
    dev_idx = x.device.index if x.device.index is not None else 0
    _, _, num_sms = _device_sm_info(dev_idx) if x.is_cuda else (0, 0, 1)
    seed_counter = _ensure_sr_seed_counter(x.device)
    amax_i32 = _launch_dense_absmax_i32(x, num_sms, sr_seed_ptr=seed_counter)
    pts = torch.empty((1,), device=x.device, dtype=torch.float32)
    q_u8 = torch.empty((m_rows, k_half_pad), device=x.device, dtype=torch.uint8)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x.device, dtype=torch.float8_e4m3fn)
    contig_k = x.stride(1) == 1
    aligned_xm = contig_k and (x.data_ptr() % 16 == 0) and (x.stride(0) % 8 == 0)
    aligned_k8 = (k_cols % 8) == 0
    eff_rk = rk_per_cta if (rk_per_cta > 1 and rk >= rk_per_cta) else 1
    _quantize_2d_nvfp4_bwd_sr_blocked_kernel[(rm * 4, triton.cdiv(rk, eff_rk))](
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
        USE_E4M3_CEIL=use_e4m3_ceil,
        USE_PTX=x.is_cuda,
        CONTIG_K=contig_k,
        ALIGNED_XM=aligned_xm,
        ALIGNED_K8=aligned_k8,
        RK_PER_CTA=eff_rk,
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
    if mode == "nvfp4_rht16":
        return "nvfp4_rht16", "nvfp4"
    if mode == "mxfp8_fwd_nvfp4_bwd":
        return "mxfp8", "nvfp4"
    if mode == "nvfp4_fwd_mxfp8_bwd":
        return "nvfp4", "mxfp8"
    if mode == "nvfp4_rht16_fwd_mxfp8_bwd":
        return "nvfp4_rht16", "mxfp8"
    if mode == "bf16_fwd_mxfp8_bwd":
        return "bf16", "mxfp8"
    if mode == "bf16_fwd_nvfp4_bwd":
        return "bf16", "nvfp4"
    if mode == "nvfp4_fwd_bf16_bwd":
        return "nvfp4", "bf16"
    if mode == "nvfp4_rht16_fwd_bf16_bwd":
        return "nvfp4_rht16", "bf16"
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
    free_bytes = cached_free_vram_bytes(w.device, min_free_bytes=min_free_vram_bytes)
    if free_bytes < min_free_vram_bytes:
        return None
    fwd_fmt, bwd_fmt = _split_mode(mode)
    try:
        with torch.no_grad():
            w_det = w.detach().contiguous()
            op_w_fwd: Any = None
            if fwd_fmt != "bf16":
                w_fwd_src = torch.nn.functional.pad(w_det, (0, 0, 0, n_pad - n_out)) if n_pad > n_out else w_det
                if fwd_fmt in ("nvfp4", "nvfp4_rht16"):
                    op_w_fwd = quantize_2d_nvfp4_fwd_blocked(w_fwd_src, use_rht=(fwd_fmt == "nvfp4_rht16")).mT
                else:
                    op_w_fwd = quantize_2d_mxfp8_blocked(w_fwd_src).mT
            op_wt_bwd: Any = None
            if bwd_fmt != "bf16":
                wt_det = w_det.t().contiguous()
                op_wt_bwd = (
                    quantize_2d_nvfp4_fwd_blocked(wt_det).mT
                    if bwd_fmt == "nvfp4"
                    else quantize_2d_mxfp8_blocked(wt_det).mT
                )
            if bwd_fmt == "nvfp4":
                # Pre-allocate persistent Philox seed counter outside CUDA Graph capture.
                _ensure_sr_seed_counter(w.device)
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


def dense_lowp_mm_fwd_from_operand(
    op_x,
    pair: DenseLowpWeightPair,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Compute ``op_x @ w^T`` from a pre-quantized activation operand; zero-copy slices padded ``N``."""
    out = _run_blockscaled_dense_gemm(op_x, pair.op_w_fwd, out_dtype=out_dtype, colfax_cfg=colfax_cfg)
    if pair.n_pad > pair.n_out:
        return out[:, : pair.n_out]
    return out


def dense_lowp_mm_fwd(
    x_2d: torch.Tensor,
    pair: DenseLowpWeightPair,
    *,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Compute ``x_2d @ w^T`` using ``pair.fwd_fmt`` (4/6 NVFP4, RHT16 NVFP4, or MXFP8); slices padded ``N``."""
    if pair.fwd_fmt in ("nvfp4", "nvfp4_rht16"):
        op_x = quantize_2d_nvfp4_fwd_blocked(x_2d, use_rht=(pair.fwd_fmt == "nvfp4_rht16"))
    else:
        op_x = quantize_2d_mxfp8_blocked(x_2d)
    return dense_lowp_mm_fwd_from_operand(op_x, pair, out_dtype=x_2d.dtype, colfax_cfg=colfax_cfg)


def dense_lowp_mm_bwd(
    dy_2d: torch.Tensor,
    pair: DenseLowpWeightPair,
    *,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Compute ``dy_2d @ w`` using ``pair.bwd_fmt`` (unbiased Philox-SR NVFP4 or MXFP8)."""
    op_dy = quantize_2d_nvfp4_bwd_sr_blocked(dy_2d) if pair.bwd_fmt == "nvfp4" else quantize_2d_mxfp8_blocked(dy_2d)
    return _run_blockscaled_dense_gemm(op_dy, pair.op_wt_bwd, out_dtype=dy_2d.dtype, colfax_cfg=colfax_cfg)


def dense_lowp_mm_bwd_mxfp8_prequant(
    q_f8: torch.Tensor,
    sf_u8: torch.Tensor,
    pair: DenseLowpWeightPair,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Compute ``dy_2d @ w`` from pre-quantized SM120 MXFP8 ``(q_f8, sf_u8)`` without materializing BF16 ``dy_2d``."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for dense_lowp_mm_bwd_mxfp8_prequant")
    op_dy = _QuackBlockScaledOperand(q_f8, sf_u8.view(torch.float8_e8m0fnu), _QUACK_MXFP8_E4M3)
    return _run_blockscaled_dense_gemm(op_dy, pair.op_wt_bwd, out_dtype=out_dtype, colfax_cfg=colfax_cfg)


def dense_lowp_mm_bwd_nvfp4_prequant(
    q_u8: torch.Tensor,
    sf_fp8: torch.Tensor,
    pts: torch.Tensor,
    pair: DenseLowpWeightPair,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    colfax_cfg: ColfaxDenseConfig | None = None,
) -> torch.Tensor:
    """Compute ``dy_2d @ w`` from pre-quantized SM120 NVFP4 ``(q_u8, sf_fp8, pts)`` without BF16 ``dy_2d``."""
    if not _HAS_QUACK_BLOCKSCALED:
        raise RuntimeError("quack blockscaled is required for dense_lowp_mm_bwd_nvfp4_prequant")
    op_dy = _QuackBlockScaledOperand(
        qdata=q_u8.view(_QUACK_NVFP4.qdata_dtype),
        scale=sf_fp8,
        format=_QUACK_NVFP4,
        per_tensor_scale=pts,
        orig_dtype=out_dtype,
        quant_dim=-1,
    )
    return _run_blockscaled_dense_gemm(op_dy, pair.op_wt_bwd, out_dtype=out_dtype, colfax_cfg=colfax_cfg)


class _DenseLowpLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        pair: DenseLowpWeightPair,
        colfax_cfg: ColfaxDenseConfig | None,
    ):
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        out = (
            torch.mm(x_2d, weight.t())
            if pair.fwd_fmt == "bf16" or pair.op_w_fwd is None
            else dense_lowp_mm_fwd(x_2d, pair, colfax_cfg=colfax_cfg)
        )
        ctx.save_for_backward(weight)
        ctx.pair = pair
        ctx.colfax_cfg = colfax_cfg
        ctx.x_shape = x_shape
        return out.reshape(*x_shape[:-1], pair.n_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (weight,) = ctx.saved_tensors
        dy_2d = grad_out.reshape(-1, ctx.pair.n_out)
        dx_2d = (
            torch.mm(dy_2d, weight)
            if ctx.pair.bwd_fmt == "bf16" or ctx.pair.op_wt_bwd is None
            else dense_lowp_mm_bwd(dy_2d, ctx.pair, colfax_cfg=ctx.colfax_cfg)
        )
        return dx_2d.reshape(ctx.x_shape), None, None, None


def _resolve_lm_head_chunk_rows(n_active: int, base_chunk_rows: int, free_bytes: int | None) -> int:
    """Choose ``lm_head`` chunk size from ``(n_active, free_bytes)``: 2048 when ``>= 2048`` & ``>= 6 GiB`` free."""
    if free_bytes is None or n_active <= base_chunk_rows:
        return base_chunk_rows
    if n_active >= _LM_HEAD_LARGE_CHUNK_ROWS and free_bytes >= _LM_HEAD_LARGE_CHUNK_MIN_FREE_VRAM_BYTES:
        return max(base_chunk_rows, _LM_HEAD_LARGE_CHUNK_ROWS)
    if free_bytes >= _DENSE_LOWP_MIN_FREE_VRAM_BYTES:
        return max(base_chunk_rows, _LM_HEAD_CHUNK_ROWS)
    return base_chunk_rows


def clear_lm_head_bf16_pad_cache() -> None:
    """Release cached padded BF16 ``lm_head`` weights so large-sequence runs reclaim full VRAM."""
    _lm_head_bf16_pad_cache.clear()


def get_lm_head_bf16_padded_weight(
    w: torch.Tensor,
    *,
    pad_out_multiple: int = 8,
    min_free_vram_bytes: int = _DENSE_LOWP_MIN_FREE_VRAM_BYTES,
) -> torch.Tensor | None:
    """Return cached ``align8`` zero-padded BF16 ``lm_head`` weight (e.g. ``200058 -> 200064``) for SM120 ``nvjet``."""
    if not w.is_cuda or w.dtype != torch.bfloat16 or w.requires_grad or w.dim() != 2 or hasattr(w, "_local_tensor"):
        return None
    n_out, k_in = w.shape
    if (n_out % 8) == 0:
        return w
    n_pad = _padded_out_features(n_out, pad_out_multiple)
    if n_pad is None:
        return None
    cache_key = (id(w), n_pad)
    version_key = (w.data_ptr(), w._version, n_out, k_in, w.device)
    cached = _lm_head_bf16_pad_cache.get(cache_key)
    if cached is not None and cached[0] == version_key:
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        return None
    free_bytes = cached_free_vram_bytes(w.device, min_free_bytes=min_free_vram_bytes)
    if free_bytes < min_free_vram_bytes:
        return None
    with torch.no_grad():
        w_pad = torch.nn.functional.pad(w.detach().contiguous(), (0, 0, 0, n_pad - n_out))
    _lm_head_bf16_pad_cache[cache_key] = (version_key, w_pad)
    weakref.finalize(w, _lm_head_bf16_pad_cache.pop, cache_key, None)
    return w_pad


def get_lm_head_lowp_weight_pair(
    w: torch.Tensor,
    n_active: int,
    *,
    base_chunk_rows: int = 512,
) -> tuple[DenseLowpWeightPair | None, int]:
    """Return ``(pair, eff_chunk_rows)`` for frozen ``lm_head`` (exact BF16 fwd + lowp bwd for ``min//2 <= n < min``)."""
    mode = lm_head_lowp_mode()
    if mode == "off":
        return None, base_chunk_rows
    fwd_fmt, bwd_fmt = _split_mode(mode)
    if bwd_fmt == "nvfp4" and n_active < lm_head_nvfp4_bwd_min_tokens():
        mode = "mxfp8" if fwd_fmt == "mxfp8" else f"{fwd_fmt}_fwd_mxfp8_bwd"
    min_tokens = lm_head_lowp_min_tokens()
    if n_active >= min_tokens:
        eff_mode = mode
        fwd_fmt, _ = _split_mode(eff_mode)
        if fwd_fmt != "bf16":
            clear_lm_head_bf16_pad_cache()
    else:
        bwd_only_min = max(_LM_HEAD_BWD_ONLY_MIN_TOKENS, min_tokens // 2)
        if n_active < bwd_only_min:
            return None, base_chunk_rows
        _, bwd_fmt = _split_mode(mode)
        if bwd_fmt == "bf16":
            return None, base_chunk_rows
        eff_mode = f"bf16_fwd_{bwd_fmt}_bwd"
    pair = get_dense_lowp_weight_pair(
        w,
        mode=eff_mode,
        min_free_vram_bytes=_DENSE_LOWP_MIN_FREE_VRAM_BYTES,
        pad_out_multiple=_LM_HEAD_PAD_OUT_MULTIPLE,
    )
    if pair is None:
        return None, base_chunk_rows
    free_bytes = (
        cached_free_vram_bytes(w.device, min_free_bytes=_DENSE_LOWP_MIN_FREE_VRAM_BYTES)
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
    return _DenseLowpLinearFn.apply(x, weight, pair, colfax_cfg)


__all__ = [
    "ColfaxDenseConfig",
    "DenseFwdCallSite",
    "DenseLowpWeightPair",
    "apply_rht16",
    "clear_lm_head_bf16_pad_cache",
    "dense_lowp_linear",
    "dense_lowp_min_tokens",
    "dense_lowp_mm_bwd",
    "dense_lowp_mm_bwd_mxfp8_prequant",
    "dense_lowp_mm_bwd_nvfp4_prequant",
    "dense_lowp_mm_fwd",
    "dense_lowp_mm_fwd_from_operand",
    "dense_lowp_mode",
    "dense_nvfp4_bwd_min_tokens",
    "dense_nvfp4_min_tokens",
    "dense_nvfp4_proj_mode",
    "fused_dense_nvfp4_quant_and_lora_a",
    "fused_dense_nvfp4_quant_and_lora_a_ptrs",
    "get_dense_lowp_weight_pair",
    "get_lm_head_bf16_padded_weight",
    "get_lm_head_lowp_weight_pair",
    "lm_head_lowp_min_tokens",
    "lm_head_lowp_mode",
    "quantize_2d_mxfp8_blocked",
    "quantize_2d_nvfp4_bwd_sr_blocked",
    "quantize_2d_nvfp4_fwd_blocked",
    "resolve_dense_proj_pair_mode",
    "resolve_inkling_dense_proj_pair_mode",
]
