"""Native Blackwell ``sm_120`` block-scaled MXFP8 (``MmaMXF8Op``) and NVFP4 (``MmaMXF4NVF4Op``) dense GEMM engine
for frozen LoRA base weights. Keeps ``state_dict`` untouched, runs BF16 LoRA adapters intact, uses unbiased Philox
stochastic rounding in backward, and pre-warms caches and kernels at load time for static CUDA Graph capture."""

from __future__ import annotations

import functools
import logging
import weakref
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.env import (
    sm120_dense_lowp_bwd_sr,
    sm120_dense_lowp_min_free_gb,
    sm120_dense_lowp_min_rows,
    sm120_dense_lowp_mode,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

_MXFP8_BLOCK_SIZE = 32
_NVFP4_BLOCK_SIZE = 16
_SF_ROW_TILE = 128
_MXFP8_K_ALIGN = 128
_NVFP4_K_ALIGN = 64
_OUT_ALIGN = 128
_FP8_E4M3_MAX = 448.0
_FP4_E2M1_MAX = 6.0
_NVFP4_MIN_SCALE = 0.001953125
_NVFP4_PTS_MIN = 1e-12
_DECIMAL_GB = 1_000_000_000
_NVFP4_MAG_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_NVFP4_RN_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_MODE_FORMATS: dict[str, tuple[str, str]] = {
    "hybrid": ("mxfp8", "nvfp4"),
    "mxfp8": ("mxfp8", "mxfp8"),
    "nvfp4": ("nvfp4", "nvfp4"),
}

# Weakref-finalized frozen weight caches keyed by id(weight) -> (fingerprint, entry_or_none); never alters state_dict.
_dense_weight_cache: dict[int, tuple[tuple, _CachedDenseWeight | None]] = {}
_sr_seed_counters: dict[int, torch.Tensor] = {}
_warmed_gemm_variants: set[tuple[int, str, str, bool, bool]] = set()


@dataclass(frozen=True)
class _QuantizedMatrix:
    """Blocked-SF quantized 2-D matrix ``[rows, cols]`` quantized along ``cols`` (``quant_dim=-1``)."""

    qdata: torch.Tensor
    scale: torch.Tensor
    quant_format: str
    per_tensor_scale: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        extra = 0 if self.per_tensor_scale is None else self.per_tensor_scale.numel() * self.per_tensor_scale.element_size()
        return (
            self.qdata.numel() * self.qdata.element_size()
            + self.scale.numel() * self.scale.element_size()
            + extra
        )


@dataclass(frozen=True)
class _CachedDenseWeight:
    """Pre-quantized forward ``W [N, K]`` and transposed backward ``W^T [K, N]`` for one frozen base weight."""

    fingerprint: tuple
    fwd: _QuantizedMatrix
    bwd_t: _QuantizedMatrix

    @property
    def nbytes(self) -> int:
        return self.fwd.nbytes + self.bwd_t.nbytes


@functools.lru_cache(maxsize=8)
def _device_capability(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return props.major, props.minor


@functools.lru_cache(maxsize=1)
def _has_quack_blockscaled() -> bool:
    """Whether ``quack`` block-scaled MXFP8/NVFP4 dense ``gemm`` is importable."""
    try:
        import quack.gemm_interface  # noqa: F401, PLC0415
        from quack.blockscaled.operand import MXFP8_E4M3, NVFP4, BlockScaledOperand  # noqa: F401, PLC0415
    except Exception:
        return False
    return True


def is_sm120_cuda_device(device: torch.device | int | None = None) -> bool:
    """Whether ``device`` (or current CUDA device) is workstation Blackwell ``sm_120`` (major == 12)."""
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
    major, _ = _device_capability(idx)
    return major == 12


def _resolve_formats(mode: str | None = None) -> tuple[str, str] | None:
    resolved = sm120_dense_lowp_mode() if mode is None else mode
    return _MODE_FORMATS.get(resolved)


def _min_k_align(quant_format: str) -> int:
    return _MXFP8_K_ALIGN if quant_format == "mxfp8" else _NVFP4_K_ALIGN


def _weight_fingerprint(weight: torch.Tensor, fwd_fmt: str, bwd_fmt: str) -> tuple:
    return (weight.data_ptr(), weight._version, weight.dtype, weight.device, tuple(weight.shape), fwd_fmt, bwd_fmt)


def supports_sm120_dense_lowp_weight(weight: torch.Tensor, *, mode: str | None = None) -> bool:
    """Whether frozen dense ``weight [N, K]`` qualifies for native ``sm_120`` block-scaled caching."""
    formats = _resolve_formats(mode)
    if formats is None or not _HAS_TRITON or not _has_quack_blockscaled():
        return False
    if (
        weight.ndim != 2
        or weight.requires_grad
        or not weight.is_cuda
        or weight.dtype != torch.bfloat16
        or type(weight.data) is not torch.Tensor
        or weight.layout != torch.strided
        or getattr(weight, "is_quantized", False)
    ):
        return False
    if not is_sm120_cuda_device(weight.device):
        return False
    fwd_fmt, bwd_fmt = formats
    out_features, in_features = weight.shape
    if out_features == 0 or in_features == 0:
        return False
    if out_features % _OUT_ALIGN != 0 or in_features % _OUT_ALIGN != 0:
        return False
    return (
        in_features % _min_k_align(fwd_fmt) == 0
        and out_features % _min_k_align(bwd_fmt) == 0
    )


def supports_sm120_dense_lowp(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    mode: str | None = None,
) -> bool:
    """Whether ``x_2d @ weight.T [+ bias]`` should run on native ``sm_120`` MXFP8/NVFP4 Tensor Cores."""
    if x_2d.ndim != 2 or not x_2d.is_cuda or x_2d.dtype != torch.bfloat16:
        return False
    if x_2d.shape[0] < sm120_dense_lowp_min_rows():
        return False
    if bias is not None and (
        bias.ndim != 1
        or bias.requires_grad
        or bias.device != weight.device
        or bias.dtype != torch.bfloat16
        or bias.shape[0] != weight.shape[0]
    ):
        return False
    return supports_sm120_dense_lowp_weight(weight, mode=mode)


# ---------------------------------------------------------------------------
# Pure-PyTorch Reference Blocked-SF Packing, Quantization & Dequantization
# ---------------------------------------------------------------------------


def pack_blocked_scales_2d(scale_2d: torch.Tensor) -> torch.Tensor:
    """Pack ``[rows, sf_k]`` scales into canonical ``sm_120`` ``(rm, rk, 32, 4, 4)`` 512 B blocked atoms."""
    if scale_2d.ndim != 2:
        raise ValueError(f"pack_blocked_scales_2d expects a 2-D scale tensor, got shape {tuple(scale_2d.shape)}")
    orig_dtype = scale_2d.dtype
    rows, sf_k = scale_2d.shape
    rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    rk = (sf_k + 3) // 4
    rows_pad = rm * _SF_ROW_TILE
    sf_k_pad = rk * 4
    u8 = scale_2d.contiguous().view(torch.uint8)
    if rows_pad != rows or sf_k_pad != sf_k:
        padded = torch.zeros((rows_pad, sf_k_pad), dtype=torch.uint8, device=scale_2d.device)
        padded[:rows, :sf_k] = u8
    else:
        padded = u8
    blocks = padded.view(rm, _SF_ROW_TILE, rk, 4).permute(0, 2, 1, 3)
    blocks = blocks.reshape(rm, rk, 4, 32, 4).transpose(2, 3).contiguous()
    return blocks.view(orig_dtype)


def unpack_blocked_scales_2d(blocked: torch.Tensor, rows: int, sf_k: int) -> torch.Tensor:
    """Unpack ``(rm, rk, 32, 4, 4)`` blocked scales back to ``[rows, sf_k]``."""
    if blocked.ndim != 5 or tuple(blocked.shape[2:]) != (32, 4, 4):
        raise ValueError(f"unpack_blocked_scales_2d expects (rm, rk, 32, 4, 4), got {tuple(blocked.shape)}")
    orig_dtype = blocked.dtype
    rm, rk = blocked.shape[0], blocked.shape[1]
    u8 = blocked.contiguous().view(torch.uint8)
    u8 = u8.transpose(2, 3).reshape(rm, rk, _SF_ROW_TILE, 4)
    u8 = u8.permute(0, 2, 1, 3).reshape(rm * _SF_ROW_TILE, rk * 4)
    return u8[:rows, :sf_k].contiguous().view(orig_dtype)


def _compute_e8m0_rceil_ref(amax_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """OCP MX RCEIL E8M0 biased exponent in ``[1, 253]`` and exact ``inv_scale`` fp32."""
    ratio = (amax_f32 * (1.0 / _FP8_E4M3_MAX)).contiguous()
    ratio_i32 = ratio.view(torch.int32)
    exp_biased = (ratio_i32 >> 23) & 0xFF
    has_frac = (ratio_i32 & 0x7FFFFF) != 0
    code = (exp_biased + has_frac.to(torch.int32)).clamp(min=1, max=253)
    inv_scale = ((254 - code) << 23).view(torch.float32)
    return code.to(torch.uint8), inv_scale


def quantize_mxfp8_blocked_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-accurate reference MXFP8 (OCP MX RCEIL E8M0, block 32) quantizer returning ``(q_e4m3, sf_blocked_u8)``."""
    if x.ndim != 2 or x.shape[1] % _MXFP8_K_ALIGN != 0:
        raise ValueError(
            f"quantize_mxfp8_blocked_ref requires 2-D tensor with cols % {_MXFP8_K_ALIGN} == 0, got {tuple(x.shape)}"
        )
    rows, cols = x.shape
    x_f32 = x.float().reshape(rows, cols // _MXFP8_BLOCK_SIZE, _MXFP8_BLOCK_SIZE)
    amax = x_f32.abs().amax(dim=-1)
    code_u8, inv_scale = _compute_e8m0_rceil_ref(amax)
    q_f8 = (x_f32 * inv_scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q_f8.reshape(rows, cols).contiguous(), pack_blocked_scales_2d(code_u8)


def dequantize_mxfp8_blocked_ref(q_f8: torch.Tensor, sf_blocked: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 ``(q_e4m3, (rm, rk, 32, 4, 4) E8M0)`` to fp32 ``[rows, cols]``."""
    rows, cols = q_f8.shape
    code_u8 = unpack_blocked_scales_2d(sf_blocked.view(torch.uint8), rows, cols // _MXFP8_BLOCK_SIZE)
    scale_f32 = (code_u8.to(torch.int32) << 23).view(torch.float32)
    q_blk = q_f8.float().reshape(rows, cols // _MXFP8_BLOCK_SIZE, _MXFP8_BLOCK_SIZE)
    return (q_blk * scale_f32.unsqueeze(-1)).reshape(rows, cols)


def _encode_e2m1_nibbles_ref(values_f32: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even encode fp32 values onto 4-bit E2M1 nibbles (bit 3 = sign, bits 2:0 = magnitude index)."""
    sign = (values_f32 < 0).to(torch.uint8) << 3
    ax = values_f32.abs().clamp(max=_FP4_E2M1_MAX)
    idx = torch.zeros_like(sign)
    # Tie-to-even boundaries for E2M1: 0.25->0, 0.75->1.0(2), 1.25->1.0(2), 1.75->2.0(4), 2.5->2.0(4), 3.5->4.0(6), 5.0->4.0(6)
    even_ties = (False, True, False, True, False, True, False)
    for level_idx, (thr, tie_up) in enumerate(zip(_NVFP4_RN_THRESHOLDS, even_ties, strict=True), start=1):
        mask = (ax >= thr) if tie_up else (ax > thr)
        idx = torch.where(mask, torch.full_like(idx, level_idx), idx)
    return sign | idx


def _sr_e2m1_f32_ref(x: torch.Tensor, rand_u: torch.Tensor) -> torch.Tensor:
    """Exact unbiased stochastic rounding onto the E2M1 grid ``{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}``."""
    ax = x.abs()
    step = torch.where(ax < 2.0, 0.5, torch.where(ax < 4.0, 1.0, 2.0))
    lo = torch.floor(ax / step) * step
    prob = (ax - lo) / step
    q_mag = torch.where(ax >= _FP4_E2M1_MAX, torch.full_like(ax, _FP4_E2M1_MAX), torch.where(rand_u < prob, lo + step, lo))
    return torch.where(x < 0.0, -q_mag, q_mag)


def quantize_nvfp4_blocked_ref(
    x: torch.Tensor,
    *,
    use_sr: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-accurate reference NVFP4 (E2M1x2 packed uint8, block-16 E4M3 scales, fp32 per-tensor scale) quantizer."""
    if x.ndim != 2 or x.shape[1] % _NVFP4_K_ALIGN != 0:
        raise ValueError(
            f"quantize_nvfp4_blocked_ref requires 2-D tensor with cols % {_NVFP4_K_ALIGN} == 0, got {tuple(x.shape)}"
        )
    rows, cols = x.shape
    x_f32 = x.float()
    pts = (x_f32.abs().amax() / (_FP8_E4M3_MAX * _FP4_E2M1_MAX)).clamp(min=_NVFP4_PTS_MIN).reshape(1)
    inv_pts = 1.0 / pts
    x_blk = x_f32.reshape(rows, cols // _NVFP4_BLOCK_SIZE, _NVFP4_BLOCK_SIZE)
    amax = x_blk.abs().amax(dim=-1)
    sc_fp8 = (amax * (inv_pts / _FP4_E2M1_MAX)).clamp(min=_NVFP4_MIN_SCALE, max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    inv_sc = inv_pts / sc_fp8.float()
    x_scaled = (x_blk * inv_sc.unsqueeze(-1)).reshape(rows, cols)
    if use_sr:
        rand_u = torch.rand(x_scaled.shape, dtype=torch.float32, device=x.device, generator=generator)
        x_scaled = _sr_e2m1_f32_ref(x_scaled, rand_u)
    nibbles = _encode_e2m1_nibbles_ref(x_scaled).reshape(rows, cols // 2, 2)
    q_u8 = (nibbles[:, :, 0] | (nibbles[:, :, 1] << 4)).contiguous()
    sf_blocked = pack_blocked_scales_2d(sc_fp8)
    return q_u8, sf_blocked, pts


def dequantize_nvfp4_blocked_ref(q_u8: torch.Tensor, sf_blocked: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Dequantize packed NVFP4 ``(uint8 [rows, cols//2], (rm, rk, 32, 4, 4) E4M3, fp32 pts)`` to fp32."""
    rows, half_cols = q_u8.shape
    cols = half_cols * 2
    lo = q_u8 & 0x0F
    hi = (q_u8 >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(rows, cols)
    lut = torch.tensor(_NVFP4_MAG_LEVELS, dtype=torch.float32, device=q_u8.device)
    mag = lut[(nibbles & 0x07).long()]
    vals = torch.where((nibbles & 0x08) != 0, -mag, mag)
    sc_2d = unpack_blocked_scales_2d(sf_blocked, rows, cols // _NVFP4_BLOCK_SIZE).float()
    return (vals.reshape(rows, cols // _NVFP4_BLOCK_SIZE, _NVFP4_BLOCK_SIZE) * (sc_2d * pts).unsqueeze(-1)).reshape(
        rows, cols
    )


def sm120_dense_linear_fwd_ref(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    quant_format: str = "mxfp8",
) -> torch.Tensor:
    """Exact CPU/CUDA numerical reference matching SM120 ``MmaMXF8Op`` or ``MmaMXF4NVF4Op`` forward GEMM."""
    if quant_format == "mxfp8":
        qa, sfa = quantize_mxfp8_blocked_ref(x_2d)
        qw, sfw = quantize_mxfp8_blocked_ref(weight)
        out = torch.mm(dequantize_mxfp8_blocked_ref(qa, sfa), dequantize_mxfp8_blocked_ref(qw, sfw).t())
    elif quant_format == "nvfp4":
        qa, sfa, pts_a = quantize_nvfp4_blocked_ref(x_2d, use_sr=False)
        qw, sfw, pts_w = quantize_nvfp4_blocked_ref(weight, use_sr=False)
        out = torch.mm(
            dequantize_nvfp4_blocked_ref(qa, sfa, pts_a),
            dequantize_nvfp4_blocked_ref(qw, sfw, pts_w).t(),
        )
    else:
        raise ValueError(f"Unsupported SM120 dense quant_format={quant_format!r}")
    if bias is not None:
        out = out + bias.float()
    return out.to(x_2d.dtype)


def sm120_dense_linear_bwd_dx_ref(
    grad_out_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    quant_format: str = "nvfp4",
    use_sr: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Exact CPU/CUDA numerical reference matching SM120 ``MmaMXF8Op`` or SR ``MmaMXF4NVF4Op`` backward ``dX``."""
    wt = weight.t().contiguous()
    if quant_format == "mxfp8":
        qdy, sfdy = quantize_mxfp8_blocked_ref(grad_out_2d)
        qwt, sfwt = quantize_mxfp8_blocked_ref(wt)
        dx = torch.mm(dequantize_mxfp8_blocked_ref(qdy, sfdy), dequantize_mxfp8_blocked_ref(qwt, sfwt).t())
    elif quant_format == "nvfp4":
        qdy, sfdy, pts_dy = quantize_nvfp4_blocked_ref(grad_out_2d, use_sr=use_sr, generator=generator)
        qwt, sfwt, pts_wt = quantize_nvfp4_blocked_ref(wt, use_sr=False)
        dx = torch.mm(
            dequantize_nvfp4_blocked_ref(qdy, sfdy, pts_dy),
            dequantize_nvfp4_blocked_ref(qwt, sfwt, pts_wt).t(),
        )
    else:
        raise ValueError(f"Unsupported SM120 dense quant_format={quant_format!r}")
    return dx.to(grad_out_2d.dtype)


# ---------------------------------------------------------------------------
# Native Blackwell SM120 Triton Quantizers (Shape-Polymorphic, Zero-Memset)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _pack_e2m1x2_rn(lo_f32, hi_f32):
        """Blackwell PTX 9.2 hardware RN pack: ``lo_f32`` -> low nibble [3:0], ``hi_f32`` -> high nibble [7:4]."""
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
    def _e8m0_rceil_scale_and_inv(amax_f32):
        """OCP MX RCEIL E8M0 scale: ``code = ceil(log2(amax / 448.0)) + 127`` in ``[1, 253]`` and exact ``inv_scale``."""
        ratio_i32 = (amax_f32 * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exp_biased = (ratio_i32 >> 23) & 0xFF
        has_frac = (ratio_i32 & 0x7FFFFF) != 0
        code = tl.minimum(tl.maximum(exp_biased + has_frac.to(tl.int32), 1), 253)
        inv_scale = ((254 - code) << 23).to(tl.float32, bitcast=True)
        return code.to(tl.uint8), inv_scale

    @triton.jit
    def _quantize_2d_mxfp8_blocked_kernel(
        x_ptr,
        q_ptr,
        sf_ptr,
        M,
        K,
        RK,
    ):
        """Quantize ``[M, K]`` bf16 directly into MXFP8 e4m3 + ``sm_120`` ``(rm, rk, 32, 4, 4)`` E8M0 SF.
        Writes every byte of the blocked SF buffer including M-padding rows so callers allocate with ``torch.empty``."""
        pid_m = tl.program_id(0)
        rk_idx = tl.program_id(1).to(tl.int64)
        k_i64 = tl.zeros((), dtype=tl.int64) + K
        rk_i64 = tl.zeros((), dtype=tl.int64) + RK

        offs_r32 = tl.arange(0, 32)
        offs_k128 = tl.arange(0, 128)
        offs_k4 = tl.arange(0, 4)

        rows = pid_m * 32 + offs_r32
        m_mask = rows < M
        rows_i64 = rows.to(tl.int64)
        cols_i64 = (rk_idx * 128 + offs_k128).to(tl.int64)

        x_ptrs = x_ptr + rows_i64[:, None] * k_i64 + cols_i64[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

        x_blk = tl.reshape(x, [32, 4, 32])
        amax = tl.max(tl.abs(x_blk), axis=2)
        code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0),
            [32, 128],
        ).to(tl.float8e4nv)

        q_ptrs = q_ptr + rows_i64[:, None] * k_i64 + cols_i64[None, :]
        tl.store(q_ptrs, q_f8, mask=m_mask[:, None])

        rm_idx = (pid_m // 4).to(tl.int64)
        r4 = (pid_m % 4).to(tl.int64)
        sf_base = (rm_idx * rk_i64 + rk_idx) * 512 + r4 * 4
        sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
        sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
        tl.store(sf_ptrs, sc_out)

    @triton.jit
    def _quantize_2d_nvfp4_blocked_kernel(
        x_ptr,
        pts_ptr,
        q_ptr,
        sf_ptr,
        sr_seed_ptr,
        M,
        K,
        RK,
        USE_SR: tl.constexpr,
    ):
        """Quantize ``[M, K]`` bf16 directly into NVFP4 e2m1x2 + ``sm_120`` ``(rm, rk, 32, 4, 4)`` E4M3 SF.
        Writes every byte of the blocked SF buffer including M-padding rows so callers allocate with ``torch.empty``."""
        pid_m = tl.program_id(0)
        rk_idx = tl.program_id(1).to(tl.int64)
        k_i64 = tl.zeros((), dtype=tl.int64) + K
        k_half_i64 = k_i64 // 2
        rk_i64 = tl.zeros((), dtype=tl.int64) + RK

        inv_pts = 1.0 / tl.load(pts_ptr).to(tl.float32)
        sr_seed = tl.load(sr_seed_ptr) if USE_SR else 0

        offs_r32 = tl.arange(0, 32)
        offs_k64 = tl.arange(0, 64)
        offs_k32 = tl.arange(0, 32)
        offs_k4 = tl.arange(0, 4)

        rows = pid_m * 32 + offs_r32
        m_mask = rows < M
        rows_i64 = rows.to(tl.int64)
        cols_i64 = (rk_idx * 64 + offs_k64).to(tl.int64)

        x_ptrs = x_ptr + rows_i64[:, None] * k_i64 + cols_i64[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

        x_blk = tl.reshape(x, [32, 4, 16])
        amax = tl.max(tl.abs(x_blk), axis=2)
        sc_raw = amax * (inv_pts / 6.0)
        sc_clamped = tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
        sc_fp8 = sc_clamped.to(tl.float8e4nv)
        inv_sc = inv_pts / sc_fp8.to(tl.float32)
        x_scaled = x_blk * inv_sc[:, :, None]

        if USE_SR:
            elem_id64 = rows_i64[:, None] * k_i64 + cols_i64[None, :]
            lo32 = elem_id64.to(tl.uint32)
            hi32 = (elem_id64 >> 32).to(tl.uint32)
            elem_id = (lo32 ^ (hi32 * 0x9E3779B9)).to(tl.int32)
            u = tl.rand(sr_seed, elem_id)
            x_scaled = _sr_e2m1_f32(tl.reshape(x_scaled, [32, 64]), u)
        else:
            x_scaled = tl.reshape(x_scaled, [32, 64])

        x_pairs = tl.reshape(x_scaled, [32, 32, 2])
        lo, hi = tl.split(x_pairs)
        q_u8 = _pack_e2m1x2_rn(lo, hi)

        q_ptrs = q_ptr + rows_i64[:, None] * k_half_i64 + (rk_idx * 32 + offs_k32)[None, :].to(tl.int64)
        tl.store(q_ptrs, q_u8, mask=m_mask[:, None])

        rm_idx = (pid_m // 4).to(tl.int64)
        r4 = (pid_m % 4).to(tl.int64)
        sf_base = (rm_idx * rk_i64 + rk_idx) * 512 + r4 * 4
        sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
        sc_out = tl.where(m_mask[:, None], sc_fp8, tl.zeros((32, 4), dtype=tl.float8e4nv))
        tl.store(sf_ptrs, sc_out)


# ---------------------------------------------------------------------------
# CUDA Quantization Helpers, Weakref Weight Cache, and QuACK SM120 Dispatch
# ---------------------------------------------------------------------------


def _get_sr_seed_counter(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    counter = _sr_seed_counters.get(idx)
    if counter is None:
        counter = torch.tensor([1], dtype=torch.int32, device=device)
        _sr_seed_counters[idx] = counter
    return counter


def _quantize_2d_cuda(x_2d: torch.Tensor, quant_format: str, *, use_sr: bool = False) -> _QuantizedMatrix:
    """Quantize contiguous ``[M, K]`` bf16 CUDA tensor directly into ``sm_120`` blocked-SF format."""
    x_c = x_2d.contiguous()
    rows, cols = x_c.shape
    rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    if quant_format == "mxfp8":
        rk = cols // _MXFP8_K_ALIGN
        q_f8 = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=x_c.device)
        sf_u8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.uint8, device=x_c.device)
        _quantize_2d_mxfp8_blocked_kernel[(rm * 4, rk)](
            x_c,
            q_f8,
            sf_u8,
            rows,
            cols,
            rk,
            num_warps=4,
            num_stages=2,
        )
        return _QuantizedMatrix(qdata=q_f8, scale=sf_u8.view(torch.float8_e8m0fnu), quant_format="mxfp8")

    rk = cols // _NVFP4_K_ALIGN
    pts = (x_c.abs().amax().float() / (_FP8_E4M3_MAX * _FP4_E2M1_MAX)).clamp(min=_NVFP4_PTS_MIN).reshape(1)
    q_u8 = torch.empty((rows, cols // 2), dtype=torch.uint8, device=x_c.device)
    sf_fp8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.float8_e4m3fn, device=x_c.device)
    seed_counter = _get_sr_seed_counter(x_c.device)
    if use_sr:
        seed_counter.add_(1)
    _quantize_2d_nvfp4_blocked_kernel[(rm * 4, rk)](
        x_c,
        pts,
        q_u8,
        sf_fp8,
        seed_counter,
        rows,
        cols,
        rk,
        USE_SR=use_sr,
        num_warps=4,
        num_stages=2,
    )
    return _QuantizedMatrix(qdata=q_u8, scale=sf_fp8, quant_format="nvfp4", per_tensor_scale=pts)


def _estimated_cache_bytes(out_features: int, in_features: int, fwd_fmt: str, bwd_fmt: str) -> int:
    def _matrix_bytes(rows: int, cols: int, fmt: str) -> int:
        if fmt == "mxfp8":
            return rows * cols + ((rows + 127) // 128) * (cols // 128) * 512
        return rows * (cols // 2) + ((rows + 127) // 128) * (cols // 64) * 512 + 4

    return _matrix_bytes(out_features, in_features, fwd_fmt) + _matrix_bytes(in_features, out_features, bwd_fmt)


def get_or_build_sm120_dense_weight_cache(
    weight: torch.Tensor, *, mode: str | None = None
) -> _CachedDenseWeight | None:
    """Return cached ``sm_120`` quantized forward+backward weights for frozen ``weight [N, K]``.

    Never allocates or queries CUDA memory info during stream capture (returns ``None`` on a miss while
    capturing so callers stay graph-safe). Automatically invalidates on pointer/version changes and frees
    on garbage collection via weakref finalizer.
    """
    formats = _resolve_formats(mode)
    if formats is None:
        return None
    fwd_fmt, bwd_fmt = formats
    key = id(weight)
    fp = _weight_fingerprint(weight, fwd_fmt, bwd_fmt)
    record = _dense_weight_cache.get(key)
    if record is not None and record[0] == fp:
        return record[1]
    if not supports_sm120_dense_lowp_weight(weight, mode=mode):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    needed = _estimated_cache_bytes(weight.shape[0], weight.shape[1], fwd_fmt, bwd_fmt)
    min_free = int(sm120_dense_lowp_min_free_gb() * _DECIMAL_GB)
    driver_free, _ = torch.cuda.mem_get_info(weight.device)
    allocator_free = max(0, torch.cuda.memory_reserved(weight.device) - torch.cuda.memory_allocated(weight.device))
    if driver_free + allocator_free - needed < min_free:
        _dense_weight_cache[key] = (fp, None)
        weakref.finalize(weight, _dense_weight_cache.pop, key, None)
        return None

    with torch.no_grad():
        w_fwd = _quantize_2d_cuda(weight.detach(), fwd_fmt, use_sr=False)
        wt_bf16 = weight.detach().t().contiguous()
        w_bwd_t = _quantize_2d_cuda(wt_bf16, bwd_fmt, use_sr=False)
        del wt_bf16
    entry = _CachedDenseWeight(fingerprint=fp, fwd=w_fwd, bwd_t=w_bwd_t)
    _dense_weight_cache[key] = (fp, entry)
    weakref.finalize(weight, _dense_weight_cache.pop, key, None)
    return entry


def clear_sm120_dense_weight_cache(weight: torch.Tensor | None = None) -> None:
    """Drop cached ``sm_120`` quantized frozen base weights (one tensor, or all when ``weight`` is ``None``)."""
    if weight is None:
        _dense_weight_cache.clear()
    else:
        _dense_weight_cache.pop(id(weight), None)


def sm120_dense_weight_cache_stats() -> tuple[int, int]:
    """Return ``(cached_projection_count, total_cached_bytes)`` across live quantized frozen base weights."""
    live = [entry for _, entry in _dense_weight_cache.values() if entry is not None]
    return len(live), sum(entry.nbytes for entry in live)


def _quack_blockscaled_mm(
    a_q: _QuantizedMatrix,
    b_q: _QuantizedMatrix,
    *,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    import quack.gemm_interface as gi  # noqa: PLC0415
    from quack.blockscaled.operand import MXFP8_E4M3, NVFP4, BlockScaledOperand  # noqa: PLC0415

    fmt = MXFP8_E4M3 if a_q.quant_format == "mxfp8" else NVFP4
    a_data = a_q.qdata if a_q.quant_format == "mxfp8" else a_q.qdata.view(fmt.qdata_dtype)
    b_data = b_q.qdata if b_q.quant_format == "mxfp8" else b_q.qdata.view(fmt.qdata_dtype)
    op_a = BlockScaledOperand(
        qdata=a_data,
        scale=a_q.scale,
        format=fmt,
        per_tensor_scale=a_q.per_tensor_scale,
        orig_dtype=out_dtype,
        quant_dim=-1,
    )
    op_b = BlockScaledOperand(
        qdata=b_data,
        scale=b_q.scale,
        format=fmt,
        per_tensor_scale=b_q.per_tensor_scale,
        orig_dtype=out_dtype,
        quant_dim=-1,
    ).mT
    bias_c = None if bias is None else bias.contiguous()
    # tuned=False selects SM120 (128, 128) pingpong dynamic-persistent directly: shape-polymorphic, zero autotune sync.
    return gi.gemm(op_a, op_b, bias=bias_c, out_dtype=out_dtype, tuned=False)


def sm120_dense_linear_fwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x_2d @ weight.T [+ bias]`` on ``sm_120`` MXFP8/NVFP4 Tensor Cores when eligible, else BF16."""
    if supports_sm120_dense_lowp(x_2d, weight, bias):
        cached = get_or_build_sm120_dense_weight_cache(weight)
        if cached is not None:
            a_q = _quantize_2d_cuda(x_2d, cached.fwd.quant_format, use_sr=False)
            return _quack_blockscaled_mm(a_q, cached.fwd, out_dtype=x_2d.dtype, bias=bias)
    return F.linear(x_2d, weight, bias)


def sm120_dense_linear_bwd_dx(grad_out_2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``grad_out_2d @ weight`` on ``sm_120`` SR NVFP4/MXFP8 Tensor Cores when eligible, else BF16."""
    if supports_sm120_dense_lowp(grad_out_2d, weight):
        cached = get_or_build_sm120_dense_weight_cache(weight)
        if cached is not None:
            use_sr = cached.bwd_t.quant_format == "nvfp4" and sm120_dense_lowp_bwd_sr()
            dy_q = _quantize_2d_cuda(grad_out_2d, cached.bwd_t.quant_format, use_sr=use_sr)
            return _quack_blockscaled_mm(dy_q, cached.bwd_t, out_dtype=grad_out_2d.dtype)
    return torch.mm(grad_out_2d, weight)


class _SM120FrozenLinearFunction(torch.autograd.Function):
    """Autograd-safe frozen-base linear ``x_2d @ weight.T [+ bias]`` using SM120 MXFP8/NVFP4 forward + SR backward.
    Saves only ``weight`` (never ``x_2d``) because the base weight is frozen under LoRA."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(weight)
        ctx.has_bias = bias is not None
        return sm120_dense_linear_fwd(x_2d, weight, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (weight,) = ctx.saved_tensors
        need_x, _, need_b = ctx.needs_input_grad
        grad_x = sm120_dense_linear_bwd_dx(grad_out, weight) if need_x else None
        grad_b = grad_out.sum(dim=0) if (ctx.has_bias and need_b) else None
        return grad_x, None, grad_b


def sm120_frozen_linear(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable frozen-base linear ``x_2d @ weight.T [+ bias]`` accelerated on ``sm_120`` MXFP8/NVFP4."""
    if not weight.requires_grad and (bias is None or not bias.requires_grad) and supports_sm120_dense_lowp(
        x_2d, weight, bias
    ):
        return _SM120FrozenLinearFunction.apply(x_2d, weight, bias)
    return F.linear(x_2d, weight, bias)


def _warm_sm120_dense_kernels(device: torch.device, fwd_fmt: str, bwd_fmt: str, *, has_bias: bool) -> None:
    """Precompile shape-polymorphic Triton quantizers and CuTeDSL ``GemmDefaultSm120`` kernels on tiny 128x128 tiles."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_sr = bwd_fmt == "nvfp4" and sm120_dense_lowp_bwd_sr()
    sig = (dev_idx, fwd_fmt, bwd_fmt, has_bias, use_sr)
    if sig in _warmed_gemm_variants or torch.cuda.is_current_stream_capturing():
        return
    with torch.no_grad():
        x = torch.randn((_SF_ROW_TILE, _OUT_ALIGN), dtype=torch.bfloat16, device=device)
        w = torch.randn((_OUT_ALIGN, _OUT_ALIGN), dtype=torch.bfloat16, device=device)
        b = torch.zeros((_OUT_ALIGN,), dtype=torch.bfloat16, device=device) if has_bias else None
        a_q = _quantize_2d_cuda(x, fwd_fmt, use_sr=False)
        w_q = _quantize_2d_cuda(w, fwd_fmt, use_sr=False)
        _quack_blockscaled_mm(a_q, w_q, out_dtype=torch.bfloat16, bias=b)
        dy_q = _quantize_2d_cuda(x, bwd_fmt, use_sr=use_sr)
        wt_q = _quantize_2d_cuda(w, bwd_fmt, use_sr=False)
        _quack_blockscaled_mm(dy_q, wt_q, out_dtype=torch.bfloat16, bias=None)
    _warmed_gemm_variants.add(sig)


def warm_sm120_dense_lowp_weights(
    weights: list[tuple[torch.Tensor, bool]],
    *,
    mode: str | None = None,
) -> tuple[int, int]:
    """Pre-quantize frozen dense ``(weight, has_bias)`` pairs and precompile SM120 kernels before training or capture.
    Returns ``(newly_or_already_cached_count, total_cached_bytes)``."""
    formats = _resolve_formats(mode)
    if formats is None or not _HAS_TRITON or not _has_quack_blockscaled():
        return 0, 0
    fwd_fmt, bwd_fmt = formats
    seen_ids: set[int] = set()
    cached_count = 0
    cached_bytes = 0
    devices_with_bias: dict[torch.device, set[bool]] = {}
    for weight, has_bias in weights:
        wid = id(weight)
        if wid in seen_ids:
            continue
        seen_ids.add(wid)
        if not supports_sm120_dense_lowp_weight(weight, mode=mode):
            continue
        entry = get_or_build_sm120_dense_weight_cache(weight, mode=mode)
        if entry is not None:
            cached_count += 1
            cached_bytes += entry.nbytes
            devices_with_bias.setdefault(weight.device, set()).add(has_bias)
    for device, bias_flags in devices_with_bias.items():
        for flag in bias_flags:
            _warm_sm120_dense_kernels(device, fwd_fmt, bwd_fmt, has_bias=flag)
    return cached_count, cached_bytes
