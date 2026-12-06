"""Native Blackwell ``sm_120`` block-scaled MXFP8 (``MmaMXF8Op``) and NVFP4 (``MmaMXF4NVF4Op``) dense GEMM engine
for frozen LoRA base weights. Keeps ``state_dict`` untouched, runs BF16 LoRA adapters intact, uses unbiased Philox
stochastic rounding in backward, and pre-warms caches and kernels at load time for static CUDA Graph capture."""

from __future__ import annotations

import functools
import logging
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import (
    lm_head_bf16_fwd_mxfp8_bwd_enabled,
    lm_head_bf16_fwd_mxfp8_bwd_max_tokens,
    lm_head_bf16_fwd_mxfp8_bwd_min_tokens,
    sm120_dense_lowp_bwd_sr,
    sm120_dense_lowp_down_min_tokens,
    sm120_dense_lowp_four_six,
    sm120_dense_lowp_fwd_exclude_projs,
    sm120_dense_lowp_min_free_gb,
    sm120_dense_lowp_min_rows,
    sm120_dense_lowp_mode,
    sm120_dense_lowp_offload_bf16_enabled,
    sm120_dense_lowp_skip_edge_layers,
    sm120_dense_nvfp4_bwd_cap_projs,
    sm120_dense_nvfp4_bwd_max_tokens,
    sm120_fused_nvfp4_amax_enabled,
    sm120_nvfp4_philox4x_ldg128_enabled,
    sm120_swiglu_bwd_amax_enabled,
    zero_sync_ce_mxfp8_lm_head_enabled,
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
_NVFP4_FOUR_SIX_E4M3_MAX = 256.0
_FP4_E2M1_MAX = 6.0
_FP4_E2M1_ALT_MAX = 4.0
_NVFP4_MIN_SCALE = 0.001953125
_NVFP4_PTS_MIN = 1e-12
_NVFP4_AMAX_BLOCK_SIZE = 4096
_NVFP4_AMAX_MAX_CTAS = 256
_NVFP4_PHILOX_ROUNDS = 7
_DECIMAL_GB = 1_000_000_000
_NVFP4_MAG_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_NVFP4_RN_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
RESTORE_HOOK_ATTR = "_halo_sm120_restore_hook"
_AMAX_PARTIALS_ATTR = "_halo_sm120_amax_partials"
_MODE_FORMATS: dict[str, tuple[str, str]] = {
    "hybrid": ("mxfp8", "nvfp4"),
    "mxfp8": ("mxfp8", "mxfp8"),
    "nvfp4": ("nvfp4", "nvfp4"),
    "bf16_fwd_mxfp8_bwd": ("bf16", "mxfp8"),
}

# Weakref-finalized frozen weight caches keyed by id(weight) -> (fingerprint, entry_or_none); never alters state_dict.
_dense_weight_cache: dict[int, tuple[tuple, _CachedDenseWeight | None]] = {}
# Weakref-finalized canonical projection names per frozen base weight: id(weight) -> tuple[str, ...].
_weight_proj_names: dict[int, tuple[str, ...]] = {}
# Weakref-finalized frozen weights whose storage aliases a trainable parameter: id(weight) -> (device, data_ptr).
_mutable_storage_aliases: dict[int, tuple[torch.device, int]] = {}
# CPU BF16 backups for exclusive offloaded weights: id(owner_weight) -> (weakref(owner_weight), cpu_bf16_backup).
_offloaded_bf16_backups: dict[int, tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor]] = {}
# Packed member slice mapping: id(member_weight) -> (weakref(packed_owner_weight), row_start, row_end).
_packed_member_offloads: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int, int]] = {}
_sr_seed_counters: dict[int, torch.Tensor] = {}
# Per-(device, stream) static L2-coherent reduction scratch: (device_idx, stream_id) -> (partial_amax[256] fp32, done_counter[1] int32).
_nvfp4_amax_scratch: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_warmed_gemm_variants: set[tuple[int, str, str, bool, bool, bool, bool, bool, bool]] = set()


@dataclass(frozen=True)
class _QuantizedMatrix:
    """Blocked-SF quantized 2-D matrix ``[rows, cols]`` quantized along ``cols`` (``quant_dim=-1``)."""

    qdata: torch.Tensor
    scale: torch.Tensor
    quant_format: str
    per_tensor_scale: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        extra = (
            0
            if self.per_tensor_scale is None
            else self.per_tensor_scale.numel() * self.per_tensor_scale.element_size()
        )
        return self.qdata.numel() * self.qdata.element_size() + self.scale.numel() * self.scale.element_size() + extra


@dataclass(frozen=True)
class _CachedDenseWeight:
    """Pre-quantized forward ``W [N, K]`` (``None`` when forward-excluded) and transposed backward ``W^T [K, N]``."""

    fingerprint: tuple
    fwd: _QuantizedMatrix | None
    bwd_t: _QuantizedMatrix
    alt_bwd_t: _QuantizedMatrix | None = None

    @property
    def nbytes(self) -> int:
        fwd_bytes = 0 if self.fwd is None else self.fwd.nbytes
        alt_bytes = 0 if self.alt_bwd_t is None else self.alt_bwd_t.nbytes
        return fwd_bytes + self.bwd_t.nbytes + alt_bytes

    def bwd_for(self, quant_format: str) -> _QuantizedMatrix | None:
        if self.bwd_t.quant_format == quant_format:
            return self.bwd_t
        if self.alt_bwd_t is not None and self.alt_bwd_t.quant_format == quant_format:
            return self.alt_bwd_t
        return None


@dataclass(frozen=True)
class _AmaxPartialsMetadata:
    """Verified autograd-edge descriptor binding pre-collected per-CTA post-rounded amax partials to one ``dY``."""

    partials: torch.Tensor
    version: int
    data_ptr: int
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    numel: int
    dtype: torch.dtype
    device: torch.device


def supports_swiglu_bwd_amax(tensor: torch.Tensor) -> bool:
    """Whether a packed SwiGLU backward ``dY [M, 2*H]`` should emit per-CTA post-BF16 amax partials for NVFP4."""
    if not sm120_swiglu_bwd_amax_enabled():
        return False
    if tensor.ndim != 2 or tensor.dtype != torch.bfloat16 or tensor.numel() == 0:
        return False
    if resolve_sm120_dense_bwd_format(tensor.shape[0], proj_names=("gate_up",)) != "nvfp4":
        return False
    if tensor.is_cuda:
        if not _HAS_TRITON or not is_sm120_cuda_device(tensor.device):
            return False
        if tensor.shape[0] < sm120_dense_lowp_min_rows():
            return False
        if tensor.shape[1] % _OUT_ALIGN != 0:
            return False
    return True


def attach_amax_partials(tensor: torch.Tensor, partials: torch.Tensor) -> None:
    """Bind per-CTA post-rounded ``fp32`` amax ``partials`` explicitly onto ``tensor`` for autograd-edge handoff."""
    if not tensor.is_contiguous() or partials.ndim != 1 or partials.dtype != torch.float32 or partials.numel() == 0:
        return
    meta = _AmaxPartialsMetadata(
        partials=partials.contiguous(),
        version=tensor._version,
        data_ptr=tensor.data_ptr(),
        storage_offset=tensor.storage_offset(),
        shape=tuple(tensor.shape),
        stride=tuple(tensor.stride()),
        numel=tensor.numel(),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    setattr(tensor, _AMAX_PARTIALS_ATTR, meta)


def find_verified_amax_partials(
    tensor: torch.Tensor, *, expected_dtype: torch.dtype | None = None
) -> torch.Tensor | None:
    """Return pre-collected ``fp32`` amax partials attached to ``tensor`` only if it survived the autograd edge
    unmodified (same version, storage, layout, dtype, and device), else ``None`` for full-tensor scan fallback."""
    if not sm120_swiglu_bwd_amax_enabled():
        return None
    meta = getattr(tensor, _AMAX_PARTIALS_ATTR, None)
    if not isinstance(meta, _AmaxPartialsMetadata):
        return None
    if (
        tensor._version != meta.version
        or tensor.data_ptr() != meta.data_ptr
        or tensor.storage_offset() != meta.storage_offset
        or tuple(tensor.shape) != meta.shape
        or tuple(tensor.stride()) != meta.stride
        or tensor.numel() != meta.numel
        or not tensor.is_contiguous()
        or tensor.dtype != meta.dtype
        or tensor.device != meta.device
    ):
        return None
    if expected_dtype is not None and tensor.dtype != expected_dtype:
        return None
    partials = meta.partials
    if (
        partials.ndim != 1
        or partials.dtype != torch.float32
        or partials.device != tensor.device
        or not partials.is_contiguous()
        or partials.numel() == 0
    ):
        return None
    return partials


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


def resolve_sm120_dense_bwd_format(
    num_tokens: int,
    *,
    proj_names: Sequence[str] | None = None,
    mode: str | None = None,
) -> str | None:
    """Effective SM120 backward format for ``num_tokens`` and registered projection names.

    In ``hybrid`` mode, projections selected by ``HALO_SM120_DENSE_NVFP4_BWD_CAP_PROJS`` switch from NVFP4 to MXFP8
    above ``HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS``; the default selects ``down_proj`` and ``o_proj``. Unregistered
    weights retain the all-projection fallback.
    """
    resolved_mode = sm120_dense_lowp_mode() if mode is None else mode
    formats = _MODE_FORMATS.get(resolved_mode)
    if formats is None:
        return None
    _, bwd_fmt = formats
    if resolved_mode == "hybrid" and bwd_fmt == "nvfp4":
        max_tokens = sm120_dense_nvfp4_bwd_max_tokens()
        if max_tokens > 0 and num_tokens > max_tokens:
            cap_projs = sm120_dense_nvfp4_bwd_cap_projs()
            if "all" in cap_projs or not proj_names or any(name in cap_projs for name in proj_names):
                return "mxfp8"
    return bwd_fmt


def _min_k_align(quant_format: str) -> int:
    return _MXFP8_K_ALIGN if quant_format == "mxfp8" else _NVFP4_K_ALIGN


def _weight_fingerprint(
    weight: torch.Tensor,
    fwd_fmt: str,
    bwd_fmt: str,
    use_four_six: bool,
    *,
    exclude_fwd: bool = False,
) -> tuple:
    four_six_key = use_four_six if ("nvfp4" in (fwd_fmt, bwd_fmt)) else False
    return (
        weight.data_ptr(),
        weight._version,
        weight.dtype,
        weight.device,
        tuple(weight.shape),
        fwd_fmt,
        bwd_fmt,
        four_six_key,
        exclude_fwd,
    )


def register_sm120_weight_proj_names(weight: torch.Tensor, proj_names: str | Sequence[str]) -> None:
    """Bind canonical projection names (e.g. ``"down_proj"``, ``"o_proj"``, ``("qkv", "q_proj", ...)``) to frozen
    ``weight`` via weakref finalization so SM120 forward precision gates apply across all call paths."""
    wid = id(weight)
    if isinstance(proj_names, str):
        norm = proj_names.strip().lower()
        if not norm:
            return
        existing = _weight_proj_names.get(wid)
        if existing == (norm,):
            return
        normalized = (norm,)
    else:
        normalized = tuple(dict.fromkeys(p.strip().lower() for p in proj_names if p.strip()))
        if not normalized:
            return
        existing = _weight_proj_names.get(wid)
        if existing == normalized:
            return
    _weight_proj_names[wid] = normalized
    if existing is None:
        weakref.finalize(weight, _weight_proj_names.pop, wid, None)


def get_sm120_weight_proj_names(weight: torch.Tensor) -> tuple[str, ...]:
    """Return registered canonical projection names for ``weight``, or an empty tuple if unregistered."""
    return _weight_proj_names.get(id(weight), ())


def _is_weight_fwd_excluded(weight: torch.Tensor) -> bool:
    excluded = sm120_dense_lowp_fwd_exclude_projs()
    if not excluded:
        return False
    names = _weight_proj_names.get(id(weight))
    return bool(names and any(name in excluded for name in names))


def _is_fwd_gated_to_bf16(x_2d: torch.Tensor, weight: torch.Tensor) -> bool:
    names = _weight_proj_names.get(id(weight))
    if not names:
        return False
    excluded = sm120_dense_lowp_fwd_exclude_projs()
    if excluded and any(name in excluded for name in names):
        return True
    if "down_proj" in names:
        down_min = sm120_dense_lowp_down_min_tokens()
        if down_min > 0 and x_2d.shape[0] < down_min:
            return True
    return False


def compute_trainable_storage_keys(model: nn.Module) -> set[tuple[torch.device, int]]:
    """Return ``(device, storage_data_ptr)`` keys for all non-empty, non-meta trainable parameters on ``model``."""
    keys: set[tuple[torch.device, int]] = set()
    for _, param in model.named_parameters(remove_duplicate=False):
        if not param.requires_grad or param.device.type == "meta":
            continue
        storage = param.untyped_storage()
        if storage.nbytes() > 0:
            keys.add((param.device, storage.data_ptr()))
    return keys


def has_trainable_storage_alias(
    model: nn.Module | None,
    weight: torch.Tensor,
    *,
    trainable_storage_keys: set[tuple[torch.device, int]] | None = None,
) -> bool:
    """Whether any ``requires_grad=True`` parameter on ``model`` shares ``weight``'s storage on the same device."""
    if weight.device.type == "meta":
        return False
    storage = weight.untyped_storage()
    if storage.nbytes() == 0:
        return False
    key = (weight.device, storage.data_ptr())
    if trainable_storage_keys is not None:
        return key in trainable_storage_keys
    if not isinstance(model, nn.Module):
        return False
    for _, param in model.named_parameters(remove_duplicate=False):
        if param is weight or not param.requires_grad or param.device.type == "meta":
            continue
        p_storage = param.untyped_storage()
        if p_storage.nbytes() > 0 and p_storage.data_ptr() == key[1] and param.device == key[0]:
            return True
    return False


def register_sm120_mutable_storage_alias(weight: torch.Tensor) -> None:
    """Mark frozen ``weight`` as sharing storage with a trainable parameter and evict any stale quantized cache."""
    wid = id(weight)
    _dense_weight_cache.pop(wid, None)
    if weight.device.type == "meta":
        return
    storage = weight.untyped_storage()
    if storage.nbytes() == 0:
        return
    key = (weight.device, storage.data_ptr())
    existed = wid in _mutable_storage_aliases
    _mutable_storage_aliases[wid] = key
    if not existed:
        weakref.finalize(weight, _mutable_storage_aliases.pop, wid, None)


def clear_sm120_mutable_storage_alias(weight: torch.Tensor | None = None) -> None:
    """Clear mutable-storage alias markers (one tensor, or all when ``weight`` is ``None``)."""
    if weight is None:
        _mutable_storage_aliases.clear()
    else:
        _mutable_storage_aliases.pop(id(weight), None)


def is_sm120_weight_mutable_alias(weight: torch.Tensor) -> bool:
    """Whether ``weight`` is currently marked as aliasing a trainable parameter's storage on the same device."""
    marked = _mutable_storage_aliases.get(id(weight))
    if marked is None or weight.device.type == "meta":
        return False
    storage = weight.untyped_storage()
    return storage.nbytes() > 0 and marked == (weight.device, storage.data_ptr())


def resolve_lm_head_mxfp8_vocab_pad(vocab_size: int) -> int:
    """Round ``vocab_size`` up to the 128-column ``sm_120`` MXFP8 K-tile alignment."""
    return ((int(vocab_size) + _MXFP8_K_ALIGN - 1) // _MXFP8_K_ALIGN) * _MXFP8_K_ALIGN


def supports_sm120_dense_lowp_weight(weight: torch.Tensor, *, mode: str | None = None) -> bool:
    """Whether frozen dense ``weight [N, K]`` qualifies for native ``sm_120`` block-scaled caching."""
    formats = _resolve_formats(mode)
    if formats is None or not _HAS_TRITON or not _has_quack_blockscaled():
        return False
    if (
        weight.ndim != 2
        or weight.requires_grad
        or is_sm120_weight_mutable_alias(weight)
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
    if in_features % _OUT_ALIGN != 0:
        return False
    if fwd_fmt == "bf16":
        # Backward-only lm_head pads vocab (out_features) to 128 on W^T; output hidden_size (in_features) is 128-aligned.
        return True
    if out_features % _OUT_ALIGN != 0:
        return False
    return in_features % _min_k_align(fwd_fmt) == 0 and out_features % _min_k_align(bwd_fmt) == 0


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


def supports_sm120_dense_lowp_fwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    mode: str | None = None,
) -> bool:
    """Whether ``x_2d @ weight.T [+ bias]`` forward should run on native ``sm_120`` block-scaled Tensor Cores,
    honoring ``HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS`` and ``HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS``."""
    if mode is None and _is_fwd_gated_to_bf16(x_2d, weight):
        return False
    return supports_sm120_dense_lowp(x_2d, weight, bias, mode=mode)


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
    q_mag = torch.where(
        ax >= _FP4_E2M1_MAX, torch.full_like(ax, _FP4_E2M1_MAX), torch.where(rand_u < prob, lo + step, lo)
    )
    return torch.where(x < 0.0, -q_mag, q_mag)


def _rtne_e2m1_mag_f32_ref(ax: torch.Tensor) -> torch.Tensor:
    """Exact round-to-nearest-even magnitude quantization onto the E2M1 grid ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}``."""
    q = torch.where(ax > 0.25, 0.5, 0.0)
    q = torch.where(ax >= 0.75, 1.0, q)
    q = torch.where(ax > 1.25, 1.5, q)
    q = torch.where(ax >= 1.75, 2.0, q)
    q = torch.where(ax > 2.50, 3.0, q)
    q = torch.where(ax >= 3.50, 4.0, q)
    return torch.where(ax > 5.00, 6.0, q)


def _reduce_amax_partials_pts_ref(amax_partials: torch.Tensor, *, inv_denom: float) -> torch.Tensor:
    """Reduce 1-D fp32 per-CTA amax partials into ``per_tensor_scale``, preserving NaN, ``+Inf``, and the 1e-12 floor."""
    partials_f32 = amax_partials.float()
    any_nan = torch.isnan(partials_f32).any()
    clean = torch.where(torch.isnan(partials_f32), torch.zeros_like(partials_f32), partials_f32.abs())
    pts_finite = (clean.amax() * inv_denom).clamp(min=_NVFP4_PTS_MIN).reshape(1)
    return torch.where(any_nan, torch.full_like(pts_finite, float("nan")), pts_finite)


def _philox4x32_7_quads_u01_ref(seed: int, rows: int, rk: int, device: torch.device) -> torch.Tensor:
    """Pure-PyTorch 7-round ``Philox4_32_7`` matching the Triton NVFP4 ``tl.rand4x(..., n_rounds=7)`` quad stream
    bit-for-bit across ``[rows, rk * 64]``."""
    cols_pad = rk * _NVFP4_K_ALIGN
    if rows == 0 or rk == 0:
        return torch.empty((rows, cols_pad), dtype=torch.float32, device=device)
    mask32 = 0xFFFFFFFF
    n_quads = rows * rk * 16
    quad_id = torch.arange(n_quads, dtype=torch.int64, device=device)
    c0 = quad_id & mask32
    hi32 = (quad_id >> 32) & mask32
    c1 = torch.zeros_like(c0)
    c2 = torch.zeros_like(c0)
    c3 = torch.zeros_like(c0)
    # Match Triton's philox(seed_i32 ^ (hi32 * -1640531527), lo32): sign-extend int32 seed to uint64 before (k0, k1).
    seed_i32 = ((int(seed) + 0x80000000) & mask32) - 0x80000000
    mixed_i32 = (((seed_i32 ^ ((hi32 * 0x9E3779B9) & mask32)) + 0x80000000) & mask32) - 0x80000000
    k0 = mixed_i32 & mask32
    k1 = torch.where(mixed_i32 < 0, torch.full_like(k0, mask32), torch.zeros_like(k0))
    mul0 = 0xD2511F53
    mul1 = 0xCD9E8D57
    bump0 = 0x9E3779B9
    bump1 = 0xBB67AE85
    for _ in range(_NVFP4_PHILOX_ROUNDS):
        p0 = c0 * mul0
        p1 = c2 * mul1
        lo0 = p0 & mask32
        hi0 = (p0 >> 32) & mask32
        lo1 = p1 & mask32
        hi1 = (p1 >> 32) & mask32
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + bump0) & mask32
        k1 = (k1 + bump1) & mask32
    lanes = []
    for c_lane in (c0, c1, c2, c3):
        nonneg = torch.where(c_lane >= 0x80000000, c_lane ^ mask32, c_lane)
        lanes.append(nonneg.to(torch.float32) * 4.6566127342e-10)
    return torch.stack(lanes, dim=-1).reshape(rows, cols_pad)


def quantize_nvfp4_blocked_ref(
    x: torch.Tensor,
    *,
    use_sr: bool = False,
    use_four_six: bool | None = None,
    generator: torch.Generator | None = None,
    amax_partials: torch.Tensor | None = None,
    sr_seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-accurate reference NVFP4 (E2M1x2 packed uint8, block-16 E4M3 scales, fp32 per-tensor scale) quantizer.

    Handles both 64-aligned and unaligned column tails (zero-padded to ``cdiv(cols, 64) * 64``, matching the Triton
    kernel). When ``use_sr`` is True and ``sr_seed`` is supplied, uses the exact 7-round ``Philox4_32_7`` quad stream;
    when ``use_four_six`` is enabled and ``use_sr`` is False, uses adaptive 4/6 block-16 MSE scaling with a ``256.0``
    global E4M3 ceiling.
    """
    if x.ndim != 2:
        raise ValueError(f"quantize_nvfp4_blocked_ref requires a 2-D tensor, got {tuple(x.shape)}")
    rows, cols = x.shape
    rk = (cols + _NVFP4_K_ALIGN - 1) // _NVFP4_K_ALIGN
    cols_pad = rk * _NVFP4_K_ALIGN
    four_six = (sm120_dense_lowp_four_six() if use_four_six is None else bool(use_four_six)) and not use_sr
    e4m3_cap = _NVFP4_FOUR_SIX_E4M3_MAX if four_six else _FP8_E4M3_MAX
    x_f32 = x.float()
    inv_denom = 1.0 / (e4m3_cap * _FP4_E2M1_MAX)
    if x.numel() == 0:
        pts = torch.full((1,), _NVFP4_PTS_MIN, dtype=torch.float32, device=x.device)
        q_u8 = torch.empty((rows, rk * 32), dtype=torch.uint8, device=x.device)
        rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
        sf_blocked = torch.zeros((rm, rk, 32, 4, 4), dtype=torch.float8_e4m3fn, device=x.device)
        return q_u8, sf_blocked, pts
    if (
        amax_partials is not None
        and sm120_swiglu_bwd_amax_enabled()
        and amax_partials.ndim == 1
        and amax_partials.dtype == torch.float32
        and amax_partials.device == x.device
        and amax_partials.numel() > 0
    ):
        pts = _reduce_amax_partials_pts_ref(amax_partials, inv_denom=inv_denom)
    else:
        pts = (x_f32.abs().amax() * inv_denom).clamp(min=_NVFP4_PTS_MIN).reshape(1)
    inv_pts = 1.0 / pts
    if cols_pad != cols:
        x_pad = torch.zeros((rows, cols_pad), dtype=torch.float32, device=x.device)
        x_pad[:, :cols] = x_f32
    else:
        x_pad = x_f32
    x_blk = x_pad.reshape(rows, cols_pad // _NVFP4_BLOCK_SIZE, _NVFP4_BLOCK_SIZE)
    amax = x_blk.abs().amax(dim=-1)

    if four_six:
        ax_norm = x_blk.abs() * inv_pts
        sc6_fp8 = (
            (amax * (inv_pts / _FP4_E2M1_MAX)).clamp(min=_NVFP4_MIN_SCALE, max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        )
        sc6_f32 = sc6_fp8.float()
        x_s6 = x_blk * (inv_pts / sc6_f32).unsqueeze(-1)
        d6 = ax_norm - _rtne_e2m1_mag_f32_ref(x_s6.abs()) * sc6_f32.unsqueeze(-1)
        err6 = (d6 * d6).sum(dim=-1)

        sc4_fp8 = (
            (amax * (inv_pts / _FP4_E2M1_ALT_MAX))
            .clamp(min=_NVFP4_MIN_SCALE, max=_FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
        sc4_f32 = sc4_fp8.float()
        x_s4 = x_blk * (inv_pts / sc4_f32).unsqueeze(-1)
        d4 = ax_norm - _rtne_e2m1_mag_f32_ref(x_s4.abs()) * sc4_f32.unsqueeze(-1)
        err4 = (d4 * d4).sum(dim=-1)

        pick4 = err4 < err6
        sc_fp8 = torch.where(pick4, sc4_fp8, sc6_fp8)
        x_scaled = torch.where(pick4.unsqueeze(-1), x_s4, x_s6).reshape(rows, cols_pad)
    else:
        sc_fp8 = (
            (amax * (inv_pts / _FP4_E2M1_MAX)).clamp(min=_NVFP4_MIN_SCALE, max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        )
        inv_sc = inv_pts / sc_fp8.float()
        x_scaled = (x_blk * inv_sc.unsqueeze(-1)).reshape(rows, cols_pad)
        if use_sr:
            if sr_seed is not None:
                rand_u = _philox4x32_7_quads_u01_ref(sr_seed, rows, rk, x.device)
            else:
                rand_u = torch.rand(x_scaled.shape, dtype=torch.float32, device=x.device, generator=generator)
            x_scaled = _sr_e2m1_f32_ref(x_scaled, rand_u)

    nibbles = _encode_e2m1_nibbles_ref(x_scaled).reshape(rows, cols_pad // 2, 2)
    q_u8 = (nibbles[:, :, 0] | (nibbles[:, :, 1] << 4)).contiguous()
    sf_blocked = pack_blocked_scales_2d(sc_fp8)
    return q_u8, sf_blocked, pts


def dequantize_nvfp4_blocked_ref(
    q_u8: torch.Tensor,
    sf_blocked: torch.Tensor,
    pts: torch.Tensor,
    *,
    cols: int | None = None,
) -> torch.Tensor:
    """Dequantize packed NVFP4 ``(uint8 [rows, cols_pad//2], (rm, rk, 32, 4, 4) E4M3, fp32 pts)`` to fp32."""
    rows, half_cols = q_u8.shape
    cols_pad = half_cols * 2
    lo = q_u8 & 0x0F
    hi = (q_u8 >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(rows, cols_pad)
    lut = torch.tensor(_NVFP4_MAG_LEVELS, dtype=torch.float32, device=q_u8.device)
    mag = lut[(nibbles & 0x07).long()]
    vals = torch.where((nibbles & 0x08) != 0, -mag, mag)
    sc_2d = unpack_blocked_scales_2d(sf_blocked, rows, cols_pad // _NVFP4_BLOCK_SIZE).float()
    deq = (vals.reshape(rows, cols_pad // _NVFP4_BLOCK_SIZE, _NVFP4_BLOCK_SIZE) * (sc_2d * pts).unsqueeze(-1)).reshape(
        rows, cols_pad
    )
    return deq if cols is None else deq[:, :cols]


def sm120_dense_linear_fwd_ref(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    quant_format: str = "mxfp8",
    use_four_six: bool | None = None,
) -> torch.Tensor:
    """Exact CPU/CUDA numerical reference matching SM120 ``MmaMXF8Op`` or ``MmaMXF4NVF4Op`` forward GEMM."""
    if quant_format == "mxfp8":
        qa, sfa = quantize_mxfp8_blocked_ref(x_2d)
        qw, sfw = quantize_mxfp8_blocked_ref(weight)
        out = torch.mm(dequantize_mxfp8_blocked_ref(qa, sfa), dequantize_mxfp8_blocked_ref(qw, sfw).t())
    elif quant_format == "nvfp4":
        qa, sfa, pts_a = quantize_nvfp4_blocked_ref(x_2d, use_sr=False, use_four_six=use_four_six)
        qw, sfw, pts_w = quantize_nvfp4_blocked_ref(weight, use_sr=False, use_four_six=use_four_six)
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
    use_four_six: bool | None = None,
    generator: torch.Generator | None = None,
    amax_partials: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU/CUDA numerical reference matching SM120 ``MmaMXF8Op`` or SR ``MmaMXF4NVF4Op`` backward ``dX``."""
    wt = weight.t().contiguous()
    if quant_format == "mxfp8":
        qdy, sfdy = quantize_mxfp8_blocked_ref(grad_out_2d)
        qwt, sfwt = quantize_mxfp8_blocked_ref(wt)
        dx = torch.mm(dequantize_mxfp8_blocked_ref(qdy, sfdy), dequantize_mxfp8_blocked_ref(qwt, sfwt).t())
    elif quant_format == "nvfp4":
        qdy, sfdy, pts_dy = quantize_nvfp4_blocked_ref(
            grad_out_2d,
            use_sr=use_sr,
            use_four_six=(False if use_sr else use_four_six),
            generator=generator,
            amax_partials=amax_partials,
        )
        qwt, sfwt, pts_wt = quantize_nvfp4_blocked_ref(wt, use_sr=False, use_four_six=use_four_six)
        dx = torch.mm(
            dequantize_nvfp4_blocked_ref(qdy, sfdy, pts_dy),
            dequantize_nvfp4_blocked_ref(qwt, sfwt, pts_wt).t(),
        )
    else:
        raise ValueError(f"Unsupported SM120 dense quant_format={quant_format!r}")
    return dx.to(grad_out_2d.dtype)


def sm120_lm_head_bf16_fwd_mxfp8_bwd_ref(d_logits_2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact CPU/CUDA numerical reference matching ``sm_120`` MXFP8 ``lm_head`` backward ``dLogits @ W``
    (zero-padding non-128-multiple vocab widths to ``resolve_lm_head_mxfp8_vocab_pad(V)``)."""
    vocab_size = weight.shape[0]
    vocab_pad = resolve_lm_head_mxfp8_vocab_pad(vocab_size)
    if vocab_pad > vocab_size:
        d_pad = F.pad(d_logits_2d, (0, vocab_pad - vocab_size))
        wt_pad = F.pad(weight.t().contiguous(), (0, vocab_pad - vocab_size))
    else:
        d_pad = d_logits_2d
        wt_pad = weight.t().contiguous()
    qdy, sfdy = quantize_mxfp8_blocked_ref(d_pad)
    qwt, sfwt = quantize_mxfp8_blocked_ref(wt_pad)
    dx = torch.mm(dequantize_mxfp8_blocked_ref(qdy, sfdy), dequantize_mxfp8_blocked_ref(qwt, sfwt).t())
    return dx.to(d_logits_2d.dtype)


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
    def _rtne_e2m1_mag_f32(ax):
        """Exact round-to-nearest-even magnitude quantization onto the E2M1 grid ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}``."""
        q = tl.where(ax > 0.25, 0.5, 0.0)
        q = tl.where(ax >= 0.75, 1.0, q)
        q = tl.where(ax > 1.25, 1.5, q)
        q = tl.where(ax >= 1.75, 2.0, q)
        q = tl.where(ax > 2.50, 3.0, q)
        q = tl.where(ax >= 3.50, 4.0, q)
        return tl.where(ax > 5.00, 6.0, q)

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

    @triton.jit(do_not_specialize=["M", "K", "RK", "stride_xm"])
    def _quantize_2d_nvfp4_blocked_kernel(
        x_ptr,
        pts_ptr,
        q_ptr,
        sf_ptr,
        sr_seed_ptr,
        M,
        K,
        RK,
        stride_xm,
        USE_SR: tl.constexpr,
        USE_FOUR_SIX: tl.constexpr,
        USE_PHILOX4X: tl.constexpr = True,
        ALIGNED_XM: tl.constexpr = False,
        ALIGNED_K8: tl.constexpr = False,
        ALIGNED_K64: tl.constexpr = True,
    ):
        """Quantize ``[M, K]`` bf16 directly into NVFP4 e2m1x2 + ``sm_120`` ``(rm, rk, 32, 4, 4)`` E4M3 SF.
        Uses ``LDG.E.128``/``STG.E.64`` alignment hints and 7-round ``Philox4_32_7`` ``tl.rand4x`` SR in backward.
        Writes every byte of the blocked SF buffer including M-padding rows so callers allocate with ``torch.empty``."""
        pid_m = tl.program_id(0).to(tl.int64)
        rk_idx = tl.program_id(1).to(tl.int64)
        m_i64 = M.to(tl.int64)
        # Attach tt.divisibility directly on arith.extsi (never `0 + x`, which MLIR folds away with the attr).
        k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_K8 else K.to(tl.int64)
        rk_i64 = RK.to(tl.int64)
        sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_XM else stride_xm.to(tl.int64)
        k_half_i64 = rk_i64 * 32

        inv_pts = 1.0 / tl.load(pts_ptr).to(tl.float32)
        sr_seed = tl.load(sr_seed_ptr) if USE_SR else 0

        offs_r32 = tl.arange(0, 32).to(tl.int64)
        offs_k64 = tl.arange(0, 64)
        offs_k32 = tl.arange(0, 32)
        offs_k16 = tl.arange(0, 16)
        offs_k4 = tl.arange(0, 4)

        rows_i64 = pid_m * 32 + offs_r32
        m_mask = rows_i64 < m_i64
        cols_i64 = rk_idx * 64 + offs_k64.to(tl.int64)

        x_ptrs = x_ptr + rows_i64[:, None] * sxm + (rk_idx * 64) + offs_k64[None, :]
        if ALIGNED_K64:
            x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        else:
            k_mask = cols_i64 < k_lim
            x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

        x_blk = tl.reshape(x, [32, 4, 16])
        amax = tl.max(tl.abs(x_blk), axis=2)

        if USE_FOUR_SIX and not USE_SR:
            ax_norm = tl.abs(x_blk) * inv_pts
            sc6_fp8 = tl.minimum(tl.maximum(amax * (inv_pts / 6.0), 0.001953125), 448.0).to(tl.float8e4nv)
            sc6_f32 = sc6_fp8.to(tl.float32)
            x_s6 = x_blk * (inv_pts / sc6_f32)[:, :, None]
            d6 = ax_norm - _rtne_e2m1_mag_f32(tl.abs(x_s6)) * sc6_f32[:, :, None]
            err6 = tl.sum(d6 * d6, axis=2)

            sc4_fp8 = tl.minimum(tl.maximum(amax * (inv_pts / 4.0), 0.001953125), 448.0).to(tl.float8e4nv)
            sc4_f32 = sc4_fp8.to(tl.float32)
            x_s4 = x_blk * (inv_pts / sc4_f32)[:, :, None]
            d4 = ax_norm - _rtne_e2m1_mag_f32(tl.abs(x_s4)) * sc4_f32[:, :, None]
            err4 = tl.sum(d4 * d4, axis=2)

            pick4 = err4 < err6
            sc_fp8 = tl.where(pick4, sc4_fp8, sc6_fp8)
            x_scaled = tl.reshape(tl.where(pick4[:, :, None], x_s4, x_s6), [32, 64])
            lo, hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
        else:
            sc_raw = amax * (inv_pts / 6.0)
            sc_clamped = tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
            sc_fp8 = sc_clamped.to(tl.float8e4nv)
            inv_sc = inv_pts / sc_fp8.to(tl.float32)
            x_scaled = tl.reshape(x_blk * inv_sc[:, :, None], [32, 64])

            if USE_SR:
                if USE_PHILOX4X:
                    # 4x-vectorized Philox4_32_7: 1 rand4x per 4 elements (5.7x fewer IMAD/LOP3 ops than scalar tl.rand).
                    x_lo, x_hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
                    x0, x2 = tl.split(tl.reshape(x_lo, [32, 16, 2]))
                    x1, x3 = tl.split(tl.reshape(x_hi, [32, 16, 2]))
                    quad_id64 = rows_i64[:, None] * (rk_i64 * 16) + (rk_idx * 16 + offs_k16.to(tl.int64))[None, :]
                    q_lo32 = (quad_id64 & 0xFFFFFFFF).to(tl.int32)
                    q_hi32 = ((quad_id64 >> 32) & 0xFFFFFFFF).to(tl.int32)
                    # Signed int32 form of 0x9E3779B9 (-1640531527) avoids Triton int32 literal range overflow.
                    u0, u1, u2, u3 = tl.rand4x(sr_seed ^ (q_hi32 * -1640531527), q_lo32, n_rounds=7)
                    lo = tl.reshape(tl.join(_sr_e2m1_f32(x0, u0), _sr_e2m1_f32(x2, u2)), [32, 32])
                    hi = tl.reshape(tl.join(_sr_e2m1_f32(x1, u1), _sr_e2m1_f32(x3, u3)), [32, 32])
                else:
                    elem_id64 = rows_i64[:, None] * (rk_i64 * 64) + cols_i64[None, :]
                    lo32 = elem_id64.to(tl.uint32)
                    hi32 = (elem_id64 >> 32).to(tl.uint32)
                    elem_id = (lo32 ^ (hi32 * 0x9E3779B9)).to(tl.int32)
                    u = tl.rand(sr_seed, elem_id)
                    x_sr = _sr_e2m1_f32(x_scaled, u)
                    lo, hi = tl.split(tl.reshape(x_sr, [32, 32, 2]))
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

    @triton.jit(do_not_specialize=["numel", "num_ctas"])
    def _fused_nvfp4_amax_pts_kernel(
        x_ptr,
        partial_amax_ptr,
        done_counter_ptr,
        pts_out_ptr,
        seed_counter_ptr,
        numel,
        num_ctas,
        inv_denom,
        min_pts,
        INC_SEED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        MAX_CTAS: tl.constexpr,
        ALIGNED_N8: tl.constexpr = False,
    ):
        """Single-kernel ``abs().max() -> per_tensor_scale`` reduction (plus optional SR seed advance) using
        ``LDG.E.128`` vectorized loads and L2-coherent last-CTA finalization so ``done_counter`` self-resets to 0
        for static CUDA Graph replay with zero memset."""
        pid = tl.program_id(0).to(tl.int64)
        # Attach tt.divisibility directly on arith.extsi so mask constancy preserves LDG.E.128 vectorization.
        numel_i64 = tl.multiple_of(numel.to(tl.int64), 8) if ALIGNED_N8 else numel.to(tl.int64)
        stride_i64 = num_ctas.to(tl.int64) * BLOCK_SIZE

        local_max_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        offs_blk = tl.arange(0, BLOCK_SIZE)
        base_idx = pid * BLOCK_SIZE
        while base_idx < numel_i64:
            idx = base_idx + offs_blk.to(tl.int64)
            mask = idx < numel_i64
            vals = tl.load((x_ptr + base_idx) + offs_blk, mask=mask, other=0.0).to(tl.float32)
            val_abs = tl.abs(vals)
            # NaN-preserving vector max avoids CTA reductions inside the loop without extra loop-carried state.
            is_nan = (local_max_vec != local_max_vec) | (val_abs != val_abs)
            local_max_vec = tl.where(is_nan, local_max_vec + val_abs, tl.maximum(local_max_vec, val_abs))
            base_idx += stride_i64

        local_nan = tl.sum((local_max_vec != local_max_vec).to(tl.int32), axis=0) > 0
        local_max = tl.max(local_max_vec, axis=0)
        if local_nan:
            # Propagate NaN deterministically without relying on literal float('nan') lowering.
            zero = tl.zeros((), dtype=tl.float32)
            local_max = zero / zero

        tl.store(partial_amax_ptr + pid, local_max, cache_modifier=".cg")
        prev = tl.atomic_add(done_counter_ptr, 1, sem="acq_rel", scope="gpu")
        if prev == num_ctas - 1:
            offs_c = tl.arange(0, MAX_CTAS)
            c_mask = offs_c < num_ctas
            partials = tl.load(partial_amax_ptr + offs_c, mask=c_mask, other=0.0, cache_modifier=".cg")
            any_nan = tl.sum((partials != partials).to(tl.int32), axis=0) > 0
            global_amax = tl.max(partials, axis=0)
            pts_val = tl.where(any_nan, tl.sum(partials, axis=0), tl.maximum(global_amax * inv_denom, min_pts))
            tl.store(pts_out_ptr, pts_val)
            tl.atomic_xchg(done_counter_ptr, 0, sem="release", scope="gpu")
            if INC_SEED:
                tl.store(seed_counter_ptr, tl.load(seed_counter_ptr) + 1)

    @triton.jit(do_not_specialize=["n_partials"])
    def _reduce_nvfp4_amax_partials_pts_kernel(
        partials_ptr,
        pts_out_ptr,
        seed_counter_ptr,
        n_partials,
        inv_denom,
        min_pts,
        INC_SEED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Single-CTA reduction of pre-collected per-CTA post-BF16 amax partials into ``per_tensor_scale``
        (plus optional SR seed advance at the original scale/seed point). Zero grid barriers, zero atomics."""
        n_i64 = n_partials.to(tl.int64)
        offs = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        local_max = tl.zeros((), dtype=tl.float32)
        local_nan = tl.zeros((), dtype=tl.int32)
        base = tl.zeros((), dtype=tl.int64)
        while base < n_i64:
            idx = base + offs
            mask = idx < n_i64
            vals = tl.load(partials_ptr + idx, mask=mask, other=0.0)
            local_nan = local_nan | (tl.sum((vals != vals).to(tl.int32), axis=0) > 0).to(tl.int32)
            chunk_max = tl.max(tl.abs(vals), axis=0)
            local_max = tl.maximum(local_max, chunk_max)
            base += BLOCK_SIZE
        if local_nan != 0:
            zero = tl.zeros((), dtype=tl.float32)
            pts_val = zero / zero
        else:
            pts_val = tl.maximum(local_max * inv_denom, min_pts)
        tl.store(pts_out_ptr, pts_val)
        if INC_SEED:
            tl.store(seed_counter_ptr, tl.load(seed_counter_ptr) + 1)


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


def _get_nvfp4_amax_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (idx, stream_id)
    scratch = _nvfp4_amax_scratch.get(key)
    if scratch is None:
        partial_amax = torch.empty((_NVFP4_AMAX_MAX_CTAS,), dtype=torch.float32, device=device)
        done_counter = torch.zeros((1,), dtype=torch.int32, device=device)
        scratch = (partial_amax, done_counter)
        if not torch.cuda.is_current_stream_capturing():
            _nvfp4_amax_scratch[key] = scratch
    return scratch


def compute_nvfp4_per_tensor_scale(
    x_c: torch.Tensor,
    *,
    e4m3_cap: float,
    use_sr: bool = False,
    seed_counter: torch.Tensor | None = None,
    amax_partials: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute NVFP4 global ``per_tensor_scale`` ``max(abs(x).amax() / (e4m3_cap * 6.0), 1e-12)`` (and advance
    ``seed_counter`` when ``use_sr`` is True) in one fused Triton reduction on CUDA, or stock PyTorch otherwise.

    When ``amax_partials`` is supplied (1-D fp32 per-CTA maxima of already-rounded ``x_c``, with NaN encoded in the
    affected partial), reduces only that small buffer at this exact scale/seed point instead of rescanning ``x_c``.
    """
    inv_denom = 1.0 / (e4m3_cap * _FP4_E2M1_MAX)
    numel = x_c.numel()
    if numel == 0:
        pts = torch.full((1,), _NVFP4_PTS_MIN, dtype=torch.float32, device=x_c.device)
        if use_sr:
            seed_arg = (
                seed_counter
                if seed_counter is not None
                else (_get_sr_seed_counter(x_c.device) if x_c.is_cuda else None)
            )
            if seed_arg is not None:
                seed_arg.add_(1)
        return pts

    use_partials = (
        amax_partials is not None
        and sm120_swiglu_bwd_amax_enabled()
        and amax_partials.ndim == 1
        and amax_partials.dtype == torch.float32
        and amax_partials.device == x_c.device
        and amax_partials.numel() > 0
    )
    if use_partials:
        if x_c.is_cuda and _HAS_TRITON:
            pts = torch.empty((1,), dtype=torch.float32, device=x_c.device)
            seed_arg = seed_counter if seed_counter is not None else _get_sr_seed_counter(x_c.device)
            partials_c = amax_partials.contiguous()
            _reduce_nvfp4_amax_partials_pts_kernel[(1,)](
                partials_c,
                pts,
                seed_arg,
                partials_c.numel(),
                inv_denom,
                _NVFP4_PTS_MIN,
                INC_SEED=use_sr,
                BLOCK_SIZE=_NVFP4_AMAX_BLOCK_SIZE,
                num_warps=8,
                num_stages=2,
            )
            return pts
        pts = _reduce_amax_partials_pts_ref(amax_partials, inv_denom=inv_denom)
        if use_sr and seed_counter is not None:
            seed_counter.add_(1)
        return pts

    if x_c.is_cuda and _HAS_TRITON and sm120_fused_nvfp4_amax_enabled():
        pts = torch.empty((1,), dtype=torch.float32, device=x_c.device)
        seed_arg = seed_counter if seed_counter is not None else _get_sr_seed_counter(x_c.device)
        partial_amax, done_counter = _get_nvfp4_amax_scratch(x_c.device)
        num_ctas = min(_NVFP4_AMAX_MAX_CTAS, max(1, (numel + _NVFP4_AMAX_BLOCK_SIZE - 1) // _NVFP4_AMAX_BLOCK_SIZE))
        aligned_n8 = (
            sm120_nvfp4_philox4x_ldg128_enabled()
            and x_c.element_size() in (2, 4)
            and (x_c.data_ptr() % 16 == 0)
            and (numel % 8 == 0)
            and (numel < (1 << 31))
        )
        _fused_nvfp4_amax_pts_kernel[(num_ctas,)](
            x_c,
            partial_amax,
            done_counter,
            pts,
            seed_arg,
            numel,
            num_ctas,
            inv_denom,
            _NVFP4_PTS_MIN,
            INC_SEED=use_sr,
            BLOCK_SIZE=_NVFP4_AMAX_BLOCK_SIZE,
            MAX_CTAS=_NVFP4_AMAX_MAX_CTAS,
            ALIGNED_N8=aligned_n8,
            num_warps=8,
            num_stages=2,
        )
        return pts
    pts = (x_c.abs().amax().float() * inv_denom).clamp(min=_NVFP4_PTS_MIN).reshape(1)
    if use_sr and seed_counter is not None:
        seed_counter.add_(1)
    return pts


def _quantize_2d_cuda(
    x_2d: torch.Tensor,
    quant_format: str,
    *,
    use_sr: bool = False,
    use_four_six: bool | None = None,
    amax_partials: torch.Tensor | None = None,
) -> _QuantizedMatrix:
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

    four_six = (sm120_dense_lowp_four_six() if use_four_six is None else bool(use_four_six)) and not use_sr
    e4m3_cap = _NVFP4_FOUR_SIX_E4M3_MAX if four_six else _FP8_E4M3_MAX
    rk = (cols + _NVFP4_K_ALIGN - 1) // _NVFP4_K_ALIGN
    k_half_pad = rk * 32
    seed_counter = _get_sr_seed_counter(x_c.device)
    pts = compute_nvfp4_per_tensor_scale(
        x_c,
        e4m3_cap=e4m3_cap,
        use_sr=use_sr,
        seed_counter=seed_counter,
        amax_partials=amax_partials,
    )
    q_u8 = torch.empty((rows, k_half_pad), dtype=torch.uint8, device=x_c.device)
    sf_fp8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.float8_e4m3fn, device=x_c.device)
    if rows > 0 and cols > 0:
        use_fast = sm120_nvfp4_philox4x_ldg128_enabled()
        aligned_xm = (
            use_fast
            and x_c.element_size() in (2, 4)
            and (x_c.stride(1) == 1)
            and (x_c.data_ptr() % 16 == 0)
            and (x_c.stride(0) % 8 == 0)
            and (x_c.stride(0) < (1 << 31))
        )
        aligned_k8 = use_fast and x_c.element_size() in (2, 4) and ((cols % 8) == 0) and (cols < (1 << 31))
        aligned_k64 = (cols % _NVFP4_K_ALIGN) == 0
        _quantize_2d_nvfp4_blocked_kernel[(rm * 4, rk)](
            x_c,
            pts,
            q_u8,
            sf_fp8,
            seed_counter,
            rows,
            cols,
            rk,
            x_c.stride(0),
            USE_SR=use_sr,
            USE_FOUR_SIX=four_six,
            USE_PHILOX4X=use_fast,
            ALIGNED_XM=aligned_xm,
            ALIGNED_K8=aligned_k8,
            ALIGNED_K64=aligned_k64,
            num_warps=4,
            num_stages=2,
        )
    return _QuantizedMatrix(qdata=q_u8, scale=sf_fp8, quant_format="nvfp4", per_tensor_scale=pts)


# ---------------------------------------------------------------------------
# Exclusive Frozen BF16 Storage Offload (CPU Backup + Transparent Restore)
# ---------------------------------------------------------------------------


def _evict_offloaded_backup(weight_id: int) -> None:
    _offloaded_bf16_backups.pop(weight_id, None)


def _evict_packed_member(member_id: int) -> None:
    _packed_member_offloads.pop(member_id, None)


def compute_storage_refcounts(model: nn.Module) -> dict[int, int]:
    """Count parameter/buffer references per storage pointer (``remove_duplicate=False`` catches tied embeddings)."""
    refcounts: dict[int, int] = {}
    for _, param in model.named_parameters(remove_duplicate=False):
        if param.device.type == "meta":
            continue
        storage = param.untyped_storage()
        if storage.nbytes() > 0:
            ptr = storage.data_ptr()
            refcounts[ptr] = refcounts.get(ptr, 0) + 1
    for _, buf in model.named_buffers(remove_duplicate=False):
        if buf.device.type == "meta":
            continue
        storage = buf.untyped_storage()
        if storage.nbytes() > 0:
            ptr = storage.data_ptr()
            refcounts[ptr] = refcounts.get(ptr, 0) + 1
    return refcounts


def _resolve_offloaded_owner(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    """Return ``(owner_weight, cpu_backup, row_start, row_end)`` if ``weight`` (or its packed owner) is offloaded."""
    direct = _offloaded_bf16_backups.get(id(weight))
    if direct is not None:
        owner = direct[0]()
        if owner is weight:
            return owner, direct[1], 0, int(weight.shape[0])
        _offloaded_bf16_backups.pop(id(weight), None)
    member = _packed_member_offloads.get(id(weight))
    if member is not None:
        owner_ref, row_start, row_end = member
        owner = owner_ref()
        if owner is not None:
            owner_rec = _offloaded_bf16_backups.get(id(owner))
            if owner_rec is not None and owner_rec[0]() is owner:
                return owner, owner_rec[1], row_start, row_end
    return None


def _rekey_cached_weight_entry(owner_weight: torch.Tensor) -> None:
    """Update ``_dense_weight_cache`` fingerprint after storage resize (offload or restore) without re-quantizing."""
    key = id(owner_weight)
    record = _dense_weight_cache.get(key)
    if record is None or record[1] is None:
        return
    entry = record[1]
    fwd_fmt, bwd_fmt, four_six, exclude_fwd = record[0][5], record[0][6], record[0][7], record[0][8]
    new_fp = _weight_fingerprint(owner_weight, fwd_fmt, bwd_fmt, four_six, exclude_fwd=exclude_fwd)
    _dense_weight_cache[key] = (
        new_fp,
        _CachedDenseWeight(fingerprint=new_fp, fwd=entry.fwd, bwd_t=entry.bwd_t, alt_bwd_t=entry.alt_bwd_t),
    )


def restore_offloaded_sm120_weight(weight: torch.Tensor) -> bool:
    """Restore an offloaded frozen BF16 weight (or its packed group owner) from its CPU backup back to GPU/device."""
    resolved = _resolve_offloaded_owner(weight)
    if resolved is None:
        return False
    owner, cpu_backup, _, _ = resolved
    if owner.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Cannot restore an offloaded SM120 frozen BF16 weight during CUDA Graph capture; "
            "run at least one eager warmup step at the capture shape before capturing."
        )
    with torch.no_grad():
        storage = owner.untyped_storage()
        expected_bytes = cpu_backup.numel() * cpu_backup.element_size()
        if storage.nbytes() != expected_bytes:
            storage.resize_(expected_bytes)
        owner.copy_(cpu_backup.to(device=owner.device, non_blocking=False))
    _offloaded_bf16_backups.pop(id(owner), None)
    _rekey_cached_weight_entry(owner)
    return True


def _install_offload_hooks(linear: nn.Linear) -> None:
    """Attach idempotent ``state_dict``, ``load_state_dict``, and fallback-forward restore hooks on ``linear``."""
    if getattr(linear, "_halo_sm120_offload_hooks_installed", False):
        return

    def _state_dict_hook(mod: nn.Linear, destination: dict, prefix: str, _local_metadata: dict) -> None:
        weight = getattr(mod, "weight", None)
        if weight is None or weight.untyped_storage().nbytes() != 0:
            return
        resolved = _resolve_offloaded_owner(weight)
        if resolved is not None:
            _, cpu_backup, row_start, row_end = resolved
            destination[prefix + "weight"] = cpu_backup[row_start:row_end].detach().clone()

    def _load_state_dict_pre_hook(
        mod: nn.Linear,
        state_dict: dict,
        prefix: str,
        _local_metadata: dict,
        _strict: bool,
        _missing_keys: list[str],
        _unexpected_keys: list[str],
        _error_msgs: list[str],
    ) -> None:
        weight = getattr(mod, "weight", None)
        if weight is None or (prefix + "weight") not in state_dict:
            return
        if weight.untyped_storage().nbytes() == 0:
            resolved = _resolve_offloaded_owner(weight)
            owner = resolved[0] if resolved is not None else weight
            restore_offloaded_sm120_weight(weight)
            _dense_weight_cache.pop(id(owner), None)

    def _restore_forward_pre_hook(mod: nn.Linear, _args: tuple) -> None:
        weight = getattr(mod, "weight", None)
        if weight is not None and weight.untyped_storage().nbytes() == 0:
            restore_offloaded_sm120_weight(weight)

    setattr(_restore_forward_pre_hook, RESTORE_HOOK_ATTR, True)
    linear._register_state_dict_hook(_state_dict_hook)
    linear._register_load_state_dict_pre_hook(_load_state_dict_pre_hook, with_module=True)
    linear.register_forward_pre_hook(_restore_forward_pre_hook)
    linear._halo_sm120_offload_hooks_installed = True


def offload_frozen_bf16_weight(
    owner_weight: torch.Tensor,
    member_linears: Sequence[tuple[nn.Linear, int, int]],
    storage_refcounts: dict[int, int],
    *,
    allow_cpu: bool = False,
) -> bool:
    """Move an exclusive frozen BF16 base weight storage (standalone or grouped-packed) to CPU backup.

    Strictly skips any storage shared with external parameters/buffers (such as tied ``embed_tokens`` / ``lm_head``)
    by verifying ``storage_refcounts[data_ptr] == len(member_linears)``.
    """
    if not sm120_dense_lowp_offload_bf16_enabled() or not member_linears:
        return False
    if not allow_cpu and owner_weight.device.type != "cuda":
        return False
    if owner_weight.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return False
    if (
        owner_weight.requires_grad
        or hasattr(owner_weight, "_local_tensor")
        or owner_weight.dtype != torch.bfloat16
        or not owner_weight.is_contiguous()
        or owner_weight.storage_offset() != 0
    ):
        return False
    storage = owner_weight.untyped_storage()
    expected_bytes = owner_weight.numel() * owner_weight.element_size()
    if expected_bytes == 0 or storage.nbytes() != expected_bytes:
        return False
    if storage_refcounts.get(storage.data_ptr(), 0) != len(member_linears):
        return False
    for lin, _, _ in member_linears:
        if lin.weight.requires_grad or lin.weight.untyped_storage().data_ptr() != storage.data_ptr():
            return False

    cpu_backup = owner_weight.detach().to(device="cpu", copy=True).contiguous()
    owner_id = id(owner_weight)
    _offloaded_bf16_backups[owner_id] = (weakref.ref(owner_weight), cpu_backup)
    weakref.finalize(owner_weight, _evict_offloaded_backup, owner_id)

    for lin, row_start, row_end in member_linears:
        if lin.weight is not owner_weight:
            member_id = id(lin.weight)
            _packed_member_offloads[member_id] = (weakref.ref(owner_weight), row_start, row_end)
            weakref.finalize(lin.weight, _evict_packed_member, member_id)
        _install_offload_hooks(lin)

    with torch.no_grad():
        storage.resize_(0)
    _rekey_cached_weight_entry(owner_weight)
    return True


def offloaded_bf16_weight_stats() -> tuple[int, int]:
    """Return ``(offloaded_owner_count, total_backup_bytes)`` across live offloaded frozen BF16 base weights."""
    live = [buf for ref, buf in _offloaded_bf16_backups.values() if ref() is not None]
    return len(live), sum(buf.numel() * buf.element_size() for buf in live)


def _estimated_cache_bytes(
    out_features: int, in_features: int, fwd_fmt: str, bwd_fmt: str, *, exclude_fwd: bool = False
) -> int:
    def _matrix_bytes(rows: int, cols: int, fmt: str) -> int:
        if fmt == "mxfp8":
            return rows * cols + ((rows + 127) // 128) * (cols // 128) * 512
        return rows * (cols // 2) + ((rows + 127) // 128) * (cols // 64) * 512 + 4

    skip_fwd = exclude_fwd or fwd_fmt == "bf16"
    fwd_bytes = 0 if skip_fwd else _matrix_bytes(out_features, in_features, fwd_fmt)
    bwd_cols = (
        resolve_lm_head_mxfp8_vocab_pad(out_features) if (fwd_fmt == "bf16" and bwd_fmt == "mxfp8") else out_features
    )
    return fwd_bytes + _matrix_bytes(in_features, bwd_cols, bwd_fmt)


def get_or_build_sm120_dense_weight_cache(
    weight: torch.Tensor,
    *,
    mode: str | None = None,
    bwd_fmt_override: str | None = None,
) -> _CachedDenseWeight | None:
    """Return cached ``sm_120`` quantized forward+backward weights for frozen ``weight [N, K]``.

    Never allocates or queries CUDA memory info during stream capture (returns ``None`` on a miss while
    capturing so callers stay graph-safe). Automatically invalidates on pointer/version changes and frees
    on garbage collection via weakref finalizer.
    """
    formats = _resolve_formats(mode)
    if formats is None or weight.requires_grad or is_sm120_weight_mutable_alias(weight):
        return None
    fwd_fmt, bwd_fmt = formats
    eff_bwd_fmt = bwd_fmt if bwd_fmt_override is None else bwd_fmt_override
    four_six = sm120_dense_lowp_four_six()
    exclude_fwd = (fwd_fmt == "bf16") or (mode is None and _is_weight_fwd_excluded(weight))
    key = id(weight)
    fp = _weight_fingerprint(weight, fwd_fmt, bwd_fmt, four_six, exclude_fwd=exclude_fwd)
    record = _dense_weight_cache.get(key)
    if record is not None and record[0] == fp:
        return record[1]
    if not supports_sm120_dense_lowp_weight(weight, mode=mode):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if weight.untyped_storage().nbytes() == 0:
        if not restore_offloaded_sm120_weight(weight):
            return None
        fp = _weight_fingerprint(weight, fwd_fmt, bwd_fmt, four_six, exclude_fwd=exclude_fwd)

    needed = _estimated_cache_bytes(weight.shape[0], weight.shape[1], fwd_fmt, eff_bwd_fmt, exclude_fwd=exclude_fwd)
    min_free = int(sm120_dense_lowp_min_free_gb() * _DECIMAL_GB)
    driver_free, _ = torch.cuda.mem_get_info(weight.device)
    allocator_free = max(0, torch.cuda.memory_reserved(weight.device) - torch.cuda.memory_allocated(weight.device))
    if driver_free + allocator_free - needed < min_free:
        _dense_weight_cache[key] = (fp, None)
        weakref.finalize(weight, _dense_weight_cache.pop, key, None)
        return None

    with torch.no_grad():
        w_fwd = (
            None if exclude_fwd else _quantize_2d_cuda(weight.detach(), fwd_fmt, use_sr=False, use_four_six=four_six)
        )
        wt_bf16 = weight.detach().t().contiguous()
        if eff_bwd_fmt == "mxfp8" and (wt_bf16.shape[1] % _MXFP8_K_ALIGN) != 0:
            v_pad = resolve_lm_head_mxfp8_vocab_pad(wt_bf16.shape[1])
            wt_bf16 = F.pad(wt_bf16, (0, v_pad - wt_bf16.shape[1]))
        w_bwd_t = _quantize_2d_cuda(wt_bf16, eff_bwd_fmt, use_sr=False, use_four_six=four_six)
        del wt_bf16
    entry = _CachedDenseWeight(fingerprint=fp, fwd=w_fwd, bwd_t=w_bwd_t)
    _dense_weight_cache[key] = (fp, entry)
    weakref.finalize(weight, _dense_weight_cache.pop, key, None)
    return entry


def _get_or_build_cached_bwd_pack(
    weight: torch.Tensor,
    cached: _CachedDenseWeight,
    target_bwd_fmt: str,
) -> _QuantizedMatrix | None:
    """Return a cached backward pack matching ``target_bwd_fmt``, retaining existing packs for live CUDA graphs.

    Checks VRAM headroom for the new pack plus peak BF16 transpose staging before allocating; returns ``None`` when
    headroom is tight so callers fall back without OOM, and raises loudly during CUDA Graph capture.
    """
    existing = cached.bwd_for(target_bwd_fmt)
    if existing is not None:
        return existing
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Cannot switch SM120 dense backward weight cache format during CUDA Graph capture; "
            "run at least one eager warmup step at the capture shape before capturing."
        )
    offloaded = _resolve_offloaded_owner(weight) if weight.untyped_storage().nbytes() == 0 else None
    if weight.untyped_storage().nbytes() == 0 and offloaded is None:
        return None
    pack_bytes = _estimated_cache_bytes(weight.shape[0], weight.shape[1], "bf16", target_bwd_fmt, exclude_fwd=True)
    staging_bytes = weight.numel() * weight.element_size()
    needed = pack_bytes + staging_bytes
    min_free = int(sm120_dense_lowp_min_free_gb() * _DECIMAL_GB)
    driver_free, _ = torch.cuda.mem_get_info(weight.device)
    allocator_free = max(0, torch.cuda.memory_reserved(weight.device) - torch.cuda.memory_allocated(weight.device))
    if driver_free + allocator_free - needed < min_free:
        return None
    four_six = sm120_dense_lowp_four_six()
    with torch.no_grad():
        if offloaded is not None:
            _, cpu_backup, row_start, row_end = offloaded
            wt_bf16 = cpu_backup[row_start:row_end].t().contiguous().to(device=weight.device, non_blocking=False)
        else:
            wt_bf16 = weight.detach().t().contiguous()
        if target_bwd_fmt == "mxfp8" and (wt_bf16.shape[1] % _MXFP8_K_ALIGN) != 0:
            v_pad = resolve_lm_head_mxfp8_vocab_pad(wt_bf16.shape[1])
            wt_bf16 = F.pad(wt_bf16, (0, v_pad - wt_bf16.shape[1]))
        new_bwd_t = _quantize_2d_cuda(wt_bf16, target_bwd_fmt, use_sr=False, use_four_six=four_six)
        del wt_bf16
    updated = _CachedDenseWeight(
        fingerprint=cached.fingerprint,
        fwd=cached.fwd,
        bwd_t=cached.bwd_t,
        alt_bwd_t=new_bwd_t,
    )
    _dense_weight_cache[id(weight)] = (cached.fingerprint, updated)
    return new_bwd_t


def supports_sm120_mxfp8_lm_head(x_2d: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether frozen BF16 ``lm_head`` qualifies for opt-in device-predicated ``SWIZZLE_32_4_4`` MXFP8 execution."""
    if not zero_sync_ce_mxfp8_lm_head_enabled() or sm120_dense_lowp_mode() == "off":
        return False
    if x_2d.ndim != 2 or not x_2d.is_cuda or x_2d.dtype != torch.bfloat16:
        return False
    return supports_sm120_dense_lowp_weight(weight, mode="mxfp8")


def get_or_build_sm120_mxfp8_weight(weight: torch.Tensor) -> _CachedDenseWeight | None:
    """Return cached ``SWIZZLE_32_4_4`` MXFP8 forward/backward weight entry for opt-in frozen ``lm_head`` (O(1) hit)."""
    if not zero_sync_ce_mxfp8_lm_head_enabled() or sm120_dense_lowp_mode() == "off":
        return None
    return get_or_build_sm120_dense_weight_cache(weight, mode="mxfp8")


def is_sm120_lm_head_bf16_fwd_mxfp8_bwd_range_active() -> bool:
    """Whether ``[MIN_TOKENS, MAX_TOKENS]`` admits at least one token count (``MAX_TOKENS == 0`` or ``MIN <= MAX``)."""
    max_tokens = lm_head_bf16_fwd_mxfp8_bwd_max_tokens()
    return max_tokens == 0 or lm_head_bf16_fwd_mxfp8_bwd_min_tokens() <= max_tokens


def supports_sm120_lm_head_bf16_fwd_mxfp8_bwd_weight(weight: torch.Tensor) -> bool:
    """Whether frozen BF16 ``lm_head`` weight qualifies for exact BF16 forward + ``sm_120`` QuACK MXFP8 backward."""
    if (
        not lm_head_bf16_fwd_mxfp8_bwd_enabled()
        or not is_sm120_lm_head_bf16_fwd_mxfp8_bwd_range_active()
        or sm120_dense_lowp_mode() == "off"
    ):
        return False
    return supports_sm120_dense_lowp_weight(weight, mode="bf16_fwd_mxfp8_bwd")


def is_sm120_lm_head_bf16_fwd_mxfp8_bwd_token_count_eligible(num_tokens: int) -> bool:
    """Whether ``num_tokens`` falls inside ``[MIN_TOKENS, MAX_TOKENS]`` (``MAX_TOKENS == 0`` disables upper cap)."""
    if num_tokens < lm_head_bf16_fwd_mxfp8_bwd_min_tokens():
        return False
    max_tokens = lm_head_bf16_fwd_mxfp8_bwd_max_tokens()
    return max_tokens == 0 or num_tokens <= max_tokens


def supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(x_2d: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether frozen BF16 ``lm_head`` call at ``x_2d`` qualifies for exact BF16 forward + ``sm_120`` MXFP8 backward."""
    if x_2d.ndim != 2 or not x_2d.is_cuda or x_2d.dtype != torch.bfloat16:
        return False
    if not is_sm120_lm_head_bf16_fwd_mxfp8_bwd_token_count_eligible(x_2d.shape[0]):
        return False
    return supports_sm120_lm_head_bf16_fwd_mxfp8_bwd_weight(weight)


def get_or_build_sm120_lm_head_bwd_mxfp8_weight(weight: torch.Tensor) -> _CachedDenseWeight | None:
    """Return cached backward-only ``W^T`` MXFP8 entry for frozen ``lm_head`` (O(1) hit, never offloads BF16 ``W``)."""
    if not lm_head_bf16_fwd_mxfp8_bwd_enabled() or sm120_dense_lowp_mode() == "off":
        return None
    return get_or_build_sm120_dense_weight_cache(weight, mode="bf16_fwd_mxfp8_bwd")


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


def sm120_mxfp8_prequant_bwd_dx(
    q_f8: torch.Tensor,
    sf_u8: torch.Tensor,
    cached_weight: _CachedDenseWeight,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute ``dLogits @ W`` on ``sm_120`` QuACK MXFP8 Tensor Cores from pre-quantized ``(q_f8, sf_u8)``."""
    dy_q = _QuantizedMatrix(qdata=q_f8, scale=sf_u8.view(torch.float8_e8m0fnu), quant_format="mxfp8")
    return _quack_blockscaled_mm(dy_q, cached_weight.bwd_t, out_dtype=out_dtype)


def sm120_mxfp8_bwd_dx(d_logits_2d: torch.Tensor, cached_weight: _CachedDenseWeight) -> torch.Tensor:
    """Quantize BF16 ``d_logits_2d`` into MXFP8 (padding cols to 128 if needed) and compute ``dLogits @ W``."""
    cols = d_logits_2d.shape[1]
    k_pad = cached_weight.bwd_t.qdata.shape[1]
    src = F.pad(d_logits_2d, (0, k_pad - cols)) if k_pad > cols else d_logits_2d
    dy_q = _quantize_2d_cuda(src, "mxfp8", use_sr=False, use_four_six=False)
    return _quack_blockscaled_mm(dy_q, cached_weight.bwd_t, out_dtype=d_logits_2d.dtype)


def sm120_dense_linear_fwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x_2d @ weight.T [+ bias]`` on ``sm_120`` MXFP8/NVFP4 Tensor Cores when eligible, else BF16."""
    if supports_sm120_dense_lowp_fwd(x_2d, weight, bias):
        cached = get_or_build_sm120_dense_weight_cache(weight)
        if cached is not None and cached.fwd is not None:
            a_q = _quantize_2d_cuda(
                x_2d, cached.fwd.quant_format, use_sr=False, use_four_six=sm120_dense_lowp_four_six()
            )
            return _quack_blockscaled_mm(a_q, cached.fwd, out_dtype=x_2d.dtype, bias=bias)
    if weight.untyped_storage().nbytes() == 0:
        restore_offloaded_sm120_weight(weight)
    return F.linear(x_2d, weight, bias)


def sm120_dense_linear_bwd_dx(
    grad_out_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    amax_partials: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``grad_out_2d @ weight`` on ``sm_120`` SR NVFP4/MXFP8 Tensor Cores when eligible, else BF16."""
    if supports_sm120_dense_lowp(grad_out_2d, weight):
        target_bwd_fmt = resolve_sm120_dense_bwd_format(
            grad_out_2d.shape[0], proj_names=get_sm120_weight_proj_names(weight)
        )
        cached = get_or_build_sm120_dense_weight_cache(weight, bwd_fmt_override=target_bwd_fmt)
        if cached is not None and target_bwd_fmt is not None:
            bwd_pack = _get_or_build_cached_bwd_pack(weight, cached, target_bwd_fmt)
            if bwd_pack is not None:
                use_sr = bwd_pack.quant_format == "nvfp4" and sm120_dense_lowp_bwd_sr()
                dy_q = _quantize_2d_cuda(
                    grad_out_2d,
                    bwd_pack.quant_format,
                    use_sr=use_sr,
                    use_four_six=(not use_sr and sm120_dense_lowp_four_six()),
                    amax_partials=amax_partials if bwd_pack.quant_format == "nvfp4" else None,
                )
                return _quack_blockscaled_mm(dy_q, bwd_pack, out_dtype=grad_out_2d.dtype)
            if weight.untyped_storage().nbytes() == 0:
                offloaded = _resolve_offloaded_owner(weight)
                if offloaded is not None:
                    _, cpu_backup, row_start, row_end = offloaded
                    w_tmp = cpu_backup[row_start:row_end].to(device=weight.device, non_blocking=False)
                    return torch.mm(grad_out_2d, w_tmp)
            return torch.mm(grad_out_2d, weight)
    if weight.untyped_storage().nbytes() == 0:
        restore_offloaded_sm120_weight(weight)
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
        if need_x:
            amax_partials = find_verified_amax_partials(grad_out, expected_dtype=weight.dtype)
            grad_x = (
                sm120_dense_linear_bwd_dx(grad_out, weight, amax_partials=amax_partials)
                if amax_partials is not None
                else sm120_dense_linear_bwd_dx(grad_out, weight)
            )
        else:
            grad_x = None
        grad_b = grad_out.sum(dim=0) if (ctx.has_bias and need_b) else None
        return grad_x, None, grad_b


def sm120_frozen_linear(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable frozen-base linear ``x_2d @ weight.T [+ bias]`` accelerated on ``sm_120`` MXFP8/NVFP4."""
    if (
        not weight.requires_grad
        and (bias is None or not bias.requires_grad)
        and supports_sm120_dense_lowp(x_2d, weight, bias)
    ):
        return _SM120FrozenLinearFunction.apply(x_2d, weight, bias)
    return F.linear(x_2d, weight, bias)


def _warm_sm120_dense_kernels(device: torch.device, fwd_fmt: str, bwd_fmt: str, *, has_bias: bool) -> None:
    """Precompile shape-polymorphic Triton quantizers and CuTeDSL ``GemmDefaultSm120`` kernels on tiny 128x128 tiles."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_sr = bwd_fmt == "nvfp4" and sm120_dense_lowp_bwd_sr()
    four_six = sm120_dense_lowp_four_six()
    fused_amax = sm120_fused_nvfp4_amax_enabled()
    swiglu_amax = sm120_swiglu_bwd_amax_enabled()
    philox4x_ldg128 = sm120_nvfp4_philox4x_ldg128_enabled()
    sig = (dev_idx, fwd_fmt, bwd_fmt, has_bias, use_sr, four_six, fused_amax, swiglu_amax, philox4x_ldg128)
    if sig in _warmed_gemm_variants or torch.cuda.is_current_stream_capturing():
        return
    with torch.no_grad():
        x = torch.randn((_SF_ROW_TILE, _OUT_ALIGN), dtype=torch.bfloat16, device=device)
        w = torch.randn((_OUT_ALIGN, _OUT_ALIGN), dtype=torch.bfloat16, device=device)
        b = torch.zeros((_OUT_ALIGN,), dtype=torch.bfloat16, device=device) if has_bias else None
        if fwd_fmt != "bf16":
            a_q = _quantize_2d_cuda(x, fwd_fmt, use_sr=False, use_four_six=four_six)
            w_q = _quantize_2d_cuda(w, fwd_fmt, use_sr=False, use_four_six=four_six)
            _quack_blockscaled_mm(a_q, w_q, out_dtype=torch.bfloat16, bias=b)
        dy_q = _quantize_2d_cuda(x, bwd_fmt, use_sr=use_sr, use_four_six=(not use_sr and four_six))
        wt_q = _quantize_2d_cuda(w, bwd_fmt, use_sr=False, use_four_six=four_six)
        _quack_blockscaled_mm(dy_q, wt_q, out_dtype=torch.bfloat16, bias=None)
        if bwd_fmt == "nvfp4" and swiglu_amax:
            dummy_partials = torch.ones((1,), dtype=torch.float32, device=device)
            dummy_seed = torch.tensor([1], dtype=torch.int32, device=device)
            for inc_seed in (False, True):
                compute_nvfp4_per_tensor_scale(
                    x,
                    e4m3_cap=_FP8_E4M3_MAX,
                    use_sr=inc_seed,
                    seed_counter=dummy_seed,
                    amax_partials=dummy_partials,
                )
    _warmed_gemm_variants.add(sig)


def _select_edge_bf16_weight_ids(
    weights: Sequence[tuple[torch.Tensor, bool]],
    skip_edge_layers: int,
    *,
    weight_layer_indices: dict[int, int] | None = None,
    num_layers: int | None = None,
) -> set[int]:
    """Identify weights in leading or trailing decoder layers (``layer_idx < k`` or ``layer_idx >= num_layers - k``)
    to keep on exact BF16 cuBLAS. Requires at least one interior layer (``total_layers > 2 * k``)."""
    if skip_edge_layers <= 0 or not weight_layer_indices:
        return set()
    total_layers = (
        num_layers if (num_layers is not None and num_layers > 0) else (max(weight_layer_indices.values()) + 1)
    )
    if total_layers <= 2 * skip_edge_layers:
        return set()
    upper_start = total_layers - skip_edge_layers
    edge_ids: set[int] = set()
    for weight, _ in weights:
        wid = id(weight)
        layer_idx = weight_layer_indices.get(wid)
        if layer_idx is not None and (layer_idx < skip_edge_layers or layer_idx >= upper_start):
            edge_ids.add(wid)
    return edge_ids


def warm_sm120_dense_lowp_weights(
    weights: list[tuple[torch.Tensor, bool]],
    *,
    mode: str | None = None,
    offload_members: dict[int, Sequence[tuple[nn.Linear, int, int]]] | None = None,
    storage_refcounts: dict[int, int] | None = None,
    on_offloaded: dict[int, Callable[[], None]] | None = None,
    weight_layer_indices: dict[int, int] | None = None,
    num_layers: int | None = None,
) -> tuple[int, int]:
    """Pre-quantize frozen dense ``(weight, has_bias)`` pairs, optionally offload exclusive BF16 storages to CPU
    backups layer-by-layer, pin configured leading/trailing edge layers to exact BF16, and precompile SM120 kernels
    before training or capture. Returns ``(newly_or_already_cached_count, total_cached_bytes)``."""
    formats = _resolve_formats(mode)
    if formats is None or not _HAS_TRITON or not _has_quack_blockscaled():
        return 0, 0
    fwd_fmt, bwd_fmt = formats
    four_six = sm120_dense_lowp_four_six()
    skip_bf16_ids = (
        _select_edge_bf16_weight_ids(
            weights,
            sm120_dense_lowp_skip_edge_layers(),
            weight_layer_indices=weight_layer_indices,
            num_layers=num_layers,
        )
        if mode is None
        else set()
    )
    seen_ids: set[int] = set()
    cached_count = 0
    cached_bytes = 0
    offloaded_any = False
    devices_with_bias: dict[torch.device, set[bool]] = {}
    for weight, has_bias in weights:
        wid = id(weight)
        if wid in seen_ids:
            continue
        seen_ids.add(wid)
        if not supports_sm120_dense_lowp_weight(weight, mode=mode):
            continue
        if wid in skip_bf16_ids:
            # Record an O(1) negative cache entry so edge layers stay on resident GPU BF16 cuBLAS with zero capture alloc.
            exclude_fwd = mode is None and _is_weight_fwd_excluded(weight)
            fp = _weight_fingerprint(weight, fwd_fmt, bwd_fmt, four_six, exclude_fwd=exclude_fwd)
            _dense_weight_cache[wid] = (fp, None)
            weakref.finalize(weight, _dense_weight_cache.pop, wid, None)
            continue
        entry = get_or_build_sm120_dense_weight_cache(weight, mode=mode)
        if entry is not None:
            cached_count += 1
            cached_bytes += entry.nbytes
            devices_with_bias.setdefault(weight.device, set()).add(has_bias)
            if (
                entry.fwd is not None
                and offload_members is not None
                and storage_refcounts is not None
                and wid in offload_members
                and offload_frozen_bf16_weight(weight, offload_members[wid], storage_refcounts)
            ):
                offloaded_any = True
                if on_offloaded is not None and wid in on_offloaded:
                    on_offloaded[wid]()
    if offloaded_any and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        torch.cuda.empty_cache()
    resolved_mode = sm120_dense_lowp_mode() if mode is None else mode
    for device, bias_flags in devices_with_bias.items():
        for flag in bias_flags:
            _warm_sm120_dense_kernels(device, fwd_fmt, bwd_fmt, has_bias=flag)
        if resolved_mode == "hybrid" and sm120_dense_nvfp4_bwd_max_tokens() > 0 and False not in bias_flags:
            _warm_sm120_dense_kernels(device, "bf16", "mxfp8", has_bias=False)
    return cached_count, cached_bytes
