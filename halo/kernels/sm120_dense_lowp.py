"""Native Blackwell ``sm_120`` block-scaled MXFP8 (``MmaMXF8Op``) and NVFP4 (``MmaMXF4NVF4Op``) dense GEMM engine
for frozen LoRA base weights. Keeps ``state_dict`` intact, runs BF16 LoRA adapters unmodified, uses a uniform
precision policy across all shapes, and streams layer-by-layer quantization with immediate CPU BF16 offload."""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import (
    muse_stream_wt_pcie_mode,
    sm120_bwd_amax_fusion_enabled,
    sm120_dense_lowp_bwd_sr,
    sm120_dense_lowp_four_six,
    sm120_dense_lowp_min_free_gb,
    sm120_dense_lowp_min_params,
    sm120_dense_lowp_mode,
    sm120_dense_lowp_mxfp8_bwd_projs,
    sm120_dense_lowp_offload_bf16_enabled,
    sm120_dense_w6a8_fwd_enabled,
    sm120_norm_quant_fusion_enabled,
)
from halo.kernels.sm120_wt_stream import (
    QuantizedMatrix,
    build_sm120_wt_streamer,
    clear_sm120_wt_streamers,
    estimate_packed_layer_bytes,
    invalidate_streamed_sm120_weight,
    is_sm120_wt_streaming_active,
    register_sm120_wt_streamer,
    rekey_streamed_sm120_weight,
    resolve_streamed_sm120_bwd_t,
    resolve_text_decoder_backbone_and_layers,
    unregister_sm120_wt_streamer,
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
_MXFP6_E2M3_PACKED_FORMAT = "mxfp6_e2m3_packed"
_MXFP6_E2M3_MAX = 7.5
_MXFP6_E2M3_DENORM_MASK_F32 = 1048576.0
_MXFP6_E2M3_DENORM_MASK_I32 = 0x49800000
_MXFP6_E2M3_NORMAL_ADD_I32 = -1056440321
_MXFP8_ACT_WEIGHT_FORMATS = frozenset({"mxfp8", _MXFP6_E2M3_PACKED_FORMAT})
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
_NVFP4_AMAX_NAN_BITS = 0x7FC00000
RESTORE_HOOK_ATTR = "_halo_sm120_restore_hook"
_AMAX_BITS_ATTR = "_halo_sm120_amax_bits"
_MODE_FORMATS: dict[str, tuple[str, str]] = {
    "hybrid": ("mxfp8", "nvfp4"),
    "mxfp8": ("mxfp8", "mxfp8"),
    "nvfp4": ("nvfp4", "nvfp4"),
}

# Weakref-finalized frozen weight caches keyed by id(weight) -> (fingerprint, entry_or_none); never alters state_dict.
_dense_weight_cache: dict[int, tuple[tuple, _CachedDenseWeight | None]] = {}
# Weakref-finalized backward-only transposed NVFP4 weight cache (e.g. frozen LM heads with BF16 forward).
_nvfp4_bwd_only_weight_cache: dict[int, tuple[tuple, _QuantizedMatrix | None]] = {}
# Strong pins for backward-only NVFP4 packs referenced by captured CUDA Graphs, keyed by id(weight) and released on
# weight GC or explicit teardown so eager opt-out never frees a live graph pack and teardown never leaks 0.89 GB.
_nvfp4_bwd_only_captured_pins: dict[int, list[_QuantizedMatrix]] = {}
_nvfp4_bwd_only_captured_pin_ids: set[int] = set()
_NVFP4_BWD_WEIGHT_STRIP_ROWS = 1024
# Weakref-finalized forward-only MXFP8 weight cache (e.g. frozen unpadded LM heads with untouched backward).
_mxfp8_fwd_only_weight_cache: dict[int, tuple[tuple, _QuantizedMatrix | None]] = {}
# Strong pins for forward-only MXFP8 packs referenced by captured CUDA Graphs, keyed by id(weight) and released on
# weight GC or explicit teardown so eager opt-out never frees a live graph pack and teardown never leaks 1.39 GB.
_mxfp8_fwd_only_captured_pins: dict[int, list[_QuantizedMatrix]] = {}
_mxfp8_fwd_only_captured_pin_ids: set[int] = set()
_MXFP8_FWD_WEIGHT_STRIP_ROWS = 8192
# Weakref-finalized canonical projection names per frozen base weight: id(weight) -> tuple[str, ...].
_weight_proj_names: dict[int, tuple[str, ...]] = {}
# Weakref-finalized frozen weights opted into packed MXFP6-E2M3 forward caching (W6A8 with MXFP8 activations).
_w6a8_fwd_weights: set[int] = set()
# Weakref-finalized frozen weights whose storage aliases a trainable parameter: id(weight) -> (device, data_ptr).
_mutable_storage_aliases: dict[int, tuple[torch.device, int]] = {}
# Offloaded exclusive frozen BF16 weights: id(owner_weight) -> (weakref(owner_weight), exec_cuda_device).
_offloaded_bf16_records: dict[int, tuple[weakref.ReferenceType[torch.Tensor], torch.device]] = {}
# Packed member slice mapping: id(member_weight) -> (weakref(packed_owner_weight), row_start, row_end).
_packed_member_offloads: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int, int]] = {}
_sr_seed_counters: dict[int, torch.Tensor] = {}
# Per-(device, stream) static L2-coherent reduction scratch: (device_idx, stream_id) -> (partial_amax[256], done[1]).
_nvfp4_amax_scratch: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
# Temporary per-device warmup streams isolating streamable bwd_t allocations from permanent fwd segments.
_bwd_alloc_streams: dict[int, torch.cuda.Stream] = {}
_warmed_gemm_variants: set[tuple[int, str, str, bool, bool, bool, bool]] = set()
_warmed_nvfp4_bwd_only_variants: set[tuple[int, torch.dtype]] = set()
_warmed_mxfp8_fwd_only_variants: set[tuple[int, torch.dtype]] = set()
# Single-slot per-thread handoff for fused norm->MXFP8 and sibling-input MXFP8 deduplication (zero dynamic dicts).
_prequant_mxfp8_local = threading.local()


_QuantizedMatrix = QuantizedMatrix


@dataclass(frozen=True)
class _CachedDenseWeight:
    """Single-pack pre-quantized forward ``W [N, K]`` and transposed backward ``W^T [K, N]`` (``None`` when streamed)."""

    fingerprint: tuple
    fwd: _QuantizedMatrix
    bwd_t: _QuantizedMatrix | None

    @property
    def nbytes(self) -> int:
        return self.fwd.nbytes + (0 if self.bwd_t is None else self.bwd_t.nbytes)


@dataclass(frozen=True)
class _PreQuantizedMXFP8Slot:
    """Single-slot verified descriptor binding a pre-quantized MXFP8 activation to its BF16 source tensor."""

    source_ref: weakref.ReferenceType[torch.Tensor]
    data_ptr: int
    version: int
    storage_offset: int
    rows: int
    cols: int
    dtype: torch.dtype
    device: torch.device
    qmat: _QuantizedMatrix | None


@dataclass(frozen=True)
class _AmaxBitsMetadata:
    """Verified autograd-edge descriptor binding a 1-element ordered-int32 global amax tensor to one ``dY``."""

    amax_bits: torch.Tensor
    version: int
    data_ptr: int
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    numel: int
    dtype: torch.dtype
    device: torch.device


def _slot_matches_tensor(slot: _PreQuantizedMXFP8Slot, tensor: torch.Tensor) -> bool:
    if tensor.is_inference() or torch.is_inference_mode_enabled():
        return False
    src = slot.source_ref()
    if src is None or src.is_inference() or src._version != slot.version or src.data_ptr() != slot.data_ptr:
        return False
    return (
        tensor.is_contiguous()
        and tensor.ndim >= 2
        and tensor.data_ptr() == slot.data_ptr
        and tensor.storage_offset() == slot.storage_offset
        and tensor._version == slot.version
        and tensor.dtype == slot.dtype
        and tensor.device == slot.device
        and tensor.numel() == slot.rows * slot.cols
        and int(tensor.shape[-1]) == slot.cols
    )


def publish_prequantized_mxfp8(tensor: torch.Tensor, q_f8: torch.Tensor, sf_u8: torch.Tensor) -> None:
    """Publish a pre-quantized MXFP8 pair for contiguous BF16 ``tensor`` into the single thread-local slot."""
    if not sm120_norm_quant_fusion_enabled() or torch.is_inference_mode_enabled() or tensor.is_inference():
        return
    if (
        not tensor.is_contiguous()
        or tensor.ndim < 2
        or tensor.numel() == 0
        or tensor.dtype != torch.bfloat16
        or int(tensor.shape[-1]) % _MXFP8_K_ALIGN != 0
    ):
        return
    cols = int(tensor.shape[-1])
    rows = tensor.numel() // cols
    rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    rk = cols // _MXFP8_K_ALIGN
    if (
        q_f8.shape != (rows, cols)
        or q_f8.dtype != torch.float8_e4m3fn
        or q_f8.device != tensor.device
        or sf_u8.shape != (rm, rk, 32, 4, 4)
        or sf_u8.device != tensor.device
    ):
        return
    scale = sf_u8.view(torch.float8_e8m0fnu) if sf_u8.dtype != torch.float8_e8m0fnu else sf_u8
    qmat = _QuantizedMatrix(qdata=q_f8, scale=scale, quant_format="mxfp8")
    _prequant_mxfp8_local.slot = _PreQuantizedMXFP8Slot(
        source_ref=weakref.ref(tensor),
        data_ptr=tensor.data_ptr(),
        version=tensor._version,
        storage_offset=tensor.storage_offset(),
        rows=rows,
        cols=cols,
        dtype=tensor.dtype,
        device=tensor.device,
        qmat=qmat,
    )


def clear_prequantized_mxfp8() -> None:
    """Clear the thread-local pre-quantized MXFP8 slot, releasing any cached activation buffers immediately."""
    _prequant_mxfp8_local.slot = None


def find_prequantized_mxfp8(x_2d: torch.Tensor) -> _QuantizedMatrix | None:
    """Return a verified pre-quantized MXFP8 activation matching ``x_2d``, or ``None`` on a miss."""
    if not sm120_norm_quant_fusion_enabled() or torch.is_inference_mode_enabled() or x_2d.is_inference():
        return None
    slot: _PreQuantizedMXFP8Slot | None = getattr(_prequant_mxfp8_local, "slot", None)
    if slot is None:
        return None
    if slot.source_ref() is None:
        _prequant_mxfp8_local.slot = None
        return None
    if slot.qmat is not None and _slot_matches_tensor(slot, x_2d):
        return slot.qmat
    return None


def _store_shared_mxfp8(x_2d: torch.Tensor, qmat: _QuantizedMatrix) -> None:
    """Populate a pending :func:`share_mxfp8_input` slot after the first sibling projection quantizes ``x_2d``."""
    if (
        qmat.quant_format != "mxfp8"
        or not sm120_norm_quant_fusion_enabled()
        or torch.is_inference_mode_enabled()
        or x_2d.is_inference()
    ):
        return
    slot: _PreQuantizedMXFP8Slot | None = getattr(_prequant_mxfp8_local, "slot", None)
    if slot is None or slot.qmat is not None or not _slot_matches_tensor(slot, x_2d):
        return
    _prequant_mxfp8_local.slot = _PreQuantizedMXFP8Slot(
        source_ref=slot.source_ref,
        data_ptr=slot.data_ptr,
        version=slot.version,
        storage_offset=slot.storage_offset,
        rows=slot.rows,
        cols=slot.cols,
        dtype=slot.dtype,
        device=slot.device,
        qmat=qmat,
    )


@contextlib.contextmanager
def share_mxfp8_input(tensor: torch.Tensor) -> Iterator[None]:
    """Scope shared MXFP8 reuse across sibling projections consuming ``tensor`` and release the buffers on exit.

    If the immediately preceding fused norm already published an MXFP8 pair for ``tensor``, adopts it and clears the
    slot on exit; otherwise caches the first sibling's MXFP8 quantization for reuse by subsequent siblings.
    """
    prev: _PreQuantizedMXFP8Slot | None = getattr(_prequant_mxfp8_local, "slot", None)
    if prev is not None and prev.source_ref() is None:
        _prequant_mxfp8_local.slot = None
        prev = None
    if (
        not sm120_norm_quant_fusion_enabled()
        or torch.is_inference_mode_enabled()
        or tensor.is_inference()
        or not tensor.is_contiguous()
        or tensor.ndim < 2
        or tensor.numel() == 0
        or tensor.dtype != torch.bfloat16
        or int(tensor.shape[-1]) % _MXFP8_K_ALIGN != 0
    ):
        yield
        return
    if prev is not None and _slot_matches_tensor(prev, tensor):
        try:
            yield
        finally:
            _prequant_mxfp8_local.slot = None
        return
    cols = int(tensor.shape[-1])
    rows = tensor.numel() // cols
    _prequant_mxfp8_local.slot = _PreQuantizedMXFP8Slot(
        source_ref=weakref.ref(tensor),
        data_ptr=tensor.data_ptr(),
        version=tensor._version,
        storage_offset=tensor.storage_offset(),
        rows=rows,
        cols=cols,
        dtype=tensor.dtype,
        device=tensor.device,
        qmat=None,
    )
    try:
        yield
    finally:
        _prequant_mxfp8_local.slot = prev


def attach_nvfp4_amax_bits(tensor: torch.Tensor, amax_bits: torch.Tensor) -> None:
    """Attach a 1-element ordered-int32 post-BF16 global amax tensor onto ``tensor`` for autograd-edge handoff."""
    if (
        tensor.is_inference()
        or not tensor.is_contiguous()
        or amax_bits.shape != (1,)
        or amax_bits.dtype != torch.int32
        or not amax_bits.is_contiguous()
        or amax_bits.device != tensor.device
    ):
        return
    meta = _AmaxBitsMetadata(
        amax_bits=amax_bits,
        version=tensor._version,
        data_ptr=tensor.data_ptr(),
        storage_offset=tensor.storage_offset(),
        shape=tuple(tensor.shape),
        stride=tuple(tensor.stride()),
        numel=tensor.numel(),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    setattr(tensor, _AMAX_BITS_ATTR, meta)


def find_verified_nvfp4_amax_bits(
    tensor: torch.Tensor, *, expected_dtype: torch.dtype | None = None
) -> torch.Tensor | None:
    """Return pre-collected ordered-int32 amax bits attached to ``tensor`` only if it survived the autograd edge
    unmodified (same version, storage, layout, dtype, and device), else ``None`` for full-tensor scan fallback."""
    if not sm120_bwd_amax_fusion_enabled() or tensor.is_inference():
        return None
    meta = getattr(tensor, _AMAX_BITS_ATTR, None)
    if not isinstance(meta, _AmaxBitsMetadata):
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
    bits = meta.amax_bits
    if bits.shape != (1,) or bits.dtype != torch.int32 or not bits.is_contiguous() or bits.device != tensor.device:
        return None
    return bits


def encode_nvfp4_amax_bits_ref(x: torch.Tensor) -> torch.Tensor:
    """Encode ``x.float().abs().amax()`` as an ordered 1-element ``int32`` bit pattern (``0x7FC00000`` on NaN),
    matching the Triton ``atomic_max`` ordered-int32 reduction bit-for-bit."""
    if x.numel() == 0:
        return torch.zeros((1,), dtype=torch.int32, device=x.device)
    x_f32 = x.float()
    any_nan = torch.isnan(x_f32).any()
    clean = torch.where(torch.isnan(x_f32), torch.zeros_like(x_f32), x_f32.abs())
    amax_f32 = clean.amax().reshape(1).contiguous()
    bits = amax_f32.view(torch.int32)
    nan_bits = torch.full((1,), _NVFP4_AMAX_NAN_BITS, dtype=torch.int32, device=x.device)
    return torch.where(any_nan, nan_bits, bits)


def finalize_nvfp4_pts_from_amax_bits_ref(amax_bits: torch.Tensor, *, inv_denom: float) -> torch.Tensor:
    """Convert 1-element ordered ``int32`` amax bits into ``per_tensor_scale`` ``fp32[1]``, preserving NaN,
    ``+Inf``, and the ``1e-12`` floor."""
    amax_f32 = amax_bits.contiguous().view(torch.float32).reshape(1)
    is_nan = torch.isnan(amax_f32)
    pts_finite = (amax_f32 * inv_denom).clamp(min=_NVFP4_PTS_MIN)
    return torch.where(is_nan, amax_f32, pts_finite)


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


@functools.lru_cache(maxsize=1)
def _has_quack_mxfp6_e2m3_packed() -> bool:
    """Whether ``quack`` exposes packed SM120 ``MXFP6_E2M3_PACKED`` and ``MmaMXF8F6F4OpFull``."""
    try:
        import quack.gemm_interface  # noqa: F401, PLC0415
        import quack.gemm_sm120 as gemm_sm120  # noqa: PLC0415
        from quack.blockscaled.operand import (  # noqa: PLC0415
            MXFP6_E2M3_PACKED,
            MXFP8_E4M3,
            BlockScaledOperand,  # noqa: F401
            mma_kind_for_pair,
        )
    except Exception:
        return False
    return (
        getattr(MXFP6_E2M3_PACKED, "name", None) == _MXFP6_E2M3_PACKED_FORMAT
        and getattr(MXFP6_E2M3_PACKED, "storage_layout", None) == "packed_lsb_v1"
        and mma_kind_for_pair(MXFP8_E4M3, MXFP6_E2M3_PACKED) == "mxf8f6f4"
        and hasattr(gemm_sm120, "MmaMXF8F6F4OpFull")
    )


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


def is_sm120_dense_lowp_active(device: torch.device | int | None = None, *, mode: str | None = None) -> bool:
    """Whether SM120 dense low-precision is enabled by env/mode and ``device`` is an ``sm_120`` CUDA GPU."""
    resolved = sm120_dense_lowp_mode() if mode is None else mode
    return resolved in _MODE_FORMATS and is_sm120_cuda_device(device)


def resolve_sm120_activation_format(weight_format: str) -> str:
    """Activation quantization format paired with a cached weight format (W6A8 pairs MXFP8 A with MXFP6-E2M3 B)."""
    return "mxfp8" if weight_format == _MXFP6_E2M3_PACKED_FORMAT else weight_format


def resolve_sm120_dense_formats(
    *,
    proj_names: Sequence[str] | None = None,
    mode: str | None = None,
    weight: torch.Tensor | None = None,
    w6a8_fwd: bool | None = None,
) -> tuple[str, str] | None:
    """Uniform ``(fwd_fmt, bwd_fmt)`` policy for a frozen dense projection across all sequence lengths and batch sizes.

    In ``hybrid`` mode, forward uses ``mxfp8`` (or ``mxfp6_e2m3_packed`` W6A8 for registered Muse Glimmer frozen
    weights when ``HALO_SM120_DENSE_W6A8_FWD=1`` and QuACK exposes ``MXFP6_E2M3_PACKED``) and backward ``dX`` uses
    ``nvfp4`` with stochastic rounding on every wrapped projection by default; ``HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS``
    may list canonical projection names (or ``all``) to keep in ``mxfp8`` backward.
    """
    resolved = sm120_dense_lowp_mode() if mode is None else mode
    base = _MODE_FORMATS.get(resolved)
    if base is None:
        return None
    fwd_fmt, bwd_fmt = base
    use_w6a8 = (weight is not None and is_sm120_w6a8_fwd_weight(weight)) if w6a8_fwd is None else bool(w6a8_fwd)
    if (
        resolved == "hybrid"
        and fwd_fmt == "mxfp8"
        and use_w6a8
        and sm120_dense_w6a8_fwd_enabled()
        and _has_quack_mxfp6_e2m3_packed()
    ):
        fwd_fmt = _MXFP6_E2M3_PACKED_FORMAT
    if resolved == "hybrid" and bwd_fmt == "nvfp4":
        mxfp8_bwd = sm120_dense_lowp_mxfp8_bwd_projs()
        if "all" in mxfp8_bwd or (proj_names and any(name in mxfp8_bwd for name in proj_names)):
            return fwd_fmt, "mxfp8"
    return fwd_fmt, bwd_fmt


def _min_k_align(quant_format: str) -> int:
    return _MXFP8_K_ALIGN if quant_format in _MXFP8_ACT_WEIGHT_FORMATS else _NVFP4_K_ALIGN


def _weight_fingerprint(
    weight: torch.Tensor,
    fwd_fmt: str,
    bwd_fmt: str,
    use_four_six: bool,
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
    )


def register_sm120_weight_proj_names(weight: torch.Tensor, proj_names: str | Sequence[str]) -> None:
    """Bind canonical projection names (e.g. ``"down_proj"``, ``"o_proj"``, ``"q_proj"``) to frozen ``weight`` via
    weakref finalization so the uniform projection precision policy applies across all call paths."""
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


def register_sm120_w6a8_fwd_weight(weight: torch.Tensor) -> None:
    """Opt frozen ``weight`` into packed SM120 MXFP6-E2M3 forward caching (W6A8) with weakref cleanup."""
    wid = id(weight)
    if wid in _w6a8_fwd_weights:
        return
    _w6a8_fwd_weights.add(wid)
    weakref.finalize(weight, _w6a8_fwd_weights.discard, wid)


def unregister_sm120_w6a8_fwd_weight(weight: torch.Tensor) -> None:
    """Remove ``weight`` from the packed SM120 MXFP6-E2M3 forward opt-in set."""
    _w6a8_fwd_weights.discard(id(weight))


def is_sm120_w6a8_fwd_weight(weight: torch.Tensor) -> bool:
    """Whether frozen ``weight`` is opted into packed SM120 MXFP6-E2M3 forward caching."""
    return id(weight) in _w6a8_fwd_weights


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
    _nvfp4_bwd_only_weight_cache.pop(wid, None)
    _mxfp8_fwd_only_weight_cache.pop(wid, None)
    invalidate_streamed_sm120_weight(wid)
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


def is_sm120_aligned_weight_shape(
    out_features: int,
    in_features: int,
    *,
    fwd_fmt: str = "mxfp8",
    bwd_fmt: str = "nvfp4",
) -> bool:
    """Whether ``[out_features, in_features]`` satisfies SM120 128-row/col tile and block-scaled K-alignment."""
    if out_features <= 0 or in_features <= 0:
        return False
    if out_features % _OUT_ALIGN != 0 or in_features % _OUT_ALIGN != 0:
        return False
    return in_features % _min_k_align(fwd_fmt) == 0 and out_features % _min_k_align(bwd_fmt) == 0


def is_sm120_eligible_weight_shape(
    out_features: int,
    in_features: int,
    *,
    fwd_fmt: str = "mxfp8",
    bwd_fmt: str = "nvfp4",
    min_params: int | None = None,
) -> bool:
    """Whether ``[out_features, in_features]`` meets SM120 tile alignment and the minimum weight-parameter floor."""
    if not is_sm120_aligned_weight_shape(out_features, in_features, fwd_fmt=fwd_fmt, bwd_fmt=bwd_fmt):
        return False
    floor = sm120_dense_lowp_min_params() if min_params is None else max(0, int(min_params))
    return out_features * in_features >= floor


def _resolve_weight_exec_device(weight: torch.Tensor) -> torch.device | None:
    """Execution CUDA device for ``weight``: its own device if resident on CUDA, or its recorded GPU cache device
    when its BF16 ``Parameter.data`` has been offloaded to CPU."""
    if weight.is_cuda:
        return weight.device
    resolved = _resolve_offloaded_owner(weight)
    if resolved is not None:
        _, orig_device, _, _ = resolved
        if orig_device.type == "cuda":
            return orig_device
    return None


def supports_sm120_dense_lowp_weight(weight: torch.Tensor, *, mode: str | None = None) -> bool:
    """Whether frozen dense ``weight [N, K]`` qualifies for native ``sm_120`` block-scaled caching."""
    formats = resolve_sm120_dense_formats(proj_names=get_sm120_weight_proj_names(weight), mode=mode, weight=weight)
    if formats is None or not _HAS_TRITON or not _has_quack_blockscaled():
        return False
    exec_device = _resolve_weight_exec_device(weight)
    if (
        weight.ndim != 2
        or weight.requires_grad
        or is_sm120_weight_mutable_alias(weight)
        or exec_device is None
        or exec_device.type != "cuda"
        or weight.dtype != torch.bfloat16
        or type(weight.data) is not torch.Tensor
        or weight.layout != torch.strided
        or getattr(weight, "is_quantized", False)
    ):
        return False
    if not is_sm120_cuda_device(exec_device):
        return False
    fwd_fmt, bwd_fmt = formats
    return is_sm120_eligible_weight_shape(weight.shape[0], weight.shape[1], fwd_fmt=fwd_fmt, bwd_fmt=bwd_fmt)


def supports_sm120_dense_lowp(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    mode: str | None = None,
) -> bool:
    """Whether ``x_2d @ weight.T [+ bias]`` should run on native ``sm_120`` MXFP8/NVFP4 Tensor Cores."""
    if x_2d.ndim != 2 or x_2d.shape[0] <= 0 or not x_2d.is_cuda or x_2d.dtype != torch.bfloat16:
        return False
    exec_device = _resolve_weight_exec_device(weight)
    if exec_device != x_2d.device:
        return False
    if bias is not None and (
        bias.ndim != 1
        or bias.requires_grad
        or bias.device != x_2d.device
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


def _compute_e8m0_rceil_ref(
    amax_f32: torch.Tensor, *, max_val: float = _FP8_E4M3_MAX
) -> tuple[torch.Tensor, torch.Tensor]:
    """OCP MX RCEIL E8M0 biased exponent in ``[1, 253]`` and exact ``inv_scale`` fp32."""
    ratio = (amax_f32 * (1.0 / _FP8_E4M3_MAX) if max_val == _FP8_E4M3_MAX else amax_f32 / max_val).contiguous()
    ratio_i32 = ratio.view(torch.int32)
    exp_biased = (ratio_i32 >> 23) & 0xFF
    has_frac = (ratio_i32 & 0x7FFFFF) != 0
    code = (exp_biased + has_frac.to(torch.int32)).clamp(min=1, max=253)
    inv_scale = ((254 - code) << 23).view(torch.float32)
    return code.to(torch.uint8), inv_scale


def pack_uint6_ref(codes: torch.Tensor) -> torch.Tensor:
    """Pack 6-bit codes (low 6 bits of ``uint8``) into QuACK/CUTLASS ``packed_lsb_v1`` little-endian bitstream:
    ``(..., K) uint8 -> (..., 3 * K // 4) uint8`` (4 codes per 3 bytes)."""
    if codes.dtype != torch.uint8:
        raise TypeError(f"pack_uint6_ref expects torch.uint8, got {codes.dtype}")
    cols = int(codes.shape[-1])
    if cols % 4 != 0:
        raise ValueError(f"pack_uint6_ref requires last dim divisible by 4, got {cols}")
    c = (codes & 0x3F).reshape(*codes.shape[:-1], cols // 4, 4)
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    packed = torch.stack((c0 | (c1 << 6), (c1 >> 2) | (c2 << 4), (c2 >> 4) | (c3 << 2)), dim=-1)
    return packed.reshape(*codes.shape[:-1], 3 * (cols // 4)).contiguous()


def unpack_uint6_ref(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_uint6_ref`: ``(..., 3 * K // 4) uint8 -> (..., K) uint8`` codes in ``[0, 63]``."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"unpack_uint6_ref expects torch.uint8, got {packed.dtype}")
    packed_cols = int(packed.shape[-1])
    if packed_cols % 3 != 0:
        raise ValueError(f"unpack_uint6_ref requires last dim divisible by 3, got {packed_cols}")
    b = packed.reshape(*packed.shape[:-1], packed_cols // 3, 3)
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    codes = torch.stack(
        (b0 & 0x3F, (b0 >> 6) | ((b1 & 0x0F) << 2), (b1 >> 4) | ((b2 & 0x03) << 4), b2 >> 2),
        dim=-1,
    )
    return codes.reshape(*packed.shape[:-1], (packed_cols // 3) * 4).contiguous()


def encode_fp6_e2m3_codes_ref(values_f32: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even encode fp32 values onto IEEE/OCP FP6 E2M3FN 6-bit codes in ``[0, 63]`` (bit 5 = sign,
    bits 4:3 = exponent with bias 1, bits 2:0 = mantissa; max magnitude ``7.5``; NaN saturates finite)."""
    x_i32 = values_f32.contiguous().view(torch.int32)
    ax_i32 = x_i32 & 0x7FFFFFFF
    is_nan = ax_i32 > 0x7F800000
    sign_code = torch.where((x_i32 < 0) & (~is_nan), 32, 0)
    ax = ax_i32.view(torch.float32)
    sat = ~(ax < _MXFP6_E2M3_MAX)
    den = (~sat) & (ax < 1.0)
    denorm_code = (ax + _MXFP6_E2M3_DENORM_MASK_F32).view(torch.int32) - _MXFP6_E2M3_DENORM_MASK_I32
    mant_odd = (ax_i32 >> 20) & 1
    normal_code = (ax_i32 + _MXFP6_E2M3_NORMAL_ADD_I32 + mant_odd) >> 20
    mag_code = torch.where(sat, 31, torch.where(den, denorm_code, normal_code))
    return (mag_code | sign_code).to(torch.uint8)


def decode_fp6_e2m3_codes_ref(codes_u8: torch.Tensor) -> torch.Tensor:
    """Decode unpacked 6-bit FP6 E2M3FN codes (low 6 bits of ``uint8``) to exact fp32 values."""
    sign = 1.0 - 2.0 * ((codes_u8 >> 5) & 1).float()
    exp = ((codes_u8 >> 3) & 0x03).float()
    man = (codes_u8 & 0x07).float()
    normal = torch.exp2(exp - 1.0) * (1.0 + man / 8.0)
    subnormal = man / 8.0
    return sign * torch.where(exp > 0, normal, subnormal)


def quantize_mxfp6_e2m3_blocked_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-accurate reference MXFP6-E2M3 (OCP MX RCEIL E8M0, block 32, ``packed_lsb_v1``) quantizer returning
    ``(q_packed_u8 [rows, 3*cols//4], sf_blocked_u8 (rm, rk, 32, 4, 4))``."""
    if x.ndim != 2 or x.shape[1] % _MXFP8_K_ALIGN != 0:
        raise ValueError(
            f"quantize_mxfp6_e2m3_blocked_ref requires 2-D tensor with cols % {_MXFP8_K_ALIGN} == 0, "
            f"got {tuple(x.shape)}"
        )
    rows, cols = x.shape
    x_f32 = x.float().reshape(rows, cols // _MXFP8_BLOCK_SIZE, _MXFP8_BLOCK_SIZE)
    ax_blk = x_f32.abs()
    is_finite = torch.isfinite(x_f32)
    has_nonfinite = (~is_finite).any(dim=-1)
    finite_amax = torch.where(is_finite, ax_blk, torch.zeros_like(ax_blk)).amax(dim=-1)
    amax = torch.where(has_nonfinite, torch.full_like(finite_amax, float("inf")), finite_amax)
    code_u8, inv_scale = _compute_e8m0_rceil_ref(amax, max_val=_MXFP6_E2M3_MAX)
    codes = encode_fp6_e2m3_codes_ref((x_f32 * inv_scale.unsqueeze(-1)).reshape(rows, cols))
    return pack_uint6_ref(codes), pack_blocked_scales_2d(code_u8)


def dequantize_mxfp6_e2m3_blocked_ref(q_packed: torch.Tensor, sf_blocked: torch.Tensor) -> torch.Tensor:
    """Dequantize packed MXFP6-E2M3 ``(uint8 [rows, 3*cols//4], (rm, rk, 32, 4, 4) E8M0)`` to fp32 ``[rows, cols]``."""
    if q_packed.ndim != 2 or q_packed.dtype != torch.uint8 or q_packed.shape[1] % 3 != 0:
        raise ValueError(
            f"dequantize_mxfp6_e2m3_blocked_ref expects 2-D uint8 tensor with cols % 3 == 0, "
            f"got dtype={q_packed.dtype} shape={tuple(q_packed.shape)}"
        )
    rows = int(q_packed.shape[0])
    codes = unpack_uint6_ref(q_packed)
    cols = int(codes.shape[1])
    vals = decode_fp6_e2m3_codes_ref(codes)
    code_u8 = unpack_blocked_scales_2d(sf_blocked.view(torch.uint8), rows, cols // _MXFP8_BLOCK_SIZE)
    scale_f32 = (code_u8.to(torch.int32) << 23).view(torch.float32)
    return (vals.reshape(rows, cols // _MXFP8_BLOCK_SIZE, _MXFP8_BLOCK_SIZE) * scale_f32.unsqueeze(-1)).reshape(
        rows, cols
    )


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


def _philox4x32_7_quads_u01_ref(seed: int, rows: int, rk: int, device: torch.device) -> torch.Tensor:
    """Pure-PyTorch 7-round ``Philox4_32_7`` matching Triton NVFP4 ``tl.rand4x(..., n_rounds=7)`` bit-for-bit."""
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
    sr_seed: int | None = None,
    amax_bits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-accurate reference NVFP4 (E2M1x2 packed uint8, block-16 E4M3 scales, fp32 per-tensor scale) quantizer."""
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
        amax_bits is not None
        and sm120_bwd_amax_fusion_enabled()
        and amax_bits.shape == (1,)
        and amax_bits.dtype == torch.int32
        and amax_bits.device == x.device
    ):
        pts = finalize_nvfp4_pts_from_amax_bits_ref(amax_bits, inv_denom=inv_denom)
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
    """Exact CPU/CUDA numerical reference matching SM120 MXFP8, W6A8 (MXFP8 x MXFP6-E2M3), or NVFP4 forward GEMM."""
    if quant_format == "mxfp8":
        qa, sfa = quantize_mxfp8_blocked_ref(x_2d)
        qw, sfw = quantize_mxfp8_blocked_ref(weight)
        out = torch.mm(dequantize_mxfp8_blocked_ref(qa, sfa), dequantize_mxfp8_blocked_ref(qw, sfw).t())
    elif quant_format == _MXFP6_E2M3_PACKED_FORMAT:
        qa, sfa = quantize_mxfp8_blocked_ref(x_2d)
        qw, sfw = quantize_mxfp6_e2m3_blocked_ref(weight)
        out = torch.mm(dequantize_mxfp8_blocked_ref(qa, sfa), dequantize_mxfp6_e2m3_blocked_ref(qw, sfw).t())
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
    sr_seed: int | None = None,
    amax_bits: torch.Tensor | None = None,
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
            sr_seed=sr_seed,
            amax_bits=amax_bits,
        )
        qwt, sfwt, pts_wt = quantize_nvfp4_blocked_ref(wt, use_sr=False, use_four_six=use_four_six)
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
        """Blackwell PTX hardware RN pack: ``lo_f32`` -> low nibble [3:0], ``hi_f32`` -> high nibble [7:4]."""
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
    def e8m0_rceil_scale_and_inv(amax_f32):
        """OCP MX RCEIL E8M0 scale: ``code = ceil(log2(amax / 448.0)) + 127`` in ``[1, 253]`` and exact ``inv_scale``."""
        ratio_i32 = (amax_f32 * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exp_biased = (ratio_i32 >> 23) & 0xFF
        has_frac = (ratio_i32 & 0x7FFFFF) != 0
        code = tl.minimum(tl.maximum(exp_biased + has_frac.to(tl.int32), 1), 253)
        inv_scale = ((254 - code) << 23).to(tl.float32, bitcast=True)
        return code.to(tl.uint8), inv_scale

    @triton.jit
    def _e8m0_rceil_scale_and_inv_div(amax_f32, MAX_VAL: tl.constexpr):
        """Exact-division OCP MX RCEIL E8M0 scale: ``code = ceil(log2(amax / MAX_VAL)) + 127`` in ``[1, 253]``."""
        ratio_i32 = tl.math.div_rn(amax_f32, MAX_VAL).to(tl.int32, bitcast=True)
        exp_biased = (ratio_i32 >> 23) & 0xFF
        has_frac = (ratio_i32 & 0x7FFFFF) != 0
        code = tl.minimum(tl.maximum(exp_biased + has_frac.to(tl.int32), 1), 253)
        inv_scale = ((254 - code) << 23).to(tl.float32, bitcast=True)
        return code.to(tl.uint8), inv_scale

    @triton.jit
    def _encode_fp6_e2m3_codes(x):
        """Exact IEEE/OCP FP6 E2M3FN RTNE encoding to ``tl.int32`` 6-bit codes in ``[0, 63]``."""
        x_i32 = x.to(tl.int32, bitcast=True)
        ax_i32 = x_i32 & 0x7FFFFFFF
        is_nan = ax_i32 > 0x7F800000
        sign_code = tl.where((x_i32 < 0) & (~is_nan), 32, 0)
        ax = ax_i32.to(tl.float32, bitcast=True)
        sat = ~(ax < 7.5)
        den = (~sat) & (ax < 1.0)
        denorm_code = (ax + 1048576.0).to(tl.int32, bitcast=True) - 0x49800000
        mant_odd = (ax_i32 >> 20) & 1
        normal_code = (ax_i32 + (-1056440321) + mant_odd) >> 20
        mag_code = tl.where(sat, 31, tl.where(den, denorm_code, normal_code))
        return mag_code | sign_code

    @triton.jit(do_not_specialize=["M", "K", "RK"])
    def _quantize_2d_mxfp6_e2m3_blocked_kernel(
        x_ptr,
        q_ptr,
        sf_ptr,
        M,
        K,
        RK,
    ):
        """Quantize ``[M, K]`` bf16 into ``packed_lsb_v1`` MXFP6-E2M3 ``[M, 3*K//4]`` uint8 + ``(rm, rk, 32, 4, 4)``
        E8M0 SF. Writes every byte of the blocked SF buffer including M-padding rows for ``torch.empty`` output."""
        pid_m = tl.program_id(0).to(tl.int64)
        rk_idx = tl.program_id(1).to(tl.int64)
        m_i64 = M.to(tl.int64)
        k_i64 = K.to(tl.int64)
        rk_i64 = RK.to(tl.int64)

        offs_r32 = tl.arange(0, 32).to(tl.int64)
        offs_k128 = tl.arange(0, 128).to(tl.int64)
        offs_g32 = tl.arange(0, 32).to(tl.int64)
        offs_k4 = tl.arange(0, 4).to(tl.int64)

        rows_i64 = pid_m * 32 + offs_r32
        m_mask = rows_i64 < m_i64
        cols_i64 = rk_idx * 128 + offs_k128

        x_ptrs = x_ptr + rows_i64[:, None] * k_i64 + cols_i64[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

        x_blk = tl.reshape(x, [32, 4, 32])
        ax_blk = tl.abs(x_blk)
        is_finite = ax_blk < float("inf")
        has_nonfinite = tl.max((~is_finite).to(tl.int32), axis=2) != 0
        finite_amax = tl.max(tl.where(is_finite, ax_blk, 0.0), axis=2)
        amax = tl.where(has_nonfinite, float("inf"), finite_amax)
        code_u8, inv_scale = _e8m0_rceil_scale_and_inv_div(amax, 7.5)
        x_scaled = tl.reshape(x_blk * inv_scale[:, :, None], [32, 128])
        codes = _encode_fp6_e2m3_codes(x_scaled)

        c_even, c_odd = tl.split(tl.reshape(codes, [32, 64, 2]))
        c0, c2 = tl.split(tl.reshape(c_even, [32, 32, 2]))
        c1, c3 = tl.split(tl.reshape(c_odd, [32, 32, 2]))
        b0 = (c0 | ((c1 << 6) & 0xFF)).to(tl.uint8)
        b1 = ((c1 >> 2) | ((c2 << 4) & 0xFF)).to(tl.uint8)
        b2 = ((c2 >> 4) | ((c3 << 2) & 0xFF)).to(tl.uint8)

        k_packed_i64 = rk_i64 * 96
        q_base = q_ptr + rows_i64[:, None] * k_packed_i64 + rk_idx * 96 + offs_g32[None, :] * 3
        tl.store(q_base, b0, mask=m_mask[:, None])
        tl.store(q_base + 1, b1, mask=m_mask[:, None])
        tl.store(q_base + 2, b2, mask=m_mask[:, None])

        rm_idx = pid_m // 4
        r4 = pid_m % 4
        sf_base = (rm_idx * rk_i64 + rk_idx) * 512 + r4 * 4
        sf_ptrs = sf_ptr + sf_base + offs_r32[:, None] * 16 + offs_k4[None, :]
        sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
        tl.store(sf_ptrs, sc_out)

    @triton.jit(do_not_specialize=["M", "K", "RK"])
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
        pid_m = tl.program_id(0).to(tl.int64)
        rk_idx = tl.program_id(1).to(tl.int64)
        m_i64 = M.to(tl.int64)
        k_i64 = K.to(tl.int64)
        rk_i64 = RK.to(tl.int64)

        offs_r32 = tl.arange(0, 32).to(tl.int64)
        offs_k128 = tl.arange(0, 128).to(tl.int64)
        offs_k4 = tl.arange(0, 4).to(tl.int64)

        rows_i64 = pid_m * 32 + offs_r32
        m_mask = rows_i64 < m_i64
        cols_i64 = rk_idx * 128 + offs_k128

        x_ptrs = x_ptr + rows_i64[:, None] * k_i64 + cols_i64[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

        x_blk = tl.reshape(x, [32, 4, 32])
        amax = tl.max(tl.abs(x_blk), axis=2)
        code_u8, inv_scale = e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0),
            [32, 128],
        ).to(tl.float8e4nv)

        q_ptrs = q_ptr + rows_i64[:, None] * k_i64 + cols_i64[None, :]
        tl.store(q_ptrs, q_f8, mask=m_mask[:, None])

        rm_idx = pid_m // 4
        r4 = pid_m % 4
        sf_base = (rm_idx * rk_i64 + rk_idx) * 512 + r4 * 4
        sf_ptrs = sf_ptr + sf_base + offs_r32[:, None] * 16 + offs_k4[None, :]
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
        """Single-kernel ``abs().max() -> per_tensor_scale`` reduction (plus optional SR seed advance) with
        L2-coherent last-CTA finalization so ``done_counter`` self-resets to 0 for graph replay with zero memset."""
        pid = tl.program_id(0).to(tl.int64)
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
            is_nan = (local_max_vec != local_max_vec) | (val_abs != val_abs)
            local_max_vec = tl.where(is_nan, local_max_vec + val_abs, tl.maximum(local_max_vec, val_abs))
            base_idx += stride_i64

        local_nan = tl.sum((local_max_vec != local_max_vec).to(tl.int32), axis=0) > 0
        local_max = tl.max(local_max_vec, axis=0)
        if local_nan:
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

    @triton.jit(do_not_specialize=["elem_offset"])
    def _finalize_nvfp4_amax_bits_pts_kernel(
        amax_bits_ptr,
        elem_offset,
        pts_out_ptr,
        seed_counter_ptr,
        inv_denom,
        min_pts,
        INC_SEED: tl.constexpr,
    ):
        """Convert pre-collected ordered-int32 global amax bits into ``per_tensor_scale`` (and advance SR seed)."""
        bits = tl.load(amax_bits_ptr + elem_offset)
        amax_f32 = bits.to(tl.float32, bitcast=True)
        pts_val = tl.where(amax_f32 != amax_f32, amax_f32, tl.maximum(amax_f32 * inv_denom, min_pts))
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
        counter = torch.ones((1,), dtype=torch.int32, device=device)
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            _sr_seed_counters[idx] = counter
    return counter


def get_sm120_sr_seed_counter(device: torch.device) -> torch.Tensor:
    """Return the device-resident 1-element int32 Philox SR seed counter shared with
    :func:`preserve_sm120_sr_seed_counter`."""
    return _get_sr_seed_counter(device)


@contextlib.contextmanager
def preserve_sm120_sr_seed_counter(device: torch.device) -> Iterator[None]:
    """Snapshot and restore the device-resident SM120 NVFP4 SR seed counter on the current stream so
    graph-capture warm-up backwards never shift the live stochastic-rounding seed sequence."""
    if device.type != "cuda":
        yield
        return
    idx = device.index if device.index is not None else torch.cuda.current_device()
    counter = _sr_seed_counters.get(idx)
    snapshot = counter.clone() if counter is not None else None
    try:
        yield
    finally:
        live = _sr_seed_counters.get(idx)
        if live is not None:
            if snapshot is not None:
                live.copy_(snapshot)
            else:
                live.fill_(1)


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


def _aligned_amax_bits_base_and_offset(amax_bits: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Rebase any non-zero storage-offset slice (e.g. ``amax_pair[1:2]`` at ``+4B``) onto its aligned storage base
    plus an integer element offset so Triton compiles a single alignment-uniform scalar finalizer."""
    amax_c = amax_bits.contiguous()
    elem_offset = int(amax_c.storage_offset())
    if elem_offset == 0:
        return amax_c, 0
    base = torch.empty((0,), dtype=torch.int32, device=amax_c.device).set_(
        amax_c.untyped_storage(), 0, (elem_offset + 1,)
    )
    return base, elem_offset


def compute_nvfp4_per_tensor_scale(
    x_c: torch.Tensor,
    *,
    e4m3_cap: float,
    use_sr: bool = False,
    seed_counter: torch.Tensor | None = None,
    amax_bits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute NVFP4 global ``per_tensor_scale`` ``max(abs(x).amax() / (e4m3_cap * 6.0), 1e-12)`` (and advance
    ``seed_counter`` when ``use_sr`` is True) in one fused Triton reduction on CUDA, or stock PyTorch otherwise.

    When ``amax_bits`` is supplied (1-element ordered-int32 global amax of already-rounded ``x_c``), finalizes ``pts``
    from that 4-byte scalar instead of scanning ``x_c``.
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

    use_amax_bits = (
        amax_bits is not None
        and sm120_bwd_amax_fusion_enabled()
        and amax_bits.shape == (1,)
        and amax_bits.dtype == torch.int32
        and amax_bits.device == x_c.device
    )
    if use_amax_bits:
        assert amax_bits is not None
        if x_c.is_cuda and _HAS_TRITON:
            pts = torch.empty((1,), dtype=torch.float32, device=x_c.device)
            seed_arg = seed_counter if seed_counter is not None else _get_sr_seed_counter(x_c.device)
            amax_base, elem_offset = _aligned_amax_bits_base_and_offset(amax_bits)
            if not torch.cuda.is_current_stream_capturing():
                stream = torch.cuda.current_stream(x_c.device)
                amax_bits.record_stream(stream)
                if amax_base is not amax_bits:
                    amax_base.record_stream(stream)
            _finalize_nvfp4_amax_bits_pts_kernel[(1,)](
                amax_base,
                elem_offset,
                pts,
                seed_arg,
                inv_denom,
                _NVFP4_PTS_MIN,
                INC_SEED=use_sr,
                num_warps=1,
            )
            return pts
        pts = finalize_nvfp4_pts_from_amax_bits_ref(amax_bits, inv_denom=inv_denom)
        if use_sr and seed_counter is not None:
            seed_counter.add_(1)
        return pts

    if x_c.is_cuda and _HAS_TRITON:
        pts = torch.empty((1,), dtype=torch.float32, device=x_c.device)
        seed_arg = seed_counter if seed_counter is not None else _get_sr_seed_counter(x_c.device)
        partial_amax, done_counter = _get_nvfp4_amax_scratch(x_c.device)
        num_ctas = min(_NVFP4_AMAX_MAX_CTAS, max(1, (numel + _NVFP4_AMAX_BLOCK_SIZE - 1) // _NVFP4_AMAX_BLOCK_SIZE))
        aligned_n8 = (
            x_c.element_size() in (2, 4) and (x_c.data_ptr() % 16 == 0) and (numel % 8 == 0) and (numel < (1 << 31))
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


def quantize_2d_mxfp8_cuda(
    x_2d: torch.Tensor,
    *,
    q_out: torch.Tensor | None = None,
    sf_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous ``[M, K]`` bf16 CUDA tensor into SM120 MXFP8 ``(q_e4m3, sf_e8m0)``, writing into
    pre-allocated ``q_out`` and ``sf_out`` buffers when supplied (zero allocations across chunks or CUDA Graphs)."""
    if x_2d.ndim != 2 or int(x_2d.shape[1]) % _MXFP8_K_ALIGN != 0:
        raise ValueError(
            f"quantize_2d_mxfp8_cuda requires 2-D tensor with cols % {_MXFP8_K_ALIGN} == 0, got {tuple(x_2d.shape)}"
        )
    if not x_2d.is_contiguous():
        if q_out is not None or sf_out is not None or (x_2d.is_cuda and torch.cuda.is_current_stream_capturing()):
            raise ValueError(
                "quantize_2d_mxfp8_cuda requires a contiguous 2-D tensor when writing to pre-allocated buffers or "
                "during CUDA Graph capture"
            )
        x_c = x_2d.contiguous()
    else:
        x_c = x_2d
    rows, cols = int(x_c.shape[0]), int(x_c.shape[1])
    rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    rk = cols // _MXFP8_K_ALIGN
    if q_out is None:
        q_f8 = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=x_c.device)
    else:
        if (
            q_out.shape != (rows, cols)
            or q_out.dtype != torch.float8_e4m3fn
            or q_out.device != x_c.device
            or not q_out.is_contiguous()
        ):
            raise ValueError(
                f"q_out must be contiguous float8_e4m3fn {(rows, cols)} on {x_c.device}, "
                f"got {tuple(q_out.shape)} {q_out.dtype} on {q_out.device}"
            )
        q_f8 = q_out
    if sf_out is None:
        sf_u8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.uint8, device=x_c.device)
    else:
        if (
            sf_out.shape != (rm, rk, 32, 4, 4)
            or sf_out.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or sf_out.device != x_c.device
            or not sf_out.is_contiguous()
        ):
            raise ValueError(
                f"sf_out must be contiguous uint8/float8_e8m0fnu {(rm, rk, 32, 4, 4)} on {x_c.device}, "
                f"got {tuple(sf_out.shape)} {sf_out.dtype} on {sf_out.device}"
            )
        sf_u8 = sf_out.view(torch.uint8) if sf_out.dtype != torch.uint8 else sf_out
    if rows > 0 and cols > 0:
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
    return q_f8, sf_u8.view(torch.float8_e8m0fnu)


def _quantize_2d_cuda(
    x_2d: torch.Tensor,
    quant_format: str,
    *,
    use_sr: bool = False,
    use_four_six: bool | None = None,
    amax_bits: torch.Tensor | None = None,
) -> _QuantizedMatrix:
    """Quantize contiguous ``[M, K]`` bf16 CUDA tensor directly into ``sm_120`` blocked-SF format."""
    x_c = x_2d.contiguous()
    rows, cols = x_c.shape
    rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    if quant_format == "mxfp8":
        q_f8, sf_e8m0 = quantize_2d_mxfp8_cuda(x_c)
        return _QuantizedMatrix(qdata=q_f8, scale=sf_e8m0, quant_format="mxfp8")

    if quant_format == _MXFP6_E2M3_PACKED_FORMAT:
        rk = cols // _MXFP8_K_ALIGN
        q_u8 = torch.empty((rows, rk * 96), dtype=torch.uint8, device=x_c.device)
        sf_u8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.uint8, device=x_c.device)
        _quantize_2d_mxfp6_e2m3_blocked_kernel[(rm * 4, rk)](
            x_c,
            q_u8,
            sf_u8,
            rows,
            cols,
            rk,
            num_warps=4,
            num_stages=2,
        )
        return _QuantizedMatrix(
            qdata=q_u8, scale=sf_u8.view(torch.float8_e8m0fnu), quant_format=_MXFP6_E2M3_PACKED_FORMAT
        )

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
        amax_bits=amax_bits,
    )
    q_u8 = torch.empty((rows, k_half_pad), dtype=torch.uint8, device=x_c.device)
    sf_fp8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.float8_e4m3fn, device=x_c.device)
    if rows > 0 and cols > 0:
        aligned_xm = (
            x_c.element_size() in (2, 4)
            and (x_c.stride(1) == 1)
            and (x_c.data_ptr() % 16 == 0)
            and (x_c.stride(0) % 8 == 0)
            and (x_c.stride(0) < (1 << 31))
        )
        aligned_k8 = x_c.element_size() in (2, 4) and ((cols % 8) == 0) and (cols < (1 << 31))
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
            ALIGNED_XM=aligned_xm,
            ALIGNED_K8=aligned_k8,
            ALIGNED_K64=aligned_k64,
            num_warps=4,
            num_stages=2,
        )
    return _QuantizedMatrix(qdata=q_u8, scale=sf_fp8, quant_format="nvfp4", per_tensor_scale=pts)


# ---------------------------------------------------------------------------
# Exclusive Frozen BF16 CPU Offload (Valid CPU Backing + Zero Double Residency)
# ---------------------------------------------------------------------------


def _evict_offloaded_record(weight_id: int) -> None:
    _offloaded_bf16_records.pop(weight_id, None)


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


def _resolve_offloaded_owner(weight: torch.Tensor) -> tuple[torch.Tensor, torch.device, int, int] | None:
    """Return ``(owner_weight, orig_device, row_start, row_end)`` if ``weight`` is currently CPU-offloaded."""
    direct = _offloaded_bf16_records.get(id(weight))
    if direct is not None:
        owner = direct[0]()
        if owner is weight and owner.device.type == "cpu":
            return owner, direct[1], 0, int(weight.shape[0])
        _offloaded_bf16_records.pop(id(weight), None)
        _dense_weight_cache.pop(id(weight), None)
    member = _packed_member_offloads.get(id(weight))
    if member is not None:
        owner_ref, row_start, row_end = member
        owner = owner_ref()
        if owner is not None:
            owner_rec = _offloaded_bf16_records.get(id(owner))
            if owner_rec is not None and owner_rec[0]() is owner and owner.device.type == "cpu":
                return owner, owner_rec[1], row_start, row_end
            _offloaded_bf16_records.pop(id(owner), None)
            _dense_weight_cache.pop(id(owner), None)
    return None


def is_offloaded_sm120_weight(weight: torch.Tensor) -> bool:
    """Whether ``weight`` currently holds a CPU-offloaded BF16 parameter backing an SM120 cached weight."""
    return _resolve_offloaded_owner(weight) is not None


def _rekey_cached_weight_entry(owner_weight: torch.Tensor) -> None:
    """Update ``_dense_weight_cache`` fingerprint after moving ``owner_weight.data`` to CPU without re-quantizing."""
    key = id(owner_weight)
    record = _dense_weight_cache.get(key)
    if record is None or record[1] is None:
        return
    entry = record[1]
    fwd_fmt, bwd_fmt, four_six = record[0][5], record[0][6], record[0][7]
    new_fp = _weight_fingerprint(owner_weight, fwd_fmt, bwd_fmt, four_six)
    _dense_weight_cache[key] = (
        new_fp,
        _CachedDenseWeight(fingerprint=new_fp, fwd=entry.fwd, bwd_t=entry.bwd_t),
    )
    rekey_streamed_sm120_weight(key, new_fp)


def restore_offloaded_sm120_weight(weight: torch.Tensor, *, target_device: torch.device | None = None) -> bool:
    """Move a CPU-offloaded frozen BF16 weight back onto ``target_device`` (default its original device) and evict
    its SM120 GPU low-precision packs so BF16 and low-precision copies never double-reside on GPU."""
    resolved = _resolve_offloaded_owner(weight)
    if resolved is None:
        return False
    owner, orig_device, _, _ = resolved
    dest = orig_device if target_device is None else target_device
    if dest.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Cannot restore an offloaded SM120 frozen BF16 weight during CUDA Graph capture; "
            "run at least one eager warmup step at the capture shape before capturing."
        )
    # Evict GPU low-precision packs before allocating GPU BF16 storage to guarantee zero double-residency.
    _dense_weight_cache.pop(id(owner), None)
    invalidate_streamed_sm120_weight(id(owner))
    _offloaded_bf16_records.pop(id(owner), None)
    with torch.no_grad():
        if owner.device != dest:
            owner.data = owner.detach().to(device=dest, non_blocking=False)
    return True


def restore_all_offloaded_sm120_weights(model: nn.Module, *, target_device: torch.device | None = None) -> int:
    """Restore every CPU-offloaded frozen BF16 base weight belonging to ``model`` and evict its GPU packs."""
    restored = 0
    for param in model.parameters():
        if is_offloaded_sm120_weight(param) and restore_offloaded_sm120_weight(param, target_device=target_device):
            restored += 1
    return restored


def _install_offload_hooks(linear: nn.Linear) -> None:
    """Attach idempotent ``load_state_dict`` and fallback-forward hooks on ``linear``."""
    if getattr(linear, "_halo_sm120_offload_hooks_installed", False):
        return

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
        resolved = _resolve_offloaded_owner(weight)
        if resolved is not None:
            # Keep the CPU-offload execution-device record intact for in-place loads; invalidate only the stale pack.
            _dense_weight_cache.pop(id(resolved[0]), None)
            invalidate_streamed_sm120_weight(id(resolved[0]))

    def _load_state_dict_post_hook(mod: nn.Linear, _incompatible_keys: object) -> None:
        weight = getattr(mod, "weight", None)
        if weight is None:
            return
        resolved = _resolve_offloaded_owner(weight)
        if resolved is None:
            return
        owner, orig_device, _, _ = resolved
        if (
            orig_device.type == "cuda"
            and id(owner) not in _dense_weight_cache
            and not torch.cuda.is_current_stream_capturing()
        ):
            get_or_build_sm120_dense_weight_cache(owner)

    def _restore_forward_pre_hook(mod: nn.Linear, args: tuple) -> None:
        weight = getattr(mod, "weight", None)
        if weight is None or not args or not isinstance(args[0], torch.Tensor):
            return
        x = args[0]
        if weight.device != x.device and is_offloaded_sm120_weight(weight):
            restore_offloaded_sm120_weight(weight, target_device=x.device)

    setattr(_restore_forward_pre_hook, RESTORE_HOOK_ATTR, True)
    linear._register_load_state_dict_pre_hook(_load_state_dict_pre_hook, with_module=True)
    linear.register_load_state_dict_post_hook(_load_state_dict_post_hook)
    linear.register_forward_pre_hook(_restore_forward_pre_hook)
    linear._halo_sm120_offload_hooks_installed = True


def offload_frozen_bf16_weight(
    owner_weight: torch.Tensor,
    member_linears: Sequence[tuple[nn.Linear, int, int]],
    storage_refcounts: dict[int, int],
    *,
    allow_cpu: bool = False,
) -> bool:
    """Move an exclusive frozen BF16 base weight's ``Parameter.data`` onto valid CPU storage, immediately freeing
    GPU VRAM while keeping ``state_dict``, ``load_state_dict``, and ``model.to(...)`` safe.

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

    orig_device = owner_weight.device
    cpu_weight = owner_weight.detach().to(device="cpu", copy=True).contiguous()
    with torch.no_grad():
        owner_weight.data = cpu_weight
        for lin, row_start, row_end in member_linears:
            if lin.weight is not owner_weight:
                lin.weight.data = cpu_weight[row_start:row_end]

    owner_id = id(owner_weight)
    _offloaded_bf16_records[owner_id] = (weakref.ref(owner_weight), orig_device)
    weakref.finalize(owner_weight, _evict_offloaded_record, owner_id)

    for lin, row_start, row_end in member_linears:
        if lin.weight is not owner_weight:
            member_id = id(lin.weight)
            _packed_member_offloads[member_id] = (weakref.ref(owner_weight), row_start, row_end)
            weakref.finalize(lin.weight, _evict_packed_member, member_id)
        _install_offload_hooks(lin)

    _rekey_cached_weight_entry(owner_weight)
    return True


def offloaded_bf16_weight_stats() -> tuple[int, int]:
    """Return ``(offloaded_owner_count, total_cpu_bytes)`` across live CPU-offloaded frozen BF16 base weights."""
    live = [
        owner
        for ref, _ in _offloaded_bf16_records.values()
        if (owner := ref()) is not None and owner.device.type == "cpu"
    ]
    return len(live), sum(owner.numel() * owner.element_size() for owner in live)


class _TemporaryOffloadedLinearFunction(torch.autograd.Function):
    """Run BF16 ``F.linear(x, weight, bias)`` with a strictly temporary device copy of CPU-offloaded ``weight``
    so disabled-adapter and fallback passes never leave BF16 permanently resident alongside SM120 GPU packs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_cpu: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        w_tmp = weight_cpu.detach().to(device=x.device, dtype=x.dtype, non_blocking=False)
        b_tmp = None if bias is None else (bias if bias.dtype == x.dtype else bias.to(x.dtype))
        out = F.linear(x, w_tmp, b_tmp)
        del w_tmp
        ctx.save_for_backward(weight_cpu)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (weight_cpu,) = ctx.saved_tensors
        need_x, _, need_b = ctx.needs_input_grad
        grad_x: torch.Tensor | None = None
        if need_x:
            w_tmp = weight_cpu.detach().to(device=grad_out.device, dtype=grad_out.dtype, non_blocking=False)
            grad_x = torch.matmul(grad_out, w_tmp)
            del w_tmp
        grad_b: torch.Tensor | None = None
        if ctx.has_bias and need_b:
            grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0)
            if ctx.bias_dtype is not None and grad_b.dtype != ctx.bias_dtype:
                grad_b = grad_b.to(ctx.bias_dtype)
        return grad_x, None, grad_b


def temporary_offloaded_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``F.linear(x, weight, bias)`` using a strictly transient GPU copy when ``weight`` is CPU-offloaded."""
    if weight.device != x.device:
        return _TemporaryOffloadedLinearFunction.apply(x, weight, bias)
    return F.linear(x, weight, bias)


def estimate_sm120_mxfp8_matrix_bytes(rows: int, cols: int) -> int:
    """Exact byte footprint of one cached ``[rows, cols]`` SM120 MXFP8 blocked-SF matrix."""
    rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    rk = (cols + _MXFP8_K_ALIGN - 1) // _MXFP8_K_ALIGN
    return rows * cols + rm * rk * 512


def estimate_sm120_nvfp4_matrix_bytes(rows: int, cols: int) -> int:
    """Exact byte footprint of one cached ``[rows, cols]`` SM120 NVFP4 blocked-SF matrix."""
    rk = (cols + _NVFP4_K_ALIGN - 1) // _NVFP4_K_ALIGN
    rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    return rows * (rk * 32) + rm * rk * 512 + 4


def estimate_sm120_mxfp6_matrix_bytes(rows: int, cols: int) -> int:
    """Exact byte footprint of one cached ``[rows, cols]`` SM120 packed MXFP6-E2M3 blocked-SF matrix."""
    rk = cols // _MXFP8_K_ALIGN
    rm = (rows + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    return rows * (rk * 96) + rm * rk * 512


def estimate_sm120_cache_bytes(out_features: int, in_features: int, fwd_fmt: str, bwd_fmt: str) -> int:
    """Exact byte footprint of one cached ``(fwd, bwd_t)`` SM120 quantized weight pair."""

    def _matrix_bytes(rows: int, cols: int, fmt: str) -> int:
        if fmt == "mxfp8":
            return estimate_sm120_mxfp8_matrix_bytes(rows, cols)
        if fmt == _MXFP6_E2M3_PACKED_FORMAT:
            return estimate_sm120_mxfp6_matrix_bytes(rows, cols)
        return estimate_sm120_nvfp4_matrix_bytes(rows, cols)

    return _matrix_bytes(out_features, in_features, fwd_fmt) + _matrix_bytes(in_features, out_features, bwd_fmt)


def supports_sm120_nvfp4_bwd_only_weight(weight: torch.Tensor) -> bool:
    """Whether frozen BF16 ``weight [V, H]`` qualifies for backward-only NVFP4 caching (``W^T [H, V]``).

    Requires ``V % 64 == 0`` (exact NVFP4 SF atom column alignment with zero vocab padding) and ``H % 128 == 0``
    (SM120 output tile alignment) on an ``sm_120`` CUDA device with Triton and QuACK available.
    """
    if not _HAS_TRITON or not _has_quack_blockscaled():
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
    vocab_size, hidden_dim = int(weight.shape[0]), int(weight.shape[1])
    return vocab_size > 0 and hidden_dim > 0 and vocab_size % _NVFP4_K_ALIGN == 0 and hidden_dim % _OUT_ALIGN == 0


def _nvfp4_bwd_only_weight_fingerprint(weight: torch.Tensor, use_four_six: bool) -> tuple:
    return (
        weight.data_ptr(),
        weight._version,
        weight.dtype,
        weight.device,
        tuple(weight.shape),
        bool(use_four_six),
    )


def _quantize_transposed_nvfp4_stripped_cuda(
    weight: torch.Tensor,
    *,
    use_four_six: bool,
    strip_rows: int = _NVFP4_BWD_WEIGHT_STRIP_ROWS,
) -> _QuantizedMatrix:
    """Quantize ``weight.T [H, V]`` into SM120 blocked-SF NVFP4 in bounded ``strip_rows`` slices so building a
    large LM-head backward cache avoids materializing a full-size transposed BF16 temporary."""
    vocab_size, hidden_dim = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    e4m3_cap = _NVFP4_FOUR_SIX_E4M3_MAX if use_four_six else _FP8_E4M3_MAX
    rm = (hidden_dim + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    rk = (vocab_size + _NVFP4_K_ALIGN - 1) // _NVFP4_K_ALIGN
    k_half_pad = rk * 32
    pts = compute_nvfp4_per_tensor_scale(weight.contiguous(), e4m3_cap=e4m3_cap, use_sr=False)
    q_u8 = torch.empty((hidden_dim, k_half_pad), dtype=torch.uint8, device=device)
    sf_fp8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.float8_e4m3fn, device=device)
    seed_counter = _get_sr_seed_counter(device)
    aligned_step = max(_SF_ROW_TILE, (int(strip_rows) // _SF_ROW_TILE) * _SF_ROW_TILE)
    aligned_k8 = (vocab_size % 8 == 0) and (vocab_size < (1 << 31))
    aligned_k64 = (vocab_size % _NVFP4_K_ALIGN) == 0
    for h0 in range(0, hidden_dim, aligned_step):
        h1 = min(h0 + aligned_step, hidden_dim)
        rows_strip = h1 - h0
        rm_s0 = h0 // _SF_ROW_TILE
        rm_s1 = (h1 + _SF_ROW_TILE - 1) // _SF_ROW_TILE
        wt_strip = weight[:, h0:h1].t().contiguous()
        aligned_xm = (
            wt_strip.element_size() in (2, 4)
            and (wt_strip.stride(1) == 1)
            and (wt_strip.data_ptr() % 16 == 0)
            and (wt_strip.stride(0) % 8 == 0)
            and (wt_strip.stride(0) < (1 << 31))
        )
        _quantize_2d_nvfp4_blocked_kernel[((rm_s1 - rm_s0) * 4, rk)](
            wt_strip,
            pts,
            q_u8[h0:h1],
            sf_fp8[rm_s0:rm_s1],
            seed_counter,
            rows_strip,
            vocab_size,
            rk,
            wt_strip.stride(0),
            USE_SR=False,
            USE_FOUR_SIX=use_four_six,
            ALIGNED_XM=aligned_xm,
            ALIGNED_K8=aligned_k8,
            ALIGNED_K64=aligned_k64,
            num_warps=4,
            num_stages=2,
        )
        del wt_strip
    return _QuantizedMatrix(qdata=q_u8, scale=sf_fp8, quant_format="nvfp4", per_tensor_scale=pts)


def _release_nvfp4_bwd_captured_pins_by_id(weight_id: int) -> None:
    entries = _nvfp4_bwd_only_captured_pins.pop(weight_id, None)
    if entries:
        for entry in entries:
            _nvfp4_bwd_only_captured_pin_ids.discard(id(entry))


def pin_sm120_nvfp4_bwd_weight(weight: torch.Tensor, entry: _QuantizedMatrix) -> None:
    """Pin a cached NVFP4 backward-only weight pack referenced by a captured CUDA Graph to ``weight``'s lifetime so
    eager opt-out cannot free its GPU memory while the graph is live, and model/weight GC frees it cleanly."""
    eid = id(entry)
    if eid in _nvfp4_bwd_only_captured_pin_ids:
        return
    wid = id(weight)
    is_new = wid not in _nvfp4_bwd_only_captured_pins
    _nvfp4_bwd_only_captured_pins.setdefault(wid, []).append(entry)
    _nvfp4_bwd_only_captured_pin_ids.add(eid)
    if is_new:
        weakref.finalize(weight, _release_nvfp4_bwd_captured_pins_by_id, wid)


def release_sm120_nvfp4_bwd_captured_pins(weight: torch.Tensor | None = None) -> None:
    """Release captured-graph NVFP4 backward weight pins for ``weight`` (or all weights) during graph teardown."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    if weight is None:
        _nvfp4_bwd_only_captured_pins.clear()
        _nvfp4_bwd_only_captured_pin_ids.clear()
    else:
        _release_nvfp4_bwd_captured_pins_by_id(id(weight))


def has_sm120_nvfp4_bwd_weight(weight: torch.Tensor) -> bool:
    """Whether ``weight`` currently has a live matching NVFP4 backward-only pack in cache."""
    four_six = sm120_dense_lowp_four_six()
    record = _nvfp4_bwd_only_weight_cache.get(id(weight))
    return (
        record is not None
        and record[1] is not None
        and record[0] == _nvfp4_bwd_only_weight_fingerprint(weight, four_six)
    )


def get_or_build_sm120_nvfp4_bwd_weight(
    weight: torch.Tensor,
    *,
    extra_bytes: int = 0,
) -> _QuantizedMatrix | None:
    """Return a lazily cached transposed NVFP4 pack of frozen BF16 ``weight [V, H]`` (``W^T [H, V]``).

    Leaves the resident BF16 ``weight`` untouched for exact target + top-K row gathers and BF16 fallback. Never
    allocates or queries CUDA memory info during stream capture (returns ``None`` on a capture-time miss; pins hits
    to ``weight``'s lifetime so eager opt-out cannot free a captured pack) and checks ``extra_bytes`` (newly needed
    chunk scratch plus live logits tile) against the minimum free VRAM floor on both cache hits and misses.
    """
    if weight.requires_grad or is_sm120_weight_mutable_alias(weight):
        return None
    four_six = sm120_dense_lowp_four_six()
    key = id(weight)
    fp = _nvfp4_bwd_only_weight_fingerprint(weight, four_six)
    extra = max(0, int(extra_bytes))
    record = _nvfp4_bwd_only_weight_cache.get(key)
    if record is not None and record[0] == fp:
        entry = record[1]
        if entry is not None:
            capturing = weight.is_cuda and torch.cuda.is_current_stream_capturing()
            if extra > 0 and not capturing:
                min_free = int(sm120_dense_lowp_min_free_gb() * _DECIMAL_GB)
                driver_free, _ = torch.cuda.mem_get_info(weight.device)
                if driver_free - extra < min_free:
                    return None
            if capturing:
                pin_sm120_nvfp4_bwd_weight(weight, entry)
        return entry
    if not supports_sm120_nvfp4_bwd_only_weight(weight):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    device = weight.device
    vocab_size, hidden_dim = int(weight.shape[0]), int(weight.shape[1])
    needed = estimate_sm120_nvfp4_matrix_bytes(hidden_dim, vocab_size)
    transient = min(hidden_dim, _NVFP4_BWD_WEIGHT_STRIP_ROWS) * vocab_size * weight.element_size()
    min_free = int(sm120_dense_lowp_min_free_gb() * _DECIMAL_GB)
    driver_free, _ = torch.cuda.mem_get_info(device)
    if driver_free - (needed + transient + extra) < min_free:
        _nvfp4_bwd_only_weight_cache[key] = (fp, None)
        weakref.finalize(weight, _nvfp4_bwd_only_weight_cache.pop, key, None)
        return None
    try:
        with torch.no_grad():
            entry = _quantize_transposed_nvfp4_stripped_cuda(weight.detach(), use_four_six=four_six)
    except torch.OutOfMemoryError:
        _nvfp4_bwd_only_weight_cache[key] = (fp, None)
        weakref.finalize(weight, _nvfp4_bwd_only_weight_cache.pop, key, None)
        return None
    _nvfp4_bwd_only_weight_cache[key] = (fp, entry)
    weakref.finalize(weight, _nvfp4_bwd_only_weight_cache.pop, key, None)
    return entry


def evict_sm120_nvfp4_bwd_weight(weight: torch.Tensor) -> bool:
    """Evict an unpinned backward-only NVFP4 weight pack when opted out (no-op during CUDA Graph capture or if
    pinned by a prior CUDA Graph capture)."""
    if weight.is_cuda and torch.cuda.is_current_stream_capturing():
        return False
    key = id(weight)
    record = _nvfp4_bwd_only_weight_cache.get(key)
    if record is None:
        return False
    entry = record[1]
    if entry is not None and id(entry) in _nvfp4_bwd_only_captured_pin_ids:
        return False
    return _nvfp4_bwd_only_weight_cache.pop(key, None) is not None


def supports_sm120_mxfp8_fwd_only_weight(weight: torch.Tensor) -> bool:
    """Whether frozen BF16 ``weight [N, K]`` qualifies for unpadded forward-only MXFP8 caching on ``sm_120``.

    Requires ``N % 32 == 0`` (unpadded vocabulary width, e.g. Muse ``N=202,048``) and ``K % 128 == 0``
    (MXFP8 blocked-SF atom alignment along ``K``, e.g. Muse ``K=6,656``) on an ``sm_120`` CUDA device with Triton
    and QuACK available. Never fires when ``weight.requires_grad`` is True or storage aliases a trainable parameter.
    """
    if not _HAS_TRITON or not _has_quack_blockscaled():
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
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    return (
        out_features > 0
        and in_features > 0
        and out_features % _MXFP8_BLOCK_SIZE == 0
        and in_features % _MXFP8_K_ALIGN == 0
    )


def _mxfp8_fwd_only_weight_fingerprint(weight: torch.Tensor) -> tuple:
    return (
        weight.data_ptr(),
        weight._version,
        tuple(weight.shape),
        weight.device,
        weight.dtype,
    )


def _release_mxfp8_fwd_captured_pins_by_id(weight_id: int) -> None:
    entries = _mxfp8_fwd_only_captured_pins.pop(weight_id, None)
    if entries:
        for entry in entries:
            _mxfp8_fwd_only_captured_pin_ids.discard(id(entry))


def pin_sm120_mxfp8_fwd_weight(weight: torch.Tensor, entry: _QuantizedMatrix) -> None:
    """Pin a cached MXFP8 forward-only weight pack referenced by a captured CUDA Graph to ``weight``'s lifetime so
    eager opt-out cannot free its GPU memory while the graph is live, and model/weight GC frees it cleanly."""
    eid = id(entry)
    if eid in _mxfp8_fwd_only_captured_pin_ids:
        return
    wid = id(weight)
    is_new = wid not in _mxfp8_fwd_only_captured_pins
    _mxfp8_fwd_only_captured_pins.setdefault(wid, []).append(entry)
    _mxfp8_fwd_only_captured_pin_ids.add(eid)
    if is_new:
        weakref.finalize(weight, _release_mxfp8_fwd_captured_pins_by_id, wid)


def release_sm120_mxfp8_fwd_captured_pins(weight: torch.Tensor | None = None) -> None:
    """Release captured-graph MXFP8 forward weight pins for ``weight`` (or all weights) during graph teardown."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    if weight is None:
        _mxfp8_fwd_only_captured_pins.clear()
        _mxfp8_fwd_only_captured_pin_ids.clear()
    else:
        _release_mxfp8_fwd_captured_pins_by_id(id(weight))


def has_sm120_mxfp8_fwd_weight(weight: torch.Tensor) -> bool:
    """Whether ``weight`` currently has a live matching MXFP8 forward-only pack in cache."""
    record = _mxfp8_fwd_only_weight_cache.get(id(weight))
    return record is not None and record[1] is not None and record[0] == _mxfp8_fwd_only_weight_fingerprint(weight)


def _quantize_mxfp8_fwd_weight_cuda(weight: torch.Tensor) -> _QuantizedMatrix:
    """Quantize frozen BF16 ``weight [N, K]`` directly into unpadded SM120 MXFP8 with zero temporary BF16 copy when
    contiguous, or bounded ``_MXFP8_FWD_WEIGHT_STRIP_ROWS`` slices when non-contiguous."""
    if weight.is_contiguous():
        q_f8, sf_e8m0 = quantize_2d_mxfp8_cuda(weight)
        return _QuantizedMatrix(qdata=q_f8, scale=sf_e8m0, quant_format="mxfp8")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    rm = (out_features + _SF_ROW_TILE - 1) // _SF_ROW_TILE
    rk = in_features // _MXFP8_K_ALIGN
    q_f8 = torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn, device=weight.device)
    sf_u8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.uint8, device=weight.device)
    strip = max(_SF_ROW_TILE, (_MXFP8_FWD_WEIGHT_STRIP_ROWS // _SF_ROW_TILE) * _SF_ROW_TILE)
    for r0 in range(0, out_features, strip):
        r1 = min(r0 + strip, out_features)
        rm0 = r0 // _SF_ROW_TILE
        rm1 = (r1 + _SF_ROW_TILE - 1) // _SF_ROW_TILE
        w_strip = weight[r0:r1].contiguous()
        quantize_2d_mxfp8_cuda(w_strip, q_out=q_f8[r0:r1], sf_out=sf_u8[rm0:rm1])
        del w_strip
    return _QuantizedMatrix(qdata=q_f8, scale=sf_u8.view(torch.float8_e8m0fnu), quant_format="mxfp8")


def get_or_build_sm120_mxfp8_fwd_weight(
    weight: torch.Tensor,
    *,
    extra_bytes: int = 0,
) -> _QuantizedMatrix | None:
    """Return a lazily cached unpadded MXFP8 pack of frozen BF16 ``weight [N, K]`` for forward-only GEMMs.

    Leaves the resident BF16 ``weight`` untouched for backward ``dH`` and exact target-row gathers. Never allocates
    or queries CUDA memory info during stream capture (returns ``None`` on a capture-time miss; pins hits to
    ``weight``'s lifetime so eager opt-out cannot free a captured pack) and skips caching if building (plus any
    caller-supplied ``extra_bytes`` such as chunk scratch) would breach the configured minimum free VRAM floor.
    """
    if weight.requires_grad or is_sm120_weight_mutable_alias(weight):
        return None
    key = id(weight)
    fp = _mxfp8_fwd_only_weight_fingerprint(weight)
    extra = max(0, int(extra_bytes))
    record = _mxfp8_fwd_only_weight_cache.get(key)
    if record is not None and record[0] == fp:
        entry = record[1]
        if entry is not None:
            capturing = weight.is_cuda and torch.cuda.is_current_stream_capturing()
            if extra > 0 and not capturing:
                min_free = int(sm120_dense_lowp_min_free_gb() * _DECIMAL_GB)
                driver_free, _ = torch.cuda.mem_get_info(weight.device)
                if driver_free - extra < min_free:
                    return None
            if capturing:
                pin_sm120_mxfp8_fwd_weight(weight, entry)
        return entry
    if not supports_sm120_mxfp8_fwd_only_weight(weight):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    device = weight.device
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    needed = estimate_sm120_mxfp8_matrix_bytes(out_features, in_features)
    transient = (
        0
        if weight.is_contiguous()
        else min(out_features, _MXFP8_FWD_WEIGHT_STRIP_ROWS) * in_features * weight.element_size()
    )
    min_free = int(sm120_dense_lowp_min_free_gb() * _DECIMAL_GB)
    driver_free, _ = torch.cuda.mem_get_info(device)
    if driver_free - (needed + transient + extra) < min_free:
        _mxfp8_fwd_only_weight_cache[key] = (fp, None)
        weakref.finalize(weight, _mxfp8_fwd_only_weight_cache.pop, key, None)
        return None
    try:
        with torch.no_grad():
            entry = _quantize_mxfp8_fwd_weight_cuda(weight.detach())
    except torch.OutOfMemoryError:
        _mxfp8_fwd_only_weight_cache[key] = (fp, None)
        weakref.finalize(weight, _mxfp8_fwd_only_weight_cache.pop, key, None)
        return None
    _mxfp8_fwd_only_weight_cache[key] = (fp, entry)
    weakref.finalize(weight, _mxfp8_fwd_only_weight_cache.pop, key, None)
    return entry


def evict_sm120_mxfp8_fwd_weight(weight: torch.Tensor) -> bool:
    """Evict an unpinned forward-only MXFP8 weight pack when opted out.

    No-op during CUDA Graph capture and never evicts a pack pinned by a prior CUDA Graph capture so eager opt-out
    cannot free memory held by a captured graph or trigger duplicate reallocation on re-enable.
    """
    if weight.is_cuda and torch.cuda.is_current_stream_capturing():
        return False
    key = id(weight)
    record = _mxfp8_fwd_only_weight_cache.get(key)
    if record is None:
        return False
    entry = record[1]
    if entry is not None and id(entry) in _mxfp8_fwd_only_captured_pin_ids:
        return False
    return _mxfp8_fwd_only_weight_cache.pop(key, None) is not None


def get_or_build_sm120_dense_weight_cache(
    weight: torch.Tensor,
    *,
    mode: str | None = None,
) -> _CachedDenseWeight | None:
    """Return cached ``sm_120`` quantized forward+backward weights for frozen ``weight [N, K]``.

    Never allocates or queries CUDA memory info during stream capture (returns ``None`` on a miss while
    capturing so callers stay graph-safe). Automatically invalidates on pointer/version changes and frees
    on garbage collection via weakref finalizer.
    """
    formats = resolve_sm120_dense_formats(proj_names=get_sm120_weight_proj_names(weight), mode=mode, weight=weight)
    if formats is None or weight.requires_grad or is_sm120_weight_mutable_alias(weight):
        return None
    fwd_fmt, bwd_fmt = formats
    four_six = sm120_dense_lowp_four_six()
    key = id(weight)
    fp = _weight_fingerprint(weight, fwd_fmt, bwd_fmt, four_six)
    record = _dense_weight_cache.get(key)
    if record is not None and record[0] == fp:
        return record[1]
    if not supports_sm120_dense_lowp_weight(weight, mode=mode):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    exec_device = _resolve_weight_exec_device(weight)
    if exec_device is None:
        return None

    needed = estimate_sm120_cache_bytes(weight.shape[0], weight.shape[1], fwd_fmt, bwd_fmt)
    min_free = int(sm120_dense_lowp_min_free_gb() * _DECIMAL_GB)
    driver_free, _ = torch.cuda.mem_get_info(exec_device)
    allocator_free = max(0, torch.cuda.memory_reserved(exec_device) - torch.cuda.memory_allocated(exec_device))
    if driver_free + allocator_free - needed < min_free:
        _dense_weight_cache[key] = (fp, None)
        weakref.finalize(weight, _dense_weight_cache.pop, key, None)
        return None

    with torch.no_grad():
        w_dev = weight.detach() if weight.device == exec_device else weight.detach().to(device=exec_device)
        w_fwd = _quantize_2d_cuda(w_dev, fwd_fmt, use_sr=False, use_four_six=four_six)
        wt_bf16 = w_dev.t().contiguous()
        del w_dev
        dev_idx = exec_device.index if exec_device.index is not None else torch.cuda.current_device()
        bwd_stream = _bwd_alloc_streams.get(dev_idx) if exec_device.type == "cuda" else None
        if bwd_stream is not None:
            cur_stream = torch.cuda.current_stream(exec_device)
            bwd_stream.wait_stream(cur_stream)
            wt_bf16.record_stream(bwd_stream)
            with torch.cuda.stream(bwd_stream):
                w_bwd_t = _quantize_2d_cuda(wt_bf16, bwd_fmt, use_sr=False, use_four_six=four_six)
            cur_stream.wait_stream(bwd_stream)
        else:
            w_bwd_t = _quantize_2d_cuda(wt_bf16, bwd_fmt, use_sr=False, use_four_six=four_six)
        del wt_bf16
    entry = _CachedDenseWeight(fingerprint=fp, fwd=w_fwd, bwd_t=w_bwd_t)
    _dense_weight_cache[key] = (fp, entry)
    weakref.finalize(weight, _dense_weight_cache.pop, key, None)
    return entry


def clear_sm120_dense_weight_cache(weight: torch.Tensor | None = None) -> None:
    """Drop cached ``sm_120`` quantized frozen base weights (one tensor, or all when ``weight`` is ``None``)."""
    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if weight is None:
        _dense_weight_cache.clear()
        if not capturing:
            _nvfp4_bwd_only_weight_cache.clear()
            _nvfp4_bwd_only_captured_pins.clear()
            _nvfp4_bwd_only_captured_pin_ids.clear()
            _mxfp8_fwd_only_weight_cache.clear()
            _mxfp8_fwd_only_captured_pins.clear()
            _mxfp8_fwd_only_captured_pin_ids.clear()
        clear_sm120_wt_streamers()
    else:
        _dense_weight_cache.pop(id(weight), None)
        if not capturing:
            _nvfp4_bwd_only_weight_cache.pop(id(weight), None)
            _mxfp8_fwd_only_weight_cache.pop(id(weight), None)
        invalidate_streamed_sm120_weight(id(weight))


def _collect_streamable_layer_bwd_entries(
    model: nn.Module,
    *,
    allow_cpu: bool = False,
) -> (
    tuple[
        nn.Module, list[nn.Module], list[tuple[int, list[tuple[torch.Tensor, tuple, _QuantizedMatrix]]]], torch.device
    ]
    | None
):
    """Collect cached resident ``bwd_t`` weights grouped by text decoder layer index for single-device PCIe streaming."""
    resolved = resolve_text_decoder_backbone_and_layers(model)
    if resolved is None:
        return None
    backbone, layers = resolved
    layer_entries: list[tuple[int, list[tuple[torch.Tensor, tuple, _QuantizedMatrix]]]] = []
    seen_wids: set[int] = set()
    common_device: torch.device | None = None
    for layer_idx, layer in enumerate(layers):
        per_layer: list[tuple[torch.Tensor, tuple, _QuantizedMatrix]] = []
        for param in layer.parameters():
            wid = id(param)
            if wid in seen_wids:
                continue
            record = _dense_weight_cache.get(wid)
            if record is None or record[1] is None or record[1].bwd_t is None:
                continue
            fp, entry = record
            bwd_t = entry.bwd_t
            assert bwd_t is not None
            bwd_dev = bwd_t.qdata.device
            if not allow_cpu and bwd_dev.type != "cuda":
                return None
            if common_device is None:
                common_device = bwd_dev
            elif bwd_dev != common_device:
                return None
            seen_wids.add(wid)
            per_layer.append((param, fp, bwd_t))
        if per_layer:
            layer_entries.append((layer_idx, per_layer))
    if not layer_entries or common_device is None:
        return None
    return backbone, layers, layer_entries, common_device


def estimate_sm120_wt_pcie_savings_bytes(model: nn.Module, *, allow_cpu: bool = False) -> int:
    """Estimated net GPU bytes freed by streaming ``model``'s cached ``bwd_t`` weights through two static GPU slots."""
    if is_sm120_wt_streaming_active(model):
        return 0
    collected = _collect_streamable_layer_bwd_entries(model, allow_cpu=allow_cpu)
    if collected is None:
        return 0
    _, _, layer_entries, _ = collected
    total_bwd_bytes = sum(mat.nbytes for _, entries in layer_entries for _, _, mat in entries)
    max_layer_packed = max(estimate_packed_layer_bytes([mat for _, _, mat in entries]) for _, entries in layer_entries)
    return max(0, total_bwd_bytes - 2 * max_layer_packed)


def activate_sm120_wt_pcie_streaming(
    model: nn.Module,
    *,
    allow_cpu: bool = False,
    min_savings_bytes: int = 1,
) -> int:
    """Move ``model``'s cached SM120 backward ``W^T`` weights into pinned host RAM, free their resident GPU storage,
    and allocate two static GPU streaming slots. Returns net GPU bytes freed (``0`` if skipped or fallback)."""
    if is_sm120_wt_streaming_active(model):
        return 0
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return 0
    collected = _collect_streamable_layer_bwd_entries(model, allow_cpu=allow_cpu)
    if collected is None:
        return 0
    backbone, layers, layer_entries, device = collected
    streamed_wids = [id(weight) for _, entries in layer_entries for weight, _, _ in entries]
    use_pinned = device.type == "cuda"

    released_bwd = False

    def _release_resident_bwd_t() -> None:
        nonlocal released_bwd
        for wid in streamed_wids:
            record = _dense_weight_cache.get(wid)
            if record is not None and record[1] is not None and record[1].bwd_t is not None:
                fp, entry = record
                _dense_weight_cache[wid] = (fp, _CachedDenseWeight(fingerprint=fp, fwd=entry.fwd, bwd_t=None))
        record = entry = None
        released_bwd = True
        # Drop local strong references to old GPU bwd_t tensors before empty_cache() and 2-slot allocation.
        layer_entries.clear()
        if device.type == "cuda" and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            torch.cuda.empty_cache()

    try:
        streamer, net_saved = build_sm120_wt_streamer(
            model,
            layer_cached_entries=layer_entries,
            backbone=backbone,
            layer_modules=layers,
            device=device,
            use_pinned=use_pinned,
            min_savings_bytes=min_savings_bytes,
            on_packed_before_slot_alloc=_release_resident_bwd_t,
        )
    except Exception:
        if released_bwd:
            for wid in streamed_wids:
                record = _dense_weight_cache.get(wid)
                if record is not None and record[1] is not None and record[1].bwd_t is None:
                    _dense_weight_cache.pop(wid, None)
        raise
    if streamer is None:
        return 0
    register_sm120_wt_streamer(backbone, streamer)
    return max(0, net_saved)


def deactivate_sm120_wt_pcie_streaming(model: nn.Module, *, restore_to_gpu: bool = True) -> bool:
    """Disable PCIe ``W^T`` streaming on ``model``, detaching hooks and optionally restoring ``bwd_t`` to GPU."""
    streamer = unregister_sm120_wt_streamer(model)
    if streamer is None:
        return False
    if restore_to_gpu:
        restored = streamer.materialize_gpu_bwd_t()
        for wid, (_weight, fp, bwd_t) in restored.items():
            record = _dense_weight_cache.get(wid)
            if record is not None and record[1] is not None and record[0] == fp:
                _dense_weight_cache[wid] = (fp, _CachedDenseWeight(fingerprint=fp, fwd=record[1].fwd, bwd_t=bwd_t))
    else:
        for wid in streamer.weight_ids:
            record = _dense_weight_cache.get(wid)
            if record is not None and record[1] is not None and record[1].bwd_t is None:
                _dense_weight_cache.pop(wid, None)
    return True


def sm120_dense_weight_cache_stats() -> tuple[int, int]:
    """Return ``(cached_projection_count, total_cached_bytes)`` across live quantized frozen base weights."""
    live = [entry for _, entry in _dense_weight_cache.values() if entry is not None]
    return len(live), sum(entry.nbytes for entry in live)


def _resolve_quack_format(quant_format: str):
    from quack.blockscaled import operand as q_op  # noqa: PLC0415

    if quant_format == "mxfp8":
        return q_op.MXFP8_E4M3
    if quant_format == "nvfp4":
        return q_op.NVFP4
    if quant_format == _MXFP6_E2M3_PACKED_FORMAT:
        fmt = getattr(q_op, "MXFP6_E2M3_PACKED", None)
        if fmt is None:
            raise RuntimeError(
                "quack.blockscaled.operand does not expose MXFP6_E2M3_PACKED; "
                "set HALO_SM120_DENSE_W6A8_FWD=0 to use MXFP8 forward weights."
            )
        return fmt
    raise ValueError(f"Unsupported SM120 block-scaled quant_format={quant_format!r}")


def _quack_blockscaled_mm(
    a_q: _QuantizedMatrix,
    b_q: _QuantizedMatrix,
    *,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    import quack.gemm_interface as gi  # noqa: PLC0415
    from quack.blockscaled.operand import BlockScaledOperand  # noqa: PLC0415

    fmt_a = _resolve_quack_format(a_q.quant_format)
    fmt_b = _resolve_quack_format(b_q.quant_format)
    a_data = a_q.qdata if a_q.qdata.dtype == fmt_a.qdata_dtype else a_q.qdata.view(fmt_a.qdata_dtype)
    b_data = b_q.qdata if b_q.qdata.dtype == fmt_b.qdata_dtype else b_q.qdata.view(fmt_b.qdata_dtype)
    op_a = BlockScaledOperand(
        qdata=a_data,
        scale=a_q.scale,
        format=fmt_a,
        per_tensor_scale=a_q.per_tensor_scale,
        orig_dtype=out_dtype,
        quant_dim=-1,
    )
    op_b = BlockScaledOperand(
        qdata=b_data,
        scale=b_q.scale,
        format=fmt_b,
        per_tensor_scale=b_q.per_tensor_scale,
        orig_dtype=out_dtype,
        quant_dim=-1,
    ).mT
    bias_c = None if bias is None else bias.contiguous()
    # tuned=False selects SM120 (128, 128) pingpong dynamic-persistent directly: shape-polymorphic, zero autotune sync.
    return gi.gemm(op_a, op_b, bias=bias_c, out_dtype=out_dtype, tuned=False)


@functools.lru_cache(maxsize=1)
def _quack_gemm_accepts_out() -> bool:
    import inspect  # noqa: PLC0415

    import quack.gemm_interface as gi  # noqa: PLC0415

    try:
        return "out" in inspect.signature(gi.gemm).parameters
    except (TypeError, ValueError):
        return False


def quack_nvfp4_mm(
    a_qdata: torch.Tensor,
    a_scale: torch.Tensor,
    a_per_tensor_scale: torch.Tensor,
    b_q: _QuantizedMatrix,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run ``sm_120`` QuACK NVFP4 GEMM ``A @ B^T`` from pre-packed NVFP4 operands (``B`` already transposed)."""
    if out is not None and _quack_gemm_accepts_out():
        import quack.gemm_interface as gi  # noqa: PLC0415
        from quack.blockscaled.operand import NVFP4, BlockScaledOperand  # noqa: PLC0415

        op_a = BlockScaledOperand(
            qdata=a_qdata.view(NVFP4.qdata_dtype),
            scale=a_scale,
            format=NVFP4,
            per_tensor_scale=a_per_tensor_scale,
            orig_dtype=out_dtype,
            quant_dim=-1,
        )
        op_b = BlockScaledOperand(
            qdata=b_q.qdata.view(NVFP4.qdata_dtype),
            scale=b_q.scale,
            format=NVFP4,
            per_tensor_scale=b_q.per_tensor_scale,
            orig_dtype=out_dtype,
            quant_dim=-1,
        ).mT
        return gi.gemm(op_a, op_b, out=out, bias=None, out_dtype=out_dtype, tuned=False)
    a_q = _QuantizedMatrix(
        qdata=a_qdata,
        scale=a_scale,
        quant_format="nvfp4",
        per_tensor_scale=a_per_tensor_scale,
    )
    return _quack_blockscaled_mm(a_q, b_q, out_dtype=out_dtype, bias=None)


def quack_mxfp8_mm(
    a_qdata: torch.Tensor,
    a_scale: torch.Tensor,
    b_q: _QuantizedMatrix,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run ``sm_120`` QuACK MXFP8 GEMM ``A @ B^T`` from pre-packed MXFP8 operands."""
    a_sf = a_scale.view(torch.float8_e8m0fnu) if a_scale.dtype != torch.float8_e8m0fnu else a_scale
    b_sf = b_q.scale.view(torch.float8_e8m0fnu) if b_q.scale.dtype != torch.float8_e8m0fnu else b_q.scale
    if out is not None and _quack_gemm_accepts_out():
        import quack.gemm_interface as gi  # noqa: PLC0415
        from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

        op_a = BlockScaledOperand(
            qdata=a_qdata,
            scale=a_sf,
            format=MXFP8_E4M3,
            per_tensor_scale=None,
            orig_dtype=out_dtype,
            quant_dim=-1,
        )
        op_b = BlockScaledOperand(
            qdata=b_q.qdata,
            scale=b_sf,
            format=MXFP8_E4M3,
            per_tensor_scale=None,
            orig_dtype=out_dtype,
            quant_dim=-1,
        ).mT
        res = gi.gemm(op_a, op_b, out=out, bias=None, out_dtype=out_dtype, tuned=False)
        if res is not out:
            out.copy_(res)
            return out
        return res
    a_q = _QuantizedMatrix(qdata=a_qdata, scale=a_sf, quant_format="mxfp8")
    res = _quack_blockscaled_mm(a_q, b_q, out_dtype=out_dtype, bias=None)
    if out is not None:
        out.copy_(res)
        return out
    return res


def warm_sm120_mxfp8_fwd_gemm(device: torch.device, *, out_dtype: torch.dtype = torch.bfloat16) -> bool:
    """Precompile the shape-polymorphic SM120 MXFP8 quantizer and QuACK MXFP8 GEMM (with ``out=``) on tiny
    aligned and unpadded-N / odd-M tiles before CUDA Graph capture."""
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
        or not _HAS_TRITON
        or not _has_quack_blockscaled()
        or not is_sm120_cuda_device(device)
    ):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sig = (dev_idx, out_dtype)
    if sig in _warmed_mxfp8_fwd_only_variants:
        return True
    with torch.no_grad():
        for m_rows, n_cols in ((_SF_ROW_TILE, _OUT_ALIGN), (_SF_ROW_TILE - 1, _OUT_ALIGN + 64)):
            x = torch.ones((m_rows, _MXFP8_K_ALIGN), dtype=out_dtype, device=device)
            w = torch.ones((n_cols, _MXFP8_K_ALIGN), dtype=out_dtype, device=device)
            out = torch.empty((m_rows, n_cols), dtype=out_dtype, device=device)
            a_q, a_sf = quantize_2d_mxfp8_cuda(x)
            w_q, w_sf = quantize_2d_mxfp8_cuda(w)
            quack_mxfp8_mm(
                a_q,
                a_sf,
                _QuantizedMatrix(qdata=w_q, scale=w_sf, quant_format="mxfp8"),
                out_dtype=out_dtype,
                out=out,
            )
    _warmed_mxfp8_fwd_only_variants.add(sig)
    return True


def warm_sm120_nvfp4_bwd_gemm(device: torch.device, *, out_dtype: torch.dtype = torch.bfloat16) -> bool:
    """Precompile the shape-polymorphic SM120 QuACK NVFP4 GEMM on tiny 128x128 tiles before CUDA Graph capture."""
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
        or not _HAS_TRITON
        or not _has_quack_blockscaled()
        or not is_sm120_cuda_device(device)
    ):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sig = (dev_idx, out_dtype)
    if sig in _warmed_nvfp4_bwd_only_variants:
        return True
    with torch.no_grad(), preserve_sm120_sr_seed_counter(device):
        x = torch.ones((_SF_ROW_TILE, _OUT_ALIGN), dtype=out_dtype, device=device)
        w = torch.ones((_OUT_ALIGN, _OUT_ALIGN), dtype=out_dtype, device=device)
        a_q = _quantize_2d_cuda(x, "nvfp4", use_sr=True, use_four_six=False)
        w_q = _quantize_2d_cuda(w, "nvfp4", use_sr=False, use_four_six=sm120_dense_lowp_four_six())
        _quack_blockscaled_mm(a_q, w_q, out_dtype=out_dtype, bias=None)
    _warmed_nvfp4_bwd_only_variants.add(sig)
    return True


def is_sm120_mxfp8_fwd_ready(
    device: torch.device,
    dtype: torch.dtype,
    rows: int,
    cols: int,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> bool:
    """Whether ``weight`` has a live SM120 MXFP8 forward cache so a fused producer can emit ``(q_f8, sf_u8)`` directly
    and skip materializing a BF16 activation tensor in HBM. Graph-safe (zero allocations on cache hit)."""
    if (
        torch.is_inference_mode_enabled()
        or dtype != torch.bfloat16
        or rows <= 0
        or cols <= 0
        or cols % _MXFP8_K_ALIGN != 0
        or weight.ndim != 2
        or int(weight.shape[1]) != cols
        or weight.requires_grad
        or not is_sm120_dense_lowp_active(device)
        or sm120_dense_lowp_mode() not in ("hybrid", "mxfp8")
    ):
        return False
    if device.type == "cuda":
        exec_device = _resolve_weight_exec_device(weight)
        if exec_device != device:
            return False
    if bias is not None and (
        bias.ndim != 1
        or bias.requires_grad
        or bias.device != device
        or bias.dtype != torch.bfloat16
        or bias.shape[0] != weight.shape[0]
    ):
        return False
    cached = get_or_build_sm120_dense_weight_cache(weight)
    return cached is not None and cached.fwd.quant_format in _MXFP8_ACT_WEIGHT_FORMATS


def sm120_dense_linear_fwd_prequantized(
    q_f8: torch.Tensor,
    sf_u8: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute ``x @ weight.T [+ bias]`` directly from a producer-emitted SM120 blocked MXFP8 activation pair
    ``(q_f8, sf_u8)`` without re-quantizing or reading a BF16 activation tensor."""
    cached = get_or_build_sm120_dense_weight_cache(weight)
    if cached is None or cached.fwd.quant_format not in _MXFP8_ACT_WEIGHT_FORMATS:
        raise RuntimeError(
            "sm120_dense_linear_fwd_prequantized called without an active MXFP8 or W6A8 cached weight; "
            "guard with is_sm120_mxfp8_fwd_ready before skipping BF16 activation materialization."
        )
    scale = sf_u8.view(torch.float8_e8m0fnu) if sf_u8.dtype != torch.float8_e8m0fnu else sf_u8
    a_q = _QuantizedMatrix(qdata=q_f8, scale=scale, quant_format="mxfp8")
    return _quack_blockscaled_mm(a_q, cached.fwd, out_dtype=out_dtype, bias=bias)


def sm120_dense_linear_fwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x_2d @ weight.T [+ bias]`` on ``sm_120`` MXFP8/W6A8/NVFP4 Tensor Cores when eligible, else BF16."""
    if supports_sm120_dense_lowp(x_2d, weight, bias):
        cached = get_or_build_sm120_dense_weight_cache(weight)
        if cached is not None:
            act_fmt = resolve_sm120_activation_format(cached.fwd.quant_format)
            if act_fmt == "mxfp8":
                a_q = find_prequantized_mxfp8(x_2d)
                if a_q is None:
                    a_q = _quantize_2d_cuda(x_2d, "mxfp8", use_sr=False, use_four_six=sm120_dense_lowp_four_six())
                    _store_shared_mxfp8(x_2d, a_q)
            else:
                a_q = _quantize_2d_cuda(x_2d, act_fmt, use_sr=False, use_four_six=sm120_dense_lowp_four_six())
            return _quack_blockscaled_mm(a_q, cached.fwd, out_dtype=x_2d.dtype, bias=bias)
    if weight.device != x_2d.device:
        w_tmp = weight.detach().to(device=x_2d.device, dtype=x_2d.dtype, non_blocking=False)
        out = F.linear(x_2d, w_tmp, bias)
        del w_tmp
        return out
    return F.linear(x_2d, weight, bias)


def sm120_dense_linear_bwd_dx(
    grad_out_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    amax_bits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``grad_out_2d @ weight`` on ``sm_120`` MXFP8/SR-NVFP4 Tensor Cores when eligible, else BF16."""
    if supports_sm120_dense_lowp(grad_out_2d, weight):
        cached = get_or_build_sm120_dense_weight_cache(weight)
        if cached is not None:
            bwd_pack = cached.bwd_t
            if bwd_pack is None:
                bwd_pack = resolve_streamed_sm120_bwd_t(
                    weight, grad_out_2d.device, expected_fingerprint=cached.fingerprint
                )
            if bwd_pack is not None:
                use_sr = bwd_pack.quant_format == "nvfp4" and sm120_dense_lowp_bwd_sr()
                use_four_six = not use_sr and sm120_dense_lowp_four_six()
                if amax_bits is not None and bwd_pack.quant_format == "nvfp4":
                    dy_q = _quantize_2d_cuda(
                        grad_out_2d,
                        bwd_pack.quant_format,
                        use_sr=use_sr,
                        use_four_six=use_four_six,
                        amax_bits=amax_bits,
                    )
                else:
                    dy_q = _quantize_2d_cuda(
                        grad_out_2d,
                        bwd_pack.quant_format,
                        use_sr=use_sr,
                        use_four_six=use_four_six,
                    )
                return _quack_blockscaled_mm(dy_q, bwd_pack, out_dtype=grad_out_2d.dtype)
    if weight.device != grad_out_2d.device:
        w_tmp = weight.detach().to(device=grad_out_2d.device, dtype=grad_out_2d.dtype, non_blocking=False)
        grad_x = torch.mm(grad_out_2d, w_tmp)
        del w_tmp
        return grad_x
    return torch.mm(grad_out_2d, weight)


class _SM120FrozenLinearFunction(torch.autograd.Function):
    """Autograd-safe frozen-base linear ``x @ weight.T [+ bias]`` using SM120 MXFP8/NVFP4 forward + backward.
    Saves only ``weight`` (never ``x``) because the base weight is frozen under LoRA."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        leading_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        # Preserve the registered frozen owner outside saved_tensors_hooks so COAT bypass detach() keeps id(weight).
        ctx.frozen_weight = weight
        ctx.has_bias = bias is not None
        ctx.leading_shape = leading_shape
        out = sm120_dense_linear_fwd(x_2d, weight, bias)
        return out.view(*leading_shape, weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        weight = ctx.frozen_weight
        need_x, _, need_b = ctx.needs_input_grad
        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        grad_x: torch.Tensor | None = None
        if need_x:
            amax_bits = (
                find_verified_nvfp4_amax_bits(grad_out, expected_dtype=weight.dtype)
                if grad_out.dtype == weight.dtype
                else None
            )
            grad_x_2d = (
                sm120_dense_linear_bwd_dx(grad_out_2d, weight, amax_bits=amax_bits)
                if amax_bits is not None
                else sm120_dense_linear_bwd_dx(grad_out_2d, weight)
            )
            grad_x = grad_x_2d.view(*ctx.leading_shape, -1)
        grad_b = grad_out_2d.sum(dim=0) if (ctx.has_bias and need_b) else None
        return grad_x, None, grad_b


def sm120_frozen_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable frozen-base linear ``x @ weight.T [+ bias]`` accelerated on ``sm_120`` MXFP8/NVFP4."""
    x_check = x.detach().reshape(-1, x.shape[-1]) if x.ndim > 2 else x
    if (
        not weight.requires_grad
        and (bias is None or not bias.requires_grad)
        and supports_sm120_dense_lowp(x_check, weight, bias)
    ):
        return _SM120FrozenLinearFunction.apply(x, weight, bias)
    return temporary_offloaded_linear(x, weight, bias)


def _warm_sm120_dense_kernels(device: torch.device, fwd_fmt: str, bwd_fmt: str, *, has_bias: bool) -> None:
    """Precompile shape-polymorphic Triton quantizers and CuTeDSL ``GemmDefaultSm120`` kernels on tiny 128x128 tiles."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_sr = bwd_fmt == "nvfp4" and sm120_dense_lowp_bwd_sr()
    four_six = sm120_dense_lowp_four_six()
    bwd_amax = sm120_bwd_amax_fusion_enabled()
    sig = (dev_idx, fwd_fmt, bwd_fmt, has_bias, use_sr, four_six, bwd_amax)
    if sig in _warmed_gemm_variants or torch.cuda.is_current_stream_capturing():
        return
    with torch.no_grad(), preserve_sm120_sr_seed_counter(device):
        x = torch.ones((_SF_ROW_TILE, _OUT_ALIGN), dtype=torch.bfloat16, device=device)
        w = torch.ones((_OUT_ALIGN, _OUT_ALIGN), dtype=torch.bfloat16, device=device)
        b = torch.zeros((_OUT_ALIGN,), dtype=torch.bfloat16, device=device) if has_bias else None
        act_fmt = resolve_sm120_activation_format(fwd_fmt)
        a_q = _quantize_2d_cuda(x, act_fmt, use_sr=False, use_four_six=four_six)
        w_q = _quantize_2d_cuda(w, fwd_fmt, use_sr=False, use_four_six=four_six)
        _quack_blockscaled_mm(a_q, w_q, out_dtype=torch.bfloat16, bias=b)
        dy_q = _quantize_2d_cuda(x, bwd_fmt, use_sr=use_sr, use_four_six=(not use_sr and four_six))
        wt_q = _quantize_2d_cuda(w, bwd_fmt, use_sr=False, use_four_six=four_six)
        _quack_blockscaled_mm(dy_q, wt_q, out_dtype=torch.bfloat16, bias=None)
        if bwd_fmt == "nvfp4" and bwd_amax:
            dummy_pair = torch.zeros((2,), dtype=torch.int32, device=device)
            dummy_seed = torch.ones((1,), dtype=torch.int32, device=device)
            for inc_seed in (False, True):
                compute_nvfp4_per_tensor_scale(
                    x,
                    e4m3_cap=_FP8_E4M3_MAX,
                    use_sr=inc_seed,
                    seed_counter=dummy_seed,
                    amax_bits=dummy_pair[1:2],
                )
    _warmed_gemm_variants.add(sig)


def warm_sm120_dense_lowp_weights(
    weights: Sequence[tuple[torch.Tensor, bool]],
    *,
    mode: str | None = None,
    offload_members: dict[int, Sequence[tuple[nn.Linear, int, int]]] | None = None,
    storage_refcounts: dict[int, int] | None = None,
    on_offloaded: dict[int, Callable[[], None]] | None = None,
    on_cached: dict[int, Callable[[], None]] | None = None,
) -> tuple[int, int]:
    """Stream layer-by-layer pre-quantization of frozen dense ``(weight, has_bias)`` pairs, immediately offload
    exclusive BF16 base storages to CPU backups after each weight is quantized, and precompile every distinct SM120
    kernel variant before training. Returns ``(cached_count, total_cached_bytes)``."""
    if not _HAS_TRITON or not _has_quack_blockscaled():
        return 0, 0
    seen_ids: set[int] = set()
    cached_count = 0
    cached_bytes = 0
    offloaded_any = False
    kernel_variants: set[tuple[torch.device, str, str, bool]] = set()
    isolate_bwd_segments = (
        muse_stream_wt_pcie_mode() != "off"
        and torch.cuda.is_available()
        and not torch.cuda.is_current_stream_capturing()
    )
    created_bwd_streams: list[tuple[int, torch.cuda.Stream]] = []
    try:
        for weight, has_bias in weights:
            wid = id(weight)
            if wid in seen_ids:
                continue
            seen_ids.add(wid)
            if not supports_sm120_dense_lowp_weight(weight, mode=mode):
                continue
            if isolate_bwd_segments:
                exec_dev = _resolve_weight_exec_device(weight)
                if exec_dev is not None and exec_dev.type == "cuda":
                    dev_idx = exec_dev.index if exec_dev.index is not None else torch.cuda.current_device()
                    if dev_idx not in _bwd_alloc_streams:
                        bwd_stream = torch.cuda.Stream(device=exec_dev)
                        _bwd_alloc_streams[dev_idx] = bwd_stream
                        created_bwd_streams.append((dev_idx, bwd_stream))
            entry = get_or_build_sm120_dense_weight_cache(weight, mode=mode)
            if entry is not None:
                cached_count += 1
                cached_bytes += entry.nbytes
                exec_device = _resolve_weight_exec_device(weight) or weight.device
                bwd_fmt = entry.bwd_t.quant_format if entry.bwd_t is not None else entry.fingerprint[6]
                kernel_variants.add((exec_device, entry.fwd.quant_format, bwd_fmt, has_bias))
                if (
                    offload_members is not None
                    and storage_refcounts is not None
                    and wid in offload_members
                    and offload_frozen_bf16_weight(weight, offload_members[wid], storage_refcounts)
                ):
                    offloaded_any = True
                    if on_offloaded is not None and wid in on_offloaded:
                        on_offloaded[wid]()
                if on_cached is not None and wid in on_cached:
                    on_cached[wid]()
    finally:
        for dev_idx, bwd_stream in created_bwd_streams:
            bwd_stream.synchronize()
            _nvfp4_amax_scratch.pop((dev_idx, int(bwd_stream.cuda_stream)), None)
            _bwd_alloc_streams.pop(dev_idx, None)
    if offloaded_any and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        torch.cuda.empty_cache()
    for device, fwd_fmt, bwd_fmt, has_bias in kernel_variants:
        _warm_sm120_dense_kernels(device, fwd_fmt, bwd_fmt, has_bias=has_bias)
    return cached_count, cached_bytes
