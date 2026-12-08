"""Dynamic VRAM-gated per-group FP8 saved-activation compression (``e4m3fn`` + FP32 group scale) via PyTorch
``saved_tensors_hooks``. Zero host synchronizations and CUDA Graph capture safe."""

from __future__ import annotations

import contextlib
import functools
import itertools
import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn as nn

from halo.env import coat_actcomp_mode, coat_lazy_norm_enabled, coat_sibling_dedup_enabled

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

COAT_FP8_DTYPE = torch.float8_e4m3fn
COAT_FP8_MAX = 448.0
COAT_SCALE_MIN = 1e-12
# Per-token last-axis group sizes (never quantizes across token axes). 32 gives 1.125 B/elem (43.75% shrink vs BF16);
# 16 serves tensors whose last dimension is divisible by 16 but not 32.
COAT_DEFAULT_GROUP_SIZE = 32
COAT_FALLBACK_GROUP_SIZE = 16
# Skip small activations and low-rank LoRA intermediates so only large BF16 activations pay pack/unpack bandwidth.
COAT_DEFAULT_MIN_NUMEL = 65_536
COAT_DEFAULT_MIN_LAST_DIM = 128
# The planner counts only part of the saved activations as compressible and reserves space for packing overhead.
COAT_CONSERVATIVE_COMPRESSIBLE_SHARE = 0.92
COAT_PLAN_SAFETY_PAD = 0.02
_TRITON_BLOCK_ELEMS = 1024
_CAST_OR_VIEW_GRAD_FN_PREFIXES = (
    "ToCopyBackward",
    "CopyBackwards",
    "TBackward",
    "TransposeBackward",
    "PermuteBackward",
    "ViewBackward",
    "ReshapeAliasBackward",
    "UnsafeViewBackward",
    "ContiguousBackward",
    "CloneBackward",
    "DetachBackward",
    "AliasBackward",
)
_MAX_PARAM_TRACE_DEPTH = 8
# Wide enough to span attention intermediates between Q/K/V and post-SDPA attention gates without holding strong refs.
_COAT_SIBLING_CACHE_MAX_ENTRIES = 16
# Small bounded LRU for in-flight backward sibling unpacks; entries evict immediately once remaining_unpacks hits 0.
_COAT_UNPACK_CACHE_MAX_ENTRIES = 4
_COAT_CAPTURE_TRACKED_ATTR = "_halo_coat_capture_tracked"

_coat_scope_local = threading.local()
_capture_epoch_counter = itertools.count(1)
_capture_epoch_local = threading.local()
_protected_storage_providers: list[Callable[[], Iterable[int]]] = []
_lazy_norm_hit_count = 0


def get_lazy_centered_norm_hit_count() -> int:
    """Monotonic count of live :class:`LazyCenteredNormCoatRef` consumer hits under active COAT."""
    return _lazy_norm_hit_count


def reset_lazy_centered_norm_hit_count() -> None:
    global _lazy_norm_hit_count
    _lazy_norm_hit_count = 0


def has_observed_lazy_centered_norm() -> bool:
    """Whether any consumer has hit a :class:`LazyCenteredNormCoatRef` under active COAT."""
    return _lazy_norm_hit_count > 0 and coat_lazy_norm_enabled()


_reset_observed_lazy_centered_norm = reset_lazy_centered_norm_hit_count


class PackedCoatActivation(NamedTuple):
    """Per-group FP8 activation storage returned by ``pack_hook`` and consumed by ``unpack_hook``."""

    q_data: torch.Tensor
    scales: torch.Tensor
    orig_shape: tuple[int, ...]
    group_size: int


class LazyCenteredNormCoatRef(NamedTuple):
    """Zero-byte reference to a centered RMSNorm output reconstructed on demand from the upstream COAT input."""

    q_x: torch.Tensor
    s_x: torch.Tensor
    rstd: torch.Tensor
    weight: torch.Tensor
    orig_shape: tuple[int, ...]
    group_size: int
    weight_version: int


@dataclass
class _SharedUnpackSlot:
    """Refcounted unpack cache slot shared by sibling saved tensors within one backward pass."""

    remaining_unpacks: int = 1
    cached_tensor: torch.Tensor | None = None
    cached_version: int = 0


@dataclass(frozen=True)
class _CoatActCompScope:
    """Active thread-local COAT compression parameters exposed to direct FP8 backward consumers."""

    group_size: int
    min_numel: int
    min_last_dim: int
    protected_storage_ptrs: frozenset[int]
    protected_cast_weight_shapes: frozenset[tuple[int, int]]
    pack_hook: Callable[[torch.Tensor], Any]
    unpack_hook: Callable[[Any], torch.Tensor]
    lookup_packed: Callable[[torch.Tensor, int], PackedCoatActivation | None]
    register_packed: Callable[[torch.Tensor, PackedCoatActivation], None]
    register_lazy_norm: Callable[[torch.Tensor, PackedCoatActivation, torch.Tensor, torch.Tensor], None]
    lookup_lazy_norm: Callable[[torch.Tensor], LazyCenteredNormCoatRef | None]
    stats: CoatActCompStats | None = None


@dataclass
class _PackMemoEntry:
    """Weakref-verified forward sibling-dedup record holding zero strong references to GPU tensors."""

    owner_ref: weakref.ReferenceType[torch.Tensor]
    owner_version: int
    storage_ref: weakref.ReferenceType[torch.UntypedStorage]
    storage_cdata: int
    data_ptr: int
    q_ref: weakref.ReferenceType[torch.Tensor]
    s_ref: weakref.ReferenceType[torch.Tensor]
    q_version: int
    s_version: int
    orig_shape: tuple[int, ...]
    group_size: int
    unpack_slot_ref: weakref.ReferenceType[_SharedUnpackSlot] | None = None


@dataclass
class _LazyNormMemoEntry:
    """Weakref-verified forward record mapping a centered RMSNorm output back to its upstream COAT input."""

    owner_ref: weakref.ReferenceType[torch.Tensor]
    owner_version: int
    storage_ref: weakref.ReferenceType[torch.UntypedStorage]
    storage_cdata: int
    data_ptr: int
    q_ref: weakref.ReferenceType[torch.Tensor]
    s_ref: weakref.ReferenceType[torch.Tensor]
    rstd_ref: weakref.ReferenceType[torch.Tensor]
    weight_ref: weakref.ReferenceType[torch.Tensor]
    q_version: int
    s_version: int
    rstd_version: int
    weight_version: int
    width: int
    group_size: int
    unpack_slot_ref: weakref.ReferenceType[_SharedUnpackSlot] | None = None


@dataclass
class CoatActCompStats:
    """Optional diagnostic counters populated while a :func:`coat_actcomp_context` scope runs."""

    packed_count: int = 0
    bypassed_count: int = 0
    orig_bytes: int = 0
    compressed_bytes: int = 0
    dedup_hit_count: int = 0
    dedup_saved_bytes: int = 0
    lazy_norm_hit_count: int = 0
    lazy_norm_saved_bytes: int = 0
    unpack_dedup_hit_count: int = 0

    @property
    def compression_ratio(self) -> float:
        """Compressed bytes divided by original bytes across packed tensors (``1.0`` when none packed)."""
        return self.compressed_bytes / self.orig_bytes if self.orig_bytes > 0 else 1.0


def register_protected_storage_provider(provider: Callable[[], Iterable[int]]) -> None:
    """Register a callback returning extra tensor storage pointers that COAT must never compress."""
    if provider not in _protected_storage_providers:
        _protected_storage_providers.append(provider)


def coat_effective_memory_ratio(group_size: int = COAT_DEFAULT_GROUP_SIZE) -> float:
    """Conservative ratio of compressed to uncompressed decoder-layer saved-activation bytes."""
    if group_size <= 0 or group_size & (group_size - 1):
        raise ValueError(f"group_size must be a positive power of two, got {group_size}.")
    elem_ratio = (1.0 + 4.0 / group_size) / 2.0
    ratio = (
        COAT_CONSERVATIVE_COMPRESSIBLE_SHARE * elem_ratio
        + (1.0 - COAT_CONSERVATIVE_COMPRESSIBLE_SHARE)
        + COAT_PLAN_SAFETY_PAD
    )
    return min(0.95, ratio)


def coat_compressed_layer_bytes(
    layer_recompute_bytes: int,
    layer_input_bytes: int,
    *,
    group_size: int = COAT_DEFAULT_GROUP_SIZE,
) -> tuple[int, int]:
    """Return ``(compressed_recompute_bytes, transient_margin_bytes)`` for checkpoint-budget planning.

    ``compressed_recompute_bytes`` is the retained per-invocation footprint under COAT FP8 compression (never below
    ``layer_input_bytes``), and ``transient_margin_bytes`` reserves headroom for one layer's uncompressed BF16 tensors
    while its pack kernels run.
    """
    ratio = coat_effective_memory_ratio(group_size)
    compressed = max(int(math.ceil(layer_recompute_bytes * ratio)), layer_input_bytes)
    compressed = min(compressed, layer_recompute_bytes)
    transient_margin = max(layer_recompute_bytes - compressed, 0)
    return compressed, transient_margin


def should_enable_coat_actcomp(
    mode: str | None = None,
    *,
    need_ckpt: int = 0,
    predicted_peak_bytes: int = 0,
    budget_bytes: int = 0,
) -> bool:
    """Whether COAT FP8 saved-activation compression should activate for this run.

    ``auto`` stays strictly off when ``need_ckpt == 0`` and ``predicted_peak_bytes <= budget_bytes`` so roomy runs pay
    zero pack/unpack tax, and activates automatically whenever uncompressed training would force activation
    checkpointing or exceed the VRAM budget.
    """
    resolved = coat_actcomp_mode() if mode is None else mode
    if resolved == "off":
        return False
    if resolved == "on":
        return True
    if resolved == "auto":
        return need_ckpt > 0 or (budget_bytes > 0 and predicted_peak_bytes > budget_bytes)
    raise ValueError(f"Unknown COAT activation compression mode: {resolved!r} (expected 'auto', 'on', or 'off').")


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["n_groups"])
    def _coat_fp8_pack_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        n_groups,
        GROUP_SIZE: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        """Per-group BF16 -> FP8 E4M3FN quantization with FP32 group scale (int64 offsets, NaN/Inf safe)."""
        pid = tl.program_id(0).to(tl.int64)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
        g_mask = g_offs < n_groups
        e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]

        x = tl.load(x_ptr + e_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
        inv_scale = 1.0 / scale
        q_f = x * inv_scale[:, None]
        # Explicit inequality clamp preserves NaN (both comparisons are False on NaN) and propagates Inf -> NaN.
        q_f = tl.where(q_f > 448.0, 448.0, tl.where(q_f < -448.0, -448.0, q_f))
        q = q_f.to(tl.float8e4nv)

        tl.store(q_ptr + e_offs, q, mask=g_mask[:, None])
        tl.store(s_ptr + g_offs, scale, mask=g_mask)

    @triton.jit(do_not_specialize=["n_groups"])
    def _coat_fp8_unpack_kernel(
        q_ptr,
        s_ptr,
        out_ptr,
        n_groups,
        GROUP_SIZE: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        """Per-group FP8 E4M3FN + FP32 scale -> BF16 dequantization (int64 offsets, zero host syncs)."""
        pid = tl.program_id(0).to(tl.int64)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
        g_mask = g_offs < n_groups
        e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]

        q = tl.load(q_ptr + e_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
        scale = tl.load(s_ptr + g_offs, mask=g_mask, other=0.0)
        out = (q * scale[:, None]).to(tl.bfloat16)

        tl.store(out_ptr + e_offs, out, mask=g_mask[:, None])

    @triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row"])
    def _lazy_centered_norm_unpack_kernel(
        q_ptr,
        s_ptr,
        rstd_ptr,
        weight_ptr,
        out_ptr,
        n_rows,
        width,
        groups_per_row,
        GROUP_SIZE: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        """Reconstruct BF16 centered RMSNorm output directly from COAT FP8 ``(q_x, s_x)``, ``rstd``, and ``weight``."""
        pid_row = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        g_cols = pid_g * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
        g_mask = g_cols < groups_per_row
        cols = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
        mask = g_mask[:, None]

        row_x_base = pid_row * tl.cast(width, tl.int64)
        row_s_base = pid_row * tl.cast(groups_per_row, tl.int64)
        rstd = tl.load(rstd_ptr + pid_row)
        q = tl.load(q_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(s_ptr + row_s_base + g_cols, mask=g_mask, other=0.0)
        x = (q * scale[:, None]).to(tl.bfloat16).to(tl.float32)
        w = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        out = ((x * rstd) * (1.0 + w)).to(tl.bfloat16)

        tl.store(out_ptr + row_x_base + cols, out, mask=mask)


def _triton_block_groups(group_size: int) -> int:
    return max(1, _TRITON_BLOCK_ELEMS // group_size)


def pack_bf16_to_coat_fp8(
    tensor: torch.Tensor,
    *,
    group_size: int = COAT_DEFAULT_GROUP_SIZE,
) -> PackedCoatActivation:
    """Quantize a BF16 activation tensor along its last dimension into per-group FP8 ``e4m3fn`` + FP32 scales."""
    if tensor.dtype != torch.bfloat16:
        raise ValueError(f"pack_bf16_to_coat_fp8 expects torch.bfloat16, got {tensor.dtype}.")
    if tensor.ndim < 2 or tensor.shape[-1] % group_size != 0:
        raise ValueError(
            f"pack_bf16_to_coat_fp8 expects ndim >= 2 with last dim divisible by {group_size}, "
            f"got shape {tuple(tensor.shape)}."
        )
    orig_shape = tuple(tensor.shape)
    src = tensor.detach().contiguous()
    n_groups = src.numel() // group_size

    if _HAS_TRITON and src.is_cuda:
        q_data = torch.empty((n_groups, group_size), device=src.device, dtype=COAT_FP8_DTYPE)
        scales = torch.empty((n_groups,), device=src.device, dtype=torch.float32)
        block_groups = _triton_block_groups(group_size)
        grid = (triton.cdiv(n_groups, block_groups),)
        _coat_fp8_pack_kernel[grid](
            src,
            q_data,
            scales,
            n_groups,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
            num_warps=4,
        )
        return PackedCoatActivation(q_data=q_data, scales=scales, orig_shape=orig_shape, group_size=group_size)

    flat = src.view(n_groups, group_size).float()
    amax = flat.abs().amax(dim=-1)
    scales = torch.clamp(amax * (1.0 / COAT_FP8_MAX), min=COAT_SCALE_MIN)
    # Use torch.where so NaN propagates cleanly and Inf / Inf produces NaN.
    q_f = flat / scales.unsqueeze(-1)
    q_f = torch.where(q_f > COAT_FP8_MAX, COAT_FP8_MAX, torch.where(q_f < -COAT_FP8_MAX, -COAT_FP8_MAX, q_f))
    q_data = q_f.to(COAT_FP8_DTYPE)
    return PackedCoatActivation(q_data=q_data, scales=scales, orig_shape=orig_shape, group_size=group_size)


def unpack_coat_fp8_to_bf16(packed: PackedCoatActivation) -> torch.Tensor:
    """Dequantize a :class:`PackedCoatActivation` back to a contiguous BF16 tensor of ``orig_shape``."""
    q_data, scales, orig_shape, group_size = packed
    n_groups = scales.numel()

    if _HAS_TRITON and q_data.is_cuda:
        out = torch.empty(orig_shape, device=q_data.device, dtype=torch.bfloat16)
        block_groups = _triton_block_groups(group_size)
        grid = (triton.cdiv(n_groups, block_groups),)
        _coat_fp8_unpack_kernel[grid](
            q_data,
            scales,
            out,
            n_groups,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
            num_warps=4,
        )
        return out

    out = (q_data.float() * scales.unsqueeze(-1)).to(torch.bfloat16)
    return out.view(orig_shape).contiguous()


def unpack_lazy_centered_norm_to_bf16(ref: LazyCenteredNormCoatRef) -> torch.Tensor:
    """Reconstruct a BF16 centered RMSNorm output from its upstream COAT FP8 input, ``rstd``, and ``weight``."""
    q_x, s_x, rstd, weight, orig_shape, group_size, weight_version = ref
    if weight._version != weight_version:
        raise RuntimeError(
            "LazyCenteredNormCoatRef detected in-place mutation of centered RMSNorm weight before backward unpack."
        )
    width = int(orig_shape[-1])
    n_rows = math.prod(orig_shape) // width if width > 0 else 0
    groups_per_row = width // group_size
    if _HAS_TRITON and q_x.is_cuda:
        out = torch.empty(orig_shape, device=q_x.device, dtype=torch.bfloat16)
        if n_rows > 0:
            block_groups = _triton_block_groups(group_size)
            grid = (n_rows, triton.cdiv(groups_per_row, block_groups))
            _lazy_centered_norm_unpack_kernel[grid](
                q_x.contiguous(),
                s_x.contiguous(),
                rstd.contiguous(),
                weight.contiguous(),
                out,
                n_rows,
                width,
                groups_per_row,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=block_groups,
                num_warps=4,
            )
        return out

    x_bf16 = unpack_coat_fp8_to_bf16(
        PackedCoatActivation(q_data=q_x, scales=s_x, orig_shape=(n_rows, width), group_size=group_size)
    )
    y = ((x_bf16.float() * rstd.reshape(n_rows, 1).float()) * (1.0 + weight.float())).to(torch.bfloat16)
    return y.view(orig_shape).contiguous()


def collect_protected_storage_ptrs(
    model: nn.Module | None,
    *,
    extra_ptrs: frozenset[int] | set[int] = frozenset(),
) -> frozenset[int]:
    """Storage pointers for all model parameters, buffers, and registered packed caches (excluded from packing)."""
    ptrs: set[int] = set(extra_ptrs)
    for provider in _protected_storage_providers:
        ptrs.update(provider())
    if model is not None:
        for param in model.parameters():
            if param.device.type != "meta":
                storage = param.untyped_storage()
                if storage.nbytes() > 0:
                    ptrs.add(storage.data_ptr())
        for buf in model.buffers():
            if buf.device.type != "meta":
                storage = buf.untyped_storage()
                if storage.nbytes() > 0:
                    ptrs.add(storage.data_ptr())
    ptrs.discard(0)
    return frozenset(ptrs)


def collect_protected_cast_weight_shapes(model: nn.Module | None) -> frozenset[tuple[int, int]]:
    """2D ``(rows, cols)`` and transposed shapes of non-BF16 floating parameters/buffers whose autocast BF16 copies
    allocate fresh storage with ``grad_fn=None`` when frozen (e.g. FP32 ``lm_head`` or embeddings)."""
    if model is None:
        return frozenset()
    shapes: set[tuple[int, int]] = set()
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.ndim == 2 and tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
            rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
            shapes.add((rows, cols))
            shapes.add((cols, rows))
    return frozenset(shapes)


def _is_cast_or_view_of_protected_param(tensor: torch.Tensor, protected_storage_ptrs: frozenset[int]) -> bool:
    """True when ``tensor`` is a pure cast/copy/transpose/view chain off a model parameter or protected buffer."""
    fn = tensor.grad_fn
    for _ in range(_MAX_PARAM_TRACE_DEPTH):
        if fn is None:
            return False
        name = type(fn).__name__
        if name == "AccumulateGrad":
            var = getattr(fn, "variable", None)
            if isinstance(var, nn.Parameter):
                return True
            return (
                isinstance(var, torch.Tensor)
                and var.device.type != "meta"
                and var.untyped_storage().data_ptr() in protected_storage_ptrs
            )
        if not name.startswith(_CAST_OR_VIEW_GRAD_FN_PREFIXES):
            return False
        next_fns = [child for child, _ in getattr(fn, "next_functions", ()) if child is not None]
        if len(next_fns) != 1:
            return False
        fn = next_fns[0]
    return False


def resolve_pack_group_size(
    tensor: torch.Tensor,
    *,
    protected_storage_ptrs: frozenset[int],
    protected_cast_weight_shapes: frozenset[tuple[int, int]] = frozenset(),
    min_numel: int = COAT_DEFAULT_MIN_NUMEL,
    min_last_dim: int = COAT_DEFAULT_MIN_LAST_DIM,
    group_size: int = COAT_DEFAULT_GROUP_SIZE,
    is_activation: bool = False,
) -> int | None:
    """Return the per-token group size to compress ``tensor`` with, or ``None`` if it must bypass compression."""
    if isinstance(tensor, nn.Parameter):
        return None
    if tensor.dtype != torch.bfloat16:
        return None
    if (
        tensor.layout != torch.strided
        or tensor.device.type == "meta"
        or getattr(tensor, "is_quantized", False)
        or hasattr(tensor, "_local_tensor")
    ):
        return None
    if tensor.ndim < 2 or tensor.numel() < min_numel:
        return None
    last_dim = tensor.shape[-1]
    if last_dim < min_last_dim:
        return None
    storage = tensor.untyped_storage()
    if storage.nbytes() == 0 or storage.data_ptr() == 0 or storage.data_ptr() in protected_storage_ptrs:
        return None
    if _is_cast_or_view_of_protected_param(tensor, protected_storage_ptrs):
        return None
    if (
        not is_activation
        and not tensor.requires_grad
        and tensor.grad_fn is None
        and tensor.ndim == 2
        and (int(tensor.shape[0]), int(tensor.shape[1])) in protected_cast_weight_shapes
    ):
        return None
    if last_dim % group_size == 0:
        return group_size
    if last_dim % COAT_FALLBACK_GROUP_SIZE == 0:
        return COAT_FALLBACK_GROUP_SIZE
    return None


def warm_coat_actcomp_kernels(
    device: torch.device,
    *,
    group_size: int = COAT_DEFAULT_GROUP_SIZE,
) -> None:
    """Precompile COAT FP8 pack/unpack Triton kernels on ``device`` ahead of training collectives or graph capture."""
    if not (_HAS_TRITON and device.type == "cuda" and torch.cuda.is_available()):
        return
    sizes = (group_size,) if group_size == COAT_FALLBACK_GROUP_SIZE else (group_size, COAT_FALLBACK_GROUP_SIZE)
    with torch.no_grad():
        for gs in sizes:
            width = max(COAT_DEFAULT_MIN_LAST_DIM, gs)
            probe = torch.zeros((4, width), device=device, dtype=torch.bfloat16)
            packed = pack_bf16_to_coat_fp8(probe, group_size=gs)
            _ = unpack_coat_fp8_to_bf16(packed)
            if coat_lazy_norm_enabled():
                rstd = torch.ones((4,), device=device, dtype=torch.float32)
                weight = torch.zeros((width,), device=device, dtype=torch.bfloat16)
                lazy_ref = LazyCenteredNormCoatRef(
                    q_x=packed.q_data,
                    s_x=packed.scales,
                    rstd=rstd,
                    weight=weight,
                    orig_shape=(4, width),
                    group_size=gs,
                    weight_version=weight._version,
                )
                _ = unpack_lazy_centered_norm_to_bf16(lazy_ref)


def _is_coat_innermost_saved_tensors_hook(scope: _CoatActCompScope) -> bool:
    """True only when ``scope`` owns the active innermost ``saved_tensors_hooks`` on this thread."""
    if not torch._C._autograd._saved_tensors_hooks_is_enabled():
        return False
    top = torch._C._autograd._top_saved_tensors_default_hooks(True)
    return top is not None and top[0] is scope.pack_hook and top[1] is scope.unpack_hook


def is_coat_actcomp_context_active() -> bool:
    """Whether an enabled :func:`coat_actcomp_context` owns the innermost active ``saved_tensors_hooks``."""
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    return scope is not None and _is_coat_innermost_saved_tensors_hook(scope)


@contextlib.contextmanager
def preserve_coat_checkpoint_input(tensor: torch.Tensor) -> Iterator[None]:
    """Save one checkpoint input losslessly when COAT owns the outer saved-tensor hook."""
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is None or tensor.dtype != torch.bfloat16 or not _is_coat_innermost_saved_tensors_hook(scope):
        yield
        return

    ptr = tensor.untyped_storage().data_ptr()
    shape = tensor.shape

    def pack(saved: torch.Tensor):
        # Non-reentrant checkpoint installs its own hook after saving its inputs; reentrant checkpoint may alias it.
        if saved is tensor or (
            ptr != 0
            and saved.dtype == torch.bfloat16
            and saved.shape == shape
            and saved.untyped_storage().data_ptr() == ptr
        ):
            return (0, saved.detach(), None)
        return scope.pack_hook(saved)

    with torch.autograd.graph.saved_tensors_hooks(pack, scope.unpack_hook):
        yield


def has_enclosing_coat_actcomp_scope() -> bool:
    """Whether a ``coat_actcomp_context`` is currently open on this thread, even beneath an inner checkpoint hook."""
    return getattr(_coat_scope_local, "active", None) is not None


def resolve_active_coat_group_size(
    tensor: torch.Tensor,
    *,
    align_dim: int | None = None,
    is_activation: bool = False,
) -> int | None:
    """Return the active COAT FP8 group size for ``tensor`` when COAT owns the innermost ``saved_tensors_hooks`` and
    ``tensor`` is eligible (plus ``align_dim``, when given, is a positive multiple of that group size), else ``None``."""
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is None or not _is_coat_innermost_saved_tensors_hook(scope):
        return None
    active_gs = resolve_pack_group_size(
        tensor,
        protected_storage_ptrs=scope.protected_storage_ptrs,
        protected_cast_weight_shapes=scope.protected_cast_weight_shapes,
        min_numel=scope.min_numel,
        min_last_dim=scope.min_last_dim,
        group_size=scope.group_size,
        is_activation=is_activation,
    )
    if active_gs is None:
        return None
    if align_dim is not None and (align_dim <= 0 or align_dim % active_gs != 0):
        return None
    return active_gs


def record_active_coat_packed(tensor: torch.Tensor, packed: PackedCoatActivation) -> None:
    """Record one producer-fused direct-COAT packed activation in the active scope's diagnostics, if attached."""
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is not None and scope.stats is not None:
        scope.stats.packed_count += 1
        scope.stats.orig_bytes += tensor.numel() * tensor.element_size()
        scope.stats.compressed_bytes += (
            packed.q_data.numel() * packed.q_data.element_size() + packed.scales.numel() * packed.scales.element_size()
        )


def record_active_coat_dedup_hit(packed: PackedCoatActivation) -> None:
    """Record one direct-COAT pack-cache reuse hit in the active scope's diagnostics, if attached."""
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is not None and scope.stats is not None:
        scope.stats.dedup_hit_count += 1
        scope.stats.dedup_saved_bytes += (
            packed.q_data.numel() * packed.q_data.element_size() + packed.scales.numel() * packed.scales.element_size()
        )


def record_active_coat_lazy_norm_hit(tensor: torch.Tensor, *, group_size: int) -> None:
    """Record one zero-byte lazy centered RMSNorm COAT reference hit in the active scope's diagnostics."""
    global _lazy_norm_hit_count
    _lazy_norm_hit_count += 1
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is not None and scope.stats is not None:
        n_groups = tensor.numel() // group_size
        scope.stats.lazy_norm_hit_count += 1
        scope.stats.lazy_norm_saved_bytes += tensor.numel() + n_groups * 4


def lookup_active_coat_packed(tensor: torch.Tensor, *, group_size: int) -> PackedCoatActivation | None:
    """Look up a live COAT FP8 packed activation for ``tensor`` in the active scope's forward pack cache."""
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is None or not _is_coat_innermost_saved_tensors_hook(scope):
        return None
    return scope.lookup_packed(tensor, group_size)


def register_active_coat_packed(tensor: torch.Tensor, packed: PackedCoatActivation) -> None:
    """Publish a direct-COAT producer's ``packed`` activation into the active scope's weakref forward pack cache."""
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is None or not _is_coat_innermost_saved_tensors_hook(scope):
        return
    scope.register_packed(tensor, packed)


def register_active_lazy_centered_norm(
    out: torch.Tensor,
    *,
    packed_x: PackedCoatActivation,
    rstd: torch.Tensor | None,
    weight: torch.Tensor,
) -> None:
    """Register centered RMSNorm output ``out`` as a zero-byte lazy reference to its upstream COAT input ``packed_x``."""
    if rstd is None or not coat_lazy_norm_enabled():
        return
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is None or not _is_coat_innermost_saved_tensors_hook(scope):
        return
    scope.register_lazy_norm(out, packed_x, rstd, weight)


def lookup_active_lazy_centered_norm(tensor: torch.Tensor) -> LazyCenteredNormCoatRef | None:
    """Look up a live :class:`LazyCenteredNormCoatRef` for ``tensor`` in the active COAT scope."""
    if not coat_lazy_norm_enabled():
        return None
    scope: _CoatActCompScope | None = getattr(_coat_scope_local, "active", None)
    if scope is None or not _is_coat_innermost_saved_tensors_hook(scope):
        return None
    return scope.lookup_lazy_norm(tensor)


def pack_active_coat_activation(
    tensor: torch.Tensor,
    *,
    align_dim: int | None = None,
) -> PackedCoatActivation | None:
    """Pack ``tensor`` directly using the active :func:`coat_actcomp_context`'s exact FP8 format when eligible.

    Returns ``None`` when COAT is not the active innermost ``saved_tensors_hooks`` owner, ``tensor`` bypasses COAT,
    or ``align_dim`` (when provided) is not a positive multiple of the resolved group size.
    """
    active_gs = resolve_active_coat_group_size(tensor, align_dim=align_dim)
    if active_gs is None:
        return None
    packed = pack_bf16_to_coat_fp8(tensor, group_size=active_gs)
    record_active_coat_packed(tensor, packed)
    return packed


def _capture_epochs() -> dict[tuple[int, int], int]:
    epochs: dict[tuple[int, int], int] | None = getattr(_capture_epoch_local, "epochs", None)
    if epochs is None:
        epochs = {}
        _capture_epoch_local.epochs = epochs
    return epochs


def _patch_cuda_graph_capture_tracking() -> None:
    """Attach a per-stream monotonic capture epoch to ``torch.cuda.CUDAGraph.capture_begin``/``capture_end`` so
    separate CUDA graph captures on the same stream never share forward COAT memo entries."""
    graph_cls = getattr(torch.cuda, "CUDAGraph", None)
    if graph_cls is None:
        return
    orig_begin = getattr(graph_cls, "capture_begin", None)
    orig_end = getattr(graph_cls, "capture_end", None)
    if orig_begin is None or orig_end is None or getattr(orig_begin, _COAT_CAPTURE_TRACKED_ATTR, False):
        return

    @functools.wraps(orig_begin)
    def _tracked_capture_begin(self, *args, **kwargs):
        result = orig_begin(self, *args, **kwargs)
        key = (int(torch.cuda.current_device()), int(torch.cuda.current_stream().cuda_stream))
        _capture_epochs()[key] = next(_capture_epoch_counter)
        return result

    @functools.wraps(orig_end)
    def _tracked_capture_end(self, *args, **kwargs):
        key = (int(torch.cuda.current_device()), int(torch.cuda.current_stream().cuda_stream))
        try:
            return orig_end(self, *args, **kwargs)
        finally:
            _capture_epochs().pop(key, None)

    setattr(_tracked_capture_begin, _COAT_CAPTURE_TRACKED_ATTR, True)
    setattr(_tracked_capture_end, _COAT_CAPTURE_TRACKED_ATTR, True)
    graph_cls.capture_begin = _tracked_capture_begin
    graph_cls.capture_end = _tracked_capture_end


def _active_cuda_execution_context(tensor: torch.Tensor) -> tuple[int, int, int] | None:
    """Return ``(device_index, stream_id, capture_id)`` for CUDA tensors, or ``None`` for non-CUDA tensors.

    ``capture_id`` is ``0`` outside capture, a positive epoch unique to each tracked ``CUDAGraph.capture_begin`` call,
    and ``-1`` if capture began outside Python tracking (in which case memoization is skipped conservatively).
    """
    if not tensor.is_cuda:
        return None
    dev_idx = tensor.device.index if tensor.device.index is not None else int(torch.cuda.current_device())
    stream_id = int(torch.cuda.current_stream(tensor.device).cuda_stream)
    if not torch.cuda.is_current_stream_capturing():
        return (dev_idx, stream_id, 0)
    capture_id = _capture_epochs().get((dev_idx, stream_id))
    return (dev_idx, stream_id, -1 if capture_id is None else capture_id)


def _root_owner(tensor: torch.Tensor) -> torch.Tensor:
    """Return the outermost autograd base tensor so sibling views share one owner while detached or ``set_``-aliased
    tensors stay distinct."""
    cur = tensor
    while cur._base is not None:
        cur = cur._base
    return cur


@contextlib.contextmanager
def coat_actcomp_context(
    model: nn.Module | None = None,
    *,
    enabled: bool = True,
    group_size: int = COAT_DEFAULT_GROUP_SIZE,
    min_numel: int = COAT_DEFAULT_MIN_NUMEL,
    min_last_dim: int = COAT_DEFAULT_MIN_LAST_DIM,
    protected_storage_ptrs: frozenset[int] | None = None,
    protected_cast_weight_shapes: frozenset[tuple[int, int]] | None = None,
    stats: CoatActCompStats | None = None,
) -> Iterator[None]:
    """Install zero-sync per-group FP8 ``saved_tensors_hooks`` while ``enabled`` is True; zero-overhead no-op when
    False."""
    if not enabled:
        yield
        return

    protected = collect_protected_storage_ptrs(model) if protected_storage_ptrs is None else protected_storage_ptrs
    cast_shapes = (
        collect_protected_cast_weight_shapes(model)
        if protected_cast_weight_shapes is None
        else protected_cast_weight_shapes
    )
    dedup_enabled = coat_sibling_dedup_enabled()
    lazy_norm_enabled = coat_lazy_norm_enabled()
    pack_cache: OrderedDict[tuple[Any, ...], _PackMemoEntry] = OrderedDict()
    lazy_norm_cache: OrderedDict[tuple[Any, ...], _LazyNormMemoEntry] = OrderedDict()
    unpack_lru: OrderedDict[int, _SharedUnpackSlot] = OrderedDict()
    unpack_cleanup_queued = False

    def _clear_unpack_lru() -> None:
        nonlocal unpack_cleanup_queued
        unpack_cleanup_queued = False
        for cached_slot in unpack_lru.values():
            cached_slot.cached_tensor = None
        unpack_lru.clear()

    def _build_memo_context(
        tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.UntypedStorage, int, int, int, tuple[int, int, int] | None] | None:
        owner = _root_owner(tensor)
        cuda_ctx = _active_cuda_execution_context(tensor)
        if (
            not owner.requires_grad
            or torch.is_inference_mode_enabled()
            or tensor.is_inference()
            or owner.is_inference()
            or (cuda_ctx is not None and cuda_ctx[2] < 0)
        ):
            return None
        storage = tensor.untyped_storage()
        return owner, storage, storage.data_ptr(), storage._cdata, owner._version, cuda_ctx

    def _pack_memo_key(
        tensor: torch.Tensor,
        owner: torch.Tensor,
        storage_ptr: int,
        owner_version: int,
        cuda_ctx: tuple[int, int, int] | None,
        active_gs: int,
    ) -> tuple[Any, ...]:
        shape_key: tuple[Any, ...] = (
            ("contig", tensor.numel())
            if tensor.is_contiguous()
            else ("strided", tuple(tensor.shape), tuple(tensor.stride()))
        )
        return (
            id(owner),
            storage_ptr,
            tensor.storage_offset(),
            shape_key,
            tensor.dtype,
            tensor.device,
            cuda_ctx,
            tensor._version,
            owner_version,
            active_gs,
        )

    def _lazy_norm_memo_key(
        tensor: torch.Tensor,
        owner: torch.Tensor,
        storage_ptr: int,
        owner_version: int,
        cuda_ctx: tuple[int, int, int] | None,
    ) -> tuple[Any, ...]:
        return (
            id(owner),
            storage_ptr,
            tensor.storage_offset(),
            tensor.numel(),
            int(tensor.shape[-1]),
            tensor.dtype,
            tensor.device,
            cuda_ctx,
            tensor._version,
            owner_version,
        )

    def _validate_pack_entry(
        entry: _PackMemoEntry,
        owner: torch.Tensor,
        storage: torch.UntypedStorage,
        storage_cdata: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        live_owner = entry.owner_ref()
        live_storage = entry.storage_ref()
        live_q = entry.q_ref()
        live_s = entry.s_ref()
        if (
            live_owner is owner
            and live_owner._version == entry.owner_version
            and live_storage is storage
            and live_storage._cdata == entry.storage_cdata == storage_cdata
            and live_storage.data_ptr() == entry.data_ptr
            and live_q is not None
            and live_s is not None
            and not (live_q.is_inference() or live_s.is_inference())
            and live_q._version == entry.q_version
            and live_s._version == entry.s_version
            and live_q.untyped_storage().nbytes() > 0
            and live_s.untyped_storage().nbytes() > 0
        ):
            return live_q, live_s
        return None

    def _validate_lazy_norm_entry(
        entry: _LazyNormMemoEntry,
        owner: torch.Tensor,
        storage: torch.UntypedStorage,
        storage_cdata: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        live_owner = entry.owner_ref()
        live_storage = entry.storage_ref()
        live_q = entry.q_ref()
        live_s = entry.s_ref()
        live_rstd = entry.rstd_ref()
        live_weight = entry.weight_ref()
        if (
            live_owner is owner
            and live_owner._version == entry.owner_version
            and live_storage is storage
            and live_storage._cdata == entry.storage_cdata == storage_cdata
            and live_storage.data_ptr() == entry.data_ptr
            and live_q is not None
            and live_s is not None
            and live_rstd is not None
            and live_weight is not None
            and not (live_q.is_inference() or live_s.is_inference() or live_rstd.is_inference())
            and live_q._version == entry.q_version
            and live_s._version == entry.s_version
            and live_rstd._version == entry.rstd_version
            and live_weight._version == entry.weight_version
            and live_q.untyped_storage().nbytes() > 0
            and live_s.untyped_storage().nbytes() > 0
            and live_rstd.untyped_storage().nbytes() > 0
            and live_weight.untyped_storage().nbytes() > 0
        ):
            return live_q, live_s, live_rstd, live_weight
        return None

    def _lookup_packed(tensor: torch.Tensor, active_gs: int) -> PackedCoatActivation | None:
        if not (dedup_enabled and lazy_norm_enabled) or not tensor.is_contiguous():
            return None
        if tensor.ndim < 2 or tensor.shape[-1] % active_gs != 0:
            return None
        ctx = _build_memo_context(tensor)
        if ctx is None:
            return None
        owner, storage, storage_ptr, storage_cdata, owner_version, cuda_ctx = ctx
        memo_key = _pack_memo_key(tensor, owner, storage_ptr, owner_version, cuda_ctx, active_gs)
        entry = pack_cache.get(memo_key)
        if entry is None:
            return None
        validated = _validate_pack_entry(entry, owner, storage, storage_cdata)
        if validated is None:
            pack_cache.pop(memo_key, None)
            return None
        live_q, live_s = validated
        pack_cache.move_to_end(memo_key)
        return PackedCoatActivation(
            q_data=live_q,
            scales=live_s,
            orig_shape=tuple(tensor.shape),
            group_size=entry.group_size,
        )

    def _register_packed(tensor: torch.Tensor, packed: PackedCoatActivation) -> None:
        if not (dedup_enabled and lazy_norm_enabled):
            return
        if packed.q_data.is_inference() or packed.scales.is_inference():
            return
        ctx = _build_memo_context(tensor)
        if ctx is None:
            return
        owner, storage, storage_ptr, storage_cdata, owner_version, cuda_ctx = ctx
        memo_key = _pack_memo_key(tensor, owner, storage_ptr, owner_version, cuda_ctx, packed.group_size)
        if memo_key in pack_cache:
            pack_cache.move_to_end(memo_key)
            return
        pack_cache[memo_key] = _PackMemoEntry(
            owner_ref=weakref.ref(owner),
            owner_version=owner_version,
            storage_ref=weakref.ref(storage),
            storage_cdata=storage_cdata,
            data_ptr=storage_ptr,
            q_ref=weakref.ref(packed.q_data),
            s_ref=weakref.ref(packed.scales),
            q_version=packed.q_data._version,
            s_version=packed.scales._version,
            orig_shape=tuple(tensor.shape),
            group_size=packed.group_size,
            unpack_slot_ref=None,
        )
        pack_cache.move_to_end(memo_key)
        while len(pack_cache) > _COAT_SIBLING_CACHE_MAX_ENTRIES:
            pack_cache.popitem(last=False)

    def _register_lazy_norm(
        out: torch.Tensor,
        packed_x: PackedCoatActivation,
        rstd: torch.Tensor,
        weight: torch.Tensor,
    ) -> None:
        if not lazy_norm_enabled or not out.is_contiguous() or out.ndim < 2 or out.dtype != torch.bfloat16:
            return
        width = int(out.shape[-1])
        if width <= 0 or weight.ndim != 1 or int(weight.numel()) != width or width % packed_x.group_size != 0:
            return
        if (
            packed_x.q_data.is_inference()
            or packed_x.scales.is_inference()
            or rstd.is_inference()
            or packed_x.q_data.numel() != out.numel()
        ):
            return
        ctx = _build_memo_context(out)
        if ctx is None:
            return
        owner, storage, storage_ptr, storage_cdata, owner_version, cuda_ctx = ctx
        memo_key = _lazy_norm_memo_key(out, owner, storage_ptr, owner_version, cuda_ctx)
        lazy_norm_cache[memo_key] = _LazyNormMemoEntry(
            owner_ref=weakref.ref(owner),
            owner_version=owner_version,
            storage_ref=weakref.ref(storage),
            storage_cdata=storage_cdata,
            data_ptr=storage_ptr,
            q_ref=weakref.ref(packed_x.q_data),
            s_ref=weakref.ref(packed_x.scales),
            rstd_ref=weakref.ref(rstd),
            weight_ref=weakref.ref(weight),
            q_version=packed_x.q_data._version,
            s_version=packed_x.scales._version,
            rstd_version=rstd._version,
            weight_version=weight._version,
            width=width,
            group_size=packed_x.group_size,
            unpack_slot_ref=None,
        )
        lazy_norm_cache.move_to_end(memo_key)
        while len(lazy_norm_cache) > _COAT_SIBLING_CACHE_MAX_ENTRIES:
            lazy_norm_cache.popitem(last=False)

    def _lookup_lazy_norm_with_entry(
        tensor: torch.Tensor,
    ) -> tuple[LazyCenteredNormCoatRef, _LazyNormMemoEntry] | None:
        if not lazy_norm_enabled or not lazy_norm_cache or not tensor.is_contiguous() or tensor.ndim < 2:
            return None
        ctx = _build_memo_context(tensor)
        if ctx is None:
            return None
        owner, storage, storage_ptr, storage_cdata, owner_version, cuda_ctx = ctx
        memo_key = _lazy_norm_memo_key(tensor, owner, storage_ptr, owner_version, cuda_ctx)
        entry = lazy_norm_cache.get(memo_key)
        if entry is None:
            return None
        validated = _validate_lazy_norm_entry(entry, owner, storage, storage_cdata)
        if validated is None:
            lazy_norm_cache.pop(memo_key, None)
            return None
        live_q, live_s, live_rstd, live_weight = validated
        lazy_norm_cache.move_to_end(memo_key)
        ref = LazyCenteredNormCoatRef(
            q_x=live_q,
            s_x=live_s,
            rstd=live_rstd,
            weight=live_weight,
            orig_shape=tuple(tensor.shape),
            group_size=entry.group_size,
            weight_version=entry.weight_version,
        )
        return ref, entry

    def _lookup_lazy_norm(tensor: torch.Tensor) -> LazyCenteredNormCoatRef | None:
        found = _lookup_lazy_norm_with_entry(tensor)
        return None if found is None else found[0]

    def _pack_hook(
        tensor: torch.Tensor,
    ) -> tuple[int, PackedCoatActivation | LazyCenteredNormCoatRef | torch.Tensor, _SharedUnpackSlot | None]:
        active_gs = resolve_pack_group_size(
            tensor,
            protected_storage_ptrs=protected,
            protected_cast_weight_shapes=cast_shapes,
            min_numel=min_numel,
            min_last_dim=min_last_dim,
            group_size=group_size,
        )
        if active_gs is None:
            if stats is not None:
                stats.bypassed_count += 1
            # Return a detached alias for grad-tracking tensors so an op saving its own output cannot form a
            # graph-retaining cycle; non-grad tensors (e.g. direct-COAT FP8 q_data/scales/rstd) keep their identity.
            kept = tensor.detach() if (tensor.requires_grad or tensor.grad_fn is not None) else tensor
            return (0, kept, None)

        lazy_hit = _lookup_lazy_norm_with_entry(tensor)
        if lazy_hit is not None:
            lazy_ref, lazy_entry = lazy_hit
            slot = lazy_entry.unpack_slot_ref() if lazy_entry.unpack_slot_ref is not None else None
            if slot is None:
                slot = _SharedUnpackSlot(remaining_unpacks=1)
                lazy_entry.unpack_slot_ref = weakref.ref(slot)
            else:
                slot.remaining_unpacks += 1
            global _lazy_norm_hit_count
            _lazy_norm_hit_count += 1
            if stats is not None:
                n_groups = tensor.numel() // lazy_ref.group_size
                stats.lazy_norm_hit_count += 1
                stats.lazy_norm_saved_bytes += tensor.numel() + n_groups * 4
            return (2, lazy_ref, slot)

        memo_ctx = _build_memo_context(tensor) if dedup_enabled else None
        memo_key: tuple[Any, ...] | None = None
        if memo_ctx is not None:
            owner, storage, storage_ptr, storage_cdata, owner_version, cuda_ctx = memo_ctx
            memo_key = _pack_memo_key(tensor, owner, storage_ptr, owner_version, cuda_ctx, active_gs)
            entry = pack_cache.get(memo_key)
            if entry is not None:
                validated = _validate_pack_entry(entry, owner, storage, storage_cdata)
                if validated is not None:
                    live_q, live_s = validated
                    pack_cache.move_to_end(memo_key)
                    slot = entry.unpack_slot_ref() if entry.unpack_slot_ref is not None else None
                    if slot is None:
                        slot = _SharedUnpackSlot(remaining_unpacks=1)
                        entry.unpack_slot_ref = weakref.ref(slot)
                    else:
                        slot.remaining_unpacks += 1
                    reused = PackedCoatActivation(
                        q_data=live_q,
                        scales=live_s,
                        orig_shape=tuple(tensor.shape),
                        group_size=entry.group_size,
                    )
                    if stats is not None:
                        stats.dedup_hit_count += 1
                        stats.dedup_saved_bytes += (
                            live_q.numel() * live_q.element_size() + live_s.numel() * live_s.element_size()
                        )
                    return (1, reused, slot)
                pack_cache.pop(memo_key, None)

        packed = pack_bf16_to_coat_fp8(tensor, group_size=active_gs)
        slot: _SharedUnpackSlot | None = None
        if (
            memo_ctx is not None
            and memo_key is not None
            and not (packed.q_data.is_inference() or packed.scales.is_inference())
        ):
            owner, storage, storage_ptr, storage_cdata, owner_version, _ = memo_ctx
            slot = _SharedUnpackSlot(remaining_unpacks=1) if lazy_norm_enabled else None
            pack_cache[memo_key] = _PackMemoEntry(
                owner_ref=weakref.ref(owner),
                owner_version=owner_version,
                storage_ref=weakref.ref(storage),
                storage_cdata=storage_cdata,
                data_ptr=storage_ptr,
                q_ref=weakref.ref(packed.q_data),
                s_ref=weakref.ref(packed.scales),
                q_version=packed.q_data._version,
                s_version=packed.scales._version,
                orig_shape=packed.orig_shape,
                group_size=packed.group_size,
                unpack_slot_ref=weakref.ref(slot) if slot is not None else None,
            )
            pack_cache.move_to_end(memo_key)
            while len(pack_cache) > _COAT_SIBLING_CACHE_MAX_ENTRIES:
                pack_cache.popitem(last=False)
        if stats is not None:
            stats.packed_count += 1
            stats.orig_bytes += tensor.numel() * tensor.element_size()
            stats.compressed_bytes += (
                packed.q_data.numel() * packed.q_data.element_size()
                + packed.scales.numel() * packed.scales.element_size()
            )
        return (1, packed, slot)

    def _unpack_hook(
        item: tuple[int, PackedCoatActivation | LazyCenteredNormCoatRef | torch.Tensor, _SharedUnpackSlot | None],
    ) -> torch.Tensor:
        nonlocal unpack_cleanup_queued
        tag, payload, slot = item
        if tag == 0:
            return payload  # type: ignore[return-value]
        if tag == 2 and payload.weight._version != payload.weight_version:  # type: ignore[union-attr]
            if slot is not None:
                slot.cached_tensor = None
                unpack_lru.pop(id(slot), None)
            raise RuntimeError(
                "LazyCenteredNormCoatRef detected in-place mutation of centered RMSNorm weight before backward unpack."
            )
        if slot is not None and lazy_norm_enabled:
            slot.remaining_unpacks -= 1
            cached = slot.cached_tensor
            orig_shape = payload.orig_shape  # type: ignore[union-attr]
            if (
                cached is not None
                and cached._version == slot.cached_version
                and cached.numel() == math.prod(orig_shape)
            ):
                out = cached if tuple(cached.shape) == orig_shape else cached.view(orig_shape)
                if slot.remaining_unpacks <= 0:
                    slot.cached_tensor = None
                    unpack_lru.pop(id(slot), None)
                if stats is not None:
                    stats.unpack_dedup_hit_count += 1
                return out
            out = (
                unpack_lazy_centered_norm_to_bf16(payload)  # type: ignore[arg-type]
                if tag == 2
                else unpack_coat_fp8_to_bf16(payload)  # type: ignore[arg-type]
            )
            if slot.remaining_unpacks > 0:
                slot.cached_tensor = out
                slot.cached_version = out._version
                slot_key = id(slot)
                unpack_lru[slot_key] = slot
                unpack_lru.move_to_end(slot_key)
                while len(unpack_lru) > _COAT_UNPACK_CACHE_MAX_ENTRIES:
                    _, evicted = unpack_lru.popitem(last=False)
                    evicted.cached_tensor = None
                if not unpack_cleanup_queued and torch._C._current_graph_task_id() != -1:
                    unpack_cleanup_queued = True
                    torch.autograd.Variable._execution_engine.queue_callback(_clear_unpack_lru)
            else:
                slot.cached_tensor = None
                unpack_lru.pop(id(slot), None)
            return out
        if tag == 2:
            return unpack_lazy_centered_norm_to_bf16(payload)  # type: ignore[arg-type]
        return unpack_coat_fp8_to_bf16(payload)  # type: ignore[arg-type]

    scope = _CoatActCompScope(
        group_size=group_size,
        min_numel=min_numel,
        min_last_dim=min_last_dim,
        protected_storage_ptrs=protected,
        protected_cast_weight_shapes=cast_shapes,
        pack_hook=_pack_hook,
        unpack_hook=_unpack_hook,
        lookup_packed=_lookup_packed,
        register_packed=_register_packed,
        register_lazy_norm=_register_lazy_norm,
        lookup_lazy_norm=_lookup_lazy_norm,
        stats=stats,
    )
    prev_scope = getattr(_coat_scope_local, "active", None)
    _coat_scope_local.active = scope
    try:
        with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
            yield
    finally:
        pack_cache.clear()
        lazy_norm_cache.clear()
        _clear_unpack_lru()
        _coat_scope_local.active = prev_scope


_patch_cuda_graph_capture_tracking()
