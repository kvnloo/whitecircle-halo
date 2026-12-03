"""COAT-style block-scaled FP8 E4M3 / NVFP4 E2M1 saved-activation compression via ``saved_tensors_hooks``.

Uses 1-kernel Triton pack/unpack (CUDA-Graph safe, zero D2H syncs, exact stride preservation, version-safe
deduplication) gated off on short sequences that already fit uncheckpointed."""

from __future__ import annotations

import contextlib
import os
import threading
import weakref
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import is_fake

from halo.env import env_flag, env_int, env_str

# ---------------------------------------------------------------------------
# Configuration & Environment Knobs
# ---------------------------------------------------------------------------

_FP8_E4M3_MAX = 448.0
_NVFP4_E2M1_MAX = 6.0
_SCALE_MIN = 1e-30

_LAYOUT_CONTIG = 0
_LAYOUT_BASE_VIEW = 1
_LAYOUT_CHANNEL_LAST_3D = 2

_SUPPORTED_MODES = frozenset({"off", "fp8", "nvfp4", "auto"})
_BF16_SKIP_PREFIX = "bf16_skip:"

_local = threading.local()
# Thread-safe Step-2 COAT savings probe state (autograd backward recompute runs on worker threads, not main thread!).
_coat_probe_lock = threading.Lock()
_coat_probe_state: dict[str, int] = {"active": 0, "bf16": 0, "fp32": 0}
# Storage pointers of lazily allocated frozen weight caches (e.g. packed attention/gate weights) registered at creation
# so they are never compressed even on Step 1 before Step 2 refreshes per-model static pointers.
_global_static_ptrs: set[int] = set()


def register_static_tensor(tensor: torch.Tensor | None) -> None:
    """Register a lazily allocated frozen weight cache tensor so activation compression always skips it."""
    if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr not in _global_static_ptrs:
            _global_static_ptrs.add(ptr)
            weakref.finalize(storage, _global_static_ptrs.discard, ptr)


def activation_compression_enabled() -> bool:
    """Whether COAT saved-activation compression is enabled via environment."""
    if not env_flag("HALO_ACT_COMPRESS", True):
        return False
    mode = (env_str("HALO_ACT_COMPRESS_MODE", "fp8") or "fp8").strip().lower()
    return mode != "off"


def resolve_compression_mode(num_tokens: int) -> str | None:
    """Return active compression mode (``'fp8'`` or ``'nvfp4'``) for ``num_tokens``, or ``None`` when skipped."""
    if not env_flag("HALO_ACT_COMPRESS", True):
        return None
    mode = (env_str("HALO_ACT_COMPRESS_MODE", "fp8") or "fp8").strip().lower()
    if mode not in _SUPPORTED_MODES or mode == "off":
        return None
    min_tokens = env_int("HALO_ACT_COMPRESS_MIN_TOKENS", 6144)
    if num_tokens < min_tokens:
        return None
    if mode == "auto":
        nvfp4_min = env_int("HALO_ACT_COMPRESS_NVFP4_MIN_TOKENS", 10240)
        return "nvfp4" if num_tokens >= nvfp4_min else "fp8"
    return mode


def _fp8_group_size() -> int:
    g = env_int("HALO_ACT_COMPRESS_FP8_GROUP", 128)
    return g if g in (32, 64, 128) else 128


@dataclass(frozen=True)
class ActivationCompressionConfig:
    """Immutable per-forward compression policy captured by ``RecomputeScope`` for backward recompute parity."""

    mode: str  # "fp8" or "nvfp4"
    fp8_group_size: int
    min_bytes_bf16: int
    min_bytes_fp32: int
    compress_fp32: bool
    skip_ptrs: frozenset[int]
    allow_cpu: bool = False
    compress_bf16: bool = True
    bf16_skip_budget_bytes: int = 0


def current_activation_compression_config() -> ActivationCompressionConfig | None:
    """Return the active thread-local :class:`ActivationCompressionConfig`, or ``None`` when inactive."""
    stack = getattr(_local, "cfg_stack", None)
    return stack[-1] if stack else None


def start_coat_savings_probe() -> None:
    """Begin accumulating unique per-dtype COAT saved bytes across all threads (active only during Step 2 probe)."""
    with _coat_probe_lock:
        _coat_probe_state["active"] = 1
        _coat_probe_state["bf16"] = 0
        _coat_probe_state["fp32"] = 0


def snapshot_and_reset_coat_savings() -> tuple[int, int]:
    """Return ``(bf16_saved_bytes, fp32_saved_bytes)`` accumulated since last snapshot and reset to zero."""
    with _coat_probe_lock:
        if not _coat_probe_state["active"]:
            return (0, 0)
        out = (_coat_probe_state["bf16"], _coat_probe_state["fp32"])
        _coat_probe_state["bf16"] = 0
        _coat_probe_state["fp32"] = 0
        return out


def stop_coat_savings_probe() -> tuple[int, int]:
    """Stop accumulating COAT saved bytes and return the final ``(bf16_saved_bytes, fp32_saved_bytes)``."""
    with _coat_probe_lock:
        if not _coat_probe_state["active"]:
            return (0, 0)
        out = (_coat_probe_state["bf16"], _coat_probe_state["fp32"])
        _coat_probe_state["active"] = 0
        _coat_probe_state["bf16"] = 0
        _coat_probe_state["fp32"] = 0
        return out


def parse_bf16_skip_override(override: str | None) -> int | None:
    """Parse a ``'bf16_skip:<bytes>'`` runtime override into a positive byte budget, or ``None``."""
    if not isinstance(override, str) or not override.startswith(_BF16_SKIP_PREFIX):
        return None
    raw = override[len(_BF16_SKIP_PREFIX) :]
    if not raw.isdigit():
        return None
    val = int(raw)
    return val if val > 0 else None


def set_runtime_compression_override(model: nn.Module | None, override: str | None) -> None:
    """Set a runtime COAT override on ``model`` (``None``, ``'off'``, ``'fp32_only'``, or ``'bf16_skip:<bytes>'``)."""
    if model is None:
        return
    if override not in (None, "off", "fp32_only") and parse_bf16_skip_override(override) is None:
        raise ValueError(f"Unsupported runtime compression override: {override!r}")
    for mod in model.modules():
        if override is None:
            if hasattr(mod, "_halo_act_compress_override"):
                delattr(mod, "_halo_act_compress_override")
        else:
            mod._halo_act_compress_override = override


def build_compression_config(
    model: nn.Module | None,
    num_tokens: int,
    *,
    mode: str | None = None,
    allow_cpu: bool = False,
) -> ActivationCompressionConfig | None:
    """Resolve an :class:`ActivationCompressionConfig` for ``(model, num_tokens)``, or ``None`` if disabled."""
    override = getattr(model, "_halo_act_compress_override", None) if model is not None else None
    if mode is None and override == "off":
        return None
    resolved = mode if mode is not None else resolve_compression_mode(num_tokens)
    if resolved is None or resolved == "off":
        return None
    if resolved not in ("fp8", "nvfp4"):
        raise ValueError(f"Unsupported activation compression mode: {resolved!r}")
    skip_ptrs = get_static_storage_ptrs(model) if model is not None else frozenset()
    compress_bf16 = False if (mode is None and override == "fp32_only") else env_flag("HALO_ACT_COMPRESS_BF16", True)
    bf16_skip_budget = (parse_bf16_skip_override(override) or 0) if (mode is None and compress_bf16) else 0
    return ActivationCompressionConfig(
        mode=resolved,
        fp8_group_size=_fp8_group_size(),
        min_bytes_bf16=env_int("HALO_ACT_COMPRESS_MIN_BYTES_BF16", 1024 * 1024),
        min_bytes_fp32=env_int("HALO_ACT_COMPRESS_MIN_BYTES_FP32", 4 * 1024 * 1024),
        compress_fp32=env_flag("HALO_ACT_COMPRESS_FP32", True),
        skip_ptrs=skip_ptrs,
        allow_cpu=allow_cpu,
        compress_bf16=compress_bf16,
        bf16_skip_budget_bytes=bf16_skip_budget,
    )


# ---------------------------------------------------------------------------
# Static Storage Skip-Set (Parameters, Buffers, Lazy Packed Frozen Weights)
# ---------------------------------------------------------------------------


def _collect_nested_tensor_ptrs(obj, out: set[int]) -> None:
    if isinstance(obj, torch.Tensor):
        if obj.numel() > 0:
            out.add(obj.untyped_storage().data_ptr())
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _collect_nested_tensor_ptrs(item, out)


def collect_static_storage_ptrs(model: nn.Module) -> frozenset[int]:
    """Collect storage ``data_ptr``s for all parameters, buffers, and cached frozen weight packs on ``model``."""
    ptrs: set[int] = set()
    for p in model.parameters():
        if p is not None and p.numel() > 0:
            ptrs.add(p.untyped_storage().data_ptr())
    for b in model.buffers():
        if b is not None and b.numel() > 0:
            ptrs.add(b.untyped_storage().data_ptr())
    for mod in model.modules():
        for attr in ("_packed_attn_projs_cache", "_packed_fg_cache", "_qkv_packed_gates_cache"):
            cached = getattr(mod, attr, None)
            if cached is not None:
                _collect_nested_tensor_ptrs(cached, ptrs)
    return frozenset(ptrs)


def get_static_storage_ptrs(model: nn.Module) -> frozenset[int]:
    """Cached O(1) lookup of static storage pointers on ``model``."""
    cached = getattr(model, "_halo_act_compress_static_ptrs", None)
    if cached is None:
        cached = collect_static_storage_ptrs(model)
        model._halo_act_compress_static_ptrs = cached
    return cached


def invalidate_static_storage_ptrs(model: nn.Module | None) -> None:
    """Force refresh of cached static storage pointers (called at Step 2 after Step 1 populates lazy weight caches)."""
    if model is None:
        return
    for mod in model.modules():
        if hasattr(mod, "_halo_act_compress_static_ptrs"):
            delattr(mod, "_halo_act_compress_static_ptrs")


# ---------------------------------------------------------------------------
# Triton 1-Kernel Block-Scaled FP8 E4M3 Pack & Unpack (CUDA-Graph Safe)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements", "n_groups"])
def _pack_fp8_e4m3_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    n_elements,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_base = pid * BLOCK_GROUPS
    e_base = g_base * GROUP_SIZE
    local_g = tl.arange(0, BLOCK_GROUPS)
    local_e = tl.arange(0, GROUP_SIZE)
    local_offs = local_g[:, None] * GROUP_SIZE + local_e[None, :]
    if EVEN_N:
        x = tl.load(x_ptr + e_base + local_offs, eviction_policy="evict_first").to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax * (1.0 / 448.0), 1e-30)
        inv_scale = tl.where(amax > 0.0, 1.0 / scale, 0.0)
        q = tl.clamp(x * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + e_base + local_offs, q)
        tl.store(s_ptr + g_base + local_g, scale)
    else:
        offs = e_base + local_offs.to(tl.int64)
        mask = offs < n_elements
        g_offs = g_base + local_g.to(tl.int64)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax * (1.0 / 448.0), 1e-30)
        inv_scale = tl.where(amax > 0.0, 1.0 / scale, 0.0)
        q = tl.clamp(x * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + offs, q, mask=mask)
        tl.store(s_ptr + g_offs, scale, mask=g_offs < n_groups)


@triton.jit(do_not_specialize=["n_elements", "n_groups"])
def _unpack_fp8_e4m3_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    n_elements,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_base = pid * BLOCK_GROUPS
    e_base = g_base * GROUP_SIZE
    local_g = tl.arange(0, BLOCK_GROUPS)
    local_e = tl.arange(0, GROUP_SIZE)
    local_offs = local_g[:, None] * GROUP_SIZE + local_e[None, :]
    if EVEN_N:
        q = tl.load(q_ptr + e_base + local_offs, eviction_policy="evict_first").to(tl.float32)
        scale = tl.load(s_ptr + g_base + local_g, eviction_policy="evict_first")
        y = (q * scale[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + e_base + local_offs, y)
    else:
        offs = e_base + local_offs.to(tl.int64)
        mask = offs < n_elements
        g_offs = g_base + local_g.to(tl.int64)
        q = tl.load(q_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        scale = tl.load(s_ptr + g_offs, mask=g_offs < n_groups, other=0.0, eviction_policy="evict_first")
        y = (q * scale[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, y, mask=mask)


# ---------------------------------------------------------------------------
# Triton 1-Kernel Block-16 NVFP4 E2M1 (+ BF16 Scale) Pack & Unpack
# ---------------------------------------------------------------------------


@triton.jit
def _quant_e2m1_nibble(v):
    sign = (v < 0.0).to(tl.uint8) << 3
    a = tl.abs(v)
    code = (
        (a >= 0.25).to(tl.uint8)
        + (a >= 0.75).to(tl.uint8)
        + (a >= 1.25).to(tl.uint8)
        + (a >= 1.75).to(tl.uint8)
        + (a >= 2.50).to(tl.uint8)
        + (a >= 3.50).to(tl.uint8)
        + (a >= 5.00).to(tl.uint8)
    )
    return sign | code


@triton.jit
def _dequant_e2m1_nibble(nib):
    mag = nib & 0x7
    is_neg = (nib & 0x8) != 0
    val = tl.where(
        mag == 0,
        0.0,
        tl.where(
            mag == 1,
            0.5,
            tl.where(
                mag == 2,
                1.0,
                tl.where(
                    mag == 3,
                    1.5,
                    tl.where(
                        mag == 4,
                        2.0,
                        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    return tl.where(is_neg, -val, val)


@triton.jit(do_not_specialize=["n_elements", "n_groups"])
def _pack_nvfp4_e2m1_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    n_elements,
    n_groups,
    BLOCK_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    e_offs = tl.arange(0, 16).to(tl.int64)
    offs = g_offs[:, None] * 16 + e_offs[None, :]
    mask = offs < n_elements

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    # Round scale to BF16 first (full FP32 exponent range, zero underflow!) so quantization sees exact stored scale.
    scale_bf16 = tl.maximum(amax * (1.0 / 6.0), 1e-30).to(tl.bfloat16)
    scale_f32 = scale_bf16.to(tl.float32)
    inv_scale = tl.where(amax > 0.0, 1.0 / scale_f32, 0.0)
    v = x * inv_scale[:, None]

    v_pairs = tl.reshape(v, (BLOCK_GROUPS, 8, 2))
    v_lo, v_hi = tl.split(v_pairs)
    packed = _quant_e2m1_nibble(v_lo) | (_quant_e2m1_nibble(v_hi) << 4)

    p_offs = g_offs[:, None] * 8 + tl.arange(0, 8).to(tl.int64)[None, :]
    g_mask = g_offs < n_groups
    tl.store(q_ptr + p_offs, packed, mask=g_mask[:, None])
    tl.store(s_ptr + g_offs, scale_bf16, mask=g_mask)


@triton.jit(do_not_specialize=["n_elements", "n_groups"])
def _unpack_nvfp4_e2m1_kernel(
    q_ptr,
    s_ptr,
    out_ptr,
    n_elements,
    n_groups,
    BLOCK_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups

    p_offs = g_offs[:, None] * 8 + tl.arange(0, 8).to(tl.int64)[None, :]
    packed = tl.load(q_ptr + p_offs, mask=g_mask[:, None], other=0)
    scale = tl.load(s_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)

    y_lo = _dequant_e2m1_nibble(packed & 0xF) * scale[:, None]
    y_hi = _dequant_e2m1_nibble((packed >> 4) & 0xF) * scale[:, None]
    y = tl.reshape(tl.join(y_lo, y_hi), (BLOCK_GROUPS, 16))

    e_offs = tl.arange(0, 16).to(tl.int64)
    offs = g_offs[:, None] * 16 + e_offs[None, :]
    tl.store(out_ptr + offs, y, mask=offs < n_elements)


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU Fallback (Exact Algorithmic Parity with Triton Kernels)
# ---------------------------------------------------------------------------

_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _pack_fp8_cpu(flat: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = flat.numel()
    n_groups = (n + group_size - 1) // group_size
    pad = n_groups * group_size - n
    x = flat.float()
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    x2 = x.view(n_groups, group_size)
    amax = x2.abs().amax(dim=1)
    scale = (amax / _FP8_E4M3_MAX).clamp(min=_SCALE_MIN)
    inv_scale = torch.where(amax > 0.0, 1.0 / scale, torch.zeros_like(scale))
    q = (x2 * inv_scale[:, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(-1)
    if pad:
        q = q[:n].contiguous()
    return q, scale


def _unpack_fp8_cpu(
    q: torch.Tensor, scales: torch.Tensor, n: int, group_size: int, out_dtype: torch.dtype
) -> torch.Tensor:
    n_groups = scales.numel()
    pad = n_groups * group_size - n
    qf = q.float()
    if pad:
        qf = torch.nn.functional.pad(qf, (0, pad))
    y = (qf.view(n_groups, group_size) * scales[:, None]).view(-1)
    if pad:
        y = y[:n]
    return y.to(out_dtype).contiguous()


def _pack_nvfp4_cpu(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = flat.numel()
    n_groups = (n + 15) // 16
    pad = n_groups * 16 - n
    x = flat.float()
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    x2 = x.view(n_groups, 16)
    amax = x2.abs().amax(dim=1)
    scale_bf16 = (amax / _NVFP4_E2M1_MAX).clamp(min=_SCALE_MIN).to(torch.bfloat16)
    scale_f32 = scale_bf16.float()
    inv_scale = torch.where(amax > 0.0, 1.0 / scale_f32, torch.zeros_like(scale_f32))
    v = x2 * inv_scale[:, None]
    sign = (v < 0.0).to(torch.uint8) << 3
    a = v.abs()
    code = (
        (a >= 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a >= 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a >= 2.50).to(torch.uint8)
        + (a >= 3.50).to(torch.uint8)
        + (a >= 5.00).to(torch.uint8)
    )
    nib = sign | code
    pairs = nib.view(n_groups, 8, 2)
    packed = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).contiguous()
    return packed, scale_bf16


def _unpack_nvfp4_cpu(packed: torch.Tensor, scales: torch.Tensor, n: int, out_dtype: torch.dtype) -> torch.Tensor:
    n_groups = scales.numel()
    table = _E2M1_TABLE.to(device=packed.device)
    lo = table[(packed & 0xF).to(torch.int64)]
    hi = table[((packed >> 4) & 0xF).to(torch.int64)]
    y = torch.stack((lo, hi), dim=-1).view(n_groups, 16) * scales.float()[:, None]
    y = y.view(-1)[:n]
    return y.to(out_dtype).contiguous()


# ---------------------------------------------------------------------------
# Flat Pack / Unpack Dispatchers
# ---------------------------------------------------------------------------


def pack_flat_tensor(
    flat: torch.Tensor, mode: str, fp8_group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress a contiguous 1D floating tensor into ``(packed_data, scales)``."""
    n = flat.numel()
    if mode == "fp8":
        if flat.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
            n_groups = (n + fp8_group_size - 1) // fp8_group_size
            q = torch.empty((n,), dtype=torch.float8_e4m3fn, device=flat.device)
            scales = torch.empty((n_groups,), dtype=torch.float32, device=flat.device)
            block_groups = max(1, 4096 // fp8_group_size)
            even_n = (n % (block_groups * fp8_group_size)) == 0
            grid = (triton.cdiv(n_groups, block_groups),)
            _pack_fp8_e4m3_kernel[grid](
                flat,
                q,
                scales,
                n,
                n_groups,
                GROUP_SIZE=fp8_group_size,
                BLOCK_GROUPS=block_groups,
                EVEN_N=even_n,
                num_warps=4,
            )
            return q, scales
        return _pack_fp8_cpu(flat, fp8_group_size)

    if mode == "nvfp4":
        if flat.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
            n_groups = (n + 15) // 16
            q = torch.empty((n_groups, 8), dtype=torch.uint8, device=flat.device)
            scales = torch.empty((n_groups,), dtype=torch.bfloat16, device=flat.device)
            block_groups = 64  # 1024 elements/CTA
            grid = (triton.cdiv(n_groups, block_groups),)
            _pack_nvfp4_e2m1_kernel[grid](
                flat,
                q,
                scales,
                n,
                n_groups,
                BLOCK_GROUPS=block_groups,
                num_warps=4,
            )
            return q, scales
        return _pack_nvfp4_cpu(flat)

    raise ValueError(f"Unsupported compression mode: {mode!r}")


def unpack_flat_tensor(
    q: torch.Tensor,
    scales: torch.Tensor,
    numel: int,
    out_dtype: torch.dtype,
    mode: str,
    fp8_group_size: int = 128,
) -> torch.Tensor:
    """Decompress ``(q, scales)`` back into a contiguous 1D tensor of ``(numel,)`` in ``out_dtype``."""
    if mode == "fp8":
        if q.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
            n_groups = scales.numel()
            out = torch.empty((numel,), dtype=out_dtype, device=q.device)
            block_groups = max(1, 4096 // fp8_group_size)
            even_n = (numel % (block_groups * fp8_group_size)) == 0
            grid = (triton.cdiv(n_groups, block_groups),)
            _unpack_fp8_e4m3_kernel[grid](
                q,
                scales,
                out,
                numel,
                n_groups,
                GROUP_SIZE=fp8_group_size,
                BLOCK_GROUPS=block_groups,
                EVEN_N=even_n,
                num_warps=4,
            )
            return out
        return _unpack_fp8_cpu(q, scales, numel, fp8_group_size, out_dtype)

    if mode == "nvfp4":
        if q.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
            n_groups = scales.numel()
            out = torch.empty((numel,), dtype=out_dtype, device=q.device)
            block_groups = 64
            grid = (triton.cdiv(n_groups, block_groups),)
            _unpack_nvfp4_e2m1_kernel[grid](
                q,
                scales,
                out,
                numel,
                n_groups,
                BLOCK_GROUPS=block_groups,
                num_warps=4,
            )
            return out
        return _unpack_nvfp4_cpu(q, scales, numel, out_dtype)

    raise ValueError(f"Unsupported compression mode: {mode!r}")


# ---------------------------------------------------------------------------
# Packed Descriptor & saved_tensors_hooks Implementation
# ---------------------------------------------------------------------------


# Maximum distance (in packed saves) between shared-payload views eligible for unpack-buffer reuse.
# Bounds reuse strictly to same-layer / adjacent views (e.g. qkv_messages[..., 0..3, :]) with zero cross-layer VRAM hold.
_MAX_UNPACK_REUSE_SPAN = 32


class _PackedPayload:
    """Shared compressed storage payload (referenced by one or more views of the same saved tensor)."""

    __slots__ = (
        "q",
        "scales",
        "numel",
        "orig_dtype",
        "mode",
        "fp8_group_size",
        "use_count",
        "remaining_uses",
        "first_pack_seq",
        "last_pack_seq",
        "reuse_unpack",
        "cached_flat",
    )

    def __init__(
        self,
        q: torch.Tensor,
        scales: torch.Tensor,
        numel: int,
        orig_dtype: torch.dtype,
        mode: str,
        fp8_group_size: int,
        pack_seq: int = 0,
    ):
        self.q = q
        self.scales = scales
        self.numel = numel
        self.orig_dtype = orig_dtype
        self.mode = mode
        self.fp8_group_size = fp8_group_size
        self.use_count = 1
        self.remaining_uses = 0
        self.first_pack_seq = pack_seq
        self.last_pack_seq = pack_seq
        self.reuse_unpack = False
        self.cached_flat: torch.Tensor | None = None


class _PackedActivation:
    """Self-contained immutable handle returned by ``pack_hook`` and consumed by ``unpack_hook``."""

    __slots__ = ("payload", "shape", "stride", "layout", "storage_offset")

    def __init__(
        self,
        payload: _PackedPayload,
        shape: tuple[int, ...],
        stride: tuple[int, ...],
        layout: int,
        storage_offset: int = 0,
    ):
        self.payload = payload
        self.shape = shape
        self.stride = stride
        self.layout = layout
        self.storage_offset = storage_offset


def _should_compress_tensor(tensor: torch.Tensor, cfg: ActivationCompressionConfig) -> bool:
    if isinstance(tensor, nn.Parameter) or is_fake(tensor):
        return False
    if not tensor.is_cuda and not cfg.allow_cpu:
        return False
    if tensor.ndim < 2:
        return False
    dtype = tensor.dtype
    if (dtype == torch.bfloat16 or dtype == torch.float16) and cfg.compress_bf16:
        min_bytes = cfg.min_bytes_bf16
    elif dtype == torch.float32 and cfg.compress_fp32:
        min_bytes = cfg.min_bytes_fp32
    else:
        return False
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes < min_bytes:
        return False
    ptr = tensor.untyped_storage().data_ptr()
    return ptr not in _global_static_ptrs and not (cfg.skip_ptrs and ptr in cfg.skip_ptrs)


def estimate_compressed_bytes(tensor: torch.Tensor, cfg: ActivationCompressionConfig | None = None) -> int:
    """Estimate exact storage bytes held for ``tensor`` under ``cfg`` (used by ``StepMemoryProbe``)."""
    raw_bytes = tensor.untyped_storage().nbytes()
    active_cfg = cfg if cfg is not None else current_activation_compression_config()
    if active_cfg is None or not _should_compress_tensor(tensor, active_cfg):
        return raw_bytes
    n = tensor.numel()
    if active_cfg.mode == "fp8":
        g = active_cfg.fp8_group_size
        n_groups = (n + g - 1) // g
        return n + n_groups * 4
    n_groups = (n + 15) // 16
    return n_groups * 8 + n_groups * 2


def _unpack_activation(packed: _PackedActivation | torch.Tensor) -> torch.Tensor:
    if not isinstance(packed, _PackedActivation):
        return packed
    p = packed.payload
    if p.reuse_unpack:
        flat = p.cached_flat
        if flat is None:
            flat = unpack_flat_tensor(p.q, p.scales, p.numel, p.orig_dtype, p.mode, p.fp8_group_size)
            if p.remaining_uses > 1:
                p.cached_flat = flat
        p.remaining_uses -= 1
        if p.remaining_uses <= 0:
            p.cached_flat = None
            p.remaining_uses = p.use_count
    else:
        flat = unpack_flat_tensor(p.q, p.scales, p.numel, p.orig_dtype, p.mode, p.fp8_group_size)
    layout = packed.layout
    if layout == _LAYOUT_CONTIG:
        return flat.view(packed.shape)
    if layout == _LAYOUT_BASE_VIEW:
        return flat.as_strided(packed.shape, packed.stride, packed.storage_offset)
    # _LAYOUT_CHANNEL_LAST_3D: packed was [B, S, D], restore [B, D, S] with exact stride (D*S, 1, D).
    b, d, s = packed.shape
    return flat.view(b, s, d).transpose(1, 2)


def _est_saved_bytes_for_storage(storage_nbytes: int, elem_size: int, cfg: ActivationCompressionConfig) -> int:
    """Estimate bytes saved by compressing ``storage_nbytes`` under ``cfg`` (matches Step-2 COAT probe math)."""
    n_elems = storage_nbytes // elem_size
    if cfg.mode == "fp8":
        g = cfg.fp8_group_size
        n_groups = (n_elems + g - 1) // g
        compressed = n_elems + n_groups * 4
    else:
        n_groups = (n_elems + 15) // 16
        compressed = n_groups * 8 + n_groups * 2
    return max(storage_nbytes - compressed, 0)


@contextlib.contextmanager
def activation_compression_context_from_config(
    cfg: ActivationCompressionConfig | None,
) -> Iterator[None]:
    """Enter ``torch.autograd.graph.saved_tensors_hooks`` for ``cfg`` (no-op when ``cfg`` is ``None``)."""
    if cfg is None:
        yield
        return

    # Per-forward storage deduplication table: maps root tensor key -> (weakref(root), _PackedPayload).
    # Cleared unconditionally in `finally` so no references to graph-pool tensors ever survive exit.
    dedup: dict[tuple, tuple[weakref.ref[torch.Tensor], _PackedPayload]] = {}
    pack_seq = 0
    bf16_skip_budget = cfg.bf16_skip_budget_bytes
    bf16_skipped_saved_bytes = 0
    # Maps skipped storage data_ptr -> (weakref(root), root._version) so sibling views of an already-skipped
    # BF16 storage are skipped with zero double-counting and zero wasted compression.
    skipped_storages: dict[int, tuple[weakref.ref[torch.Tensor], int]] = {}

    def _try_skip_bf16(base_tensor: torch.Tensor) -> bool:
        nonlocal bf16_skipped_saved_bytes
        if bf16_skip_budget <= 0 or _coat_probe_state["active"]:
            return False
        if base_tensor.dtype not in (torch.bfloat16, torch.float16):
            return False
        storage = base_tensor.untyped_storage()
        storage_nbytes = storage.nbytes()
        base_nbytes = base_tensor.numel() * base_tensor.element_size()
        # Never skip a small slice of a much larger backing storage (e.g. hoisted multi-layer all_messages[l]):
        # returning the raw view would pin the entire multi-layer buffer in VRAM.
        if storage_nbytes > 4 * base_nbytes:
            return False
        root = base_tensor._base if base_tensor._base is not None else base_tensor
        ptr = storage.data_ptr()
        hit = skipped_storages.get(ptr)
        if hit is not None and hit[0]() is root and hit[1] == root._version:
            return True
        est_saved = _est_saved_bytes_for_storage(storage_nbytes, base_tensor.element_size(), cfg)
        if bf16_skipped_saved_bytes + est_saved <= bf16_skip_budget:
            skipped_storages[ptr] = (weakref.ref(root), root._version)
            bf16_skipped_saved_bytes += est_saved
            return True
        return False

    def _pack_with_dedup(base_tensor: torch.Tensor) -> _PackedPayload:
        nonlocal pack_seq
        seq = pack_seq
        pack_seq += 1
        root = base_tensor._base if base_tensor._base is not None else base_tensor
        key = (id(root), root._version, base_tensor.storage_offset(), base_tensor.numel(), base_tensor.dtype)
        hit = dedup.get(key)
        if hit is not None and hit[0]() is root:
            payload = hit[1]
            payload.use_count += 1
            payload.last_pack_seq = seq
            return payload
        q, scales = pack_flat_tensor(base_tensor.reshape(-1), cfg.mode, cfg.fp8_group_size)
        if _coat_probe_state["active"]:
            saved = max(base_tensor.numel() * base_tensor.element_size() - (q.nbytes + scales.nbytes), 0)
            with _coat_probe_lock:
                if _coat_probe_state["active"]:
                    if base_tensor.dtype == torch.float32:
                        _coat_probe_state["fp32"] += saved
                    else:
                        _coat_probe_state["bf16"] += saved
        payload = _PackedPayload(
            q, scales, base_tensor.numel(), base_tensor.dtype, cfg.mode, cfg.fp8_group_size, pack_seq=seq
        )
        dedup[key] = (weakref.ref(root), payload)
        return payload

    def pack_hook(tensor: torch.Tensor):
        if not _should_compress_tensor(tensor, cfg):
            return tensor
        # Strict invariant: every compressed tensor unpacks with IDENTICAL (shape, stride) so regional
        # torch.compile / Inductor `assert_size_stride` and causal_conv1d channel-last checks never fail.
        if tensor.is_contiguous():
            if _try_skip_bf16(tensor):
                return tensor
            payload = _pack_with_dedup(tensor)
            return _PackedActivation(payload, tuple(tensor.shape), tuple(tensor.stride()), _LAYOUT_CONTIG)
        base = tensor._base
        if base is not None and base.is_contiguous() and base.dtype == tensor.dtype and base.storage_offset() == 0:
            t_numel = tensor.numel()
            if base.numel() <= 4 * t_numel:
                if _try_skip_bf16(base):
                    return tensor
                payload = _pack_with_dedup(base)
                return _PackedActivation(
                    payload,
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                    _LAYOUT_BASE_VIEW,
                    tensor.storage_offset(),
                )
            # Chunk-aligned sub-range inside a larger contiguous base (e.g. layer-major hoisted all_messages[l]):
            # sibling slices of the same layer chunk (qkv_messages [..., :3, :] and mlp_message [..., 3, :]) map to
            # ONE deduplicated payload and release the full multi-layer buffer (-5.0 GiB @ 8k, -20.0 GiB @ 32k).
            t_stride = tuple(tensor.stride())
            chunk_elems = tensor.shape[0] * t_stride[0]
            if chunk_elems > 0 and chunk_elems <= 4 * t_numel and all(st >= 0 for st in t_stride):
                t_off = tensor.storage_offset()
                chunk_start = (t_off // chunk_elems) * chunk_elems
                rel_off = t_off - chunk_start
                span = 1 + sum((s - 1) * st for s, st in zip(tensor.shape, t_stride, strict=True))
                if rel_off >= 0 and rel_off + span <= chunk_elems and chunk_start + chunk_elems <= base.numel():
                    chunk_view = base.reshape(-1).narrow(0, chunk_start, chunk_elems)
                    payload = _pack_with_dedup(chunk_view)
                    return _PackedActivation(
                        payload,
                        tuple(tensor.shape),
                        t_stride,
                        _LAYOUT_BASE_VIEW,
                        rel_off,
                    )
        if tensor.ndim == 3 and tuple(tensor.stride()) == (tensor.shape[1] * tensor.shape[2], 1, tensor.shape[1]):
            if _try_skip_bf16(tensor):
                return tensor
            contig = tensor.transpose(1, 2).contiguous()
            q, scales = pack_flat_tensor(contig.reshape(-1), cfg.mode, cfg.fp8_group_size)
            payload = _PackedPayload(q, scales, contig.numel(), tensor.dtype, cfg.mode, cfg.fp8_group_size)
            return _PackedActivation(payload, tuple(tensor.shape), tuple(tensor.stride()), _LAYOUT_CHANNEL_LAST_3D)
        # Non-contiguous view whose stride cannot be faithfully restored without copying a huge base: leave untouched.
        return tensor

    stack = getattr(_local, "cfg_stack", None)
    if stack is None:
        stack = _local.cfg_stack = []
    stack.append(cfg)
    try:
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, _unpack_activation):
            yield
    finally:
        for _ref, payload in dedup.values():
            if payload.use_count > 1 and (payload.last_pack_seq - payload.first_pack_seq) <= _MAX_UNPACK_REUSE_SPAN:
                payload.reuse_unpack = True
                payload.remaining_uses = payload.use_count
        dedup.clear()
        skipped_storages.clear()
        stack.pop()


@contextlib.contextmanager
def activation_compression_context(
    model: nn.Module | None,
    num_tokens: int,
    *,
    mode: str | None = None,
    allow_cpu: bool = False,
) -> Iterator[None]:
    """Convenience context manager: resolves config for ``(model, num_tokens)`` and installs hooks if active."""
    cfg = build_compression_config(model, num_tokens, mode=mode, allow_cpu=allow_cpu)
    if cfg is None:
        yield
        return
    with activation_compression_context_from_config(cfg):
        yield
