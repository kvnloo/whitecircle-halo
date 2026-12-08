"""Stateless Philox4x32-7 LoRA dropout kernels with capture-safe device seed counters and ``RecomputeScope``
checkpoint replay: zero saved dropout masks, zero host syncs inside CUDA Graph capture/replay, bit-exact forward ==
checkpoint-recompute == backward mask parity, and deterministic CPU fallbacks."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch

from halo.env import fused_lora_dropout_enabled, lora_multibranch_dropout_enabled
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    COAT_FP8_DTYPE,
    LazyCenteredNormCoatRef,
    unpack_lazy_centered_norm_to_bf16,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

# 4-chunk rand4x tiling: each 256-element group holds four 64-element (128B BF16 cache-line) chunks sharing one
# 7-round Philox4x32-7 call. Muse Glimmer hidden (6656) and intermediate (19968) dims are exact multiples of 256.
_PHILOX_ROUNDS = 7
PHILOX_CHUNK = 64
PHILOX_GROUP = PHILOX_CHUNK * 4
PHILOX_GROUPS_PER_CTA = 16
PHILOX_CTA_ELEMS = PHILOX_GROUPS_PER_CTA * PHILOX_GROUP
_PHILOX_CHUNK = PHILOX_CHUNK
_PHILOX_GROUP = PHILOX_GROUP
_PHILOX_GROUPS_PER_CTA = PHILOX_GROUPS_PER_CTA
_PHILOX_CTA_ELEMS = PHILOX_CTA_ELEMS
_PHILOX_MULTIBRANCH_GROUPS_PER_CTA = 4
_PHILOX_MULTIBRANCH_CTA_ELEMS = _PHILOX_MULTIBRANCH_GROUPS_PER_CTA * _PHILOX_GROUP
_LAZY_NORM_MULTIBRANCH_BLOCK_M = 4
_DX_FUSED_BLOCK_M = 32
_DX_FUSED_BLOCK_R = 32
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def has_lora_dropout_triton() -> bool:
    """Whether the Triton backend for Philox LoRA dropout kernels is available."""
    return _HAS_TRITON


# Per-device int32[1] Philox epoch counters keyed by (device.type, device_index).
_lora_dropout_seed_counters: dict[tuple[str, int], torch.Tensor] = {}
# Active PyTorch initial_seed() recorded when each device counter was initialized or explicitly reset.
_lora_dropout_seed_origins: dict[tuple[str, int], int] = {}
# Unique RecomputeScope slot owner for positional per-projection seed snapshots within a checkpoint frame.
_LORA_DROPOUT_SEED_OWNER = object()
# Warmed (device_index, dtype) signatures so load-time / pre-capture warmup compiles once.
_warmed_lora_dropout_sigs: set[tuple[int, torch.dtype]] = set()
# Active RecomputeScope provider registered by L4 (halo.models.gradient_checkpointing) so L3 stays layer-clean.
_recompute_scope_provider: Callable[[], Any | None] | None = None


def register_recompute_scope_provider(provider: Callable[[], Any | None]) -> None:
    """Register the L4 callback returning the active ``RecomputeScope`` (or ``None`` outside checkpointing)."""
    global _recompute_scope_provider
    _recompute_scope_provider = provider


def _device_key(device: torch.device) -> tuple[str, int]:
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return ("cuda", int(idx))
    return (device.type, -1 if device.index is None else int(device.index))


def _active_initial_seed(device: torch.device) -> int:
    if device.type == "cuda":
        with torch.cuda.device(device):
            return int(torch.cuda.initial_seed())
    return int(torch.initial_seed())


def _is_stream_capturing(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _draw_initial_seed_tensor(device: torch.device) -> torch.Tensor:
    return torch.randint(1, 2**31 - 1, (1,), dtype=torch.int32, device=device)


def _get_lora_dropout_seed_counter(device: torch.device) -> torch.Tensor:
    key = _device_key(device)
    counter = _lora_dropout_seed_counters.get(key)
    origin_seed = _active_initial_seed(device)
    if counter is None:
        counter = _draw_initial_seed_tensor(device)
        _lora_dropout_seed_counters[key] = counter
        _lora_dropout_seed_origins[key] = origin_seed
    elif _lora_dropout_seed_origins.get(key) != origin_seed and not _is_stream_capturing(device):
        # Reseed in place when PyTorch's generator seed changed outside capture, preserving the static GPU address.
        counter.copy_(_draw_initial_seed_tensor(device))
        _lora_dropout_seed_origins[key] = origin_seed
    return counter


def reset_lora_dropout_seed_counter(device: torch.device, value: int | None = None) -> torch.Tensor:
    """Reset the per-device LoRA dropout Philox epoch counter in place (preserving its device address).
    When ``value`` is ``None``, re-draws the seed from PyTorch's active generator on ``device``."""
    key = _device_key(device)
    counter = _lora_dropout_seed_counters.get(key)
    if value is None:
        fresh = _draw_initial_seed_tensor(device)
        if counter is None:
            counter = fresh
            _lora_dropout_seed_counters[key] = counter
        else:
            counter.copy_(fresh)
    elif counter is None:
        counter = torch.tensor([int(value)], dtype=torch.int32, device=device)
        _lora_dropout_seed_counters[key] = counter
    else:
        counter.fill_(int(value))
    _lora_dropout_seed_origins[key] = _active_initial_seed(device)
    return counter


def lora_dropout_rng_state() -> dict[str, int]:
    """Snapshot every live per-device LoRA dropout Philox counter as plain ``{device_key: int}`` for checkpointing."""
    return {
        f"{dev_type}:{idx}": int(counter.item()) for (dev_type, idx), counter in _lora_dropout_seed_counters.items()
    }


def load_lora_dropout_rng_state(state: Mapping[str, int] | None) -> None:
    """Restore per-device LoRA dropout Philox counters in place after checkpoint RNG restore so resumed runs continue
    the exact uninterrupted dropout mask stream without reseeding."""
    if not state:
        return
    cuda_ok = torch.cuda.is_available()
    cuda_count = torch.cuda.device_count() if cuda_ok else 0
    for raw_key, raw_value in state.items():
        if not isinstance(raw_key, str) or ":" not in raw_key:
            continue
        dev_type, idx_str = raw_key.rsplit(":", 1)
        try:
            idx = int(idx_str)
            value = int(raw_value)
        except (TypeError, ValueError):
            continue
        if dev_type == "cuda":
            if not cuda_ok or not (0 <= idx < cuda_count):
                continue
            device = torch.device("cuda", idx)
        elif dev_type == "cpu":
            device = torch.device("cpu")
        else:
            continue
        reset_lora_dropout_seed_counter(device, value)


@contextlib.contextmanager
def preserve_lora_dropout_seed_counter(device: torch.device) -> Iterator[None]:
    """Snapshot and restore the per-device Philox LoRA dropout seed counter on the active stream around CUDA Graph
    side-stream warmup so warmup passes never shift dropout masks relative to seeded eager execution."""
    counter = _get_lora_dropout_seed_counter(device)
    saved = counter.clone()
    try:
        yield
    finally:
        counter.copy_(saved)


def _is_checkpoint_or_offload_hook_active() -> bool:
    hooks = torch._C._autograd._top_saved_tensors_default_hooks(True)
    if hooks is None:
        return False
    return getattr(hooks[0], "__module__", "") in ("torch.utils.checkpoint", "torch.autograd.graph")


def resolve_lora_dropout_seed(
    device: torch.device,
    *,
    use_dropout: bool,
    grad_enabled: bool = True,
) -> tuple[torch.Tensor | None, bool, dict | None]:
    """Return ``(seed_source, advance_counter, scope_slot)`` for one fused LoRA forward pass.

    - Inside an active :class:`~halo.models.gradient_checkpointing.RecomputeScope` (used by CUDA Graph capture and
      scoped gradient checkpointing): pass 1 snapshots the per-device counter into ``scope_slot["seed_snap"]`` and
      advances the counter after the dropout kernel; pass 2 (backward recompute) replays that exact 4-byte tensor with
      ``advance_counter=False``, giving bit-exact forward == recompute == backward masks inside captured graphs.
    - Outside ``RecomputeScope`` inside an unscoped checkpoint (or on CPU): draws from PyTorch's RNG so
      ``preserve_rng_state=True`` reproduces the exact mask on recompute.
    - Outside any checkpoint on CUDA: reads and advances the per-device GPU counter (capture-safe, zero host sync).
    """
    if not use_dropout:
        return None, False, None

    scope = _recompute_scope_provider() if _recompute_scope_provider is not None else None
    if scope is not None:
        slot = scope.slot(_LORA_DROPOUT_SEED_OWNER, "seed")
        if scope.is_recompute:
            seed_snap = slot.get("seed_snap")
            if seed_snap is None:
                raise RuntimeError(
                    "Fused LoRA dropout checkpoint recompute missed its pass-1 seed snapshot; the recompute path "
                    "diverged from forward."
                )
            return seed_snap, False, None
        return _get_lora_dropout_seed_counter(device), True, slot

    in_unscoped_checkpoint = (
        _is_checkpoint_or_offload_hook_active() or torch._C._current_graph_task_id() != -1 or not grad_enabled
    )
    if device.type != "cuda" or in_unscoped_checkpoint:
        seed = torch.randint(1, 2**31 - 1, (1,), dtype=torch.int32, device=device)
        return seed, False, None
    return _get_lora_dropout_seed_counter(device), True, None


def resolve_multibranch_lora_dropout_seeds(
    device: torch.device,
    n_branches: int,
    *,
    use_dropout: bool,
    grad_enabled: bool = True,
) -> tuple[tuple[torch.Tensor, ...], bool, bool, tuple[dict, ...] | None]:
    """Resolve ``n_branches`` Philox seeds matching ``n_branches`` sequential :func:`resolve_lora_dropout_seed` calls.

    Returns ``(seed_sources, from_base_seed, advance_counter, scope_slots)``. When ``from_base_seed`` is True,
    ``seed_sources`` has length 1 (the per-device counter) and branch ``i`` uses ``base_seed + i`` before advancing the
    counter by ``n_branches``; otherwise ``seed_sources`` holds one int32[1] seed tensor per branch.
    """
    if n_branches not in (2, 3):
        raise ValueError(f"Multi-branch Philox dropout supports 2 or 3 branches, got {n_branches}.")
    if not use_dropout:
        return (), False, False, None

    scope = _recompute_scope_provider() if _recompute_scope_provider is not None else None
    if scope is not None:
        slots = tuple(scope.slot(_LORA_DROPOUT_SEED_OWNER, "seed") for _ in range(n_branches))
        if scope.is_recompute:
            snaps = tuple(slot.get("seed_snap") for slot in slots)
            if any(snap is None for snap in snaps):
                raise RuntimeError(
                    "Multi-branch fused LoRA dropout checkpoint recompute missed its pass-1 seed snapshot; the "
                    "recompute path diverged from forward."
                )
            return snaps, False, False, None  # type: ignore[return-value]
        return (_get_lora_dropout_seed_counter(device),), True, True, slots

    in_unscoped_checkpoint = (
        _is_checkpoint_or_offload_hook_active() or torch._C._current_graph_task_id() != -1 or not grad_enabled
    )
    if device.type != "cuda" or in_unscoped_checkpoint:
        seeds = tuple(torch.randint(1, 2**31 - 1, (1,), dtype=torch.int32, device=device) for _ in range(n_branches))
        return seeds, False, False, None
    return (_get_lora_dropout_seed_counter(device),), True, True, None


def supports_philox_lora_dropout(
    x_2d: torch.Tensor,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    *,
    lora_dtype: torch.dtype,
    base_dtype: torch.dtype,
) -> bool:
    """Whether a single vanilla LoRA projection qualifies for stateless Philox4x32-7 dropout."""
    if not fused_lora_dropout_enabled():
        return False
    if lora_dtype not in _SUPPORTED_DTYPES or base_dtype not in _SUPPORTED_DTYPES:
        return False
    if lora_a_weight.ndim != 2 or lora_b_weight.ndim != 2 or int(lora_a_weight.shape[0]) < 1:
        return False
    if x_2d.is_cuda:
        return _HAS_TRITON and lora_a_weight.is_cuda and lora_b_weight.is_cuda
    return not lora_a_weight.is_cuda and not lora_b_weight.is_cuda


def dropout_inv_keep(p: float) -> tuple[float, float]:
    """Return ``(p_clamped, 1 / (1 - p))`` for LoRA dropout scaling."""
    if p <= 0.0:
        return 0.0, 1.0
    if p >= 1.0:
        return 1.0, 0.0
    return float(p), float(1.0 / (1.0 - p))


_dropout_inv_keep = dropout_inv_keep


def _cpu_philox_u01(seed: int, n_elems: int, device: torch.device) -> torch.Tensor:
    """Pure-PyTorch Philox4x32-7 matching the 4-chunk ``tl.rand4x(..., n_rounds=7)`` kernel bit-for-bit."""
    if n_elems == 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    mask32 = 0xFFFFFFFF
    n_groups = (n_elems + _PHILOX_GROUP - 1) // _PHILOX_GROUP
    n_q = n_groups * _PHILOX_CHUNK
    c0 = torch.arange(n_q, dtype=torch.int64, device=device) & mask32
    c1 = torch.zeros_like(c0)
    c2 = torch.zeros_like(c0)
    c3 = torch.zeros_like(c0)
    # Match Triton's philox(seed_i32, ...): sign-extend int32 seed to uint64 before splitting (k0, k1).
    seed_i32 = ((int(seed) + 0x80000000) & mask32) - 0x80000000
    seed_u64 = seed_i32 & 0xFFFFFFFFFFFFFFFF
    k0 = seed_u64 & mask32
    k1 = (seed_u64 >> 32) & mask32
    mul0 = 0xD2511F53
    mul1 = 0xCD9E8D57
    bump0 = 0x9E3779B9
    bump1 = 0xBB67AE85
    for _ in range(_PHILOX_ROUNDS):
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
        lanes.append((nonneg.to(torch.float32) * 4.6566127342e-10).view(n_groups, _PHILOX_CHUNK))
    return torch.stack(lanes, dim=1).reshape(-1)[:n_elems]


def cpu_philox_mask(seed: int, m_rows: int, k_dim: int, p: float, device: torch.device) -> torch.Tensor:
    """Pure-PyTorch 4-chunk Philox4x32-7 keep/scale mask matching ``philox_dropout_keep4x`` bit-for-bit."""
    p_val, inv_keep = dropout_inv_keep(p)
    if p_val <= 0.0:
        return torch.ones((m_rows, k_dim), dtype=torch.float32, device=device)
    if p_val >= 1.0:
        return torch.zeros((m_rows, k_dim), dtype=torch.float32, device=device)
    u = _cpu_philox_u01(seed, m_rows * k_dim, device).view(m_rows, k_dim)
    return torch.where(u >= p_val, torch.full_like(u, inv_keep), torch.zeros_like(u))


_cpu_philox_mask = cpu_philox_mask


if _HAS_TRITON:

    @triton.jit
    def philox_dropout_keep4x(seed_i32, q_id64, p):
        """Stateless 4-way Philox keep predicates from one 7-round ``tl.rand4x`` call."""
        off32 = (q_id64 & 0xFFFFFFFF).to(tl.int32)
        hi32 = ((q_id64 >> 32) & 0xFFFFFFFF).to(tl.int32)
        # Signed int32 form of 0x9E3779B9 (-1640531527) avoids Triton 3.6 int32 literal range overflow.
        u0, u1, u2, u3 = tl.rand4x(seed_i32 ^ (hi32 * -1640531527), off32, n_rounds=7)
        return u0 >= p, u1 >= p, u2 >= p, u3 >= p

    _philox_dropout_keep4x = philox_dropout_keep4x

    @triton.jit(do_not_specialize=["numel"])
    def _philox_dropout_fwd_kernel(
        x_ptr,
        y_ptr,
        seed_src_ptr,
        seed_snap_ptr,
        numel,
        p,
        ik,
        SAVE_SEED_SNAP: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
        CHUNK: tl.constexpr,
        ALIGNED_N8: tl.constexpr = False,
    ):
        """Apply 4-chunk 7-round Philox dropout to ``x`` and emit ``y`` in ``lora_dtype``."""
        pid = tl.program_id(0).to(tl.int64)
        base_seed = tl.load(seed_src_ptr).to(tl.int32)
        if SAVE_SEED_SNAP:  # noqa: SIM102
            if pid == 0:
                tl.store(seed_snap_ptr, base_seed)

        numel_i64 = tl.multiple_of(numel.to(tl.int64), 8) if ALIGNED_N8 else numel.to(tl.int64)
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

        x0 = tl.load(x_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + offs3, mask=m3, other=0.0).to(tl.float32)

        k0, k1, k2, k3 = _philox_dropout_keep4x(base_seed, q_id, p)
        out_ty = y_ptr.dtype.element_ty
        tl.store(y_ptr + offs0, tl.where(k0, x0 * ik, 0.0).to(out_ty), mask=m0)
        tl.store(y_ptr + offs1, tl.where(k1, x1 * ik, 0.0).to(out_ty), mask=m1)
        tl.store(y_ptr + offs2, tl.where(k2, x2 * ik, 0.0).to(out_ty), mask=m2)
        tl.store(y_ptr + offs3, tl.where(k3, x3 * ik, 0.0).to(out_ty), mask=m3)

    @triton.jit(do_not_specialize=["numel"])
    def _philox_dropout_multibranch_fwd_kernel(
        x_ptr,
        y0_ptr,
        y1_ptr,
        y2_ptr,
        seed0_ptr,
        seed1_ptr,
        seed2_ptr,
        snap0_ptr,
        snap1_ptr,
        snap2_ptr,
        numel,
        p,
        ik,
        N_BRANCHES: tl.constexpr,
        FROM_BASE_SEED: tl.constexpr,
        SAVE_SEED_SNAPS: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
        CHUNK: tl.constexpr,
        ALIGNED_N8: tl.constexpr = False,
    ):
        """Read ``x`` once and emit 2 or 3 independent Philox4x32-7 dropped tensors (bit-exact to sequential calls)."""
        pid = tl.program_id(0).to(tl.int64)
        if FROM_BASE_SEED:
            base_seed = tl.load(seed0_ptr).to(tl.int32)
            s0 = base_seed
            s1 = base_seed + 1
            s2 = base_seed + 2
            if SAVE_SEED_SNAPS:  # noqa: SIM102
                if pid == 0:
                    tl.store(snap0_ptr, s0)
                    tl.store(snap1_ptr, s1)
                    if N_BRANCHES == 3:
                        tl.store(snap2_ptr, s2)
        else:
            s0 = tl.load(seed0_ptr).to(tl.int32)
            s1 = tl.load(seed1_ptr).to(tl.int32)
            s2 = tl.load(seed2_ptr).to(tl.int32) if N_BRANCHES == 3 else s0

        numel_i64 = tl.multiple_of(numel.to(tl.int64), 8) if ALIGNED_N8 else numel.to(tl.int64)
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

        out_ty = y0_ptr.dtype.element_ty
        zero = tl.zeros((1, 1), dtype=out_ty)
        v0 = (tl.load(x_ptr + offs0, mask=m0, other=0.0).to(tl.float32) * ik).to(out_ty)
        v1 = (tl.load(x_ptr + offs1, mask=m1, other=0.0).to(tl.float32) * ik).to(out_ty)
        v2 = (tl.load(x_ptr + offs2, mask=m2, other=0.0).to(tl.float32) * ik).to(out_ty)
        v3 = (tl.load(x_ptr + offs3, mask=m3, other=0.0).to(tl.float32) * ik).to(out_ty)

        k0, k1, k2, k3 = _philox_dropout_keep4x(s0, q_id, p)
        tl.store(y0_ptr + offs0, tl.where(k0, v0, zero), mask=m0)
        tl.store(y0_ptr + offs1, tl.where(k1, v1, zero), mask=m1)
        tl.store(y0_ptr + offs2, tl.where(k2, v2, zero), mask=m2)
        tl.store(y0_ptr + offs3, tl.where(k3, v3, zero), mask=m3)

        k0, k1, k2, k3 = _philox_dropout_keep4x(s1, q_id, p)
        tl.store(y1_ptr + offs0, tl.where(k0, v0, zero), mask=m0)
        tl.store(y1_ptr + offs1, tl.where(k1, v1, zero), mask=m1)
        tl.store(y1_ptr + offs2, tl.where(k2, v2, zero), mask=m2)
        tl.store(y1_ptr + offs3, tl.where(k3, v3, zero), mask=m3)

        if N_BRANCHES == 3:
            k0, k1, k2, k3 = _philox_dropout_keep4x(s2, q_id, p)
            tl.store(y2_ptr + offs0, tl.where(k0, v0, zero), mask=m0)
            tl.store(y2_ptr + offs1, tl.where(k1, v1, zero), mask=m1)
            tl.store(y2_ptr + offs2, tl.where(k2, v2, zero), mask=m2)
            tl.store(y2_ptr + offs3, tl.where(k3, v3, zero), mask=m3)

    @triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row"])
    def _lazy_norm_philox_dropout_multibranch_bwd_kernel(
        q_ptr,
        s_ptr,
        rstd_ptr,
        weight_ptr,
        y0_ptr,
        y1_ptr,
        y2_ptr,
        seed0_ptr,
        seed1_ptr,
        seed2_ptr,
        n_rows,
        width,
        groups_per_row,
        p,
        ik,
        N_BRANCHES: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        CHUNK: tl.constexpr,
    ):
        """Read COAT FP8 norm input ``(q, s)`` + ``rstd`` + ``weight`` once in registers and emit 2 or 3 dropped
        buffers directly without materializing BF16 normalized activations in HBM. Requires ``width % (4 * CHUNK) == 0``."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g256 = tl.program_id(1).to(tl.int64)
        n_rows_i64 = n_rows.to(tl.int64)
        width_i64 = width.to(tl.int64)
        groups_i64 = groups_per_row.to(tl.int64)
        g256_per_row = width_i64 // (4 * CHUNK)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < n_rows_i64
        c_offs = tl.arange(0, CHUNK).to(tl.int64)
        q_id = (m_offs[:, None] * g256_per_row + pid_g256) * CHUNK + c_offs[None, :]

        rstd = tl.load(rstd_ptr + m_offs, mask=m_mask, other=0.0)
        row_x_base = m_offs[:, None] * width_i64
        row_s_base = m_offs[:, None] * groups_i64
        col_base = pid_g256 * (4 * CHUNK) + c_offs

        col0 = col_base
        col1 = col_base + CHUNK
        col2 = col_base + 2 * CHUNK
        col3 = col_base + 3 * CHUNK

        out_ty = y0_ptr.dtype.element_ty
        zero = tl.zeros((1, 1), dtype=out_ty)

        w0 = tl.load(weight_ptr + col0).to(tl.float32)
        q0 = tl.load(q_ptr + row_x_base + col0[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        sc0 = tl.load(s_ptr + row_s_base + (col0 // GROUP_SIZE)[None, :], mask=m_mask[:, None], other=0.0)
        x0 = (q0 * sc0).to(tl.bfloat16).to(tl.float32)
        v0 = (((x0 * rstd[:, None]) * (1.0 + w0[None, :])).to(tl.bfloat16).to(tl.float32) * ik).to(out_ty)

        w1 = tl.load(weight_ptr + col1).to(tl.float32)
        q1 = tl.load(q_ptr + row_x_base + col1[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        sc1 = tl.load(s_ptr + row_s_base + (col1 // GROUP_SIZE)[None, :], mask=m_mask[:, None], other=0.0)
        x1 = (q1 * sc1).to(tl.bfloat16).to(tl.float32)
        v1 = (((x1 * rstd[:, None]) * (1.0 + w1[None, :])).to(tl.bfloat16).to(tl.float32) * ik).to(out_ty)

        w2 = tl.load(weight_ptr + col2).to(tl.float32)
        q2 = tl.load(q_ptr + row_x_base + col2[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        sc2 = tl.load(s_ptr + row_s_base + (col2 // GROUP_SIZE)[None, :], mask=m_mask[:, None], other=0.0)
        x2 = (q2 * sc2).to(tl.bfloat16).to(tl.float32)
        v2 = (((x2 * rstd[:, None]) * (1.0 + w2[None, :])).to(tl.bfloat16).to(tl.float32) * ik).to(out_ty)

        w3 = tl.load(weight_ptr + col3).to(tl.float32)
        q3 = tl.load(q_ptr + row_x_base + col3[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        sc3 = tl.load(s_ptr + row_s_base + (col3 // GROUP_SIZE)[None, :], mask=m_mask[:, None], other=0.0)
        x3 = (q3 * sc3).to(tl.bfloat16).to(tl.float32)
        v3 = (((x3 * rstd[:, None]) * (1.0 + w3[None, :])).to(tl.bfloat16).to(tl.float32) * ik).to(out_ty)

        s0 = tl.load(seed0_ptr).to(tl.int32)
        k0, k1, k2, k3 = _philox_dropout_keep4x(s0, q_id, p)
        tl.store(y0_ptr + row_x_base + col0[None, :], tl.where(k0, v0, zero), mask=m_mask[:, None])
        tl.store(y0_ptr + row_x_base + col1[None, :], tl.where(k1, v1, zero), mask=m_mask[:, None])
        tl.store(y0_ptr + row_x_base + col2[None, :], tl.where(k2, v2, zero), mask=m_mask[:, None])
        tl.store(y0_ptr + row_x_base + col3[None, :], tl.where(k3, v3, zero), mask=m_mask[:, None])

        s1 = tl.load(seed1_ptr).to(tl.int32)
        k0, k1, k2, k3 = _philox_dropout_keep4x(s1, q_id, p)
        tl.store(y1_ptr + row_x_base + col0[None, :], tl.where(k0, v0, zero), mask=m_mask[:, None])
        tl.store(y1_ptr + row_x_base + col1[None, :], tl.where(k1, v1, zero), mask=m_mask[:, None])
        tl.store(y1_ptr + row_x_base + col2[None, :], tl.where(k2, v2, zero), mask=m_mask[:, None])
        tl.store(y1_ptr + row_x_base + col3[None, :], tl.where(k3, v3, zero), mask=m_mask[:, None])

        if N_BRANCHES == 3:
            s2 = tl.load(seed2_ptr).to(tl.int32)
            k0, k1, k2, k3 = _philox_dropout_keep4x(s2, q_id, p)
            tl.store(y2_ptr + row_x_base + col0[None, :], tl.where(k0, v0, zero), mask=m_mask[:, None])
            tl.store(y2_ptr + row_x_base + col1[None, :], tl.where(k1, v1, zero), mask=m_mask[:, None])
            tl.store(y2_ptr + row_x_base + col2[None, :], tl.where(k2, v2, zero), mask=m_mask[:, None])
            tl.store(y2_ptr + row_x_base + col3[None, :], tl.where(k3, v3, zero), mask=m_mask[:, None])

    @triton.jit(do_not_specialize=["numel"])
    def _philox_dropout_bwd_dx_add_kernel(
        dx_out_ptr,
        d_drop_ptr,
        seed_snap_ptr,
        numel,
        p,
        ik,
        GROUPS_PER_CTA: tl.constexpr,
        CHUNK: tl.constexpr,
        ALIGNED_N8: tl.constexpr = False,
    ):
        """1D fallback in-place ``dx_out += philox_mask(seed_snap) * d_drop`` for arbitrary hidden widths."""
        pid = tl.program_id(0).to(tl.int64)
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)
        numel_i64 = tl.multiple_of(numel.to(tl.int64), 8) if ALIGNED_N8 else numel.to(tl.int64)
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

        acc0 = tl.load(dx_out_ptr + offs0, mask=m0, other=0.0).to(tl.float32)
        acc1 = tl.load(dx_out_ptr + offs1, mask=m1, other=0.0).to(tl.float32)
        acc2 = tl.load(dx_out_ptr + offs2, mask=m2, other=0.0).to(tl.float32)
        acc3 = tl.load(dx_out_ptr + offs3, mask=m3, other=0.0).to(tl.float32)

        k0, k1, k2, k3 = _philox_dropout_keep4x(base_seed, q_id, p)
        acc0 += tl.where(k0, tl.load(d_drop_ptr + offs0, mask=m0, other=0.0).to(tl.float32) * ik, 0.0)
        acc1 += tl.where(k1, tl.load(d_drop_ptr + offs1, mask=m1, other=0.0).to(tl.float32) * ik, 0.0)
        acc2 += tl.where(k2, tl.load(d_drop_ptr + offs2, mask=m2, other=0.0).to(tl.float32) * ik, 0.0)
        acc3 += tl.where(k3, tl.load(d_drop_ptr + offs3, mask=m3, other=0.0).to(tl.float32) * ik, 0.0)

        out_ty = dx_out_ptr.dtype.element_ty
        tl.store(dx_out_ptr + offs0, acc0.to(out_ty), mask=m0)
        tl.store(dx_out_ptr + offs1, acc1.to(out_ty), mask=m1)
        tl.store(dx_out_ptr + offs2, acc2.to(out_ty), mask=m2)
        tl.store(dx_out_ptr + offs3, acc3.to(out_ty), mask=m3)

    @triton.jit(do_not_specialize=["m_rows", "k_dim", "r_dim"])
    def _philox_dropout_bwd_dx_fused_gemm_kernel(
        dx_out_ptr,
        dh_ptr,
        wa_ptr,
        seed_snap_ptr,
        m_rows,
        k_dim,
        r_dim,
        p,
        ik,
        BLOCK_M: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_R: tl.constexpr,
        ALIGNED_K8: tl.constexpr = False,
        ALIGNED_R8: tl.constexpr = False,
    ):
        """Fused Tensor Core ``dx_out += philox_mask(seed_snap) * (dH @ W_A)`` with zero intermediate ``[M, K]``
        buffer. Requires ``k_dim % (4 * CHUNK) == 0``."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)

        m_rows_i64 = m_rows.to(tl.int64)
        k_dim_i64 = tl.multiple_of(k_dim.to(tl.int64), 8) if ALIGNED_K8 else k_dim.to(tl.int64)
        r_dim_i64 = tl.multiple_of(r_dim.to(tl.int64), 8) if ALIGNED_R8 else r_dim.to(tl.int64)
        k_groups = k_dim_i64 // (4 * CHUNK)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < m_rows_i64
        c_offs = tl.arange(0, CHUNK).to(tl.int64)
        q_id = (m_offs[:, None] * k_groups + pid_g) * CHUNK + c_offs[None, :]

        k_base = pid_g * (4 * CHUNK) + c_offs
        k0 = k_base
        k1 = k_base + CHUNK
        k2 = k_base + 2 * CHUNK
        k3 = k_base + 3 * CHUNK

        p0 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p1 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p2 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p3 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        for r_start in range(0, r_dim, BLOCK_R):
            r_offs = (r_start + tl.arange(0, BLOCK_R)).to(tl.int64)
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

        keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed, q_id, p)
        row_base = m_offs[:, None] * k_dim_i64
        dx0 = row_base + k0[None, :]
        dx1 = row_base + k1[None, :]
        dx2 = row_base + k2[None, :]
        dx3 = row_base + k3[None, :]

        acc0 = tl.load(dx_out_ptr + dx0, mask=m_mask[:, None], other=0.0).to(tl.float32) + tl.where(
            keep0, p0 * ik, 0.0
        )
        acc1 = tl.load(dx_out_ptr + dx1, mask=m_mask[:, None], other=0.0).to(tl.float32) + tl.where(
            keep1, p1 * ik, 0.0
        )
        acc2 = tl.load(dx_out_ptr + dx2, mask=m_mask[:, None], other=0.0).to(tl.float32) + tl.where(
            keep2, p2 * ik, 0.0
        )
        acc3 = tl.load(dx_out_ptr + dx3, mask=m_mask[:, None], other=0.0).to(tl.float32) + tl.where(
            keep3, p3 * ik, 0.0
        )
        out_ty = dx_out_ptr.dtype.element_ty
        tl.store(dx_out_ptr + dx0, acc0.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx1, acc1.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx2, acc2.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx3, acc3.to(out_ty), mask=m_mask[:, None])
else:
    philox_dropout_keep4x = None
    _philox_dropout_keep4x = None


def philox_dropout_fwd(
    x_2d: torch.Tensor,
    dropout_p: float,
    *,
    out_dtype: torch.dtype,
    seed_source: torch.Tensor,
    save_seed_snap: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply stateless Philox4x32-7 dropout to 2D ``x_2d`` and return ``(x_dropped, seed_snap)``."""
    x_c = x_2d.contiguous()
    m_rows, k_dim = int(x_c.shape[0]), int(x_c.shape[1])
    numel = m_rows * k_dim
    p_val, inv_keep = _dropout_inv_keep(dropout_p)

    if x_c.is_cuda and _HAS_TRITON:
        y = torch.empty((m_rows, k_dim), device=x_c.device, dtype=out_dtype)
        seed_snap = torch.empty((1,), dtype=torch.int32, device=x_c.device) if save_seed_snap else seed_source
        if numel == 0:
            if save_seed_snap:
                seed_snap.copy_(seed_source)
            return y, seed_snap
        grid = (math.ceil(numel / _PHILOX_CTA_ELEMS),)
        aligned_n8 = (
            x_c.element_size() in (2, 4)
            and y.element_size() in (2, 4)
            and x_c.data_ptr() % 16 == 0
            and y.data_ptr() % 16 == 0
            and numel % 8 == 0
            and numel < (1 << 31)
        )
        _philox_dropout_fwd_kernel[grid](
            x_c,
            y,
            seed_source,
            seed_snap,
            numel,
            p_val,
            inv_keep,
            SAVE_SEED_SNAP=save_seed_snap,
            GROUPS_PER_CTA=_PHILOX_GROUPS_PER_CTA,
            CHUNK=_PHILOX_CHUNK,
            ALIGNED_N8=aligned_n8,
            num_warps=4,
        )
        return y, seed_snap

    seed_snap = seed_source.clone() if save_seed_snap else seed_source
    mask = _cpu_philox_mask(int(seed_snap.item()), m_rows, k_dim, p_val, x_c.device)
    y = (x_c.float() * mask).to(out_dtype)
    return y, seed_snap


def philox_dropout_lora_a_fwd(
    x_2d: torch.Tensor,
    lora_a_weight: torch.Tensor,
    dropout_p: float,
    *,
    lora_dtype: torch.dtype,
    grad_enabled: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``h = philox_dropout(x_2d, p) @ lora_a_weight.T``, recording ``seed_snap`` in any active
    :class:`~halo.models.gradient_checkpointing.RecomputeScope` and advancing the device counter after dropout."""
    seed_src, advance_counter, scope_slot = resolve_lora_dropout_seed(
        x_2d.device, use_dropout=dropout_p > 0.0, grad_enabled=grad_enabled
    )
    assert seed_src is not None
    x_drop, seed_snap = philox_dropout_fwd(
        x_2d,
        dropout_p,
        out_dtype=lora_dtype,
        seed_source=seed_src,
        save_seed_snap=advance_counter,
    )
    if scope_slot is not None:
        scope_slot["seed_snap"] = seed_snap
    w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
    h = torch.mm(x_drop, w_a.t())
    # Serialized on the active stream strictly after philox_dropout_fwd read seed_src.
    if advance_counter:
        seed_src.add_(1)
    return h, seed_snap


def philox_dropout_lora_bwd_da(
    grad_h: torch.Tensor,
    x_2d: torch.Tensor,
    dropout_p: float,
    *,
    lora_dtype: torch.dtype,
    lora_a_dtype: torch.dtype,
    seed_snap: torch.Tensor,
) -> torch.Tensor:
    """Compute ``dW_A = grad_h.T @ philox_dropout(x_2d, p, seed_snap)`` without retaining forward dropout masks."""
    x_drop, _ = philox_dropout_fwd(
        x_2d,
        dropout_p,
        out_dtype=lora_dtype,
        seed_source=seed_snap,
        save_seed_snap=False,
    )
    g_h = grad_h if grad_h.dtype == lora_dtype else grad_h.to(lora_dtype)
    grad_w_a = torch.mm(g_h.t(), x_drop)
    if grad_w_a.dtype != lora_a_dtype:
        grad_w_a = grad_w_a.to(lora_a_dtype)
    return grad_w_a


def philox_dropout_multibranch_fwd(
    x_2d: torch.Tensor,
    dropout_p: float,
    *,
    n_branches: int,
    out_dtype: torch.dtype,
    seed_sources: tuple[torch.Tensor, ...],
    from_base_seed: bool,
    save_seed_snaps: bool = False,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Apply stateless Philox4x32-7 dropout to ``x_2d`` once and emit ``n_branches`` (2 or 3) dropped tensors."""
    if n_branches not in (2, 3):
        raise ValueError(f"Multi-branch Philox dropout supports 2 or 3 branches, got {n_branches}.")
    x_c = x_2d.contiguous()
    m_rows, k_dim = int(x_c.shape[0]), int(x_c.shape[1])
    numel = m_rows * k_dim
    p_val, inv_keep = _dropout_inv_keep(dropout_p)

    if x_c.is_cuda and _HAS_TRITON:
        ys = tuple(torch.empty((m_rows, k_dim), device=x_c.device, dtype=out_dtype) for _ in range(n_branches))
        if save_seed_snaps:
            snaps = tuple(torch.empty((1,), dtype=torch.int32, device=x_c.device) for _ in range(n_branches))
        elif from_base_seed:
            base = seed_sources[0]
            snaps = tuple(base + i for i in range(n_branches))
        else:
            snaps = seed_sources
        if numel == 0:
            if save_seed_snaps:
                base = seed_sources[0]
                for i in range(n_branches):
                    snaps[i].copy_(base + i)
            return ys, snaps
        seed0 = seed_sources[0]
        seed1 = seed0 if from_base_seed else seed_sources[1]
        seed2 = seed0 if from_base_seed else (seed_sources[2] if n_branches == 3 else seed1)
        snap0 = snaps[0]
        snap1 = snaps[1]
        snap2 = snaps[2] if n_branches == 3 else snap1
        y2 = ys[2] if n_branches == 3 else ys[1]
        aligned_n8 = (
            x_c.element_size() in (2, 4)
            and ys[0].element_size() in (2, 4)
            and x_c.data_ptr() % 16 == 0
            and all(y.data_ptr() % 16 == 0 for y in ys)
            and numel % 8 == 0
            and numel < (1 << 31)
        )
        grid = (math.ceil(numel / _PHILOX_MULTIBRANCH_CTA_ELEMS),)
        _philox_dropout_multibranch_fwd_kernel[grid](
            x_c,
            ys[0],
            ys[1],
            y2,
            seed0,
            seed1,
            seed2,
            snap0,
            snap1,
            snap2,
            numel,
            p_val,
            inv_keep,
            N_BRANCHES=n_branches,
            FROM_BASE_SEED=from_base_seed,
            SAVE_SEED_SNAPS=save_seed_snaps,
            GROUPS_PER_CTA=_PHILOX_MULTIBRANCH_GROUPS_PER_CTA,
            CHUNK=_PHILOX_CHUNK,
            ALIGNED_N8=aligned_n8,
            num_warps=4,
        )
        return ys, snaps

    if from_base_seed:
        base_int = int(seed_sources[0].item())
        snaps = tuple(
            torch.tensor(
                [((base_int + i + 0x80000000) & 0xFFFFFFFF) - 0x80000000], dtype=torch.int32, device=x_c.device
            )
            for i in range(n_branches)
        )
    else:
        snaps = tuple(s.clone() if save_seed_snaps else s for s in seed_sources)
    x_f32 = x_c.float()
    ys = tuple(
        (x_f32 * _cpu_philox_mask(int(snap.item()), m_rows, k_dim, p_val, x_c.device)).to(out_dtype) for snap in snaps
    )
    return ys, snaps


def philox_dropout_multibranch_lora_a_fwd(
    x_2d: torch.Tensor,
    lora_a_weights: tuple[torch.Tensor, ...],
    dropout_p: float,
    *,
    lora_dtype: torch.dtype,
    grad_enabled: bool = True,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Compute ``h_i = philox_dropout(x_2d, p, seed_i) @ w_a_i.T`` for 2 or 3 sibling projections with a single HBM
    read of ``x_2d``, recording per-branch ``seed_snap`` tensors into any active ``RecomputeScope``."""
    n_branches = len(lora_a_weights)
    seed_sources, from_base_seed, advance_counter, scope_slots = resolve_multibranch_lora_dropout_seeds(
        x_2d.device, n_branches, use_dropout=dropout_p > 0.0, grad_enabled=grad_enabled
    )
    x_drops, seed_snaps = philox_dropout_multibranch_fwd(
        x_2d,
        dropout_p,
        n_branches=n_branches,
        out_dtype=lora_dtype,
        seed_sources=seed_sources,
        from_base_seed=from_base_seed,
        save_seed_snaps=advance_counter,
    )
    if scope_slots is not None:
        for slot, snap in zip(scope_slots, seed_snaps, strict=True):
            slot["seed_snap"] = snap
    hs: list[torch.Tensor] = []
    for x_drop, w_a_raw in zip(x_drops, lora_a_weights, strict=True):
        w_a = w_a_raw if w_a_raw.dtype == lora_dtype else w_a_raw.to(lora_dtype)
        hs.append(torch.mm(x_drop, w_a.t()))
    if advance_counter:
        seed_sources[0].add_(n_branches)
    return tuple(hs), seed_snaps


def philox_dropout_multibranch_lora_bwd_da(
    grad_hs: tuple[torch.Tensor | None, ...],
    x_2d: torch.Tensor,
    dropout_p: float,
    *,
    lora_dtype: torch.dtype,
    lora_a_dtypes: tuple[torch.dtype, ...],
    seed_snaps: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Compute multi-branch ``dW_A_i = grad_h_i.T @ philox_dropout(x_2d, p, seed_snap_i)`` with one HBM read of ``x_2d``."""
    n_branches = len(grad_hs)
    active_indices = [i for i, g in enumerate(grad_hs) if g is not None]
    if not active_indices:
        return (None,) * n_branches
    if len(active_indices) == 1:
        idx = active_indices[0]
        g_h = grad_hs[idx]
        assert g_h is not None
        out: list[torch.Tensor | None] = [None] * n_branches
        out[idx] = philox_dropout_lora_bwd_da(
            g_h,
            x_2d,
            dropout_p,
            lora_dtype=lora_dtype,
            lora_a_dtype=lora_a_dtypes[idx],
            seed_snap=seed_snaps[idx],
        )
        return tuple(out)
    active_seeds = tuple(seed_snaps[i] for i in active_indices)
    x_drops, _ = philox_dropout_multibranch_fwd(
        x_2d,
        dropout_p,
        n_branches=len(active_indices),
        out_dtype=lora_dtype,
        seed_sources=active_seeds,
        from_base_seed=False,
        save_seed_snaps=False,
    )
    results: list[torch.Tensor | None] = [None] * n_branches
    for idx, x_drop in zip(active_indices, x_drops, strict=True):
        grad_h = grad_hs[idx]
        assert grad_h is not None
        g_h = grad_h if grad_h.dtype == lora_dtype else grad_h.to(lora_dtype)
        grad_w_a = torch.mm(g_h.t(), x_drop)
        if grad_w_a.dtype != lora_a_dtypes[idx]:
            grad_w_a = grad_w_a.to(lora_a_dtypes[idx])
        results[idx] = grad_w_a
    return tuple(results)


def lazy_norm_philox_dropout_multibranch_bwd_da(
    grad_hs: tuple[torch.Tensor | None, ...],
    q_x: torch.Tensor,
    s_x: torch.Tensor,
    rstd: torch.Tensor,
    weight: torch.Tensor,
    *,
    orig_shape: tuple[int, int],
    group_size: int,
    weight_version: int,
    dropout_p: float,
    lora_dtype: torch.dtype,
    lora_a_dtypes: tuple[torch.dtype, ...],
    seed_snaps: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Compute multi-branch ``dW_A`` directly from shared COAT norm input ``(q_x, s_x, rstd, weight)`` without
    materializing full BF16 normalized activations in HBM."""
    if weight._version != weight_version:
        raise RuntimeError(
            "LazyCenteredNormCoatRef detected in-place mutation of centered RMSNorm weight before backward unpack."
        )
    n_branches = len(grad_hs)
    active_indices = [i for i, g in enumerate(grad_hs) if g is not None]
    if not active_indices:
        return (None,) * n_branches
    m_rows, k_dim = int(orig_shape[0]), int(orig_shape[1])
    if (
        q_x.is_cuda
        and _HAS_TRITON
        and len(active_indices) in (2, 3)
        and m_rows > 0
        and k_dim > 0
        and k_dim % _PHILOX_GROUP == 0
        and k_dim % group_size == 0
        and _PHILOX_CHUNK % group_size == 0
    ):
        n_active = len(active_indices)
        p_val, inv_keep = _dropout_inv_keep(dropout_p)
        ys = tuple(torch.empty((m_rows, k_dim), device=q_x.device, dtype=lora_dtype) for _ in range(n_active))
        active_seeds = tuple(seed_snaps[i] for i in active_indices)
        seed0 = active_seeds[0]
        seed1 = active_seeds[1]
        seed2 = active_seeds[2] if n_active == 3 else seed1
        y2 = ys[2] if n_active == 3 else ys[1]
        grid = (math.ceil(m_rows / _LAZY_NORM_MULTIBRANCH_BLOCK_M), k_dim // _PHILOX_GROUP)
        _lazy_norm_philox_dropout_multibranch_bwd_kernel[grid](
            q_x.contiguous(),
            s_x.contiguous(),
            rstd.contiguous(),
            weight.contiguous(),
            ys[0],
            ys[1],
            y2,
            seed0,
            seed1,
            seed2,
            m_rows,
            k_dim,
            k_dim // group_size,
            p_val,
            inv_keep,
            N_BRANCHES=n_active,
            GROUP_SIZE=group_size,
            BLOCK_M=_LAZY_NORM_MULTIBRANCH_BLOCK_M,
            CHUNK=_PHILOX_CHUNK,
            num_warps=4,
        )
        results: list[torch.Tensor | None] = [None] * n_branches
        for idx, x_drop in zip(active_indices, ys, strict=True):
            grad_h = grad_hs[idx]
            assert grad_h is not None
            g_h = grad_h if grad_h.dtype == lora_dtype else grad_h.to(lora_dtype)
            grad_w_a = torch.mm(g_h.t(), x_drop)
            if grad_w_a.dtype != lora_a_dtypes[idx]:
                grad_w_a = grad_w_a.to(lora_a_dtypes[idx])
            results[idx] = grad_w_a
        return tuple(results)

    x_norm = unpack_lazy_centered_norm_to_bf16(
        LazyCenteredNormCoatRef(
            q_x=q_x,
            s_x=s_x,
            rstd=rstd,
            weight=weight,
            orig_shape=orig_shape,
            group_size=group_size,
            weight_version=weight_version,
        )
    )
    x_lora = x_norm if x_norm.dtype == lora_dtype else x_norm.to(lora_dtype)
    return philox_dropout_multibranch_lora_bwd_da(
        grad_hs,
        x_lora,
        dropout_p,
        lora_dtype=lora_dtype,
        lora_a_dtypes=lora_a_dtypes,
        seed_snaps=seed_snaps,
    )


def philox_dropout_lora_bwd_dx_add(
    grad_x_2d: torch.Tensor,
    grad_h: torch.Tensor,
    lora_a_weight: torch.Tensor,
    dropout_p: float,
    *,
    lora_dtype: torch.dtype,
    seed_snap: torch.Tensor,
) -> torch.Tensor:
    """Accumulate ``grad_x_2d += philox_mask(seed_snap) * (grad_h @ lora_a_weight)`` in place."""
    m_rows, k_dim = int(grad_x_2d.shape[0]), int(grad_x_2d.shape[1])
    if m_rows == 0 or k_dim == 0:
        return grad_x_2d
    p_val, inv_keep = _dropout_inv_keep(dropout_p)
    g_h = grad_h if (grad_h.dtype == lora_dtype and grad_h.is_contiguous()) else grad_h.to(lora_dtype).contiguous()
    w_a = (
        lora_a_weight
        if (lora_a_weight.dtype == lora_dtype and lora_a_weight.is_contiguous())
        else lora_a_weight.to(lora_dtype).contiguous()
    )

    if grad_x_2d.is_cuda and _HAS_TRITON:
        dx = grad_x_2d if grad_x_2d.is_contiguous() else grad_x_2d.contiguous()
        r_dim = int(w_a.shape[0])
        if k_dim % _PHILOX_GROUP == 0 and dx.dtype in _SUPPORTED_DTYPES and lora_dtype in _SUPPORTED_DTYPES:
            grid = (math.ceil(m_rows / _DX_FUSED_BLOCK_M), k_dim // _PHILOX_GROUP)
            elem_ok = dx.element_size() in (2, 4) and w_a.element_size() in (2, 4)
            aligned_k8 = elem_ok and (dx.data_ptr() % 16 == 0) and (w_a.data_ptr() % 16 == 0) and (k_dim < (1 << 31))
            aligned_r8 = elem_ok and (g_h.data_ptr() % 16 == 0) and (r_dim % 8 == 0) and (r_dim < (1 << 31))
            _philox_dropout_bwd_dx_fused_gemm_kernel[grid](
                dx,
                g_h,
                w_a,
                seed_snap,
                m_rows,
                k_dim,
                r_dim,
                p_val,
                inv_keep,
                BLOCK_M=_DX_FUSED_BLOCK_M,
                CHUNK=_PHILOX_CHUNK,
                BLOCK_R=_DX_FUSED_BLOCK_R,
                ALIGNED_K8=aligned_k8,
                ALIGNED_R8=aligned_r8,
                num_warps=4,
            )
            return dx

        d_drop = torch.mm(g_h, w_a)
        numel = m_rows * k_dim
        grid = (math.ceil(numel / _PHILOX_CTA_ELEMS),)
        aligned_n8 = (
            dx.element_size() in (2, 4)
            and d_drop.element_size() in (2, 4)
            and dx.data_ptr() % 16 == 0
            and d_drop.data_ptr() % 16 == 0
            and numel % 8 == 0
            and numel < (1 << 31)
        )
        _philox_dropout_bwd_dx_add_kernel[grid](
            dx,
            d_drop,
            seed_snap,
            numel,
            p_val,
            inv_keep,
            GROUPS_PER_CTA=_PHILOX_GROUPS_PER_CTA,
            CHUNK=_PHILOX_CHUNK,
            ALIGNED_N8=aligned_n8,
            num_warps=4,
        )
        return dx

    mask = _cpu_philox_mask(int(seed_snap.item()), m_rows, k_dim, p_val, grad_x_2d.device)
    d_drop = torch.mm(g_h, w_a)
    updated = (grad_x_2d.float() + d_drop.float() * mask).to(grad_x_2d.dtype)
    grad_x_2d.copy_(updated)
    return grad_x_2d


def warm_lora_dropout_kernels(device: torch.device, *, dtype: torch.dtype = torch.bfloat16) -> None:
    """Precompile forward, fused-GEMM backward, and 1D fallback Philox dropout kernels ahead of CUDA Graph capture."""
    if not (_HAS_TRITON and device.type == "cuda" and torch.cuda.is_available() and fused_lora_dropout_enabled()):
        return
    if dtype not in _SUPPORTED_DTYPES:
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    sig = (int(dev_idx), dtype)
    if sig in _warmed_lora_dropout_sigs:
        return
    with torch.no_grad():
        # Use a local scratch seed so load-time warmup never initializes or perturbs training RNG / seed counters.
        warm_seed = torch.ones((1,), dtype=torch.int32, device=device)
        for k_dim in (_PHILOX_GROUP, 128):
            x = torch.zeros((4, k_dim), device=device, dtype=dtype)
            w_a = torch.zeros((16, k_dim), device=device, dtype=dtype)
            dh = torch.zeros((4, 16), device=device, dtype=dtype)
            dx = torch.zeros((4, k_dim), device=device, dtype=dtype)
            for save_snap in (True, False):
                _, snap = philox_dropout_fwd(x, 0.05, out_dtype=dtype, seed_source=warm_seed, save_seed_snap=save_snap)
                philox_dropout_lora_bwd_dx_add(dx, dh, w_a, 0.05, lora_dtype=dtype, seed_snap=snap)
        if lora_multibranch_dropout_enabled():
            x_mb = torch.zeros((4, _PHILOX_GROUP), device=device, dtype=dtype)
            for n_branches in (2, 3):
                _, snaps = philox_dropout_multibranch_fwd(
                    x_mb,
                    0.05,
                    n_branches=n_branches,
                    out_dtype=dtype,
                    seed_sources=(warm_seed,),
                    from_base_seed=True,
                    save_seed_snaps=True,
                )
                philox_dropout_multibranch_fwd(
                    x_mb,
                    0.05,
                    n_branches=n_branches,
                    out_dtype=dtype,
                    seed_sources=snaps,
                    from_base_seed=False,
                    save_seed_snaps=False,
                )
                if dtype == torch.bfloat16:
                    rstd_w = torch.ones((4,), device=device, dtype=torch.float32)
                    weight_w = torch.zeros((_PHILOX_GROUP,), device=device, dtype=torch.bfloat16)
                    grad_hs_w = tuple(torch.zeros((4, 16), device=device, dtype=dtype) for _ in range(n_branches))
                    dtypes_w = (dtype,) * n_branches
                    for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                        n_groups = (4 * _PHILOX_GROUP) // gs
                        q_w = torch.zeros((n_groups, gs), device=device, dtype=COAT_FP8_DTYPE)
                        s_w = torch.ones((n_groups,), device=device, dtype=torch.float32)
                        lazy_norm_philox_dropout_multibranch_bwd_da(
                            grad_hs_w,
                            q_w,
                            s_w,
                            rstd_w,
                            weight_w,
                            orig_shape=(4, _PHILOX_GROUP),
                            group_size=gs,
                            weight_version=weight_w._version,
                            dropout_p=0.05,
                            lora_dtype=dtype,
                            lora_a_dtypes=dtypes_w,
                            seed_snaps=snaps,
                        )
    _warmed_lora_dropout_sigs.add(sig)
