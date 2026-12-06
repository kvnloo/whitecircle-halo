"""Fused Triton Philox-dropout elementwise kernels paired with native cuBLAS grouped/single LoRA GEMMs (fwd A/B,
bwd dH/dB/dA/dX): zero saved dropout masks, zero fp32<->bf16 dropout casts, zero CopySlices/direct_copy launches,
zero slow Triton GEMMs, and exact deterministic CPU fallbacks."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Iterator, Sequence

import torch

from halo.env import (
    lora_retain_dropped_operands_enabled,
    qwen3_fused_lora_dropout_enabled,
    qwen3_lorafusion_bwd_enabled,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only hosts without Triton
    triton = None
    tl = None
    _HAS_TRITON = False

_MAX_GROUP_BRANCHES = 3
# 4-chunk rand4x tiling: each 256-element group consists of 4 contiguous 64-element (128B bf16 cache-line) chunks
# sharing one 7-round tl.rand4x call (Philox4x32-7 passes BigCrush and cuts Philox ALU 5.7x vs 10-round tl.rand).
# Every Qwen3 hidden/intermediate dim (2560, 4096, 9728) is an exact multiple of 256.
_PHILOX_ROUNDS = 7
_PHILOX_CHUNK = 64
_PHILOX_GROUP = _PHILOX_CHUNK * 4
_PHILOX_GROUPS_PER_CTA = 16
_PHILOX_CTA_ELEMS = _PHILOX_GROUPS_PER_CTA * _PHILOX_GROUP
_DX_FUSED_BLOCK_M = 32
_DX_FUSED_BLOCK_R = 32
_PACK_CAST_BLOCK = 2048
_LORAFUSION_MAX_RANK = 64
_LORAFUSION_BLOCK_M = 64
_LORAFUSION_DY_BLOCK_M_WIDE_RANK = 32
_LORAFUSION_BLOCK_N = 128
_LORAFUSION_REDUCE_BLOCK_ROW = 64
_LORAFUSION_REDUCE_BLOCK_C = 32
_LORAFUSION_MAX_DH_PART_BYTES = 512 * 10**6
_LORAFUSION_MAX_EQUAL_WIDTH_DH_PART_BYTES = 64 * 10**6
_CONSERVATIVE_RETAINED_X_DROPS_ROWS = 2048
_MAX_RETAINED_X_DROPS_ROWS = 8192
_MIN_X_DROPS_VRAM_HEADROOM_BYTES = 16 * 10**9
_MIN_X_DROPS_VRAM_HEADROOM_FRACTION = 0.2
# Conservative multiplier from one projection's operand bytes to a full step's retained operands.
_ESTIMATED_STEP_RETENTION_MULTIPLIER = 128
_FALLBACK_STEP_RETENTION_BYTES_PER_ROW = 2 * 10**6

# Per-device GPU Philox epoch counters for static-CUDA-Graph-safe dropout.
_lora_dropout_seed_counters: dict[int, torch.Tensor] = {}
# Cached per-device ``(total_bytes, external_bytes)`` probed outside capture so CUDA Graph capture
# never invokes ``torch.cuda.mem_get_info()``.
_pre_capture_vram_snapshot: dict[int, tuple[int, int]] = {}
# Static cached packed-LoRA backward tile metadata keyed by ``(out_splits, group_n, device)``.
_packed_bwd_tile_meta_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor, int]] = {}
# Thread-local flags for checkpoint RNG routing and activation-compression opt-out.
_rng_local = threading.local()
# Warmed Triton kernel signatures so load-time warmup compiles each variant once.
_warmed_lora_triton_sigs: set[tuple] = set()


def _use_torch_rng_active() -> bool:
    return bool(getattr(_rng_local, "use_torch_rng", False))


def _x_drops_disabled_active() -> bool:
    return bool(getattr(_rng_local, "disable_x_drops", False))


@contextlib.contextmanager
def lora_dropout_checkpoint_rng_context() -> Iterator[None]:
    """Scope inside activation checkpointing so fused Philox dropout draws seeds from PyTorch's saved/restored RNG."""
    prev = getattr(_rng_local, "use_torch_rng", False)
    _rng_local.use_torch_rng = True
    try:
        yield
    finally:
        _rng_local.use_torch_rng = prev


@contextlib.contextmanager
def lora_x_drops_disabled_context() -> Iterator[None]:
    """Disable retaining forward LoRA dropped operands in this thread (e.g. under activation compression)."""
    prev = getattr(_rng_local, "disable_x_drops", False)
    _rng_local.disable_x_drops = True
    try:
        yield
    finally:
        _rng_local.disable_x_drops = prev


def _get_lora_dropout_seed_counter(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    counter = _lora_dropout_seed_counters.get(idx)
    if counter is None:
        counter = torch.tensor([1], dtype=torch.int32, device=device)
        _lora_dropout_seed_counters[idx] = counter
    return counter


def resolve_lora_dropout_seed(
    device: torch.device,
    *,
    use_dropout: bool,
) -> tuple[torch.Tensor | None, bool]:
    """Return ``(seed_source, advance_counter)`` for one fused LoRA forward pass.

    Outside activation checkpointing (including Static CUDA Graph capture/replay), reads a per-device GPU counter that
    advances on-device after the forward dropout launch. Inside activation checkpointing (or ``no_grad`` / recompute),
    draws from PyTorch's RNG so ``preserve_rng_state=True`` reproduces the exact mask.
    """
    if not use_dropout:
        return None, False
    in_checkpoint = _use_torch_rng_active() or not torch.is_grad_enabled() or torch._C._current_graph_task_id() != -1
    if device.type != "cuda" or in_checkpoint:
        seed = torch.randint(1, 2**31 - 1, (1,), dtype=torch.int32, device=device)
        return seed, False
    return _get_lora_dropout_seed_counter(device), True


def supports_fused_lora_triton(
    x_2d: torch.Tensor,
    lora_a_weights: Sequence[torch.Tensor],
    lora_b_weights: Sequence[torch.Tensor],
    *,
    lora_dtype: torch.dtype,
    base_dtype: torch.dtype,
) -> bool:
    """Whether ``lora_a_weights`` / ``lora_b_weights`` qualify for fused Philox-dropout + cuBLAS LoRA kernels."""
    if not qwen3_fused_lora_dropout_enabled() or not _HAS_TRITON or not x_2d.is_cuda:
        return False
    count = len(lora_a_weights)
    if count < 1 or count > _MAX_GROUP_BRANCHES or len(lora_b_weights) != count:
        return False
    if lora_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if base_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    ranks = {int(w.shape[0]) for w in lora_a_weights}
    if len(ranks) != 1 or next(iter(ranks)) < 1:
        return False
    if len({w.dtype for w in lora_a_weights}) != 1 or len({w.dtype for w in lora_b_weights}) != 1:
        return False
    return all(w.is_cuda for w in lora_a_weights) and all(w.is_cuda for w in lora_b_weights)


def _dropout_inv_keep(p: float) -> tuple[float, float]:
    if p <= 0.0:
        return 0.0, 1.0
    if p >= 1.0:
        return 1.0, 0.0
    return float(p), float(1.0 / (1.0 - p))


def _is_checkpoint_or_offload_hook_active() -> bool:
    hooks = torch._C._autograd._top_saved_tensors_default_hooks(True)
    if hooks is None:
        return False
    return getattr(hooks[0], "__module__", "") in ("torch.utils.checkpoint", "torch.autograd.graph")


def _estimate_step_x_drops_bytes(m_rows: int, extra_bytes: int) -> int:
    if extra_bytes > 0:
        return extra_bytes * _ESTIMATED_STEP_RETENTION_MULTIPLIER
    return max(m_rows, 0) * _FALLBACK_STEP_RETENTION_BYTES_PER_ROW


def _has_x_drops_vram_headroom(device: torch.device, m_rows: int, extra_bytes: int) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    step_bytes = _estimate_step_x_drops_bytes(m_rows, extra_bytes)
    if torch.cuda.is_current_stream_capturing():
        snapshot = _pre_capture_vram_snapshot.get(idx)
        if snapshot is None:
            return m_rows <= _CONSERVATIVE_RETAINED_X_DROPS_ROWS
        total_bytes, external_bytes = snapshot
        allocated_bytes = int(torch.cuda.memory_allocated(device))
        available_bytes = max(0, total_bytes - external_bytes - allocated_bytes)
    else:
        driver_free, total_bytes = torch.cuda.mem_get_info(device)
        driver_free = int(driver_free)
        total_bytes = int(total_bytes)
        reserved_bytes = int(torch.cuda.memory_reserved(device))
        allocated_bytes = int(torch.cuda.memory_allocated(device))
        allocator_free = max(0, reserved_bytes - allocated_bytes)
        available_bytes = driver_free + allocator_free
        external_bytes = max(0, total_bytes - driver_free - reserved_bytes)
        _pre_capture_vram_snapshot[idx] = (total_bytes, external_bytes)

    safety_margin = min(_MIN_X_DROPS_VRAM_HEADROOM_BYTES, int(total_bytes * _MIN_X_DROPS_VRAM_HEADROOM_FRACTION))
    return available_bytes >= safety_margin + step_bytes


def should_save_lora_x_drops(
    m_rows: int,
    *,
    grad_enabled: bool | None = None,
    device: torch.device | None = None,
    extra_bytes: int = 0,
) -> bool:
    """Whether retaining forward ``x_drops`` for backward ``dW_A`` avoids recomputation within safe VRAM bounds.

    Enabled on uncompressed, non-checkpointed training layers up to ``M <= 8192`` rows while real available GPU VRAM
    covers an explicit safety margin plus the estimated full-step retained operand footprint. Inside CUDA Graph
    capture, reuses the pre-capture VRAM snapshot without calling ``mem_get_info()`` (or falls back to ``M <= 2048``
    when unverified). Strictly opts out when ``HALO_LORA_RETAIN_DROPPED_OPERANDS`` is disabled, activation
    compression or checkpointing/offload hooks are active, or ``M > 8192`` so long-context peak VRAM never regresses.

    Callers inside ``torch.autograd.Function.forward`` must pass ``grad_enabled`` (e.g. ``bool(ctx.next_functions)``
    gated on ``lora_A`` needing grad) because PyTorch disables ``torch.is_grad_enabled()`` inside ``Function.forward``.
    """
    if not lora_retain_dropped_operands_enabled():
        return False
    is_grad = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    if not is_grad or m_rows <= 0 or m_rows > _MAX_RETAINED_X_DROPS_ROWS:
        return False
    if (
        _x_drops_disabled_active()
        or _use_torch_rng_active()
        or torch._C._current_graph_task_id() != -1
        or _is_checkpoint_or_offload_hook_active()
    ):
        return False
    if device is not None and device.type == "cuda":
        return _has_x_drops_vram_headroom(device, m_rows, extra_bytes)
    return True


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

    # Match Triton's uint_to_uniform_float on all 4 rand4x lanes and lay out as [n_groups, 4, _PHILOX_CHUNK].
    lanes = []
    for c_lane in (c0, c1, c2, c3):
        nonneg = torch.where(c_lane >= 0x80000000, c_lane ^ mask32, c_lane)
        lanes.append((nonneg.to(torch.float32) * 4.6566127342e-10).view(n_groups, _PHILOX_CHUNK))
    return torch.stack(lanes, dim=1).reshape(-1)[:n_elems]


def _cpu_philox_mask(seed: int, m_rows: int, k_dim: int, p: float, device: torch.device) -> torch.Tensor:
    p_val, inv_keep = _dropout_inv_keep(p)
    if p_val <= 0.0:
        return torch.ones((m_rows, k_dim), dtype=torch.float32, device=device)
    if p_val >= 1.0:
        return torch.zeros((m_rows, k_dim), dtype=torch.float32, device=device)
    u = _cpu_philox_u01(seed, m_rows * k_dim, device).view(m_rows, k_dim)
    return torch.where(u >= p_val, torch.full_like(u, inv_keep), torch.zeros_like(u))


if _HAS_TRITON:

    @triton.jit
    def _philox_dropout_keep4x(seed_i32, q_id64, p):
        """Stateless 4-way Philox keep predicates from one 7-round ``tl.rand4x`` call."""
        # Low-32 quad offset is exact up to 17.18B elements; high-32 mixes into seed for larger tensors.
        off32 = (q_id64 & 0xFFFFFFFF).to(tl.int32)
        hi32 = ((q_id64 >> 32) & 0xFFFFFFFF).to(tl.int32)
        # Signed int32 form of 0x9E3779B9 (-1640531527) avoids Triton 3.6 int32 literal range overflow.
        u0, u1, u2, u3 = tl.rand4x(seed_i32 ^ (hi32 * -1640531527), off32, n_rounds=7)
        return u0 >= p, u1 >= p, u2 >= p, u3 >= p

    @triton.jit(do_not_specialize=["numel"])
    def _philox_dropout_multi_fwd_kernel(
        x_ptr,
        y0_ptr,
        y1_ptr,
        y2_ptr,
        seed_src_ptr,
        seed_snap_ptr,
        numel,
        p0,
        ik0,
        p1,
        ik1,
        p2,
        ik2,
        N_BRANCHES: tl.constexpr,
        SAVE_SEED_SNAP: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
        CHUNK: tl.constexpr,
        ALIGNED_N8: tl.constexpr = False,
    ):
        """Read ``x`` once with 128B-aligned 4-chunk ``tl.rand4x`` and emit 1..3 dropped outputs in ``lora_dtype``."""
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

        k0, k1, k2, k3 = _philox_dropout_keep4x(base_seed * 3, q_id, p0)
        tl.store(y0_ptr + offs0, tl.where(k0, x0 * ik0, 0.0).to(y0_ptr.dtype.element_ty), mask=m0)
        tl.store(y0_ptr + offs1, tl.where(k1, x1 * ik0, 0.0).to(y0_ptr.dtype.element_ty), mask=m1)
        tl.store(y0_ptr + offs2, tl.where(k2, x2 * ik0, 0.0).to(y0_ptr.dtype.element_ty), mask=m2)
        tl.store(y0_ptr + offs3, tl.where(k3, x3 * ik0, 0.0).to(y0_ptr.dtype.element_ty), mask=m3)

        if N_BRANCHES >= 2:
            k0, k1, k2, k3 = _philox_dropout_keep4x(base_seed * 3 + 1, q_id, p1)
            tl.store(y1_ptr + offs0, tl.where(k0, x0 * ik1, 0.0).to(y1_ptr.dtype.element_ty), mask=m0)
            tl.store(y1_ptr + offs1, tl.where(k1, x1 * ik1, 0.0).to(y1_ptr.dtype.element_ty), mask=m1)
            tl.store(y1_ptr + offs2, tl.where(k2, x2 * ik1, 0.0).to(y1_ptr.dtype.element_ty), mask=m2)
            tl.store(y1_ptr + offs3, tl.where(k3, x3 * ik1, 0.0).to(y1_ptr.dtype.element_ty), mask=m3)

        if N_BRANCHES >= 3:
            k0, k1, k2, k3 = _philox_dropout_keep4x(base_seed * 3 + 2, q_id, p2)
            tl.store(y2_ptr + offs0, tl.where(k0, x0 * ik2, 0.0).to(y2_ptr.dtype.element_ty), mask=m0)
            tl.store(y2_ptr + offs1, tl.where(k1, x1 * ik2, 0.0).to(y2_ptr.dtype.element_ty), mask=m1)
            tl.store(y2_ptr + offs2, tl.where(k2, x2 * ik2, 0.0).to(y2_ptr.dtype.element_ty), mask=m2)
            tl.store(y2_ptr + offs3, tl.where(k3, x3 * ik2, 0.0).to(y2_ptr.dtype.element_ty), mask=m3)

    @triton.jit(do_not_specialize=["numel"])
    def _philox_dropout_bwd_dx_add_kernel(
        dx_out_ptr,
        d0_ptr,
        d1_ptr,
        d2_ptr,
        seed_snap_ptr,
        numel,
        p0,
        ik0,
        p1,
        ik1,
        p2,
        ik2,
        N_BRANCHES: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
        CHUNK: tl.constexpr,
        ALIGNED_N8: tl.constexpr = False,
    ):
        """Fallback 1D in-place ``dx_out += sum_b philox_mask(seed_snap * 3 + b) * d_b`` via 4-chunk ``tl.rand4x``."""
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

        k0, k1, k2, k3 = _philox_dropout_keep4x(base_seed * 3, q_id, p0)
        acc0 += tl.where(k0, tl.load(d0_ptr + offs0, mask=m0, other=0.0).to(tl.float32) * ik0, 0.0)
        acc1 += tl.where(k1, tl.load(d0_ptr + offs1, mask=m1, other=0.0).to(tl.float32) * ik0, 0.0)
        acc2 += tl.where(k2, tl.load(d0_ptr + offs2, mask=m2, other=0.0).to(tl.float32) * ik0, 0.0)
        acc3 += tl.where(k3, tl.load(d0_ptr + offs3, mask=m3, other=0.0).to(tl.float32) * ik0, 0.0)

        if N_BRANCHES >= 2:
            k0, k1, k2, k3 = _philox_dropout_keep4x(base_seed * 3 + 1, q_id, p1)
            acc0 += tl.where(k0, tl.load(d1_ptr + offs0, mask=m0, other=0.0).to(tl.float32) * ik1, 0.0)
            acc1 += tl.where(k1, tl.load(d1_ptr + offs1, mask=m1, other=0.0).to(tl.float32) * ik1, 0.0)
            acc2 += tl.where(k2, tl.load(d1_ptr + offs2, mask=m2, other=0.0).to(tl.float32) * ik1, 0.0)
            acc3 += tl.where(k3, tl.load(d1_ptr + offs3, mask=m3, other=0.0).to(tl.float32) * ik1, 0.0)

        if N_BRANCHES >= 3:
            k0, k1, k2, k3 = _philox_dropout_keep4x(base_seed * 3 + 2, q_id, p2)
            acc0 += tl.where(k0, tl.load(d2_ptr + offs0, mask=m0, other=0.0).to(tl.float32) * ik2, 0.0)
            acc1 += tl.where(k1, tl.load(d2_ptr + offs1, mask=m1, other=0.0).to(tl.float32) * ik2, 0.0)
            acc2 += tl.where(k2, tl.load(d2_ptr + offs2, mask=m2, other=0.0).to(tl.float32) * ik2, 0.0)
            acc3 += tl.where(k3, tl.load(d2_ptr + offs3, mask=m3, other=0.0).to(tl.float32) * ik2, 0.0)

        tl.store(dx_out_ptr + offs0, acc0.to(dx_out_ptr.dtype.element_ty), mask=m0)
        tl.store(dx_out_ptr + offs1, acc1.to(dx_out_ptr.dtype.element_ty), mask=m1)
        tl.store(dx_out_ptr + offs2, acc2.to(dx_out_ptr.dtype.element_ty), mask=m2)
        tl.store(dx_out_ptr + offs3, acc3.to(dx_out_ptr.dtype.element_ty), mask=m3)

    @triton.jit(do_not_specialize=["numel"])
    def _pack_cast_2d_kernel(
        out_ptr,
        w0_ptr,
        w1_ptr,
        w2_ptr,
        numel,
        N_TENSORS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Pack and cast 2..3 equal-shape contiguous 2D weights into one ``[N_TENSORS, rows, cols]`` buffer."""
        pid = tl.program_id(0).to(tl.int64)
        zero_i64 = tl.zeros((), dtype=tl.int64)
        numel_i64 = zero_i64 + numel
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < numel_i64
        out_ty = out_ptr.dtype.element_ty
        tl.store(out_ptr + offs, tl.load(w0_ptr + offs, mask=mask, other=0.0).to(out_ty), mask=mask)
        if N_TENSORS >= 2:
            tl.store(out_ptr + numel_i64 + offs, tl.load(w1_ptr + offs, mask=mask, other=0.0).to(out_ty), mask=mask)
        if N_TENSORS >= 3:
            tl.store(
                out_ptr + 2 * numel_i64 + offs, tl.load(w2_ptr + offs, mask=mask, other=0.0).to(out_ty), mask=mask
            )

    @triton.jit
    def _lora_dx_4subtile_dot(
        dh_ptr,
        wa_ptr,
        m_offs,
        m_mask,
        k0,
        k1,
        k2,
        k3,
        r_dim,
        r_lim,
        dh_branch_offset,
        stride_dhm,
        k_dim_i64,
        BLOCK_M: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Compute all 4 ``[BLOCK_M, CHUNK]`` Tensor Core subtiles of ``dH_b @ W_{A,b}`` reading ``dH_b`` once."""
        p0 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p1 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p2 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        p3 = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        for r_start in range(0, r_dim, BLOCK_R):
            r_offs = (r_start + tl.arange(0, BLOCK_R)).to(tl.int64)
            r_mask = r_offs < r_lim
            dh = tl.load(
                dh_ptr + dh_branch_offset + m_offs[:, None] * stride_dhm + r_offs[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            r_base = r_offs[:, None] * k_dim_i64
            w0 = tl.load(wa_ptr + r_base + k0[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            p0 = tl.dot(dh, w0, acc=p0)
            w1 = tl.load(wa_ptr + r_base + k1[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            p1 = tl.dot(dh, w1, acc=p1)
            w2 = tl.load(wa_ptr + r_base + k2[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            p2 = tl.dot(dh, w2, acc=p2)
            w3 = tl.load(wa_ptr + r_base + k3[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
            p3 = tl.dot(dh, w3, acc=p3)
        return p0, p1, p2, p3

    @triton.jit(do_not_specialize=["m_rows", "k_dim", "r_dim"])
    def _philox_dropout_bwd_dx_fused_gemm_kernel(
        dx_out_ptr,
        dh_all_ptr,
        wa0_ptr,
        wa1_ptr,
        wa2_ptr,
        seed_snap_ptr,
        m_rows,
        k_dim,
        r_dim,
        p0,
        ik0,
        p1,
        ik1,
        p2,
        ik2,
        N_BRANCHES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_R: tl.constexpr,
        ALIGNED_K8: tl.constexpr = False,
        ALIGNED_R8: tl.constexpr = False,
    ):
        """Fused Tensor Core ``dx_out += sum_b philox_mask(seed_snap * 3 + b) * (dH_b @ W_{A,b})``.

        Uses 128-bit ``LDG.E.128``/``STG.E.128`` alignment hints on ``k_dim``/``r_dim``, consumes contiguous
        ``dh_all [B, M, R]`` and cached ``lora_dtype`` ``W_A`` weights, hoists ``dx_out`` loads until store time,
        and reuses each ``dH`` tile across all 4 ``CHUNK`` subtiles for every branch. Requires ``k_dim % (4*CHUNK) == 0``.
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)

        zero_i64 = tl.zeros((), dtype=tl.int64)
        m_rows_i64 = m_rows.to(tl.int64)
        k_dim_i64 = tl.multiple_of(k_dim.to(tl.int64), 8) if ALIGNED_K8 else k_dim.to(tl.int64)
        r_dim_i64 = tl.multiple_of(r_dim.to(tl.int64), 8) if ALIGNED_R8 else r_dim.to(tl.int64)
        stride_dhm = r_dim_i64
        stride_dhb = m_rows_i64 * r_dim_i64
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

        row_base = m_offs[:, None] * k_dim_i64
        dx0 = row_base + k0[None, :]
        dx1 = row_base + k1[None, :]
        dx2 = row_base + k2[None, :]
        dx3 = row_base + k3[None, :]

        p0_acc, p1_acc, p2_acc, p3_acc = _lora_dx_4subtile_dot(
            dh_all_ptr,
            wa0_ptr,
            m_offs,
            m_mask,
            k0,
            k1,
            k2,
            k3,
            r_dim,
            r_dim_i64,
            zero_i64,
            stride_dhm,
            k_dim_i64,
            BLOCK_M,
            CHUNK,
            BLOCK_R,
        )
        keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed * 3, q_id, p0)
        acc0 = tl.where(keep0, p0_acc * ik0, 0.0)
        acc1 = tl.where(keep1, p1_acc * ik0, 0.0)
        acc2 = tl.where(keep2, p2_acc * ik0, 0.0)
        acc3 = tl.where(keep3, p3_acc * ik0, 0.0)

        if N_BRANCHES >= 2:
            p0_b1, p1_b1, p2_b1, p3_b1 = _lora_dx_4subtile_dot(
                dh_all_ptr,
                wa1_ptr,
                m_offs,
                m_mask,
                k0,
                k1,
                k2,
                k3,
                r_dim,
                r_dim_i64,
                stride_dhb,
                stride_dhm,
                k_dim_i64,
                BLOCK_M,
                CHUNK,
                BLOCK_R,
            )
            keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed * 3 + 1, q_id, p1)
            acc0 += tl.where(keep0, p0_b1 * ik1, 0.0)
            acc1 += tl.where(keep1, p1_b1 * ik1, 0.0)
            acc2 += tl.where(keep2, p2_b1 * ik1, 0.0)
            acc3 += tl.where(keep3, p3_b1 * ik1, 0.0)

        if N_BRANCHES >= 3:
            p0_b2, p1_b2, p2_b2, p3_b2 = _lora_dx_4subtile_dot(
                dh_all_ptr,
                wa2_ptr,
                m_offs,
                m_mask,
                k0,
                k1,
                k2,
                k3,
                r_dim,
                r_dim_i64,
                2 * stride_dhb,
                stride_dhm,
                k_dim_i64,
                BLOCK_M,
                CHUNK,
                BLOCK_R,
            )
            keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed * 3 + 2, q_id, p2)
            acc0 += tl.where(keep0, p0_b2 * ik2, 0.0)
            acc1 += tl.where(keep1, p1_b2 * ik2, 0.0)
            acc2 += tl.where(keep2, p2_b2 * ik2, 0.0)
            acc3 += tl.where(keep3, p3_b2 * ik2, 0.0)

        acc0 += tl.load(dx_out_ptr + dx0, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc1 += tl.load(dx_out_ptr + dx1, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc2 += tl.load(dx_out_ptr + dx2, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc3 += tl.load(dx_out_ptr + dx3, mask=m_mask[:, None], other=0.0).to(tl.float32)
        out_ty = dx_out_ptr.dtype.element_ty
        tl.store(dx_out_ptr + dx0, acc0.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx1, acc1.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx2, acc2.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx3, acc3.to(out_ty), mask=m_mask[:, None])

    @triton.jit(
        do_not_specialize=[
            "N",
            "N_out",
            "R",
            "M_CHUNK",
            "stride_dym",
            "stride_hm",
            "stride_bn",
            "stride_dh_s",
            "stride_dh_m",
            "stride_db_s",
            "stride_db_n",
        ]
    )
    def _lora_bwd_dy_dh_db_single_kernel(
        dy_ptr,
        h_ptr,
        b_ptr,
        dh_out_ptr,
        db_out_ptr,
        scaling,
        N,
        N_out,
        R,
        M_CHUNK,
        stride_dym,
        stride_hm,
        stride_bn,
        stride_dh_s,
        stride_dh_m,
        stride_db_s,
        stride_db_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        G_N: tl.constexpr,
        R_PAD: tl.constexpr,
        DIRECT_DH: tl.constexpr,
        DIRECT_DB: tl.constexpr,
        COMPUTE_DH: tl.constexpr,
        COMPUTE_DB: tl.constexpr,
        ALIGNED_DYM: tl.constexpr = False,
        ALIGNED_BN: tl.constexpr = False,
        ALIGNED_N8: tl.constexpr = False,
        ALIGNED_R8: tl.constexpr = False,
    ):
        """Single-LoRA wide-dY single-read kernel: emits partial/direct ``dH`` and atomic-free split-M ``dB``."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)

        n_i64 = N.to(tl.int64)
        m_chunk_i64 = M_CHUNK.to(tl.int64)
        m_start = pid_s * m_chunk_i64
        m_end = tl.minimum(m_start + m_chunk_i64, n_i64)
        m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

        sdym = tl.multiple_of(stride_dym.to(tl.int64), 8) if ALIGNED_DYM else stride_dym.to(tl.int64)
        sbn = tl.multiple_of(stride_bn.to(tl.int64), 8) if ALIGNED_BN else stride_bn.to(tl.int64)
        shm = tl.multiple_of(stride_hm.to(tl.int64), 8) if ALIGNED_R8 else stride_hm.to(tl.int64)
        n_out_lim = tl.multiple_of(N_out.to(tl.int64), 8) if ALIGNED_N8 else N_out.to(tl.int64)
        r_lim = tl.multiple_of(R.to(tl.int64), 8) if ALIGNED_R8 else R.to(tl.int64)
        sdh_s = stride_dh_s.to(tl.int64)
        sdh_m = stride_dh_m.to(tl.int64)
        sdb_s = stride_db_s.to(tl.int64)
        sdb_n = stride_db_n.to(tl.int64)

        n_base0 = pid_g * (G_N * BLOCK_N)
        col_len = n_out_lim - n_base0
        dy_slice_ptr = dy_ptr + n_base0
        b_slice_ptr = b_ptr + n_base0 * sbn
        local_n0 = tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask0 = local_n0 < col_len
        offs_r = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = offs_r < r_lim

        if COMPUTE_DH:
            b0 = tl.load(
                b_slice_ptr + local_n0[:, None] * sbn + offs_r[None, :],
                mask=n_mask0[:, None] & r_mask[None, :],
                other=0.0,
            )
        if COMPUTE_DB:
            db0 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

        if G_N == 2:
            local_n1 = BLOCK_N + local_n0
            n_mask1 = local_n1 < col_len
            if COMPUTE_DH:
                b1 = tl.load(
                    b_slice_ptr + local_n1[:, None] * sbn + offs_r[None, :],
                    mask=n_mask1[:, None] & r_mask[None, :],
                    other=0.0,
                )
            if COMPUTE_DB:
                db1 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

        dh_base = dh_out_ptr if DIRECT_DH else (dh_out_ptr + pid_g * sdh_s)

        for it in range(m_iters):
            offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = offs_m < m_end

            if COMPUTE_DB:
                h_tile = tl.load(
                    h_ptr + offs_m[:, None] * shm + offs_r[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )

            dy0 = tl.load(
                dy_slice_ptr + offs_m[:, None] * sdym + local_n0[None, :],
                mask=m_mask[:, None] & n_mask0[None, :],
                other=0.0,
            )
            if COMPUTE_DB:
                db0 = tl.dot(tl.trans(dy0), h_tile, db0, input_precision="ieee", out_dtype=tl.float32)
            if COMPUTE_DH:
                dh_acc = tl.dot(dy0, b0, input_precision="ieee", out_dtype=tl.float32)

            if G_N == 2:
                dy1 = tl.load(
                    dy_slice_ptr + offs_m[:, None] * sdym + local_n1[None, :],
                    mask=m_mask[:, None] & n_mask1[None, :],
                    other=0.0,
                )
                if COMPUTE_DB:
                    db1 = tl.dot(tl.trans(dy1), h_tile, db1, input_precision="ieee", out_dtype=tl.float32)
                if COMPUTE_DH:
                    dh_acc = tl.dot(dy1, b1, dh_acc, input_precision="ieee", out_dtype=tl.float32)

            if COMPUTE_DH:
                dh_val = (dh_acc * scaling).to(dh_out_ptr.dtype.element_ty) if DIRECT_DH else dh_acc
                tl.store(
                    dh_base + offs_m[:, None] * sdh_m + offs_r[None, :],
                    dh_val,
                    mask=m_mask[:, None] & r_mask[None, :],
                )

        if COMPUTE_DB:
            db_base = (db_out_ptr if DIRECT_DB else (db_out_ptr + pid_s * sdb_s)) + n_base0 * sdb_n
            db0_scaled = db0 * scaling
            db0_out = db0_scaled.to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db0_scaled
            tl.store(
                db_base + local_n0[:, None] * sdb_n + offs_r[None, :],
                db0_out,
                mask=n_mask0[:, None] & r_mask[None, :],
            )
            if G_N == 2:
                db1_scaled = db1 * scaling
                db1_out = db1_scaled.to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db1_scaled
                tl.store(
                    db_base + local_n1[:, None] * sdb_n + offs_r[None, :],
                    db1_out,
                    mask=n_mask1[:, None] & r_mask[None, :],
                )

    @triton.jit(
        do_not_specialize=[
            "N",
            "R",
            "M_CHUNK",
            "stride_dym",
            "stride_hb",
            "stride_hm",
            "stride_b0n",
            "stride_b1n",
            "stride_b2n",
            "stride_dhp_g",
            "stride_dhp_m",
            "stride_db_s",
            "stride_db_n",
        ]
    )
    def _lora_bwd_dy_dh_db_packed_kernel(
        dy_ptr,
        h_ptr,
        b0_ptr,
        b1_ptr,
        b2_ptr,
        meta_ptr,
        dh_part_ptr,
        db_out_ptr,
        scaling,
        N,
        R,
        M_CHUNK,
        stride_dym,
        stride_hb,
        stride_hm,
        stride_b0n,
        stride_b1n,
        stride_b2n,
        stride_dhp_g,
        stride_dhp_m,
        stride_db_s,
        stride_db_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        G_N: tl.constexpr,
        R_PAD: tl.constexpr,
        N_LORA: tl.constexpr,
        H_BATCHED: tl.constexpr,
        ALIGNED_COLS: tl.constexpr,
        DIRECT_DB: tl.constexpr,
        COMPUTE_DH: tl.constexpr,
        COMPUTE_DB: tl.constexpr,
        ALIGNED_DYM: tl.constexpr = False,
        ALIGNED_BN: tl.constexpr = False,
        ALIGNED_R8: tl.constexpr = False,
    ):
        """Packed multi-LoRA wide-dY single-read kernel: processes 2..3 active LoRA slices with zero ``W_B`` concat."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)

        dy_col_start = tl.load(meta_ptr + pid_g * 5 + 0)
        col_len = tl.load(meta_ptr + pid_g * 5 + 1)
        db_row_start = tl.load(meta_ptr + pid_g * 5 + 2)
        b_local_row = tl.load(meta_ptr + pid_g * 5 + 3)
        lora_idx = tl.load(meta_ptr + pid_g * 5 + 4)

        dy_col_start64 = tl.multiple_of(dy_col_start.to(tl.int64), 8) if ALIGNED_COLS else dy_col_start.to(tl.int64)
        col_len64 = tl.multiple_of(col_len.to(tl.int64), 8) if ALIGNED_COLS else col_len.to(tl.int64)
        db_row_start64 = db_row_start.to(tl.int64)
        b_local_row64 = tl.multiple_of(b_local_row.to(tl.int64), 8) if ALIGNED_COLS else b_local_row.to(tl.int64)
        lora_idx64 = lora_idx.to(tl.int64)

        sdym = tl.multiple_of(stride_dym.to(tl.int64), 8) if ALIGNED_DYM else stride_dym.to(tl.int64)
        shb = tl.multiple_of(stride_hb.to(tl.int64), 8) if ALIGNED_R8 else stride_hb.to(tl.int64)
        shm = tl.multiple_of(stride_hm.to(tl.int64), 8) if ALIGNED_R8 else stride_hm.to(tl.int64)
        r_lim = tl.multiple_of(R.to(tl.int64), 8) if ALIGNED_R8 else R.to(tl.int64)
        sdhp_g = stride_dhp_g.to(tl.int64)
        sdhp_m = stride_dhp_m.to(tl.int64)
        sdb_s = stride_db_s.to(tl.int64)
        sdb_n = stride_db_n.to(tl.int64)

        dy_slice_ptr = dy_ptr + dy_col_start64
        h_slice_ptr = (h_ptr + lora_idx64 * shb) if H_BATCHED else (h_ptr + lora_idx64 * r_lim)
        dh_base = dh_part_ptr + pid_g * sdhp_g

        n_i64 = N.to(tl.int64)
        m_chunk_i64 = M_CHUNK.to(tl.int64)
        m_start = pid_s * m_chunk_i64
        m_end = tl.minimum(m_start + m_chunk_i64, n_i64)
        m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

        local_n0 = tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask0 = local_n0 < col_len64
        offs_r = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = offs_r < r_lim

        if COMPUTE_DH:
            if N_LORA == 2:
                if lora_idx == 0:
                    sbn = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_BN else stride_b0n.to(tl.int64)
                    b0 = tl.load(
                        b0_ptr + (b_local_row64 + local_n0[:, None]) * sbn + offs_r[None, :],
                        mask=n_mask0[:, None] & r_mask[None, :],
                        other=0.0,
                    )
                else:
                    sbn = tl.multiple_of(stride_b1n.to(tl.int64), 8) if ALIGNED_BN else stride_b1n.to(tl.int64)
                    b0 = tl.load(
                        b1_ptr + (b_local_row64 + local_n0[:, None]) * sbn + offs_r[None, :],
                        mask=n_mask0[:, None] & r_mask[None, :],
                        other=0.0,
                    )
            else:
                if lora_idx == 0:
                    sbn = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_BN else stride_b0n.to(tl.int64)
                    b0 = tl.load(
                        b0_ptr + (b_local_row64 + local_n0[:, None]) * sbn + offs_r[None, :],
                        mask=n_mask0[:, None] & r_mask[None, :],
                        other=0.0,
                    )
                elif lora_idx == 1:
                    sbn = tl.multiple_of(stride_b1n.to(tl.int64), 8) if ALIGNED_BN else stride_b1n.to(tl.int64)
                    b0 = tl.load(
                        b1_ptr + (b_local_row64 + local_n0[:, None]) * sbn + offs_r[None, :],
                        mask=n_mask0[:, None] & r_mask[None, :],
                        other=0.0,
                    )
                else:
                    sbn = tl.multiple_of(stride_b2n.to(tl.int64), 8) if ALIGNED_BN else stride_b2n.to(tl.int64)
                    b0 = tl.load(
                        b2_ptr + (b_local_row64 + local_n0[:, None]) * sbn + offs_r[None, :],
                        mask=n_mask0[:, None] & r_mask[None, :],
                        other=0.0,
                    )
        if COMPUTE_DB:
            db0 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

        if G_N == 2:
            local_n1 = BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            n_mask1 = local_n1 < col_len64
            if COMPUTE_DH:
                if N_LORA == 2:
                    if lora_idx == 0:
                        sbn1 = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_BN else stride_b0n.to(tl.int64)
                        b1 = tl.load(
                            b0_ptr + (b_local_row64 + local_n1[:, None]) * sbn1 + offs_r[None, :],
                            mask=n_mask1[:, None] & r_mask[None, :],
                            other=0.0,
                        )
                    else:
                        sbn1 = tl.multiple_of(stride_b1n.to(tl.int64), 8) if ALIGNED_BN else stride_b1n.to(tl.int64)
                        b1 = tl.load(
                            b1_ptr + (b_local_row64 + local_n1[:, None]) * sbn1 + offs_r[None, :],
                            mask=n_mask1[:, None] & r_mask[None, :],
                            other=0.0,
                        )
                else:
                    if lora_idx == 0:
                        sbn1 = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_BN else stride_b0n.to(tl.int64)
                        b1 = tl.load(
                            b0_ptr + (b_local_row64 + local_n1[:, None]) * sbn1 + offs_r[None, :],
                            mask=n_mask1[:, None] & r_mask[None, :],
                            other=0.0,
                        )
                    elif lora_idx == 1:
                        sbn1 = tl.multiple_of(stride_b1n.to(tl.int64), 8) if ALIGNED_BN else stride_b1n.to(tl.int64)
                        b1 = tl.load(
                            b1_ptr + (b_local_row64 + local_n1[:, None]) * sbn1 + offs_r[None, :],
                            mask=n_mask1[:, None] & r_mask[None, :],
                            other=0.0,
                        )
                    else:
                        sbn1 = tl.multiple_of(stride_b2n.to(tl.int64), 8) if ALIGNED_BN else stride_b2n.to(tl.int64)
                        b1 = tl.load(
                            b2_ptr + (b_local_row64 + local_n1[:, None]) * sbn1 + offs_r[None, :],
                            mask=n_mask1[:, None] & r_mask[None, :],
                            other=0.0,
                        )
            if COMPUTE_DB:
                db1 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

        for it in range(m_iters):
            offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = offs_m < m_end

            if COMPUTE_DB:
                h_tile = tl.load(
                    h_slice_ptr + offs_m[:, None] * shm + offs_r[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )

            dy0 = tl.load(
                dy_slice_ptr + offs_m[:, None] * sdym + local_n0[None, :],
                mask=m_mask[:, None] & n_mask0[None, :],
                other=0.0,
            )
            if COMPUTE_DB:
                db0 = tl.dot(tl.trans(dy0), h_tile, db0, input_precision="ieee", out_dtype=tl.float32)
            if COMPUTE_DH:
                dh_acc = tl.dot(dy0, b0, input_precision="ieee", out_dtype=tl.float32)

            if G_N == 2:
                dy1 = tl.load(
                    dy_slice_ptr + offs_m[:, None] * sdym + local_n1[None, :],
                    mask=m_mask[:, None] & n_mask1[None, :],
                    other=0.0,
                )
                if COMPUTE_DB:
                    db1 = tl.dot(tl.trans(dy1), h_tile, db1, input_precision="ieee", out_dtype=tl.float32)
                if COMPUTE_DH:
                    dh_acc = tl.dot(dy1, b1, dh_acc, input_precision="ieee", out_dtype=tl.float32)

            if COMPUTE_DH:
                tl.store(
                    dh_base + offs_m[:, None] * sdhp_m + offs_r[None, :],
                    dh_acc,
                    mask=m_mask[:, None] & r_mask[None, :],
                )

        if COMPUTE_DB:
            db_base = (db_out_ptr if DIRECT_DB else (db_out_ptr + pid_s * sdb_s)) + db_row_start64 * sdb_n
            db0_scaled = db0 * scaling
            db0_out = db0_scaled.to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db0_scaled
            tl.store(
                db_base + local_n0[:, None] * sdb_n + offs_r[None, :],
                db0_out,
                mask=n_mask0[:, None] & r_mask[None, :],
            )
            if G_N == 2:
                db1_scaled = db1 * scaling
                db1_out = db1_scaled.to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db1_scaled
                tl.store(
                    db_base + local_n1[:, None] * sdb_n + offs_r[None, :],
                    db1_out,
                    mask=n_mask1[:, None] & r_mask[None, :],
                )

    @triton.jit(
        do_not_specialize=[
            "N",
            "N_DB",
            "R",
            "N_DH_BLOCKS",
            "DH_BLOCKS_PER_LORA",
            "SPLIT_M",
            "stride_dhp_g",
            "stride_dhp_m",
            "stride_dho_b",
            "stride_dho_m",
            "stride_dbp_s",
            "stride_dbp_n",
            "stride_dbo_n",
        ]
    )
    def _reduce_dh_db_fused_kernel(
        dh_part_ptr,
        dh_out_ptr,
        lora_slots_ptr,
        db_part_ptr,
        db_out_ptr,
        scaling,
        N,
        N_DB,
        R,
        N_DH_BLOCKS,
        DH_BLOCKS_PER_LORA,
        SPLIT_M,
        stride_dhp_g,
        stride_dhp_m,
        stride_dho_b,
        stride_dho_m,
        stride_dbp_s,
        stride_dbp_n,
        stride_dbo_n,
        BLOCK_ROW: tl.constexpr,
        R_PAD: tl.constexpr,
        REDUCE_DH: tl.constexpr,
        REDUCE_DB: tl.constexpr,
        RETURN_BATCHED_DH: tl.constexpr,
    ):
        """Single-launch atomic-free FP32 reduction of ``dH_partials -> scaling * dH`` and ``dB_partials -> dB``."""
        pid = tl.program_id(0).to(tl.int64)
        r_i64 = R.to(tl.int64)
        offs_r = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = offs_r < r_i64
        n_dh_blocks_i64 = N_DH_BLOCKS.to(tl.int64)

        if REDUCE_DH and pid < n_dh_blocks_i64:
            dh_per_lora = DH_BLOCKS_PER_LORA.to(tl.int64)
            lora_idx = pid // dh_per_lora
            row_blk = pid % dh_per_lora
            offs_m = row_blk * BLOCK_ROW + tl.arange(0, BLOCK_ROW).to(tl.int64)
            m_mask = offs_m < N.to(tl.int64)

            slot_start = tl.load(lora_slots_ptr + lora_idx * 2 + 0).to(tl.int64)
            n_slots = tl.load(lora_slots_ptr + lora_idx * 2 + 1).to(tl.int64)
            sdhp_g = stride_dhp_g.to(tl.int64)
            sdhp_m = stride_dhp_m.to(tl.int64)
            sdho_b = stride_dho_b.to(tl.int64)
            sdho_m = stride_dho_m.to(tl.int64)

            acc = tl.zeros((BLOCK_ROW, R_PAD), dtype=tl.float32)
            for s in range(n_slots):
                g = slot_start + s
                acc += tl.load(
                    dh_part_ptr + g * sdhp_g + offs_m[:, None] * sdhp_m + offs_r[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )

            dh_scaled = (acc * scaling).to(dh_out_ptr.dtype.element_ty)
            if RETURN_BATCHED_DH:
                out_ptrs = dh_out_ptr + lora_idx * sdho_b + offs_m[:, None] * sdho_m + offs_r[None, :]
            else:
                out_ptrs = dh_out_ptr + offs_m[:, None] * sdho_m + (lora_idx * r_i64 + offs_r[None, :])
            tl.store(out_ptrs, dh_scaled, mask=m_mask[:, None] & r_mask[None, :])
            return

        if REDUCE_DB:
            db_blk = pid - n_dh_blocks_i64
            offs_n = db_blk * BLOCK_ROW + tl.arange(0, BLOCK_ROW).to(tl.int64)
            n_mask = offs_n < N_DB.to(tl.int64)
            sdbp_s = stride_dbp_s.to(tl.int64)
            sdbp_n = stride_dbp_n.to(tl.int64)
            sdbo_n = stride_dbo_n.to(tl.int64)
            acc = tl.zeros((BLOCK_ROW, R_PAD), dtype=tl.float32)
            for s in range(SPLIT_M):
                acc += tl.load(
                    db_part_ptr + s * sdbp_s + offs_n[:, None] * sdbp_n + offs_r[None, :],
                    mask=n_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
            tl.store(
                db_out_ptr + offs_n[:, None] * sdbo_n + offs_r[None, :],
                acc.to(db_out_ptr.dtype.element_ty),
                mask=n_mask[:, None] & r_mask[None, :],
            )

    @triton.jit(
        do_not_specialize=[
            "N",
            "K",
            "R",
            "M_CHUNK",
            "stride_xm",
            "stride_dxbm",
            "stride_dhm",
            "stride_ar",
            "stride_dxom",
            "stride_da_s",
            "stride_da_r",
        ]
    )
    def _lora_bwd_da_dx_kernel(
        x_ptr,
        dx_base_ptr,
        dh_ptr,
        a_ptr,
        dx_out_ptr,
        da_out_ptr,
        scaling,
        N,
        K,
        R,
        M_CHUNK,
        stride_xm,
        stride_dxbm,
        stride_dhm,
        stride_ar,
        stride_dxom,
        stride_da_s,
        stride_da_r,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        R_PAD: tl.constexpr,
        DIRECT_DA: tl.constexpr,
        COMPUTE_DA: tl.constexpr,
        COMPUTE_DX: tl.constexpr,
        ALIGNED_K8: tl.constexpr = False,
        ALIGNED_R8: tl.constexpr = False,
    ):
        """128-bit aligned wide-x + wide-dX_base kernel computing ``dA`` partials and direct/in-place ``dX``."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)

        n_i64 = N.to(tl.int64)
        m_chunk_i64 = M_CHUNK.to(tl.int64)
        m_start = pid_s * m_chunk_i64
        m_end = tl.minimum(m_start + m_chunk_i64, n_i64)
        m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

        k_base = pid_k * BLOCK_K
        offs_k = k_base + tl.arange(0, BLOCK_K).to(tl.int64)
        k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_K8 else K.to(tl.int64)
        k_mask = offs_k < k_lim
        r_lim = tl.multiple_of(R.to(tl.int64), 8) if ALIGNED_R8 else R.to(tl.int64)
        offs_r = tl.arange(0, R_PAD).to(tl.int64)
        r_mask = offs_r < r_lim

        sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_K8 else stride_xm.to(tl.int64)
        sdxb = tl.multiple_of(stride_dxbm.to(tl.int64), 8) if ALIGNED_K8 else stride_dxbm.to(tl.int64)
        sdxo = tl.multiple_of(stride_dxom.to(tl.int64), 8) if ALIGNED_K8 else stride_dxom.to(tl.int64)
        sar = tl.multiple_of(stride_ar.to(tl.int64), 8) if ALIGNED_K8 else stride_ar.to(tl.int64)
        sdhm = tl.multiple_of(stride_dhm.to(tl.int64), 8) if ALIGNED_R8 else stride_dhm.to(tl.int64)
        sda_s = stride_da_s.to(tl.int64)
        sda_r = stride_da_r.to(tl.int64)

        if COMPUTE_DX:
            a_tile = tl.load(
                a_ptr + offs_r[:, None] * sar + offs_k[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
        if COMPUTE_DA:
            da_acc = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)

        for it in range(m_iters):
            offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = offs_m < m_end

            dh_tile = tl.load(
                dh_ptr + offs_m[:, None] * sdhm + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )

            if COMPUTE_DA:
                x_tile = tl.load(
                    x_ptr + offs_m[:, None] * sxm + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                da_acc = tl.dot(tl.trans(dh_tile), x_tile, da_acc, input_precision="ieee", out_dtype=tl.float32)

            if COMPUTE_DX:
                dx_delta = tl.dot(dh_tile, a_tile, input_precision="ieee", out_dtype=tl.float32)
                dx_b = tl.load(
                    dx_base_ptr + offs_m[:, None] * sdxb + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                dx_val = (dx_b + scaling * dx_delta).to(dx_out_ptr.dtype.element_ty)
                tl.store(
                    dx_out_ptr + offs_m[:, None] * sdxo + offs_k[None, :],
                    dx_val,
                    mask=m_mask[:, None] & k_mask[None, :],
                )

        if COMPUTE_DA:
            da_base = da_out_ptr if DIRECT_DA else (da_out_ptr + pid_s * sda_s)
            da_scaled = da_acc * scaling
            da_val = da_scaled.to(da_out_ptr.dtype.element_ty) if DIRECT_DA else da_scaled
            tl.store(
                da_base + offs_r[:, None] * sda_r + offs_k[None, :],
                da_val,
                mask=r_mask[:, None] & k_mask[None, :],
            )

    @triton.jit(do_not_specialize=["ROWS", "COLS", "SPLITS", "stride_ps", "stride_pr", "stride_or"])
    def _reduce_splits_2d_kernel(
        part_ptr,
        out_ptr,
        ROWS,
        COLS,
        SPLITS,
        stride_ps,
        stride_pr,
        stride_or,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Atomic-free FP32 reduction along dim 0 of ``[SPLITS, ROWS, COLS] -> [ROWS, COLS]`` (``BLOCK_C=32``)."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        r_mask = offs_r < ROWS.to(tl.int64)
        c_mask = offs_c < COLS.to(tl.int64)
        sps = stride_ps.to(tl.int64)
        spr = stride_pr.to(tl.int64)
        sor = stride_or.to(tl.int64)

        acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
        for s in range(SPLITS):
            acc += tl.load(
                part_ptr + s * sps + offs_r[:, None] * spr + offs_c[None, :],
                mask=r_mask[:, None] & c_mask[None, :],
                other=0.0,
            )

        tl.store(
            out_ptr + offs_r[:, None] * sor + offs_c[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=r_mask[:, None] & c_mask[None, :],
        )


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _choose_split_m(
    n_rows: int, block_m: int, n_col_blocks: int, *, target_ctas: int = 256, max_splits: int = 32
) -> tuple[int, int]:
    """Return ``(split_m, m_chunk)`` with ``split_m * m_chunk >= n_rows`` and every split non-empty."""
    n_m_tiles = math.ceil(n_rows / block_m)
    if n_m_tiles <= 1:
        return 1, max(block_m, n_rows)
    desired = max(1, math.ceil(target_ctas / max(1, n_col_blocks)))
    split_m = min(max_splits, n_m_tiles, desired)
    tiles_per_split = math.ceil(n_m_tiles / split_m)
    m_chunk = tiles_per_split * block_m
    actual_splits = math.ceil(n_rows / m_chunk)
    return actual_splits, m_chunk


def _max_reachable_split_m(
    n_col_blocks: int, *, target_ctas: int = 256, max_splits: int = 32, max_m_tiles: int | None = None
) -> int:
    """Return the exact closed-form upper bound on ``split_m`` returned by ``_choose_split_m`` across all ``M >= 1``."""
    desired = max(1, math.ceil(target_ctas / max(1, n_col_blocks)))
    upper = min(max_splits, desired)
    if max_m_tiles is not None:
        upper = min(upper, max(1, max_m_tiles))
    return upper


def _resolve_dy_group_n(
    r_pad: int, widths: Sequence[int], lora_dtype: torch.dtype = torch.bfloat16
) -> tuple[int, int]:
    """Select ``(g_n, group_n)`` along output columns for wide-dY ``dH/dB`` fusion."""
    if lora_dtype == torch.float32 and r_pad >= 64:
        return 1, _LORAFUSION_BLOCK_N
    g_n = 2 if (r_pad <= _LORAFUSION_MAX_RANK and max(widths) > _LORAFUSION_BLOCK_N) else 1
    return g_n, g_n * _LORAFUSION_BLOCK_N


def _resolve_dy_block_m(r_pad: int, g_n: int, lora_dtype: torch.dtype = torch.bfloat16) -> int:
    """Select ``BLOCK_M`` for wide-dY ``dH/dB`` fusion so ``G_N=2, R_PAD>=64`` stays register-spill-free (``STACK:0``)
    and fp32 wide-rank tiles stay within SM120's shared-memory limit."""
    if (g_n == 2 or lora_dtype == torch.float32) and r_pad >= 64:
        return _LORAFUSION_DY_BLOCK_M_WIDE_RANK
    return _LORAFUSION_BLOCK_M


def _resolve_dy_num_stages(
    r_pad: int, g_n: int, *, direct_dh: bool = False, lora_dtype: torch.dtype = torch.bfloat16
) -> int:
    """Select Triton pipeline stages for wide-dY ``dH/dB`` fusion: ``1`` when ``DIRECT_DH=True`` with
    ``G_N=2, R_PAD>=64`` or when ``lora_dtype==float32`` with ``R_PAD>=64`` so SMEM stays within SM120's 99 KB cap;
    ``2`` on all bf16/fp16 ``DIRECT_DH=False`` production paths."""
    if r_pad >= 64 and ((direct_dh and g_n == 2) or lora_dtype == torch.float32):
        return 1
    return 2


def _get_packed_bwd_tile_meta(
    out_splits: tuple[int, ...],
    group_n: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Return capture-safe cached ``(group_meta [TOTAL_G, 5], lora_slots [B, 2], total_g)`` int32 tensors."""
    key = (out_splits, group_n, device)
    cached = _packed_bwd_tile_meta_cache.get(key)
    if cached is not None:
        return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    group_rows: list[list[int]] = []
    lora_slots: list[list[int]] = []
    col_cursor = 0
    for lora_idx, width in enumerate(out_splits):
        slot_start = len(group_rows)
        n_groups = math.ceil(width / group_n)
        for g in range(n_groups):
            g_off = g * group_n
            col_len = min(group_n, width - g_off)
            group_rows.append([col_cursor + g_off, col_len, col_cursor + g_off, g_off, lora_idx])
        lora_slots.append([slot_start, n_groups])
        col_cursor += width
    group_meta = torch.tensor(group_rows, dtype=torch.int32, device=device)
    lora_slot_t = torch.tensor(lora_slots, dtype=torch.int32, device=device)
    total_g = len(group_rows)
    if len(_packed_bwd_tile_meta_cache) >= 64:
        _packed_bwd_tile_meta_cache.clear()
    _packed_bwd_tile_meta_cache[key] = (group_meta, lora_slot_t, total_g)
    return group_meta, lora_slot_t, total_g


def _reachable_lorafusion_bwd_specs(
    in_features: int,
    out_splits: Sequence[int],
    rank: int,
    *,
    use_dropout: bool,
    lora_dtype: torch.dtype = torch.bfloat16,
) -> tuple[
    tuple[int, int, bool, bool, bool, tuple[int, ...], int],
    tuple[tuple[int, int, int, int], ...],
]:
    """Compute every compile-time wide-dY ``(dH, dW_B)`` and dropout-free ``(dA, dX)`` specialization reachable
    across production sequence lengths (both ``M < 2048`` and ``M >= 2048``) for load-time precompilation."""
    splits_t = tuple(int(w) for w in out_splits)
    n_branches = len(splits_t)
    r_single = min(max(rank, 1), _LORAFUSION_MAX_RANK)
    r_pad_dy = max(16, _next_power_of_2(r_single))
    g_n, group_n = _resolve_dy_group_n(r_pad_dy, splits_t, lora_dtype)
    dy_block_m = _resolve_dy_block_m(r_pad_dy, g_n, lora_dtype)
    total_g = sum(math.ceil(w / group_n) for w in splits_t)
    direct_dh = n_branches == 1 and total_g == 1
    aligned_cols = all((w % 8) == 0 for w in splits_t) and (sum(splits_t) < (1 << 31))
    aligned_r8 = (r_single % 8) == 0 and (r_single < (1 << 31))

    target_dy = 256 if n_branches == 1 else 288
    max_splits_dy = 32 if n_branches == 1 else 24
    max_dy_splits = _max_reachable_split_m(total_g, target_ctas=target_dy, max_splits=max_splits_dy)
    dy_split_ms = tuple(range(1, max_dy_splits + 1))
    dy_spec = (r_pad_dy, g_n, direct_dh, aligned_cols, aligned_r8, dy_split_ms, dy_block_m)

    if use_dropout:
        return dy_spec, ()

    r_tot = n_branches * rank
    chunk_ranks = tuple(
        sorted({min(_LORAFUSION_MAX_RANK, r_tot - r0) for r0 in range(0, r_tot, _LORAFUSION_MAX_RANK)})
    )
    max_tiles_lt_2048 = math.ceil(2047 / _LORAFUSION_BLOCK_M)
    da_variants_set: set[tuple[int, int, int, int]] = set()
    for r_chunk in chunk_ranks:
        r_pad = max(16, _next_power_of_2(r_chunk))
        max_splits = 12 if r_pad <= 32 else 8
        for block_k, max_m_tiles in ((64, max_tiles_lt_2048), (128, None)):
            n_k_blocks = math.ceil(in_features / block_k)
            max_da_splits = _max_reachable_split_m(
                n_k_blocks, target_ctas=288, max_splits=max_splits, max_m_tiles=max_m_tiles
            )
            for split_m in range(1, max_da_splits + 1):
                da_variants_set.add((block_k, r_chunk, r_pad, split_m))
    return dy_spec, tuple(sorted(da_variants_set))


def _warm_packed_bwd_tile_meta(
    out_splits: Sequence[int], rank: int, device: torch.device, lora_dtype: torch.dtype = torch.bfloat16
) -> None:
    if not out_splits or rank < 1 or rank > _LORAFUSION_MAX_RANK:
        return
    splits_t = tuple(int(w) for w in out_splits)
    r_pad = max(16, _next_power_of_2(rank))
    _, group_n = _resolve_dy_group_n(r_pad, splits_t, lora_dtype)
    _get_packed_bwd_tile_meta(splits_t, group_n, device)


def _unpack_wb_runs_for_branches(
    lora_b_weights: Sequence[torch.Tensor],
    out_splits: Sequence[int],
    scalings: Sequence[float],
    lora_dtype: torch.dtype,
    packed_wb_runs: Sequence[torch.Tensor] | None,
) -> list[torch.Tensor]:
    """Return per-branch contiguous ``lora_dtype`` ``W_B`` views reusing cached ``packed_wb_runs`` with zero concat."""
    runs = _equal_width_runs(out_splits, scalings)
    use_cached = packed_wb_runs is not None and len(packed_wb_runs) == len(runs)
    b_list: list[torch.Tensor] = []
    for run_idx, (start, count, _, _, _) in enumerate(runs):
        if use_cached and packed_wb_runs is not None:
            run_t = packed_wb_runs[run_idx]
            if count == 1:
                b_list.append(run_t if run_t.stride(-1) == 1 else run_t.contiguous())
            else:
                for j in range(count):
                    b_j = run_t[j]
                    b_list.append(b_j if b_j.stride(-1) == 1 else b_j.contiguous())
        else:
            for j in range(count):
                w_b = lora_b_weights[start + j]
                w_c = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
                b_list.append(w_c if w_c.stride(-1) == 1 else w_c.contiguous())
    return b_list


def _equal_width_runs(out_splits: Sequence[int], scalings: Sequence[float]) -> list[tuple[int, int, int, int, float]]:
    """Partition branches into maximal contiguous ``(start, count, width, out_offset, scaling)`` runs
    sharing width and scaling so grouped LoRA-B / dH / dW_B dispatch batched cuBLAS ``baddbmm_`` / ``bmm``."""
    runs: list[tuple[int, int, int, int, float]] = []
    n = len(out_splits)
    i = 0
    out_offset = 0
    while i < n:
        width = out_splits[i]
        scaling = scalings[i]
        j = i + 1
        while j < n and out_splits[j] == width and scalings[j] == scaling:
            j += 1
        runs.append((i, j - i, width, out_offset, scaling))
        out_offset += (j - i) * width
        i = j
    return runs


def _as_batched_h(h_all: torch.Tensor, n_branches: int) -> torch.Tensor:
    """Return contiguous ``[B, M, R]`` view/tensor for ``n_branches >= 2`` (accepts both 3D and legacy 2D)."""
    if h_all.ndim == 3:
        return h_all if h_all.is_contiguous() else h_all.contiguous()
    return h_all.unflatten(1, (n_branches, h_all.shape[1] // n_branches)).transpose(0, 1).contiguous()


def _pack_and_cast_weights(weights: Sequence[torch.Tensor], out_dtype: torch.dtype) -> torch.Tensor:
    """Pack and cast 1..3 equal-shape 2D weights into a contiguous ``out_dtype`` buffer."""
    count = len(weights)
    if count == 1:
        w = weights[0]
        w_cast = w if w.dtype == out_dtype else w.to(out_dtype)
        return w_cast if w_cast.is_contiguous() else w_cast.contiguous()
    if weights[0].is_cuda and _HAS_TRITON and count <= _MAX_GROUP_BRANCHES:
        ws = [w if w.is_contiguous() else w.contiguous() for w in weights]
        rows, cols = ws[0].shape
        out = torch.empty((count, rows, cols), dtype=out_dtype, device=ws[0].device)
        numel = rows * cols
        if numel > 0:
            grid = (math.ceil(numel / _PACK_CAST_BLOCK),)
            _pack_cast_2d_kernel[grid](
                out,
                ws[0],
                ws[1],
                ws[2] if count >= 3 else ws[0],
                numel,
                N_TENSORS=count,
                BLOCK_SIZE=_PACK_CAST_BLOCK,
                num_warps=4,
            )
        return out
    return torch.stack([w if w.dtype == out_dtype else w.to(out_dtype) for w in weights], dim=0).contiguous()


def _philox_dropout_multi(
    x_2d: torch.Tensor,
    dropout_ps: Sequence[float],
    *,
    out_dtype: torch.dtype,
    seed_source: torch.Tensor,
    save_seed_snap: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Emit Philox-dropped ``[M, K]`` (for 1 branch) or contiguous ``[B, M, K]`` (for 2..3 branches) in ``out_dtype``."""
    n_branches = len(dropout_ps)
    m_rows, k_dim = x_2d.shape
    p_ik = [_dropout_inv_keep(dropout_ps[i]) if i < n_branches else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]

    if x_2d.is_cuda and _HAS_TRITON:
        x_c = x_2d.contiguous()
        out_buf = (
            torch.empty((m_rows, k_dim), dtype=out_dtype, device=x_c.device)
            if n_branches == 1
            else torch.empty((n_branches, m_rows, k_dim), dtype=out_dtype, device=x_c.device)
        )
        y0 = out_buf if n_branches == 1 else out_buf[0]
        y1 = out_buf[1] if n_branches >= 2 else y0
        y2 = out_buf[2] if n_branches >= 3 else y0
        seed_snap = torch.empty((1,), dtype=torch.int32, device=x_c.device) if save_seed_snap else seed_source
        numel = m_rows * k_dim
        if numel > 0:
            aligned_n8 = (
                qwen3_lorafusion_bwd_enabled()
                and x_c.element_size() in (2, 4)
                and out_buf.element_size() in (2, 4)
                and (numel % 8 == 0)
                and (numel < (1 << 31))
                and (x_c.data_ptr() % 16 == 0)
                and (y0.data_ptr() % 16 == 0)
                and (y1.data_ptr() % 16 == 0)
                and (y2.data_ptr() % 16 == 0)
            )
            grid = (math.ceil(numel / _PHILOX_CTA_ELEMS),)
            _philox_dropout_multi_fwd_kernel[grid](
                x_c,
                y0,
                y1,
                y2,
                seed_source,
                seed_snap,
                numel,
                p_ik[0][0],
                p_ik[0][1],
                p_ik[1][0],
                p_ik[1][1],
                p_ik[2][0],
                p_ik[2][1],
                N_BRANCHES=n_branches,
                SAVE_SEED_SNAP=save_seed_snap,
                GROUPS_PER_CTA=_PHILOX_GROUPS_PER_CTA,
                CHUNK=_PHILOX_CHUNK,
                ALIGNED_N8=aligned_n8,
                num_warps=8,
            )
        elif save_seed_snap:
            seed_snap.copy_(seed_source)
        return out_buf, seed_snap

    if x_2d.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Fused Philox LoRA dropout requires Triton on CUDA during CUDA Graph capture.")
    seed_snap = seed_source.detach().clone() if save_seed_snap else seed_source
    seed_int = int(seed_snap.item())
    x_f32 = x_2d.float()
    outs = []
    for idx in range(n_branches):
        if dropout_ps[idx] > 0.0:
            dmask = _cpu_philox_mask(seed_int * 3 + idx, m_rows, k_dim, dropout_ps[idx], x_2d.device)
            outs.append(torch.where(dmask > 0.0, x_f32 * dmask, 0.0).to(out_dtype))
        else:
            outs.append(x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype))
    out_buf = outs[0] if n_branches == 1 else torch.stack(outs, dim=0).contiguous()
    return out_buf, seed_snap


def fused_dropout_lora_a_fwd(
    x_2d: torch.Tensor,
    lora_a_weights: Sequence[torch.Tensor],
    dropout_ps: Sequence[float],
    *,
    lora_dtype: torch.dtype,
    seed_source: torch.Tensor | None,
    save_seed_snap: bool,
    saved_x_drops_out: list[torch.Tensor] | None = None,
    packed_wa_out: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``h_all`` (``[M, R]`` for 1 branch, contiguous ``[B, M, R]`` via batched cuBLAS ``bmm`` for 2..3
    branches) using single-read 4-chunk ``tl.rand4x`` Philox dropout and 1-launch pack+cast of ``W_A``."""
    n_branches = len(lora_a_weights)
    use_dropout = seed_source is not None and any(p > 0.0 for p in dropout_ps)

    if not use_dropout:
        x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
        wa_packed = _pack_and_cast_weights(lora_a_weights, lora_dtype)
        if packed_wa_out is not None:
            packed_wa_out.append(wa_packed)
        wa_cat = wa_packed if n_branches == 1 else wa_packed.reshape(-1, wa_packed.shape[-1])
        return torch.mm(x_lora, wa_cat.t()), None

    x_drops, seed_snap = _philox_dropout_multi(
        x_2d, dropout_ps, out_dtype=lora_dtype, seed_source=seed_source, save_seed_snap=save_seed_snap
    )
    if saved_x_drops_out is not None:
        saved_x_drops_out.append(x_drops)

    wa_packed = _pack_and_cast_weights(lora_a_weights, lora_dtype)
    if packed_wa_out is not None:
        packed_wa_out.append(wa_packed)

    if n_branches == 1:
        return torch.mm(x_drops, wa_packed.t()), seed_snap

    # One cuBLAS StridedBatched GEMM across all branches: [B, M, K] @ [B, K, R] -> [B, M, R].
    return torch.bmm(x_drops, wa_packed.transpose(1, 2)), seed_snap


def fused_grouped_lora_b_add(
    out_2d: torch.Tensor,
    h_all: torch.Tensor,
    lora_b_weights: Sequence[torch.Tensor],
    lora_b_biases: Sequence[torch.Tensor | None],
    out_splits: Sequence[int],
    scalings: Sequence[float],
    *,
    seed_counter: torch.Tensor | None = None,
    advance_seed_counter: bool = False,
    packed_wb_runs_out: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """In-place ``out_2d[:, off_b:off_b+N_b] += scaling_b * (h_b @ W_{B,b}^T + b_{B,b})`` using native cuBLAS
    ``baddbmm_`` across equal-width runs (e.g. Gate+Up, K+V) and ``addmm_`` for singleton widths."""
    n_branches = len(out_splits)
    lora_dtype = h_all.dtype
    target = out_2d if out_2d.dtype == lora_dtype else out_2d.to(lora_dtype)
    h_batched = h_all if n_branches == 1 else _as_batched_h(h_all, n_branches)

    for start, count, width, out_offset, scaling in _equal_width_runs(out_splits, scalings):
        if count == 1:
            w_b = lora_b_weights[start]
            w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
            if packed_wb_runs_out is not None:
                packed_wb_runs_out.append(w_b_cast)
            h_slice = h_batched if n_branches == 1 else h_batched[start]
            out_slice = target if n_branches == 1 else target[:, out_offset : out_offset + width]
            out_slice.addmm_(h_slice, w_b_cast.t(), beta=1.0, alpha=scaling)
        else:
            wb_run = _pack_and_cast_weights(lora_b_weights[start : start + count], lora_dtype)
            if packed_wb_runs_out is not None:
                packed_wb_runs_out.append(wb_run)
            out_run = target[:, out_offset : out_offset + count * width].unflatten(1, (count, width)).transpose(0, 1)
            out_run.baddbmm_(h_batched[start : start + count], wb_run.transpose(1, 2), beta=1.0, alpha=scaling)

        for j in range(count):
            idx = start + j
            b_b = lora_b_biases[idx]
            if b_b is not None:
                b_b_cast = b_b if b_b.dtype == lora_dtype else b_b.to(lora_dtype)
                col_off = out_offset + j * width
                out_slice = target if n_branches == 1 else target[:, col_off : col_off + width]
                out_slice.add_(b_b_cast, alpha=scaling)

    if advance_seed_counter and seed_counter is not None:
        seed_counter.add_(1)
    if target is not out_2d:
        out_2d.copy_(target)
    return out_2d


def supports_lorafusion_bwd_dy_dh_db(
    grad_out_2d: torch.Tensor,
    h_all: torch.Tensor | None,
    lora_b_weights: Sequence[torch.Tensor],
    out_splits: Sequence[int],
    scalings: Sequence[float],
    lora_b_dtypes: Sequence[torch.dtype],
    need_w_b: Sequence[bool],
    *,
    lora_dtype: torch.dtype,
    compute_dh: bool = True,
) -> bool:
    """Whether ``(dH, dW_B)`` qualifies for 128-bit single-read wide-dY fusion on CUDA."""
    if not (qwen3_lorafusion_bwd_enabled() and _HAS_TRITON and grad_out_2d.is_cuda):
        return False
    n_branches = len(out_splits)
    if (
        n_branches < 1
        or n_branches > _MAX_GROUP_BRANCHES
        or len(lora_b_weights) != n_branches
        or not compute_dh
        or not all(need_w_b)
        or h_all is None
        or grad_out_2d.shape[0] <= 0
    ):
        return False
    if lora_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if len(set(scalings)) != 1 or len(set(lora_b_dtypes)) != 1:
        return False
    ranks = {int(w.shape[1]) for w in lora_b_weights}
    if len(ranks) != 1:
        return False
    rank = next(iter(ranks))
    if rank < 1 or rank > _LORAFUSION_MAX_RANK:
        return False
    r_pad = max(16, _next_power_of_2(rank))
    _, group_n = _resolve_dy_group_n(r_pad, out_splits, lora_dtype)
    total_g = sum(math.ceil(w / group_n) for w in out_splits)
    dh_part_bytes = total_g * grad_out_2d.shape[0] * rank * 4
    if total_g > 1 and dh_part_bytes > _LORAFUSION_MAX_DH_PART_BYTES:
        return False
    # Equal-width multi-branch projections (e.g. gate_up=(9728, 9728)) already pack into 2 batched cuBLAS bmm
    # calls; once FP32 dh_part exceeds L2 budget (>64 MB), fused B2's dh_part write+read traffic exceeds cuBLAS's
    # second dY read, so route those large-M shapes cleanly to packed batched cuBLAS.
    if (
        n_branches >= 2
        and len(set(out_splits)) == 1
        and total_g > 1
        and dh_part_bytes > _LORAFUSION_MAX_EQUAL_WIDTH_DH_PART_BYTES
    ):
        return False
    return not (
        n_branches >= 2
        and torch.cuda.is_current_stream_capturing()
        and (tuple(int(w) for w in out_splits), group_n, grad_out_2d.device) not in _packed_bwd_tile_meta_cache
    )


def fused_grouped_lora_bwd_dy_dh_db(
    grad_out_2d: torch.Tensor,
    h_all: torch.Tensor | None,
    lora_b_weights: Sequence[torch.Tensor],
    out_splits: Sequence[int],
    scalings: Sequence[float],
    lora_b_dtypes: Sequence[torch.dtype],
    need_w_b: Sequence[bool],
    *,
    lora_dtype: torch.dtype,
    compute_dh: bool = True,
    packed_wb_runs: Sequence[torch.Tensor] | None = None,
    return_batched_dh: bool = True,
    split_m_override: int | None = None,
) -> tuple[torch.Tensor | None, list[torch.Tensor | None]]:
    """Compute ``dH = scaling * (dY @ W_B)`` and ``dW_B = scaling * (dY^T @ h)`` in a single wide-``dY`` HBM pass.

    Dispatches 128-bit ``LDG.E.128`` (``LDG.E.U16 == 0``) single/packed wide-dY Triton kernels on CUDA when
    ``HALO_QWEN3_LORAFUSION_BWD=1`` and shapes/VRAM budget qualify; falls back cleanly to exact cuBLAS/CPU
    ``fused_grouped_lora_bwd_dh`` + ``fused_grouped_lora_bwd_db`` otherwise.
    """
    n_branches = len(out_splits)
    any_db = any(need_w_b)
    if not compute_dh and not any_db:
        return None, [None] * n_branches

    if not supports_lorafusion_bwd_dy_dh_db(
        grad_out_2d,
        h_all,
        lora_b_weights,
        out_splits,
        scalings,
        lora_b_dtypes,
        need_w_b,
        lora_dtype=lora_dtype,
        compute_dh=compute_dh,
    ):
        dh_fb = (
            fused_grouped_lora_bwd_dh(
                grad_out_2d,
                lora_b_weights,
                out_splits,
                scalings,
                lora_dtype=lora_dtype,
                packed_wb_runs=packed_wb_runs,
            )
            if compute_dh
            else None
        )
        if dh_fb is not None and not return_batched_dh and n_branches >= 2 and dh_fb.ndim == 3:
            dh_fb = dh_fb.transpose(0, 1).reshape(grad_out_2d.shape[0], -1)
        db_fb = (
            fused_grouped_lora_bwd_db(grad_out_2d, h_all, out_splits, scalings, lora_b_dtypes, need_w_b)
            if (any_db and h_all is not None)
            else [None] * n_branches
        )
        return dh_fb, db_fb

    assert h_all is not None
    dy_c = (
        grad_out_2d
        if (grad_out_2d.dtype == lora_dtype and grad_out_2d.stride(-1) == 1)
        else grad_out_2d.to(lora_dtype).contiguous()
    )
    h_c = h_all if (h_all.dtype == lora_dtype and h_all.stride(-1) == 1) else h_all.to(lora_dtype).contiguous()
    b_list = _unpack_wb_runs_for_branches(lora_b_weights, out_splits, scalings, lora_dtype, packed_wb_runs)
    n_rows = dy_c.shape[0]
    rank = int(b_list[0].shape[1])
    scaling = float(scalings[0])
    db_dtype = lora_b_dtypes[0]
    r_pad = max(16, _next_power_of_2(rank))
    block_n = _LORAFUSION_BLOCK_N
    g_n, group_n = _resolve_dy_group_n(r_pad, out_splits, lora_dtype)
    block_m = _resolve_dy_block_m(r_pad, g_n, lora_dtype)
    splits_t = tuple(int(w) for w in out_splits)

    if n_branches == 1:
        n_out = splits_t[0]
        b_c = b_list[0]
        split_n = math.ceil(n_out / group_n)
        if split_m_override is not None:
            split_m = max(1, int(split_m_override))
            m_chunk = max(block_m, math.ceil(math.ceil(n_rows / block_m) / split_m) * block_m)
        else:
            split_m, m_chunk = _choose_split_m(n_rows, block_m, split_n, target_ctas=256, max_splits=32)
        direct_dh = split_n == 1
        direct_db = split_m == 1

        dh_out = torch.empty((n_rows, rank), device=dy_c.device, dtype=lora_dtype)
        db_out = torch.empty((n_out, rank), device=dy_c.device, dtype=db_dtype)
        dh_buf = dh_out if direct_dh else torch.empty((split_n, n_rows, rank), device=dy_c.device, dtype=torch.float32)
        db_buf = db_out if direct_db else torch.empty((split_m, n_out, rank), device=dy_c.device, dtype=torch.float32)

        meta = None if direct_dh else _get_packed_bwd_tile_meta((n_out,), group_n, dy_c.device)
        if not direct_dh and meta is None:
            dh_fb = fused_grouped_lora_bwd_dh(
                grad_out_2d, lora_b_weights, out_splits, scalings, lora_dtype=lora_dtype, packed_wb_runs=packed_wb_runs
            )
            db_fb = fused_grouped_lora_bwd_db(grad_out_2d, h_all, out_splits, scalings, lora_b_dtypes, need_w_b)
            return dh_fb, db_fb

        elem_ok = dy_c.element_size() in (2, 4)
        aligned_dym = (
            elem_ok and (dy_c.data_ptr() % 16 == 0) and (dy_c.stride(0) % 8 == 0) and (dy_c.stride(0) < (1 << 31))
        )
        aligned_bn = (
            elem_ok and (b_c.data_ptr() % 16 == 0) and (b_c.stride(0) % 8 == 0) and (b_c.stride(0) < (1 << 31))
        )
        aligned_n8 = elem_ok and (n_out % 8 == 0) and (n_out < (1 << 31))
        aligned_r8 = (
            elem_ok
            and (rank % 8 == 0)
            and (rank < (1 << 31))
            and (h_c.data_ptr() % 16 == 0)
            and (h_c.stride(0) % 8 == 0)
            and (h_c.stride(0) < (1 << 31))
        )
        _lora_bwd_dy_dh_db_single_kernel[(split_m, split_n)](
            dy_c,
            h_c,
            b_c,
            dh_buf,
            db_buf,
            scaling,
            n_rows,
            n_out,
            rank,
            m_chunk,
            dy_c.stride(0),
            h_c.stride(0),
            b_c.stride(0),
            dh_buf.stride(0) if not direct_dh else 0,
            dh_buf.stride(1) if not direct_dh else dh_buf.stride(0),
            db_buf.stride(0) if not direct_db else 0,
            db_buf.stride(1) if not direct_db else db_buf.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            G_N=g_n,
            R_PAD=r_pad,
            DIRECT_DH=direct_dh,
            DIRECT_DB=direct_db,
            COMPUTE_DH=True,
            COMPUTE_DB=True,
            ALIGNED_DYM=aligned_dym,
            ALIGNED_BN=aligned_bn,
            ALIGNED_N8=aligned_n8,
            ALIGNED_R8=aligned_r8,
            num_warps=8,
            num_stages=_resolve_dy_num_stages(r_pad, g_n, direct_dh=direct_dh, lora_dtype=lora_dtype),
        )
        reduce_dh = not direct_dh
        reduce_db = not direct_db
        if reduce_dh or reduce_db:
            block_row = _LORAFUSION_REDUCE_BLOCK_ROW
            dh_blocks = math.ceil(n_rows / block_row) if reduce_dh else 0
            db_blocks = math.ceil(n_out / block_row) if reduce_db else 0
            lora_slots = meta[1] if meta is not None else dy_c
            _reduce_dh_db_fused_kernel[(dh_blocks + db_blocks,)](
                dh_buf,
                dh_out,
                lora_slots,
                db_buf,
                db_out,
                scaling,
                n_rows,
                n_out,
                rank,
                dh_blocks,
                max(1, dh_blocks),
                split_m,
                dh_buf.stride(0) if reduce_dh else 0,
                dh_buf.stride(1) if reduce_dh else 0,
                0,
                dh_out.stride(0),
                db_buf.stride(0) if reduce_db else 0,
                db_buf.stride(1) if reduce_db else 0,
                db_out.stride(0),
                BLOCK_ROW=block_row,
                R_PAD=r_pad,
                REDUCE_DH=reduce_dh,
                REDUCE_DB=reduce_db,
                RETURN_BATCHED_DH=False,
                num_warps=4,
            )
        return dh_out, [db_out]

    meta = _get_packed_bwd_tile_meta(splits_t, group_n, dy_c.device)
    if meta is None:
        dh_fb = fused_grouped_lora_bwd_dh(
            grad_out_2d, lora_b_weights, out_splits, scalings, lora_dtype=lora_dtype, packed_wb_runs=packed_wb_runs
        )
        if not return_batched_dh and dh_fb.ndim == 3:
            dh_fb = dh_fb.transpose(0, 1).reshape(n_rows, -1)
        db_fb = fused_grouped_lora_bwd_db(grad_out_2d, h_all, out_splits, scalings, lora_b_dtypes, need_w_b)
        return dh_fb, db_fb

    group_meta, lora_slots, total_g = meta
    if split_m_override is not None:
        split_m = max(1, int(split_m_override))
        m_chunk = max(block_m, math.ceil(math.ceil(n_rows / block_m) / split_m) * block_m)
    else:
        split_m, m_chunk = _choose_split_m(n_rows, block_m, total_g, target_ctas=288, max_splits=24)
    n_db_total = sum(splits_t)
    direct_db = split_m == 1

    h_batched = h_c.ndim == 3
    stride_hb = h_c.stride(0) if h_batched else 0
    stride_hm = h_c.stride(1) if h_batched else h_c.stride(0)

    dh_all = (
        torch.empty((n_branches, n_rows, rank), device=dy_c.device, dtype=lora_dtype)
        if return_batched_dh
        else torch.empty((n_rows, n_branches * rank), device=dy_c.device, dtype=lora_dtype)
    )
    db_cat = torch.empty((n_db_total, rank), device=dy_c.device, dtype=db_dtype)
    dh_part = torch.empty((total_g, n_rows, rank), device=dy_c.device, dtype=torch.float32)
    db_buf = db_cat if direct_db else torch.empty((split_m, n_db_total, rank), device=dy_c.device, dtype=torch.float32)

    b0 = b_list[0]
    b1 = b_list[1]
    b2 = b_list[2] if n_branches >= 3 else b0

    elem_ok = dy_c.element_size() in (2, 4)
    aligned_cols = elem_ok and all((w % 8) == 0 for w in splits_t) and (n_db_total < (1 << 31))
    aligned_dym = (
        elem_ok and (dy_c.data_ptr() % 16 == 0) and (dy_c.stride(0) % 8 == 0) and (dy_c.stride(0) < (1 << 31))
    )
    aligned_bn = elem_ok and all(
        (b.data_ptr() % 16 == 0) and (b.stride(0) % 8 == 0) and (b.stride(0) < (1 << 31)) for b in b_list
    )
    aligned_r8 = (
        elem_ok
        and (rank % 8 == 0)
        and (rank < (1 << 31))
        and (h_c.data_ptr() % 16 == 0)
        and (stride_hm % 8 == 0)
        and (stride_hm < (1 << 31))
        and (not h_batched or ((stride_hb % 8 == 0) and (stride_hb < (1 << 31))))
    )
    _lora_bwd_dy_dh_db_packed_kernel[(split_m, total_g)](
        dy_c,
        h_c,
        b0,
        b1,
        b2,
        group_meta,
        dh_part,
        db_buf,
        scaling,
        n_rows,
        rank,
        m_chunk,
        dy_c.stride(0),
        stride_hb,
        stride_hm,
        b0.stride(0),
        b1.stride(0),
        b2.stride(0),
        dh_part.stride(0),
        dh_part.stride(1),
        db_buf.stride(0) if not direct_db else 0,
        db_buf.stride(1) if not direct_db else db_buf.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        G_N=g_n,
        R_PAD=r_pad,
        N_LORA=n_branches,
        H_BATCHED=h_batched,
        ALIGNED_COLS=aligned_cols,
        DIRECT_DB=direct_db,
        COMPUTE_DH=True,
        COMPUTE_DB=True,
        ALIGNED_DYM=aligned_dym,
        ALIGNED_BN=aligned_bn,
        ALIGNED_R8=aligned_r8,
        num_warps=8,
        num_stages=_resolve_dy_num_stages(r_pad, g_n, direct_dh=False, lora_dtype=lora_dtype),
    )

    block_row = _LORAFUSION_REDUCE_BLOCK_ROW
    dh_blocks_per_lora = math.ceil(n_rows / block_row)
    dh_blocks = n_branches * dh_blocks_per_lora
    reduce_db = not direct_db
    db_blocks = math.ceil(n_db_total / block_row) if reduce_db else 0
    _reduce_dh_db_fused_kernel[(dh_blocks + db_blocks,)](
        dh_part,
        dh_all,
        lora_slots,
        db_buf,
        db_cat,
        scaling,
        n_rows,
        n_db_total,
        rank,
        dh_blocks,
        dh_blocks_per_lora,
        split_m,
        dh_part.stride(0),
        dh_part.stride(1),
        dh_all.stride(0) if return_batched_dh else 0,
        dh_all.stride(1) if return_batched_dh else dh_all.stride(0),
        db_buf.stride(0) if reduce_db else 0,
        db_buf.stride(1) if reduce_db else 0,
        db_cat.stride(0),
        BLOCK_ROW=block_row,
        R_PAD=r_pad,
        REDUCE_DH=True,
        REDUCE_DB=reduce_db,
        RETURN_BATCHED_DH=return_batched_dh,
        num_warps=4,
    )
    return dh_all, list(db_cat.split(splits_t, dim=0))


def supports_lorafusion_bwd_da_dx(
    x_2d: torch.Tensor,
    dx_base: torch.Tensor | None,
    dh_2d: torch.Tensor,
    lora_a: torch.Tensor | None,
    *,
    compute_da: bool = True,
    compute_dx: bool = True,
) -> bool:
    """Whether dropout-free ``(dA, dX)`` qualifies for aligned wide-x/dX_base fusion with ``BLOCK_C=32`` split reduction."""
    if not (qwen3_lorafusion_bwd_enabled() and _HAS_TRITON and x_2d.is_cuda):
        return False
    if not (compute_da and compute_dx):
        return False
    if x_2d.ndim != 2 or dh_2d.ndim != 2 or x_2d.shape[0] <= 0 or dh_2d.shape[1] <= 0:
        return False
    if dx_base is None or lora_a is None:
        return False
    if x_2d.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return dx_base.dtype == x_2d.dtype and dh_2d.dtype == x_2d.dtype


def _fused_lora_bwd_da_dx_chunk(
    x_c: torch.Tensor,
    dx_base_c: torch.Tensor | None,
    dh_c: torch.Tensor,
    a_c: torch.Tensor | None,
    scaling: float,
    *,
    inplace: bool,
    compute_da: bool,
    compute_dx: bool,
    da_dtype: torch.dtype,
    block_k_override: int | None = None,
    split_m_override: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, k_dim = x_c.shape
    r_dim = dh_c.shape[1]
    r_pad = max(16, _next_power_of_2(r_dim))

    block_m = _LORAFUSION_BLOCK_M
    block_k = block_k_override if block_k_override is not None else (128 if n_rows >= 2048 else 64)
    n_k_blocks = math.ceil(k_dim / block_k)
    max_splits = 12 if r_pad <= 32 else 8
    if split_m_override is not None:
        split_m = max(1, int(split_m_override))
        m_chunk = max(block_m, math.ceil(math.ceil(n_rows / block_m) / split_m) * block_m)
    else:
        split_m, m_chunk = _choose_split_m(n_rows, block_m, n_k_blocks, target_ctas=288, max_splits=max_splits)
    direct_da = split_m == 1

    if compute_dx:
        assert dx_base_c is not None and a_c is not None
        dx_out = dx_base_c if inplace else torch.empty_like(dx_base_c)
    else:
        dx_out = None

    da_out = torch.empty((r_dim, k_dim), device=x_c.device, dtype=da_dtype) if compute_da else None
    da_buf = (
        (da_out if direct_da else torch.empty((split_m, r_dim, k_dim), device=x_c.device, dtype=torch.float32))
        if compute_da
        else x_c
    )

    elem_ok = x_c.element_size() in (2, 4)
    aligned_k8 = (
        elem_ok
        and (k_dim % 8) == 0
        and (k_dim < (1 << 31))
        and (x_c.data_ptr() % 16 == 0)
        and (x_c.stride(0) % 8 == 0)
        and (x_c.stride(0) < (1 << 31))
        and (
            not compute_dx
            or (
                dx_base_c is not None
                and dx_out is not None
                and a_c is not None
                and (dx_base_c.data_ptr() % 16 == 0)
                and (dx_base_c.stride(0) % 8 == 0)
                and (dx_base_c.stride(0) < (1 << 31))
                and (dx_out.data_ptr() % 16 == 0)
                and (dx_out.stride(0) % 8 == 0)
                and (dx_out.stride(0) < (1 << 31))
                and (a_c.data_ptr() % 16 == 0)
                and (a_c.stride(0) % 8 == 0)
                and (a_c.stride(0) < (1 << 31))
            )
        )
    )
    aligned_r8 = (
        elem_ok
        and (r_dim % 8) == 0
        and (r_dim < (1 << 31))
        and (dh_c.data_ptr() % 16 == 0)
        and (dh_c.stride(0) % 8 == 0)
        and (dh_c.stride(0) < (1 << 31))
    )
    _lora_bwd_da_dx_kernel[(split_m, n_k_blocks)](
        x_c,
        dx_base_c if (compute_dx and dx_base_c is not None) else x_c,
        dh_c,
        a_c if (compute_dx and a_c is not None) else x_c,
        dx_out if (compute_dx and dx_out is not None) else x_c,
        da_buf,
        float(scaling),
        n_rows,
        k_dim,
        r_dim,
        m_chunk,
        x_c.stride(0),
        dx_base_c.stride(0) if (compute_dx and dx_base_c is not None) else 0,
        dh_c.stride(0),
        a_c.stride(0) if (compute_dx and a_c is not None) else 0,
        dx_out.stride(0) if (compute_dx and dx_out is not None) else 0,
        da_buf.stride(0) if (compute_da and not direct_da) else 0,
        da_buf.stride(1) if (compute_da and not direct_da) else (da_buf.stride(0) if compute_da else 0),
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        R_PAD=r_pad,
        DIRECT_DA=direct_da,
        COMPUTE_DA=compute_da,
        COMPUTE_DX=compute_dx,
        ALIGNED_K8=aligned_k8,
        ALIGNED_R8=aligned_r8,
        num_warps=8,
        num_stages=2,
    )

    if compute_da and not direct_da and da_out is not None:
        block_r_red = min(32, r_pad)
        block_c_red = _LORAFUSION_REDUCE_BLOCK_C
        _reduce_splits_2d_kernel[(math.ceil(r_dim / block_r_red), math.ceil(k_dim / block_c_red))](
            da_buf,
            da_out,
            r_dim,
            k_dim,
            split_m,
            da_buf.stride(0),
            da_buf.stride(1),
            da_out.stride(0),
            BLOCK_R=block_r_red,
            BLOCK_C=block_c_red,
            num_warps=4,
        )
    return da_out, dx_out


def fused_lora_bwd_da_dx(
    x: torch.Tensor,
    dx_base: torch.Tensor | None,
    dh: torch.Tensor,
    lora_a: torch.Tensor | None,
    scaling: float = 1.0,
    *,
    inplace: bool = False,
    compute_da: bool = True,
    compute_dx: bool = True,
    da_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Aligned single-read ``dA = scaling * (dH^T @ x)`` + ``dX = dX_base + scaling * (dH @ A)``.

    Uses 128-bit ``LDG.E.128`` hints and ``BLOCK_C=32`` split reduction on CUDA when ``HALO_QWEN3_LORAFUSION_BWD=1``;
    chunks ranks ``> 64`` cleanly and provides an exact PyTorch fallback on CPU or when disabled.
    """
    if not compute_da and not compute_dx:
        return None, None
    lora_dtype = dh.dtype
    x_c = x if (x.dtype == lora_dtype and x.stride(-1) == 1) else x.to(lora_dtype).contiguous()
    dh_c = dh if dh.stride(-1) == 1 else dh.contiguous()
    dx_base_c: torch.Tensor | None = None
    if compute_dx:
        if dx_base is None or lora_a is None:
            raise ValueError("dx_base and lora_a are required when compute_dx=True")
        dx_base_c = dx_base if dx_base.stride(-1) == 1 else dx_base.contiguous()
    a_c = (
        (lora_a if (lora_a.dtype == lora_dtype and lora_a.stride(-1) == 1) else lora_a.to(lora_dtype).contiguous())
        if lora_a is not None
        else None
    )
    out_da_dtype = da_dtype if da_dtype is not None else (lora_a.dtype if lora_a is not None else x_c.dtype)
    n_rows, k_dim = x_c.shape
    r_tot = dh_c.shape[1]

    if n_rows == 0:
        da_zero = torch.zeros((r_tot, k_dim), device=x_c.device, dtype=out_da_dtype) if compute_da else None
        dx_empty = (
            (dx_base_c if inplace else torch.empty_like(dx_base_c)) if (compute_dx and dx_base_c is not None) else None
        )
        return da_zero, dx_empty

    if not (qwen3_lorafusion_bwd_enabled() and _HAS_TRITON and x_c.is_cuda):
        da_out: torch.Tensor | None = None
        if compute_da:
            da_out = torch.mm(dh_c.t(), x_c)
            if scaling != 1.0:
                da_out.mul_(scaling)
            if da_out.dtype != out_da_dtype:
                da_out = da_out.to(out_da_dtype)
        dx_out: torch.Tensor | None = None
        if compute_dx:
            assert dx_base_c is not None and a_c is not None
            dx_out = dx_base_c if inplace else dx_base_c.clone()
            if dx_out.dtype == lora_dtype:
                dx_out.addmm_(dh_c, a_c, beta=1.0, alpha=float(scaling))
            else:
                delta = torch.mm(dh_c, a_c)
                if scaling != 1.0:
                    delta.mul_(scaling)
                dx_out.add_(delta.to(dx_out.dtype))
        return da_out, dx_out

    if r_tot <= _LORAFUSION_MAX_RANK:
        return _fused_lora_bwd_da_dx_chunk(
            x_c,
            dx_base_c,
            dh_c,
            a_c,
            scaling,
            inplace=inplace,
            compute_da=compute_da,
            compute_dx=compute_dx,
            da_dtype=out_da_dtype,
        )

    da_chunks: list[torch.Tensor] = []
    cur_dx = dx_base_c
    for r0 in range(0, r_tot, _LORAFUSION_MAX_RANK):
        r1 = min(r0 + _LORAFUSION_MAX_RANK, r_tot)
        da_i, cur_dx = _fused_lora_bwd_da_dx_chunk(
            x_c,
            cur_dx,
            dh_c[:, r0:r1].contiguous(),
            a_c[r0:r1].contiguous() if a_c is not None else None,
            scaling,
            inplace=(inplace or r0 > 0),
            compute_da=compute_da,
            compute_dx=compute_dx,
            da_dtype=out_da_dtype,
        )
        if compute_da and da_i is not None:
            da_chunks.append(da_i)
    return (torch.cat(da_chunks, dim=0) if compute_da else None), cur_dx


def fused_grouped_lora_bwd_dh(
    grad_out_2d: torch.Tensor,
    lora_b_weights: Sequence[torch.Tensor],
    out_splits: Sequence[int],
    scalings: Sequence[float],
    *,
    lora_dtype: torch.dtype,
    packed_wb_runs: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute ``dH_all`` (``[M, R]`` for 1 branch, ``[B, M, R]`` for 2..3 branches) via cached ``packed_wb_runs``
    and batched cuBLAS ``bmm`` across equal-width runs (zero redundant ``W_B`` fp32->bf16 casts)."""
    n_branches = len(out_splits)
    m_rows = grad_out_2d.shape[0]
    rank = int(lora_b_weights[0].shape[1])
    g_lora = grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype)

    if n_branches == 1:
        if packed_wb_runs is not None and len(packed_wb_runs) == 1:
            w_b_cast = packed_wb_runs[0]
        else:
            w_b = lora_b_weights[0]
            w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
        dh = torch.mm(g_lora, w_b_cast)
        if scalings[0] != 1.0:
            dh.mul_(scalings[0])
        return dh

    dh_all = torch.empty((n_branches, m_rows, rank), dtype=lora_dtype, device=g_lora.device)
    same_scale = len(set(scalings)) == 1
    runs = _equal_width_runs(out_splits, scalings)
    use_cached = packed_wb_runs is not None and len(packed_wb_runs) == len(runs)
    for run_idx, (start, count, width, out_offset, scaling) in enumerate(runs):
        if count == 1:
            if use_cached and packed_wb_runs is not None:
                w_b_cast = packed_wb_runs[run_idx]
            else:
                w_b = lora_b_weights[start]
                w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
            dh_slice = dh_all[start]
            torch.mm(g_lora[:, out_offset : out_offset + width], w_b_cast, out=dh_slice)
            if not same_scale and scaling != 1.0:
                dh_slice.mul_(scaling)
        else:
            wb_run = (
                packed_wb_runs[run_idx]
                if (use_cached and packed_wb_runs is not None)
                else _pack_and_cast_weights(lora_b_weights[start : start + count], lora_dtype)
            )
            g_run = g_lora[:, out_offset : out_offset + count * width].unflatten(1, (count, width)).transpose(0, 1)
            dh_run = dh_all[start : start + count]
            torch.bmm(g_run, wb_run, out=dh_run)
            if not same_scale and scaling != 1.0:
                dh_run.mul_(scaling)
    if same_scale and scalings[0] != 1.0:
        dh_all.mul_(scalings[0])
    return dh_all


def fused_grouped_lora_bwd_db(
    grad_out_2d: torch.Tensor,
    h_all: torch.Tensor,
    out_splits: Sequence[int],
    scalings: Sequence[float],
    lora_b_dtypes: Sequence[torch.dtype],
    need_w_b: Sequence[bool],
) -> list[torch.Tensor | None]:
    """Compute ``dW_{B,b} = scaling_b * (dY_b^T @ h_b)`` via batched cuBLAS ``bmm`` across equal-width runs."""
    n_branches = len(out_splits)
    lora_dtype = h_all.dtype
    if not any(need_w_b):
        return [None] * n_branches

    g_lora = grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype)
    h_batched = h_all if n_branches == 1 else _as_batched_h(h_all, n_branches)
    # Scale the tiny [B, M, R] h_all once when all branches share a non-unit scaling.
    same_scale = len(set(scalings)) == 1
    h_work = h_batched * scalings[0] if (same_scale and scalings[0] != 1.0) else h_batched
    result: list[torch.Tensor | None] = [None] * n_branches

    for start, count, width, out_offset, scaling in _equal_width_runs(out_splits, scalings):
        if count >= 2 and all(need_w_b[start : start + count]) and len(set(lora_b_dtypes[start : start + count])) == 1:
            g_run = g_lora[:, out_offset : out_offset + count * width].unflatten(1, (count, width)).transpose(0, 1)
            dwb_run = torch.bmm(g_run.transpose(1, 2), h_work[start : start + count])
            if not same_scale and scaling != 1.0:
                dwb_run.mul_(scaling)
            target_dtype = lora_b_dtypes[start]
            if dwb_run.dtype != target_dtype:
                dwb_run = dwb_run.to(target_dtype)
            for j in range(count):
                result[start + j] = dwb_run[j]
            continue

        for j in range(count):
            idx = start + j
            if need_w_b[idx]:
                col_off = out_offset + j * width
                g_slice = g_lora if n_branches == 1 else g_lora[:, col_off : col_off + width]
                h_slice = h_work if n_branches == 1 else h_work[idx]
                dwb = torch.mm(g_slice.t(), h_slice)
                if not same_scale and scaling != 1.0:
                    dwb.mul_(scaling)
                if dwb.dtype != lora_b_dtypes[idx]:
                    dwb = dwb.to(lora_b_dtypes[idx])
                result[idx] = dwb
    return result


def fused_grouped_lora_bwd_da(
    grad_h_all: torch.Tensor,
    x_2d: torch.Tensor | None,
    dropout_ps: Sequence[float],
    lora_a_dtypes: Sequence[torch.dtype],
    need_w_a: Sequence[bool],
    *,
    seed_snap: torch.Tensor | None,
    saved_x_drops: torch.Tensor | Sequence[torch.Tensor] | None = None,
) -> list[torch.Tensor | None]:
    """Compute ``dW_{A,b} = dH_b^T @ dropout_b(x)`` via batched cuBLAS ``bmm`` across all grouped branches."""
    n_branches = len(dropout_ps)
    lora_dtype = grad_h_all.dtype
    if not any(need_w_a):
        return [None] * n_branches

    use_dropout = seed_snap is not None and any(p > 0.0 for p in dropout_ps)
    if not use_dropout:
        if x_2d is None:
            raise ValueError("x_2d must be provided when LoRA dropout is inactive")
        x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
        gh_2d = grad_h_all if grad_h_all.ndim == 2 else grad_h_all.transpose(0, 1).reshape(grad_h_all.shape[1], -1)
        rank = gh_2d.shape[1] // n_branches
        dwa_cat = torch.mm(gh_2d.t(), x_lora)
        result: list[torch.Tensor | None] = [None] * n_branches
        for idx in range(n_branches):
            if need_w_a[idx]:
                dwa = dwa_cat if n_branches == 1 else dwa_cat[idx * rank : (idx + 1) * rank]
                if dwa.dtype != lora_a_dtypes[idx]:
                    dwa = dwa.to(lora_a_dtypes[idx])
                result[idx] = dwa
        return result

    if saved_x_drops is not None:
        if isinstance(saved_x_drops, torch.Tensor):
            x_drops = saved_x_drops
        else:
            x_drops = saved_x_drops[0] if n_branches == 1 else torch.stack(list(saved_x_drops), dim=0)
    else:
        if x_2d is None:
            raise ValueError("x_2d must be provided when saved_x_drops is not cached")
        x_drops, _ = _philox_dropout_multi(
            x_2d, dropout_ps, out_dtype=lora_dtype, seed_source=seed_snap, save_seed_snap=False
        )

    if n_branches == 1:
        dwa = torch.mm(grad_h_all.t(), x_drops)
        if dwa.dtype != lora_a_dtypes[0]:
            dwa = dwa.to(lora_a_dtypes[0])
        return [dwa]

    gh_batched = _as_batched_h(grad_h_all, n_branches)
    if all(need_w_a) and len(set(lora_a_dtypes)) == 1:
        dwa_batched = torch.bmm(gh_batched.transpose(1, 2), x_drops)
        if dwa_batched.dtype != lora_a_dtypes[0]:
            dwa_batched = dwa_batched.to(lora_a_dtypes[0])
        return [dwa_batched[idx] for idx in range(n_branches)]

    result = [None] * n_branches
    for idx in range(n_branches):
        if need_w_a[idx]:
            dwa = torch.mm(gh_batched[idx].t(), x_drops[idx])
            if dwa.dtype != lora_a_dtypes[idx]:
                dwa = dwa.to(lora_a_dtypes[idx])
            result[idx] = dwa
    return result


def fused_grouped_lora_bwd_dx_add(
    grad_x_2d: torch.Tensor,
    grad_h_all: torch.Tensor,
    lora_a_weights: Sequence[torch.Tensor],
    dropout_ps: Sequence[float],
    *,
    seed_snap: torch.Tensor | None,
    packed_wa: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place ``grad_x_2d += sum_b mask_b * (dH_b @ W_{A,b})``.

    On CUDA ``bf16``/``fp16`` with ``K % 256 == 0``, fuses all branch GEMMs (reading cached ``lora_dtype``
    ``packed_wa`` when available), 4-chunk ``tl.rand4x`` masking, and in-place ``grad_x_2d`` accumulation into
    one SM120-tuned Tensor Core launch (``num_warps=4, num_stages=2``). Falls back cleanly to cuBLAS ``bmm``/``mm``
    + vectorized 4-chunk Triton mask-add (or bit-exact CPU Philox) for ``fp32`` / unaligned widths.
    """
    n_branches = len(lora_a_weights)
    m_rows, k_dim = grad_x_2d.shape
    lora_dtype = grad_h_all.dtype
    use_dropout = seed_snap is not None and any(p > 0.0 for p in dropout_ps)

    if not use_dropout:
        if packed_wa is not None:
            wa_cat = packed_wa if n_branches == 1 else packed_wa.reshape(-1, k_dim)
        else:
            wa_cast = [w if w.dtype == lora_dtype else w.to(lora_dtype) for w in lora_a_weights]
            wa_cat = wa_cast[0] if n_branches == 1 else torch.cat(wa_cast, dim=0)
        gh_2d = grad_h_all if grad_h_all.ndim == 2 else grad_h_all.transpose(0, 1).reshape(m_rows, -1)
        if grad_x_2d.dtype == lora_dtype:
            grad_x_2d.addmm_(gh_2d, wa_cat, beta=1.0, alpha=1.0)
        else:
            grad_x_2d.add_(torch.mm(gh_2d, wa_cat).to(grad_x_2d.dtype))
        return grad_x_2d

    dh_batched = (
        (grad_h_all if grad_h_all.is_contiguous() else grad_h_all.contiguous())
        if n_branches == 1
        else _as_batched_h(grad_h_all, n_branches)
    )
    rank = int(dh_batched.shape[-1])

    if (
        grad_x_2d.is_cuda
        and _HAS_TRITON
        and lora_dtype in (torch.bfloat16, torch.float16)
        and k_dim % _PHILOX_GROUP == 0
    ):
        dx_c = grad_x_2d if grad_x_2d.is_contiguous() else grad_x_2d.contiguous()
        if packed_wa is not None:
            wa_c = (
                [packed_wa if packed_wa.is_contiguous() else packed_wa.contiguous()]
                if n_branches == 1
                else [
                    packed_wa[i] if packed_wa[i].is_contiguous() else packed_wa[i].contiguous()
                    for i in range(n_branches)
                ]
            )
        else:
            wa_c = [w if w.is_contiguous() else w.contiguous() for w in lora_a_weights]
        p_ik = [_dropout_inv_keep(dropout_ps[i]) if i < n_branches else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]
        if m_rows > 0 and k_dim > 0:
            use_vec = qwen3_lorafusion_bwd_enabled()
            aligned_k8 = (
                use_vec
                and dx_c.element_size() in (2, 4)
                and (k_dim % 8 == 0)
                and (k_dim < (1 << 31))
                and (dx_c.data_ptr() % 16 == 0)
                and all(w.element_size() in (2, 4) and (w.data_ptr() % 16 == 0) for w in wa_c)
            )
            aligned_r8 = (
                use_vec
                and dh_batched.element_size() in (2, 4)
                and (rank % 8 == 0)
                and (rank < (1 << 31))
                and (dh_batched.data_ptr() % 16 == 0)
            )
            grid = (math.ceil(m_rows / _DX_FUSED_BLOCK_M), k_dim // _PHILOX_GROUP)
            _philox_dropout_bwd_dx_fused_gemm_kernel[grid](
                dx_c,
                dh_batched,
                wa_c[0],
                wa_c[1] if n_branches >= 2 else wa_c[0],
                wa_c[2] if n_branches >= 3 else wa_c[0],
                seed_snap,
                m_rows,
                k_dim,
                rank,
                p_ik[0][0],
                p_ik[0][1],
                p_ik[1][0],
                p_ik[1][1],
                p_ik[2][0],
                p_ik[2][1],
                N_BRANCHES=n_branches,
                BLOCK_M=_DX_FUSED_BLOCK_M,
                CHUNK=_PHILOX_CHUNK,
                BLOCK_R=_DX_FUSED_BLOCK_R,
                ALIGNED_K8=aligned_k8,
                ALIGNED_R8=aligned_r8,
                num_warps=8 if (n_branches >= 2 and use_vec) else 4,
                num_stages=2,
            )
        if dx_c is not grad_x_2d:
            grad_x_2d.copy_(dx_c)
        return grad_x_2d

    wa_packed = packed_wa if packed_wa is not None else _pack_and_cast_weights(lora_a_weights, lora_dtype)
    if n_branches == 1:
        dx_parts = [torch.mm(dh_batched, wa_packed)]
    else:
        dx_stacked = torch.bmm(dh_batched, wa_packed)
        dx_parts = [dx_stacked[idx] for idx in range(n_branches)]

    if grad_x_2d.is_cuda and _HAS_TRITON:
        dx_c = grad_x_2d if grad_x_2d.is_contiguous() else grad_x_2d.contiguous()
        p_ik = [_dropout_inv_keep(dropout_ps[i]) if i < n_branches else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]
        numel = m_rows * k_dim
        if numel > 0:
            aligned_n8 = (
                qwen3_lorafusion_bwd_enabled()
                and dx_c.element_size() in (2, 4)
                and (numel % 8 == 0)
                and (numel < (1 << 31))
                and (dx_c.data_ptr() % 16 == 0)
                and all(p.element_size() in (2, 4) and (p.data_ptr() % 16 == 0) for p in dx_parts)
            )
            grid = (math.ceil(numel / _PHILOX_CTA_ELEMS),)
            _philox_dropout_bwd_dx_add_kernel[grid](
                dx_c,
                dx_parts[0],
                dx_parts[1] if n_branches >= 2 else dx_parts[0],
                dx_parts[2] if n_branches >= 3 else dx_parts[0],
                seed_snap,
                numel,
                p_ik[0][0],
                p_ik[0][1],
                p_ik[1][0],
                p_ik[1][1],
                p_ik[2][0],
                p_ik[2][1],
                N_BRANCHES=n_branches,
                GROUPS_PER_CTA=_PHILOX_GROUPS_PER_CTA,
                CHUNK=_PHILOX_CHUNK,
                ALIGNED_N8=aligned_n8,
                num_warps=8,
            )
        if dx_c is not grad_x_2d:
            grad_x_2d.copy_(dx_c)
        return grad_x_2d

    if grad_x_2d.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Fused Philox LoRA backward dX requires Triton on CUDA during CUDA Graph capture.")
    seed_int = int(seed_snap.item())
    acc = grad_x_2d.float()
    for idx in range(n_branches):
        part = dx_parts[idx].float()
        if dropout_ps[idx] > 0.0:
            part = part * _cpu_philox_mask(seed_int * 3 + idx, m_rows, k_dim, dropout_ps[idx], grad_x_2d.device)
        acc = acc + part
    grad_x_2d.copy_(acc.to(grad_x_2d.dtype))
    return grad_x_2d


def warm_fused_lora_triton_kernels(
    *,
    device: torch.device,
    base_dtype: torch.dtype,
    lora_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    rank: int,
    n_branches: int,
    in_features: int,
    out_splits: Sequence[int],
    has_b_biases: Sequence[bool],
    use_dropout: bool,
) -> bool:
    """Precompile all Philox, pack-cast, and fused dX Triton kernels plus cuBLAS workspaces strictly before capture."""
    if not (_HAS_TRITON and device.type == "cuda" and qwen3_fused_lora_dropout_enabled()):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if (
        n_branches < 1
        or n_branches > _MAX_GROUP_BRANCHES
        or rank < 1
        or lora_dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or base_dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return False

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    lorafusion_bwd = qwen3_lorafusion_bwd_enabled()
    if lorafusion_bwd:
        _warm_packed_bwd_tile_meta(out_splits, rank, device, lora_dtype)
    aligned_dx = (in_features % _PHILOX_GROUP == 0) and lora_dtype in (torch.bfloat16, torch.float16)
    aligned_k8 = (in_features % 8) == 0 and (in_features < (1 << 31))
    run_sig = tuple(count for _, count, _, _, _ in _equal_width_runs(out_splits, tuple(1.0 for _ in out_splits)))
    if lorafusion_bwd:
        dy_spec, da_variants = _reachable_lorafusion_bwd_specs(
            in_features, out_splits, rank, use_dropout=use_dropout, lora_dtype=lora_dtype
        )
    else:
        dy_spec, da_variants = (), ()
    sig = (
        dev_idx,
        base_dtype,
        lora_dtype,
        weight_dtype,
        n_branches,
        rank,
        use_dropout,
        aligned_dx,
        aligned_k8,
        run_sig,
        lorafusion_bwd,
        dy_spec,
        da_variants,
    )
    if sig in _warmed_lora_triton_sigs:
        return True

    with torch.no_grad():
        m_probe = 128 if lorafusion_bwd else 64
        k_probe = _PHILOX_GROUP if aligned_dx else (64 if aligned_k8 else 62)
        r_probe = min(rank, _LORAFUSION_MAX_RANK)
        # Preserve exact equal-width run layout and compile-time G_N/DIRECT_DH/ALIGNED_COLS flags so
        # singleton, batched pack-cast + baddbmm_/bmm, and fused wide-dY / dA-dX paths compile before capture.
        probe_splits_list: list[int] = []
        if lorafusion_bwd:
            _, dy_gn, dy_direct_dh, dy_aligned_cols, _, dy_split_ms, dy_block_m = dy_spec
            small_widths = (64, 96, 128)
            for run_idx, run_count in enumerate(run_sig):
                if n_branches == 1:
                    base_w = (192 if dy_gn == 2 else 128) if dy_direct_dh else (512 if dy_gn == 2 else 256)
                elif dy_gn == 2:
                    base_w = 256 * (run_idx + 1)
                else:
                    base_w = small_widths[run_idx % len(small_widths)]
                w_probe = base_w if dy_aligned_cols else (base_w - 2)
                probe_splits_list.extend([w_probe] * run_count)
        else:
            dy_split_ms = ()
            dy_block_m = _LORAFUSION_BLOCK_M
            for run_idx, run_count in enumerate(run_sig):
                probe_splits_list.extend([64 * (run_idx + 1)] * run_count)
        probe_splits = tuple(probe_splits_list)
        total_out_probe = sum(probe_splits)

        x = torch.zeros((m_probe, k_probe), dtype=base_dtype, device=device)
        out = torch.zeros((m_probe, total_out_probe), dtype=base_dtype, device=device)
        wa_list = [torch.zeros((r_probe, k_probe), dtype=weight_dtype, device=device) for _ in range(n_branches)]
        wb_list = [torch.zeros((w, r_probe), dtype=weight_dtype, device=device) for w in probe_splits]
        bb_list = [
            torch.zeros((probe_splits[i],), dtype=weight_dtype, device=device) if has_b_biases[i] else None
            for i in range(n_branches)
        ]
        ps = tuple(0.05 if use_dropout else 0.0 for _ in range(n_branches))
        scalings = tuple(2.0 for _ in range(n_branches))
        counter = _get_lora_dropout_seed_counter(device)
        wb_dtypes = tuple(weight_dtype for _ in range(n_branches))
        all_true = tuple(True for _ in range(n_branches))

        def _warm_dy_splits(
            packed_wb_runs_arg: Sequence[torch.Tensor] | None, *, batched_h: bool, return_batched_dh: bool
        ) -> torch.Tensor:
            last_dh: torch.Tensor | None = None
            for sm in dy_split_ms:
                m_sm = max(dy_block_m, sm * dy_block_m)
                dy_sm = torch.zeros((m_sm, total_out_probe), dtype=base_dtype, device=device)
                h_sm = (
                    torch.zeros((n_branches, m_sm, r_probe), dtype=lora_dtype, device=device)
                    if (batched_h and n_branches > 1)
                    else torch.zeros((m_sm, n_branches * r_probe), dtype=lora_dtype, device=device)
                )
                last_dh, _ = fused_grouped_lora_bwd_dy_dh_db(
                    dy_sm,
                    h_sm,
                    wb_list,
                    probe_splits,
                    scalings,
                    wb_dtypes,
                    all_true,
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                    packed_wb_runs=packed_wb_runs_arg,
                    return_batched_dh=return_batched_dh,
                    split_m_override=sm,
                )
            assert last_dh is not None
            return last_dh

        if use_dropout:
            for save_snap in (True, False):
                packed_wa_out: list[torch.Tensor] = []
                packed_wb_runs_out: list[torch.Tensor] = []
                h_all, seed_snap = fused_dropout_lora_a_fwd(
                    x,
                    wa_list,
                    ps,
                    lora_dtype=lora_dtype,
                    seed_source=counter,
                    save_seed_snap=save_snap,
                    packed_wa_out=packed_wa_out,
                )
                fused_grouped_lora_b_add(
                    out,
                    h_all,
                    wb_list,
                    bb_list,
                    probe_splits,
                    scalings,
                    seed_counter=counter if save_snap else None,
                    advance_seed_counter=False,
                    packed_wb_runs_out=packed_wb_runs_out,
                )
                if lorafusion_bwd:
                    if save_snap:
                        _ = _warm_dy_splits(packed_wb_runs_out, batched_h=True, return_batched_dh=True)
                        # Pre-warm batched cuBLAS dH/dB fallback (used by wide equal-width gate_up above 64 MB dh_part).
                        _ = fused_grouped_lora_bwd_dh(
                            out,
                            wb_list,
                            probe_splits,
                            scalings,
                            lora_dtype=lora_dtype,
                            packed_wb_runs=packed_wb_runs_out,
                        )
                        _ = fused_grouped_lora_bwd_db(out, h_all, probe_splits, scalings, wb_dtypes, all_true)
                    dh_all, _ = fused_grouped_lora_bwd_dy_dh_db(
                        out,
                        h_all,
                        wb_list,
                        probe_splits,
                        scalings,
                        wb_dtypes,
                        all_true,
                        lora_dtype=lora_dtype,
                        compute_dh=True,
                        packed_wb_runs=packed_wb_runs_out,
                        return_batched_dh=True,
                    )
                    assert dh_all is not None
                else:
                    dh_all = fused_grouped_lora_bwd_dh(
                        out, wb_list, probe_splits, scalings, lora_dtype=lora_dtype, packed_wb_runs=packed_wb_runs_out
                    )
                    _ = fused_grouped_lora_bwd_db(out, h_all, probe_splits, scalings, wb_dtypes, all_true)
                _ = fused_grouped_lora_bwd_da(
                    dh_all,
                    x,
                    ps,
                    wb_dtypes,
                    all_true,
                    seed_snap=seed_snap,
                )
                # Warm both cached lora_dtype W_A (normal training) and raw weight_dtype W_A (down_proj / uncached).
                _ = fused_grouped_lora_bwd_dx_add(
                    x, dh_all, wa_list, ps, seed_snap=seed_snap, packed_wa=packed_wa_out[0]
                )
                if weight_dtype != lora_dtype:
                    _ = fused_grouped_lora_bwd_dx_add(x, dh_all, wa_list, ps, seed_snap=seed_snap)
        else:
            h_all, _ = fused_dropout_lora_a_fwd(
                x, wa_list, ps, lora_dtype=lora_dtype, seed_source=None, save_seed_snap=False
            )
            fused_grouped_lora_b_add(out, h_all, wb_list, bb_list, probe_splits, scalings)
            if lorafusion_bwd:
                _ = _warm_dy_splits(None, batched_h=False, return_batched_dh=False)
                _ = fused_grouped_lora_bwd_dh(out, wb_list, probe_splits, scalings, lora_dtype=lora_dtype)
                _ = fused_grouped_lora_bwd_db(out, h_all, probe_splits, scalings, wb_dtypes, all_true)
                if base_dtype == lora_dtype:
                    for block_k, r_chunk, _, split_m in da_variants:
                        m_da = max(_LORAFUSION_BLOCK_M, split_m * _LORAFUSION_BLOCK_M)
                        x_da = torch.zeros((m_da, k_probe), dtype=lora_dtype, device=device)
                        dx_da = torch.zeros((m_da, k_probe), dtype=lora_dtype, device=device)
                        dh_da = torch.zeros((m_da, r_chunk), dtype=lora_dtype, device=device)
                        wa_da = torch.zeros((r_chunk, k_probe), dtype=lora_dtype, device=device)
                        _ = _fused_lora_bwd_da_dx_chunk(
                            x_da,
                            dx_da,
                            dh_da,
                            wa_da,
                            1.0,
                            inplace=True,
                            compute_da=True,
                            compute_dx=True,
                            da_dtype=weight_dtype,
                            block_k_override=block_k,
                            split_m_override=split_m,
                        )
            else:
                dh_all = fused_grouped_lora_bwd_dh(out, wb_list, probe_splits, scalings, lora_dtype=lora_dtype)
                _ = fused_grouped_lora_bwd_dx_add(x, dh_all, wa_list, ps, seed_snap=None)

    _warmed_lora_triton_sigs.add(sig)
    return True
