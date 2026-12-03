"""Fused Triton Philox-dropout elementwise kernels paired with native cuBLAS grouped/single LoRA GEMMs (fwd A/B,
bwd dH/dB/dA/dX): zero saved dropout masks, zero fp32<->bf16 dropout casts, zero CopySlices/direct_copy launches,
zero slow Triton GEMMs, and exact deterministic CPU fallbacks."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Iterator, Sequence

import torch

from halo.env import lora_retain_dropped_operands_enabled, qwen3_fused_lora_dropout_enabled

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
    ):
        """Read ``x`` once with 128B-aligned 4-chunk ``tl.rand4x`` and emit 1..3 dropped outputs in ``lora_dtype``."""
        pid = tl.program_id(0).to(tl.int64)
        base_seed = tl.load(seed_src_ptr).to(tl.int32)
        if SAVE_SEED_SNAP:  # noqa: SIM102
            if pid == 0:
                tl.store(seed_snap_ptr, base_seed)

        zero_i64 = tl.zeros((), dtype=tl.int64)
        numel_i64 = zero_i64 + numel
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
    ):
        """Fallback 1D in-place ``dx_out += sum_b philox_mask(seed_snap * 3 + b) * d_b`` via 4-chunk ``tl.rand4x``."""
        pid = tl.program_id(0).to(tl.int64)
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)
        zero_i64 = tl.zeros((), dtype=tl.int64)
        numel_i64 = zero_i64 + numel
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
    def _lora_dx_subtile_dot(
        dh_ptr,
        wa_ptr,
        m_offs,
        m_mask,
        k_offs,
        r_dim,
        dh_branch_offset,
        stride_dhm,
        k_dim_i64,
        BLOCK_M: tl.constexpr,
        CHUNK: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Compute one ``[BLOCK_M, CHUNK]`` Tensor Core subtile of ``dH_b @ W_{A,b}`` with in-register weight cast."""
        part = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
        for r_start in range(0, r_dim, BLOCK_R):
            r_offs = r_start + tl.arange(0, BLOCK_R)
            r_mask = r_offs < r_dim
            dh = tl.load(
                dh_ptr + dh_branch_offset + m_offs[:, None] * stride_dhm + r_offs[None, :].to(tl.int64),
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            wa = tl.load(
                wa_ptr + r_offs[:, None].to(tl.int64) * k_dim_i64 + k_offs[None, :],
                mask=r_mask[:, None],
                other=0.0,
            ).to(dh.dtype)
            part = tl.dot(dh, wa, acc=part)
        return part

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
    ):
        """Fused Tensor Core ``dx_out += sum_b philox_mask(seed_snap * 3 + b) * (dH_b @ W_{A,b})``.

        Consumes contiguous ``dh_all [B, M, R]`` and cached ``lora_dtype`` ``W_A`` weights (2x smaller than fp32),
        hoists ``dx_out`` loads until store time to keep register pressure low, and reuses each ``dH`` tile across
        all 4 ``CHUNK`` subtiles when ``N_BRANCHES == 1``. Requires ``k_dim % (4 * CHUNK) == 0``.
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)

        zero_i64 = tl.zeros((), dtype=tl.int64)
        m_rows_i64 = zero_i64 + m_rows
        k_dim_i64 = zero_i64 + k_dim
        r_dim_i64 = zero_i64 + r_dim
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

        if N_BRANCHES == 1:
            p0_acc = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
            p1_acc = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
            p2_acc = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
            p3_acc = tl.zeros((BLOCK_M, CHUNK), dtype=tl.float32)
            for r_start in range(0, r_dim, BLOCK_R):
                r_offs = r_start + tl.arange(0, BLOCK_R)
                r_mask = r_offs < r_dim
                dh = tl.load(
                    dh_all_ptr + m_offs[:, None] * stride_dhm + r_offs[None, :].to(tl.int64),
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                r_base = r_offs[:, None].to(tl.int64) * k_dim_i64
                w0 = tl.load(wa0_ptr + r_base + k0[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
                p0_acc = tl.dot(dh, w0, acc=p0_acc)
                w1 = tl.load(wa0_ptr + r_base + k1[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
                p1_acc = tl.dot(dh, w1, acc=p1_acc)
                w2 = tl.load(wa0_ptr + r_base + k2[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
                p2_acc = tl.dot(dh, w2, acc=p2_acc)
                w3 = tl.load(wa0_ptr + r_base + k3[None, :], mask=r_mask[:, None], other=0.0).to(dh.dtype)
                p3_acc = tl.dot(dh, w3, acc=p3_acc)
            keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed * 3, q_id, p0)
            acc0 = tl.where(keep0, p0_acc * ik0, 0.0)
            acc1 = tl.where(keep1, p1_acc * ik0, 0.0)
            acc2 = tl.where(keep2, p2_acc * ik0, 0.0)
            acc3 = tl.where(keep3, p3_acc * ik0, 0.0)
        else:
            keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed * 3, q_id, p0)
            acc0 = tl.where(
                keep0,
                _lora_dx_subtile_dot(
                    dh_all_ptr, wa0_ptr, m_offs, m_mask, k0, r_dim, zero_i64, stride_dhm, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
                )
                * ik0,
                0.0,
            )
            acc1 = tl.where(
                keep1,
                _lora_dx_subtile_dot(
                    dh_all_ptr, wa0_ptr, m_offs, m_mask, k1, r_dim, zero_i64, stride_dhm, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
                )
                * ik0,
                0.0,
            )
            acc2 = tl.where(
                keep2,
                _lora_dx_subtile_dot(
                    dh_all_ptr, wa0_ptr, m_offs, m_mask, k2, r_dim, zero_i64, stride_dhm, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
                )
                * ik0,
                0.0,
            )
            acc3 = tl.where(
                keep3,
                _lora_dx_subtile_dot(
                    dh_all_ptr, wa0_ptr, m_offs, m_mask, k3, r_dim, zero_i64, stride_dhm, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
                )
                * ik0,
                0.0,
            )

            keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed * 3 + 1, q_id, p1)
            acc0 += tl.where(
                keep0,
                _lora_dx_subtile_dot(
                    dh_all_ptr,
                    wa1_ptr,
                    m_offs,
                    m_mask,
                    k0,
                    r_dim,
                    stride_dhb,
                    stride_dhm,
                    k_dim_i64,
                    BLOCK_M,
                    CHUNK,
                    BLOCK_R,
                )
                * ik1,
                0.0,
            )
            acc1 += tl.where(
                keep1,
                _lora_dx_subtile_dot(
                    dh_all_ptr,
                    wa1_ptr,
                    m_offs,
                    m_mask,
                    k1,
                    r_dim,
                    stride_dhb,
                    stride_dhm,
                    k_dim_i64,
                    BLOCK_M,
                    CHUNK,
                    BLOCK_R,
                )
                * ik1,
                0.0,
            )
            acc2 += tl.where(
                keep2,
                _lora_dx_subtile_dot(
                    dh_all_ptr,
                    wa1_ptr,
                    m_offs,
                    m_mask,
                    k2,
                    r_dim,
                    stride_dhb,
                    stride_dhm,
                    k_dim_i64,
                    BLOCK_M,
                    CHUNK,
                    BLOCK_R,
                )
                * ik1,
                0.0,
            )
            acc3 += tl.where(
                keep3,
                _lora_dx_subtile_dot(
                    dh_all_ptr,
                    wa1_ptr,
                    m_offs,
                    m_mask,
                    k3,
                    r_dim,
                    stride_dhb,
                    stride_dhm,
                    k_dim_i64,
                    BLOCK_M,
                    CHUNK,
                    BLOCK_R,
                )
                * ik1,
                0.0,
            )

            if N_BRANCHES >= 3:
                keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed * 3 + 2, q_id, p2)
                acc0 += tl.where(
                    keep0,
                    _lora_dx_subtile_dot(
                        dh_all_ptr,
                        wa2_ptr,
                        m_offs,
                        m_mask,
                        k0,
                        r_dim,
                        2 * stride_dhb,
                        stride_dhm,
                        k_dim_i64,
                        BLOCK_M,
                        CHUNK,
                        BLOCK_R,
                    )
                    * ik2,
                    0.0,
                )
                acc1 += tl.where(
                    keep1,
                    _lora_dx_subtile_dot(
                        dh_all_ptr,
                        wa2_ptr,
                        m_offs,
                        m_mask,
                        k1,
                        r_dim,
                        2 * stride_dhb,
                        stride_dhm,
                        k_dim_i64,
                        BLOCK_M,
                        CHUNK,
                        BLOCK_R,
                    )
                    * ik2,
                    0.0,
                )
                acc2 += tl.where(
                    keep2,
                    _lora_dx_subtile_dot(
                        dh_all_ptr,
                        wa2_ptr,
                        m_offs,
                        m_mask,
                        k2,
                        r_dim,
                        2 * stride_dhb,
                        stride_dhm,
                        k_dim_i64,
                        BLOCK_M,
                        CHUNK,
                        BLOCK_R,
                    )
                    * ik2,
                    0.0,
                )
                acc3 += tl.where(
                    keep3,
                    _lora_dx_subtile_dot(
                        dh_all_ptr,
                        wa2_ptr,
                        m_offs,
                        m_mask,
                        k3,
                        r_dim,
                        2 * stride_dhb,
                        stride_dhm,
                        k_dim_i64,
                        BLOCK_M,
                        CHUNK,
                        BLOCK_R,
                    )
                    * ik2,
                    0.0,
                )

        acc0 += tl.load(dx_out_ptr + dx0, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc1 += tl.load(dx_out_ptr + dx1, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc2 += tl.load(dx_out_ptr + dx2, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc3 += tl.load(dx_out_ptr + dx3, mask=m_mask[:, None], other=0.0).to(tl.float32)
        out_ty = dx_out_ptr.dtype.element_ty
        tl.store(dx_out_ptr + dx0, acc0.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx1, acc1.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx2, acc2.to(out_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx3, acc3.to(out_ty), mask=m_mask[:, None])


def _equal_width_runs(
    out_splits: Sequence[int], scalings: Sequence[float]
) -> list[tuple[int, int, int, int, float]]:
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
        if (
            count >= 2
            and all(need_w_b[start : start + count])
            and len(set(lora_b_dtypes[start : start + count])) == 1
        ):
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
        gh_2d = (
            grad_h_all
            if grad_h_all.ndim == 2
            else grad_h_all.transpose(0, 1).reshape(grad_h_all.shape[1], -1)
        )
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
        gh_2d = (
            grad_h_all
            if grad_h_all.ndim == 2
            else grad_h_all.transpose(0, 1).reshape(m_rows, -1)
        )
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
                num_warps=4,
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
    aligned_dx = (in_features % _PHILOX_GROUP == 0) and lora_dtype in (torch.bfloat16, torch.float16)
    run_sig = tuple(count for _, count, _, _, _ in _equal_width_runs(out_splits, tuple(1.0 for _ in out_splits)))
    sig = (dev_idx, base_dtype, lora_dtype, weight_dtype, n_branches, use_dropout, aligned_dx, run_sig)
    if sig in _warmed_lora_triton_sigs:
        return True

    with torch.no_grad():
        m_probe = 64
        k_probe = _PHILOX_GROUP if aligned_dx else 64
        r_probe = min(rank, 64)
        # Preserve exact equal-width run layout (e.g. (4096, 1024, 1024) -> (128, 64, 64)) so both
        # singleton addmm_/mm and batched count=2/3 pack-cast + baddbmm_/bmm paths compile before capture.
        probe_splits_list: list[int] = []
        for run_idx, run_count in enumerate(run_sig):
            w_probe = 64 * (run_idx + 1)
            probe_splits_list.extend([w_probe] * run_count)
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
                dh_all = fused_grouped_lora_bwd_dh(
                    out, wb_list, probe_splits, scalings, lora_dtype=lora_dtype, packed_wb_runs=packed_wb_runs_out
                )
                _ = fused_grouped_lora_bwd_db(
                    out,
                    h_all,
                    probe_splits,
                    scalings,
                    tuple(weight_dtype for _ in range(n_branches)),
                    tuple(True for _ in range(n_branches)),
                )
                _ = fused_grouped_lora_bwd_da(
                    dh_all,
                    x,
                    ps,
                    tuple(weight_dtype for _ in range(n_branches)),
                    tuple(True for _ in range(n_branches)),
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
            dh_all = fused_grouped_lora_bwd_dh(out, wb_list, probe_splits, scalings, lora_dtype=lora_dtype)
            _ = fused_grouped_lora_bwd_dx_add(x, dh_all, wa_list, ps, seed_snap=None)

    _warmed_lora_triton_sigs.add(sig)
    return True
