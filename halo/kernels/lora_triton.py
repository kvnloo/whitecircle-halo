"""Fused Triton Philox-dropout elementwise kernels paired with native cuBLAS grouped/single LoRA GEMMs (fwd A/B,
bwd dH/dB/dA/dX): zero saved dropout masks, zero fp32<->bf16 dropout casts, zero CopySlices/direct_copy launches,
zero slow Triton GEMMs, and exact deterministic CPU fallbacks."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Iterator, Sequence

import torch

from halo.env import qwen3_fused_lora_dropout_enabled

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

# Per-device GPU Philox epoch counters for static-CUDA-Graph-safe dropout.
_lora_dropout_seed_counters: dict[int, torch.Tensor] = {}
# Thread-local flag telling LoRA dropout to draw seeds from PyTorch RNG inside activation checkpointing.
_rng_local = threading.local()
# Warmed Triton kernel signatures so load-time warmup compiles each variant once.
_warmed_lora_triton_sigs: set[tuple] = set()


def _use_torch_rng_active() -> bool:
    return bool(getattr(_rng_local, "use_torch_rng", False))


@contextlib.contextmanager
def lora_dropout_checkpoint_rng_context() -> Iterator[None]:
    """Scope inside activation checkpointing so fused Philox dropout draws seeds from PyTorch's saved/restored RNG."""
    prev = getattr(_rng_local, "use_torch_rng", False)
    _rng_local.use_torch_rng = True
    try:
        yield
    finally:
        _rng_local.use_torch_rng = prev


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


def should_save_lora_x_drops(m_rows: int, *, grad_enabled: bool | None = None) -> bool:
    """Whether caching forward ``x_drops`` for backward ``dW_A`` avoids recomputation within tight VRAM bounds.

    Outside activation checkpointing (e.g. ``1024x1`` full-step CUDA Graph), caches up to ``M <= 2048`` (~1.25 GB).
    Inside Halo's recompute scope (``lora_dropout_checkpoint_rng_context``, active identically on both Pass 1 and
    Pass 2 of ``use_reentrant=False`` checkpointing), caches up to ``M <= 8192`` (~0.28 GB per live layer).
    Long-context runs (``16384x1`` / ``32768x1``) always recompute with zero extra VRAM.

    Callers inside ``torch.autograd.Function.forward`` must pass ``grad_enabled`` (e.g. ``bool(ctx.next_functions)``
    gated on ``lora_A`` needing grad) because PyTorch disables ``torch.is_grad_enabled()`` inside ``Function.forward``.
    """
    is_grad = torch.is_grad_enabled() if grad_enabled is None else grad_enabled
    if not is_grad:
        return False
    return m_rows <= 8192 if _use_torch_rng_active() else m_rows <= 2048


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

    @triton.jit
    def _lora_dx_subtile_dot(
        dh_ptr,
        wa_ptr,
        m_offs,
        m_mask,
        k_offs,
        r_dim,
        r_branch_offset,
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
                dh_ptr + m_offs[:, None] * stride_dhm + (r_branch_offset + r_offs[None, :]).to(tl.int64),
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

        Eliminates all intermediate ``dx_parts [M, K]`` HBM allocations/writes/reads and ``w_a.to(lora_dtype)``
        casts across 1..3 branches while matching the 4-chunk ``tl.rand4x`` forward mask bit-for-bit.
        Requires ``k_dim % (4 * CHUNK) == 0``.
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)

        zero_i64 = tl.zeros((), dtype=tl.int64)
        m_rows_i64 = zero_i64 + m_rows
        k_dim_i64 = zero_i64 + k_dim
        r_dim_i64 = zero_i64 + r_dim
        stride_dhm = r_dim_i64 * N_BRANCHES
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

        acc0 = tl.load(dx_out_ptr + dx0, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc1 = tl.load(dx_out_ptr + dx1, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc2 = tl.load(dx_out_ptr + dx2, mask=m_mask[:, None], other=0.0).to(tl.float32)
        acc3 = tl.load(dx_out_ptr + dx3, mask=m_mask[:, None], other=0.0).to(tl.float32)

        keep0, keep1, keep2, keep3 = _philox_dropout_keep4x(base_seed * 3, q_id, p0)
        acc0 += tl.where(
            keep0,
            _lora_dx_subtile_dot(
                dh_all_ptr, wa0_ptr, m_offs, m_mask, k0, r_dim, 0, stride_dhm, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
            )
            * ik0,
            0.0,
        )
        acc1 += tl.where(
            keep1,
            _lora_dx_subtile_dot(
                dh_all_ptr, wa0_ptr, m_offs, m_mask, k1, r_dim, 0, stride_dhm, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
            )
            * ik0,
            0.0,
        )
        acc2 += tl.where(
            keep2,
            _lora_dx_subtile_dot(
                dh_all_ptr, wa0_ptr, m_offs, m_mask, k2, r_dim, 0, stride_dhm, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
            )
            * ik0,
            0.0,
        )
        acc3 += tl.where(
            keep3,
            _lora_dx_subtile_dot(
                dh_all_ptr, wa0_ptr, m_offs, m_mask, k3, r_dim, 0, stride_dhm, k_dim_i64, BLOCK_M, CHUNK, BLOCK_R
            )
            * ik0,
            0.0,
        )

        if N_BRANCHES >= 2:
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
                    r_dim,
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
                    r_dim,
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
                    r_dim,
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
                    r_dim,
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
                    2 * r_dim,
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
                    2 * r_dim,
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
                    2 * r_dim,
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
                    2 * r_dim,
                    stride_dhm,
                    k_dim_i64,
                    BLOCK_M,
                    CHUNK,
                    BLOCK_R,
                )
                * ik2,
                0.0,
            )

        tl.store(dx_out_ptr + dx0, acc0.to(dx_out_ptr.dtype.element_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx1, acc1.to(dx_out_ptr.dtype.element_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx2, acc2.to(dx_out_ptr.dtype.element_ty), mask=m_mask[:, None])
        tl.store(dx_out_ptr + dx3, acc3.to(dx_out_ptr.dtype.element_ty), mask=m_mask[:, None])


def _philox_dropout_multi(
    x_2d: torch.Tensor,
    dropout_ps: Sequence[float],
    *,
    out_dtype: torch.dtype,
    seed_source: torch.Tensor,
    save_seed_snap: bool,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Emit ``len(dropout_ps)`` Philox-dropped ``[M, K]`` tensors in ``out_dtype`` reading ``x_2d`` once."""
    n_branches = len(dropout_ps)
    m_rows, k_dim = x_2d.shape
    p_ik = [_dropout_inv_keep(dropout_ps[i]) if i < n_branches else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]

    if x_2d.is_cuda and _HAS_TRITON:
        x_c = x_2d.contiguous()
        outs = [torch.empty((m_rows, k_dim), dtype=out_dtype, device=x_c.device) for _ in range(n_branches)]
        seed_snap = torch.empty((1,), dtype=torch.int32, device=x_c.device) if save_seed_snap else seed_source
        numel = m_rows * k_dim
        if numel > 0:
            grid = (math.ceil(numel / _PHILOX_CTA_ELEMS),)
            _philox_dropout_multi_fwd_kernel[grid](
                x_c,
                outs[0],
                outs[1] if n_branches >= 2 else outs[0],
                outs[2] if n_branches >= 3 else outs[0],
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
        return outs, seed_snap

    if x_2d.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Fused Philox LoRA dropout requires Triton on CUDA during CUDA Graph capture.")
    seed_snap = seed_source.detach().clone() if save_seed_snap else seed_source
    seed_int = int(seed_snap.item())
    x_f32 = x_2d.float()
    outs = []
    for idx in range(n_branches):
        if dropout_ps[idx] > 0.0:
            dmask = _cpu_philox_mask(seed_int * 3 + idx, m_rows, k_dim, dropout_ps[idx], x_2d.device)
            outs.append((x_f32 * dmask).to(out_dtype))
        else:
            outs.append(x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype))
    return outs, seed_snap


def fused_dropout_lora_a_fwd(
    x_2d: torch.Tensor,
    lora_a_weights: Sequence[torch.Tensor],
    dropout_ps: Sequence[float],
    *,
    lora_dtype: torch.dtype,
    seed_source: torch.Tensor | None,
    save_seed_snap: bool,
    saved_x_drops_out: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``h_all [M, B * R]`` using single-read 4-chunk ``tl.rand4x`` Philox dropout + native cuBLAS ``torch.mm``.

    Returns ``(h_all, seed_snap)`` where ``seed_snap`` is a 1-element int32 tensor holding the exact forward seed
    for backward mask regeneration (or ``None`` when dropout is inactive). When ``saved_x_drops_out`` is provided,
    appends the dropped branch inputs so backward ``dW_A`` can skip recomputation when VRAM allows.
    """
    n_branches = len(lora_a_weights)
    m_rows = x_2d.shape[0]
    rank = int(lora_a_weights[0].shape[0])
    use_dropout = seed_source is not None and any(p > 0.0 for p in dropout_ps)

    if not use_dropout:
        x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
        wa_cast = [w if w.dtype == lora_dtype else w.to(lora_dtype) for w in lora_a_weights]
        wa_cat = wa_cast[0] if n_branches == 1 else torch.cat(wa_cast, dim=0)
        return torch.mm(x_lora, wa_cat.t()), None

    x_drops, seed_snap = _philox_dropout_multi(
        x_2d, dropout_ps, out_dtype=lora_dtype, seed_source=seed_source, save_seed_snap=save_seed_snap
    )
    if saved_x_drops_out is not None:
        saved_x_drops_out.extend(x_drops)
    if n_branches == 1:
        w_a = lora_a_weights[0]
        w_a_cast = w_a if w_a.dtype == lora_dtype else w_a.to(lora_dtype)
        return torch.mm(x_drops[0], w_a_cast.t()), seed_snap

    h_all = torch.empty((m_rows, n_branches * rank), dtype=lora_dtype, device=x_2d.device)
    for idx in range(n_branches):
        w_a = lora_a_weights[idx]
        w_a_cast = w_a if w_a.dtype == lora_dtype else w_a.to(lora_dtype)
        torch.mm(x_drops[idx], w_a_cast.t(), out=h_all[:, idx * rank : (idx + 1) * rank])
    return h_all, seed_snap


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
) -> torch.Tensor:
    """In-place ``out_2d[:, off_b:off_b+N_b] += scaling_b * (h_b @ W_{B,b}^T + b_{B,b})`` via native cuBLAS
    ``addmm_`` (zero ``CopySlices`` / ``direct_copy`` overhead), advancing ``seed_counter`` after forward dropout."""
    n_branches = len(out_splits)
    rank = h_all.shape[1] // n_branches
    lora_dtype = h_all.dtype
    target = out_2d if out_2d.dtype == lora_dtype else out_2d.to(lora_dtype)
    out_offset = 0
    for idx in range(n_branches):
        width = out_splits[idx]
        w_b = lora_b_weights[idx]
        w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
        h_slice = h_all if n_branches == 1 else h_all[:, idx * rank : (idx + 1) * rank]
        out_slice = target if n_branches == 1 else target[:, out_offset : out_offset + width]
        out_slice.addmm_(h_slice, w_b_cast.t(), beta=1.0, alpha=scalings[idx])
        b_b = lora_b_biases[idx]
        if b_b is not None:
            b_b_cast = b_b if b_b.dtype == lora_dtype else b_b.to(lora_dtype)
            out_slice.add_(b_b_cast, alpha=scalings[idx])
        out_offset += width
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
) -> torch.Tensor:
    """Compute ``dH_all [M, B * R]`` where ``dH_b = scaling_b * (dY_b @ W_{B,b})`` via native cuBLAS ``torch.mm``."""
    n_branches = len(out_splits)
    m_rows = grad_out_2d.shape[0]
    rank = int(lora_b_weights[0].shape[1])
    g_lora = grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype)

    if n_branches == 1:
        w_b = lora_b_weights[0]
        w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
        dh = torch.mm(g_lora, w_b_cast)
        if scalings[0] != 1.0:
            dh.mul_(scalings[0])
        return dh

    dh_all = torch.empty((m_rows, n_branches * rank), dtype=lora_dtype, device=g_lora.device)
    same_scale = len(set(scalings)) == 1
    out_offset = 0
    for idx in range(n_branches):
        width = out_splits[idx]
        w_b = lora_b_weights[idx]
        w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
        dh_slice = dh_all[:, idx * rank : (idx + 1) * rank]
        torch.mm(g_lora[:, out_offset : out_offset + width], w_b_cast, out=dh_slice)
        if not same_scale and scalings[idx] != 1.0:
            dh_slice.mul_(scalings[idx])
        out_offset += width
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
    """Compute ``dW_{B,b} = scaling_b * (dY_b^T @ h_b)`` via native cuBLAS ``torch.mm``."""
    n_branches = len(out_splits)
    rank = h_all.shape[1] // n_branches
    lora_dtype = h_all.dtype
    if not any(need_w_b):
        return [None] * n_branches

    g_lora = grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype)
    # When all branches share a non-unit scaling (the common LoRA case), scale the tiny [M, B*R] h_all
    # once instead of launching B separate mul_ kernels on the much larger [N_b, R] weight gradients.
    same_scale = len(set(scalings)) == 1
    h_work = h_all * scalings[0] if (same_scale and scalings[0] != 1.0) else h_all
    result: list[torch.Tensor | None] = [None] * n_branches
    out_offset = 0
    for idx in range(n_branches):
        width = out_splits[idx]
        if need_w_b[idx]:
            g_slice = g_lora if n_branches == 1 else g_lora[:, out_offset : out_offset + width]
            h_slice = h_work if n_branches == 1 else h_work[:, idx * rank : (idx + 1) * rank]
            dwb = torch.mm(g_slice.t(), h_slice)
            if not same_scale and scalings[idx] != 1.0:
                dwb.mul_(scalings[idx])
            if dwb.dtype != lora_b_dtypes[idx]:
                dwb = dwb.to(lora_b_dtypes[idx])
            result[idx] = dwb
        out_offset += width
    return result


def fused_grouped_lora_bwd_da(
    grad_h_all: torch.Tensor,
    x_2d: torch.Tensor | None,
    dropout_ps: Sequence[float],
    lora_a_dtypes: Sequence[torch.dtype],
    need_w_a: Sequence[bool],
    *,
    seed_snap: torch.Tensor | None,
    saved_x_drops: Sequence[torch.Tensor] | None = None,
) -> list[torch.Tensor | None]:
    """Compute ``dW_{A,b} = dH_b^T @ dropout_b(x)`` using cached ``saved_x_drops`` or 4-chunk ``tl.rand4x`` recompute."""
    n_branches = len(dropout_ps)
    rank = grad_h_all.shape[1] // n_branches
    lora_dtype = grad_h_all.dtype
    if not any(need_w_a):
        return [None] * n_branches

    use_dropout = seed_snap is not None and any(p > 0.0 for p in dropout_ps)
    if not use_dropout:
        if x_2d is None:
            raise ValueError("x_2d must be provided when LoRA dropout is inactive")
        x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
        dwa_cat = torch.mm(grad_h_all.t(), x_lora)
        result: list[torch.Tensor | None] = [None] * n_branches
        for idx in range(n_branches):
            if need_w_a[idx]:
                dwa = dwa_cat if n_branches == 1 else dwa_cat[idx * rank : (idx + 1) * rank]
                if dwa.dtype != lora_a_dtypes[idx]:
                    dwa = dwa.to(lora_a_dtypes[idx])
                result[idx] = dwa
        return result

    if saved_x_drops is not None:
        x_drops = saved_x_drops
    else:
        if x_2d is None:
            raise ValueError("x_2d must be provided when saved_x_drops is not cached")
        x_drops, _ = _philox_dropout_multi(
            x_2d, dropout_ps, out_dtype=lora_dtype, seed_source=seed_snap, save_seed_snap=False
        )
    result = [None] * n_branches
    for idx in range(n_branches):
        if need_w_a[idx]:
            gh_slice = grad_h_all if n_branches == 1 else grad_h_all[:, idx * rank : (idx + 1) * rank]
            dwa = torch.mm(gh_slice.t(), x_drops[idx])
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
) -> torch.Tensor:
    """In-place ``grad_x_2d += sum_b mask_b * (dH_b @ W_{A,b})``.

    On CUDA ``bf16``/``fp16`` with ``K % 256 == 0``, fuses all branch GEMMs, in-register ``W_A`` casting, 4-chunk
    ``tl.rand4x`` masking, and in-place ``grad_x_2d`` accumulation into one Tensor Core Triton launch (zero
    intermediate ``dx_parts [M, K]`` HBM traffic). Falls back cleanly to cuBLAS ``torch.mm`` + vectorized 4-chunk
    Triton mask-add (or bit-exact CPU Philox) for ``fp32`` / unaligned widths.
    """
    n_branches = len(lora_a_weights)
    m_rows, k_dim = grad_x_2d.shape
    rank = grad_h_all.shape[1] // n_branches
    lora_dtype = grad_h_all.dtype
    use_dropout = seed_snap is not None and any(p > 0.0 for p in dropout_ps)

    if not use_dropout:
        wa_cast = [w if w.dtype == lora_dtype else w.to(lora_dtype) for w in lora_a_weights]
        wa_cat = wa_cast[0] if n_branches == 1 else torch.cat(wa_cast, dim=0)
        if grad_x_2d.dtype == lora_dtype:
            grad_x_2d.addmm_(grad_h_all, wa_cat, beta=1.0, alpha=1.0)
        else:
            grad_x_2d.add_(torch.mm(grad_h_all, wa_cat).to(grad_x_2d.dtype))
        return grad_x_2d

    if (
        grad_x_2d.is_cuda
        and _HAS_TRITON
        and lora_dtype in (torch.bfloat16, torch.float16)
        and k_dim % _PHILOX_GROUP == 0
    ):
        dx_c = grad_x_2d if grad_x_2d.is_contiguous() else grad_x_2d.contiguous()
        dh_c = grad_h_all if grad_h_all.is_contiguous() else grad_h_all.contiguous()
        wa_c = [w if w.is_contiguous() else w.contiguous() for w in lora_a_weights]
        p_ik = [_dropout_inv_keep(dropout_ps[i]) if i < n_branches else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]
        if m_rows > 0 and k_dim > 0:
            grid = (math.ceil(m_rows / _DX_FUSED_BLOCK_M), k_dim // _PHILOX_GROUP)
            _philox_dropout_bwd_dx_fused_gemm_kernel[grid](
                dx_c,
                dh_c,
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
                num_warps=8,
                num_stages=2,
            )
        if dx_c is not grad_x_2d:
            grad_x_2d.copy_(dx_c)
        return grad_x_2d

    wa_cast = [w if w.dtype == lora_dtype else w.to(lora_dtype) for w in lora_a_weights]
    dx_parts = [
        torch.mm(grad_h_all if n_branches == 1 else grad_h_all[:, idx * rank : (idx + 1) * rank], wa_cast[idx])
        for idx in range(n_branches)
    ]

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
    """Precompile the vectorized Philox-dropout + fused dX Triton kernels and prime cuBLAS workspaces before capture."""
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
    sig = (dev_idx, base_dtype, lora_dtype, weight_dtype, n_branches, use_dropout, aligned_dx)
    if sig in _warmed_lora_triton_sigs:
        return True

    with torch.no_grad():
        m_probe = 64
        k_probe = _PHILOX_GROUP if aligned_dx else 64
        r_probe = min(rank, 64)
        n_probe_each = 64
        probe_splits = tuple(n_probe_each for _ in range(n_branches))
        x = torch.zeros((m_probe, k_probe), dtype=base_dtype, device=device)
        out = torch.zeros((m_probe, n_probe_each * n_branches), dtype=base_dtype, device=device)
        wa_list = [torch.zeros((r_probe, k_probe), dtype=weight_dtype, device=device) for _ in range(n_branches)]
        wb_list = [torch.zeros((n_probe_each, r_probe), dtype=weight_dtype, device=device) for _ in range(n_branches)]
        bb_list = [
            torch.zeros((n_probe_each,), dtype=weight_dtype, device=device) if has_b_biases[i] else None
            for i in range(n_branches)
        ]
        ps = tuple(0.05 if use_dropout else 0.0 for _ in range(n_branches))
        scalings = tuple(2.0 for _ in range(n_branches))
        counter = _get_lora_dropout_seed_counter(device)

        if use_dropout:
            for save_snap in (True, False):
                h_all, seed_snap = fused_dropout_lora_a_fwd(
                    x,
                    wa_list,
                    ps,
                    lora_dtype=lora_dtype,
                    seed_source=counter,
                    save_seed_snap=save_snap,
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
                )
                dh_all = fused_grouped_lora_bwd_dh(out, wb_list, probe_splits, scalings, lora_dtype=lora_dtype)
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
