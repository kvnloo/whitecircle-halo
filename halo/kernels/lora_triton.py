"""Fused Triton Philox-dropout and grouped/single LoRA kernels (fwd A/B, bwd dH/dB/dA/dX) with zero intermediate
dropout, cast, copy, add, or cuBLASLt split-K reduce launches, plus exact deterministic CPU fallbacks."""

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
_MAX_TRITON_RANK = 128
_MIN_DOT_TILE = 16

# Per-device GPU Philox epoch counters for static-CUDA-Graph-safe dropout (advanced in-kernel with zero extra launches).
_lora_dropout_seed_counters: dict[int, torch.Tensor] = {}
# Thread-local flag telling LoRA dropout to draw seeds from PyTorch RNG inside activation checkpointing.
_rng_local = threading.local()
# Warmed Triton kernel signatures so load-time warmup compiles each variant once.
_warmed_lora_triton_sigs: set[tuple] = set()


def _next_pow2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _pad_rank(rank: int) -> int:
    return max(_MIN_DOT_TILE, _next_pow2(rank))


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
    the subsequent LoRA-B kernel advances in-place with zero extra kernel launches. Inside activation checkpointing
    (or ``no_grad`` / recompute), draws from PyTorch's RNG so ``preserve_rng_state=True`` reproduces the exact mask.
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
    """Whether ``lora_a_weights`` / ``lora_b_weights`` qualify for the fused Triton LoRA kernel path."""
    if not qwen3_fused_lora_dropout_enabled() or not _HAS_TRITON or not x_2d.is_cuda:
        return False
    count = len(lora_a_weights)
    if count < 1 or count > _MAX_GROUP_BRANCHES or len(lora_b_weights) != count:
        return False
    if lora_dtype not in (torch.bfloat16, torch.float16):
        return False
    if base_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    ranks = {int(w.shape[0]) for w in lora_a_weights}
    if len(ranks) != 1:
        return False
    rank = next(iter(ranks))
    if rank < 1 or rank > _MAX_TRITON_RANK:
        return False
    if len({w.dtype for w in lora_a_weights}) != 1 or len({w.dtype for w in lora_b_weights}) != 1:
        return False
    return all(w.is_cuda for w in lora_a_weights) and all(w.is_cuda for w in lora_b_weights)


def _dropout_inv_keep(p: float) -> tuple[float, float]:
    if p <= 0.0:
        return 0.0, 1.0
    if p >= 1.0:
        return 2.0, 0.0
    return float(p), 1.0 / (1.0 - float(p))


def _cpu_philox_mask(
    seed_val: int,
    rows: int,
    cols: int,
    p: float,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic integer-hash Bernoulli mask matching the exact ``(seed, elem_id)`` contract on CPU."""
    p_eff, inv_keep = _dropout_inv_keep(p)
    if p_eff <= 0.0:
        return torch.ones((rows, cols), dtype=torch.float32, device=device)
    if inv_keep == 0.0:
        return torch.zeros((rows, cols), dtype=torch.float32, device=device)
    idx = torch.arange(rows * cols, dtype=torch.int64, device=device)
    # SplitMix32-style deterministic bijective hash for exact forward/backward CPU parity testing.
    h = ((idx ^ (int(seed_val) * 0x9E3779B9)) & 0xFFFFFFFF).to(torch.int64)
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    u = (h.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    return torch.where(u >= p_eff, inv_keep, 0.0).reshape(rows, cols)


def _select_lora_a_tiles(n_branches: int, rank: int, m_rows: int) -> tuple[int, int, int]:
    r_pad = _pad_rank(rank)
    block_r = min(r_pad, 32)
    if m_rows > 2048:
        block_m = 64
    elif n_branches == 1:
        block_m = 16
    else:
        block_m = 32
    return block_m, block_r, 64


def _select_lora_b_tiles(rank: int) -> tuple[int, int, int]:
    r_pad = _pad_rank(rank)
    return 64, 128, min(r_pad, 64)


def _select_bwd_dh_tiles(n_branches: int, rank: int, m_rows: int) -> tuple[int, int, int]:
    r_pad = _pad_rank(rank)
    block_r = min(r_pad, 32)
    if m_rows > 2048:
        block_m = 64
    elif n_branches == 1:
        block_m = 16
    else:
        block_m = 32
    return block_m, block_r, 64


def _select_bwd_db_tiles(n_branches: int, total_n: int, rank: int) -> tuple[int, int, int]:
    r_pad = _pad_rank(rank)
    block_r = min(r_pad, 64)
    if total_n >= 16384:
        block_n = 64
    elif n_branches == 1 and total_n <= 4096:
        block_n = 16
    else:
        block_n = 32
    return block_n, block_r, 64


def _select_bwd_da_tiles(n_branches: int, k_dim: int, rank: int) -> tuple[int, int, int]:
    r_pad = _pad_rank(rank)
    block_r = min(r_pad, 64)
    if k_dim > 4096:
        block_k = 64
    elif n_branches == 1:
        block_k = 16
    else:
        block_k = 32
    return block_r, block_k, 64


def _select_bwd_dx_tiles(rank: int) -> tuple[int, int, int]:
    r_pad = _pad_rank(rank)
    return 64, 64, min(r_pad, 64)


if _HAS_TRITON:

    @triton.jit
    def _philox_dropout_mask(seed_i32, elem_id64, p, inv_keep):
        """Stateless Philox uniform Bernoulli mask matching ``(u >= p) * (1 / (1 - p))`` in registers."""
        lo32 = elem_id64.to(tl.uint32)
        hi32 = (elem_id64 >> 32).to(tl.uint32)
        elem_id = (lo32 ^ (hi32 * 0x9E3779B9)).to(tl.int32)
        u = tl.rand(seed_i32, elem_id)
        return tl.where(u >= p, inv_keep, 0.0)

    @triton.jit(do_not_specialize=["M", "K", "R"])
    def _fused_dropout_lora_a_fwd_kernel(
        x_ptr,
        wa0_ptr,
        wa1_ptr,
        wa2_ptr,
        h_ptr,
        seed_ptr,
        seed_snap_ptr,
        M,
        K,
        R,
        p0,
        inv_keep0,
        p1,
        inv_keep1,
        p2,
        inv_keep2,
        N_BRANCHES: tl.constexpr,
        USE_DROPOUT: tl.constexpr,
        SAVE_SEED_SNAP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused ``h_b = dropout(x, p_b, seed_b) @ W_{A,b}^T`` across 1..3 sibling branches without ``torch.cat``."""
        pid_m = tl.program_id(0)
        pid_br = tl.program_id(1)

        r_tiles = (R + BLOCK_R - 1) // BLOCK_R
        branch = pid_br // r_tiles
        r_tile = pid_br % r_tiles

        m_i64 = tl.zeros((), dtype=tl.int64) + M
        k_i64 = tl.zeros((), dtype=tl.int64) + K
        r_i64 = tl.zeros((), dtype=tl.int64) + R
        tot_r_i64 = r_i64 * N_BRANCHES

        if USE_DROPOUT:
            base_seed = tl.load(seed_ptr)
            if SAVE_SEED_SNAP:  # noqa: SIM102
                if pid_m == 0 and pid_br == 0:
                    tl.store(seed_snap_ptr, base_seed)
            seed_b = base_seed * 3 + branch
        else:
            seed_b = tl.zeros((), dtype=tl.int32)

        if N_BRANCHES == 1:
            p_b = p0
            inv_keep_b = inv_keep0
        elif N_BRANCHES == 2:
            if branch == 0:
                p_b = p0
                inv_keep_b = inv_keep0
            else:
                p_b = p1
                inv_keep_b = inv_keep1
        else:
            if branch == 0:
                p_b = p0
                inv_keep_b = inv_keep0
            elif branch == 1:
                p_b = p1
                inv_keep_b = inv_keep1
            else:
                p_b = p2
                inv_keep_b = inv_keep2

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_r = (r_tile * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        m_mask = offs_m < m_i64
        r_mask = offs_r < r_i64

        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        compute_ty = h_ptr.dtype.element_ty

        k0 = 0
        while k0 < K:
            offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_mask = offs_k < k_i64

            x_ptrs = x_ptr + offs_m[:, None] * k_i64 + offs_k[None, :]
            x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            if USE_DROPOUT:
                elem_id64 = offs_m[:, None] * k_i64 + offs_k[None, :]
                dmask = _philox_dropout_mask(seed_b, elem_id64, p_b, inv_keep_b)
                x_tile = (x_tile.to(tl.float32) * dmask).to(compute_ty)
            else:
                x_tile = x_tile.to(compute_ty)

            wa_offs = offs_r[None, :] * k_i64 + offs_k[:, None]
            wa_mask = r_mask[None, :] & k_mask[:, None]
            if N_BRANCHES == 1:
                wa_tile = tl.load(wa0_ptr + wa_offs, mask=wa_mask, other=0.0).to(compute_ty)
            elif N_BRANCHES == 2:
                if branch == 0:
                    wa_tile = tl.load(wa0_ptr + wa_offs, mask=wa_mask, other=0.0).to(compute_ty)
                else:
                    wa_tile = tl.load(wa1_ptr + wa_offs, mask=wa_mask, other=0.0).to(compute_ty)
            else:
                if branch == 0:
                    wa_tile = tl.load(wa0_ptr + wa_offs, mask=wa_mask, other=0.0).to(compute_ty)
                elif branch == 1:
                    wa_tile = tl.load(wa1_ptr + wa_offs, mask=wa_mask, other=0.0).to(compute_ty)
                else:
                    wa_tile = tl.load(wa2_ptr + wa_offs, mask=wa_mask, other=0.0).to(compute_ty)

            acc = tl.dot(x_tile, wa_tile, acc=acc)
            k0 += BLOCK_K

        h_col = branch * r_i64 + offs_r
        h_ptrs = h_ptr + offs_m[:, None] * tot_r_i64 + h_col[None, :]
        tl.store(h_ptrs, acc.to(compute_ty), mask=m_mask[:, None] & r_mask[None, :])

    @triton.jit(do_not_specialize=["M", "R", "N_tot", "N0", "N1", "N2", "t0", "t1"])
    def _fused_grouped_lora_b_add_kernel(
        out_ptr,
        h_ptr,
        wb0_ptr,
        wb1_ptr,
        wb2_ptr,
        bb0_ptr,
        bb1_ptr,
        bb2_ptr,
        seed_counter_ptr,
        M,
        R,
        N_tot,
        N0,
        N1,
        N2,
        t0,
        t1,
        alpha0,
        alpha1,
        alpha2,
        N_BRANCHES: tl.constexpr,
        HAS_B0: tl.constexpr,
        HAS_B1: tl.constexpr,
        HAS_B2: tl.constexpr,
        ADVANCE_SEED_COUNTER: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """In-place ``out[:, slice_b] += alpha_b * (h_b @ W_{B,b}^T + b_{B,b})`` across 1..3 branches."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        if ADVANCE_SEED_COUNTER:  # noqa: SIM102
            if pid_m == 0 and pid_n == 0:
                tl.store(seed_counter_ptr, tl.load(seed_counter_ptr) + 1)

        m_i64 = tl.zeros((), dtype=tl.int64) + M
        r_i64 = tl.zeros((), dtype=tl.int64) + R
        n_tot_i64 = tl.zeros((), dtype=tl.int64) + N_tot
        tot_r_i64 = r_i64 * N_BRANCHES

        if N_BRANCHES == 1:
            branch = 0
            local_tile = pid_n
            out_off = tl.zeros((), dtype=tl.int64)
            n_b = tl.zeros((), dtype=tl.int64) + N0
            alpha_b = alpha0
        elif N_BRANCHES == 2:
            if pid_n < t0:
                branch = 0
                local_tile = pid_n
                out_off = tl.zeros((), dtype=tl.int64)
                n_b = tl.zeros((), dtype=tl.int64) + N0
                alpha_b = alpha0
            else:
                branch = 1
                local_tile = pid_n - t0
                out_off = tl.zeros((), dtype=tl.int64) + N0
                n_b = tl.zeros((), dtype=tl.int64) + N1
                alpha_b = alpha1
        else:
            if pid_n < t0:
                branch = 0
                local_tile = pid_n
                out_off = tl.zeros((), dtype=tl.int64)
                n_b = tl.zeros((), dtype=tl.int64) + N0
                alpha_b = alpha0
            elif pid_n < t1:
                branch = 1
                local_tile = pid_n - t0
                out_off = tl.zeros((), dtype=tl.int64) + N0
                n_b = tl.zeros((), dtype=tl.int64) + N1
                alpha_b = alpha1
            else:
                branch = 2
                local_tile = pid_n - t1
                out_off = (tl.zeros((), dtype=tl.int64) + N0) + (tl.zeros((), dtype=tl.int64) + N1)
                n_b = tl.zeros((), dtype=tl.int64) + N2
                alpha_b = alpha2

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (local_tile * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        m_mask = offs_m < m_i64
        n_mask = offs_n < n_b

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        compute_ty = h_ptr.dtype.element_ty
        r_base = branch * r_i64

        r0 = 0
        while r0 < R:
            offs_r = (r0 + tl.arange(0, BLOCK_R)).to(tl.int64)
            r_mask = offs_r < r_i64

            h_ptrs = h_ptr + offs_m[:, None] * tot_r_i64 + (r_base + offs_r)[None, :]
            h_tile = tl.load(h_ptrs, mask=m_mask[:, None] & r_mask[None, :], other=0.0)

            wb_offs = offs_n[None, :] * r_i64 + offs_r[:, None]
            wb_mask = n_mask[None, :] & r_mask[:, None]
            if N_BRANCHES == 1:
                wb_tile = tl.load(wb0_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
            elif N_BRANCHES == 2:
                if branch == 0:
                    wb_tile = tl.load(wb0_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
                else:
                    wb_tile = tl.load(wb1_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
            else:
                if branch == 0:
                    wb_tile = tl.load(wb0_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
                elif branch == 1:
                    wb_tile = tl.load(wb1_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
                else:
                    wb_tile = tl.load(wb2_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)

            acc = tl.dot(h_tile, wb_tile, acc=acc)
            r0 += BLOCK_R

        acc = acc * alpha_b
        if HAS_B0:  # noqa: SIM102
            if branch == 0:
                bb = tl.load(bb0_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
                acc = acc + bb[None, :] * alpha_b
        if N_BRANCHES >= 2 and HAS_B1:  # noqa: SIM102
            if branch == 1:
                bb = tl.load(bb1_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
                acc = acc + bb[None, :] * alpha_b
        if N_BRANCHES >= 3 and HAS_B2:  # noqa: SIM102
            if branch == 2:
                bb = tl.load(bb2_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
                acc = acc + bb[None, :] * alpha_b

        out_ptrs = out_ptr + offs_m[:, None] * n_tot_i64 + (out_off + offs_n)[None, :]
        out_mask = m_mask[:, None] & n_mask[None, :]
        prev = tl.load(out_ptrs, mask=out_mask, other=0.0).to(tl.float32)
        tl.store(out_ptrs, (prev + acc).to(out_ptr.dtype.element_ty), mask=out_mask)

    @triton.jit(do_not_specialize=["M", "R", "N_tot", "N0", "N1", "N2"])
    def _fused_grouped_lora_bwd_dh_kernel(
        g_ptr,
        wb0_ptr,
        wb1_ptr,
        wb2_ptr,
        dh_ptr,
        M,
        R,
        N_tot,
        N0,
        N1,
        N2,
        alpha0,
        alpha1,
        alpha2,
        N_BRANCHES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused ``dH_b = alpha_b * (dY_b @ W_{B,b})`` across 1..3 branches without split-K or separate scaling."""
        pid_m = tl.program_id(0)
        pid_br = tl.program_id(1)

        r_tiles = (R + BLOCK_R - 1) // BLOCK_R
        branch = pid_br // r_tiles
        r_tile = pid_br % r_tiles

        m_i64 = tl.zeros((), dtype=tl.int64) + M
        r_i64 = tl.zeros((), dtype=tl.int64) + R
        n_tot_i64 = tl.zeros((), dtype=tl.int64) + N_tot
        tot_r_i64 = r_i64 * N_BRANCHES

        if N_BRANCHES == 1:
            out_off = tl.zeros((), dtype=tl.int64)
            n_b = N0
            alpha_b = alpha0
        elif N_BRANCHES == 2:
            if branch == 0:
                out_off = tl.zeros((), dtype=tl.int64)
                n_b = N0
                alpha_b = alpha0
            else:
                out_off = tl.zeros((), dtype=tl.int64) + N0
                n_b = N1
                alpha_b = alpha1
        else:
            if branch == 0:
                out_off = tl.zeros((), dtype=tl.int64)
                n_b = N0
                alpha_b = alpha0
            elif branch == 1:
                out_off = tl.zeros((), dtype=tl.int64) + N0
                n_b = N1
                alpha_b = alpha1
            else:
                out_off = (tl.zeros((), dtype=tl.int64) + N0) + (tl.zeros((), dtype=tl.int64) + N1)
                n_b = N2
                alpha_b = alpha2
        n_b_i64 = tl.zeros((), dtype=tl.int64) + n_b

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_r = (r_tile * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        m_mask = offs_m < m_i64
        r_mask = offs_r < r_i64

        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        compute_ty = dh_ptr.dtype.element_ty

        k0 = 0
        while k0 < n_b:
            offs_k = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_mask = offs_k < n_b_i64

            g_ptrs = g_ptr + offs_m[:, None] * n_tot_i64 + (out_off + offs_k)[None, :]
            g_tile = tl.load(g_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(compute_ty)

            wb_offs = offs_k[:, None] * r_i64 + offs_r[None, :]
            wb_mask = k_mask[:, None] & r_mask[None, :]
            if N_BRANCHES == 1:
                wb_tile = tl.load(wb0_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
            elif N_BRANCHES == 2:
                if branch == 0:
                    wb_tile = tl.load(wb0_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
                else:
                    wb_tile = tl.load(wb1_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
            else:
                if branch == 0:
                    wb_tile = tl.load(wb0_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
                elif branch == 1:
                    wb_tile = tl.load(wb1_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)
                else:
                    wb_tile = tl.load(wb2_ptr + wb_offs, mask=wb_mask, other=0.0).to(compute_ty)

            acc = tl.dot(g_tile, wb_tile, acc=acc)
            k0 += BLOCK_K

        acc = acc * alpha_b
        dh_ptrs = dh_ptr + offs_m[:, None] * tot_r_i64 + (branch * r_i64 + offs_r)[None, :]
        tl.store(dh_ptrs, acc.to(compute_ty), mask=m_mask[:, None] & r_mask[None, :])

    @triton.jit(do_not_specialize=["M", "R", "N_tot", "N0", "N1", "N2", "t0", "t1"])
    def _fused_grouped_lora_bwd_db_kernel(
        g_ptr,
        h_ptr,
        dwb0_ptr,
        dwb1_ptr,
        dwb2_ptr,
        M,
        R,
        N_tot,
        N0,
        N1,
        N2,
        t0,
        t1,
        alpha0,
        alpha1,
        alpha2,
        N_BRANCHES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused ``dW_{B,b} = alpha_b * (dY_b^T @ H_b)`` across 1..3 branches with zero split-K or intermediate scaling."""
        pid_n = tl.program_id(0)
        pid_r = tl.program_id(1)

        m_i64 = tl.zeros((), dtype=tl.int64) + M
        r_i64 = tl.zeros((), dtype=tl.int64) + R
        n_tot_i64 = tl.zeros((), dtype=tl.int64) + N_tot
        tot_r_i64 = r_i64 * N_BRANCHES

        if N_BRANCHES == 1:
            branch = 0
            local_tile = pid_n
            out_off = tl.zeros((), dtype=tl.int64)
            n_b = tl.zeros((), dtype=tl.int64) + N0
            alpha_b = alpha0
        elif N_BRANCHES == 2:
            if pid_n < t0:
                branch = 0
                local_tile = pid_n
                out_off = tl.zeros((), dtype=tl.int64)
                n_b = tl.zeros((), dtype=tl.int64) + N0
                alpha_b = alpha0
            else:
                branch = 1
                local_tile = pid_n - t0
                out_off = tl.zeros((), dtype=tl.int64) + N0
                n_b = tl.zeros((), dtype=tl.int64) + N1
                alpha_b = alpha1
        else:
            if pid_n < t0:
                branch = 0
                local_tile = pid_n
                out_off = tl.zeros((), dtype=tl.int64)
                n_b = tl.zeros((), dtype=tl.int64) + N0
                alpha_b = alpha0
            elif pid_n < t1:
                branch = 1
                local_tile = pid_n - t0
                out_off = tl.zeros((), dtype=tl.int64) + N0
                n_b = tl.zeros((), dtype=tl.int64) + N1
                alpha_b = alpha1
            else:
                branch = 2
                local_tile = pid_n - t1
                out_off = (tl.zeros((), dtype=tl.int64) + N0) + (tl.zeros((), dtype=tl.int64) + N1)
                n_b = tl.zeros((), dtype=tl.int64) + N2
                alpha_b = alpha2

        offs_n = (local_tile * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_r = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        n_mask = offs_n < n_b
        r_mask = offs_r < r_i64

        acc = tl.zeros((BLOCK_N, BLOCK_R), dtype=tl.float32)
        compute_ty = h_ptr.dtype.element_ty
        r_base = branch * r_i64

        m0 = 0
        while m0 < M:
            offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
            m_mask = offs_m < m_i64

            gt_ptrs = g_ptr + offs_m[None, :] * n_tot_i64 + (out_off + offs_n)[:, None]
            gt_tile = tl.load(gt_ptrs, mask=n_mask[:, None] & m_mask[None, :], other=0.0).to(compute_ty)

            h_ptrs = h_ptr + offs_m[:, None] * tot_r_i64 + (r_base + offs_r)[None, :]
            h_tile = tl.load(h_ptrs, mask=m_mask[:, None] & r_mask[None, :], other=0.0)

            acc = tl.dot(gt_tile, h_tile, acc=acc)
            m0 += BLOCK_M

        acc = acc * alpha_b
        dwb_offs = offs_n[:, None] * r_i64 + offs_r[None, :]
        dwb_mask = n_mask[:, None] & r_mask[None, :]
        if N_BRANCHES == 1:
            tl.store(dwb0_ptr + dwb_offs, acc.to(dwb0_ptr.dtype.element_ty), mask=dwb_mask)
        elif N_BRANCHES == 2:
            if branch == 0:
                tl.store(dwb0_ptr + dwb_offs, acc.to(dwb0_ptr.dtype.element_ty), mask=dwb_mask)
            else:
                tl.store(dwb1_ptr + dwb_offs, acc.to(dwb1_ptr.dtype.element_ty), mask=dwb_mask)
        else:
            if branch == 0:
                tl.store(dwb0_ptr + dwb_offs, acc.to(dwb0_ptr.dtype.element_ty), mask=dwb_mask)
            elif branch == 1:
                tl.store(dwb1_ptr + dwb_offs, acc.to(dwb1_ptr.dtype.element_ty), mask=dwb_mask)
            else:
                tl.store(dwb2_ptr + dwb_offs, acc.to(dwb2_ptr.dtype.element_ty), mask=dwb_mask)

    @triton.jit(do_not_specialize=["M", "K", "R"])
    def _fused_grouped_lora_bwd_da_kernel(
        dh_ptr,
        x_ptr,
        dwa0_ptr,
        dwa1_ptr,
        dwa2_ptr,
        seed_snap_ptr,
        M,
        K,
        R,
        p0,
        inv_keep0,
        p1,
        inv_keep1,
        p2,
        inv_keep2,
        N_BRANCHES: tl.constexpr,
        USE_DROPOUT: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused ``dW_{A,b} = dH_b^T @ dropout(x, p_b, seed_b)`` across 1..3 branches with zero split-K or saved masks."""
        pid_br = tl.program_id(0)
        pid_k = tl.program_id(1)

        r_tiles = (R + BLOCK_R - 1) // BLOCK_R
        branch = pid_br // r_tiles
        r_tile = pid_br % r_tiles

        m_i64 = tl.zeros((), dtype=tl.int64) + M
        k_i64 = tl.zeros((), dtype=tl.int64) + K
        r_i64 = tl.zeros((), dtype=tl.int64) + R
        tot_r_i64 = r_i64 * N_BRANCHES

        if USE_DROPOUT:
            base_seed = tl.load(seed_snap_ptr)
            seed_b = base_seed * 3 + branch
        else:
            seed_b = tl.zeros((), dtype=tl.int32)
        if N_BRANCHES == 1:
            p_b = p0
            inv_keep_b = inv_keep0
        elif N_BRANCHES == 2:
            if branch == 0:
                p_b = p0
                inv_keep_b = inv_keep0
            else:
                p_b = p1
                inv_keep_b = inv_keep1
        else:
            if branch == 0:
                p_b = p0
                inv_keep_b = inv_keep0
            elif branch == 1:
                p_b = p1
                inv_keep_b = inv_keep1
            else:
                p_b = p2
                inv_keep_b = inv_keep2

        offs_r = (r_tile * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        r_mask = offs_r < r_i64
        k_mask = offs_k < k_i64

        acc = tl.zeros((BLOCK_R, BLOCK_K), dtype=tl.float32)
        compute_ty = dh_ptr.dtype.element_ty
        r_base = branch * r_i64

        m0 = 0
        while m0 < M:
            offs_m = (m0 + tl.arange(0, BLOCK_M)).to(tl.int64)
            m_mask = offs_m < m_i64

            dht_ptrs = dh_ptr + offs_m[None, :] * tot_r_i64 + (r_base + offs_r)[:, None]
            dht_tile = tl.load(dht_ptrs, mask=r_mask[:, None] & m_mask[None, :], other=0.0)

            x_ptrs = x_ptr + offs_m[:, None] * k_i64 + offs_k[None, :]
            x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            if USE_DROPOUT:
                elem_id64 = offs_m[:, None] * k_i64 + offs_k[None, :]
                dmask = _philox_dropout_mask(seed_b, elem_id64, p_b, inv_keep_b)
                x_tile = (x_tile.to(tl.float32) * dmask).to(compute_ty)
            else:
                x_tile = x_tile.to(compute_ty)

            acc = tl.dot(dht_tile, x_tile, acc=acc)
            m0 += BLOCK_M

        dwa_offs = offs_r[:, None] * k_i64 + offs_k[None, :]
        dwa_mask = r_mask[:, None] & k_mask[None, :]
        if N_BRANCHES == 1:
            tl.store(dwa0_ptr + dwa_offs, acc.to(dwa0_ptr.dtype.element_ty), mask=dwa_mask)
        elif N_BRANCHES == 2:
            if branch == 0:
                tl.store(dwa0_ptr + dwa_offs, acc.to(dwa0_ptr.dtype.element_ty), mask=dwa_mask)
            else:
                tl.store(dwa1_ptr + dwa_offs, acc.to(dwa1_ptr.dtype.element_ty), mask=dwa_mask)
        else:
            if branch == 0:
                tl.store(dwa0_ptr + dwa_offs, acc.to(dwa0_ptr.dtype.element_ty), mask=dwa_mask)
            elif branch == 1:
                tl.store(dwa1_ptr + dwa_offs, acc.to(dwa1_ptr.dtype.element_ty), mask=dwa_mask)
            else:
                tl.store(dwa2_ptr + dwa_offs, acc.to(dwa2_ptr.dtype.element_ty), mask=dwa_mask)

    @triton.jit(do_not_specialize=["M", "K", "R"])
    def _fused_grouped_lora_bwd_dx_add_kernel(
        dx_ptr,
        dh_ptr,
        wa0_ptr,
        wa1_ptr,
        wa2_ptr,
        seed_snap_ptr,
        M,
        K,
        R,
        p0,
        inv_keep0,
        p1,
        inv_keep1,
        p2,
        inv_keep2,
        N_BRANCHES: tl.constexpr,
        USE_DROPOUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """In-place ``dX += sum_b mask_b * (dH_b @ W_{A,b})`` without ``masked_scale``, ``add``, or ``torch.cat``."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)

        m_i64 = tl.zeros((), dtype=tl.int64) + M
        k_i64 = tl.zeros((), dtype=tl.int64) + K
        r_i64 = tl.zeros((), dtype=tl.int64) + R
        tot_r_i64 = r_i64 * N_BRANCHES

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_k = (pid_k * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
        m_mask = offs_m < m_i64
        k_mask = offs_k < k_i64
        dx_mask = m_mask[:, None] & k_mask[None, :]
        dx_ptrs = dx_ptr + offs_m[:, None] * k_i64 + offs_k[None, :]

        acc = tl.load(dx_ptrs, mask=dx_mask, other=0.0).to(tl.float32)
        compute_ty = dh_ptr.dtype.element_ty
        base_seed = tl.load(seed_snap_ptr) if USE_DROPOUT else tl.zeros((), dtype=tl.int32)
        elem_id64 = offs_m[:, None] * k_i64 + offs_k[None, :]

        # Branch 0
        part0 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        r0 = 0
        while r0 < R:
            offs_r = (r0 + tl.arange(0, BLOCK_R)).to(tl.int64)
            r_mask = offs_r < r_i64
            dh_tile = tl.load(
                dh_ptr + offs_m[:, None] * tot_r_i64 + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            wa_tile = tl.load(
                wa0_ptr + offs_r[:, None] * k_i64 + offs_k[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(compute_ty)
            part0 = tl.dot(dh_tile, wa_tile, acc=part0)
            r0 += BLOCK_R
        if USE_DROPOUT:
            part0 = part0 * _philox_dropout_mask(base_seed * 3, elem_id64, p0, inv_keep0)
        acc = acc + part0

        if N_BRANCHES >= 2:
            part1 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
            r0 = 0
            while r0 < R:
                offs_r = (r0 + tl.arange(0, BLOCK_R)).to(tl.int64)
                r_mask = offs_r < r_i64
                dh_tile = tl.load(
                    dh_ptr + offs_m[:, None] * tot_r_i64 + (r_i64 + offs_r)[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                wa_tile = tl.load(
                    wa1_ptr + offs_r[:, None] * k_i64 + offs_k[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(compute_ty)
                part1 = tl.dot(dh_tile, wa_tile, acc=part1)
                r0 += BLOCK_R
            if USE_DROPOUT:
                part1 = part1 * _philox_dropout_mask(base_seed * 3 + 1, elem_id64, p1, inv_keep1)
            acc = acc + part1

        if N_BRANCHES >= 3:
            part2 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
            r0 = 0
            while r0 < R:
                offs_r = (r0 + tl.arange(0, BLOCK_R)).to(tl.int64)
                r_mask = offs_r < r_i64
                dh_tile = tl.load(
                    dh_ptr + offs_m[:, None] * tot_r_i64 + (2 * r_i64 + offs_r)[None, :],
                    mask=m_mask[:, None] & r_mask[None, :],
                    other=0.0,
                )
                wa_tile = tl.load(
                    wa2_ptr + offs_r[:, None] * k_i64 + offs_k[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(compute_ty)
                part2 = tl.dot(dh_tile, wa_tile, acc=part2)
                r0 += BLOCK_R
            if USE_DROPOUT:
                part2 = part2 * _philox_dropout_mask(base_seed * 3 + 2, elem_id64, p2, inv_keep2)
            acc = acc + part2

        tl.store(dx_ptrs, acc.to(dx_ptr.dtype.element_ty), mask=dx_mask)


def fused_dropout_lora_a_fwd(
    x_2d: torch.Tensor,
    lora_a_weights: Sequence[torch.Tensor],
    dropout_ps: Sequence[float],
    *,
    lora_dtype: torch.dtype,
    seed_source: torch.Tensor | None,
    save_seed_snap: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute ``h_all [M, B * R]`` with fused Philox dropout across 1..3 LoRA-A branches.

    Returns ``(h_all, seed_snap)`` where ``seed_snap`` is a 1-element int32 tensor holding the exact forward seed
    for backward mask regeneration (or ``None`` when dropout is inactive).
    """
    n_branches = len(lora_a_weights)
    m_rows, k_dim = x_2d.shape
    rank = int(lora_a_weights[0].shape[0])
    use_dropout = seed_source is not None and any(p > 0.0 for p in dropout_ps)
    p_ik = [_dropout_inv_keep(dropout_ps[i]) if i < n_branches else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]

    if x_2d.is_cuda and _HAS_TRITON and lora_dtype in (torch.bfloat16, torch.float16):
        x_c = x_2d.contiguous()
        wa_c = [w.contiguous() for w in lora_a_weights]
        wa0 = wa_c[0]
        wa1 = wa_c[1] if n_branches >= 2 else wa0
        wa2 = wa_c[2] if n_branches >= 3 else wa0
        h_all = torch.empty((m_rows, n_branches * rank), dtype=lora_dtype, device=x_c.device)
        dummy_seed = _get_lora_dropout_seed_counter(x_c.device)
        if use_dropout:
            seed_snap = (
                torch.empty((1,), dtype=torch.int32, device=x_c.device) if save_seed_snap else seed_source
            )
            seed_arg = seed_source
        else:
            seed_snap = None
            seed_arg = dummy_seed
        if m_rows > 0:
            block_m, block_r, block_k = _select_lora_a_tiles(n_branches, rank, m_rows)
            grid = (math.ceil(m_rows / block_m), n_branches * math.ceil(rank / block_r))
            _fused_dropout_lora_a_fwd_kernel[grid](
                x_c,
                wa0,
                wa1,
                wa2,
                h_all,
                seed_arg,
                seed_snap if seed_snap is not None else dummy_seed,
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
                USE_DROPOUT=use_dropout,
                SAVE_SEED_SNAP=save_seed_snap,
                BLOCK_M=block_m,
                BLOCK_R=block_r,
                BLOCK_K=block_k,
                num_warps=4,
                num_stages=2,
            )
        return h_all, seed_snap

    # Deterministic CPU / fallback reference matching exact per-branch Philox seed contract.
    seed_snap = seed_source.detach().clone() if (use_dropout and save_seed_snap) else seed_source
    seed_int = int(seed_snap.item()) if use_dropout and seed_snap is not None else 0
    x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
    parts: list[torch.Tensor] = []
    for idx in range(n_branches):
        w_a = lora_a_weights[idx]
        w_a_cast = w_a if w_a.dtype == lora_dtype else w_a.to(lora_dtype)
        if use_dropout and dropout_ps[idx] > 0.0:
            dmask = _cpu_philox_mask(seed_int * 3 + idx, m_rows, k_dim, dropout_ps[idx], x_2d.device)
            x_in = (x_2d.float() * dmask).to(lora_dtype)
        else:
            x_in = x_lora
        parts.append(torch.mm(x_in, w_a_cast.t()))
    return torch.cat(parts, dim=1), (seed_snap if use_dropout else None)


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
    """In-place ``out_2d[:, slice_b] += scaling_b * (h_b @ W_{B,b}^T + b_{B,b})`` across 1..3 branches."""
    n_branches = len(lora_b_weights)
    m_rows, n_tot = out_2d.shape
    rank = int(lora_b_weights[0].shape[1])

    if out_2d.is_cuda and _HAS_TRITON and h_all.dtype in (torch.bfloat16, torch.float16):
        out_c = out_2d if out_2d.is_contiguous() else out_2d.contiguous()
        h_c = h_all.contiguous()
        wb_c = [w.contiguous() for w in lora_b_weights]
        wb0 = wb_c[0]
        wb1 = wb_c[1] if n_branches >= 2 else wb0
        wb2 = wb_c[2] if n_branches >= 3 else wb0
        has_b = [lora_b_biases[i] is not None if i < n_branches else False for i in range(_MAX_GROUP_BRANCHES)]
        bb0 = lora_b_biases[0].contiguous() if has_b[0] else out_c
        bb1 = lora_b_biases[1].contiguous() if has_b[1] else out_c
        bb2 = lora_b_biases[2].contiguous() if has_b[2] else out_c
        ns = [int(out_splits[i]) if i < n_branches else 0 for i in range(_MAX_GROUP_BRANCHES)]
        alphas = [float(scalings[i]) if i < n_branches else 0.0 for i in range(_MAX_GROUP_BRANCHES)]
        block_m, block_n, block_r = _select_lora_b_tiles(rank)
        t0 = math.ceil(ns[0] / block_n)
        t1 = t0 + (math.ceil(ns[1] / block_n) if n_branches >= 2 else 0)
        total_n_tiles = t1 + (math.ceil(ns[2] / block_n) if n_branches >= 3 else 0)
        if m_rows > 0 and total_n_tiles > 0:
            grid = (math.ceil(m_rows / block_m), total_n_tiles)
            _fused_grouped_lora_b_add_kernel[grid](
                out_c,
                h_c,
                wb0,
                wb1,
                wb2,
                bb0,
                bb1,
                bb2,
                seed_counter if (advance_seed_counter and seed_counter is not None) else _get_lora_dropout_seed_counter(out_c.device),
                m_rows,
                rank,
                n_tot,
                ns[0],
                ns[1],
                ns[2],
                t0,
                t1,
                alphas[0],
                alphas[1],
                alphas[2],
                N_BRANCHES=n_branches,
                HAS_B0=has_b[0],
                HAS_B1=has_b[1],
                HAS_B2=has_b[2],
                ADVANCE_SEED_COUNTER=bool(advance_seed_counter and seed_counter is not None),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_R=block_r,
                num_warps=4,
                num_stages=2,
            )
        return out_c

    if advance_seed_counter and seed_counter is not None:
        seed_counter.add_(1)
    lora_dtype = h_all.dtype
    base_dtype = out_2d.dtype
    target = out_2d if base_dtype == lora_dtype else out_2d.to(lora_dtype)
    out_offset = 0
    for idx in range(n_branches):
        width = int(out_splits[idx])
        w_b = lora_b_weights[idx]
        w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
        h_slice = h_all[:, idx * rank : (idx + 1) * rank]
        out_slice = target[:, out_offset : out_offset + width]
        out_slice.addmm_(h_slice, w_b_cast.t(), beta=1.0, alpha=float(scalings[idx]))
        b_b = lora_b_biases[idx]
        if b_b is not None:
            b_b_cast = b_b if b_b.dtype == lora_dtype else b_b.to(lora_dtype)
            out_slice.add_(b_b_cast, alpha=float(scalings[idx]))
        out_offset += width
    if base_dtype != lora_dtype:
        out_2d.copy_(target.to(base_dtype))
    return out_2d


def fused_grouped_lora_bwd_dh(
    grad_out_2d: torch.Tensor,
    lora_b_weights: Sequence[torch.Tensor],
    out_splits: Sequence[int],
    scalings: Sequence[float],
    *,
    lora_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute contiguous ``grad_h_all [M, B * R]`` where ``grad_h_b = scaling_b * (grad_out_b @ W_{B,b})``."""
    n_branches = len(lora_b_weights)
    m_rows, n_tot = grad_out_2d.shape
    rank = int(lora_b_weights[0].shape[1])

    if grad_out_2d.is_cuda and _HAS_TRITON and lora_dtype in (torch.bfloat16, torch.float16):
        g_c = grad_out_2d.contiguous()
        wb_c = [w.contiguous() for w in lora_b_weights]
        wb0 = wb_c[0]
        wb1 = wb_c[1] if n_branches >= 2 else wb0
        wb2 = wb_c[2] if n_branches >= 3 else wb0
        ns = [int(out_splits[i]) if i < n_branches else 0 for i in range(_MAX_GROUP_BRANCHES)]
        alphas = [float(scalings[i]) if i < n_branches else 0.0 for i in range(_MAX_GROUP_BRANCHES)]
        dh_all = torch.empty((m_rows, n_branches * rank), dtype=lora_dtype, device=g_c.device)
        if m_rows > 0:
            block_m, block_r, block_k = _select_bwd_dh_tiles(n_branches, rank, m_rows)
            grid = (math.ceil(m_rows / block_m), n_branches * math.ceil(rank / block_r))
            _fused_grouped_lora_bwd_dh_kernel[grid](
                g_c,
                wb0,
                wb1,
                wb2,
                dh_all,
                m_rows,
                rank,
                n_tot,
                ns[0],
                ns[1],
                ns[2],
                alphas[0],
                alphas[1],
                alphas[2],
                N_BRANCHES=n_branches,
                BLOCK_M=block_m,
                BLOCK_R=block_r,
                BLOCK_K=block_k,
                num_warps=4,
                num_stages=2,
            )
        return dh_all

    g_lora = grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype)
    parts: list[torch.Tensor] = []
    out_offset = 0
    for idx in range(n_branches):
        width = int(out_splits[idx])
        w_b = lora_b_weights[idx]
        w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
        gh = torch.mm(g_lora[:, out_offset : out_offset + width], w_b_cast)
        if scalings[idx] != 1.0:
            gh.mul_(float(scalings[idx]))
        parts.append(gh)
        out_offset += width
    return torch.cat(parts, dim=1)


def fused_grouped_lora_bwd_db(
    grad_out_2d: torch.Tensor,
    h_all: torch.Tensor,
    out_splits: Sequence[int],
    scalings: Sequence[float],
    lora_b_dtypes: Sequence[torch.dtype],
    need_w_b: Sequence[bool],
) -> list[torch.Tensor | None]:
    """Compute ``[dW_{B,0}, ...]`` in one fused launch with zero split-K reduce or intermediate scaling."""
    n_branches = len(out_splits)
    if not any(need_w_b):
        return [None] * n_branches
    m_rows, n_tot = grad_out_2d.shape
    rank = h_all.shape[1] // n_branches

    if (
        grad_out_2d.is_cuda
        and _HAS_TRITON
        and h_all.dtype in (torch.bfloat16, torch.float16)
        and all(need_w_b)
        and len(set(lora_b_dtypes)) == 1
    ):
        g_c = grad_out_2d.contiguous()
        h_c = h_all.contiguous()
        out_dtype = lora_b_dtypes[0]
        dwb_list = [torch.empty((int(out_splits[i]), rank), dtype=out_dtype, device=g_c.device) for i in range(n_branches)]
        dwb0 = dwb_list[0]
        dwb1 = dwb_list[1] if n_branches >= 2 else dwb0
        dwb2 = dwb_list[2] if n_branches >= 3 else dwb0
        ns = [int(out_splits[i]) if i < n_branches else 0 for i in range(_MAX_GROUP_BRANCHES)]
        alphas = [float(scalings[i]) if i < n_branches else 0.0 for i in range(_MAX_GROUP_BRANCHES)]
        block_n, block_r, block_m = _select_bwd_db_tiles(n_branches, n_tot, rank)
        t0 = math.ceil(ns[0] / block_n)
        t1 = t0 + (math.ceil(ns[1] / block_n) if n_branches >= 2 else 0)
        total_n_tiles = t1 + (math.ceil(ns[2] / block_n) if n_branches >= 3 else 0)
        if total_n_tiles > 0:
            grid = (total_n_tiles, math.ceil(rank / block_r))
            _fused_grouped_lora_bwd_db_kernel[grid](
                g_c,
                h_c,
                dwb0,
                dwb1,
                dwb2,
                m_rows,
                rank,
                n_tot,
                ns[0],
                ns[1],
                ns[2],
                t0,
                t1,
                alphas[0],
                alphas[1],
                alphas[2],
                N_BRANCHES=n_branches,
                BLOCK_N=block_n,
                BLOCK_R=block_r,
                BLOCK_M=block_m,
                num_warps=4,
                num_stages=2,
            )
        return dwb_list

    lora_dtype = h_all.dtype
    g_lora = grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype)
    result: list[torch.Tensor | None] = [None] * n_branches
    out_offset = 0
    for idx in range(n_branches):
        width = int(out_splits[idx])
        if need_w_b[idx]:
            h_slice = h_all[:, idx * rank : (idx + 1) * rank]
            h_scaled = h_slice if scalings[idx] == 1.0 else h_slice * float(scalings[idx])
            g_wb = torch.mm(g_lora[:, out_offset : out_offset + width].t(), h_scaled)
            if g_wb.dtype != lora_b_dtypes[idx]:
                g_wb = g_wb.to(lora_b_dtypes[idx])
            result[idx] = g_wb
        out_offset += width
    return result


def fused_grouped_lora_bwd_da(
    grad_h_all: torch.Tensor,
    x_2d: torch.Tensor,
    dropout_ps: Sequence[float],
    lora_a_dtypes: Sequence[torch.dtype],
    need_w_a: Sequence[bool],
    *,
    seed_snap: torch.Tensor | None,
) -> list[torch.Tensor | None]:
    """Compute ``[dW_{A,0}, ...]`` with regenerated Philox dropout in one launch, zero split-K or saved masks."""
    n_branches = len(need_w_a)
    if not any(need_w_a):
        return [None] * n_branches
    m_rows, k_dim = x_2d.shape
    rank = grad_h_all.shape[1] // n_branches
    use_dropout = seed_snap is not None and any(p > 0.0 for p in dropout_ps)
    p_ik = [_dropout_inv_keep(dropout_ps[i]) if i < n_branches else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]

    if (
        x_2d.is_cuda
        and _HAS_TRITON
        and grad_h_all.dtype in (torch.bfloat16, torch.float16)
        and all(need_w_a)
        and len(set(lora_a_dtypes)) == 1
    ):
        dh_c = grad_h_all.contiguous()
        x_c = x_2d.contiguous()
        out_dtype = lora_a_dtypes[0]
        dwa_list = [torch.empty((rank, k_dim), dtype=out_dtype, device=x_c.device) for _ in range(n_branches)]
        dwa0 = dwa_list[0]
        dwa1 = dwa_list[1] if n_branches >= 2 else dwa0
        dwa2 = dwa_list[2] if n_branches >= 3 else dwa0
        block_r, block_k, block_m = _select_bwd_da_tiles(n_branches, k_dim, rank)
        grid = (n_branches * math.ceil(rank / block_r), math.ceil(k_dim / block_k))
        _fused_grouped_lora_bwd_da_kernel[grid](
            dh_c,
            x_c,
            dwa0,
            dwa1,
            dwa2,
            seed_snap if use_dropout else _get_lora_dropout_seed_counter(x_c.device),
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
            USE_DROPOUT=use_dropout,
            BLOCK_R=block_r,
            BLOCK_K=block_k,
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=2,
        )
        return dwa_list

    lora_dtype = grad_h_all.dtype
    seed_int = int(seed_snap.item()) if use_dropout and seed_snap is not None else 0
    x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
    result: list[torch.Tensor | None] = [None] * n_branches
    for idx in range(n_branches):
        if not need_w_a[idx]:
            continue
        gh_slice = grad_h_all[:, idx * rank : (idx + 1) * rank]
        if use_dropout and dropout_ps[idx] > 0.0:
            dmask = _cpu_philox_mask(seed_int * 3 + idx, m_rows, k_dim, dropout_ps[idx], x_2d.device)
            x_in = (x_2d.float() * dmask).to(lora_dtype)
        else:
            x_in = x_lora
        g_wa = torch.mm(gh_slice.t(), x_in)
        if g_wa.dtype != lora_a_dtypes[idx]:
            g_wa = g_wa.to(lora_a_dtypes[idx])
        result[idx] = g_wa
    return result


def fused_grouped_lora_bwd_dx_add(
    grad_x_2d: torch.Tensor,
    grad_h_all: torch.Tensor,
    lora_a_weights: Sequence[torch.Tensor],
    dropout_ps: Sequence[float],
    *,
    seed_snap: torch.Tensor | None,
) -> torch.Tensor:
    """In-place ``grad_x_2d += sum_b mask_b * (grad_h_b @ W_{A,b})`` without ``masked_scale`` or extra adds."""
    n_branches = len(lora_a_weights)
    m_rows, k_dim = grad_x_2d.shape
    rank = int(lora_a_weights[0].shape[0])
    use_dropout = seed_snap is not None and any(p > 0.0 for p in dropout_ps)
    p_ik = [_dropout_inv_keep(dropout_ps[i]) if i < n_branches else (0.0, 1.0) for i in range(_MAX_GROUP_BRANCHES)]

    if grad_x_2d.is_cuda and _HAS_TRITON and grad_h_all.dtype in (torch.bfloat16, torch.float16):
        dx_c = grad_x_2d if grad_x_2d.is_contiguous() else grad_x_2d.contiguous()
        dh_c = grad_h_all.contiguous()
        wa_c = [w.contiguous() for w in lora_a_weights]
        wa0 = wa_c[0]
        wa1 = wa_c[1] if n_branches >= 2 else wa0
        wa2 = wa_c[2] if n_branches >= 3 else wa0
        if m_rows > 0:
            block_m, block_k, block_r = _select_bwd_dx_tiles(rank)
            grid = (math.ceil(m_rows / block_m), math.ceil(k_dim / block_k))
            _fused_grouped_lora_bwd_dx_add_kernel[grid](
                dx_c,
                dh_c,
                wa0,
                wa1,
                wa2,
                seed_snap if use_dropout else _get_lora_dropout_seed_counter(dx_c.device),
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
                USE_DROPOUT=use_dropout,
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                BLOCK_R=block_r,
                num_warps=4,
                num_stages=2,
            )
        return dx_c

    lora_dtype = grad_h_all.dtype
    seed_int = int(seed_snap.item()) if use_dropout and seed_snap is not None else 0
    acc = grad_x_2d.float()
    for idx in range(n_branches):
        gh_slice = grad_h_all[:, idx * rank : (idx + 1) * rank]
        w_a = lora_a_weights[idx]
        w_a_cast = w_a if w_a.dtype == lora_dtype else w_a.to(lora_dtype)
        part = torch.mm(gh_slice, w_a_cast).float()
        if use_dropout and dropout_ps[idx] > 0.0:
            dmask = _cpu_philox_mask(seed_int * 3 + idx, m_rows, k_dim, dropout_ps[idx], grad_x_2d.device)
            part = part * dmask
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
) -> None:
    """Precompile all 6 fused Triton LoRA kernels for one layer geometry before training or CUDA Graph capture."""
    if (
        not qwen3_fused_lora_dropout_enabled()
        or device.type != "cuda"
        or not _HAS_TRITON
        or lora_dtype not in (torch.bfloat16, torch.float16)
        or rank < 1
        or rank > _MAX_TRITON_RANK
        or n_branches < 1
        or n_branches > _MAX_GROUP_BRANCHES
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total_n = sum(int(s) for s in out_splits)
    # Warm both short-M (<=2048) and long-M (>2048) tile regimes so sequence-length sweeps never compile mid-run.
    for m_regime in (64, 2064):
        bm_a, br_a, bk_a = _select_lora_a_tiles(n_branches, rank, m_regime)
        bm_dh, br_dh, bk_dh = _select_bwd_dh_tiles(n_branches, rank, m_regime)
        bn_db, br_db, bm_db = _select_bwd_db_tiles(n_branches, total_n, rank)
        br_da, bk_da, bm_da = _select_bwd_da_tiles(n_branches, in_features, rank)
        sig = (
            dev_idx,
            base_dtype,
            lora_dtype,
            weight_dtype,
            rank,
            n_branches,
            tuple(bool(b) for b in has_b_biases),
            bool(use_dropout),
            bm_a,
            br_a,
            bk_a,
            bm_dh,
            br_dh,
            bk_dh,
            bn_db,
            br_db,
            bm_db,
            br_da,
            bk_da,
            bm_da,
        )
        if sig in _warmed_lora_triton_sigs:
            continue
        with torch.no_grad():
            m_probe = 64
            k_probe = 64
            # Keep total_n_probe in the same tile regime as total_n without allocating huge warmup buffers.
            n_probe_each = 64
            probe_splits = tuple(n_probe_each for _ in range(n_branches))
            n_probe_tot = n_probe_each * n_branches
            x = torch.randn((m_probe, k_probe), dtype=base_dtype, device=device)
            out = torch.zeros((m_probe, n_probe_tot), dtype=base_dtype, device=device)
            wa_list = [torch.randn((rank, k_probe), dtype=weight_dtype, device=device) for _ in range(n_branches)]
            wb_list = [torch.randn((n_probe_each, rank), dtype=weight_dtype, device=device) for _ in range(n_branches)]
            bb_list = [
                torch.zeros((n_probe_each,), dtype=weight_dtype, device=device) if has_b_biases[i] else None
                for i in range(n_branches)
            ]
            ps = tuple(0.05 if use_dropout else 0.0 for _ in range(n_branches))
            scalings = tuple(2.0 for _ in range(n_branches))
            counter = _get_lora_dropout_seed_counter(device)

            # Warm both save_seed_snap=True (normal/CUDA-graph) and False (checkpoint) for dropout runs.
            for save_snap in ((True, False) if use_dropout else (False,)):
                seed_src = counter if use_dropout else None
                h_all = torch.empty((m_probe, n_branches * rank), dtype=lora_dtype, device=device)
                seed_snap = torch.empty((1,), dtype=torch.int32, device=device) if (use_dropout and save_snap) else seed_src
                _fused_dropout_lora_a_fwd_kernel[(math.ceil(m_probe / bm_a), n_branches * math.ceil(rank / br_a))](
                    x,
                    wa_list[0],
                    wa_list[1] if n_branches >= 2 else wa_list[0],
                    wa_list[2] if n_branches >= 3 else wa_list[0],
                    h_all,
                    seed_src if seed_src is not None else counter,
                    seed_snap if seed_snap is not None else counter,
                    m_probe,
                    k_probe,
                    rank,
                    0.05 if use_dropout else 0.0,
                    (1.0 / 0.95) if use_dropout else 1.0,
                    0.05 if use_dropout else 0.0,
                    (1.0 / 0.95) if use_dropout else 1.0,
                    0.05 if use_dropout else 0.0,
                    (1.0 / 0.95) if use_dropout else 1.0,
                    N_BRANCHES=n_branches,
                    USE_DROPOUT=use_dropout,
                    SAVE_SEED_SNAP=save_snap,
                    BLOCK_M=bm_a,
                    BLOCK_R=br_a,
                    BLOCK_K=bk_a,
                    num_warps=4,
                    num_stages=2,
                )
                fused_grouped_lora_b_add(
                    out,
                    h_all,
                    wb_list,
                    bb_list,
                    probe_splits,
                    scalings,
                    seed_counter=counter if (use_dropout and save_snap) else None,
                    advance_seed_counter=bool(use_dropout and save_snap),
                )

            dh_all = torch.empty((m_probe, n_branches * rank), dtype=lora_dtype, device=device)
            _fused_grouped_lora_bwd_dh_kernel[(math.ceil(m_probe / bm_dh), n_branches * math.ceil(rank / br_dh))](
                out,
                wb_list[0],
                wb_list[1] if n_branches >= 2 else wb_list[0],
                wb_list[2] if n_branches >= 3 else wb_list[0],
                dh_all,
                m_probe,
                rank,
                n_probe_tot,
                n_probe_each,
                n_probe_each if n_branches >= 2 else 0,
                n_probe_each if n_branches >= 3 else 0,
                2.0,
                2.0,
                2.0,
                N_BRANCHES=n_branches,
                BLOCK_M=bm_dh,
                BLOCK_R=br_dh,
                BLOCK_K=bk_dh,
                num_warps=4,
                num_stages=2,
            )
            dwb_list = [torch.empty((n_probe_each, rank), dtype=weight_dtype, device=device) for _ in range(n_branches)]
            t0 = math.ceil(n_probe_each / bn_db)
            t1 = t0 + (math.ceil(n_probe_each / bn_db) if n_branches >= 2 else 0)
            tot_tiles = t1 + (math.ceil(n_probe_each / bn_db) if n_branches >= 3 else 0)
            _fused_grouped_lora_bwd_db_kernel[(tot_tiles, math.ceil(rank / br_db))](
                out,
                h_all,
                dwb_list[0],
                dwb_list[1] if n_branches >= 2 else dwb_list[0],
                dwb_list[2] if n_branches >= 3 else dwb_list[0],
                m_probe,
                rank,
                n_probe_tot,
                n_probe_each,
                n_probe_each if n_branches >= 2 else 0,
                n_probe_each if n_branches >= 3 else 0,
                t0,
                t1,
                2.0,
                2.0,
                2.0,
                N_BRANCHES=n_branches,
                BLOCK_N=bn_db,
                BLOCK_R=br_db,
                BLOCK_M=bm_db,
                num_warps=4,
                num_stages=2,
            )
            dwa_list = [torch.empty((rank, k_probe), dtype=weight_dtype, device=device) for _ in range(n_branches)]
            _fused_grouped_lora_bwd_da_kernel[(n_branches * math.ceil(rank / br_da), math.ceil(k_probe / bk_da))](
                dh_all,
                x,
                dwa_list[0],
                dwa_list[1] if n_branches >= 2 else dwa_list[0],
                dwa_list[2] if n_branches >= 3 else dwa_list[0],
                counter,
                m_probe,
                k_probe,
                rank,
                ps[0],
                (1.0 / 0.95) if use_dropout else 1.0,
                ps[1] if n_branches >= 2 else 0.0,
                (1.0 / 0.95) if use_dropout else 1.0,
                ps[2] if n_branches >= 3 else 0.0,
                (1.0 / 0.95) if use_dropout else 1.0,
                N_BRANCHES=n_branches,
                USE_DROPOUT=use_dropout,
                BLOCK_R=br_da,
                BLOCK_K=bk_da,
                BLOCK_M=bm_da,
                num_warps=4,
                num_stages=2,
            )
            fused_grouped_lora_bwd_dx_add(
                x,
                dh_all,
                wa_list,
                ps,
                seed_snap=counter if use_dropout else None,
            )
        _warmed_lora_triton_sigs.add(sig)
