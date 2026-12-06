"""LoRAFusion (arXiv:2510.00206, EuroSys 2026) single-read attention LoRA Triton kernels for sm_120:
backward wide-dY fusion (dH + atomic-free split-K dB for single and packed multi-LoRA),
backward wide-x/dX_base fusion (dA + in-place dX), and forward MXFP8 quant + LoRA-A fusion."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator

import torch
import triton
import triton.language as tl

from halo.env import inkling_router_lora_opt_enabled

# Static cached packed-LoRA tile metadata keyed by (col_offsets, widths, group_n, device).
_packed_tile_meta_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor, int]] = {}
_packed_tile_ptrs_meta_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor, int]] = {}
_fwd_tile_meta_cache: dict[tuple, tuple[torch.Tensor, int]] = {}
_meta_pin_lock = threading.Lock()
_active_meta_pin_sinks: dict[int, list[torch.Tensor]] = {}
_done_cnt_buffers: dict[int, torch.Tensor] = {}
_DONE_CNT_CAP = 512


def _get_done_cnt_buffer(device: torch.device, n_cols: int) -> torch.Tensor | None:
    """Return per-device zeroed int32 atomic counter buffer (capture-safe once warmed)."""
    if device.type != "cuda" or n_cols > _DONE_CNT_CAP:
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _done_cnt_buffers.get(idx)
    if buf is not None and buf.device == device:
        _pin_tile_meta_tensors(buf)
        return buf
    if torch.cuda.is_current_stream_capturing():
        return None
    buf = torch.zeros((_DONE_CNT_CAP,), dtype=torch.int32, device=device)
    _done_cnt_buffers[idx] = buf
    _pin_tile_meta_tensors(buf)
    return buf


@contextlib.contextmanager
def record_lora_tile_meta_refs() -> Iterator[list[torch.Tensor]]:
    """Collect tile-metadata tensors referenced during CUDA Graph capture across forward and autograd threads."""
    refs: list[torch.Tensor] = []
    sink_id = id(refs)
    with _meta_pin_lock:
        _active_meta_pin_sinks[sink_id] = refs
    try:
        yield refs
    finally:
        with _meta_pin_lock:
            _active_meta_pin_sinks.pop(sink_id, None)


def _pin_tile_meta_tensors(*tensors: torch.Tensor) -> None:
    if not _active_meta_pin_sinks:
        return
    with _meta_pin_lock:
        for sink in _active_meta_pin_sinks.values():
            sink.extend(tensors)


# ---------------------------------------------------------------------------
# Helpers: split-M / split-K scheduling & packed-LoRA tile descriptor cache
# ---------------------------------------------------------------------------


_sm_count_cache: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _sm_count_cache.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_count_cache[idx] = sm
    return sm


def _choose_wave_split_m(
    n_rows: int,
    block_m: int,
    n_col_blocks: int,
    device: torch.device,
    *,
    waves: int = 2,
    max_splits: int = 32,
) -> tuple[int, int]:
    """Choose ``(split_m, m_chunk)`` with ``split_m * n_col_blocks <= waves * sm_count`` (zero tail wave)."""
    n_m_tiles = triton.cdiv(n_rows, block_m)
    if n_m_tiles <= 1:
        return 1, max(block_m, n_rows)
    budget = waves * _sm_count(device)
    desired = max(1, budget // max(1, n_col_blocks))
    split_m = min(max_splits, n_m_tiles, desired)
    tiles_per_split = triton.cdiv(n_m_tiles, split_m)
    m_chunk = tiles_per_split * block_m
    actual_splits = triton.cdiv(n_rows, m_chunk)
    return actual_splits, m_chunk


def _choose_split_m(
    n_rows: int, block_m: int, n_col_blocks: int, target_ctas: int = 256, max_splits: int = 32
) -> tuple[int, int]:
    """Return ``(split_m, m_chunk)`` with ``split_m * m_chunk >= n_rows`` and every split non-empty."""
    n_m_tiles = triton.cdiv(n_rows, block_m)
    if n_m_tiles <= 1:
        return 1, max(block_m, n_rows)
    desired = max(1, triton.cdiv(target_ctas, max(1, n_col_blocks)))
    split_m = min(max_splits, n_m_tiles, desired)
    tiles_per_split = triton.cdiv(n_m_tiles, split_m)
    m_chunk = tiles_per_split * block_m
    actual_splits = triton.cdiv(n_rows, m_chunk)
    return actual_splits, m_chunk


def _get_packed_tile_meta(
    col_offsets: tuple[int, ...],
    widths: tuple[int, ...],
    group_n: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return cached ``(group_meta [TOTAL_G, 4], lora_slots [L, 2], total_g)`` int32 tensors on ``device``."""
    key = (col_offsets, widths, group_n, device)
    cached = _packed_tile_meta_cache.get(key)
    if cached is not None:
        _pin_tile_meta_tensors(cached[0], cached[1])
        return cached

    group_rows: list[list[int]] = []
    lora_slots: list[list[int]] = []
    b_row_cursor = 0
    for lora_idx, (col_off, width) in enumerate(zip(col_offsets, widths, strict=True)):
        slot_start = len(group_rows)
        n_groups = triton.cdiv(width, group_n)
        for g in range(n_groups):
            g_off = g * group_n
            col_len = min(group_n, width - g_off)
            group_rows.append([col_off + g_off, col_len, b_row_cursor + g_off, lora_idx])
        lora_slots.append([slot_start, n_groups])
        b_row_cursor += width

    group_meta = torch.tensor(group_rows, dtype=torch.int32, device=device)
    lora_slot_t = torch.tensor(lora_slots, dtype=torch.int32, device=device)
    total_g = len(group_rows)
    if len(_packed_tile_meta_cache) >= 32:
        _packed_tile_meta_cache.clear()
    _packed_tile_meta_cache[key] = (group_meta, lora_slot_t, total_g)
    _pin_tile_meta_tensors(group_meta, lora_slot_t)
    return group_meta, lora_slot_t, total_g


def _get_packed_tile_meta_ptrs(
    col_offsets: tuple[int, ...],
    widths: tuple[int, ...],
    group_n: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Return cached ``(group_meta [TOTAL_G, 5], lora_slots [L, 2], total_g)`` with local ``b_row`` (capture-safe)."""
    key = (col_offsets, widths, group_n, device)
    cached = _packed_tile_ptrs_meta_cache.get(key)
    if cached is not None:
        _pin_tile_meta_tensors(cached[0], cached[1])
        return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None

    group_rows: list[list[int]] = []
    lora_slots: list[list[int]] = []
    b_row_cursor = 0
    for lora_idx, (col_off, width) in enumerate(zip(col_offsets, widths, strict=True)):
        slot_start = len(group_rows)
        n_groups = triton.cdiv(width, group_n)
        for g in range(n_groups):
            g_off = g * group_n
            col_len = min(group_n, width - g_off)
            group_rows.append([col_off + g_off, col_len, b_row_cursor + g_off, lora_idx, g_off])
        lora_slots.append([slot_start, n_groups])
        b_row_cursor += width

    group_meta = torch.tensor(group_rows, dtype=torch.int32, device=device)
    lora_slot_t = torch.tensor(lora_slots, dtype=torch.int32, device=device)
    total_g = len(group_rows)
    if len(_packed_tile_ptrs_meta_cache) >= 32:
        _packed_tile_ptrs_meta_cache.clear()
    _packed_tile_ptrs_meta_cache[key] = (group_meta, lora_slot_t, total_g)
    _pin_tile_meta_tensors(group_meta, lora_slot_t)
    return group_meta, lora_slot_t, total_g


def _get_fwd_packed_tile_meta(
    col_offsets: tuple[int, ...],
    widths: tuple[int, ...],
    block_n: int,
    device: torch.device,
) -> tuple[torch.Tensor, int] | None:
    """Return cached ``(group_meta [TOTAL_G, 4], total_g)`` with per-LoRA local row offsets (capture-safe)."""
    key = (col_offsets, widths, block_n, device)
    cached = _fwd_tile_meta_cache.get(key)
    if cached is not None:
        _pin_tile_meta_tensors(cached[0])
        return cached
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    rows: list[list[int]] = []
    for lora_idx, (col_off, width) in enumerate(zip(col_offsets, widths, strict=True)):
        n_groups = triton.cdiv(width, block_n)
        for g in range(n_groups):
            g_off = g * block_n
            col_len = min(block_n, width - g_off)
            rows.append([col_off + g_off, col_len, g_off, lora_idx])
    meta = torch.tensor(rows, dtype=torch.int32, device=device)
    total_g = len(rows)
    if len(_fwd_tile_meta_cache) >= 32:
        _fwd_tile_meta_cache.clear()
    _fwd_tile_meta_cache[key] = (meta, total_g)
    _pin_tile_meta_tensors(meta)
    return meta, total_g


# ---------------------------------------------------------------------------
# 0. Forward Packed LoRA-B In-Place Direct-Add Epilogue into base_all
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M"])
def _lora_fwd_b_add_inplace_packed_kernel(
    base_ptr,
    h_ptr,
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    meta_ptr,
    scaling,
    M,
    R,
    stride_ym,
    stride_hm,
    stride_b0n,
    stride_b1n,
    stride_b2n,
    stride_b3n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    R_PAD: tl.constexpr,
    N_LORA: tl.constexpr,
    ALIGNED_YM: tl.constexpr,
    ALIGNED_HM: tl.constexpr,
):
    """Single-launch packed LoRA-B epilogue: ``base_all[:, col] += scaling * (h_i @ B_i^T)`` in-place."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)

    y_col_start = tl.load(meta_ptr + pid_g * 4 + 0)
    col_len = tl.load(meta_ptr + pid_g * 4 + 1)
    b_local_row = tl.load(meta_ptr + pid_g * 4 + 2)
    lora_idx = tl.load(meta_ptr + pid_g * 4 + 3)

    if ALIGNED_YM:
        y_col_start64 = (y_col_start.to(tl.int64) // 8) * 8
        col_len_a = (col_len // 8) * 8
        b_local_row64 = (b_local_row.to(tl.int64) // 8) * 8
        stride_ym_a = (stride_ym.to(tl.int64) // 8) * 8
    else:
        y_col_start64 = y_col_start.to(tl.int64)
        col_len_a = col_len
        b_local_row64 = b_local_row.to(tl.int64)
        stride_ym_a = stride_ym.to(tl.int64)

    stride_hm_a = ((stride_hm.to(tl.int64) // 8) * 8) if ALIGNED_HM else stride_hm.to(tl.int64)
    r_a = ((R.to(tl.int64) // 8) * 8) if ALIGNED_HM else R.to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m64 = offs_m.to(tl.int64)

    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < col_len_a
    offs_r = tl.arange(0, R_PAD)
    r_mask = offs_r < R

    h_tile = tl.load(
        h_ptr + offs_m64[:, None] * stride_hm_a + (lora_idx.to(tl.int64) * r_a) + offs_r[None, :],
        mask=m_mask[:, None] & r_mask[None, :],
        other=0.0,
    )

    if N_LORA == 1:
        sbn64 = ((stride_b0n.to(tl.int64) // 8) * 8) if ALIGNED_HM else stride_b0n.to(tl.int64)
        b_tile = tl.load(
            b0_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :],
            mask=n_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
    elif N_LORA == 2:
        if lora_idx == 0:
            sbn64 = ((stride_b0n.to(tl.int64) // 8) * 8) if ALIGNED_HM else stride_b0n.to(tl.int64)
            b_tile = tl.load(
                b0_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
        else:
            sbn64 = ((stride_b1n.to(tl.int64) // 8) * 8) if ALIGNED_HM else stride_b1n.to(tl.int64)
            b_tile = tl.load(
                b1_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
    else:
        if lora_idx == 0:
            sbn64 = ((stride_b0n.to(tl.int64) // 8) * 8) if ALIGNED_HM else stride_b0n.to(tl.int64)
            b_tile = tl.load(
                b0_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
        elif lora_idx == 1:
            sbn64 = ((stride_b1n.to(tl.int64) // 8) * 8) if ALIGNED_HM else stride_b1n.to(tl.int64)
            b_tile = tl.load(
                b1_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
        elif lora_idx == 2:
            sbn64 = ((stride_b2n.to(tl.int64) // 8) * 8) if ALIGNED_HM else stride_b2n.to(tl.int64)
            b_tile = tl.load(
                b2_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
        else:
            sbn64 = ((stride_b3n.to(tl.int64) // 8) * 8) if ALIGNED_HM else stride_b3n.to(tl.int64)
            b_tile = tl.load(
                b3_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )

    delta = tl.dot(h_tile, tl.trans(b_tile), input_precision="ieee", out_dtype=tl.float32) * scaling

    base_slice_ptr = base_ptr + y_col_start64
    y_ptrs = base_slice_ptr + offs_m64[:, None] * stride_ym_a + offs_n[None, :]
    y_base = tl.load(y_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    y_out = (y_base + delta).to(base_ptr.dtype.element_ty)
    tl.store(y_ptrs, y_out, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["M"])
def _lora_fwd_b_add_inplace_packed_opt_kernel(
    base_ptr,
    h_ptr,
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    meta_ptr,
    scaling,
    M,
    R,
    stride_ym,
    stride_hm,
    stride_b0n,
    stride_b1n,
    stride_b2n,
    stride_b3n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    R_PAD: tl.constexpr,
    N_LORA: tl.constexpr,
    ALIGNED_YM: tl.constexpr,
    ALIGNED_HM: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Wide-tile (64x128, 4-warp) single-launch packed LoRA-B epilogue with ``LDG.E.128``/``evict_first``."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)

    y_col_start = tl.load(meta_ptr + pid_g * 4 + 0)
    col_len = tl.load(meta_ptr + pid_g * 4 + 1)
    b_local_row = tl.load(meta_ptr + pid_g * 4 + 2)
    lora_idx = tl.load(meta_ptr + pid_g * 4 + 3)

    if ALIGNED_YM:
        y_col_start64 = tl.multiple_of(y_col_start.to(tl.int64), 8)
        col_len_a = tl.multiple_of(col_len, 8)
        b_local_row64 = tl.multiple_of(b_local_row.to(tl.int64), 8)
        stride_ym_a = tl.multiple_of(stride_ym.to(tl.int64), 8)
    else:
        y_col_start64 = y_col_start.to(tl.int64)
        col_len_a = col_len
        b_local_row64 = b_local_row.to(tl.int64)
        stride_ym_a = stride_ym.to(tl.int64)

    stride_hm_a = tl.multiple_of(stride_hm.to(tl.int64), 8) if ALIGNED_HM else stride_hm.to(tl.int64)
    r_a = tl.multiple_of(R.to(tl.int64), 8) if ALIGNED_HM else R.to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m64 = offs_m.to(tl.int64)

    offs_n = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_N), 16), BLOCK_N)
    n_mask = offs_n < col_len_a
    offs_r = tl.max_contiguous(tl.multiple_of(tl.arange(0, R_PAD), 8), R_PAD)
    r_mask = offs_r < R

    h_tile = tl.load(
        h_ptr + offs_m64[:, None] * stride_hm_a + (lora_idx.to(tl.int64) * r_a) + offs_r[None, :],
        mask=m_mask[:, None] & r_mask[None, :],
        other=0.0,
    )

    if N_LORA == 1:
        sbn64 = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_HM else stride_b0n.to(tl.int64)
        b_ptrs = b0_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :]
        b_tile = tl.load(b_ptrs, mask=r_mask[None, :] if EVEN_N else (n_mask[:, None] & r_mask[None, :]), other=0.0)
    elif N_LORA == 2:
        if lora_idx == 0:
            sbn64 = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_HM else stride_b0n.to(tl.int64)
            b_ptrs = b0_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :]
        else:
            sbn64 = tl.multiple_of(stride_b1n.to(tl.int64), 8) if ALIGNED_HM else stride_b1n.to(tl.int64)
            b_ptrs = b1_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :]
        b_tile = tl.load(b_ptrs, mask=r_mask[None, :] if EVEN_N else (n_mask[:, None] & r_mask[None, :]), other=0.0)
    else:
        if lora_idx == 0:
            sbn64 = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_HM else stride_b0n.to(tl.int64)
            b_ptrs = b0_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :]
        elif lora_idx == 1:
            sbn64 = tl.multiple_of(stride_b1n.to(tl.int64), 8) if ALIGNED_HM else stride_b1n.to(tl.int64)
            b_ptrs = b1_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :]
        elif lora_idx == 2:
            sbn64 = tl.multiple_of(stride_b2n.to(tl.int64), 8) if ALIGNED_HM else stride_b2n.to(tl.int64)
            b_ptrs = b2_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :]
        else:
            sbn64 = tl.multiple_of(stride_b3n.to(tl.int64), 8) if ALIGNED_HM else stride_b3n.to(tl.int64)
            b_ptrs = b3_ptr + b_local_row64 * sbn64 + offs_n[:, None].to(tl.int64) * sbn64 + offs_r[None, :]
        b_tile = tl.load(b_ptrs, mask=r_mask[None, :] if EVEN_N else (n_mask[:, None] & r_mask[None, :]), other=0.0)

    delta = tl.dot(h_tile, tl.trans(b_tile), input_precision="ieee", out_dtype=tl.float32) * scaling

    y_ptrs = base_ptr + y_col_start64 + offs_m64[:, None] * stride_ym_a + offs_n[None, :]
    if EVEN_N:
        y_base = tl.load(y_ptrs, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(
            y_ptrs, (y_base + delta).to(base_ptr.dtype.element_ty), mask=m_mask[:, None], eviction_policy="evict_first"
        )
    else:
        mn_mask = m_mask[:, None] & n_mask[None, :]
        y_base = tl.load(y_ptrs, mask=mn_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(y_ptrs, (y_base + delta).to(base_ptr.dtype.element_ty), mask=mn_mask, eviction_policy="evict_first")


def fused_lora_fwd_b_add_inplace_packed(
    base_all: torch.Tensor,
    h_all: torch.Tensor,
    b_weights: tuple[torch.Tensor, ...] | list[torch.Tensor],
    splits: tuple[int, ...],
    lora_indices: tuple[int, ...],
    scaling: float,
    *,
    use_triton: bool | None = None,
) -> list[torch.Tensor]:
    """Add ``scaling * (h_i @ B_i^T)`` in-place into strided slices of freshly allocated ``base_all``.

    Eliminates out-of-place ``torch.addmm`` ``PRE_ADDMM_DIRECT_COPY`` copies by using a single-launch
    Triton epilogue (``4-LoRA`` at any ``M``; ``2/3-LoRA`` at ``M >= 2048``) or in-place ``addmm_``.
    """
    n_lora = len(lora_indices)
    if n_lora == 0:
        return list(base_all.split(splits, dim=-1))

    m_rows = base_all.shape[0]
    if m_rows == 0:
        return list(base_all.split(splits, dim=-1))

    ranks = tuple(b.shape[1] for b in b_weights)
    uniform_r = ranks[0]
    triton_eligible = (
        1 <= n_lora <= 4
        and all(rk == uniform_r for rk in ranks)
        and uniform_r <= 64
        and base_all.stride(-1) == 1
        and base_all.dtype == h_all.dtype
        and all(b.dtype == base_all.dtype for b in b_weights)
    )
    opt_on = inkling_router_lora_opt_enabled()
    want_triton = (
        (base_all.is_cuda and ((n_lora >= 3) or (n_lora == 2 and (m_rows >= 1024 if opt_on else m_rows >= 2048))))
        if use_triton is None
        else bool(use_triton)
    )

    if want_triton and triton_eligible:
        all_offsets: list[int] = []
        cur = 0
        for s in splits:
            all_offsets.append(cur)
            cur += s
        col_offsets = tuple(all_offsets[idx] for idx in lora_indices)
        widths = tuple(splits[idx] for idx in lora_indices)

        use_opt_b = opt_on and m_rows >= 1024 and all((w % 128) == 0 for w in widths)
        block_m = 64 if m_rows >= 2048 else 32
        block_n = 128 if use_opt_b else 64
        meta_pair = _get_fwd_packed_tile_meta(col_offsets, widths, block_n, base_all.device)
        if meta_pair is not None:
            meta, total_g = meta_pair
            h_c = h_all if h_all.stride(-1) == 1 else h_all.contiguous()
            b_cs = [b if b.stride(-1) == 1 else b.contiguous() for b in b_weights]
            r_pad = max(16, triton.next_power_of_2(uniform_r))

            b0 = b_cs[0]
            b1 = b_cs[1] if n_lora > 1 else b0
            b2 = b_cs[2] if n_lora > 2 else b0
            b3 = b_cs[3] if n_lora > 3 else b0

            aligned_ym = (
                (base_all.data_ptr() % 16 == 0)
                and (base_all.stride(0) % 8 == 0)
                and all((o % 8) == 0 for o in col_offsets)
                and all((w % 8) == 0 for w in widths)
            )
            aligned_hm = (
                (h_c.data_ptr() % 16 == 0)
                and (h_c.stride(0) % 8 == 0)
                and ((uniform_r % 8) == 0)
                and all((b.data_ptr() % 16 == 0) and (b.stride(0) % 8 == 0) for b in b_cs)
            )

            if use_opt_b:
                _lora_fwd_b_add_inplace_packed_opt_kernel[(triton.cdiv(m_rows, block_m), total_g)](
                    base_all,
                    h_c,
                    b0,
                    b1,
                    b2,
                    b3,
                    meta,
                    float(scaling),
                    m_rows,
                    uniform_r,
                    base_all.stride(0),
                    h_c.stride(0),
                    b0.stride(0),
                    b1.stride(0),
                    b2.stride(0),
                    b3.stride(0),
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    R_PAD=r_pad,
                    N_LORA=n_lora,
                    ALIGNED_YM=aligned_ym,
                    ALIGNED_HM=aligned_hm,
                    EVEN_N=True,
                    num_warps=8,
                    num_stages=2,
                )
            else:
                _lora_fwd_b_add_inplace_packed_kernel[(triton.cdiv(m_rows, block_m), total_g)](
                    base_all,
                    h_c,
                    b0,
                    b1,
                    b2,
                    b3,
                    meta,
                    float(scaling),
                    m_rows,
                    uniform_r,
                    base_all.stride(0),
                    h_c.stride(0),
                    b0.stride(0),
                    b1.stride(0),
                    b2.stride(0),
                    b3.stride(0),
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    R_PAD=r_pad,
                    N_LORA=n_lora,
                    ALIGNED_YM=aligned_ym,
                    ALIGNED_HM=aligned_hm,
                    num_warps=8,
                    num_stages=2,
                )
            return list(base_all.split(splits, dim=-1))

    outs = list(base_all.split(splits, dim=-1))
    h_list = h_all.split(ranks, dim=-1) if n_lora > 1 else (h_all,)
    if base_all.stride(-1) == 1:
        for idx, h_i, b_i in zip(lora_indices, h_list, b_weights, strict=True):
            outs[idx].addmm_(h_i, b_i.t(), beta=1.0, alpha=scaling)
    else:
        for idx, h_i, b_i in zip(lora_indices, h_list, b_weights, strict=True):
            outs[idx] = torch.addmm(outs[idx], h_i, b_i.t(), beta=1.0, alpha=scaling)
    return outs


# ---------------------------------------------------------------------------
# 1. Backward Wide-dY Single-Read Fusion: dH = dY @ B and dB = alpha * (dY^T @ h)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N", "M_CHUNK"])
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
):
    """Single-LoRA wide-dY single-read kernel: emits partial/direct ``dH`` and atomic-free split-M ``dB``."""
    pid_s = tl.program_id(0)
    pid_g = tl.program_id(1)

    m_start = pid_s * M_CHUNK
    m_end = tl.minimum(m_start + M_CHUNK, N)
    m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

    n_base0 = pid_g * (G_N * BLOCK_N)
    offs_n0 = n_base0 + tl.arange(0, BLOCK_N)
    n_mask0 = offs_n0 < N_out
    offs_r = tl.arange(0, R_PAD)
    r_mask = offs_r < R

    if COMPUTE_DH:
        b0 = tl.load(
            b_ptr + offs_n0[:, None].to(tl.int64) * stride_bn + offs_r[None, :],
            mask=n_mask0[:, None] & r_mask[None, :],
            other=0.0,
        )
    if COMPUTE_DB:
        db0 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

    if G_N == 2:
        offs_n1 = n_base0 + BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask1 = offs_n1 < N_out
        if COMPUTE_DH:
            b1 = tl.load(
                b_ptr + offs_n1[:, None].to(tl.int64) * stride_bn + offs_r[None, :],
                mask=n_mask1[:, None] & r_mask[None, :],
                other=0.0,
            )
        if COMPUTE_DB:
            db1 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

    dh_base = dh_out_ptr if DIRECT_DH else (dh_out_ptr + pid_g.to(tl.int64) * stride_dh_s)

    for it in range(m_iters):
        offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < m_end
        offs_m64 = offs_m.to(tl.int64)

        if COMPUTE_DB:
            h_tile = tl.load(
                h_ptr + offs_m64[:, None] * stride_hm + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )

        dy0 = tl.load(
            dy_ptr + offs_m64[:, None] * stride_dym + offs_n0[None, :],
            mask=m_mask[:, None] & n_mask0[None, :],
            other=0.0,
        )
        if COMPUTE_DB:
            db0 = tl.dot(tl.trans(dy0), h_tile, db0, input_precision="ieee", out_dtype=tl.float32)
        if COMPUTE_DH:
            dh_acc = tl.dot(dy0, b0, input_precision="ieee", out_dtype=tl.float32)

        if G_N == 2:
            dy1 = tl.load(
                dy_ptr + offs_m64[:, None] * stride_dym + offs_n1[None, :],
                mask=m_mask[:, None] & n_mask1[None, :],
                other=0.0,
            )
            if COMPUTE_DB:
                db1 = tl.dot(tl.trans(dy1), h_tile, db1, input_precision="ieee", out_dtype=tl.float32)
            if COMPUTE_DH:
                dh_acc = tl.dot(dy1, b1, dh_acc, input_precision="ieee", out_dtype=tl.float32)

        if COMPUTE_DH:
            dh_val = dh_acc.to(dh_out_ptr.dtype.element_ty) if DIRECT_DH else dh_acc
            tl.store(
                dh_base + offs_m64[:, None] * stride_dh_m + offs_r[None, :],
                dh_val,
                mask=m_mask[:, None] & r_mask[None, :],
            )

    if COMPUTE_DB:
        db_base = db_out_ptr if DIRECT_DB else (db_out_ptr + pid_s.to(tl.int64) * stride_db_s)
        db0_scaled = db0 * scaling
        db0_out = db0_scaled.to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db0_scaled
        tl.store(
            db_base + offs_n0[:, None].to(tl.int64) * stride_db_n + offs_r[None, :],
            db0_out,
            mask=n_mask0[:, None] & r_mask[None, :],
        )
        if G_N == 2:
            db1_scaled = db1 * scaling
            db1_out = db1_scaled.to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db1_scaled
            tl.store(
                db_base + offs_n1[:, None].to(tl.int64) * stride_db_n + offs_r[None, :],
                db1_out,
                mask=n_mask1[:, None] & r_mask[None, :],
            )


@triton.jit
def _lora_bwd_dy_dh_db_tile_loop(
    dy_slice_ptr,
    h_slice_ptr,
    dh_base,
    db_out_ptr,
    b0,
    b1,
    db_row_start,
    scaling,
    N,
    R,
    M_CHUNK,
    col_len,
    sdym,
    stride_hm,
    stride_dhp_m,
    stride_db_s,
    stride_db_n,
    pid_s,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G_N: tl.constexpr,
    R_PAD: tl.constexpr,
    DIRECT_DB: tl.constexpr,
    COMPUTE_DH: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
):
    """Shared wide-dY inner M-loop + dB epilogue for packed LoRA backward kernels."""
    m_start = pid_s * M_CHUNK
    m_end = tl.minimum(m_start + M_CHUNK, N)
    m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

    local_n0 = tl.arange(0, BLOCK_N)
    n_mask0 = local_n0 < col_len
    offs_r = tl.arange(0, R_PAD)
    r_mask = offs_r < R

    if COMPUTE_DB:
        db0 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)
    if G_N == 2:
        local_n1 = BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask1 = local_n1 < col_len
        if COMPUTE_DB:
            db1 = tl.zeros((BLOCK_N, R_PAD), dtype=tl.float32)

    for it in range(m_iters):
        offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < m_end
        offs_m64 = offs_m.to(tl.int64)

        if COMPUTE_DB:
            h_tile = tl.load(
                h_slice_ptr + offs_m64[:, None] * stride_hm + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )

        dy0 = tl.load(
            dy_slice_ptr + offs_m64[:, None] * sdym + local_n0[None, :],
            mask=m_mask[:, None] & n_mask0[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )
        if COMPUTE_DB:
            db0 = tl.dot(tl.trans(dy0), h_tile, db0, input_precision="ieee", out_dtype=tl.float32)
        if COMPUTE_DH:
            dh_acc = tl.dot(dy0, b0, input_precision="ieee", out_dtype=tl.float32)

        if G_N == 2:
            dy1 = tl.load(
                dy_slice_ptr + offs_m64[:, None] * sdym + local_n1[None, :],
                mask=m_mask[:, None] & n_mask1[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            if COMPUTE_DB:
                db1 = tl.dot(tl.trans(dy1), h_tile, db1, input_precision="ieee", out_dtype=tl.float32)
            if COMPUTE_DH:
                dh_acc = tl.dot(dy1, b1, dh_acc, input_precision="ieee", out_dtype=tl.float32)

        if COMPUTE_DH:
            tl.store(
                dh_base + offs_m64[:, None] * stride_dhp_m + offs_r[None, :],
                dh_acc,
                mask=m_mask[:, None] & r_mask[None, :],
            )

    if COMPUTE_DB:
        db_base = (db_out_ptr if DIRECT_DB else (db_out_ptr + pid_s.to(tl.int64) * stride_db_s)) + (
            db_row_start.to(tl.int64) * stride_db_n
        )
        db0_scaled = db0 * scaling
        db0_out = db0_scaled.to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db0_scaled
        tl.store(
            db_base + local_n0[:, None].to(tl.int64) * stride_db_n + offs_r[None, :],
            db0_out,
            mask=n_mask0[:, None] & r_mask[None, :],
        )
        if G_N == 2:
            db1_scaled = db1 * scaling
            db1_out = db1_scaled.to(db_out_ptr.dtype.element_ty) if DIRECT_DB else db1_scaled
            tl.store(
                db_base + local_n1[:, None].to(tl.int64) * stride_db_n + offs_r[None, :],
                db1_out,
                mask=n_mask1[:, None] & r_mask[None, :],
            )


@triton.jit
def _load_b_pair_from_ptr(
    b_ptr,
    b_row_start64,
    sbn,
    local_n0,
    n_mask0,
    offs_r,
    r_mask,
    BLOCK_N: tl.constexpr,
    G_N: tl.constexpr,
    col_len,
):
    b_slice_ptr = b_ptr + b_row_start64 * sbn
    b0 = tl.load(
        b_slice_ptr + local_n0[:, None].to(tl.int64) * sbn + offs_r[None, :],
        mask=n_mask0[:, None] & r_mask[None, :],
        other=0.0,
    )
    b1 = b0
    if G_N == 2:
        local_n1 = BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask1 = local_n1 < col_len
        b1 = tl.load(
            b_slice_ptr + local_n1[:, None].to(tl.int64) * sbn + offs_r[None, :],
            mask=n_mask1[:, None] & r_mask[None, :],
            other=0.0,
        )
    return b0, b1


@triton.jit(do_not_specialize=["N", "M_CHUNK"])
def _lora_bwd_dy_dh_db_packed_kernel(
    dy_ptr,
    h_ptr,
    b_ptr,
    meta_ptr,
    dh_part_ptr,
    db_out_ptr,
    scaling,
    N,
    R,
    M_CHUNK,
    stride_dym,
    stride_hm,
    stride_bn,
    stride_dhp_g,
    stride_dhp_m,
    stride_db_s,
    stride_db_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G_N: tl.constexpr,
    R_PAD: tl.constexpr,
    ALIGNED_COLS: tl.constexpr,
    DIRECT_DB: tl.constexpr,
    COMPUTE_DH: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
    ALIGNED_DYM: tl.constexpr = False,
    ALIGNED_BN: tl.constexpr = False,
):
    """Packed multi-LoRA wide-dY single-read kernel: processes all active LoRA slices in one launch."""
    pid_s = tl.program_id(0)
    pid_g = tl.program_id(1)

    dy_col_start = tl.load(meta_ptr + pid_g * 4 + 0)
    col_len = tl.load(meta_ptr + pid_g * 4 + 1)
    b_row_start = tl.load(meta_ptr + pid_g * 4 + 2)
    lora_idx = tl.load(meta_ptr + pid_g * 4 + 3)

    if ALIGNED_COLS:
        dy_col_start = tl.multiple_of(dy_col_start, 8)
        col_len = tl.multiple_of(col_len, 8)
        b_row_start = tl.multiple_of(b_row_start, 8)

    sdym = tl.multiple_of(stride_dym.to(tl.int64), 8) if ALIGNED_DYM else stride_dym.to(tl.int64)
    sbn = tl.multiple_of(stride_bn.to(tl.int64), 8) if ALIGNED_BN else stride_bn.to(tl.int64)

    dy_slice_ptr = dy_ptr + dy_col_start.to(tl.int64)
    h_slice_ptr = h_ptr + (lora_idx * R).to(tl.int64)
    dh_base = dh_part_ptr + pid_g.to(tl.int64) * stride_dhp_g

    local_n0 = tl.arange(0, BLOCK_N)
    n_mask0 = local_n0 < col_len
    offs_r = tl.arange(0, R_PAD)
    r_mask = offs_r < R

    if COMPUTE_DH:
        b0, b1 = _load_b_pair_from_ptr(
            b_ptr, b_row_start.to(tl.int64), sbn, local_n0, n_mask0, offs_r, r_mask, BLOCK_N, G_N, col_len
        )
    else:
        b0 = tl.zeros((BLOCK_N, R_PAD), dtype=dy_ptr.dtype.element_ty)
        b1 = b0

    _lora_bwd_dy_dh_db_tile_loop(
        dy_slice_ptr,
        h_slice_ptr,
        dh_base,
        db_out_ptr,
        b0,
        b1,
        b_row_start,
        scaling,
        N,
        R,
        M_CHUNK,
        col_len,
        sdym,
        stride_hm,
        stride_dhp_m,
        stride_db_s,
        stride_db_n,
        pid_s,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        G_N=G_N,
        R_PAD=R_PAD,
        DIRECT_DB=DIRECT_DB,
        COMPUTE_DH=COMPUTE_DH,
        COMPUTE_DB=COMPUTE_DB,
    )


@triton.jit(do_not_specialize=["N", "M_CHUNK"])
def _lora_bwd_dy_dh_db_packed_ptrs_kernel(
    dy_ptr,
    h_ptr,
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    meta_ptr,
    dh_part_ptr,
    db_out_ptr,
    scaling,
    N,
    R,
    M_CHUNK,
    stride_dym,
    stride_hm,
    stride_b0n,
    stride_b1n,
    stride_b2n,
    stride_b3n,
    stride_dhp_g,
    stride_dhp_m,
    stride_db_s,
    stride_db_n,
    N_LORA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G_N: tl.constexpr,
    R_PAD: tl.constexpr,
    ALIGNED_COLS: tl.constexpr,
    DIRECT_DB: tl.constexpr,
    COMPUTE_DH: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
    ALIGNED_DYM: tl.constexpr = False,
    ALIGNED_BN: tl.constexpr = False,
):
    """Zero-cat packed multi-LoRA wide-dY kernel reading directly from up to 4 separate ``B_i`` tensors."""
    pid_s = tl.program_id(0)
    pid_g = tl.program_id(1)

    dy_col_start = tl.load(meta_ptr + pid_g * 5 + 0)
    col_len = tl.load(meta_ptr + pid_g * 5 + 1)
    db_row_start = tl.load(meta_ptr + pid_g * 5 + 2)
    lora_idx = tl.load(meta_ptr + pid_g * 5 + 3)
    b_local_row = tl.load(meta_ptr + pid_g * 5 + 4)

    if ALIGNED_COLS:
        dy_col_start = tl.multiple_of(dy_col_start, 8)
        col_len = tl.multiple_of(col_len, 8)
        db_row_start = tl.multiple_of(db_row_start, 8)
        b_local_row = tl.multiple_of(b_local_row, 8)

    sdym = tl.multiple_of(stride_dym.to(tl.int64), 8) if ALIGNED_DYM else stride_dym.to(tl.int64)
    dy_slice_ptr = dy_ptr + dy_col_start.to(tl.int64)
    h_slice_ptr = h_ptr + (lora_idx * R).to(tl.int64)
    dh_base = dh_part_ptr + pid_g.to(tl.int64) * stride_dhp_g

    local_n0 = tl.arange(0, BLOCK_N)
    n_mask0 = local_n0 < col_len
    offs_r = tl.arange(0, R_PAD)
    r_mask = offs_r < R
    b_row64 = b_local_row.to(tl.int64)

    if COMPUTE_DH:
        if N_LORA == 2:
            if lora_idx == 0:
                sbn = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_BN else stride_b0n.to(tl.int64)
                b0, b1 = _load_b_pair_from_ptr(
                    b0_ptr, b_row64, sbn, local_n0, n_mask0, offs_r, r_mask, BLOCK_N, G_N, col_len
                )
            else:
                sbn = tl.multiple_of(stride_b1n.to(tl.int64), 8) if ALIGNED_BN else stride_b1n.to(tl.int64)
                b0, b1 = _load_b_pair_from_ptr(
                    b1_ptr, b_row64, sbn, local_n0, n_mask0, offs_r, r_mask, BLOCK_N, G_N, col_len
                )
        else:
            if lora_idx == 0:
                sbn = tl.multiple_of(stride_b0n.to(tl.int64), 8) if ALIGNED_BN else stride_b0n.to(tl.int64)
                b0, b1 = _load_b_pair_from_ptr(
                    b0_ptr, b_row64, sbn, local_n0, n_mask0, offs_r, r_mask, BLOCK_N, G_N, col_len
                )
            elif lora_idx == 1:
                sbn = tl.multiple_of(stride_b1n.to(tl.int64), 8) if ALIGNED_BN else stride_b1n.to(tl.int64)
                b0, b1 = _load_b_pair_from_ptr(
                    b1_ptr, b_row64, sbn, local_n0, n_mask0, offs_r, r_mask, BLOCK_N, G_N, col_len
                )
            elif lora_idx == 2:
                sbn = tl.multiple_of(stride_b2n.to(tl.int64), 8) if ALIGNED_BN else stride_b2n.to(tl.int64)
                b0, b1 = _load_b_pair_from_ptr(
                    b2_ptr, b_row64, sbn, local_n0, n_mask0, offs_r, r_mask, BLOCK_N, G_N, col_len
                )
            else:
                sbn = tl.multiple_of(stride_b3n.to(tl.int64), 8) if ALIGNED_BN else stride_b3n.to(tl.int64)
                b0, b1 = _load_b_pair_from_ptr(
                    b3_ptr, b_row64, sbn, local_n0, n_mask0, offs_r, r_mask, BLOCK_N, G_N, col_len
                )
    else:
        b0 = tl.zeros((BLOCK_N, R_PAD), dtype=dy_ptr.dtype.element_ty)
        b1 = b0

    _lora_bwd_dy_dh_db_tile_loop(
        dy_slice_ptr,
        h_slice_ptr,
        dh_base,
        db_out_ptr,
        b0,
        b1,
        db_row_start,
        scaling,
        N,
        R,
        M_CHUNK,
        col_len,
        sdym,
        stride_hm,
        stride_dhp_m,
        stride_db_s,
        stride_db_n,
        pid_s,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        G_N=G_N,
        R_PAD=R_PAD,
        DIRECT_DB=DIRECT_DB,
        COMPUTE_DH=COMPUTE_DH,
        COMPUTE_DB=COMPUTE_DB,
    )


@triton.jit(do_not_specialize=["N", "N_DB", "N_DH_BLOCKS", "SPLIT_M"])
def _reduce_dh_db_fused_kernel(
    dh_part_ptr,
    dh_out_ptr,
    lora_slots_ptr,
    db_part_ptr,
    db_out_ptr,
    N,
    N_DB,
    R,
    N_LORAS,
    N_DH_BLOCKS,
    DH_BLOCKS_PER_LORA,
    SPLIT_M,
    stride_dhp_g,
    stride_dhp_m,
    stride_dho_m,
    stride_dbp_s,
    stride_dbp_n,
    stride_dbo_n,
    BLOCK_ROW: tl.constexpr,
    R_PAD: tl.constexpr,
    REDUCE_DH: tl.constexpr,
    REDUCE_DB: tl.constexpr,
):
    """Single-launch atomic-free reduction of ``dH_partials -> dH`` and ``dB_partials -> dB``."""
    pid = tl.program_id(0).to(tl.int64)
    offs_r = tl.arange(0, R_PAD).to(tl.int64)
    r_mask = offs_r < R

    if REDUCE_DH and pid < N_DH_BLOCKS:
        lora_idx = pid // DH_BLOCKS_PER_LORA
        row_blk = pid % DH_BLOCKS_PER_LORA
        offs_m = row_blk * BLOCK_ROW + tl.arange(0, BLOCK_ROW).to(tl.int64)
        m_mask = offs_m < N

        slot_start = tl.load(lora_slots_ptr + lora_idx * 2 + 0).to(tl.int64)
        n_slots = tl.load(lora_slots_ptr + lora_idx * 2 + 1).to(tl.int64)

        acc = tl.zeros((BLOCK_ROW, R_PAD), dtype=tl.float32)
        for s in range(n_slots):
            g = slot_start + s
            acc += tl.load(
                dh_part_ptr + g * stride_dhp_g + offs_m[:, None] * stride_dhp_m + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )

        out_col_off = lora_idx * R
        tl.store(
            dh_out_ptr + offs_m[:, None] * stride_dho_m + (out_col_off + offs_r[None, :]),
            acc.to(dh_out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & r_mask[None, :],
        )
        return

    if REDUCE_DB:
        db_blk = pid - N_DH_BLOCKS
        offs_n = db_blk * BLOCK_ROW + tl.arange(0, BLOCK_ROW).to(tl.int64)
        n_mask = offs_n < N_DB
        acc = tl.zeros((BLOCK_ROW, R_PAD), dtype=tl.float32)
        for s in range(SPLIT_M):
            acc += tl.load(
                db_part_ptr + s * stride_dbp_s + offs_n[:, None] * stride_dbp_n + offs_r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
        tl.store(
            db_out_ptr + offs_n[:, None] * stride_dbo_n + offs_r[None, :],
            acc.to(db_out_ptr.dtype.element_ty),
            mask=n_mask[:, None] & r_mask[None, :],
        )


def fused_lora_bwd_dy_dh_db(
    dy: torch.Tensor,
    h: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    *,
    compute_dh: bool = True,
    compute_db: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Single-LoRA backward wide-dY single-read fusion: ``dH = dy @ B``, ``dB = scaling * (dy^T @ h)``."""
    dy_c = dy if dy.stride(-1) == 1 else dy.contiguous()
    h_c = h if h.stride(-1) == 1 else h.contiguous()
    b_c = lora_b if lora_b.stride(-1) == 1 else lora_b.contiguous()
    n_rows, n_out = dy_c.shape
    r = b_c.shape[1]

    if n_rows == 0:
        dh_empty = torch.empty((0, r), device=dy_c.device, dtype=dy_c.dtype) if compute_dh else None
        db_zero = torch.zeros((n_out, r), device=dy_c.device, dtype=b_c.dtype) if compute_db else None
        return dh_empty, db_zero

    if not compute_dh and not compute_db:
        return None, None

    if r > 64:
        # Clean exact fallback for unusually wide ranks r > 64.
        dh = torch.mm(dy_c, b_c) if compute_dh else None
        db = (torch.mm(dy_c.t(), h_c) * scaling).to(b_c.dtype) if compute_db else None
        return dh, db

    r_pad = max(16, triton.next_power_of_2(r))
    block_m = 64
    block_n = 128
    g_n = 2 if (r_pad <= 32 and n_out > block_n) else 1
    group_n = g_n * block_n
    split_n = triton.cdiv(n_out, group_n)
    split_m, m_chunk = _choose_split_m(n_rows, block_m, split_n, target_ctas=256, max_splits=32)

    direct_dh = split_n == 1
    direct_db = split_m == 1

    dh_out = torch.empty((n_rows, r), device=dy_c.device, dtype=dy_c.dtype) if compute_dh else None
    db_out = torch.empty((n_out, r), device=dy_c.device, dtype=b_c.dtype) if compute_db else None

    if compute_dh:
        dh_buf = dh_out if direct_dh else torch.empty((split_n, n_rows, r), device=dy_c.device, dtype=torch.float32)
    else:
        dh_buf = dy_c  # Unused dummy pointer when COMPUTE_DH=False.
    if compute_db:
        db_buf = db_out if direct_db else torch.empty((split_m, n_out, r), device=dy_c.device, dtype=torch.float32)
    else:
        db_buf = dy_c  # Unused dummy pointer when COMPUTE_DB=False.

    num_warps = 8
    _lora_bwd_dy_dh_db_single_kernel[(split_m, split_n)](
        dy_c,
        h_c,
        b_c,
        dh_buf,
        db_buf,
        float(scaling),
        n_rows,
        n_out,
        r,
        m_chunk,
        dy_c.stride(0),
        h_c.stride(0),
        b_c.stride(0),
        dh_buf.stride(0) if (compute_dh and not direct_dh) else 0,
        dh_buf.stride(1) if (compute_dh and not direct_dh) else (dh_buf.stride(0) if compute_dh else 0),
        db_buf.stride(0) if (compute_db and not direct_db) else 0,
        db_buf.stride(1) if (compute_db and not direct_db) else (db_buf.stride(0) if compute_db else 0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        G_N=g_n,
        R_PAD=r_pad,
        DIRECT_DH=direct_dh,
        DIRECT_DB=direct_db,
        COMPUTE_DH=compute_dh,
        COMPUTE_DB=compute_db,
        num_warps=num_warps,
        num_stages=2,
    )

    reduce_dh = compute_dh and not direct_dh
    reduce_db = compute_db and not direct_db
    if reduce_dh or reduce_db:
        block_row = 64
        dh_blocks = triton.cdiv(n_rows, block_row) if reduce_dh else 0
        db_blocks = triton.cdiv(n_out, block_row) if reduce_db else 0
        _, lora_slots, _ = _get_packed_tile_meta((0,), (n_out,), group_n, dy_c.device)
        _reduce_dh_db_fused_kernel[(dh_blocks + db_blocks,)](
            dh_buf,
            dh_out if compute_dh else dy_c,
            lora_slots,
            db_buf,
            db_out if compute_db else dy_c,
            n_rows,
            n_out,
            r,
            1,
            dh_blocks,
            max(1, dh_blocks),
            split_m,
            dh_buf.stride(0) if reduce_dh else 0,
            dh_buf.stride(1) if reduce_dh else 0,
            dh_out.stride(0) if compute_dh else 0,
            db_buf.stride(0) if reduce_db else 0,
            db_buf.stride(1) if reduce_db else 0,
            db_out.stride(0) if compute_db else 0,
            BLOCK_ROW=block_row,
            R_PAD=r_pad,
            REDUCE_DH=reduce_dh,
            REDUCE_DB=reduce_db,
            num_warps=4,
        )

    return dh_out, db_out


def fused_lora_bwd_dy_dh_db_packed(
    dy_all: torch.Tensor,
    h_all: torch.Tensor,
    b_weights: tuple[torch.Tensor, ...] | list[torch.Tensor],
    splits: tuple[int, ...],
    lora_indices: tuple[int, ...],
    scaling: float,
    *,
    compute_dh: bool = True,
    compute_db: bool = True,
) -> tuple[torch.Tensor | None, list[torch.Tensor | None]]:
    """Packed multi-LoRA backward wide-dY single-read fusion across ``lora_indices`` slices of ``dy_all``.

    Returns ``(dh_all [N, sum(r_k)], [dB_0, ..., dB_{L-1}])``.
    """
    n_lora = len(lora_indices)
    if n_lora == 0:
        return None, []

    dy_c = dy_all if dy_all.stride(-1) == 1 else dy_all.contiguous()
    h_c = h_all if h_all.stride(-1) == 1 else h_all.contiguous()
    n_rows = dy_c.shape[0]
    ranks = tuple(b.shape[1] for b in b_weights)

    # Compute column offsets of each split in dy_all.
    all_offsets: list[int] = []
    cur = 0
    for s in splits:
        all_offsets.append(cur)
        cur += s
    col_offsets = tuple(all_offsets[idx] for idx in lora_indices)
    widths = tuple(splits[idx] for idx in lora_indices)

    if n_rows == 0:
        dh_empty = torch.empty((0, sum(ranks)), device=dy_c.device, dtype=dy_c.dtype) if compute_dh else None
        dbs_zero = [torch.zeros_like(b) if compute_db else None for b in b_weights]
        return dh_empty, dbs_zero

    if not compute_dh and not compute_db:
        return None, [None] * n_lora

    # Non-uniform rank or single-LoRA or r > 64: dispatch to single-LoRA fused kernel per slice.
    uniform_r = ranks[0]
    if n_lora == 1 or any(rk != uniform_r for rk in ranks) or uniform_r > 64:
        dh_parts: list[torch.Tensor] = []
        dbs: list[torch.Tensor | None] = []
        h_off = 0
        for col_off, width, rk, b_w in zip(col_offsets, widths, ranks, b_weights, strict=True):
            dy_i = dy_c[:, col_off : col_off + width]
            h_i = h_c[:, h_off : h_off + rk]
            h_off += rk
            dh_i, db_i = fused_lora_bwd_dy_dh_db(dy_i, h_i, b_w, scaling, compute_dh=compute_dh, compute_db=compute_db)
            if compute_dh and dh_i is not None:
                dh_parts.append(dh_i)
            dbs.append(db_i)
        dh_all = (torch.cat(dh_parts, dim=-1) if len(dh_parts) > 1 else dh_parts[0]) if compute_dh else None
        return dh_all, dbs

    r = uniform_r
    r_pad = max(16, triton.next_power_of_2(r))
    block_m = 64
    block_n = 128
    g_n = 2 if r_pad <= 32 else 1
    group_n = g_n * block_n

    b_cs = [b if b.stride(-1) == 1 else b.contiguous() for b in b_weights]
    n_db_total = sum(b.shape[0] for b in b_cs)

    ptrs_meta = _get_packed_tile_meta_ptrs(col_offsets, widths, group_n, dy_c.device) if n_lora <= 4 else None
    if ptrs_meta is not None:
        group_meta, lora_slots, total_g = ptrs_meta
    else:
        group_meta, lora_slots, total_g = _get_packed_tile_meta(col_offsets, widths, group_n, dy_c.device)
    if inkling_router_lora_opt_enabled() and dy_c.is_cuda:
        split_m, m_chunk = _choose_wave_split_m(n_rows, block_m, total_g, dy_c.device, waves=1, max_splits=24)
    else:
        split_m, m_chunk = _choose_split_m(n_rows, block_m, total_g, target_ctas=288, max_splits=24)
    direct_db = split_m == 1

    dh_all = torch.empty((n_rows, n_lora * r), device=dy_c.device, dtype=dy_c.dtype) if compute_dh else None
    db_cat = torch.empty((n_db_total, r), device=dy_c.device, dtype=b_cs[0].dtype) if compute_db else None

    dh_part = torch.empty((total_g, n_rows, r), device=dy_c.device, dtype=torch.float32) if compute_dh else dy_c
    if compute_db:
        db_buf = (
            db_cat if direct_db else torch.empty((split_m, n_db_total, r), device=dy_c.device, dtype=torch.float32)
        )
    else:
        db_buf = dy_c

    aligned_cols = all((off % 8) == 0 for off in col_offsets) and all((w % 8) == 0 for w in widths)
    aligned_dym = (dy_c.data_ptr() % 16 == 0) and (dy_c.stride(0) % 8 == 0)
    num_warps = 8

    if ptrs_meta is not None:
        b0 = b_cs[0]
        b1 = b_cs[1]
        b2 = b_cs[2] if n_lora > 2 else b0
        b3 = b_cs[3] if n_lora > 3 else b0
        aligned_bn = all((b.data_ptr() % 16 == 0) and (b.stride(0) % 8 == 0) for b in b_cs)
        _lora_bwd_dy_dh_db_packed_ptrs_kernel[(split_m, total_g)](
            dy_c,
            h_c,
            b0,
            b1,
            b2,
            b3,
            group_meta,
            dh_part,
            db_buf,
            float(scaling),
            n_rows,
            r,
            m_chunk,
            dy_c.stride(0),
            h_c.stride(0),
            b0.stride(0),
            b1.stride(0),
            b2.stride(0),
            b3.stride(0),
            dh_part.stride(0) if compute_dh else 0,
            dh_part.stride(1) if compute_dh else 0,
            db_buf.stride(0) if (compute_db and not direct_db) else 0,
            db_buf.stride(1) if (compute_db and not direct_db) else (db_buf.stride(0) if compute_db else 0),
            N_LORA=n_lora,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            G_N=g_n,
            R_PAD=r_pad,
            ALIGNED_COLS=aligned_cols,
            DIRECT_DB=direct_db,
            COMPUTE_DH=compute_dh,
            COMPUTE_DB=compute_db,
            ALIGNED_DYM=aligned_dym,
            ALIGNED_BN=aligned_bn,
            num_warps=num_warps,
            num_stages=2,
        )
    else:
        b_cat = torch.cat(b_cs, dim=0)
        aligned_bn = (b_cat.data_ptr() % 16 == 0) and (b_cat.stride(0) % 8 == 0)
        _lora_bwd_dy_dh_db_packed_kernel[(split_m, total_g)](
            dy_c,
            h_c,
            b_cat,
            group_meta,
            dh_part,
            db_buf,
            float(scaling),
            n_rows,
            r,
            m_chunk,
            dy_c.stride(0),
            h_c.stride(0),
            b_cat.stride(0),
            dh_part.stride(0) if compute_dh else 0,
            dh_part.stride(1) if compute_dh else 0,
            db_buf.stride(0) if (compute_db and not direct_db) else 0,
            db_buf.stride(1) if (compute_db and not direct_db) else (db_buf.stride(0) if compute_db else 0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            G_N=g_n,
            R_PAD=r_pad,
            ALIGNED_COLS=aligned_cols,
            DIRECT_DB=direct_db,
            COMPUTE_DH=compute_dh,
            COMPUTE_DB=compute_db,
            ALIGNED_DYM=aligned_dym,
            ALIGNED_BN=aligned_bn,
            num_warps=num_warps,
            num_stages=2,
        )

    reduce_dh = compute_dh
    reduce_db = compute_db and not direct_db
    if reduce_dh or reduce_db:
        block_row = 64
        dh_blocks_per_lora = triton.cdiv(n_rows, block_row)
        dh_blocks = n_lora * dh_blocks_per_lora if reduce_dh else 0
        db_blocks = triton.cdiv(n_db_total, block_row) if reduce_db else 0
        _reduce_dh_db_fused_kernel[(dh_blocks + db_blocks,)](
            dh_part,
            dh_all if compute_dh else dy_c,
            lora_slots,
            db_buf,
            db_cat if compute_db else dy_c,
            n_rows,
            n_db_total,
            r,
            n_lora,
            dh_blocks,
            dh_blocks_per_lora,
            split_m,
            dh_part.stride(0) if reduce_dh else 0,
            dh_part.stride(1) if reduce_dh else 0,
            dh_all.stride(0) if compute_dh else 0,
            db_buf.stride(0) if reduce_db else 0,
            db_buf.stride(1) if reduce_db else 0,
            db_cat.stride(0) if compute_db else 0,
            BLOCK_ROW=block_row,
            R_PAD=r_pad,
            REDUCE_DH=reduce_dh,
            REDUCE_DB=reduce_db,
            num_warps=4,
        )

    dbs_out: list[torch.Tensor | None] = (
        list(db_cat.split(widths, dim=0)) if (compute_db and db_cat is not None) else [None] * n_lora
    )
    return dh_all, dbs_out


# ---------------------------------------------------------------------------
# 2. Backward Wide-x & dX_base Single-Read Fusion: dA = alpha*(dH^T @ x), dX = dX_base + alpha*(dH @ A)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N", "M_CHUNK"])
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
    K_DIV_BK: tl.constexpr = False,
    R_EXACT: tl.constexpr = False,
):
    """Single-read wide-x + wide-dX_base kernel computing ``dA`` partials and direct (optionally in-place) ``dX``."""
    pid_s = tl.program_id(0)
    pid_k = tl.program_id(1)

    m_start = pid_s * M_CHUNK
    m_end = tl.minimum(m_start + M_CHUNK, N)
    m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

    k_base = pid_k.to(tl.int64) * BLOCK_K
    offs_k = k_base + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), 16), 16)
    offs_r = tl.arange(0, R_PAD)
    if not K_DIV_BK:
        k_lim = tl.multiple_of(K, 8) if ALIGNED_K8 else K
        k_mask = offs_k < k_lim
    if not R_EXACT:
        r_mask = offs_r < R

    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_K8 else stride_xm.to(tl.int64)
    sdxb = tl.multiple_of(stride_dxbm.to(tl.int64), 8) if ALIGNED_K8 else stride_dxbm.to(tl.int64)
    sdxo = tl.multiple_of(stride_dxom.to(tl.int64), 8) if ALIGNED_K8 else stride_dxom.to(tl.int64)
    sar = tl.multiple_of(stride_ar.to(tl.int64), 8) if ALIGNED_K8 else stride_ar.to(tl.int64)
    sdhm = tl.multiple_of(stride_dhm.to(tl.int64), 8) if R_EXACT else stride_dhm.to(tl.int64)

    if COMPUTE_DX:
        a_ptrs = a_ptr + offs_r[:, None].to(tl.int64) * sar + offs_k[None, :]
        if K_DIV_BK and R_EXACT:
            a_tile = tl.load(a_ptrs)
        elif K_DIV_BK:
            a_tile = tl.load(a_ptrs, mask=r_mask[:, None], other=0.0)
        elif R_EXACT:
            a_tile = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
        else:
            a_tile = tl.load(a_ptrs, mask=r_mask[:, None] & k_mask[None, :], other=0.0)
    if COMPUTE_DA:
        da_acc = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)

    for it in range(m_iters):
        offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < m_end
        offs_m64 = tl.where(m_mask, offs_m, 0).to(tl.int64)

        if R_EXACT:
            dh_tile = tl.load(
                dh_ptr + offs_m64[:, None] * sdhm + offs_r[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
        else:
            dh_tile = tl.load(
                dh_ptr + offs_m64[:, None] * sdhm + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )

        if COMPUTE_DA:
            if K_DIV_BK:
                x_tile = tl.load(
                    x_ptr + offs_m64[:, None] * sxm + offs_k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            else:
                x_tile = tl.load(
                    x_ptr + offs_m64[:, None] * sxm + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            da_acc = tl.dot(tl.trans(dh_tile), x_tile, da_acc, input_precision="ieee", out_dtype=tl.float32)

        if COMPUTE_DX:
            dx_delta = tl.dot(dh_tile, a_tile, input_precision="ieee", out_dtype=tl.float32)
            if K_DIV_BK:
                dx_b = tl.load(
                    dx_base_ptr + offs_m64[:, None] * sdxb + offs_k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dx_val = (dx_b + scaling * dx_delta).to(dx_out_ptr.dtype.element_ty)
                tl.store(
                    dx_out_ptr + offs_m64[:, None] * sdxo + offs_k[None, :],
                    dx_val,
                    mask=m_mask[:, None],
                )
            else:
                mk_mask = m_mask[:, None] & k_mask[None, :]
                dx_b = tl.load(
                    dx_base_ptr + offs_m64[:, None] * sdxb + offs_k[None, :],
                    mask=mk_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dx_val = (dx_b + scaling * dx_delta).to(dx_out_ptr.dtype.element_ty)
                tl.store(
                    dx_out_ptr + offs_m64[:, None] * sdxo + offs_k[None, :],
                    dx_val,
                    mask=mk_mask,
                )

    if COMPUTE_DA:
        da_base = da_out_ptr if DIRECT_DA else (da_out_ptr + pid_s.to(tl.int64) * stride_da_s)
        da_scaled = da_acc * scaling
        da_val = da_scaled.to(da_out_ptr.dtype.element_ty) if DIRECT_DA else da_scaled
        da_ptrs = da_base + offs_r[:, None].to(tl.int64) * stride_da_r + offs_k[None, :]
        if K_DIV_BK and R_EXACT:
            tl.store(da_ptrs, da_val)
        elif K_DIV_BK:
            tl.store(da_ptrs, da_val, mask=r_mask[:, None])
        elif R_EXACT:
            tl.store(da_ptrs, da_val, mask=k_mask[None, :])
        else:
            tl.store(da_ptrs, da_val, mask=r_mask[:, None] & k_mask[None, :])


@triton.jit(do_not_specialize=["N", "M_CHUNK", "SPLIT_M"])
def _lora_bwd_da_dx_opt_kernel(
    x_ptr,
    dx_base_ptr,
    dh_ptr,
    a0_ptr,
    a1_ptr,
    a2_ptr,
    a3_ptr,
    dx_out_ptr,
    da_part_ptr,
    da_out_ptr,
    done_cnt_ptr,
    scaling,
    N,
    K,
    R,
    R_EACH,
    M_CHUNK,
    SPLIT_M,
    stride_xm,
    stride_dxbm,
    stride_dhm,
    stride_a0r,
    stride_a1r,
    stride_a2r,
    stride_a3r,
    stride_dxom,
    stride_da_s,
    stride_da_r,
    stride_dao_r,
    N_LORA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    R_PAD: tl.constexpr,
    DIRECT_DA: tl.constexpr,
    FUSED_REDUCE: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    ALIGNED_K8: tl.constexpr,
    K_DIV_BK: tl.constexpr,
):
    """Zero-cat, zero-spill multi-pointer ``dA``/``dX`` backward with ``LDG.E.128``, ``evict_first``, and L2 ``dA`` reduction."""
    pid_s = tl.program_id(0)
    pid_k = tl.program_id(1)

    m_start = pid_s * M_CHUNK
    m_end = tl.minimum(m_start + M_CHUNK, N)
    m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

    k_base = pid_k.to(tl.int64) * BLOCK_K
    offs_k = k_base + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), 16), BLOCK_K)
    k_lim = tl.multiple_of(K, 8) if ALIGNED_K8 else K
    k_mask = offs_k < k_lim
    offs_re = tl.arange(0, R_PAD)
    re_mask = offs_re < R_EACH

    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_K8 else stride_xm.to(tl.int64)
    sdxb = tl.multiple_of(stride_dxbm.to(tl.int64), 8) if ALIGNED_K8 else stride_dxbm.to(tl.int64)
    sdxo = tl.multiple_of(stride_dxom.to(tl.int64), 8) if ALIGNED_K8 else stride_dxom.to(tl.int64)
    sa0 = tl.multiple_of(stride_a0r.to(tl.int64), 8) if ALIGNED_K8 else stride_a0r.to(tl.int64)
    ak_mask = re_mask[:, None] if K_DIV_BK else (re_mask[:, None] & k_mask[None, :])

    if COMPUTE_DX:
        a0 = tl.load(a0_ptr + offs_re[:, None].to(tl.int64) * sa0 + offs_k[None, :], mask=ak_mask, other=0.0)
        if N_LORA > 1:
            sa1 = tl.multiple_of(stride_a1r.to(tl.int64), 8) if ALIGNED_K8 else stride_a1r.to(tl.int64)
            a1 = tl.load(a1_ptr + offs_re[:, None].to(tl.int64) * sa1 + offs_k[None, :], mask=ak_mask, other=0.0)
        if N_LORA > 2:
            sa2 = tl.multiple_of(stride_a2r.to(tl.int64), 8) if ALIGNED_K8 else stride_a2r.to(tl.int64)
            a2 = tl.load(a2_ptr + offs_re[:, None].to(tl.int64) * sa2 + offs_k[None, :], mask=ak_mask, other=0.0)
        if N_LORA > 3:
            sa3 = tl.multiple_of(stride_a3r.to(tl.int64), 8) if ALIGNED_K8 else stride_a3r.to(tl.int64)
            a3 = tl.load(a3_ptr + offs_re[:, None].to(tl.int64) * sa3 + offs_k[None, :], mask=ak_mask, other=0.0)
    if COMPUTE_DA:
        da0 = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)
        if N_LORA > 1:
            da1 = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)
        if N_LORA > 2:
            da2 = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)
        if N_LORA > 3:
            da3 = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)

    for it in range(m_iters):
        offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < m_end
        offs_m64 = offs_m.to(tl.int64)

        if COMPUTE_DA:
            if K_DIV_BK:
                x_tile = tl.load(
                    x_ptr + offs_m64[:, None] * sxm + offs_k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                )
            else:
                x_tile = tl.load(
                    x_ptr + offs_m64[:, None] * sxm + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )

        dh0 = tl.load(
            dh_ptr + offs_m64[:, None] * stride_dhm + offs_re[None, :],
            mask=m_mask[:, None] & re_mask[None, :],
            other=0.0,
        )
        if COMPUTE_DA:
            da0 = tl.dot(tl.trans(dh0), x_tile, da0, input_precision="ieee", out_dtype=tl.float32)
        if COMPUTE_DX:
            dx_delta = tl.dot(dh0, a0, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 1:
            dh1 = tl.load(
                dh_ptr + offs_m64[:, None] * stride_dhm + (R_EACH + offs_re)[None, :],
                mask=m_mask[:, None] & re_mask[None, :],
                other=0.0,
            )
            if COMPUTE_DA:
                da1 = tl.dot(tl.trans(dh1), x_tile, da1, input_precision="ieee", out_dtype=tl.float32)
            if COMPUTE_DX:
                dx_delta = tl.dot(dh1, a1, dx_delta, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 2:
            dh2 = tl.load(
                dh_ptr + offs_m64[:, None] * stride_dhm + (2 * R_EACH + offs_re)[None, :],
                mask=m_mask[:, None] & re_mask[None, :],
                other=0.0,
            )
            if COMPUTE_DA:
                da2 = tl.dot(tl.trans(dh2), x_tile, da2, input_precision="ieee", out_dtype=tl.float32)
            if COMPUTE_DX:
                dx_delta = tl.dot(dh2, a2, dx_delta, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 3:
            dh3 = tl.load(
                dh_ptr + offs_m64[:, None] * stride_dhm + (3 * R_EACH + offs_re)[None, :],
                mask=m_mask[:, None] & re_mask[None, :],
                other=0.0,
            )
            if COMPUTE_DA:
                da3 = tl.dot(tl.trans(dh3), x_tile, da3, input_precision="ieee", out_dtype=tl.float32)
            if COMPUTE_DX:
                dx_delta = tl.dot(dh3, a3, dx_delta, input_precision="ieee", out_dtype=tl.float32)

        if COMPUTE_DX:
            if K_DIV_BK:
                dx_b = tl.load(
                    dx_base_ptr + offs_m64[:, None] * sdxb + offs_k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    dx_out_ptr + offs_m64[:, None] * sdxo + offs_k[None, :],
                    (dx_b + scaling * dx_delta).to(dx_out_ptr.dtype.element_ty),
                    mask=m_mask[:, None],
                )
            else:
                mk_mask = m_mask[:, None] & k_mask[None, :]
                dx_b = tl.load(
                    dx_base_ptr + offs_m64[:, None] * sdxb + offs_k[None, :],
                    mask=mk_mask,
                    other=0.0,
                ).to(tl.float32)
                tl.store(
                    dx_out_ptr + offs_m64[:, None] * sdxo + offs_k[None, :],
                    (dx_b + scaling * dx_delta).to(dx_out_ptr.dtype.element_ty),
                    mask=mk_mask,
                )

    if COMPUTE_DA:
        r0_idx = offs_re[:, None].to(tl.int64)
        if DIRECT_DA:
            tl.store(
                da_out_ptr + r0_idx * stride_dao_r + offs_k[None, :],
                (da0 * scaling).to(da_out_ptr.dtype.element_ty),
                mask=ak_mask,
            )
            if N_LORA > 1:
                tl.store(
                    da_out_ptr + (R_EACH + r0_idx) * stride_dao_r + offs_k[None, :],
                    (da1 * scaling).to(da_out_ptr.dtype.element_ty),
                    mask=ak_mask,
                )
            if N_LORA > 2:
                tl.store(
                    da_out_ptr + (2 * R_EACH + r0_idx) * stride_dao_r + offs_k[None, :],
                    (da2 * scaling).to(da_out_ptr.dtype.element_ty),
                    mask=ak_mask,
                )
            if N_LORA > 3:
                tl.store(
                    da_out_ptr + (3 * R_EACH + r0_idx) * stride_dao_r + offs_k[None, :],
                    (da3 * scaling).to(da_out_ptr.dtype.element_ty),
                    mask=ak_mask,
                )
        elif FUSED_REDUCE:
            part_base = da_part_ptr + pid_s.to(tl.int64) * stride_da_s
            da0 = da0 * scaling
            tl.store(part_base + r0_idx * stride_da_r + offs_k[None, :], da0, mask=ak_mask, cache_modifier=".cg")
            if N_LORA > 1:
                da1 = da1 * scaling
                tl.store(
                    part_base + (R_EACH + r0_idx) * stride_da_r + offs_k[None, :],
                    da1,
                    mask=ak_mask,
                    cache_modifier=".cg",
                )
            if N_LORA > 2:
                da2 = da2 * scaling
                tl.store(
                    part_base + (2 * R_EACH + r0_idx) * stride_da_r + offs_k[None, :],
                    da2,
                    mask=ak_mask,
                    cache_modifier=".cg",
                )
            if N_LORA > 3:
                da3 = da3 * scaling
                tl.store(
                    part_base + (3 * R_EACH + r0_idx) * stride_da_r + offs_k[None, :],
                    da3,
                    mask=ak_mask,
                    cache_modifier=".cg",
                )
            tl.debug_barrier()
            arrived = tl.atomic_add(done_cnt_ptr + pid_k, 1, sem="acq_rel", scope="gpu")
            if arrived == SPLIT_M - 1:
                tl.atomic_xchg(done_cnt_ptr + pid_k, 0, sem="release", scope="gpu")
                da0 = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)
                if N_LORA > 1:
                    da1 = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)
                if N_LORA > 2:
                    da2 = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)
                if N_LORA > 3:
                    da3 = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)
                for s in range(SPLIT_M):
                    sp = da_part_ptr + s.to(tl.int64) * stride_da_s
                    da0 += tl.load(
                        sp + r0_idx * stride_da_r + offs_k[None, :], mask=ak_mask, other=0.0, cache_modifier=".cg"
                    )
                    if N_LORA > 1:
                        da1 += tl.load(
                            sp + (R_EACH + r0_idx) * stride_da_r + offs_k[None, :],
                            mask=ak_mask,
                            other=0.0,
                            cache_modifier=".cg",
                        )
                    if N_LORA > 2:
                        da2 += tl.load(
                            sp + (2 * R_EACH + r0_idx) * stride_da_r + offs_k[None, :],
                            mask=ak_mask,
                            other=0.0,
                            cache_modifier=".cg",
                        )
                    if N_LORA > 3:
                        da3 += tl.load(
                            sp + (3 * R_EACH + r0_idx) * stride_da_r + offs_k[None, :],
                            mask=ak_mask,
                            other=0.0,
                            cache_modifier=".cg",
                        )
                tl.store(
                    da_out_ptr + r0_idx * stride_dao_r + offs_k[None, :],
                    da0.to(da_out_ptr.dtype.element_ty),
                    mask=ak_mask,
                )
                if N_LORA > 1:
                    tl.store(
                        da_out_ptr + (R_EACH + r0_idx) * stride_dao_r + offs_k[None, :],
                        da1.to(da_out_ptr.dtype.element_ty),
                        mask=ak_mask,
                    )
                if N_LORA > 2:
                    tl.store(
                        da_out_ptr + (2 * R_EACH + r0_idx) * stride_dao_r + offs_k[None, :],
                        da2.to(da_out_ptr.dtype.element_ty),
                        mask=ak_mask,
                    )
                if N_LORA > 3:
                    tl.store(
                        da_out_ptr + (3 * R_EACH + r0_idx) * stride_dao_r + offs_k[None, :],
                        da3.to(da_out_ptr.dtype.element_ty),
                        mask=ak_mask,
                    )
        else:
            part_base = da_part_ptr + pid_s.to(tl.int64) * stride_da_s
            tl.store(part_base + r0_idx * stride_da_r + offs_k[None, :], da0 * scaling, mask=ak_mask)
            if N_LORA > 1:
                tl.store(part_base + (R_EACH + r0_idx) * stride_da_r + offs_k[None, :], da1 * scaling, mask=ak_mask)
            if N_LORA > 2:
                tl.store(
                    part_base + (2 * R_EACH + r0_idx) * stride_da_r + offs_k[None, :], da2 * scaling, mask=ak_mask
                )
            if N_LORA > 3:
                tl.store(
                    part_base + (3 * R_EACH + r0_idx) * stride_da_r + offs_k[None, :], da3 * scaling, mask=ak_mask
                )


@triton.jit(do_not_specialize=["ROWS", "SPLITS"])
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
    """Atomic-free FP32 reduction along dim 0 of ``[SPLITS, ROWS, COLS] -> [ROWS, COLS]``."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    r_mask = offs_r < ROWS
    c_mask = offs_c < COLS
    offs_r64 = offs_r.to(tl.int64)

    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for s in range(SPLITS):
        acc += tl.load(
            part_ptr + s * stride_ps + offs_r64[:, None] * stride_pr + offs_c[None, :],
            mask=r_mask[:, None] & c_mask[None, :],
            other=0.0,
        )

    tl.store(
        out_ptr + offs_r64[:, None] * stride_or + offs_c[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=r_mask[:, None] & c_mask[None, :],
    )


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
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Run ``_lora_bwd_da_dx_kernel`` for a single chunk with ``R <= 64``."""
    n_rows, k_dim = x_c.shape
    r_dim = dh_c.shape[1]
    r_pad = max(16, triton.next_power_of_2(r_dim))

    opt_on = inkling_router_lora_opt_enabled() and x_c.is_cuda
    block_m = 64
    block_k = 128 if n_rows >= 2048 else 64
    n_k_blocks = triton.cdiv(k_dim, block_k)
    max_splits = 12 if r_pad <= 32 else 8
    split_m, m_chunk = _choose_split_m(n_rows, block_m, n_k_blocks, target_ctas=288, max_splits=max_splits)
    direct_da = split_m == 1

    if compute_dx:
        assert dx_base_c is not None and a_c is not None
        dx_out = dx_base_c if inplace else torch.empty_like(dx_base_c)
    else:
        dx_out = None

    da_dtype = a_c.dtype if a_c is not None else x_c.dtype
    da_out = torch.empty((r_dim, k_dim), device=x_c.device, dtype=da_dtype) if compute_da else None
    if compute_da:
        da_buf = da_out if direct_da else torch.empty((split_m, r_dim, k_dim), device=x_c.device, dtype=torch.float32)
    else:
        da_buf = x_c

    aligned_k8 = (
        (k_dim % 8) == 0
        and (x_c.data_ptr() % 16 == 0)
        and (x_c.stride(0) % 8 == 0)
        and (
            not compute_dx
            or (
                dx_base_c is not None
                and dx_out is not None
                and a_c is not None
                and (dx_base_c.data_ptr() % 16 == 0)
                and (dx_base_c.stride(0) % 8 == 0)
                and (dx_out.data_ptr() % 16 == 0)
                and (dx_out.stride(0) % 8 == 0)
                and (a_c.data_ptr() % 16 == 0)
                and (a_c.stride(0) % 8 == 0)
            )
        )
    )
    r_exact = (r_dim == r_pad) and ((r_dim % 8) == 0) and (dh_c.data_ptr() % 16 == 0) and (dh_c.stride(0) % 8 == 0)
    num_warps = 8
    done_cnt = (
        _get_done_cnt_buffer(x_c.device, n_k_blocks)
        if (opt_on and compute_da and not direct_da and split_m <= 4)
        else None
    )
    if opt_on and done_cnt is not None:
        fused_red = True
        _lora_bwd_da_dx_opt_kernel[(split_m, n_k_blocks)](
            x_c,
            dx_base_c if compute_dx and dx_base_c is not None else x_c,
            dh_c,
            a_c if compute_dx and a_c is not None else x_c,
            a_c if compute_dx and a_c is not None else x_c,
            a_c if compute_dx and a_c is not None else x_c,
            a_c if compute_dx and a_c is not None else x_c,
            dx_out if compute_dx and dx_out is not None else x_c,
            da_buf,
            da_out if compute_da and da_out is not None else x_c,
            done_cnt if done_cnt is not None else x_c,
            float(scaling),
            n_rows,
            k_dim,
            r_dim,
            r_dim,
            m_chunk,
            split_m,
            x_c.stride(0),
            dx_base_c.stride(0) if (compute_dx and dx_base_c is not None) else 0,
            dh_c.stride(0),
            a_c.stride(0) if (compute_dx and a_c is not None) else 0,
            0,
            0,
            0,
            dx_out.stride(0) if (compute_dx and dx_out is not None) else 0,
            da_buf.stride(0) if (compute_da and not direct_da) else 0,
            da_buf.stride(1) if (compute_da and not direct_da) else (da_buf.stride(0) if compute_da else 0),
            da_out.stride(0) if (compute_da and da_out is not None) else 0,
            N_LORA=1,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            R_PAD=r_pad,
            DIRECT_DA=direct_da,
            FUSED_REDUCE=fused_red,
            COMPUTE_DA=compute_da,
            COMPUTE_DX=compute_dx,
            ALIGNED_K8=aligned_k8,
            K_DIV_BK=(k_dim % block_k == 0),
            num_warps=8,
            num_stages=2,
        )
        if compute_da and not direct_da and not fused_red and da_out is not None:
            block_r_red = min(32, r_pad)
            block_c_red = 32
            _reduce_splits_2d_kernel[(triton.cdiv(r_dim, block_r_red), triton.cdiv(k_dim, block_c_red))](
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

    _lora_bwd_da_dx_kernel[(split_m, n_k_blocks)](
        x_c,
        dx_base_c if compute_dx and dx_base_c is not None else x_c,
        dh_c,
        a_c if compute_dx and a_c is not None else x_c,
        dx_out if compute_dx and dx_out is not None else x_c,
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
        K_DIV_BK=(k_dim % block_k == 0),
        R_EXACT=r_exact,
        num_warps=num_warps,
        num_stages=2,
    )

    if compute_da and not direct_da and da_out is not None:
        block_r_red = min(32, r_pad)
        block_c_red = 32
        _reduce_splits_2d_kernel[(triton.cdiv(r_dim, block_r_red), triton.cdiv(k_dim, block_c_red))](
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
    scaling: float,
    *,
    inplace: bool = False,
    compute_da: bool = True,
    compute_dx: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Single-read wide-x & wide-dX_base fusion: ``dA = scaling * (dH^T @ x)``, ``dX = dX_base + scaling * (dH @ A)``."""
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    dh_c = dh if dh.stride(-1) == 1 else dh.contiguous()
    dx_base_c = None
    if compute_dx:
        if dx_base is None or lora_a is None:
            raise ValueError("dx_base and lora_a are required when compute_dx=True")
        dx_base_c = dx_base if dx_base.stride(-1) == 1 else dx_base.contiguous()
    a_c = (lora_a if lora_a.stride(-1) == 1 else lora_a.contiguous()) if lora_a is not None else None

    n_rows, k_dim = x_c.shape
    r_tot = dh_c.shape[1]

    if n_rows == 0:
        da_dtype = a_c.dtype if a_c is not None else x_c.dtype
        da_zero = torch.zeros((r_tot, k_dim), device=x_c.device, dtype=da_dtype) if compute_da else None
        dx_empty = (
            (dx_base_c if inplace else torch.empty_like(dx_base_c)) if (compute_dx and dx_base_c is not None) else None
        )
        return da_zero, dx_empty

    if not compute_da and not compute_dx:
        return None, None

    if r_tot <= 64:
        return _fused_lora_bwd_da_dx_chunk(
            x_c,
            dx_base_c,
            dh_c,
            a_c,
            scaling,
            inplace=inplace,
            compute_da=compute_da,
            compute_dx=compute_dx,
        )

    # Arbitrary R_tot > 64: tile along rank in chunks of 64, accumulating dX in-place after chunk 0.
    da_chunks: list[torch.Tensor] = []
    cur_dx = dx_base_c
    for r0 in range(0, r_tot, 64):
        r1 = min(r0 + 64, r_tot)
        da_i, cur_dx = _fused_lora_bwd_da_dx_chunk(
            x_c,
            cur_dx,
            dh_c[:, r0:r1].contiguous(),
            a_c[r0:r1] if a_c is not None else None,
            scaling,
            inplace=(inplace or r0 > 0),
            compute_da=compute_da,
            compute_dx=compute_dx,
        )
        if compute_da and da_i is not None:
            da_chunks.append(da_i)
    da_out = torch.cat(da_chunks, dim=0) if compute_da else None
    return da_out, cur_dx


def fused_lora_bwd_da_dx_ptrs(
    x: torch.Tensor,
    dx_base: torch.Tensor | None,
    dh: torch.Tensor,
    a_weights: tuple[torch.Tensor, ...] | list[torch.Tensor],
    scaling: float,
    *,
    inplace: bool = False,
    compute_da: bool = True,
    compute_dx: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Zero-cat multi-pointer ``dA``/``dX`` backward reading up to 4 separate ``A_i`` tensors directly."""
    n_lora = len(a_weights)
    if n_lora == 1:
        return fused_lora_bwd_da_dx(
            x, dx_base, dh, a_weights[0], scaling, inplace=inplace, compute_da=compute_da, compute_dx=compute_dx
        )
    ranks = tuple(a.shape[0] for a in a_weights)
    r_each = ranks[0]
    r_tot = sum(ranks)
    if (
        not inkling_router_lora_opt_enabled()
        or not x.is_cuda
        or n_lora != 2
        or r_tot > 64
        or any(rk != r_each for rk in ranks)
        or (r_each & (r_each - 1)) != 0
    ):
        a_cat = torch.cat(a_weights, dim=0)
        return fused_lora_bwd_da_dx(
            x, dx_base, dh, a_cat, scaling, inplace=inplace, compute_da=compute_da, compute_dx=compute_dx
        )

    x_c = x if x.stride(-1) == 1 else x.contiguous()
    dh_c = dh if dh.stride(-1) == 1 else dh.contiguous()
    a_cs = [a if a.stride(-1) == 1 else a.contiguous() for a in a_weights]
    dx_base_c = (
        (dx_base if dx_base.stride(-1) == 1 else dx_base.contiguous())
        if (compute_dx and dx_base is not None)
        else None
    )
    n_rows, k_dim = x_c.shape
    if n_rows == 0:
        da_zero = torch.zeros((r_tot, k_dim), device=x_c.device, dtype=a_cs[0].dtype) if compute_da else None
        dx_empty = (
            (dx_base_c if inplace else torch.empty_like(dx_base_c)) if (compute_dx and dx_base_c is not None) else None
        )
        return da_zero, dx_empty

    r_pad = max(16, triton.next_power_of_2(r_each))
    block_m = 64
    block_k = 128 if n_rows >= 2048 else 64
    n_k_blocks = triton.cdiv(k_dim, block_k)
    max_splits = 12 if r_tot <= 32 else 8
    split_m, m_chunk = _choose_split_m(n_rows, block_m, n_k_blocks, target_ctas=288, max_splits=max_splits)
    direct_da = split_m == 1

    dx_out = (
        (dx_base_c if inplace else torch.empty_like(dx_base_c)) if (compute_dx and dx_base_c is not None) else None
    )
    da_out = torch.empty((r_tot, k_dim), device=x_c.device, dtype=a_cs[0].dtype) if compute_da else None
    da_buf = (
        (da_out if direct_da else torch.empty((split_m, r_tot, k_dim), device=x_c.device, dtype=torch.float32))
        if compute_da
        else x_c
    )
    done_cnt = (
        _get_done_cnt_buffer(x_c.device, n_k_blocks) if (compute_da and not direct_da and split_m <= 4) else None
    )
    fused_red = compute_da and not direct_da and done_cnt is not None

    a0 = a_cs[0]
    a1 = a_cs[1]
    a2 = a_cs[2] if n_lora > 2 else a0
    a3 = a_cs[3] if n_lora > 3 else a0
    aligned_k8 = (
        (k_dim % 8) == 0
        and (x_c.data_ptr() % 16 == 0)
        and (x_c.stride(0) % 8 == 0)
        and all((a.data_ptr() % 16 == 0) and (a.stride(0) % 8 == 0) for a in a_cs)
        and (
            not compute_dx
            or (
                dx_base_c is not None
                and dx_out is not None
                and (dx_base_c.data_ptr() % 16 == 0)
                and (dx_base_c.stride(0) % 8 == 0)
                and (dx_out.data_ptr() % 16 == 0)
                and (dx_out.stride(0) % 8 == 0)
            )
        )
    )
    _lora_bwd_da_dx_opt_kernel[(split_m, n_k_blocks)](
        x_c,
        dx_base_c if compute_dx and dx_base_c is not None else x_c,
        dh_c,
        a0,
        a1,
        a2,
        a3,
        dx_out if compute_dx and dx_out is not None else x_c,
        da_buf,
        da_out if compute_da and da_out is not None else x_c,
        done_cnt if done_cnt is not None else x_c,
        float(scaling),
        n_rows,
        k_dim,
        r_tot,
        r_each,
        m_chunk,
        split_m,
        x_c.stride(0),
        dx_base_c.stride(0) if (compute_dx and dx_base_c is not None) else 0,
        dh_c.stride(0),
        a0.stride(0),
        a1.stride(0),
        a2.stride(0),
        a3.stride(0),
        dx_out.stride(0) if (compute_dx and dx_out is not None) else 0,
        da_buf.stride(0) if (compute_da and not direct_da) else 0,
        da_buf.stride(1) if (compute_da and not direct_da) else (da_buf.stride(0) if compute_da else 0),
        da_out.stride(0) if (compute_da and da_out is not None) else 0,
        N_LORA=n_lora,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        R_PAD=r_pad,
        DIRECT_DA=direct_da,
        FUSED_REDUCE=fused_red,
        COMPUTE_DA=compute_da,
        COMPUTE_DX=compute_dx,
        ALIGNED_K8=aligned_k8,
        K_DIV_BK=(k_dim % block_k == 0),
        num_warps=8,
        num_stages=1 if n_lora >= 3 else 2,
    )
    if compute_da and not direct_da and not fused_red and da_out is not None:
        block_r_red = min(32, r_pad)
        block_c_red = 32
        _reduce_splits_2d_kernel[(triton.cdiv(r_tot, block_r_red), triton.cdiv(k_dim, block_c_red))](
            da_buf,
            da_out,
            r_tot,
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


# ---------------------------------------------------------------------------
# 3. Forward Wide-x Single-Read Fusion: MXFP8 Blocked Quant + LoRA A (h = x @ A^T)
# ---------------------------------------------------------------------------


@triton.jit
def _e8m0_rceil_scale_and_inv(amax_f32):
    """OCP MX RCEIL E8M0 scale matching ``quack.to_mx(scaling_mode='rceil')`` and exact ``inv_scale``."""
    scaled = amax_f32 * (1.0 / 448.0)
    is_zero = scaled <= 0.0
    bits = scaled.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    has_mant = (bits & 0x7FFFFF) != 0
    code = tl.where(is_zero, 0, tl.minimum(tl.maximum(exp + tl.where(has_mant, 1, 0), 1), 254))
    safe_code = tl.where(is_zero, 127, code)
    inv_scale = tl.where(is_zero, 0.0, ((254 - safe_code) << 23).to(tl.float32, bitcast=True))
    return code.to(tl.uint8), inv_scale


@triton.jit(do_not_specialize=["M", "K", "RM", "RK", "RK_CHUNK"])
def _fused_mxfp8_quant_and_lora_a_kernel(
    x_ptr,
    a_ptr,
    q_ptr,
    sf_ptr,
    h_out_ptr,
    M,
    K,
    R,
    RM,
    RK,
    RK_CHUNK,
    stride_xm,
    stride_ar,
    stride_hs,
    stride_hm,
    R_PAD: tl.constexpr,
    DIRECT_H: tl.constexpr,
    ALIGNED_8: tl.constexpr = False,
    K_DIV_128: tl.constexpr = False,
    R_EXACT: tl.constexpr = False,
):
    """Single-read BF16/FP32 -> MXFP8 E4M3 + ``(RM, RK, 32, 4, 4)`` E8M0 blocked SF AND ``h = x @ A^T``."""
    pid_m = tl.program_id(0)
    pid_sk = tl.program_id(1)

    rk_start = pid_sk * RK_CHUNK
    rk_end = tl.minimum(rk_start + RK_CHUNK, RK)
    rk_iters = tl.maximum(rk_end - rk_start, 0)

    offs_r32 = tl.arange(0, 32)
    offs_k128 = tl.arange(0, 128)
    offs_k4 = tl.arange(0, 4)
    offs_rank = tl.arange(0, R_PAD)

    rows = pid_m * 32 + offs_r32
    m_mask = rows < M
    rows64 = tl.where(m_mask, rows, 0).to(tl.int64)
    r_mask = offs_rank < R

    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_8 else stride_xm.to(tl.int64)
    sar = tl.multiple_of(stride_ar.to(tl.int64), 8) if ALIGNED_8 else stride_ar.to(tl.int64)
    shm = tl.multiple_of(stride_hm.to(tl.int64), 8) if (ALIGNED_8 and R_EXACT) else stride_hm.to(tl.int64)

    rm_idx = (pid_m // 4).to(tl.int64)
    r4 = (pid_m % 4).to(tl.int64)
    k_pad = RK.to(tl.int64) * 128

    h_acc = tl.zeros((32, R_PAD), dtype=tl.float32)

    for it in range(rk_iters):
        rk_idx = rk_start + it
        cols = rk_idx * 128 + offs_k128
        if ALIGNED_8:
            cols = tl.max_contiguous(tl.multiple_of(cols, 128), 128)

        if K_DIV_128:
            x_raw = tl.load(x_ptr + rows64[:, None] * sxm + cols[None, :], mask=m_mask[:, None], other=0.0)
            if R_EXACT:
                a_tile = tl.load(a_ptr + offs_rank[:, None].to(tl.int64) * sar + cols[None, :])
            else:
                a_tile = tl.load(
                    a_ptr + offs_rank[:, None].to(tl.int64) * sar + cols[None, :],
                    mask=r_mask[:, None],
                    other=0.0,
                )
        else:
            k_mask = cols < K
            x_raw = tl.load(
                x_ptr + rows64[:, None] * sxm + cols[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a_tile = tl.load(
                a_ptr + offs_rank[:, None].to(tl.int64) * sar + cols[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )

        # Fused LoRA-A projection FIRST so x_raw dies before FP32 MXFP8 expansion (zero register spill).
        h_acc = tl.dot(x_raw, tl.trans(a_tile), h_acc, input_precision="ieee", out_dtype=tl.float32)

        # Bit-exact OCP MXFP8 E4M3 quantization + sm_120 (RM, RK, 32, 4, 4) blocked E8M0 scales.
        x_blk = tl.reshape(x_raw.to(tl.float32), [32, 4, 32])
        amax = tl.max(tl.abs(x_blk), axis=2)
        code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0),
            [32, 128],
        ).to(tl.float8e4nv)
        tl.store(q_ptr + rows64[:, None] * k_pad + cols[None, :], q_f8, mask=m_mask[:, None])

        sf_base = (rm_idx * RK + rk_idx) * 512 + r4 * 4
        sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :]
        sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
        tl.store(sf_ptrs, sc_out)

    h_base = h_out_ptr if DIRECT_H else (h_out_ptr + pid_sk.to(tl.int64) * stride_hs)
    h_val = h_acc.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h_acc
    h_ptrs = h_base + rows64[:, None] * shm + offs_rank[None, :]
    if R_EXACT:
        tl.store(h_ptrs, h_val, mask=m_mask[:, None])
    else:
        tl.store(h_ptrs, h_val, mask=m_mask[:, None] & r_mask[None, :])


@triton.jit(do_not_specialize=["M", "K", "RM", "RK", "RK_CHUNK"])
def _fused_mxfp8_quant_and_lora_a_opt_kernel(
    x_ptr,
    a0_ptr,
    a1_ptr,
    a2_ptr,
    a3_ptr,
    q_ptr,
    sf_ptr,
    h_out_ptr,
    M,
    K,
    R,
    R_EACH,
    RM,
    RK,
    RK_CHUNK,
    stride_xm,
    stride_a0r,
    stride_a1r,
    stride_a2r,
    stride_a3r,
    stride_hs,
    stride_hm,
    N_LORA: tl.constexpr,
    R_PAD: tl.constexpr,
    DIRECT_H: tl.constexpr,
    ALIGNED_8: tl.constexpr,
    K_DIV_128: tl.constexpr,
    M_DIV_32: tl.constexpr,
):
    """Zero-cat SM120 32-row single-read MXFP8 quant + per-LoRA [R_PAD, 128] dot."""
    pid_m = tl.program_id(0)
    pid_sk = tl.program_id(1)

    rk_start = pid_sk * RK_CHUNK
    rk_end = tl.minimum(rk_start + RK_CHUNK, RK)
    rk_iters = tl.maximum(rk_end - rk_start, 0)

    offs_r32 = tl.arange(0, 32)
    offs_k128 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 16), 128)
    offs_k4 = tl.arange(0, 4)
    offs_re = tl.arange(0, R_PAD)

    rows = pid_m * 32 + offs_r32
    rows64 = rows.to(tl.int64)
    m_mask = rows < M
    re_mask = offs_re < R_EACH

    rm_idx = (pid_m // 4).to(tl.int64)
    r4 = (pid_m % 4).to(tl.int64)
    k_pad = tl.multiple_of(RK.to(tl.int64) * 128, 128)
    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_8 else stride_xm.to(tl.int64)
    sa0 = tl.multiple_of(stride_a0r.to(tl.int64), 8) if ALIGNED_8 else stride_a0r.to(tl.int64)
    shm = tl.multiple_of(stride_hm.to(tl.int64), 8) if ALIGNED_8 else stride_hm.to(tl.int64)
    if N_LORA > 1:
        sa1 = tl.multiple_of(stride_a1r.to(tl.int64), 8) if ALIGNED_8 else stride_a1r.to(tl.int64)
    if N_LORA > 2:
        sa2 = tl.multiple_of(stride_a2r.to(tl.int64), 8) if ALIGNED_8 else stride_a2r.to(tl.int64)
    if N_LORA > 3:
        sa3 = tl.multiple_of(stride_a3r.to(tl.int64), 8) if ALIGNED_8 else stride_a3r.to(tl.int64)

    h0 = tl.zeros((32, R_PAD), dtype=tl.float32)
    if N_LORA > 1:
        h1 = tl.zeros((32, R_PAD), dtype=tl.float32)
    if N_LORA > 2:
        h2 = tl.zeros((32, R_PAD), dtype=tl.float32)
    if N_LORA > 3:
        h3 = tl.zeros((32, R_PAD), dtype=tl.float32)

    re64 = offs_re[:, None].to(tl.int64)
    for it in range(rk_iters):
        rk_idx = (rk_start + it).to(tl.int64)
        k_off = rk_idx * 128
        cols = k_off + offs_k128
        if K_DIV_128 and M_DIV_32:
            x_raw = tl.load(x_ptr + rows64[:, None] * sxm + cols[None, :])
        elif K_DIV_128:
            x_raw = tl.load(
                x_ptr + rows64[:, None] * sxm + cols[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
        else:
            k_mask = cols < K
            x_raw = tl.load(
                x_ptr + rows64[:, None] * sxm + cols[None, :],
                mask=(k_mask[None, :] if M_DIV_32 else (m_mask[:, None] & k_mask[None, :])),
                other=0.0,
            )

        ak_mask = re_mask[:, None] if K_DIV_128 else (re_mask[:, None] & (cols < K)[None, :])
        a_tile = tl.load(a0_ptr + re64 * sa0 + cols[None, :], mask=ak_mask, other=0.0)
        h0 = tl.dot(x_raw, tl.trans(a_tile), h0, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 1:
            a_tile = tl.load(a1_ptr + re64 * sa1 + cols[None, :], mask=ak_mask, other=0.0)
            h1 = tl.dot(x_raw, tl.trans(a_tile), h1, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 2:
            a_tile = tl.load(a2_ptr + re64 * sa2 + cols[None, :], mask=ak_mask, other=0.0)
            h2 = tl.dot(x_raw, tl.trans(a_tile), h2, input_precision="ieee", out_dtype=tl.float32)
        if N_LORA > 3:
            a_tile = tl.load(a3_ptr + re64 * sa3 + cols[None, :], mask=ak_mask, other=0.0)
            h3 = tl.dot(x_raw, tl.trans(a_tile), h3, input_precision="ieee", out_dtype=tl.float32)

        x_blk = tl.reshape(x_raw.to(tl.float32), [32, 4, 32])
        amax = tl.max(tl.abs(x_blk), axis=2)
        code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0),
            [32, 128],
        ).to(tl.float8e4nv)
        if M_DIV_32:
            tl.store(q_ptr + rows64[:, None] * k_pad + cols[None, :], q_f8)
        else:
            tl.store(q_ptr + rows64[:, None] * k_pad + cols[None, :], q_f8, mask=m_mask[:, None])

        sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4 * 4
        sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :]
        sc_out = code_u8 if M_DIV_32 else tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
        tl.store(sf_ptrs, sc_out)

    h_base = h_out_ptr if DIRECT_H else (h_out_ptr + pid_sk.to(tl.int64) * stride_hs)
    hm_mask = re_mask[None, :] if M_DIV_32 else (m_mask[:, None] & re_mask[None, :])
    tl.store(
        h_base + rows64[:, None] * shm + offs_re[None, :],
        h0.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h0,
        mask=hm_mask,
    )
    if N_LORA > 1:
        tl.store(
            h_base + rows64[:, None] * shm + (R_EACH + offs_re)[None, :],
            h1.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h1,
            mask=hm_mask,
        )
    if N_LORA > 2:
        tl.store(
            h_base + rows64[:, None] * shm + (2 * R_EACH + offs_re)[None, :],
            h2.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h2,
            mask=hm_mask,
        )
    if N_LORA > 3:
        tl.store(
            h_base + rows64[:, None] * shm + (3 * R_EACH + offs_re)[None, :],
            h3.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h3,
            mask=hm_mask,
        )


def fused_mxfp8_quant_and_lora_a(
    x: torch.Tensor,
    a_cat: torch.Tensor,
    *,
    return_operand: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[object, torch.Tensor]:
    """Read wide ``x [M, K]`` ONCE to emit MXFP8 ``(q_fp8, sf_blocked)`` AND ``h = x @ a_cat^T [M, R_tot]``.

    When ``return_operand=True``, returns ``(BlockScaledOperand(q_fp8, sf_blocked, MXFP8_E4M3), h)``.
    """
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    a_c = a_cat if a_cat.stride(-1) == 1 else a_cat.contiguous()
    m_rows, k_dim = x_c.shape
    r_tot = a_c.shape[0]

    rm = triton.cdiv(m_rows, 128)
    rk = triton.cdiv(k_dim, 128)
    k_pad = rk * 128
    q = torch.empty((m_rows, k_pad), device=x_c.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x_c.device, dtype=torch.uint8)

    if m_rows == 0:
        h_empty = torch.empty((0, r_tot), device=x_c.device, dtype=x_c.dtype)
        if return_operand:
            from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

            return BlockScaledOperand(q, sf, MXFP8_E4M3), h_empty
        return q, sf, h_empty

    r_fast = min(r_tot, 64)
    r_pad = max(16, triton.next_power_of_2(r_fast))
    m_blocks = rm * 4
    if m_blocks >= 192:
        target_sk = 1
    elif m_blocks >= 96:
        target_sk = 2
    else:
        target_sk = 4
    split_k = min(target_sk, rk)
    rk_chunk = triton.cdiv(rk, split_k)
    actual_sk = triton.cdiv(rk, rk_chunk)
    direct_h = actual_sk == 1

    h_fast = torch.empty((m_rows, r_fast), device=x_c.device, dtype=x_c.dtype)
    h_buf = h_fast if direct_h else torch.empty((actual_sk, m_rows, r_fast), device=x_c.device, dtype=torch.float32)
    h_row_stride = h_buf.stride(1) if not direct_h else h_buf.stride(0)
    r_exact = (r_fast == r_pad) and ((r_fast % 8) == 0)
    aligned_8 = (
        (x_c.data_ptr() % 16 == 0)
        and (x_c.stride(0) % 8 == 0)
        and (a_c.data_ptr() % 16 == 0)
        and (a_c.stride(0) % 8 == 0)
        and (h_buf.data_ptr() % 16 == 0)
        and (h_row_stride % 8 == 0)
    )

    _fused_mxfp8_quant_and_lora_a_kernel[(m_blocks, actual_sk)](
        x_c,
        a_c[:r_fast],
        q,
        sf,
        h_buf,
        m_rows,
        k_dim,
        r_fast,
        rm,
        rk,
        rk_chunk,
        x_c.stride(0),
        a_c.stride(0),
        h_buf.stride(0) if not direct_h else 0,
        h_row_stride,
        R_PAD=r_pad,
        DIRECT_H=direct_h,
        ALIGNED_8=aligned_8,
        K_DIV_128=(k_dim % 128 == 0),
        R_EXACT=r_exact,
        num_warps=4 if r_pad <= 32 else 8,
    )

    if not direct_h:
        block_r_red = 64
        _reduce_splits_2d_kernel[(triton.cdiv(m_rows, block_r_red), 1)](
            h_buf,
            h_fast,
            m_rows,
            r_fast,
            actual_sk,
            h_buf.stride(0),
            h_buf.stride(1),
            h_fast.stride(0),
            BLOCK_R=block_r_red,
            BLOCK_C=r_pad,
            num_warps=4,
        )

    if r_tot > r_fast:
        h_tail = torch.mm(x_c, a_c[r_fast:].t())
        h_out = torch.cat((h_fast, h_tail), dim=-1)
    else:
        h_out = h_fast

    if return_operand:
        from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

        return BlockScaledOperand(q, sf, MXFP8_E4M3), h_out
    return q, sf, h_out


def fused_mxfp8_quant_and_lora_a_ptrs(
    x: torch.Tensor,
    a_weights: tuple[torch.Tensor, ...] | list[torch.Tensor],
    *,
    return_operand: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[object, torch.Tensor]:
    """Zero-cat multi-pointer MXFP8 quant + LoRA-A reading up to 4 separate ``A_i`` tensors directly."""
    n_lora = len(a_weights)
    if n_lora == 1:
        return fused_mxfp8_quant_and_lora_a(x, a_weights[0], return_operand=return_operand)
    ranks = tuple(a.shape[0] for a in a_weights)
    r_each = ranks[0]
    r_tot = sum(ranks)
    if (
        not inkling_router_lora_opt_enabled()
        or not x.is_cuda
        or n_lora != 2
        or r_tot > 64
        or any(rk != r_each for rk in ranks)
        or (r_each & (r_each - 1)) != 0
    ):
        a_cat = torch.cat(a_weights, dim=0)
        return fused_mxfp8_quant_and_lora_a(x, a_cat, return_operand=return_operand)

    x_c = x if x.stride(-1) == 1 else x.contiguous()
    a_cs = [a if a.stride(-1) == 1 else a.contiguous() for a in a_weights]
    m_rows, k_dim = x_c.shape
    rm = triton.cdiv(m_rows, 128)
    rk = triton.cdiv(k_dim, 128)
    k_pad = rk * 128
    q = torch.empty((m_rows, k_pad), device=x_c.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x_c.device, dtype=torch.uint8)
    if m_rows == 0:
        h_empty = torch.empty((0, r_tot), device=x_c.device, dtype=x_c.dtype)
        if return_operand:
            from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

            return BlockScaledOperand(q, sf, MXFP8_E4M3), h_empty
        return q, sf, h_empty

    r_pad = max(16, triton.next_power_of_2(r_each))
    m_blocks = rm * 4
    target_sk = 1 if m_blocks >= 192 else (2 if m_blocks >= 96 else 4)
    split_k = min(target_sk, rk)
    rk_chunk = triton.cdiv(rk, split_k)
    actual_sk = triton.cdiv(rk, rk_chunk)
    direct_h = actual_sk == 1

    h_fast = torch.empty((m_rows, r_tot), device=x_c.device, dtype=x_c.dtype)
    h_buf = h_fast if direct_h else torch.empty((actual_sk, m_rows, r_tot), device=x_c.device, dtype=torch.float32)
    h_row_stride = h_buf.stride(1) if not direct_h else h_buf.stride(0)
    a0 = a_cs[0]
    a1 = a_cs[1]
    a2 = a_cs[2] if n_lora > 2 else a0
    a3 = a_cs[3] if n_lora > 3 else a0
    aligned_8 = (
        (x_c.data_ptr() % 16 == 0)
        and (x_c.stride(0) % 8 == 0)
        and all((a.data_ptr() % 16 == 0) and (a.stride(0) % 8 == 0) for a in a_cs)
        and (h_row_stride % 8 == 0)
        and (k_dim % 8 == 0)
    )
    _fused_mxfp8_quant_and_lora_a_opt_kernel[(m_blocks, actual_sk)](
        x_c,
        a0,
        a1,
        a2,
        a3,
        q,
        sf,
        h_buf,
        m_rows,
        k_dim,
        r_tot,
        r_each,
        rm,
        rk,
        rk_chunk,
        x_c.stride(0),
        a0.stride(0),
        a1.stride(0),
        a2.stride(0),
        a3.stride(0),
        h_buf.stride(0) if not direct_h else 0,
        h_row_stride,
        N_LORA=n_lora,
        R_PAD=r_pad,
        DIRECT_H=direct_h,
        ALIGNED_8=aligned_8,
        K_DIV_128=(k_dim % 128 == 0),
        M_DIV_32=(m_rows % 32 == 0),
        num_warps=8,
        num_stages=1,
    )
    if not direct_h:
        block_r_red = 64
        _reduce_splits_2d_kernel[(triton.cdiv(m_rows, block_r_red), 1)](
            h_buf,
            h_fast,
            m_rows,
            r_tot,
            actual_sk,
            h_buf.stride(0),
            h_buf.stride(1),
            h_fast.stride(0),
            BLOCK_R=block_r_red,
            BLOCK_C=max(16, triton.next_power_of_2(r_tot)),
            num_warps=4,
        )
    if return_operand:
        from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

        return BlockScaledOperand(q, sf, MXFP8_E4M3), h_fast
    return q, sf, h_fast


# ---------------------------------------------------------------------------
# 3b. Vertical Megafusion: Fused SigmoidGate + MXFP8 Quant + LoRA-A (Fwd)
#     and Fused LoRA dA/dX + SigmoidGate + Direct-Write dOGate (Bwd)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M", "K", "RM", "RK", "RK_CHUNK"])
def _fused_sigmoid_mxfp8_quant_and_lora_a_kernel(
    o_ptr,
    g_ptr,
    a_ptr,
    q_ptr,
    sf_ptr,
    h_out_ptr,
    M,
    K,
    R,
    RM,
    RK,
    RK_CHUNK,
    stride_om,
    stride_gm,
    stride_ar,
    stride_hs,
    stride_hm,
    R_PAD: tl.constexpr,
    COMPUTE_LORA_A: tl.constexpr,
    DIRECT_H: tl.constexpr,
    ALIGNED_8: tl.constexpr,
    K_DIV_128: tl.constexpr,
):
    """Single-read ``o * sigmoid(ogate)`` -> MXFP8 ``(q_fp8, sf_e8m0)`` + ``h = gated @ A^T`` (zero ``gated`` HBM)."""
    pid_m = tl.program_id(0)
    pid_sk = tl.program_id(1)

    rk_start = pid_sk * RK_CHUNK
    rk_end = tl.minimum(rk_start + RK_CHUNK, RK)
    rk_iters = tl.maximum(rk_end - rk_start, 0)

    offs_r32 = tl.arange(0, 32)
    offs_k128 = tl.arange(0, 128)
    offs_k4 = tl.arange(0, 4)
    offs_rank = tl.arange(0, R_PAD)

    rows = pid_m * 32 + offs_r32
    rows64 = rows.to(tl.int64)
    m_mask = rows < M
    r_mask = offs_rank < R

    rm_idx = (pid_m // 4).to(tl.int64)
    r4 = (pid_m % 4).to(tl.int64)
    k_pad = tl.multiple_of(RK.to(tl.int64) * 128, 128)

    som = tl.multiple_of(stride_om.to(tl.int64), 8) if ALIGNED_8 else stride_om.to(tl.int64)
    sgm = tl.multiple_of(stride_gm.to(tl.int64), 8) if ALIGNED_8 else stride_gm.to(tl.int64)
    sar = tl.multiple_of(stride_ar.to(tl.int64), 8) if ALIGNED_8 else stride_ar.to(tl.int64)
    shm = tl.multiple_of(stride_hm.to(tl.int64), 8) if ALIGNED_8 else stride_hm.to(tl.int64)

    if COMPUTE_LORA_A:
        h_acc = tl.zeros((32, R_PAD), dtype=tl.float32)

    for it in range(rk_iters):
        rk_idx = (rk_start + it).to(tl.int64)
        k_off = rk_idx * 128
        if K_DIV_128:
            o_raw = tl.load(
                o_ptr + rows64[:, None] * som + k_off + offs_k128[None, :], mask=m_mask[:, None], other=0.0
            )
            g_raw = tl.load(
                g_ptr + rows64[:, None] * sgm + k_off + offs_k128[None, :], mask=m_mask[:, None], other=0.0
            )
        else:
            k_mask = (k_off + offs_k128) < K
            o_raw = tl.load(
                o_ptr + rows64[:, None] * som + k_off + offs_k128[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            g_raw = tl.load(
                g_ptr + rows64[:, None] * sgm + k_off + offs_k128[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
        # Exact intermediate rounding matches unfused SigmoidGate -> Quant+LoRA-A to 0 ULP.
        gated_q = (o_raw.to(tl.float32) * tl.sigmoid(g_raw.to(tl.float32))).to(o_ptr.dtype.element_ty)

        if COMPUTE_LORA_A:
            if K_DIV_128:
                a_tile = tl.load(
                    a_ptr + offs_rank[:, None].to(tl.int64) * sar + k_off + offs_k128[None, :],
                    mask=r_mask[:, None],
                    other=0.0,
                )
            else:
                k_mask = (k_off + offs_k128) < K
                a_tile = tl.load(
                    a_ptr + offs_rank[:, None].to(tl.int64) * sar + k_off + offs_k128[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
            h_acc = tl.dot(gated_q, tl.trans(a_tile), h_acc, input_precision="ieee", out_dtype=tl.float32)

        x_blk = tl.reshape(gated_q.to(tl.float32), [32, 4, 32])
        amax = tl.max(tl.abs(x_blk), axis=2)
        code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0),
            [32, 128],
        ).to(tl.float8e4nv)
        tl.store(q_ptr + rows64[:, None] * k_pad + k_off + offs_k128[None, :], q_f8, mask=m_mask[:, None])

        sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4 * 4
        sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :]
        sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
        tl.store(sf_ptrs, sc_out)

    if COMPUTE_LORA_A:
        h_base = h_out_ptr if DIRECT_H else (h_out_ptr + pid_sk.to(tl.int64) * stride_hs)
        h_val = h_acc.to(h_out_ptr.dtype.element_ty) if DIRECT_H else h_acc
        tl.store(
            h_base + rows64[:, None] * shm + offs_rank[None, :],
            h_val,
            mask=m_mask[:, None] & r_mask[None, :],
        )


def fused_sigmoid_mxfp8_quant_and_lora_a(
    o: torch.Tensor,
    ogate: torch.Tensor,
    a_cat: torch.Tensor,
    *,
    return_operand: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[object, torch.Tensor]:
    """Read ``(o, ogate)`` ONCE to emit MXFP8 ``(q_fp8, sf_blocked)`` AND ``h = (o * sigmoid(ogate)) @ a_cat^T``."""
    o_c = o if o.stride(-1) == 1 else o.contiguous()
    g_c = ogate if ogate.stride(-1) == 1 else ogate.contiguous()
    a_c = a_cat if a_cat.stride(-1) == 1 else a_cat.contiguous()
    m_rows, k_dim = o_c.shape
    r_tot = a_c.shape[0]

    rm = triton.cdiv(m_rows, 128)
    rk = triton.cdiv(k_dim, 128)
    k_pad = rk * 128
    q = torch.empty((m_rows, k_pad), device=o_c.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((rm, rk, 32, 4, 4), device=o_c.device, dtype=torch.uint8)

    if m_rows == 0:
        h_empty = torch.empty((0, r_tot), device=o_c.device, dtype=o_c.dtype)
        if return_operand:
            from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

            return BlockScaledOperand(q, sf, MXFP8_E4M3), h_empty
        return q, sf, h_empty

    r_fast = min(r_tot, 64)
    r_pad = max(16, triton.next_power_of_2(r_fast))
    m_blocks = rm * 4
    if m_blocks >= 192:
        target_sk = 1
    elif m_blocks >= 96:
        target_sk = 2
    else:
        target_sk = 4
    split_k = min(target_sk, rk)
    rk_chunk = triton.cdiv(rk, split_k)
    actual_sk = triton.cdiv(rk, rk_chunk)
    direct_h = actual_sk == 1

    h_fast = torch.empty((m_rows, r_fast), device=o_c.device, dtype=o_c.dtype)
    h_buf = h_fast if direct_h else torch.empty((actual_sk, m_rows, r_fast), device=o_c.device, dtype=torch.float32)
    aligned_8 = (
        (o_c.data_ptr() % 16 == 0)
        and (g_c.data_ptr() % 16 == 0)
        and (a_c.data_ptr() % 16 == 0)
        and (o_c.stride(0) % 8 == 0)
        and (g_c.stride(0) % 8 == 0)
        and (a_c.stride(0) % 8 == 0)
        and ((h_buf.stride(1) if not direct_h else h_buf.stride(0)) % 8 == 0)
        and (k_dim % 8 == 0)
    )

    _fused_sigmoid_mxfp8_quant_and_lora_a_kernel[(m_blocks, actual_sk)](
        o_c,
        g_c,
        a_c[:r_fast],
        q,
        sf,
        h_buf,
        m_rows,
        k_dim,
        r_fast,
        rm,
        rk,
        rk_chunk,
        o_c.stride(0),
        g_c.stride(0),
        a_c.stride(0),
        h_buf.stride(0) if not direct_h else 0,
        h_buf.stride(1) if not direct_h else h_buf.stride(0),
        R_PAD=r_pad,
        COMPUTE_LORA_A=True,
        DIRECT_H=direct_h,
        ALIGNED_8=aligned_8,
        K_DIV_128=(k_dim % 128 == 0),
        num_warps=4,
        num_stages=1,
    )

    if not direct_h:
        block_r_red = 64
        _reduce_splits_2d_kernel[(triton.cdiv(m_rows, block_r_red), 1)](
            h_buf,
            h_fast,
            m_rows,
            r_fast,
            actual_sk,
            h_buf.stride(0),
            h_buf.stride(1),
            h_fast.stride(0),
            BLOCK_R=block_r_red,
            BLOCK_C=r_pad,
            num_warps=4,
        )

    if r_tot > r_fast:
        gated_tail = (o_c.float() * torch.sigmoid(g_c.float())).to(o_c.dtype)
        h_tail = torch.mm(gated_tail, a_c[r_fast:].t())
        h_out = torch.cat((h_fast, h_tail), dim=-1)
    else:
        h_out = h_fast

    if return_operand:
        from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

        return BlockScaledOperand(q, sf, MXFP8_E4M3), h_out
    return q, sf, h_out


@triton.jit(do_not_specialize=["N", "M_CHUNK", "stride_om", "stride_gm", "stride_dxm", "stride_dom", "stride_dgm"])
def _fused_lora_da_dx_sigmoid_bwd_kernel(
    o_ptr,
    g_ptr,
    dx_base_ptr,
    dh_ptr,
    a_ptr,
    do_out_ptr,
    dg_out_ptr,
    da_out_ptr,
    scaling,
    N,
    K,
    R,
    M_CHUNK,
    stride_om,
    stride_gm,
    stride_dxm,
    stride_dhm,
    stride_ar,
    stride_dom,
    stride_dgm,
    stride_da_s,
    stride_da_r,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    R_PAD: tl.constexpr,
    DIRECT_DA: tl.constexpr,
    COMPUTE_DO: tl.constexpr,
    COMPUTE_DG: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    ALIGNED_8: tl.constexpr,
    K_DIV_BK: tl.constexpr,
    R_ALIGNED_8: tl.constexpr = False,
):
    """Single-read ``LoRA dA/dX`` + ``SigmoidGate`` backward writing ``d_ogate`` directly into strided ``dg_out``."""
    pid_s = tl.program_id(0)
    pid_k = tl.program_id(1).to(tl.int64)

    m_start = pid_s * M_CHUNK
    m_end = tl.minimum(m_start + M_CHUNK, N)
    m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

    k_off = pid_k * BLOCK_K
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), 16), 16)
    offs_r = tl.max_contiguous(tl.multiple_of(tl.arange(0, R_PAD), 8), 8)
    r_mask = offs_r < R

    som = tl.multiple_of(stride_om.to(tl.int64), 8) if ALIGNED_8 else stride_om.to(tl.int64)
    sgm = tl.multiple_of(stride_gm.to(tl.int64), 8) if ALIGNED_8 else stride_gm.to(tl.int64)
    sdxm = tl.multiple_of(stride_dxm.to(tl.int64), 8) if ALIGNED_8 else stride_dxm.to(tl.int64)
    sdhm = tl.multiple_of(stride_dhm.to(tl.int64), 8) if R_ALIGNED_8 else stride_dhm.to(tl.int64)
    sdom = tl.multiple_of(stride_dom.to(tl.int64), 8) if ALIGNED_8 else stride_dom.to(tl.int64)
    sdgm = tl.multiple_of(stride_dgm.to(tl.int64), 8) if ALIGNED_8 else stride_dgm.to(tl.int64)
    sar = tl.multiple_of(stride_ar.to(tl.int64), 8) if ALIGNED_8 else stride_ar.to(tl.int64)
    sdar = tl.multiple_of(stride_da_r.to(tl.int64), 8) if ALIGNED_8 else stride_da_r.to(tl.int64)

    need_dx: tl.constexpr = COMPUTE_DO or COMPUTE_DG
    if need_dx:
        if K_DIV_BK:
            a_tile = tl.load(
                a_ptr + offs_r[:, None].to(tl.int64) * sar + k_off + offs_k[None, :],
                mask=r_mask[:, None],
                other=0.0,
            )
        else:
            k_mask = (k_off + offs_k) < K
            a_tile = tl.load(
                a_ptr + offs_r[:, None].to(tl.int64) * sar + k_off + offs_k[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
    if COMPUTE_DA:
        da_acc = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)

    for it in range(m_iters):
        offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < m_end
        offs_m64 = offs_m.to(tl.int64)

        if R_ALIGNED_8:
            dh_tile = tl.load(
                dh_ptr + offs_m64[:, None] * sdhm + offs_r[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
        else:
            dh_tile = tl.load(
                dh_ptr + offs_m64[:, None] * sdhm + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
        if K_DIV_BK:
            g_tile = tl.load(
                g_ptr + offs_m64[:, None] * sgm + k_off + offs_k[None, :],
                mask=m_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            s = tl.sigmoid(g_tile.to(tl.float32))
            if COMPUTE_DA or COMPUTE_DG:
                o_f = tl.load(
                    o_ptr + offs_m64[:, None] * som + k_off + offs_k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            if COMPUTE_DA:
                gated_q = (o_f * s).to(o_ptr.dtype.element_ty)
                da_acc = tl.dot(tl.trans(dh_tile), gated_q, da_acc, input_precision="ieee", out_dtype=tl.float32)
            if need_dx:
                lora_dx = tl.dot(dh_tile, a_tile, input_precision="ieee", out_dtype=tl.float32)
                dx_base = tl.load(
                    dx_base_ptr + offs_m64[:, None] * sdxm + k_off + offs_k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                d_gated_f = (dx_base.to(tl.float32) + lora_dx * scaling).to(o_ptr.dtype.element_ty).to(tl.float32)
                if COMPUTE_DO:
                    tl.store(
                        do_out_ptr + offs_m64[:, None] * sdom + k_off + offs_k[None, :],
                        (d_gated_f * s).to(do_out_ptr.dtype.element_ty),
                        mask=m_mask[:, None],
                    )
                if COMPUTE_DG:
                    tl.store(
                        dg_out_ptr + offs_m64[:, None] * sdgm + k_off + offs_k[None, :],
                        (d_gated_f * o_f * s * (1.0 - s)).to(dg_out_ptr.dtype.element_ty),
                        mask=m_mask[:, None],
                    )
        else:
            k_mask = (k_off + offs_k) < K
            mk_mask = m_mask[:, None] & k_mask[None, :]
            g_tile = tl.load(
                g_ptr + offs_m64[:, None] * sgm + k_off + offs_k[None, :],
                mask=mk_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            s = tl.sigmoid(g_tile.to(tl.float32))
            if COMPUTE_DA or COMPUTE_DG:
                o_f = tl.load(
                    o_ptr + offs_m64[:, None] * som + k_off + offs_k[None, :],
                    mask=mk_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            if COMPUTE_DA:
                gated_q = (o_f * s).to(o_ptr.dtype.element_ty)
                da_acc = tl.dot(tl.trans(dh_tile), gated_q, da_acc, input_precision="ieee", out_dtype=tl.float32)
            if need_dx:
                lora_dx = tl.dot(dh_tile, a_tile, input_precision="ieee", out_dtype=tl.float32)
                dx_base = tl.load(
                    dx_base_ptr + offs_m64[:, None] * sdxm + k_off + offs_k[None, :],
                    mask=mk_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                d_gated_f = (dx_base.to(tl.float32) + lora_dx * scaling).to(o_ptr.dtype.element_ty).to(tl.float32)
                if COMPUTE_DO:
                    tl.store(
                        do_out_ptr + offs_m64[:, None] * sdom + k_off + offs_k[None, :],
                        (d_gated_f * s).to(do_out_ptr.dtype.element_ty),
                        mask=mk_mask,
                    )
                if COMPUTE_DG:
                    tl.store(
                        dg_out_ptr + offs_m64[:, None] * sdgm + k_off + offs_k[None, :],
                        (d_gated_f * o_f * s * (1.0 - s)).to(dg_out_ptr.dtype.element_ty),
                        mask=mk_mask,
                    )

    if COMPUTE_DA:
        da_base = da_out_ptr if DIRECT_DA else (da_out_ptr + pid_s.to(tl.int64) * stride_da_s)
        da_scaled = da_acc * scaling
        da_val = da_scaled.to(da_out_ptr.dtype.element_ty) if DIRECT_DA else da_scaled
        if K_DIV_BK:
            tl.store(
                da_base + offs_r[:, None].to(tl.int64) * sdar + k_off + offs_k[None, :],
                da_val,
                mask=r_mask[:, None],
            )
        else:
            k_mask = (k_off + offs_k) < K
            tl.store(
                da_base + offs_r[:, None].to(tl.int64) * sdar + k_off + offs_k[None, :],
                da_val,
                mask=r_mask[:, None] & k_mask[None, :],
            )


@triton.jit(
    do_not_specialize=["N", "M_CHUNK", "SPLIT_M", "stride_om", "stride_gm", "stride_dxm", "stride_dom", "stride_dgm"]
)
def _fused_lora_da_dx_sigmoid_bwd_opt_kernel(
    o_ptr,
    g_ptr,
    dx_base_ptr,
    dh_ptr,
    a_ptr,
    do_out_ptr,
    dg_out_ptr,
    da_part_ptr,
    da_out_ptr,
    done_cnt_ptr,
    scaling,
    N,
    K,
    R,
    M_CHUNK,
    SPLIT_M,
    stride_om,
    stride_gm,
    stride_dxm,
    stride_dhm,
    stride_ar,
    stride_dom,
    stride_dgm,
    stride_da_s,
    stride_da_r,
    stride_dao_r,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    R_PAD: tl.constexpr,
    DIRECT_DA: tl.constexpr,
    FUSED_REDUCE: tl.constexpr,
    COMPUTE_DO: tl.constexpr,
    COMPUTE_DG: tl.constexpr,
    COMPUTE_DA: tl.constexpr,
    ALIGNED_8: tl.constexpr,
    K_DIV_BK: tl.constexpr,
    R_ALIGNED_8: tl.constexpr = False,
):
    """SM120 turbo ``LoRA dA/dX`` + fast-SFU ``SigmoidGate`` bwd with ``evict_first`` + in-kernel L2 ``dA`` reduction."""
    pid_s = tl.program_id(0)
    pid_k = tl.program_id(1).to(tl.int64)

    m_start = pid_s * M_CHUNK
    m_end = tl.minimum(m_start + M_CHUNK, N)
    m_iters = tl.cdiv(tl.maximum(m_end - m_start, 0), BLOCK_M)

    k_off = pid_k * BLOCK_K
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), 16), BLOCK_K)
    offs_r = tl.max_contiguous(tl.multiple_of(tl.arange(0, R_PAD), 8), R_PAD)
    r_mask = offs_r < R

    som = tl.multiple_of(stride_om.to(tl.int64), 8) if ALIGNED_8 else stride_om.to(tl.int64)
    sgm = tl.multiple_of(stride_gm.to(tl.int64), 8) if ALIGNED_8 else stride_gm.to(tl.int64)
    sdxm = tl.multiple_of(stride_dxm.to(tl.int64), 8) if ALIGNED_8 else stride_dxm.to(tl.int64)
    sdhm = tl.multiple_of(stride_dhm.to(tl.int64), 8) if R_ALIGNED_8 else stride_dhm.to(tl.int64)
    sdom = tl.multiple_of(stride_dom.to(tl.int64), 8) if ALIGNED_8 else stride_dom.to(tl.int64)
    sdgm = tl.multiple_of(stride_dgm.to(tl.int64), 8) if ALIGNED_8 else stride_dgm.to(tl.int64)
    sar = tl.multiple_of(stride_ar.to(tl.int64), 8) if ALIGNED_8 else stride_ar.to(tl.int64)
    sdar = tl.multiple_of(stride_da_r.to(tl.int64), 8) if ALIGNED_8 else stride_da_r.to(tl.int64)
    sdaor = tl.multiple_of(stride_dao_r.to(tl.int64), 8) if ALIGNED_8 else stride_dao_r.to(tl.int64)

    need_dx: tl.constexpr = COMPUTE_DO or COMPUTE_DG
    if need_dx:
        if K_DIV_BK:
            a_tile = tl.load(
                a_ptr + offs_r[:, None].to(tl.int64) * sar + k_off + offs_k[None, :],
                mask=r_mask[:, None],
                other=0.0,
            )
        else:
            k_mask = (k_off + offs_k) < K
            a_tile = tl.load(
                a_ptr + offs_r[:, None].to(tl.int64) * sar + k_off + offs_k[None, :],
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
    if COMPUTE_DA:
        da_acc = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)

    for it in range(m_iters):
        offs_m = m_start + it * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < m_end
        offs_m64 = offs_m.to(tl.int64)

        if R_ALIGNED_8:
            dh_tile = tl.load(
                dh_ptr + offs_m64[:, None] * sdhm + offs_r[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
        else:
            dh_tile = tl.load(
                dh_ptr + offs_m64[:, None] * sdhm + offs_r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
        if K_DIV_BK:
            g_tile = tl.load(
                g_ptr + offs_m64[:, None] * sgm + k_off + offs_k[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            if COMPUTE_DA or COMPUTE_DG:
                o_tile = tl.load(
                    o_ptr + offs_m64[:, None] * som + k_off + offs_k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                )
            if need_dx:
                dx_base = tl.load(
                    dx_base_ptr + offs_m64[:, None] * sdxm + k_off + offs_k[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                )
        else:
            k_mask = (k_off + offs_k) < K
            mk_mask = m_mask[:, None] & k_mask[None, :]
            g_tile = tl.load(
                g_ptr + offs_m64[:, None] * sgm + k_off + offs_k[None, :],
                mask=mk_mask,
                other=0.0,
            )
            if COMPUTE_DA or COMPUTE_DG:
                o_tile = tl.load(
                    o_ptr + offs_m64[:, None] * som + k_off + offs_k[None, :],
                    mask=mk_mask,
                    other=0.0,
                )
            if need_dx:
                dx_base = tl.load(
                    dx_base_ptr + offs_m64[:, None] * sdxm + k_off + offs_k[None, :],
                    mask=mk_mask,
                    other=0.0,
                )

        s = tl.sigmoid(g_tile.to(tl.float32))
        if COMPUTE_DA or COMPUTE_DG:
            o_f = o_tile.to(tl.float32)
        if COMPUTE_DA:
            gated_q = (o_f * s).to(o_ptr.dtype.element_ty)
            da_acc = tl.dot(tl.trans(dh_tile), gated_q, da_acc, input_precision="ieee", out_dtype=tl.float32)

        if need_dx:
            lora_dx = tl.dot(dh_tile, a_tile, input_precision="ieee", out_dtype=tl.float32)
            d_gated_f = (dx_base.to(tl.float32) + lora_dx * scaling).to(o_ptr.dtype.element_ty).to(tl.float32)
            if K_DIV_BK:
                if COMPUTE_DO:
                    tl.store(
                        do_out_ptr + offs_m64[:, None] * sdom + k_off + offs_k[None, :],
                        (d_gated_f * s).to(do_out_ptr.dtype.element_ty),
                        mask=m_mask[:, None],
                        eviction_policy="evict_first",
                    )
                if COMPUTE_DG:
                    tl.store(
                        dg_out_ptr + offs_m64[:, None] * sdgm + k_off + offs_k[None, :],
                        (d_gated_f * o_f * s * (1.0 - s)).to(dg_out_ptr.dtype.element_ty),
                        mask=m_mask[:, None],
                        eviction_policy="evict_first",
                    )
            else:
                k_mask = (k_off + offs_k) < K
                mk_mask = m_mask[:, None] & k_mask[None, :]
                if COMPUTE_DO:
                    tl.store(
                        do_out_ptr + offs_m64[:, None] * sdom + k_off + offs_k[None, :],
                        (d_gated_f * s).to(do_out_ptr.dtype.element_ty),
                        mask=mk_mask,
                        eviction_policy="evict_first",
                    )
                if COMPUTE_DG:
                    tl.store(
                        dg_out_ptr + offs_m64[:, None] * sdgm + k_off + offs_k[None, :],
                        (d_gated_f * o_f * s * (1.0 - s)).to(dg_out_ptr.dtype.element_ty),
                        mask=mk_mask,
                        eviction_policy="evict_first",
                    )

    if COMPUTE_DA:
        da_scaled = da_acc * scaling
        da_mask = r_mask[:, None] if K_DIV_BK else (r_mask[:, None] & ((k_off + offs_k) < K)[None, :])
        if DIRECT_DA:
            tl.store(
                da_out_ptr + offs_r[:, None].to(tl.int64) * sdaor + k_off + offs_k[None, :],
                da_scaled.to(da_out_ptr.dtype.element_ty),
                mask=da_mask,
            )
        elif FUSED_REDUCE:
            part_base = da_part_ptr + pid_s.to(tl.int64) * stride_da_s
            tl.store(
                part_base + offs_r[:, None].to(tl.int64) * sdar + k_off + offs_k[None, :],
                da_scaled,
                mask=da_mask,
                cache_modifier=".cg",
            )
            tl.debug_barrier()
            arrived = tl.atomic_add(done_cnt_ptr + pid_k.to(tl.int32), 1, sem="acq_rel", scope="gpu")
            if arrived == SPLIT_M - 1:
                tl.atomic_xchg(done_cnt_ptr + pid_k.to(tl.int32), 0, sem="release", scope="gpu")
                da_scaled = tl.zeros((R_PAD, BLOCK_K), dtype=tl.float32)
                for s_idx in range(SPLIT_M):
                    da_scaled += tl.load(
                        da_part_ptr
                        + s_idx.to(tl.int64) * stride_da_s
                        + offs_r[:, None].to(tl.int64) * sdar
                        + k_off
                        + offs_k[None, :],
                        mask=da_mask,
                        other=0.0,
                        cache_modifier=".cg",
                    )
                tl.store(
                    da_out_ptr + offs_r[:, None].to(tl.int64) * sdaor + k_off + offs_k[None, :],
                    da_scaled.to(da_out_ptr.dtype.element_ty),
                    mask=da_mask,
                )
        else:
            part_base = da_part_ptr + pid_s.to(tl.int64) * stride_da_s
            tl.store(
                part_base + offs_r[:, None].to(tl.int64) * sdar + k_off + offs_k[None, :],
                da_scaled,
                mask=da_mask,
            )


def fused_lora_da_dx_sigmoid_bwd(
    o: torch.Tensor,
    ogate: torch.Tensor,
    dx_base: torch.Tensor | None,
    dh: torch.Tensor,
    lora_a: torch.Tensor | None,
    scaling: float,
    *,
    dg_out: torch.Tensor | None = None,
    compute_do: bool = True,
    compute_dg: bool = True,
    compute_da: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-read ``LoRA dA/dX`` + ``SigmoidGate`` backward returning ``(dO, dOGate, dA)``.

    When ``dg_out`` is provided (e.g. a strided slice of packed ``dy_all``), writes ``dOGate`` directly into
    ``dg_out`` with zero intermediate copy.
    """
    o_c = o if o.stride(-1) == 1 else o.contiguous()
    g_c = ogate if ogate.stride(-1) == 1 else ogate.contiguous()
    dh_c = dh if dh.stride(-1) == 1 else dh.contiguous()
    n_rows, k_dim = o_c.shape
    r_dim = dh_c.shape[1]
    need_dx = compute_do or compute_dg

    if not (need_dx or compute_da):
        return None, None, None

    if need_dx and (dx_base is None or lora_a is None):
        raise ValueError("dx_base and lora_a are required when compute_do=True or compute_dg=True")
    dx_base_c = (
        (dx_base if dx_base.stride(-1) == 1 else dx_base.contiguous()) if (need_dx and dx_base is not None) else None
    )
    a_c = (lora_a if lora_a.stride(-1) == 1 else lora_a.contiguous()) if lora_a is not None else None

    if n_rows == 0:
        do_empty = torch.empty((0, k_dim), device=o_c.device, dtype=o_c.dtype) if compute_do else None
        dg_empty = (
            (dg_out if dg_out is not None else torch.empty((0, k_dim), device=g_c.device, dtype=g_c.dtype))
            if compute_dg
            else None
        )
        da_dtype = a_c.dtype if a_c is not None else o_c.dtype
        da_zero = torch.zeros((r_dim, k_dim), device=o_c.device, dtype=da_dtype) if compute_da else None
        return do_empty, dg_empty, da_zero

    if r_dim > 64:
        gated = (o_c.float() * torch.sigmoid(g_c.float())).to(o_c.dtype)
        da_fb, d_gated = fused_lora_bwd_da_dx(
            gated,
            dx_base_c,
            dh_c,
            a_c,
            scaling,
            inplace=False,
            compute_da=compute_da,
            compute_dx=need_dx,
        )
        do_fb: torch.Tensor | None = None
        dg_fb: torch.Tensor | None = None
        if need_dx:
            assert d_gated is not None
            s = torch.sigmoid(g_c.float())
            dg_f = d_gated.float()
            if compute_do:
                do_fb = (dg_f * s).to(o_c.dtype)
            if compute_dg:
                dg_val = (dg_f * o_c.float() * s * (1.0 - s)).to(g_c.dtype)
                if dg_out is not None:
                    dg_out.copy_(dg_val)
                    dg_fb = dg_out
                else:
                    dg_fb = dg_val
        return do_fb, dg_fb, da_fb

    opt_on = inkling_router_lora_opt_enabled() and o_c.is_cuda
    r_pad = max(16, triton.next_power_of_2(r_dim))
    block_m = 32
    block_k = 128
    n_k_tiles = triton.cdiv(k_dim, block_k)
    n_m_tiles = triton.cdiv(n_rows, block_m)
    max_splits = 17 if r_pad <= 32 else 12
    split_m = min(max_splits, n_m_tiles, max(1, triton.cdiv(374, n_k_tiles)))
    m_chunk = triton.cdiv(n_m_tiles, split_m) * block_m
    actual_sm = triton.cdiv(n_rows, m_chunk)
    direct_da = actual_sm == 1

    do_out = torch.empty((n_rows, k_dim), device=o_c.device, dtype=o_c.dtype) if compute_do else None
    if compute_dg:
        if dg_out is not None and dg_out.stride(-1) == 1:
            dg_res = dg_out
        else:
            dg_res = torch.empty((n_rows, k_dim), device=g_c.device, dtype=g_c.dtype)
    else:
        dg_res = None

    da_dtype = a_c.dtype if a_c is not None else o_c.dtype
    da_out = torch.empty((r_dim, k_dim), device=o_c.device, dtype=da_dtype) if compute_da else None
    da_buf = (
        (da_out if direct_da else torch.empty((actual_sm, r_dim, k_dim), device=o_c.device, dtype=torch.float32))
        if compute_da
        else o_c
    )

    do_arg = do_out if (compute_do and do_out is not None) else o_c
    dg_arg = dg_res if (compute_dg and dg_res is not None) else g_c
    dxb_arg = dx_base_c if (need_dx and dx_base_c is not None) else o_c
    a_arg = a_c if (need_dx and a_c is not None) else o_c
    da_row_stride = da_buf.stride(1) if (compute_da and not direct_da) else (da_buf.stride(0) if compute_da else 0)

    aligned_8 = (
        (o_c.data_ptr() % 16 == 0)
        and (g_c.data_ptr() % 16 == 0)
        and (dxb_arg.data_ptr() % 16 == 0)
        and (do_arg.data_ptr() % 16 == 0)
        and (dg_arg.data_ptr() % 16 == 0)
        and (a_arg.data_ptr() % 16 == 0)
        and (da_buf.data_ptr() % 16 == 0)
        and (o_c.stride(0) % 8 == 0)
        and (g_c.stride(0) % 8 == 0)
        and (dxb_arg.stride(0) % 8 == 0)
        and (do_arg.stride(0) % 8 == 0)
        and (dg_arg.stride(0) % 8 == 0)
        and (a_arg.stride(0) % 8 == 0)
        and (da_row_stride % 8 == 0)
        and (k_dim % 8 == 0)
    )
    r_aligned_8 = (r_dim == r_pad) and (r_dim % 8 == 0) and (dh_c.data_ptr() % 16 == 0) and (dh_c.stride(0) % 8 == 0)

    done_cnt = (
        _get_done_cnt_buffer(o_c.device, n_k_tiles)
        if (opt_on and compute_da and not direct_da and actual_sm <= 4)
        else None
    )
    if opt_on and done_cnt is not None:
        fused_red = True
        _fused_lora_da_dx_sigmoid_bwd_opt_kernel[(actual_sm, n_k_tiles)](
            o_c,
            g_c,
            dxb_arg,
            dh_c,
            a_arg,
            do_arg,
            dg_arg,
            da_buf,
            da_out if (compute_da and da_out is not None) else o_c,
            done_cnt,
            float(scaling),
            n_rows,
            k_dim,
            r_dim,
            m_chunk,
            actual_sm,
            o_c.stride(0),
            g_c.stride(0),
            dxb_arg.stride(0),
            dh_c.stride(0),
            a_arg.stride(0),
            do_arg.stride(0),
            dg_arg.stride(0),
            da_buf.stride(0) if (compute_da and not direct_da) else 0,
            da_row_stride,
            da_out.stride(0) if (compute_da and da_out is not None) else 0,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            R_PAD=r_pad,
            DIRECT_DA=direct_da,
            FUSED_REDUCE=fused_red,
            COMPUTE_DO=compute_do,
            COMPUTE_DG=compute_dg,
            COMPUTE_DA=compute_da,
            ALIGNED_8=aligned_8,
            K_DIV_BK=(k_dim % block_k == 0),
            R_ALIGNED_8=r_aligned_8,
            num_warps=4 if r_pad <= 32 else 8,
            num_stages=1,
        )
    else:
        _fused_lora_da_dx_sigmoid_bwd_kernel[(actual_sm, n_k_tiles)](
            o_c,
            g_c,
            dxb_arg,
            dh_c,
            a_arg,
            do_arg,
            dg_arg,
            da_buf,
            float(scaling),
            n_rows,
            k_dim,
            r_dim,
            m_chunk,
            o_c.stride(0),
            g_c.stride(0),
            dxb_arg.stride(0),
            dh_c.stride(0),
            a_arg.stride(0),
            do_arg.stride(0),
            dg_arg.stride(0),
            da_buf.stride(0) if (compute_da and not direct_da) else 0,
            da_row_stride,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            R_PAD=r_pad,
            DIRECT_DA=direct_da,
            COMPUTE_DO=compute_do,
            COMPUTE_DG=compute_dg,
            COMPUTE_DA=compute_da,
            ALIGNED_8=aligned_8,
            K_DIV_BK=(k_dim % block_k == 0),
            R_ALIGNED_8=r_aligned_8,
            num_warps=4 if r_pad <= 32 else 8,
            num_stages=1,
        )

        if compute_da and not direct_da and da_out is not None:
            block_r_red = min(32, r_pad)
            block_c_red = 32
            _reduce_splits_2d_kernel[(triton.cdiv(r_dim, block_r_red), triton.cdiv(k_dim, block_c_red))](
                da_buf,
                da_out,
                r_dim,
                k_dim,
                actual_sm,
                da_buf.stride(0),
                da_buf.stride(1),
                da_out.stride(0),
                BLOCK_R=block_r_red,
                BLOCK_C=block_c_red,
                num_warps=4,
            )

    if compute_dg and dg_out is not None and dg_res is not None and dg_res is not dg_out:
        dg_out.copy_(dg_res)
        dg_res = dg_out

    return do_out, dg_res, da_out


# ---------------------------------------------------------------------------
# 4. Modular Drop-In Autograd Functions (Single & Packed Attention LoRA)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M", "K", "RM", "RK"])
def _mxfp8_quant_only_blocked_kernel(
    x_ptr,
    q_ptr,
    sf_ptr,
    M,
    K,
    RM,
    RK,
    stride_xm,
    ALIGNED_XM: tl.constexpr = False,
    K_DIV_128: tl.constexpr = False,
):
    """Self-contained 2D BF16/FP32 -> MXFP8 E4M3 + ``(RM, RK, 32, 4, 4)`` E8M0 blocked SF writer."""
    pid_m = tl.program_id(0)
    rk_idx = tl.program_id(1)

    offs_r32 = tl.arange(0, 32)
    offs_k128 = tl.arange(0, 128)
    offs_k4 = tl.arange(0, 4)

    rows = pid_m * 32 + offs_r32
    cols = rk_idx * 128 + offs_k128
    if ALIGNED_XM:
        cols = tl.max_contiguous(tl.multiple_of(cols, 128), 128)
    m_mask = rows < M
    rows64 = tl.where(m_mask, rows, 0).to(tl.int64)
    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_XM else stride_xm.to(tl.int64)
    k_pad = RK.to(tl.int64) * 128

    if K_DIV_128:
        x = tl.load(x_ptr + rows64[:, None] * sxm + cols[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
    else:
        k_mask = cols < K
        x = tl.load(
            x_ptr + rows64[:, None] * sxm + cols[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)

    x_blk = tl.reshape(x, [32, 4, 32])
    amax = tl.max(tl.abs(x_blk), axis=2)
    code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
    q_f8 = tl.reshape(
        tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0),
        [32, 128],
    ).to(tl.float8e4nv)
    tl.store(q_ptr + rows64[:, None] * k_pad + cols[None, :], q_f8, mask=m_mask[:, None])

    rm_idx = (pid_m // 4).to(tl.int64)
    r4 = (pid_m % 4).to(tl.int64)
    sf_base = (rm_idx * RK + rk_idx) * 512 + r4 * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :]
    sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
    tl.store(sf_ptrs, sc_out)


def _mxfp8_gemm_from_operand(op_x, op_w_t) -> torch.Tensor:
    """Run ``quack`` native ``sm_120`` ``MmaMXF8Op`` GEMM from a pre-quantized ``BlockScaledOperand``."""
    import quack.gemm_interface as gi  # noqa: PLC0415

    return gi.gemm(op_x, op_w_t, out_dtype=torch.bfloat16, tuned=False)


def _mxfp8_quant_only(x_2d: torch.Tensor):
    """Quantize ``x_2d`` into a ``quack`` ``BlockScaledOperand(MXFP8_E4M3)`` (zero trainer-layer import)."""
    from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

    x_c = x_2d if x_2d.stride(-1) == 1 else x_2d.contiguous()
    m_rows, k_dim = x_c.shape
    rm = triton.cdiv(m_rows, 128)
    rk = triton.cdiv(k_dim, 128)
    q = torch.empty((m_rows, rk * 128), device=x_c.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x_c.device, dtype=torch.uint8)
    aligned_xm = (x_c.data_ptr() % 16 == 0) and (x_c.stride(0) % 8 == 0)
    _mxfp8_quant_only_blocked_kernel[(rm * 4, rk)](
        x_c,
        q,
        sf,
        m_rows,
        k_dim,
        rm,
        rk,
        x_c.stride(0),
        ALIGNED_XM=aligned_xm,
        K_DIV_128=(k_dim % 128 == 0),
        num_warps=4,
    )
    return BlockScaledOperand(q, sf, MXFP8_E4M3)


_FUSED_MXFP8_LORA_A_MIN_TOKENS = 6144


class LoRAFusionLinearFn(torch.autograd.Function):
    """Drop-in single-LoRA autograd function using LoRAFusion single-read kernels (BF16 or MXFP8 base)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        op_w_fwd=None,
        op_wt_bwd=None,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        if op_w_fwd is not None:
            if x_2d.shape[0] >= _FUSED_MXFP8_LORA_A_MIN_TOKENS and lora_a_w.dtype == x_2d.dtype:
                op_x, h = fused_mxfp8_quant_and_lora_a(x_2d, lora_a_w, return_operand=True)
            else:
                op_x = _mxfp8_quant_only(x_2d)
                h = torch.mm(x_2d, lora_a_w.t())
            base_out = _mxfp8_gemm_from_operand(op_x, op_w_fwd)
        else:
            base_out = torch.mm(x_2d, base_w.t())
            h = torch.mm(x_2d, lora_a_w.t())
        out = torch.addmm(base_out, h, lora_b_w.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, h, base_w, lora_a_w, lora_b_w)
        ctx.x_shape = x_shape
        ctx.scaling = float(scaling)
        ctx.op_wt_bwd = op_wt_bwd
        return out.reshape(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        scaling = ctx.scaling
        op_wt_bwd = ctx.op_wt_bwd
        dy = grad_out.reshape(-1, grad_out.shape[-1])
        z1 = dy[:1, :1]

        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[2]
        need_db = ctx.needs_input_grad[3]
        need_dh = need_da or need_dx

        # Single-LoRA dB / dH stay on cuBLAS (beats split-N reduction for n_lora == 1).
        d_lora_b = torch.addmm(z1.expand(lora_b_w.shape), dy.t(), h, beta=0.0, alpha=scaling) if need_db else None

        d_lora_a = None
        dx = None
        if need_dh:
            dh = torch.mm(dy, lora_b_w)
            dx_base = None
            if need_dx:
                dx_base = (
                    _mxfp8_gemm_from_operand(_mxfp8_quant_only(dy), op_wt_bwd)
                    if op_wt_bwd is not None
                    else torch.mm(dy, base_w)
                )
            d_lora_a, dx_2d = fused_lora_bwd_da_dx(
                x_2d,
                dx_base,
                dh,
                lora_a_w,
                scaling,
                inplace=True,
                compute_da=need_da,
                compute_dx=need_dx,
            )
            if dx_2d is not None:
                dx = dx_2d.reshape(ctx.x_shape)

        return dx, None, d_lora_a, d_lora_b, None, None, None


class LoRAFusionPackedLinearFn(torch.autograd.Function):
    """Drop-in packed multi-LoRA autograd function using LoRAFusion single-read kernels (BF16 or MXFP8 base)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        splits: tuple[int, ...],
        lora_indices: tuple[int, ...],
        scaling: float,
        op_w_fwd,
        op_wt_bwd,
        *ab_weights: torch.Tensor,
    ):
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        n_lora = len(lora_indices)
        a_ws = ab_weights[0::2]
        b_ws = ab_weights[1::2]
        ranks = tuple(a.shape[0] for a in a_ws)

        if n_lora > 0:
            a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
            if op_w_fwd is not None:
                if x_2d.shape[0] >= _FUSED_MXFP8_LORA_A_MIN_TOKENS and a_cat.dtype == x_2d.dtype:
                    op_x, h_all = fused_mxfp8_quant_and_lora_a(x_2d, a_cat, return_operand=True)
                else:
                    op_x = _mxfp8_quant_only(x_2d)
                    h_all = torch.mm(x_2d, a_cat.t())
                base_all = _mxfp8_gemm_from_operand(op_x, op_w_fwd)
            else:
                base_all = torch.mm(x_2d, w_cat.t())
                h_all = torch.mm(x_2d, a_cat.t())
            outs = fused_lora_fwd_b_add_inplace_packed(base_all, h_all, b_ws, splits, lora_indices, scaling)
        else:
            if op_w_fwd is not None:
                base_all = _mxfp8_gemm_from_operand(_mxfp8_quant_only(x_2d), op_w_fwd)
            else:
                base_all = torch.mm(x_2d, w_cat.t())
            outs = list(base_all.split(splits, dim=-1))
            h_all = torch.empty(0, device=x.device, dtype=x.dtype)

        ctx.save_for_backward(x_2d, w_cat, h_all, *ab_weights)
        ctx.meta = (x_shape, splits, lora_indices, ranks, float(scaling))
        ctx.op_wt_bwd = op_wt_bwd
        return tuple(o.reshape(*x_shape[:-1], s) for o, s in zip(outs, splits, strict=True))

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        saved = ctx.saved_tensors
        x_2d, w_cat, h_all = saved[0], saved[1], saved[2]
        ab_weights = saved[3:]
        x_shape, splits, lora_indices, ranks, scaling = ctx.meta
        op_wt_bwd = ctx.op_wt_bwd
        n_lora = len(lora_indices)
        a_ws = ab_weights[0::2]
        b_ws = ab_weights[1::2]

        n_rows = x_2d.shape[0]
        dys = [
            g.reshape(-1, s) if g is not None else x_2d.new_zeros((n_rows, s))
            for g, s in zip(grad_outs, splits, strict=True)
        ]
        dy_all = torch.cat(dys, dim=-1)

        need_dx = ctx.needs_input_grad[0]
        dx_base = None
        if need_dx:
            dx_base = (
                _mxfp8_gemm_from_operand(_mxfp8_quant_only(dy_all), op_wt_bwd)
                if op_wt_bwd is not None
                else torch.mm(dy_all, w_cat)
            )

        ab_grads: list[torch.Tensor | None] = [None] * (2 * n_lora)
        dx = dx_base
        if n_lora > 0:
            need_das = tuple(ctx.needs_input_grad[7 + 2 * k] for k in range(n_lora))
            need_dbs = tuple(ctx.needs_input_grad[7 + 2 * k + 1] for k in range(n_lora))
            any_da = any(need_das)
            any_db = any(need_dbs)
            need_dh = any_da or need_dx

            if n_lora >= 2:
                dh_all, db_list = fused_lora_bwd_dy_dh_db_packed(
                    dy_all,
                    h_all,
                    b_ws,
                    splits,
                    lora_indices,
                    scaling,
                    compute_dh=need_dh,
                    compute_db=any_db,
                )
                for k in range(n_lora):
                    if need_dbs[k]:
                        ab_grads[2 * k + 1] = db_list[k]
            else:
                dy_0 = dys[lora_indices[0]]
                if need_dbs[0]:
                    z1 = dy_0[:1, :1]
                    ab_grads[1] = torch.addmm(z1.expand(b_ws[0].shape), dy_0.t(), h_all, beta=0.0, alpha=scaling)
                dh_all = torch.mm(dy_0, b_ws[0]) if need_dh else None

            if need_dh and dh_all is not None:
                a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
                da_all, dx = fused_lora_bwd_da_dx(
                    x_2d,
                    dx_base,
                    dh_all,
                    a_cat,
                    scaling,
                    inplace=True,
                    compute_da=any_da,
                    compute_dx=need_dx,
                )
                if any_da and da_all is not None:
                    da_splits = da_all.split(ranks, dim=0) if n_lora > 1 else (da_all,)
                    for k in range(n_lora):
                        if need_das[k]:
                            ab_grads[2 * k] = da_splits[k]

        dx_out = dx.reshape(x_shape) if dx is not None else None
        return (dx_out, None, None, None, None, None, None, *ab_grads)
