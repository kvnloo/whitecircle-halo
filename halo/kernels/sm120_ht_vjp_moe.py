"""Unbiased WOR Head-Tail Horvitz-Thompson VJP (``HT-VJP``) for frozen MoE backward on Blackwell ``sm_120``.

Keeps forward exact Top-K while compacting MoE backward to ``K_bwd * N`` rows (deterministic top-``h`` head
+ Philox without-replacement ``t``-of-``(K-h)`` tail with exact HT multiplier ``(K-h)/t``), static CUDA-Graph safe.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag, env_int, env_non_negative_int, env_str
from halo.kernels import sm120_nvfp4_grouped_mm as _nvfp4
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _fast_tanh_f32,
    _quantize_bwd_nvfp4_tile,
    get_or_build_w4a4_bwd_cache,
    supports_sm120_w4a4_bwd,
)
from halo.log import warn_once

logger = logging.getLogger(__name__)

_SELECT_BLOCK_N = 64
_COMPACT_BLOCK_M = 1024
_SCAN_CHUNK = 1024
_OFFS_BLOCK_E = 256
_MAX_TOP_K = 16
_AUTO_MIN_TOKENS = 2048
_AUTO_K4_MIN_TOKENS = 10240
_AUTO_EXPERT_REPLAY_MIN_TOKENS = 16384

# Per-device 1-element int32 step counters incremented once per forward step on-device (zero D2H sync, CUDA-Graph safe).
_ht_seed_counters: dict[int, torch.Tensor] = {}
_ht_unregistered_bank_ids: dict[int, int] = {}
_ht_next_unregistered_id: list[int] = [0]
_ht_recompute_scope_provider: list[Callable[[], Any]] = []
_moe_memory_probe_active: list[int] = [0]
_runtime_moe_expert_replay_override: list[bool | None] = [None]
_ht_step_local = threading.local()
_warned_invalid_head: set[tuple[int, int, int]] = set()
_warned_invalid_k_bwd: set[str] = set()
_warned_invalid_sampler: set[str] = set()
_warned_invalid_replay: set[str] = set()
_VALID_SAMPLERS = frozenset({"pps", "pps_h2", "pps_h3", "uniform"})


def register_recompute_scope_provider(fn: Callable[[], Any]) -> None:
    """Register the active ``RecomputeScope`` reader from L4 ``models`` so L3 kernels stay layer-acyclic."""
    _ht_recompute_scope_provider[:] = [fn]


def active_ht_recompute_scope() -> Any:
    """Return the thread-local ``RecomputeScope`` if registered and active, else ``None``."""
    return _ht_recompute_scope_provider[0]() if _ht_recompute_scope_provider else None


def set_moe_memory_probe_active(active: bool) -> None:
    """Mark Step-2 ``StepMemoryProbe`` active so MoE expert-only replay exposes its true saved footprint."""
    _moe_memory_probe_active[0] = 1 if active else 0


def is_moe_memory_probe_active() -> bool:
    """Whether Step-2 ``StepMemoryProbe`` is currently measuring per-layer saved activation footprints."""
    return _moe_memory_probe_active[0] != 0


def ht_vjp_prepack_enabled() -> bool:
    """Whether HT-VJP runs selection in forward and directly pre-packs only ``K_bwd`` FP8 ``gate_up`` rows."""
    return env_flag("HALO_MOE_HT_VJP_PREPACK", True)


def moe_expert_replay_min_tokens() -> int:
    """Minimum token count ``N`` for sub-layer MoE expert-only replay (``0`` disables; ``auto`` = ``16384``)."""
    raw = (env_str("HALO_MOE_EXPERT_REPLAY") or "auto").strip().lower()
    if raw in ("0", "off", "false", "no", "none"):
        return 0
    if raw == "auto":
        return _AUTO_EXPERT_REPLAY_MIN_TOKENS
    if raw in ("1", "on", "true", "yes"):
        return 1
    try:
        val = int(raw)
    except ValueError:
        warn_once(
            logger,
            _warned_invalid_replay,
            raw,
            "Ignoring invalid HALO_MOE_EXPERT_REPLAY=%r (expected 'auto', 'off', 'on', or non-negative int); "
            "using 'auto'.",
            raw,
        )
        return _AUTO_EXPERT_REPLAY_MIN_TOKENS
    return max(val, 0)


def set_runtime_moe_expert_replay_override(enabled: bool | None) -> None:
    """Set runtime expert-replay override (used by Step-3 planner when ``HALO_MOE_EXPERT_REPLAY`` is ``auto``)."""
    _runtime_moe_expert_replay_override[0] = enabled


def get_runtime_moe_expert_replay_override() -> bool | None:
    """Return active runtime expert-replay override (``None`` means default policy)."""
    return _runtime_moe_expert_replay_override[0]


def moe_expert_replay_is_auto() -> bool:
    """Whether ``HALO_MOE_EXPERT_REPLAY`` is unset or explicitly ``auto`` (allowing runtime Pareto relaxation)."""
    raw = (env_str("HALO_MOE_EXPERT_REPLAY") or "auto").strip().lower()
    return raw == "auto"


def should_use_moe_expert_replay(n_tokens: int) -> bool:
    """Whether sub-layer MoE expert-only replay should activate at ``n_tokens`` (never on ``0/48`` ckpt shapes)."""
    if moe_expert_replay_is_auto():
        override = _runtime_moe_expert_replay_override[0]
        if override is not None:
            return override and n_tokens >= _AUTO_EXPERT_REPLAY_MIN_TOKENS
    min_tokens = moe_expert_replay_min_tokens()
    return min_tokens > 0 and n_tokens >= min_tokens


def ht_vjp_sampler() -> str:
    """Sampling design for HT-VJP: ``pps`` (default water-filling systematic PPS), ``pps_h2``, ``pps_h3``, ``uniform``."""
    raw = (env_str("HALO_MOE_HT_VJP_SAMPLER") or "pps").strip().lower()
    if raw in _VALID_SAMPLERS:
        return raw
    warn_once(
        logger,
        _warned_invalid_sampler,
        raw,
        "Ignoring invalid HALO_MOE_HT_VJP_SAMPLER=%r (expected one of %s); using 'pps'.",
        raw,
        sorted(_VALID_SAMPLERS),
    )
    return "pps"


def _auto_k_bwd(n_tokens: int | None) -> int:
    if n_tokens is None:
        return 5
    if n_tokens < _AUTO_MIN_TOKENS:
        return 0
    return 4 if n_tokens >= _AUTO_K4_MIN_TOKENS else 5


def ht_vjp_k_bwd(n_tokens: int | None = None) -> int:
    """Compacted MoE backward fan-out ``K_bwd`` per token (default ``0``: exact full ``top_k`` backward; opt-in via ``auto`` or int)."""
    raw = (env_str("HALO_MOE_HT_VJP_K_BWD") or "0").strip().lower()
    if raw in ("0", "off", "false", "no", "none"):
        return 0
    if raw == "auto":
        return _auto_k_bwd(n_tokens)
    try:
        val = int(raw)
    except ValueError:
        warn_once(
            logger,
            _warned_invalid_k_bwd,
            raw,
            "Ignoring invalid HALO_MOE_HT_VJP_K_BWD=%r (expected '0'/'off', 'auto', or non-negative int); using '0'.",
            raw,
        )
        return 0
    if val < 0:
        warn_once(
            logger,
            _warned_invalid_k_bwd,
            raw,
            "Ignoring negative HALO_MOE_HT_VJP_K_BWD=%d; disabling HT-VJP.",
            val,
        )
        return 0
    return val


def ht_vjp_min_tokens() -> int:
    """Minimum token count ``N`` required to activate HT-VJP backward (``0`` enables all shapes)."""
    return env_non_negative_int("HALO_MOE_HT_VJP_MIN_TOKENS", 0)


def ht_vjp_k_head(k_bwd: int, top_k: int, *, sampler: str | None = None) -> int:
    """Deterministic head count/floor ``h`` for ``(k_bwd, top_k)`` under ``sampler``."""
    mode = ht_vjp_sampler() if sampler is None else sampler
    if mode == "pps":
        default_head = 0
    elif mode == "pps_h2":
        default_head = min(2, max(0, k_bwd - 1))
    elif mode == "pps_h3":
        default_head = min(3, max(0, k_bwd - 1))
    else:
        default_head = max(0, k_bwd - 2)
    raw = env_int("HALO_MOE_HT_VJP_K_HEAD", -1)
    if raw < 0:
        return default_head
    if raw >= k_bwd or raw >= top_k:
        warn_once(
            logger,
            _warned_invalid_head,
            (raw, k_bwd, top_k),
            "Ignoring HALO_MOE_HT_VJP_K_HEAD=%d for k_bwd=%d, top_k=%d (must satisfy 0 <= h < k_bwd < top_k "
            "for unbiasedness); using h=%d.",
            raw,
            k_bwd,
            top_k,
            default_head,
        )
        return default_head
    return raw


def resolve_ht_vjp_config(n_tokens: int, top_k: int) -> tuple[int, int] | None:
    """Return ``(k_bwd, k_head)`` when WOR Head-Tail HT-VJP applies to ``(n_tokens, top_k)``, else ``None``."""
    k_bwd = ht_vjp_k_bwd(n_tokens)
    if k_bwd <= 0 or k_bwd >= top_k or n_tokens <= 0 or top_k > _MAX_TOP_K:
        return None
    if n_tokens < ht_vjp_min_tokens():
        return None
    k_head = ht_vjp_k_head(k_bwd, top_k)
    if k_head >= k_bwd or (top_k - k_head) <= (k_bwd - k_head):
        return None
    return k_bwd, k_head


def get_ht_seed_counter(device: torch.device) -> torch.Tensor:
    """Static per-device 1-element ``int32`` step/seed counter for zero-sync CUDA-Graph-safe Philox sampling."""
    idx = -1 if device.type == "cpu" else (device.index if device.index is not None else torch.cuda.current_device())
    counter = _ht_seed_counters.get(idx)
    if counter is None:
        counter = torch.tensor([0], dtype=torch.int32, device=device)
        _ht_seed_counters[idx] = counter
    return counter


def _step_state():
    state = getattr(_ht_step_local, "state", None)
    if state is None:
        state = {"in_forward": False, "pass_counts": {}, "recompute_salts": {}}
        _ht_step_local.state = state
    return state


def _resolve_bank_tensor(owner: object) -> object:
    """Return the persistent backing tensor for ``owner`` without triggering ``Tensor.data`` wrapper creation."""
    if isinstance(owner, torch.Tensor):
        return owner
    return getattr(owner, "data", owner)


def _bank_identity(owner: object) -> tuple[int, int, int]:
    """Return ``(bank_key, layer_idx, total_layers)`` for ``owner`` (a ``FrozenExpertBank`` or tensor)."""
    data = _resolve_bank_tensor(owner)
    tid = id(data)
    pos = _nvfp4._bank_layer_position.get(tid)
    if pos is not None:
        return tid, pos[0], pos[1]
    reg_id = _ht_unregistered_bank_ids.get(tid)
    if reg_id is None:
        reg_id = _ht_next_unregistered_id[0]
        _ht_next_unregistered_id[0] = reg_id + 1
        _ht_unregistered_bank_ids[tid] = reg_id
        with contextlib.suppress(TypeError):
            weakref.finalize(data, _ht_unregistered_bank_ids.pop, tid, None)
    return tid, reg_id, 1


def _make_call_salt(layer_idx: int, pass_idx: int) -> int:
    """Deterministic non-zero 31-bit invocation salt unique per ``(layer_idx, pass_idx)``."""
    raw = (((layer_idx + 1) * 0x9E3779B1) ^ ((pass_idx + 1) * 0x85EBCA6B)) & 0x7FFFFFFF
    return raw | 1


def _mix_seed_int(base_seed: int, seed_salt: int) -> int:
    """Exact 32-bit avalanche mix matching :func:`_mix_seed_triton` (identity when ``seed_salt == 0``)."""
    if seed_salt == 0:
        return int(base_seed) & 0xFFFFFFFF
    x = (((int(base_seed) & 0xFFFFFFFF) * 0x9E3779B1 + (int(seed_salt) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ 0x85EBCA6B
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return (x ^ (x >> 16)) & 0xFFFFFFFF


def resolve_ht_vjp_invocation_seed(owner: object, device: torch.device) -> tuple[torch.Tensor, int]:
    """Return checkpoint-replay-stable, static-CUDA-Graph-safe ``(step_counter, call_salt)`` for this MoE invocation.

    Increments the on-device ``step_counter`` once at the start of each outer forward step (never during checkpoint
    recompute or backward) and pairs it with a deterministic ``(layer_idx, pass_idx)`` salt that replays identically
    under ``RecomputeScope`` and standalone ``torch.utils.checkpoint`` (both ``use_reentrant=True`` and ``False``).
    """
    scope = active_ht_recompute_scope()
    recomputing = (torch._C._current_graph_task_id() != -1) or (scope is not None and scope.is_recompute)
    step_counter = get_ht_seed_counter(device)
    state = _step_state()
    # Key RecomputeScope slots on the persistent buffer tensor (``owner.data``), NOT the transient
    # ``FrozenExpertBank`` dataclass wrapper that ``build_frozen_bank`` recreates on every forward/recompute call.
    slot_owner = _resolve_bank_tensor(owner)
    bank_key, layer_idx, total_layers = _bank_identity(slot_owner)

    if not recomputing:
        pass_counts: dict[int, int] = state["pass_counts"]
        recompute_salts: dict[int, list[int]] = state["recompute_salts"]
        is_new_step = (not state["in_forward"]) or (
            total_layers > 1 and layer_idx == 0 and pass_counts.get(bank_key, 0) > 0
        )
        if is_new_step:
            step_counter.add_(1)
            pass_counts.clear()
            recompute_salts.clear()
            state["in_forward"] = True
        pass_idx = pass_counts.get(bank_key, 0)
        pass_counts[bank_key] = pass_idx + 1
        call_salt = _make_call_salt(layer_idx, pass_idx)
        if scope is not None:
            scope.slot(slot_owner, "ht_vjp_seed")["call_salt"] = call_salt
        else:
            recompute_salts.setdefault(bank_key, []).append(call_salt)
        return step_counter, call_salt

    state["in_forward"] = False
    if scope is not None:
        call_salt = int(scope.slot(slot_owner, "ht_vjp_seed")["call_salt"])
    else:
        stack = state["recompute_salts"].get(bank_key)
        call_salt = stack.pop() if stack else _make_call_salt(layer_idx, 0)
    return step_counter, call_salt


def notify_ht_vjp_backward_pass() -> None:
    """Mark that backward has begun so the next outer forward pass starts a new logical step."""
    _step_state()["in_forward"] = False


def reset_ht_vjp_seed_state(device: torch.device | None = None, *, step: int = 0) -> None:
    """Reset per-thread logical step tracking and (optionally) a device's on-device step counter."""
    state = _step_state()
    state["in_forward"] = False
    state["pass_counts"].clear()
    state["recompute_salts"].clear()
    if device is not None:
        get_ht_seed_counter(device).fill_(int(step))


@triton.jit
def _mix_seed_triton(base_seed, seed_salt):
    """Bijective 32-bit avalanche mix of on-device step counter and invocation salt (identity when ``seed_salt == 0``)."""
    mask32: tl.constexpr = 0xFFFFFFFF
    salt_i32 = tl.full((), seed_salt, dtype=tl.int32)
    base_i32 = base_seed.to(tl.int32)
    u_base = base_i32.to(tl.uint32, bitcast=True).to(tl.uint64)
    u_salt = salt_i32.to(tl.uint32, bitcast=True).to(tl.uint64)
    x = ((u_base * 0x9E3779B1 + u_salt) & mask32) ^ 0x85EBCA6B
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & mask32
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & mask32
    mixed = ((x ^ (x >> 16)) & mask32).to(tl.uint32).to(tl.int32, bitcast=True)
    return tl.where(salt_i32 == 0, base_i32, mixed)


# ---------------------------------------------------------------------------
# Zero-Sync Static Triton Kernels for WOR Head-Tail Selection & Compaction
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "seed_salt"])
def _ht_vjp_select_kernel(
    inv_map_ptr,
    sorted_weights_ptr,
    seed_ptr,
    keep_slot_ptr,
    ht_weight_ptr,
    n_tokens,
    seed_salt,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    K_HEAD: tl.constexpr,
    K_TAIL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Per-token descending weight sort + deterministic head + Philox WOR tail selection -> ``(keep_slot, ht_w)``."""
    N_TAIL: tl.constexpr = TOP_K - K_HEAD
    TAIL_MULT: tl.constexpr = (TOP_K - K_HEAD) / K_TAIL

    pid = tl.program_id(0)
    tok = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    tok_mask = tok < n_tokens
    j = tl.arange(0, K_PAD)
    slot_valid = tok_mask[:, None] & (j[None, :] < TOP_K)

    r = tl.load(
        inv_map_ptr + tok[:, None].to(tl.int64) * TOP_K + j[None, :].to(tl.int64),
        mask=slot_valid,
        other=0,
    ).to(tl.int64)
    w = tl.load(sorted_weights_ptr + r, mask=slot_valid, other=-float("inf")).to(tl.float32)

    # Bit-exact descending IEEE-754 float32 sort key packed with 4-bit slot index (36 bits < 63 -> non-negative i64).
    w_bits = w.to(tl.uint32, bitcast=True)
    w_desc = tl.where((w_bits & 0x80000000) != 0, w_bits, w_bits ^ 0x7FFFFFFF)
    key1 = (w_desc.to(tl.int64) << 4) | j[None, :].to(tl.int64)
    s1 = tl.sort(key1, dim=1)
    slot_at_rank = s1 & 0xF

    rank = tl.arange(0, K_PAD)
    seed = _mix_seed_triton(tl.load(seed_ptr), seed_salt)

    if K_TAIL == 1:
        u0 = tl.randint(seed, tok.to(tl.int32)).to(tl.uint32, bitcast=True)
        a = ((u0.to(tl.uint64) * N_TAIL) >> 32).to(tl.int32)
        tail_keep = rank[None, :] == (K_HEAD + a[:, None])
    elif K_TAIL == 2:
        u0 = tl.randint(seed, (tok * 2).to(tl.int32)).to(tl.uint32, bitcast=True)
        u1 = tl.randint(seed, (tok * 2 + 1).to(tl.int32)).to(tl.uint32, bitcast=True)
        a = ((u0.to(tl.uint64) * N_TAIL) >> 32).to(tl.int32)
        b_raw = ((u1.to(tl.uint64) * (N_TAIL - 1)) >> 32).to(tl.int32)
        b = tl.where(b_raw >= a, b_raw + 1, b_raw)
        tail_keep = (rank[None, :] == (K_HEAD + a[:, None])) | (rank[None, :] == (K_HEAD + b[:, None]))
    else:
        u_r = tl.randint(seed, (tok[:, None] * K_PAD + rank[None, :]).to(tl.int32)).to(tl.uint32, bitcast=True)
        is_tail_cand = (rank[None, :] >= K_HEAD) & (rank[None, :] < TOP_K)
        sent_hi = tl.full((BLOCK_N, K_PAD), 0x100000000, dtype=tl.int64)
        tail_key = (tl.where(is_tail_cand, u_r.to(tl.int64), sent_hi) << 4) | rank[None, :].to(tl.int64)
        s_tail = tl.sort(tail_key, dim=1)
        win_rank = s_tail & 0xF
        picked = rank[None, :] < K_TAIL
        s_back = tl.sort((win_rank << 1) | picked.to(tl.int64), dim=1)
        tail_keep = (s_back & 1) != 0

    is_head_rank = rank[None, :] < K_HEAD
    is_tail_rank = (rank[None, :] >= K_HEAD) & (rank[None, :] < TOP_K) & tail_keep
    keep_rank = is_head_rank | is_tail_rank

    # Scatter (keep, is_tail) back from descending-weight rank order to inv_map slot order j.
    key2 = (slot_at_rank << 2) | (keep_rank.to(tl.int64) << 1) | is_tail_rank.to(tl.int64)
    s2 = tl.sort(key2, dim=1)
    keep_j = ((s2 >> 1) & 1) != 0
    is_tail_j = (s2 & 1) != 0

    bwd_slot_j = tl.cumsum(keep_j.to(tl.int32), axis=1) - 1
    slot_code = tl.where(keep_j, bwd_slot_j, -1).to(tl.int8)
    ht_w = w * tl.where(is_tail_j, TAIL_MULT, 1.0)

    tl.store(keep_slot_ptr + r, slot_code, mask=slot_valid)
    tl.store(ht_weight_ptr + r, ht_w, mask=slot_valid & keep_j)


@triton.jit(do_not_specialize=["n_tokens", "seed_salt"])
def _ht_vjp_select_pps_kernel(
    inv_map_ptr,
    sorted_weights_ptr,
    seed_ptr,
    keep_slot_ptr,
    ht_weight_ptr,
    n_tokens,
    seed_salt,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    K_BWD: tl.constexpr,
    H_MIN: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Cauchy-Schwarz water-filling + exact Hartley-Rao systematic PPS selection (0% bias, conserved token mass)."""
    pid = tl.program_id(0)
    tok = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    tok_mask = tok < n_tokens
    j = tl.arange(0, K_PAD)
    slot_valid = tok_mask[:, None] & (j[None, :] < TOP_K)

    r = tl.load(
        inv_map_ptr + tok[:, None].to(tl.int64) * TOP_K + j[None, :].to(tl.int64),
        mask=slot_valid,
        other=0,
    ).to(tl.int64)
    w = tl.load(sorted_weights_ptr + r, mask=slot_valid, other=-float("inf")).to(tl.float32)

    # Sort descending by IEEE-754 float32 weight and recover sorted weights directly from the high bits.
    w_bits = w.to(tl.uint32, bitcast=True)
    w_desc = tl.where((w_bits & 0x80000000) != 0, w_bits, w_bits ^ 0x7FFFFFFF)
    s1 = tl.sort((w_desc.to(tl.int64) << 4) | j[None, :].to(tl.int64), dim=1)
    slot_at_rank = s1 & 0xF
    w_desc_s = (s1 >> 4).to(tl.uint32)
    w_bits_s = tl.where((w_desc_s & 0x80000000) != 0, w_desc_s, w_desc_s ^ 0x7FFFFFFF)
    w_sorted = w_bits_s.to(tl.float32, bitcast=True)

    rank = tl.arange(0, K_PAD)
    a = tl.where(rank[None, :] < TOP_K, tl.maximum(w_sorted, 0.0), 0.0).to(tl.float64)

    # Exact KKT Cauchy-Schwarz water-filling in FP64: promote head slots where (K_BWD - h) * a_h >= sum(a[h:]).
    h_count = tl.full((BLOCK_N,), H_MIN, dtype=tl.int32)
    for _ in tl.static_range(K_BWD - H_MIN):
        rem_k = K_BWD - h_count
        is_tail_i = (rank[None, :] >= h_count[:, None]) & (rank[None, :] < TOP_K)
        rem_sum = tl.sum(tl.where(is_tail_i, a, 0.0), axis=1)
        a_cur = tl.sum(tl.where(rank[None, :] == h_count[:, None], a, 0.0), axis=1)
        promote = (rem_k > 0) & (rem_sum > 0.0) & (rem_k.to(tl.float64) * a_cur >= rem_sum * (1.0 - 1e-12))
        h_count = tl.where(promote, h_count + 1, h_count)

    t_star = K_BWD - h_count
    is_tail = (rank[None, :] >= h_count[:, None]) & (rank[None, :] < TOP_K)
    raw_sum = tl.sum(tl.where(is_tail, a, 0.0), axis=1)
    use_unif = raw_sum <= 0.0
    a_eff = tl.where(is_tail, tl.where(use_unif[:, None], 1.0, a), 0.0)
    sum_eff = tl.where(use_unif, (TOP_K - h_count).to(tl.float64), raw_sum)
    s_hi = tl.cumsum(a_eff, axis=1)
    safe_sum = tl.where(sum_eff > 0.0, sum_eff, 1.0)
    c_hi_raw = (s_hi / safe_sum[:, None]) * t_star[:, None].to(tl.float64)
    c_hi = tl.where(
        rank[None, :] < h_count[:, None],
        0.0,
        tl.where(rank[None, :] >= TOP_K - 1, t_star[:, None].to(tl.float64), c_hi_raw),
    )

    # Single Philox uniform draw u in [0, 1 - 2^-32] per token; pick exact first rank with c_hi > k + u.
    seed = _mix_seed_triton(tl.load(seed_ptr), seed_salt)
    u_i32 = tl.randint(seed, tok.to(tl.int32)).to(tl.uint32, bitcast=True)
    u = u_i32.to(tl.float64) * (1.0 / 4294967296.0)

    tail_keep = tl.zeros((BLOCK_N, K_PAD), dtype=tl.int1)
    for k in tl.static_range(K_BWD):
        active_k = k < t_star
        target = float(k) + u
        above = is_tail & (c_hi > target[:, None])
        picked_rank = tl.min(tl.where(above, rank[None, :], TOP_K - 1), axis=1)
        tail_keep = tail_keep | (active_k[:, None] & (rank[None, :] == picked_rank[:, None]))

    is_head_rank = rank[None, :] < h_count[:, None]
    is_tail_rank = is_tail & tail_keep
    keep_rank = is_head_rank | is_tail_rank

    safe_t = tl.where(t_star > 0, t_star, 1).to(tl.float64)
    tail_ht_w = tl.where(
        use_unif[:, None],
        w_sorted.to(tl.float64) * ((TOP_K - h_count).to(tl.float64) / safe_t)[:, None],
        (raw_sum / safe_t)[:, None],
    ).to(tl.float32)
    ht_w_rank = tl.where(is_tail_rank, tail_ht_w, w_sorted)

    # Scatter (keep_rank, ht_w_rank) back to original inv_map slot order j in one sort (37 bits < 63).
    ht_bits = ht_w_rank.to(tl.uint32, bitcast=True).to(tl.int64)
    s2 = tl.sort((slot_at_rank << 33) | (keep_rank.to(tl.int64) << 32) | ht_bits, dim=1)
    keep_j = ((s2 >> 32) & 1) != 0
    ht_w_j = (s2 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)

    bwd_slot_j = tl.cumsum(keep_j.to(tl.int32), axis=1) - 1
    slot_code = tl.where(keep_j, bwd_slot_j, -1).to(tl.int8)

    tl.store(keep_slot_ptr + r, slot_code, mask=slot_valid)
    tl.store(ht_weight_ptr + r, ht_w_j, mask=slot_valid & keep_j)


@triton.jit(do_not_specialize=["m_fwd"])
def _ht_vjp_block_count_kernel(
    keep_slot_ptr,
    block_counts_ptr,
    m_fwd,
    BLOCK_M: tl.constexpr,
):
    """Count selected backward rows in each ``BLOCK_M`` slice of forward-sorted rows."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    in_range = rows < m_fwd.to(tl.int64)
    code = tl.load(keep_slot_ptr + rows, mask=in_range, other=-1)
    keep = in_range & (code >= 0)
    tl.store(block_counts_ptr + pid, tl.sum(keep.to(tl.int32), axis=0))


@triton.jit(do_not_specialize=["n_blocks"])
def _ht_vjp_scan_blocks_kernel(
    block_counts_ptr,
    block_offsets_ptr,
    n_blocks,
    CHUNK: tl.constexpr,
):
    """Single-CTA chunked exclusive prefix sum of ``block_counts`` -> ``block_offsets``."""
    running = 0
    offs_c = tl.arange(0, CHUNK)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + offs_c
        mask = b < n_blocks
        c = tl.load(block_counts_ptr + b, mask=mask, other=0)
        exc = running + tl.cumsum(c, axis=0) - c
        tl.store(block_offsets_ptr + b, exc, mask=mask)
        running += tl.sum(c, axis=0)


@triton.jit(do_not_specialize=["m_fwd"])
def _ht_vjp_compact_kernel(
    keep_slot_ptr,
    block_offsets_ptr,
    sorted_token_idx_ptr,
    ht_weight_ptr,
    bwd_fwd_row_ptr,
    bwd_token_idx_ptr,
    bwd_ht_weight_ptr,
    bwd_inv_map_ptr,
    row_prefix_ptr,
    fwd_to_bwd_row_ptr,
    m_fwd,
    K_BWD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    WRITE_FWD_TO_BWD: tl.constexpr = False,
):
    """Order-preserving stream compaction of expert-sorted rows -> compacted backward routing & ``bwd_inv_map``."""
    pid = tl.program_id(0).to(tl.int64)
    base = tl.load(block_offsets_ptr + pid)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    in_range = rows < m_fwd.to(tl.int64)
    code = tl.load(keep_slot_ptr + rows, mask=in_range, other=-1)
    keep = in_range & (code >= 0)

    cum = tl.cumsum(keep.to(tl.int32), axis=0)
    prefix = base + cum
    tl.store(row_prefix_ptr + rows, prefix, mask=in_range)
    if WRITE_FWD_TO_BWD:
        fwd_to_bwd = tl.where(keep, prefix - 1, -1)
        tl.store(fwd_to_bwd_row_ptr + rows, fwd_to_bwd, mask=in_range)

    out_pos = (prefix - 1).to(tl.int64)
    tok = tl.load(sorted_token_idx_ptr + rows, mask=keep, other=0).to(tl.int64)
    hw = tl.load(ht_weight_ptr + rows, mask=keep, other=0.0).to(tl.float32)

    tl.store(bwd_fwd_row_ptr + out_pos, rows, mask=keep)
    tl.store(bwd_token_idx_ptr + out_pos, tok, mask=keep)
    tl.store(bwd_ht_weight_ptr + out_pos, hw, mask=keep)
    tl.store(bwd_inv_map_ptr + tok * K_BWD + code.to(tl.int64), out_pos, mask=keep)


@triton.jit(do_not_specialize=["num_experts"])
def _ht_vjp_gather_offs_kernel(
    offs_ptr,
    row_prefix_ptr,
    bwd_offs_ptr,
    num_experts,
    BLOCK_E: tl.constexpr,
):
    """Gather compacted per-expert group ends ``bwd_offs[e] = row_prefix[offs[e] - 1]`` (``0`` if empty)."""
    pid = tl.program_id(0).to(tl.int64)
    e = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
    mask = e < num_experts.to(tl.int64)
    off = tl.load(offs_ptr + e, mask=mask, other=0).to(tl.int64)
    valid = mask & (off > 0)
    bwd_off = tl.load(row_prefix_ptr + (off - 1), mask=valid, other=0)
    tl.store(bwd_offs_ptr + e, bwd_off, mask=mask)


# ---------------------------------------------------------------------------
# Zero-Copy Indirect-Gather Reverse SonicMoE Kernel (glu_bwd -> Philox-SR NVFP4)
# ---------------------------------------------------------------------------


@triton.jit
def _fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel(
    gu_ptr,
    gu_sc_ptr,
    fwd_row_idx_ptr,
    dmid_ptr,
    row_weights_ptr,
    g_ratio_ptr,
    amax_dmid_i32_ptr,
    pts_a_out_ptr,
    qa_ptr,
    sfa_ptr,
    offs_ptr,
    sr_seed_ptr,
    gate_cap,
    up_cap,
    grad_bound,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    SAVED_FP8_GU: tl.constexpr,
    HAS_ROW_WEIGHT: tl.constexpr,
    USE_G_RATIO: tl.constexpr,
    USE_MS_EDEN: tl.constexpr,
    USE_PTX: tl.constexpr = True,
):
    """Reverse SonicMoE HT-VJP: indirect ``gate_up[fwd_row_idx]`` + SoftcappedSwiGLU bwd -> Philox-SR NVFP4."""
    pid = tl.program_id(0)
    RK: tl.constexpr = K // 64
    K_HALF: tl.constexpr = K // 2
    TWO_K: tl.constexpr = K * 2
    TWO_RK: tl.constexpr = RK * 2
    tile_cursor = 0
    next_tile = pid

    PTS_DIV: tl.constexpr = 4.0 if USE_MS_EDEN else 6.0
    amax_dmid = tl.load(amax_dmid_i32_ptr).to(tl.float32, bitcast=True)
    pts_a = tl.maximum((grad_bound * amax_dmid) * (1.0 / (448.0 * PTS_DIV)), 1e-12)
    if pid == 0:
        tl.store(pts_a_out_ptr, pts_a)
    inv_pts_a = 1.0 / pts_a
    inv_gate_cap = 1.0 / gate_cap
    inv_up_cap = 1.0 / up_cap
    sr_seed = tl.load(sr_seed_ptr)

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, 32)
            expert_end_tile = tile_cursor + num_m_tiles * RK
            if next_tile < expert_end_tile:
                g_ratio = tl.load(g_ratio_ptr + e).to(tl.float32) if USE_G_RATIO else 1.0
                scale_e = g_ratio * inv_pts_a
                base_rm = (m_start // 128) + e

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    pid_m = local_tile // RK
                    rk_half = local_tile % RK

                    r_local = pid_m * 32 + offs_r32
                    m_mask = r_local < m_len
                    row_i32 = m_start + r_local
                    out_row = row_i32.to(tl.int64)
                    cols = (rk_half * 64 + offs_k64).to(tl.int64)

                    dout = tl.load(dmid_ptr + out_row[:, None] * K + cols[None, :], mask=m_mask[:, None], other=0.0).to(
                        tl.float32
                    )
                    if HAS_ROW_WEIGHT:
                        rw = tl.load(row_weights_ptr + out_row, mask=m_mask, other=0.0).to(tl.float32)
                        dout = dout * rw[:, None]
                    dout_scaled = dout * scale_e

                    gu_row = tl.load(fwd_row_idx_ptr + out_row, mask=m_mask, other=0).to(tl.int64)
                    gu_row_2k = gu_row[:, None] * TWO_K

                    gate = tl.load(gu_ptr + gu_row_2k + cols[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
                    if SAVED_FP8_GU:
                        g_sc = tl.load(gu_sc_ptr + gu_row * TWO_RK + rk_half, mask=m_mask, other=0.0).to(tl.float32)
                        gate = gate * g_sc[:, None]

                    up = tl.load(gu_ptr + gu_row_2k + K + cols[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
                    if SAVED_FP8_GU:
                        u_sc = tl.load(gu_sc_ptr + gu_row * TWO_RK + RK + rk_half, mask=m_mask, other=0.0).to(
                            tl.float32
                        )
                        up = up * u_sc[:, None]

                    tg = _fast_tanh_f32(gate * inv_gate_cap)
                    tu = _fast_tanh_f32(up * inv_up_cap)
                    s = 0.5 + 0.5 * _fast_tanh_f32(gate * 0.5)
                    act = (gate_cap * tg) * s
                    dact_dg = (1.0 - tg * tg) * s + act * (1.0 - s)

                    rm_idx = (base_rm + (pid_m // 4)).to(tl.int64)
                    r4 = (pid_m % 4).to(tl.int64)
                    rk_half_i64 = rk_half.to(tl.int64)

                    yg_blk = tl.reshape(dout_scaled * (up_cap * tu) * dact_dg, [32, 4, 16])
                    qg_u8, scg_fp8 = _quantize_bwd_nvfp4_tile(
                        yg_blk, row_i32, rk_half * 64, TWO_K, sr_seed, USE_MS_EDEN, USE_PTX
                    )
                    qg_ptrs = qa_ptr + out_row[:, None] * K + (rk_half_i64 * 32 + offs_k32)[None, :].to(tl.int64)
                    tl.store(qg_ptrs, qg_u8, mask=m_mask[:, None])
                    sfg_base = (rm_idx * TWO_RK + rk_half_i64) * 512 + r4 * 4
                    sfg_ptrs = sfa_ptr + sfg_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
                    tl.store(sfg_ptrs, tl.where(m_mask[:, None], scg_fp8, tl.zeros((32, 4), dtype=tl.float8e4nv)))

                    yu_blk = tl.reshape(dout_scaled * act * (1.0 - tu * tu), [32, 4, 16])
                    qu_u8, scu_fp8 = _quantize_bwd_nvfp4_tile(
                        yu_blk, row_i32, K + rk_half * 64, TWO_K, sr_seed, USE_MS_EDEN, USE_PTX
                    )
                    qu_ptrs = (
                        qa_ptr + out_row[:, None] * K + (K_HALF + rk_half_i64 * 32 + offs_k32)[None, :].to(tl.int64)
                    )
                    tl.store(qu_ptrs, qu_u8, mask=m_mask[:, None])
                    sfu_base = (rm_idx * TWO_RK + RK + rk_half_i64) * 512 + r4 * 4
                    sfu_ptrs = sfa_ptr + sfu_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
                    tl.store(sfu_ptrs, tl.where(m_mask[:, None], scu_fp8, tl.zeros((32, 4), dtype=tl.float8e4nv)))

                    next_tile += NUM_PROGS
            tile_cursor = expert_end_tile
        m_start = m_end


# ---------------------------------------------------------------------------
# Public Entrypoints & Custom Ops
# ---------------------------------------------------------------------------


def ht_vjp_select_and_pack_triton(
    inv_map: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    offs: torch.Tensor,
    *,
    k_bwd: int,
    k_head: int,
    seed_counter: torch.Tensor | None = None,
    seed_salt: int = 0,
    sampler: str | None = None,
    return_fwd_to_bwd: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Zero-sync Triton WOR/PPS selection + order-preserving compaction -> static ``K_bwd * N`` routing."""
    mode = ht_vjp_sampler() if sampler is None else sampler
    n_tokens, top_k = inv_map.shape
    k_tail = k_bwd - k_head
    if not (0 <= k_head < k_bwd < top_k <= _MAX_TOP_K):
        raise ValueError(f"Invalid HT-VJP shape: k_head={k_head}, k_bwd={k_bwd}, top_k={top_k}")
    m_fwd = n_tokens * top_k
    m_bwd = n_tokens * k_bwd
    num_experts = offs.shape[0]
    device = inv_map.device

    if n_tokens == 0:
        empty_5 = (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.zeros((num_experts,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0, k_bwd), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )
        if return_fwd_to_bwd:
            return (*empty_5, torch.empty((0,), dtype=torch.int32, device=device))
        return empty_5

    inv_map_c = inv_map.contiguous()
    sorted_weights_c = sorted_weights.contiguous()
    sorted_token_idx_c = sorted_token_idx.contiguous()
    offs_c = offs.to(torch.int32).contiguous()

    if seed_counter is None:
        seed_counter = get_ht_seed_counter(device)
        seed_counter.add_(1)

    k_pad = triton.next_power_of_2(top_k)
    keep_slot = torch.empty((m_fwd,), dtype=torch.int8, device=device)
    ht_weight = torch.empty((m_fwd,), dtype=torch.float32, device=device)
    if mode == "uniform":
        _ht_vjp_select_kernel[(triton.cdiv(n_tokens, _SELECT_BLOCK_N),)](
            inv_map_c,
            sorted_weights_c,
            seed_counter,
            keep_slot,
            ht_weight,
            n_tokens,
            int(seed_salt),
            TOP_K=top_k,
            K_PAD=k_pad,
            K_HEAD=k_head,
            K_TAIL=k_tail,
            BLOCK_N=_SELECT_BLOCK_N,
            num_warps=4,
        )
    else:
        _ht_vjp_select_pps_kernel[(triton.cdiv(n_tokens, _SELECT_BLOCK_N),)](
            inv_map_c,
            sorted_weights_c,
            seed_counter,
            keep_slot,
            ht_weight,
            n_tokens,
            int(seed_salt),
            TOP_K=top_k,
            K_PAD=k_pad,
            K_BWD=k_bwd,
            H_MIN=k_head,
            BLOCK_N=_SELECT_BLOCK_N,
            num_warps=4,
        )

    n_blocks = triton.cdiv(m_fwd, _COMPACT_BLOCK_M)
    block_counts = torch.empty((n_blocks,), dtype=torch.int32, device=device)
    block_offsets = torch.empty((n_blocks,), dtype=torch.int32, device=device)
    _ht_vjp_block_count_kernel[(n_blocks,)](
        keep_slot, block_counts, m_fwd, BLOCK_M=_COMPACT_BLOCK_M, num_warps=4
    )
    _ht_vjp_scan_blocks_kernel[(1,)](
        block_counts, block_offsets, n_blocks, CHUNK=_SCAN_CHUNK, num_warps=4
    )

    bwd_fwd_row_idx = torch.empty((m_bwd,), dtype=torch.long, device=device)
    bwd_sorted_token_idx = torch.empty((m_bwd,), dtype=torch.long, device=device)
    bwd_ht_weights = torch.empty((m_bwd,), dtype=torch.float32, device=device)
    bwd_inv_map = torch.empty((n_tokens, k_bwd), dtype=torch.long, device=device)
    row_prefix = torch.empty((m_fwd,), dtype=torch.int32, device=device)
    fwd_to_bwd_row = torch.empty((m_fwd,), dtype=torch.int32, device=device) if return_fwd_to_bwd else row_prefix
    _ht_vjp_compact_kernel[(n_blocks,)](
        keep_slot,
        block_offsets,
        sorted_token_idx_c,
        ht_weight,
        bwd_fwd_row_idx,
        bwd_sorted_token_idx,
        bwd_ht_weights,
        bwd_inv_map,
        row_prefix,
        fwd_to_bwd_row,
        m_fwd,
        K_BWD=k_bwd,
        BLOCK_M=_COMPACT_BLOCK_M,
        WRITE_FWD_TO_BWD=return_fwd_to_bwd,
        num_warps=4,
    )

    bwd_offs = torch.empty((num_experts,), dtype=torch.int32, device=device)
    _ht_vjp_gather_offs_kernel[(triton.cdiv(num_experts, _OFFS_BLOCK_E),)](
        offs_c, row_prefix, bwd_offs, num_experts, BLOCK_E=_OFFS_BLOCK_E, num_warps=4
    )
    if return_fwd_to_bwd:
        return bwd_sorted_token_idx, bwd_offs, bwd_ht_weights, bwd_inv_map, bwd_fwd_row_idx, fwd_to_bwd_row
    return bwd_sorted_token_idx, bwd_offs, bwd_ht_weights, bwd_inv_map, bwd_fwd_row_idx


def ht_vjp_select_and_pack_cpu(
    inv_map: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    offs: torch.Tensor,
    *,
    k_bwd: int,
    k_head: int,
    seed_counter: torch.Tensor | None = None,
    seed_salt: int = 0,
    sampler: str | None = None,
    return_fwd_to_bwd: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Pure-PyTorch CPU reference for WOR/PPS HT-VJP selection & order-preserving compaction."""
    mode = ht_vjp_sampler() if sampler is None else sampler
    n_tokens, top_k = inv_map.shape
    k_tail = k_bwd - k_head
    if not (0 <= k_head < k_bwd < top_k <= _MAX_TOP_K):
        raise ValueError(f"Invalid HT-VJP shape: k_head={k_head}, k_bwd={k_bwd}, top_k={top_k}")
    m_fwd = n_tokens * top_k
    num_experts = offs.shape[0]
    device = inv_map.device

    if n_tokens == 0:
        empty_5 = (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.zeros((num_experts,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0, k_bwd), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )
        if return_fwd_to_bwd:
            return (*empty_5, torch.empty((0,), dtype=torch.int32, device=device))
        return empty_5

    if seed_counter is None:
        seed_counter = get_ht_seed_counter(device)
        seed_counter.add_(1)
    mixed_seed = _mix_seed_int(int(seed_counter.item()), int(seed_salt))
    gen = torch.Generator(device="cpu").manual_seed(mixed_seed & 0x7FFFFFFF)

    w_tok = sorted_weights[inv_map].float()  # [N, top_k]
    order = torch.argsort(w_tok, dim=1, descending=True, stable=True)  # [N, top_k]
    w_sorted = w_tok.gather(1, order)

    if mode == "uniform":
        n_tail = top_k - k_head
        tail_mult = float(n_tail) / float(k_tail)
        keep_rank = torch.zeros((n_tokens, top_k), dtype=torch.bool)
        is_tail_rank = torch.zeros((n_tokens, top_k), dtype=torch.bool)
        if k_head > 0:
            keep_rank[:, :k_head] = True

        rand_scores = torch.rand((n_tokens, n_tail), generator=gen)
        tail_picks = torch.topk(rand_scores, k_tail, dim=1, largest=False).indices + k_head
        rows_arange = torch.arange(n_tokens).unsqueeze(1).expand_as(tail_picks)
        keep_rank[rows_arange, tail_picks] = True
        is_tail_rank[rows_arange, tail_picks] = True
        ht_w_rank = w_sorted * torch.where(is_tail_rank, tail_mult, 1.0)
    else:
        # Exact KKT Cauchy-Schwarz water-filling + Hartley-Rao systematic PPS in FP64.
        a = w_sorted.clamp(min=0.0).double()
        rank = torch.arange(top_k, dtype=torch.long)
        h_count = torch.full((n_tokens,), k_head, dtype=torch.long)
        for _ in range(k_bwd - k_head):
            rem_k = k_bwd - h_count
            is_tail_i = rank.unsqueeze(0) >= h_count.unsqueeze(1)
            rem_sum = torch.where(is_tail_i, a, 0.0).sum(dim=1)
            a_cur = a.gather(1, h_count.clamp(max=top_k - 1).unsqueeze(1)).squeeze(1)
            promote = (rem_k > 0) & (rem_sum > 0.0) & (rem_k.double() * a_cur >= rem_sum * (1.0 - 1e-12))
            h_count = torch.where(promote, h_count + 1, h_count)

        t_star = k_bwd - h_count
        is_tail = rank.unsqueeze(0) >= h_count.unsqueeze(1)
        raw_sum = torch.where(is_tail, a, 0.0).sum(dim=1)
        use_unif = raw_sum <= 0.0
        a_eff = torch.where(is_tail, torch.where(use_unif.unsqueeze(1), 1.0, a), 0.0)
        sum_eff = torch.where(use_unif, (top_k - h_count).double(), raw_sum)
        c_hi = (a_eff.cumsum(dim=1) / sum_eff.clamp(min=1e-30).unsqueeze(1)) * t_star.double().unsqueeze(1)
        c_hi[:, -1] = t_star.double()

        u = torch.rand((n_tokens,), dtype=torch.float64, generator=gen) * (1.0 - 1.0 / 4294967296.0)
        tail_keep = torch.zeros((n_tokens, top_k), dtype=torch.bool)
        for k in range(k_bwd):
            active_k = k < t_star
            target = float(k) + u
            above = is_tail & (c_hi > target.unsqueeze(1))
            picked = torch.where(above, rank.unsqueeze(0), top_k - 1).min(dim=1).values
            tail_keep |= active_k.unsqueeze(1) & (rank.unsqueeze(0) == picked.unsqueeze(1))

        is_head_rank = rank.unsqueeze(0) < h_count.unsqueeze(1)
        is_tail_rank = is_tail & tail_keep
        keep_rank = is_head_rank | is_tail_rank
        safe_t = t_star.clamp(min=1).double()
        tail_ht_w = torch.where(
            use_unif.unsqueeze(1),
            w_sorted.double() * ((top_k - h_count).double() / safe_t).unsqueeze(1),
            (raw_sum / safe_t).unsqueeze(1),
        ).float()
        ht_w_rank = torch.where(is_tail_rank, tail_ht_w, w_sorted)

    # Scatter back from descending-weight rank order to inv_map slot order.
    keep_slot_mask = torch.zeros_like(keep_rank)
    ht_w_tok = torch.zeros_like(w_tok)
    keep_slot_mask.scatter_(1, order, keep_rank)
    ht_w_tok.scatter_(1, order, ht_w_rank)

    keep_flat = torch.zeros((m_fwd,), dtype=torch.bool)
    ht_w_flat = torch.zeros((m_fwd,), dtype=torch.float32)
    slot_code_flat = torch.full((m_fwd,), -1, dtype=torch.long)

    bwd_slot_pos = keep_slot_mask.long().cumsum(dim=1) - 1

    r_flat = inv_map.reshape(-1)
    keep_flat[r_flat] = keep_slot_mask.reshape(-1)
    ht_w_flat[r_flat] = ht_w_tok.reshape(-1)
    slot_code_flat[r_flat] = torch.where(keep_slot_mask, bwd_slot_pos, -1).reshape(-1)

    bwd_fwd_row_idx = torch.nonzero(keep_flat, as_tuple=False).squeeze(-1).to(torch.long)
    bwd_sorted_token_idx = sorted_token_idx[bwd_fwd_row_idx].to(torch.long)
    bwd_ht_weights = ht_w_flat[bwd_fwd_row_idx]

    row_prefix = keep_flat.to(torch.int32).cumsum(dim=0, dtype=torch.int32)
    offs_i64 = offs.to(torch.long)
    bwd_offs = torch.where(
        offs_i64 > 0, row_prefix[(offs_i64 - 1).clamp(min=0)], torch.zeros_like(offs, dtype=torch.int32)
    ).to(torch.int32)

    bwd_inv_map = torch.empty((n_tokens, k_bwd), dtype=torch.long)
    out_positions = torch.arange(bwd_fwd_row_idx.shape[0], dtype=torch.long)
    bwd_inv_map[bwd_sorted_token_idx, slot_code_flat[bwd_fwd_row_idx]] = out_positions
    if return_fwd_to_bwd:
        fwd_to_bwd_row = torch.where(keep_flat, row_prefix - 1, torch.full_like(row_prefix, -1))
        return bwd_sorted_token_idx, bwd_offs, bwd_ht_weights, bwd_inv_map, bwd_fwd_row_idx, fwd_to_bwd_row
    return bwd_sorted_token_idx, bwd_offs, bwd_ht_weights, bwd_inv_map, bwd_fwd_row_idx


def ht_vjp_select_and_pack(
    inv_map: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    offs: torch.Tensor,
    *,
    k_bwd: int,
    k_head: int,
    seed_counter: torch.Tensor | None = None,
    seed_salt: int = 0,
    sampler: str | None = None,
    return_fwd_to_bwd: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Build compacted ``K_bwd * N`` WOR/PPS HT-VJP backward routing (Triton on CUDA, PyTorch on CPU)."""
    if inv_map.is_cuda:
        return ht_vjp_select_and_pack_triton(
            inv_map,
            sorted_weights,
            sorted_token_idx,
            offs,
            k_bwd=k_bwd,
            k_head=k_head,
            seed_counter=seed_counter,
            seed_salt=seed_salt,
            sampler=sampler,
            return_fwd_to_bwd=return_fwd_to_bwd,
        )
    return ht_vjp_select_and_pack_cpu(
        inv_map,
        sorted_weights,
        sorted_token_idx,
        offs,
        k_bwd=k_bwd,
        k_head=k_head,
        seed_counter=seed_counter,
        seed_salt=seed_salt,
        sampler=sampler,
        return_fwd_to_bwd=return_fwd_to_bwd,
    )


@torch.library.custom_op("halo::sm120_ht_vjp_w4a4_softcapped_glu_bwd_gate_up", mutates_args=())
def _sm120_ht_vjp_w4a4_softcapped_glu_bwd_gate_up_op(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    fwd_row_idx: torch.Tensor,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    saved_fp8_gu: bool,
) -> torch.Tensor:
    """Zero-copy HT-VJP Reverse SonicMoE: indirect ``gu[fwd_row_idx]`` + ``glu_bwd->NVFP4`` + ``gate_up`` W4A4."""
    assert _nvfp4._quack_gemm is not None and _nvfp4._QUACK_NVFP4 is not None
    NVFP4 = _nvfp4._QUACK_NVFP4

    num_experts, in_features, half_out = wt_data.shape
    out_features = half_out * 2
    k_mid = out_features // 2
    total_m = d_mid.shape[0]
    if total_m == 0:
        return torch.empty((0, in_features), dtype=d_mid.dtype, device=d_mid.device)

    gu_c = gu_tensor.contiguous()
    gu_sc_c = gu_sc.contiguous() if (saved_fp8_gu and gu_sc is not None) else offs
    fwd_row_idx_c = fwd_row_idx.contiguous()
    d_mid_c = d_mid.contiguous()
    has_rw = row_weights is not None
    rw_c = row_weights.contiguous() if has_rw else d_mid_c
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = d_mid.device.index if d_mid.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _nvfp4._device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_ms_eden = _nvfp4._bwd_use_ms_eden()
    grad_bound = _nvfp4._softcapped_glu_grad_bound(gate_cap, up_cap)

    seed_counter = _nvfp4._get_sr_seed_counter(d_mid.device)
    seed_counter.add_(1)

    amax_dmid_i32 = _nvfp4._launch_weighted_absmax_i32(d_mid_c, row_weights if has_rw else None, num_sms)
    pts_dgu = torch.empty((1,), dtype=torch.float32, device=d_mid.device)
    qdgu_u8 = torch.empty((total_m, half_out), dtype=torch.uint8, device=d_mid.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=d_mid.device,
    )
    _fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel[(num_progs,)](
        gu_c,
        gu_sc_c,
        fwd_row_idx_c,
        d_mid_c,
        rw_c,
        wt_g_ratio,
        amax_dmid_i32,
        pts_dgu,
        qdgu_u8,
        sfa_blocked,
        offs_c,
        seed_counter,
        float(gate_cap),
        float(up_cap),
        float(grad_bound),
        K=k_mid,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=num_progs,
        SAVED_FP8_GU=saved_fp8_gu,
        HAS_ROW_WEIGHT=has_rw,
        USE_G_RATIO=True,
        USE_MS_EDEN=use_ms_eden,
        num_warps=8,
        num_stages=2,
    )

    return _nvfp4._quack_sm120_varlen_blockscaled_gemm(
        qdgu_u8.view(NVFP4.qdata_dtype),
        wt_data_c.view(NVFP4.qdata_dtype),
        sfa_blocked,
        sfb_t_blocked,
        cu_seqlens_m,
        bs_format=NVFP4.name,
        out_dtype=d_mid_c.dtype,
        alpha=(pts_dgu * wt_g_max).reshape(1),
    )


@_sm120_ht_vjp_w4a4_softcapped_glu_bwd_gate_up_op.register_fake
def _sm120_ht_vjp_w4a4_softcapped_glu_bwd_gate_up_fake(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    fwd_row_idx: torch.Tensor,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    saved_fp8_gu: bool,
) -> torch.Tensor:
    return torch.empty((d_mid.shape[0], wt_data.shape[1]), dtype=d_mid.dtype, device=d_mid.device)


def sm120_ht_vjp_bwd_glu_gate_up(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    fwd_row_idx: torch.Tensor,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    w_data: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    quant_format: str,
    *,
    bank=None,
    saved_fp8_gu: bool = False,
) -> torch.Tensor | None:
    """Zero-copy HT-VJP Reverse SonicMoE fused ``glu_bwd->NVFP4`` + ``gate_up_proj`` W4A4 dgrad; None if unavailable."""
    if bank is None or not _nvfp4._sonicmoe_epilogue_enabled():
        return None
    out_features = w_data.shape[1]
    in_features = w_data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if out_features % 128 != 0 or d_mid.shape[1] * 2 != out_features:
        return None
    if not supports_sm120_w4a4_bwd(
        d_mid, offs, quant_format, out_features, in_features, total_m=d_mid.shape[0], w_data=w_data
    ):
        return None
    cached = get_or_build_w4a4_bwd_cache(bank)
    if cached is None:
        return None
    wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio = cached
    return torch.ops.halo.sm120_ht_vjp_w4a4_softcapped_glu_bwd_gate_up(
        gu_tensor,
        gu_sc,
        fwd_row_idx,
        d_mid,
        row_weights,
        wt_data,
        sfb_t_blocked,
        wt_g_max,
        wt_g_ratio,
        offs,
        float(gate_cap),
        float(up_cap),
        saved_fp8_gu,
    )
