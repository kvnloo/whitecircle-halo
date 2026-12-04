"""MoE expert-only replay policy: when a frozen-MoE sub-layer keeps only its input tokens and routing metadata
saved and recomputes the experts in backward. ``HALO_MOE_EXPERT_REPLAY`` sets the token count from which it applies
(``auto``: ``N >= 16384``); the checkpoint planner overrides that at run time through
:func:`set_runtime_moe_expert_replay_override`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from halo.env import env_str
from halo.log import warn_once

logger = logging.getLogger(__name__)

_AUTO_EXPERT_REPLAY_MIN_TOKENS = 16384

_recompute_scope_provider: list[Callable[[], Any]] = []
_moe_memory_probe_active: list[int] = [0]
_runtime_moe_expert_replay_override: list[bool | None] = [None]
_warned_invalid_replay: set[str] = set()


def register_recompute_scope_provider(fn: Callable[[], Any]) -> None:
    """Register the active ``RecomputeScope`` reader from L4 ``models`` so L3 kernels stay layer-acyclic."""
    _recompute_scope_provider[:] = [fn]


def active_moe_recompute_scope() -> Any:
    """Return the thread-local ``RecomputeScope`` if registered and active, else ``None``."""
    return _recompute_scope_provider[0]() if _recompute_scope_provider else None


def set_moe_memory_probe_active(active: bool) -> None:
    """Mark Step-2 ``StepMemoryProbe`` active so MoE expert-only replay exposes its true saved footprint."""
    _moe_memory_probe_active[0] = 1 if active else 0


def is_moe_memory_probe_active() -> bool:
    """Whether Step-2 ``StepMemoryProbe`` is currently measuring per-layer saved activation footprints."""
    return _moe_memory_probe_active[0] != 0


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
