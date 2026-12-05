"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60
INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ = 8192

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()


def inkling_cute_full_dq_mode() -> str:
    """Normalized mode for ``HALO_INKLING_CUTE_FULL_DQ`` (``auto``/``on``/``off``)."""
    raw = (env_str("HALO_INKLING_CUTE_FULL_DQ", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("1", "true", "on", "yes"):
        return "on"
    return "auto"


def inkling_dkdv_lpt_enabled() -> bool:
    """Schedule SM120 dK/dV key tiles on persistent CTAs, heaviest columns first."""
    return env_flag("HALO_INKLING_DKDV_LPT", default=True)


def inkling_dkdv_interior_fast_enabled() -> bool:
    """Skip elementwise masks only on SM120 dK/dV tiles wholly within one attention band."""
    return env_flag("HALO_INKLING_DKDV_INTERIOR_FAST", default=True)


def inkling_attn_fwd_interior_fast_enabled() -> bool:
    """Skip attention forward elementwise masks only on fully in-band tiles."""
    return env_flag("HALO_INKLING_ATTN_FWD_INTERIOR_FAST", default=True)


def inkling_attn_dq_interior_fast_enabled(seq_len: int) -> bool:
    """Skip dQ masks on in-band tiles from 8192 tokens by default; explicit on/off overrides at every length."""
    raw = (env_str("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", "auto") or "auto").strip().lower()
    if raw == "auto":
        return seq_len >= INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ
    return env_flag(
        "HALO_INKLING_ATTN_DQ_INTERIOR_FAST",
        default=seq_len >= INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ,
    )


def deferred_metric_logging_enabled() -> bool:
    """1-step deferred pinned async D2H scalar logging for single-GPU SFT (eliminates per-step ``.item()`` syncs)."""
    return env_flag("HALO_DEFERRED_METRIC_LOGGING", default=True)


def host_prologue_overlap_enabled() -> bool:
    """Single-GPU host prologue overlap: a finished log's callbacks and the next optimizer step's batch draw and
    device copy run behind the current step's queued kernels, off the GPU's idle time after a step-end sync."""
    return env_flag("HALO_HOST_PROLOGUE_OVERLAP", default=True)


def inkling_router_lora_opt_enabled() -> bool:
    """Zero-cat two-adapter LoRA, exact softcap CE, and fused AdamW with clipping."""
    return env_flag("HALO_INKLING_ROUTER_LORA_OPT", default=True)


def router_fwd_opt_enabled() -> bool:
    """Async-copy loads and packed-key top-8 in the fused SM120 router forward; off keeps the scalar-load kernel."""
    return env_flag("HALO_ROUTER_FWD_OPT", default=True)


def softcap_ce_amax_opt_enabled() -> bool:
    """Run the Softcap cross-entropy first pass with one fused chunk reduction and a prefetched next chunk."""
    return env_flag("HALO_SOFTCAP_CE_AMAX_OPT", default=True)


def moe_ragged_tail_tile_enabled(total_m: int) -> bool:
    """Use ragged NVFP4 GEMMs from 2048 Inkling tokens (eight routed rows per token)."""
    if not env_flag("HALO_MOE_RAGGED_TAIL_TILE", default=True):
        return False
    if (env_str("HALO_MOE_RAGGED_TAIL_MIN_TOKENS", "2048") or "").strip().lower() in ("0", "off"):
        return False
    return total_m >= 8 * env_positive_int("HALO_MOE_RAGGED_TAIL_MIN_TOKENS", 2048)


def moe_fused_glu_fwd_epilogue_enabled() -> bool:
    """Fold the forward SoftcappedSwiGLU and NVFP4 quantization into the SM120 MoE gate/up GEMM epilogue."""
    return env_flag("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", default=True)


def moe_fused_glu_fwd_allow_bf16() -> bool:
    """Let the fused SM120 MoE gate/up GLU epilogue also run where the forward does not save FP8 ``gate_up``."""
    return env_flag("HALO_MOE_FUSED_GLU_FWD_ALLOW_BF16", default=False)


def lm_head_nvfp4_bwd_min_tokens() -> int:
    """Keep short frozen LM-head backward on MXFP8; NVFP4 starts at this active-token count."""
    return env_positive_int("HALO_LM_HEAD_NVFP4_BWD_MIN_TOKENS", 2048)


def inkling_nvfp4_attn_mode() -> str:
    """Opt-in SM120 factored attention: off, mixed-precision PV/backward, or all NVFP4."""
    raw = (env_str("HALO_INKLING_NVFP4_ATTN", "off") or "off").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("all", "full", "9of9"):
        return "all"
    return "pv_bwd"


def inkling_nvfp4_attn_min_seq() -> int:
    """Minimum sequence length per row for opt-in NVFP4 attention."""
    return env_positive_int("HALO_INKLING_NVFP4_ATTN_MIN_SEQ", 8192)


def inkling_attn_full_dqdr_min_seq() -> int:
    """Per-row sequence length from which ``HALO_INKLING2_WARPSPEC_DQDR=auto`` routes a full-attention Inkling layer
    to the warp-spec factored ``dQ + dR``; a sliding layer keeps 8192."""
    return env_positive_int("HALO_ATTN_FULL_DQDR_MIN_SEQ", 2048)


def inkling_nvfp4_attn_reuse_max_seq() -> int:
    """Longest sequence that retains NVFP4 forward quantization for backward; zero recomputes."""
    return env_non_negative_int("HALO_INKLING_NVFP4_ATTN_REUSE_MAX_SEQ", 8192)


def inkling_nvfp4_attn_p_sr_mode() -> str:
    """Positive-P stochastic rounding: off, backward only, or forward and backward."""
    raw = (env_str("HALO_INKLING_NVFP4_ATTN_P_SR", "off") or "off").strip().lower()
    if raw not in ("off", "bwd", "all"):
        raise ValueError(f"HALO_INKLING_NVFP4_ATTN_P_SR must be off, bwd, or all, got {raw!r}")
    return raw


def inkling_nvfp4_attn_layer_policy() -> str:
    """Select all, sliding, full, end-excluded, or mixed-precision layers."""
    raw = (env_str("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", "all") or "all").strip().lower()
    if raw not in ("all", "sliding_only", "full_only", "skip_ends", "hybrid_full_pvbwd"):
        raise ValueError(
            "HALO_INKLING_NVFP4_ATTN_LAYER_POLICY must be all, sliding_only, full_only, "
            f"skip_ends, or hybrid_full_pvbwd, got {raw!r}"
        )
    return raw


def inkling_dense_fwd_nvfp4_mode() -> str:
    """Inkling dense attention forward NVFP4 mode: plain (default), rht16, or off."""
    raw = (env_str("HALO_INKLING_DENSE_FWD_NVFP4", "plain") or "plain").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("plain", "direct"):
        return "plain"
    if raw in ("rht16", "rht", "1", "true", "yes", "on"):
        return "rht16"
    raise ValueError(
        f"HALO_INKLING_DENSE_FWD_NVFP4 must be off, plain, or rht16, got {raw!r}"
    )


def inkling_dense_fwd_nvfp4_scope() -> str:
    """Select which Inkling dense projections take forward NVFP4: qkv_interior (default), all, qkv, o, interior,
    core_all, core_qkv, or qkv_skip4."""
    raw = (env_str("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "qkv_interior") or "qkv_interior").strip().lower()
    if raw in ("all", "both"):
        return "all"
    if raw in ("qkv", "o", "interior", "qkv_interior", "core_all", "core_qkv", "qkv_skip4"):
        return raw
    if raw == "o_proj":
        return "o"
    raise ValueError(
        "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE must be all, qkv, o, interior, qkv_interior, core_all, core_qkv, or "
        f"qkv_skip4, got {raw!r}"
    )


def dense_mxfp8_min_tokens() -> int:
    """Minimum token count ``M`` at which native SM120 MXFP8 dense-base GEMMs activate (default ``2048``)."""
    return env_int("HALO_DENSE_MXFP8_MIN_TOKENS", 2048)


def inkling_dense_fwd_nvfp4_min_tokens() -> int:
    """Minimum token count ``M`` at which Inkling dense forward NVFP4 activates (default ``4096``)."""
    return env_positive_int("HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS", 4096)


def inkling_dense_fwd_nvfp4_amax_mode() -> str:
    """Global amax mode for Inkling dense forward NVFP4: exact (2-read, default) or delayed (1-read)."""
    raw = (env_str("HALO_INKLING_DENSE_FWD_NVFP4_AMAX", "exact") or "exact").strip().lower()
    if raw not in ("exact", "delayed"):
        raise ValueError(f"HALO_INKLING_DENSE_FWD_NVFP4_AMAX must be exact or delayed, got {raw!r}")
    return raw


def fused_msg_gate_min_tokens() -> int:
    """Token count from which a Simplex message gate and its RMSNorm run as one kernel (default ``1024``)."""
    return env_positive_int("HALO_FUSED_MSG_GATE_MIN_TOKENS", 1024)


def fused_qkv_post_min_tokens() -> int:
    """Token count from which Inkling fuses the post-QKV clip, norm and short convolution (default ``1024``)."""
    return env_positive_int("HALO_FUSED_QKV_POST_MIN_TOKENS", 1024)


def inkling_short_conv_v2_min_tokens() -> int:
    """Token count from which the Inkling short convolution takes its sliding-window kernel (default ``1024``)."""
    return env_positive_int("HALO_INKLING_SHORT_CONV_V2_MIN_TOKENS", 1024)
