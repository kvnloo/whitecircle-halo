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
_EMPTY_PROJ_LIST_VALUES = frozenset({"0", "false", "no", "none", "off"})

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60
_SM120_DENSE_LOWP_ALIASES = {
    "0": "off",
    "false": "off",
    "off": "off",
    "no": "off",
    "none": "off",
    "1": "hybrid",
    "true": "hybrid",
    "auto": "hybrid",
    "hybrid": "hybrid",
    "mxfp8_nvfp4": "hybrid",
    "w8a8_w4a4": "hybrid",
    "mxfp8": "mxfp8",
    "w8a8": "mxfp8",
    "fp8": "mxfp8",
    "nvfp4": "nvfp4",
    "w4a4": "nvfp4",
    "fp4": "nvfp4",
}
_COAT_ACTCOMP_ALIASES = {
    "auto": "auto",
    "1": "on",
    "true": "on",
    "yes": "on",
    "on": "on",
    "0": "off",
    "false": "off",
    "no": "off",
    "off": "off",
    "none": "off",
}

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


def env_non_negative_float(name: str, default: float) -> float:
    """Float env var that must be >= 0; a negative warns and falls back."""
    value = env_float(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def gradient_checkpointing_plan_auto() -> bool:
    """Implicit activation of the gradient-checkpointing planner on eligible CUDA SFT runs with
    ``gradient_checkpointing: true`` and no explicit ``every_n_layers``; ``0`` requires ``gradient_checkpointing_plan: auto``."""
    return env_flag("HALO_GRADIENT_CHECKPOINTING_PLAN", default=True)


def skip_checkpoint_attention_recompute() -> bool:
    """Whether the checkpointing planner can spend spare memory on exact SDPA outputs."""
    name = "HALO_SKIP_CKPT_ATTN_RECOMPUTE"
    value = env_str(name, "auto").strip().lower()
    return value == "auto" or env_flag(name, default=True)


def qwen3_fused_ops_enabled() -> bool:
    """Fused Triton RMSNorm, Residual-Add+RMSNorm, QK/QKV-Norm+RoPE, and SwiGLU+down_proj on dense Qwen3 layers."""
    return env_flag("HALO_QWEN3_FUSED_OPS", default=True)


def qwen3_fused_weights_enabled() -> bool:
    """Cached packed frozen base weights (QKV, Gate+Up) with stacked LoRA-A GEMMs on dense Qwen3 layers."""
    return env_flag("HALO_QWEN3_FUSED_WEIGHTS", default=True)


def qwen3_fused_lora_dropout_enabled() -> bool:
    """Fused Triton Philox-dropout and grouped LoRA kernels (zero intermediate copies/adds/splitK) on dense layers."""
    return env_flag("HALO_QWEN3_FUSED_LORA_DROPOUT", default=True)


def qwen3_lorafusion_bwd_enabled() -> bool:
    """128-bit vectorized single-read wide-dY ``dH/dB`` fusion, aligned ``dA/dX`` with ``BLOCK_C=32`` split reduction,
    and 128-bit Philox-dropout LoRA backward vectorization on dense layers."""
    return env_flag("HALO_QWEN3_LORAFUSION_BWD", default=True)


def lora_retain_dropped_operands_enabled() -> bool:
    """Retain forward LoRA-A dropped operands for backward ``dW_A`` on frozen, uncompressed layers up to 8192 rows."""
    return env_flag("HALO_LORA_RETAIN_DROPPED_OPERANDS", default=True)


def sm120_fused_nvfp4_amax_enabled() -> bool:
    """Fused single-kernel ``abs().max() -> per_tensor_scale`` and SR seed advance for ``sm_120`` NVFP4 quantization."""
    return env_flag("HALO_SM120_FUSED_NVFP4_AMAX", default=True)


def sm120_nvfp4_philox4x_ldg128_enabled() -> bool:
    """Vectorized 128-bit ``LDG.E.128`` global-absmax/NVFP4 quantization and 7-round ``Philox4_32_7`` ``tl.rand4x``
    stochastic rounding in ``sm_120`` dense low-precision kernels."""
    return env_flag("HALO_SM120_NVFP4_PHILOX4X_LDG128", default=True)


def sm120_swiglu_bwd_amax_enabled() -> bool:
    """Collect per-CTA post-BF16 ``dY`` amax partials in packed SwiGLU backward and reduce them at the downstream
    ``sm_120`` NVFP4 gate/up ``dX`` scale/seed point instead of rereading the full ``dY`` tensor."""
    return env_flag("HALO_SM120_SWIGLU_BWD_AMAX", default=True)


def sm120_dense_lowp_mode() -> str:
    """Native SM120 block-scaled quantization mode for frozen dense LoRA base projections: ``hybrid``
    (MXFP8 W8A8 forward + NVFP4 W4A4 stochastic-rounded backward), ``mxfp8`` (W8A8 both ways), ``nvfp4``
    (W4A4 both ways), or ``off``."""
    raw = env_str("HALO_SM120_DENSE_LOWP")
    if not _is_set(raw):
        return "hybrid"
    resolved = _SM120_DENSE_LOWP_ALIASES.get(raw.strip().lower())
    if resolved is not None:
        return resolved
    if "HALO_SM120_DENSE_LOWP" not in _warned_flags:
        _warned_flags.add("HALO_SM120_DENSE_LOWP")
        logger.warning(
            f"Ignoring HALO_SM120_DENSE_LOWP={raw!r} (expected hybrid, mxfp8, nvfp4, or off); using 'hybrid'."
        )
    return "hybrid"


def sm120_dense_lowp_bwd_sr() -> bool:
    """Unbiased Philox stochastic rounding for SM120 dense low-precision backward ``dY`` quantization."""
    return env_flag("HALO_SM120_DENSE_LOWP_BWD_SR", default=True)


def sm120_dense_lowp_four_six() -> bool:
    """Adaptive 4/6 block-16 MSE scaling (256 global E4M3 ceiling) for RTNE NVFP4 quantization on ``sm_120``."""
    return env_flag("HALO_SM120_DENSE_LOWP_FOUR_SIX", default=True)


def sm120_dense_nvfp4_bwd_max_tokens() -> int:
    """Maximum flattened token rows ``M`` using NVFP4 backward in ``hybrid`` mode; ``0`` or negative is unlimited."""
    return max(0, env_int("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", 32768))


def sm120_dense_nvfp4_bwd_cap_projs() -> frozenset[str]:
    """Canonical projection names switching to MXFP8 backward above the NVFP4 token cap; ``all`` selects every projection."""
    raw = env_str("HALO_SM120_DENSE_NVFP4_BWD_CAP_PROJS", "down_proj,o_proj") or "down_proj,o_proj"
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


def zero_sync_ce_mxfp8_lm_head_enabled() -> bool:
    """Opt-in ``SWIZZLE_32_4_4`` MXFP8 W8A16 ``lm_head`` weight cache for zero-sync CE on ``sm_120``.

    Off by default so ``lm_head`` uses the exact device-predicated Triton BF16 path with zero CE drift.
    """
    return env_flag("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", default=False)


def lm_head_bf16_fwd_mxfp8_bwd_enabled() -> bool:
    """Keep frozen ``lm_head`` forward logits in exact BF16 cuBLAS while running backward ``dHidden``
    (``dLogits @ W``) through fused CE-to-MXFP8 quantization and ``sm_120`` QuACK MXFP8 Tensor Cores."""
    return env_flag("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", default=True)


def lm_head_bf16_fwd_mxfp8_bwd_min_tokens() -> int:
    """Minimum flattened token rows for MXFP8 hidden gradients on a frozen ``lm_head``; below it use BF16."""
    return env_non_negative_int("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MIN_TOKENS", 2048)


def lm_head_bf16_fwd_mxfp8_bwd_max_tokens() -> int:
    """Maximum flattened token rows for MXFP8 hidden gradients on a frozen ``lm_head``; ``0`` leaves it uncapped."""
    return env_non_negative_int("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MAX_TOKENS", 8192)


def sm120_dense_lowp_offload_bf16_enabled() -> bool:
    """Offload exclusive (non-tied) frozen BF16 base weight storages to CPU once cached in SM120 block-scaled format."""
    return env_flag("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", default=True)


def sm120_dense_lowp_min_free_gb() -> float:
    """Minimum free GPU memory (decimal GB) preserved after caching a quantized frozen dense base weight."""
    return env_non_negative_float("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", 8.0)


def sm120_dense_lowp_min_rows() -> int:
    """Minimum 2-D activation row count ``M`` dispatched to SM120 block-scaled dense Tensor Cores."""
    return env_non_negative_int("HALO_SM120_DENSE_LOWP_MIN_ROWS", 128)


def sm120_dense_lowp_skip_edge_layers() -> int:
    """Leading and trailing decoder layer count kept on exact BF16 cuBLAS instead of SM120 low-precision
    (``0`` quantizes all layers by default; ``1`` keeps layer 0 and the final layer in BF16 when interior layers exist)."""
    return env_non_negative_int("HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS", 0)


def sm120_dense_lowp_down_min_tokens() -> int:
    """Minimum flattened token rows for SM120 low-precision ``down_proj`` forward; ``0`` uses the general floor."""
    return env_non_negative_int("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", 2048)


def sm120_dense_lowp_fwd_exclude_projs() -> frozenset[str]:
    """Comma-separated canonical projection names (e.g. ``down_proj,o_proj``) excluded from SM120 low-precision forward
    GEMMs while keeping unbiased SR backward ``dX`` on SM120 Tensor Cores; unset or ``none``/``off``/``0`` excludes none."""
    raw = env_str("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS")
    if not _is_set(raw):
        return frozenset()
    tokens = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not tokens or (len(tokens) == 1 and tokens[0] in _EMPTY_PROJ_LIST_VALUES):
        return frozenset()
    return frozenset(tokens)


def coat_actcomp_mode() -> str:
    """Dynamic per-group FP8 saved-activation compression policy: ``auto`` (activates only when uncompressed
    training would require activation checkpointing or exceed the VRAM budget), ``on``, or ``off``."""
    raw = env_str("HALO_COAT_ACTCOMP")
    if not _is_set(raw):
        return "auto"
    resolved = _COAT_ACTCOMP_ALIASES.get(raw.strip().lower())
    if resolved is not None:
        return resolved
    if "HALO_COAT_ACTCOMP" not in _warned_flags:
        _warned_flags.add("HALO_COAT_ACTCOMP")
        logger.warning(f"Ignoring HALO_COAT_ACTCOMP={raw!r} (expected auto, on, or off); using 'auto'.")
    return "auto"


def direct_fp8_swiglu_bwd_enabled() -> bool:
    """Consume COAT-packed FP8 ``gate_up`` activations directly in packed SwiGLU backward instead of materializing an
    unpacked BF16 copy in HBM."""
    return env_flag("HALO_DIRECT_FP8_SWIGLU_BWD", default=True)


def fullstep_cuda_graph_enabled() -> bool:
    """Whether single-GPU SFT captures one end-to-end full-step CUDA mega-graph including grad-norm and optimizer."""
    return env_flag("HALO_FULLSTEP_CUDA_GRAPH", default=True)


def deferred_metric_logging_enabled() -> bool:
    """Whether single-GPU scalar loss/metric reads defer by one step via pinned async D2H copies."""
    return env_flag("HALO_DEFERRED_METRIC_LOGGING", default=True)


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
