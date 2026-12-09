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
_TRI_STATE_MODE_ALIASES = {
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
_MUSE_LM_HEAD_FWD_LOWP_ALIASES = {
    "0": "off",
    "false": "off",
    "no": "off",
    "none": "off",
    "off": "off",
    "bf16": "off",
    "1": "mxfp8",
    "true": "mxfp8",
    "yes": "mxfp8",
    "on": "mxfp8",
    "auto": "mxfp8",
    "mxfp8": "mxfp8",
    "fp8": "mxfp8",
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


def sm120_dense_lowp_mode() -> str:
    """Uniform SM120 block-scaled quantization mode for eligible frozen dense projections: ``hybrid`` (MXFP8 forward
    and NVFP4 SR backward across all wrapped projections, with optional MXFP8 backward overrides via
    ``HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS``), ``mxfp8``, ``nvfp4``, or ``off``."""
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


def sm120_dense_lowp_mxfp8_bwd_projs() -> frozenset[str]:
    """Comma-separated canonical projection names kept in MXFP8 for backward ``dX`` under ``hybrid`` mode
    (default ``none`` — NVFP4 SR backward on all wrapped projections); list names such as ``o_proj,down_proj`` or
    ``all`` to keep MXFP8 backward on those projections."""
    raw = env_str("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS")
    if not _is_set(raw):
        return frozenset()
    tokens = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not tokens or (len(tokens) == 1 and tokens[0] in _EMPTY_PROJ_LIST_VALUES):
        return frozenset()
    return frozenset(tokens)


def sm120_dense_w6a8_fwd_enabled() -> bool:
    """Use packed SM120 MXFP6-E2M3 forward weights paired with MXFP8 activations (W6A8) for eligible Muse Glimmer
    frozen dense projections when QuACK exposes ``MXFP6_E2M3_PACKED``; ``0`` falls back to MXFP8 forward weights."""
    return env_flag("HALO_SM120_DENSE_W6A8_FWD", default=True)


def sm120_dense_lowp_bwd_sr() -> bool:
    """Unbiased 7-round Philox stochastic rounding for SM120 dense low-precision backward ``dY`` quantization."""
    return env_flag("HALO_SM120_DENSE_LOWP_BWD_SR", default=True)


def sm120_dense_lowp_four_six() -> bool:
    """Adaptive 4/6 block-16 MSE scaling (256 global E4M3 ceiling) for RTNE NVFP4 quantization on ``sm_120``."""
    return env_flag("HALO_SM120_DENSE_LOWP_FOUR_SIX", default=True)


def sm120_dense_lowp_offload_bf16_enabled() -> bool:
    """Offload exclusive (non-tied) frozen BF16 base weight storages to CPU once cached in SM120 block-scaled format."""
    return env_flag("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", default=True)


def sm120_dense_lowp_min_free_gb() -> float:
    """Minimum free GPU memory (decimal GB) preserved after caching a quantized frozen dense base weight."""
    return env_non_negative_float("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", 4.0)


def sm120_dense_lowp_min_params() -> int:
    """Minimum frozen base weight parameter count (``in_features * out_features``) eligible for SM120 low-precision
    caching (default ``27_000_000``); ``0`` disables the weight-size floor."""
    return env_non_negative_int("HALO_SM120_DENSE_LOWP_MIN_PARAMS", 27_000_000)


def sm120_dense_lowp_plain_linear_enabled() -> bool:
    """Wrap eligible unadapted frozen text-decoder ``nn.Linear`` projections for SM120 low-precision execution
    alongside frozen LoRA base weights."""
    return env_flag("HALO_SM120_DENSE_LOWP_PLAIN_LINEAR", default=True)


def sm120_norm_quant_fusion_enabled() -> bool:
    """Emit pre-quantized MXFP8 activations directly from fused centered RMSNorm and share them across sibling
    projections without launching separate MXFP8 input quantizers."""
    return env_flag("HALO_SM120_NORM_QUANT_FUSION", default=True)


def sm120_bwd_amax_fusion_enabled() -> bool:
    """Fold post-BF16 NVFP4 global-amax collection into fused Muse backward producers so downstream SM120 NVFP4
    backward projections skip rescanning ``dY``."""
    return env_flag("HALO_SM120_BWD_AMAX_FUSION", default=True)


def sm120_prefer_fa2_enabled() -> bool:
    """Prefer FlashAttention-2 over FlashAttention-4 by default on ``sm_120`` when ``flash_attn`` is installed and the
    model does not require FlashAttention-4-only features such as learnable attention sinks."""
    return env_flag("HALO_SM120_PREFER_FA2", default=True)


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def muse_chunked_ce_enabled() -> bool:
    return env_flag("HALO_MUSE_CHUNKED_CE", default=True)


def muse_single_pass_lm_head_enabled() -> bool:
    """Compute frozen-head ``dH`` in the same forward chunk loop as Muse Glimmer's chunked CE when the caller
    supplies the exact incoming loss scale, eliminating backward logit recomputation."""
    return env_flag("HALO_MUSE_SINGLE_PASS_LM_HEAD", default=True)


def muse_fused_triton_ce_enabled() -> bool:
    """Fuse Muse Glimmer's logit scaling, softcap, online FP32 cross-entropy, per-row entropy, argmax, and
    in-place ``dRaw`` into one zero-sync Triton kernel."""
    return env_flag("HALO_MUSE_FUSED_TRITON_CE", default=True)


def muse_lm_head_nvfp4_bwd_enabled() -> bool:
    """Use exact target + top-8 split NVFP4 stochastic-rounding backward ``dH`` for frozen Muse Glimmer LM heads on
    SM120, keeping exact target + top-8 row corrections in BF16 (default ``True``; set ``0`` to restore BF16
    LM-head backward)."""
    return env_flag("HALO_MUSE_LM_HEAD_NVFP4_BWD", default=True)


def muse_lm_head_fwd_lowp_mode() -> str:
    """Low-precision forward GEMM mode for frozen BF16 Muse Glimmer LM heads on ``sm_120``: ``mxfp8`` (default,
    unpadded QuACK MXFP8 ``E4M3FN`` + blocked ``UE8M0`` forward logits leaving backward ``dH`` untouched) or ``off``."""
    raw = env_str("HALO_MUSE_LM_HEAD_FWD_LOWP")
    if not _is_set(raw):
        return "mxfp8"
    resolved = _MUSE_LM_HEAD_FWD_LOWP_ALIASES.get(raw.strip().lower())
    if resolved is not None:
        return resolved
    if "HALO_MUSE_LM_HEAD_FWD_LOWP" not in _warned_flags:
        _warned_flags.add("HALO_MUSE_LM_HEAD_FWD_LOWP")
        logger.warning(f"Ignoring HALO_MUSE_LM_HEAD_FWD_LOWP={raw!r} (expected mxfp8 or off); using 'mxfp8'.")
    return "mxfp8"


def muse_loss_chunk_rows() -> int | None:
    """Optional explicit row chunk size for Muse Glimmer's chunked LM-head loss; ``0`` or unset selects the
    automatic dtype- and vocabulary-bounded chunk size."""
    value = env_non_negative_int("HALO_MUSE_LOSS_CHUNK_ROWS", 0)
    return None if value == 0 else value


def muse_vision_cpu_offload_enabled() -> bool:
    return env_flag("HALO_MUSE_VISION_CPU_OFFLOAD", default=True)


def muse_glimmer_pointwise_enabled() -> bool:
    """Whether Muse Glimmer's stock training forward uses the fused pointwise kernels."""
    return env_flag("HALO_MUSE_GLIMMER_POINTWISE", True)


def muse_fused_qk_rope_enabled() -> bool:
    """Run Muse Glimmer Q/K normalization and RoPE on the single-read multi-row fused Q+K Triton kernels
    directly on the BHSD layout (RoPE and NoPE layers, with and without direct COAT FP8 packing)."""
    return env_flag("HALO_MUSE_FUSED_QK_ROPE", default=True)


def muse_direct_coat_enabled() -> bool:
    """Fuse COAT FP8 activation packing into Muse Glimmer forward kernels and consume packed FP8 activations directly
    in their backward kernels without materializing unpacked BF16 tensors in HBM."""
    return env_flag("HALO_MUSE_DIRECT_COAT", default=True)


def muse_mlp_midpass_fusion_enabled() -> bool:
    """Fuse Muse Glimmer elementwise MLP mid-pass (SwiGLU + Direct-COAT FP8 + down_proj MXFP8 + 4-lane Philox4x32-7
    dropout) in forward and fold down_proj LoRA-A Philox4x32-7 dropout into SwiGLU backward recompute."""
    return env_flag("HALO_MUSE_MLP_MIDPASS_FUSION", default=True)


def muse_sigmoid_gate_fuse_oproj_enabled() -> bool:
    """Fuse Muse Glimmer attention sigmoid-gate with o_proj MXFP8 activation quantization and 4-lane Philox4x32-7
    LoRA-A dropout in forward and backward recompute."""
    return env_flag("HALO_MUSE_SIGMOID_GATE_FUSE_OPROJ", default=True)


def muse_1pass_norm_enabled() -> bool:
    """Use single-pass row-cached ``BLOCK_H`` Triton kernels for Muse Glimmer centered RMSNorm forward and backward
    when ``width <= 8192`` instead of the 128-column strip loop."""
    return env_flag("HALO_MUSE_1PASS_NORM", default=True)


def muse_persistent_bwd_amax_enabled() -> bool:
    """Opt-in persistent ``2 * num_sms`` grid-stride backward amax kernels (one relaxed ``atomic_max`` per CTA at exit)
    for Muse Glimmer backward NVFP4 amax producers; default ``0`` launches one CTA per row or tile."""
    return env_flag("HALO_MUSE_PERSISTENT_BWD_AMAX", default=False)


def muse_residual_add_norm_enabled() -> bool:
    """Fuse bit-exact ``residual + norm_out.to(dtype)`` into Muse Glimmer ``post_attention_layernorm`` and
    ``post_feedforward_layernorm`` inside the decoder layer."""
    return env_flag("HALO_MUSE_RESIDUAL_ADD_NORM", default=True)


def muse_bwd_residual_add_norm_enabled() -> bool:
    """Fuse bit-exact residual gradient addition into Muse Glimmer ``input_layernorm`` and
    ``pre_feedforward_layernorm`` centered RMSNorm backward kernels."""
    return env_flag("HALO_MUSE_BWD_RESIDUAL_ADD_NORM", default=True)


def muse_pack_kv_base_enabled() -> bool:
    """Pack frozen ``k_proj`` and ``v_proj`` base weights into one shared ``[Dk + Dv, H]`` storage for a single
    combined forward and backward base GEMM with independent LoRA branches."""
    return env_flag("HALO_MUSE_PACK_KV_BASE", default=True)


def muse_lorafusion_bwd_enabled() -> bool:
    """Fuse LoRA backward ``dH = scaling * (dY @ W_B)`` and ``dW_B = scaling * (dY^T @ h)`` into a single-read
    wide-``dY`` Triton kernel with register-fused scaling."""
    return env_flag("HALO_MUSE_LORAFUSION_BWD", default=True)


def muse_lorafusion_bwd_min_dy_bytes() -> int:
    """Minimum ``dY`` byte footprint (``n_rows * n_out * itemsize``) required before LoRA backward ``dH + dB``
    uses the single-read wide-``dY`` Triton kernel instead of L2-resident cuBLAS (default ``64_000_000``,
    64 MB); ``0`` disables the L2 residency gate."""
    return env_non_negative_int("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", 64_000_000)


def muse_grouped_philox_fanin_enabled() -> bool:
    """Group sibling Muse projections sharing an input into one backward Philox ``dX`` + base fan-in accumulation
    kernel per sibling group."""
    return env_flag("HALO_MUSE_GROUPED_PHILOX_FANIN", default=True)


def muse_stream_wt_pcie_mode() -> str:
    """Two-slot async PCIe streaming policy for frozen SM120 backward ``W^T`` weights: ``auto`` (activates only when
    VRAM pressure forces activation checkpointing or exceeds budget), ``on`` (always stream), or ``off``."""
    raw = env_str("HALO_MUSE_STREAM_WT_PCIE")
    if not _is_set(raw):
        return "auto"
    resolved = _TRI_STATE_MODE_ALIASES.get(raw.strip().lower())
    if resolved is not None:
        return resolved
    if "HALO_MUSE_STREAM_WT_PCIE" not in _warned_flags:
        _warned_flags.add("HALO_MUSE_STREAM_WT_PCIE")
        logger.warning(f"Ignoring HALO_MUSE_STREAM_WT_PCIE={raw!r} (expected auto, on, or off); using 'auto'.")
    return "auto"


def muse_stream_wt_min_host_free_gb() -> float:
    """Minimum host ``MemAvailable`` headroom (decimal GB) preserved above pinned ``W^T`` host slabs before
    activating PCIe ``W^T`` streaming (default ``12.0``); ``0`` disables the pre-pin host memory check."""
    return env_non_negative_float("HALO_MUSE_STREAM_WT_MIN_HOST_FREE_GB", 12.0)


def muse_stream_wt_auto_min_ckpt() -> int:
    """Minimum Step-2 checkpointed layer count required before ``HALO_MUSE_STREAM_WT_PCIE=auto`` activates
    pinned-host ``W^T`` streaming (default ``12``); ``1`` activates on any checkpointed layer."""
    return env_positive_int("HALO_MUSE_STREAM_WT_AUTO_MIN_CKPT", 12)


def gradient_checkpointing_plan_auto() -> bool:
    """Implicit activation of the gradient-checkpointing planner on eligible CUDA SFT runs with
    ``gradient_checkpointing: true`` and no explicit ``every_n_layers``; ``0`` requires ``gradient_checkpointing_plan: auto``."""
    return env_flag("HALO_GRADIENT_CHECKPOINTING_PLAN", default=True)


def gradient_checkpointing_step3_refine() -> bool:
    """Whether the checkpointing planner runs closed-loop Step-3 refinement from measured allocated peak with an
    independent reserved-peak safety veto."""
    return env_flag("HALO_GRADIENT_CHECKPOINTING_STEP3_REFINE", default=True)


def single_gpu_budget_fraction() -> float | None:
    """Optional override for the single-GPU non-EP safe reserved-memory ceiling fraction (strictly inside
    ``(0.0, 0.98]``); unset uses the planner's built-in default."""
    raw = env_str("HALO_SINGLE_GPU_BUDGET_FRACTION")
    if not _is_set(raw):
        return None
    try:
        value = float(raw)
    except ValueError:
        if "HALO_SINGLE_GPU_BUDGET_FRACTION" not in _warned_flags:
            _warned_flags.add("HALO_SINGLE_GPU_BUDGET_FRACTION")
            logger.warning(
                f"Ignoring invalid HALO_SINGLE_GPU_BUDGET_FRACTION={raw!r} (expected a float in (0.0, 0.98]); "
                "using default."
            )
        return None
    if not (0.0 < value <= 0.98):
        if "HALO_SINGLE_GPU_BUDGET_FRACTION" not in _warned_flags:
            _warned_flags.add("HALO_SINGLE_GPU_BUDGET_FRACTION")
            logger.warning(
                f"Ignoring out-of-range HALO_SINGLE_GPU_BUDGET_FRACTION={raw!r} (expected a float in (0.0, 0.98]); "
                "using default."
            )
        return None
    return value


def coat_actcomp_mode() -> str:
    """Dynamic per-group FP8 saved-activation compression policy: ``auto`` (activates only when uncompressed
    training would require activation checkpointing or exceed the VRAM budget), ``on``, or ``off``."""
    raw = env_str("HALO_COAT_ACTCOMP")
    if not _is_set(raw):
        return "auto"
    resolved = _TRI_STATE_MODE_ALIASES.get(raw.strip().lower())
    if resolved is not None:
        return resolved
    if "HALO_COAT_ACTCOMP" not in _warned_flags:
        _warned_flags.add("HALO_COAT_ACTCOMP")
        logger.warning(f"Ignoring HALO_COAT_ACTCOMP={raw!r} (expected auto, on, or off); using 'auto'.")
    return "auto"


def coat_sibling_dedup_enabled() -> bool:
    """Memoize COAT FP8 packed activations across sibling projections sharing the same live autograd activation."""
    return env_flag("HALO_COAT_SIBLING_DEDUP", default=True)


def coat_lazy_norm_enabled() -> bool:
    """Replace redundant COAT packs of centered RMSNorm outputs with zero-byte references to the upstream COAT norm
    input, deduplicate shared COAT backward unpacks, and share pack-cache entries with direct-COAT producers."""
    return env_flag("HALO_COAT_LAZY_NORM", default=True)


def lora_multibranch_dropout_enabled() -> bool:
    """Opt-in multi-branch Philox4x32-7 LoRA dropout across sibling projections sharing one input (e.g. QKV and
    gate/up) in forward and direct-unpack backward (default off)."""
    return env_flag("HALO_LORA_MULTIBRANCH_DROPOUT", default=False)


def cuda_graph_sft_enabled() -> bool:
    """Static-shape CUDA Graph capture and replay on eligible single-GPU SFT runs."""
    return env_flag("HALO_CUDA_GRAPH_SFT", default=True)


def fullstep_cuda_graph_enabled() -> bool:
    """Single-launch full-step CUDA mega-graph capture (forward, backward, clip, and optimizer step) at ga=1."""
    return env_flag("HALO_CUDA_GRAPH_FULLSTEP", default=True)


def deferred_metric_logging_enabled() -> bool:
    """1-step deferred pinned async D2H scalar logging for single-GPU CUDA Graph SFT windows."""
    return env_flag("HALO_DEFERRED_METRIC_LOGGING", default=True)


def cuda_graph_min_free_gb() -> float:
    """Minimum free GPU memory (decimal GB) required before capturing a CUDA Graph pool; ``0`` disables the pre-check."""
    return env_non_negative_float("HALO_CUDA_GRAPH_MIN_FREE_GB", 1.5)


def fused_lora_dropout_enabled() -> bool:
    """Stateless Philox4x32-7 LoRA dropout with capture-safe device seed counters and ``RecomputeScope`` checkpoint
    replay (zero saved dropout masks; enables CUDA Graph capture on checkpointed LoRA layers)."""
    return env_flag("HALO_FUSED_LORA_DROPOUT", default=True)


def skip_checkpoint_down_proj_recompute() -> bool:
    """Split fused SwiGLU+``down_proj`` output contractions across a zero-save autograd boundary so non-reentrant
    activation checkpointing halts before dead final ``down_proj`` GEMMs during backward replay."""
    return env_flag("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", default=True)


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
