"""Blackwell ``sm_120`` (``sm_100+``) persistent W4A16/W8A16 and Quartet II native W4A4/W8A8 grouped GEMMs.

Serves :class:`~halo.kernels.lowp.frozen_bank.FrozenExpertBank` with bit-exact Triton W4A16/W8A16 and native
``quack`` ``MmaMXF4NVF4Op`` / ``MmaMXF8Op`` Tensor Cores (``4/6`` + EDEN fwd, E4M3-ceil Philox SR / MS-EDEN bwd,
optional 16x16 Bent-Sign RHT, and model-agnostic entry/exit boundary-layer protection).
"""

from __future__ import annotations

import functools
import logging
import math
import os
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import (
    env_flag,
    env_float,
    env_int,
    env_non_negative_int,
    env_str,
    moe_fused_glu_fwd_epilogue_enabled,
    moe_ragged_tail_tile_enabled,
)
from halo.kernels.jit_cache import cached_free_vram_bytes, ensure_persistent_jit_cache_env, load_or_compile_cute_dsl
from halo.kernels.lowp.dequant_triton import _e2m1
from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.log import warn_once

ensure_persistent_jit_cache_env()

try:
    import quack.cache as _quack_cache
    import quack.gemm as _quack_gemm
    from quack.blockscaled.operand import (
        MXFP8_E4M3 as _QUACK_MXFP8_E4M3,
    )
    from quack.blockscaled.operand import (
        NVFP4 as _QUACK_NVFP4,
    )
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig as _quack_pack_scale_2d_to_blocked_contig

    if not _quack_cache.CACHE_DIR and os.environ.get("QUACK_CACHE_DIR"):
        _quack_cache.CACHE_DIR = os.environ["QUACK_CACHE_DIR"]
    _HAS_QUACK_BLOCKSCALED = True
except Exception:
    _quack_cache = None
    _quack_gemm = None
    _QUACK_MXFP8_E4M3 = None
    _QUACK_NVFP4 = None
    _quack_pack_scale_2d_to_blocked_contig = None
    _HAS_QUACK_BLOCKSCALED = False

try:
    import cuda.bindings.driver as _cuda_driver
    import cutlass
    import cutlass.cute as cute
    import quack.utils as _quack_utils
    from cutlass import BFloat16, Boolean, Float16, Float32, Int32, Int64, Uint32, const_expr
    from cutlass.cute.runtime import make_ptr
    from cutlass.utils import SmemAllocator as _CuteSmemAllocator
    from quack.compile_utils import make_fake_stream as _quack_make_fake_stream
    from quack.compile_utils import make_fake_tensor as _quack_fake_tensor
    from quack.cute_dsl_utils import get_max_active_clusters as _quack_get_max_active_clusters
    from quack.cute_dsl_utils import mlir_namedtuple
    from quack.epilogue.mixin import ComposableEpiMixin
    from quack.epilogue.ops import ColVecLoad, ColVecReduce, EpiOp, Scalar
    from quack.gemm_sm120 import GemmSm120
    from quack.gemm_tvm_ffi_utils import (
        compile_gemm_kernel as _quack_compile_gemm_kernel,
    )
    from quack.gemm_tvm_ffi_utils import (
        make_fake_gemm_tensors as _quack_make_fake_gemm_tensors,
    )
    from quack.gemm_tvm_ffi_utils import (
        make_fake_scheduler_args as _quack_make_fake_scheduler_args,
    )
    from quack.gemm_tvm_ffi_utils import (
        make_fake_sf_tensor as _quack_make_fake_sf_tensor,
    )
    from quack.gemm_tvm_ffi_utils import (
        make_fake_varlen_args as _quack_make_fake_varlen_args,
    )
    from quack.gemm_tvm_ffi_utils import (
        make_scheduler_args as _quack_make_scheduler_args,
    )
    from quack.gemm_tvm_ffi_utils import (
        make_varlen_args as _quack_make_varlen_args,
    )
    from quack.gemm_tvm_ffi_utils import (
        scalar_arg as _quack_scalar_arg,
    )
    from quack.rounding import RoundingMode

    _HAS_QUACK_SM120_EPI = True
except Exception:
    _HAS_QUACK_SM120_EPI = False


try:
    from quack.epilogue.ops import EpiSmemBytes as _QuackEpiSmemBytes
    from quack.sm90_utils import partition_for_epilogue as _quack_partition_for_epilogue

    _HAS_QUACK_SM120_GLU_EPI = True
except Exception:
    _QuackEpiSmemBytes = None
    _quack_partition_for_epilogue = None
    _HAS_QUACK_SM120_GLU_EPI = False

logger = logging.getLogger(__name__)

_BLOCK_ALIGN = 64
_W4A4_OUT_ALIGN = 128
_W4A4_IN_ALIGN = 64
_W8A8_ALIGN = 128
_SONICMOE_FFN_MIN_M = 8192
_SONICMOE_SERIALIZE_ONCE_MIN_M = 32768
_ALGEBRAIC_DW_AUTO_MIN_M = 8192
_MXFP8_W8A8_DOWN_AUTO_MIN_M = 16384
_GLU_FWD_HW_TANH_MIN_M = 16384
_GLU_SAVE_NONE = 0
_GLU_SAVE_BF16 = 1
_GLU_SAVE_FP8 = 2
_GLU_EPI_STAGE_WORDS = 64 * 64

# Weakref-finalized per-bank caches keyed by id(bank.data) so frozen dataclasses stay immutable.
_w4a4_fwd_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_w4a4_rht_fwd_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = {}
_w4a4_bwd_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = {}
_nvfp4_to_w8a8_fwd_cache: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {}
_w8a8_fwd_cache: dict[int, torch.Tensor] = {}
_w8a8_bwd_cache: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {}
_w4a4_weighted_amax_cache: dict[tuple[bool, bool], object] = {}
_w4a4_scatter_cache: dict[tuple[bool, bool, bool], object] = {}
_w4a4_ragged_gemm_cache: dict[bool, object] = {}
_w4a4_gather_cute_cache: dict[tuple[int, int, bool, bool, bool], object] = {}
_w4a4_glu_fwd_cute_cache: dict[tuple[int, int, bool, bool, int, bool, bool, bool], object] = {}
_w4a4_glu_bwd_cute_cache: dict[tuple[int, int, bool, bool, bool, bool, bool], object] = {}
_bank_layer_position: dict[int, tuple[int, int]] = {}
_sr_seed_counters: dict[int, torch.Tensor] = {}
_w4a4_glu_interleaved_fwd_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_w4a4_glu_fwd_ragged_cache: dict[tuple, object] = {}
_glu_epi_compile_failures: set[tuple] = set()


def register_frozen_banks_order(banks) -> None:
    """Record each bank's ``(layer_idx, total_layers)`` among same-format/shape banks in model load order.

    Called once from :func:`halo.kernels.lowp.frozen_bank.warm_fused_dequant_kernels` after model placement on CUDA so
    model-agnostic boundary-layer protection knows entry/exit layers before Step 1 forward without hardcoding depth.
    """
    groups: dict[tuple[str, int, int], list[torch.Tensor]] = {}
    for bank in banks:
        key = (bank.quant_format, bank.out_features, bank.in_features)
        groups.setdefault(key, []).append(bank.data)
    for tensors in groups.values():
        total = len(tensors)
        for idx, data in enumerate(tensors):
            tid = id(data)
            _bank_layer_position[tid] = (idx, total)
            weakref.finalize(data, _bank_layer_position.pop, tid, None)


def _exact_boundary_layers() -> int:
    """Number of entry + exit physical NVFP4 layers kept on bit-exact W4A16 forward (0 disables)."""
    return env_non_negative_int("HALO_NVFP4_EXACT_BOUNDARY_LAYERS", 0)


def _is_boundary_exact_bank(w_data: torch.Tensor) -> bool:
    """Whether ``w_data`` belongs to the first or last ``boundary`` physical layers of a deep NVFP4 stack."""
    boundary = _exact_boundary_layers()
    if boundary <= 0:
        return False
    pos = _bank_layer_position.get(id(w_data))
    if pos is None:
        return False
    idx, total = pos
    if total < 2 * boundary + 2:
        return False
    return idx < boundary or idx >= total - boundary


@functools.lru_cache(maxsize=8)
def _device_sm_info(device_index: int) -> tuple[int, int, int]:
    """Cached ``(major, minor, sm_count)`` for CUDA ``device_index``."""
    props = torch.cuda.get_device_properties(device_index)
    return props.major, props.minor, props.multi_processor_count


def _has_quack_blockscaled() -> bool:
    """Whether ``quack`` blockscaled NVFP4/MXFP8 ``gemm`` is importable."""
    return _HAS_QUACK_BLOCKSCALED


def is_blackwell_cuda_device(device: torch.device | int | None = None) -> bool:
    """Whether ``device`` (or current CUDA device) is Blackwell (``sm_100+`` / ``sm_120``)."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    elif device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        return False
    major, _, _ = _device_sm_info(idx)
    return major >= 10


def _w4a4_mode() -> str:
    raw = (env_str("HALO_NVFP4_W4A4") or env_str("HALO_SM120_W4A4") or "full").strip().lower()
    if raw in ("0", "false", "off", "no", "none"):
        return "off"
    if raw in ("1", "true", "full", "both", "quartet", "quartet2"):
        return "full"
    if raw in ("fwd", "fwd_only", "forward"):
        return "fwd"
    if raw in ("bwd", "bwd_only", "backward"):
        return "bwd"
    if raw in ("down_bwd", "down"):
        return "down_bwd"
    if raw in ("gate_up_bwd", "gate_up_fwd", "gate_up"):
        return "gate_up_bwd"
    if raw in ("w8a8_gate_up", "w8a8_gu", "hybrid"):
        return "w8a8_gate_up"
    return "off"


def _four_over_six_enabled() -> bool:
    """Whether Quartet II Four-over-Six (``4/6``) adaptive MSE block scaling is enabled."""
    return env_flag("HALO_NVFP4_FOUR_OVER_SIX", True)


def _fwd_scale_mode() -> int:
    """Forward 4/6 post-scale mode: ``0`` = pure 4/6, ``1`` = L2-norm ``sqrt(yy/qq)`` (default), ``2`` = EDEN ``yy/yq``."""
    raw = env_str("HALO_NVFP4_FWD_SCALE_MODE")
    if raw is not None and raw.strip():
        val = raw.strip().lower()
        if val in ("0", "off", "false", "no", "none", "pure"):
            return 0
        if val in ("eden", "yy_yq", "2"):
            return 2
        if val in ("norm", "l2", "sqrt", "1"):
            return 1
        return 1
    return 2 if env_flag("HALO_NVFP4_FWD_EDEN", False) else 1


def _sonicmoe_epilogue_enabled() -> bool:
    """Whether SonicMoE fused SoftcappedSwiGLU -> 4/6 NVFP4 down_proj epilogue is enabled."""
    return env_flag("HALO_SONICMOE_EPILOGUE", True)


def sonicmoe_fp8_gu_min_m() -> int:
    """Row threshold ``M`` above which SonicMoE saves block-64 FP8 ``gate_up`` instead of BF16 (0 disables)."""
    return env_non_negative_int("HALO_SONICMOE_FP8_GU_MIN_M", 49152)


def moe_algebraic_dw_enabled(total_m: int) -> bool:
    """Whether algebraic router-weight gradient ``dw = <d_mid_unscaled, A>`` is active for ``total_m`` sorted rows."""
    raw = (env_str("HALO_MOE_ALGEBRAIC_DW") or "auto").strip().lower()
    if raw in ("0", "false", "off", "no", "none"):
        return False
    if raw in ("1", "true", "on", "yes", "rkloop"):
        return total_m > 0
    if raw == "auto":
        return total_m >= _ALGEBRAIC_DW_AUTO_MIN_M
    try:
        min_m = int(raw)
    except ValueError:
        return total_m >= _ALGEBRAIC_DW_AUTO_MIN_M
    return min_m > 0 and total_m >= min_m


def moe_fused_wabs_enabled(device: torch.device | int | None = None) -> bool:
    """Whether ``down^T`` NVFP4 GEMM fuses ``|w * bf16(d_mid)|`` max into its SM120 register epilogue."""
    if not _HAS_QUACK_SM120_EPI:
        return False
    raw = (env_str("HALO_MOE_FUSED_WABS") or "auto").strip().lower()
    if raw in ("0", "false", "off", "no", "none"):
        return False
    if not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    elif device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        return False
    major, _, _ = _device_sm_info(idx)
    return major == 12


def _is_sm120_cuda_device(device: torch.device | int | None = None) -> bool:
    """Whether ``device`` is an ``sm_120`` CUDA device with ``quack`` SM120 epilogue support."""
    if not _HAS_QUACK_SM120_EPI or not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    elif device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        return False
    major, _, _ = _device_sm_info(idx)
    return major == 12


def moe_scatter_epilogue_mode() -> str:
    """Mode of the direct 8-way ``REDG.E.ADD.BF16x2`` MoE scatter-add epilogue: ``off``, ``bwd``, ``both`` or
    ``auto``, which never takes it because its BF16 atomic adds land in a run-dependent order."""
    raw = (env_str("HALO_MOE_SCATTER_EPILOGUE") or "auto").strip().lower()
    if raw in ("0", "false", "off", "no", "none"):
        return "off"
    if raw in ("bwd", "backward"):
        return "bwd"
    if raw in ("1", "true", "on", "yes", "both", "all"):
        return "both"
    return "auto"


def moe_scatter_epilogue_fwd_enabled(device: torch.device | int | None, total_m: int) -> bool:
    """Whether ``down_proj`` forward fuses weighted 8-way BF16x2 scatter-add into its SM120 epilogue."""
    mode = moe_scatter_epilogue_mode()
    if mode != "both" or total_m <= 0:
        return False
    return _is_sm120_cuda_device(device)


def moe_scatter_epilogue_bwd_enabled(device: torch.device | int | None = None) -> bool:
    """Whether ``gate_up^T`` backward fuses unweighted 8-way BF16x2 scatter-add into its SM120 epilogue."""
    if moe_scatter_epilogue_mode() not in ("bwd", "both"):
        return False
    return _is_sm120_cuda_device(device)


def can_use_sm120_algebraic_dw(
    tokens: torch.Tensor,
    offs: torch.Tensor | None,
    gate_up_bank,
    down_bank,
    total_m: int,
) -> bool:
    """Whether ``_FrozenBankSonicMoEFFN`` can safely omit saving ``expert_out`` and compute ``dw = <d_mid, A>``."""
    if not moe_algebraic_dw_enabled(total_m) or not _sonicmoe_epilogue_enabled() or offs is None:
        return False
    if gate_up_bank.quant_format != down_bank.quant_format:
        return False
    if gate_up_bank.quant_format == "mxfp8":
        if not moe_mxfp8_bwd_nvfp4_enabled(total_m, gate_up_bank.data, down_bank.data):
            return False
    elif gate_up_bank.quant_format != "nvfp4":
        return False
    if gate_up_bank.out_features % 128 != 0 or gate_up_bank.out_features != 2 * down_bank.in_features:
        return False
    if not supports_sm120_w4a4_bwd(
        tokens,
        offs,
        down_bank.quant_format,
        down_bank.out_features,
        down_bank.in_features,
        total_m=total_m,
        w_data=down_bank.data,
    ):
        return False
    if not supports_sm120_w4a4_bwd(
        tokens,
        offs,
        gate_up_bank.quant_format,
        gate_up_bank.out_features,
        gate_up_bank.in_features,
        total_m=total_m,
        w_data=gate_up_bank.data,
    ):
        return False
    return get_or_build_w4a4_bwd_cache(down_bank) is not None and get_or_build_w4a4_bwd_cache(gate_up_bank) is not None


def _rht_mode() -> str:
    """In-register 16x16 Bent-Sign RHT mode for W4A4 forward: ``off`` (default), ``down``, or ``both``."""
    raw = (env_str("HALO_NVFP4_RHT") or "off").strip().lower()
    if raw in ("down", "down_proj"):
        return "down"
    if raw in ("both", "all", "1", "true"):
        return "both"
    return "off"


def _use_rht_for_proj(out_features: int, in_features: int, has_a_idx: bool) -> bool:
    mode = _rht_mode()
    if mode == "off":
        return False
    if mode == "both":
        return True
    return not _is_gate_up_proj(out_features, in_features, has_a_idx)


def _bwd_use_ms_eden() -> bool:
    """Whether W4A4 backward uses MS-EDEN E4M3-SR (``ms_eden``) instead of exact unclipped Philox SR (``philox_sr``)."""
    raw = (env_str("HALO_NVFP4_BWD_MODE") or "philox_sr").strip().lower()
    return raw in ("ms_eden", "mseden", "eden")


def _mxfp8_w8a8_enabled() -> bool:
    return env_flag("HALO_MXFP8_W8A8", True)


def moe_mxfp8_bwd_nvfp4_mode() -> str:
    """Return normalized ``HALO_MOE_MXFP8_BWD_NVFP4`` mode (``"16384_exclude_last"`` default, ``"on"``, ``"off"``, ``"exclude_last"``, ``"<min_m>"``, or ``"<min_m>_exclude_last"``)."""
    raw = (env_str("HALO_MOE_MXFP8_BWD_NVFP4") or "16384_exclude_last").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "all"):
        return "on"
    if raw == "exclude_last":
        return "exclude_last"
    exclude_last = raw.endswith("_exclude_last")
    num_part = raw[: -len("_exclude_last")] if exclude_last else raw
    try:
        min_m = int(num_part)
    except ValueError:
        return "off"
    if min_m <= 0:
        return "off"
    return f"{min_m}_exclude_last" if exclude_last else str(min_m)


def _is_last_registered_bank(w_data: torch.Tensor | None) -> bool:
    if w_data is None:
        return False
    pos = _bank_layer_position.get(id(w_data))
    if pos is None:
        return False
    idx, total = pos
    return total > 1 and idx == total - 1


def moe_mxfp8_bwd_nvfp4_enabled(
    total_m: int | None = None,
    *w_datas: torch.Tensor | None,
) -> bool:
    """Whether MXFP8 frozen expert banks run NVFP4 Reverse SonicMoE backward while keeping exact MXFP8 forward."""
    mode = moe_mxfp8_bwd_nvfp4_mode()
    if mode == "off":
        return False
    if mode == "on":
        return total_m is None or total_m > 0
    if mode.endswith("_exclude_last") or mode == "exclude_last":
        if any(_is_last_registered_bank(w) for w in w_datas):
            return False
        if mode == "exclude_last":
            return total_m is None or total_m > 0
        min_m = int(mode[: -len("_exclude_last")])
        return total_m is None or total_m >= min_m
    min_m = int(mode)
    return total_m is None or total_m >= min_m


def _mxfp8_w8a8_fwd_allows(out_features: int, in_features: int, has_a_idx: bool, total_m: int | None = None) -> bool:
    """Which native MXFP8 projections run W8A8 forward: ``auto`` (default), ``full``, ``gate_up``, or ``off``."""
    raw = (env_str("HALO_MXFP8_W8A8_FWD") or "auto").strip().lower()
    if raw in ("0", "false", "off", "no", "none"):
        return False
    if raw in ("1", "true", "full", "both"):
        return True
    if raw == "auto":
        if _is_gate_up_proj(out_features, in_features, has_a_idx):
            return True
        return total_m is None or total_m >= _MXFP8_W8A8_DOWN_AUTO_MIN_M
    return _is_gate_up_proj(out_features, in_features, has_a_idx)


def _w8a8_max_tokens() -> int:
    return env_int("HALO_W8A8_MAX_TOKENS", 32768)


def _is_gate_up_proj(out_features: int, in_features: int, has_a_idx: bool) -> bool:
    return has_a_idx or in_features > out_features // 2


def supports_sm120_frozen_grouped_mm(
    mat_a: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    out_features: int,
    in_features: int,
) -> bool:
    """Whether the fused on-the-fly Blackwell W4A16/W8A16 grouped GEMM handles this call."""
    if not env_flag("HALO_SM120_FUSED_NVFP4", True):
        return False
    if offs is None or mat_a.ndim != 2 or not mat_a.is_cuda or mat_a.dtype != torch.bfloat16:
        return False
    if quant_format not in ("nvfp4", "mxfp8"):
        return False
    if out_features % _BLOCK_ALIGN != 0 or in_features % _BLOCK_ALIGN != 0:
        return False
    return is_blackwell_cuda_device(mat_a.device)


def supports_sm120_nvfp4_to_w8a8_fwd(
    mat_a: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    out_features: int,
    in_features: int,
    *,
    has_a_idx: bool = False,
    total_m: int | None = None,
) -> bool:
    """Whether ``gate_up_proj`` on an NVFP4 bank should run native ``MmaMXF8Op`` W8A8 forward."""
    if _w4a4_mode() != "w8a8_gate_up":
        return False
    if total_m is not None and total_m > _w8a8_max_tokens():
        return False
    if quant_format != "nvfp4" or not _has_quack_blockscaled():
        return False
    if not _is_gate_up_proj(out_features, in_features, has_a_idx):
        return False
    if out_features % _W8A8_ALIGN != 0 or in_features % _W8A8_ALIGN != 0:
        return False
    return supports_sm120_frozen_grouped_mm(mat_a, offs, quant_format, out_features, in_features)


def supports_sm120_w4a4_fwd(
    mat_a: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    out_features: int,
    in_features: int,
    *,
    has_a_idx: bool = False,
) -> bool:
    """Whether native Blackwell ``MmaMXF4NVF4Op`` W4A4 handles this NVFP4 forward call."""
    mode = _w4a4_mode()
    if mode not in ("full", "fwd", "gate_up_bwd", "down_bwd"):
        return False
    is_gu = _is_gate_up_proj(out_features, in_features, has_a_idx)
    if mode == "gate_up_bwd" and not is_gu:
        return False
    if mode == "down_bwd" and is_gu:
        return False
    if quant_format != "nvfp4" or not _has_quack_blockscaled():
        return False
    if out_features % _W4A4_OUT_ALIGN != 0 or in_features % _W4A4_IN_ALIGN != 0:
        return False
    return supports_sm120_frozen_grouped_mm(mat_a, offs, quant_format, out_features, in_features)


def supports_sm120_w4a4_bwd(
    grad_output: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    out_features: int,
    in_features: int,
    *,
    total_m: int | None = None,
    w_data: torch.Tensor | None = None,
) -> bool:
    """Whether native Blackwell ``MmaMXF4NVF4Op`` W4A4 SR handles this NVFP4/MXFP8 backward dgrad call."""
    if _w4a4_mode() not in ("full", "bwd", "gate_up_bwd", "down_bwd", "w8a8_gate_up"):
        return False
    if not _has_quack_blockscaled():
        return False
    if quant_format == "mxfp8":
        m_eff = total_m if total_m is not None else grad_output.shape[0]
        if not moe_mxfp8_bwd_nvfp4_enabled(m_eff, w_data):
            return False
    elif quant_format != "nvfp4":
        return False
    if in_features % _W4A4_OUT_ALIGN != 0 or out_features % _W4A4_IN_ALIGN != 0:
        return False
    return supports_sm120_frozen_grouped_mm(grad_output, offs, quant_format, out_features, in_features)


def supports_sm120_sonicmoe_glu_down_fwd(
    gate_up: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    w_data: torch.Tensor,
    w_global: torch.Tensor | None,
) -> bool:
    """Whether SonicMoE fused SoftcappedSwiGLU -> 4/6 NVFP4 ``down_proj`` forward handles this call."""
    if not _sonicmoe_epilogue_enabled() or quant_format != "nvfp4" or w_global is None:
        return False
    out_features = w_data.shape[1]
    in_features = w_data.shape[2] * 2
    if gate_up.ndim != 2 or gate_up.shape[1] != 2 * in_features:
        return False
    if _is_boundary_exact_bank(w_data):
        return False
    return supports_sm120_w4a4_fwd(gate_up, offs, quant_format, out_features, in_features, has_a_idx=False)


def supports_sm120_mxfp8_w8a8(
    mat_a: torch.Tensor,
    offs: torch.Tensor | None,
    quant_format: str,
    out_features: int,
    in_features: int,
) -> bool:
    """Whether native Blackwell ``MmaMXF8Op`` W8A8 handles this native MXFP8 forward or backward call."""
    if not _mxfp8_w8a8_enabled() or quant_format != "mxfp8" or not _has_quack_blockscaled():
        return False
    if out_features % _W8A8_ALIGN != 0 or in_features % _W8A8_ALIGN != 0:
        return False
    return supports_sm120_frozen_grouped_mm(mat_a, offs, quant_format, out_features, in_features)


# ---------------------------------------------------------------------------
# Hardware PTX 9.2 NVFP4 encode / decode, unbiased SR, and OCP MX RCEIL E8M0
# ---------------------------------------------------------------------------


@triton.jit
def _decode_e2m1_pair_bf16(packed_u8):
    """Blackwell PTX 9.2 hardware decode: 1 packed uint8 -> (lo_bf16, hi_bf16)."""
    lo, hi = tl.inline_asm_elementwise(
        asm="""{
            .reg .b8 byte_val;
            .reg .b32 bf16pair;
            cvt.u8.u32 byte_val, $2;
            cvt.rn.bf16x2.e2m1x2 bf16pair, byte_val;
            mov.b32 {$0, $1}, bf16pair;
        }""",
        constraints="=h,=h,r",
        args=[packed_u8.to(tl.uint32)],
        dtype=(tl.bfloat16, tl.bfloat16),
        is_pure=True,
        pack=1,
    )
    return lo, hi


@triton.jit
def _pack_e2m1x2_rn(lo_f32, hi_f32):
    """Blackwell PTX 9.2 hardware RN pack: (lo_f32 -> low nibble [3:0], hi_f32 -> high nibble [7:4])."""
    packed_u32 = tl.inline_asm_elementwise(
        asm="""{
            .reg .b8 out_b8;
            cvt.rn.satfinite.e2m1x2.f32 out_b8, $2, $1;
            cvt.u32.u8 $0, out_b8;
        }""",
        constraints="=r,f,f",
        args=[lo_f32, hi_f32],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return packed_u32.to(tl.uint8)


@triton.jit
def _pack_e2m1x2_rn_pure(lo_f32, hi_f32):
    """Pure-Triton bit-exact RN-even E2M1x2 packer (used only for CPU TRITON_INTERPRET verification)."""
    lo_ax = tl.abs(lo_f32)
    lo_m = tl.where(
        lo_ax <= 0.25,
        0,
        tl.where(
            lo_ax < 0.75,
            1,
            tl.where(
                lo_ax <= 1.25,
                2,
                tl.where(
                    lo_ax < 1.75,
                    3,
                    tl.where(lo_ax <= 2.5, 4, tl.where(lo_ax < 3.5, 5, tl.where(lo_ax <= 5.0, 6, 7))),
                ),
            ),
        ),
    ).to(tl.uint8)
    lo_s = tl.where(lo_f32 < 0.0, 8, 0).to(tl.uint8)
    hi_ax = tl.abs(hi_f32)
    hi_m = tl.where(
        hi_ax <= 0.25,
        0,
        tl.where(
            hi_ax < 0.75,
            1,
            tl.where(
                hi_ax <= 1.25,
                2,
                tl.where(
                    hi_ax < 1.75,
                    3,
                    tl.where(hi_ax <= 2.5, 4, tl.where(hi_ax < 3.5, 5, tl.where(hi_ax <= 5.0, 6, 7))),
                ),
            ),
        ),
    ).to(tl.uint8)
    hi_s = tl.where(hi_f32 < 0.0, 8, 0).to(tl.uint8)
    return ((hi_s | hi_m) << 4) | (lo_s | lo_m)


@triton.jit
def _decode_e2m1_pair_f32_pure(packed_u8):
    """Pure-Triton bit-exact E2M1x2 decoder (used only for CPU TRITON_INTERPRET verification)."""
    lo_n = packed_u8 & 0x0F
    hi_n = (packed_u8 >> 4) & 0x0F
    lo_m = lo_n & 7
    hi_m = hi_n & 7
    lo_v = tl.where(
        lo_m == 0,
        0.0,
        tl.where(
            lo_m == 1,
            0.5,
            tl.where(
                lo_m == 2,
                1.0,
                tl.where(
                    lo_m == 3,
                    1.5,
                    tl.where(lo_m == 4, 2.0, tl.where(lo_m == 5, 3.0, tl.where(lo_m == 6, 4.0, 6.0))),
                ),
            ),
        ),
    )
    hi_v = tl.where(
        hi_m == 0,
        0.0,
        tl.where(
            hi_m == 1,
            0.5,
            tl.where(
                hi_m == 2,
                1.0,
                tl.where(
                    hi_m == 3,
                    1.5,
                    tl.where(hi_m == 4, 2.0, tl.where(hi_m == 5, 3.0, tl.where(hi_m == 6, 4.0, 6.0))),
                ),
            ),
        ),
    )
    lo_out = tl.where((lo_n & 8) != 0, -lo_v, lo_v).to(tl.float32)
    hi_out = tl.where((hi_n & 8) != 0, -hi_v, hi_v).to(tl.float32)
    return lo_out, hi_out


@triton.jit
def _pack_e2m1x2(lo_f32, hi_f32, USE_PTX: tl.constexpr):
    if USE_PTX:
        return _pack_e2m1x2_rn(lo_f32, hi_f32)
    return _pack_e2m1x2_rn_pure(lo_f32, hi_f32)


@triton.jit
def _decode_e2m1_pair_f32(packed_u8, USE_PTX: tl.constexpr):
    if USE_PTX:
        lo, hi = _decode_e2m1_pair_bf16(packed_u8)
        return lo.to(tl.float32), hi.to(tl.float32)
    return _decode_e2m1_pair_f32_pure(packed_u8)


@triton.jit
def _sr_e2m1_f32(x, rand_u):
    """Exact unbiased stochastic rounding onto E2M1 grid ``{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}``."""
    ax = tl.abs(x)
    # step in {0.5, 1.0, 2.0} -> exact IEEE power-of-2 reciprocal {2.0, 1.0, 0.5}: 0-ULP identical with ZERO MUFU.RCP!
    step = tl.where(ax < 2.0, 0.5, tl.where(ax < 4.0, 1.0, 2.0))
    inv_step = tl.where(ax < 2.0, 2.0, tl.where(ax < 4.0, 1.0, 0.5))
    scaled = ax * inv_step
    lo_i = tl.floor(scaled)
    prob = scaled - lo_i
    q_mag = tl.where(ax >= 6.0, 6.0, tl.where(rand_u < prob, lo_i + 1.0, lo_i) * step)
    return tl.where(x < 0.0, -q_mag, q_mag)


@triton.jit
def _e4m3_ceil_positive(sc_raw):
    """Exact E4M3FN ceiling on ``[2^-9, 448.0]``: guarantees ``sc_fp8 >= sc_raw`` with zero clipping bias."""
    sc_clamped = tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
    sc_fp8 = sc_clamped.to(tl.float8e4nv)
    sc_u8 = sc_fp8.to(tl.uint8, bitcast=True)
    need_up = (sc_fp8.to(tl.float32) < sc_clamped) & (sc_u8 < 0x7E)
    return tl.where(need_up, sc_u8 + 1, sc_u8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _e4m3_sr_positive(sc_raw, rand_u):
    """Exact unbiased stochastic rounding onto positive E4M3FN ``[2^-9, 448.0]`` (Quartet II MS-EDEN)."""
    sc_clamped = tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
    sc_fp8 = sc_clamped.to(tl.float8e4nv)
    sc_u8 = sc_fp8.to(tl.uint8, bitcast=True)
    sc_f = sc_fp8.to(tl.float32)
    lo_u8 = tl.where((sc_f > sc_clamped) & (sc_u8 > 1), sc_u8 - 1, sc_u8).to(tl.uint8)
    hi_u8 = tl.where((sc_f < sc_clamped) & (sc_u8 < 0x7E), sc_u8 + 1, sc_u8).to(tl.uint8)
    lo_f = lo_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    hi_f = hi_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    denom = hi_f - lo_f
    prob = tl.where(denom > 0.0, (sc_clamped - lo_f) / denom, 0.0)
    return tl.where(rand_u < prob, hi_u8, lo_u8).to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _e4m3_sr_nonneg(sc_raw, rand_u):
    """Exact unbiased stochastic rounding onto non-negative E4M3FN ``[0, 448.0]`` (including ``[0, 2^-9)``)."""
    sc = tl.minimum(tl.maximum(sc_raw, 0.0), 448.0)
    is_sub = sc < 0.001953125
    sub_u8 = tl.where(rand_u < sc * 512.0, 1, 0).to(tl.uint8)
    sc_pos = tl.maximum(sc, 0.001953125)
    sc_fp8 = sc_pos.to(tl.float8e4nv)
    sc_u8 = sc_fp8.to(tl.uint8, bitcast=True)
    sc_f = sc_fp8.to(tl.float32)
    lo_u8 = tl.where((sc_f > sc_pos) & (sc_u8 > 1), sc_u8 - 1, sc_u8).to(tl.uint8)
    hi_u8 = tl.where((sc_f < sc_pos) & (sc_u8 < 0x7E), sc_u8 + 1, sc_u8).to(tl.uint8)
    lo_f = lo_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    hi_f = hi_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    denom = hi_f - lo_f
    prob = tl.where(denom > 0.0, (sc_pos - lo_f) / denom, 0.0)
    pos_u8 = tl.where(rand_u < prob, hi_u8, lo_u8).to(tl.uint8)
    return tl.where(is_sub, sub_u8, pos_u8).to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _fwht16_rht_f32(x_blk):
    """In-register 16x16 Bent-Sign Randomized Hadamard Transform: ``(x * s_bent) @ H_16`` on ``[32, 4, 16]``."""
    idx16 = tl.arange(0, 16)
    bent = ((idx16 & 1) & ((idx16 >> 1) & 1)) ^ (((idx16 >> 2) & 1) & ((idx16 >> 3) & 1))
    sign16 = tl.where(bent != 0, -1.0, 1.0).to(tl.float32)
    v = tl.reshape(x_blk * sign16[None, None, :], [128, 16])
    for _ in tl.static_range(4):
        a, b = tl.split(tl.reshape(v, [128, 8, 2]))
        v = tl.reshape(tl.trans(tl.join(a + b, a - b), 0, 2, 1), [128, 16])
    return tl.reshape(v * 0.25, [32, 4, 16])


@triton.jit(do_not_specialize=["n_elements"])
def _absmax_i32_kernel(
    x_ptr,
    out_i32_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    ALIGNED_N8: tl.constexpr = False,
):
    """Single-pass zero-write ``abs().amax()`` into an int32 bitcast slot (IEEE-754 non-negative float order)."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
    n_el = tl.multiple_of(n_elements.to(tl.int64), 8) if ALIGNED_N8 else n_elements.to(tl.int64)
    local_max = tl.zeros((), dtype=tl.float32)
    base = pid * BLOCK_SIZE
    offs_blk = tl.arange(0, BLOCK_SIZE)
    while base < n_el:
        offs = base + offs_blk.to(tl.int64)
        vals = tl.load((x_ptr + base) + offs_blk, mask=offs < n_el, other=0.0).to(tl.float32)
        local_max = tl.maximum(local_max, tl.max(tl.abs(vals), axis=0))
        base += stride
    tl.atomic_max(out_i32_ptr, local_max.to(tl.int32, bitcast=True))


@triton.jit
def _e8m0_to_bf16(code_u8):
    """Exact E8M0 uint8 -> bf16 power-of-two scale (both share exponent bias 127; 0 -> 2^-127, 255 -> NaN)."""
    c16 = code_u8.to(tl.uint16)
    bits = tl.where(c16 == 0, 0x0040, tl.where(c16 == 255, 0x7FC0, c16 << 7))
    return bits.to(tl.bfloat16, bitcast=True)


@triton.jit
def _e8m0_to_f32(code_u8):
    """Exact E8M0 uint8 -> float32 power-of-two scale (0 -> 2^-127, 255 -> NaN)."""
    c32 = code_u8.to(tl.int32)
    bits = tl.where(c32 == 0, 0x00400000, tl.where(c32 == 255, 0x7FC00000, c32 << 23))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e8m0_rceil_scale_and_inv(amax_f32):
    """OCP MX RCEIL E8M0 scale: ``code = ceil(log2(amax / 448.0)) + 127`` in ``[1, 253]`` and exact ``inv_scale``."""
    ratio_i32 = (amax_f32 * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exp_biased = (ratio_i32 >> 23) & 0xFF
    has_frac = (ratio_i32 & 0x7FFFFF) != 0
    code = tl.minimum(tl.maximum(exp_biased + has_frac.to(tl.int32), 1), 253)
    inv_scale = ((254 - code) << 23).to(tl.float32, bitcast=True)
    return code.to(tl.uint8), inv_scale


# ---------------------------------------------------------------------------
# Stage 2b Fused NVFP4 & MXFP8 Quantizers (Direct sm_120 Blocked-SF Writers)
# ---------------------------------------------------------------------------


@triton.jit
def _quantize_nvfp4_46_tile_f32(
    y_blk,
    amax_y,
    SCALE_MODE: tl.constexpr,
    USE_PTX: tl.constexpr,
    EXACT_F32_CANDIDATES: tl.constexpr = False,
):
    """Four-over-Six (``4/6``) adaptive MSE block quantization returning ``(q_u8, sc_f32)``."""
    # Candidate 6: max E2M1 = 6.0
    if EXACT_F32_CANDIDATES:
        sc6_f32 = tl.maximum(amax_y * (1.0 / 6.0), 1e-12)
    else:
        sc6_fp8 = tl.minimum(tl.maximum(amax_y * (1.0 / 6.0), 0.001953125), 448.0).to(tl.float8e4nv)
        sc6_f32 = sc6_fp8.to(tl.float32)
    x6_scaled = y_blk * (1.0 / sc6_f32)[:, :, None]
    lo6, hi6 = tl.split(tl.reshape(x6_scaled, [32, 32, 2]))
    q6_u8 = _pack_e2m1x2(lo6, hi6, USE_PTX)
    dq6_lo, dq6_hi = _decode_e2m1_pair_f32(q6_u8, USE_PTX)
    q6_f32 = tl.reshape(tl.join(dq6_lo, dq6_hi), [32, 4, 16])
    d6 = y_blk - q6_f32 * sc6_f32[:, :, None]
    err6 = tl.sum(d6 * d6, axis=2)

    # Candidate 4: max E2M1 = 4.0 (avoids coarse [4, 6] interval when block values are near-uniform)
    if EXACT_F32_CANDIDATES:
        sc4_f32 = tl.maximum(amax_y * 0.25, 1e-12)
    else:
        sc4_fp8 = tl.minimum(tl.maximum(amax_y * 0.25, 0.001953125), 448.0).to(tl.float8e4nv)
        sc4_f32 = sc4_fp8.to(tl.float32)
    x4_scaled = y_blk * (1.0 / sc4_f32)[:, :, None]
    lo4, hi4 = tl.split(tl.reshape(x4_scaled, [32, 32, 2]))
    q4_u8 = _pack_e2m1x2(lo4, hi4, USE_PTX)
    dq4_lo, dq4_hi = _decode_e2m1_pair_f32(q4_u8, USE_PTX)
    q4_f32 = tl.reshape(tl.join(dq4_lo, dq4_hi), [32, 4, 16])
    d4 = y_blk - q4_f32 * sc4_f32[:, :, None]
    err4 = tl.sum(d4 * d4, axis=2)

    use4 = err4 < err6
    use4_u8 = tl.reshape(tl.broadcast_to(use4[:, :, None], [32, 4, 8]), [32, 32])
    q_u8 = tl.where(use4_u8, q4_u8, q6_u8)

    if SCALE_MODE == 1:
        # Exact L2-norm preservation: ||sc * q||_2 == ||y||_2 (0% variance inflation and 0% shrinkage).
        q_best = tl.where(use4[:, :, None], q4_f32, q6_f32)
        sc_init = tl.where(use4, sc4_f32, sc6_f32)
        yy = tl.sum(y_blk * y_blk, axis=2)
        qq = tl.sum(q_best * q_best, axis=2)
        sc_raw = tl.where(qq > 1e-12, tl.sqrt(yy / qq), sc_init)
        sc_f32 = sc_raw if EXACT_F32_CANDIDATES else tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
    elif SCALE_MODE == 2:
        # EDEN dot-product scale correction: sc = (y . y) / (y . q).
        q_best = tl.where(use4[:, :, None], q4_f32, q6_f32)
        sc_init = tl.where(use4, sc4_f32, sc6_f32)
        yy = tl.sum(y_blk * y_blk, axis=2)
        yq = tl.sum(y_blk * q_best, axis=2)
        sc_raw = tl.where(yq > 1e-12, yy / yq, sc_init)
        sc_f32 = sc_raw if EXACT_F32_CANDIDATES else tl.minimum(tl.maximum(sc_raw, 0.001953125), 448.0)
    else:
        sc_f32 = tl.where(use4, sc4_f32, sc6_f32)
    return q_u8, sc_f32


@triton.jit
def _quantize_nvfp4_46_tile(
    y_blk,
    amax_y,
    SCALE_MODE: tl.constexpr,
    USE_PTX: tl.constexpr,
):
    """Four-over-Six (``4/6``) adaptive MSE block quantization returning ``(q_u8, sc_fp8)``."""
    q_u8, sc_f32 = _quantize_nvfp4_46_tile_f32(y_blk, amax_y, SCALE_MODE, USE_PTX)
    return q_u8, sc_f32.to(tl.float8e4nv)


@triton.jit(do_not_specialize=["n_tokens"])
def _quantize_tokens_nvfp4_fwd_kernel(
    a_ptr,
    amax_i32_ptr,
    pts_a_out_ptr,
    q_tok_ptr,
    sc_tok_ptr,
    n_tokens,
    K: tl.constexpr,
    USE_46: tl.constexpr,
    USE_RHT: tl.constexpr,
    SCALE_MODE: tl.constexpr = 1,
    USE_PTX: tl.constexpr = True,
):
    """Serialize-Once forward NVFP4 token quantizer: quantizes ``[N, K]`` once before varlen gather."""
    pid_m = tl.program_id(0)
    rk_idx = tl.program_id(1).to(tl.int64)
    K_HALF: tl.constexpr = K // 2
    S_K: tl.constexpr = K // 16

    # PTS_DIV=4.0 under 4/6 prevents candidate-4 (amax/4) and L2-norm scales from clamping at 448 before g_ratio!
    PTS_DIV: tl.constexpr = 1.0 if USE_RHT else (4.0 if USE_46 else 6.0)
    amax_global = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    pts_a = tl.maximum(amax_global * (1.0 / (448.0 * PTS_DIV)), 1e-12)
    if pid_m == 0 and rk_idx == 0:
        tl.store(pts_a_out_ptr, pts_a)
    inv_pts_a = 1.0 / pts_a

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)

    rows = (pid_m * 32 + offs_r32).to(tl.int64)
    m_mask = rows < n_tokens.to(tl.int64)
    a_ptrs = a_ptr + rows[:, None] * K + (rk_idx * 64 + offs_k64)[None, :].to(tl.int64)
    x = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

    x_blk = tl.reshape(x, [32, 4, 16])
    if USE_RHT:
        x_blk = _fwht16_rht_f32(x_blk)
    y_blk = x_blk * inv_pts_a
    amax_y = tl.max(tl.abs(y_blk), axis=2)

    if USE_46:
        q_u8, sc_f32 = _quantize_nvfp4_46_tile_f32(y_blk, amax_y, SCALE_MODE, USE_PTX, EXACT_F32_CANDIDATES=True)
    else:
        sc_fp8 = tl.minimum(tl.maximum(amax_y * (1.0 / 6.0), 0.001953125), 448.0).to(tl.float8e4nv)
        sc_f32 = sc_fp8.to(tl.float32)
        x_scaled = y_blk * (1.0 / sc_f32)[:, :, None]
        lo, hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)

    q_ptrs = q_tok_ptr + rows[:, None] * K_HALF + (rk_idx * 32 + offs_k32)[None, :].to(tl.int64)
    tl.store(q_ptrs, q_u8, mask=m_mask[:, None])
    sc_ptrs = sc_tok_ptr + rows[:, None] * S_K + (rk_idx * 4 + offs_k4)[None, :].to(tl.int64)
    tl.store(sc_ptrs, sc_f32, mask=m_mask[:, None])


@triton.jit(do_not_specialize=["n_tokens"])
def _quantize_tokens_nvfp4_bwd_sr_kernel(
    dy_ptr,
    amax_i32_ptr,
    pts_dy_out_ptr,
    q_tok_ptr,
    sc_tok_ptr,
    sr_seed_ptr,
    n_tokens,
    K: tl.constexpr,
    USE_MS_EDEN: tl.constexpr,
    USE_PTX: tl.constexpr = True,
):
    """Serialize-Once backward 4x ``Philox4_32_7`` SR NVFP4 token quantizer: quantizes ``[N, K]`` ``dY`` once."""
    pid_m = tl.program_id(0)
    rk_idx = tl.program_id(1).to(tl.int64)
    K_HALF: tl.constexpr = K // 2
    S_K: tl.constexpr = K // 16
    K_QUADS: tl.constexpr = K // 4

    PTS_DIV: tl.constexpr = 4.0 if USE_MS_EDEN else 6.0
    amax_global = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    pts_dy = tl.maximum(amax_global * (1.00001 / (448.0 * PTS_DIV)), 1e-12)
    if pid_m == 0 and rk_idx == 0:
        tl.store(pts_dy_out_ptr, pts_dy)
    inv_pts_dy = 1.0 / pts_dy
    sr_seed = tl.load(sr_seed_ptr)

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 64), 64)
    offs_k32 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 32), 32), 32)
    offs_k16 = tl.arange(0, 16)
    offs_k4 = tl.arange(0, 4)

    rows = (pid_m * 32 + offs_r32).to(tl.int64)
    m_mask = rows < n_tokens.to(tl.int64)
    dy_ptrs = dy_ptr + rows[:, None] * K + (rk_idx * 64 + offs_k64.to(tl.int64))[None, :]
    x = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

    y_blk = tl.reshape(x, [32, 4, 16]) * inv_pts_dy
    amax_y = tl.max(tl.abs(y_blk), axis=2)

    if USE_MS_EDEN:
        sc0_f32 = tl.minimum(tl.maximum(amax_y * (1.0 / 6.0), 0.001953125), 448.0)
        x_scaled = y_blk * (1.0 / sc0_f32)[:, :, None]
        lo, hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)
        dq_lo, dq_hi = _decode_e2m1_pair_f32(q_u8, USE_PTX)
        q_f32 = tl.reshape(tl.join(dq_lo, dq_hi), [32, 4, 16])
        yy = tl.sum(y_blk * y_blk, axis=2)
        yq = tl.sum(y_blk * q_f32, axis=2)
        sc_f32 = tl.minimum(tl.maximum(tl.where(yq > 1e-12, yy / yq, sc0_f32), 0.001953125), 448.0)
    else:
        # Exact unclipped Philox4_32_7 SR: sc_f32 = amax_y / 6.0 guarantees |y_blk / sc_f32| <= 6.0 (zero clipping!).
        sc_f32 = tl.minimum(amax_y * (1.0 / 6.0), 448.0)
        inv_sc = tl.where(sc_f32 > 1e-30, 1.0 / sc_f32, 0.0)
        x_scaled = tl.reshape(y_blk * inv_sc[:, :, None], [32, 64])
        x_lo, x_hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
        x0, x2 = tl.split(tl.reshape(x_lo, [32, 16, 2]))
        x1, x3 = tl.split(tl.reshape(x_hi, [32, 16, 2]))
        quad_id = (rows[:, None] * K_QUADS + (rk_idx * 16 + offs_k16.to(tl.int64))[None, :]).to(tl.int32)
        u0, u1, u2, u3 = tl.rand4x(sr_seed, quad_id, n_rounds=7)
        lo = tl.reshape(tl.join(_sr_e2m1_f32(x0, u0), _sr_e2m1_f32(x2, u2)), [32, 32])
        hi = tl.reshape(tl.join(_sr_e2m1_f32(x1, u1), _sr_e2m1_f32(x3, u3)), [32, 32])
        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)

    q_ptrs = q_tok_ptr + rows[:, None] * K_HALF + (rk_idx * 32 + offs_k32.to(tl.int64))[None, :]
    tl.store(q_ptrs, q_u8, mask=m_mask[:, None])
    sc_ptrs = sc_tok_ptr + rows[:, None] * S_K + (rk_idx * 4 + offs_k4.to(tl.int64))[None, :]
    tl.store(sc_ptrs, sc_f32, mask=m_mask[:, None])


@triton.jit
def _gather_nvfp4_varlen_blocked_kernel(
    q_tok_ptr,
    sc_tok_ptr,
    a_idx_ptr,
    g_ratio_ptr,
    qa_ptr,
    sfa_ptr,
    offs_ptr,
    sr_seed_ptr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    RK_PER_TILE: tl.constexpr,
    USE_G_RATIO: tl.constexpr,
    USE_SF_SR: tl.constexpr,
    SF_PAD: tl.constexpr = 0,
):
    """Gather compact ``[N, K//2]`` NVFP4 + ``[N, K//16]`` fp32 scales into varlen ``qa`` + ``sm_120`` blocked SF."""
    pid = tl.program_id(0)
    RK: tl.constexpr = K // 64
    NUM_RK_TILES: tl.constexpr = RK // RK_PER_TILE
    K_HALF: tl.constexpr = K // 2
    S_K: tl.constexpr = K // 16
    Q_TILE_COLS: tl.constexpr = 32 * RK_PER_TILE
    tile_cursor = 0
    next_tile = pid

    sr_seed_sf = (tl.load(sr_seed_ptr) + 1000003) if USE_SF_SR else 0

    offs_r32 = tl.arange(0, 32)
    offs_q = tl.arange(0, Q_TILE_COLS)
    offs_k4 = tl.arange(0, 4)
    sfa_u32_ptr = sfa_ptr.to(tl.pointer_type(tl.uint32))

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, 32)
            expert_end_tile = tile_cursor + num_m_tiles * NUM_RK_TILES
            if next_tile < expert_end_tile:
                g_ratio = tl.load(g_ratio_ptr + e).to(tl.float32) if USE_G_RATIO else 1.0
                base_rm = (m_start // 128) + e

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    pid_m = local_tile // NUM_RK_TILES
                    rk_group = local_tile % NUM_RK_TILES

                    r_local = pid_m * 32 + offs_r32
                    m_mask = r_local < m_len
                    out_row = (m_start + r_local).to(tl.int64)
                    src_row = tl.load(a_idx_ptr + out_row, mask=m_mask, other=0).to(tl.int64)

                    q_col_base = tl.max_contiguous(
                        tl.multiple_of(rk_group * Q_TILE_COLS + offs_q, Q_TILE_COLS), Q_TILE_COLS
                    )[None, :].to(tl.int64)
                    q_u8 = tl.load(
                        tl.multiple_of(
                            q_tok_ptr + tl.multiple_of(src_row[:, None] * K_HALF, [1, 32]) + q_col_base, [1, 32]
                        ),
                        mask=m_mask[:, None],
                        other=0,
                    )
                    tl.store(
                        tl.multiple_of(
                            qa_ptr + tl.multiple_of(out_row[:, None] * K_HALF, [1, 32]) + q_col_base, [1, 32]
                        ),
                        q_u8,
                        mask=m_mask[:, None],
                    )

                    rm_idx = (base_rm + (pid_m // 4)).to(tl.int64)
                    r4 = (pid_m % 4).to(tl.int64)
                    rk_group_i64 = rk_group.to(tl.int64)
                    for rk_off in tl.static_range(RK_PER_TILE):
                        rk_idx = rk_group_i64 * RK_PER_TILE + rk_off
                        sc_cols = tl.max_contiguous(tl.multiple_of(rk_idx.to(tl.int32) * 4 + offs_k4, 4), 4)[
                            None, :
                        ].to(tl.int64)
                        sc_ptrs = tl.multiple_of(
                            sc_tok_ptr + tl.multiple_of(src_row[:, None] * S_K, [1, 4]) + sc_cols, [1, 4]
                        )
                        sc_raw = tl.load(sc_ptrs, mask=m_mask[:, None], other=0.0)
                        sc_scaled = sc_raw * g_ratio if USE_G_RATIO else sc_raw
                        if USE_SF_SR:
                            blk_id = ((m_start + r_local)[:, None] * S_K + (rk_idx * 4 + offs_k4)[None, :]).to(
                                tl.int32
                            )
                            u_blk = tl.rand(sr_seed_sf, blk_id)
                            sc_fp8 = _e4m3_sr_nonneg(sc_scaled, u_blk)
                        else:
                            sc_fp8 = tl.minimum(tl.maximum(sc_scaled, 0.001953125), 448.0).to(tl.float8e4nv)
                        sf_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(sc_fp8), SF_PAD)
                        tl.store(sfa_u32_ptr + (rm_idx * RK + rk_idx) * 128 + r4 + offs_r32.to(tl.int64) * 4, sf_u32)

                    next_tile += NUM_PROGS
            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit(do_not_specialize=["grad_out_stride"])
def _weighted_unpermute_dw_kernel(
    grad_out_ptr,
    expert_out_ptr,
    token_idx_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    BLOCK_H: tl.constexpr,
):
    """Dot-only routing-weight gradient ``dw[j] = <grad_out[tok[j]], expert_out[j]>`` (zero ``[M, H]`` write)."""
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        dot += grad * y
    tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


@triton.jit
def _fast_tanh_f32(x):
    """FMA-only Pade [9/8] rational tanh: <9.5e-6 max FP32 error on (-inf, inf), CPU/non-PTX fallback."""
    xc = tl.minimum(tl.maximum(x, -6.5), 6.5)
    x2 = xc * xc
    num = xc * (34459425.0 + x2 * (4729725.0 + x2 * (135135.0 + x2 * (990.0 + x2))))
    den = 34459425.0 + x2 * (16216200.0 + x2 * (945945.0 + x2 * (13860.0 + 45.0 * x2)))
    return num / den


@triton.jit
def _hw_tanh_f32(x, USE_PTX: tl.constexpr):
    """Blackwell SM120 1-instruction hardware ``MUFU.TANH`` (<2e-7 FP32 error, 50x tighter than Pade [9/8])."""
    if USE_PTX:
        return tl.inline_asm_elementwise(
            asm="tanh.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    return _fast_tanh_f32(x)


@triton.jit(do_not_specialize=["n_rows"])
def _weighted_absmax_i32_kernel(
    x_ptr,
    row_weights_ptr,
    out_i32_ptr,
    n_rows,
    K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_ROW_WEIGHT: tl.constexpr,
):
    """High-occupancy multi-row zero-write ``max_{r,c} |w[r] * x[r, c]|`` into an int32 bitcast slot."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    n_r = n_rows.to(tl.int64)
    local_max = tl.zeros((), dtype=tl.float32)
    offs_r = tl.arange(0, BLOCK_ROWS).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    row_base = pid * BLOCK_ROWS
    row_step = stride * BLOCK_ROWS
    while row_base < n_r:
        rows = row_base + offs_r
        row_mask = rows < n_r
        row_max = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)
        for k0 in tl.static_range(0, K, BLOCK_K):
            cols = k0 + offs_k
            mask = row_mask[:, None] & (cols[None, :] < K)
            vals = tl.load(x_ptr + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=1))
        if HAS_ROW_WEIGHT:
            w = tl.abs(tl.load(row_weights_ptr + rows, mask=row_mask, other=0.0).to(tl.float32))
            row_max = row_max * w
        local_max = tl.maximum(local_max, tl.max(row_max, axis=0))
        row_base += row_step
    tl.atomic_max(out_i32_ptr, local_max.to(tl.int32, bitcast=True))


@triton.jit
def _quantize_bwd_nvfp4_tile(
    y_blk,
    row_ids,
    col_offset,
    K_TOTAL: tl.constexpr,
    sr_seed,
    USE_MS_EDEN: tl.constexpr,
    USE_PTX: tl.constexpr,
):
    """Quantize a ``[32, 4, 16]`` backward gradient tile via exact Philox SR (or MS-EDEN) -> ``(q_u8, sc_fp8)``."""
    amax_y = tl.max(tl.abs(y_blk), axis=2)
    if USE_MS_EDEN:
        sc0_f32 = tl.minimum(tl.maximum(amax_y * (1.0 / 6.0), 0.001953125), 448.0)
        x_scaled = y_blk * (1.0 / sc0_f32)[:, :, None]
        lo, hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)
        dq_lo, dq_hi = _decode_e2m1_pair_f32(q_u8, USE_PTX)
        q_f32 = tl.reshape(tl.join(dq_lo, dq_hi), [32, 4, 16])
        yy = tl.sum(y_blk * y_blk, axis=2)
        yq = tl.sum(y_blk * q_f32, axis=2)
        sc_corr = tl.where(yq > 1e-12, yy / yq, sc0_f32)
        offs_k4 = tl.arange(0, 4)
        blk_id = (row_ids[:, None] * (K_TOTAL // 16) + ((col_offset // 16) + offs_k4)[None, :]).to(tl.int32)
        u_blk = tl.rand(sr_seed, blk_id)
        sc_fp8 = _e4m3_sr_positive(sc_corr, u_blk)
    else:
        sc_fp8 = _e4m3_ceil_positive(amax_y * (1.0 / 6.0))
        inv_sc = 1.0 / sc_fp8.to(tl.float32)
        x_scaled = tl.reshape(y_blk * inv_sc[:, :, None], [32, 64])
        offs_k64 = tl.arange(0, 64)
        elem_id = (row_ids[:, None] * K_TOTAL + (col_offset + offs_k64)[None, :]).to(tl.int32)
        u = tl.rand(sr_seed, elem_id)
        x_sr = _sr_e2m1_f32(x_scaled, u)
        lo, hi = tl.split(tl.reshape(x_sr, [32, 32, 2]))
        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)
    return q_u8, sc_fp8


@triton.jit
def _fused_softcapped_glu_bwd_varlen_nvfp4_kernel(
    gu_ptr,
    gu_sc_ptr,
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
    SF_PAD: tl.constexpr = 0,
):
    """Reverse SonicMoE: fused SoftcappedSwiGLU bwd (FMA tanh + ``w_i``) -> Philox-SR NVFP4 + ``sm_120`` blocked SF."""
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
    sfa_u32_ptr = sfa_ptr.to(tl.pointer_type(tl.uint32))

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
                    cols = tl.max_contiguous(tl.multiple_of(rk_half * 64 + offs_k64, 64), 64).to(tl.int64)
                    cols32 = tl.max_contiguous(tl.multiple_of(rk_half * 32 + offs_k32, 32), 32).to(tl.int64)
                    row_k = tl.multiple_of(out_row[:, None] * K, [1, 64])
                    row_2k = tl.multiple_of(out_row[:, None] * TWO_K, [1, 64])

                    dout = tl.load(
                        tl.multiple_of(dmid_ptr + row_k + cols[None, :], [1, 64]),
                        mask=m_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    if HAS_ROW_WEIGHT:
                        rw = tl.load(row_weights_ptr + out_row, mask=m_mask, other=0.0).to(tl.float32)
                        dout = dout * rw[:, None]
                    dout_scaled = dout * scale_e

                    gate = tl.load(
                        tl.multiple_of(gu_ptr + row_2k + cols[None, :], [1, 64]),
                        mask=m_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    if SAVED_FP8_GU:
                        g_sc = tl.load(gu_sc_ptr + out_row * TWO_RK + rk_half, mask=m_mask, other=0.0).to(tl.float32)
                        gate = gate * g_sc[:, None]

                    up = tl.load(
                        tl.multiple_of(gu_ptr + row_2k + K + cols[None, :], [1, 64]),
                        mask=m_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    if SAVED_FP8_GU:
                        u_sc = tl.load(gu_sc_ptr + out_row * TWO_RK + RK + rk_half, mask=m_mask, other=0.0).to(
                            tl.float32
                        )
                        up = up * u_sc[:, None]

                    tg = _hw_tanh_f32(gate * inv_gate_cap, USE_PTX)
                    tu = _hw_tanh_f32(up * inv_up_cap, USE_PTX)
                    s = 0.5 + 0.5 * _hw_tanh_f32(gate * 0.5, USE_PTX)
                    act = (gate_cap * tg) * s
                    dact_dg = (1.0 - tg * tg) * s + act * (1.0 - s)

                    rm_idx = (base_rm + (pid_m // 4)).to(tl.int64)
                    r4 = (pid_m % 4).to(tl.int64)
                    rk_half_i64 = rk_half.to(tl.int64)

                    # Emit d_gate NVFP4 directly into left half [0 : K//2] and SF columns [0 : RK].
                    yg_blk = tl.reshape(dout_scaled * (up_cap * tu) * dact_dg, [32, 4, 16])
                    qg_u8, scg_fp8 = _quantize_bwd_nvfp4_tile(
                        yg_blk, row_i32, rk_half * 64, TWO_K, sr_seed, USE_MS_EDEN, USE_PTX
                    )
                    tl.store(
                        tl.multiple_of(qa_ptr + row_k + cols32[None, :], [1, 32]),
                        qg_u8,
                        mask=m_mask[:, None],
                    )
                    sfg_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scg_fp8), SF_PAD)
                    tl.store(
                        sfa_u32_ptr + (rm_idx * TWO_RK + rk_half_i64) * 128 + r4 + offs_r32.to(tl.int64) * 4,
                        sfg_u32,
                    )

                    # Emit d_up NVFP4 directly into right half [K//2 : K] and SF columns [RK : 2*RK].
                    yu_blk = tl.reshape(dout_scaled * act * (1.0 - tu * tu), [32, 4, 16])
                    qu_u8, scu_fp8 = _quantize_bwd_nvfp4_tile(
                        yu_blk, row_i32, K + rk_half * 64, TWO_K, sr_seed, USE_MS_EDEN, USE_PTX
                    )
                    tl.store(
                        tl.multiple_of(qa_ptr + row_k + K_HALF + cols32[None, :], [1, 32]),
                        qu_u8,
                        mask=m_mask[:, None],
                    )
                    sfu_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scu_fp8), SF_PAD)
                    tl.store(
                        sfa_u32_ptr + (rm_idx * TWO_RK + RK + rk_half_i64) * 128 + r4 + offs_r32.to(tl.int64) * 4,
                        sfu_u32,
                    )

                    next_tile += NUM_PROGS
            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _pack_4xfp8_to_u32(sc_fp8):
    """Pack ``[32, 4]`` float8e4nv into ``[32]`` uint32 for coalesced 32-bit ``STG.E``."""
    u8 = sc_fp8.to(tl.uint8, bitcast=True).to(tl.uint32)
    u02, u13 = tl.split(tl.reshape(u8, [32, 2, 2]))
    p0, p2 = tl.split(u02)
    p1, p3 = tl.split(u13)
    return p0 | (p1 << 8) | (p2 << 16) | (p3 << 24)


@triton.jit
def _quantize_bwd_nvfp4_tile_fast(y_blk, u_rand, USE_PTX: tl.constexpr):
    """Quantize ``[32, 4, 16]`` backward gradient tile using precomputed ``[32, 64]`` uniform floats."""
    amax_y = tl.max(tl.abs(y_blk), axis=2)
    sc_fp8 = _e4m3_ceil_positive(amax_y * (1.0 / 6.0))
    inv_sc = 1.0 / sc_fp8.to(tl.float32)
    x_scaled = tl.reshape(y_blk * inv_sc[:, :, None], [32, 64])
    x_sr = _sr_e2m1_f32(x_scaled, u_rand)
    lo, hi = tl.split(tl.reshape(x_sr, [32, 32, 2]))
    q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)
    return q_u8, sc_fp8


@triton.jit
def _fused_softcapped_glu_bwd_dw_rkloop_kernel(
    gu_ptr,
    gu_sc_ptr,
    dmid_ptr,
    row_weights_ptr,
    g_ratio_ptr,
    amax_dmid_i32_ptr,
    pts_a_out_ptr,
    qa_ptr,
    sfa_ptr,
    dw_ptr,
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
    RK_NUM_STAGES: tl.constexpr = 2,
    SF_PAD: tl.constexpr = 0,
):
    """Deterministic 0-atomic Reverse SonicMoE + algebraic ``dw[r] = <d_mid_unscaled[r], A[r]>``.

    Uses a single ``tl.rand4x(..., n_rounds=7)`` Philox4_32_7 call for both gate and up halves,
    coalesced ``uint32`` ``STG.E`` scale-factor writes, and ``cp.async`` ``RK_NUM_STAGES`` pipelining.
    """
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
    sfa_u32_ptr = sfa_ptr.to(tl.pointer_type(tl.uint32))

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, 32)
            expert_end_tile = tile_cursor + num_m_tiles
            if next_tile < expert_end_tile:
                g_ratio = tl.load(g_ratio_ptr + e).to(tl.float32) if USE_G_RATIO else 1.0
                scale_e = g_ratio * inv_pts_a
                base_rm = (m_start // 128) + e

                while next_tile < expert_end_tile:
                    pid_m = next_tile - tile_cursor
                    r_local = pid_m * 32 + offs_r32
                    m_mask = r_local < m_len
                    row_i32 = m_start + r_local
                    out_row = row_i32.to(tl.int64)

                    if HAS_ROW_WEIGHT:
                        rw = tl.load(row_weights_ptr + out_row, mask=m_mask, other=0.0).to(tl.float32)

                    rm_idx = (base_rm + (pid_m // 4)).to(tl.int64)
                    r4 = (pid_m % 4).to(tl.int64)
                    dw_acc = tl.zeros((32,), dtype=tl.float32)
                    row_k = tl.multiple_of(out_row[:, None] * K, [1, 64])
                    row_2k = tl.multiple_of(out_row[:, None] * TWO_K, [1, 64])

                    for rk_half in tl.range(0, RK, num_stages=RK_NUM_STAGES, loop_unroll_factor=1):
                        cols = tl.max_contiguous(tl.multiple_of(rk_half * 64 + offs_k64, 64), 64).to(tl.int64)
                        cols32 = tl.max_contiguous(tl.multiple_of(rk_half * 32 + offs_k32, 32), 32).to(tl.int64)

                        dout_unscaled = tl.load(
                            tl.multiple_of(dmid_ptr + row_k + cols[None, :], [1, 64]),
                            mask=m_mask[:, None],
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        if HAS_ROW_WEIGHT:
                            dout_scaled = (dout_unscaled * rw[:, None]) * scale_e
                        else:
                            dout_scaled = dout_unscaled * scale_e

                        gate = tl.load(
                            tl.multiple_of(gu_ptr + row_2k + cols[None, :], [1, 64]),
                            mask=m_mask[:, None],
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        if SAVED_FP8_GU:
                            g_sc = tl.load(gu_sc_ptr + out_row * TWO_RK + rk_half, mask=m_mask, other=0.0).to(
                                tl.float32
                            )
                            gate = gate * g_sc[:, None]

                        up = tl.load(
                            tl.multiple_of(gu_ptr + row_2k + K + cols[None, :], [1, 64]),
                            mask=m_mask[:, None],
                            other=0.0,
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        if SAVED_FP8_GU:
                            u_sc = tl.load(gu_sc_ptr + out_row * TWO_RK + RK + rk_half, mask=m_mask, other=0.0).to(
                                tl.float32
                            )
                            up = up * u_sc[:, None]

                        tg = _hw_tanh_f32(gate * inv_gate_cap, USE_PTX)
                        tu = _hw_tanh_f32(up * inv_up_cap, USE_PTX)
                        s = 0.5 + 0.5 * _hw_tanh_f32(gate * 0.5, USE_PTX)
                        act = (gate_cap * tg) * s
                        up_val = up_cap * tu
                        dw_acc += tl.sum(dout_unscaled * (act * up_val), axis=1)
                        dact_dg = (1.0 - tg * tg) * s + act * (1.0 - s)

                        if USE_MS_EDEN:
                            yg_blk = tl.reshape(dout_scaled * up_val * dact_dg, [32, 4, 16])
                            qg_u8, scg_fp8 = _quantize_bwd_nvfp4_tile(
                                yg_blk, row_i32, rk_half * 64, TWO_K, sr_seed, True, USE_PTX
                            )
                            tl.store(
                                tl.multiple_of(qa_ptr + row_k + cols32[None, :], [1, 32]),
                                qg_u8,
                                mask=m_mask[:, None],
                            )
                            sfg_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scg_fp8), SF_PAD)
                            tl.store(
                                sfa_u32_ptr + (rm_idx * TWO_RK + rk_half) * 128 + r4 + offs_r32.to(tl.int64) * 4,
                                sfg_u32,
                            )

                            yu_blk = tl.reshape(dout_scaled * act * (1.0 - tu * tu), [32, 4, 16])
                            qu_u8, scu_fp8 = _quantize_bwd_nvfp4_tile(
                                yu_blk, row_i32, K + rk_half * 64, TWO_K, sr_seed, True, USE_PTX
                            )
                            tl.store(
                                tl.multiple_of(qa_ptr + row_k + K_HALF + cols32[None, :], [1, 32]),
                                qu_u8,
                                mask=m_mask[:, None],
                            )
                            sfu_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scu_fp8), SF_PAD)
                            tl.store(
                                sfa_u32_ptr + (rm_idx * TWO_RK + RK + rk_half) * 128 + r4 + offs_r32.to(tl.int64) * 4,
                                sfu_u32,
                            )
                        else:
                            rand_id = (row_i32[:, None] * K_HALF + cols32[None, :].to(tl.int32)).to(tl.int32)
                            u0, u1, u2, u3 = tl.rand4x(sr_seed, rand_id, n_rounds=7)
                            ug = tl.reshape(tl.join(u0, u1), [32, 64])
                            uu = tl.reshape(tl.join(u2, u3), [32, 64])

                            yg_blk = tl.reshape(dout_scaled * up_val * dact_dg, [32, 4, 16])
                            qg_u8, scg_fp8 = _quantize_bwd_nvfp4_tile_fast(yg_blk, ug, USE_PTX)
                            tl.store(
                                tl.multiple_of(qa_ptr + row_k + cols32[None, :], [1, 32]),
                                qg_u8,
                                mask=m_mask[:, None],
                            )
                            sfg_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scg_fp8), SF_PAD)
                            tl.store(
                                sfa_u32_ptr + (rm_idx * TWO_RK + rk_half) * 128 + r4 + offs_r32.to(tl.int64) * 4,
                                sfg_u32,
                            )

                            yu_blk = tl.reshape(dout_scaled * act * (1.0 - tu * tu), [32, 4, 16])
                            qu_u8, scu_fp8 = _quantize_bwd_nvfp4_tile_fast(yu_blk, uu, USE_PTX)
                            tl.store(
                                tl.multiple_of(qa_ptr + row_k + K_HALF + cols32[None, :], [1, 32]),
                                qu_u8,
                                mask=m_mask[:, None],
                            )
                            sfu_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scu_fp8), SF_PAD)
                            tl.store(
                                sfa_u32_ptr + (rm_idx * TWO_RK + RK + rk_half) * 128 + r4 + offs_r32.to(tl.int64) * 4,
                                sfu_u32,
                            )

                    tl.store(dw_ptr + out_row, dw_acc, mask=m_mask)
                    next_tile += NUM_PROGS
            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _fused_softcapped_glu_bwd_dw_rkloop_1tile_kernel(
    gu_ptr,
    gu_sc_ptr,
    dmid_ptr,
    row_weights_ptr,
    g_ratio_ptr,
    amax_dmid_i32_ptr,
    pts_a_out_ptr,
    qa_ptr,
    sfa_ptr,
    dw_ptr,
    offs_ptr,
    sr_seed_ptr,
    gate_cap,
    up_cap,
    grad_bound,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    SAVED_FP8_GU: tl.constexpr,
    HAS_ROW_WEIGHT: tl.constexpr,
    USE_G_RATIO: tl.constexpr,
    USE_MS_EDEN: tl.constexpr,
    USE_PTX: tl.constexpr = True,
    RK_NUM_STAGES: tl.constexpr = 2,
    SF_PAD: tl.constexpr = 0,
):
    """1-tile-per-CTA algebraic-``dw`` glu_bwd (REG=61, 32/48 occ, zero persistent tail imbalance)."""
    pid = tl.program_id(0)
    RK: tl.constexpr = K // 64
    K_HALF: tl.constexpr = K // 2
    TWO_K: tl.constexpr = K * 2
    TWO_RK: tl.constexpr = RK * 2

    PTS_DIV: tl.constexpr = 4.0 if USE_MS_EDEN else 6.0
    amax_dmid = tl.load(amax_dmid_i32_ptr).to(tl.float32, bitcast=True)
    pts_a = tl.maximum((grad_bound * amax_dmid) * (1.0 / (448.0 * PTS_DIV)), 1e-12)
    if pid == 0:
        tl.store(pts_a_out_ptr, pts_a)
    inv_pts_a = 1.0 / pts_a
    inv_gate_cap = 1.0 / gate_cap
    inv_up_cap = 1.0 / up_cap
    sr_seed = tl.load(sr_seed_ptr)

    tile_cursor = 0
    m_start = 0
    found = False
    target_e = 0
    target_m_start = 0
    target_m_len = 0
    target_pid_m = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, 32)
            expert_end_tile = tile_cursor + num_m_tiles
            if (not found) and (pid < expert_end_tile):
                found = True
                target_e = e
                target_m_start = m_start
                target_m_len = m_len
                target_pid_m = pid - tile_cursor
            tile_cursor = expert_end_tile
        m_start = m_end

    if not found:
        return

    g_ratio = tl.load(g_ratio_ptr + target_e).to(tl.float32) if USE_G_RATIO else 1.0
    scale_e = g_ratio * inv_pts_a
    base_rm = (target_m_start // 128) + target_e

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    sfa_u32_ptr = sfa_ptr.to(tl.pointer_type(tl.uint32))

    r_local = target_pid_m * 32 + offs_r32
    m_mask = r_local < target_m_len
    row_i32 = target_m_start + r_local
    out_row = row_i32.to(tl.int64)

    if HAS_ROW_WEIGHT:
        rw = tl.load(row_weights_ptr + out_row, mask=m_mask, other=0.0).to(tl.float32)

    rm_idx = (base_rm + (target_pid_m // 4)).to(tl.int64)
    r4 = (target_pid_m % 4).to(tl.int64)
    dw_acc = tl.zeros((32,), dtype=tl.float32)
    row_k = tl.multiple_of(out_row[:, None] * K, [1, 64])
    row_2k = tl.multiple_of(out_row[:, None] * TWO_K, [1, 64])

    for rk_half in tl.range(0, RK, num_stages=RK_NUM_STAGES, loop_unroll_factor=1):
        cols = tl.max_contiguous(tl.multiple_of(rk_half * 64 + offs_k64, 64), 64).to(tl.int64)
        cols32 = tl.max_contiguous(tl.multiple_of(rk_half * 32 + offs_k32, 32), 32).to(tl.int64)
        dout_unscaled = tl.load(
            tl.multiple_of(dmid_ptr + row_k + cols[None, :], [1, 64]),
            mask=m_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if HAS_ROW_WEIGHT:  # noqa: SIM108
            dout_scaled = (dout_unscaled * rw[:, None]) * scale_e
        else:
            dout_scaled = dout_unscaled * scale_e

        gate = tl.load(
            tl.multiple_of(gu_ptr + row_2k + cols[None, :], [1, 64]),
            mask=m_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if SAVED_FP8_GU:
            g_sc = tl.load(gu_sc_ptr + out_row * TWO_RK + rk_half, mask=m_mask, other=0.0).to(tl.float32)
            gate = gate * g_sc[:, None]

        up = tl.load(
            tl.multiple_of(gu_ptr + row_2k + K + cols[None, :], [1, 64]),
            mask=m_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        if SAVED_FP8_GU:
            u_sc = tl.load(gu_sc_ptr + out_row * TWO_RK + RK + rk_half, mask=m_mask, other=0.0).to(tl.float32)
            up = up * u_sc[:, None]

        tg = _hw_tanh_f32(gate * inv_gate_cap, USE_PTX)
        tu = _hw_tanh_f32(up * inv_up_cap, USE_PTX)
        s = 0.5 + 0.5 * _hw_tanh_f32(gate * 0.5, USE_PTX)
        act = (gate_cap * tg) * s
        up_val = up_cap * tu
        dw_acc += tl.sum(dout_unscaled * (act * up_val), axis=1)
        dact_dg = (1.0 - tg * tg) * s + act * (1.0 - s)

        if USE_MS_EDEN:
            yg_blk = tl.reshape(dout_scaled * up_val * dact_dg, [32, 4, 16])
            qg_u8, scg_fp8 = _quantize_bwd_nvfp4_tile(yg_blk, row_i32, rk_half * 64, TWO_K, sr_seed, True, USE_PTX)
            tl.store(tl.multiple_of(qa_ptr + row_k + cols32[None, :], [1, 32]), qg_u8, mask=m_mask[:, None])
            sfg_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scg_fp8), SF_PAD)
            tl.store(sfa_u32_ptr + (rm_idx * TWO_RK + rk_half) * 128 + r4 + offs_r32.to(tl.int64) * 4, sfg_u32)

            yu_blk = tl.reshape(dout_scaled * act * (1.0 - tu * tu), [32, 4, 16])
            qu_u8, scu_fp8 = _quantize_bwd_nvfp4_tile(yu_blk, row_i32, K + rk_half * 64, TWO_K, sr_seed, True, USE_PTX)
            tl.store(
                tl.multiple_of(qa_ptr + row_k + K_HALF + cols32[None, :], [1, 32]),
                qu_u8,
                mask=m_mask[:, None],
            )
            sfu_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scu_fp8), SF_PAD)
            tl.store(sfa_u32_ptr + (rm_idx * TWO_RK + RK + rk_half) * 128 + r4 + offs_r32.to(tl.int64) * 4, sfu_u32)
        else:
            rand_id = (row_i32[:, None] * K_HALF + cols32[None, :].to(tl.int32)).to(tl.int32)
            u0, u1, u2, u3 = tl.rand4x(sr_seed, rand_id, n_rounds=7)
            ug = tl.reshape(tl.join(u0, u1), [32, 64])
            uu = tl.reshape(tl.join(u2, u3), [32, 64])

            yg_blk = tl.reshape(dout_scaled * up_val * dact_dg, [32, 4, 16])
            qg_u8, scg_fp8 = _quantize_bwd_nvfp4_tile_fast(yg_blk, ug, USE_PTX)
            tl.store(tl.multiple_of(qa_ptr + row_k + cols32[None, :], [1, 32]), qg_u8, mask=m_mask[:, None])
            sfg_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scg_fp8), SF_PAD)
            tl.store(sfa_u32_ptr + (rm_idx * TWO_RK + rk_half) * 128 + r4 + offs_r32.to(tl.int64) * 4, sfg_u32)

            yu_blk = tl.reshape(dout_scaled * act * (1.0 - tu * tu), [32, 4, 16])
            qu_u8, scu_fp8 = _quantize_bwd_nvfp4_tile_fast(yu_blk, uu, USE_PTX)
            tl.store(
                tl.multiple_of(qa_ptr + row_k + K_HALF + cols32[None, :], [1, 32]),
                qu_u8,
                mask=m_mask[:, None],
            )
            sfu_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(scu_fp8), SF_PAD)
            tl.store(sfa_u32_ptr + (rm_idx * TWO_RK + RK + rk_half) * 128 + r4 + offs_r32.to(tl.int64) * 4, sfu_u32)

    tl.store(dw_ptr + out_row, dw_acc, mask=m_mask)


def _resolve_glu_bwd_dw_rkloop_schedule(total_m: int, num_experts: int, num_sms: int) -> tuple[str, int, int]:
    """Select ``(mode, grid_x, rk_num_stages)`` for algebraic-``dw`` glu_bwd.

    Matches RTX PRO 6000 Blackwell silicon winners:
    - ``total_m <= 16384``: 1-tile-per-CTA, ``RK_NUM_STAGES=3``
    - ``16384 < total_m < 49152``: 1-tile-per-CTA, ``RK_NUM_STAGES=2``
    - ``total_m >= 49152``: persistent ``min(564, 3 * num_sms)``, ``RK_NUM_STAGES=1``
    """
    if total_m <= 16384:
        return ("1tile", triton.cdiv(total_m, 32) + num_experts, 3)
    if total_m < 49152:
        return ("1tile", triton.cdiv(total_m, 32) + num_experts, 2)
    return ("persistent", max(1, min(564, 3 * num_sms)), 1)


def _launch_fused_softcapped_glu_bwd_dw_rkloop(
    gu_c: torch.Tensor,
    gu_sc_c: torch.Tensor,
    d_mid_c: torch.Tensor,
    rw_c: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    amax_dmid_i32: torch.Tensor,
    pts_dgu: torch.Tensor,
    qdgu_u8: torch.Tensor,
    sfa_blocked: torch.Tensor,
    dw_out: torch.Tensor,
    offs_c: torch.Tensor,
    seed_counter: torch.Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    grad_bound: float,
    total_m: int,
    k_mid: int,
    num_experts: int,
    num_sms: int,
    saved_fp8_gu: bool,
    has_rw: bool,
    use_ms_eden: bool,
) -> None:
    if (
        not use_ms_eden
        and _can_use_sm120_moe_aux_cute(d_mid_c.device)
        and total_m > 0
        and (total_m * (k_mid // 16)) % 32 == 0
        and d_mid_c.dtype == torch.bfloat16
        and (saved_fp8_gu or gu_c.dtype == torch.bfloat16)
        and (not has_rw or rw_c.dtype in (torch.float32, torch.bfloat16))
        and d_mid_c.data_ptr() % 16 == 0
        and gu_c.data_ptr() % 16 == 0
        and qdgu_u8.data_ptr() % 16 == 0
        and sfa_blocked.data_ptr() % 16 == 0
        and (not saved_fp8_gu or gu_sc_c.data_ptr() % 4 == 0)
    ):
        rw_is_bf16 = has_rw and rw_c.dtype == torch.bfloat16
        compiled = _get_or_compile_glu_bwd_nvfp4_sm120(
            k_mid, num_experts, saved_fp8_gu, has_rw, True, True, rw_is_bf16
        )
        if compiled is not None:
            gu_u32 = gu_c.view(torch.uint8).view(torch.uint32) if saved_fp8_gu else gu_c.view(torch.uint32)
            compiled(
                gu_u32,
                d_mid_c.view(torch.uint32),
                wt_g_ratio,
                amax_dmid_i32,
                pts_dgu,
                qdgu_u8.view(torch.uint32),
                sfa_blocked.view(torch.uint8).view(torch.uint32).reshape(-1),
                offs_c,
                seed_counter,
                float(gate_cap),
                float(up_cap),
                float(grad_bound),
                gu_sc_c.view(torch.uint32) if saved_fp8_gu else None,
                rw_c if has_rw else None,
                dw_out,
            )
            return
    mode, grid_x, rk_stages = _resolve_glu_bwd_dw_rkloop_schedule(total_m, num_experts, num_sms)
    if mode == "1tile":
        _fused_softcapped_glu_bwd_dw_rkloop_1tile_kernel[(grid_x,)](
            gu_c,
            gu_sc_c,
            d_mid_c,
            rw_c,
            wt_g_ratio,
            amax_dmid_i32,
            pts_dgu,
            qdgu_u8,
            sfa_blocked,
            dw_out,
            offs_c,
            seed_counter,
            float(gate_cap),
            float(up_cap),
            float(grad_bound),
            K=k_mid,
            NUM_EXPERTS=num_experts,
            SAVED_FP8_GU=saved_fp8_gu,
            HAS_ROW_WEIGHT=has_rw,
            USE_G_RATIO=True,
            USE_MS_EDEN=use_ms_eden,
            RK_NUM_STAGES=rk_stages,
            SF_PAD=0,
            num_warps=8,
            num_stages=2,
        )
    else:
        _fused_softcapped_glu_bwd_dw_rkloop_kernel[(grid_x,)](
            gu_c,
            gu_sc_c,
            d_mid_c,
            rw_c,
            wt_g_ratio,
            amax_dmid_i32,
            pts_dgu,
            qdgu_u8,
            sfa_blocked,
            dw_out,
            offs_c,
            seed_counter,
            float(gate_cap),
            float(up_cap),
            float(grad_bound),
            K=k_mid,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=grid_x,
            SAVED_FP8_GU=saved_fp8_gu,
            HAS_ROW_WEIGHT=has_rw,
            USE_G_RATIO=True,
            USE_MS_EDEN=use_ms_eden,
            RK_NUM_STAGES=rk_stages,
            SF_PAD=0,
            num_warps=8,
            num_stages=2,
        )


@triton.jit(do_not_specialize=["n_elements"])
def _reduce_f32_amax_to_i32_kernel(
    x_ptr,
    out_i32_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Reduce non-negative FP32 ``mRowAmax [N_tiles, M]`` into a 1-element int32 bitcast slot."""
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK_SIZE
    n_el = n_elements.to(tl.int64)
    local_max = tl.zeros((), dtype=tl.float32)
    base = pid * BLOCK_SIZE
    offs_blk = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    while base < n_el:
        offs = base + offs_blk
        vals = tl.load(x_ptr + offs, mask=offs < n_el, other=0.0)
        local_max = tl.maximum(local_max, tl.max(vals, axis=0))
        base += stride
    tl.atomic_max(out_i32_ptr, local_max.to(tl.int32, bitcast=True))


if _HAS_QUACK_SM120_EPI:

    class _Nvfp4EpiMixin(ComposableEpiMixin):
        """Apply the ordinary NVFP4 GEMM's scalar alpha in the register epilogue."""

        _epi_ops = (Scalar("alpha"),)

        @mlir_namedtuple
        class EpilogueArguments(NamedTuple):
            alpha: Float32 | cute.Tensor | None = None
            rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN

        def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
            self.rounding_mode = args.rounding_mode
            return self.EpilogueParams(**self._epi_ops_to_params_dict(args))

        @cute.jit
        def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
            if const_expr(hasattr(params, "alpha") and params.alpha is not None):
                a = _quack_utils.load_scalar_or_pointer(params.alpha)
                tRS_rD.store(tRS_rD.load() * a)
            return ()

    class _GemmNvfp4Sm120(_Nvfp4EpiMixin, GemmSm120):
        pass

    class _RaggedTailMmaMixin:
        """Skip upper-64-row MMA atoms when their activation scales are all zero."""

        @cute.jit
        def _ragged_gemm_kblock(self, tiled_mma, acc, tCrA, tCrSFA, tCrB, tCrSFB, k):
            m_atoms = cute.size(acc, mode=[1])
            n_atoms = cute.size(acc, mode=[2])
            for m in cutlass.range_constexpr(m_atoms):
                skip_m = Boolean(False)
                if const_expr(m >= m_atoms // 2):
                    scale_bits = cute.recast_tensor(tCrSFA[None, m, k], cutlass.Uint8)
                    scale_or = Int32(0)
                    for i in cutlass.range_constexpr(cute.size(scale_bits)):
                        scale_or |= scale_bits[i].to(Int32)
                    skip_m = cute.arch.vote_all_sync(scale_or == 0)
                if not skip_m:
                    for n in cutlass.range_constexpr(n_atoms):
                        acc_mn = acc[None, m, n]
                        cute.gemm(
                            tiled_mma,
                            acc_mn,
                            [tCrA[None, m, k], tCrSFA[None, m, k]],
                            [tCrB[None, n, k], tCrSFB[None, n, k]],
                            acc_mn,
                        )

        @cute.jit
        def mma(
            self,
            ab_pipeline: cutlass.pipeline.PipelineAsync,
            ab_read_state: cutlass.pipeline.PipelineState,
            tiled_mma: cute.TiledMma,
            acc: cute.Tensor,
            k_tile_cnt: Int32,
            copy_block: Callable,
            smem_tiled_copy_B: cute.TiledCopy,
            tCsB_copy_view: cute.Tensor,
            tCrA: cute.Tensor,
            tCrB: cute.Tensor,
            k_tile_start: Int32 = 0,
            tCrSFA: cute.Tensor | None = None,
            tCrSFB: cute.Tensor | None = None,
            copy_sf_block: Callable | None = None,
            sf_valid_insts_last_tile: Int32 | None = None,
        ) -> cutlass.pipeline.PipelineState:
            """Run the stock K pipeline while removing only zero-scaled upper MMA atoms."""
            acc.fill(0.0)
            tCrB_copy_view = self._retile_b(smem_tiled_copy_B, tCrB)
            load_sB = functools.partial(cute.copy, smem_tiled_copy_B)

            num_k_blocks = cute.size(tCrA, mode=[2])
            kt = Int32(k_tile_start)
            peek_ab_full_status = Boolean(True)
            if k_tile_cnt > 0:
                peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
            ab_pipeline.consumer_wait(ab_read_state, peek_ab_full_status)

            stage = ab_read_state.index
            tCsB_p = tCsB_copy_view[None, None, None, stage]
            copy_block(stage, 0, kt)
            load_sB(tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
            if const_expr(copy_sf_block is not None):
                copy_sf_block(stage, 0)

            for _k_tile in cutlass.range(k_tile_cnt - 1, unroll=1):
                for k in cutlass.range_constexpr(num_k_blocks):
                    k_next = 0 if k + 1 == num_k_blocks else k + 1
                    if const_expr(k == num_k_blocks - 1):
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        ab_pipeline.consumer_release(ab_read_state)
                        ab_read_state.advance()
                        peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_read_state)
                        stage = ab_read_state.index
                        tCsB_p = tCsB_copy_view[None, None, None, stage]
                        ab_pipeline.consumer_wait(ab_read_state, peek_ab_full_status)
                    copy_block(stage, k_next, kt + 1 if k == num_k_blocks - 1 else kt)
                    load_sB(tCsB_p[None, None, k_next], tCrB_copy_view[None, None, k_next])
                    if const_expr(copy_sf_block is not None):
                        copy_sf_block(stage, k_next)
                    self._ragged_gemm_kblock(tiled_mma, acc, tCrA, tCrSFA, tCrB, tCrSFB, k)
                kt += 1

            if k_tile_cnt > 0:
                for k in cutlass.range_constexpr(num_k_blocks):
                    k_next = 0 if k + 1 == num_k_blocks else k + 1
                    if const_expr(k == num_k_blocks - 1):
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp()
                        ab_pipeline.consumer_release(ab_read_state)
                        ab_read_state.advance()
                    if const_expr(k_next > 0):
                        copy_block(stage, k_next, kt)
                        load_sB(tCsB_p[None, None, k_next], tCrB_copy_view[None, None, k_next])
                        if const_expr(copy_sf_block is not None):
                            copy_sf_block(stage, k_next)
                    if const_expr(sf_valid_insts_last_tile is None) or k < sf_valid_insts_last_tile:
                        self._ragged_gemm_kblock(tiled_mma, acc, tCrA, tCrSFA, tCrB, tCrSFB, k)

            return ab_read_state

    class _GemmRaggedTailSm120(_RaggedTailMmaMixin, _GemmNvfp4Sm120):
        pass


if _HAS_QUACK_SM120_EPI:

    class _WeightedAmaxEpiMixin(ComposableEpiMixin):
        """Fuses bit-exact ``max_c |w[r] * bf16(d_mid[r, c])|`` per ``(row, n_tile)`` in SM120 register epilogue."""

        _epi_ops = (
            Scalar("alpha"),
            ColVecLoad("mRowWeights"),
            ColVecReduce("mRowAmax", combine="max_abs"),
        )

        @mlir_namedtuple
        class EpilogueArguments(NamedTuple):
            alpha: Float32 | cute.Tensor | None = None
            mRowWeights: cute.Tensor | None = None
            mRowAmax: cute.Tensor | None = None
            rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN

        def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
            self.rounding_mode = args.rounding_mode
            return self.EpilogueParams(**self._epi_ops_to_params_dict(args))

        @cute.jit
        def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
            if const_expr(hasattr(params, "alpha") and params.alpha is not None):
                a = _quack_utils.load_scalar_or_pointer(params.alpha)
                tRS_rD.store(tRS_rD.load() * a)
            tDrW = epi_loop_tensors["mRowWeights"]
            tDrAmax = epi_loop_tensors["mRowAmax"]
            for i in cutlass.range(cute.size(tRS_rD), unroll_full=True):
                d_bf16_f32 = tRS_rD[i].to(cutlass.BFloat16).to(Float32)
                v = d_bf16_f32 * tDrW[i]
                tDrAmax[i] = cute.arch.fmax(tDrAmax[i], v, abs=True)
            return ()

    class _GemmWeightedAmaxSm120(_WeightedAmaxEpiMixin, GemmSm120):
        pass

    class _GemmWeightedAmaxRaggedTailSm120(_RaggedTailMmaMixin, _GemmWeightedAmaxSm120):
        pass


def _sm120_zero_spill_reg_post_init(gemm_obj) -> None:
    """Rebalance SM120 CTA registers (24 load + 240 mma = 64,512 = 384*168) to eliminate stack spills."""
    gemm_obj.num_regs_load = 24
    gemm_obj.num_regs_mma = 240


def _quack_source_paths() -> list[Path]:
    paths = [Path(__file__)]
    if _quack_gemm is not None and getattr(_quack_gemm, "__file__", None):
        paths.append(Path(_quack_gemm.__file__).resolve().parent)
    return paths


def _get_or_compile_ragged_tail_nvfp4_sm120(is_dynamic_persistent: bool = True):
    """Compile the ordinary BF16-output NVFP4 GEMM with padded upper-tail MMA removal."""
    if not _HAS_QUACK_SM120_EPI:
        return None
    cached = _w4a4_ragged_gemm_cache.get(is_dynamic_persistent)
    if cached is not None:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None

    def _compile():
        mA, mB, mD, mC, _m, _n, _k, l_dim = _quack_make_fake_gemm_tensors(
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            cutlass.BFloat16,
            None,
            "k",
            "k",
            "n",
            None,
            varlen_m=True,
            varlen_k=False,
            gather_A=False,
            batched=True,
            b_kn=False,
        )
        epi_args = _GemmRaggedTailSm120.EpilogueArguments(
            alpha=make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=4),
            rounding_mode=None,
        )
        sched_args = _quack_make_fake_scheduler_args(False, False, l_dim, has_ag=False)
        varlen_args = _quack_make_fake_varlen_args(True, False, False, _m)
        mSFA = _quack_make_fake_sf_tensor(cutlass.Float8E4M3FN, 1)
        mSFB = _quack_make_fake_sf_tensor(cutlass.Float8E4M3FN, l_dim)
        return _quack_compile_gemm_kernel(
            _GemmRaggedTailSm120,
            cutlass.Float4E2M1FN,
            (128, 128),
            (1, 1, 1),
            True,
            True,
            False,
            is_dynamic_persistent,
            (12, 0),
            mA,
            mB,
            mD,
            mC,
            epi_args,
            sched_args,
            varlen_args,
            post_init=_sm120_zero_spill_reg_post_init,
            mSFA=mSFA,
            mSFB=mSFB,
            sf_vec_size=16,
        )

    compiled = load_or_compile_cute_dsl(
        "sm120_w4a4_ragged_tail",
        (is_dynamic_persistent, "r24_240"),
        _quack_source_paths(),
        _compile,
    )
    _w4a4_ragged_gemm_cache[is_dynamic_persistent] = compiled
    return compiled


def _get_or_compile_weighted_amax_nvfp4_sm120(total_m: int, is_dynamic_persistent: bool = True):
    """Compile and cache ``_GemmWeightedAmaxSm120`` once with symbolic dims (safe against stream capture)."""
    if not _HAS_QUACK_SM120_EPI:
        return None
    ragged = moe_ragged_tail_tile_enabled(total_m)
    key = (is_dynamic_persistent, ragged)
    cached = _w4a4_weighted_amax_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None

    def _compile():
        gemm_cls = _GemmWeightedAmaxRaggedTailSm120 if ragged else _GemmWeightedAmaxSm120
        mA, mB, mD, mC, m, _n, _k, l_dim = _quack_make_fake_gemm_tensors(
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            cutlass.BFloat16,
            None,
            "k",
            "k",
            "n",
            None,
            varlen_m=True,
            varlen_k=False,
            gather_A=False,
            batched=True,
            b_kn=False,
        )
        n_tiles = cute.sym_int()
        epi_args = _GemmWeightedAmaxSm120.EpilogueArguments(
            alpha=make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=4),
            mRowWeights=_quack_fake_tensor(Float32, (m,), 1),
            mRowAmax=_quack_fake_tensor(Float32, (m, n_tiles), 1, leading_dim=0),
            rounding_mode=None,
        )
        sched_args = _quack_make_fake_scheduler_args(False, False, l_dim, has_ag=False)
        varlen_args = _quack_make_fake_varlen_args(True, False, False, m)
        mSFA = _quack_make_fake_sf_tensor(cutlass.Float8E4M3FN, 1)
        mSFB = _quack_make_fake_sf_tensor(cutlass.Float8E4M3FN, l_dim)
        return _quack_compile_gemm_kernel(
            gemm_cls,
            cutlass.Float4E2M1FN,
            (128, 128),
            (1, 1, 1),
            True,
            True,
            False,
            is_dynamic_persistent,
            (12, 0),
            mA,
            mB,
            mD,
            mC,
            epi_args,
            sched_args,
            varlen_args,
            post_init=_sm120_zero_spill_reg_post_init,
            mSFA=mSFA,
            mSFB=mSFB,
            sf_vec_size=16,
        )

    compiled = load_or_compile_cute_dsl(
        "sm120_w4a4_weighted_amax",
        (is_dynamic_persistent, ragged, "r24_240"),
        _quack_source_paths(),
        _compile,
    )
    _w4a4_weighted_amax_cache[key] = compiled
    return compiled


if _HAS_QUACK_SM120_EPI:

    class _TokIdxRegLoad(EpiOp):
        """Load varlen-sliced ``Int64`` token indices into registers (zero SMEM, zero barrier)."""

        def param_fields(self):
            return [(self.name, cute.Tensor, None)]

        def to_params(self, gemm, args):
            return {self.name: getattr(args, self.name)}

        @cute.jit
        def begin(self, gemm, param, smem_tensor, ctx):
            mTokIdx = cute.domain_offset((ctx.varlen_manager.params.cu_seqlens_m[ctx.batch_idx],), param)
            tile_M = ctx.tile_M
            coord_m = ctx.tile_coord_mnkl[0]
            limit_m = min(ctx.varlen_manager.len_m(ctx.batch_idx) - coord_m * tile_M, tile_M)
            gTok = cute.local_tile(mTokIdx, (tile_M,), (coord_m,))
            tDcD = ctx.partition_for_epilogue_fn(cute.make_identity_tensor((tile_M, ctx.tile_N)))
            tDcD_0 = tDcD[None, None, None, 0, 0]
            epi_m_cnt = const_expr(cute.size(tDcD, mode=[3]))
            if const_expr(epi_m_cnt == 1 and cute.size(tDcD_0) == 16):
                rTok = cute.make_rmem_tensor(4, Int64)
                rValidM = cute.make_rmem_tensor(4, Boolean)
                row_idx_map = (0, 2, 8, 10)
                for r in cutlass.range_constexpr(4):
                    m_loc = tDcD_0[row_idx_map[r]][0]
                    v = m_loc < limit_m
                    rValidM[r] = v
                    rTok[r] = Int64(gTok[m_loc]) if v else Int64(0)
                return (gTok, limit_m, rTok, rValidM, None, None)
            if const_expr(epi_m_cnt == 2 and cute.size(tDcD_0) == 16):
                rTok0 = cute.make_rmem_tensor(4, Int64)
                rValidM0 = cute.make_rmem_tensor(4, Boolean)
                rTok1 = cute.make_rmem_tensor(4, Int64)
                rValidM1 = cute.make_rmem_tensor(4, Boolean)
                tDcD_1 = tDcD[None, None, None, 1, 0]
                row_idx_map = (0, 2, 8, 10)
                for r in cutlass.range_constexpr(4):
                    m0 = tDcD_0[row_idx_map[r]][0]
                    v0 = m0 < limit_m
                    rValidM0[r] = v0
                    rTok0[r] = Int64(gTok[m0]) if v0 else Int64(0)
                    m1 = tDcD_1[row_idx_map[r]][0]
                    v1 = m1 < limit_m
                    rValidM1[r] = v1
                    rTok1[r] = Int64(gTok[m1]) if v1 else Int64(0)
                return (gTok, limit_m, rTok0, rValidM0, rTok1, rValidM1)
            return (gTok, limit_m, None, None, None, None)

        def begin_loop(self, gemm, state, epi_coord):
            gTok, limit_m, rTok0, rValidM0, rTok1, rValidM1 = state
            if const_expr(rTok1 is not None and epi_coord[0] == 1):
                return (gTok, limit_m, rTok1, rValidM1)
            return (gTok, limit_m, rTok0, rValidM0)

    class _ScatterAddBf16Out(EpiOp):
        """Direct register-to-global ``REDG.E.ADD.BF16x2`` scatter-add into ``mOut[tok, col]`` with ``mD=None``."""

        def param_fields(self):
            return [(self.name, cute.Tensor, None)]

        def to_params(self, gemm, args):
            return {self.name: getattr(args, self.name)}

        @cute.jit
        def begin(self, gemm, param, smem_tensor, ctx):
            tile_M = ctx.tile_M
            tile_N = ctx.tile_N
            coord_n = ctx.tile_coord_mnkl[1]
            n_total = cute.size(param, mode=[1])
            limit_n = min(n_total - coord_n * tile_N, tile_N)
            n_base = coord_n * tile_N
            tDcD = ctx.partition_for_epilogue_fn(cute.make_identity_tensor((tile_M, tile_N)))
            return (tDcD, limit_n, n_base)

        def begin_loop(self, gemm, state, epi_coord):
            tDcD, limit_n, n_base = state
            return (tDcD[None, None, None, epi_coord[0], epi_coord[1]], limit_n, n_base)

        @cute.jit
        def scatter_subtile(self, gemm, mOut, tok_state, out_state, tRS_rD):
            gTok, limit_m, rTok, rValidM = tok_state
            tDcD_cur, limit_n, n_base = out_state
            total_elems = const_expr(cute.size(tRS_rD))
            if const_expr(rTok is not None and total_elems == 16):
                n_loc0 = tDcD_cur[0][1]
                n_loc1 = tDcD_cur[4][1]
                vn0 = n_loc0 < limit_n
                vn1 = n_loc1 < limit_n
                row_bases = (0, 2, 8, 10)
                for r in cutlass.range_constexpr(4):
                    if rValidM[r]:
                        tok = rTok[r]
                        b = const_expr(row_bases[r])
                        if vn0:
                            ptr0 = _quack_utils.elem_pointer(mOut, (tok, n_base + n_loc0))
                            p0 = cute.make_rmem_tensor(2, BFloat16)
                            p0[0] = BFloat16(tRS_rD[b])
                            p0[1] = BFloat16(tRS_rD[b + 1])
                            cute.arch.atomic_add(ptr0, p0.load(), sem="relaxed", scope="gpu")
                        if vn1:
                            ptr1 = _quack_utils.elem_pointer(mOut, (tok, n_base + n_loc1))
                            p1 = cute.make_rmem_tensor(2, BFloat16)
                            p1[0] = BFloat16(tRS_rD[b + 4])
                            p1[1] = BFloat16(tRS_rD[b + 5])
                            cute.arch.atomic_add(ptr1, p1.load(), sem="relaxed", scope="gpu")
            else:
                num_pairs = const_expr(total_elems // 2)
                for p in cutlass.range_constexpr(num_pairs):
                    i0 = const_expr(2 * p)
                    i1 = const_expr(2 * p + 1)
                    coord0 = tDcD_cur[i0]
                    m_loc = coord0[0]
                    n_loc = coord0[1]
                    if m_loc < limit_m and n_loc < limit_n:
                        tok = Int64(gTok[m_loc])
                        ptr = _quack_utils.elem_pointer(mOut, (tok, n_base + n_loc))
                        pair = cute.make_rmem_tensor(2, BFloat16)
                        pair[0] = BFloat16(tRS_rD[i0])
                        pair[1] = BFloat16(tRS_rD[i1])
                        cute.arch.atomic_add(ptr, pair.load(), sem="relaxed", scope="gpu")

    _scatter_bf16_out_op = _ScatterAddBf16Out("mOut")

    class _ScatterAddBf16EpiMixin(ComposableEpiMixin):
        """Fuses optional ``mRowWeights`` scale + direct ``REDG.E.ADD.BF16x2`` scatter-add into SM120 NVFP4 GEMM."""

        _epi_ops = (
            Scalar("alpha"),
            ColVecLoad("mRowWeights"),
            _TokIdxRegLoad("mTokIdx"),
            _scatter_bf16_out_op,
        )

        @mlir_namedtuple
        class EpilogueArguments(NamedTuple):
            alpha: Float32 | cute.Tensor | None = None
            mRowWeights: cute.Tensor | None = None
            mTokIdx: cute.Tensor | None = None
            mOut: cute.Tensor | None = None
            rounding_mode: cutlass.Constexpr[int] = RoundingMode.RN

        def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
            self.rounding_mode = args.rounding_mode
            return self.EpilogueParams(**self._epi_ops_to_params_dict(args))

        @cute.jit
        def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
            if const_expr(hasattr(params, "alpha") and params.alpha is not None):
                a = _quack_utils.load_scalar_or_pointer(params.alpha)
                tRS_rD.store(tRS_rD.load() * a)
            tDrW = epi_loop_tensors.get("mRowWeights")
            if const_expr(tDrW is not None):
                tRS_rD.store(tRS_rD.load() * tDrW.load())
            _scatter_bf16_out_op.scatter_subtile(
                self, params.mOut, epi_loop_tensors["mTokIdx"], epi_loop_tensors["mOut"], tRS_rD
            )
            return ()

    class _GemmScatterAddBf16Sm120(_ScatterAddBf16EpiMixin, GemmSm120):
        @cute.jit
        def epilogue(
            self,
            params,
            epi_smem_tensors,
            epi_pipeline,
            epi_store_pipeline,
            epi_read_state,
            epi_producer_state,
            epi_tile,
            load_acc_subtile,
            tRS_rD,
            tRS_rC,
            tiled_copy_t2r,
            tiled_copy_r2s,
            tRS_sD,
            tiled_copy_s2r,
            tSR_rC,
            tSR_sC,
            copy_D,
            copy_C,
            tile_coord_mnkl,
            varlen_manager,
            epilogue_barrier,
            tile_scheduler,
            tidx,
            is_tma_warp,
        ):
            """Barrier-free register-to-REDG epilogue when ``mD=None, mC=None, split_k=1``."""
            epi_tile_shape = cute.zipped_divide(cute.make_layout(self.cta_tile_shape_mnk[:2]), epi_tile).shape[1]
            epi_tile_layout = cute.make_ordered_layout(
                epi_tile_shape, order=(0, 1) if const_expr(self.epi_m_major) else (1, 0)
            )
            epi_tile_num = cute.size(epi_tile_shape)
            epi_tensors = self.epi_begin(
                params,
                epi_smem_tensors,
                epi_tile,
                tiled_copy_t2r,
                tiled_copy_r2s,
                tile_coord_mnkl,
                varlen_manager,
                epilogue_barrier,
                tidx,
                tRS_rD.layout,
            )
            alpha_val = None
            if const_expr(hasattr(params, "alpha") and params.alpha is not None):
                alpha_val = _quack_utils.load_scalar_or_pointer(params.alpha)
            for epi_idx in cutlass.range_constexpr(epi_tile_num):
                epi_coord = epi_tile_layout.get_hier_coord(epi_idx)
                load_acc_subtile(tRS_rD, epi_coord)
                epi_loop_tensors = self.epi_begin_loop(params, epi_tensors, epi_coord)
                if const_expr(alpha_val is not None):
                    tRS_rD.store(tRS_rD.load() * alpha_val)
                tDrW = epi_loop_tensors.get("mRowWeights")
                if const_expr(tDrW is not None):
                    tRS_rD.store(tRS_rD.load() * tDrW.load())
                _scatter_bf16_out_op.scatter_subtile(
                    self, params.mOut, epi_loop_tensors["mTokIdx"], epi_loop_tensors["mOut"], tRS_rD
                )
            return epi_read_state, epi_producer_state

    class _GemmScatterAddBf16RaggedTailSm120(_RaggedTailMmaMixin, _GemmScatterAddBf16Sm120):
        pass


def _get_or_compile_scatter_bf16_nvfp4_sm120(has_rw: bool, total_m: int, is_dynamic_persistent: bool = True):
    """Compile and cache ``_GemmScatterAddBf16Sm120`` once with symbolic dims (safe against stream capture)."""
    if not _HAS_QUACK_SM120_EPI:
        return None
    ragged = moe_ragged_tail_tile_enabled(total_m)
    key = (has_rw, is_dynamic_persistent, ragged)
    cached = _w4a4_scatter_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None

    def _compile():
        gemm_cls = _GemmScatterAddBf16RaggedTailSm120 if ragged else _GemmScatterAddBf16Sm120
        mA, mB, _, mC, m, n, _k, l_dim = _quack_make_fake_gemm_tensors(
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            None,
            None,
            "k",
            "k",
            "n",
            None,
            varlen_m=True,
            varlen_k=False,
            gather_A=False,
            batched=True,
            b_kn=False,
        )
        n_tok = cute.sym_int()
        mOut = _quack_fake_tensor(BFloat16, (n_tok, n), 8, leading_dim=1)
        mTokIdx = _quack_fake_tensor(Int64, (m,), 1)
        mRW = _quack_fake_tensor(Float32, (m,), 1) if has_rw else None
        epi_args = _GemmScatterAddBf16Sm120.EpilogueArguments(
            alpha=make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=4),
            mRowWeights=mRW,
            mTokIdx=mTokIdx,
            mOut=mOut,
            rounding_mode=None,
        )
        sched_args = _quack_make_fake_scheduler_args(False, False, l_dim, has_ag=False)
        varlen_args = _quack_make_fake_varlen_args(True, False, False, m)
        mSFA = _quack_make_fake_sf_tensor(cutlass.Float8E4M3FN, 1)
        mSFB = _quack_make_fake_sf_tensor(cutlass.Float8E4M3FN, l_dim)
        return _quack_compile_gemm_kernel(
            gemm_cls,
            cutlass.Float4E2M1FN,
            (128, 128),
            (1, 1, 1),
            True,
            True,
            False,
            is_dynamic_persistent,
            (12, 0),
            mA,
            mB,
            None,
            mC,
            epi_args,
            sched_args,
            varlen_args,
            post_init=_sm120_zero_spill_reg_post_init,
            mSFA=mSFA,
            mSFB=mSFB,
            sf_vec_size=16,
        )

    compiled = load_or_compile_cute_dsl(
        "sm120_w4a4_scatter_bf16",
        (has_rw, is_dynamic_persistent, ragged, "r24_240"),
        _quack_source_paths(),
        _compile,
    )
    _w4a4_scatter_cache[key] = compiled
    return compiled


def _run_quack_sm120_nvfp4_scatter_bf16(
    qa_u8: torch.Tensor,
    w_data_u8: torch.Tensor,
    sfa_blocked: torch.Tensor,
    sfb_blocked: torch.Tensor,
    alpha_t: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    token_idx: torch.Tensor,
    n_tokens: int,
    out_features: int,
    *,
    row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch ``_GemmScatterAddBf16Sm120`` directly into zero-initialized ``[n_tokens, out_features]`` BF16 buffer."""
    assert _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4
    out_bf16 = torch.zeros((n_tokens, out_features), dtype=torch.bfloat16, device=qa_u8.device)
    if qa_u8.shape[0] == 0:
        return out_bf16
    has_rw = row_weights is not None
    swizzle = env_int("HALO_SM120_NVFP4_SWIZZLE", 1)
    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    compiled = _get_or_compile_scatter_bf16_nvfp4_sm120(has_rw, qa_u8.shape[0], is_dynamic)
    assert compiled is not None
    tok_idx_i64 = token_idx.to(torch.int64).contiguous()
    rw_f32 = row_weights.float().contiguous() if has_rw else None
    max_active_clusters = _quack_get_max_active_clusters(1)
    scheduler_args = _quack_make_scheduler_args(max_active_clusters, swizzle, None, None, None)
    varlen_args = _quack_make_varlen_args(cu_seqlens_m, None, None)
    epi_args = _GemmScatterAddBf16Sm120.EpilogueArguments(
        alpha=_quack_scalar_arg(alpha_t, 2, Float32),
        mRowWeights=rw_f32,
        mTokIdx=tok_idx_i64,
        mOut=out_bf16,
        rounding_mode=None,
    )
    compiled(
        qa_u8.view(NVFP4.qdata_dtype),
        w_data_u8.view(NVFP4.qdata_dtype),
        None,
        None,
        epi_args,
        scheduler_args,
        varlen_args,
        sfa_blocked,
        sfb_blocked,
    )
    return out_bf16


if _HAS_QUACK_SM120_EPI:

    def _cute_ptx_tanh_approx(x: Float32) -> Float32:
        return cute.arch.inline_ptx(
            "tanh.approx.f32 {$w0}, {$r0};",
            write_only_types=[Float32],
            read_only_args=[x],
        )

    def _cute_ptx_rcp_full_f32(b: Float32) -> Float32:
        return cute.arch.inline_ptx(
            "div.full.f32 {$w0}, 0f3F800000, {$r0};",
            write_only_types=[Float32],
            read_only_args=[b],
        )

    def _cute_ptx_div_full_f32(a: Float32, b: Float32) -> Float32:
        return cute.arch.inline_ptx(
            "{\n  .reg .f32 va, vb;\n  mov.f32 va, {$r0};\n  mov.f32 vb, {$r1};\n  div.full.f32 {$w0}, va, vb;\n}",
            write_only_types=[Float32],
            read_only_args=[a, b],
        )

    def _cute_ptx_sqrt_approx_ftz_f32(x: Float32) -> Float32:
        return cute.arch.inline_ptx(
            "sqrt.approx.ftz.f32 {$w0}, {$r0};",
            write_only_types=[Float32],
            read_only_args=[x],
        )

    def _cute_ptx_libdevice_tanh_f32(x: Float32) -> Float32:
        """Bit-exact branchless match to CUDA libdevice ``__nv_tanhf`` used by Triton ``tanh``."""
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .pred p_sm, p_sat;\n"
            "  .reg .b32 ax, x2, p, sm, big, sgn;\n"
            "  abs.ftz.f32 ax, {$r0};\n"
            "  setp.ltu.f32 p_sm, ax, 0f3F19999A;\n"
            "  mul.f32 x2, {$r0}, {$r0};\n"
            "  fma.rn.ftz.f32 p, 0f3C80F082, x2, 0fBD563CAE;\n"
            "  fma.rn.ftz.f32 p, p, x2, 0f3E085941;\n"
            "  fma.rn.ftz.f32 p, p, x2, 0fBEAAA9ED;\n"
            "  fma.rn.ftz.f32 p, p, x2, 0f00000000;\n"
            "  fma.rn.ftz.f32 sm, p, {$r0}, {$r0};\n"
            "  mul.f32 big, ax, 0f4038AA3B;\n"
            "  ex2.approx.ftz.f32 big, big;\n"
            "  add.f32 big, big, 0f3F800000;\n"
            "  rcp.approx.ftz.f32 big, big;\n"
            "  fma.rn.ftz.f32 big, big, 0fC0000000, 0f3F800000;\n"
            "  setp.ge.f32 p_sat, ax, 0f41102CB4;\n"
            "  selp.f32 big, 0f3F800000, big, p_sat;\n"
            "  and.b32 sgn, {$r0}, 0x80000000;\n"
            "  or.b32 big, sgn, big;\n"
            "  selp.f32 {$w0}, sm, big, p_sm;\n"
            "}",
            write_only_types=[Float32],
            read_only_args=[x],
        )

    def _cute_ptx_sumsq8_f32(
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        v4: Float32,
        v5: Float32,
        v6: Float32,
        v7: Float32,
    ) -> Float32:
        """Exact 8-element sum-of-squares FMA chain matching Triton ``tl.sum(v * v, axis=2)`` bit-for-bit."""
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .f32 acc;\n"
            "  mul.f32 acc, {$r1}, {$r1};\n"
            "  fma.rn.f32 acc, {$r0}, {$r0}, acc;\n"
            "  fma.rn.f32 acc, {$r2}, {$r2}, acc;\n"
            "  fma.rn.f32 acc, {$r3}, {$r3}, acc;\n"
            "  fma.rn.f32 acc, {$r4}, {$r4}, acc;\n"
            "  fma.rn.f32 acc, {$r5}, {$r5}, acc;\n"
            "  fma.rn.f32 acc, {$r6}, {$r6}, acc;\n"
            "  fma.rn.f32 {$w0}, {$r7}, {$r7}, acc;\n"
            "}",
            write_only_types=[Float32],
            read_only_args=[v0, v1, v2, v3, v4, v5, v6, v7],
        )

    def _cute_ptx_dot8_f32(
        a0: Float32,
        a1: Float32,
        a2: Float32,
        a3: Float32,
        a4: Float32,
        a5: Float32,
        a6: Float32,
        a7: Float32,
        b0: Float32,
        b1: Float32,
        b2: Float32,
        b3: Float32,
        b4: Float32,
        b5: Float32,
        b6: Float32,
        b7: Float32,
    ) -> Float32:
        """Exact 8-element dot-product FMA chain matching Triton ``tl.sum(a * b, axis=2)`` bit-for-bit."""
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .f32 acc;\n"
            "  mul.f32 acc, {$r1}, {$r9};\n"
            "  fma.rn.f32 acc, {$r0}, {$r8}, acc;\n"
            "  fma.rn.f32 acc, {$r2}, {$r10}, acc;\n"
            "  fma.rn.f32 acc, {$r3}, {$r11}, acc;\n"
            "  fma.rn.f32 acc, {$r4}, {$r12}, acc;\n"
            "  fma.rn.f32 acc, {$r5}, {$r13}, acc;\n"
            "  fma.rn.f32 acc, {$r6}, {$r14}, acc;\n"
            "  fma.rn.f32 {$w0}, {$r7}, {$r15}, acc;\n"
            "}",
            write_only_types=[Float32],
            read_only_args=[a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7],
        )

    def _cute_ptx_triton_sigmoid_f32(x: Float32) -> Float32:
        """Bit-exact match to Triton ``tl.sigmoid(x)`` (``1 / (1 + ex2(-x * log2(e)))``)."""
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b32 t;\n"
            "  sub.f32 t, 0f00000000, {$r0};\n"
            "  mul.f32 t, t, 0f3FB8AA3B;\n"
            "  ex2.approx.f32 t, t;\n"
            "  add.f32 t, t, 0f3F800000;\n"
            "  div.full.f32 {$w0}, 0f3F800000, t;\n"
            "}",
            write_only_types=[Float32],
            read_only_args=[x],
        )

    def _cute_ptx_ld_v4_u32_ef(ptr):
        return cute.arch.inline_ptx(
            "ld.global.nc.L1::evict_first.v4.u32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
            write_only_types=[Uint32, Uint32, Uint32, Uint32],
            read_only_args=[ptr.toint()],
        )

    def _cute_ptx_ld_v4_u32_el(ptr):
        return cute.arch.inline_ptx(
            "ld.global.nc.L1::evict_last.v4.u32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
            write_only_types=[Uint32, Uint32, Uint32, Uint32],
            read_only_args=[ptr.toint()],
        )

    def _cute_ptx_ld_v4_f32_el(ptr):
        return cute.arch.inline_ptx(
            "ld.global.nc.L1::evict_last.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
            write_only_types=[Float32, Float32, Float32, Float32],
            read_only_args=[ptr.toint()],
        )

    def _cute_ptx_st_v4_u32(ptr, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32) -> None:
        cute.arch.inline_ptx(
            "st.global.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
            read_only_args=[ptr.toint(), v0, v1, v2, v3],
        )

    def _cute_ptx_st_v4_u32_cs(ptr, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32) -> None:
        cute.arch.inline_ptx(
            "st.global.cs.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
            read_only_args=[ptr.toint(), v0, v1, v2, v3],
        )

    def _cute_ptx_unpack_bf16x2_to_f32x2(u32_val: Uint32):
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b16 h0, h1;\n"
            "  mov.b32 {h0, h1}, {$r0};\n"
            "  cvt.f32.bf16 {$w0}, h0;\n"
            "  cvt.f32.bf16 {$w1}, h1;\n"
            "}",
            write_only_types=[Float32, Float32],
            read_only_args=[u32_val],
        )

    def _cute_ptx_pack_4xe4m3_to_u32(a0: Float32, a1: Float32, a2: Float32, a3: Float32) -> Uint32:
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b16 h0, h1;\n"
            "  cvt.rn.satfinite.e4m3x2.f32 h0, {$r1}, {$r0};\n"
            "  cvt.rn.satfinite.e4m3x2.f32 h1, {$r3}, {$r2};\n"
            "  mov.b32 {$w0}, {h0, h1};\n"
            "}",
            write_only_types=[Uint32],
            read_only_args=[a0, a1, a2, a3],
        )

    def _cute_ptx_f32_to_e4m3_u8(x: Float32) -> Uint32:
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b16 h;\n"
            "  cvt.rn.satfinite.e4m3x2.f32 h, {$r0}, {$r0};\n"
            "  cvt.u32.u16 {$w0}, h;\n"
            "  and.b32 {$w0}, {$w0}, 255;\n"
            "}",
            write_only_types=[Uint32],
            read_only_args=[x],
        )

    def _cute_ptx_e4m3_u8_to_f32(u8_in_u32: Uint32) -> Float32:
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b16 h_e4, h_f16;\n"
            "  .reg .b32 p_f16;\n"
            "  cvt.u16.u32 h_e4, {$r0};\n"
            "  cvt.rn.f16x2.e4m3x2 p_f16, h_e4;\n"
            "  mov.b32 {h_f16, _}, p_f16;\n"
            "  cvt.f32.f16 {$w0}, h_f16;\n"
            "}",
            write_only_types=[Float32],
            read_only_args=[u8_in_u32],
        )

    def _cute_ptx_unpack_4xe4m3_u32_to_f32x4(packed_u32: Uint32):
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b16 h_lo, h_hi, f0, f1, f2, f3;\n"
            "  .reg .b32 p0, p1;\n"
            "  mov.b32 {h_lo, h_hi}, {$r0};\n"
            "  cvt.rn.f16x2.e4m3x2 p0, h_lo;\n"
            "  cvt.rn.f16x2.e4m3x2 p1, h_hi;\n"
            "  mov.b32 {f0, f1}, p0;\n"
            "  mov.b32 {f2, f3}, p1;\n"
            "  cvt.f32.f16 {$w0}, f0;\n"
            "  cvt.f32.f16 {$w1}, f1;\n"
            "  cvt.f32.f16 {$w2}, f2;\n"
            "  cvt.f32.f16 {$w3}, f3;\n"
            "}",
            write_only_types=[Float32, Float32, Float32, Float32],
            read_only_args=[packed_u32],
        )

    def _cute_ptx_pack_8xe2m1_to_u32(
        x0: Float32,
        x1: Float32,
        x2: Float32,
        x3: Float32,
        x4: Float32,
        x5: Float32,
        x6: Float32,
        x7: Float32,
    ) -> Uint32:
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b8 b0, b1, b2, b3;\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b0, {$r1}, {$r0};\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b1, {$r3}, {$r2};\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b2, {$r5}, {$r4};\n"
            "  cvt.rn.satfinite.e2m1x2.f32 b3, {$r7}, {$r6};\n"
            "  mov.b32 {$w0}, {b0, b1, b2, b3};\n"
            "}",
            write_only_types=[Uint32],
            read_only_args=[x0, x1, x2, x3, x4, x5, x6, x7],
        )

    def _cute_ptx_decode_8xe2m1_u32_to_f32x8(packed_u32: Uint32):
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b8 b0, b1, b2, b3;\n"
            "  .reg .b32 p0, p1, p2, p3;\n"
            "  .reg .b16 h0, h1, h2, h3, h4, h5, h6, h7;\n"
            "  mov.b32 {b0, b1, b2, b3}, {$r0};\n"
            "  cvt.rn.bf16x2.e2m1x2 p0, b0;\n"
            "  cvt.rn.bf16x2.e2m1x2 p1, b1;\n"
            "  cvt.rn.bf16x2.e2m1x2 p2, b2;\n"
            "  cvt.rn.bf16x2.e2m1x2 p3, b3;\n"
            "  mov.b32 {h0, h1}, p0;\n"
            "  mov.b32 {h2, h3}, p1;\n"
            "  mov.b32 {h4, h5}, p2;\n"
            "  mov.b32 {h6, h7}, p3;\n"
            "  cvt.f32.bf16 {$w0}, h0;\n"
            "  cvt.f32.bf16 {$w1}, h1;\n"
            "  cvt.f32.bf16 {$w2}, h2;\n"
            "  cvt.f32.bf16 {$w3}, h3;\n"
            "  cvt.f32.bf16 {$w4}, h4;\n"
            "  cvt.f32.bf16 {$w5}, h5;\n"
            "  cvt.f32.bf16 {$w6}, h6;\n"
            "  cvt.f32.bf16 {$w7}, h7;\n"
            "}",
            write_only_types=[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32],
            read_only_args=[packed_u32],
        )

    def _cute_ptx_philox4x32_7_uniform(seed: Uint32, counter: Uint32):
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .u32 c0, c1, c2, c3, k0, k1, hi0, lo0, hi1, lo1, t;\n"
            "  mov.u32 c0, {$r1}; mov.u32 c1, 0; mov.u32 c2, 0; mov.u32 c3, 0;\n"
            "  mov.u32 k0, {$r0}; mov.u32 k1, 0;\n"
            "  mul.hi.u32 hi0, c0, 0xD2511F53; mul.lo.u32 lo0, c0, 0xD2511F53;\n"
            "  mul.hi.u32 hi1, c2, 0xCD9E8D57; mul.lo.u32 lo1, c2, 0xCD9E8D57;\n"
            "  xor.b32 t, hi1, c1; xor.b32 c0, t, k0; mov.u32 c1, lo1;\n"
            "  xor.b32 t, hi0, c3; xor.b32 c2, t, k1; mov.u32 c3, lo0;\n"
            "  add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;\n"
            "  mul.hi.u32 hi0, c0, 0xD2511F53; mul.lo.u32 lo0, c0, 0xD2511F53;\n"
            "  mul.hi.u32 hi1, c2, 0xCD9E8D57; mul.lo.u32 lo1, c2, 0xCD9E8D57;\n"
            "  xor.b32 t, hi1, c1; xor.b32 c0, t, k0; mov.u32 c1, lo1;\n"
            "  xor.b32 t, hi0, c3; xor.b32 c2, t, k1; mov.u32 c3, lo0;\n"
            "  add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;\n"
            "  mul.hi.u32 hi0, c0, 0xD2511F53; mul.lo.u32 lo0, c0, 0xD2511F53;\n"
            "  mul.hi.u32 hi1, c2, 0xCD9E8D57; mul.lo.u32 lo1, c2, 0xCD9E8D57;\n"
            "  xor.b32 t, hi1, c1; xor.b32 c0, t, k0; mov.u32 c1, lo1;\n"
            "  xor.b32 t, hi0, c3; xor.b32 c2, t, k1; mov.u32 c3, lo0;\n"
            "  add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;\n"
            "  mul.hi.u32 hi0, c0, 0xD2511F53; mul.lo.u32 lo0, c0, 0xD2511F53;\n"
            "  mul.hi.u32 hi1, c2, 0xCD9E8D57; mul.lo.u32 lo1, c2, 0xCD9E8D57;\n"
            "  xor.b32 t, hi1, c1; xor.b32 c0, t, k0; mov.u32 c1, lo1;\n"
            "  xor.b32 t, hi0, c3; xor.b32 c2, t, k1; mov.u32 c3, lo0;\n"
            "  add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;\n"
            "  mul.hi.u32 hi0, c0, 0xD2511F53; mul.lo.u32 lo0, c0, 0xD2511F53;\n"
            "  mul.hi.u32 hi1, c2, 0xCD9E8D57; mul.lo.u32 lo1, c2, 0xCD9E8D57;\n"
            "  xor.b32 t, hi1, c1; xor.b32 c0, t, k0; mov.u32 c1, lo1;\n"
            "  xor.b32 t, hi0, c3; xor.b32 c2, t, k1; mov.u32 c3, lo0;\n"
            "  add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;\n"
            "  mul.hi.u32 hi0, c0, 0xD2511F53; mul.lo.u32 lo0, c0, 0xD2511F53;\n"
            "  mul.hi.u32 hi1, c2, 0xCD9E8D57; mul.lo.u32 lo1, c2, 0xCD9E8D57;\n"
            "  xor.b32 t, hi1, c1; xor.b32 c0, t, k0; mov.u32 c1, lo1;\n"
            "  xor.b32 t, hi0, c3; xor.b32 c2, t, k1; mov.u32 c3, lo0;\n"
            "  add.u32 k0, k0, 0x9E3779B9; add.u32 k1, k1, 0xBB67AE85;\n"
            "  mul.hi.u32 hi0, c0, 0xD2511F53; mul.lo.u32 lo0, c0, 0xD2511F53;\n"
            "  mul.hi.u32 hi1, c2, 0xCD9E8D57; mul.lo.u32 lo1, c2, 0xCD9E8D57;\n"
            "  xor.b32 t, hi1, c1; xor.b32 c0, t, k0; mov.u32 c1, lo1;\n"
            "  xor.b32 t, hi0, c3; xor.b32 c2, t, k1; mov.u32 c3, lo0;\n"
            "  shr.s32 t, c0, 31; xor.b32 c0, c0, t; cvt.rn.f32.s32 {$w0}, c0; mul.f32 {$w0}, {$w0}, 0f2FFFFFFF;\n"
            "  shr.s32 t, c1, 31; xor.b32 c1, c1, t; cvt.rn.f32.s32 {$w1}, c1; mul.f32 {$w1}, {$w1}, 0f2FFFFFFF;\n"
            "  shr.s32 t, c2, 31; xor.b32 c2, c2, t; cvt.rn.f32.s32 {$w2}, c2; mul.f32 {$w2}, {$w2}, 0f2FFFFFFF;\n"
            "  shr.s32 t, c3, 31; xor.b32 c3, c3, t; cvt.rn.f32.s32 {$w3}, c3; mul.f32 {$w3}, {$w3}, 0f2FFFFFFF;\n"
            "}",
            write_only_types=[Float32, Float32, Float32, Float32],
            read_only_args=[seed, counter],
        )

    def _cute_ptx_f16_pair_extract_f32(u32_pair: Uint32, is_hi: Int32) -> Float32:
        return cute.arch.inline_ptx(
            "{\n"
            "  .reg .b16 h0, h1, h;\n"
            "  .reg .pred p;\n"
            "  mov.b32 {h0, h1}, {$r0};\n"
            "  setp.ne.s32 p, {$r1}, 0;\n"
            "  selp.b16 h, h1, h0, p;\n"
            "  cvt.f32.f16 {$w0}, h;\n"
            "}",
            write_only_types=[Float32],
            read_only_args=[u32_pair, is_hi],
        )

    def _cute_ptx_f32_to_f16_u16(x: Float32) -> Uint32:
        return cute.arch.inline_ptx(
            "{\n  .reg .b16 h;\n  cvt.rn.f16.f32 h, {$r0};\n  cvt.u32.u16 {$w0}, h;\n}",
            write_only_types=[Uint32],
            read_only_args=[x],
        )

    def _cute_ptx_i32_bits_to_f32(i_val: Int32) -> Float32:
        return cute.arch.inline_ptx(
            "mov.b32 {$w0}, {$r0};",
            write_only_types=[Float32],
            read_only_args=[i_val],
        )

    @cute.jit
    def _cute_e4m3_ceil_u8(sc_raw: Float32) -> Uint32:
        sc_c = cute.arch.fmin(cute.arch.fmax(sc_raw, Float32(0.001953125)), Float32(448.0))
        u8 = _cute_ptx_f32_to_e4m3_u8(sc_c)
        f_val = _cute_ptx_e4m3_u8_to_f32(u8)
        need_up = (f_val < sc_c) & (u8 < Uint32(0x7E))
        return u8 + Uint32(1) if need_up else u8

    @cute.jit
    def _cute_e4m3_sr_nonneg_u8(sc_raw: Float32, rand_u: Float32) -> Uint32:
        sc = cute.arch.fmin(cute.arch.fmax(sc_raw, Float32(0.0)), Float32(448.0))
        is_sub = sc < Float32(0.001953125)
        sub_u8 = Uint32(1) if rand_u < sc * Float32(512.0) else Uint32(0)
        sc_pos = cute.arch.fmax(sc, Float32(0.001953125))
        u8 = _cute_ptx_f32_to_e4m3_u8(sc_pos)
        sc_f = _cute_ptx_e4m3_u8_to_f32(u8)
        lo_u8 = u8 - Uint32(1) if ((sc_f > sc_pos) & (u8 > Uint32(1))) else u8
        hi_u8 = u8 + Uint32(1) if ((sc_f < sc_pos) & (u8 < Uint32(0x7E))) else u8
        lo_f = _cute_ptx_e4m3_u8_to_f32(lo_u8)
        hi_f = _cute_ptx_e4m3_u8_to_f32(hi_u8)
        denom = hi_f - lo_f
        prob = (sc_pos - lo_f) / denom if denom > Float32(0.0) else Float32(0.0)
        pos_u8 = hi_u8 if rand_u < prob else lo_u8
        return sub_u8 if is_sub else pos_u8

    @cute.jit
    def _cute_sr_e2m1_f32(x: Float32, rand_u: Float32) -> Float32:
        ax = cute.math.absf(x)
        step = Float32(0.5) if ax < Float32(2.0) else (Float32(1.0) if ax < Float32(4.0) else Float32(2.0))
        inv_step = Float32(2.0) if ax < Float32(2.0) else (Float32(1.0) if ax < Float32(4.0) else Float32(0.5))
        scaled = ax * inv_step
        lo_i = cute.math.floor(scaled)
        prob = scaled - lo_i
        q_mag = Float32(6.0) if ax >= Float32(6.0) else ((lo_i + Float32(1.0) if rand_u < prob else lo_i) * step)
        return -q_mag if x < Float32(0.0) else q_mag

    @cute.jit
    def _cute_find_expert(mOffs, out_row: Int32, num_experts: cutlass.Constexpr):
        lo = Int32(0)
        hi = Int32(num_experts - 1)
        n_steps = int(math.ceil(math.log2(max(2, num_experts))))
        for _ in cutlass.range_constexpr(n_steps):
            mid = (lo + hi) >> Int32(1)
            v = mOffs[mid]
            ge = out_row >= v
            lo = mid + Int32(1) if ge else lo
            hi = mid if not ge else hi
        m_start = Int32(0) if lo == Int32(0) else mOffs[lo - Int32(1)]
        return lo, m_start

    def _cute_pick_rows_per_cta(k_dim: int) -> tuple[int, int]:
        n_blk = k_dim // 16
        rows = 32 // math.gcd(32, n_blk)
        while rows * n_blk < 128:
            rows *= 2
        return rows, rows * n_blk

    class _GatherNvfp4VarlenBlockedSm120:
        """Zero-barrier, zero-SMEM, 100%-occ SM120 CuTe-DSL NVFP4 varlen gather with L2 streaming hints."""

        def __init__(self, k_dim: int, num_experts: int, use_g_ratio: bool, use_sf_sr: bool, rows_per_cta: int = 4):
            self.k_dim = k_dim
            self.num_experts = num_experts
            self.use_g_ratio = use_g_ratio
            self.use_sf_sr = use_sf_sr
            self.rows_per_cta = rows_per_cta
            self.num_threads = rows_per_cta * 32

        @cute.jit
        def __call__(
            self,
            mQTokU32: cute.Tensor,
            mScTok: cute.Tensor,
            mAIdx: cute.Tensor,
            mGRatio: cute.Tensor,
            mQAU32: cute.Tensor,
            mSFAU32: cute.Tensor,
            mOffs: cute.Tensor,
            mSrSeed: cute.Tensor | None = None,
            stream: _cuda_driver.CUstream = None,
        ):
            total_m = cute.size(mAIdx.shape[0])
            grid_x = (total_m + Int32(self.rows_per_cta - 1)) // Int32(self.rows_per_cta)
            self.kernel(
                mQTokU32,
                mScTok,
                mAIdx,
                mGRatio,
                mQAU32,
                mSFAU32,
                mOffs,
                mSrSeed,
                total_m,
            ).launch(grid=(grid_x, 1, 1), block=(self.num_threads, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            mQTokU32: cute.Tensor,
            mScTok: cute.Tensor,
            mAIdx: cute.Tensor,
            mGRatio: cute.Tensor,
            mQAU32: cute.Tensor,
            mSFAU32: cute.Tensor,
            mOffs: cute.Tensor,
            mSrSeed: cute.Tensor | None,
            total_m: Int32,
        ):
            bid, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp_id = tid >> Int32(5)
            lane = tid & Int32(31)
            out_row = bid * Int32(self.rows_per_cta) + warp_id
            if out_row < total_m:
                src_row = Int32(mAIdx[out_row])
                e, m_start = _cute_find_expert(mOffs, out_row, self.num_experts)
                g_ratio = mGRatio[e] if const_expr(self.use_g_ratio) else Float32(1.0)

                n_vec = self.k_dim // 32
                q_row_u32 = self.k_dim // 8
                src_q_row = Int64(src_row) * Int64(q_row_u32)
                dst_q_row = Int64(out_row) * Int64(q_row_u32)
                for v0 in cutlass.range_constexpr(0, n_vec, 32):
                    if const_expr(v0 + 32 <= n_vec):
                        v_off = Int64((Int32(v0) + lane) * Int32(4))
                        q0, q1, q2, q3 = _cute_ptx_ld_v4_u32_el(mQTokU32.iterator + src_q_row + v_off)
                        _cute_ptx_st_v4_u32(mQAU32.iterator + dst_q_row + v_off, q0, q1, q2, q3)
                    else:
                        if lane < Int32(n_vec - v0):
                            v_off = Int64((Int32(v0) + lane) * Int32(4))
                            q0, q1, q2, q3 = _cute_ptx_ld_v4_u32_el(mQTokU32.iterator + src_q_row + v_off)
                            _cute_ptx_st_v4_u32(mQAU32.iterator + dst_q_row + v_off, q0, q1, q2, q3)

                rk_total = self.k_dim // 64
                sk_total = self.k_dim // 16
                r_local = out_row - m_start
                rm_idx = (m_start >> Int32(7)) + e + (r_local >> Int32(7))
                r4 = (r_local >> Int32(5)) & Int32(3)
                r32 = r_local & Int32(31)
                sf_row_off = r32 * Int32(4) + r4
                sf_rm_base = rm_idx * Int32(rk_total)
                src_sc_row = Int64(src_row) * Int64(sk_total)
                sr_seed_sf = Uint32(mSrSeed[0] + Int32(1000003)) if const_expr(self.use_sf_sr) else Uint32(0)

                for rk0 in cutlass.range_constexpr(0, rk_total, 32):
                    if const_expr(rk0 + 32 <= rk_total):
                        rk = Int32(rk0) + lane
                        s0, s1, s2, s3 = _cute_ptx_ld_v4_f32_el(mScTok.iterator + src_sc_row + Int64(rk * Int32(4)))
                        if const_expr(self.use_g_ratio):
                            s0, s1, s2, s3 = s0 * g_ratio, s1 * g_ratio, s2 * g_ratio, s3 * g_ratio
                        if const_expr(self.use_sf_sr):
                            ctr = Uint32(out_row * Int32(rk_total) + rk)
                            u0, u1, u2, u3 = _cute_ptx_philox4x32_7_uniform(sr_seed_sf, ctr)
                            b0 = _cute_e4m3_sr_nonneg_u8(s0, u0)
                            b1 = _cute_e4m3_sr_nonneg_u8(s1, u1)
                            b2 = _cute_e4m3_sr_nonneg_u8(s2, u2)
                            b3 = _cute_e4m3_sr_nonneg_u8(s3, u3)
                            sf_u32 = b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))
                        else:
                            s0 = cute.arch.fmin(cute.arch.fmax(s0, Float32(0.001953125)), Float32(448.0))
                            s1 = cute.arch.fmin(cute.arch.fmax(s1, Float32(0.001953125)), Float32(448.0))
                            s2 = cute.arch.fmin(cute.arch.fmax(s2, Float32(0.001953125)), Float32(448.0))
                            s3 = cute.arch.fmin(cute.arch.fmax(s3, Float32(0.001953125)), Float32(448.0))
                            sf_u32 = _cute_ptx_pack_4xe4m3_to_u32(s0, s1, s2, s3)
                        mSFAU32[(sf_rm_base + rk) * Int32(128) + sf_row_off] = sf_u32
                    else:
                        if lane < Int32(rk_total - rk0):
                            rk = Int32(rk0) + lane
                            s0, s1, s2, s3 = _cute_ptx_ld_v4_f32_el(
                                mScTok.iterator + src_sc_row + Int64(rk * Int32(4))
                            )
                            if const_expr(self.use_g_ratio):
                                s0, s1, s2, s3 = s0 * g_ratio, s1 * g_ratio, s2 * g_ratio, s3 * g_ratio
                            if const_expr(self.use_sf_sr):
                                ctr = Uint32(out_row * Int32(rk_total) + rk)
                                u0, u1, u2, u3 = _cute_ptx_philox4x32_7_uniform(sr_seed_sf, ctr)
                                b0 = _cute_e4m3_sr_nonneg_u8(s0, u0)
                                b1 = _cute_e4m3_sr_nonneg_u8(s1, u1)
                                b2 = _cute_e4m3_sr_nonneg_u8(s2, u2)
                                b3 = _cute_e4m3_sr_nonneg_u8(s3, u3)
                                sf_u32 = b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))
                            else:
                                s0 = cute.arch.fmin(cute.arch.fmax(s0, Float32(0.001953125)), Float32(448.0))
                                s1 = cute.arch.fmin(cute.arch.fmax(s1, Float32(0.001953125)), Float32(448.0))
                                s2 = cute.arch.fmin(cute.arch.fmax(s2, Float32(0.001953125)), Float32(448.0))
                                s3 = cute.arch.fmin(cute.arch.fmax(s3, Float32(0.001953125)), Float32(448.0))
                                sf_u32 = _cute_ptx_pack_4xe4m3_to_u32(s0, s1, s2, s3)
                            mSFAU32[(sf_rm_base + rk) * Int32(128) + sf_row_off] = sf_u32

    class _FusedSoftcappedGluFwdSm120:
        """Zero-barrier, zero-SMEM, zero-STG.E.U16 SM120 CuTe-DSL SoftcappedSwiGLU -> 4/6 NVFP4 forward."""

        def __init__(
            self,
            k_dim: int,
            num_experts: int,
            use_g_ratio: bool,
            use_46: bool,
            scale_mode: int,
            save_fp8_gu: bool,
            use_hw_tanh: bool,
        ):
            self.k_dim = k_dim
            self.num_experts = num_experts
            self.use_g_ratio = use_g_ratio
            self.use_46 = use_46
            self.scale_mode = scale_mode
            self.save_fp8_gu = save_fp8_gu
            self.use_hw_tanh = use_hw_tanh
            self.n_blk = k_dim // 16
            self.rk = k_dim // 64
            self.num_threads = 128

        @cute.jit
        def __call__(
            self,
            mGUU32: cute.Tensor,
            mGRatio: cute.Tensor,
            mPtsOut: cute.Tensor,
            mQAU32: cute.Tensor,
            mSFAU32: cute.Tensor,
            mOffs: cute.Tensor,
            gate_cap: Float32,
            up_cap: Float32,
            mGuF8U32: cute.Tensor | None = None,
            mGuScU32: cute.Tensor | None = None,
            stream: _cuda_driver.CUstream = None,
        ):
            total_m = cute.size(mGUU32.shape[0])
            total_blks = total_m * Int32(self.n_blk)
            grid_x = (total_blks + Int32(self.num_threads - 1)) // Int32(self.num_threads)
            self.kernel(
                mGUU32,
                mGRatio,
                mPtsOut,
                mQAU32,
                mSFAU32,
                mOffs,
                gate_cap,
                up_cap,
                mGuF8U32,
                mGuScU32,
                total_m,
            ).launch(grid=(grid_x, 1, 1), block=(self.num_threads, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            mGUU32: cute.Tensor,
            mGRatio: cute.Tensor,
            mPtsOut: cute.Tensor,
            mQAU32: cute.Tensor,
            mSFAU32: cute.Tensor,
            mOffs: cute.Tensor,
            gate_cap: Float32,
            up_cap: Float32,
            mGuF8U32: cute.Tensor | None,
            mGuScU32: cute.Tensor | None,
            total_m: Int32,
        ):
            bid, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            pts_a = cute.arch.fmax((gate_cap * up_cap) * Float32(1.0 / (448.0 * 6.0)), Float32(1e-12))
            if bid == Int32(0) and tid == Int32(0):
                mPtsOut[0] = pts_a

            global_blk = bid * Int32(self.num_threads) + tid
            out_row = global_blk // Int32(self.n_blk)
            if out_row < total_m:
                blk = global_blk - out_row * Int32(self.n_blk)
                rk = blk >> Int32(2)
                sub4 = blk & Int32(3)
                inv_pts_a = _cute_ptx_rcp_full_f32(pts_a)
                inv_gate_cap = _cute_ptx_rcp_full_f32(gate_cap)
                inv_up_cap = _cute_ptx_rcp_full_f32(up_cap)

                e, m_start = _cute_find_expert(mOffs, out_row, self.num_experts)
                g_ratio = mGRatio[e] if const_expr(self.use_g_ratio) else Float32(1.0)

                pack_valid = Boolean(True)
                dst_row = out_row
                # Load gate[0..15] via 2x 128-bit L1::evict_first loads (mGUU32 is [M, K] uint32 = [M, 2*K] bf16)
                gu_row_u32 = Int64(out_row) * Int64(self.k_dim)
                g_blk_u32 = Int64(blk * Int32(8))
                gp0, gp1, gp2, gp3 = _cute_ptx_ld_v4_u32_ef(mGUU32.iterator + gu_row_u32 + g_blk_u32)
                gp4, gp5, gp6, gp7 = _cute_ptx_ld_v4_u32_ef(mGUU32.iterator + gu_row_u32 + g_blk_u32 + Int64(4))
                g0, g1 = _cute_ptx_unpack_bf16x2_to_f32x2(gp0)
                g2, g3 = _cute_ptx_unpack_bf16x2_to_f32x2(gp1)
                g4, g5 = _cute_ptx_unpack_bf16x2_to_f32x2(gp2)
                g6, g7 = _cute_ptx_unpack_bf16x2_to_f32x2(gp3)
                g8, g9 = _cute_ptx_unpack_bf16x2_to_f32x2(gp4)
                g10, g11 = _cute_ptx_unpack_bf16x2_to_f32x2(gp5)
                g12, g13 = _cute_ptx_unpack_bf16x2_to_f32x2(gp6)
                g14, g15 = _cute_ptx_unpack_bf16x2_to_f32x2(gp7)
                g_vals = (g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15)

                if const_expr(self.save_fp8_gu):
                    gmax = Float32(0.0)
                    for i in cutlass.range_constexpr(16):
                        gmax = cute.arch.fmax(gmax, cute.math.absf(g_vals[i]))
                    gmax = cute.arch.fmax(gmax, cute.arch.shuffle_sync_bfly(gmax, offset=1))
                    gmax = cute.arch.fmax(gmax, cute.arch.shuffle_sync_bfly(gmax, offset=2))
                    g_sc_f16 = Float16(cute.arch.fmax(gmax * Float32(1.0 / 448.0), Float32(6.103515625e-5)))
                    inv_g_sc = _cute_ptx_rcp_full_f32(Float32(g_sc_f16))
                    gf0 = _cute_ptx_pack_4xe4m3_to_u32(
                        cute.arch.fmin(cute.arch.fmax(g0 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g1 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g2 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g3 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                    )
                    gf1 = _cute_ptx_pack_4xe4m3_to_u32(
                        cute.arch.fmin(cute.arch.fmax(g4 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g5 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g6 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g7 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                    )
                    gf2 = _cute_ptx_pack_4xe4m3_to_u32(
                        cute.arch.fmin(cute.arch.fmax(g8 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g9 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g10 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g11 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                    )
                    gf3 = _cute_ptx_pack_4xe4m3_to_u32(
                        cute.arch.fmin(cute.arch.fmax(g12 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g13 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g14 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(g15 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                    )
                    f8_row_u32 = Int64(dst_row) * Int64(self.k_dim // 2)
                    if pack_valid:
                        _cute_ptx_st_v4_u32_cs(
                            mGuF8U32.iterator + f8_row_u32 + Int64(blk * Int32(4)), gf0, gf1, gf2, gf3
                        )
                    g_sc_u16 = _cute_ptx_f32_to_f16_u16(Float32(g_sc_f16))
                    g_sc_hi = cute.arch.shuffle_sync_bfly(g_sc_u16, offset=4)
                    if pack_valid and ((blk & Int32(7)) == Int32(0)):
                        mGuScU32[dst_row, rk >> Int32(1)] = g_sc_u16 | (g_sc_hi << Uint32(16))

                rY = cute.make_rmem_tensor((16,), Float32)
                for i in cutlass.range_constexpr(16):
                    gv = g_vals[i]
                    if const_expr(self.use_hw_tanh):
                        tg = _cute_ptx_tanh_approx(gv * inv_gate_cap)
                        s = Float32(0.5) + Float32(0.5) * _cute_ptx_tanh_approx(gv * Float32(0.5))
                    else:
                        tg = _cute_ptx_libdevice_tanh_f32(gv * inv_gate_cap)
                        s = _cute_ptx_triton_sigmoid_f32(gv)
                    rY[i] = (gate_cap * tg) * s

                # Load up[0..15] via 2x 128-bit L1::evict_first loads
                u_blk_u32 = Int64(self.k_dim // 2) + g_blk_u32
                up0, up1, up2, up3 = _cute_ptx_ld_v4_u32_ef(mGUU32.iterator + gu_row_u32 + u_blk_u32)
                up4, up5, up6, up7 = _cute_ptx_ld_v4_u32_ef(mGUU32.iterator + gu_row_u32 + u_blk_u32 + Int64(4))
                u0, u1 = _cute_ptx_unpack_bf16x2_to_f32x2(up0)
                u2, u3 = _cute_ptx_unpack_bf16x2_to_f32x2(up1)
                u4, u5 = _cute_ptx_unpack_bf16x2_to_f32x2(up2)
                u6, u7 = _cute_ptx_unpack_bf16x2_to_f32x2(up3)
                u8, u9 = _cute_ptx_unpack_bf16x2_to_f32x2(up4)
                u10, u11 = _cute_ptx_unpack_bf16x2_to_f32x2(up5)
                u12, u13 = _cute_ptx_unpack_bf16x2_to_f32x2(up6)
                u14, u15 = _cute_ptx_unpack_bf16x2_to_f32x2(up7)
                u_vals = (u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15)

                if const_expr(self.save_fp8_gu):
                    umax = Float32(0.0)
                    for i in cutlass.range_constexpr(16):
                        umax = cute.arch.fmax(umax, cute.math.absf(u_vals[i]))
                    umax = cute.arch.fmax(umax, cute.arch.shuffle_sync_bfly(umax, offset=1))
                    umax = cute.arch.fmax(umax, cute.arch.shuffle_sync_bfly(umax, offset=2))
                    u_sc_f16 = Float16(cute.arch.fmax(umax * Float32(1.0 / 448.0), Float32(6.103515625e-5)))
                    inv_u_sc = _cute_ptx_rcp_full_f32(Float32(u_sc_f16))
                    uf0 = _cute_ptx_pack_4xe4m3_to_u32(
                        cute.arch.fmin(cute.arch.fmax(u0 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u1 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u2 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u3 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                    )
                    uf1 = _cute_ptx_pack_4xe4m3_to_u32(
                        cute.arch.fmin(cute.arch.fmax(u4 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u5 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u6 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u7 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                    )
                    uf2 = _cute_ptx_pack_4xe4m3_to_u32(
                        cute.arch.fmin(cute.arch.fmax(u8 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u9 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u10 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u11 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                    )
                    uf3 = _cute_ptx_pack_4xe4m3_to_u32(
                        cute.arch.fmin(cute.arch.fmax(u12 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u13 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u14 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                        cute.arch.fmin(cute.arch.fmax(u15 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                    )
                    f8_row_u32 = Int64(dst_row) * Int64(self.k_dim // 2)
                    if pack_valid:
                        _cute_ptx_st_v4_u32_cs(
                            mGuF8U32.iterator + f8_row_u32 + Int64((Int32(self.n_blk) + blk) * Int32(4)),
                            uf0,
                            uf1,
                            uf2,
                            uf3,
                        )
                    u_sc_u16 = _cute_ptx_f32_to_f16_u16(Float32(u_sc_f16))
                    u_sc_hi = cute.arch.shuffle_sync_bfly(u_sc_u16, offset=4)
                    if pack_valid and ((blk & Int32(7)) == Int32(0)):
                        mGuScU32[dst_row, Int32(self.rk // 2) + (rk >> Int32(1))] = u_sc_u16 | (u_sc_hi << Uint32(16))

                amax_y = Float32(0.0)
                for i in cutlass.range_constexpr(16):
                    tu = (
                        _cute_ptx_tanh_approx(u_vals[i] * inv_up_cap)
                        if const_expr(self.use_hw_tanh)
                        else _cute_ptx_libdevice_tanh_f32(u_vals[i] * inv_up_cap)
                    )
                    xv = rY[i] * (up_cap * tu)
                    if const_expr(self.use_g_ratio):
                        xv = xv * g_ratio
                    yv = xv * inv_pts_a
                    rY[i] = yv
                    amax_y = cute.arch.fmax(amax_y, cute.math.absf(yv))

                yy = _cute_ptx_sumsq8_f32(
                    rY[0], rY[1], rY[2], rY[3], rY[4], rY[5], rY[6], rY[7]
                ) + _cute_ptx_sumsq8_f32(rY[8], rY[9], rY[10], rY[11], rY[12], rY[13], rY[14], rY[15])

                sc6_u8 = _cute_ptx_f32_to_e4m3_u8(
                    cute.arch.fmin(cute.arch.fmax(amax_y * Float32(1.0 / 6.0), Float32(0.001953125)), Float32(448.0))
                )
                sc6_f32 = _cute_ptx_e4m3_u8_to_f32(sc6_u8)
                inv_sc6 = _cute_ptx_rcp_full_f32(sc6_f32)
                q6_lo = _cute_ptx_pack_8xe2m1_to_u32(
                    rY[0] * inv_sc6,
                    rY[1] * inv_sc6,
                    rY[2] * inv_sc6,
                    rY[3] * inv_sc6,
                    rY[4] * inv_sc6,
                    rY[5] * inv_sc6,
                    rY[6] * inv_sc6,
                    rY[7] * inv_sc6,
                )
                q6_hi = _cute_ptx_pack_8xe2m1_to_u32(
                    rY[8] * inv_sc6,
                    rY[9] * inv_sc6,
                    rY[10] * inv_sc6,
                    rY[11] * inv_sc6,
                    rY[12] * inv_sc6,
                    rY[13] * inv_sc6,
                    rY[14] * inv_sc6,
                    rY[15] * inv_sc6,
                )

                q_out_lo = q6_lo
                q_out_hi = q6_hi
                sc_out_u8 = sc6_u8

                if const_expr(self.use_46):
                    d0, d1, d2, d3, d4, d5, d6, d7 = _cute_ptx_decode_8xe2m1_u32_to_f32x8(q6_lo)
                    e0, e1, e2, e3 = (
                        rY[0] - d0 * sc6_f32,
                        rY[1] - d1 * sc6_f32,
                        rY[2] - d2 * sc6_f32,
                        rY[3] - d3 * sc6_f32,
                    )
                    e4, e5, e6, e7 = (
                        rY[4] - d4 * sc6_f32,
                        rY[5] - d5 * sc6_f32,
                        rY[6] - d6 * sc6_f32,
                        rY[7] - d7 * sc6_f32,
                    )
                    err6_lo = _cute_ptx_sumsq8_f32(e0, e1, e2, e3, e4, e5, e6, e7)
                    qq6_lo = _cute_ptx_sumsq8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
                    yq6_lo = _cute_ptx_dot8_f32(
                        rY[0],
                        rY[1],
                        rY[2],
                        rY[3],
                        rY[4],
                        rY[5],
                        rY[6],
                        rY[7],
                        d0,
                        d1,
                        d2,
                        d3,
                        d4,
                        d5,
                        d6,
                        d7,
                    )

                    d0, d1, d2, d3, d4, d5, d6, d7 = _cute_ptx_decode_8xe2m1_u32_to_f32x8(q6_hi)
                    e0, e1, e2, e3 = (
                        rY[8] - d0 * sc6_f32,
                        rY[9] - d1 * sc6_f32,
                        rY[10] - d2 * sc6_f32,
                        rY[11] - d3 * sc6_f32,
                    )
                    e4, e5, e6, e7 = (
                        rY[12] - d4 * sc6_f32,
                        rY[13] - d5 * sc6_f32,
                        rY[14] - d6 * sc6_f32,
                        rY[15] - d7 * sc6_f32,
                    )
                    err6 = err6_lo + _cute_ptx_sumsq8_f32(e0, e1, e2, e3, e4, e5, e6, e7)
                    qq6 = qq6_lo + _cute_ptx_sumsq8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
                    yq6 = yq6_lo + _cute_ptx_dot8_f32(
                        rY[8],
                        rY[9],
                        rY[10],
                        rY[11],
                        rY[12],
                        rY[13],
                        rY[14],
                        rY[15],
                        d0,
                        d1,
                        d2,
                        d3,
                        d4,
                        d5,
                        d6,
                        d7,
                    )

                    sc4_u8 = _cute_ptx_f32_to_e4m3_u8(
                        cute.arch.fmin(cute.arch.fmax(amax_y * Float32(0.25), Float32(0.001953125)), Float32(448.0))
                    )
                    sc4_f32 = _cute_ptx_e4m3_u8_to_f32(sc4_u8)
                    inv_sc4 = _cute_ptx_rcp_full_f32(sc4_f32)
                    q4_lo = _cute_ptx_pack_8xe2m1_to_u32(
                        rY[0] * inv_sc4,
                        rY[1] * inv_sc4,
                        rY[2] * inv_sc4,
                        rY[3] * inv_sc4,
                        rY[4] * inv_sc4,
                        rY[5] * inv_sc4,
                        rY[6] * inv_sc4,
                        rY[7] * inv_sc4,
                    )
                    q4_hi = _cute_ptx_pack_8xe2m1_to_u32(
                        rY[8] * inv_sc4,
                        rY[9] * inv_sc4,
                        rY[10] * inv_sc4,
                        rY[11] * inv_sc4,
                        rY[12] * inv_sc4,
                        rY[13] * inv_sc4,
                        rY[14] * inv_sc4,
                        rY[15] * inv_sc4,
                    )
                    d0, d1, d2, d3, d4, d5, d6, d7 = _cute_ptx_decode_8xe2m1_u32_to_f32x8(q4_lo)
                    e0, e1, e2, e3 = (
                        rY[0] - d0 * sc4_f32,
                        rY[1] - d1 * sc4_f32,
                        rY[2] - d2 * sc4_f32,
                        rY[3] - d3 * sc4_f32,
                    )
                    e4, e5, e6, e7 = (
                        rY[4] - d4 * sc4_f32,
                        rY[5] - d5 * sc4_f32,
                        rY[6] - d6 * sc4_f32,
                        rY[7] - d7 * sc4_f32,
                    )
                    err4_lo = _cute_ptx_sumsq8_f32(e0, e1, e2, e3, e4, e5, e6, e7)
                    qq4_lo = _cute_ptx_sumsq8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
                    yq4_lo = _cute_ptx_dot8_f32(
                        rY[0],
                        rY[1],
                        rY[2],
                        rY[3],
                        rY[4],
                        rY[5],
                        rY[6],
                        rY[7],
                        d0,
                        d1,
                        d2,
                        d3,
                        d4,
                        d5,
                        d6,
                        d7,
                    )

                    d0, d1, d2, d3, d4, d5, d6, d7 = _cute_ptx_decode_8xe2m1_u32_to_f32x8(q4_hi)
                    e0, e1, e2, e3 = (
                        rY[8] - d0 * sc4_f32,
                        rY[9] - d1 * sc4_f32,
                        rY[10] - d2 * sc4_f32,
                        rY[11] - d3 * sc4_f32,
                    )
                    e4, e5, e6, e7 = (
                        rY[12] - d4 * sc4_f32,
                        rY[13] - d5 * sc4_f32,
                        rY[14] - d6 * sc4_f32,
                        rY[15] - d7 * sc4_f32,
                    )
                    err4 = err4_lo + _cute_ptx_sumsq8_f32(e0, e1, e2, e3, e4, e5, e6, e7)
                    qq4 = qq4_lo + _cute_ptx_sumsq8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
                    yq4 = yq4_lo + _cute_ptx_dot8_f32(
                        rY[8],
                        rY[9],
                        rY[10],
                        rY[11],
                        rY[12],
                        rY[13],
                        rY[14],
                        rY[15],
                        d0,
                        d1,
                        d2,
                        d3,
                        d4,
                        d5,
                        d6,
                        d7,
                    )

                    use4 = err4 < err6
                    q_out_lo = q4_lo if use4 else q6_lo
                    q_out_hi = q4_hi if use4 else q6_hi
                    sc_init = sc4_f32 if use4 else sc6_f32

                    if const_expr(self.scale_mode == 1):
                        qq = qq4 if use4 else qq6
                        sc_raw = (
                            _cute_ptx_sqrt_approx_ftz_f32(_cute_ptx_div_full_f32(yy, qq))
                            if qq > Float32(1e-12)
                            else sc_init
                        )
                        sc_out_u8 = _cute_ptx_f32_to_e4m3_u8(
                            cute.arch.fmin(cute.arch.fmax(sc_raw, Float32(0.001953125)), Float32(448.0))
                        )
                    elif const_expr(self.scale_mode == 2):
                        yq = yq4 if use4 else yq6
                        sc_raw = _cute_ptx_div_full_f32(yy, yq) if yq > Float32(1e-12) else sc_init
                        sc_out_u8 = _cute_ptx_f32_to_e4m3_u8(
                            cute.arch.fmin(cute.arch.fmax(sc_raw, Float32(0.001953125)), Float32(448.0))
                        )
                    else:
                        sc_out_u8 = sc4_u8 if use4 else sc6_u8

                rQOut = cute.make_rmem_tensor((2,), Uint32)
                rQOut[0] = q_out_lo
                rQOut[1] = q_out_hi
                cute.local_tile(mQAU32[out_row, None], (2,), (blk,)).store(rQOut.load())

                s_x1 = cute.arch.shuffle_sync_bfly(sc_out_u8, offset=1)
                pair_u16 = sc_out_u8 | (s_x1 << Uint32(8))
                p_x2 = cute.arch.shuffle_sync_bfly(pair_u16, offset=2)
                sf_u32 = pair_u16 | (p_x2 << Uint32(16))
                if sub4 == Int32(0):
                    r_local = out_row - m_start
                    rm_idx = (m_start >> Int32(7)) + e + (r_local >> Int32(7))
                    r4 = (r_local >> Int32(5)) & Int32(3)
                    r32 = r_local & Int32(31)
                    mSFAU32[(rm_idx * Int32(self.rk) + rk) * Int32(128) + r32 * Int32(4) + r4] = sf_u32

    class _FusedSoftcappedGluBwdSm120:
        """SM120 CuTe-DSL Reverse SonicMoE SoftcappedSwiGLU bwd (+ deterministic 0-atomic algebraic dw, BAR<=1)."""

        def __init__(
            self,
            k_dim: int,
            num_experts: int,
            saved_fp8_gu: bool,
            has_rw: bool,
            use_g_ratio: bool,
            has_dw: bool,
        ):
            self.k_dim = k_dim
            self.num_experts = num_experts
            self.saved_fp8_gu = saved_fp8_gu
            self.has_rw = has_rw
            self.use_g_ratio = use_g_ratio
            self.has_dw = has_dw
            self.n_blk = k_dim // 16
            self.rk = k_dim // 64
            if has_dw:
                self.rows_per_cta, self.num_threads = _cute_pick_rows_per_cta(k_dim)
                self.grp_sz = math.gcd(32, self.n_blk)
                self.n_grps = self.n_blk // self.grp_sz
            else:
                self.rows_per_cta = 1
                self.num_threads = 128
                self.grp_sz = 1
                self.n_grps = 1

        @cute.jit
        def __call__(
            self,
            mGUU32: cute.Tensor,
            mDMidU32: cute.Tensor,
            mGRatio: cute.Tensor,
            mAmaxI32: cute.Tensor,
            mPtsOut: cute.Tensor,
            mQAU32: cute.Tensor,
            mSFAU32: cute.Tensor,
            mOffs: cute.Tensor,
            mSrSeed: cute.Tensor,
            gate_cap: Float32,
            up_cap: Float32,
            grad_bound: Float32,
            mGuScU32: cute.Tensor | None = None,
            mRW: cute.Tensor | None = None,
            mDW: cute.Tensor | None = None,
            stream: _cuda_driver.CUstream = None,
        ):
            total_m = cute.size(mDMidU32.shape[0])
            if const_expr(self.has_dw):
                grid_x = (total_m + Int32(self.rows_per_cta - 1)) // Int32(self.rows_per_cta)
            else:
                total_blks = total_m * Int32(self.n_blk)
                grid_x = (total_blks + Int32(self.num_threads - 1)) // Int32(self.num_threads)
            s_part_t = cute.struct.MemRange[Float32, max(1, self.rows_per_cta * self.n_grps)]

            @cute.struct
            class Shared:
                s_part: s_part_t

            self.kernel(
                mGUU32,
                mDMidU32,
                mGRatio,
                mAmaxI32,
                mPtsOut,
                mQAU32,
                mSFAU32,
                mOffs,
                mSrSeed,
                gate_cap,
                up_cap,
                grad_bound,
                mGuScU32,
                mRW,
                mDW,
                total_m,
                Shared,
            ).launch(grid=(grid_x, 1, 1), block=(self.num_threads, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            mGUU32: cute.Tensor,
            mDMidU32: cute.Tensor,
            mGRatio: cute.Tensor,
            mAmaxI32: cute.Tensor,
            mPtsOut: cute.Tensor,
            mQAU32: cute.Tensor,
            mSFAU32: cute.Tensor,
            mOffs: cute.Tensor,
            mSrSeed: cute.Tensor,
            gate_cap: Float32,
            up_cap: Float32,
            grad_bound: Float32,
            mGuScU32: cute.Tensor | None,
            mRW: cute.Tensor | None,
            mDW: cute.Tensor | None,
            total_m: Int32,
            Shared: cutlass.Constexpr,
        ):
            bid, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            amax_dmid = _cute_ptx_i32_bits_to_f32(mAmaxI32[0])
            pts_a = cute.arch.fmax((grad_bound * amax_dmid) * Float32(1.0 / (448.0 * 6.0)), Float32(1e-12))
            if bid == Int32(0) and tid == Int32(0):
                mPtsOut[0] = pts_a

            if const_expr(self.has_dw):
                r_off = tid // Int32(self.n_blk)
                blk = tid - r_off * Int32(self.n_blk)
                out_row = bid * Int32(self.rows_per_cta) + r_off
                smem = _CuteSmemAllocator()
                st = smem.allocate(Shared)
                s_part = st.s_part.get_tensor(
                    cute.make_layout((self.rows_per_cta, self.n_grps), stride=(self.n_grps, 1))
                )
            else:
                global_blk = bid * Int32(self.num_threads) + tid
                out_row = global_blk // Int32(self.n_blk)
                blk = global_blk - out_row * Int32(self.n_blk)
                r_off = Int32(0)

            if out_row < total_m:
                rk = blk >> Int32(2)
                sub4 = blk & Int32(3)
                inv_pts_a = _cute_ptx_rcp_full_f32(pts_a)
                inv_gate_cap = _cute_ptx_rcp_full_f32(gate_cap)
                inv_up_cap = _cute_ptx_rcp_full_f32(up_cap)
                sr_seed = Uint32(mSrSeed[0])

                e, m_start = _cute_find_expert(mOffs, out_row, self.num_experts)
                g_ratio = mGRatio[e] if const_expr(self.use_g_ratio) else Float32(1.0)
                scale_e = g_ratio * inv_pts_a
                rw_val = Float32(mRW[out_row]) if const_expr(self.has_rw) else Float32(1.0)
                dout_mult = rw_val * scale_e if const_expr(self.has_rw) else scale_e

                # Load d_mid[0..15] via 2x 128-bit L1::evict_first loads (mDMidU32 is [M, K//2] uint32)
                dm_row_u32 = Int64(out_row) * Int64(self.k_dim // 2)
                dm_blk_u32 = Int64(blk * Int32(8))
                dp0, dp1, dp2, dp3 = _cute_ptx_ld_v4_u32_ef(mDMidU32.iterator + dm_row_u32 + dm_blk_u32)
                dp4, dp5, dp6, dp7 = _cute_ptx_ld_v4_u32_ef(mDMidU32.iterator + dm_row_u32 + dm_blk_u32 + Int64(4))
                d0, d1 = _cute_ptx_unpack_bf16x2_to_f32x2(dp0)
                d2, d3 = _cute_ptx_unpack_bf16x2_to_f32x2(dp1)
                d4, d5 = _cute_ptx_unpack_bf16x2_to_f32x2(dp2)
                d6, d7 = _cute_ptx_unpack_bf16x2_to_f32x2(dp3)
                d8, d9 = _cute_ptx_unpack_bf16x2_to_f32x2(dp4)
                d10, d11 = _cute_ptx_unpack_bf16x2_to_f32x2(dp5)
                d12, d13 = _cute_ptx_unpack_bf16x2_to_f32x2(dp6)
                d14, d15 = _cute_ptx_unpack_bf16x2_to_f32x2(dp7)
                d_vals = (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15)

                rYG = cute.make_rmem_tensor((16,), Float32)
                rYU = cute.make_rmem_tensor((16,), Float32)
                amax_g = Float32(0.0)
                amax_u = Float32(0.0)
                dw_local = Float32(0.0)

                if const_expr(self.saved_fp8_gu):
                    g_sc = _cute_ptx_f16_pair_extract_f32(mGuScU32[out_row, rk >> Int32(1)], rk & Int32(1))
                    u_sc = _cute_ptx_f16_pair_extract_f32(
                        mGuScU32[out_row, Int32(self.rk // 2) + (rk >> Int32(1))], rk & Int32(1)
                    )
                    gu_row_u32 = Int64(out_row) * Int64(self.k_dim // 2)
                    gf0, gf1, gf2, gf3 = _cute_ptx_ld_v4_u32_ef(mGUU32.iterator + gu_row_u32 + Int64(blk * Int32(4)))
                    uf0, uf1, uf2, uf3 = _cute_ptx_ld_v4_u32_ef(
                        mGUU32.iterator + gu_row_u32 + Int64((Int32(self.n_blk) + blk) * Int32(4))
                    )
                    gf_tup = (gf0, gf1, gf2, gf3)
                    uf_tup = (uf0, uf1, uf2, uf3)
                    for q in cutlass.range_constexpr(4):
                        g0, g1, g2, g3 = _cute_ptx_unpack_4xe4m3_u32_to_f32x4(gf_tup[q])
                        u0, u1, u2, u3 = _cute_ptx_unpack_4xe4m3_u32_to_f32x4(uf_tup[q])
                        gv = (g0 * g_sc, g1 * g_sc, g2 * g_sc, g3 * g_sc)
                        uv = (u0 * u_sc, u1 * u_sc, u2 * u_sc, u3 * u_sc)
                        for j in cutlass.range_constexpr(4):
                            idx = q * 4 + j
                            d_v = d_vals[idx]
                            ds = d_v * dout_mult
                            g_v = gv[j]
                            u_v = uv[j]
                            tg = _cute_ptx_tanh_approx(g_v * inv_gate_cap)
                            tu = _cute_ptx_tanh_approx(u_v * inv_up_cap)
                            s = Float32(0.5) + Float32(0.5) * _cute_ptx_tanh_approx(g_v * Float32(0.5))
                            act = (gate_cap * tg) * s
                            up_val = up_cap * tu
                            if const_expr(self.has_dw):
                                dw_local = dw_local + d_v * (act * up_val)
                            dact_dg = (Float32(1.0) - tg * tg) * s + act * (Float32(1.0) - s)
                            yg = ds * up_val * dact_dg
                            yu = ds * act * (Float32(1.0) - tu * tu)
                            rYG[idx] = yg
                            rYU[idx] = yu
                            amax_g = cute.arch.fmax(amax_g, cute.math.absf(yg))
                            amax_u = cute.arch.fmax(amax_u, cute.math.absf(yu))
                else:
                    gu_row_u32 = Int64(out_row) * Int64(self.k_dim)
                    g_blk_u32 = Int64(blk * Int32(8))
                    u_blk_u32 = Int64(self.k_dim // 2) + g_blk_u32
                    for h in cutlass.range_constexpr(2):
                        h_off = Int64(h * 4)
                        gp0, gp1, gp2, gp3 = _cute_ptx_ld_v4_u32_ef(mGUU32.iterator + gu_row_u32 + g_blk_u32 + h_off)
                        up0, up1, up2, up3 = _cute_ptx_ld_v4_u32_ef(mGUU32.iterator + gu_row_u32 + u_blk_u32 + h_off)
                        g0, g1 = _cute_ptx_unpack_bf16x2_to_f32x2(gp0)
                        g2, g3 = _cute_ptx_unpack_bf16x2_to_f32x2(gp1)
                        g4, g5 = _cute_ptx_unpack_bf16x2_to_f32x2(gp2)
                        g6, g7 = _cute_ptx_unpack_bf16x2_to_f32x2(gp3)
                        u0, u1 = _cute_ptx_unpack_bf16x2_to_f32x2(up0)
                        u2, u3 = _cute_ptx_unpack_bf16x2_to_f32x2(up1)
                        u4, u5 = _cute_ptx_unpack_bf16x2_to_f32x2(up2)
                        u6, u7 = _cute_ptx_unpack_bf16x2_to_f32x2(up3)
                        gv = (g0, g1, g2, g3, g4, g5, g6, g7)
                        uv = (u0, u1, u2, u3, u4, u5, u6, u7)
                        for j in cutlass.range_constexpr(8):
                            idx = h * 8 + j
                            d_v = d_vals[idx]
                            ds = d_v * dout_mult
                            g_v = gv[j]
                            u_v = uv[j]
                            tg = _cute_ptx_tanh_approx(g_v * inv_gate_cap)
                            tu = _cute_ptx_tanh_approx(u_v * inv_up_cap)
                            s = Float32(0.5) + Float32(0.5) * _cute_ptx_tanh_approx(g_v * Float32(0.5))
                            act = (gate_cap * tg) * s
                            up_val = up_cap * tu
                            if const_expr(self.has_dw):
                                dw_local = dw_local + d_v * (act * up_val)
                            dact_dg = (Float32(1.0) - tg * tg) * s + act * (Float32(1.0) - s)
                            yg = ds * up_val * dact_dg
                            yu = ds * act * (Float32(1.0) - tu * tu)
                            rYG[idx] = yg
                            rYU[idx] = yu
                            amax_g = cute.arch.fmax(amax_g, cute.math.absf(yg))
                            amax_u = cute.arch.fmax(amax_u, cute.math.absf(yu))

                scg_u8 = _cute_e4m3_ceil_u8(amax_g * Float32(1.0 / 6.0))
                inv_scg = _cute_ptx_rcp_full_f32(_cute_ptx_e4m3_u8_to_f32(scg_u8))
                scu_u8 = _cute_e4m3_ceil_u8(amax_u * Float32(1.0 / 6.0))
                inv_scu = _cute_ptx_rcp_full_f32(_cute_ptx_e4m3_u8_to_f32(scu_u8))
                base_ctr = Uint32(out_row * Int32(self.k_dim // 2) + blk * Int32(8))

                ug0, ug1, uu0, uu1 = _cute_ptx_philox4x32_7_uniform(sr_seed, base_ctr)
                ug2, ug3, uu2, uu3 = _cute_ptx_philox4x32_7_uniform(sr_seed, base_ctr + Uint32(1))
                ug4, ug5, uu4, uu5 = _cute_ptx_philox4x32_7_uniform(sr_seed, base_ctr + Uint32(2))
                ug6, ug7, uu6, uu7 = _cute_ptx_philox4x32_7_uniform(sr_seed, base_ctr + Uint32(3))
                qg_lo = _cute_ptx_pack_8xe2m1_to_u32(
                    _cute_sr_e2m1_f32(rYG[0] * inv_scg, ug0),
                    _cute_sr_e2m1_f32(rYG[1] * inv_scg, ug1),
                    _cute_sr_e2m1_f32(rYG[2] * inv_scg, ug2),
                    _cute_sr_e2m1_f32(rYG[3] * inv_scg, ug3),
                    _cute_sr_e2m1_f32(rYG[4] * inv_scg, ug4),
                    _cute_sr_e2m1_f32(rYG[5] * inv_scg, ug5),
                    _cute_sr_e2m1_f32(rYG[6] * inv_scg, ug6),
                    _cute_sr_e2m1_f32(rYG[7] * inv_scg, ug7),
                )
                qu_lo = _cute_ptx_pack_8xe2m1_to_u32(
                    _cute_sr_e2m1_f32(rYU[0] * inv_scu, uu0),
                    _cute_sr_e2m1_f32(rYU[1] * inv_scu, uu1),
                    _cute_sr_e2m1_f32(rYU[2] * inv_scu, uu2),
                    _cute_sr_e2m1_f32(rYU[3] * inv_scu, uu3),
                    _cute_sr_e2m1_f32(rYU[4] * inv_scu, uu4),
                    _cute_sr_e2m1_f32(rYU[5] * inv_scu, uu5),
                    _cute_sr_e2m1_f32(rYU[6] * inv_scu, uu6),
                    _cute_sr_e2m1_f32(rYU[7] * inv_scu, uu7),
                )

                ug0, ug1, uu0, uu1 = _cute_ptx_philox4x32_7_uniform(sr_seed, base_ctr + Uint32(4))
                ug2, ug3, uu2, uu3 = _cute_ptx_philox4x32_7_uniform(sr_seed, base_ctr + Uint32(5))
                ug4, ug5, uu4, uu5 = _cute_ptx_philox4x32_7_uniform(sr_seed, base_ctr + Uint32(6))
                ug6, ug7, uu6, uu7 = _cute_ptx_philox4x32_7_uniform(sr_seed, base_ctr + Uint32(7))
                qg_hi = _cute_ptx_pack_8xe2m1_to_u32(
                    _cute_sr_e2m1_f32(rYG[8] * inv_scg, ug0),
                    _cute_sr_e2m1_f32(rYG[9] * inv_scg, ug1),
                    _cute_sr_e2m1_f32(rYG[10] * inv_scg, ug2),
                    _cute_sr_e2m1_f32(rYG[11] * inv_scg, ug3),
                    _cute_sr_e2m1_f32(rYG[12] * inv_scg, ug4),
                    _cute_sr_e2m1_f32(rYG[13] * inv_scg, ug5),
                    _cute_sr_e2m1_f32(rYG[14] * inv_scg, ug6),
                    _cute_sr_e2m1_f32(rYG[15] * inv_scg, ug7),
                )
                qu_hi = _cute_ptx_pack_8xe2m1_to_u32(
                    _cute_sr_e2m1_f32(rYU[8] * inv_scu, uu0),
                    _cute_sr_e2m1_f32(rYU[9] * inv_scu, uu1),
                    _cute_sr_e2m1_f32(rYU[10] * inv_scu, uu2),
                    _cute_sr_e2m1_f32(rYU[11] * inv_scu, uu3),
                    _cute_sr_e2m1_f32(rYU[12] * inv_scu, uu4),
                    _cute_sr_e2m1_f32(rYU[13] * inv_scu, uu5),
                    _cute_sr_e2m1_f32(rYU[14] * inv_scu, uu6),
                    _cute_sr_e2m1_f32(rYU[15] * inv_scu, uu7),
                )
                rQG = cute.make_rmem_tensor((2,), Uint32)
                rQG[0] = qg_lo
                rQG[1] = qg_hi
                cute.local_tile(mQAU32[out_row, None], (2,), (blk,)).store(rQG.load())
                rQU = cute.make_rmem_tensor((2,), Uint32)
                rQU[0] = qu_lo
                rQU[1] = qu_hi
                cute.local_tile(mQAU32[out_row, None], (2,), (Int32(self.n_blk) + blk,)).store(rQU.load())

                sg1 = cute.arch.shuffle_sync_bfly(scg_u8, offset=1)
                pg = scg_u8 | (sg1 << Uint32(8))
                sfg_u32 = pg | (cute.arch.shuffle_sync_bfly(pg, offset=2) << Uint32(16))

                su1 = cute.arch.shuffle_sync_bfly(scu_u8, offset=1)
                pu = scu_u8 | (su1 << Uint32(8))
                sfu_u32 = pu | (cute.arch.shuffle_sync_bfly(pu, offset=2) << Uint32(16))

                if sub4 == Int32(0):
                    r_local = out_row - m_start
                    rm_idx = (m_start >> Int32(7)) + e + (r_local >> Int32(7))
                    r4 = (r_local >> Int32(5)) & Int32(3)
                    r32 = r_local & Int32(31)
                    two_rk = self.rk * 2
                    row_off = r32 * Int32(4) + r4
                    mSFAU32[(rm_idx * Int32(two_rk) + rk) * Int32(128) + row_off] = sfg_u32
                    mSFAU32[(rm_idx * Int32(two_rk) + Int32(self.rk) + rk) * Int32(128) + row_off] = sfu_u32

                if const_expr(self.has_dw):
                    if const_expr(self.grp_sz >= 2):
                        dw_local = dw_local + cute.arch.shuffle_sync_bfly(dw_local, offset=1)
                    if const_expr(self.grp_sz >= 4):
                        dw_local = dw_local + cute.arch.shuffle_sync_bfly(dw_local, offset=2)
                    if const_expr(self.grp_sz >= 8):
                        dw_local = dw_local + cute.arch.shuffle_sync_bfly(dw_local, offset=4)
                    if const_expr(self.grp_sz >= 16):
                        dw_local = dw_local + cute.arch.shuffle_sync_bfly(dw_local, offset=8)
                    if const_expr(self.grp_sz >= 32):
                        dw_local = dw_local + cute.arch.shuffle_sync_bfly(dw_local, offset=16)
                    if (blk & Int32(self.grp_sz - 1)) == Int32(0):
                        s_part[r_off, blk // Int32(self.grp_sz)] = dw_local

            if const_expr(self.has_dw):
                cute.arch.barrier()
                if tid < Int32(self.rows_per_cta):
                    row_w = bid * Int32(self.rows_per_cta) + tid
                    if row_w < total_m:
                        acc = Float32(0.0)
                        for g in cutlass.range_constexpr(self.n_grps):
                            acc = acc + s_part[tid, g]
                        mDW[row_w] = acc


def _can_use_sm120_moe_aux_cute(device: torch.device | int | None) -> bool:
    """Whether SM120 CuTe-DSL MoE aux superkernels can run on ``device`` (False on CPU or TRITON_INTERPRET)."""
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        return False
    return _is_sm120_cuda_device(device)


def _get_or_compile_gather_nvfp4_sm120(
    k_dim: int,
    num_experts: int,
    use_g_ratio: bool,
    use_sf_sr: bool,
    a_idx_is_i64: bool = False,
):
    """Compile and cache ``_GatherNvfp4VarlenBlockedSm120`` once (safe against CUDA graph capture)."""
    if not _HAS_QUACK_SM120_EPI or k_dim <= 0 or k_dim % 64 != 0 or num_experts < 1:
        return None
    key = (k_dim, num_experts, use_g_ratio, use_sf_sr, a_idx_is_i64)
    cached = _w4a4_gather_cute_cache.get(key)
    if cached is not None:
        return cached if cached is not False else None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None

    def _compile():
        n_sym, m_sym, sf_sym = cute.sym_int(), cute.sym_int(), cute.sym_int()
        op = _GatherNvfp4VarlenBlockedSm120(k_dim, num_experts, use_g_ratio, use_sf_sr, 4)
        idx_dt = Int64 if a_idx_is_i64 else Int32
        idx_al = 8 if a_idx_is_i64 else 4
        sr_t = cute.runtime.make_fake_tensor(Int32, (1,), stride=(1,), assumed_align=4) if use_sf_sr else None
        return cute.compile(
            op,
            cute.runtime.make_fake_tensor(Uint32, (n_sym, k_dim // 8), stride=(k_dim // 8, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(Float32, (n_sym, k_dim // 16), stride=(k_dim // 16, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(idx_dt, (m_sym,), stride=(1,), assumed_align=idx_al),
            cute.runtime.make_fake_tensor(Float32, (num_experts,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(Uint32, (m_sym, k_dim // 8), stride=(k_dim // 8, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(Uint32, (sf_sym,), stride=(1,), assumed_align=16),
            cute.runtime.make_fake_tensor(Int32, (num_experts,), stride=(1,), assumed_align=4),
            sr_t,
            _quack_make_fake_stream(),
            options="--enable-tvm-ffi --gpu-arch sm_120a",
        )

    try:
        compiled = load_or_compile_cute_dsl("sm120_w4a4_gather_nvfp4", key, [Path(__file__)], _compile)
    except Exception:
        _w4a4_gather_cute_cache[key] = False
        return None
    _w4a4_gather_cute_cache[key] = compiled
    return compiled


def _get_or_compile_glu_fwd_nvfp4_sm120(
    k_dim: int,
    num_experts: int,
    use_g_ratio: bool,
    use_46: bool,
    scale_mode: int,
    save_fp8_gu: bool,
    use_hw_tanh: bool,
):
    """Compile and cache ``_FusedSoftcappedGluFwdSm120`` once (safe against CUDA graph capture)."""
    if not _HAS_QUACK_SM120_EPI or k_dim <= 0 or k_dim % 64 != 0 or (k_dim // 16) % 8 != 0 or num_experts < 1:
        return None
    key = (k_dim, num_experts, use_g_ratio, use_46, scale_mode, save_fp8_gu, use_hw_tanh)
    cached = _w4a4_glu_fwd_cute_cache.get(key)
    if cached is not None:
        return cached if cached is not False else None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None

    def _compile():
        m_sym, sf_sym = cute.sym_int(), cute.sym_int()
        op = _FusedSoftcappedGluFwdSm120(k_dim, num_experts, use_g_ratio, use_46, scale_mode, save_fp8_gu, use_hw_tanh)
        if save_fp8_gu:
            md_sym = cute.sym_int()
            f8_t = cute.runtime.make_fake_tensor(
                Uint32, (md_sym, k_dim // 2), stride=(k_dim // 2, 1), assumed_align=16
            )
            sc_t = cute.runtime.make_fake_tensor(
                Uint32, (md_sym, k_dim // 64), stride=(k_dim // 64, 1), assumed_align=4
            )
        else:
            f8_t = None
            sc_t = None
        return cute.compile(
            op,
            cute.runtime.make_fake_tensor(Uint32, (m_sym, k_dim), stride=(k_dim, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(Float32, (num_experts,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(Uint32, (m_sym, k_dim // 8), stride=(k_dim // 8, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(Uint32, (sf_sym,), stride=(1,), assumed_align=16),
            cute.runtime.make_fake_tensor(Int32, (num_experts,), stride=(1,), assumed_align=4),
            Float32(4.0),
            Float32(25.0),
            f8_t,
            sc_t,
            _quack_make_fake_stream(),
            options="--enable-tvm-ffi --gpu-arch sm_120a",
        )

    try:
        compiled = load_or_compile_cute_dsl("sm120_w4a4_glu_fwd_nvfp4", key, [Path(__file__)], _compile)
    except Exception:
        _w4a4_glu_fwd_cute_cache[key] = False
        return None
    _w4a4_glu_fwd_cute_cache[key] = compiled
    return compiled


def _get_or_compile_glu_bwd_nvfp4_sm120(
    k_dim: int,
    num_experts: int,
    saved_fp8_gu: bool,
    has_rw: bool,
    use_g_ratio: bool,
    has_dw: bool,
    rw_is_bf16: bool = False,
):
    """Compile and cache ``_FusedSoftcappedGluBwdSm120`` once (safe against CUDA graph capture)."""
    if (
        not _HAS_QUACK_SM120_EPI
        or k_dim <= 0
        or k_dim % 64 != 0
        or (k_dim // 16) % 8 != 0
        or num_experts < 1
        or (has_dw and _cute_pick_rows_per_cta(k_dim)[1] > 1024)
    ):
        return None
    eff_rw_bf16 = bool(rw_is_bf16) if has_rw else False
    key = (k_dim, num_experts, saved_fp8_gu, has_rw, use_g_ratio, has_dw, eff_rw_bf16)
    cached = _w4a4_glu_bwd_cute_cache.get(key)
    if cached is not None:
        return cached if cached is not False else None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None

    def _compile():
        m_sym, sf_sym = cute.sym_int(), cute.sym_int()
        op = _FusedSoftcappedGluBwdSm120(k_dim, num_experts, saved_fp8_gu, has_rw, use_g_ratio, has_dw)
        gu_cols_u32 = (k_dim // 2) if saved_fp8_gu else k_dim
        gu_t = cute.runtime.make_fake_tensor(Uint32, (m_sym, gu_cols_u32), stride=(gu_cols_u32, 1), assumed_align=16)
        sc_t = (
            cute.runtime.make_fake_tensor(Uint32, (m_sym, k_dim // 64), stride=(k_dim // 64, 1), assumed_align=4)
            if saved_fp8_gu
            else None
        )
        rw_dt = BFloat16 if eff_rw_bf16 else Float32
        rw_al = 2 if eff_rw_bf16 else 4
        rw_t = cute.runtime.make_fake_tensor(rw_dt, (m_sym,), stride=(1,), assumed_align=rw_al) if has_rw else None
        dw_t = cute.runtime.make_fake_tensor(Float32, (m_sym,), stride=(1,), assumed_align=4) if has_dw else None
        return cute.compile(
            op,
            gu_t,
            cute.runtime.make_fake_tensor(Uint32, (m_sym, k_dim // 2), stride=(k_dim // 2, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(Float32, (num_experts,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(Int32, (1,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(Float32, (1,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(Uint32, (m_sym, k_dim // 4), stride=(k_dim // 4, 1), assumed_align=16),
            cute.runtime.make_fake_tensor(Uint32, (sf_sym,), stride=(1,), assumed_align=16),
            cute.runtime.make_fake_tensor(Int32, (num_experts,), stride=(1,), assumed_align=4),
            cute.runtime.make_fake_tensor(Int32, (1,), stride=(1,), assumed_align=4),
            Float32(4.0),
            Float32(25.0),
            Float32(23.16),
            sc_t,
            rw_t,
            dw_t,
            _quack_make_fake_stream(),
            options="--enable-tvm-ffi --gpu-arch sm_120a",
        )

    try:
        compiled = load_or_compile_cute_dsl("sm120_w4a4_glu_bwd_nvfp4", key, [Path(__file__)], _compile)
    except Exception:
        _w4a4_glu_bwd_cute_cache[key] = False
        return None
    _w4a4_glu_bwd_cute_cache[key] = compiled
    return compiled


def _launch_gather_nvfp4_varlen_blocked(
    q_tok: torch.Tensor,
    sc_tok: torch.Tensor,
    a_idx_c: torch.Tensor,
    g_ratio: torch.Tensor,
    qa_u8: torch.Tensor,
    sfa_blocked: torch.Tensor,
    offs_c: torch.Tensor,
    seed_arg: torch.Tensor,
    *,
    k_dim: int,
    num_experts: int,
    num_progs: int,
    use_g_ratio: bool,
    use_sf_sr: bool,
) -> None:
    if (
        _can_use_sm120_moe_aux_cute(qa_u8.device)
        and qa_u8.shape[0] > 0
        and a_idx_c.dtype in (torch.int32, torch.int64)
        and q_tok.data_ptr() % 16 == 0
        and sc_tok.data_ptr() % 16 == 0
        and qa_u8.data_ptr() % 16 == 0
        and sfa_blocked.data_ptr() % 16 == 0
    ):
        a_idx_is_i64 = a_idx_c.dtype == torch.int64
        compiled = _get_or_compile_gather_nvfp4_sm120(k_dim, num_experts, use_g_ratio, use_sf_sr, a_idx_is_i64)
        if compiled is not None:
            compiled(
                q_tok.view(torch.uint32),
                sc_tok,
                a_idx_c,
                g_ratio,
                qa_u8.view(torch.uint32),
                sfa_blocked.view(torch.uint8).view(torch.uint32).reshape(-1),
                offs_c,
                seed_arg if use_sf_sr else None,
            )
            return
    _gather_nvfp4_varlen_blocked_kernel[(num_progs,)](
        q_tok,
        sc_tok,
        a_idx_c,
        g_ratio,
        qa_u8,
        sfa_blocked,
        offs_c,
        seed_arg,
        K=k_dim,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=num_progs,
        RK_PER_TILE=_pick_rk_per_tile(k_dim),
        USE_G_RATIO=use_g_ratio,
        USE_SF_SR=use_sf_sr,
        SF_PAD=0,
        num_warps=4,
        num_stages=2,
    )


def _launch_fused_softcapped_glu_varlen_nvfp4(
    gu_c: torch.Tensor,
    g_ratio: torch.Tensor,
    pts_a: torch.Tensor,
    qa_u8: torch.Tensor,
    sfa_blocked: torch.Tensor,
    gu_f8_arg: torch.Tensor,
    gu_sc_arg: torch.Tensor,
    offs_c: torch.Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    total_m: int,
    k_dim: int,
    num_experts: int,
    num_progs: int,
    use_g_ratio: bool,
    use_46: bool,
    use_rht: bool,
    scale_mode: int,
    save_fp8_gu: bool,
    use_hw_tanh: bool,
) -> None:
    if (
        not use_rht
        and _can_use_sm120_moe_aux_cute(gu_c.device)
        and total_m > 0
        and (total_m * (k_dim // 16)) % 32 == 0
        and gu_c.dtype == torch.bfloat16
        and gu_c.data_ptr() % 16 == 0
        and qa_u8.data_ptr() % 16 == 0
        and sfa_blocked.data_ptr() % 16 == 0
        and (not save_fp8_gu or (gu_f8_arg.data_ptr() % 16 == 0 and gu_sc_arg.data_ptr() % 4 == 0))
    ):
        compiled = _get_or_compile_glu_fwd_nvfp4_sm120(
            k_dim, num_experts, use_g_ratio, use_46, scale_mode, save_fp8_gu, use_hw_tanh
        )
        if compiled is not None:
            compiled(
                gu_c.view(torch.uint32),
                g_ratio,
                pts_a,
                qa_u8.view(torch.uint32),
                sfa_blocked.view(torch.uint8).view(torch.uint32).reshape(-1),
                offs_c,
                float(gate_cap),
                float(up_cap),
                gu_f8_arg.view(torch.uint8).view(torch.uint32) if save_fp8_gu else None,
                gu_sc_arg.view(torch.uint32) if save_fp8_gu else None,
            )
            return
    _fused_softcapped_glu_varlen_nvfp4_kernel[(num_progs,)](
        gu_c,
        g_ratio,
        pts_a,
        qa_u8,
        sfa_blocked,
        gu_f8_arg,
        gu_sc_arg,
        offs_c,
        float(gate_cap),
        float(up_cap),
        K=k_dim,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=num_progs,
        USE_G_RATIO=use_g_ratio,
        USE_46=use_46,
        USE_RHT=use_rht,
        SCALE_MODE=scale_mode,
        SAVE_FP8_GU=save_fp8_gu,
        USE_HW_TANH=use_hw_tanh,
        SF_PAD=0,
        num_warps=4 if total_m >= 32768 else 8,
        num_stages=2,
    )


def _launch_fused_softcapped_glu_bwd_varlen_nvfp4(
    gu_c: torch.Tensor,
    gu_sc_c: torch.Tensor,
    d_mid_c: torch.Tensor,
    rw_c: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    amax_dmid_i32: torch.Tensor,
    pts_dgu: torch.Tensor,
    qdgu_u8: torch.Tensor,
    sfa_blocked: torch.Tensor,
    offs_c: torch.Tensor,
    seed_counter: torch.Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    grad_bound: float,
    k_mid: int,
    num_experts: int,
    num_progs: int,
    saved_fp8_gu: bool,
    has_rw: bool,
    use_ms_eden: bool,
) -> None:
    if (
        not use_ms_eden
        and _can_use_sm120_moe_aux_cute(d_mid_c.device)
        and d_mid_c.shape[0] > 0
        and (d_mid_c.shape[0] * (k_mid // 16)) % 32 == 0
        and d_mid_c.dtype == torch.bfloat16
        and (saved_fp8_gu or gu_c.dtype == torch.bfloat16)
        and (not has_rw or rw_c.dtype in (torch.float32, torch.bfloat16))
        and d_mid_c.data_ptr() % 16 == 0
        and gu_c.data_ptr() % 16 == 0
        and qdgu_u8.data_ptr() % 16 == 0
        and sfa_blocked.data_ptr() % 16 == 0
        and (not saved_fp8_gu or gu_sc_c.data_ptr() % 4 == 0)
    ):
        rw_is_bf16 = has_rw and rw_c.dtype == torch.bfloat16
        compiled = _get_or_compile_glu_bwd_nvfp4_sm120(
            k_mid, num_experts, saved_fp8_gu, has_rw, True, False, rw_is_bf16
        )
        if compiled is not None:
            gu_u32 = gu_c.view(torch.uint8).view(torch.uint32) if saved_fp8_gu else gu_c.view(torch.uint32)
            compiled(
                gu_u32,
                d_mid_c.view(torch.uint32),
                wt_g_ratio,
                amax_dmid_i32,
                pts_dgu,
                qdgu_u8.view(torch.uint32),
                sfa_blocked.view(torch.uint8).view(torch.uint32).reshape(-1),
                offs_c,
                seed_counter,
                float(gate_cap),
                float(up_cap),
                float(grad_bound),
                gu_sc_c.view(torch.uint32) if saved_fp8_gu else None,
                rw_c if has_rw else None,
                None,
            )
            return
    _fused_softcapped_glu_bwd_varlen_nvfp4_kernel[(num_progs,)](
        gu_c,
        gu_sc_c,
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
        SF_PAD=0,
        num_warps=8,
        num_stages=2,
    )


@triton.jit
def _quantize_varlen_nvfp4_kernel(
    a_ptr,
    a_idx_ptr,
    g_ratio_ptr,
    amax_i32_ptr,
    pts_a_out_ptr,
    qa_ptr,
    sfa_ptr,
    offs_ptr,
    sr_seed_ptr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    USE_A_IDX: tl.constexpr,
    USE_G_RATIO: tl.constexpr,
    USE_SR: tl.constexpr,
    USE_46: tl.constexpr,
    USE_RHT: tl.constexpr,
    USE_MS_EDEN: tl.constexpr,
    SCALE_MODE: tl.constexpr = 0,
    USE_PTX: tl.constexpr = True,
    SF_PAD: tl.constexpr = 0,
):
    """Single-launch zero-sync varlen_m Quartet II NVFP4 quantizer + direct ``sm_120`` blocked-SF writer."""
    pid = tl.program_id(0)
    RK: tl.constexpr = K // 64
    K_HALF: tl.constexpr = K // 2
    tile_cursor = 0
    next_tile = pid

    # Keep PTS_DIV=6.0 in non-RHT forward (avoids 1.5x small-block underflow while 99.9%+ blocks have full 4/6 range).
    PTS_DIV: tl.constexpr = 1.0 if USE_RHT else (4.0 if USE_MS_EDEN else 6.0)
    amax_global = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    pts_a = tl.maximum(amax_global * (1.0 / (448.0 * PTS_DIV)), 1e-12)
    if pid == 0:
        tl.store(pts_a_out_ptr, pts_a)
    inv_pts_a = 1.0 / pts_a
    sr_seed = tl.load(sr_seed_ptr) if USE_SR else 0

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
                base_rm = (m_start // 128) + e

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    pid_m = local_tile // RK
                    rk_idx = local_tile % RK

                    r_local = pid_m * 32 + offs_r32
                    m_mask = r_local < m_len
                    out_row = (m_start + r_local).to(tl.int64)
                    src_row = tl.load(a_idx_ptr + out_row, mask=m_mask, other=0).to(tl.int64) if USE_A_IDX else out_row

                    a_ptrs = a_ptr + src_row[:, None] * K + (rk_idx * 64 + offs_k64)[None, :].to(tl.int64)
                    x = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
                    if USE_G_RATIO:
                        x = x * g_ratio

                    x_blk = tl.reshape(x, [32, 4, 16])
                    if USE_RHT:
                        x_blk = _fwht16_rht_f32(x_blk)

                    y_blk = x_blk * inv_pts_a
                    amax_y = tl.max(tl.abs(y_blk), axis=2)

                    if USE_SR and USE_MS_EDEN:
                        # Quartet II MS-EDEN: RTN E2M1 + EDEN scale correction (yy/yq) + unbiased E4M3 micro-scale SR.
                        sc0_f32 = tl.minimum(tl.maximum(amax_y * (1.0 / 6.0), 0.001953125), 448.0)
                        x_scaled = y_blk * (1.0 / sc0_f32)[:, :, None]
                        lo, hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
                        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)
                        dq_lo, dq_hi = _decode_e2m1_pair_f32(q_u8, USE_PTX)
                        q_f32 = tl.reshape(tl.join(dq_lo, dq_hi), [32, 4, 16])
                        yy = tl.sum(y_blk * y_blk, axis=2)
                        yq = tl.sum(y_blk * q_f32, axis=2)
                        sc_corr = tl.where(yq > 1e-12, yy / yq, sc0_f32)
                        blk_id = ((m_start + r_local)[:, None] * (K // 16) + (rk_idx * 4 + offs_k4)[None, :]).to(
                            tl.int32
                        )
                        u_blk = tl.rand(sr_seed, blk_id)
                        sc_fp8 = _e4m3_sr_positive(sc_corr, u_blk)
                    elif USE_SR:
                        # Strictly unbiased Philox SR: exact E4M3-ceil guarantees amax_y / sc <= 6.0 (zero clipping!).
                        sc_fp8 = _e4m3_ceil_positive(amax_y * (1.0 / 6.0))
                        inv_sc = 1.0 / sc_fp8.to(tl.float32)
                        x_scaled = tl.reshape(y_blk * inv_sc[:, :, None], [32, 64])
                        elem_id = ((m_start + r_local)[:, None] * K + (rk_idx * 64 + offs_k64)[None, :]).to(tl.int32)
                        u = tl.rand(sr_seed, elem_id)
                        x_sr = _sr_e2m1_f32(x_scaled, u)
                        lo, hi = tl.split(tl.reshape(x_sr, [32, 32, 2]))
                        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)
                    elif USE_46:
                        q_u8, sc_fp8 = _quantize_nvfp4_46_tile(y_blk, amax_y, SCALE_MODE, USE_PTX)
                    else:
                        sc_fp8 = tl.minimum(tl.maximum(amax_y * (1.0 / 6.0), 0.001953125), 448.0).to(tl.float8e4nv)
                        sc_f32 = sc_fp8.to(tl.float32)
                        x_scaled = y_blk * (1.0 / sc_f32)[:, :, None]
                        lo, hi = tl.split(tl.reshape(x_scaled, [32, 32, 2]))
                        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)

                    qa_ptrs = qa_ptr + out_row[:, None] * K_HALF + (rk_idx * 32 + offs_k32)[None, :].to(tl.int64)
                    tl.store(qa_ptrs, q_u8, mask=m_mask[:, None])

                    rm_idx = (base_rm + (pid_m // 4)).to(tl.int64)
                    r4 = (pid_m % 4).to(tl.int64)
                    sf_base = (rm_idx * RK + rk_idx) * 512 + r4 * 4
                    sf_ptrs = sfa_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
                    pad_sc = tl.full((32, 4), SF_PAD, tl.uint8).to(tl.float8e4nv, bitcast=True)
                    sc_out = tl.where(m_mask[:, None], sc_fp8, pad_sc)
                    tl.store(sf_ptrs, sc_out)

                    next_tile += NUM_PROGS
            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _fused_softcapped_glu_varlen_nvfp4_kernel(
    gu_ptr,
    g_ratio_ptr,
    pts_a_out_ptr,
    qa_ptr,
    sfa_ptr,
    gu_f8_ptr,
    gu_sc_ptr,
    offs_ptr,
    gate_cap,
    up_cap,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    USE_G_RATIO: tl.constexpr,
    USE_46: tl.constexpr,
    USE_RHT: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    SAVE_FP8_GU: tl.constexpr,
    USE_PTX: tl.constexpr = True,
    USE_HW_TANH: tl.constexpr = False,
    SF_PAD: tl.constexpr = 0,
):
    """SonicMoE fused SoftcappedSwiGLU -> Quartet II 4/6 NVFP4 + sm_120 blocked-SF (+ optional FP8 ``gate_up`` save)."""
    pid = tl.program_id(0)
    RK: tl.constexpr = K // 64
    K_HALF: tl.constexpr = K // 2
    TWO_K: tl.constexpr = K * 2
    TWO_RK: tl.constexpr = RK * 2
    tile_cursor = 0
    next_tile = pid

    # SoftcappedSwiGLU output is mathematically bounded by gate_cap * up_cap -> zero absmax scan needed!
    PTS_DIV: tl.constexpr = 1.0 if USE_RHT else 6.0
    pts_a = tl.maximum((gate_cap * up_cap) * (1.0 / (448.0 * PTS_DIV)), 1e-12)
    if pid == 0:
        tl.store(pts_a_out_ptr, pts_a)
    inv_pts_a = 1.0 / pts_a
    inv_gate_cap = 1.0 / gate_cap
    inv_up_cap = 1.0 / up_cap

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    sfa_u32_ptr = sfa_ptr.to(tl.pointer_type(tl.uint32))

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, 32)
            expert_end_tile = tile_cursor + num_m_tiles * RK
            if next_tile < expert_end_tile:
                g_ratio = tl.load(g_ratio_ptr + e).to(tl.float32) if USE_G_RATIO else 1.0
                base_rm = (m_start // 128) + e

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    pid_m = local_tile // RK
                    rk_idx = local_tile % RK

                    r_local = pid_m * 32 + offs_r32
                    m_mask = r_local < m_len
                    out_row = (m_start + r_local).to(tl.int64)
                    cols = tl.max_contiguous(tl.multiple_of(rk_idx * 64 + offs_k64, 64), 64).to(tl.int64)
                    cols32 = tl.max_contiguous(tl.multiple_of(rk_idx * 32 + offs_k32, 32), 32).to(tl.int64)
                    row_base = tl.multiple_of(out_row[:, None] * TWO_K, [1, 64])
                    row_kh = tl.multiple_of(out_row[:, None] * K_HALF, [1, 32])

                    if SAVE_FP8_GU:
                        pack_mask = m_mask
                        dst_row_safe = out_row
                        dst_base = tl.multiple_of(dst_row_safe[:, None] * TWO_K, [1, 64])

                    gate = tl.load(
                        tl.multiple_of(gu_ptr + row_base + cols[None, :], [1, 64]),
                        mask=m_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    if SAVE_FP8_GU:
                        # Clamp >= 2^-14 (exact FP16 min normal) so FP16 scales never underflow and match bwd bit-for-bit.
                        g_sc = tl.maximum(tl.max(tl.abs(gate), axis=1) * (1.0 / 448.0), 6.103515625e-5).to(tl.float16)
                        g_f8 = tl.minimum(tl.maximum(gate * (1.0 / g_sc.to(tl.float32)[:, None]), -448.0), 448.0).to(
                            tl.float8e4nv
                        )
                        tl.store(
                            tl.multiple_of(gu_f8_ptr + dst_base + cols[None, :], [1, 64]),
                            g_f8,
                            mask=pack_mask[:, None],
                        )
                        tl.store(gu_sc_ptr + dst_row_safe * TWO_RK + rk_idx, g_sc, mask=pack_mask)
                    if USE_HW_TANH:
                        tg_fwd = _hw_tanh_f32(gate * inv_gate_cap, USE_PTX)
                        act = (gate_cap * tg_fwd) * (0.5 + 0.5 * _hw_tanh_f32(gate * 0.5, USE_PTX))
                    else:
                        tg_fwd = tanh(gate * inv_gate_cap) if USE_PTX else _fast_tanh_f32(gate * inv_gate_cap)
                        act = (gate_cap * tg_fwd) * tl.sigmoid(gate)

                    up = tl.load(
                        tl.multiple_of(gu_ptr + row_base + K + cols[None, :], [1, 64]),
                        mask=m_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    if SAVE_FP8_GU:
                        u_sc = tl.maximum(tl.max(tl.abs(up), axis=1) * (1.0 / 448.0), 6.103515625e-5).to(tl.float16)
                        u_f8 = tl.minimum(tl.maximum(up * (1.0 / u_sc.to(tl.float32)[:, None]), -448.0), 448.0).to(
                            tl.float8e4nv
                        )
                        tl.store(
                            tl.multiple_of(gu_f8_ptr + dst_base + K + cols[None, :], [1, 64]),
                            u_f8,
                            mask=pack_mask[:, None],
                        )
                        tl.store(gu_sc_ptr + dst_row_safe * TWO_RK + RK + rk_idx, u_sc, mask=pack_mask)
                    if USE_HW_TANH:
                        tu_fwd = _hw_tanh_f32(up * inv_up_cap, USE_PTX)
                    else:
                        tu_fwd = tanh(up * inv_up_cap) if USE_PTX else _fast_tanh_f32(up * inv_up_cap)
                    x = act * (up_cap * tu_fwd)
                    if USE_G_RATIO:
                        x = x * g_ratio

                    x_blk = tl.reshape(x, [32, 4, 16])
                    if USE_RHT:
                        x_blk = _fwht16_rht_f32(x_blk)

                    y_blk = x_blk * inv_pts_a
                    amax_y = tl.max(tl.abs(y_blk), axis=2)
                    if USE_46:
                        q_u8, sc_fp8 = _quantize_nvfp4_46_tile(y_blk, amax_y, SCALE_MODE, USE_PTX)
                    else:
                        sc_fp8 = tl.minimum(tl.maximum(amax_y * (1.0 / 6.0), 0.001953125), 448.0).to(tl.float8e4nv)
                        inv_sc = 1.0 / sc_fp8.to(tl.float32)
                        lo, hi = tl.split(tl.reshape(y_blk * inv_sc[:, :, None], [32, 32, 2]))
                        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)

                    tl.store(
                        tl.multiple_of(qa_ptr + row_kh + cols32[None, :], [1, 32]),
                        q_u8,
                        mask=m_mask[:, None],
                    )

                    rm_idx = (base_rm + (pid_m // 4)).to(tl.int64)
                    r4 = (pid_m % 4).to(tl.int64)
                    sf_u32 = tl.where(m_mask, _pack_4xfp8_to_u32(sc_fp8), SF_PAD)
                    tl.store(sfa_u32_ptr + (rm_idx * RK + rk_idx) * 128 + r4 + offs_r32.to(tl.int64) * 4, sf_u32)

                    next_tile += NUM_PROGS
            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _quantize_3d_nvfp4_blocked_kernel(
    x_ptr,
    g_ptr,
    q_ptr,
    sf_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
    USE_46: tl.constexpr = True,
    USE_RHT: tl.constexpr = False,
    USE_PTX: tl.constexpr = True,
):
    """Quantize ``[C, M, K]`` bf16 directly into NVFP4 packed bytes + ``sm_120`` ``(C, M//128, K//64, 32, 4, 4)`` SF."""
    e = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    rk_idx = tl.program_id(2).to(tl.int64)

    RM: tl.constexpr = M // 128
    RK: tl.constexpr = K // 64
    K_HALF: tl.constexpr = K // 2

    inv_g = 1.0 / tl.load(g_ptr + e).to(tl.float32)

    offs_r32 = tl.arange(0, 32)
    offs_k64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_k4 = tl.arange(0, 4)

    rows = (pid_m * 32 + offs_r32).to(tl.int64)
    x_ptrs = x_ptr + (e * M + rows[:, None]) * K + (rk_idx * 64 + offs_k64)[None, :].to(tl.int64)
    x = tl.load(x_ptrs).to(tl.float32)

    x_blk = tl.reshape(x, [32, 4, 16])
    if USE_RHT:
        x_blk = _fwht16_rht_f32(x_blk)
    y_blk = x_blk * inv_g
    amax_y = tl.max(tl.abs(y_blk), axis=2)

    if USE_46:
        # Pure 4/6 (SCALE_MODE=0): norm_ratio ~ 1.0003 vs EDEN's 1.0017 (avoids 40-layer backward norm drift).
        q_u8, sc_fp8 = _quantize_nvfp4_46_tile(y_blk, amax_y, 0, USE_PTX)
    else:
        sc_fp8 = tl.minimum(tl.maximum(amax_y * (1.0 / 6.0), 0.001953125), 448.0).to(tl.float8e4nv)
        inv_sc = 1.0 / sc_fp8.to(tl.float32)
        x_scaled = tl.reshape(y_blk * inv_sc[:, :, None], [32, 32, 2])
        lo, hi = tl.split(x_scaled)
        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)

    q_ptrs = q_ptr + (e * M + rows[:, None]) * K_HALF + (rk_idx * 32 + offs_k32)[None, :].to(tl.int64)
    tl.store(q_ptrs, q_u8)

    rm_idx = (pid_m // 4).to(tl.int64)
    r4 = (pid_m % 4).to(tl.int64)
    sf_base = ((e * RM + rm_idx) * RK + rk_idx) * 512 + r4 * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
    tl.store(sf_ptrs, sc_fp8)


@triton.jit
def _quantize_varlen_mxfp8_kernel(
    a_ptr,
    a_idx_ptr,
    qa_ptr,
    sfa_ptr,
    offs_ptr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    USE_A_IDX: tl.constexpr,
):
    """Single-launch zero-sync varlen_m MXFP8 quantizer + direct ``sm_120`` ``(1, rm, K//128, 32, 4, 4)`` E8M0 SF."""
    pid = tl.program_id(0)
    RK: tl.constexpr = K // 128
    tile_cursor = 0
    next_tile = pid

    offs_r32 = tl.arange(0, 32)
    offs_k128 = tl.arange(0, 128)
    offs_k4 = tl.arange(0, 4)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, 32)
            expert_end_tile = tile_cursor + num_m_tiles * RK
            if next_tile < expert_end_tile:
                base_rm = (m_start // 128) + e
                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    pid_m = local_tile // RK
                    rk_idx = local_tile % RK

                    r_local = pid_m * 32 + offs_r32
                    m_mask = r_local < m_len
                    out_row = (m_start + r_local).to(tl.int64)
                    src_row = tl.load(a_idx_ptr + out_row, mask=m_mask, other=0).to(tl.int64) if USE_A_IDX else out_row

                    a_ptrs = a_ptr + src_row[:, None] * K + (rk_idx * 128 + offs_k128)[None, :].to(tl.int64)
                    x = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

                    x_blk = tl.reshape(x, [32, 4, 32])
                    amax = tl.max(tl.abs(x_blk), axis=2)
                    code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
                    q_f8 = tl.reshape(
                        tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0),
                        [32, 128],
                    ).to(tl.float8e4nv)

                    qa_ptrs = qa_ptr + out_row[:, None] * K + (rk_idx * 128 + offs_k128)[None, :].to(tl.int64)
                    tl.store(qa_ptrs, q_f8, mask=m_mask[:, None])

                    rm_idx = (base_rm + (pid_m // 4)).to(tl.int64)
                    r4 = (pid_m % 4).to(tl.int64)
                    sf_base = (rm_idx * RK + rk_idx) * 512 + r4 * 4
                    sf_ptrs = sfa_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
                    sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
                    tl.store(sf_ptrs, sc_out)

                    next_tile += NUM_PROGS
            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _quantize_3d_mxfp8_blocked_kernel(
    x_ptr,
    q_ptr,
    sf_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
):
    """Quantize ``[C, M, K]`` bf16 directly into MXFP8 e4m3 + ``sm_120`` ``(C, M//128, K//128, 32, 4, 4)`` E8M0 SF."""
    e = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    rk_idx = tl.program_id(2).to(tl.int64)

    RM: tl.constexpr = M // 128
    RK: tl.constexpr = K // 128

    offs_r32 = tl.arange(0, 32)
    offs_k128 = tl.arange(0, 128)
    offs_k4 = tl.arange(0, 4)

    rows = (pid_m * 32 + offs_r32).to(tl.int64)
    x_ptrs = x_ptr + (e * M + rows[:, None]) * K + (rk_idx * 128 + offs_k128)[None, :].to(tl.int64)
    x = tl.load(x_ptrs).to(tl.float32)

    x_blk = tl.reshape(x, [32, 4, 32])
    amax = tl.max(tl.abs(x_blk), axis=2)
    code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
    q_f8 = tl.reshape(
        tl.minimum(tl.maximum(x_blk * inv_scale[:, :, None], -448.0), 448.0),
        [32, 128],
    ).to(tl.float8e4nv)

    q_ptrs = q_ptr + (e * M + rows[:, None]) * K + (rk_idx * 128 + offs_k128)[None, :].to(tl.int64)
    tl.store(q_ptrs, q_f8)

    rm_idx = (pid_m // 4).to(tl.int64)
    r4 = (pid_m % 4).to(tl.int64)
    sf_base = ((e * RM + rm_idx) * RK + rk_idx) * 512 + r4 * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None].to(tl.int64) * 16 + offs_k4[None, :].to(tl.int64)
    tl.store(sf_ptrs, code_u8)


# ---------------------------------------------------------------------------
# Stage 2a Bit-Exact Persistent W4A16 / W8A16 Triton Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _persistent_nvfp4_fwd_kernel(
    a_ptr,
    a_idx_ptr,
    w_data_ptr,
    w_scales_ptr,
    w_global_ptr,
    c_ptr,
    offs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    USE_A_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Forward ``C[s_e:e_e, :] = A[idx_or_row, :] @ dequant(W[e])^T`` computed as ``C^T = W @ A^T``."""
    pid = tl.program_id(0)
    num_n_tiles: tl.constexpr = N // BLOCK_N
    W_K: tl.constexpr = K // 2
    S_K: tl.constexpr = K // 16
    tile_cursor = 0
    next_tile = pid

    offs_k = tl.arange(0, BLOCK_K)
    offs_k_half = tl.arange(0, BLOCK_K // 2)
    offs_sk = tl.arange(0, BLOCK_K // 16)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            expert_end_tile = tile_cursor + num_m_tiles * num_n_tiles

            if next_tile < expert_end_tile:
                g_scale = tl.load(w_global_ptr + e).to(tl.float32)
                e_i64 = tl.full((), e, tl.int64)
                w_e_base = w_data_ptr + e_i64 * (N * W_K)
                s_e_base = w_scales_ptr + e_i64 * (N * S_K)

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    group_tiles = num_m_tiles * GROUP_SIZE_N
                    group_id = local_tile // group_tiles
                    first_n = group_id * GROUP_SIZE_N
                    group_size_n = tl.minimum(num_n_tiles - first_n, GROUP_SIZE_N)
                    in_group = local_tile - group_id * group_tiles
                    pid_m = in_group // group_size_n
                    pid_n = first_n + (in_group % group_size_n)

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    m_mask = offs_m < m_len

                    out_row_idx = (m_start + offs_m).to(tl.int64)
                    if USE_A_IDX:
                        a_row_idx = tl.load(a_idx_ptr + out_row_idx, mask=m_mask, other=0).to(tl.int64)
                    else:
                        a_row_idx = out_row_idx

                    a_ptrs = a_ptr + a_row_idx[:, None] * K + offs_k[None, :].to(tl.int64)
                    w_ptrs = w_e_base + offs_n[:, None].to(tl.int64) * W_K + offs_k_half[None, :].to(tl.int64)
                    s_ptrs = s_e_base + offs_n[:, None].to(tl.int64) * S_K + offs_sk[None, :].to(tl.int64)

                    acc_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                    for _k0 in tl.range(0, K, BLOCK_K, num_stages=NUM_STAGES):
                        a_tile = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                        packed = tl.load(w_ptrs)
                        sc_raw = tl.load(s_ptrs)

                        lo, hi = _decode_e2m1_pair_bf16(packed)
                        w_unpacked = tl.reshape(tl.join(lo, hi), [BLOCK_N, BLOCK_K // 16, 16])
                        sc_f32 = sc_raw.to(tl.float32) * g_scale
                        w_deq = tl.reshape(
                            (w_unpacked.to(tl.float32) * sc_f32[:, :, None]).to(tl.bfloat16),
                            [BLOCK_N, BLOCK_K],
                        )
                        acc_t = tl.dot(w_deq, tl.trans(a_tile), acc_t)

                        a_ptrs += BLOCK_K
                        w_ptrs += BLOCK_K // 2
                        s_ptrs += BLOCK_K // 16

                    c_ptrs = c_ptr + out_row_idx[:, None] * N + offs_n[None, :].to(tl.int64)
                    tl.store(c_ptrs, tl.trans(acc_t).to(tl.bfloat16), mask=m_mask[:, None])
                    next_tile += NUM_PROGS

            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _persistent_nvfp4_bwd_kernel(
    dy_ptr,
    w_data_ptr,
    w_scales_ptr,
    w_global_ptr,
    dx_ptr,
    offs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Backward dgrad ``dX[s_e:e_e, :] = dY[s_e:e_e, :] @ dequant(W[e])`` reading ``[E, N, K//2]`` directly."""
    pid = tl.program_id(0)
    num_k_tiles: tl.constexpr = K // BLOCK_K
    W_K: tl.constexpr = K // 2
    S_K: tl.constexpr = K // 16
    tile_cursor = 0
    next_tile = pid

    offs_n_blk = tl.arange(0, BLOCK_N)
    offs_k_half = tl.arange(0, BLOCK_K // 2)
    offs_sk = tl.arange(0, BLOCK_K // 16)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            expert_end_tile = tile_cursor + num_m_tiles * num_k_tiles

            if next_tile < expert_end_tile:
                g_scale = tl.load(w_global_ptr + e).to(tl.float32)
                e_i64 = tl.full((), e, tl.int64)
                w_e_base = w_data_ptr + e_i64 * (N * W_K)
                s_e_base = w_scales_ptr + e_i64 * (N * S_K)

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    group_tiles = num_m_tiles * GROUP_SIZE_K
                    group_id = local_tile // group_tiles
                    first_k = group_id * GROUP_SIZE_K
                    group_size_k = tl.minimum(num_k_tiles - first_k, GROUP_SIZE_K)
                    in_group = local_tile - group_id * group_tiles
                    pid_m = in_group // group_size_k
                    pid_k = first_k + (in_group % group_size_k)

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
                    m_mask = offs_m < m_len
                    row_idx = (m_start + offs_m).to(tl.int64)

                    dy_ptrs = dy_ptr + row_idx[:, None] * N + offs_n_blk[None, :].to(tl.int64)
                    w_ptrs = (
                        w_e_base
                        + offs_n_blk[:, None].to(tl.int64) * W_K
                        + (pid_k * (BLOCK_K // 2) + offs_k_half)[None, :].to(tl.int64)
                    )
                    s_ptrs = (
                        s_e_base
                        + offs_n_blk[:, None].to(tl.int64) * S_K
                        + (pid_k * (BLOCK_K // 16) + offs_sk)[None, :].to(tl.int64)
                    )

                    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
                    for _n0 in tl.range(0, N, BLOCK_N, num_stages=NUM_STAGES):
                        dy_tile = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0)
                        packed = tl.load(w_ptrs)
                        sc_raw = tl.load(s_ptrs)

                        lo, hi = _decode_e2m1_pair_bf16(packed)
                        w_unpacked = tl.reshape(tl.join(lo, hi), [BLOCK_N, BLOCK_K // 16, 16])
                        sc_f32 = sc_raw.to(tl.float32) * g_scale
                        w_deq = tl.reshape(
                            (w_unpacked.to(tl.float32) * sc_f32[:, :, None]).to(tl.bfloat16),
                            [BLOCK_N, BLOCK_K],
                        )
                        acc = tl.dot(dy_tile, w_deq, acc)

                        dy_ptrs += BLOCK_N
                        w_ptrs += BLOCK_N * W_K
                        s_ptrs += BLOCK_N * S_K

                    dx_ptrs = dx_ptr + row_idx[:, None] * K + offs_k[None, :].to(tl.int64)
                    tl.store(dx_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None])
                    next_tile += NUM_PROGS

            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _persistent_mxfp8_fwd_kernel(
    a_ptr,
    a_idx_ptr,
    w_data_ptr,
    w_scales_ptr,
    c_ptr,
    offs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    USE_A_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Forward ``C[s_e:e_e, :] = A[idx_or_row, :] @ dequant(W[e])^T`` computed as ``C^T = W @ A^T``."""
    pid = tl.program_id(0)
    num_n_tiles: tl.constexpr = N // BLOCK_N
    S_K: tl.constexpr = K // 32
    tile_cursor = 0
    next_tile = pid

    offs_k = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // 32)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            expert_end_tile = tile_cursor + num_m_tiles * num_n_tiles

            if next_tile < expert_end_tile:
                e_i64 = tl.full((), e, tl.int64)
                w_e_base = w_data_ptr + e_i64 * (N * K)
                s_e_base = w_scales_ptr + e_i64 * (N * S_K)

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    group_tiles = num_m_tiles * GROUP_SIZE_N
                    group_id = local_tile // group_tiles
                    first_n = group_id * GROUP_SIZE_N
                    group_size_n = tl.minimum(num_n_tiles - first_n, GROUP_SIZE_N)
                    in_group = local_tile - group_id * group_tiles
                    pid_m = in_group // group_size_n
                    pid_n = first_n + (in_group % group_size_n)

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    m_mask = offs_m < m_len

                    out_row_idx = (m_start + offs_m).to(tl.int64)
                    if USE_A_IDX:
                        a_row_idx = tl.load(a_idx_ptr + out_row_idx, mask=m_mask, other=0).to(tl.int64)
                    else:
                        a_row_idx = out_row_idx

                    a_ptrs = a_ptr + a_row_idx[:, None] * K + offs_k[None, :].to(tl.int64)
                    w_ptrs = w_e_base + offs_n[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
                    s_ptrs = s_e_base + offs_n[:, None].to(tl.int64) * S_K + offs_sk[None, :].to(tl.int64)

                    acc_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                    for _k0 in tl.range(0, K, BLOCK_K, num_stages=NUM_STAGES):
                        a_tile = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                        w_fp8 = tl.load(w_ptrs).to(tl.bfloat16)
                        sc = _e8m0_to_bf16(tl.load(s_ptrs))
                        w_deq = tl.reshape(
                            tl.reshape(w_fp8, [BLOCK_N, BLOCK_K // 32, 32]) * sc[:, :, None], [BLOCK_N, BLOCK_K]
                        )
                        acc_t = tl.dot(w_deq, tl.trans(a_tile), acc_t)

                        a_ptrs += BLOCK_K
                        w_ptrs += BLOCK_K
                        s_ptrs += BLOCK_K // 32

                    c_ptrs = c_ptr + out_row_idx[:, None] * N + offs_n[None, :].to(tl.int64)
                    tl.store(c_ptrs, tl.trans(acc_t).to(tl.bfloat16), mask=m_mask[:, None])
                    next_tile += NUM_PROGS

            tile_cursor = expert_end_tile
        m_start = m_end


@triton.jit
def _persistent_mxfp8_bwd_kernel(
    dy_ptr,
    w_data_ptr,
    w_scales_ptr,
    dx_ptr,
    offs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Backward dgrad ``dX[s_e:e_e, :] = dY[s_e:e_e, :] @ dequant(W[e])`` reading ``[E, N, K]`` directly."""
    pid = tl.program_id(0)
    num_k_tiles: tl.constexpr = K // BLOCK_K
    S_K: tl.constexpr = K // 32
    tile_cursor = 0
    next_tile = pid

    offs_n_blk = tl.arange(0, BLOCK_N)
    offs_k_blk = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // 32)

    m_start = 0
    for e in range(NUM_EXPERTS):
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            expert_end_tile = tile_cursor + num_m_tiles * num_k_tiles

            if next_tile < expert_end_tile:
                e_i64 = tl.full((), e, tl.int64)
                w_e_base = w_data_ptr + e_i64 * (N * K)
                s_e_base = w_scales_ptr + e_i64 * (N * S_K)

                while next_tile < expert_end_tile:
                    local_tile = next_tile - tile_cursor
                    group_tiles = num_m_tiles * GROUP_SIZE_K
                    group_id = local_tile // group_tiles
                    first_k = group_id * GROUP_SIZE_K
                    group_size_k = tl.minimum(num_k_tiles - first_k, GROUP_SIZE_K)
                    in_group = local_tile - group_id * group_tiles
                    pid_m = in_group // group_size_k
                    pid_k = first_k + (in_group % group_size_k)

                    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_k = pid_k * BLOCK_K + offs_k_blk
                    m_mask = offs_m < m_len
                    row_idx = (m_start + offs_m).to(tl.int64)

                    dy_ptrs = dy_ptr + row_idx[:, None] * N + offs_n_blk[None, :].to(tl.int64)
                    w_ptrs = w_e_base + offs_n_blk[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
                    s_ptrs = (
                        s_e_base
                        + offs_n_blk[:, None].to(tl.int64) * S_K
                        + (pid_k * (BLOCK_K // 32) + offs_sk)[None, :].to(tl.int64)
                    )

                    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
                    for _n0 in tl.range(0, N, BLOCK_N, num_stages=NUM_STAGES):
                        dy_tile = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0)
                        w_fp8 = tl.load(w_ptrs).to(tl.bfloat16)
                        sc = _e8m0_to_bf16(tl.load(s_ptrs))
                        w_deq = tl.reshape(
                            tl.reshape(w_fp8, [BLOCK_N, BLOCK_K // 32, 32]) * sc[:, :, None], [BLOCK_N, BLOCK_K]
                        )
                        acc = tl.dot(dy_tile, w_deq, acc)

                        dy_ptrs += BLOCK_N
                        w_ptrs += BLOCK_N * K
                        s_ptrs += BLOCK_N * S_K

                    dx_ptrs = dx_ptr + row_idx[:, None] * K + offs_k[None, :].to(tl.int64)
                    tl.store(dx_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None])
                    next_tile += NUM_PROGS

            tile_cursor = expert_end_tile
        m_start = m_end


# ---------------------------------------------------------------------------
# Stage 2b Bank Cache Builders (Weakref-Finalized, VRAM-Headroom Guarded)
# ---------------------------------------------------------------------------


def _min_free_bytes_for_cache() -> int:
    min_free_gib = env_float("HALO_NVFP4_W4A4_MIN_FREE_GIB", 18.0)
    return int(min_free_gib * (1024**3))


def get_or_build_nvfp4_to_w8a8_fwd_cache(bank) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Convert an NVFP4 ``gate_up_proj`` bank lazily into MXFP8 ``(w_f8, sfb_e8m0)`` for ``MmaMXF8Op`` fwd."""
    key = id(bank.data)
    if key in _nvfp4_to_w8a8_fwd_cache:
        return _nvfp4_to_w8a8_fwd_cache[key]
    if torch.cuda.is_current_stream_capturing():
        return None

    device = bank.data.device
    num_experts = bank.num_experts
    out_features = bank.out_features
    in_features = bank.in_features
    needed_bytes = num_experts * out_features * (in_features + in_features // 32)
    min_free = _min_free_bytes_for_cache()
    free_bytes = cached_free_vram_bytes(device, needed_bytes, min_free)
    if free_bytes - needed_bytes < min_free:
        _nvfp4_to_w8a8_fwd_cache[key] = None
        weakref.finalize(bank.data, _nvfp4_to_w8a8_fwd_cache.pop, key, None)
        return None

    with torch.no_grad():
        w_f8 = torch.empty((num_experts, out_features, in_features), dtype=torch.float8_e4m3fn, device=device)
        sfb_u8 = torch.empty(
            (num_experts, out_features // 128, in_features // 128, 32, 4, 4),
            dtype=torch.uint8,
            device=device,
        )
        chunk = 16
        for lo in range(0, num_experts, chunk):
            hi = min(lo + chunk, num_experts)
            c = hi - lo
            w_bf16 = bank.dequantize_linear(lo, hi)
            _quantize_3d_mxfp8_blocked_kernel[(c, out_features // 32, in_features // 128)](
                w_bf16,
                w_f8[lo:hi],
                sfb_u8[lo:hi],
                M=out_features,
                K=in_features,
                num_warps=4,
                num_stages=2,
            )
            del w_bf16
        sfb = sfb_u8.view(torch.float8_e8m0fnu)
    entry = (w_f8, sfb)
    _nvfp4_to_w8a8_fwd_cache[key] = entry
    weakref.finalize(bank.data, _nvfp4_to_w8a8_fwd_cache.pop, key, None)
    return entry


def get_or_build_w4a4_fwd_cache(
    w_data: torch.Tensor, w_scales: torch.Tensor, w_global: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(sfb_blocked, g_max, g_ratio)`` for an NVFP4 bank, building lazily once outside stream capture."""
    key = id(w_data)
    cached = _w4a4_fwd_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    assert _quack_pack_scale_2d_to_blocked_contig is not None

    with torch.no_grad():
        sfb_blocked = _quack_pack_scale_2d_to_blocked_contig(w_scales.contiguous())
        g_f32 = w_global.float().contiguous()
        g_max = g_f32.max().clamp(min=1e-12).reshape(1).contiguous()
        g_ratio = (g_f32 / g_max).contiguous()
    entry = (sfb_blocked, g_max, g_ratio)
    _w4a4_fwd_cache[key] = entry
    weakref.finalize(w_data, _w4a4_fwd_cache.pop, key, None)
    return entry


def get_or_build_w4a4_rht_fwd_cache(
    bank,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(w_rot_data, sfb_rot_blocked, g_max, g_ratio)`` for 16x16 Bent-Sign RHT W4A4 forward (VRAM-guarded)."""
    key = id(bank.data)
    if key in _w4a4_rht_fwd_cache:
        return _w4a4_rht_fwd_cache[key]
    if torch.cuda.is_current_stream_capturing():
        return None

    device = bank.data.device
    num_experts = bank.num_experts
    out_features = bank.out_features
    in_features = bank.in_features
    needed_bytes = num_experts * out_features * (in_features // 2 + in_features // 16)
    min_free = _min_free_bytes_for_cache()
    free_bytes = cached_free_vram_bytes(device, needed_bytes, min_free)
    if free_bytes - needed_bytes < min_free:
        _w4a4_rht_fwd_cache[key] = None
        weakref.finalize(bank.data, _w4a4_rht_fwd_cache.pop, key, None)
        return None

    use_46 = _four_over_six_enabled()
    with torch.no_grad():
        w_rot = torch.empty((num_experts, out_features, in_features // 2), dtype=torch.uint8, device=device)
        sfb_rot = torch.empty(
            (num_experts, out_features // 128, in_features // 64, 32, 4, 4),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        g_all = torch.empty((num_experts,), dtype=torch.float32, device=device)
        chunk = 16
        for lo in range(0, num_experts, chunk):
            hi = min(lo + chunk, num_experts)
            c = hi - lo
            w_bf16 = bank.dequantize_linear(lo, hi)
            # 16x16 Hadamard can amplify a block max up to 4x; 448.0 * 1.0 guarantees sc4 <= 448.0 without clipping.
            g_c = (w_bf16.abs().amax(dim=(1, 2)).float() / 448.0).clamp(min=1e-12)
            g_all[lo:hi] = g_c
            _quantize_3d_nvfp4_blocked_kernel[(c, out_features // 32, in_features // 64)](
                w_bf16,
                g_c,
                w_rot[lo:hi],
                sfb_rot[lo:hi],
                M=out_features,
                K=in_features,
                USE_46=use_46,
                USE_RHT=True,
                num_warps=4,
                num_stages=2,
            )
            del w_bf16
        g_max = g_all.max().clamp(min=1e-12).reshape(1).contiguous()
        g_ratio = (g_all / g_max).contiguous()
    entry = (w_rot, sfb_rot, g_max, g_ratio)
    _w4a4_rht_fwd_cache[key] = entry
    weakref.finalize(bank.data, _w4a4_rht_fwd_cache.pop, key, None)
    return entry


@triton.jit
def _mxfp8_expert_amax_kernel(
    w_ptr,
    sc_ptr,
    amax_i32_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr = 32,
):
    """Compute per-expert absmax into ``amax_i32_ptr[e]`` directly from MXFP8 ``(w_f8, sc_u8)``."""
    e = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    rk_idx = tl.program_id(2).to(tl.int64)

    S_K: tl.constexpr = K // 32
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_k = (rk_idx * 64 + tl.arange(0, 64)).to(tl.int64)
    offs_s = (rk_idx * 2 + tl.arange(0, 2)).to(tl.int64)

    w_ptrs = w_ptr + (e * N + offs_n[:, None]) * K + offs_k[None, :]
    sc_ptrs = sc_ptr + (e * N + offs_n[:, None]) * S_K + offs_s[None, :]

    w_blk = tl.reshape(tl.load(w_ptrs).to(tl.float32), [BLOCK_N, 2, 32])
    sc_f32 = _e8m0_to_f32(tl.load(sc_ptrs))
    deq = tl.abs(w_blk) * sc_f32[:, :, None]
    local_max = tl.max(deq)
    tl.atomic_max(amax_i32_ptr + e, local_max.to(tl.int32, bitcast=True))


@triton.jit
def _mxfp8_to_nvfp4_46_bwd_transpose_kernel(
    w_ptr,
    sc_ptr,
    g_ptr,
    wt_q_ptr,
    sfb_t_blocked_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    SCALE_MODE: tl.constexpr = 0,
    USE_PTX: tl.constexpr = True,
):
    """Zero-BF16 fused transpose MXFP8 ``[E, N, K]`` -> NVFP4 4/6 ``wt_q [E, K, N//2]`` + ``sfb_t``."""
    e = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1)
    rn_idx = tl.program_id(2).to(tl.int64)

    RM_T: tl.constexpr = K // 128
    RK_T: tl.constexpr = N // 64
    N_HALF: tl.constexpr = N // 2
    S_K_MX: tl.constexpr = K // 32

    inv_g = 1.0 / tl.load(g_ptr + e).to(tl.float32)

    offs_n64 = tl.arange(0, 64)
    offs_k32 = tl.arange(0, 32)
    offs_n32 = tl.arange(0, 32)
    offs_n4 = tl.arange(0, 4)

    n_cols = (rn_idx * 64 + offs_n64).to(tl.int64)
    k_rows = (pid_k * 32 + offs_k32).to(tl.int64)

    w_ptrs = w_ptr + (e * N + n_cols[:, None]) * K + k_rows[None, :]
    sc_ptrs = sc_ptr + (e * N + n_cols) * S_K_MX + pid_k.to(tl.int64)

    w_f32 = tl.load(w_ptrs).to(tl.float32)
    sc_mx = _e8m0_to_f32(tl.load(sc_ptrs))
    deq_t = tl.trans(w_f32 * sc_mx[:, None])

    y_blk = tl.reshape(deq_t * inv_g, [32, 4, 16])
    amax_y = tl.max(tl.abs(y_blk), axis=2)
    wt_u8, sc_fp8 = _quantize_nvfp4_46_tile(y_blk, amax_y, SCALE_MODE, USE_PTX)

    wt_ptrs = wt_q_ptr + (e * K + k_rows[:, None]) * N_HALF + (rn_idx * 32 + offs_n32)[None, :].to(tl.int64)
    tl.store(wt_ptrs, wt_u8)

    rm_idx = (pid_k // 4).to(tl.int64)
    r4 = (pid_k % 4).to(tl.int64)
    sf_base = ((e * RM_T + rm_idx) * RK_T + rn_idx) * 512 + r4 * 4
    sf_ptrs = sfb_t_blocked_ptr + sf_base + offs_k32[:, None].to(tl.int64) * 16 + offs_n4[None, :].to(tl.int64)
    tl.store(sf_ptrs, sc_fp8)


def build_mxfp8_to_nvfp4_bwd_tensors(
    w_data_f8: torch.Tensor,
    w_scales_u8: torch.Tensor,
    *,
    use_ptx: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert an MXFP8 expert bank ``[E, N, K]`` directly to NVFP4 4/6 transposed backward cache (zero BF16 temp)."""
    num_experts, out_features, in_features = w_data_f8.shape
    if in_features % 128 != 0 or out_features % 64 != 0:
        raise ValueError(
            f"Expected in_features % 128 == 0 and out_features % 64 == 0, got ({out_features}, {in_features})"
        )
    device = w_data_f8.device
    ptx = w_data_f8.is_cuda if use_ptx is None else use_ptx
    w_f8_c = w_data_f8.contiguous()
    sc_u8_c = w_scales_u8.view(torch.uint8).contiguous()

    with torch.no_grad():
        amax_i32 = torch.zeros((num_experts,), dtype=torch.int32, device=device)
        _mxfp8_expert_amax_kernel[(num_experts, out_features // 32, in_features // 64)](
            w_f8_c, sc_u8_c, amax_i32, N=out_features, K=in_features, BLOCK_N=32, num_warps=4, num_stages=2
        )
        amax_f32 = amax_i32.view(torch.float32)
        g_f32 = (amax_f32 / (448.0 * 4.0)).clamp(min=1e-12).contiguous()
        wt_g_max = g_f32.max().clamp(min=1e-12).reshape(1).contiguous()
        wt_g_ratio = (g_f32 / wt_g_max).contiguous()

        wt_data = torch.empty((num_experts, in_features, out_features // 2), dtype=torch.uint8, device=device)
        sfb_t = torch.empty(
            (num_experts, in_features // 128, out_features // 64, 32, 4, 4),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        _mxfp8_to_nvfp4_46_bwd_transpose_kernel[(num_experts, in_features // 32, out_features // 64)](
            w_f8_c,
            sc_u8_c,
            g_f32,
            wt_data,
            sfb_t,
            N=out_features,
            K=in_features,
            SCALE_MODE=0,
            USE_PTX=ptx,
            num_warps=4,
            num_stages=2,
        )
    return wt_data, sfb_t, wt_g_max, wt_g_ratio


@triton.jit
def _nvfp4_expert_amax_kernel(
    w_ptr,
    sc_ptr,
    global_ptr,
    amax_i32_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr = 32,
):
    """Compute per-expert absmax into ``amax_i32_ptr[e]`` directly from NVFP4 ``(w_u8, sc_fp8, global_scale)``."""
    e = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    rk_idx = tl.program_id(2).to(tl.int64)

    K_HALF: tl.constexpr = K // 2
    S_K: tl.constexpr = K // 16
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_pk = (rk_idx * 32 + tl.arange(0, 32)).to(tl.int64)
    offs_sk = (rk_idx * 4 + tl.arange(0, 4)).to(tl.int64)

    packed = tl.load(w_ptr + (e * N + offs_n[:, None]) * K_HALF + offs_pk[None, :]).to(tl.int32)
    elements = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [BLOCK_N, 4, 16])
    g_e = tl.load(global_ptr + e).to(tl.float32)
    sc = mul_rn(tl.load(sc_ptr + (e * N + offs_n[:, None]) * S_K + offs_sk[None, :]).to(tl.float32), g_e)
    deq = mul_rn(elements, sc[:, :, None]).to(tl.bfloat16).to(tl.float32)
    local_max = tl.max(tl.abs(deq))
    tl.atomic_max(amax_i32_ptr + e, local_max.to(tl.int32, bitcast=True))


def get_or_build_w4a4_bwd_cache(
    bank,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio)`` for W4A4 backward ``dX = dY @ W``."""
    key = id(bank.data)
    if key in _w4a4_bwd_cache:
        return _w4a4_bwd_cache[key]
    if torch.cuda.is_current_stream_capturing():
        return None

    device = bank.data.device
    num_experts = bank.num_experts
    out_features = bank.out_features
    in_features = bank.in_features
    needed_bytes = num_experts * in_features * (out_features // 2 + out_features // 16)
    evicted_w8a8 = False
    if bank.quant_format == "mxfp8" and key in _w8a8_bwd_cache:
        evicted_w8a8 = _w8a8_bwd_cache.pop(key, None) is not None
    min_free = _min_free_bytes_for_cache()
    free_bytes = cached_free_vram_bytes(device, needed_bytes, min_free)
    if free_bytes - needed_bytes < min_free:
        if evicted_w8a8:
            torch.cuda.empty_cache()
            free_bytes = cached_free_vram_bytes(device, needed_bytes, min_free, force_refresh=True)
        if free_bytes - needed_bytes < min_free:
            _w4a4_bwd_cache[key] = None
            weakref.finalize(bank.data, _w4a4_bwd_cache.pop, key, None)
            return None

    use_46 = _four_over_six_enabled()
    if (
        bank.quant_format == "mxfp8"
        and use_46
        and in_features % 128 == 0
        and out_features % 64 == 0
        and bank.data.dtype == torch.float8_e4m3fn
    ):
        entry = build_mxfp8_to_nvfp4_bwd_tensors(bank.data, bank.scales, use_ptx=bank.data.is_cuda)
    elif (
        bank.quant_format == "nvfp4"
        and bank.global_scale is not None
        and in_features % 128 == 0
        and out_features % 64 == 0
        and bank.data.dtype == torch.uint8
        and bank.data.is_cuda
    ):
        g_div = 448.0 * (4.0 if use_46 else 6.0)
        with torch.no_grad():
            amax_i32 = torch.zeros((num_experts,), dtype=torch.int32, device=device)
            _nvfp4_expert_amax_kernel[(num_experts, out_features // 32, in_features // 64)](
                bank.data.contiguous(),
                bank.scales.contiguous(),
                bank.global_scale.float().contiguous(),
                amax_i32,
                N=out_features,
                K=in_features,
                BLOCK_N=32,
                num_warps=4,
                num_stages=2,
            )
            wt_g_all = (amax_i32.view(torch.float32) / g_div).clamp(min=1e-12).contiguous()
            wt_g_max = wt_g_all.max().clamp(min=1e-12).reshape(1).contiguous()
            wt_g_ratio = (wt_g_all / wt_g_max).contiguous()

            wt_data = torch.empty((num_experts, in_features, out_features // 2), dtype=torch.uint8, device=device)
            sfb_t = torch.empty(
                (num_experts, in_features // 128, out_features // 64, 32, 4, 4),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            chunk = 64 if (free_bytes - needed_bytes >= min_free + 2 * (1024**3)) else 16
            for lo in range(0, num_experts, chunk):
                hi = min(lo + chunk, num_experts)
                c = hi - lo
                w_bf16 = bank.dequantize_linear(lo, hi)
                wt_bf16 = w_bf16.transpose(1, 2).contiguous()
                del w_bf16
                _quantize_3d_nvfp4_blocked_kernel[(c, in_features // 32, out_features // 64)](
                    wt_bf16,
                    wt_g_all[lo:hi],
                    wt_data[lo:hi],
                    sfb_t[lo:hi],
                    M=in_features,
                    K=out_features,
                    USE_46=use_46,
                    USE_RHT=False,
                    num_warps=4,
                    num_stages=2,
                )
                del wt_bf16
        entry = (wt_data, sfb_t, wt_g_max, wt_g_ratio)
    else:
        g_div = 448.0 * (4.0 if use_46 else 6.0)
        with torch.no_grad():
            wt_data = torch.empty((num_experts, in_features, out_features // 2), dtype=torch.uint8, device=device)
            sfb_t = torch.empty(
                (num_experts, in_features // 128, out_features // 64, 32, 4, 4),
                dtype=torch.float8_e4m3fn,
                device=device,
            )
            wt_g_all = torch.empty((num_experts,), dtype=torch.float32, device=device)
            chunk = 16
            for lo in range(0, num_experts, chunk):
                hi = min(lo + chunk, num_experts)
                c = hi - lo
                w_bf16 = bank.dequantize_linear(lo, hi)
                wt_bf16 = w_bf16.transpose(1, 2).contiguous()
                del w_bf16
                g_c = (wt_bf16.abs().amax(dim=(1, 2)).float() / g_div).clamp(min=1e-12)
                wt_g_all[lo:hi] = g_c
                _quantize_3d_nvfp4_blocked_kernel[(c, in_features // 32, out_features // 64)](
                    wt_bf16,
                    g_c,
                    wt_data[lo:hi],
                    sfb_t[lo:hi],
                    M=in_features,
                    K=out_features,
                    USE_46=use_46,
                    USE_RHT=False,
                    num_warps=4,
                    num_stages=2,
                )
                del wt_bf16
            wt_g_max = wt_g_all.max().clamp(min=1e-12).reshape(1).contiguous()
            wt_g_ratio = (wt_g_all / wt_g_max).contiguous()
        entry = (wt_data, sfb_t, wt_g_max, wt_g_ratio)
    _w4a4_bwd_cache[key] = entry
    weakref.finalize(bank.data, _w4a4_bwd_cache.pop, key, None)
    return entry


def get_or_build_w8a8_fwd_cache(w_data: torch.Tensor, w_scales: torch.Tensor) -> torch.Tensor | None:
    """Return blocked ``float8_e8m0fnu`` ``sfb_blocked`` for a native MXFP8 bank."""
    key = id(w_data)
    cached = _w8a8_fwd_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    assert _quack_pack_scale_2d_to_blocked_contig is not None

    with torch.no_grad():
        sfb_u8 = _quack_pack_scale_2d_to_blocked_contig(w_scales.contiguous().view(torch.uint8))
        sfb_blocked = sfb_u8.view(torch.float8_e8m0fnu)
    _w8a8_fwd_cache[key] = sfb_blocked
    weakref.finalize(w_data, _w8a8_fwd_cache.pop, key, None)
    return sfb_blocked


def get_or_build_w8a8_bwd_cache(bank) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(wt_f8, sfb_t_e8m0)`` for native MXFP8 W8A8 backward ``dX = dY @ W`` (VRAM-guarded)."""
    key = id(bank.data)
    if key in _w8a8_bwd_cache:
        return _w8a8_bwd_cache[key]
    if torch.cuda.is_current_stream_capturing():
        return None

    device = bank.data.device
    num_experts = bank.num_experts
    out_features = bank.out_features
    in_features = bank.in_features
    needed_bytes = num_experts * in_features * (out_features + out_features // 32)
    min_free = _min_free_bytes_for_cache()
    free_bytes = cached_free_vram_bytes(device, needed_bytes, min_free)
    if free_bytes - needed_bytes < min_free:
        _w8a8_bwd_cache[key] = None
        weakref.finalize(bank.data, _w8a8_bwd_cache.pop, key, None)
        return None

    with torch.no_grad():
        wt_f8 = torch.empty((num_experts, in_features, out_features), dtype=torch.float8_e4m3fn, device=device)
        sfb_t_u8 = torch.empty(
            (num_experts, in_features // 128, out_features // 128, 32, 4, 4),
            dtype=torch.uint8,
            device=device,
        )
        chunk = 16
        for lo in range(0, num_experts, chunk):
            hi = min(lo + chunk, num_experts)
            c = hi - lo
            w_bf16 = bank.dequantize_linear(lo, hi)
            wt_bf16 = w_bf16.transpose(1, 2).contiguous()
            del w_bf16
            _quantize_3d_mxfp8_blocked_kernel[(c, in_features // 32, out_features // 128)](
                wt_bf16,
                wt_f8[lo:hi],
                sfb_t_u8[lo:hi],
                M=in_features,
                K=out_features,
                num_warps=4,
                num_stages=2,
            )
            del wt_bf16
        sfb_t = sfb_t_u8.view(torch.float8_e8m0fnu)
    entry = (wt_f8, sfb_t)
    _w8a8_bwd_cache[key] = entry
    weakref.finalize(bank.data, _w8a8_bwd_cache.pop, key, None)
    return entry


def _get_sr_seed_counter(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    counter = _sr_seed_counters.get(idx)
    if counter is None:
        counter = torch.tensor([1], dtype=torch.int32, device=device)
        _sr_seed_counters[idx] = counter
    return counter


# ---------------------------------------------------------------------------
# Custom Ops (torch.compile & CUDA-Graph Safe)
# ---------------------------------------------------------------------------


def _pick_fwd_block_n(out_features: int) -> int:
    return 128 if out_features % 128 == 0 else 64


def _pick_bwd_block_k_and_warps(in_features: int) -> tuple[int, int]:
    """Use ``BLOCK_K=128, num_warps=4`` whenever ``K % 128 == 0``; fall back to ``64, 8`` for odd 64-multiples."""
    if in_features % 128 == 0:
        return 128, 4
    return 64, 8


def _launch_absmax_i32(x: torch.Tensor, num_sms: int) -> torch.Tensor:
    """Single-pass zero-write absmax into a 1-element int32 slot (IEEE-754 bitcast order)."""
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=x.device)
    n_elements = x.numel()
    if n_elements > 0:
        x_c = x.contiguous()
        block_size = 4096
        num_progs = min(num_sms * 4, triton.cdiv(n_elements, block_size))
        aligned_n8 = (n_elements % 8 == 0) and (x_c.data_ptr() % 16 == 0)
        _absmax_i32_kernel[(num_progs,)](
            x_c, amax_i32, n_elements, BLOCK_SIZE=block_size, ALIGNED_N8=aligned_n8, num_warps=8
        )
    return amax_i32


def _pick_rk_per_tile(k: int) -> int:
    """Use ``RK_PER_TILE=2`` (128-bit ``LDG.128``/``STG.128``, 64-72 regs, high SM occupancy) when ``k // 64`` is even."""
    return 2 if (k // 64) % 2 == 0 else 1


def _quack_sm120_varlen_blockscaled_gemm(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    sfa: torch.Tensor,
    sfb: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    *,
    bs_format: str,
    out_dtype: torch.dtype,
    alpha: float | torch.Tensor = 1.0,
) -> torch.Tensor:
    """SM120 varlen_m blockscaled GEMM using Colfax-tuned ``sw1_128x128`` (bit-exact vs ``sw8``,
    +5.8..24.9% faster on RTX PRO 6000 and avoids ``tuned=True`` Step-1 autotune warmup)."""
    assert _quack_gemm is not None
    total_m = a_q.shape[0]
    out_features = b_q.shape[1]
    out = torch.empty((total_m, out_features), device=a_q.device, dtype=out_dtype)
    if total_m == 0:
        return out
    swizzle = env_int("HALO_SM120_NVFP4_SWIZZLE", 1)
    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    if _QUACK_NVFP4 is not None and bs_format == _QUACK_NVFP4.name and moe_ragged_tail_tile_enabled(total_m):
        compiled = _get_or_compile_ragged_tail_nvfp4_sm120(is_dynamic)
        assert compiled is not None
        assert isinstance(alpha, torch.Tensor)
        scheduler_args = _quack_make_scheduler_args(_quack_get_max_active_clusters(1), swizzle, None, None, None)
        varlen_args = _quack_make_varlen_args(cu_seqlens_m, None, None)
        epi_args = _GemmRaggedTailSm120.EpilogueArguments(
            alpha=_quack_scalar_arg(alpha, 2, Float32),
            rounding_mode=None,
        )
        compiled(
            a_q,
            b_q,
            out,
            None,
            epi_args,
            scheduler_args,
            varlen_args,
            sfa,
            sfb,
        )
        return out
    _quack_gemm.gemm(
        a_q,
        b_q,
        out,
        None,
        None,
        128,
        128,
        1,
        1,
        pingpong=True,
        persistent=True,
        is_dynamic_persistent=is_dynamic,
        max_swizzle_size=swizzle,
        alpha=alpha,
        cu_seqlens_m=cu_seqlens_m,
        SFA=sfa,
        SFB=sfb,
        bs_format_a=bs_format,
        bs_format_b=bs_format,
    )
    return out


def sm120_weighted_unpermute_dw(
    grad_out: torch.Tensor,
    expert_out: torch.Tensor,
    token_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute ``dw[j] = <grad_out[token_idx[j]], expert_out[j]>`` in fp32 without materializing ``[M, H]``."""
    n_sorted = token_idx.shape[0]
    hidden = grad_out.shape[-1]
    if n_sorted == 0:
        return torch.empty((0,), dtype=torch.float32, device=grad_out.device)
    if not grad_out.is_cuda:
        gathered = grad_out.index_select(0, token_idx)
        acc_dtype = torch.promote_types(expert_out.dtype, torch.float32)
        return (gathered.to(acc_dtype) * expert_out.to(acc_dtype)).sum(dim=-1).to(torch.float32)
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    expert_out_c = expert_out.contiguous()
    token_idx_c = token_idx.contiguous()
    grad_weights = torch.empty((n_sorted,), dtype=torch.float32, device=grad_out.device)
    _weighted_unpermute_dw_kernel[(n_sorted,)](
        grad_out,
        expert_out_c,
        token_idx_c,
        grad_weights,
        hidden,
        grad_out.stride(0),
        BLOCK_H=1024,
        num_warps=4,
    )
    return grad_weights


def supports_sm120_sonicmoe_ffn(
    tokens: torch.Tensor,
    offs: torch.Tensor | None,
    gate_up_bank,
    down_bank,
    *,
    total_m: int | None = None,
) -> bool:
    """Whether the fused SonicMoE FFN (fwd + Reverse SonicMoE bwd) handles ``(gate_up_bank, down_bank)``."""
    if not _sonicmoe_epilogue_enabled() or offs is None:
        return False
    if total_m is not None and total_m < _SONICMOE_FFN_MIN_M:
        return False
    if gate_up_bank.out_features != 2 * down_bank.in_features:
        return False
    if gate_up_bank.quant_format == "mxfp8" and down_bank.quant_format == "mxfp8":
        if gate_up_bank.out_features % 128 != 0:
            return False
        if not moe_mxfp8_bwd_nvfp4_enabled(total_m, gate_up_bank.data, down_bank.data):
            return False
        if not supports_sm120_frozen_grouped_mm(
            tokens, offs, gate_up_bank.quant_format, gate_up_bank.out_features, gate_up_bank.in_features
        ):
            return False
        if not supports_sm120_frozen_grouped_mm(
            tokens, offs, down_bank.quant_format, down_bank.out_features, down_bank.in_features
        ):
            return False
        return supports_sm120_w4a4_bwd(
            tokens,
            offs,
            gate_up_bank.quant_format,
            gate_up_bank.out_features,
            gate_up_bank.in_features,
            total_m=total_m,
            w_data=gate_up_bank.data,
        ) and supports_sm120_w4a4_bwd(
            tokens,
            offs,
            down_bank.quant_format,
            down_bank.out_features,
            down_bank.in_features,
            total_m=total_m,
            w_data=down_bank.data,
        )
    if gate_up_bank.quant_format != "nvfp4" or down_bank.quant_format != "nvfp4":
        return False
    if gate_up_bank.global_scale is None or down_bank.global_scale is None:
        return False
    if _is_boundary_exact_bank(down_bank.data):
        return False
    if not supports_sm120_frozen_grouped_mm(
        tokens, offs, gate_up_bank.quant_format, gate_up_bank.out_features, gate_up_bank.in_features
    ):
        return False
    return supports_sm120_w4a4_fwd(
        tokens, offs, down_bank.quant_format, down_bank.out_features, down_bank.in_features, has_a_idx=False
    )


@torch.library.custom_op("halo::sm120_w4a4_grouped_mm_fwd", mutates_args=())
def _sm120_w4a4_grouped_mm_fwd_op(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    use_rht: bool = False,
) -> torch.Tensor:
    assert _quack_gemm is not None and _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4

    num_experts, out_features, half_k = w_data.shape
    in_features = half_k * 2
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    if total_m == 0:
        return torch.empty((0, out_features), dtype=mat_a.dtype, device=mat_a.device)

    mat_a_c = mat_a.contiguous()
    w_data_c = w_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))
    use_a_idx = a_idx is not None
    a_idx_c = a_idx.contiguous() if use_a_idx else offs_c

    dev_idx = mat_a.device.index if mat_a.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_46 = _four_over_six_enabled()
    scale_mode = _fwd_scale_mode()

    amax_i32 = _launch_absmax_i32(mat_a_c, num_sms)
    pts_a = torch.empty((1,), dtype=torch.float32, device=mat_a.device)
    qa_u8 = torch.empty((total_m, half_k), dtype=torch.uint8, device=mat_a.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, in_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=mat_a.device,
    )
    if (
        use_a_idx
        and _sonicmoe_epilogue_enabled()
        and total_m >= _SONICMOE_SERIALIZE_ONCE_MIN_M
        and total_m > mat_a_c.shape[0]
    ):
        n_tokens = mat_a_c.shape[0]
        q_tok = torch.empty((n_tokens, half_k), dtype=torch.uint8, device=mat_a.device)
        sc_tok = torch.empty((n_tokens, in_features // 16), dtype=torch.float32, device=mat_a.device)
        _quantize_tokens_nvfp4_fwd_kernel[(triton.cdiv(n_tokens, 32), in_features // 64)](
            mat_a_c,
            amax_i32,
            pts_a,
            q_tok,
            sc_tok,
            n_tokens,
            K=in_features,
            USE_46=use_46,
            USE_RHT=use_rht,
            SCALE_MODE=scale_mode,
            num_warps=4,
            num_stages=2,
        )
        _launch_gather_nvfp4_varlen_blocked(
            q_tok,
            sc_tok,
            a_idx_c,
            g_ratio,
            qa_u8,
            sfa_blocked,
            offs_c,
            offs_c,
            k_dim=in_features,
            num_experts=num_experts,
            num_progs=num_progs,
            use_g_ratio=True,
            use_sf_sr=False,
        )
    else:
        _quantize_varlen_nvfp4_kernel[(num_progs,)](
            mat_a_c,
            a_idx_c,
            g_ratio,
            amax_i32,
            pts_a,
            qa_u8,
            sfa_blocked,
            offs_c,
            offs_c,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            USE_A_IDX=use_a_idx,
            USE_G_RATIO=True,
            USE_SR=False,
            USE_46=use_46,
            USE_RHT=use_rht,
            USE_MS_EDEN=False,
            SCALE_MODE=scale_mode,
            SF_PAD=0,
            num_warps=8,
            num_stages=2,
        )

    return _quack_sm120_varlen_blockscaled_gemm(
        qa_u8.view(NVFP4.qdata_dtype),
        w_data_c.view(NVFP4.qdata_dtype),
        sfa_blocked,
        sfb_blocked,
        cu_seqlens_m,
        bs_format=NVFP4.name,
        out_dtype=mat_a_c.dtype,
        alpha=(pts_a * g_max).reshape(1),
    )


@_sm120_w4a4_grouped_mm_fwd_op.register_fake
def _sm120_w4a4_grouped_mm_fwd_fake(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    use_rht: bool = False,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    return torch.empty((total_m, w_data.shape[1]), dtype=mat_a.dtype, device=mat_a.device)


def _run_sonicmoe_glu_down_fwd(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    use_rht: bool,
    save_fp8_gu: bool,
    *,
    scatter_tok_idx: torch.Tensor | None = None,
    scatter_row_weights: torch.Tensor | None = None,
    scatter_n_tokens: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    assert _quack_gemm is not None and _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4

    num_experts, out_features, half_k = w_data.shape
    in_features = half_k * 2
    total_m = gate_up.shape[0]
    if total_m == 0:
        if scatter_tok_idx is not None:
            out = torch.zeros((scatter_n_tokens, out_features), dtype=torch.bfloat16, device=gate_up.device)
        else:
            out = torch.empty((0, out_features), dtype=gate_up.dtype, device=gate_up.device)
        if not save_fp8_gu:
            return out, None, None
        gu_f8 = torch.empty((0, 2 * in_features), dtype=torch.float8_e4m3fn, device=gate_up.device)
        gu_sc = torch.empty((0, 2 * (in_features // 64)), dtype=torch.float16, device=gate_up.device)
        return out, gu_f8, gu_sc

    gu_c = gate_up.contiguous()
    w_data_c = w_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = gate_up.device.index if gate_up.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_46 = _four_over_six_enabled()
    scale_mode = _fwd_scale_mode()

    pts_a = torch.empty((1,), dtype=torch.float32, device=gate_up.device)
    qa_u8 = torch.empty((total_m, half_k), dtype=torch.uint8, device=gate_up.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, in_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=gate_up.device,
    )
    if save_fp8_gu:
        gu_f8 = torch.empty((total_m, 2 * in_features), dtype=torch.float8_e4m3fn, device=gate_up.device)
        gu_sc = torch.empty((total_m, 2 * (in_features // 64)), dtype=torch.float16, device=gate_up.device)
        gu_f8_arg = gu_f8
        gu_sc_arg = gu_sc
    else:
        gu_f8 = None
        gu_sc = None
        gu_f8_arg = sfa_blocked
        gu_sc_arg = pts_a

    _launch_fused_softcapped_glu_varlen_nvfp4(
        gu_c,
        g_ratio,
        pts_a,
        qa_u8,
        sfa_blocked,
        gu_f8_arg,
        gu_sc_arg,
        offs_c,
        gate_cap=float(gate_cap),
        up_cap=float(up_cap),
        total_m=total_m,
        k_dim=in_features,
        num_experts=num_experts,
        num_progs=num_progs,
        use_g_ratio=True,
        use_46=use_46,
        use_rht=use_rht,
        scale_mode=scale_mode,
        save_fp8_gu=save_fp8_gu,
        use_hw_tanh=(total_m >= 16384),
    )

    alpha_t = (pts_a * g_max).reshape(1)
    if scatter_tok_idx is not None:
        out = _run_quack_sm120_nvfp4_scatter_bf16(
            qa_u8,
            w_data_c,
            sfa_blocked,
            sfb_blocked,
            alpha_t,
            cu_seqlens_m,
            scatter_tok_idx,
            scatter_n_tokens,
            out_features,
            row_weights=scatter_row_weights,
        )
    else:
        out = _quack_sm120_varlen_blockscaled_gemm(
            qa_u8.view(NVFP4.qdata_dtype),
            w_data_c.view(NVFP4.qdata_dtype),
            sfa_blocked,
            sfb_blocked,
            cu_seqlens_m,
            bs_format=NVFP4.name,
            out_dtype=gu_c.dtype,
            alpha=alpha_t,
        )
    return out, gu_f8, gu_sc


@torch.library.custom_op("halo::sm120_w4a4_softcapped_glu_down_fwd", mutates_args=())
def _sm120_w4a4_softcapped_glu_down_fwd_op(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    use_rht: bool = False,
) -> torch.Tensor:
    out, _, _ = _run_sonicmoe_glu_down_fwd(
        gate_up, w_data, sfb_blocked, g_max, g_ratio, offs, gate_cap, up_cap, use_rht, False
    )
    return out


@_sm120_w4a4_softcapped_glu_down_fwd_op.register_fake
def _sm120_w4a4_softcapped_glu_down_fwd_fake(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    use_rht: bool = False,
) -> torch.Tensor:
    return torch.empty((gate_up.shape[0], w_data.shape[1]), dtype=gate_up.dtype, device=gate_up.device)


@torch.library.custom_op("halo::sm120_w4a4_softcapped_glu_down_fp8_fwd", mutates_args=())
def _sm120_w4a4_softcapped_glu_down_fp8_fwd_op(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    use_rht: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out, gu_f8, gu_sc = _run_sonicmoe_glu_down_fwd(
        gate_up, w_data, sfb_blocked, g_max, g_ratio, offs, gate_cap, up_cap, use_rht, True
    )
    assert gu_f8 is not None and gu_sc is not None
    return out, gu_f8, gu_sc


@_sm120_w4a4_softcapped_glu_down_fp8_fwd_op.register_fake
def _sm120_w4a4_softcapped_glu_down_fp8_fwd_fake(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    use_rht: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total_m = gate_up.shape[0]
    in_features = w_data.shape[2] * 2
    return (
        torch.empty((total_m, w_data.shape[1]), dtype=gate_up.dtype, device=gate_up.device),
        torch.empty((total_m, 2 * in_features), dtype=torch.float8_e4m3fn, device=gate_up.device),
        torch.empty((total_m, 2 * (in_features // 64)), dtype=torch.float16, device=gate_up.device),
    )


def sm120_sonicmoe_glu_down_fwd(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    bank=None,
    save_fp8_gu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
    """Fused SonicMoE SoftcappedSwiGLU -> 4/6 NVFP4 ``down_proj`` forward; returns None if cache unavailable."""
    use_rht = bank is not None and _use_rht_for_proj(w_data.shape[1], w_data.shape[2] * 2, False)
    if use_rht:
        cached_rht = get_or_build_w4a4_rht_fwd_cache(bank)
        if cached_rht is not None:
            w_use, sfb_use, g_max, g_ratio = cached_rht
        else:
            use_rht = False
    if not use_rht:
        cached = get_or_build_w4a4_fwd_cache(w_data, w_scales, w_global)
        if cached is None:
            return None
        sfb_use, g_max, g_ratio = cached
        w_use = w_data

    if save_fp8_gu:
        out, gu_f8, gu_sc = torch.ops.halo.sm120_w4a4_softcapped_glu_down_fp8_fwd(
            gate_up, w_use, sfb_use, g_max, g_ratio, offs, float(gate_cap), float(up_cap), use_rht
        )
        return out, gu_f8, gu_sc
    out = torch.ops.halo.sm120_w4a4_softcapped_glu_down_fwd(
        gate_up, w_use, sfb_use, g_max, g_ratio, offs, float(gate_cap), float(up_cap), use_rht
    )
    return out, None, None


@torch.library.custom_op("halo::sm120_w4a4_softcapped_glu_down_scatter_fwd", mutates_args=())
def _sm120_w4a4_softcapped_glu_down_scatter_fwd_op(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    row_weights: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    use_rht: bool = False,
) -> torch.Tensor:
    out, _, _ = _run_sonicmoe_glu_down_fwd(
        gate_up,
        w_data,
        sfb_blocked,
        g_max,
        g_ratio,
        offs,
        gate_cap,
        up_cap,
        use_rht,
        False,
        scatter_tok_idx=token_idx,
        scatter_row_weights=row_weights,
        scatter_n_tokens=int(n_tokens),
    )
    return out


@_sm120_w4a4_softcapped_glu_down_scatter_fwd_op.register_fake
def _sm120_w4a4_softcapped_glu_down_scatter_fwd_fake(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    row_weights: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    use_rht: bool = False,
) -> torch.Tensor:
    return torch.empty((int(n_tokens), w_data.shape[1]), dtype=torch.bfloat16, device=gate_up.device)


@torch.library.custom_op("halo::sm120_w4a4_softcapped_glu_down_fp8_scatter_fwd", mutates_args=())
def _sm120_w4a4_softcapped_glu_down_fp8_scatter_fwd_op(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    row_weights: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    use_rht: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out, gu_f8, gu_sc = _run_sonicmoe_glu_down_fwd(
        gate_up,
        w_data,
        sfb_blocked,
        g_max,
        g_ratio,
        offs,
        gate_cap,
        up_cap,
        use_rht,
        True,
        scatter_tok_idx=token_idx,
        scatter_row_weights=row_weights,
        scatter_n_tokens=int(n_tokens),
    )
    assert gu_f8 is not None and gu_sc is not None
    return out, gu_f8, gu_sc


@_sm120_w4a4_softcapped_glu_down_fp8_scatter_fwd_op.register_fake
def _sm120_w4a4_softcapped_glu_down_fp8_scatter_fwd_fake(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    row_weights: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    use_rht: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total_m = gate_up.shape[0]
    in_features = w_data.shape[2] * 2
    return (
        torch.empty((int(n_tokens), w_data.shape[1]), dtype=torch.bfloat16, device=gate_up.device),
        torch.empty((total_m, 2 * in_features), dtype=torch.float8_e4m3fn, device=gate_up.device),
        torch.empty((total_m, 2 * (in_features // 64)), dtype=torch.float16, device=gate_up.device),
    )


def sm120_sonicmoe_glu_down_scatter_fwd(
    gate_up: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    row_weights: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    *,
    bank=None,
    save_fp8_gu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
    """Fused SonicMoE ``SwiGLU -> NVFP4 down_proj`` + weighted 8-way ``REDG.E.ADD.BF16x2`` scatter-add."""
    if gate_up.dtype != torch.bfloat16 or not moe_scatter_epilogue_fwd_enabled(gate_up.device, gate_up.shape[0]):
        return None
    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    if _get_or_compile_scatter_bf16_nvfp4_sm120(True, gate_up.shape[0], is_dynamic) is None:
        return None
    use_rht = bank is not None and _use_rht_for_proj(w_data.shape[1], w_data.shape[2] * 2, False)
    if use_rht:
        cached_rht = get_or_build_w4a4_rht_fwd_cache(bank)
        if cached_rht is not None:
            w_use, sfb_use, g_max, g_ratio = cached_rht
        else:
            use_rht = False
    if not use_rht:
        cached = get_or_build_w4a4_fwd_cache(w_data, w_scales, w_global)
        if cached is None:
            return None
        sfb_use, g_max, g_ratio = cached
        w_use = w_data

    if save_fp8_gu:
        out, gu_f8, gu_sc = torch.ops.halo.sm120_w4a4_softcapped_glu_down_fp8_scatter_fwd(
            gate_up,
            w_use,
            sfb_use,
            g_max,
            g_ratio,
            offs,
            token_idx,
            row_weights,
            int(n_tokens),
            float(gate_cap),
            float(up_cap),
            use_rht,
        )
        return out, gu_f8, gu_sc
    out = torch.ops.halo.sm120_w4a4_softcapped_glu_down_scatter_fwd(
        gate_up,
        w_use,
        sfb_use,
        g_max,
        g_ratio,
        offs,
        token_idx,
        row_weights,
        int(n_tokens),
        float(gate_cap),
        float(up_cap),
        use_rht,
    )
    return out, None, None


@torch.library.custom_op("halo::sm120_w4a4_grouped_mm_bwd", mutates_args=())
def _sm120_w4a4_grouped_mm_bwd_op(
    grad_output: torch.Tensor,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    assert _quack_gemm is not None and _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4

    num_experts, in_features, half_n = wt_data.shape
    out_features = half_n * 2
    total_m = grad_output.shape[0]
    if total_m == 0:
        return torch.empty((0, in_features), dtype=grad_output.dtype, device=grad_output.device)

    dy_c = grad_output.contiguous()
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = grad_output.device.index if grad_output.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_ms_eden = _bwd_use_ms_eden()

    seed_counter = _get_sr_seed_counter(grad_output.device)
    seed_counter.add_(1)

    amax_i32 = _launch_absmax_i32(dy_c, num_sms)
    pts_dy = torch.empty((1,), dtype=torch.float32, device=grad_output.device)
    qdy_u8 = torch.empty((total_m, half_n), dtype=torch.uint8, device=grad_output.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=grad_output.device,
    )
    _quantize_varlen_nvfp4_kernel[(num_progs,)](
        dy_c,
        offs_c,
        wt_g_ratio,
        amax_i32,
        pts_dy,
        qdy_u8,
        sfa_blocked,
        offs_c,
        seed_counter,
        K=out_features,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=num_progs,
        USE_A_IDX=False,
        USE_G_RATIO=True,
        USE_SR=True,
        USE_46=False,
        USE_RHT=False,
        USE_MS_EDEN=use_ms_eden,
        SF_PAD=0,
        num_warps=4,
        num_stages=2,
    )

    return _quack_sm120_varlen_blockscaled_gemm(
        qdy_u8.view(NVFP4.qdata_dtype),
        wt_data_c.view(NVFP4.qdata_dtype),
        sfa_blocked,
        sfb_t_blocked,
        cu_seqlens_m,
        bs_format=NVFP4.name,
        out_dtype=dy_c.dtype,
        alpha=(pts_dy * wt_g_max).reshape(1),
    )


@_sm120_w4a4_grouped_mm_bwd_op.register_fake
def _sm120_w4a4_grouped_mm_bwd_fake(
    grad_output: torch.Tensor,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((grad_output.shape[0], wt_data.shape[1]), dtype=grad_output.dtype, device=grad_output.device)


@torch.library.custom_op("halo::sm120_w4a4_grouped_mm_bwd_gather", mutates_args=())
def _sm120_w4a4_grouped_mm_bwd_gather_op(
    grad_tokens: torch.Tensor,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor,
) -> torch.Tensor:
    """Serialize-Once backward W4A4 dgrad: quantize ``[N, H]`` ``dY`` once, gather NVFP4 bytes, run ``quack`` GEMM."""
    assert _quack_gemm is not None and _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4

    num_experts, in_features, half_n = wt_data.shape
    out_features = half_n * 2
    total_m = a_idx.shape[0]
    if total_m == 0:
        return torch.empty((0, in_features), dtype=grad_tokens.dtype, device=grad_tokens.device)

    dy_c = grad_tokens.contiguous()
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    a_idx_c = a_idx.contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = grad_tokens.device.index if grad_tokens.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_ms_eden = _bwd_use_ms_eden()

    seed_counter = _get_sr_seed_counter(grad_tokens.device)
    seed_counter.add_(1)

    n_tokens = dy_c.shape[0]
    amax_i32 = _launch_absmax_i32(dy_c, num_sms)
    pts_dy = torch.empty((1,), dtype=torch.float32, device=grad_tokens.device)
    q_tok = torch.empty((n_tokens, half_n), dtype=torch.uint8, device=grad_tokens.device)
    sc_tok = torch.empty((n_tokens, out_features // 16), dtype=torch.float32, device=grad_tokens.device)
    _quantize_tokens_nvfp4_bwd_sr_kernel[(triton.cdiv(n_tokens, 32), out_features // 64)](
        dy_c,
        amax_i32,
        pts_dy,
        q_tok,
        sc_tok,
        seed_counter,
        n_tokens,
        K=out_features,
        USE_MS_EDEN=use_ms_eden,
        num_warps=4,
        num_stages=2,
    )

    qdy_u8 = torch.empty((total_m, half_n), dtype=torch.uint8, device=grad_tokens.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=grad_tokens.device,
    )
    _launch_gather_nvfp4_varlen_blocked(
        q_tok,
        sc_tok,
        a_idx_c,
        wt_g_ratio,
        qdy_u8,
        sfa_blocked,
        offs_c,
        seed_counter,
        k_dim=out_features,
        num_experts=num_experts,
        num_progs=num_progs,
        use_g_ratio=True,
        use_sf_sr=True,
    )

    return _quack_sm120_varlen_blockscaled_gemm(
        qdy_u8.view(NVFP4.qdata_dtype),
        wt_data_c.view(NVFP4.qdata_dtype),
        sfa_blocked,
        sfb_t_blocked,
        cu_seqlens_m,
        bs_format=NVFP4.name,
        out_dtype=dy_c.dtype,
        alpha=(pts_dy * wt_g_max).reshape(1),
    )


@_sm120_w4a4_grouped_mm_bwd_gather_op.register_fake
def _sm120_w4a4_grouped_mm_bwd_gather_fake(
    grad_tokens: torch.Tensor,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor,
) -> torch.Tensor:
    return torch.empty((a_idx.shape[0], wt_data.shape[1]), dtype=grad_tokens.dtype, device=grad_tokens.device)


@functools.lru_cache(maxsize=16)
def _softcapped_glu_grad_bound(gate_cap: float, up_cap: float) -> float:
    """Theorem 5A exact global derivative supremum ``max(c_u * sup_g |psi'(g)|, c_g)`` (23.16 vs 50.0 for 4/25)."""
    c_g = float(gate_cap)
    c_u = float(up_cap)
    span = max(8.0 * c_g, 16.0)
    n_pts = 8000
    step = (2.0 * span) / n_pts
    sup_psi_prime = 0.0
    for i in range(n_pts + 1):
        g = -span + i * step
        tg = math.tanh(g / c_g)
        s = 1.0 / (1.0 + math.exp(-g)) if g >= 0.0 else math.exp(g) / (1.0 + math.exp(g))
        ad = abs((1.0 - tg * tg) * s + (c_g * tg * s) * (1.0 - s))
        if ad > sup_psi_prime:
            sup_psi_prime = ad
    return max(c_u * sup_psi_prime, c_g) * 1.0005


def _launch_weighted_absmax_i32(x: torch.Tensor, row_weights: torch.Tensor | None, num_sms: int) -> torch.Tensor:
    """High-occupancy multi-row zero-write ``max_{r,c} |w[r] * x[r, c]|`` into a 1-element int32 slot."""
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=x.device)
    n_rows, k = x.shape
    if n_rows > 0 and k > 0:
        has_rw = row_weights is not None
        rw_arg = row_weights.contiguous() if has_rw else x
        if n_rows >= 16384 or not x.is_cuda:
            block_rows = 8
            block_k = 1024 if k > 512 else (512 if k > 256 else 256)
            num_progs = min(num_sms * 16, triton.cdiv(n_rows, block_rows))
        else:
            block_rows = 1
            block_k = 1024 if k >= 1024 else (512 if k >= 512 else 256)
            num_progs = min(num_sms * 2, n_rows)
        _weighted_absmax_i32_kernel[(num_progs,)](
            x,
            rw_arg,
            amax_i32,
            n_rows,
            K=k,
            BLOCK_ROWS=block_rows,
            BLOCK_K=block_k,
            HAS_ROW_WEIGHT=has_rw,
            num_warps=4,
        )
    return amax_i32


@torch.library.custom_op("halo::sm120_w4a4_grouped_mm_bwd_gather_wabs", mutates_args=())
def _sm120_w4a4_grouped_mm_bwd_gather_wabs_op(
    grad_tokens: torch.Tensor,
    row_weights: torch.Tensor,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Serialize-Once backward W4A4 ``down^T`` dgrad with fused SM120 epilogue ``|w * bf16(d_mid)|`` max."""
    assert _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4

    num_experts, in_features, half_n = wt_data.shape
    out_features = half_n * 2
    total_m = a_idx.shape[0]
    if total_m == 0:
        return (
            torch.empty((0, in_features), dtype=grad_tokens.dtype, device=grad_tokens.device),
            torch.zeros((1,), dtype=torch.int32, device=grad_tokens.device),
        )

    dy_c = grad_tokens.contiguous()
    rw_f32 = row_weights.float().contiguous()
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    a_idx_c = a_idx.contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = grad_tokens.device.index if grad_tokens.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_ms_eden = _bwd_use_ms_eden()

    seed_counter = _get_sr_seed_counter(grad_tokens.device)
    seed_counter.add_(1)

    n_tokens = dy_c.shape[0]
    amax_i32 = _launch_absmax_i32(dy_c, num_sms)
    pts_dy = torch.empty((1,), dtype=torch.float32, device=grad_tokens.device)
    q_tok = torch.empty((n_tokens, half_n), dtype=torch.uint8, device=grad_tokens.device)
    sc_tok = torch.empty((n_tokens, out_features // 16), dtype=torch.float32, device=grad_tokens.device)
    _quantize_tokens_nvfp4_bwd_sr_kernel[(triton.cdiv(n_tokens, 32), out_features // 64)](
        dy_c,
        amax_i32,
        pts_dy,
        q_tok,
        sc_tok,
        seed_counter,
        n_tokens,
        K=out_features,
        USE_MS_EDEN=use_ms_eden,
        num_warps=4,
        num_stages=2,
    )

    qdy_u8 = torch.empty((total_m, half_n), dtype=torch.uint8, device=grad_tokens.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=grad_tokens.device,
    )
    _launch_gather_nvfp4_varlen_blocked(
        q_tok,
        sc_tok,
        a_idx_c,
        wt_g_ratio,
        qdy_u8,
        sfa_blocked,
        offs_c,
        seed_counter,
        k_dim=out_features,
        num_experts=num_experts,
        num_progs=num_progs,
        use_g_ratio=True,
        use_sf_sr=True,
    )

    swizzle = env_int("HALO_SM120_NVFP4_SWIZZLE", 1)
    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    compiled = _get_or_compile_weighted_amax_nvfp4_sm120(total_m, is_dynamic)
    assert compiled is not None

    n_tiles = (in_features + 127) // 128
    out = torch.empty((total_m, in_features), device=dy_c.device, dtype=torch.bfloat16)
    row_amax_contig = torch.empty((n_tiles, total_m), device=dy_c.device, dtype=torch.float32)
    row_amax = row_amax_contig.t()

    max_active_clusters = _quack_get_max_active_clusters(1)
    scheduler_args = _quack_make_scheduler_args(max_active_clusters, swizzle, None, None, None)
    varlen_args = _quack_make_varlen_args(cu_seqlens_m, None, None)
    alpha_t = (pts_dy * wt_g_max).reshape(1)
    epi_args = _GemmWeightedAmaxSm120.EpilogueArguments(
        alpha=_quack_scalar_arg(alpha_t, 2, Float32),
        mRowWeights=rw_f32,
        mRowAmax=row_amax,
        rounding_mode=None,
    )
    compiled(
        qdy_u8.view(NVFP4.qdata_dtype),
        wt_data_c.view(NVFP4.qdata_dtype),
        out,
        None,
        epi_args,
        scheduler_args,
        varlen_args,
        sfa_blocked,
        sfb_t_blocked,
    )

    amax_dmid_i32 = torch.zeros((1,), dtype=torch.int32, device=dy_c.device)
    n_el = row_amax_contig.numel()
    block_size = 2048
    red_progs = min(num_sms * 2, triton.cdiv(n_el, block_size))
    _reduce_f32_amax_to_i32_kernel[(red_progs,)](
        row_amax_contig, amax_dmid_i32, n_el, BLOCK_SIZE=block_size, num_warps=4
    )
    return out, amax_dmid_i32


@_sm120_w4a4_grouped_mm_bwd_gather_wabs_op.register_fake
def _sm120_w4a4_grouped_mm_bwd_gather_wabs_fake(
    grad_tokens: torch.Tensor,
    row_weights: torch.Tensor,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((a_idx.shape[0], wt_data.shape[1]), dtype=grad_tokens.dtype, device=grad_tokens.device),
        torch.empty((1,), dtype=torch.int32, device=grad_tokens.device),
    )


def sm120_sonicmoe_bwd_down_gather(
    grad_tokens: torch.Tensor,
    w_data: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor,
    quant_format: str,
    *,
    bank=None,
) -> torch.Tensor | None:
    """Serialize-Once W4A4 ``down_proj`` dgrad directly from token-level ``dY [N, H]``; None if cache unavailable."""
    in_features = w_data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if bank is None or not supports_sm120_w4a4_bwd(
        grad_tokens, offs, quant_format, w_data.shape[1], in_features, total_m=a_idx.shape[0], w_data=w_data
    ):
        return None
    cached = get_or_build_w4a4_bwd_cache(bank)
    if cached is None:
        return None
    wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio = cached
    return torch.ops.halo.sm120_w4a4_grouped_mm_bwd_gather(
        grad_tokens, wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio, offs, a_idx
    )


def sm120_sonicmoe_bwd_down_gather_wabs(
    grad_tokens: torch.Tensor,
    row_weights: torch.Tensor,
    w_data: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor,
    quant_format: str,
    *,
    bank=None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Serialize-Once W4A4 ``down_proj`` dgrad + bit-exact fused epilogue ``max |w * bf16(d_mid)|``."""
    in_features = w_data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if (
        bank is None
        or grad_tokens.dtype != torch.bfloat16
        or not moe_fused_wabs_enabled(grad_tokens.device)
        or not supports_sm120_w4a4_bwd(
            grad_tokens, offs, quant_format, w_data.shape[1], in_features, total_m=a_idx.shape[0], w_data=w_data
        )
    ):
        return None
    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    if _get_or_compile_weighted_amax_nvfp4_sm120(a_idx.shape[0], is_dynamic) is None:
        return None
    cached = get_or_build_w4a4_bwd_cache(bank)
    if cached is None:
        return None
    wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio = cached
    return torch.ops.halo.sm120_w4a4_grouped_mm_bwd_gather_wabs(
        grad_tokens, row_weights, wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio, offs, a_idx
    )


@torch.library.custom_op("halo::sm120_w4a4_softcapped_glu_bwd_gate_up", mutates_args=())
def _sm120_w4a4_softcapped_glu_bwd_gate_up_op(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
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
    amax_dmid_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reverse SonicMoE: fused ``glu_bwd -> Philox-SR NVFP4`` (Theorem 5A bound + MUFU tanh) -> ``gate_up`` W4A4 bwd."""
    assert _quack_gemm is not None and _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4

    num_experts, in_features, half_out = wt_data.shape
    out_features = half_out * 2
    k_mid = out_features // 2
    total_m = d_mid.shape[0]
    if total_m == 0:
        return torch.empty((0, in_features), dtype=d_mid.dtype, device=d_mid.device)

    gu_c = gu_tensor.contiguous()
    gu_sc_c = gu_sc.contiguous() if (saved_fp8_gu and gu_sc is not None) else offs
    d_mid_c = d_mid.contiguous()
    has_rw = row_weights is not None
    rw_c = row_weights.contiguous() if has_rw else d_mid_c
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = d_mid.device.index if d_mid.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_ms_eden = _bwd_use_ms_eden()
    grad_bound = _softcapped_glu_grad_bound(gate_cap, up_cap)

    seed_counter = _get_sr_seed_counter(d_mid.device)
    seed_counter.add_(1)

    if amax_dmid_i32 is None:
        amax_dmid_i32 = _launch_weighted_absmax_i32(d_mid_c, row_weights if has_rw else None, num_sms)
    pts_dgu = torch.empty((1,), dtype=torch.float32, device=d_mid.device)
    qdgu_u8 = torch.empty((total_m, half_out), dtype=torch.uint8, device=d_mid.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=d_mid.device,
    )
    _launch_fused_softcapped_glu_bwd_varlen_nvfp4(
        gu_c,
        gu_sc_c,
        d_mid_c,
        rw_c,
        wt_g_ratio,
        amax_dmid_i32,
        pts_dgu,
        qdgu_u8,
        sfa_blocked,
        offs_c,
        seed_counter,
        gate_cap=float(gate_cap),
        up_cap=float(up_cap),
        grad_bound=float(grad_bound),
        k_mid=k_mid,
        num_experts=num_experts,
        num_progs=num_progs,
        saved_fp8_gu=saved_fp8_gu,
        has_rw=has_rw,
        use_ms_eden=use_ms_eden,
    )

    return _quack_sm120_varlen_blockscaled_gemm(
        qdgu_u8.view(NVFP4.qdata_dtype),
        wt_data_c.view(NVFP4.qdata_dtype),
        sfa_blocked,
        sfb_t_blocked,
        cu_seqlens_m,
        bs_format=NVFP4.name,
        out_dtype=d_mid_c.dtype,
        alpha=(pts_dgu * wt_g_max).reshape(1),
    )


@_sm120_w4a4_softcapped_glu_bwd_gate_up_op.register_fake
def _sm120_w4a4_softcapped_glu_bwd_gate_up_fake(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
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
    amax_dmid_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((d_mid.shape[0], wt_data.shape[1]), dtype=d_mid.dtype, device=d_mid.device)


@torch.library.custom_op("halo::sm120_w4a4_softcapped_glu_bwd_gate_up_dw", mutates_args=())
def _sm120_w4a4_softcapped_glu_bwd_gate_up_dw_op(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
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
    amax_dmid_i32: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reverse SonicMoE + deterministic 0-atomic algebraic ``dw = <d_mid_unscaled, A>`` -> ``gate_up`` W4A4 bwd."""
    assert _quack_gemm is not None and _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4

    num_experts, in_features, half_out = wt_data.shape
    out_features = half_out * 2
    k_mid = out_features // 2
    total_m = d_mid.shape[0]
    if total_m == 0:
        return (
            torch.empty((0, in_features), dtype=d_mid.dtype, device=d_mid.device),
            torch.empty((0,), dtype=torch.float32, device=d_mid.device),
        )

    gu_c = gu_tensor.contiguous()
    gu_sc_c = gu_sc.contiguous() if (saved_fp8_gu and gu_sc is not None) else offs
    d_mid_c = d_mid.contiguous()
    has_rw = row_weights is not None
    rw_c = row_weights.contiguous() if has_rw else d_mid_c
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = d_mid.device.index if d_mid.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    use_ms_eden = _bwd_use_ms_eden()
    grad_bound = _softcapped_glu_grad_bound(gate_cap, up_cap)

    seed_counter = _get_sr_seed_counter(d_mid.device)
    seed_counter.add_(1)

    if amax_dmid_i32 is None:
        amax_dmid_i32 = _launch_weighted_absmax_i32(d_mid_c, row_weights if has_rw else None, num_sms)
    pts_dgu = torch.empty((1,), dtype=torch.float32, device=d_mid.device)
    qdgu_u8 = torch.empty((total_m, half_out), dtype=torch.uint8, device=d_mid.device)
    dw_out = torch.empty((total_m,), dtype=torch.float32, device=d_mid.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=d_mid.device,
    )
    _launch_fused_softcapped_glu_bwd_dw_rkloop(
        gu_c,
        gu_sc_c,
        d_mid_c,
        rw_c,
        wt_g_ratio,
        amax_dmid_i32,
        pts_dgu,
        qdgu_u8,
        sfa_blocked,
        dw_out,
        offs_c,
        seed_counter,
        gate_cap=float(gate_cap),
        up_cap=float(up_cap),
        grad_bound=float(grad_bound),
        total_m=total_m,
        k_mid=k_mid,
        num_experts=num_experts,
        num_sms=num_sms,
        saved_fp8_gu=saved_fp8_gu,
        has_rw=has_rw,
        use_ms_eden=use_ms_eden,
    )

    d_tokens_sorted = _quack_sm120_varlen_blockscaled_gemm(
        qdgu_u8.view(NVFP4.qdata_dtype),
        wt_data_c.view(NVFP4.qdata_dtype),
        sfa_blocked,
        sfb_t_blocked,
        cu_seqlens_m,
        bs_format=NVFP4.name,
        out_dtype=d_mid_c.dtype,
        alpha=(pts_dgu * wt_g_max).reshape(1),
    )
    return d_tokens_sorted, dw_out


@_sm120_w4a4_softcapped_glu_bwd_gate_up_dw_op.register_fake
def _sm120_w4a4_softcapped_glu_bwd_gate_up_dw_fake(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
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
    amax_dmid_i32: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((d_mid.shape[0], wt_data.shape[1]), dtype=d_mid.dtype, device=d_mid.device),
        torch.empty((d_mid.shape[0],), dtype=torch.float32, device=d_mid.device),
    )


def sm120_sonicmoe_bwd_glu_gate_up(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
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
    amax_dmid_i32: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Reverse SonicMoE fused ``glu_bwd -> Philox-SR NVFP4`` + ``gate_up_proj`` W4A4 dgrad; None if unavailable."""
    if bank is None or not _sonicmoe_epilogue_enabled():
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
    return torch.ops.halo.sm120_w4a4_softcapped_glu_bwd_gate_up(
        gu_tensor,
        gu_sc,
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
        amax_dmid_i32,
    )


def sm120_sonicmoe_bwd_glu_gate_up_dw(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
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
    amax_dmid_i32: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Reverse SonicMoE + deterministic 0-atomic algebraic ``dw = <d_mid_unscaled, A>`` + ``gate_up_proj`` dgrad."""
    if bank is None or not _sonicmoe_epilogue_enabled():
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
    return torch.ops.halo.sm120_w4a4_softcapped_glu_bwd_gate_up_dw(
        gu_tensor,
        gu_sc,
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
        amax_dmid_i32,
    )


@torch.library.custom_op("halo::sm120_w4a4_softcapped_glu_bwd_gate_up_scatter", mutates_args=())
def _sm120_w4a4_softcapped_glu_bwd_gate_up_scatter_op(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    saved_fp8_gu: bool,
    amax_dmid_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reverse SonicMoE ``glu_bwd -> Philox-SR NVFP4`` + ``gate_up^T`` direct 8-way ``REDG.E.ADD.BF16x2`` scatter."""
    num_experts, in_features, half_out = wt_data.shape
    out_features = half_out * 2
    k_mid = out_features // 2
    total_m = d_mid.shape[0]
    if total_m == 0:
        return torch.zeros((int(n_tokens), in_features), dtype=torch.bfloat16, device=d_mid.device)

    gu_c = gu_tensor.contiguous()
    gu_sc_c = gu_sc.contiguous() if (saved_fp8_gu and gu_sc is not None) else offs
    d_mid_c = d_mid.contiguous()
    has_rw = row_weights is not None
    rw_c = row_weights.contiguous() if has_rw else d_mid_c
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = d_mid.device.index if d_mid.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_ms_eden = _bwd_use_ms_eden()
    grad_bound = _softcapped_glu_grad_bound(gate_cap, up_cap)

    seed_counter = _get_sr_seed_counter(d_mid.device)
    seed_counter.add_(1)

    if amax_dmid_i32 is None:
        amax_dmid_i32 = _launch_weighted_absmax_i32(d_mid_c, row_weights if has_rw else None, num_sms)
    pts_dgu = torch.empty((1,), dtype=torch.float32, device=d_mid.device)
    qdgu_u8 = torch.empty((total_m, half_out), dtype=torch.uint8, device=d_mid.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=d_mid.device,
    )
    _launch_fused_softcapped_glu_bwd_varlen_nvfp4(
        gu_c,
        gu_sc_c,
        d_mid_c,
        rw_c,
        wt_g_ratio,
        amax_dmid_i32,
        pts_dgu,
        qdgu_u8,
        sfa_blocked,
        offs_c,
        seed_counter,
        gate_cap=float(gate_cap),
        up_cap=float(up_cap),
        grad_bound=float(grad_bound),
        k_mid=k_mid,
        num_experts=num_experts,
        num_progs=num_progs,
        saved_fp8_gu=saved_fp8_gu,
        has_rw=has_rw,
        use_ms_eden=use_ms_eden,
    )
    return _run_quack_sm120_nvfp4_scatter_bf16(
        qdgu_u8,
        wt_data_c,
        sfa_blocked,
        sfb_t_blocked,
        (pts_dgu * wt_g_max).reshape(1),
        cu_seqlens_m,
        token_idx,
        int(n_tokens),
        in_features,
        row_weights=None,
    )


@_sm120_w4a4_softcapped_glu_bwd_gate_up_scatter_op.register_fake
def _sm120_w4a4_softcapped_glu_bwd_gate_up_scatter_fake(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    saved_fp8_gu: bool,
    amax_dmid_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((int(n_tokens), wt_data.shape[1]), dtype=torch.bfloat16, device=d_mid.device)


@torch.library.custom_op("halo::sm120_w4a4_softcapped_glu_bwd_gate_up_dw_scatter", mutates_args=())
def _sm120_w4a4_softcapped_glu_bwd_gate_up_dw_scatter_op(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    saved_fp8_gu: bool,
    amax_dmid_i32: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reverse SonicMoE + algebraic ``dw`` + ``gate_up^T`` direct 8-way ``REDG.E.ADD.BF16x2`` scatter."""
    num_experts, in_features, half_out = wt_data.shape
    out_features = half_out * 2
    k_mid = out_features // 2
    total_m = d_mid.shape[0]
    if total_m == 0:
        return (
            torch.zeros((int(n_tokens), in_features), dtype=torch.bfloat16, device=d_mid.device),
            torch.empty((0,), dtype=torch.float32, device=d_mid.device),
        )

    gu_c = gu_tensor.contiguous()
    gu_sc_c = gu_sc.contiguous() if (saved_fp8_gu and gu_sc is not None) else offs
    d_mid_c = d_mid.contiguous()
    has_rw = row_weights is not None
    rw_c = row_weights.contiguous() if has_rw else d_mid_c
    wt_data_c = wt_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))

    dev_idx = d_mid.device.index if d_mid.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    use_ms_eden = _bwd_use_ms_eden()
    grad_bound = _softcapped_glu_grad_bound(gate_cap, up_cap)

    seed_counter = _get_sr_seed_counter(d_mid.device)
    seed_counter.add_(1)

    if amax_dmid_i32 is None:
        amax_dmid_i32 = _launch_weighted_absmax_i32(d_mid_c, row_weights if has_rw else None, num_sms)
    pts_dgu = torch.empty((1,), dtype=torch.float32, device=d_mid.device)
    qdgu_u8 = torch.empty((total_m, half_out), dtype=torch.uint8, device=d_mid.device)
    dw_out = torch.empty((total_m,), dtype=torch.float32, device=d_mid.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_blocked = torch.zeros(
        (1, total_padded_rm, out_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=d_mid.device,
    )
    _launch_fused_softcapped_glu_bwd_dw_rkloop(
        gu_c,
        gu_sc_c,
        d_mid_c,
        rw_c,
        wt_g_ratio,
        amax_dmid_i32,
        pts_dgu,
        qdgu_u8,
        sfa_blocked,
        dw_out,
        offs_c,
        seed_counter,
        gate_cap=float(gate_cap),
        up_cap=float(up_cap),
        grad_bound=float(grad_bound),
        total_m=total_m,
        k_mid=k_mid,
        num_experts=num_experts,
        num_sms=num_sms,
        saved_fp8_gu=saved_fp8_gu,
        has_rw=has_rw,
        use_ms_eden=use_ms_eden,
    )
    grad_tokens = _run_quack_sm120_nvfp4_scatter_bf16(
        qdgu_u8,
        wt_data_c,
        sfa_blocked,
        sfb_t_blocked,
        (pts_dgu * wt_g_max).reshape(1),
        cu_seqlens_m,
        token_idx,
        int(n_tokens),
        in_features,
        row_weights=None,
    )
    return grad_tokens, dw_out


@_sm120_w4a4_softcapped_glu_bwd_gate_up_dw_scatter_op.register_fake
def _sm120_w4a4_softcapped_glu_bwd_gate_up_dw_scatter_fake(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    wt_data: torch.Tensor,
    sfb_t_blocked: torch.Tensor,
    wt_g_max: torch.Tensor,
    wt_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    saved_fp8_gu: bool,
    amax_dmid_i32: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((int(n_tokens), wt_data.shape[1]), dtype=torch.bfloat16, device=d_mid.device),
        torch.empty((d_mid.shape[0],), dtype=torch.float32, device=d_mid.device),
    )


def sm120_sonicmoe_bwd_glu_gate_up_scatter(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    w_data: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    quant_format: str,
    *,
    bank=None,
    saved_fp8_gu: bool = False,
    amax_dmid_i32: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Reverse SonicMoE ``glu_bwd`` + ``gate_up^T`` direct 8-way BF16x2 scatter-add; returns None if unavailable."""
    if bank is None or not _sonicmoe_epilogue_enabled() or d_mid.dtype != torch.bfloat16:
        return None
    if not moe_scatter_epilogue_bwd_enabled(d_mid.device):
        return None
    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    if _get_or_compile_scatter_bf16_nvfp4_sm120(False, d_mid.shape[0], is_dynamic) is None:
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
    return torch.ops.halo.sm120_w4a4_softcapped_glu_bwd_gate_up_scatter(
        gu_tensor,
        gu_sc,
        d_mid,
        row_weights,
        wt_data,
        sfb_t_blocked,
        wt_g_max,
        wt_g_ratio,
        offs,
        token_idx,
        int(n_tokens),
        float(gate_cap),
        float(up_cap),
        saved_fp8_gu,
        amax_dmid_i32,
    )


def sm120_sonicmoe_bwd_glu_gate_up_dw_scatter(
    gu_tensor: torch.Tensor,
    gu_sc: torch.Tensor | None,
    d_mid: torch.Tensor,
    row_weights: torch.Tensor | None,
    w_data: torch.Tensor,
    offs: torch.Tensor,
    token_idx: torch.Tensor,
    n_tokens: int,
    gate_cap: float,
    up_cap: float,
    quant_format: str,
    *,
    bank=None,
    saved_fp8_gu: bool = False,
    amax_dmid_i32: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Reverse SonicMoE + algebraic ``dw`` + ``gate_up^T`` direct 8-way BF16x2 scatter-add."""
    if bank is None or not _sonicmoe_epilogue_enabled() or d_mid.dtype != torch.bfloat16:
        return None
    if not moe_scatter_epilogue_bwd_enabled(d_mid.device):
        return None
    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    if _get_or_compile_scatter_bf16_nvfp4_sm120(False, d_mid.shape[0], is_dynamic) is None:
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
    return torch.ops.halo.sm120_w4a4_softcapped_glu_bwd_gate_up_dw_scatter(
        gu_tensor,
        gu_sc,
        d_mid,
        row_weights,
        wt_data,
        sfb_t_blocked,
        wt_g_max,
        wt_g_ratio,
        offs,
        token_idx,
        int(n_tokens),
        float(gate_cap),
        float(up_cap),
        saved_fp8_gu,
        amax_dmid_i32,
    )


@torch.library.custom_op("halo::sm120_w8a8_mxfp8_grouped_mm", mutates_args=())
def _sm120_w8a8_mxfp8_grouped_mm_op(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
) -> torch.Tensor:
    assert _quack_gemm is not None and _QUACK_MXFP8_E4M3 is not None
    MXFP8_E4M3 = _QUACK_MXFP8_E4M3

    num_experts, out_features, in_features = w_data.shape
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    if total_m == 0:
        return torch.empty((0, out_features), dtype=mat_a.dtype, device=mat_a.device)

    mat_a_c = mat_a.contiguous()
    w_data_c = w_data.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))
    use_a_idx = a_idx is not None
    a_idx_c = a_idx.contiguous() if use_a_idx else offs_c

    dev_idx = mat_a.device.index if mat_a.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4

    qa_f8 = torch.empty((total_m, in_features), dtype=torch.float8_e4m3fn, device=mat_a.device)
    total_padded_rm = (total_m + num_experts * 128) // 128
    sfa_u8 = torch.zeros(
        (1, total_padded_rm, in_features // 128, 32, 4, 4),
        dtype=torch.uint8,
        device=mat_a.device,
    )
    _quantize_varlen_mxfp8_kernel[(num_progs,)](
        mat_a_c,
        a_idx_c,
        qa_f8,
        sfa_u8,
        offs_c,
        K=in_features,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=num_progs,
        USE_A_IDX=use_a_idx,
        num_warps=8,
        num_stages=2,
    )

    return _quack_sm120_varlen_blockscaled_gemm(
        qa_f8,
        w_data_c,
        sfa_u8.view(torch.float8_e8m0fnu),
        sfb_blocked,
        cu_seqlens_m,
        bs_format=MXFP8_E4M3.name,
        out_dtype=mat_a_c.dtype,
    )


@_sm120_w8a8_mxfp8_grouped_mm_op.register_fake
def _sm120_w8a8_mxfp8_grouped_mm_fake(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    sfb_blocked: torch.Tensor,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    return torch.empty((total_m, w_data.shape[1]), dtype=mat_a.dtype, device=mat_a.device)


@torch.library.custom_op("halo::sm120_frozen_grouped_mm_fwd", mutates_args=())
def _sm120_frozen_grouped_mm_fwd_op(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    quant_format: str,
) -> torch.Tensor:
    num_experts, out_features, data_k = w_data.shape
    in_features = data_k * (2 if quant_format == "nvfp4" else 1)
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    out = torch.empty((total_m, out_features), dtype=mat_a.dtype, device=mat_a.device)
    if total_m == 0:
        return out

    mat_a_c = mat_a.contiguous()
    w_data_c = w_data.contiguous()
    w_scales_c = w_scales.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    use_a_idx = a_idx is not None
    a_idx_c = a_idx.contiguous() if use_a_idx else offs_c

    dev_idx = mat_a.device.index if mat_a.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 2
    block_n = _pick_fwd_block_n(out_features)

    if quant_format == "nvfp4":
        assert w_global is not None
        w_global_c = w_global.float().contiguous()
        _persistent_nvfp4_fwd_kernel[(num_progs,)](
            mat_a_c,
            a_idx_c,
            w_data_c,
            w_scales_c,
            w_global_c,
            out,
            offs_c,
            N=out_features,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            USE_A_IDX=use_a_idx,
            BLOCK_M=64,
            BLOCK_N=block_n,
            BLOCK_K=64,
            GROUP_SIZE_N=4,
            NUM_STAGES=3,
            num_warps=4,
            num_stages=3,
        )
    else:
        _persistent_mxfp8_fwd_kernel[(num_progs,)](
            mat_a_c,
            a_idx_c,
            w_data_c,
            w_scales_c,
            out,
            offs_c,
            N=out_features,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            USE_A_IDX=use_a_idx,
            BLOCK_M=64,
            BLOCK_N=block_n,
            BLOCK_K=64,
            GROUP_SIZE_N=4,
            NUM_STAGES=3,
            num_warps=4,
            num_stages=3,
        )
    return out


@_sm120_frozen_grouped_mm_fwd_op.register_fake
def _sm120_frozen_grouped_mm_fwd_fake(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    a_idx: torch.Tensor | None,
    quant_format: str,
) -> torch.Tensor:
    total_m = a_idx.shape[0] if a_idx is not None else mat_a.shape[0]
    return torch.empty((total_m, w_data.shape[1]), dtype=mat_a.dtype, device=mat_a.device)


@torch.library.custom_op("halo::sm120_frozen_grouped_mm_bwd", mutates_args=())
def _sm120_frozen_grouped_mm_bwd_op(
    grad_output: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
) -> torch.Tensor:
    num_experts, out_features, data_k = w_data.shape
    in_features = data_k * (2 if quant_format == "nvfp4" else 1)
    total_m = grad_output.shape[0]
    grad_a = torch.empty((total_m, in_features), dtype=grad_output.dtype, device=grad_output.device)
    if total_m == 0:
        return grad_a

    dy_c = grad_output.contiguous()
    w_data_c = w_data.contiguous()
    w_scales_c = w_scales.contiguous()
    offs_c = offs.to(torch.int32).contiguous()

    dev_idx = grad_output.device.index if grad_output.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 2
    block_k, num_warps = _pick_bwd_block_k_and_warps(in_features)

    if quant_format == "nvfp4":
        assert w_global is not None
        w_global_c = w_global.float().contiguous()
        _persistent_nvfp4_bwd_kernel[(num_progs,)](
            dy_c,
            w_data_c,
            w_scales_c,
            w_global_c,
            grad_a,
            offs_c,
            N=out_features,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=block_k,
            GROUP_SIZE_K=4,
            NUM_STAGES=3,
            num_warps=num_warps,
            num_stages=3,
        )
    else:
        _persistent_mxfp8_bwd_kernel[(num_progs,)](
            dy_c,
            w_data_c,
            w_scales_c,
            grad_a,
            offs_c,
            N=out_features,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            BLOCK_M=64,
            BLOCK_N=64,
            BLOCK_K=block_k,
            GROUP_SIZE_K=4,
            NUM_STAGES=3,
            num_warps=num_warps,
            num_stages=3,
        )
    return grad_a


@_sm120_frozen_grouped_mm_bwd_op.register_fake
def _sm120_frozen_grouped_mm_bwd_fake(
    grad_output: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
) -> torch.Tensor:
    in_features = w_data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    return torch.empty((grad_output.shape[0], in_features), dtype=grad_output.dtype, device=grad_output.device)


def sm120_frozen_grouped_mm_fwd(
    mat_a: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
    *,
    a_idx: torch.Tensor | None = None,
    bank=None,
) -> torch.Tensor:
    """Fused Blackwell NVFP4/MXFP8 grouped GEMM forward (W8A8/W4A4 Tensor Cores or bit-exact W4A16/W8A16)."""
    has_a_idx = a_idx is not None
    total_m = a_idx.shape[0] if has_a_idx else mat_a.shape[0]
    if (
        bank is not None
        and w_global is not None
        and supports_sm120_nvfp4_to_w8a8_fwd(
            mat_a,
            offs,
            quant_format,
            w_data.shape[1],
            w_data.shape[2] * 2,
            has_a_idx=has_a_idx,
            total_m=total_m,
        )
    ):
        cached8 = get_or_build_nvfp4_to_w8a8_fwd_cache(bank)
        if cached8 is not None:
            w_f8, sfb_e8m0 = cached8
            return torch.ops.halo.sm120_w8a8_mxfp8_grouped_mm(mat_a, w_f8, sfb_e8m0, offs, a_idx)
    elif (
        w_global is not None
        and not _is_boundary_exact_bank(w_data)
        and supports_sm120_w4a4_fwd(
            mat_a, offs, quant_format, w_data.shape[1], w_data.shape[2] * 2, has_a_idx=has_a_idx
        )
    ):
        if bank is not None and _use_rht_for_proj(w_data.shape[1], w_data.shape[2] * 2, has_a_idx):
            cached_rht = get_or_build_w4a4_rht_fwd_cache(bank)
            if cached_rht is not None:
                w_rot, sfb_rot, g_max, g_ratio = cached_rht
                return torch.ops.halo.sm120_w4a4_grouped_mm_fwd(
                    mat_a, w_rot, sfb_rot, g_max, g_ratio, offs, a_idx, True
                )
        cached = get_or_build_w4a4_fwd_cache(w_data, w_scales, w_global)
        if cached is not None:
            sfb_blocked, g_max, g_ratio = cached
            return torch.ops.halo.sm120_w4a4_grouped_mm_fwd(
                mat_a, w_data, sfb_blocked, g_max, g_ratio, offs, a_idx, False
            )
    elif _mxfp8_w8a8_fwd_allows(
        w_data.shape[1], w_data.shape[2], has_a_idx, total_m=total_m
    ) and supports_sm120_mxfp8_w8a8(mat_a, offs, quant_format, w_data.shape[1], w_data.shape[2]):
        sfb_blocked = get_or_build_w8a8_fwd_cache(w_data, w_scales)
        if sfb_blocked is not None:
            return torch.ops.halo.sm120_w8a8_mxfp8_grouped_mm(mat_a, w_data, sfb_blocked, offs, a_idx)
    return torch.ops.halo.sm120_frozen_grouped_mm_fwd(mat_a, w_data, w_scales, w_global, offs, a_idx, quant_format)


def sm120_frozen_grouped_mm_bwd(
    grad_output: torch.Tensor,
    w_data: torch.Tensor,
    w_scales: torch.Tensor,
    w_global: torch.Tensor | None,
    offs: torch.Tensor,
    quant_format: str,
    *,
    bank=None,
) -> torch.Tensor:
    """Fused Blackwell NVFP4/MXFP8 grouped GEMM dgrad (SR W4A4 / W8A8 Tensor Cores or bit-exact W4A16/W8A16)."""
    in_features = w_data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if bank is not None and supports_sm120_w4a4_bwd(
        grad_output, offs, quant_format, w_data.shape[1], in_features, total_m=grad_output.shape[0], w_data=w_data
    ):
        cached = get_or_build_w4a4_bwd_cache(bank)
        if cached is not None:
            wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio = cached
            return torch.ops.halo.sm120_w4a4_grouped_mm_bwd(
                grad_output, wt_data, sfb_t_blocked, wt_g_max, wt_g_ratio, offs
            )
    if bank is not None and supports_sm120_mxfp8_w8a8(
        grad_output, offs, quant_format, w_data.shape[1], w_data.shape[2]
    ):
        cached8 = get_or_build_w8a8_bwd_cache(bank)
        if cached8 is not None:
            wt_f8, sfb_t = cached8
            return torch.ops.halo.sm120_w8a8_mxfp8_grouped_mm(grad_output, wt_f8, sfb_t, offs, None)
    return torch.ops.halo.sm120_frozen_grouped_mm_bwd(grad_output, w_data, w_scales, w_global, offs, quant_format)


# ---------------------------------------------------------------------------
# SoftcappedSwiGLU -> NVFP4 forward folded into the gate/up GEMM epilogue
# ---------------------------------------------------------------------------


def _glu_interleave_source_row(out_features: int, row: int) -> int:
    """Row of a ``[gate; up]`` weight that the 64-column-interleaved gate/up GEMM reads at virtual ``row``.

    Virtual tile ``row // 128`` holds gate units ``64 * (row // 128) .. +64``, then the up units of the same index.
    """
    return 64 * (row // 128) + row % 64 + (out_features // 2) * ((row // 64) % 2)


def _glu_stage_word(row: int, word: int) -> int:
    """Index of 16-bit ``word`` in ``row`` of the GLU epilogue's 64 x 128 BF16 staging tile.

    The tile XORs the 8-word unit with ``row % 4`` and ``row``'s bits 3 and 4, and rotates the word inside the unit by
    ``row % 4`` and ``row``'s bit 2, which keeps a warp's MMA-fragment stores and the loads of the two or four
    threads that share a row on 32 distinct banks.
    """
    return (
        row * 64
        + (((word >> 3) ^ (row & 3) ^ ((row >> 3) & 3)) << 3)
        + ((word & 7) + ((row >> 2) & 1) * 4 + (row & 3) & 7)
    )


if _HAS_QUACK_SM120_EPI and _HAS_QUACK_SM120_GLU_EPI:

    def _cute_interleave_gate_up_b(mB):
        """``(n, k, l)`` ``[gate; up]`` weights as the ``((64, 2, n // 128), k, l)`` view: tile ``t`` is gate units
        ``64t .. 64t+63``, then the matching up units."""
        n = cute.size(mB, mode=[0])
        s_n = mB.stride[0]
        return cute.make_tensor(
            mB.iterator,
            cute.make_layout(
                ((64, 2, n // 128), mB.shape[1], mB.shape[2]),
                stride=((s_n, (n // 2) * s_n, s_n * 64), mB.stride[1], mB.stride[2]),
            ),
        )

    @cute.jit
    def _cute_glu_fwd_block_absmax(rWords):
        """``max |x|`` over the 16 BF16 values of eight packed words: one block's share of a block-64 FP8 scale."""
        gp0, gp1, gp2, gp3 = rWords[0], rWords[1], rWords[2], rWords[3]
        gp4, gp5, gp6, gp7 = rWords[4], rWords[5], rWords[6], rWords[7]
        g0, g1 = _cute_ptx_unpack_bf16x2_to_f32x2(gp0)
        g2, g3 = _cute_ptx_unpack_bf16x2_to_f32x2(gp1)
        g4, g5 = _cute_ptx_unpack_bf16x2_to_f32x2(gp2)
        g6, g7 = _cute_ptx_unpack_bf16x2_to_f32x2(gp3)
        g8, g9 = _cute_ptx_unpack_bf16x2_to_f32x2(gp4)
        g10, g11 = _cute_ptx_unpack_bf16x2_to_f32x2(gp5)
        g12, g13 = _cute_ptx_unpack_bf16x2_to_f32x2(gp6)
        g14, g15 = _cute_ptx_unpack_bf16x2_to_f32x2(gp7)
        g_vals = (g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15)
        gmax = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            gmax = cute.arch.fmax(gmax, cute.math.absf(g_vals[i]))
        return gmax

    @cute.jit
    def _cute_glu_fwd_block(
        rG,
        rU,
        inv_pts_a: Float32,
        inv_gate_cap: Float32,
        inv_up_cap: Float32,
        gate_cap: Float32,
        up_cap: Float32,
        g_ratio: Float32,
        inv_g_sc: Float32,
        inv_u_sc: Float32,
        use_g_ratio: cutlass.Constexpr,
        use_46: cutlass.Constexpr,
        scale_mode: cutlass.Constexpr,
        use_hw_tanh: cutlass.Constexpr,
        save_fp8_gu: cutlass.Constexpr,
    ):
        """NVFP4 words, E4M3 scale byte and block-64 FP8 words of one 16-unit GLU block from its packed BF16 inputs.

        The arithmetic is ``_FusedSoftcappedGluFwdSm120``'s, statement for statement, on BF16 values this kernel
        rounded itself.
        """
        gf0 = Uint32(0)
        gf1 = Uint32(0)
        gf2 = Uint32(0)
        gf3 = Uint32(0)
        uf0 = Uint32(0)
        uf1 = Uint32(0)
        uf2 = Uint32(0)
        uf3 = Uint32(0)
        gp0, gp1, gp2, gp3 = rG[0], rG[1], rG[2], rG[3]
        gp4, gp5, gp6, gp7 = rG[4], rG[5], rG[6], rG[7]
        g0, g1 = _cute_ptx_unpack_bf16x2_to_f32x2(gp0)
        g2, g3 = _cute_ptx_unpack_bf16x2_to_f32x2(gp1)
        g4, g5 = _cute_ptx_unpack_bf16x2_to_f32x2(gp2)
        g6, g7 = _cute_ptx_unpack_bf16x2_to_f32x2(gp3)
        g8, g9 = _cute_ptx_unpack_bf16x2_to_f32x2(gp4)
        g10, g11 = _cute_ptx_unpack_bf16x2_to_f32x2(gp5)
        g12, g13 = _cute_ptx_unpack_bf16x2_to_f32x2(gp6)
        g14, g15 = _cute_ptx_unpack_bf16x2_to_f32x2(gp7)
        g_vals = (g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15)

        if const_expr(save_fp8_gu):
            gf0 = _cute_ptx_pack_4xe4m3_to_u32(
                cute.arch.fmin(cute.arch.fmax(g0 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g1 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g2 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g3 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
            )
            gf1 = _cute_ptx_pack_4xe4m3_to_u32(
                cute.arch.fmin(cute.arch.fmax(g4 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g5 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g6 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g7 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
            )
            gf2 = _cute_ptx_pack_4xe4m3_to_u32(
                cute.arch.fmin(cute.arch.fmax(g8 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g9 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g10 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g11 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
            )
            gf3 = _cute_ptx_pack_4xe4m3_to_u32(
                cute.arch.fmin(cute.arch.fmax(g12 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g13 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g14 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(g15 * inv_g_sc, Float32(-448.0)), Float32(448.0)),
            )

        rY = cute.make_rmem_tensor((16,), Float32)

        for i in cutlass.range_constexpr(16):
            gv = g_vals[i]
            if const_expr(use_hw_tanh):
                tg = _cute_ptx_tanh_approx(gv * inv_gate_cap)
                s = Float32(0.5) + Float32(0.5) * _cute_ptx_tanh_approx(gv * Float32(0.5))
            else:
                tg = _cute_ptx_libdevice_tanh_f32(gv * inv_gate_cap)
                s = _cute_ptx_triton_sigmoid_f32(gv)
            rY[i] = (gate_cap * tg) * s

        up0, up1, up2, up3 = rU[0], rU[1], rU[2], rU[3]
        up4, up5, up6, up7 = rU[4], rU[5], rU[6], rU[7]
        u0, u1 = _cute_ptx_unpack_bf16x2_to_f32x2(up0)
        u2, u3 = _cute_ptx_unpack_bf16x2_to_f32x2(up1)
        u4, u5 = _cute_ptx_unpack_bf16x2_to_f32x2(up2)
        u6, u7 = _cute_ptx_unpack_bf16x2_to_f32x2(up3)
        u8, u9 = _cute_ptx_unpack_bf16x2_to_f32x2(up4)
        u10, u11 = _cute_ptx_unpack_bf16x2_to_f32x2(up5)
        u12, u13 = _cute_ptx_unpack_bf16x2_to_f32x2(up6)
        u14, u15 = _cute_ptx_unpack_bf16x2_to_f32x2(up7)
        u_vals = (u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15)

        if const_expr(save_fp8_gu):
            uf0 = _cute_ptx_pack_4xe4m3_to_u32(
                cute.arch.fmin(cute.arch.fmax(u0 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u1 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u2 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u3 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
            )
            uf1 = _cute_ptx_pack_4xe4m3_to_u32(
                cute.arch.fmin(cute.arch.fmax(u4 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u5 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u6 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u7 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
            )
            uf2 = _cute_ptx_pack_4xe4m3_to_u32(
                cute.arch.fmin(cute.arch.fmax(u8 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u9 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u10 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u11 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
            )
            uf3 = _cute_ptx_pack_4xe4m3_to_u32(
                cute.arch.fmin(cute.arch.fmax(u12 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u13 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u14 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
                cute.arch.fmin(cute.arch.fmax(u15 * inv_u_sc, Float32(-448.0)), Float32(448.0)),
            )

        amax_y = Float32(0.0)

        for i in cutlass.range_constexpr(16):
            tu = (
                _cute_ptx_tanh_approx(u_vals[i] * inv_up_cap)
                if const_expr(use_hw_tanh)
                else _cute_ptx_libdevice_tanh_f32(u_vals[i] * inv_up_cap)
            )
            xv = rY[i] * (up_cap * tu)
            if const_expr(use_g_ratio):
                xv = xv * g_ratio
            yv = xv * inv_pts_a
            rY[i] = yv
            amax_y = cute.arch.fmax(amax_y, cute.math.absf(yv))

        yy = _cute_ptx_sumsq8_f32(rY[0], rY[1], rY[2], rY[3], rY[4], rY[5], rY[6], rY[7]) + _cute_ptx_sumsq8_f32(
            rY[8], rY[9], rY[10], rY[11], rY[12], rY[13], rY[14], rY[15]
        )

        sc6_u8 = _cute_ptx_f32_to_e4m3_u8(
            cute.arch.fmin(cute.arch.fmax(amax_y * Float32(1.0 / 6.0), Float32(0.001953125)), Float32(448.0))
        )
        sc6_f32 = _cute_ptx_e4m3_u8_to_f32(sc6_u8)
        inv_sc6 = _cute_ptx_rcp_full_f32(sc6_f32)
        q6_lo = _cute_ptx_pack_8xe2m1_to_u32(
            rY[0] * inv_sc6,
            rY[1] * inv_sc6,
            rY[2] * inv_sc6,
            rY[3] * inv_sc6,
            rY[4] * inv_sc6,
            rY[5] * inv_sc6,
            rY[6] * inv_sc6,
            rY[7] * inv_sc6,
        )
        q6_hi = _cute_ptx_pack_8xe2m1_to_u32(
            rY[8] * inv_sc6,
            rY[9] * inv_sc6,
            rY[10] * inv_sc6,
            rY[11] * inv_sc6,
            rY[12] * inv_sc6,
            rY[13] * inv_sc6,
            rY[14] * inv_sc6,
            rY[15] * inv_sc6,
        )

        q_out_lo = q6_lo
        q_out_hi = q6_hi
        sc_out_u8 = sc6_u8

        if const_expr(use_46):
            d0, d1, d2, d3, d4, d5, d6, d7 = _cute_ptx_decode_8xe2m1_u32_to_f32x8(q6_lo)
            e0, e1, e2, e3 = rY[0] - d0 * sc6_f32, rY[1] - d1 * sc6_f32, rY[2] - d2 * sc6_f32, rY[3] - d3 * sc6_f32
            e4, e5, e6, e7 = rY[4] - d4 * sc6_f32, rY[5] - d5 * sc6_f32, rY[6] - d6 * sc6_f32, rY[7] - d7 * sc6_f32
            err6_lo = _cute_ptx_sumsq8_f32(e0, e1, e2, e3, e4, e5, e6, e7)
            qq6_lo = _cute_ptx_sumsq8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
            yq6_lo = _cute_ptx_dot8_f32(
                rY[0],
                rY[1],
                rY[2],
                rY[3],
                rY[4],
                rY[5],
                rY[6],
                rY[7],
                d0,
                d1,
                d2,
                d3,
                d4,
                d5,
                d6,
                d7,
            )

            d0, d1, d2, d3, d4, d5, d6, d7 = _cute_ptx_decode_8xe2m1_u32_to_f32x8(q6_hi)
            e0, e1, e2, e3 = rY[8] - d0 * sc6_f32, rY[9] - d1 * sc6_f32, rY[10] - d2 * sc6_f32, rY[11] - d3 * sc6_f32
            e4, e5, e6, e7 = rY[12] - d4 * sc6_f32, rY[13] - d5 * sc6_f32, rY[14] - d6 * sc6_f32, rY[15] - d7 * sc6_f32
            err6 = err6_lo + _cute_ptx_sumsq8_f32(e0, e1, e2, e3, e4, e5, e6, e7)
            qq6 = qq6_lo + _cute_ptx_sumsq8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
            yq6 = yq6_lo + _cute_ptx_dot8_f32(
                rY[8],
                rY[9],
                rY[10],
                rY[11],
                rY[12],
                rY[13],
                rY[14],
                rY[15],
                d0,
                d1,
                d2,
                d3,
                d4,
                d5,
                d6,
                d7,
            )

            sc4_u8 = _cute_ptx_f32_to_e4m3_u8(
                cute.arch.fmin(cute.arch.fmax(amax_y * Float32(0.25), Float32(0.001953125)), Float32(448.0))
            )
            sc4_f32 = _cute_ptx_e4m3_u8_to_f32(sc4_u8)
            inv_sc4 = _cute_ptx_rcp_full_f32(sc4_f32)
            q4_lo = _cute_ptx_pack_8xe2m1_to_u32(
                rY[0] * inv_sc4,
                rY[1] * inv_sc4,
                rY[2] * inv_sc4,
                rY[3] * inv_sc4,
                rY[4] * inv_sc4,
                rY[5] * inv_sc4,
                rY[6] * inv_sc4,
                rY[7] * inv_sc4,
            )
            q4_hi = _cute_ptx_pack_8xe2m1_to_u32(
                rY[8] * inv_sc4,
                rY[9] * inv_sc4,
                rY[10] * inv_sc4,
                rY[11] * inv_sc4,
                rY[12] * inv_sc4,
                rY[13] * inv_sc4,
                rY[14] * inv_sc4,
                rY[15] * inv_sc4,
            )
            d0, d1, d2, d3, d4, d5, d6, d7 = _cute_ptx_decode_8xe2m1_u32_to_f32x8(q4_lo)
            e0, e1, e2, e3 = rY[0] - d0 * sc4_f32, rY[1] - d1 * sc4_f32, rY[2] - d2 * sc4_f32, rY[3] - d3 * sc4_f32
            e4, e5, e6, e7 = rY[4] - d4 * sc4_f32, rY[5] - d5 * sc4_f32, rY[6] - d6 * sc4_f32, rY[7] - d7 * sc4_f32
            err4_lo = _cute_ptx_sumsq8_f32(e0, e1, e2, e3, e4, e5, e6, e7)
            qq4_lo = _cute_ptx_sumsq8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
            yq4_lo = _cute_ptx_dot8_f32(
                rY[0],
                rY[1],
                rY[2],
                rY[3],
                rY[4],
                rY[5],
                rY[6],
                rY[7],
                d0,
                d1,
                d2,
                d3,
                d4,
                d5,
                d6,
                d7,
            )

            d0, d1, d2, d3, d4, d5, d6, d7 = _cute_ptx_decode_8xe2m1_u32_to_f32x8(q4_hi)
            e0, e1, e2, e3 = rY[8] - d0 * sc4_f32, rY[9] - d1 * sc4_f32, rY[10] - d2 * sc4_f32, rY[11] - d3 * sc4_f32
            e4, e5, e6, e7 = rY[12] - d4 * sc4_f32, rY[13] - d5 * sc4_f32, rY[14] - d6 * sc4_f32, rY[15] - d7 * sc4_f32
            err4 = err4_lo + _cute_ptx_sumsq8_f32(e0, e1, e2, e3, e4, e5, e6, e7)
            qq4 = qq4_lo + _cute_ptx_sumsq8_f32(d0, d1, d2, d3, d4, d5, d6, d7)
            yq4 = yq4_lo + _cute_ptx_dot8_f32(
                rY[8],
                rY[9],
                rY[10],
                rY[11],
                rY[12],
                rY[13],
                rY[14],
                rY[15],
                d0,
                d1,
                d2,
                d3,
                d4,
                d5,
                d6,
                d7,
            )

            use4 = err4 < err6
            q_out_lo = q4_lo if use4 else q6_lo
            q_out_hi = q4_hi if use4 else q6_hi
            sc_init = sc4_f32 if use4 else sc6_f32

            if const_expr(scale_mode == 1):
                qq = qq4 if use4 else qq6
                sc_raw = (
                    _cute_ptx_sqrt_approx_ftz_f32(_cute_ptx_div_full_f32(yy, qq)) if qq > Float32(1e-12) else sc_init
                )
                sc_out_u8 = _cute_ptx_f32_to_e4m3_u8(
                    cute.arch.fmin(cute.arch.fmax(sc_raw, Float32(0.001953125)), Float32(448.0))
                )
            elif const_expr(scale_mode == 2):
                yq = yq4 if use4 else yq6
                sc_raw = _cute_ptx_div_full_f32(yy, yq) if yq > Float32(1e-12) else sc_init
                sc_out_u8 = _cute_ptx_f32_to_e4m3_u8(
                    cute.arch.fmin(cute.arch.fmax(sc_raw, Float32(0.001953125)), Float32(448.0))
                )
            else:
                sc_out_u8 = sc4_u8 if use4 else sc6_u8

        return q_out_lo, q_out_hi, sc_out_u8, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3

    @cute.jit
    def _cute_glu_stage_block(rG, rU, sStage, row, word_base):
        """Read one 16-unit block of staged row ``row``: its eight gate words at ``word_base``, then its eight up words."""
        for j in cutlass.range_constexpr(8):
            rG[j] = sStage[_glu_stage_word(row, word_base + Int32(j))]
            rU[j] = sStage[_glu_stage_word(row, Int32(32) + word_base + Int32(j))]

    @cute.jit
    def _cute_glu_row_max(value: Float32, four_lanes: cutlass.Constexpr) -> Float32:
        """``max`` over the threads sharing a staged row: the unfused kernel's ``fmax`` butterflies, lane offsets 1 then 2."""
        value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=1))
        if const_expr(four_lanes):
            value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=2))
        return value

    @cute.jit
    def _cute_glu_row_scale_word(rSc, blocks_per_lane: cutlass.Constexpr, four_lanes: cutlass.Constexpr) -> Uint32:
        """Lane 0's 4-byte scale word of a staged row from the E4M3 block scales its two or four threads hold.

        A lane's bytes start at byte ``blocks_per_lane`` times its index in the row, and each butterfly folds in the
        lanes ``2 ** step`` away, the unfused kernel's own pair of ``shfl.bfly`` steps.
        """
        word = Uint32(0)
        for i in cutlass.range_constexpr(blocks_per_lane):
            word = word | (rSc[i] << Uint32(8 * i))
        neighbor = cute.arch.shuffle_sync_bfly(word, offset=1)
        word = word | (neighbor << Uint32(8 * blocks_per_lane))
        if const_expr(four_lanes):
            neighbor = cute.arch.shuffle_sync_bfly(word, offset=2)
            word = word | (neighbor << Uint32(16 * blocks_per_lane))
        return word

    class _GemmGluFwdRaggedTailSm120(_RaggedTailMmaMixin, GemmSm120):
        """NVFP4 ``gate_up`` GEMM whose epilogue runs SoftcappedSwiGLU -> NVFP4 on the tile it just produced.

        B loads in the 64-column-interleaved order, so a 128-wide tile holds each GLU unit's gate and up value in
        one thread's registers. The accumulators round to BF16 in registers and meet through a 64 x 128 SMEM tile,
        whose rows the epilogue's threads share: each thread takes whole 16-unit blocks and runs the unfused kernel's
        arithmetic unchanged, and a row's block-64 FP8 maxima and its scale word cross threads by the unfused
        kernel's own butterflies.
        """

        # QuACK's `_setup_attributes` reads `type(self)._epi_ops` with no default. This epilogue composes no QuACK op
        # and carries its tensors in `EpilogueArguments`.
        _epi_ops = ()

        def __init__(
            self,
            acc_dtype,
            a_dtype,
            tile_shape_mnk,
            cluster_shape_mnk,
            *,
            k_dim: int,
            use_46: bool,
            scale_mode: int,
            save_fp8_gu: bool,
            use_hw_tanh: bool,
            save_bf16_gu: bool,
            **kwargs,
        ):
            super().__init__(acc_dtype, a_dtype, tile_shape_mnk, cluster_shape_mnk, **kwargs)
            if tile_shape_mnk[:2] != (128, 128) or k_dim % 128 != 0:
                raise ValueError(
                    f"_GemmGluFwdRaggedTailSm120 needs a 128x128 tile and an intermediate width that is a multiple "
                    f"of 128, got tile {tile_shape_mnk[:2]} and width {k_dim}"
                )
            self.k_dim = k_dim
            self.n_blk = k_dim // 16
            self.rk = k_dim // 64
            self.use_46 = use_46
            self.scale_mode = scale_mode
            self.save_fp8_gu = save_fp8_gu
            self.use_hw_tanh = use_hw_tanh
            self.save_bf16_gu = save_bf16_gu

        @mlir_namedtuple
        class EpilogueArguments(NamedTuple):
            gate_cap: Float32 = Float32(0.0)
            up_cap: Float32 = Float32(0.0)
            alpha: Float32 | cute.Tensor | None = None
            mGRatio: cute.Tensor | None = None
            mPtsOut: cute.Tensor | None = None
            mQOut: cute.Tensor | None = None
            mSFOut: cute.Tensor | None = None
            mGuF8: cute.Tensor | None = None
            mGuScF16: cute.Tensor | None = None
            mGuBf16: cute.Tensor | None = None

        def epi_to_underlying_arguments(self, args, *, loc=None, ip=None):
            return args

        @staticmethod
        def epi_smem_bytes(args, cta_tile_shape_mnk, epi_tile, warp_shape_mnk=None):
            return _QuackEpiSmemBytes(unstaged=4 * _GLU_EPI_STAGE_WORDS)

        def epi_get_smem_struct(self, params):
            @cute.struct
            class GluStage:
                # This module's `from __future__ import annotations` would leave an annotated field a string.
                __annotations__ = {"sGlu": cute.struct.Align[cute.struct.MemRange[Uint32, _GLU_EPI_STAGE_WORDS], 1024]}

            return GluStage

        def epi_get_smem_tensors(self, params, storage):
            return {"sGlu": storage.epi.sGlu.get_tensor(cute.make_layout(_GLU_EPI_STAGE_WORDS))}

        def make_tma_load_atoms_and_tensors(
            self,
            mA,
            mB,
            a_smem_layout,
            b_smem_layout,
            varlen_k,
            a_internal_type=None,
            b_internal_type=None,
            varlen_m_zero_fill=False,
        ):
            return super().make_tma_load_atoms_and_tensors(
                mA,
                _cute_interleave_gate_up_b(mB),
                a_smem_layout,
                b_smem_layout,
                varlen_k,
                a_internal_type=a_internal_type,
                b_internal_type=b_internal_type,
                varlen_m_zero_fill=varlen_m_zero_fill,
            )

        @cute.jit
        def epilogue(
            self,
            params,
            epi_smem_tensors,
            epi_pipeline,
            epi_store_pipeline,
            epi_read_state,
            epi_producer_state,
            epi_tile,
            load_acc_subtile,
            tRS_rD,
            tRS_rC,
            tiled_copy_t2r,
            tiled_copy_r2s,
            tRS_sD,
            tiled_copy_s2r,
            tSR_rC,
            tSR_sC,
            copy_D,
            copy_C,
            tile_coord_mnkl,
            varlen_manager,
            epilogue_barrier,
            tile_scheduler,
            tidx,
            is_tma_warp,
        ):
            """Round the tile to BF16 through SMEM, then every thread of the warp group runs its blocks of the GLU forward."""
            sStage = epi_smem_tensors["sGlu"]
            tile_m, tile_n = self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1]
            batch_idx, coord_m, coord_n = tile_coord_mnkl[3], tile_coord_mnkl[0], tile_coord_mnkl[1]
            m_start = varlen_manager.params.cu_seqlens_m[batch_idx]
            limit_m = min(varlen_manager.len_m(batch_idx) - coord_m * tile_m, tile_m)
            alpha = _quack_utils.load_scalar_or_pointer(params.alpha)
            tDcD = _quack_partition_for_epilogue(
                cute.make_identity_tensor((tile_m, tile_n)), epi_tile, tiled_copy_r2s, tidx, True
            )

            # QuACK runs one 128-thread warp group through each tile's epilogue under pingpong, so two threads share
            # a staged row there and four would without it. Each thread takes whole 16-unit blocks.
            lanes_per_row = self.num_epi_warps * 32 // (tile_m // 2)
            blocks_per_lane = (tile_n // 32) // lanes_per_row
            assert lanes_per_row in (2, 4), f"the GLU epilogue needs 2 or 4 threads per row, got {lanes_per_row}"

            tile_row0 = m_start + coord_m * tile_m
            pts_a = cute.arch.fmax((params.gate_cap * params.up_cap) * Float32(1.0 / (448.0 * 6.0)), Float32(1e-12))
            # The tile that holds output row 0 writes the scale once, whichever expert owns that row.
            if tile_row0 == Int32(0) and coord_n == Int32(0):  # noqa: SIM102
                if tidx == Int32(0):
                    params.mPtsOut[0] = pts_a
            inv_pts_a = _cute_ptx_rcp_full_f32(pts_a)
            inv_gate_cap = _cute_ptx_rcp_full_f32(params.gate_cap)
            inv_up_cap = _cute_ptx_rcp_full_f32(params.up_cap)

            # An accumulator subtile covers 64 rows, one staged half. Both halves round before any GLU work runs: the
            # lower half goes to the staging tile and the upper half waits as BF16 pairs, so no accumulator is live
            # behind that arithmetic.
            assert cute.size(tDcD, mode=[3]) == 2, "the GLU epilogue stages a 128-row tile as two 64-row subtiles"
            pair_count = cute.size(tRS_rD) // 2
            rLate = cute.make_rmem_tensor((cute.size(tDcD, mode=[4]) * pair_count,), Uint32)
            for stage_half in cutlass.range_constexpr(2):
                for epi_n in cutlass.range_constexpr(cute.size(tDcD, mode=[4])):
                    if const_expr(stage_half == 0):
                        load_acc_subtile(tRS_rD, (0, epi_n))
                        tRS_rD.store(tRS_rD.load() * alpha)
                        self._stage_rows(
                            params,
                            sStage,
                            tDcD[None, None, None, 0, epi_n],
                            cute.recast_tensor(tRS_rD.to(BFloat16), Uint32),
                            0,
                            pair_count,
                            tile_row0,
                            limit_m,
                            coord_n,
                            0,
                        )
                        load_acc_subtile(tRS_rD, (1, epi_n))
                        tRS_rD.store(tRS_rD.load() * alpha)
                        rLatePairs = cute.recast_tensor(tRS_rD.to(BFloat16), Uint32)
                        for p in cutlass.range_constexpr(pair_count):
                            rLate[epi_n * pair_count + p] = rLatePairs[p]
                    else:
                        self._stage_rows(
                            params,
                            sStage,
                            tDcD[None, None, None, 1, epi_n],
                            rLate,
                            epi_n * pair_count,
                            pair_count,
                            tile_row0,
                            limit_m,
                            coord_n,
                            1,
                        )
                epilogue_barrier.arrive_and_wait()

                row = tidx // lanes_per_row
                lane = tidx % lanes_per_row
                word_base = lane * Int32(8 * blocks_per_lane)
                m_loc = row + Int32(64 * stage_half)
                row_valid = m_loc < limit_m
                out_row = m_start + coord_m * tile_m + m_loc
                rk = coord_n
                rG = cute.make_rmem_tensor((8,), Uint32)
                rU = cute.make_rmem_tensor((8,), Uint32)
                gmax = Float32(0.0)
                umax = Float32(0.0)
                if const_expr(self.save_fp8_gu):
                    if row_valid:
                        for i in cutlass.range_constexpr(blocks_per_lane):
                            _cute_glu_stage_block(rG, rU, sStage, row, word_base + Int32(8 * i))
                            gmax = cute.arch.fmax(gmax, _cute_glu_fwd_block_absmax(rG))
                            umax = cute.arch.fmax(umax, _cute_glu_fwd_block_absmax(rU))
                    # fmax has no order, so the row's 64-value maxima are the unfused kernel's.
                    gmax = _cute_glu_row_max(gmax, lanes_per_row == 4)
                    umax = _cute_glu_row_max(umax, lanes_per_row == 4)
                rSc = cute.make_rmem_tensor((blocks_per_lane,), Uint32)
                for i in cutlass.range_constexpr(blocks_per_lane):
                    rSc[i] = Uint32(0)
                if row_valid:
                    g_ratio = params.mGRatio[batch_idx]
                    g_sc_f16 = Float16(0.0)
                    u_sc_f16 = Float16(0.0)
                    inv_g_sc = Float32(1.0)
                    inv_u_sc = Float32(1.0)
                    if const_expr(self.save_fp8_gu):
                        g_sc_f16 = Float16(cute.arch.fmax(gmax * Float32(1.0 / 448.0), Float32(6.103515625e-5)))
                        inv_g_sc = _cute_ptx_rcp_full_f32(Float32(g_sc_f16))
                        u_sc_f16 = Float16(cute.arch.fmax(umax * Float32(1.0 / 448.0), Float32(6.103515625e-5)))
                        inv_u_sc = _cute_ptx_rcp_full_f32(Float32(u_sc_f16))
                        if lane == Int32(0):
                            params.mGuScF16[out_row, rk] = g_sc_f16
                            params.mGuScF16[out_row, Int32(self.rk) + rk] = u_sc_f16

                    for i in cutlass.range_constexpr(blocks_per_lane):
                        _cute_glu_stage_block(rG, rU, sStage, row, word_base + Int32(8 * i))
                        blk = coord_n * Int32(4) + lane * Int32(blocks_per_lane) + Int32(i)
                        (
                            q_out_lo,
                            q_out_hi,
                            sc_out_u8,
                            gf0,
                            gf1,
                            gf2,
                            gf3,
                            uf0,
                            uf1,
                            uf2,
                            uf3,
                        ) = _cute_glu_fwd_block(
                            rG,
                            rU,
                            inv_pts_a,
                            inv_gate_cap,
                            inv_up_cap,
                            params.gate_cap,
                            params.up_cap,
                            g_ratio,
                            inv_g_sc,
                            inv_u_sc,
                            True,
                            self.use_46,
                            self.scale_mode,
                            self.use_hw_tanh,
                            self.save_fp8_gu,
                        )
                        rQOut = cute.make_rmem_tensor((2,), Uint32)
                        rQOut[0] = q_out_lo
                        rQOut[1] = q_out_hi
                        cute.local_tile(params.mQOut[out_row, None], (2,), (blk,)).store(rQOut.load())

                        if const_expr(self.save_fp8_gu):
                            f8_row_u32 = Int64(out_row) * Int64(self.k_dim // 2)
                            _cute_ptx_st_v4_u32_cs(
                                params.mGuF8.iterator + f8_row_u32 + Int64(blk * Int32(4)),
                                gf0,
                                gf1,
                                gf2,
                                gf3,
                            )
                            _cute_ptx_st_v4_u32_cs(
                                params.mGuF8.iterator + f8_row_u32 + Int64((Int32(self.n_blk) + blk) * Int32(4)),
                                uf0,
                                uf1,
                                uf2,
                                uf3,
                            )
                        rSc[i] = sc_out_u8
                # A row's threads share ``row_valid``, so its lanes hold this row's scales or zeros together.
                sf_u32 = _cute_glu_row_scale_word(rSc, blocks_per_lane, lanes_per_row == 4)
                if row_valid and lane == Int32(0):
                    r_local = out_row - m_start
                    rm_idx = (m_start >> Int32(7)) + batch_idx + (r_local >> Int32(7))
                    r4 = (r_local >> Int32(5)) & Int32(3)
                    r32 = r_local & Int32(31)
                    params.mSFOut[(rm_idx * Int32(self.rk) + rk) * Int32(128) + r32 * Int32(4) + r4] = sf_u32
                if const_expr(stage_half == 0):
                    epilogue_barrier.arrive_and_wait()

            # The next tile's first pass overwrites the staging tile, so every thread stops reading it first.
            epilogue_barrier.arrive_and_wait()
            return epi_read_state, epi_producer_state

        @cute.jit
        def _stage_rows(
            self,
            params,
            sStage,
            tDcD_cur,
            pairs,
            first: cutlass.Constexpr,
            count: cutlass.Constexpr,
            tile_row0,
            limit_m,
            coord_n,
            stage_half: cutlass.Constexpr,
        ):
            """Stage one 64-row accumulator subtile from BF16 ``pairs`` (word ``first`` onward) and save it as BF16 ``gate_up``.

            ``stage_half`` is the half of the tile the subtile holds, so ``row`` less ``64 * stage_half`` is its staged row.
            """
            for p in cutlass.range_constexpr(count):
                coord = tDcD_cur[2 * p]
                row, col = coord[0], coord[1]
                sStage[_glu_stage_word(row - Int32(64 * stage_half), col >> 1)] = pairs[first + p]
                # ``unit`` maps a staged column back to the gate/up layout.
                if const_expr(self.save_bf16_gu):
                    unit = coord_n * 64 + (col & 63) + (col >> 6) * self.k_dim
                    if row < limit_m:
                        params.mGuBf16[tile_row0 + row, unit >> 1] = pairs[first + p]


def _get_or_compile_glu_fwd_ragged_tail_nvfp4_sm120(
    k_dim: int,
    use_46: bool,
    scale_mode: int,
    save_fp8_gu: bool,
    use_hw_tanh: bool,
    save_bf16_gu: bool,
    is_dynamic_persistent: bool,
):
    """Compile and cache ``_GemmGluFwdRaggedTailSm120`` once (safe against stream capture), or ``None``."""
    if not _HAS_QUACK_SM120_EPI or not _HAS_QUACK_SM120_GLU_EPI:
        return None
    key = (k_dim, use_46, scale_mode, save_fp8_gu, use_hw_tanh, save_bf16_gu, is_dynamic_persistent)
    cached = _w4a4_glu_fwd_ragged_cache.get(key)
    if cached is not None:
        return cached if cached is not False else None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None

    def _compile():
        mA, mB, _, _, m, _n, _k, l_dim = _quack_make_fake_gemm_tensors(
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            None,
            None,
            "k",
            "k",
            "n",
            None,
            varlen_m=True,
            varlen_k=False,
            gather_A=False,
            batched=True,
            b_kn=False,
        )
        rows_sym = cute.sym_int()
        epi_args = _GemmGluFwdRaggedTailSm120.EpilogueArguments(
            gate_cap=Float32(4.0),
            up_cap=Float32(25.0),
            alpha=make_ptr(Float32, 0, cute.AddressSpace.gmem, assumed_align=4),
            mGRatio=_quack_fake_tensor(Float32, (l_dim,), 1),
            mPtsOut=_quack_fake_tensor(Float32, (1,), 1),
            mQOut=_quack_fake_tensor(Uint32, (m, k_dim // 8), 4, leading_dim=1),
            mSFOut=_quack_fake_tensor(Uint32, (cute.sym_int(),), 4),
            mGuF8=_quack_fake_tensor(Uint32, (rows_sym, k_dim // 2), 4, leading_dim=1) if save_fp8_gu else None,
            mGuScF16=_quack_fake_tensor(Float16, (rows_sym, k_dim // 32), 2, leading_dim=1) if save_fp8_gu else None,
            mGuBf16=_quack_fake_tensor(Uint32, (m, k_dim), 4, leading_dim=1) if save_bf16_gu else None,
        )
        sched_args = _quack_make_fake_scheduler_args(False, False, l_dim, has_ag=False)
        varlen_args = _quack_make_fake_varlen_args(True, False, False, m)
        mSFA = _quack_make_fake_sf_tensor(cutlass.Float8E4M3FN, 1)
        mSFB = _quack_make_fake_sf_tensor(cutlass.Float8E4M3FN, l_dim)
        return _quack_compile_gemm_kernel(
            functools.partial(
                _GemmGluFwdRaggedTailSm120,
                k_dim=k_dim,
                use_46=use_46,
                scale_mode=scale_mode,
                save_fp8_gu=save_fp8_gu,
                use_hw_tanh=use_hw_tanh,
                save_bf16_gu=save_bf16_gu,
            ),
            cutlass.Float4E2M1FN,
            (128, 128),
            (1, 1, 1),
            True,
            True,
            False,
            is_dynamic_persistent,
            (12, 0),
            mA,
            mB,
            None,
            None,
            epi_args,
            sched_args,
            varlen_args,
            post_init=_sm120_zero_spill_reg_post_init,
            mSFA=mSFA,
            mSFB=mSFB,
            sf_vec_size=16,
        )

    try:
        compiled = load_or_compile_cute_dsl("sm120_w4a4_glu_fwd_ragged_tail", key, _quack_source_paths(), _compile)
    except Exception as exc:
        _w4a4_glu_fwd_ragged_cache[key] = False
        warn_once(
            logger,
            _glu_epi_compile_failures,
            key,
            "HALO_MOE_FUSED_GLU_FWD_EPILOGUE is on (the default) but the fused GLU epilogue GEMM did not compile "
            "(%s: %s); the unfused gate/up GEMM and GLU kernel run instead.",
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        return None
    _w4a4_glu_fwd_ragged_cache[key] = compiled
    return compiled


def get_or_build_w4a4_glu_interleaved_fwd_cache(bank) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(sfb_interleaved, g_max, g_ratio)`` for an NVFP4 ``gate_up_proj`` bank in the GLU epilogue's row order."""
    key = id(bank.data)
    cached = _w4a4_glu_interleaved_fwd_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    assert _quack_pack_scale_2d_to_blocked_contig is not None

    with torch.no_grad():
        rows = torch.tensor(
            [_glu_interleave_source_row(bank.out_features, row) for row in range(bank.out_features)],
            device=bank.scales.device,
        )
        sfb_interleaved = _quack_pack_scale_2d_to_blocked_contig(bank.scales.view(torch.uint8)[:, rows, :]).view(
            torch.float8_e4m3fn
        )
        g_f32 = bank.global_scale.float().contiguous()
        g_max = g_f32.max().clamp(min=1e-12).reshape(1).contiguous()
        g_ratio = (g_f32 / g_max).contiguous()
    entry = (sfb_interleaved, g_max, g_ratio)
    _w4a4_glu_interleaved_fwd_cache[key] = entry
    weakref.finalize(bank.data, _w4a4_glu_interleaved_fwd_cache.pop, key, None)
    return entry


@torch.library.custom_op("halo::sm120_w4a4_gemm_glu_fwd", mutates_args=())
def _sm120_w4a4_gemm_glu_fwd_op(
    mat_a: torch.Tensor,
    a_idx: torch.Tensor,
    w_data: torch.Tensor,
    sfb_interleaved: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    glu_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert _quack_gemm is not None and _QUACK_NVFP4 is not None
    NVFP4 = _QUACK_NVFP4

    num_experts, out_features, half_k = w_data.shape
    in_features = half_k * 2
    k_dim = out_features // 2
    total_m = a_idx.shape[0]
    save_fp8 = save_mode == _GLU_SAVE_FP8
    device = mat_a.device
    gate_up = torch.empty(
        (total_m if save_mode == _GLU_SAVE_BF16 else 0, out_features), dtype=torch.bfloat16, device=device
    )
    gu_f8 = torch.empty((total_m if save_fp8 else 0, out_features), dtype=torch.float8_e4m3fn, device=device)
    gu_sc = torch.empty((total_m if save_fp8 else 0, k_dim // 32), dtype=torch.float16, device=device)
    qa_u8 = torch.empty((total_m, k_dim // 2), dtype=torch.uint8, device=device)
    pts_a = torch.empty((1,), dtype=torch.float32, device=device)
    sfa_blocked = torch.zeros(
        (1, (total_m + num_experts * 128) // 128, k_dim // 64, 32, 4, 4), dtype=torch.float8_e4m3fn, device=device
    )
    if total_m == 0:
        return qa_u8, sfa_blocked, pts_a, gate_up, gu_f8, gu_sc

    mat_a_c = mat_a.contiguous()
    a_idx_c = a_idx.contiguous()
    offs_c = offs.to(torch.int32).contiguous()
    cu_seqlens_m = F.pad(offs_c, (1, 0))
    dev_idx = mat_a.device.index if mat_a.device.index is not None else torch.cuda.current_device()
    _, _, num_sms = _device_sm_info(dev_idx)
    num_progs = num_sms * 4
    use_46 = _four_over_six_enabled()
    scale_mode = _fwd_scale_mode()

    amax_i32 = _launch_absmax_i32(mat_a_c, num_sms)
    alpha_gu = torch.empty((1,), dtype=torch.float32, device=device)
    qa_gu_u8 = torch.empty((total_m, half_k), dtype=torch.uint8, device=device)
    sfa_gu_blocked = torch.zeros(
        (1, (total_m + num_experts * 128) // 128, in_features // 64, 32, 4, 4),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    if _sonicmoe_epilogue_enabled() and total_m >= _SONICMOE_SERIALIZE_ONCE_MIN_M and total_m > mat_a_c.shape[0]:
        n_tokens = mat_a_c.shape[0]
        q_tok = torch.empty((n_tokens, half_k), dtype=torch.uint8, device=device)
        sc_tok = torch.empty((n_tokens, in_features // 16), dtype=torch.float32, device=device)
        _quantize_tokens_nvfp4_fwd_kernel[(triton.cdiv(n_tokens, 32), in_features // 64)](
            mat_a_c,
            amax_i32,
            alpha_gu,
            q_tok,
            sc_tok,
            n_tokens,
            K=in_features,
            USE_46=use_46,
            USE_RHT=False,
            SCALE_MODE=scale_mode,
            num_warps=4,
            num_stages=2,
        )
        _launch_gather_nvfp4_varlen_blocked(
            q_tok,
            sc_tok,
            a_idx_c,
            g_ratio,
            qa_gu_u8,
            sfa_gu_blocked,
            offs_c,
            offs_c,
            k_dim=in_features,
            num_experts=num_experts,
            num_progs=num_progs,
            use_g_ratio=True,
            use_sf_sr=False,
        )
    else:
        _quantize_varlen_nvfp4_kernel[(num_progs,)](
            mat_a_c,
            a_idx_c,
            g_ratio,
            amax_i32,
            alpha_gu,
            qa_gu_u8,
            sfa_gu_blocked,
            offs_c,
            offs_c,
            K=in_features,
            NUM_EXPERTS=num_experts,
            NUM_PROGS=num_progs,
            USE_A_IDX=True,
            USE_G_RATIO=True,
            USE_SR=False,
            USE_46=use_46,
            USE_RHT=False,
            USE_MS_EDEN=False,
            SCALE_MODE=scale_mode,
            SF_PAD=0,
            num_warps=8,
            num_stages=2,
        )

    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    compiled = _get_or_compile_glu_fwd_ragged_tail_nvfp4_sm120(
        k_dim,
        use_46,
        scale_mode,
        save_fp8,
        total_m >= _GLU_FWD_HW_TANH_MIN_M,
        save_mode == _GLU_SAVE_BF16,
        is_dynamic,
    )
    assert compiled is not None, "the fused GLU epilogue GEMM did not compile; its warning holds the traceback"
    swizzle = env_int("HALO_SM120_NVFP4_SWIZZLE", 1)
    scheduler_args = _quack_make_scheduler_args(_quack_get_max_active_clusters(1), swizzle, None, None, None)
    varlen_args = _quack_make_varlen_args(cu_seqlens_m, None, None)
    epi_args = _GemmGluFwdRaggedTailSm120.EpilogueArguments(
        gate_cap=Float32(gate_cap),
        up_cap=Float32(up_cap),
        alpha=_quack_scalar_arg((alpha_gu * g_max).reshape(1), 2, Float32),
        mGRatio=glu_g_ratio,
        mPtsOut=pts_a,
        mQOut=qa_u8.view(torch.uint32),
        mSFOut=sfa_blocked.view(torch.uint8).view(torch.uint32).reshape(-1),
        mGuF8=gu_f8.view(torch.uint8).view(torch.uint32) if save_fp8 else None,
        mGuScF16=gu_sc if save_fp8 else None,
        mGuBf16=gate_up.view(torch.uint32) if save_mode == _GLU_SAVE_BF16 else None,
    )
    compiled(
        qa_gu_u8.view(NVFP4.qdata_dtype),
        w_data.view(NVFP4.qdata_dtype),
        None,
        None,
        epi_args,
        scheduler_args,
        varlen_args,
        sfa_gu_blocked,
        sfb_interleaved,
    )
    return qa_u8, sfa_blocked, pts_a, gate_up, gu_f8, gu_sc


@_sm120_w4a4_gemm_glu_fwd_op.register_fake
def _sm120_w4a4_gemm_glu_fwd_fake(
    mat_a: torch.Tensor,
    a_idx: torch.Tensor,
    w_data: torch.Tensor,
    sfb_interleaved: torch.Tensor,
    g_max: torch.Tensor,
    g_ratio: torch.Tensor,
    glu_g_ratio: torch.Tensor,
    offs: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    save_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_experts, out_features, _ = w_data.shape
    total_m = a_idx.shape[0]
    k_dim = out_features // 2
    padded_rm = (total_m + num_experts * 128) // 128
    device = mat_a.device
    return (
        torch.empty((total_m, k_dim // 2), dtype=torch.uint8, device=device),
        torch.empty((1, padded_rm, k_dim // 64, 32, 4, 4), dtype=torch.float8_e4m3fn, device=device),
        torch.empty((1,), dtype=torch.float32, device=device),
        torch.empty(
            (total_m if save_mode == _GLU_SAVE_BF16 else 0, out_features), dtype=torch.bfloat16, device=device
        ),
        torch.empty(
            (total_m if save_mode == _GLU_SAVE_FP8 else 0, out_features), dtype=torch.float8_e4m3fn, device=device
        ),
        torch.empty((total_m if save_mode == _GLU_SAVE_FP8 else 0, k_dim // 32), dtype=torch.float16, device=device),
    )


def supports_sm120_moe_gemm_glu_fwd(
    tokens: torch.Tensor,
    a_idx: torch.Tensor,
    offs: torch.Tensor,
    gate_up_bank,
    down_bank,
) -> bool:
    """Whether the gate/up GEMM folds its SoftcappedSwiGLU -> NVFP4 forward into the SM120 epilogue for these inputs."""
    if not moe_fused_glu_fwd_epilogue_enabled() or not _HAS_QUACK_SM120_EPI or not _HAS_QUACK_SM120_GLU_EPI:
        return False
    if a_idx is None or _rht_mode() != "off" or gate_up_bank.quant_format != "nvfp4":
        return False
    if gate_up_bank.global_scale is None or down_bank.global_scale is None:
        return False
    out_features, in_features = gate_up_bank.out_features, gate_up_bank.in_features
    total_m = a_idx.shape[0]
    if not moe_ragged_tail_tile_enabled(total_m) or _is_boundary_exact_bank(gate_up_bank.data):
        return False
    if supports_sm120_nvfp4_to_w8a8_fwd(
        tokens, offs, "nvfp4", out_features, in_features, has_a_idx=True, total_m=total_m
    ):
        return False
    if not supports_sm120_w4a4_fwd(tokens, offs, "nvfp4", out_features, in_features, has_a_idx=True):
        return False
    mid_probe = torch.empty((0, out_features), dtype=tokens.dtype, device=tokens.device)
    return supports_sm120_sonicmoe_glu_down_fwd(
        mid_probe, offs, down_bank.quant_format, down_bank.data, down_bank.global_scale
    )


def sm120_sonicmoe_gemm_glu_down_fwd(
    tokens: torch.Tensor,
    a_idx: torch.Tensor,
    offs: torch.Tensor,
    gate_up_bank,
    down_bank,
    gate_cap: float,
    up_cap: float,
    *,
    save_fp8_gu: bool,
    save_bf16_gu: bool,
    scatter_tok_idx: torch.Tensor | None = None,
    scatter_row_weights: torch.Tensor | None = None,
    scatter_n_tokens: int = 0,
) -> (
    tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
    | None
):
    """Gate/up GEMM with its GLU forward epilogue, then ``down_proj``; ``None`` when a cache or kernel is unavailable.

    Collective, returns ``(gate_up, out, expert_out, gu_f8, gu_sc)``: ``gate_up`` only under ``save_bf16_gu``,
    ``gu_f8``/``gu_sc`` only under ``save_fp8_gu``, ``out`` for a scatter ``down_proj`` and ``expert_out`` otherwise.
    """
    assert _HAS_QUACK_SM120_EPI and _HAS_QUACK_SM120_GLU_EPI and _QUACK_NVFP4 is not None
    if save_fp8_gu and save_bf16_gu:
        raise ValueError("sm120_sonicmoe_gemm_glu_down_fwd saves gate_up as FP8 or as BF16, not both")
    NVFP4 = _QUACK_NVFP4
    total_m = a_idx.shape[0]
    save_mode = _GLU_SAVE_FP8 if save_fp8_gu else _GLU_SAVE_BF16 if save_bf16_gu else _GLU_SAVE_NONE
    save_fp8 = save_fp8_gu
    cached_gu = get_or_build_w4a4_glu_interleaved_fwd_cache(gate_up_bank)
    cached_down = get_or_build_w4a4_fwd_cache(down_bank.data, down_bank.scales, down_bank.global_scale)
    if cached_gu is None or cached_down is None:
        return None
    sfb_gu, g_max_gu, g_ratio_gu = cached_gu
    sfb_down, g_max_down, g_ratio_down = cached_down
    is_dynamic = env_flag("HALO_SM120_NVFP4_DYNAMIC_PERSISTENT", True)
    use_46, scale_mode = _four_over_six_enabled(), _fwd_scale_mode()
    if (
        _get_or_compile_glu_fwd_ragged_tail_nvfp4_sm120(
            down_bank.in_features,
            use_46,
            scale_mode,
            save_fp8,
            total_m >= _GLU_FWD_HW_TANH_MIN_M,
            save_mode == _GLU_SAVE_BF16,
            is_dynamic,
        )
        is None
    ):
        return None
    use_scatter = (
        scatter_tok_idx is not None and _get_or_compile_scatter_bf16_nvfp4_sm120(True, total_m, is_dynamic) is not None
    )
    qa_u8, sfa_blocked, pts_a, gate_up, gu_f8, gu_sc = torch.ops.halo.sm120_w4a4_gemm_glu_fwd(
        tokens,
        a_idx,
        gate_up_bank.data,
        sfb_gu,
        g_max_gu,
        g_ratio_gu,
        g_ratio_down,
        offs,
        float(gate_cap),
        float(up_cap),
        save_mode,
    )
    cu_seqlens_m = F.pad(offs.to(torch.int32).contiguous(), (1, 0))
    alpha_t = (pts_a * g_max_down).reshape(1)
    if use_scatter:
        out = _run_quack_sm120_nvfp4_scatter_bf16(
            qa_u8,
            down_bank.data,
            sfa_blocked,
            sfb_down,
            alpha_t,
            cu_seqlens_m,
            scatter_tok_idx,
            int(scatter_n_tokens),
            down_bank.out_features,
            row_weights=scatter_row_weights,
        )
        expert_out = None
    else:
        out = None
        expert_out = _quack_sm120_varlen_blockscaled_gemm(
            qa_u8.view(NVFP4.qdata_dtype),
            down_bank.data.view(NVFP4.qdata_dtype),
            sfa_blocked,
            sfb_down,
            cu_seqlens_m,
            bs_format=NVFP4.name,
            out_dtype=torch.bfloat16,
            alpha=alpha_t,
        )
    return (
        gate_up if save_mode == _GLU_SAVE_BF16 else None,
        out,
        expert_out,
        gu_f8 if save_fp8 else None,
        gu_sc if save_fp8 else None,
    )
