"""Persistent single-launch SM120 (Blackwell GB202) grouped GEMM powered by CuTeDSL ``quack.GemmSm120``.

PyTorch's ``F.grouped_mm`` lacks native CUTLASS kernels for ``sm_120`` (PyTorch #160891) and falls back to
a device-to-host sync of ``offs`` plus one ``aten::mm`` launch per expert. This module replaces that fallback
with a single persistent ``GemmSm120`` launch (zero D2H syncs, TMA + warp MMA + CLC dynamic persistence):

- ``varlen_m`` (``2D [total_M, K] @ 3D [E, K, N] -> 2D [total_M, N]``): forward and ``grad_a`` backward,
  supporting both N-major and K-major 3D weights as well as optional ``A_idx`` gather fusion.
- ``varlen_k`` (``2D [M, total_K] @ 2D [total_K, N] -> 3D [E, M, N]``): ``grad_b`` backward when expert
  weights require gradients, guaranteeing exact zeros for empty experts.
- Persistent ``.o`` kernel caching (directed outside ephemeral ``/tmp`` when ``QUACK_CACHE_DIR`` is unset)
  and shape-independent ``_GemmPlan`` caching for minimal Python dispatch overhead and zero runtime autotuning.
- ``torch.library.custom_op`` wrappers with fake-tensor registrations for ``torch.compile`` compatibility.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.nn.functional as F

from halo.hardware import is_sm120_gpu

logger = logging.getLogger(__name__)

# 16-byte pointer and leading-dimension alignment required by TMA / grouped GEMM contracts.
_ALIGNMENT_BYTES = 16
# Mean tokens/expert threshold switching between 64x128 (small/skewed MoE tiles) and 128x128 tiles.
# Matches ``GROUPED_MM_SMALL_TILE_DIM = 128`` so Halo's existing ``_warm_expert_gemm`` warms both binaries.
_SMALL_TILE_MEAN_M = 128

_QUACK_INITIALIZED = False
_QUACK_AVAILABLE = False
_quack_gemm_dispatch = None
_quack_run_gemm_plan = None

# Cache per-CUDA-device SM120 check (fast path; avoids repeated driver queries in hot loops).
_SM120_DEVICE_CACHE: dict[int, bool] = {}

# Shape-independent launch plan cache:
# key = (mode, a_dtype, b_dtype, a_major_flag, b_major_flag, gather_a, tile_m, tile_n, pingpong, dev_idx)
# where mode 0 = varlen_m, mode 1 = varlen_k.
_VARLEN_PLAN_CACHE: dict[tuple, object] = {}


def _enabled_by_env() -> bool:
    val = os.environ.get("HALO_SM120_GROUPED_MM")
    if val is None:
        return True
    return val.strip().lower() not in ("0", "false", "no", "off")


def _configure_quack_cache_dir() -> None:
    """Point ``quack.cache`` at a persistent directory when ``QUACK_CACHE_DIR`` is unset.

    Containerized runners often mount ``/tmp`` as an ephemeral tmpfs; keeping ``.o`` binaries next to
    ``XDG_CACHE_HOME`` / ``TRITON_CACHE_DIR`` / ``$HOME/.cache`` cuts repeat-launch load time from ~1s to ~1ms.
    """
    if os.environ.get("QUACK_CACHE_DIR"):
        return
    xdg = os.environ.get("XDG_CACHE_HOME")
    triton_cache = os.environ.get("TRITON_CACHE_DIR")
    if xdg:
        cache_dir = os.path.join(xdg, "quack_cache")
    elif triton_cache:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(triton_cache)), "quack_cache")
    else:
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "quack_cache")
    os.environ["QUACK_CACHE_DIR"] = cache_dir


def _init_quack() -> bool:
    global _QUACK_INITIALIZED, _QUACK_AVAILABLE
    global _quack_gemm_dispatch, _quack_run_gemm_plan
    if _QUACK_INITIALIZED:
        return _QUACK_AVAILABLE
    _QUACK_INITIALIZED = True
    try:
        _configure_quack_cache_dir()
        import quack.cache as quack_cache
        from quack.gemm import gemm as quack_gemm_dispatch
        from quack.gemm import run_gemm_plan as quack_run_gemm_plan

        if not quack_cache.CACHE_DIR and os.environ.get("QUACK_CACHE_DIR"):
            quack_cache.CACHE_DIR = os.environ["QUACK_CACHE_DIR"]
        _quack_gemm_dispatch = quack_gemm_dispatch
        _quack_run_gemm_plan = quack_run_gemm_plan
        _QUACK_AVAILABLE = True
    except Exception:
        logger.debug("quack SM120 grouped GEMM unavailable; falling back to F.grouped_mm", exc_info=True)
        _QUACK_AVAILABLE = False
    return _QUACK_AVAILABLE


def _is_sm120_device(device: torch.device) -> bool:
    idx = device.index
    if idx is None:
        return is_sm120_gpu(device)
    cached = _SM120_DEVICE_CACHE.get(idx)
    if cached is None:
        cached = is_sm120_gpu(device)
        _SM120_DEVICE_CACHE[idx] = cached
    return cached


def _is_plain_tensor(t: torch.Tensor, *, compiling: bool) -> bool:
    if compiling:
        return isinstance(t, torch.Tensor)
    return type(t) in (torch.Tensor, torch.nn.Parameter)


def _check_16b_ptr(t: torch.Tensor, *, compiling: bool) -> bool:
    if compiling:
        return True
    return t.data_ptr() % _ALIGNMENT_BYTES == 0


def _aligned_2d_k_major(t: torch.Tensor, *, compiling: bool) -> bool:
    """2D tensor with contiguous trailing dim and 16-byte aligned row stride and pointer."""
    align = _ALIGNMENT_BYTES // t.element_size()
    return (
        t.stride(1) == 1
        and t.stride(0) >= max(t.size(1), 1)
        and t.stride(0) % align == 0
        and t.size(1) % align == 0
        and _check_16b_ptr(t, compiling=compiling)
    )


def _aligned_2d_m_major(t: torch.Tensor, *, compiling: bool) -> bool:
    """2D tensor with contiguous leading dim (dim 0) and 16-byte aligned col stride and pointer."""
    align = _ALIGNMENT_BYTES // t.element_size()
    return (
        t.stride(0) == 1
        and t.stride(1) >= max(t.size(0), 1)
        and t.stride(1) % align == 0
        and t.size(0) % align == 0
        and _check_16b_ptr(t, compiling=compiling)
    )


def _aligned_3d_matrix(t: torch.Tensor, *, compiling: bool) -> bool:
    """3D ``[E, K, N]`` weight tensor with either K-major or N-major inner layout, 16-byte aligned."""
    align = _ALIGNMENT_BYTES // t.element_size()
    e, k, n = t.shape
    se, sk, sn = t.stride()
    if k % align != 0 or n % align != 0:
        return False
    if e > 1 and se % align != 0:
        return False
    inner_ok = (sn == 1 and sk >= max(n, 1) and sk % align == 0) or (
        sk == 1 and sn >= max(k, 1) and sn % align == 0
    )
    return inner_ok and _check_16b_ptr(t, compiling=compiling)


def can_use_sm120_varlen_m(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: Optional[torch.Tensor],
    a_idx: Optional[torch.Tensor] = None,
) -> bool:
    """Whether ``2D [total_M, K] @ 3D [E, K, N]`` can execute on SM120 ``GemmSm120``."""
    if not _enabled_by_env():
        return False
    if offs is None or not a.is_cuda:
        return False
    if a.ndim != 2 or b.ndim != 3 or offs.ndim != 1:
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or offs.dtype != torch.int32:
        return False
    if a.device != b.device or a.device != offs.device:
        return False
    if not _is_sm120_device(a.device):
        return False
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return False
    compiling = torch.compiler.is_compiling()
    tensors = (a, b, offs) if a_idx is None else (a, b, offs, a_idx)
    if not all(_is_plain_tensor(t, compiling=compiling) for t in tensors):
        return False
    if not all(t.layout == torch.strided for t in tensors):
        return False
    if any(t.is_neg() for t in tensors):
        return False
    if not offs.is_contiguous() or offs.size(0) != b.size(0) or b.size(0) <= 0:
        return False
    if a.size(1) != b.size(1) or a.size(1) <= 0 or b.size(2) <= 0:
        return False
    if a_idx is not None:
        if a_idx.ndim != 1 or a_idx.dtype != torch.int32 or not a_idx.is_contiguous() or a_idx.device != a.device:
            return False
    if not (_aligned_2d_k_major(a, compiling=compiling) and _aligned_3d_matrix(b, compiling=compiling)):
        return False
    return _init_quack()


def can_use_sm120_varlen_k(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: Optional[torch.Tensor],
) -> bool:
    """Whether ``2D [M, total_K] @ 2D [total_K, N] -> 3D [E, M, N]`` can execute on SM120 ``GemmSm120``."""
    if not _enabled_by_env():
        return False
    if offs is None or not a.is_cuda:
        return False
    if a.ndim != 2 or b.ndim != 2 or offs.ndim != 1:
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or offs.dtype != torch.int32:
        return False
    if a.device != b.device or a.device != offs.device:
        return False
    if not _is_sm120_device(a.device):
        return False
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return False
    compiling = torch.compiler.is_compiling()
    tensors = (a, b, offs)
    if not all(_is_plain_tensor(t, compiling=compiling) for t in tensors):
        return False
    if not all(t.layout == torch.strided for t in tensors):
        return False
    if any(t.is_neg() for t in tensors):
        return False
    if not offs.is_contiguous() or offs.size(0) <= 0:
        return False
    if a.size(1) != b.size(0) or a.size(0) <= 0 or b.size(1) <= 0:
        return False
    if not (_aligned_2d_m_major(a, compiling=compiling) and _aligned_2d_k_major(b, compiling=compiling)):
        return False
    return _init_quack()


def offs_to_cu_seqlens(offs: torch.Tensor) -> torch.Tensor:
    """Convert cumulative end offsets ``[E]`` to ``[E + 1]`` ``cu_seqlens`` with leading 0 (zero D2H syncs)."""
    return F.pad(offs, (1, 0))


def _select_varlen_m_tile(total_m: int, num_experts: int) -> tuple[int, int, bool]:
    """Choose SM120 ``(tile_m, tile_n, pingpong)`` without runtime autotuning.

    - Small/skewed MoE batches (mean tokens/expert <= 128, e.g. 1024x1..2048x1): ``(64, 128)`` pingpong
      halves wasted M-tile work on small active experts while preserving 128-wide TMA weight loads.
    - Large MoE batches (mean tokens/expert > 128, e.g. 4096x1..16384x1 / max-batch): ``(128, 128)`` pingpong
      saturates Blackwell Tensor Cores (~180+ TFLOPS).
    """
    if total_m <= _SMALL_TILE_MEAN_M * num_experts:
        return 64, 128, True
    return 128, 128, True


def _run_quack_varlen_m(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    total_m = a_idx.size(0) if a_idx is not None else a.size(0)
    num_experts = b.size(0)
    n = b.size(2)
    out = torch.empty((total_m, n), dtype=a.dtype, device=a.device)
    if total_m == 0:
        return out

    tile_m, tile_n, pingpong = _select_varlen_m_tile(total_m, num_experts)
    b_nk = b.mT  # [E, N, K] view (zero-copy)
    key = (
        0,
        a.dtype,
        b.dtype,
        a.stride(-1) == 1,
        b_nk.stride(-1) == 1,
        a_idx is not None,
        tile_m,
        tile_n,
        pingpong,
        a.device.index,
    )
    plan = _VARLEN_PLAN_CACHE.get(key)
    if plan is not None:
        _quack_run_gemm_plan(plan, a, b_nk, out, None, cu_seqlens_m=cu_seqlens_m, A_idx=a_idx)
        return out

    plan = _quack_gemm_dispatch(
        a,
        b_nk,
        out,
        None,
        None,
        tile_m,
        tile_n,
        1,
        1,
        1,
        pingpong=pingpong,
        persistent=True,
        is_dynamic_persistent=True,
        max_swizzle_size=8,
        cu_seqlens_m=cu_seqlens_m,
        A_idx=a_idx,
        b_kn=False,
    )
    _VARLEN_PLAN_CACHE[key] = plan
    return out


def _run_quack_varlen_k(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
) -> torch.Tensor:
    num_experts = cu_seqlens_k.size(0) - 1
    m, total_k = a.shape
    n = b.size(1)
    if total_k == 0:
        return torch.zeros((num_experts, m, n), dtype=a.dtype, device=a.device)

    out = torch.empty((num_experts, m, n), dtype=a.dtype, device=a.device)
    tile_m, tile_n, pingpong = 128, 128, True
    b_nk = b.mT  # [N, total_K] view, N-major (stride(0) == 1)
    key = (
        1,
        a.dtype,
        b.dtype,
        a.stride(-2) == 1,
        b_nk.stride(-2) == 1,
        False,
        tile_m,
        tile_n,
        pingpong,
        a.device.index,
    )
    plan = _VARLEN_PLAN_CACHE.get(key)
    if plan is not None:
        _quack_run_gemm_plan(plan, a, b_nk, out, None, cu_seqlens_k=cu_seqlens_k)
        return out

    plan = _quack_gemm_dispatch(
        a,
        b_nk,
        out,
        None,
        None,
        tile_m,
        tile_n,
        1,
        1,
        1,
        pingpong=pingpong,
        persistent=True,
        is_dynamic_persistent=True,
        max_swizzle_size=8,
        cu_seqlens_k=cu_seqlens_k,
        b_kn=False,
    )
    _VARLEN_PLAN_CACHE[key] = plan
    return out


@torch.library.custom_op("halo::sm120_grouped_mm_varlen_m", mutates_args=(), device_types="cuda")
def _sm120_grouped_mm_varlen_m_op(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _run_quack_varlen_m(a, b, cu_seqlens_m, a_idx)


@_sm120_grouped_mm_varlen_m_op.register_fake
def _sm120_grouped_mm_varlen_m_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    a_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    total_m = a_idx.size(0) if a_idx is not None else a.size(0)
    return a.new_empty((total_m, b.size(2)))


@torch.library.custom_op("halo::sm120_grouped_mm_varlen_k", mutates_args=(), device_types="cuda")
def _sm120_grouped_mm_varlen_k_op(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
) -> torch.Tensor:
    return _run_quack_varlen_k(a, b, cu_seqlens_k)


@_sm120_grouped_mm_varlen_k_op.register_fake
def _sm120_grouped_mm_varlen_k_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
) -> torch.Tensor:
    num_experts = cu_seqlens_k.size(0) - 1
    return a.new_empty((num_experts, a.size(0), b.size(1)))


def sm120_grouped_mm_varlen_m(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    *,
    a_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute ``2D [total_M, K] @ 3D [E, K, N] -> 2D [total_M, N]`` on SM120 ``GemmSm120``.

    Bypasses ``torch.library`` boxing overhead in eager mode and routes through the registered
    custom op under ``torch.compile`` so full-graph tracing and CUDA graphs work without breaks.
    """
    if torch.compiler.is_compiling():
        return _sm120_grouped_mm_varlen_m_op(a, b, cu_seqlens_m, a_idx)
    return _run_quack_varlen_m(a, b, cu_seqlens_m, a_idx)


def sm120_grouped_mm_varlen_k(
    a: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
) -> torch.Tensor:
    """Execute ``2D [M, total_K] @ 2D [total_K, N] -> 3D [E, M, N]`` on SM120 ``GemmSm120``."""
    if torch.compiler.is_compiling():
        return _sm120_grouped_mm_varlen_k_op(a, b, cu_seqlens_k)
    return _run_quack_varlen_k(a, b, cu_seqlens_k)
