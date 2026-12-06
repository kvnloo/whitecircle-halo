"""Static-shape decoder CUDA Graph capture, regional ``torch.compile``, and SM120 LoRA acceleration
for ``Inkling2LoopTextModel`` and standard HuggingFace causal/multimodal text decoders."""

from __future__ import annotations

import contextlib
import functools
import gc
import inspect
import logging
import math
import operator
import types
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers.modeling_outputs import BaseModelOutputWithPast, MoeModelOutputWithPast

from halo.env import (
    dense_mxfp8_min_tokens,
    env_flag,
    env_int,
    inkling_dense_fwd_nvfp4_amax_mode,
    inkling_dense_fwd_nvfp4_mode,
    inkling_router_lora_opt_enabled,
)
from halo.hardware import is_sm120_gpu
from halo.kernels.jit_cache import cached_free_vram_bytes, invalidate_vram_free_cache
from halo.kernels.logprobs import lookup_cpu_mask_all_ones
from halo.kernels.lorafusion_attn import (
    fused_lora_bwd_da_dx,
    fused_lora_bwd_da_dx_ptrs,
    fused_lora_bwd_dy_dh_db_packed,
    fused_lora_fwd_b_add_inplace_packed,
    fused_mxfp8_quant_and_lora_a,
    fused_mxfp8_quant_and_lora_a_ptrs,
    fused_sigmoid_mxfp8_quant_and_lora_a,
    record_lora_tile_meta_refs,
)
from halo.kernels.moe_expert_replay import get_runtime_moe_expert_replay_override
from halo.kernels.sm120_dense_adapter import install_sm120_dense_lora_adapters, set_aux_stream_provider
from halo.kernels.sm120_nvfp4_dense import (
    DenseLowpWeightPair,
    dense_lowp_mm_bwd,
    dense_lowp_mm_fwd,
    dense_lowp_mm_fwd_from_operand,
    dense_nvfp4_proj_mode,
    fused_dense_nvfp4_quant_and_lora_a,
    fused_dense_nvfp4_quant_and_lora_a_ptrs,
    get_dense_lowp_weight_pair,
    resolve_inkling_dense_proj_pair_mode,
)
from halo.models.attention.inkling2_relative_triton import clear_capture_bounds_cache
from halo.models.families import inkling2 as ink2
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import (
    make_pass_selective_checkpoint,
    reset_pass_checkpoint_counters,
)
from halo.models.segment_markers import positions_restart

try:
    import transformers.models.inkling2.modeling_inkling2 as _inkling2_modeling
    import transformers.models.inkling2_loop.modeling_inkling2_loop as _inkling2_loop_modeling
except Exception:
    _inkling2_modeling = None
    _inkling2_loop_modeling = None

logger = logging.getLogger(__name__)

_MIN_FREE_VRAM_BYTES = 4 * (1024**3)
_DENSE_MXFP8_MIN_FREE_VRAM_BYTES = 6 * (1024**3)
_MAX_POST_CAPTURE_RESERVED_FRACTION = 0.94
_MAX_CACHED_SHAPES = 2
_FAILED = object()
_TOPK_WEIGHT_NORM_EPS = 1e-20
_L2_CLIP_EPS = 1e-6

# Pre-allocated per-device auxiliary CUDA stream and capture-scope flag for race-free in-graph overlap.
_aux_streams: dict[int, torch.cuda.Stream] = {}
_in_graph_dual_stream_state: list[bool] = [False]


def in_graph_dual_stream_enabled() -> bool:
    """Whether opt-in auxiliary-stream overlap inside decoder CUDA Graphs is enabled (default False)."""
    return env_flag("HALO_IN_GRAPH_DUAL_STREAM", False)


def in_graph_dual_stream_min_tokens() -> int:
    """Minimum token rows ``M`` to overlap auxiliary-stream work inside CUDA Graphs (default ``4096``)."""
    return env_int("HALO_IN_GRAPH_DUAL_STREAM_MIN_TOKENS", 4096)


def _get_aux_stream(device: torch.device, m_rows: int = 0) -> torch.cuda.Stream | None:
    if (
        not _in_graph_dual_stream_state[0]
        or m_rows < in_graph_dual_stream_min_tokens()
        or device.type != "cuda"
        or not torch.cuda.is_available()
    ):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _aux_streams.get(dev_idx)
    if stream is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.Stream(device=device)
        _aux_streams[dev_idx] = stream
    return stream


def _ensure_aux_stream(device: torch.device) -> torch.cuda.Stream | None:
    if device.type != "cuda" or not torch.cuda.is_available() or not in_graph_dual_stream_enabled():
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _aux_streams.get(dev_idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _aux_streams[dev_idx] = stream
    return stream


@contextlib.contextmanager
def _in_graph_dual_stream_scope(enabled: bool):
    prev = _in_graph_dual_stream_state[0]
    _in_graph_dual_stream_state[0] = bool(enabled)
    try:
        yield
    finally:
        _in_graph_dual_stream_state[0] = prev


# ---------------------------------------------------------------------------
# 0. Wave 2 Triton Kernels: MXFP8 Dense Base (M>=2048), Small-M Mix & TF32 Router
# ---------------------------------------------------------------------------


@triton.jit
def _e8m0_rceil_scale_and_inv(amax_f32):
    """OCP MX RCEIL E8M0 scale matching ``quack.to_mx(scaling_mode="rceil")`` and exact ``inv_scale``."""
    ratio_i32 = (amax_f32 * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exp_biased = (ratio_i32 >> 23) & 0xFF
    has_frac = (ratio_i32 & 0x7FFFFF) != 0
    raw_code = tl.minimum(exp_biased + has_frac.to(tl.int32), 254)
    is_zero = amax_f32 == 0.0
    code = tl.where(is_zero, 0, tl.maximum(raw_code, 1))
    safe_code = tl.minimum(tl.maximum(code, 1), 253)
    inv_scale = tl.where(is_zero, 0.0, ((254 - safe_code) << 23).to(tl.float32, bitcast=True))
    return code.to(tl.uint8), inv_scale


@triton.jit(do_not_specialize=["M", "K", "K_PAD", "RM", "RK", "stride_xm", "stride_xk"])
def _quantize_2d_mxfp8_blocked_kernel(
    x_ptr,
    q_ptr,
    sf_ptr,
    M,
    K,
    K_PAD,
    RM,
    RK,
    stride_xm,
    stride_xk,
    CONTIG_K: tl.constexpr = False,
    ALIGNED_XM: tl.constexpr = False,
    ALIGNED_K8: tl.constexpr = False,
):
    """Single-launch 2D BF16 -> MXFP8 E4M3 + direct ``sm_120`` ``(RM, RK, 32, 4, 4)`` E8M0 blocked SF writer.

    Grid is ``(RM * 4, RK)`` so every byte of ``sf_ptr`` (including trailing padded rows when ``M % 128 != 0``)
    is deterministically written with zero separate ``torch.zeros`` memset kernel. Zero-pads trailing columns
    when ``K < K_PAD`` automatically.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    rk_idx = tl.program_id(1).to(tl.int64)

    offs_r32 = tl.arange(0, 32).to(tl.int64)
    offs_k128 = tl.arange(0, 128)
    offs_k4 = tl.arange(0, 4).to(tl.int64)

    rows = pid_m * 32 + offs_r32
    cols = rk_idx * 128 + offs_k128.to(tl.int64)
    m_mask = rows < M
    k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_K8 else K.to(tl.int64)
    k_mask = cols < k_lim

    if CONTIG_K:
        sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_XM else stride_xm.to(tl.int64)
        x_ptrs = x_ptr + rows[:, None] * sxm + (rk_idx * 128) + offs_k128[None, :]
    else:
        x_ptrs = x_ptr + rows[:, None] * stride_xm.to(tl.int64) + cols[None, :] * stride_xk.to(tl.int64)
    x = tl.load(
        x_ptrs,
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

    k_pad_aligned = RK.to(tl.int64) * 128
    tl.store(q_ptr + rows[:, None] * k_pad_aligned + (rk_idx * 128) + offs_k128[None, :], q_f8, mask=m_mask[:, None])

    rm_idx = pid_m // 4
    r4 = pid_m % 4
    sf_base = (rm_idx * RK.to(tl.int64) + rk_idx) * 512 + r4 * 4
    sf_ptrs = sf_ptr + sf_base + offs_r32[:, None] * 16 + offs_k4[None, :]
    sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((32, 4), dtype=tl.uint8))
    tl.store(sf_ptrs, sc_out)


_dense_mxfp8_cache: dict[int, tuple[tuple, Any, Any]] = {}


def _dense_mxfp8_enabled() -> bool:
    return env_flag("HALO_DENSE_MXFP8", True)


def _quantize_2d_mxfp8_blocked(x: torch.Tensor):
    """Quantize 2D ``[M, K]`` BF16/FP32 tensor into a ``quack`` ``BlockScaledOperand(MXFP8_E4M3)`` in 1 kernel."""
    from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand  # noqa: PLC0415

    M, K = x.shape
    rm = (M + 127) // 128
    rk = (K + 127) // 128
    k_pad = rk * 128
    q = torch.empty((M, k_pad), device=x.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((rm, rk, 32, 4, 4), device=x.device, dtype=torch.uint8)
    contig_k = x.stride(1) == 1
    aligned_xm = contig_k and (x.data_ptr() % 16 == 0) and (x.stride(0) % 8 == 0)
    aligned_k8 = (K % 8) == 0
    _quantize_2d_mxfp8_blocked_kernel[(rm * 4, rk)](
        x,
        q,
        sf,
        M,
        K,
        k_pad,
        rm,
        rk,
        x.stride(0),
        x.stride(1),
        CONTIG_K=contig_k,
        ALIGNED_XM=aligned_xm,
        ALIGNED_K8=aligned_k8,
        num_warps=4,
    )
    return BlockScaledOperand(q, sf, MXFP8_E4M3)


def _get_dense_mxfp8_weight_ops(w: torch.Tensor):
    """Return cached ``(op_w_fwd, op_wt_bwd)`` ``BlockScaledOperand``s for frozen BF16 weight ``w [N, K]``, or None."""
    if not _dense_mxfp8_enabled():
        return None
    if not w.is_cuda or w.dtype != torch.bfloat16 or w.requires_grad or w.dim() != 2:
        return None
    n, k = w.shape
    if n < 128 or k < 128 or (n % 8) != 0 or (k % 8) != 0:
        return None
    tid = id(w)
    key = (w.data_ptr(), w._version, n, k, w.device)
    cached = _dense_mxfp8_cache.get(tid)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    if torch.cuda.is_current_stream_capturing():
        return None
    free_bytes = cached_free_vram_bytes(w.device, min_free_bytes=_DENSE_MXFP8_MIN_FREE_VRAM_BYTES)
    if free_bytes < _DENSE_MXFP8_MIN_FREE_VRAM_BYTES:
        return None
    try:
        with torch.no_grad():
            op_w_fwd = _quantize_2d_mxfp8_blocked(w.detach()).mT
            op_wt_bwd = _quantize_2d_mxfp8_blocked(w.detach().t().contiguous()).mT
    except Exception:
        return None
    _dense_mxfp8_cache[tid] = (key, op_w_fwd, op_wt_bwd)
    weakref.finalize(w, _dense_mxfp8_cache.pop, tid, None)
    return op_w_fwd, op_wt_bwd


_FUSED_MXFP8_LORA_A_MIN_TOKENS = 6144


def _lorafusion_bwd_min_tokens() -> int:
    """Minimum token count ``M`` for Triton LoRAFusion backward kernels (below 2048, cuBLAS ``addmm`` is faster)."""
    return env_int("HALO_LORAFUSION_BWD_MIN_TOKENS", 2048)


def _dense_mxfp8_mm_from_operand(op_x, op_w_t) -> torch.Tensor:
    """Compute ``op_x @ w^T`` via native ``sm_120`` ``quack`` ``MmaMXF8Op`` from a pre-quantized operand."""
    import quack.gemm_interface as gi  # noqa: PLC0415

    # Use SM120's default 128x128 pingpong CLC config (tuned=False) to avoid +47s Step-1 online autotune TTFS.
    return gi.gemm(op_x, op_w_t, out_dtype=torch.bfloat16, tuned=False)


def _dense_mxfp8_mm(x_2d: torch.Tensor, op_w_t) -> torch.Tensor:
    """Compute ``x_2d @ w^T`` via native ``sm_120`` ``quack`` ``MmaMXF8Op`` with 1-kernel activation quant."""
    return _dense_mxfp8_mm_from_operand(_quantize_2d_mxfp8_blocked(x_2d), op_w_t)


def _classify_dense_proj_role(module_name: str) -> str:
    """Classify a wrapped PEFT ``LoraLinear`` module into ``"o_proj"``, ``"qkv"``, or ``"other"``."""
    if module_name.endswith("o_proj.linear") or module_name == "o_proj":
        return "o_proj"
    if module_name.endswith(("q_proj.linear", "k_proj.linear", "v_proj.linear", "relative_position_bias.linear")):
        return "qkv"
    return "other"


def _dense_base_fwd_and_lora_a(
    x_2d: torch.Tensor,
    base_w: torch.Tensor,
    lora_a_w: torch.Tensor | None,
    *,
    proj_role: str,
    lora_a_weights: tuple[torch.Tensor, ...] | None = None,
    is_interior: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, object | None]:
    """Dispatch frozen dense base forward (NVFP4/RHT16/MXFP8/BF16) + optional LoRA-A matmul.

    ``is_interior`` stands in for the call site when no attention forward recorded one."""
    m_rows = x_2d.shape[0]
    n_out, k_in = base_w.shape
    use_ptrs = (
        lora_a_weights is not None
        and len(lora_a_weights) > 1
        and inkling_router_lora_opt_enabled()
        and all(a.dtype == x_2d.dtype for a in lora_a_weights)
    )
    pair_mode = resolve_inkling_dense_proj_pair_mode(
        proj_role,
        m_rows,
        mxfp8_enabled=_dense_mxfp8_enabled(),
        mxfp8_min_tokens=dense_mxfp8_min_tokens(),
        n_out=n_out,
        k_in=k_in,
        site=ink2.resolve_dense_fwd_call_site(is_interior),
    )
    if pair_mode is not None:
        pair = get_dense_lowp_weight_pair(
            base_w,
            mode=pair_mode,
            min_free_vram_bytes=_DENSE_MXFP8_MIN_FREE_VRAM_BYTES,
        )
        if pair is not None:
            if pair.fwd_fmt in ("nvfp4", "nvfp4_rht16") and pair.op_w_fwd is not None:
                use_rht = pair.fwd_fmt == "nvfp4_rht16"
                amax_mode = inkling_dense_fwd_nvfp4_amax_mode()
                if (
                    lora_a_weights is not None
                    and x_2d.dtype == torch.bfloat16
                    and all(a.dtype == x_2d.dtype for a in lora_a_weights)
                ):
                    op_x, h = fused_dense_nvfp4_quant_and_lora_a_ptrs(
                        x_2d,
                        lora_a_weights,
                        cache_weight=base_w,
                        amax_mode=amax_mode,
                        use_rht=use_rht,
                    )
                    base_out = dense_lowp_mm_fwd_from_operand(op_x, pair, out_dtype=x_2d.dtype)
                elif lora_a_w is not None and x_2d.dtype == torch.bfloat16 and lora_a_w.dtype == x_2d.dtype:
                    op_x, h = fused_dense_nvfp4_quant_and_lora_a(
                        x_2d,
                        lora_a_w,
                        cache_weight=base_w,
                        amax_mode=amax_mode,
                        use_rht=use_rht,
                    )
                    base_out = dense_lowp_mm_fwd_from_operand(op_x, pair, out_dtype=x_2d.dtype)
                else:
                    base_out = dense_lowp_mm_fwd(x_2d, pair)
                    if lora_a_weights is not None:
                        a_cat = torch.cat(lora_a_weights, dim=0) if len(lora_a_weights) > 1 else lora_a_weights[0]
                        h = torch.mm(x_2d, a_cat.t())
                    else:
                        h = torch.mm(x_2d, lora_a_w.t()) if lora_a_w is not None else None
            elif pair.fwd_fmt == "mxfp8" and pair.op_w_fwd is not None:
                if use_ptrs and m_rows >= _FUSED_MXFP8_LORA_A_MIN_TOKENS:
                    op_x, h = fused_mxfp8_quant_and_lora_a_ptrs(x_2d, lora_a_weights, return_operand=True)
                    base_out = _dense_mxfp8_mm_from_operand(op_x, pair.op_w_fwd)
                elif (
                    lora_a_w is not None and m_rows >= _FUSED_MXFP8_LORA_A_MIN_TOKENS and lora_a_w.dtype == x_2d.dtype
                ):
                    op_x, h = fused_mxfp8_quant_and_lora_a(x_2d, lora_a_w, return_operand=True)
                    base_out = _dense_mxfp8_mm_from_operand(op_x, pair.op_w_fwd)
                else:
                    base_out = _dense_mxfp8_mm(x_2d, pair.op_w_fwd)
                    if lora_a_weights is not None:
                        a_cat = torch.cat(lora_a_weights, dim=0) if len(lora_a_weights) > 1 else lora_a_weights[0]
                        h = torch.mm(x_2d, a_cat.t())
                    else:
                        h = torch.mm(x_2d, lora_a_w.t()) if lora_a_w is not None else None
            else:
                base_out = torch.mm(x_2d, base_w.t())
                if lora_a_weights is not None:
                    a_cat = torch.cat(lora_a_weights, dim=0) if len(lora_a_weights) > 1 else lora_a_weights[0]
                    h = torch.mm(x_2d, a_cat.t())
                else:
                    h = torch.mm(x_2d, lora_a_w.t()) if lora_a_w is not None else None
            bwd_spec: object | None = pair if (pair.bwd_fmt != "bf16" and pair.op_wt_bwd is not None) else None
            return base_out, h, bwd_spec

    mx_ops = _get_dense_mxfp8_weight_ops(base_w) if m_rows >= dense_mxfp8_min_tokens() else None
    if mx_ops is not None:
        if use_ptrs and m_rows >= _FUSED_MXFP8_LORA_A_MIN_TOKENS:
            op_x, h = fused_mxfp8_quant_and_lora_a_ptrs(x_2d, lora_a_weights, return_operand=True)
            base_out = _dense_mxfp8_mm_from_operand(op_x, mx_ops[0])
        elif lora_a_w is not None and m_rows >= _FUSED_MXFP8_LORA_A_MIN_TOKENS and lora_a_w.dtype == x_2d.dtype:
            op_x, h = fused_mxfp8_quant_and_lora_a(x_2d, lora_a_w, return_operand=True)
            base_out = _dense_mxfp8_mm_from_operand(op_x, mx_ops[0])
        else:
            base_out = _dense_mxfp8_mm(x_2d, mx_ops[0])
            if lora_a_weights is not None:
                a_cat = torch.cat(lora_a_weights, dim=0) if len(lora_a_weights) > 1 else lora_a_weights[0]
                h = torch.mm(x_2d, a_cat.t())
            else:
                h = torch.mm(x_2d, lora_a_w.t()) if lora_a_w is not None else None
        return base_out, h, mx_ops[1]
    base_out = torch.mm(x_2d, base_w.t())
    if lora_a_weights is not None:
        a_cat = torch.cat(lora_a_weights, dim=0) if len(lora_a_weights) > 1 else lora_a_weights[0]
        h = torch.mm(x_2d, a_cat.t())
    else:
        h = torch.mm(x_2d, lora_a_w.t()) if lora_a_w is not None else None
    return base_out, h, None


def _dense_base_bwd_mm(dy: torch.Tensor, base_w: torch.Tensor, op_wt_bwd: object | None) -> torch.Tensor:
    """Dispatch frozen dense base backward ``dy @ base_w`` (NVFP4 Philox-SR / MXFP8 / BF16)."""
    if op_wt_bwd is None:
        return torch.mm(dy, base_w)
    if isinstance(op_wt_bwd, DenseLowpWeightPair):
        return dense_lowp_mm_bwd(dy, op_wt_bwd)
    return _dense_mxfp8_mm(dy, op_wt_bwd)


# --- Small-M Batched Weighted Mix (eliminates MessageAttentionResidual n=2..6 gridZ=B*S SIMT SGEMM!) ---


@triton.jit(do_not_specialize=["N", "M", "Q"])
def _small_k_mix_fwd_kernel(
    w_ptr,
    x_ptr,
    out_ptr,
    N,
    M,
    Q,
    H: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    GROUP_Q: tl.constexpr,
):
    """Exact-FP32 ``out[n, q, h] = sum_{m<M} w[n, m, q] * x[n, m, h]`` (or layer-major ``[Q//G, N, G, H]``)."""
    n = tl.program_id(0).to(tl.int64)
    h_tile = tl.program_id(1).to(tl.int64)
    h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M

    x_base = x_ptr + n * M * H
    x_tile = tl.load(
        x_base + m_offs[:, None].to(tl.int64) * H + h_offs[None, :].to(tl.int64),
        mask=m_mask[:, None] & h_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    w_base = w_ptr + n * M * Q
    for q in range(Q):
        w_m = tl.load(w_base + m_offs.to(tl.int64) * Q + q, mask=m_mask, other=0.0).to(tl.float32)
        acc = tl.sum(w_m[:, None] * x_tile, axis=0)
        if GROUP_Q > 0:
            g = q // GROUP_Q
            r = q % GROUP_Q
            row = (g * N + n) * GROUP_Q + r
        else:
            row = n * Q + q
        tl.store(out_ptr + row * H + h_offs.to(tl.int64), acc, mask=h_mask)


@triton.jit(do_not_specialize=["N", "M", "Q"])
def _small_k_mix_bwd_dx_kernel(
    w_ptr,
    dout_ptr,
    dx_ptr,
    N,
    M,
    Q,
    H: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    GROUP_Q: tl.constexpr,
):
    """Exact-FP32 ``dX[n, m, h] = sum_{q<Q} w[n, m, q] * dOut[n, q, h]`` (single coalesced read of ``dOut``)."""
    n = tl.program_id(0).to(tl.int64)
    h_tile = tl.program_id(1).to(tl.int64)
    h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M

    w_base = w_ptr + n * M * Q
    dx_tile = tl.zeros((M_PAD, BLOCK_H), dtype=tl.float32)
    for q in range(Q):
        if GROUP_Q > 0:
            g = q // GROUP_Q
            r = q % GROUP_Q
            row = (g * N + n) * GROUP_Q + r
        else:
            row = n * Q + q
        do_h = tl.load(dout_ptr + row * H + h_offs.to(tl.int64), mask=h_mask, other=0.0).to(tl.float32)
        w_m = tl.load(w_base + m_offs.to(tl.int64) * Q + q, mask=m_mask, other=0.0).to(tl.float32)
        dx_tile += w_m[:, None] * do_h[None, :]

    dx_base = dx_ptr + n * M * H
    tl.store(
        dx_base + m_offs[:, None].to(tl.int64) * H + h_offs[None, :].to(tl.int64),
        dx_tile,
        mask=m_mask[:, None] & h_mask[None, :],
    )


@triton.jit(do_not_specialize=["N", "M", "Q"])
def _small_k_mix_bwd_dw_kernel(
    x_ptr,
    dout_ptr,
    dw_ptr,
    N,
    M,
    Q,
    H: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    GROUP_Q: tl.constexpr,
):
    """Exact-FP32 tiled ``dW[n, m, q] = sum_{h<H} x[n, m, h] * dOut[n, q, h]`` (reuses ``x`` across ``BLOCK_Q``)."""
    n = tl.program_id(0).to(tl.int64)
    q_tile = tl.program_id(1).to(tl.int64)
    m_offs = tl.arange(0, 16)
    m_mask = m_offs < M
    q_offs = q_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_mask = q_offs < Q

    x_base = x_ptr + n * M * H
    if GROUP_Q > 0:
        g_offs = q_offs.to(tl.int64) // GROUP_Q
        r_offs = q_offs.to(tl.int64) % GROUP_Q
        do_rows = (g_offs * N + n) * GROUP_Q + r_offs
    else:
        do_rows = n * Q + q_offs.to(tl.int64)
    acc = tl.zeros((16, BLOCK_Q), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        h_offs = h0 + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x_mh = tl.load(
            x_base + m_offs[:, None].to(tl.int64) * H + h_offs[None, :].to(tl.int64),
            mask=m_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        do_qh = tl.load(
            dout_ptr + do_rows[:, None] * H + h_offs[None, :].to(tl.int64),
            mask=q_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(x_mh, tl.trans(do_qh), acc, input_precision="ieee", out_dtype=tl.float32)

    dw_base = dw_ptr + n * M * Q
    tl.store(
        dw_base + m_offs[:, None].to(tl.int64) * Q + q_offs[None, :].to(tl.int64),
        acc,
        mask=m_mask[:, None] & q_mask[None, :],
    )


class _FusedSmallKBatchMixFn(torch.autograd.Function):
    """Bit-exact FP32 replacement for ``weights.transpose(-1, -2) @ x`` when ``M <= 16`` (kills SIMT SGEMM)."""

    @staticmethod
    def forward(ctx, weights: torch.Tensor, x: torch.Tensor, group_q: int = 0) -> torch.Tensor:
        w_c = weights.float().contiguous()
        x_c = x.float().contiguous()
        N, M, Q = w_c.shape
        H = x_c.shape[-1]
        m_pad = max(2, triton.next_power_of_2(M))
        block_h = 256
        if group_q > 0:
            out = torch.empty((Q // group_q, N, group_q, H), device=x_c.device, dtype=torch.float32)
        else:
            out = torch.empty((N, Q, H), device=x_c.device, dtype=torch.float32)
        _small_k_mix_fwd_kernel[(N, triton.cdiv(H, block_h))](
            w_c, x_c, out, N, M, Q, H=H, M_PAD=m_pad, BLOCK_H=block_h, GROUP_Q=group_q, num_warps=4
        )
        ctx.save_for_backward(w_c, x_c)
        ctx.meta = (N, M, Q, H, m_pad, group_q)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_c, x_c = ctx.saved_tensors
        N, M, Q, H, m_pad, group_q = ctx.meta
        dout = grad_out.float().contiguous()

        dw = None
        if ctx.needs_input_grad[0]:
            dw = torch.empty((N, M, Q), device=w_c.device, dtype=torch.float32)
            block_q = 16
            block_h_dw = 64
            _small_k_mix_bwd_dw_kernel[(N, triton.cdiv(Q, block_q))](
                x_c,
                dout,
                dw,
                N,
                M,
                Q,
                H=H,
                BLOCK_Q=block_q,
                BLOCK_H=block_h_dw,
                GROUP_Q=group_q,
                num_warps=4,
                num_stages=2,
            )

        dx = None
        if ctx.needs_input_grad[1]:
            dx = torch.empty((N, M, H), device=x_c.device, dtype=torch.float32)
            block_h_dx = 256
            _small_k_mix_bwd_dx_kernel[(N, triton.cdiv(H, block_h_dx))](
                w_c, dout, dx, N, M, Q, H=H, M_PAD=m_pad, BLOCK_H=block_h_dx, GROUP_Q=group_q, num_warps=4
            )

        return dw, dx, None


# --- Fused BF16->TF32 Tensor Core Router Linear (eliminates router SIMT SGEMM + hidden_states.float() copy!) ---


@triton.jit(do_not_specialize=["N", "E", "K", "stride_xn", "stride_xk", "stride_we", "stride_wk"])
def _router_tf32_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    N,
    E,
    K,
    stride_xn,
    stride_xk,
    stride_we,
    stride_wk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused BF16/FP32 input -> TF32 Tensor Core router logits ``[N, E]`` FP32 (zero FP32 input materialization)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_mask = offs_m < N
    n_mask = offs_n < E

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = offs_k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xn + offs_k[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_we + offs_k[None, :] * stride_wk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(x, tl.trans(w), acc, input_precision="tf32", out_dtype=tl.float32)

    tl.store(out_ptr + offs_m[:, None] * E + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit(do_not_specialize=["N", "E", "K", "stride_we", "stride_wk"])
def _router_tf32_bwd_dx_kernel(
    dl_ptr,
    w_ptr,
    dx_ptr,
    N,
    E,
    K,
    stride_we,
    stride_wk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused TF32 Tensor Core router backward ``dX = dLogits @ W`` written directly in ``dX`` dtype (BF16)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_mask = offs_m < N
    n_mask = offs_n < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for e0 in range(0, E, BLOCK_K):
        offs_e = e0 + tl.arange(0, BLOCK_K).to(tl.int64)
        e_mask = offs_e < E
        dl = tl.load(
            dl_ptr + offs_m[:, None] * E + offs_e[None, :],
            mask=m_mask[:, None] & e_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_e[:, None] * stride_we + offs_n[None, :] * stride_wk,
            mask=e_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(dl, w, acc, input_precision="tf32", out_dtype=tl.float32)

    tl.store(
        dx_ptr + offs_m[:, None] * K + offs_n[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


class _FusedRouterLinearFn(torch.autograd.Function):
    """TF32 Tensor Core router projection (zero ``hidden_states.float()`` copy, zero SIMT SGEMM)."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_shape = hidden_states.shape
        K = x_shape[-1]
        x_2d = hidden_states.reshape(-1, K)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        N = x_2d.shape[0]
        E = weight.shape[0]
        w_c = weight if weight.stride(-1) == 1 else weight.contiguous()
        logits = torch.empty((N, E), device=x_2d.device, dtype=torch.float32)
        if N <= 2048:
            bm, bn, bk, nw, ns = 32, min(64, max(32, triton.next_power_of_2(E))), 32, 4, 3
        else:
            bm, bn, bk, nw, ns = 64, min(128, max(32, triton.next_power_of_2(E))), 32, 8, 3
        _router_tf32_fwd_kernel[(triton.cdiv(N, bm), triton.cdiv(E, bn))](
            x_2d,
            w_c,
            logits,
            N,
            E,
            K,
            x_2d.stride(0),
            x_2d.stride(1),
            w_c.stride(0),
            w_c.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=nw,
            num_stages=ns,
        )
        ctx.save_for_backward(x_2d if weight.requires_grad else torch.empty(0, device=x_2d.device), w_c)
        ctx.meta = (x_shape, x_2d.dtype, weight.dtype, N, E, K)
        return logits

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        x_saved, w_c = ctx.saved_tensors
        x_shape, x_dtype, w_dtype, N, E, K = ctx.meta
        dl = grad_logits.float().contiguous()

        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty((N, K), device=dl.device, dtype=x_dtype)
            bm, bn, bk = 64, 128, min(32, max(16, triton.next_power_of_2(E)))
            _router_tf32_bwd_dx_kernel[(triton.cdiv(N, bm), triton.cdiv(K, bn))](
                dl,
                w_c,
                dx_2d,
                N,
                E,
                K,
                w_c.stride(0),
                w_c.stride(1),
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=8,
                num_stages=3,
            )
            dx = dx_2d.reshape(x_shape)

        dw = None
        if ctx.needs_input_grad[1]:
            dw = torch.mm(dl.t(), x_saved.float()).to(w_dtype)

        return dx, dw


# Zero-sync batched (B >= 1) document seq_idx and dynamic-conv window-mask caches.
_BATCH_CACHE_MAX = 8
_batch_seq_idx_cache: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}
_capture_batch_seq_idx_cache: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}
_batch_conv_wmask_cache: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}
_capture_batch_conv_wmask_cache: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}


def _batched_document_seq_idx(position_ids: torch.Tensor, batch: int) -> torch.Tensor:
    """Compute ``[B, S]`` contiguous int32 document indices for any ``B >= 1`` with ZERO D2H syncs."""
    capturing = position_ids.is_cuda and torch.cuda.is_current_stream_capturing()
    cache = _capture_batch_seq_idx_cache if capturing else _batch_seq_idx_cache
    key = (id(position_ids), position_ids.data_ptr(), position_ids._version, batch, position_ids.shape[-1])
    entry = cache.get(key)
    if entry is not None and entry[0]() is position_ids:
        return entry[1]

    pos = position_ids.expand(batch, -1)
    seq_len = pos.shape[1]
    if seq_len <= 1:
        seq_idx = torch.zeros((batch, seq_len), dtype=torch.int32, device=pos.device)
    else:
        restarts = F.pad((pos[:, 1:] <= pos[:, :-1]).to(torch.int32), (1, 0))
        seq_idx = restarts.cumsum(dim=1, dtype=torch.int32).contiguous()

    if len(cache) >= _BATCH_CACHE_MAX:
        cache.clear()
    cache[key] = (weakref.ref(position_ids), seq_idx)
    return seq_idx


def _batched_conv_window_mask(position_ids: torch.Tensor, batch: int, kernel_size: int) -> torch.Tensor:
    """Compute ``[B, S, 1, 1, K]`` bool dynamic-conv window mask for any ``B >= 1`` with ZERO D2H syncs."""
    capturing = position_ids.is_cuda and torch.cuda.is_current_stream_capturing()
    cache = _capture_batch_conv_wmask_cache if capturing else _batch_conv_wmask_cache
    key = (
        id(position_ids),
        position_ids.data_ptr(),
        position_ids._version,
        batch,
        position_ids.shape[-1],
        kernel_size,
    )
    entry = cache.get(key)
    if entry is not None and entry[0]() is position_ids:
        return entry[1]

    seq_idx = _batched_document_seq_idx(position_ids, batch)
    context_seq_idx = torch.cat([seq_idx[:, :1].expand(-1, kernel_size - 1), seq_idx], dim=1)
    window_seq_idx = context_seq_idx.unfold(-1, kernel_size, 1).flip(-1)
    wmask = (window_seq_idx == seq_idx[..., None])[:, :, None, None, :]

    if len(cache) >= _BATCH_CACHE_MAX:
        cache.clear()
    cache[key] = (weakref.ref(position_ids), wmask)
    return wmask


def _clear_capture_batch_caches() -> None:
    _capture_batch_seq_idx_cache.clear()
    _capture_batch_conv_wmask_cache.clear()


# ---------------------------------------------------------------------------
# 1. Zero-compile Fused `addmm` Epilogue LoRA Linear (eliminates 960+ full-width pointwise nodes)
# ---------------------------------------------------------------------------


class _FusedLoraLinearFn(torch.autograd.Function):
    """Exact fused cuBLAS ``addmm`` epilogue for frozen-base, bias-free, zero-dropout PEFT LoRA,
    automatically upgrading the frozen base GEMM to native ``sm_120`` ``quack`` MXFP8 when
    ``M >= HALO_DENSE_MXFP8_MIN_TOKENS`` (2048 by default; smaller ``M`` stays BF16):
      - Forward:  ``out = addmm(base_mm(x, W_base), x @ A^T, B^T, beta=1, alpha=scaling)``
      - Backward: ``dB = addmm(0, dY^T, h, beta=0, alpha=scaling)``,
                  ``dA = addmm(0, dH^T, x, beta=0, alpha=scaling)``,
                  ``dX = addmm(base_mm_bwd(dY, W_base), dH, A, beta=1, alpha=scaling)``
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        proj_role: str = "other",
        is_interior: bool = True,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        base_out, h, op_wt_bwd = _dense_base_fwd_and_lora_a(
            x_2d, base_w, lora_a_w, proj_role=proj_role, is_interior=is_interior
        )
        assert h is not None
        out = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling) if base_out.numel() > 0 else base_out
        ctx.save_for_backward(x_2d, h, base_w, lora_a_w, lora_b_w)
        ctx.x_shape = x_shape
        ctx.scaling = scaling
        ctx.op_wt_bwd = op_wt_bwd
        return out.reshape(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        scaling = ctx.scaling
        op_wt_bwd = ctx.op_wt_bwd
        dy = grad_out.reshape(-1, grad_out.shape[-1])
        # Zero-allocation, zero-memset stride-0 dummy view for beta=0.0 cuBLAS epilogue scaling.
        z1 = dy[:1, :1]

        need_db = ctx.needs_input_grad[3]
        need_da = ctx.needs_input_grad[2]
        need_dx = ctx.needs_input_grad[0]
        aux = _get_aux_stream(dy.device, dy.shape[0]) if (need_da and need_dx and x_2d.is_cuda) else None
        if aux is not None and x_2d.dtype == lora_b_w.dtype == lora_a_w.dtype:
            cur = torch.cuda.current_stream(dy.device)
            ev_fork = torch.cuda.Event()
            ev_fork.record(cur)
            aux.wait_event(ev_fork)
            with torch.cuda.stream(aux):
                d_lora_b = (
                    torch.addmm(z1.expand(lora_b_w.shape), dy.t(), h, beta=0.0, alpha=scaling) if need_db else None
                )
                d_h = torch.mm(dy, lora_b_w)
                ev_dh = torch.cuda.Event()
                ev_dh.record(aux)
            dx_base = _dense_base_bwd_mm(dy, base_w, op_wt_bwd)
            cur.wait_event(ev_dh)
            d_h.record_stream(cur)
            if d_lora_b is not None:
                d_lora_b.record_stream(cur)
            d_lora_a, dx_2d = fused_lora_bwd_da_dx(
                x_2d, dx_base, d_h, lora_a_w, scaling, inplace=True, compute_da=True, compute_dx=True
            )
            assert dx_2d is not None
            dx = dx_2d.reshape(ctx.x_shape)
            return dx, None, d_lora_a, d_lora_b, None, None, None

        d_lora_b = torch.addmm(z1.expand(lora_b_w.shape), dy.t(), h, beta=0.0, alpha=scaling) if need_db else None
        d_lora_a = None
        dx = None
        if need_da or need_dx:
            d_h = torch.mm(dy, lora_b_w)
            if (
                need_da
                and need_dx
                and x_2d.is_cuda
                and x_2d.shape[0] >= _lorafusion_bwd_min_tokens()
                and x_2d.dtype == d_h.dtype == lora_a_w.dtype
            ):
                dx_base = _dense_base_bwd_mm(dy, base_w, op_wt_bwd)
                d_lora_a, dx_2d = fused_lora_bwd_da_dx(
                    x_2d, dx_base, d_h, lora_a_w, scaling, inplace=True, compute_da=True, compute_dx=True
                )
                assert dx_2d is not None
                dx = dx_2d.reshape(ctx.x_shape)
            else:
                if need_da:
                    d_lora_a = torch.addmm(z1.expand(lora_a_w.shape), d_h.t(), x_2d, beta=0.0, alpha=scaling)
                if need_dx:
                    dx_base = _dense_base_bwd_mm(dy, base_w, op_wt_bwd)
                    dx = torch.addmm(dx_base, d_h, lora_a_w, beta=1.0, alpha=scaling).reshape(ctx.x_shape)
        return dx, None, d_lora_a, d_lora_b, None, None, None


def _sigmoid_gate_lora_mxfp8_fwd_raw(
    o_2d: torch.Tensor,
    g_2d: torch.Tensor,
    base_w: torch.Tensor,
    lora_a_w: torch.Tensor,
    lora_b_w: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, object | None]:
    """M1a: single-read ``SigmoidGate`` + MXFP8 quant + LoRA-A, honoring Iter 46 ``o_proj`` NVFP4/MXFP8 mode."""
    m_rows = o_2d.shape[0]
    n_out, k_in = base_w.shape
    pair_mode = resolve_inkling_dense_proj_pair_mode(
        "o_proj",
        m_rows,
        mxfp8_enabled=_dense_mxfp8_enabled(),
        mxfp8_min_tokens=dense_mxfp8_min_tokens(),
        n_out=n_out,
        k_in=k_in,
        site=ink2.resolve_dense_fwd_call_site(),
    )
    if pair_mode is not None:
        pair = get_dense_lowp_weight_pair(
            base_w,
            mode=pair_mode,
            min_free_vram_bytes=_DENSE_MXFP8_MIN_FREE_VRAM_BYTES,
        )
        if pair is not None:
            bwd_spec: object | None = pair if (pair.bwd_fmt != "bf16" and pair.op_wt_bwd is not None) else None
            if pair.fwd_fmt == "mxfp8" and pair.op_w_fwd is not None and lora_a_w.dtype == o_2d.dtype:
                op_x, h = fused_sigmoid_mxfp8_quant_and_lora_a(o_2d, g_2d, lora_a_w, return_operand=True)
                base_out = _dense_mxfp8_mm_from_operand(op_x, pair.op_w_fwd)
                out = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling) if base_out.numel() > 0 else base_out
                return out, h, bwd_spec
            if (
                pair.fwd_fmt in ("nvfp4", "nvfp4_rht16")
                and pair.op_w_fwd is not None
                and o_2d.dtype == torch.bfloat16
                and lora_a_w.dtype == o_2d.dtype
            ):
                op_x, h = fused_dense_nvfp4_quant_and_lora_a(
                    o_2d,
                    lora_a_w,
                    gate=g_2d,
                    cache_weight=base_w,
                    amax_mode=inkling_dense_fwd_nvfp4_amax_mode(),
                    use_rht=(pair.fwd_fmt == "nvfp4_rht16"),
                )
                base_out = dense_lowp_mm_fwd_from_operand(op_x, pair, out_dtype=o_2d.dtype)
                out = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling) if base_out.numel() > 0 else base_out
                return out, h, bwd_spec
            if pair.fwd_fmt in ("nvfp4", "nvfp4_rht16", "mxfp8") and pair.op_w_fwd is not None:
                gated = torch.empty_like(o_2d)
                ink2._launch_sigmoid_gate_fwd(o_2d, g_2d, gated)
                base_out = (
                    dense_lowp_mm_fwd(gated, pair)
                    if pair.fwd_fmt in ("nvfp4", "nvfp4_rht16")
                    else _dense_mxfp8_mm(gated, pair.op_w_fwd)
                )
                h = torch.mm(gated, lora_a_w.t())
                out = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling) if base_out.numel() > 0 else base_out
                return out, h, bwd_spec
            out, h, _ = ink2._sigmoid_gate_lora_fwd_raw_bf16(o_2d, g_2d, base_w, lora_a_w, lora_b_w, scaling)
            return out, h, bwd_spec

    mx_ops = _get_dense_mxfp8_weight_ops(base_w) if m_rows >= dense_mxfp8_min_tokens() else None
    if mx_ops is not None and lora_a_w.dtype == o_2d.dtype:
        op_x, h = fused_sigmoid_mxfp8_quant_and_lora_a(o_2d, g_2d, lora_a_w, return_operand=True)
        base_out = _dense_mxfp8_mm_from_operand(op_x, mx_ops[0])
        out = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling) if base_out.numel() > 0 else base_out
        return out, h, mx_ops[1]
    return ink2._sigmoid_gate_lora_fwd_raw_bf16(o_2d, g_2d, base_w, lora_a_w, lora_b_w, scaling)


def _sigmoid_gate_lora_mxfp8_bwd_dx_base(
    dy_2d: torch.Tensor,
    base_w: torch.Tensor,
    op_wt_bwd: object | None,
) -> torch.Tensor:
    """NVFP4 Philox-SR / MXFP8 / BF16 backward base GEMM paired with M1c ``fused_lora_da_dx_sigmoid_bwd``."""
    return _dense_base_bwd_mm(dy_2d, base_w, op_wt_bwd)


def _packed_base_and_lora_mxfp8_fwd_raw(
    x_2d: torch.Tensor,
    w_cat: torch.Tensor,
    splits: tuple[int, ...],
    lora_indices: tuple[int, ...],
    scaling: float,
    ab_weights: tuple[torch.Tensor, ...],
) -> tuple[list[torch.Tensor], torch.Tensor, tuple[int, ...], object | None]:
    """NVFP4/MXFP8 + LoRAFusion B4 packed base & LoRA forward returning per-projection slices and ``h_all``."""
    n_lora = len(lora_indices)
    a_ws = ab_weights[0::2]
    b_ws = ab_weights[1::2]
    ranks = tuple(a.shape[0] for a in a_ws)

    if n_lora > 0:
        if n_lora == 2 and inkling_router_lora_opt_enabled():
            base_all, h_all, op_wt_bwd = _dense_base_fwd_and_lora_a(
                x_2d, w_cat, None, proj_role="qkv", lora_a_weights=a_ws
            )
        else:
            a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
            base_all, h_all, op_wt_bwd = _dense_base_fwd_and_lora_a(x_2d, w_cat, a_cat, proj_role="qkv")
        assert h_all is not None
        outs = fused_lora_fwd_b_add_inplace_packed(base_all, h_all, b_ws, splits, lora_indices, scaling)
    else:
        base_all, _, op_wt_bwd = _dense_base_fwd_and_lora_a(x_2d, w_cat, None, proj_role="qkv")
        outs = list(base_all.split(splits, dim=-1))
        h_all = torch.empty(0, device=x_2d.device, dtype=x_2d.dtype)
    return outs, h_all, ranks, op_wt_bwd


def _packed_base_and_lora_mxfp8_bwd_from_dy(
    dy_all: torch.Tensor,
    x_2d: torch.Tensor,
    w_cat: torch.Tensor,
    h_all: torch.Tensor,
    splits: tuple[int, ...],
    lora_indices: tuple[int, ...],
    ranks: tuple[int, ...],
    scaling: float,
    ab_weights: tuple[torch.Tensor, ...],
    need_dx: bool,
    need_das: tuple[bool, ...],
    need_dbs: tuple[bool, ...],
    op_wt_bwd: object | None,
) -> tuple[torch.Tensor | None, list[torch.Tensor | None]]:
    """NVFP4/MXFP8 + LoRAFusion B2/B3 packed backward consuming pre-assembled contiguous ``dy_all`` with zero ``torch.cat``."""
    n_lora = len(lora_indices)
    a_ws = ab_weights[0::2]
    b_ws = ab_weights[1::2]

    ab_grads: list[torch.Tensor | None] = [None] * (2 * n_lora)
    if n_lora > 0:
        any_da = any(need_das)
        any_db = any(need_dbs)
        need_dh = any_da or need_dx
        if (
            n_lora >= 2
            and dy_all.is_cuda
            and dy_all.shape[0] >= _lorafusion_bwd_min_tokens()
            and dy_all.dtype == x_2d.dtype == h_all.dtype
            and all(a.dtype == x_2d.dtype for a in a_ws)
            and all(b.dtype == dy_all.dtype for b in b_ws)
        ):
            aux = _get_aux_stream(dy_all.device, dy_all.shape[0]) if (need_dx and (need_dh or any_db)) else None
            if aux is not None:
                cur = torch.cuda.current_stream(dy_all.device)
                ev_fork = torch.cuda.Event()
                ev_fork.record(cur)
                aux.wait_event(ev_fork)
                with torch.cuda.stream(aux):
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
                    ev_aux = torch.cuda.Event()
                    ev_aux.record(aux)
                dx = _dense_base_bwd_mm(dy_all, w_cat, op_wt_bwd)
                cur.wait_event(ev_aux)
                if dh_all is not None:
                    dh_all.record_stream(cur)
                for db in db_list:
                    if db is not None:
                        db.record_stream(cur)
            else:
                dx = _dense_base_bwd_mm(dy_all, w_cat, op_wt_bwd) if need_dx else None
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
            if need_dh and dh_all is not None:
                if n_lora == 2 and inkling_router_lora_opt_enabled():
                    da_all, dx = fused_lora_bwd_da_dx_ptrs(
                        x_2d,
                        dx,
                        dh_all,
                        a_ws,
                        scaling,
                        inplace=True,
                        compute_da=any_da,
                        compute_dx=need_dx,
                    )
                else:
                    a_cat = torch.cat(a_ws, dim=0)
                    da_all, dx = fused_lora_bwd_da_dx(
                        x_2d,
                        dx,
                        dh_all,
                        a_cat,
                        scaling,
                        inplace=True,
                        compute_da=any_da,
                        compute_dx=need_dx,
                    )
                if any_da and da_all is not None:
                    for k, da_k in enumerate(da_all.split(ranks, dim=0)):
                        if need_das[k]:
                            ab_grads[2 * k] = da_k
        else:
            dx = _dense_base_bwd_mm(dy_all, w_cat, op_wt_bwd) if need_dx else None
            dys = dy_all.split(splits, dim=-1)
            h_list = h_all.split(ranks, dim=-1) if n_lora > 1 else (h_all,)
            z1 = dy_all[:1, :1]
            dh_list: list[torch.Tensor] = []
            for k, idx in enumerate(lora_indices):
                dy_i = dys[idx]
                h_i = h_list[k]
                a_i = a_ws[k]
                b_i = b_ws[k]
                if need_dbs[k]:
                    ab_grads[2 * k + 1] = torch.addmm(z1.expand(b_i.shape), dy_i.t(), h_i, beta=0.0, alpha=scaling)
                if need_das[k] or need_dx:
                    dh_i = torch.mm(dy_i, b_i)
                    if need_das[k]:
                        ab_grads[2 * k] = torch.addmm(z1.expand(a_i.shape), dh_i.t(), x_2d, beta=0.0, alpha=scaling)
                    if need_dx:
                        dh_list.append(dh_i)
            if need_dx:
                a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
                dh_all = torch.cat(dh_list, dim=-1) if n_lora > 1 else dh_list[0]
                dx = torch.addmm(dx, dh_all, a_cat, beta=1.0, alpha=scaling)
    else:
        dx = _dense_base_bwd_mm(dy_all, w_cat, op_wt_bwd) if need_dx else None
    return dx, ab_grads


class _FusedPackedBaseAndLoraMXFP8Fn(torch.autograd.Function):
    """Drop-in replacement for ``inkling2._FusedPackedBaseAndLoraFn`` that upgrades the fat 4/6-way frozen base
    GEMM to native ``sm_120`` ``quack`` MXFP8 when ``M >= HALO_DENSE_MXFP8_MIN_TOKENS`` (2048 default), keeping
    BF16 below that floor and using LoRAFusion single-read Triton kernels for packed LoRA backward + MXFP8 forward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        splits: tuple[int, ...],
        lora_indices: tuple[int, ...],
        scaling: float,
        *ab_weights: torch.Tensor,
    ):
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        outs, h_all, ranks, op_wt_bwd = _packed_base_and_lora_mxfp8_fwd_raw(
            x_2d, w_cat, splits, lora_indices, scaling, ab_weights
        )
        ctx.save_for_backward(x_2d, w_cat, h_all, *ab_weights)
        ctx.meta = (x_shape, splits, lora_indices, ranks, scaling)
        ctx.op_wt_bwd = op_wt_bwd
        return tuple(o.reshape(*x_shape[:-1], s) for o, s in zip(outs, splits, strict=True))

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        saved = ctx.saved_tensors
        x_2d, w_cat, h_all = saved[0], saved[1], saved[2]
        ab_weights = saved[3:]
        x_shape, splits, lora_indices, ranks, scaling = ctx.meta
        n_rows = x_2d.shape[0]
        dys = [
            g.reshape(-1, s) if g is not None else x_2d.new_zeros((n_rows, s))
            for g, s in zip(grad_outs, splits, strict=True)
        ]
        dy_all = torch.cat(dys, dim=-1)
        n_lora = len(lora_indices)
        need_dx = ctx.needs_input_grad[0]
        need_das = tuple(ctx.needs_input_grad[5 + 2 * k] for k in range(n_lora))
        need_dbs = tuple(ctx.needs_input_grad[5 + 2 * k + 1] for k in range(n_lora))
        dx, ab_grads = _packed_base_and_lora_mxfp8_bwd_from_dy(
            dy_all,
            x_2d,
            w_cat,
            h_all,
            splits,
            lora_indices,
            ranks,
            scaling,
            ab_weights,
            need_dx,
            need_das,
            need_dbs,
            ctx.op_wt_bwd,
        )
        dx_out = dx.reshape(x_shape) if dx is not None else None
        return (dx_out, None, None, None, None, *ab_grads)


def _wrap_lora_linear_fused(module: nn.Module, *, proj_role: str = "other", is_interior: bool = True) -> bool:
    """Wrap a PEFT ``LoraLinear`` instance with ``_FusedLoraLinearFn`` when safe, else fall back."""
    if getattr(module, "_halo_fused_lora_installed", False):
        return False
    base = getattr(module, "base_layer", None)
    if type(base) is not nn.Linear or base.bias is not None:
        return False
    orig_forward = module.forward

    def fused_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if (
            not args
            and not kwargs
            and x.is_cuda
            and x.numel() > 0
            and not self.disable_adapters
            and not self.merged
            and len(self.active_adapters) == 1
            and not torch.compiler.is_compiling()
        ):
            adapter = self.active_adapters[0]
            if adapter in self.lora_A and adapter not in getattr(self, "lora_variant", ()):
                dropout = self.lora_dropout[adapter]
                drop_p = getattr(dropout, "p", 0.0)
                lora_a = self.lora_A[adapter]
                lora_b = self.lora_B[adapter]
                base_w = self.base_layer.weight
                if (
                    (drop_p == 0.0 or not self.training)
                    and not base_w.requires_grad
                    and self.base_layer.bias is None
                    and getattr(lora_a, "bias", None) is None
                    and getattr(lora_b, "bias", None) is None
                    and not hasattr(base_w, "_local_tensor")
                    and not hasattr(lora_a.weight, "_local_tensor")
                    and not hasattr(lora_b.weight, "_local_tensor")
                    and x.dtype == base_w.dtype == lora_a.weight.dtype == lora_b.weight.dtype
                ):
                    return _FusedLoraLinearFn.apply(
                        x, base_w, lora_a.weight, lora_b.weight, float(self.scaling[adapter]), proj_role, is_interior
                    )
        return orig_forward(x, *args, **kwargs)

    module.forward = types.MethodType(fused_forward, module)
    module._halo_fused_lora_installed = True
    return True


# ---------------------------------------------------------------------------
# 2. Stateless Regional `torch.compile` Helpers (compiled ONCE per unique shape, NO cudagraphs)
# ---------------------------------------------------------------------------

_inductor_opts = {"triton.cudagraphs": False}
_compiled_ops: dict[str, Any] = {}


def _get_compiled_ops() -> dict[str, Any]:
    """Lazily build the shared stateless ``torch.compile`` kernels (no compile cost when disabled)."""
    if _compiled_ops:
        return _compiled_ops

    # Shared stateless functions are called across 48 effective layers with varying shapes,
    # dtypes (bf16/fp32), requires_grad (Layer 0 / checkpoint recompute), and block counts K.
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 256)

    def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
        x_f = x.float()
        norm = torch.linalg.vector_norm(x_f, dim=-1, keepdim=True)
        return (x_f * (threshold / (norm + _L2_CLIP_EPS)).clamp(max=1.0)).to(x.dtype)

    def _softcap(x: torch.Tensor, softcap: float) -> torch.Tensor:
        return torch.tanh(x / softcap) * softcap

    def _sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)

    def _sconv_mask_bsd(hidden_states: torch.Tensor, conv_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states.float()
        masked = residual * (conv_mask != 0)[:, :, None].to(residual.dtype)
        return residual, masked

    def _sconv_post(
        out_bds: torch.Tensor, residual: torch.Tensor, denom: float, out_dtype: torch.dtype
    ) -> torch.Tensor:
        return ((out_bds.transpose(1, 2) + residual) / denom).to(out_dtype)

    def _mlp_message_gate(
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        w_down: torch.Tensor,
        w_fg: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        h_f = hidden_states.float()
        m_f = message.float()
        h_dim = h_f.shape[-1]
        gate_in = torch.cat([F.rms_norm(h_f, (h_dim,), None, eps), F.rms_norm(m_f, (h_dim,), None, eps)], dim=-1).to(
            w_down.dtype
        )
        gate_h = F.linear(gate_in, w_down)
        if gate_h.dtype != w_fg.dtype:
            gate_h = gate_h.to(w_fg.dtype)
        fg_mg = F.linear(gate_h, w_fg).float()
        forget_gate, message_gate = fg_mg.chunk(2, dim=-1)
        return (1.0 - torch.tanh(forget_gate)) * h_f + torch.tanh(message_gate) * m_f

    def _qkv_message_gates_shared(
        hidden_states: torch.Tensor,
        qkv_messages: torch.Tensor,
        w_down_cat: torch.Tensor,
        w_fg_cat: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        b, s, h_dim = hidden_states.shape
        n = b * s
        h_f = hidden_states.float()
        m_f = qkv_messages.permute(2, 0, 1, 3).float()
        h_norm = F.rms_norm(h_f, (h_dim,), None, eps).to(w_down_cat.dtype)
        m_norm = F.rms_norm(m_f, (h_dim,), None, eps).to(w_down_cat.dtype)
        gate_in = torch.cat([h_norm.unsqueeze(0).expand(3, b, s, h_dim), m_norm], dim=-1).reshape(3, n, 2 * h_dim)
        gate_h = torch.bmm(gate_in, w_down_cat)
        if gate_h.dtype != w_fg_cat.dtype:
            gate_h = gate_h.to(w_fg_cat.dtype)
        fg_mg = torch.bmm(gate_h, w_fg_cat).float()
        forget_gate, message_gate = fg_mg.chunk(2, dim=-1)
        forget_gate = torch.tanh(forget_gate).view(3, b, s, h_dim)
        message_gate = torch.tanh(message_gate).view(3, b, s, h_dim)
        return (1.0 - forget_gate) * h_f.unsqueeze(0) + message_gate * m_f

    def _qkv_message_gates_distinct(
        qkv_hidden: torch.Tensor,
        qkv_messages: torch.Tensor,
        w_down_cat: torch.Tensor,
        w_fg_cat: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        _, b, s, h_dim = qkv_hidden.shape
        n = b * s
        h_f = qkv_hidden.float()
        m_f = qkv_messages.permute(2, 0, 1, 3).float()
        h_norm = F.rms_norm(h_f, (h_dim,), None, eps).to(w_down_cat.dtype)
        m_norm = F.rms_norm(m_f, (h_dim,), None, eps).to(w_down_cat.dtype)
        gate_in = torch.cat([h_norm, m_norm], dim=-1).reshape(3, n, 2 * h_dim)
        gate_h = torch.bmm(gate_in, w_down_cat)
        if gate_h.dtype != w_fg_cat.dtype:
            gate_h = gate_h.to(w_fg_cat.dtype)
        fg_mg = torch.bmm(gate_h, w_fg_cat).float()
        forget_gate, message_gate = fg_mg.chunk(2, dim=-1)
        forget_gate = torch.tanh(forget_gate).view(3, b, s, h_dim)
        message_gate = torch.tanh(message_gate).view(3, b, s, h_dim)
        return (1.0 - forget_gate) * h_f + message_gate * m_f

    def _dyn_sconv_body(
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor,
        w_proj: torch.Tensor,
        b_proj: torch.Tensor | None,
        static_weight: torch.Tensor,
        window_mask: torch.Tensor,
        num_heads: int,
        kernel_size: int,
        denom: float,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = F.linear(dynamic_input, w_proj, b_proj).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, num_heads, 1, kernel_size)
        weights = static_weight.float().T.view(num_heads, -1, kernel_size) + dynamic_weights
        weights = weights * window_mask
        residual = hidden_states.float()
        context = F.pad(residual.transpose(1, 2), (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / denom).to(hidden_states.dtype)

    def _dyn_sconv_body_masked(
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor,
        w_proj: torch.Tensor,
        b_proj: torch.Tensor | None,
        static_weight: torch.Tensor,
        window_mask: torch.Tensor,
        conv_mask: torch.Tensor,
        num_heads: int,
        kernel_size: int,
        denom: float,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = F.linear(dynamic_input, w_proj, b_proj).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, num_heads, 1, kernel_size)
        weights = static_weight.float().T.view(num_heads, -1, kernel_size) + dynamic_weights
        weights = weights * window_mask
        residual = hidden_states.float()
        masked = residual * (conv_mask != 0)[:, :, None].to(residual.dtype)
        context = F.pad(masked.transpose(1, 2), (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / denom).to(hidden_states.dtype)

    def _topk_router(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.float().reshape(-1, hidden_states.shape[-1])
        logits = F.linear(flat, weight.float())
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
        return logits, weights * routed_scaling_factor, indices

    def _topk_router_post(
        logits: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
        return weights * routed_scaling_factor, indices

    def _message_attn_res_prep(
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        num_loop_layers, num_msgs, hidden_size = query.shape
        stacked_states = F.rms_norm(stacked_states, (hidden_size,), None, eps)
        n_tokens = stacked_states.numel() // (stacked_states.shape[-2] * hidden_size)
        m_blocks = stacked_states.shape[-2]
        stacked_3d = stacked_states.reshape(n_tokens, m_blocks, hidden_size)
        queries = query.float().reshape(num_loop_layers * num_msgs, hidden_size)
        logits = F.linear(stacked_3d.reshape(n_tokens * m_blocks, hidden_size), queries).view(
            n_tokens, m_blocks, num_loop_layers * num_msgs
        )
        weights = (logits * (hidden_size**-0.5)).softmax(dim=-2)
        return stacked_3d, weights

    def _message_attn_res_single_prep(
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        num_msgs, hidden_size = queries.shape
        stacked_states = F.rms_norm(stacked_states, (hidden_size,), None, eps)
        n_tokens = stacked_states.numel() // (stacked_states.shape[-2] * hidden_size)
        m_blocks = stacked_states.shape[-2]
        stacked_3d = stacked_states.reshape(n_tokens, m_blocks, hidden_size)
        logits = F.linear(stacked_3d.reshape(n_tokens * m_blocks, hidden_size), queries.float()).view(
            n_tokens, m_blocks, num_msgs
        )
        weights = (logits * (hidden_size**-0.5)).softmax(dim=-2)
        return stacked_3d, weights

    def _message_attn_res_tensor(
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        num_loop_layers, num_msgs, hidden_size = query.shape
        stacked_states = F.rms_norm(stacked_states, (hidden_size,), None, eps)
        queries = query.float().reshape(num_loop_layers * num_msgs, hidden_size)
        weights = (stacked_states @ queries.T * (hidden_size**-0.5)).softmax(dim=-2)
        return (weights.transpose(-1, -2) @ stacked_states).view(
            *stacked_states.shape[:-2], num_loop_layers, num_msgs, hidden_size
        )

    raw_fns = {
        "l2_clip": _l2_clip,
        "softcap": _softcap,
        "sigmoid_gate_mul": _sigmoid_gate_mul,
        "sconv_mask_bsd": _sconv_mask_bsd,
        "sconv_post": _sconv_post,
        "mlp_message_gate": _mlp_message_gate,
        "qkv_message_gates_shared": _qkv_message_gates_shared,
        "qkv_message_gates_distinct": _qkv_message_gates_distinct,
        "dyn_sconv_body": _dyn_sconv_body,
        "dyn_sconv_body_masked": _dyn_sconv_body_masked,
        "topk_router": _topk_router,
        "topk_router_post": _topk_router_post,
        "message_attn_res_prep": _message_attn_res_prep,
        "message_attn_res_single_prep": _message_attn_res_single_prep,
        "message_attn_res_tensor": _message_attn_res_tensor,
    }
    for name, fn in raw_fns.items():
        _compiled_ops[name] = torch.compile(
            fn, backend="inductor", fullgraph=True, dynamic=False, options=_inductor_opts
        )
    return _compiled_ops


_ink2_module_patches: set[str] = set()


def install_inkling2_regional_optimizations(backbone: nn.Module) -> dict[str, int]:
    """Install fused ``addmm`` LoRA and stateless regional ``torch.compile`` on ``Inkling2LoopTextModel``."""
    counts = {"lora_addmm": 0, "regional_compile": 0}
    if getattr(backbone, "_halo_regional_opts_installed", False):
        return counts

    use_lora_addmm = env_flag("HALO_FUSED_LORA_ADDMM", True)
    use_regional_compile = env_flag("HALO_REGIONAL_COMPILE", True)

    ops = _get_compiled_ops() if use_regional_compile else None

    # Patch packed NVFP4/MXFP8 + LoRAFusion B2/B3/B4 + M1a SigmoidGate+MXFP8/NVFP4 hooks onto inkling2 even if HALO_REGIONAL_COMPILE=0.
    if (
        (_dense_mxfp8_enabled() or dense_nvfp4_proj_mode() != "off" or inkling_dense_fwd_nvfp4_mode() != "off")
        and "packed_mxfp8" not in _ink2_module_patches
        and hasattr(ink2, "_FusedPackedBaseAndLoraFn")
    ):
        ink2._FusedPackedBaseAndLoraFn = _FusedPackedBaseAndLoraMXFP8Fn
        ink2._packed_base_and_lora_fwd_raw = _packed_base_and_lora_mxfp8_fwd_raw
        ink2._packed_base_and_lora_bwd_from_dy = _packed_base_and_lora_mxfp8_bwd_from_dy
        ink2._sigmoid_gate_lora_fwd_raw = _sigmoid_gate_lora_mxfp8_fwd_raw
        ink2._sigmoid_gate_lora_bwd_dx_base = _sigmoid_gate_lora_mxfp8_bwd_dx_base
        _ink2_module_patches.add("packed_mxfp8")

    if ops is not None and "regional_qkv" not in _ink2_module_patches:
        orig_shared = ink2._fused_qkv_message_gates_shared
        orig_distinct = ink2._fused_qkv_message_gates_distinct
        orig_msg_all = ink2._message_attention_residual_all
        c_shared = ops["qkv_message_gates_shared"]
        c_distinct = ops["qkv_message_gates_distinct"]
        c_msg_prep = ops["message_attn_res_prep"]
        c_msg_tensor = ops["message_attn_res_tensor"]
        use_fused_msg_mix = env_flag("HALO_FUSED_MSG_MIX", True)

        def _qkv_shared_dispatch(hidden_states, qkv_messages, w_down_cat, w_fg_cat, eps):
            if (
                hidden_states.is_cuda
                and not torch.compiler.is_compiling()
                and not hasattr(w_down_cat, "_local_tensor")
                and not hasattr(w_fg_cat, "_local_tensor")
            ):
                return c_shared(hidden_states, qkv_messages, w_down_cat, w_fg_cat, float(eps))
            return orig_shared(hidden_states, qkv_messages, w_down_cat, w_fg_cat, eps)

        def _qkv_distinct_dispatch(qkv_hidden, qkv_messages, w_down_cat, w_fg_cat, eps):
            if (
                qkv_hidden.is_cuda
                and not torch.compiler.is_compiling()
                and not hasattr(w_down_cat, "_local_tensor")
                and not hasattr(w_fg_cat, "_local_tensor")
            ):
                return c_distinct(qkv_hidden, qkv_messages, w_down_cat, w_fg_cat, float(eps))
            return orig_distinct(qkv_hidden, qkv_messages, w_down_cat, w_fg_cat, eps)

        def _msg_all_dispatch(self_mod, block_states, partial_block_states):
            if (
                partial_block_states.is_cuda
                and not torch.compiler.is_compiling()
                and not hasattr(self_mod.query, "_local_tensor")
            ):
                m_blocks = block_states.shape[-2] + 1
                n_tokens = partial_block_states.numel() // partial_block_states.shape[-1]
                if use_fused_msg_mix and m_blocks <= 16 and n_tokens >= 4096:
                    stacked_3d, weights = c_msg_prep(
                        block_states, partial_block_states, self_mod.query, float(self_mod.norm.eps)
                    )
                    num_loop_layers, num_msgs, hidden_size = self_mod.query.shape
                    # Emit layer-major [L, B, S, num_msgs, H] directly (zero copy!) so COAT compresses each layer's
                    # 288 MiB chunk independently and releases the full 3.375 GiB hoisted buffer.
                    mixed = _FusedSmallKBatchMixFn.apply(weights, stacked_3d, num_msgs).view(
                        num_loop_layers, *partial_block_states.shape[:-1], num_msgs, hidden_size
                    )
                    return list(mixed.unbind(0))
                all_msgs = c_msg_tensor(block_states, partial_block_states, self_mod.query, float(self_mod.norm.eps))
                return list(all_msgs.unbind(-3))
            return orig_msg_all(self_mod, block_states, partial_block_states)

        ink2._fused_qkv_message_gates_shared = _qkv_shared_dispatch
        ink2._fused_qkv_message_gates_distinct = _qkv_distinct_dispatch
        ink2._message_attention_residual_all = _msg_all_dispatch
        _ink2_module_patches.add("regional_qkv")
        counts["regional_compile"] += 3

    cfg = getattr(backbone, "config", None)
    loop_start = getattr(cfg, "loop_layer_index_start", None)
    loop_end = getattr(cfg, "loop_layer_index_end", None)
    num_layers = getattr(cfg, "num_hidden_layers", None)

    def _is_interior_layer(mod_name: str, mod: nn.Module) -> bool:
        layer_idx = getattr(mod, "layer_idx", None)
        if not isinstance(layer_idx, int):
            parts = mod_name.split(".")
            if len(parts) >= 2 and parts[0] == "layers" and parts[1].isdigit():
                layer_idx = int(parts[1])
        if not isinstance(layer_idx, int):
            return True
        if isinstance(loop_start, int) and isinstance(loop_end, int) and loop_end > loop_start:
            return loop_start <= layer_idx < loop_end
        if isinstance(num_layers, int) and num_layers > 2:
            return 0 < layer_idx < num_layers - 1
        return True

    for mod_name, module in backbone.named_modules():
        cls_name = type(module).__name__
        # 1. Fused addmm PEFT LoRA Linear
        if (
            use_lora_addmm
            and hasattr(module, "lora_A")
            and hasattr(module, "lora_B")
            and hasattr(module, "base_layer")
        ):
            if _wrap_lora_linear_fused(
                module,
                proj_role=_classify_dense_proj_role(mod_name),
                is_interior=_is_interior_layer(mod_name, module),
            ):
                counts["lora_addmm"] += 1
            continue

        if ops is None:
            continue

        # 2. Weighted RMSNorm (`Inkling2LoopRMSNorm`) -> direct fused `F.rms_norm` (zero Dynamo guards/compile!)
        if cls_name == "Inkling2LoopRMSNorm" and not getattr(module, "_halo_compiled_wrapped", False):
            orig_fwd = module.forward

            def _rms_fwd(self_m, hidden_states, _orig=orig_fwd):
                if hidden_states.is_cuda and not hasattr(self_m.weight, "_local_tensor"):
                    x_f = hidden_states.float()
                    w = self_m.weight
                    w_f = w if w.dtype == torch.float32 else None
                    if w_f is None and not w.requires_grad:
                        cached_w = getattr(self_m, "_halo_w_f32", None)
                        w_key = (w.data_ptr(), w._version, w.device)
                        if cached_w is not None and cached_w[0] == w_key:
                            w_f = cached_w[1]
                        elif not torch.cuda.is_current_stream_capturing():
                            w_f = w.detach().float()
                            self_m._halo_w_f32 = (w_key, w_f)
                    if w_f is None:
                        w_f = w.float()
                    return F.rms_norm(x_f, (x_f.shape[-1],), w_f, float(self_m.variance_epsilon)).to(
                        hidden_states.dtype
                    )
                return _orig(hidden_states)

            module.forward = types.MethodType(_rms_fwd, module)
            module._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 3. L2Clip (`Inkling2LoopL2Clip`)
        elif cls_name == "Inkling2LoopL2Clip" and not getattr(module, "_halo_compiled_wrapped", False):
            orig_fwd = module.forward
            c_l2 = ops["l2_clip"]

            def _l2_fwd(self_m, hidden_states, _orig=orig_fwd, _c=c_l2):
                if hidden_states.is_cuda and not torch.compiler.is_compiling():
                    return _c(hidden_states, float(self_m.threshold))
                return _orig(hidden_states)

            module.forward = types.MethodType(_l2_fwd, module)
            module._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 4. Softcap (`Inkling2LoopSoftcap`)
        elif cls_name == "Inkling2LoopSoftcap" and not getattr(module, "_halo_compiled_wrapped", False):
            orig_fwd = module.forward
            c_sc = ops["softcap"]

            def _sc_fwd(self_m, hidden_states, _orig=orig_fwd, _c=c_sc):
                if hidden_states.is_cuda and not torch.compiler.is_compiling():
                    return _c(hidden_states, float(self_m.softcap))
                return _orig(hidden_states)

            module.forward = types.MethodType(_sc_fwd, module)
            module._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 5. GatedOutputProjection (`Inkling2LoopGatedOutputProjection`)
        elif cls_name == "Inkling2LoopGatedOutputProjection" and not getattr(module, "_halo_compiled_wrapped", False):
            orig_fwd = module.forward
            c_gate = ops["sigmoid_gate_mul"]

            def _gop_fwd(self_m, attn_output, hidden_states, _orig=orig_fwd, _c=c_gate):
                if attn_output.is_cuda and not torch.compiler.is_compiling():
                    gate_logits = self_m.gate_proj(hidden_states)
                    gated = _c(attn_output, gate_logits)
                    return self_m.linear(gated)
                return _orig(attn_output, hidden_states)

            module.forward = types.MethodType(_gop_fwd, module)
            module._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 6. MLP MessageGate (`Inkling2LoopMessageGate`)
        elif cls_name == "Inkling2LoopMessageGate" and not getattr(module, "_halo_compiled_wrapped", False):
            orig_fwd = module.forward
            c_mg = ops["mlp_message_gate"]

            def _mg_fwd(self_m, hidden_states, message, _orig=orig_fwd, _c=c_mg, _ink2=ink2):
                if (
                    hidden_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and _ink2._is_plain_frozen_linear(self_m.down_proj)
                ):
                    packed_fg = _ink2._get_single_gate_packed_fg(self_m)
                    if packed_fg is not None:
                        return _c(hidden_states, message, self_m.down_proj.weight, packed_fg, float(self_m.norm.eps))
                return _orig(hidden_states, message)

            module.forward = types.MethodType(_mg_fwd, module)
            module._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 7. ShortConvolution (`Inkling2LoopShortConvolution`, zero-sync for ALL B >= 1 & padded conv_mask)
        elif (
            cls_name == "Inkling2LoopShortConvolution"
            and _inkling2_modeling is not None
            and not getattr(module, "_halo_compiled_wrapped", False)
        ):
            orig_fwd = module.forward
            c_sconv_mask = ops["sconv_mask_bsd"]
            c_sconv_post = ops["sconv_post"]
            denom = math.sqrt(module.conv_kernel_size + 1)

            def _sconv_fwd(
                self_m,
                hidden_states,
                dynamic_input=None,
                cache=None,
                conv_mask=None,
                cache_offset=0,
                _orig=orig_fwd,
                _c_mask=c_sconv_mask,
                _c=c_sconv_post,
                _denom=denom,
                _m=_inkling2_modeling,
                **kwargs,
            ):
                if (
                    cache is None
                    and hidden_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and not hasattr(self_m.conv1d, "_hf_hook")
                ):
                    positions = getattr(self_m, "document_positions", None)
                    b_size, s_len = hidden_states.shape[0], hidden_states.shape[1]
                    mask_ok = conv_mask is None or (conv_mask.ndim == 2 and conv_mask.shape == (b_size, s_len))
                    if (
                        mask_ok
                        and positions is not None
                        and positions.dim() == 2
                        and positions.shape[0] in (1, b_size)
                        and positions.shape[1] == s_len
                    ):
                        seq_idx = _batched_document_seq_idx(positions, b_size)
                        if conv_mask is None:
                            residual = hidden_states.float().contiguous()
                            x_bds = residual.transpose(1, 2)
                        else:
                            residual, masked_bsd = _c_mask(hidden_states, conv_mask)
                            if masked_bsd.stride(-1) != 1:
                                masked_bsd = masked_bsd.contiguous()
                            x_bds = masked_bsd.transpose(1, 2)
                        out = _m.causal_conv1d_fn(
                            x_bds,
                            self_m.conv1d.weight.squeeze(1),
                            self_m.conv1d.bias,
                            seq_idx=seq_idx,
                        )
                        return _c(out, residual, _denom, hidden_states.dtype)
                return _orig(
                    hidden_states,
                    dynamic_input,
                    cache=cache,
                    conv_mask=conv_mask,
                    cache_offset=cache_offset,
                    **kwargs,
                )

            module.forward = types.MethodType(_sconv_fwd, module)
            module._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 8. DynamicShortConvolution (`Inkling2LoopDynamicShortConvolution`, zero-sync for ALL B >= 1 & padded conv_mask)
        elif cls_name == "Inkling2LoopDynamicShortConvolution" and not getattr(
            module, "_halo_compiled_wrapped", False
        ):
            orig_fwd = module.forward
            c_dyn = ops["dyn_sconv_body"]
            c_dyn_masked = ops["dyn_sconv_body_masked"]
            ks = int(module.conv_kernel_size)
            nh = int(module.num_heads)
            denom = math.sqrt(2 * ks + 1)

            def _dyn_fwd(
                self_m,
                hidden_states,
                dynamic_input,
                cache=None,
                conv_mask=None,
                cache_offset=0,
                _orig=orig_fwd,
                _c=c_dyn,
                _c_masked=c_dyn_masked,
                _ks=ks,
                _nh=nh,
                _denom=denom,
                **kwargs,
            ):
                if (
                    cache is None
                    and hidden_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and type(self_m.weight_proj) is nn.Linear
                    and not hasattr(self_m.weight_proj.weight, "_local_tensor")
                    and not hasattr(self_m.static_weight, "_local_tensor")
                ):
                    positions = getattr(self_m, "document_positions", None)
                    b_size, s_len = hidden_states.shape[0], hidden_states.shape[1]
                    mask_ok = conv_mask is None or (conv_mask.ndim == 2 and conv_mask.shape == (b_size, s_len))
                    if (
                        mask_ok
                        and positions is not None
                        and positions.dim() == 2
                        and positions.shape[0] in (1, b_size)
                        and positions.shape[1] == s_len
                    ):
                        wmask = _batched_conv_window_mask(positions, b_size, _ks)
                        if conv_mask is None:
                            return _c(
                                hidden_states,
                                dynamic_input,
                                self_m.weight_proj.weight,
                                self_m.weight_proj.bias,
                                self_m.static_weight,
                                wmask,
                                _nh,
                                _ks,
                                _denom,
                            )
                        return _c_masked(
                            hidden_states,
                            dynamic_input,
                            self_m.weight_proj.weight,
                            self_m.weight_proj.bias,
                            self_m.static_weight,
                            wmask,
                            conv_mask,
                            _nh,
                            _ks,
                            _denom,
                        )
                return _orig(
                    hidden_states,
                    dynamic_input,
                    cache=cache,
                    conv_mask=conv_mask,
                    cache_offset=cache_offset,
                    **kwargs,
                )

            module.forward = types.MethodType(_dyn_fwd, module)
            module._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 9. TopKRouter (`Inkling2LoopTopKRouter`, sigmoid score_fn -> TF32 Tensor Core linear + compiled post-op)
        elif cls_name == "Inkling2LoopTopKRouter" and not getattr(module, "_halo_compiled_wrapped", False):
            if isinstance(getattr(module, "score_fn", None), nn.Sigmoid):
                orig_fwd = module.forward
                c_router = ops["topk_router"]
                c_router_post = ops["topk_router_post"]
                use_tf32_router = env_flag("HALO_FUSED_TF32_ROUTER", True)
                top_k = int(module.top_k)
                scale_f = float(module.routed_scaling_factor)

                def _router_fwd(
                    self_m,
                    hidden_states,
                    _orig=orig_fwd,
                    _c=c_router,
                    _c_post=c_router_post,
                    _use_tf32=use_tf32_router,
                    _tk=top_k,
                    _sf=scale_f,
                ):
                    if (
                        hidden_states.is_cuda
                        and not torch.compiler.is_compiling()
                        and not hasattr(self_m.weight, "_local_tensor")
                    ):
                        n_tokens = hidden_states.numel() // hidden_states.shape[-1]
                        if (
                            _use_tf32
                            and n_tokens >= 4096
                            and hidden_states.shape[-1] % 16 == 0
                            and self_m.weight.shape[0] <= 256
                        ):
                            logits = _FusedRouterLinearFn.apply(hidden_states, self_m.weight)
                            weights, indices = _c_post(logits, self_m.e_score_correction_bias, _tk, _sf)
                            return logits, weights, indices
                        return _c(hidden_states, self_m.weight, self_m.e_score_correction_bias, _tk, _sf)
                    return _orig(hidden_states)

                module.forward = types.MethodType(_router_fwd, module)
                module._halo_compiled_wrapped = True
                counts["regional_compile"] += 1

        # 10. MessageAttentionResidual (`Inkling2LoopMessageAttentionResidual` single-layer checkpoint-recompute path)
        elif cls_name == "Inkling2LoopMessageAttentionResidual" and not getattr(
            module, "_halo_compiled_wrapped", False
        ):
            orig_fwd = module.forward
            c_msg_single = ops["message_attn_res_single_prep"]
            use_fused_msg_mix_single = env_flag("HALO_FUSED_MSG_MIX", True)

            def _msg_res_fwd(
                self_m,
                block_states,
                partial_block_states,
                loop_layer_idx,
                _orig=orig_fwd,
                _c_single=c_msg_single,
                _use_mix=use_fused_msg_mix_single,
            ):
                if (
                    _use_mix
                    and partial_block_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and not hasattr(self_m.query, "_local_tensor")
                ):
                    num_loop_layers = self_m.query.shape[0]
                    # Keep hoisting cache hit / layer-0 hoist on `_orig` (which calls patched `_msg_all_dispatch`).
                    key = (id(block_states), id(partial_block_states))
                    cache = getattr(self_m, "_hoisted_message_cache", None)
                    cache_hit = (
                        num_loop_layers > 1
                        and cache is not None
                        and cache[0] == key
                        and 0 <= loop_layer_idx < len(cache[1])
                        and cache[1][loop_layer_idx] is not None
                    )
                    if (num_loop_layers > 1 and loop_layer_idx == 0) or cache_hit:
                        return _orig(block_states, partial_block_states, loop_layer_idx)
                    m_blocks = block_states.shape[-2] + 1
                    n_tokens = partial_block_states.numel() // partial_block_states.shape[-1]
                    if m_blocks <= 16 and n_tokens >= 4096:
                        queries = self_m.query[loop_layer_idx]
                        stacked_3d, weights = _c_single(
                            block_states, partial_block_states, queries, float(self_m.norm.eps)
                        )
                        num_msgs, hidden_size = queries.shape
                        return _FusedSmallKBatchMixFn.apply(weights, stacked_3d).view(
                            *partial_block_states.shape[:-1], num_msgs, hidden_size
                        )
                return _orig(block_states, partial_block_states, loop_layer_idx)

            module.forward = types.MethodType(_msg_res_fwd, module)
            module._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

    backbone._halo_regional_opts_installed = True
    if ops is not None and _inkling2_modeling is not None:
        backbone._halo_batched_conv_zero_sync = True
    logger.info(
        f"✓ Installed Inkling2Loop regional optimizations: "
        f"{counts['lora_addmm']} fused addmm LoRAs, {counts['regional_compile']} stateless compiled regions"
    )
    return counts


# ---------------------------------------------------------------------------
# 3. Full 48L Decoder Static CUDA Graph Capture & Replay
# ---------------------------------------------------------------------------


def _build_graphed_autograd_fn(
    fwd_graph: torch.cuda.CUDAGraph,
    bwd_graph: torch.cuda.CUDAGraph,
    static_user_inputs: tuple[torch.Tensor, ...],
    static_out: torch.Tensor,
    static_grad_out: torch.Tensor,
    static_grads: tuple[torch.Tensor | None, ...],
    n_user_inputs: int,
    clone_grads: bool,
):
    class _GraphedDecoderFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *all_inputs: torch.Tensor) -> torch.Tensor:
            for i in range(n_user_inputs):
                src = all_inputs[i]
                dst = static_user_inputs[i]
                if dst.data_ptr() != src.data_ptr():
                    dst.copy_(src)
            fwd_graph.replay()
            return static_out.detach()

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_out: torch.Tensor):
            if static_grad_out.data_ptr() != grad_out.data_ptr():
                static_grad_out.copy_(grad_out)
            bwd_graph.replay()
            if clone_grads:
                return tuple(g.detach().clone() if g is not None else None for g in static_grads)
            return tuple(g.detach() if g is not None else None for g in static_grads)

    return _GraphedDecoderFn


class _CapturedEntry:
    __slots__ = (
        "fwd_graph",
        "bwd_graph",
        "static_user_inputs",
        "static_out",
        "static_grad_out",
        "static_grads",
        "trainable_params",
        "pinned_meta_tensors",
        "fn_cls",
    )

    def __init__(
        self,
        fwd_graph,
        bwd_graph,
        static_user_inputs,
        static_out,
        static_grad_out,
        static_grads,
        trainable_params,
        clone_grads: bool,
        pinned_meta_tensors: tuple[torch.Tensor, ...] = (),
    ):
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.static_user_inputs = static_user_inputs
        self.static_out = static_out
        self.static_grad_out = static_grad_out
        self.static_grads = static_grads
        self.trainable_params = trainable_params
        self.pinned_meta_tensors = tuple(pinned_meta_tensors)
        self.fn_cls = _build_graphed_autograd_fn(
            fwd_graph,
            bwd_graph,
            static_user_inputs,
            static_out,
            static_grad_out,
            static_grads,
            len(static_user_inputs),
            clone_grads,
        )


def _find_inkling2_text_model(model: nn.Module) -> nn.Module | None:
    """Locate ``Inkling2LoopTextModel`` inside PEFT / conditional-generation wrappers."""
    for mod in model.modules():
        if type(mod).__name__ == "Inkling2LoopTextModel":
            return mod
    return None


def _layer_checkpoint_mask(text_model: nn.Module) -> tuple[tuple[bool, tuple[bool, ...] | None], ...]:
    layers = getattr(text_model, "layers", None)
    if not layers:
        return ((bool(getattr(text_model, "gradient_checkpointing", False)), None),)
    return tuple(
        (bool(getattr(layer, "gradient_checkpointing", False)), getattr(layer, "_halo_ckpt_pass_mask", None))
        for layer in layers
    )


def _any_layer_checkpointed(text_model: nn.Module) -> bool:
    return any(flag for flag, _ in _layer_checkpoint_mask(text_model))


def _is_memory_probe_active(text_model: nn.Module) -> bool:
    """True while ``StepMemoryProbe`` wraps any layer's ``_gradient_checkpointing_func`` (Step 2)."""
    for layer in getattr(text_model, "layers", ()):
        fn = getattr(layer, "_gradient_checkpointing_func", None)
        if fn is None:
            continue
        code = getattr(fn, "__code__", None)
        if code is not None and code.co_name == "measuring":
            return True
    return False


def _has_active_dropout(text_model: nn.Module) -> bool:
    """Check once whether any submodule has non-zero dropout (required to be False for ``preserve_rng_state=False``)."""
    cached = getattr(text_model, "_halo_has_active_dropout", None)
    if cached is not None:
        return bool(cached)
    has_drop = False
    for mod in text_model.modules():
        if isinstance(mod, nn.Dropout) and getattr(mod, "p", 0.0) > 0.0:
            has_drop = True
            break
        if float(getattr(mod, "attention_dropout", 0.0) or 0.0) > 0.0:
            has_drop = True
            break
    text_model._halo_has_active_dropout = has_drop
    return has_drop


@contextlib.contextmanager
def _graph_safe_checkpoint_context(backbone: nn.Module):
    """Temporarily swap checkpointed layers' ``_gradient_checkpointing_func`` to non-reentrant
    ``preserve_rng_state=False, determinism_check='none'`` (preserving any existing ``context_fn``
    such as Op-SAC and ``RecomputeScope``) so both ``fwd_graph`` and ``bwd_graph`` capture cleanly
    into ONE shared CUDA Graph pool via ``torch.autograd.grad``."""
    saved: list[tuple[nn.Module, Any]] = []
    try:
        for layer in getattr(backbone, "layers", ()):
            if not bool(getattr(layer, "gradient_checkpointing", False)):
                continue
            orig_fn = getattr(layer, "_gradient_checkpointing_func", None)
            if orig_fn is None:
                continue
            saved.append((layer, orig_fn))
            inner = orig_fn
            while (wrapped := getattr(inner, "__wrapped__", None)) is not None:
                inner = wrapped
            kw = dict(getattr(inner, "keywords", {}) or {})
            ckpt_kwargs: dict[str, Any] = {
                "use_reentrant": False,
                "preserve_rng_state": False,
                "determinism_check": "none",
            }
            if kw.get("context_fn") is not None:
                ckpt_kwargs["context_fn"] = kw["context_fn"]
            new_fn: Any = functools.partial(torch.utils.checkpoint.checkpoint, **ckpt_kwargs)
            new_fn = scoped_checkpoint_func(new_fn)
            pass_mask = getattr(layer, "_halo_ckpt_pass_mask", None)
            if pass_mask is not None:
                new_fn = make_pass_selective_checkpoint(new_fn, pass_mask)
            layer._gradient_checkpointing_func = new_fn
        yield
    finally:
        for layer, orig_fn in saved:
            layer._gradient_checkpointing_func = orig_fn


def _is_hf_input_require_grad_hook(hook: Any) -> bool:
    return getattr(hook, "__name__", "") == "make_inputs_require_grads" and str(
        getattr(hook, "__module__", "")
    ).startswith("transformers.")


def _can_run_embed_in_graph(backbone: nn.Module) -> bool:
    """True when ``backbone.embed_tokens`` is a frozen, hook-free module safe to run inside ``fwd_graph``."""
    embed_mod = getattr(backbone, "embed_tokens", None)
    if not isinstance(embed_mod, nn.Module):
        return False
    for param in embed_mod.parameters():
        if param.requires_grad or hasattr(param, "_local_tensor"):
            return False
    for mod in embed_mod.modules():
        fwd_hooks = getattr(mod, "_forward_hooks", None)
        if fwd_hooks and not all(_is_hf_input_require_grad_hook(h) for h in fwd_hooks.values()):
            return False
        if getattr(mod, "_forward_pre_hooks", None) or hasattr(mod, "_hf_hook"):
            return False
    return True


def _build_causal_mask_mapping(
    backbone: nn.Module,
    b_size: int,
    seq_len: int,
    attention_mask: torch.Tensor | dict | None,
    position_ids: torch.Tensor,
    inputs_embeds_fn,
) -> dict[str, torch.Tensor | None]:
    """Precompute ``causal_mask_mapping`` OUTSIDE the CUDA graph (``B == 1`` uses ``attention_mask.all()`` check)."""
    if isinstance(attention_mask, dict):
        return attention_mask
    if attention_mask is None:
        return {"full_attention": None, "sliding_attention": None, "linear_attention": None}

    cfg = getattr(backbone, "config", None)
    attn_impl = getattr(cfg, "_attn_implementation", None)
    if (
        attn_impl == "inkling2_relative_flex"
        and attention_mask.ndim == 2
        and attention_mask.shape[0] == b_size
        and attention_mask.shape[1] >= seq_len
    ):
        mask_2d = attention_mask[:, -seq_len:]
        if b_size == 1:
            cached_all_ones = lookup_cpu_mask_all_ones(attention_mask) if attention_mask.shape[1] == seq_len else None
            all_ones = cached_all_ones if cached_all_ones is not None else bool(mask_2d.all())
            if all_ones:
                return {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        if not mask_2d.is_contiguous():
            mask_2d = mask_2d.contiguous()
        return {"full_attention": mask_2d, "sliding_attention": mask_2d, "linear_attention": mask_2d}

    if _inkling2_loop_modeling is None:
        raise RuntimeError("transformers Inkling2Loop modeling module unavailable for causal mask construction")

    mask_kwargs = {
        "config": backbone.config,
        "inputs_embeds": inputs_embeds_fn(),
        "attention_mask": attention_mask,
        "cache": None,
        "position_ids": position_ids,
    }
    return {
        "full_attention": _inkling2_loop_modeling.create_causal_mask(**mask_kwargs),
        "sliding_attention": _inkling2_loop_modeling.create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": _inkling2_loop_modeling.create_recurrent_attention_mask(**mask_kwargs),
    }


def _seed_bgt1_nonpacked_cache(pos: torch.Tensor) -> None:
    """For ``B > 1`` non-packed batches when regional convs are off, pre-populate ``_restarts_cache[pos] = False``
    so ``_layer_crossing_taps`` never runs ``positions_restart`` (D2H sync) inside graph capture."""
    tbl = getattr(ink2, "_restarts_cache", None)
    if isinstance(tbl, dict) and hasattr(ink2, "_tensor_cache_set"):
        ink2._tensor_cache_set(tbl, pos, False)


def _clear_pos_caches(pos: torch.Tensor) -> None:
    """Drop capture-scoped Python dict references to graph-private-pool tensors derived from ``pos``."""
    clear_capture_bounds_cache()
    _clear_capture_batch_caches()
    tid = id(pos)
    for attr in (
        "_seq_idx_cache",
        "_conv_window_mask_cache",
        "_restarts_cache",
        "_crossing_taps_cache",
    ):
        tbl = getattr(ink2, attr, None)
        if isinstance(tbl, dict):
            tbl.pop(tid, None)


_GET_REQUIRES_GRAD = operator.attrgetter("requires_grad")


def _resolve_cached_trainable_params(
    model: nn.Module,
    cached_slot: list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[int, ...]] | None],
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[int, ...]]:
    """Return ``(trainable_params, frozen_params, param_sig)`` using ``cached_slot`` when valid.

    Validates BOTH that every cached trainable param still has ``requires_grad=True`` AND that no cached frozen
    param flipped ``requires_grad=True`` mid-run (checked in C via ``map(_GET_REQUIRES_GRAD, ...)``). Invalidates
    ``cached_slot[0]`` and re-walks ``model.parameters()`` on any mismatch.
    """
    cached_t = cached_slot[0]
    if (
        cached_t is not None
        and all(map(_GET_REQUIRES_GRAD, cached_t[0]))
        and not any(map(_GET_REQUIRES_GRAD, cached_t[1]))
    ):
        return cached_t
    all_params = tuple(model.parameters())
    trainable_params = tuple(p for p in all_params if p.requires_grad)
    frozen_params = tuple(p for p in all_params if not p.requires_grad)
    param_sig = tuple(id(p) for p in trainable_params)
    if cached_t is not None:
        cached_slot[0] = None
    return trainable_params, frozen_params, param_sig


def _install_inkling2_mm_embed_bypass(model: nn.Module, backbone: nn.Module) -> None:
    """Bypass eager ``embed_tokens`` in ``Inkling2LoopModel.forward`` on text-only small-batch calls so ``embed_in_graph`` runs inside ``fwd_graph``."""
    module: nn.Module | None = None
    for mod in model.modules():
        if (
            getattr(mod, "language_model", None) is backbone
            and hasattr(mod, "get_input_embeddings")
            and type(mod).__name__.startswith(("Inkling2", "Inkling"))
        ):
            module = mod
            break
    if module is None or getattr(module, "_halo_embed_bypass_installed", False):
        return
    orig_mm_fwd = module.forward

    def fast_mm_forward(
        *args,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (
            not args
            and input_ids is not None
            and inputs_embeds is None
            and pixel_values is None
            and image_grid_thw is None
            and mm_encoder_outputs is None
            and cache is None
            and not use_cache
            and kwargs.get("past_key_values") is None
            and _inkling2_loop_modeling is not None
            and getattr(backbone, "_halo_cuda_graph_installed", False)
            and backbone.training
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not getattr(module, "_forward_hooks", None)
            and not getattr(module, "_forward_pre_hooks", None)
            and not hasattr(module, "_hf_hook")
            and env_flag("HALO_DECODER_CUDA_GRAPHS_EMBED", True)
            and input_ids.is_cuda
            and (input_ids.shape[0] * input_ids.shape[1]) <= env_int("HALO_DECODER_CUDA_GRAPHS_EMBED_MAX_TOKENS", 2048)
            and module.get_input_embeddings() is getattr(backbone, "embed_tokens", None)
            and _can_run_embed_in_graph(backbone)
            and not _has_unsupported_standard_kwargs(
                {k: v for k, v in kwargs.items() if k in _MULTIMODAL_ACTIVE_KWARGS}
            )
            and kwargs.get("return_dict", True) is not False
        ):
            outputs = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=None,
                use_cache=False,
                **kwargs,
            )
            return _inkling2_loop_modeling.Inkling2LoopModelOutputWithPast(
                last_hidden_state=outputs.last_hidden_state,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=None,
                video_outputs=None,
                router_logits=outputs.router_logits,
            )
        return orig_mm_fwd(
            *args,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    module.forward = fast_mm_forward
    module._halo_embed_bypass_installed = True


def install_inkling2_decoder_cuda_graphs(
    model: nn.Module,
    *,
    clone_grads: bool = False,
) -> bool:
    """Install regional optimizations + static-shape 48L decoder CUDA Graph capture on ``Inkling2LoopTextModel``."""
    if not is_sm120_gpu():
        return False

    backbone = _find_inkling2_text_model(model)
    if backbone is None:
        return False

    # Install fused addmm LoRA + regional stateless torch.compile even if CUDA graphs are toggled off.
    install_inkling2_regional_optimizations(backbone)

    if not env_flag("HALO_DECODER_CUDA_GRAPHS", True):
        return False
    if getattr(backbone, "_halo_cuda_graph_installed", False):
        return True

    orig_forward = backbone.forward
    # key -> int (eager warmup count) | _CapturedEntry | _FAILED
    _graph_cache: dict[tuple, Any] = {}
    _arange_pos_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
    _last_ckpt_state: list[tuple[Any, str | None] | None] = [None]
    # Lazily cached ONLY after a CUDA Graph capture succeeds so steady-state replay checks cached trainable/frozen
    # tuples in C (~0.03 ms) instead of walking all ~3,146 submodules via `self.parameters()` (~4.3-5.3 ms/step).
    _cached_trainable: list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[int, ...]] | None] = [None]

    def _release_captured_graphs() -> None:
        had_captured = any(isinstance(v, _CapturedEntry) for v in _graph_cache.values())
        _graph_cache.clear()
        _arange_pos_cache.clear()
        _cached_trainable[0] = None
        clear_capture_bounds_cache()
        _clear_capture_batch_caches()
        if had_captured and torch.cuda.is_available():
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            invalidate_vram_free_cache()

    def _capture_entry(
        primary_input: torch.Tensor,
        embed_in_graph: bool,
        position_ids: torch.Tensor,
        full_mask: torch.Tensor | None,
        sliding_mask: torch.Tensor | None,
        linear_mask: torch.Tensor | None,
        seed_bgt1_nonpacked: bool,
        use_ckpt_graph: bool,
        trainable_params: tuple[torch.Tensor, ...],
    ) -> _CapturedEntry:
        device = primary_input.device
        if not trainable_params:
            raise RuntimeError("No trainable parameters inside Inkling2LoopTextModel")

        # Release prior step's default-stream cached activation blocks BEFORE side-stream warmup so
        # side-stream allocations reuse device memory cleanly instead of double-reserving activation VRAM.
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        # Separate warmup tensors so `s_pos` enters `torch.cuda.graph` completely fresh for
        # `_batched_document_seq_idx`, `_batched_conv_window_mask`, and `_capture_bounds_cache`.
        if embed_in_graph:
            w_input_ids = primary_input.detach().clone()
            w_embeds = None
        else:
            w_input_ids = None
            w_embeds = primary_input.detach().clone().requires_grad_(primary_input.requires_grad)
        w_pos = position_ids.detach().clone()
        if seed_bgt1_nonpacked:
            _seed_bgt1_nonpacked_cache(w_pos)
        w_full = full_mask.detach().clone() if full_mask is not None else None
        w_sliding = (
            w_full
            if sliding_mask is full_mask
            else (sliding_mask.detach().clone() if sliding_mask is not None else None)
        )
        w_linear = (
            w_full
            if linear_mask is full_mask
            else (
                w_sliding
                if linear_mask is sliding_mask
                else (linear_mask.detach().clone() if linear_mask is not None else None)
            )
        )
        w_mask_map = {"full_attention": w_full, "sliding_attention": w_sliding, "linear_attention": w_linear}
        w_grad_targets = ([w_embeds] if (w_embeds is not None and w_embeds.requires_grad) else []) + list(
            trainable_params
        )

        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else torch.bfloat16
        ckpt_ctx = _graph_safe_checkpoint_context(backbone) if use_ckpt_graph else contextlib.nullcontext()
        aux_stream = _ensure_aux_stream(device)

        # 1 side-stream warmup iteration to initialize side-stream & aux-stream cuBLAS/Triton handles without mutating p.grad.
        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with (
                ckpt_ctx,
                torch.cuda.stream(side_stream),
                _in_graph_dual_stream_scope(aux_stream is not None),
                torch.amp.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype, cache_enabled=False),
            ):
                if use_ckpt_graph:
                    reset_pass_checkpoint_counters(backbone)
                if embed_in_graph:
                    with torch.no_grad():
                        w_emb_run = backbone.embed_tokens(w_input_ids).detach()
                else:
                    w_emb_run = w_embeds
                w_out = orig_forward(
                    input_ids=None,
                    attention_mask=w_mask_map,
                    position_ids=w_pos,
                    cache=None,
                    inputs_embeds=w_emb_run,
                    use_cache=False,
                ).last_hidden_state
                w_grad_out = torch.zeros_like(w_out)
                _ = torch.autograd.grad(w_out, w_grad_targets, grad_outputs=w_grad_out, allow_unused=True)
                if aux_stream is not None:
                    side_stream.wait_stream(aux_stream)
                del (
                    w_out,
                    w_grad_out,
                    w_emb_run,
                    w_embeds,
                    w_input_ids,
                    w_full,
                    w_sliding,
                    w_linear,
                    w_mask_map,
                    w_grad_targets,
                )
        finally:
            _clear_pos_caches(w_pos)
            del w_pos
        torch.cuda.current_stream(device).wait_stream(side_stream)
        if aux_stream is not None:
            torch.cuda.current_stream(device).wait_stream(aux_stream)
        torch.cuda.synchronize(device)
        # Return warmup activation blocks before reserving the private CUDA Graph pool.
        torch.cuda.empty_cache()

        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < _MIN_FREE_VRAM_BYTES:
            raise RuntimeError(
                f"Insufficient free VRAM after empty_cache ({free_bytes / 2**30:.1f} GiB < "
                f"{_MIN_FREE_VRAM_BYTES / 2**30:.1f} GiB)"
            )

        # Fresh static input tensors for capture (never seen during warmup).
        if embed_in_graph:
            s_input_ids = primary_input.detach().clone()
            s_embeds = None
            static_user: list[torch.Tensor] = [s_input_ids]
        else:
            s_input_ids = None
            s_embeds = primary_input.detach().clone().requires_grad_(primary_input.requires_grad)
            static_user = [s_embeds]
        s_pos = position_ids.detach().clone()
        static_user.append(s_pos)
        if seed_bgt1_nonpacked:
            _seed_bgt1_nonpacked_cache(s_pos)

        s_full = full_mask.detach().clone() if full_mask is not None else None
        if s_full is not None:
            static_user.append(s_full)
        if sliding_mask is full_mask:
            s_sliding = s_full
        elif sliding_mask is not None:
            s_sliding = sliding_mask.detach().clone()
            static_user.append(s_sliding)
        else:
            s_sliding = None

        if linear_mask is full_mask:
            s_linear = s_full
        elif linear_mask is sliding_mask:
            s_linear = s_sliding
        elif linear_mask is not None:
            s_linear = linear_mask.detach().clone()
            static_user.append(s_linear)
        else:
            s_linear = None

        static_mask_map = {
            "full_attention": s_full,
            "sliding_attention": s_sliding,
            "linear_attention": s_linear,
        }

        grad_targets: list[torch.Tensor] = []
        target_slots: list[int] = []
        for idx, t in enumerate(static_user):
            if t.requires_grad:
                grad_targets.append(t)
                target_slots.append(idx)
        param_offset = len(static_user)
        for idx, p in enumerate(trainable_params):
            grad_targets.append(p)
            target_slots.append(param_offset + idx)
        total_slots = len(static_user) + len(trainable_params)

        def _run_fwd() -> torch.Tensor:
            if embed_in_graph:
                with torch.no_grad():
                    embeds = backbone.embed_tokens(s_input_ids).detach()
            else:
                embeds = s_embeds
            out = orig_forward(
                input_ids=None,
                attention_mask=static_mask_map,
                position_ids=s_pos,
                cache=None,
                inputs_embeds=embeds,
                use_cache=False,
            )
            return out.last_hidden_state

        pool = torch.cuda.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        capture_ckpt_ctx = _graph_safe_checkpoint_context(backbone) if use_ckpt_graph else contextlib.nullcontext()
        try:
            with (
                capture_ckpt_ctx,
                _in_graph_dual_stream_scope(aux_stream is not None),
                record_lora_tile_meta_refs() as captured_meta_refs,
                torch.amp.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype, cache_enabled=False),
            ):
                if use_ckpt_graph:
                    reset_pass_checkpoint_counters(backbone)
                with torch.cuda.graph(fwd_graph, pool=pool):
                    static_out = _run_fwd()

                static_out_detached = static_out.detach()
                static_grad_out = torch.zeros_like(static_out_detached)
                with torch.cuda.graph(bwd_graph, pool=pool):
                    raw_grads = torch.autograd.grad(
                        static_out, grad_targets, grad_outputs=static_grad_out, allow_unused=True
                    )
                # Drop autograd graph handle immediately so CheckpointFrames are released before headroom check.
                del static_out
        finally:
            # Drop all capture-scoped Python cache references so nothing holds graph-pool tensors outside the entry.
            _clear_pos_caches(s_pos)

        pinned_meta_tensors = tuple({id(t): t for t in captured_meta_refs}.values())
        del captured_meta_refs

        if use_ckpt_graph:
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            reserved_bytes = torch.cuda.memory_reserved(device)
            if reserved_bytes > int(total_bytes * _MAX_POST_CAPTURE_RESERVED_FRACTION):
                del (
                    fwd_graph,
                    bwd_graph,
                    raw_grads,
                    static_out_detached,
                    static_grad_out,
                    static_user,
                    pinned_meta_tensors,
                )
                raise RuntimeError(
                    f"Checkpointed CUDA Graph reserved VRAM {reserved_bytes / 2**30:.2f} GiB exceeds "
                    f"{_MAX_POST_CAPTURE_RESERVED_FRACTION * 100:.0f}% safety ceiling "
                    f"({total_bytes / 2**30:.2f} GiB total)"
                )

        invalidate_vram_free_cache(device)
        full_grads: list[torch.Tensor | None] = [None] * total_slots
        for slot, g in zip(target_slots, raw_grads, strict=True):
            full_grads[slot] = g

        return _CapturedEntry(
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            static_user_inputs=tuple(static_user),
            static_out=static_out_detached,
            static_grad_out=static_grad_out,
            static_grads=tuple(full_grads),
            trainable_params=trainable_params,
            clone_grads=clone_grads,
            pinned_meta_tensors=pinned_meta_tensors,
        )

    def graphed_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        ckpt_mask = _layer_checkpoint_mask(self)
        any_ckpt = any(flag for flag, _ in ckpt_mask)
        comp_override = getattr(self, "_halo_act_compress_override", None)
        replay_override = get_runtime_moe_expert_replay_override()
        ckpt_state = (ckpt_mask, comp_override, replay_override)
        if _last_ckpt_state[0] is not None and ckpt_state != _last_ckpt_state[0]:
            # Dynamic checkpointing, COAT, or expert-replay override changed: release old graph pool immediately.
            _release_captured_graphs()
        _last_ckpt_state[0] = ckpt_state

        allow_ckpt_graph = env_flag("HALO_DECODER_CUDA_GRAPHS_CKPT", True) and not _has_active_dropout(self)
        probe_active = _is_memory_probe_active(self)

        cfg = getattr(self, "config", None)
        eff_use_cache = bool(use_cache if use_cache is not None else getattr(cfg, "use_cache", False))
        eff_router_logits = bool(
            kwargs.get("output_router_logits")
            if kwargs.get("output_router_logits") is not None
            else getattr(cfg, "output_router_logits", False)
        )
        eff_attentions = bool(
            kwargs.get("output_attentions")
            if kwargs.get("output_attentions") is not None
            else getattr(cfg, "output_attentions", False)
        )
        eff_hidden_states = bool(
            kwargs.get("output_hidden_states")
            if kwargs.get("output_hidden_states") is not None
            else getattr(cfg, "output_hidden_states", False)
        )

        if (
            probe_active
            or (any_ckpt and not allow_ckpt_graph)
            or not self.training
            or not torch.is_grad_enabled()
            or cache is not None
            or kwargs.get("past_key_values") is not None
            or eff_use_cache
            or eff_router_logits
            or eff_attentions
            or eff_hidden_states
            or kwargs.get("return_dict", True) is False
            or torch.compiler.is_compiling()
            or (inputs_embeds is not None and not inputs_embeds.is_cuda)
            or (input_ids is not None and not input_ids.is_cuda)
        ):
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        embed_in_graph = (
            env_flag("HALO_DECODER_CUDA_GRAPHS_EMBED", True)
            and inputs_embeds is None
            and input_ids is not None
            and (input_ids.shape[0] * input_ids.shape[1]) <= env_int("HALO_DECODER_CUDA_GRAPHS_EMBED_MAX_TOKENS", 2048)
            and _can_run_embed_in_graph(self)
        )
        if embed_in_graph:
            assert input_ids is not None
            b_size, seq_len = input_ids.shape[0], input_ids.shape[1]
            in_device = input_ids.device
            lazy_embeds: list[torch.Tensor | None] = [None]

            def _ensure_embeds() -> torch.Tensor:
                if lazy_embeds[0] is None:
                    lazy_embeds[0] = self.embed_tokens(input_ids)
                return lazy_embeds[0]

            def _eager_fallback_inputs() -> tuple[torch.Tensor | None, torch.Tensor | None]:
                if any_ckpt:
                    return None, _ensure_embeds()
                return input_ids, None
        else:
            from_frozen_embed = False
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
                embed_w = getattr(getattr(self, "embed_tokens", None), "weight", None)
                from_frozen_embed = input_ids is not None and embed_w is not None and not embed_w.requires_grad

            raw_inputs_embeds = inputs_embeds
            if (
                from_frozen_embed
                and inputs_embeds.is_leaf
                and inputs_embeds.grad_fn is None
                and inputs_embeds.requires_grad
            ):
                graph_inputs_embeds = inputs_embeds.detach()
                if not any_ckpt:
                    raw_inputs_embeds = graph_inputs_embeds
            else:
                graph_inputs_embeds = inputs_embeds
            b_size, seq_len = graph_inputs_embeds.shape[0], graph_inputs_embeds.shape[1]
            in_device = graph_inputs_embeds.device

            def _ensure_embeds() -> torch.Tensor:
                return graph_inputs_embeds

            def _eager_fallback_inputs() -> tuple[torch.Tensor | None, torch.Tensor | None]:
                return None, raw_inputs_embeds

        pos_was_none = position_ids is None
        if pos_was_none:
            pos_key = (seq_len, in_device)
            position_ids = _arange_pos_cache.get(pos_key)
            if position_ids is None:
                position_ids = torch.arange(pos_key[0], device=pos_key[1]).unsqueeze(0)
                if len(_arange_pos_cache) < 8:
                    _arange_pos_cache[pos_key] = position_ids

        # When batched zero-sync convs are installed, BOTH B == 1 and B > 1 compute document boundaries purely on GPU
        # with ZERO `positions_restart` D2H syncs. Only fall back to the host restart check if regional convs are off.
        batched_conv_zero_sync = bool(getattr(self, "_halo_batched_conv_zero_sync", False))
        b_is_one = b_size == 1 and position_ids.shape[0] == 1
        seed_bgt1_nonpacked = False
        if not b_is_one and not batched_conv_zero_sync:
            if not pos_was_none and bool(positions_restart(position_ids)):
                fb_ids, fb_embs = _eager_fallback_inputs()
                return orig_forward(
                    input_ids=fb_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=fb_embs,
                    use_cache=False,
                    **kwargs,
                )
            seed_bgt1_nonpacked = True

        mask_map = _build_causal_mask_mapping(self, b_size, seq_len, attention_mask, position_ids, _ensure_embeds)
        full_mask = mask_map.get("full_attention")
        sliding_mask = mask_map.get("sliding_attention")
        linear_mask = mask_map.get("linear_attention")

        if getattr(self, "_forward_hooks", None) or getattr(self, "_forward_pre_hooks", None):
            fb_ids, fb_embs = _eager_fallback_inputs()
            return orig_forward(
                input_ids=fb_ids,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=fb_embs,
                use_cache=False,
                **kwargs,
            )

        trainable_params, frozen_params, param_sig = _resolve_cached_trainable_params(self, _cached_trainable)

        primary_in = input_ids if embed_in_graph else graph_inputs_embeds
        assert primary_in is not None
        key = (
            embed_in_graph,
            tuple(primary_in.shape),
            primary_in.dtype,
            bool(primary_in.requires_grad),
            tuple(position_ids.shape),
            position_ids.dtype,
            seed_bgt1_nonpacked,
            ckpt_mask,
            comp_override,
            replay_override,
            param_sig,
            tuple(full_mask.shape) if full_mask is not None else None,
            sliding_mask is full_mask,
            tuple(sliding_mask.shape) if sliding_mask is not None else None,
            linear_mask is full_mask,
            linear_mask is sliding_mask,
            tuple(linear_mask.shape) if linear_mask is not None else None,
        )

        entry = _graph_cache.get(key)
        if entry is _FAILED:
            fb_ids, fb_embs = _eager_fallback_inputs()
            return orig_forward(
                input_ids=fb_ids,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=fb_embs,
                use_cache=False,
                **kwargs,
            )

        # First step for a given (shape, ckpt_mask): run 1 eager warmup step to compile kernels & caches.
        if entry is None:
            if len(_graph_cache) >= _MAX_CACHED_SHAPES:
                fb_ids, fb_embs = _eager_fallback_inputs()
                return orig_forward(
                    input_ids=fb_ids,
                    attention_mask=mask_map,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=fb_embs,
                    use_cache=False,
                    **kwargs,
                )
            _graph_cache[key] = 1
            fb_ids, fb_embs = _eager_fallback_inputs()
            return orig_forward(
                input_ids=fb_ids,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=fb_embs,
                use_cache=False,
                **kwargs,
            )

        # Second step for this (shape, ckpt_mask): capture fwd + bwd CUDA Graphs!
        if isinstance(entry, int):
            try:
                entry = _capture_entry(
                    primary_in,
                    embed_in_graph,
                    position_ids,
                    full_mask,
                    sliding_mask,
                    linear_mask,
                    seed_bgt1_nonpacked,
                    use_ckpt_graph=any_ckpt,
                    trainable_params=trainable_params,
                )
                _cached_trainable[0] = (trainable_params, frozen_params, param_sig)
                _graph_cache[key] = entry
                ckpt_phys = sum(1 for flag, _ in ckpt_mask if flag)
                logger.info(
                    f"✓ Captured 48L Inkling2LoopTextModel CUDA Graph for shape={(b_size, seq_len)} "
                    f"(embed_in_graph={embed_in_graph}, ckpt_phys={ckpt_phys}/{len(ckpt_mask)}, "
                    f"{len(entry.trainable_params)} trainable params, clone_grads={clone_grads})"
                )
            except Exception as exc:
                logger.warning(
                    f"Inkling2LoopTextModel CUDA Graph capture skipped for shape={(b_size, seq_len)} "
                    f"(ckpt_phys={sum(1 for flag, _ in ckpt_mask if flag)}/{len(ckpt_mask)}, falling back to eager): "
                    f"{type(exc).__name__}: {exc}"
                )
                _graph_cache[key] = _FAILED
                clear_capture_bounds_cache()
                _clear_capture_batch_caches()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                fb_ids, fb_embs = _eager_fallback_inputs()
                return orig_forward(
                    input_ids=fb_ids,
                    attention_mask=mask_map,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=fb_embs,
                    use_cache=False,
                    **kwargs,
                )

        live_user: list[torch.Tensor] = [primary_in, position_ids]
        if full_mask is not None:
            live_user.append(full_mask)
        if sliding_mask is not None and sliding_mask is not full_mask:
            live_user.append(sliding_mask)
        if linear_mask is not None and linear_mask is not full_mask and linear_mask is not sliding_mask:
            live_user.append(linear_mask)

        last_hidden = entry.fn_cls.apply(*live_user, *entry.trainable_params)
        return MoeModelOutputWithPast(last_hidden_state=last_hidden, cache=None)

    backbone.forward = types.MethodType(graphed_forward, backbone)
    backbone._halo_cuda_graph_installed = True
    _install_inkling2_mm_embed_bypass(model, backbone)
    return True


_SAFE_STANDARD_DECODER_KWARGS = frozenset(
    {"past_key_values", "output_router_logits", "output_attentions", "output_hidden_states", "return_dict"}
)
_MULTIMODAL_ACTIVE_KWARGS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "input_values",
    "input_values_mask",
    "mm_encoder_outputs",
)


class StandardCausalDecoderAdapter:
    """Adapter generalizing static-shape CUDA Graph capture to standard HF causal/multimodal text decoders."""

    def __init__(self, backbone: nn.Module, *, mm_parent: nn.Module | None = None) -> None:
        self.backbone = backbone
        self.mm_parent = mm_parent
        cfg = getattr(backbone, "config", None)
        raw_layer_types = getattr(cfg, "layer_types", None)
        self.layer_types: tuple[str, ...] | None = tuple(raw_layer_types) if raw_layer_types else None
        self.has_layer_types = self.layer_types is not None
        raw_rope_theta = getattr(cfg, "layer_rope_theta", None)
        self.layer_rope_theta: tuple[float | int, ...] | None = tuple(raw_rope_theta) if raw_rope_theta else None
        self.is_moe = bool(cfg is not None and (hasattr(cfg, "num_local_experts") or hasattr(cfg, "num_experts")))

    @classmethod
    def find_backbone(cls, model: nn.Module) -> StandardCausalDecoderAdapter | None:
        """Locate a standard HF text decoder backbone (``.layers``, ``.embed_tokens``, ``.norm``, ``.rotary_emb``)."""
        backbone: nn.Module | None = None
        for mod in model.modules():
            if type(mod).__name__.startswith(("Inkling2", "InklingText")):
                continue
            layers = getattr(mod, "layers", None)
            if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
                continue
            if not isinstance(getattr(mod, "embed_tokens", None), nn.Module):
                continue
            if not isinstance(getattr(mod, "norm", None), nn.Module):
                continue
            if not isinstance(getattr(mod, "rotary_emb", None), nn.Module):
                continue
            if getattr(mod, "config", None) is None:
                continue
            if hasattr(mod, "vision_tower") or hasattr(mod, "visual"):
                continue
            try:
                params = inspect.signature(mod.forward).parameters
            except (TypeError, ValueError):
                continue
            if not {"input_ids", "attention_mask", "position_ids", "inputs_embeds", "use_cache"} <= set(params):
                continue
            backbone = mod
            break
        if backbone is None:
            return None

        mm_parent: nn.Module | None = None
        for mod in model.modules():
            if getattr(mod, "language_model", None) is backbone:
                try:
                    p_params = inspect.signature(mod.forward).parameters
                except (TypeError, ValueError):
                    p_params = {}
                if "pixel_values" in p_params:
                    mm_parent = mod
                    break
        return cls(backbone, mm_parent=mm_parent)

    def build_mask_mapping(
        self,
        attention_mask: torch.Tensor | dict | None,
        position_ids: torch.Tensor,
        inputs_embeds_fn,
    ) -> dict[str, torch.Tensor | None] | None:
        """Precompute SWA/Full causal masks outside CUDA Graph capture; return ``None`` if unsupported."""
        if isinstance(attention_mask, dict):
            if any(v is not None and not isinstance(v, torch.Tensor) for v in attention_mask.values()):
                return None
            return attention_mask

        from transformers.masking_utils import (  # noqa: PLC0415
            create_causal_mask,
            create_sliding_window_causal_mask,
        )

        if self.layer_types is not None and any(
            lt not in ("full_attention", "sliding_attention") for lt in self.layer_types
        ):
            return None

        mask_kwargs = {
            "config": self.backbone.config,
            "inputs_embeds": inputs_embeds_fn(),
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": position_ids,
        }
        mask_map: dict[str, torch.Tensor | None] = {"full_attention": create_causal_mask(**mask_kwargs)}
        if self.layer_types is not None and "sliding_attention" in self.layer_types:
            mask_map["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        if any(v is not None and not isinstance(v, torch.Tensor) for v in mask_map.values()):
            return None
        return mask_map

    def run_backbone(
        self,
        orig_forward,
        embeds: torch.Tensor,
        position_ids: torch.Tensor,
        static_mask_map: dict[str, torch.Tensor | None],
    ) -> torch.Tensor:
        """Execute one decoder forward inside CUDA Graph capture."""
        if self.has_layer_types:
            return orig_forward(
                input_ids=None,
                attention_mask=static_mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=embeds,
                use_cache=False,
            ).last_hidden_state

        hidden_states = embeds
        position_embeddings = self.backbone.rotary_emb(hidden_states, position_ids)
        num_layers = getattr(self.backbone.config, "num_hidden_layers", len(self.backbone.layers))
        full_mask = static_mask_map.get("full_attention")
        for idx, decoder_layer in enumerate(self.backbone.layers[:num_layers]):
            pos_emb = position_embeddings if (self.layer_rope_theta is None or self.layer_rope_theta[idx]) else None
            out = decoder_layer(
                hidden_states,
                attention_mask=full_mask,
                position_embeddings=pos_emb,
                position_ids=position_ids,
                cache=None,
            )
            hidden_states = out[0] if isinstance(out, tuple) else out
        return self.backbone.norm(hidden_states)

    def make_output(self, last_hidden: torch.Tensor):
        if self.is_moe:
            return MoeModelOutputWithPast(last_hidden_state=last_hidden, cache=None)
        return BaseModelOutputWithPast(last_hidden_state=last_hidden, cache=None)


def _install_mm_parent_guard(module: nn.Module, backbone: nn.Module) -> None:
    """Force eager fallback on ``backbone`` whenever a multimodal wrapper call passes vision/audio inputs."""
    if getattr(module, "_halo_mm_guard_installed", False):
        return
    orig_mm_forward = module.forward

    def guarded_mm_forward(self, *args, **kwargs):
        has_mm = any(kwargs.get(k) is not None for k in _MULTIMODAL_ACTIVE_KWARGS)
        if not has_mm:
            return orig_mm_forward(*args, **kwargs)
        prev = getattr(backbone, "_halo_mm_eager_fallback", False)
        backbone._halo_mm_eager_fallback = True
        try:
            return orig_mm_forward(*args, **kwargs)
        finally:
            backbone._halo_mm_eager_fallback = prev

    module.forward = types.MethodType(guarded_mm_forward, module)
    module._halo_mm_guard_installed = True


def _has_unsupported_standard_kwargs(kwargs: dict[str, Any]) -> bool:
    for k, v in kwargs.items():
        if k in _MULTIMODAL_ACTIVE_KWARGS and v is not None:
            return True
        if k not in _SAFE_STANDARD_DECODER_KWARGS and v is not None:
            return True
    return False


def _install_standard_decoder_cuda_graphs(
    model: nn.Module,
    adapter: StandardCausalDecoderAdapter,
    *,
    clone_grads: bool = False,
    install_dense_adapters: bool = True,
    exact_fwd: bool = True,
) -> bool:
    """Install SM120 dense LoRA adapters and static-shape CUDA Graphs on a standard HF text decoder."""
    backbone = adapter.backbone
    if install_dense_adapters:
        set_aux_stream_provider(_get_aux_stream)
        dense_counts = install_sm120_dense_lora_adapters(model, exact_fwd=exact_fwd)
        if any(dense_counts.values()):
            logger.info(
                "✓ Installed SM120 dense LoRA adapters on %s: %s",
                type(backbone).__name__,
                dense_counts,
            )

    if not env_flag("HALO_DECODER_CUDA_GRAPHS", True):
        return False
    if getattr(backbone, "_halo_cuda_graph_installed", False):
        return True
    if adapter.mm_parent is not None:
        _install_mm_parent_guard(adapter.mm_parent, backbone)

    orig_forward = backbone.forward
    _graph_cache: dict[tuple, Any] = {}
    _arange_pos_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
    _last_ckpt_state: list[tuple[Any, str | None] | None] = [None]
    _cached_trainable: list[tuple[tuple[torch.Tensor, ...], tuple[int, ...]] | None] = [None]

    def _release_captured_graphs() -> None:
        had_captured = any(isinstance(v, _CapturedEntry) for v in _graph_cache.values())
        _graph_cache.clear()
        _arange_pos_cache.clear()
        _cached_trainable[0] = None
        if had_captured and torch.cuda.is_available():
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            invalidate_vram_free_cache()

    def _capture_entry(
        primary_input: torch.Tensor,
        embed_in_graph: bool,
        position_ids: torch.Tensor,
        full_mask: torch.Tensor | None,
        sliding_mask: torch.Tensor | None,
        use_ckpt_graph: bool,
        trainable_params: tuple[torch.Tensor, ...],
    ) -> _CapturedEntry:
        device = primary_input.device
        if not trainable_params:
            raise RuntimeError(f"No trainable parameters inside {type(backbone).__name__}")

        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        if embed_in_graph:
            w_input_ids = primary_input.detach().clone()
            w_embeds = None
        else:
            w_input_ids = None
            w_embeds = primary_input.detach().clone().requires_grad_(primary_input.requires_grad)
        w_pos = position_ids.detach().clone()
        w_full = full_mask.detach().clone() if full_mask is not None else None
        w_sliding = (
            w_full
            if sliding_mask is full_mask
            else (sliding_mask.detach().clone() if sliding_mask is not None else None)
        )
        w_mask_map: dict[str, torch.Tensor | None] = {"full_attention": w_full}
        if adapter.layer_types is not None and "sliding_attention" in adapter.layer_types:
            w_mask_map["sliding_attention"] = w_sliding
        w_grad_targets = ([w_embeds] if (w_embeds is not None and w_embeds.requires_grad) else []) + list(
            trainable_params
        )

        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else torch.bfloat16
        ckpt_ctx = _graph_safe_checkpoint_context(backbone) if use_ckpt_graph else contextlib.nullcontext()
        aux_stream = _ensure_aux_stream(device)

        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        with (
            ckpt_ctx,
            torch.cuda.stream(side_stream),
            _in_graph_dual_stream_scope(aux_stream is not None),
            torch.amp.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype, cache_enabled=False),
        ):
            if use_ckpt_graph:
                reset_pass_checkpoint_counters(backbone)
            if embed_in_graph:
                with torch.no_grad():
                    w_emb_run = backbone.embed_tokens(w_input_ids)
            else:
                w_emb_run = w_embeds
            w_out = adapter.run_backbone(orig_forward, w_emb_run, w_pos, w_mask_map)
            w_grad_out = torch.zeros_like(w_out)
            _ = torch.autograd.grad(w_out, w_grad_targets, grad_outputs=w_grad_out, allow_unused=True)
            if aux_stream is not None:
                side_stream.wait_stream(aux_stream)
            del (
                w_out,
                w_grad_out,
                w_emb_run,
                w_embeds,
                w_input_ids,
                w_pos,
                w_full,
                w_sliding,
                w_mask_map,
                w_grad_targets,
            )
        torch.cuda.current_stream(device).wait_stream(side_stream)
        if aux_stream is not None:
            torch.cuda.current_stream(device).wait_stream(aux_stream)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < _MIN_FREE_VRAM_BYTES:
            raise RuntimeError(
                f"Insufficient free VRAM after empty_cache ({free_bytes / 2**30:.1f} GiB < "
                f"{_MIN_FREE_VRAM_BYTES / 2**30:.1f} GiB)"
            )

        if embed_in_graph:
            s_input_ids = primary_input.detach().clone()
            s_embeds = None
            static_user: list[torch.Tensor] = [s_input_ids]
        else:
            s_input_ids = None
            s_embeds = primary_input.detach().clone().requires_grad_(primary_input.requires_grad)
            static_user = [s_embeds]
        s_pos = position_ids.detach().clone()
        static_user.append(s_pos)

        s_full = full_mask.detach().clone() if full_mask is not None else None
        if s_full is not None:
            static_user.append(s_full)
        if sliding_mask is full_mask:
            s_sliding = s_full
        elif sliding_mask is not None:
            s_sliding = sliding_mask.detach().clone()
            static_user.append(s_sliding)
        else:
            s_sliding = None

        static_mask_map: dict[str, torch.Tensor | None] = {"full_attention": s_full}
        if adapter.layer_types is not None and "sliding_attention" in adapter.layer_types:
            static_mask_map["sliding_attention"] = s_sliding

        grad_targets: list[torch.Tensor] = []
        target_slots: list[int] = []
        for idx, t in enumerate(static_user):
            if t.requires_grad:
                grad_targets.append(t)
                target_slots.append(idx)
        param_offset = len(static_user)
        for idx, p in enumerate(trainable_params):
            grad_targets.append(p)
            target_slots.append(param_offset + idx)
        total_slots = len(static_user) + len(trainable_params)

        def _run_fwd() -> torch.Tensor:
            if embed_in_graph:
                with torch.no_grad():
                    embeds = backbone.embed_tokens(s_input_ids).detach()
            else:
                embeds = s_embeds
            return adapter.run_backbone(orig_forward, embeds, s_pos, static_mask_map)

        pool = torch.cuda.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        capture_ckpt_ctx = _graph_safe_checkpoint_context(backbone) if use_ckpt_graph else contextlib.nullcontext()
        with (
            capture_ckpt_ctx,
            _in_graph_dual_stream_scope(aux_stream is not None),
            record_lora_tile_meta_refs() as captured_meta_refs,
            torch.amp.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype, cache_enabled=False),
        ):
            if use_ckpt_graph:
                reset_pass_checkpoint_counters(backbone)
            with torch.cuda.graph(fwd_graph, pool=pool):
                static_out = _run_fwd()
            static_out_detached = static_out.detach()
            static_grad_out = torch.zeros_like(static_out_detached)
            with torch.cuda.graph(bwd_graph, pool=pool):
                raw_grads = torch.autograd.grad(
                    static_out, grad_targets, grad_outputs=static_grad_out, allow_unused=True
                )
            del static_out

        pinned_meta_tensors = tuple({id(t): t for t in captured_meta_refs}.values())
        if use_ckpt_graph:
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            reserved_bytes = torch.cuda.memory_reserved(device)
            if reserved_bytes > int(total_bytes * _MAX_POST_CAPTURE_RESERVED_FRACTION):
                del (
                    fwd_graph,
                    bwd_graph,
                    raw_grads,
                    static_out_detached,
                    static_grad_out,
                    static_user,
                    pinned_meta_tensors,
                )
                raise RuntimeError(
                    f"Checkpointed CUDA Graph reserved VRAM {reserved_bytes / 2**30:.2f} GiB exceeds "
                    f"{_MAX_POST_CAPTURE_RESERVED_FRACTION * 100:.0f}% safety ceiling "
                    f"({total_bytes / 2**30:.2f} GiB total)"
                )

        invalidate_vram_free_cache(device)
        full_grads: list[torch.Tensor | None] = [None] * total_slots
        for slot, g in zip(target_slots, raw_grads, strict=True):
            full_grads[slot] = g

        return _CapturedEntry(
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            static_user_inputs=tuple(static_user),
            static_out=static_out_detached,
            static_grad_out=static_grad_out,
            static_grads=tuple(full_grads),
            trainable_params=trainable_params,
            clone_grads=clone_grads,
            pinned_meta_tensors=pinned_meta_tensors,
        )

    def graphed_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        ckpt_mask = _layer_checkpoint_mask(self)
        any_ckpt = any(flag for flag, _ in ckpt_mask)
        comp_override = getattr(self, "_halo_act_compress_override", None)
        ckpt_state = (ckpt_mask, comp_override)
        if _last_ckpt_state[0] is not None and ckpt_state != _last_ckpt_state[0]:
            _release_captured_graphs()
        _last_ckpt_state[0] = ckpt_state

        allow_ckpt_graph = env_flag("HALO_DECODER_CUDA_GRAPHS_CKPT", True) and not _has_active_dropout(self)
        probe_active = _is_memory_probe_active(self)

        cfg = getattr(self, "config", None)
        eff_use_cache = bool(use_cache if use_cache is not None else getattr(cfg, "use_cache", False))
        eff_router_logits = bool(
            kwargs.get("output_router_logits")
            if kwargs.get("output_router_logits") is not None
            else getattr(cfg, "output_router_logits", False)
        )
        eff_attentions = bool(
            kwargs.get("output_attentions")
            if kwargs.get("output_attentions") is not None
            else getattr(cfg, "output_attentions", False)
        )
        eff_hidden_states = bool(
            kwargs.get("output_hidden_states")
            if kwargs.get("output_hidden_states") is not None
            else getattr(cfg, "output_hidden_states", False)
        )

        if (
            probe_active
            or (any_ckpt and not allow_ckpt_graph)
            or not self.training
            or not torch.is_grad_enabled()
            or getattr(self, "_halo_mm_eager_fallback", False)
            or _has_unsupported_standard_kwargs(kwargs)
            or cache is not None
            or kwargs.get("past_key_values") is not None
            or eff_use_cache
            or eff_router_logits
            or eff_attentions
            or eff_hidden_states
            or kwargs.get("return_dict", True) is False
            or torch.compiler.is_compiling()
            or (inputs_embeds is not None and not inputs_embeds.is_cuda)
            or (input_ids is not None and not input_ids.is_cuda)
            or getattr(self, "_forward_hooks", None)
            or getattr(self, "_forward_pre_hooks", None)
        ):
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        embed_in_graph = (
            env_flag("HALO_DECODER_CUDA_GRAPHS_EMBED", True)
            and inputs_embeds is None
            and input_ids is not None
            and (input_ids.shape[0] * input_ids.shape[1]) <= env_int("HALO_DECODER_CUDA_GRAPHS_EMBED_MAX_TOKENS", 2048)
            and _can_run_embed_in_graph(self)
        )
        if embed_in_graph:
            assert input_ids is not None
            b_size, seq_len = input_ids.shape[0], input_ids.shape[1]
            in_device = input_ids.device
            lazy_embeds: list[torch.Tensor | None] = [None]

            def _ensure_embeds() -> torch.Tensor:
                if lazy_embeds[0] is None:
                    lazy_embeds[0] = self.embed_tokens(input_ids)
                return lazy_embeds[0]

            def _eager_fallback_inputs() -> tuple[torch.Tensor | None, torch.Tensor | None]:
                if any_ckpt:
                    return None, _ensure_embeds()
                return input_ids, None
        else:
            from_frozen_embed = False
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
                embed_w = getattr(getattr(self, "embed_tokens", None), "weight", None)
                from_frozen_embed = input_ids is not None and embed_w is not None and not embed_w.requires_grad
            raw_inputs_embeds = inputs_embeds
            if (
                from_frozen_embed
                and inputs_embeds.is_leaf
                and inputs_embeds.grad_fn is None
                and inputs_embeds.requires_grad
            ):
                graph_inputs_embeds = inputs_embeds.detach()
                if not any_ckpt:
                    raw_inputs_embeds = graph_inputs_embeds
            else:
                graph_inputs_embeds = inputs_embeds
            b_size, seq_len = graph_inputs_embeds.shape[0], graph_inputs_embeds.shape[1]
            in_device = graph_inputs_embeds.device

            def _ensure_embeds() -> torch.Tensor:
                return graph_inputs_embeds

            def _eager_fallback_inputs() -> tuple[torch.Tensor | None, torch.Tensor | None]:
                return None, raw_inputs_embeds

        if position_ids is None:
            pos_key = (seq_len, in_device)
            position_ids = _arange_pos_cache.get(pos_key)
            if position_ids is None:
                position_ids = torch.arange(pos_key[0], device=pos_key[1]).unsqueeze(0)
                if len(_arange_pos_cache) < 8:
                    _arange_pos_cache[pos_key] = position_ids

        mask_map = adapter.build_mask_mapping(attention_mask, position_ids, _ensure_embeds)
        if mask_map is None:
            fb_ids, fb_embs = _eager_fallback_inputs()
            return orig_forward(
                input_ids=fb_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=fb_embs,
                use_cache=False,
                **kwargs,
            )
        full_mask = mask_map.get("full_attention")
        sliding_mask = mask_map.get("sliding_attention")

        cached_t = _cached_trainable[0]
        if cached_t is not None and all(p.requires_grad for p in cached_t[0]):
            trainable_params, param_sig = cached_t
        else:
            trainable_params = tuple(p for p in self.parameters() if p.requires_grad)
            param_sig = tuple(id(p) for p in trainable_params)
            if cached_t is not None:
                _cached_trainable[0] = None

        primary_in = input_ids if embed_in_graph else graph_inputs_embeds
        assert primary_in is not None
        key = (
            embed_in_graph,
            tuple(primary_in.shape),
            primary_in.dtype,
            bool(primary_in.requires_grad),
            tuple(position_ids.shape),
            position_ids.dtype,
            ckpt_mask,
            comp_override,
            param_sig,
            tuple(full_mask.shape) if full_mask is not None else None,
            sliding_mask is full_mask,
            tuple(sliding_mask.shape) if sliding_mask is not None else None,
        )

        entry = _graph_cache.get(key)
        fwd_attn_arg = mask_map if adapter.has_layer_types else attention_mask
        if entry is _FAILED:
            fb_ids, fb_embs = _eager_fallback_inputs()
            return orig_forward(
                input_ids=fb_ids,
                attention_mask=fwd_attn_arg,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=fb_embs,
                use_cache=False,
                **kwargs,
            )

        if entry is None:
            if len(_graph_cache) >= _MAX_CACHED_SHAPES:
                fb_ids, fb_embs = _eager_fallback_inputs()
                return orig_forward(
                    input_ids=fb_ids,
                    attention_mask=fwd_attn_arg,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=fb_embs,
                    use_cache=False,
                    **kwargs,
                )
            _graph_cache[key] = 1
            fb_ids, fb_embs = _eager_fallback_inputs()
            return orig_forward(
                input_ids=fb_ids,
                attention_mask=fwd_attn_arg,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=fb_embs,
                use_cache=False,
                **kwargs,
            )

        if isinstance(entry, int):
            try:
                entry = _capture_entry(
                    primary_in,
                    embed_in_graph,
                    position_ids,
                    full_mask,
                    sliding_mask,
                    use_ckpt_graph=any_ckpt,
                    trainable_params=trainable_params,
                )
                _cached_trainable[0] = (trainable_params, param_sig)
                _graph_cache[key] = entry
                ckpt_phys = sum(1 for flag, _ in ckpt_mask if flag)
                logger.info(
                    f"✓ Captured {type(backbone).__name__} CUDA Graph for shape={(b_size, seq_len)} "
                    f"(embed_in_graph={embed_in_graph}, ckpt_phys={ckpt_phys}/{len(ckpt_mask)}, "
                    f"{len(entry.trainable_params)} trainable params, clone_grads={clone_grads})"
                )
            except Exception as exc:
                logger.warning(
                    f"{type(backbone).__name__} CUDA Graph capture skipped for shape={(b_size, seq_len)} "
                    f"(falling back to eager): {type(exc).__name__}: {exc}"
                )
                _graph_cache[key] = _FAILED
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                fb_ids, fb_embs = _eager_fallback_inputs()
                return orig_forward(
                    input_ids=fb_ids,
                    attention_mask=fwd_attn_arg,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=fb_embs,
                    use_cache=False,
                    **kwargs,
                )

        live_user: list[torch.Tensor] = [primary_in, position_ids]
        if full_mask is not None:
            live_user.append(full_mask)
        if sliding_mask is not None and sliding_mask is not full_mask:
            live_user.append(sliding_mask)

        last_hidden = entry.fn_cls.apply(*live_user, *entry.trainable_params)
        return adapter.make_output(last_hidden)

    backbone.forward = types.MethodType(graphed_forward, backbone)
    backbone._halo_cuda_graph_installed = True
    return True


def install_decoder_cuda_graphs(
    model: nn.Module,
    *,
    clone_grads: bool = False,
    install_dense_adapters: bool = True,
    exact_fwd: bool = True,
) -> bool:
    """Install SM120 optimizations and static-shape decoder CUDA Graphs across Inkling2 and standard HF decoders."""
    if not is_sm120_gpu():
        return False

    if _find_inkling2_text_model(model) is not None:
        return install_inkling2_decoder_cuda_graphs(model, clone_grads=clone_grads)

    adapter = StandardCausalDecoderAdapter.find_backbone(model)
    if adapter is None:
        return False
    return _install_standard_decoder_cuda_graphs(
        model,
        adapter,
        clone_grads=clone_grads,
        install_dense_adapters=install_dense_adapters,
        exact_fwd=exact_fwd,
    )
