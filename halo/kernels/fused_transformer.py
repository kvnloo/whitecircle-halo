"""Fused Triton transformer kernels for RMSNorm, Residual-Add+RMSNorm, QK/QKV-RMSNorm+RoPE+Transpose, and
SwiGLU+down_proj activation recomputation. Pure-PyTorch CPU fallbacks share the same autograd contracts."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import (
    direct_fp8_swiglu_bwd_enabled,
    skip_checkpoint_down_proj_recompute,
    sm120_swiglu_bwd_amax_enabled,
)
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    COAT_FP8_DTYPE,
    PackedCoatActivation,
    is_coat_actcomp_context_active,
    pack_active_coat_activation,
    pack_bf16_to_coat_fp8,
    unpack_coat_fp8_to_bf16,
)
from halo.kernels.lora_triton import (
    fused_dropout_lora_a_fwd,
    fused_grouped_lora_b_add,
    fused_grouped_lora_bwd_da,
    fused_grouped_lora_bwd_db,
    fused_grouped_lora_bwd_dh,
    fused_grouped_lora_bwd_dx_add,
    fused_grouped_lora_bwd_dy_dh_db,
    resolve_lora_dropout_seed,
    should_save_lora_x_drops,
    supports_fused_lora_triton,
    supports_lorafusion_bwd_dy_dh_db,
)
from halo.kernels.sm120_dense_lowp import (
    attach_amax_partials,
    get_sm120_weight_proj_names,
    register_sm120_weight_proj_names,
    restore_offloaded_sm120_weight,
    sm120_dense_linear_bwd_dx,
    sm120_dense_linear_fwd,
    supports_sm120_dense_lowp_fwd,
    supports_swiglu_bwd_amax,
)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

# Single-pass RMSNorm covers hidden sizes up to 4096 (~16 KB fp32 registers); wider norms tile in 1024-wide strips.
_RMS_SINGLE_PASS_MAX = 4096
_RMS_LOOP_BLOCK = 1024
# Fixed persistent-style program count for atomic-free deterministic weight-gradient reductions.
_BWD_DW_GROUPS = 128
# Heads per Triton program in fused QK/QKV-Norm+RoPE so cos/sin/weight load once per head tile.
_ROPE_HEAD_TILE = 8


def _use_triton(tensor: torch.Tensor) -> bool:
    if not tensor.is_cuda:
        return False
    if not _HAS_TRITON:
        raise RuntimeError(
            "CUDA fused transformer kernels require Triton, which is not importable in this environment."
        )
    return True


def _next_pow2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _rms_num_warps(block_h: int) -> int:
    return 8 if block_h >= 2048 else 4


def _rope_num_warps(half_d_pad: int) -> int:
    return 2 if half_d_pad <= 64 else 4


def _as_contiguous_2d(x: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1]
    rows = x.numel() // width if width > 0 else 0
    return x.contiguous().view(rows, width)


def _as_last_dim_contiguous_2d(x: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1]
    rows = x.numel() // width if width > 0 else 0
    if x.stride(-1) != 1 or x.ndim > 2:
        x = x.contiguous()
    return x.view(rows, width)


def _normalize_cos_sin(
    cos: torch.Tensor, sin: torch.Tensor, batch: int, seq_len: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    if cos.ndim != 3 or sin.ndim != 3:
        raise ValueError(f"cos/sin must be 2D or 3D, got {tuple(cos.shape)} and {tuple(sin.shape)}")
    if cos.shape[0] not in (1, batch) or cos.shape[1] != seq_len or cos.shape[2] != head_dim:
        raise ValueError(f"cos shape {tuple(cos.shape)} does not broadcast to ({batch}, {seq_len}, {head_dim})")
    if sin.shape != cos.shape:
        raise ValueError(f"sin shape {tuple(sin.shape)} does not match cos shape {tuple(cos.shape)}")
    if cos.stride(-1) != 1:
        cos = cos.contiguous()
    if sin.stride(-1) != 1:
        sin = sin.contiguous()
    return cos, sin


def _swiglu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], int, int]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (math.ceil(n_rows / rows), math.ceil(width / block_m)), block_m, rows


def _rms_norm_llama_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * (x_f32 * rstd).to(x.dtype)


def _rotate_half_eager(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [B_or_1, L, D]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (x * c) + (_rotate_half_eager(x) * s)


if _HAS_TRITON:

    @triton.jit
    def _ieee_rsqrt(x):
        """Exact IEEE 754 reciprocal square root (``sqrt.rn`` + ``div.rn``, zero approx instructions)."""
        return tl.div_rn(1.0, tl.sqrt_rn(x))

    @triton.jit(do_not_specialize=["n_rows"])
    def _rms_norm_fwd_single_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        hidden,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        base = row * hidden + cols
        x_raw = tl.load(x_ptr + base, mask=mask, other=0.0)
        x_f32 = x_raw.to(tl.float32)
        hidden_f = tl.zeros((), dtype=tl.float32) + hidden
        var = tl.div_rn(tl.sum(x_f32 * x_f32, axis=0), hidden_f)
        rstd = _ieee_rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        x_norm = (x_f32 * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base, (x_norm * w).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _rms_norm_fwd_loop_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        hidden,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            x_f32 = tl.load(x_ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
            acc += x_f32 * x_f32
        hidden_f = tl.zeros((), dtype=tl.float32) + hidden
        rstd = _ieee_rsqrt(tl.div_rn(tl.sum(acc, axis=0), hidden_f) + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            x_f32 = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            x_norm = (x_f32 * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + cols, (x_norm * w).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _add_rms_norm_fwd_single_kernel(
        res_ptr,
        hid_ptr,
        w_ptr,
        norm_ptr,
        upd_res_ptr,
        rstd_ptr,
        n_rows,
        hidden,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        base = row * hidden + cols
        r_f32 = tl.load(res_ptr + base, mask=mask, other=0.0).to(tl.float32)
        h_f32 = tl.load(hid_ptr + base, mask=mask, other=0.0).to(tl.float32)
        s_typed = (r_f32 + h_f32).to(upd_res_ptr.dtype.element_ty)
        tl.store(upd_res_ptr + base, s_typed, mask=mask)
        s_f32 = s_typed.to(tl.float32)
        hidden_f = tl.zeros((), dtype=tl.float32) + hidden
        var = tl.div_rn(tl.sum(s_f32 * s_f32, axis=0), hidden_f)
        rstd = _ieee_rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        s_norm = (s_f32 * rstd).to(upd_res_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(norm_ptr + base, (s_norm * w).to(norm_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _add_rms_norm_fwd_loop_kernel(
        res_ptr,
        hid_ptr,
        w_ptr,
        norm_ptr,
        upd_res_ptr,
        rstd_ptr,
        n_rows,
        hidden,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            r_f32 = tl.load(res_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            h_f32 = tl.load(hid_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            s_typed = (r_f32 + h_f32).to(upd_res_ptr.dtype.element_ty)
            tl.store(upd_res_ptr + base + cols, s_typed, mask=mask)
            s_f32 = s_typed.to(tl.float32)
            acc += s_f32 * s_f32
        hidden_f = tl.zeros((), dtype=tl.float32) + hidden
        rstd = _ieee_rsqrt(tl.div_rn(tl.sum(acc, axis=0), hidden_f) + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            s_f32 = tl.load(upd_res_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            s_norm = (s_f32 * rstd).to(upd_res_ptr.dtype.element_ty).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(norm_ptr + base + cols, (s_norm * w).to(norm_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _rms_norm_bwd_dx_single_kernel(
        dy_ptr,
        dres_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        n_rows,
        hidden,
        HAS_DRES: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        base = row * hidden + cols
        dy = tl.load(dy_ptr + base, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        m = dy * w
        hidden_f = tl.zeros((), dtype=tl.float32) + hidden
        coeff = (rstd * rstd * rstd) * tl.div_rn(tl.sum(m * x, axis=0), hidden_f)
        dx = m * rstd - x * coeff
        if HAS_DRES:
            dx = dx + tl.load(dres_ptr + base, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_ptr + base, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "num_groups"])
    def _rms_norm_bwd_dx_dw_single_kernel(
        dy_ptr,
        dres_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        n_rows,
        num_groups,
        hidden,
        HAS_DRES: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        hidden_f = tl.zeros((), dtype=tl.float32) + hidden
        acc_dw = tl.zeros((BLOCK_H,), dtype=tl.float32)
        comp_dw = tl.zeros((BLOCK_H,), dtype=tl.float32)
        row = pid
        while row < n_rows:
            base = row * hidden + cols
            dy = tl.load(dy_ptr + base, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_norm = x * rstd
            term = dy * x_norm
            delta = term - comp_dw
            total = acc_dw + delta
            comp_dw = (total - acc_dw) - delta
            acc_dw = total
            m = dy * w
            coeff = (rstd * rstd * rstd) * tl.div_rn(tl.sum(m * x, axis=0), hidden_f)
            dx = m * rstd - x * coeff
            if HAS_DRES:
                dx = dx + tl.load(dres_ptr + base, mask=mask, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            row += num_groups
        tl.store(partial_dw_ptr + pid * hidden + cols, acc_dw, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _rms_norm_bwd_dx_loop_kernel(
        dy_ptr,
        dres_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        n_rows,
        hidden,
        HAS_DRES: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = row * hidden
        rstd = tl.load(rstd_ptr + row)
        dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dot += dy * w * x
        hidden_f = tl.zeros((), dtype=tl.float32) + hidden
        coeff = (rstd * rstd * rstd) * tl.div_rn(tl.sum(dot, axis=0), hidden_f)
        for start in range(0, hidden, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden
            dy = tl.load(dy_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dx = dy * w * rstd - x * coeff
            if HAS_DRES:
                dx = dx + tl.load(dres_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "num_groups"])
    def _rms_norm_bwd_dw_loop_kernel(
        dy_ptr,
        x_ptr,
        rstd_ptr,
        partial_dw_ptr,
        n_rows,
        num_groups,
        hidden,
        BLOCK_H: tl.constexpr,
    ):
        pid_g = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        cols = pid_c * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        comp = tl.zeros((BLOCK_H,), dtype=tl.float32)
        row = pid_g
        while row < n_rows:
            base = row * hidden + cols
            dy = tl.load(dy_ptr + base, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_norm = x * rstd
            term = dy * x_norm
            delta = term - comp
            total = acc + delta
            comp = (total - acc) - delta
            acc = total
            row += num_groups
        tl.store(partial_dw_ptr + pid_g * hidden + cols, acc, mask=mask)

    @triton.jit(do_not_specialize=["n_tokens", "seq_len"])
    def _qk_norm_rope_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        v_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        n_tokens,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        half_d,
        q_stride_b,
        q_stride_s,
        q_stride_h,
        k_stride_b,
        k_stride_s,
        k_stride_h,
        v_stride_b,
        v_stride_s,
        v_stride_h,
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        eps,
        num_q_tiles,
        num_k_tiles,
        COS_BROADCAST: tl.constexpr,
        HAS_V: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        HALF_D_PAD: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        tile_id = tl.program_id(1)
        b = tok // seq_len
        s = tok % seq_len
        offs = tl.arange(0, HALF_D_PAD)
        mask = offs < half_d
        if COS_BROADCAST:
            cos_base = s * cos_stride_s
            sin_base = s * sin_stride_s
        else:
            cos_base = b * cos_stride_b + s * cos_stride_s
            sin_base = b * sin_stride_b + s * sin_stride_s

        if tile_id < num_q_tiles:
            cos_lo = tl.load(cos_ptr + cos_base + offs, mask=mask, other=0.0).to(tl.float32)
            cos_hi = tl.load(cos_ptr + cos_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            sin_lo = tl.load(sin_ptr + sin_base + offs, mask=mask, other=0.0).to(tl.float32)
            sin_hi = tl.load(sin_ptr + sin_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            w_lo = tl.load(qw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w_hi = tl.load(qw_ptr + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            head_dim_f = tl.zeros((), dtype=tl.float32) + head_dim
            h_start = tile_id * HEAD_TILE
            for h_off in tl.static_range(HEAD_TILE):
                h = h_start + h_off
                if h < num_q_heads:
                    in_base = b * q_stride_b + s * q_stride_s + h * q_stride_h
                    x_lo = tl.load(q_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                    x_hi = tl.load(q_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                    var = tl.div_rn(tl.sum(x_lo * x_lo, axis=0) + tl.sum(x_hi * x_hi, axis=0), head_dim_f)
                    rstd = _ieee_rsqrt(var + eps)
                    tl.store(q_rstd_ptr + tok * num_q_heads + h, rstd)
                    y_lo = (
                        ((x_lo * rstd).to(q_ptr.dtype.element_ty).to(tl.float32) * w_lo)
                        .to(q_out_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    y_hi = (
                        ((x_hi * rstd).to(q_ptr.dtype.element_ty).to(tl.float32) * w_hi)
                        .to(q_out_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    out_lo = y_lo * cos_lo - y_hi * sin_lo
                    out_hi = y_hi * cos_hi + y_lo * sin_hi
                    out_base = ((b * num_q_heads + h) * seq_len + s) * head_dim
                    tl.store(q_out_ptr + out_base + offs, out_lo.to(q_out_ptr.dtype.element_ty), mask=mask)
                    tl.store(q_out_ptr + out_base + half_d + offs, out_hi.to(q_out_ptr.dtype.element_ty), mask=mask)
        elif tile_id < num_q_tiles + num_k_tiles:
            cos_lo = tl.load(cos_ptr + cos_base + offs, mask=mask, other=0.0).to(tl.float32)
            cos_hi = tl.load(cos_ptr + cos_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            sin_lo = tl.load(sin_ptr + sin_base + offs, mask=mask, other=0.0).to(tl.float32)
            sin_hi = tl.load(sin_ptr + sin_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            w_lo = tl.load(kw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w_hi = tl.load(kw_ptr + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            head_dim_f = tl.zeros((), dtype=tl.float32) + head_dim
            h_start = (tile_id - num_q_tiles) * HEAD_TILE
            for h_off in tl.static_range(HEAD_TILE):
                h = h_start + h_off
                if h < num_kv_heads:
                    in_base = b * k_stride_b + s * k_stride_s + h * k_stride_h
                    x_lo = tl.load(k_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                    x_hi = tl.load(k_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                    var = tl.div_rn(tl.sum(x_lo * x_lo, axis=0) + tl.sum(x_hi * x_hi, axis=0), head_dim_f)
                    rstd = _ieee_rsqrt(var + eps)
                    tl.store(k_rstd_ptr + tok * num_kv_heads + h, rstd)
                    y_lo = (
                        ((x_lo * rstd).to(k_ptr.dtype.element_ty).to(tl.float32) * w_lo)
                        .to(k_out_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    y_hi = (
                        ((x_hi * rstd).to(k_ptr.dtype.element_ty).to(tl.float32) * w_hi)
                        .to(k_out_ptr.dtype.element_ty)
                        .to(tl.float32)
                    )
                    out_lo = y_lo * cos_lo - y_hi * sin_lo
                    out_hi = y_hi * cos_hi + y_lo * sin_hi
                    out_base = ((b * num_kv_heads + h) * seq_len + s) * head_dim
                    tl.store(k_out_ptr + out_base + offs, out_lo.to(k_out_ptr.dtype.element_ty), mask=mask)
                    tl.store(k_out_ptr + out_base + half_d + offs, out_hi.to(k_out_ptr.dtype.element_ty), mask=mask)
        elif HAS_V:
            h_start = (tile_id - num_q_tiles - num_k_tiles) * HEAD_TILE
            for h_off in tl.static_range(HEAD_TILE):
                h = h_start + h_off
                if h < num_kv_heads:
                    in_base = b * v_stride_b + s * v_stride_s + h * v_stride_h
                    v_lo = tl.load(v_ptr + in_base + offs, mask=mask, other=0.0)
                    v_hi = tl.load(v_ptr + in_base + half_d + offs, mask=mask, other=0.0)
                    out_base = ((b * num_kv_heads + h) * seq_len + s) * head_dim
                    tl.store(v_out_ptr + out_base + offs, v_lo, mask=mask)
                    tl.store(v_out_ptr + out_base + half_d + offs, v_hi, mask=mask)

    @triton.jit
    def _rope_norm_dw(
        dy,
        dout,
        cos,
        rotated_dout,
        sin,
        x,
        rstd,
        ROPE_DTYPE: tl.constexpr,
        X_DTYPE: tl.constexpr,
        W_DTYPE: tl.constexpr,
    ):
        # Reuse the FP32 RoPE gradient; only low-precision RoPE has intermediate casts.
        if tl.float32 != ROPE_DTYPE:
            rot = (dout * cos).to(ROPE_DTYPE).to(tl.float32)
            cross = (rotated_dout * sin).to(ROPE_DTYPE).to(tl.float32)
            dy = (rot + cross).to(ROPE_DTYPE).to(tl.float32)
        NORM_DTYPE: tl.constexpr = X_DTYPE if X_DTYPE == W_DTYPE else tl.float32
        dy = dy.to(NORM_DTYPE).to(tl.float32)
        xn = (x * rstd).to(X_DTYPE).to(tl.float32)
        return (dy * xn).to(NORM_DTYPE).to(tl.float32)

    @triton.jit(do_not_specialize=["n_tokens", "seq_len", "num_groups"])
    def _qk_norm_rope_bwd_kernel(
        dq_out_ptr,
        dk_out_ptr,
        dv_out_ptr,
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        partial_dw_q_ptr,
        partial_dw_k_ptr,
        n_tokens,
        num_groups,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        half_d,
        q_stride_b,
        q_stride_s,
        q_stride_h,
        k_stride_b,
        k_stride_s,
        k_stride_h,
        dq_out_sb,
        dq_out_sh,
        dq_out_ss,
        dk_out_sb,
        dk_out_sh,
        dk_out_ss,
        dv_out_sb,
        dv_out_sh,
        dv_out_ss,
        dq_sb,
        dq_ss,
        dq_sh,
        dk_sb,
        dk_ss,
        dk_sh,
        dv_sb,
        dv_ss,
        dv_sh,
        cos_stride_b,
        cos_stride_s,
        sin_stride_b,
        sin_stride_s,
        num_q_tiles,
        num_k_tiles,
        COS_BROADCAST: tl.constexpr,
        HAS_V: tl.constexpr,
        COMPUTE_DW_Q: tl.constexpr,
        COMPUTE_DW_K: tl.constexpr,
        HEAD_TILE: tl.constexpr,
        HALF_D_PAD: tl.constexpr,
    ):
        pid_tok = tl.program_id(0).to(tl.int64)
        tile_id = tl.program_id(1)
        offs = tl.arange(0, HALF_D_PAD)
        mask = offs < half_d

        if tile_id < num_q_tiles:
            w_lo = tl.load(qw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w_hi = tl.load(qw_ptr + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            head_dim_f = tl.zeros((), dtype=tl.float32) + head_dim
            acc_dw_lo = tl.zeros((HALF_D_PAD,), dtype=tl.float32)
            acc_dw_hi = tl.zeros((HALF_D_PAD,), dtype=tl.float32)
            comp_dw_lo = tl.zeros((HALF_D_PAD,), dtype=tl.float32)
            comp_dw_hi = tl.zeros((HALF_D_PAD,), dtype=tl.float32)
            h_start = tile_id * HEAD_TILE
            tok = pid_tok
            while tok < n_tokens:
                b = tok // seq_len
                s = tok % seq_len
                if COS_BROADCAST:
                    cos_base = s * cos_stride_s
                    sin_base = s * sin_stride_s
                else:
                    cos_base = b * cos_stride_b + s * cos_stride_s
                    sin_base = b * sin_stride_b + s * sin_stride_s
                cos_lo = tl.load(cos_ptr + cos_base + offs, mask=mask, other=0.0).to(tl.float32)
                cos_hi = tl.load(cos_ptr + cos_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                sin_lo = tl.load(sin_ptr + sin_base + offs, mask=mask, other=0.0).to(tl.float32)
                sin_hi = tl.load(sin_ptr + sin_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                for h_off in tl.static_range(HEAD_TILE):
                    h = h_start + h_off
                    if h < num_q_heads:
                        g_base = b * dq_out_sb + h * dq_out_sh + s * dq_out_ss
                        dout_lo = tl.load(dq_out_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
                        dout_hi = tl.load(dq_out_ptr + g_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                        dy_lo = dout_lo * cos_lo + dout_hi * sin_hi
                        dy_hi = dout_hi * cos_hi - dout_lo * sin_lo
                        in_base = b * q_stride_b + s * q_stride_s + h * q_stride_h
                        x_lo = tl.load(q_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                        x_hi = tl.load(q_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                        rstd = tl.load(q_rstd_ptr + tok * num_q_heads + h)
                        if COMPUTE_DW_Q:
                            term_lo = _rope_norm_dw(
                                dy_lo,
                                dout_lo,
                                cos_lo,
                                dout_hi,
                                sin_hi,
                                x_lo,
                                rstd,
                                dq_out_ptr.dtype.element_ty,
                                q_ptr.dtype.element_ty,
                                qw_ptr.dtype.element_ty,
                            )
                            delta_lo = term_lo - comp_dw_lo
                            total_lo = acc_dw_lo + delta_lo
                            comp_dw_lo = (total_lo - acc_dw_lo) - delta_lo
                            acc_dw_lo = total_lo
                            term_hi = _rope_norm_dw(
                                dy_hi,
                                dout_hi,
                                cos_hi,
                                -dout_lo,
                                sin_lo,
                                x_hi,
                                rstd,
                                dq_out_ptr.dtype.element_ty,
                                q_ptr.dtype.element_ty,
                                qw_ptr.dtype.element_ty,
                            )
                            delta_hi = term_hi - comp_dw_hi
                            total_hi = acc_dw_hi + delta_hi
                            comp_dw_hi = (total_hi - acc_dw_hi) - delta_hi
                            acc_dw_hi = total_hi
                        m_lo = dy_lo * w_lo
                        m_hi = dy_hi * w_hi
                        dot = tl.sum(m_lo * x_lo, axis=0) + tl.sum(m_hi * x_hi, axis=0)
                        coeff = (rstd * rstd * rstd) * tl.div_rn(dot, head_dim_f)
                        dx_lo = m_lo * rstd - x_lo * coeff
                        dx_hi = m_hi * rstd - x_hi * coeff
                        out_base = b * dq_sb + s * dq_ss + h * dq_sh
                        tl.store(dq_ptr + out_base + offs, dx_lo.to(dq_ptr.dtype.element_ty), mask=mask)
                        tl.store(dq_ptr + out_base + half_d + offs, dx_hi.to(dq_ptr.dtype.element_ty), mask=mask)
                tok += num_groups
            if COMPUTE_DW_Q:
                slot = pid_tok * num_q_tiles + tile_id
                tl.store(partial_dw_q_ptr + slot * head_dim + offs, acc_dw_lo, mask=mask)
                tl.store(partial_dw_q_ptr + slot * head_dim + half_d + offs, acc_dw_hi, mask=mask)
        elif tile_id < num_q_tiles + num_k_tiles:
            k_tile = tile_id - num_q_tiles
            w_lo = tl.load(kw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w_hi = tl.load(kw_ptr + half_d + offs, mask=mask, other=0.0).to(tl.float32)
            head_dim_f = tl.zeros((), dtype=tl.float32) + head_dim
            acc_dw_lo = tl.zeros((HALF_D_PAD,), dtype=tl.float32)
            acc_dw_hi = tl.zeros((HALF_D_PAD,), dtype=tl.float32)
            comp_dw_lo = tl.zeros((HALF_D_PAD,), dtype=tl.float32)
            comp_dw_hi = tl.zeros((HALF_D_PAD,), dtype=tl.float32)
            h_start = k_tile * HEAD_TILE
            tok = pid_tok
            while tok < n_tokens:
                b = tok // seq_len
                s = tok % seq_len
                if COS_BROADCAST:
                    cos_base = s * cos_stride_s
                    sin_base = s * sin_stride_s
                else:
                    cos_base = b * cos_stride_b + s * cos_stride_s
                    sin_base = b * sin_stride_b + s * sin_stride_s
                cos_lo = tl.load(cos_ptr + cos_base + offs, mask=mask, other=0.0).to(tl.float32)
                cos_hi = tl.load(cos_ptr + cos_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                sin_lo = tl.load(sin_ptr + sin_base + offs, mask=mask, other=0.0).to(tl.float32)
                sin_hi = tl.load(sin_ptr + sin_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                for h_off in tl.static_range(HEAD_TILE):
                    h = h_start + h_off
                    if h < num_kv_heads:
                        g_base = b * dk_out_sb + h * dk_out_sh + s * dk_out_ss
                        dout_lo = tl.load(dk_out_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32)
                        dout_hi = tl.load(dk_out_ptr + g_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                        dy_lo = dout_lo * cos_lo + dout_hi * sin_hi
                        dy_hi = dout_hi * cos_hi - dout_lo * sin_lo
                        in_base = b * k_stride_b + s * k_stride_s + h * k_stride_h
                        x_lo = tl.load(k_ptr + in_base + offs, mask=mask, other=0.0).to(tl.float32)
                        x_hi = tl.load(k_ptr + in_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
                        rstd = tl.load(k_rstd_ptr + tok * num_kv_heads + h)
                        if COMPUTE_DW_K:
                            term_lo = _rope_norm_dw(
                                dy_lo,
                                dout_lo,
                                cos_lo,
                                dout_hi,
                                sin_hi,
                                x_lo,
                                rstd,
                                dk_out_ptr.dtype.element_ty,
                                k_ptr.dtype.element_ty,
                                kw_ptr.dtype.element_ty,
                            )
                            delta_lo = term_lo - comp_dw_lo
                            total_lo = acc_dw_lo + delta_lo
                            comp_dw_lo = (total_lo - acc_dw_lo) - delta_lo
                            acc_dw_lo = total_lo
                            term_hi = _rope_norm_dw(
                                dy_hi,
                                dout_hi,
                                cos_hi,
                                -dout_lo,
                                sin_lo,
                                x_hi,
                                rstd,
                                dk_out_ptr.dtype.element_ty,
                                k_ptr.dtype.element_ty,
                                kw_ptr.dtype.element_ty,
                            )
                            delta_hi = term_hi - comp_dw_hi
                            total_hi = acc_dw_hi + delta_hi
                            comp_dw_hi = (total_hi - acc_dw_hi) - delta_hi
                            acc_dw_hi = total_hi
                        m_lo = dy_lo * w_lo
                        m_hi = dy_hi * w_hi
                        dot = tl.sum(m_lo * x_lo, axis=0) + tl.sum(m_hi * x_hi, axis=0)
                        coeff = (rstd * rstd * rstd) * tl.div_rn(dot, head_dim_f)
                        dx_lo = m_lo * rstd - x_lo * coeff
                        dx_hi = m_hi * rstd - x_hi * coeff
                        out_base = b * dk_sb + s * dk_ss + h * dk_sh
                        tl.store(dk_ptr + out_base + offs, dx_lo.to(dk_ptr.dtype.element_ty), mask=mask)
                        tl.store(dk_ptr + out_base + half_d + offs, dx_hi.to(dk_ptr.dtype.element_ty), mask=mask)
                tok += num_groups
            if COMPUTE_DW_K:
                slot = pid_tok * num_k_tiles + k_tile
                tl.store(partial_dw_k_ptr + slot * head_dim + offs, acc_dw_lo, mask=mask)
                tl.store(partial_dw_k_ptr + slot * head_dim + half_d + offs, acc_dw_hi, mask=mask)
        elif HAS_V:
            h_start = (tile_id - num_q_tiles - num_k_tiles) * HEAD_TILE
            tok = pid_tok
            while tok < n_tokens:
                b = tok // seq_len
                s = tok % seq_len
                for h_off in tl.static_range(HEAD_TILE):
                    h = h_start + h_off
                    if h < num_kv_heads:
                        g_base = b * dv_out_sb + h * dv_out_sh + s * dv_out_ss
                        gv_lo = tl.load(dv_out_ptr + g_base + offs, mask=mask, other=0.0)
                        gv_hi = tl.load(dv_out_ptr + g_base + half_d + offs, mask=mask, other=0.0)
                        out_base = b * dv_sb + s * dv_ss + h * dv_sh
                        tl.store(dv_ptr + out_base + offs, gv_lo.to(dv_ptr.dtype.element_ty), mask=mask)
                        tl.store(dv_ptr + out_base + half_d + offs, gv_hi.to(dv_ptr.dtype.element_ty), mask=mask)
                tok += num_groups

    @triton.jit
    def _swiglu_silu(gate, denom, DTYPE: tl.constexpr):
        # Eager SiLU rounds before multiplying by up, including when backward recomputes act for dW.
        return tl.div_rn(gate, denom).to(DTYPE).to(tl.float32)

    @triton.jit
    def _swiglu_bwd_terms(gate, up, dout, DTYPE: tl.constexpr):
        denom = 1.0 + libdevice.exp(-gate)
        activated = _swiglu_silu(gate, denom, DTYPE)
        dout = dout.to(DTYPE).to(tl.float32)
        dsilu = (dout * up).to(DTYPE).to(tl.float32)
        sig = tl.div_rn(1.0, denom)
        dgate = dsilu * sig * (1.0 + gate * (1.0 - sig))
        return dgate, dout * activated, activated

    @triton.jit(do_not_specialize=["n_rows"])
    def _swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            activated = _swiglu_silu(gate, 1.0 + libdevice.exp(-gate), gate_ptr.dtype.element_ty)
            out = activated * up
            tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _swiglu_bwd_recompute_kernel(
        gate_ptr,
        up_ptr,
        dout_ptr,
        dgate_ptr,
        dup_ptr,
        act_ptr,
        partial_amax_ptr,
        n_rows,
        width,
        stride_gate,
        stride_up,
        stride_dgate,
        stride_dup,
        WRITE_ACT: tl.constexpr,
        EMIT_AMAX: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        row0 = pid_m * ROWS
        cols = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
        col_mask = cols < width
        vec_max = tl.zeros((BLOCK_M,), dtype=tl.float32)
        vec_nan = tl.zeros((BLOCK_M,), dtype=tl.int32)
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = col_mask & (row < n_rows)
            gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
            dgate, dup, activated = _swiglu_bwd_terms(gate, up, dout, gate_ptr.dtype.element_ty)
            dgate_out = dgate.to(dgate_ptr.dtype.element_ty)
            dup_out = dup.to(dup_ptr.dtype.element_ty)
            tl.store(dgate_ptr + row * stride_dgate + cols, dgate_out, mask=mask)
            tl.store(dup_ptr + row * stride_dup + cols, dup_out, mask=mask)
            if EMIT_AMAX:
                # Collect maxima and NaN presence on the exact post-rounded values written to memory.
                dg_f32 = tl.where(mask, dgate_out.to(tl.float32), 0.0)
                du_f32 = tl.where(mask, dup_out.to(tl.float32), 0.0)
                vec_nan = vec_nan | ((dg_f32 != dg_f32) | (du_f32 != du_f32)).to(tl.int32)
                vec_max = tl.maximum(vec_max, tl.maximum(tl.abs(dg_f32), tl.abs(du_f32)))
            if WRITE_ACT:
                tl.store(act_ptr + row * width + cols, (activated * up).to(act_ptr.dtype.element_ty), mask=mask)
        if EMIT_AMAX:
            local_max = tl.max(vec_max, axis=0)
            local_nan = (tl.sum(vec_nan, axis=0) > 0).to(tl.int32)
            if local_nan != 0:
                zero = tl.zeros((), dtype=tl.float32)
                local_max = zero / zero
            cta_id = pid_m * tl.num_programs(1).to(tl.int64) + pid_n
            tl.store(partial_amax_ptr + cta_id, local_max)

    @triton.jit(do_not_specialize=["n_rows"])
    def _swiglu_bwd_recompute_coat_fp8_kernel(
        q_ptr,
        s_ptr,
        dout_ptr,
        dgate_ptr,
        dup_ptr,
        act_ptr,
        partial_amax_ptr,
        n_rows,
        width,
        groups_per_half,
        stride_dgate,
        stride_dup,
        GROUP_SIZE: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
        WRITE_ACT: tl.constexpr,
        EMIT_AMAX: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        row0 = pid_m * ROWS
        g_cols = pid_n * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
        g_col_mask = g_cols < groups_per_half
        # width is divisible by GROUP_SIZE, so g_col_mask[:, None] matches cols < width exactly.
        cols = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
        stride_q = width.to(tl.int64) * 2
        stride_s = groups_per_half.to(tl.int64) * 2
        vec_max = tl.zeros((BLOCK_GROUPS, GROUP_SIZE), dtype=tl.float32)
        vec_nan = tl.zeros((BLOCK_GROUPS, GROUP_SIZE), dtype=tl.int32)
        for r in tl.static_range(ROWS):
            row = row0 + r
            g_mask = g_col_mask & (row < n_rows)
            mask = g_mask[:, None]
            q_row_base = row * stride_q
            s_row_base = row * stride_s
            # Match _coat_fp8_unpack_kernel's exact (q_fp32 * scale_fp32) -> bf16 rounding in registers.
            q_gate = tl.load(q_ptr + q_row_base + cols, mask=mask, other=0.0).to(tl.float32)
            s_gate = tl.load(s_ptr + s_row_base + g_cols, mask=g_mask, other=0.0)
            gate = (q_gate * s_gate[:, None]).to(tl.bfloat16).to(tl.float32)
            q_up = tl.load(q_ptr + q_row_base + width + cols, mask=mask, other=0.0).to(tl.float32)
            s_up = tl.load(s_ptr + s_row_base + groups_per_half + g_cols, mask=g_mask, other=0.0)
            up = (q_up * s_up[:, None]).to(tl.bfloat16).to(tl.float32)
            dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
            dgate, dup, activated = _swiglu_bwd_terms(gate, up, dout, tl.bfloat16)
            dgate_out = dgate.to(dgate_ptr.dtype.element_ty)
            dup_out = dup.to(dup_ptr.dtype.element_ty)
            tl.store(dgate_ptr + row * stride_dgate + cols, dgate_out, mask=mask)
            tl.store(dup_ptr + row * stride_dup + cols, dup_out, mask=mask)
            if EMIT_AMAX:
                # Collect maxima and NaN presence on the exact post-rounded values written to memory.
                dg_f32 = tl.where(mask, dgate_out.to(tl.float32), 0.0)
                du_f32 = tl.where(mask, dup_out.to(tl.float32), 0.0)
                vec_nan = vec_nan | ((dg_f32 != dg_f32) | (du_f32 != du_f32)).to(tl.int32)
                vec_max = tl.maximum(vec_max, tl.maximum(tl.abs(dg_f32), tl.abs(du_f32)))
            if WRITE_ACT:
                tl.store(act_ptr + row * width + cols, (activated * up).to(act_ptr.dtype.element_ty), mask=mask)
        if EMIT_AMAX:
            local_max = tl.max(tl.max(vec_max, axis=1), axis=0)
            local_nan = (tl.sum(tl.sum(vec_nan, axis=1), axis=0) > 0).to(tl.int32)
            if local_nan != 0:
                zero = tl.zeros((), dtype=tl.float32)
                local_max = zero / zero
            cta_id = pid_m * tl.num_programs(1).to(tl.int64) + pid_n
            tl.store(partial_amax_ptr + cta_id, local_max)


def _rms_norm_bwd_cuda(
    dy_2d: torch.Tensor,
    dres_2d: torch.Tensor | None,
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, hidden = x_2d.shape
    dx = torch.empty_like(x_2d) if need_dx else None
    dw = None
    has_dres = dres_2d is not None
    dres_arg = dres_2d if has_dres else x_2d
    if hidden <= _RMS_SINGLE_PASS_MAX:
        block_h = _next_pow2(hidden)
        if need_dw:
            num_groups = min(n_rows, _BWD_DW_GROUPS)
            partial_dw = torch.empty((num_groups, hidden), device=x_2d.device, dtype=torch.float32)
            dx_target = dx if dx is not None else torch.empty_like(x_2d)
            _rms_norm_bwd_dx_dw_single_kernel[(num_groups,)](
                dy_2d,
                dres_arg,
                x_2d,
                weight,
                rstd,
                dx_target,
                partial_dw,
                n_rows,
                num_groups,
                hidden,
                HAS_DRES=has_dres,
                BLOCK_H=block_h,
                num_warps=_rms_num_warps(block_h),
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype)
        elif need_dx:
            _rms_norm_bwd_dx_single_kernel[(n_rows,)](
                dy_2d,
                dres_arg,
                x_2d,
                weight,
                rstd,
                dx,
                n_rows,
                hidden,
                HAS_DRES=has_dres,
                BLOCK_H=block_h,
                num_warps=_rms_num_warps(block_h),
            )
    else:
        if need_dx:
            _rms_norm_bwd_dx_loop_kernel[(n_rows,)](
                dy_2d,
                dres_arg,
                x_2d,
                weight,
                rstd,
                dx,
                n_rows,
                hidden,
                HAS_DRES=has_dres,
                BLOCK_H=_RMS_LOOP_BLOCK,
            )
        if need_dw:
            num_groups = min(n_rows, _BWD_DW_GROUPS)
            partial_dw = torch.empty((num_groups, hidden), device=x_2d.device, dtype=torch.float32)
            grid = (num_groups, math.ceil(hidden / _RMS_LOOP_BLOCK))
            _rms_norm_bwd_dw_loop_kernel[grid](
                dy_2d, x_2d, rstd, partial_dw, n_rows, num_groups, hidden, BLOCK_H=_RMS_LOOP_BLOCK
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype)
    return dx, dw


class _FusedRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = _as_contiguous_2d(x)
        w = weight.contiguous()
        n_rows, hidden = x_2d.shape
        out_dtype = torch.promote_types(x_2d.dtype, w.dtype)
        out = torch.empty((n_rows, hidden), device=x_2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows,), device=x_2d.device, dtype=torch.float32)
        if n_rows > 0 and hidden > 0:
            if hidden <= _RMS_SINGLE_PASS_MAX:
                block_h = _next_pow2(hidden)
                _rms_norm_fwd_single_kernel[(n_rows,)](
                    x_2d, w, out, rstd, n_rows, hidden, eps, BLOCK_H=block_h, num_warps=_rms_num_warps(block_h)
                )
            else:
                _rms_norm_fwd_loop_kernel[(n_rows,)](x_2d, w, out, rstd, n_rows, hidden, eps, BLOCK_H=_RMS_LOOP_BLOCK)
        ctx.save_for_backward(x_2d, w, rstd)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w, rstd = ctx.saved_tensors
        need_dx, need_dw, _ = ctx.needs_input_grad
        n_rows, hidden = x_2d.shape
        if n_rows == 0 or hidden == 0:
            dx = torch.empty(ctx.orig_shape, device=x_2d.device, dtype=x_2d.dtype) if need_dx else None
            dw = torch.zeros_like(w) if need_dw else None
            return dx, dw, None
        dy_2d = _as_contiguous_2d(grad_out)
        dx, dw = _rms_norm_bwd_cuda(dy_2d, None, x_2d, w, rstd, need_dx=need_dx, need_dw=need_dw)
        return (dx.view(ctx.orig_shape) if dx is not None else None), dw, None


class _FusedAddRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, residual: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = residual.shape
        res_2d = _as_contiguous_2d(residual)
        hid_2d = _as_contiguous_2d(hidden)
        w = weight.contiguous()
        n_rows, width = res_2d.shape
        sum_dtype = torch.promote_types(res_2d.dtype, hid_2d.dtype)
        norm_dtype = torch.promote_types(sum_dtype, w.dtype)
        normed = torch.empty((n_rows, width), device=res_2d.device, dtype=norm_dtype)
        updated_res = torch.empty((n_rows, width), device=res_2d.device, dtype=sum_dtype)
        rstd = torch.empty((n_rows,), device=res_2d.device, dtype=torch.float32)
        if n_rows > 0 and width > 0:
            if width <= _RMS_SINGLE_PASS_MAX:
                block_h = _next_pow2(width)
                _add_rms_norm_fwd_single_kernel[(n_rows,)](
                    res_2d,
                    hid_2d,
                    w,
                    normed,
                    updated_res,
                    rstd,
                    n_rows,
                    width,
                    eps,
                    BLOCK_H=block_h,
                    num_warps=_rms_num_warps(block_h),
                )
            else:
                _add_rms_norm_fwd_loop_kernel[(n_rows,)](
                    res_2d, hid_2d, w, normed, updated_res, rstd, n_rows, width, eps, BLOCK_H=_RMS_LOOP_BLOCK
                )
        ctx.save_for_backward(updated_res, w, rstd)
        ctx.orig_shape = orig_shape
        ctx.res_dtype = residual.dtype
        ctx.hid_dtype = hidden.dtype
        return normed.view(orig_shape), updated_res.view(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_normed: torch.Tensor | None, grad_updated_res: torch.Tensor | None):
        updated_res, w, rstd = ctx.saved_tensors
        need_res, need_hid, need_dw, _ = ctx.needs_input_grad
        need_dx = need_res or need_hid
        n_rows, width = updated_res.shape
        if n_rows == 0 or width == 0:
            d_res = torch.empty(ctx.orig_shape, device=updated_res.device, dtype=ctx.res_dtype) if need_res else None
            d_hid = torch.empty(ctx.orig_shape, device=updated_res.device, dtype=ctx.hid_dtype) if need_hid else None
            dw = torch.zeros_like(w) if need_dw else None
            return d_res, d_hid, dw, None
        if grad_normed is None:
            d_sum = grad_updated_res
            dw = torch.zeros_like(w) if need_dw else None
        else:
            dy_2d = _as_contiguous_2d(grad_normed)
            dres_2d = _as_contiguous_2d(grad_updated_res) if grad_updated_res is not None else None
            dx, dw = _rms_norm_bwd_cuda(dy_2d, dres_2d, updated_res, w, rstd, need_dx=need_dx, need_dw=need_dw)
            d_sum = dx.view(ctx.orig_shape) if dx is not None else None
        if d_sum is None:
            return None, None, dw, None
        d_res = (d_sum if d_sum.dtype == ctx.res_dtype else d_sum.to(ctx.res_dtype)) if need_res else None
        d_hid = (d_sum if d_sum.dtype == ctx.hid_dtype else d_sum.to(ctx.hid_dtype)) if need_hid else None
        return d_res, d_hid, dw, None


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-kernel llama-mode RMSNorm: fp32 variance and rsqrt, cast to ``x.dtype`` before multiplying ``weight``."""
    if _use_triton(x):
        return _FusedRMSNormFunction.apply(x, weight, eps)
    return _rms_norm_llama_eager(x, weight, eps)


def fused_add_rms_norm(
    residual: torch.Tensor, hidden: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``updated = residual + hidden`` and llama-mode RMSNorm of ``updated``, returning ``(normed, updated)``."""
    if _use_triton(residual):
        return _FusedAddRMSNormFunction.apply(residual, hidden, weight, eps)
    updated = residual + hidden
    return _rms_norm_llama_eager(updated, weight, eps), updated


def _launch_qk_norm_rope_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    batch, seq_len, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    half_d = head_dim // 2
    n_tokens = batch * seq_len
    q_out_dtype = torch.promote_types(torch.promote_types(q.dtype, q_weight.dtype), cos.dtype)
    k_out_dtype = torch.promote_types(torch.promote_types(k.dtype, k_weight.dtype), cos.dtype)
    q_out = torch.empty((batch, num_q_heads, seq_len, head_dim), device=q.device, dtype=q_out_dtype)
    k_out = torch.empty((batch, num_kv_heads, seq_len, head_dim), device=k.device, dtype=k_out_dtype)
    v_out = (
        torch.empty((batch, num_kv_heads, seq_len, head_dim), device=v.device, dtype=v.dtype)
        if v is not None
        else None
    )
    q_rstd = torch.empty((n_tokens, num_q_heads), device=q.device, dtype=torch.float32)
    k_rstd = torch.empty((n_tokens, num_kv_heads), device=k.device, dtype=torch.float32)
    if n_tokens > 0:
        num_q_tiles = math.ceil(num_q_heads / _ROPE_HEAD_TILE)
        num_k_tiles = math.ceil(num_kv_heads / _ROPE_HEAD_TILE)
        has_v = v is not None
        total_tiles = num_q_tiles + num_k_tiles + (num_k_tiles if has_v else 0)
        v_arg = v if has_v else k
        v_out_arg = v_out if has_v else k_out
        _qk_norm_rope_fwd_kernel[(n_tokens, total_tiles)](
            q,
            k,
            v_arg,
            q_weight,
            k_weight,
            cos,
            sin,
            q_out,
            k_out,
            v_out_arg,
            q_rstd,
            k_rstd,
            n_tokens,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            half_d,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v_arg.stride(0),
            v_arg.stride(1),
            v_arg.stride(2),
            cos.stride(0),
            cos.stride(1),
            sin.stride(0),
            sin.stride(1),
            eps,
            num_q_tiles,
            num_k_tiles,
            COS_BROADCAST=cos.shape[0] == 1,
            HAS_V=has_v,
            HEAD_TILE=_ROPE_HEAD_TILE,
            HALF_D_PAD=_next_pow2(half_d),
            num_warps=_rope_num_warps(_next_pow2(half_d)),
        )
    return q_out, k_out, v_out, q_rstd, k_rstd


def _launch_qk_norm_rope_bwd(
    grad_q_out: torch.Tensor,
    grad_k_out: torch.Tensor,
    grad_v_out: torch.Tensor | None,
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor | None,
    *,
    need_dw_q: bool,
    need_dw_k: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    batch, seq_len, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    half_d = head_dim // 2
    n_tokens = batch * seq_len
    if n_tokens == 0:
        dw_q = torch.zeros_like(q_weight) if need_dw_q else None
        dw_k = torch.zeros_like(k_weight) if need_dw_k else None
        return dw_q, dw_k
    if grad_q_out.stride(-1) != 1:
        grad_q_out = grad_q_out.contiguous()
    if grad_k_out.stride(-1) != 1:
        grad_k_out = grad_k_out.contiguous()
    has_v = dv is not None and grad_v_out is not None
    if has_v and grad_v_out.stride(-1) != 1:
        grad_v_out = grad_v_out.contiguous()
    num_q_tiles = math.ceil(num_q_heads / _ROPE_HEAD_TILE)
    num_k_tiles = math.ceil(num_kv_heads / _ROPE_HEAD_TILE)
    total_tiles = num_q_tiles + num_k_tiles + (num_k_tiles if has_v else 0)
    num_groups = min(n_tokens, _BWD_DW_GROUPS) if (need_dw_q or need_dw_k) else n_tokens
    partial_dw_q = (
        torch.empty((num_groups * num_q_tiles, head_dim), device=q.device, dtype=torch.float32)
        if need_dw_q
        else q_rstd
    )
    partial_dw_k = (
        torch.empty((num_groups * num_k_tiles, head_dim), device=k.device, dtype=torch.float32)
        if need_dw_k
        else k_rstd
    )
    gv_arg = grad_v_out if has_v else grad_k_out
    dv_arg = dv if has_v else dk
    _qk_norm_rope_bwd_kernel[(num_groups, total_tiles)](
        grad_q_out,
        grad_k_out,
        gv_arg,
        q,
        k,
        q_weight,
        k_weight,
        cos,
        sin,
        q_rstd,
        k_rstd,
        dq,
        dk,
        dv_arg,
        partial_dw_q,
        partial_dw_k,
        n_tokens,
        num_groups,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        half_d,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        grad_q_out.stride(0),
        grad_q_out.stride(1),
        grad_q_out.stride(2),
        grad_k_out.stride(0),
        grad_k_out.stride(1),
        grad_k_out.stride(2),
        gv_arg.stride(0),
        gv_arg.stride(1),
        gv_arg.stride(2),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv_arg.stride(0),
        dv_arg.stride(1),
        dv_arg.stride(2),
        cos.stride(0),
        cos.stride(1),
        sin.stride(0),
        sin.stride(1),
        num_q_tiles,
        num_k_tiles,
        COS_BROADCAST=cos.shape[0] == 1,
        HAS_V=has_v,
        COMPUTE_DW_Q=need_dw_q,
        COMPUTE_DW_K=need_dw_k,
        HEAD_TILE=_ROPE_HEAD_TILE,
        HALF_D_PAD=_next_pow2(half_d),
        num_warps=_rope_num_warps(_next_pow2(half_d)),
    )
    dw_q = partial_dw_q.sum(dim=0).to(q_weight.dtype) if need_dw_q else None
    dw_k = partial_dw_k.sum(dim=0).to(k_weight.dtype) if need_dw_k else None
    return dw_q, dw_k


class _FusedQKNormRopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        q_weight = q_weight.contiguous()
        k_weight = k_weight.contiguous()
        cos, sin = _normalize_cos_sin(cos, sin, q.shape[0], q.shape[1], q.shape[3])
        q_out, k_out, _, q_rstd, k_rstd = _launch_qk_norm_rope_fwd(q, k, None, q_weight, k_weight, cos, sin, eps)
        ctx.save_for_backward(q, k, q_weight, k_weight, cos, sin, q_rstd, k_rstd)
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q_out: torch.Tensor | None, grad_k_out: torch.Tensor | None):
        q, k, q_weight, k_weight, cos, sin, q_rstd, k_rstd = ctx.saved_tensors
        need_q, need_k, need_dw_q, need_dw_k, _, _, _ = ctx.needs_input_grad
        batch, seq_len, num_q_heads, head_dim = q.shape
        num_kv_heads = k.shape[2]
        if grad_q_out is None:
            grad_q_out = torch.zeros((batch, num_q_heads, seq_len, head_dim), device=q.device, dtype=q.dtype)
        if grad_k_out is None:
            grad_k_out = torch.zeros((batch, num_kv_heads, seq_len, head_dim), device=k.device, dtype=k.dtype)
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
        dw_q, dw_k = _launch_qk_norm_rope_bwd(
            grad_q_out,
            grad_k_out,
            None,
            q,
            k,
            q_weight,
            k_weight,
            cos,
            sin,
            q_rstd,
            k_rstd,
            dq,
            dk,
            None,
            need_dw_q=need_dw_q,
            need_dw_k=need_dw_k,
        )
        return (dq if need_q else None), (dk if need_k else None), dw_q, dw_k, None, None, None


class _FusedQKVNormRopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        num_q_heads: int,
        num_kv_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if qkv.stride(-1) != 1:
            qkv = qkv.contiguous()
        batch, seq_len, total_dim = qkv.shape
        total_heads = num_q_heads + 2 * num_kv_heads
        head_dim = total_dim // total_heads
        qkv_4d = qkv.view(batch, seq_len, total_heads, head_dim)
        q = qkv_4d[:, :, :num_q_heads, :]
        k = qkv_4d[:, :, num_q_heads : num_q_heads + num_kv_heads, :]
        v = qkv_4d[:, :, num_q_heads + num_kv_heads :, :]
        q_weight = q_weight.contiguous()
        k_weight = k_weight.contiguous()
        cos, sin = _normalize_cos_sin(cos, sin, batch, seq_len, head_dim)
        q_out, k_out, v_out, q_rstd, k_rstd = _launch_qk_norm_rope_fwd(q, k, v, q_weight, k_weight, cos, sin, eps)
        ctx.save_for_backward(qkv_4d, q_weight, k_weight, cos, sin, q_rstd, k_rstd)
        ctx.num_q_heads = num_q_heads
        ctx.num_kv_heads = num_kv_heads
        ctx.qkv_shape = qkv.shape
        return q_out, k_out, v_out

    @staticmethod
    @once_differentiable
    def backward(
        ctx,
        grad_q_out: torch.Tensor | None,
        grad_k_out: torch.Tensor | None,
        grad_v_out: torch.Tensor | None,
    ):
        qkv_4d, q_weight, k_weight, cos, sin, q_rstd, k_rstd = ctx.saved_tensors
        need_qkv, need_dw_q, need_dw_k, _, _, _, _, _ = ctx.needs_input_grad
        num_q_heads = ctx.num_q_heads
        num_kv_heads = ctx.num_kv_heads
        batch, seq_len, _, head_dim = qkv_4d.shape
        if grad_q_out is None:
            grad_q_out = torch.zeros((batch, num_q_heads, seq_len, head_dim), device=qkv_4d.device, dtype=qkv_4d.dtype)
        if grad_k_out is None:
            grad_k_out = torch.zeros(
                (batch, num_kv_heads, seq_len, head_dim), device=qkv_4d.device, dtype=qkv_4d.dtype
            )
        if grad_v_out is None:
            grad_v_out = torch.zeros(
                (batch, num_kv_heads, seq_len, head_dim), device=qkv_4d.device, dtype=qkv_4d.dtype
            )
        q = qkv_4d[:, :, :num_q_heads, :]
        k = qkv_4d[:, :, num_q_heads : num_q_heads + num_kv_heads, :]
        d_qkv_4d = torch.empty_like(qkv_4d)
        dq = d_qkv_4d[:, :, :num_q_heads, :]
        dk = d_qkv_4d[:, :, num_q_heads : num_q_heads + num_kv_heads, :]
        dv = d_qkv_4d[:, :, num_q_heads + num_kv_heads :, :]
        dw_q, dw_k = _launch_qk_norm_rope_bwd(
            grad_q_out,
            grad_k_out,
            grad_v_out,
            q,
            k,
            q_weight,
            k_weight,
            cos,
            sin,
            q_rstd,
            k_rstd,
            dq,
            dk,
            dv,
            need_dw_q=need_dw_q,
            need_dw_k=need_dw_k,
        )
        return (d_qkv_4d.view(ctx.qkv_shape) if need_qkv else None), dw_q, dw_k, None, None, None, None, None


def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-head llama-mode RMSNorm + RoPE + ``[B, L, H, D] -> [B, H, L, D]`` transpose for Q and K."""
    if q.shape[-1] % 2 != 0:
        raise ValueError(f"fused_qk_norm_rope requires even head_dim, got {q.shape[-1]}")
    if _use_triton(q):
        return _FusedQKNormRopeFunction.apply(q, k, q_weight, k_weight, cos, sin, eps)
    cos, sin = _normalize_cos_sin(cos, sin, q.shape[0], q.shape[1], q.shape[3])
    q_norm = _rms_norm_llama_eager(q, q_weight, eps).transpose(1, 2)
    k_norm = _rms_norm_llama_eager(k, k_weight, eps).transpose(1, 2)
    return _apply_rope_eager(q_norm, cos, sin), _apply_rope_eager(k_norm, cos, sin)


def fused_qkv_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + RoPE + Q/K/V transpose directly from packed ``qkv [B, L, (H_q + 2*H_kv)*D]``."""
    total_heads = num_q_heads + 2 * num_kv_heads
    head_dim = qkv.shape[-1] // total_heads
    if qkv.shape[-1] != total_heads * head_dim or head_dim % 2 != 0:
        raise ValueError(
            f"fused_qkv_norm_rope requires packed width divisible by 2 * ({num_q_heads} + 2*{num_kv_heads}), "
            f"got {qkv.shape[-1]}"
        )
    if _use_triton(qkv):
        return _FusedQKVNormRopeFunction.apply(qkv, q_weight, k_weight, cos, sin, eps, num_q_heads, num_kv_heads)
    batch, seq_len, _ = qkv.shape
    qkv_4d = qkv.view(batch, seq_len, total_heads, head_dim)
    q = qkv_4d[:, :, :num_q_heads, :]
    k = qkv_4d[:, :, num_q_heads : num_q_heads + num_kv_heads, :]
    v = qkv_4d[:, :, num_q_heads + num_kv_heads :, :]
    q_rot, k_rot = fused_qk_norm_rope(q, k, q_weight, k_weight, cos, sin, eps)
    return q_rot, k_rot, v.transpose(1, 2).contiguous()


def _swiglu_forward_2d(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows > 0 and width > 0:
        if _use_triton(gate):
            grid, block_m, rows = _swiglu_launch(n_rows, width)
            _swiglu_fwd_kernel[grid](
                gate, up, out, n_rows, width, gate.stride(0), up.stride(0), BLOCK_M=block_m, ROWS=rows
            )
        else:
            out = F.silu(gate) * up
    return out


def _collect_swiglu_bwd_amax_partials_ref(dgate: torch.Tensor, dup: torch.Tensor) -> torch.Tensor:
    """Compute per-CTA post-rounded amax partials matching ``_swiglu_bwd_recompute_kernel``'s ``(ROWS, BLOCK_M)``
    tiling on CPU, preserving NaN, ``+/-Inf``, signed zero, and partial boundary tiles."""
    n_rows, width = dgate.shape
    (grid_m, grid_n), block_m, rows = _swiglu_launch(n_rows, width)
    pad_r = grid_m * rows - n_rows
    pad_c = grid_n * block_m - width
    dg_f32 = dgate.float()
    du_f32 = dup.float()
    if pad_r or pad_c:
        dg_f32 = F.pad(dg_f32, (0, pad_c, 0, pad_r), value=0.0)
        du_f32 = F.pad(du_f32, (0, pad_c, 0, pad_r), value=0.0)
    dg_tiles = dg_f32.view(grid_m, rows, grid_n, block_m).permute(0, 2, 1, 3)
    du_tiles = du_f32.view(grid_m, rows, grid_n, block_m).permute(0, 2, 1, 3)
    tile_nan = torch.isnan(dg_tiles).any(dim=(-2, -1)) | torch.isnan(du_tiles).any(dim=(-2, -1))
    dg_clean = torch.where(torch.isnan(dg_tiles), torch.zeros_like(dg_tiles), dg_tiles.abs())
    du_clean = torch.where(torch.isnan(du_tiles), torch.zeros_like(du_tiles), du_tiles.abs())
    tile_max = torch.maximum(dg_clean.amax(dim=(-2, -1)), du_clean.amax(dim=(-2, -1)))
    partials = torch.where(tile_nan, torch.full_like(tile_max, float("nan")), tile_max)
    return partials.reshape(-1).contiguous()


def _swiglu_backward_ref(
    gate: torch.Tensor,
    up: torch.Tensor,
    dout: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    act: torch.Tensor | None,
) -> None:
    activated = F.silu(gate)
    dout = dout.to(gate.dtype)
    dgate.copy_(torch.ops.aten.silu_backward(dout * up, gate))
    dup.copy_(dout * activated)
    if act is not None:
        act.copy_(activated * up)


def _swiglu_backward_recompute_2d(
    gate: torch.Tensor,
    up: torch.Tensor,
    d_act: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    *,
    need_act: bool,
    emit_amax: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_rows, width = gate.shape
    act = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype) if need_act else None
    if n_rows == 0 or width == 0:
        return act, None
    d_act_2d = d_act.contiguous().view(n_rows, width)
    amax_partials: torch.Tensor | None = None
    if _use_triton(gate):
        grid, block_m, rows = _swiglu_launch(n_rows, width)
        act_arg = act if need_act else gate
        if emit_amax:
            amax_partials = torch.empty((grid[0] * grid[1],), device=gate.device, dtype=torch.float32)
            partial_arg = amax_partials
        else:
            partial_arg = gate
        _swiglu_bwd_recompute_kernel[grid](
            gate,
            up,
            d_act_2d,
            dgate,
            dup,
            act_arg,
            partial_arg,
            n_rows,
            width,
            gate.stride(0),
            up.stride(0),
            dgate.stride(0),
            dup.stride(0),
            WRITE_ACT=need_act,
            EMIT_AMAX=emit_amax,
            BLOCK_M=block_m,
            ROWS=rows,
        )
    else:
        _swiglu_backward_ref(gate, up, d_act_2d, dgate, dup, act)
        if emit_amax:
            amax_partials = _collect_swiglu_bwd_amax_partials_ref(dgate, dup)
    return act, amax_partials


def _swiglu_backward_recompute_coat_fp8_2d(
    q_data: torch.Tensor,
    scales: torch.Tensor,
    d_act: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    *,
    group_size: int,
    need_act: bool,
    emit_amax: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Direct COAT-FP8 SwiGLU backward matching ``unpack_coat_fp8_to_bf16`` + ``_swiglu_backward_recompute_2d``
    bitwise without materializing unpacked BF16 ``gate_up`` in HBM."""
    if q_data.dtype != COAT_FP8_DTYPE:
        raise ValueError(f"Expected COAT FP8 q_data ({COAT_FP8_DTYPE}), got {q_data.dtype}.")
    if scales.dtype != torch.float32:
        raise ValueError(f"Expected float32 COAT scales, got {scales.dtype}.")
    if dgate.dtype != torch.bfloat16 or dup.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 dgate/dup outputs, got {dgate.dtype} and {dup.dtype}.")
    if dgate.shape != dup.shape or dgate.ndim != 2:
        raise ValueError(f"Expected matching 2D dgate/dup shapes, got {tuple(dgate.shape)} and {tuple(dup.shape)}.")
    n_rows, width = dgate.shape
    if group_size <= 0 or group_size & (group_size - 1) or width % group_size != 0:
        raise ValueError(
            f"Direct COAT-FP8 SwiGLU backward requires power-of-two group_size dividing width, "
            f"got width={width}, group_size={group_size}."
        )
    expected_groups = n_rows * (2 * width // group_size)
    if q_data.numel() != n_rows * 2 * width or scales.numel() != expected_groups:
        raise ValueError(
            f"COAT FP8 packed storage mismatch for shape ({n_rows}, {2 * width}) with group_size={group_size}: "
            f"q_data numel={q_data.numel()}, scales numel={scales.numel()} (expected {expected_groups})."
        )
    act = torch.empty((n_rows, width), device=dgate.device, dtype=dgate.dtype) if need_act else None
    if n_rows == 0 or width == 0:
        return act, None
    d_act_2d = d_act.contiguous().view(n_rows, width)
    q_flat = q_data.contiguous()
    s_flat = scales.contiguous()
    amax_partials: torch.Tensor | None = None
    if _use_triton(dgate):
        grid, block_m, rows = _swiglu_launch(n_rows, width)
        if block_m % group_size != 0:
            raise ValueError(f"SwiGLU tile width BLOCK_M={block_m} must be divisible by group_size={group_size}.")
        block_groups = block_m // group_size
        groups_per_half = width // group_size
        act_arg = act if need_act else dgate
        if emit_amax:
            amax_partials = torch.empty((grid[0] * grid[1],), device=dgate.device, dtype=torch.float32)
            partial_arg = amax_partials
        else:
            partial_arg = s_flat
        _swiglu_bwd_recompute_coat_fp8_kernel[grid](
            q_flat,
            s_flat,
            d_act_2d,
            dgate,
            dup,
            act_arg,
            partial_arg,
            n_rows,
            width,
            groups_per_half,
            dgate.stride(0),
            dup.stride(0),
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
            WRITE_ACT=need_act,
            EMIT_AMAX=emit_amax,
            ROWS=rows,
        )
    else:
        rows_bf16 = (
            (q_flat.view(-1, group_size).float() * s_flat.view(-1, 1)).to(torch.bfloat16).view(n_rows, 2 * width)
        )
        _swiglu_backward_ref(rows_bf16[:, :width], rows_bf16[:, width:], d_act_2d, dgate, dup, act)
        if emit_amax:
            amax_partials = _collect_swiglu_bwd_amax_partials_ref(dgate, dup)
    return act, amax_partials


class _DownProjOutputPlan(NamedTuple):
    """Transient operands for the final ``down_proj`` base + LoRA-B output contraction."""

    act: torch.Tensor | None
    gate_2d: torch.Tensor | None
    up_2d: torch.Tensor | None
    down_weight: torch.Tensor
    down_bias: torch.Tensor | None
    h: torch.Tensor | None
    lora_b_weight: torch.Tensor | None
    lora_b_bias: torch.Tensor | None
    scaling: float
    use_fused_triton: bool
    base_dtype: torch.dtype
    lora_dtype: torch.dtype
    leading_shape: tuple[int, ...]


def _output_anchor(device: torch.device, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    """Minimal-storage tensor matching ``shape``/``dtype``/``device`` to route ``grad_out`` across the split boundary."""
    if 0 in shape:
        return torch.empty(shape, device=device, dtype=dtype)
    return torch.empty((1,), device=device, dtype=dtype).expand(shape)


def _down_proj_prepare_forward(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None,
    lora_a_weight: torch.Tensor | None,
    lora_b_weight: torch.Tensor | None,
    lora_b_bias: torch.Tensor | None,
    scaling: float,
    dropout_p: float = 0.0,
    *,
    leading_shape: tuple[int, ...],
    need_w_a_fwd: bool = False,
) -> tuple[
    _DownProjOutputPlan,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    bool,
    torch.dtype,
    torch.dtype,
]:
    autocast_enabled = torch.is_autocast_enabled(gate_2d.device.type)
    autocast_dtype = torch.get_autocast_dtype(gate_2d.device.type) if autocast_enabled else None
    base_dtype = autocast_dtype if autocast_enabled else down_weight.dtype
    down_names = get_sm120_weight_proj_names(down_weight) or ("down_proj",)
    register_sm120_weight_proj_names(down_weight, down_names)
    if down_weight.untyped_storage().nbytes() == 0:
        base_is_frozen = not down_weight.requires_grad and (down_bias is None or not down_bias.requires_grad)
        probe_x = gate_2d if gate_2d.dtype == base_dtype else gate_2d.to(base_dtype)
        b_probe = (
            None if down_bias is None else (down_bias if down_bias.dtype == base_dtype else down_bias.to(base_dtype))
        )
        if (
            not base_is_frozen
            or down_weight.dtype != base_dtype
            or not supports_sm120_dense_lowp_fwd(probe_x, down_weight, b_probe)
        ):
            restore_offloaded_sm120_weight(down_weight)
    if lora_a_weight is None or lora_b_weight is None:
        plan = _DownProjOutputPlan(
            act=None,
            gate_2d=gate_2d,
            up_2d=up_2d,
            down_weight=down_weight,
            down_bias=down_bias,
            h=None,
            lora_b_weight=None,
            lora_b_bias=None,
            scaling=scaling,
            use_fused_triton=False,
            base_dtype=base_dtype,
            lora_dtype=base_dtype,
            leading_shape=leading_shape,
        )
        return plan, None, None, None, False, base_dtype, base_dtype

    act = _swiglu_forward_2d(gate_2d, up_2d)
    act_base = act if act.dtype == base_dtype else act.to(base_dtype)
    lora_dtype = autocast_dtype if autocast_enabled else lora_a_weight.dtype
    use_fused_triton = dropout_p > 0.0 and (
        not act_base.is_cuda
        or supports_fused_lora_triton(
            act_base, (lora_a_weight,), (lora_b_weight,), lora_dtype=lora_dtype, base_dtype=base_dtype
        )
    )
    if use_fused_triton:
        seed_src, advance_counter = resolve_lora_dropout_seed(act.device, use_dropout=dropout_p > 0.0)
        saved_x_drops = (
            []
            if (
                not down_weight.requires_grad
                and should_save_lora_x_drops(
                    act.shape[0],
                    grad_enabled=need_w_a_fwd,
                    device=act.device,
                    extra_bytes=act.shape[0] * act.shape[1] * lora_dtype.itemsize,
                )
            )
            else None
        )
        h, seed_snap = fused_dropout_lora_a_fwd(
            act_base,
            (lora_a_weight,),
            (dropout_p,),
            lora_dtype=lora_dtype,
            seed_source=seed_src,
            save_seed_snap=advance_counter,
            saved_x_drops_out=saved_x_drops,
        )
        # Advance the counter immediately after dropout reads it so early-stopped recomputes never drift RNG state.
        if advance_counter and seed_src is not None:
            seed_src.add_(1)
        cached_x_drop = saved_x_drops[0] if saved_x_drops else None
        plan = _DownProjOutputPlan(
            act=act_base,
            gate_2d=None,
            up_2d=None,
            down_weight=down_weight,
            down_bias=down_bias,
            h=h,
            lora_b_weight=lora_b_weight,
            lora_b_bias=lora_b_bias,
            scaling=scaling,
            use_fused_triton=True,
            base_dtype=base_dtype,
            lora_dtype=lora_dtype,
            leading_shape=leading_shape,
        )
        return plan, h, seed_snap, cached_x_drop, True, base_dtype, lora_dtype

    act_lora = act_base if base_dtype == lora_dtype else (act if act.dtype == lora_dtype else act.to(lora_dtype))
    w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
    h = torch.mm(act_lora, w_a.t())
    plan = _DownProjOutputPlan(
        act=act_base,
        gate_2d=None,
        up_2d=None,
        down_weight=down_weight,
        down_bias=down_bias,
        h=h,
        lora_b_weight=lora_b_weight,
        lora_b_bias=lora_b_bias,
        scaling=scaling,
        use_fused_triton=False,
        base_dtype=base_dtype,
        lora_dtype=lora_dtype,
        leading_shape=leading_shape,
    )
    return plan, h, None, None, False, base_dtype, lora_dtype


def _down_proj_compute_output(plan: _DownProjOutputPlan) -> torch.Tensor:
    act = plan.act if plan.act is not None else _swiglu_forward_2d(plan.gate_2d, plan.up_2d)
    act_base = act if act.dtype == plan.base_dtype else act.to(plan.base_dtype)
    w_base = plan.down_weight if plan.down_weight.dtype == plan.base_dtype else plan.down_weight.to(plan.base_dtype)
    down_names = get_sm120_weight_proj_names(plan.down_weight) or ("down_proj",)
    register_sm120_weight_proj_names(w_base, down_names)
    b_base = (
        None
        if plan.down_bias is None
        else (plan.down_bias if plan.down_bias.dtype == plan.base_dtype else plan.down_bias.to(plan.base_dtype))
    )
    base_is_frozen = not plan.down_weight.requires_grad and (
        plan.down_bias is None or not plan.down_bias.requires_grad
    )
    out = sm120_dense_linear_fwd(act_base, w_base, b_base) if base_is_frozen else F.linear(act_base, w_base, b_base)
    out_features = int(plan.down_weight.shape[0])
    if plan.h is None or plan.lora_b_weight is None:
        return out.view(*plan.leading_shape, out_features)
    if plan.use_fused_triton:
        out = fused_grouped_lora_b_add(
            out,
            plan.h,
            (plan.lora_b_weight,),
            (plan.lora_b_bias,),
            (out_features,),
            (plan.scaling,),
        )
        return out.view(*plan.leading_shape, out_features)
    w_b = plan.lora_b_weight if plan.lora_b_weight.dtype == plan.lora_dtype else plan.lora_b_weight.to(plan.lora_dtype)
    b_b = (
        None
        if plan.lora_b_bias is None
        else (plan.lora_b_bias if plan.lora_b_bias.dtype == plan.lora_dtype else plan.lora_b_bias.to(plan.lora_dtype))
    )
    if plan.base_dtype == plan.lora_dtype:
        out.addmm_(plan.h, w_b.t(), beta=1.0, alpha=plan.scaling)
        if b_b is not None:
            out.add_(b_b, alpha=plan.scaling)
    else:
        out_lora = out.to(plan.lora_dtype)
        out_lora.addmm_(plan.h, w_b.t(), beta=1.0, alpha=plan.scaling)
        if b_b is not None:
            out_lora.add_(b_b, alpha=plan.scaling)
        out = out_lora.to(plan.base_dtype)
    return out.view(*plan.leading_shape, out_features)


class _FusedDownProjOutputFunction(torch.autograd.Function):
    """Zero-save output contraction paired with the fused SwiGLU+``down_proj`` saving node so non-reentrant
    checkpoint early-stop halts before running dead ``down_proj`` GEMMs during backward replay."""

    @staticmethod
    def forward(ctx, anchor: torch.Tensor, plan: _DownProjOutputPlan) -> torch.Tensor:
        return _down_proj_compute_output(plan)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None


def _down_proj_backward_dact(
    grad_out_2d: torch.Tensor,
    h: torch.Tensor | None,
    down_weight: torch.Tensor,
    lora_a_weight: torch.Tensor | None,
    lora_b_weight: torch.Tensor | None,
    *,
    base_dtype: torch.dtype,
    lora_dtype: torch.dtype,
    down_bias_dtype: torch.dtype | None,
    lora_b_dtype: torch.dtype | None,
    lora_b_bias_dtype: torch.dtype | None,
    scaling: float,
    dropout_p: float,
    use_fused_triton: bool,
    seed_snap: torch.Tensor | None,
    need_dact: bool,
    need_b_base: bool,
    need_w_a: bool,
    need_w_b: bool,
    need_b_b: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    g_base = grad_out_2d if grad_out_2d.dtype == base_dtype else grad_out_2d.to(base_dtype)
    has_lora = lora_a_weight is not None and lora_b_weight is not None
    out_features = int(down_weight.shape[0])
    grad_h = None
    grad_w_b = None
    grad_b_b = None
    if has_lora:
        need_dh = need_dact or need_w_a
        if use_fused_triton:
            if (
                need_dh
                and need_w_b
                and h is not None
                and lora_b_dtype is not None
                and supports_lorafusion_bwd_dy_dh_db(
                    g_base,
                    h,
                    (lora_b_weight,),
                    (out_features,),
                    (scaling,),
                    (lora_b_dtype,),
                    (True,),
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                )
            ):
                grad_h, grad_w_b_pair = fused_grouped_lora_bwd_dy_dh_db(
                    g_base,
                    h,
                    (lora_b_weight,),
                    (out_features,),
                    (scaling,),
                    (lora_b_dtype,),
                    (True,),
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                    return_batched_dh=False,
                )
                grad_w_b = grad_w_b_pair[0]
            else:
                if need_dh:
                    grad_h = fused_grouped_lora_bwd_dh(
                        g_base, (lora_b_weight,), (out_features,), (scaling,), lora_dtype=lora_dtype
                    )
                if need_w_b and h is not None and lora_b_dtype is not None:
                    grad_w_b = fused_grouped_lora_bwd_db(
                        g_base, h, (out_features,), (scaling,), (lora_b_dtype,), (True,)
                    )[0]
            if lora_b_bias_dtype is not None and need_b_b:
                g_lora = g_base if base_dtype == lora_dtype else grad_out_2d.to(lora_dtype)
                grad_b_b = g_lora.sum(dim=0)
                if scaling != 1.0:
                    grad_b_b = grad_b_b * scaling
                if grad_b_b.dtype != lora_b_bias_dtype:
                    grad_b_b = grad_b_b.to(lora_b_bias_dtype)
        else:
            g_lora = (
                g_base
                if base_dtype == lora_dtype
                else (grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype))
            )
            w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
            if (
                need_dh
                and need_w_b
                and h is not None
                and lora_b_dtype is not None
                and supports_lorafusion_bwd_dy_dh_db(
                    g_lora,
                    h,
                    (w_b,),
                    (out_features,),
                    (scaling,),
                    (lora_b_dtype,),
                    (True,),
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                )
            ):
                grad_h, grad_w_b_pair = fused_grouped_lora_bwd_dy_dh_db(
                    g_lora,
                    h,
                    (w_b,),
                    (out_features,),
                    (scaling,),
                    (lora_b_dtype,),
                    (True,),
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                    packed_wb_runs=(w_b,),
                    return_batched_dh=False,
                )
                grad_w_b = grad_w_b_pair[0]
            else:
                if need_dh:
                    grad_h = torch.mm(g_lora, w_b)
                    if scaling != 1.0:
                        grad_h.mul_(scaling)
                if need_w_b:
                    h_scaled = h if scaling == 1.0 else h * scaling
                    grad_w_b = torch.mm(g_lora.t(), h_scaled)
                    if grad_w_b.dtype != lora_b_dtype:
                        grad_w_b = grad_w_b.to(lora_b_dtype)
            if lora_b_bias_dtype is not None and need_b_b:
                grad_b_b = g_lora.sum(dim=0)
                if scaling != 1.0:
                    grad_b_b = grad_b_b * scaling
                if grad_b_b.dtype != lora_b_bias_dtype:
                    grad_b_b = grad_b_b.to(lora_b_bias_dtype)

    d_act = None
    if need_dact:
        w_base = down_weight if down_weight.dtype == base_dtype else down_weight.to(base_dtype)
        if w_base is not down_weight:
            register_sm120_weight_proj_names(w_base, get_sm120_weight_proj_names(down_weight))
        d_act = (
            sm120_dense_linear_bwd_dx(g_base, w_base) if not down_weight.requires_grad else torch.mm(g_base, w_base)
        )
        if has_lora and grad_h is not None:
            if use_fused_triton:
                d_act = fused_grouped_lora_bwd_dx_add(
                    d_act, grad_h, (lora_a_weight,), (dropout_p,), seed_snap=seed_snap
                )
            else:
                w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
                if base_dtype == lora_dtype:
                    d_act.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
                else:
                    d_act = d_act + torch.mm(grad_h, w_a).to(base_dtype)

    grad_b_base = None
    if down_bias_dtype is not None and need_b_base:
        grad_b_base = g_base.sum(dim=0)
        if grad_b_base.dtype != down_bias_dtype:
            grad_b_base = grad_b_base.to(down_bias_dtype)

    return d_act, g_base, grad_h, grad_b_base, grad_w_b, grad_b_b


def _down_proj_backward_weight_grads(
    act: torch.Tensor | None,
    g_base: torch.Tensor,
    grad_h: torch.Tensor | None,
    *,
    base_dtype: torch.dtype,
    lora_dtype: torch.dtype,
    down_weight_dtype: torch.dtype,
    lora_a_dtype: torch.dtype | None,
    dropout_p: float,
    use_fused_triton: bool,
    seed_snap: torch.Tensor | None,
    saved_x_drops: torch.Tensor | None = None,
    need_w_base: bool,
    need_w_a: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    grad_w_base = None
    if need_w_base and act is not None:
        act_base = act if act.dtype == base_dtype else act.to(base_dtype)
        grad_w_base = torch.mm(g_base.t(), act_base)
        if grad_w_base.dtype != down_weight_dtype:
            grad_w_base = grad_w_base.to(down_weight_dtype)

    grad_w_a = None
    if need_w_a and grad_h is not None and lora_a_dtype is not None:
        if use_fused_triton:
            if saved_x_drops is not None or act is not None:
                act_bwd = (
                    None if saved_x_drops is not None else (act if act.dtype == base_dtype else act.to(base_dtype))
                )
                grad_w_a = fused_grouped_lora_bwd_da(
                    grad_h,
                    act_bwd,
                    (dropout_p,),
                    (lora_a_dtype,),
                    (True,),
                    seed_snap=seed_snap,
                    saved_x_drops=saved_x_drops,
                )[0]
        elif act is not None:
            act_lora = act if act.dtype == lora_dtype else act.to(lora_dtype)
            grad_w_a = torch.mm(grad_h.t(), act_lora)
            if grad_w_a.dtype != lora_a_dtype:
                grad_w_a = grad_w_a.to(lora_a_dtype)

    return grad_w_base, grad_w_a


class _FusedSwiGLUDownProjFunction(torch.autograd.Function):
    """Computes ``down_proj(silu(gate) * up)`` without retaining the ``[N, M]`` activated tensor across backward;
    the SwiGLU backward kernel recomputes ``act`` in registers only when ``down_proj`` or uncached LoRA-A needs it."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        down_weight: torch.Tensor,
        down_bias: torch.Tensor | None,
        lora_a_weight: torch.Tensor | None,
        lora_b_weight: torch.Tensor | None,
        lora_b_bias: torch.Tensor | None,
        scaling: float,
        dropout_p: float = 0.0,
        output_plan_out: list[_DownProjOutputPlan] | None = None,
    ) -> torch.Tensor:
        leading_shape = gate.shape[:-1]
        gate_2d = _as_last_dim_contiguous_2d(gate)
        up_2d = _as_last_dim_contiguous_2d(up)
        grad_active = bool(ctx.next_functions)
        need_w_a_fwd = grad_active and lora_a_weight is not None and bool(ctx.needs_input_grad[4])
        plan, h, seed_snap, cached_x_drop, use_fused_triton, base_dtype, lora_dtype = _down_proj_prepare_forward(
            gate_2d,
            up_2d,
            down_weight,
            down_bias,
            lora_a_weight,
            lora_b_weight,
            lora_b_bias,
            scaling,
            dropout_p,
            leading_shape=leading_shape,
            need_w_a_fwd=need_w_a_fwd,
        )
        # Drop `act` immediately after the output contraction; backward recomputes it alongside dgate/dup when needed.
        if lora_a_weight is not None and lora_b_weight is not None:
            ctx.save_for_backward(
                gate_2d, up_2d, down_weight, h, lora_a_weight, lora_b_weight, seed_snap, cached_x_drop
            )
            ctx.has_lora = True
        else:
            ctx.save_for_backward(gate_2d, up_2d, down_weight)
            ctx.has_lora = False
        ctx.leading_shape = leading_shape
        ctx.base_dtype = base_dtype
        ctx.lora_dtype = lora_dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.use_fused_triton = use_fused_triton
        ctx.down_weight_dtype = down_weight.dtype
        ctx.down_bias_dtype = down_bias.dtype if down_bias is not None else None
        ctx.lora_a_dtype = lora_a_weight.dtype if lora_a_weight is not None else None
        ctx.lora_b_dtype = lora_b_weight.dtype if lora_b_weight is not None else None
        ctx.lora_b_bias_dtype = lora_b_bias.dtype if lora_b_bias is not None else None
        if output_plan_out is not None:
            output_plan_out.append(plan)
            return _output_anchor(gate_2d.device, base_dtype, (*leading_shape, int(down_weight.shape[0])))
        return _down_proj_compute_output(plan)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.has_lora:
            gate_2d, up_2d, down_weight, h, lora_a_weight, lora_b_weight, seed_snap, cached_x_drop = ctx.saved_tensors
        else:
            gate_2d, up_2d, down_weight = ctx.saved_tensors
            h = lora_a_weight = lora_b_weight = seed_snap = cached_x_drop = None
        need_gate, need_up, need_w_base, need_b_base, need_w_a, need_w_b, need_b_b, _, _, _ = ctx.needs_input_grad
        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        need_dact = need_gate or need_up
        d_act, g_base, grad_h, grad_b_base, grad_w_b, grad_b_b = _down_proj_backward_dact(
            grad_out_2d,
            h,
            down_weight,
            lora_a_weight,
            lora_b_weight,
            base_dtype=ctx.base_dtype,
            lora_dtype=ctx.lora_dtype,
            down_bias_dtype=ctx.down_bias_dtype,
            lora_b_dtype=ctx.lora_b_dtype,
            lora_b_bias_dtype=ctx.lora_b_bias_dtype,
            scaling=ctx.scaling,
            dropout_p=ctx.dropout_p,
            use_fused_triton=ctx.use_fused_triton,
            seed_snap=seed_snap,
            need_dact=need_dact,
            need_b_base=need_b_base,
            need_w_a=need_w_a,
            need_w_b=need_w_b,
            need_b_b=need_b_b,
        )
        need_act = need_w_base or (need_w_a and cached_x_drop is None)
        if need_dact:
            dgate_2d = torch.empty(gate_2d.shape, device=gate_2d.device, dtype=gate_2d.dtype)
            dup_2d = torch.empty(up_2d.shape, device=up_2d.device, dtype=up_2d.dtype)
            act, _ = _swiglu_backward_recompute_2d(gate_2d, up_2d, d_act, dgate_2d, dup_2d, need_act=need_act)
            grad_gate = dgate_2d.view(*ctx.leading_shape, -1) if need_gate else None
            grad_up = dup_2d.view(*ctx.leading_shape, -1) if need_up else None
        else:
            grad_gate = grad_up = None
            act = _swiglu_forward_2d(gate_2d, up_2d) if need_act else None
        grad_w_base, grad_w_a = _down_proj_backward_weight_grads(
            act,
            g_base,
            grad_h,
            base_dtype=ctx.base_dtype,
            lora_dtype=ctx.lora_dtype,
            down_weight_dtype=ctx.down_weight_dtype,
            lora_a_dtype=ctx.lora_a_dtype,
            dropout_p=ctx.dropout_p,
            use_fused_triton=ctx.use_fused_triton,
            seed_snap=seed_snap,
            saved_x_drops=cached_x_drop,
            need_w_base=need_w_base,
            need_w_a=need_w_a,
        )
        return grad_gate, grad_up, grad_w_base, grad_b_base, grad_w_a, grad_w_b, grad_b_b, None, None, None


class _FusedPackedSwiGLUDownProjFunction(torch.autograd.Function):
    """Packed ``gate_up [..., 2M]`` variant: reads halves in place, writes one contiguous ``d_gate_up [..., 2M]``,
    and recomputes ``act`` in backward only when needed."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        down_weight: torch.Tensor,
        down_bias: torch.Tensor | None,
        lora_a_weight: torch.Tensor | None,
        lora_b_weight: torch.Tensor | None,
        lora_b_bias: torch.Tensor | None,
        scaling: float,
        dropout_p: float = 0.0,
        output_plan_out: list[_DownProjOutputPlan] | None = None,
    ) -> torch.Tensor:
        leading_shape = gate_up.shape[:-1]
        rows_2d = _as_last_dim_contiguous_2d(gate_up)
        width = rows_2d.shape[-1] // 2
        grad_active = bool(ctx.next_functions)
        need_w_a_fwd = grad_active and lora_a_weight is not None and bool(ctx.needs_input_grad[3])
        plan, h, seed_snap, cached_x_drop, use_fused_triton, base_dtype, lora_dtype = _down_proj_prepare_forward(
            rows_2d[:, :width],
            rows_2d[:, width:],
            down_weight,
            down_bias,
            lora_a_weight,
            lora_b_weight,
            lora_b_bias,
            scaling,
            dropout_p,
            leading_shape=leading_shape,
            need_w_a_fwd=need_w_a_fwd,
        )
        packed_rows: PackedCoatActivation | None = None
        if (
            any(ctx.needs_input_grad)
            and direct_fp8_swiglu_bwd_enabled()
            and is_coat_actcomp_context_active()
            and width > 0
        ):
            _, block_m, _ = _swiglu_launch(rows_2d.shape[0], width)
            packed_rows = pack_active_coat_activation(rows_2d, align_dim=math.gcd(width, block_m))
        has_lora = lora_a_weight is not None and lora_b_weight is not None
        if packed_rows is not None:
            # Save compact FP8/FP32 tensors through save_for_backward so COAT's own hook bypasses BF16 unpack.
            ctx.rows_coat_group_size = packed_rows.group_size
            ctx.rows_2d_shape = packed_rows.orig_shape
            if has_lora:
                ctx.save_for_backward(
                    packed_rows.q_data,
                    packed_rows.scales,
                    down_weight,
                    h,
                    lora_a_weight,
                    lora_b_weight,
                    seed_snap,
                    cached_x_drop,
                )
            else:
                ctx.save_for_backward(packed_rows.q_data, packed_rows.scales, down_weight)
        else:
            ctx.rows_coat_group_size = None
            ctx.rows_2d_shape = rows_2d.shape
            if has_lora:
                ctx.save_for_backward(rows_2d, down_weight, h, lora_a_weight, lora_b_weight, seed_snap, cached_x_drop)
            else:
                ctx.save_for_backward(rows_2d, down_weight)
        ctx.has_lora = has_lora
        ctx.leading_shape = leading_shape
        ctx.gate_up_shape = gate_up.shape
        ctx.base_dtype = base_dtype
        ctx.lora_dtype = lora_dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.use_fused_triton = use_fused_triton
        ctx.down_weight_dtype = down_weight.dtype
        ctx.down_bias_dtype = down_bias.dtype if down_bias is not None else None
        ctx.lora_a_dtype = lora_a_weight.dtype if lora_a_weight is not None else None
        ctx.lora_b_dtype = lora_b_weight.dtype if lora_b_weight is not None else None
        ctx.lora_b_bias_dtype = lora_b_bias.dtype if lora_b_bias is not None else None
        if output_plan_out is not None:
            output_plan_out.append(plan)
            return _output_anchor(rows_2d.device, base_dtype, (*leading_shape, int(down_weight.shape[0])))
        return _down_proj_compute_output(plan)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        rows_coat_group_size: int | None = ctx.rows_coat_group_size
        if rows_coat_group_size is not None:
            if ctx.has_lora:
                q_rows, s_rows, down_weight, h, lora_a_weight, lora_b_weight, seed_snap, cached_x_drop = (
                    ctx.saved_tensors
                )
            else:
                q_rows, s_rows, down_weight = ctx.saved_tensors
                h = lora_a_weight = lora_b_weight = seed_snap = cached_x_drop = None
            rows_2d = None
        else:
            if ctx.has_lora:
                rows_2d, down_weight, h, lora_a_weight, lora_b_weight, seed_snap, cached_x_drop = ctx.saved_tensors
            else:
                rows_2d, down_weight = ctx.saved_tensors
                h = lora_a_weight = lora_b_weight = seed_snap = cached_x_drop = None
            q_rows = s_rows = None
        need_gate_up, need_w_base, need_b_base, need_w_a, need_w_b, need_b_b, _, _, _ = ctx.needs_input_grad
        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        width = ctx.rows_2d_shape[-1] // 2
        d_act, g_base, grad_h, grad_b_base, grad_w_b, grad_b_b = _down_proj_backward_dact(
            grad_out_2d,
            h,
            down_weight,
            lora_a_weight,
            lora_b_weight,
            base_dtype=ctx.base_dtype,
            lora_dtype=ctx.lora_dtype,
            down_bias_dtype=ctx.down_bias_dtype,
            lora_b_dtype=ctx.lora_b_dtype,
            lora_b_bias_dtype=ctx.lora_b_bias_dtype,
            scaling=ctx.scaling,
            dropout_p=ctx.dropout_p,
            use_fused_triton=ctx.use_fused_triton,
            seed_snap=seed_snap,
            need_dact=need_gate_up,
            need_b_base=need_b_base,
            need_w_a=need_w_a,
            need_w_b=need_w_b,
            need_b_b=need_b_b,
        )
        need_act = need_w_base or (need_w_a and cached_x_drop is None)
        if need_gate_up:
            if rows_coat_group_size is not None:
                d_gate_up_2d = torch.empty(ctx.rows_2d_shape, device=q_rows.device, dtype=torch.bfloat16)
                emit_amax = supports_swiglu_bwd_amax(d_gate_up_2d)
                act, amax_partials = _swiglu_backward_recompute_coat_fp8_2d(
                    q_rows,
                    s_rows,
                    d_act,
                    d_gate_up_2d[:, :width],
                    d_gate_up_2d[:, width:],
                    group_size=rows_coat_group_size,
                    need_act=need_act,
                    emit_amax=emit_amax,
                )
            else:
                d_gate_up_2d = torch.empty(rows_2d.shape, device=rows_2d.device, dtype=rows_2d.dtype)
                emit_amax = supports_swiglu_bwd_amax(d_gate_up_2d)
                act, amax_partials = _swiglu_backward_recompute_2d(
                    rows_2d[:, :width],
                    rows_2d[:, width:],
                    d_act,
                    d_gate_up_2d[:, :width],
                    d_gate_up_2d[:, width:],
                    need_act=need_act,
                    emit_amax=emit_amax,
                )
            grad_gate_up = d_gate_up_2d.view(ctx.gate_up_shape)
            if amax_partials is not None:
                attach_amax_partials(grad_gate_up, amax_partials)
        else:
            grad_gate_up = None
            if need_act:
                if rows_coat_group_size is not None:
                    unpacked_rows = unpack_coat_fp8_to_bf16(
                        PackedCoatActivation(
                            q_data=q_rows,
                            scales=s_rows,
                            orig_shape=ctx.rows_2d_shape,
                            group_size=rows_coat_group_size,
                        )
                    )
                    act = _swiglu_forward_2d(unpacked_rows[:, :width], unpacked_rows[:, width:])
                else:
                    act = _swiglu_forward_2d(rows_2d[:, :width], rows_2d[:, width:])
            else:
                act = None
        grad_w_base, grad_w_a = _down_proj_backward_weight_grads(
            act,
            g_base,
            grad_h,
            base_dtype=ctx.base_dtype,
            lora_dtype=ctx.lora_dtype,
            down_weight_dtype=ctx.down_weight_dtype,
            lora_a_dtype=ctx.lora_a_dtype,
            dropout_p=ctx.dropout_p,
            use_fused_triton=ctx.use_fused_triton,
            seed_snap=seed_snap,
            saved_x_drops=cached_x_drop,
            need_w_base=need_w_base,
            need_w_a=need_w_a,
        )
        return grad_gate_up, grad_w_base, grad_b_base, grad_w_a, grad_w_b, grad_b_b, None, None, None


def fused_swiglu_down_proj(
    gate: torch.Tensor,
    up: torch.Tensor,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None = None,
    lora_a_weight: torch.Tensor | None = None,
    lora_b_weight: torch.Tensor | None = None,
    lora_b_bias: torch.Tensor | None = None,
    scaling: float = 1.0,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Fused ``down_proj(silu(gate) * up)`` (plain linear or vanilla LoRA with optional Philox dropout) that recomputes
    ``act`` in backward."""
    if skip_checkpoint_down_proj_recompute() and torch.is_grad_enabled():
        output_plan_out: list[_DownProjOutputPlan] = []
        anchor = _FusedSwiGLUDownProjFunction.apply(
            gate,
            up,
            down_weight,
            down_bias,
            lora_a_weight,
            lora_b_weight,
            lora_b_bias,
            scaling,
            dropout_p,
            output_plan_out,
        )
        return _FusedDownProjOutputFunction.apply(anchor, output_plan_out.pop())
    return _FusedSwiGLUDownProjFunction.apply(
        gate, up, down_weight, down_bias, lora_a_weight, lora_b_weight, lora_b_bias, scaling, dropout_p, None
    )


def fused_packed_swiglu_down_proj(
    gate_up: torch.Tensor,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None = None,
    lora_a_weight: torch.Tensor | None = None,
    lora_b_weight: torch.Tensor | None = None,
    lora_b_bias: torch.Tensor | None = None,
    scaling: float = 1.0,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Fused ``down_proj(silu(gate) * up)`` directly from packed ``[gate | up]``, supporting optional Philox dropout
    and recomputing ``act`` in backward."""
    if skip_checkpoint_down_proj_recompute() and torch.is_grad_enabled():
        output_plan_out: list[_DownProjOutputPlan] = []
        anchor = _FusedPackedSwiGLUDownProjFunction.apply(
            gate_up,
            down_weight,
            down_bias,
            lora_a_weight,
            lora_b_weight,
            lora_b_bias,
            scaling,
            dropout_p,
            output_plan_out,
        )
        return _FusedDownProjOutputFunction.apply(anchor, output_plan_out.pop())
    return _FusedPackedSwiGLUDownProjFunction.apply(
        gate_up, down_weight, down_bias, lora_a_weight, lora_b_weight, lora_b_bias, scaling, dropout_p, None
    )


def warm_fused_transformer_kernels(
    *,
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int,
    intermediate_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> None:
    """Precompile forward and backward Triton variants for one transformer geometry so no kernel compiles mid-run or
    inside CUDA Graph capture. Rank-local and allocation-tiny (4 tokens)."""
    if device.type != "cuda" or not _HAS_TRITON:
        return
    seq_len = 4
    x = torch.randn((1, seq_len, hidden_size), device=device, dtype=dtype, requires_grad=True)
    res = torch.randn((1, seq_len, hidden_size), device=device, dtype=dtype, requires_grad=True)
    w_norm = torch.ones((hidden_size,), device=device, dtype=dtype, requires_grad=True)
    # Compile both frozen-weight (LoRA) and trainable-weight (Full-FT) backward kernels.
    for w_grad in (False, True):
        w_norm.requires_grad_(w_grad)
        y = fused_rms_norm(x, w_norm, eps)
        y.sum().backward()
        y_add, u_res = fused_add_rms_norm(res, x, w_norm, eps)
        (y_add.sum() + u_res.sum()).backward()

    cos_b1 = torch.ones((1, seq_len, head_dim), device=device, dtype=dtype)
    sin_b1 = torch.zeros((1, seq_len, head_dim), device=device, dtype=dtype)
    cos_b2 = torch.ones((2, seq_len, head_dim), device=device, dtype=dtype)
    sin_b2 = torch.zeros((2, seq_len, head_dim), device=device, dtype=dtype)
    qw = torch.ones((head_dim,), device=device, dtype=dtype)
    kw = torch.ones((head_dim,), device=device, dtype=dtype)
    for batch_sz, cos, sin in ((1, cos_b1, sin_b1), (2, cos_b2, sin_b2)):
        q = torch.randn((batch_sz, seq_len, num_q_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        k = torch.randn((batch_sz, seq_len, num_kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
        qkv = torch.randn(
            (batch_sz, seq_len, (num_q_heads + 2 * num_kv_heads) * head_dim),
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        for w_grad in (False, True):
            qw.requires_grad_(w_grad)
            kw.requires_grad_(w_grad)
            qo, ko = fused_qk_norm_rope(q, k, qw, kw, cos, sin, eps)
            (qo.sum() + ko.sum()).backward()
            qo2, ko2, vo2 = fused_qkv_norm_rope(qkv, qw, kw, cos, sin, eps, num_q_heads, num_kv_heads)
            (qo2.sum() + ko2.sum() + vo2.sum()).backward()

    gate = torch.randn((1, seq_len, intermediate_size), device=device, dtype=dtype, requires_grad=True)
    up = torch.randn((1, seq_len, intermediate_size), device=device, dtype=dtype, requires_grad=True)
    gate_up = torch.randn((1, seq_len, 2 * intermediate_size), device=device, dtype=dtype, requires_grad=True)
    w_down = torch.randn((hidden_size, intermediate_size), device=device, dtype=dtype)
    for w_grad in (False, True):
        w_down.requires_grad_(w_grad)
        fused_swiglu_down_proj(gate, up, w_down).sum().backward()
        fused_packed_swiglu_down_proj(gate_up, w_down).sum().backward()
    if dtype == torch.bfloat16:
        with torch.no_grad():
            rows_2d = gate_up.detach().reshape(seq_len, 2 * intermediate_size)
            d_act_warm = torch.zeros((seq_len, intermediate_size), device=device, dtype=dtype)
            d_gu_warm = torch.empty_like(rows_2d)
            if sm120_swiglu_bwd_amax_enabled():
                for need_act in (False, True):
                    _swiglu_backward_recompute_2d(
                        rows_2d[:, :intermediate_size],
                        rows_2d[:, intermediate_size:],
                        d_act_warm,
                        d_gu_warm[:, :intermediate_size],
                        d_gu_warm[:, intermediate_size:],
                        need_act=need_act,
                        emit_amax=True,
                    )
            if direct_fp8_swiglu_bwd_enabled():
                _, block_m, _ = _swiglu_launch(seq_len, intermediate_size)
                emit_options = (False, True) if sm120_swiglu_bwd_amax_enabled() else (False,)
                for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                    if intermediate_size % gs != 0 or block_m % gs != 0:
                        continue
                    packed_warm = pack_bf16_to_coat_fp8(rows_2d, group_size=gs)
                    for need_act in (False, True):
                        for emit_amax in emit_options:
                            _swiglu_backward_recompute_coat_fp8_2d(
                                packed_warm.q_data,
                                packed_warm.scales,
                                d_act_warm,
                                d_gu_warm[:, :intermediate_size],
                                d_gu_warm[:, intermediate_size:],
                                group_size=gs,
                                need_act=need_act,
                                emit_amax=emit_amax,
                            )
