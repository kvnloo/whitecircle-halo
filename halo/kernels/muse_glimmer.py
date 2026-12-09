"""Muse Glimmer's pointwise fusions, with the eager BF16 rounding boundaries preserved. Each program owns one row
or column tile, and the sandwich norm's weight gradient reduces rows in a separate deterministic kernel."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import (
    coat_lazy_norm_enabled,
    muse_1pass_norm_enabled,
    muse_direct_coat_enabled,
    muse_fused_qk_rope_enabled,
    muse_mlp_midpass_fusion_enabled,
    muse_persistent_bwd_amax_enabled,
    muse_sigmoid_gate_fuse_oproj_enabled,
    skip_checkpoint_down_proj_recompute,
    sm120_bwd_amax_fusion_enabled,
    sm120_norm_quant_fusion_enabled,
)
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    COAT_FP8_DTYPE,
    COAT_FP8_MAX,
    COAT_SCALE_MIN,
    PackedCoatActivation,
    is_coat_actcomp_context_active,
    lookup_active_coat_packed,
    record_active_coat_dedup_hit,
    record_active_coat_packed,
    register_active_coat_packed,
    register_active_lazy_centered_norm,
    resolve_active_coat_group_size,
)
from halo.kernels.lora_bwd_fusion import fused_lora_bwd_dy_dh_db
from halo.kernels.lora_dropout import (
    cpu_philox_mask,
    dropout_inv_keep,
    philox_dropout_keep4x,
    philox_dropout_lora_a_fwd,
    philox_dropout_lora_bwd_da,
    philox_dropout_lora_bwd_dx_add,
    resolve_lora_dropout_seed,
)
from halo.kernels.sm120_dense_lowp import (
    attach_nvfp4_amax_bits,
    e8m0_rceil_scale_and_inv,
    encode_nvfp4_amax_bits_ref,
    find_verified_nvfp4_amax_bits,
    get_sm120_weight_proj_names,
    is_sm120_dense_lowp_active,
    is_sm120_mxfp8_fwd_ready,
    is_sm120_w6a8_fwd_weight,
    publish_prequantized_mxfp8,
    quantize_mxfp8_blocked_ref,
    register_sm120_w6a8_fwd_weight,
    register_sm120_weight_proj_names,
    sm120_dense_linear_bwd_dx,
    sm120_dense_linear_fwd,
    sm120_dense_linear_fwd_prequantized,
    temporary_offloaded_linear,
)

_NORM_COLUMNS = 128
_NORM_SINGLE_PASS_MAX_WIDTH = 8192
_PERSISTENT_CTA_FACTOR = 2
_DEFAULT_SM_COUNT = 188
_POINTWISE_BLOCK = 1024
_BWD_RECOMPUTE_SUB_TILES = 4
_BWD_RECOMPUTE_BLOCK = _POINTWISE_BLOCK * _BWD_RECOMPUTE_SUB_TILES
_MIDPASS_BLOCK_M = 8
_MIDPASS_CHUNK = 64
_MIDPASS_BLOCK_N = _MIDPASS_CHUNK * 4
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_sm_count_cache: dict[int, int] = {}
_pending_lazy_norm_local = threading.local()


def _resolve_norm_1pass_block(width: int) -> int | None:
    """Return power-of-two single-pass ``BLOCK_H`` when ``width <= 8192`` and ``HALO_MUSE_1PASS_NORM=1``, else ``None``."""
    if not muse_1pass_norm_enabled() or width <= 0 or width > _NORM_SINGLE_PASS_MAX_WIDTH:
        return None
    return max(_NORM_COLUMNS, triton.next_power_of_2(width))


def _norm_1pass_num_warps(block_h: int) -> int:
    """Warp count keeping ``BLOCK_H <= 8192`` row-cached kernels within SM120 register budget (``STACK:0, LOCAL:0``).
    Uses 32 warps (8 elements/thread, 1 CTA/SM with no 64-register 2-CTA occupancy cliff) for ``BLOCK_H == 8192``."""
    if block_h <= 1024:
        return 4
    if block_h <= 2048:
        return 8
    if block_h <= 4096:
        return 16
    return 32


def _device_sm_count(device: torch.device) -> int:
    """Cached SM count per CUDA device so persistent grid sizing issues zero CUDA driver queries during graph capture."""
    if device.type != "cuda":
        return _DEFAULT_SM_COUNT
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _sm_count_cache.get(idx)
    if cached is None:
        cached = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_count_cache[idx] = cached
    return cached


def _bwd_amax_grid_size(total_work: int, device: torch.device) -> int:
    """Grid size for fused backward amax producers: ``min(total_work, 2 * num_sms)`` when persistent mode is enabled."""
    if total_work <= 0:
        return 0
    if not muse_persistent_bwd_amax_enabled():
        return total_work
    return min(total_work, _PERSISTENT_CTA_FACTOR * _device_sm_count(device))


def _validate_residual(x: torch.Tensor, residual: torch.Tensor) -> None:
    if residual.shape != x.shape or residual.dtype != x.dtype or residual.device != x.device:
        raise ValueError(
            f"centered_rms_norm residual must match x shape/dtype/device "
            f"({tuple(x.shape)}, {x.dtype}, {x.device}), got "
            f"({tuple(residual.shape)}, {residual.dtype}, {residual.device})."
        )


def _validate_grad_residual(dx: torch.Tensor, grad_residual: torch.Tensor) -> None:
    if grad_residual.shape != dx.shape or grad_residual.device != dx.device:
        raise ValueError(
            f"centered_rms_norm grad_residual must match dx shape/device "
            f"({tuple(dx.shape)}, {dx.device}), got "
            f"({tuple(grad_residual.shape)}, {grad_residual.device})."
        )


def _centered_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    output = x.float()
    output = output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + eps)
    return (output * (1.0 + weight.float())).type_as(x)


def _centered_norm_residual_eager(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return residual + _centered_norm_eager(x, weight, eps)


def _weightless_norm_eager(x: torch.Tensor, eps: float) -> torch.Tensor:
    output = x.float()
    mean_squared = output.pow(2).mean(-1, keepdim=True) + eps
    return (output * torch.pow(mean_squared, -0.5)).type_as(x)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _qk_norm_rope_eager(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    query = _weightless_norm_eager(query, eps) * scale
    key = _weightless_norm_eager(key, eps)
    if cos is None:
        return query, key
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (query * cos) + (_rotate_half(query) * sin), (key * cos) + (_rotate_half(key) * sin)


def _sigmoid_gate_eager(attention: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return attention * torch.sigmoid(gate)


def _swiglu_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def _identity_saved_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _cpu_backward(
    forward: Callable,
    tensors: Sequence[torch.Tensor],
    grad_outputs,
    needs_grad: Sequence[bool],
) -> tuple[torch.Tensor | None, ...]:
    """Re-run the eager graph on CPU, where the Triton kernels have no device to launch on."""
    # Bypass only active innermost COAT hooks during CPU eager recompute so custom/disabled hooks stay intact
    # and internal recompute intermediates (e.g. sigmoid(gate)) are never re-packed into FP8.
    hook_ctx = (
        torch.autograd.graph.saved_tensors_hooks(_identity_saved_tensor, _identity_saved_tensor)
        if is_coat_actcomp_context_active()
        else contextlib.nullcontext()
    )
    with torch.enable_grad(), hook_ctx:
        leaves = [tensor.detach().requires_grad_(needed) for tensor, needed in zip(tensors, needs_grad, strict=True)]
        selected = [leaf for leaf, needed in zip(leaves, needs_grad, strict=True) if needed]
        grads = iter(torch.autograd.grad(forward(*leaves), selected, grad_outputs, allow_unused=True))
        return tuple(next(grads) if needed else None for needed in needs_grad)


def _resolve_pair_coat_group_size(
    first: torch.Tensor, second: torch.Tensor, *, is_activation: bool = False
) -> int | None:
    """Return a shared active COAT FP8 group size when both operands qualify for fused direct-COAT packing."""
    if not muse_direct_coat_enabled():
        return None
    gs_first = resolve_active_coat_group_size(first, is_activation=is_activation)
    if gs_first is None:
        return None
    gs_second = resolve_active_coat_group_size(second, is_activation=is_activation)
    if gs_second != gs_first:
        return None
    return gs_first


def _validate_coat_fp8_storage(
    q_data: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
    label: str,
) -> int:
    """Validate direct-COAT packed ``(q_data, scales)`` storage and return ``n_groups``."""
    if q_data.dtype != COAT_FP8_DTYPE:
        raise ValueError(f"Expected COAT FP8 {label} q_data ({COAT_FP8_DTYPE}), got {q_data.dtype}.")
    if scales.dtype != torch.float32:
        raise ValueError(f"Expected float32 COAT {label} scales, got {scales.dtype}.")
    if group_size <= 0 or group_size & (group_size - 1):
        raise ValueError(f"Direct COAT {label} requires power-of-two group_size, got {group_size}.")
    if len(orig_shape) < 2 or orig_shape[-1] % group_size != 0:
        raise ValueError(
            f"Direct COAT {label} requires ndim >= 2 with last dim divisible by {group_size}, got {orig_shape}."
        )
    total_elems = math.prod(orig_shape)
    n_groups = total_elems // group_size
    if q_data.numel() != total_elems or scales.numel() != n_groups:
        raise ValueError(
            f"Direct COAT {label} storage mismatch for shape {orig_shape} (group_size={group_size}): "
            f"q_data numel={q_data.numel()}, scales numel={scales.numel()} (expected {n_groups})."
        )
    return n_groups


def _pack_coat_fp8_cpu(tensor: torch.Tensor, group_size: int) -> PackedCoatActivation:
    """CPU direct COAT FP8 pack matching ``coat_actcomp.pack_bf16_to_coat_fp8`` bitwise."""
    orig_shape = tuple(tensor.shape)
    src = tensor.detach().contiguous()
    n_groups = src.numel() // group_size
    flat = src.view(n_groups, group_size).float()
    amax = flat.abs().amax(dim=-1)
    scales = torch.clamp(amax * (1.0 / COAT_FP8_MAX), min=COAT_SCALE_MIN)
    q_f = flat / scales.unsqueeze(-1)
    q_f = torch.where(q_f > COAT_FP8_MAX, COAT_FP8_MAX, torch.where(q_f < -COAT_FP8_MAX, -COAT_FP8_MAX, q_f))
    q_data = q_f.to(COAT_FP8_DTYPE)
    return PackedCoatActivation(q_data=q_data, scales=scales, orig_shape=orig_shape, group_size=group_size)


def _dequant_coat_fp8_cpu(
    q_data: torch.Tensor, scales: torch.Tensor, orig_shape: tuple[int, ...], group_size: int
) -> torch.Tensor:
    """CPU direct COAT FP8 -> BF16 dequantization matching ``coat_actcomp.unpack_coat_fp8_to_bf16`` bitwise."""
    return (q_data.view(-1, group_size).float() * scales.view(-1, 1)).to(torch.bfloat16).view(orig_shape).contiguous()


@triton.jit(do_not_specialize=["n_rows", "width", "eps"])
def _centered_norm_fwd_kernel(x_ptr, weight_ptr, out_ptr, rstd_ptr, n_rows, width, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    total = 0.0
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        x = tl.load(x_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32)
        total += tl.sum(x * x, axis=0)
    rstd = tl.rsqrt(total / width + eps)
    tl.store(rstd_ptr + row, rstd)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        x = tl.load(x_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        output = (x * rstd) * (1.0 + weight)
        tl.store(out_ptr + row * width + cols, output, mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "width", "rk", "eps"])
def _centered_norm_fwd_mxfp8_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    q_ptr,
    sf_ptr,
    n_rows,
    width,
    rk,
    eps,
    BLOCK: tl.constexpr,
):
    """Fused centered RMSNorm + block-local MXFP8 (E4M3FN + ``sm_120`` blocked E8M0 SF) emission.
    Rounds ``y`` to BF16 before MXFP8 quantization in registers for bit-exact parity with separate kernels."""
    row = tl.program_id(0).to(tl.int64)
    rk_i64 = tl.cast(rk, tl.int64)
    rm_idx = row // 128
    row_in_128 = row % 128
    r4 = row_in_128 // 32
    r32 = row_in_128 % 32
    offs_k4 = tl.arange(0, 4).to(tl.int64)
    if row >= n_rows:
        zeros_u8 = tl.zeros((4,), dtype=tl.uint8)
        for rk_idx in range(0, rk):
            rk_idx64 = tl.cast(rk_idx, tl.int64)
            sf_ptrs = sf_ptr + (rm_idx * rk_i64 + rk_idx64) * 512 + r32 * 16 + r4 * 4 + offs_k4
            tl.store(sf_ptrs, zeros_u8)
    else:
        width_i64 = tl.cast(width, tl.int64)
        total = 0.0
        for rk_idx in range(0, rk):
            cols = tl.cast(rk_idx, tl.int64) * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + row * width_i64 + cols).to(tl.float32)
            total += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(total / width + eps)
        tl.store(rstd_ptr + row, rstd)
        for rk_idx in range(0, rk):
            rk_idx64 = tl.cast(rk_idx, tl.int64)
            cols = rk_idx64 * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + row * width_i64 + cols).to(tl.float32)
            weight = tl.load(weight_ptr + cols).to(tl.float32)
            output = (x * rstd) * (1.0 + weight)
            y_bf16 = output.to(tl.bfloat16)
            tl.store(out_ptr + row * width_i64 + cols, y_bf16)
            y_f32 = y_bf16.to(tl.float32)
            y_blk = tl.reshape(y_f32, [4, 32])
            amax = tl.max(tl.abs(y_blk), axis=1)
            code_u8, inv_scale = e8m0_rceil_scale_and_inv(amax)
            q_f8 = tl.reshape(
                tl.minimum(tl.maximum(y_blk * inv_scale[:, None], -448.0), 448.0),
                [BLOCK],
            ).to(tl.float8e4nv)
            tl.store(q_ptr + row * width_i64 + cols, q_f8)
            sf_ptrs = sf_ptr + (rm_idx * rk_i64 + rk_idx64) * 512 + r32 * 16 + r4 * 4 + offs_k4
            tl.store(sf_ptrs, code_u8)


@triton.jit(do_not_specialize=["n_rows", "width"])
def _centered_norm_bwd_kernel(grad_ptr, x_ptr, weight_ptr, rstd_ptr, dx_ptr, n_rows, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rstd = tl.load(rstd_ptr + row)
    total = 0.0
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        grad = tl.load(grad_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        total += tl.sum(grad * (1.0 + weight) * x, axis=0)
    correction = rstd * rstd * rstd * total / width
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        grad = tl.load(grad_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * width + cols, mask=in_col, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        dx = grad * (1.0 + weight) * rstd - x * correction
        tl.store(dx_ptr + row * width + cols, dx, mask=in_col)


@triton.jit
def _add_rn_f32(a, b):
    """Non-contracted IEEE fp32 addition so PTX/LLVM cannot fuse residual addition into a preceding norm multiply."""
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(do_not_specialize=["n_rows", "width", "eps"])
def _centered_norm_fwd_1pass_kernel(
    x_ptr,
    weight_ptr,
    residual_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    width,
    eps,
    BLOCK_H: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Single-pass row-cached centered RMSNorm (``width <= 8192``) with optional bit-exact post-cast residual add."""
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * tl.cast(width, tl.int64)
    cols = tl.arange(0, BLOCK_H)
    in_col = cols < width
    x = tl.load((x_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(rstd_ptr + row, rstd)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    out_dtype = out_ptr.dtype.element_ty
    y_norm = ((x * rstd) * (1.0 + weight)).to(out_dtype)
    if HAS_RESIDUAL:
        residual = tl.load((residual_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
        output = _add_rn_f32(residual, y_norm.to(tl.float32)).to(out_dtype)
    else:
        output = y_norm
    tl.store((out_ptr + row_x_base) + cols, output, mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "width", "rk", "eps"])
def _centered_norm_fwd_mxfp8_1pass_kernel(
    x_ptr,
    weight_ptr,
    residual_ptr,
    out_ptr,
    rstd_ptr,
    q_ptr,
    sf_ptr,
    n_rows,
    width,
    rk,
    eps,
    BLOCK_H: tl.constexpr,
    BLOCK_RK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Single-pass row-cached centered RMSNorm + block-local MXFP8 (E4M3FN + ``sm_120`` blocked E8M0 SF)."""
    row = tl.program_id(0).to(tl.int64)
    rk_i64 = tl.cast(rk, tl.int64)
    rm_idx = row // 128
    row_in_128 = row % 128
    r4 = row_in_128 // 32
    r32 = row_in_128 % 32
    sf_row_ptr = sf_ptr + (rm_idx * rk_i64) * 512 + r32 * 16 + r4 * 4
    if row >= n_rows:
        rk_offs = tl.arange(0, BLOCK_RK)
        rk_mask = rk_offs < rk
        offs_k4 = tl.arange(0, 4)
        sf_ptrs = sf_row_ptr + rk_offs[:, None] * 512 + offs_k4[None, :]
        tl.store(sf_ptrs, tl.zeros((BLOCK_RK, 4), dtype=tl.uint8), mask=rk_mask[:, None])
    else:
        row_x_base = row * tl.cast(width, tl.int64)
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < width
        x = tl.load((x_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
        tl.store(rstd_ptr + row, rstd)
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        y_bf16 = ((x * rstd) * (1.0 + weight)).to(tl.bfloat16)
        if HAS_RESIDUAL:
            residual = tl.load((residual_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
            y_bf16 = _add_rn_f32(residual, y_bf16.to(tl.float32)).to(tl.bfloat16)
        tl.store((out_ptr + row_x_base) + cols, y_bf16, mask=in_col)
        y_f32 = tl.where(in_col, y_bf16.to(tl.float32), 0.0)
        y_blk = tl.reshape(y_f32, (BLOCK_RK * 4, 32))
        amax = tl.max(tl.abs(y_blk), axis=1)
        code_u8, inv_scale = e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(y_blk * inv_scale[:, None], -448.0), 448.0),
            (BLOCK_H,),
        ).to(tl.float8e4nv)
        tl.store((q_ptr + row_x_base) + cols, q_f8, mask=in_col)
        rk_offs = tl.arange(0, BLOCK_RK)
        rk_mask = rk_offs < rk
        offs_k4 = tl.arange(0, 4)
        sf_ptrs = sf_row_ptr + rk_offs[:, None] * 512 + offs_k4[None, :]
        tl.store(sf_ptrs, tl.reshape(code_u8, (BLOCK_RK, 4)), mask=rk_mask[:, None])


@triton.jit(do_not_specialize=["n_rows", "width"])
def _centered_norm_bwd_1pass_kernel(
    grad_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    grad_res_ptr,
    dx_ptr,
    n_rows,
    width,
    BLOCK_H: tl.constexpr,
    HAS_GRAD_RESIDUAL: tl.constexpr = False,
):
    """Single-pass row-cached centered RMSNorm backward (``width <= 8192``) with optional bit-exact residual grad add."""
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * tl.cast(width, tl.int64)
    cols = tl.arange(0, BLOCK_H)
    in_col = cols < width
    rstd = tl.load(rstd_ptr + row)
    grad = tl.load((grad_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    gw = grad * (1.0 + weight)
    x = tl.load((x_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    total = tl.sum(gw * x, axis=0)
    correction = rstd * rstd * rstd * total / width
    out_dtype = dx_ptr.dtype.element_ty
    dx = (gw * rstd - x * correction).to(out_dtype)
    if HAS_GRAD_RESIDUAL:
        grad_res = tl.load((grad_res_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
        dx = _add_rn_f32(dx.to(tl.float32), grad_res).to(out_dtype)
    tl.store((dx_ptr + row_x_base) + cols, dx, mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "width"])
def _centered_norm_bwd_amax_1pass_kernel(
    grad_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    grad_res_ptr,
    dx_ptr,
    amax_bits_ptr,
    n_rows,
    width,
    BLOCK_H: tl.constexpr,
    HAS_GRAD_RESIDUAL: tl.constexpr = False,
):
    """Loop-free single-pass row-cached centered RMSNorm backward with optional residual grad add and exit amax."""
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * tl.cast(width, tl.int64)
    cols = tl.arange(0, BLOCK_H)
    in_col = cols < width
    rstd = tl.load(rstd_ptr + row)
    grad = tl.load((grad_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    gw = grad * (1.0 + weight)
    x = tl.load((x_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    total = tl.sum(gw * x, axis=0)
    correction = rstd * rstd * rstd * total / width
    out_dtype = dx_ptr.dtype.element_ty
    dx_out = (gw * rstd - x * correction).to(out_dtype)
    if HAS_GRAD_RESIDUAL:
        grad_res = tl.load((grad_res_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
        dx_out = _add_rn_f32(dx_out.to(tl.float32), grad_res).to(out_dtype)
    tl.store((dx_ptr + row_x_base) + cols, dx_out, mask=in_col)
    dx_f32 = tl.where(in_col, dx_out.to(tl.float32), 0.0)
    abs_bits = dx_f32.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    row_bits = tl.max(abs_bits, axis=0)
    local_bits = tl.where(row_bits > 0x7F800000, 0x7FC00000, row_bits)
    tl.atomic_max(amax_bits_ptr, local_bits, sem="relaxed", scope="gpu")


@triton.jit(do_not_specialize=["n_rows", "width"])
def _centered_norm_bwd_amax_kernel(
    grad_ptr, x_ptr, weight_ptr, rstd_ptr, dx_ptr, amax_bits_ptr, n_rows, width, BLOCK: tl.constexpr
):
    """Centered RMSNorm backward with persistent grid-stride post-BF16 ordered-int32 global amax reduction on ``dx``."""
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n_rows_i64 = tl.cast(n_rows, tl.int64)
    width_i64 = tl.cast(width, tl.int64)
    out_dtype = dx_ptr.dtype.element_ty
    cta_max = tl.zeros((), dtype=tl.float32)
    cta_nan = tl.zeros((), dtype=tl.int32)
    row = pid
    while row < n_rows_i64:
        rstd = tl.load(rstd_ptr + row)
        total = 0.0
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < width
            grad = tl.load(grad_ptr + row * width_i64 + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + row * width_i64 + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            total += tl.sum(grad * (1.0 + weight) * x, axis=0)
        correction = rstd * rstd * rstd * total / width
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < width
            grad = tl.load(grad_ptr + row * width_i64 + cols, mask=in_col, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + row * width_i64 + cols, mask=in_col, other=0.0).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dx = grad * (1.0 + weight) * rstd - x * correction
            dx_out = dx.to(out_dtype)
            tl.store(dx_ptr + row * width_i64 + cols, dx_out, mask=in_col)
            dx_f32 = tl.where(in_col, dx_out.to(tl.float32), 0.0)
            cta_nan = cta_nan | (tl.sum((dx_f32 != dx_f32).to(tl.int32), axis=0) > 0).to(tl.int32)
            cta_max = tl.maximum(cta_max, tl.max(tl.abs(dx_f32), axis=0))
        row += num_progs
    local_bits = tl.where(cta_nan != 0, 0x7FC00000, cta_max.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_bits_ptr, local_bits, sem="relaxed", scope="gpu")


@triton.jit(do_not_specialize=["n_rows", "width"])
def _centered_norm_weight_bwd_kernel(grad_ptr, x_ptr, rstd_ptr, dweight_ptr, n_rows, width, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < width
    dweight = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(0, n_rows):
        row64 = tl.cast(row, tl.int64)
        grad = tl.load(grad_ptr + row64 * width + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row64 * width + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row64)
        dweight += grad * (x * rstd)
    tl.store(dweight_ptr + cols, dweight, mask=in_col)


def _launch_centered_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if residual is not None:
        _validate_residual(x, residual)
        residual = residual.contiguous()
    x = x.contiguous()
    weight = weight.contiguous()
    width = x.shape[-1]
    n_rows = x.numel() // width
    out = torch.empty_like(x)
    rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
    if n_rows > 0:
        block_h = _resolve_norm_1pass_block(width)
        if block_h is not None:
            _centered_norm_fwd_1pass_kernel[(n_rows,)](
                x,
                weight,
                residual if residual is not None else x,
                out,
                rstd,
                n_rows,
                width,
                eps,
                BLOCK_H=block_h,
                HAS_RESIDUAL=residual is not None,
                num_warps=_norm_1pass_num_warps(block_h),
                num_stages=1,
            )
        else:
            _centered_norm_fwd_kernel[(n_rows,)](x, weight, out, rstd, n_rows, width, eps, BLOCK=_NORM_COLUMNS)
            if residual is not None:
                out = residual + out
    return out, x, rstd


def _launch_centered_norm_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if residual is not None:
        _validate_residual(x, residual)
        residual = residual.contiguous()
    x = x.contiguous()
    weight = weight.contiguous()
    width = x.shape[-1]
    n_rows = x.numel() // width
    rk = width // _NORM_COLUMNS
    rm = (n_rows + 127) // 128
    out = torch.empty_like(x)
    rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
    q_f8 = torch.empty((n_rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    sf_u8 = torch.empty((rm, rk, 32, 4, 4), device=x.device, dtype=torch.uint8)
    if n_rows > 0:
        block_h = _resolve_norm_1pass_block(width)
        if block_h is not None:
            _centered_norm_fwd_mxfp8_1pass_kernel[(rm * 128,)](
                x,
                weight,
                residual if residual is not None else x,
                out,
                rstd,
                q_f8,
                sf_u8,
                n_rows,
                width,
                rk,
                eps,
                BLOCK_H=block_h,
                BLOCK_RK=block_h // _NORM_COLUMNS,
                HAS_RESIDUAL=residual is not None,
                num_warps=_norm_1pass_num_warps(block_h),
                num_stages=1,
            )
        else:
            if residual is not None:
                raise ValueError(
                    "Strip-loop MXFP8 centered_rms_norm fallback does not support fused residual addition."
                )
            _centered_norm_fwd_mxfp8_kernel[(rm * 128,)](
                x, weight, out, rstd, q_f8, sf_u8, n_rows, width, rk, eps, BLOCK=_NORM_COLUMNS
            )
    return out, x, rstd, q_f8, sf_u8


def _launch_centered_norm_backward(
    grad: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    weight_grad: bool,
    *,
    emit_amax: bool = False,
    grad_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    grad = grad.contiguous()
    weight = weight.contiguous()
    width = x.shape[-1]
    n_rows = x.numel() // width
    dx = torch.empty_like(x)
    if grad_residual is not None:
        _validate_grad_residual(dx, grad_residual)
        if grad_residual.dtype != dx.dtype:
            grad_residual = grad_residual.to(dx.dtype)
        grad_residual = grad_residual.contiguous()
    block_h = _resolve_norm_1pass_block(width)
    if n_rows > 0:
        if emit_amax and dx.dtype == torch.bfloat16:
            amax_bits = torch.zeros((1,), dtype=torch.int32, device=dx.device)
            if block_h is not None and not muse_persistent_bwd_amax_enabled():
                _centered_norm_bwd_amax_1pass_kernel[(n_rows,)](
                    grad,
                    x,
                    weight,
                    rstd,
                    grad_residual if grad_residual is not None else grad,
                    dx,
                    amax_bits,
                    n_rows,
                    width,
                    BLOCK_H=block_h,
                    HAS_GRAD_RESIDUAL=grad_residual is not None,
                    num_warps=_norm_1pass_num_warps(block_h),
                    num_stages=1,
                )
                attach_nvfp4_amax_bits(dx, amax_bits)
            else:
                grid = _bwd_amax_grid_size(n_rows, dx.device)
                _centered_norm_bwd_amax_kernel[(grid,)](
                    grad, x, weight, rstd, dx, amax_bits, n_rows, width, BLOCK=_NORM_COLUMNS
                )
                if grad_residual is not None:
                    dx = dx + grad_residual
                else:
                    attach_nvfp4_amax_bits(dx, amax_bits)
        elif block_h is not None:
            _centered_norm_bwd_1pass_kernel[(n_rows,)](
                grad,
                x,
                weight,
                rstd,
                grad_residual if grad_residual is not None else grad,
                dx,
                n_rows,
                width,
                BLOCK_H=block_h,
                HAS_GRAD_RESIDUAL=grad_residual is not None,
                num_warps=_norm_1pass_num_warps(block_h),
                num_stages=1,
            )
        else:
            _centered_norm_bwd_kernel[(n_rows,)](grad, x, weight, rstd, dx, n_rows, width, BLOCK=_NORM_COLUMNS)
            if grad_residual is not None:
                dx = dx + grad_residual
    if not weight_grad:
        return dx, None
    dweight = torch.empty_like(weight)
    if n_rows > 0:
        _centered_norm_weight_bwd_kernel[(triton.cdiv(width, _NORM_COLUMNS),)](
            grad, x, rstd, dweight, n_rows, width, BLOCK=_NORM_COLUMNS
        )
    else:
        dweight.zero_()
    return dx, dweight


@triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row", "eps"])
def _centered_norm_fwd_coat_fp8_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    q_ptr,
    s_ptr,
    n_rows,
    width,
    groups_per_row,
    eps,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * width
    row_s_base = row * groups_per_row
    total = 0.0
    for g_start in range(0, groups_per_row, BLOCK_GROUPS):
        g_cols = g_start + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
        g_mask = g_cols < groups_per_row
        cols = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
        mask = g_mask[:, None]
        x = tl.load(x_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(tl.reshape(x * x, (BLOCK,)), axis=0)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
        inv_scale = 1.0 / scale
        q_f = x * inv_scale[:, None]
        q_f = tl.where(q_f > 448.0, 448.0, tl.where(q_f < -448.0, -448.0, q_f))
        tl.store(q_ptr + row_x_base + cols, q_f.to(tl.float8e4nv), mask=mask)
        tl.store(s_ptr + row_s_base + g_cols, scale, mask=g_mask)
    rstd = tl.rsqrt(total / width + eps)
    tl.store(rstd_ptr + row, rstd)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK).to(tl.int64)
        in_col = cols < width
        x = tl.load(x_ptr + row_x_base + cols, mask=in_col, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        output = (x * rstd) * (1.0 + weight)
        tl.store(out_ptr + row_x_base + cols, output, mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "width", "rk", "groups_per_row", "eps"])
def _centered_norm_fwd_coat_fp8_mxfp8_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    q_coat_ptr,
    s_coat_ptr,
    q_mx_ptr,
    sf_mx_ptr,
    n_rows,
    width,
    rk,
    groups_per_row,
    eps,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused centered RMSNorm emitting BOTH direct-COAT FP8 saved ``(q_coat, s_coat)`` for input ``x`` AND
    ``sm_120`` blocked MXFP8 ``(q_mx, sf_mx)`` for post-BF16 output ``y`` in one kernel."""
    row = tl.program_id(0).to(tl.int64)
    rk_i64 = tl.cast(rk, tl.int64)
    rm_idx = row // 128
    row_in_128 = row % 128
    r4 = row_in_128 // 32
    r32 = row_in_128 % 32
    offs_k4 = tl.arange(0, 4).to(tl.int64)
    if row >= n_rows:
        zeros_u8 = tl.zeros((4,), dtype=tl.uint8)
        for rk_idx in range(0, rk):
            rk_idx64 = tl.cast(rk_idx, tl.int64)
            sf_ptrs = sf_mx_ptr + (rm_idx * rk_i64 + rk_idx64) * 512 + r32 * 16 + r4 * 4 + offs_k4
            tl.store(sf_ptrs, zeros_u8)
    else:
        width_i64 = tl.cast(width, tl.int64)
        row_x_base = row * width_i64
        row_s_base = row * tl.cast(groups_per_row, tl.int64)
        total = 0.0
        for rk_idx in range(0, rk):
            rk_idx64 = tl.cast(rk_idx, tl.int64)
            g_cols = rk_idx64 * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
            cols_2d = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
            x_2d = tl.load(x_ptr + row_x_base + cols_2d).to(tl.float32)
            total += tl.sum(tl.reshape(x_2d * x_2d, (BLOCK,)), axis=0)
            amax_coat = tl.max(tl.abs(x_2d), axis=1)
            scale_coat = tl.maximum(amax_coat * (1.0 / 448.0), 1e-12)
            inv_scale_coat = 1.0 / scale_coat
            q_coat_f = x_2d * inv_scale_coat[:, None]
            q_coat_f = tl.where(q_coat_f > 448.0, 448.0, tl.where(q_coat_f < -448.0, -448.0, q_coat_f))
            tl.store(q_coat_ptr + row_x_base + cols_2d, q_coat_f.to(tl.float8e4nv))
            tl.store(s_coat_ptr + row_s_base + g_cols, scale_coat)
        rstd = tl.rsqrt(total / width + eps)
        tl.store(rstd_ptr + row, rstd)
        for rk_idx in range(0, rk):
            rk_idx64 = tl.cast(rk_idx, tl.int64)
            cols = rk_idx64 * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + row_x_base + cols).to(tl.float32)
            weight = tl.load(weight_ptr + cols).to(tl.float32)
            output = (x * rstd) * (1.0 + weight)
            y_bf16 = output.to(tl.bfloat16)
            tl.store(out_ptr + row_x_base + cols, y_bf16)
            y_f32 = y_bf16.to(tl.float32)
            y_blk = tl.reshape(y_f32, [4, 32])
            amax = tl.max(tl.abs(y_blk), axis=1)
            code_u8, inv_scale = e8m0_rceil_scale_and_inv(amax)
            q_f8 = tl.reshape(
                tl.minimum(tl.maximum(y_blk * inv_scale[:, None], -448.0), 448.0),
                [BLOCK],
            ).to(tl.float8e4nv)
            tl.store(q_mx_ptr + row_x_base + cols, q_f8)
            sf_ptrs = sf_mx_ptr + (rm_idx * rk_i64 + rk_idx64) * 512 + r32 * 16 + r4 * 4 + offs_k4
            tl.store(sf_ptrs, code_u8)


@triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row"])
def _centered_norm_bwd_coat_fp8_kernel(
    grad_ptr,
    q_ptr,
    s_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    n_rows,
    width,
    groups_per_row,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * width
    row_s_base = row * groups_per_row
    rstd = tl.load(rstd_ptr + row)
    total = 0.0
    for g_start in range(0, groups_per_row, BLOCK_GROUPS):
        g_cols = g_start + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
        g_mask = g_cols < groups_per_row
        cols = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
        mask = g_mask[:, None]
        grad = tl.load(grad_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.load(q_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(s_ptr + row_s_base + g_cols, mask=g_mask, other=0.0)
        x = (q * scale[:, None]).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(tl.reshape(grad * (1.0 + weight) * x, (BLOCK,)), axis=0)
    correction = rstd * rstd * rstd * total / width
    for g_start in range(0, groups_per_row, BLOCK_GROUPS):
        g_cols = g_start + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
        g_mask = g_cols < groups_per_row
        cols = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
        mask = g_mask[:, None]
        grad = tl.load(grad_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.load(q_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(s_ptr + row_s_base + g_cols, mask=g_mask, other=0.0)
        x = (q * scale[:, None]).to(tl.bfloat16).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dx = grad * (1.0 + weight) * rstd - x * correction
        tl.store(dx_ptr + row_x_base + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row", "eps"])
def _centered_norm_fwd_coat_fp8_1pass_kernel(
    x_ptr,
    weight_ptr,
    residual_ptr,
    out_ptr,
    rstd_ptr,
    q_ptr,
    s_ptr,
    n_rows,
    width,
    groups_per_row,
    eps,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Single-pass row-cached centered RMSNorm + direct-COAT FP8 input pack with optional bit-exact residual add."""
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * tl.cast(width, tl.int64)
    row_s_base = row * tl.cast(groups_per_row, tl.int64)
    cols = tl.arange(0, BLOCK_H)
    in_col = cols < width
    x = tl.load((x_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(rstd_ptr + row, rstd)

    x_2d = tl.reshape(x, (BLOCK_GROUPS, GROUP_SIZE))
    amax_coat = tl.max(tl.abs(x_2d), axis=1)
    scale_coat = tl.maximum(amax_coat * (1.0 / 448.0), 1e-12)
    g_cols = tl.arange(0, BLOCK_GROUPS)
    g_mask = g_cols < groups_per_row
    tl.store((s_ptr + row_s_base) + g_cols, scale_coat, mask=g_mask)
    inv_scale_coat = 1.0 / scale_coat
    q_coat_f = x_2d * inv_scale_coat[:, None]
    q_coat_f = tl.where(q_coat_f > 448.0, 448.0, tl.where(q_coat_f < -448.0, -448.0, q_coat_f))
    tl.store((q_ptr + row_x_base) + cols, tl.reshape(q_coat_f, (BLOCK_H,)).to(tl.float8e4nv), mask=in_col)

    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    out_dtype = out_ptr.dtype.element_ty
    y_norm = ((x * rstd) * (1.0 + weight)).to(out_dtype)
    if HAS_RESIDUAL:
        residual = tl.load((residual_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
        output = _add_rn_f32(residual, y_norm.to(tl.float32)).to(out_dtype)
    else:
        output = y_norm
    tl.store((out_ptr + row_x_base) + cols, output, mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "width", "rk", "groups_per_row", "eps"])
def _centered_norm_fwd_coat_fp8_mxfp8_1pass_kernel(
    x_ptr,
    weight_ptr,
    residual_ptr,
    out_ptr,
    rstd_ptr,
    q_coat_ptr,
    s_coat_ptr,
    q_mx_ptr,
    sf_mx_ptr,
    n_rows,
    width,
    rk,
    groups_per_row,
    eps,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_RK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Single-pass row-cached centered RMSNorm emitting BOTH direct-COAT FP8 saved ``(q_coat, s_coat)`` for input
    ``x`` AND ``sm_120`` blocked MXFP8 ``(q_mx, sf_mx)`` for post-BF16 output ``y`` in one pass."""
    row = tl.program_id(0).to(tl.int64)
    rk_i64 = tl.cast(rk, tl.int64)
    rm_idx = row // 128
    row_in_128 = row % 128
    r4 = row_in_128 // 32
    r32 = row_in_128 % 32
    sf_row_ptr = sf_mx_ptr + (rm_idx * rk_i64) * 512 + r32 * 16 + r4 * 4
    if row >= n_rows:
        rk_offs = tl.arange(0, BLOCK_RK)
        rk_mask = rk_offs < rk
        offs_k4 = tl.arange(0, 4)
        sf_ptrs = sf_row_ptr + rk_offs[:, None] * 512 + offs_k4[None, :]
        tl.store(sf_ptrs, tl.zeros((BLOCK_RK, 4), dtype=tl.uint8), mask=rk_mask[:, None])
    else:
        row_x_base = row * tl.cast(width, tl.int64)
        row_s_base = row * tl.cast(groups_per_row, tl.int64)
        cols = tl.arange(0, BLOCK_H)
        in_col = cols < width
        x = tl.load((x_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
        tl.store(rstd_ptr + row, rstd)

        x_2d = tl.reshape(x, (BLOCK_GROUPS, GROUP_SIZE))
        amax_coat = tl.max(tl.abs(x_2d), axis=1)
        scale_coat = tl.maximum(amax_coat * (1.0 / 448.0), 1e-12)
        g_cols = tl.arange(0, BLOCK_GROUPS)
        g_mask = g_cols < groups_per_row
        tl.store((s_coat_ptr + row_s_base) + g_cols, scale_coat, mask=g_mask)
        inv_scale_coat = 1.0 / scale_coat
        q_coat_f = x_2d * inv_scale_coat[:, None]
        q_coat_f = tl.where(q_coat_f > 448.0, 448.0, tl.where(q_coat_f < -448.0, -448.0, q_coat_f))
        tl.store((q_coat_ptr + row_x_base) + cols, tl.reshape(q_coat_f, (BLOCK_H,)).to(tl.float8e4nv), mask=in_col)

        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        y_bf16 = ((x * rstd) * (1.0 + weight)).to(tl.bfloat16)
        if HAS_RESIDUAL:
            residual = tl.load((residual_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
            y_bf16 = _add_rn_f32(residual, y_bf16.to(tl.float32)).to(tl.bfloat16)
        tl.store((out_ptr + row_x_base) + cols, y_bf16, mask=in_col)
        y_f32 = tl.where(in_col, y_bf16.to(tl.float32), 0.0)
        y_blk = tl.reshape(y_f32, (BLOCK_RK * 4, 32))
        amax = tl.max(tl.abs(y_blk), axis=1)
        code_u8, inv_scale = e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(y_blk * inv_scale[:, None], -448.0), 448.0),
            (BLOCK_H,),
        ).to(tl.float8e4nv)
        tl.store((q_mx_ptr + row_x_base) + cols, q_f8, mask=in_col)
        rk_offs = tl.arange(0, BLOCK_RK)
        rk_mask = rk_offs < rk
        offs_k4 = tl.arange(0, 4)
        sf_ptrs = sf_row_ptr + rk_offs[:, None] * 512 + offs_k4[None, :]
        tl.store(sf_ptrs, tl.reshape(code_u8, (BLOCK_RK, 4)), mask=rk_mask[:, None])


@triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row"])
def _centered_norm_bwd_coat_fp8_1pass_kernel(
    grad_ptr,
    q_ptr,
    s_ptr,
    weight_ptr,
    rstd_ptr,
    grad_res_ptr,
    dx_ptr,
    n_rows,
    width,
    groups_per_row,
    GROUP_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_GRAD_RESIDUAL: tl.constexpr = False,
):
    """Single-pass row-cached direct-COAT FP8 centered RMSNorm backward (``width <= 8192``) with optional residual add."""
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * tl.cast(width, tl.int64)
    row_s_base = row * tl.cast(groups_per_row, tl.int64)
    cols = tl.arange(0, BLOCK_H)
    in_col = cols < width
    rstd = tl.load(rstd_ptr + row)
    grad = tl.load((grad_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    gw = grad * (1.0 + weight)
    q = tl.load((q_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    scale = tl.load((s_ptr + row_s_base) + (cols // GROUP_SIZE), mask=in_col, other=0.0)
    x = (q * scale).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(gw * x, axis=0)
    correction = rstd * rstd * rstd * total / width
    out_dtype = dx_ptr.dtype.element_ty
    dx = (gw * rstd - x * correction).to(out_dtype)
    if HAS_GRAD_RESIDUAL:
        grad_res = tl.load((grad_res_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
        dx = _add_rn_f32(dx.to(tl.float32), grad_res).to(out_dtype)
    tl.store((dx_ptr + row_x_base) + cols, dx, mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row"])
def _centered_norm_bwd_coat_fp8_amax_1pass_kernel(
    grad_ptr,
    q_ptr,
    s_ptr,
    weight_ptr,
    rstd_ptr,
    grad_res_ptr,
    dx_ptr,
    amax_bits_ptr,
    n_rows,
    width,
    groups_per_row,
    GROUP_SIZE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_GRAD_RESIDUAL: tl.constexpr = False,
):
    """Loop-free single-pass direct-COAT FP8 centered RMSNorm backward with optional residual add and exit amax."""
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * tl.cast(width, tl.int64)
    row_s_base = row * tl.cast(groups_per_row, tl.int64)
    cols = tl.arange(0, BLOCK_H)
    in_col = cols < width
    rstd = tl.load(rstd_ptr + row)
    grad = tl.load((grad_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    gw = grad * (1.0 + weight)
    q = tl.load((q_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
    scale = tl.load((s_ptr + row_s_base) + (cols // GROUP_SIZE), mask=in_col, other=0.0)
    x = (q * scale).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(gw * x, axis=0)
    correction = rstd * rstd * rstd * total / width
    out_dtype = dx_ptr.dtype.element_ty
    dx_out = (gw * rstd - x * correction).to(out_dtype)
    if HAS_GRAD_RESIDUAL:
        grad_res = tl.load((grad_res_ptr + row_x_base) + cols, mask=in_col, other=0.0).to(tl.float32)
        dx_out = _add_rn_f32(dx_out.to(tl.float32), grad_res).to(out_dtype)
    tl.store((dx_ptr + row_x_base) + cols, dx_out, mask=in_col)
    dx_f32 = tl.where(in_col, dx_out.to(tl.float32), 0.0)
    abs_bits = dx_f32.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    row_bits = tl.max(abs_bits, axis=0)
    local_bits = tl.where(row_bits > 0x7F800000, 0x7FC00000, row_bits)
    tl.atomic_max(amax_bits_ptr, local_bits, sem="relaxed", scope="gpu")


@triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row"])
def _centered_norm_bwd_coat_fp8_amax_kernel(
    grad_ptr,
    q_ptr,
    s_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    amax_bits_ptr,
    n_rows,
    width,
    groups_per_row,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Direct-COAT FP8 centered RMSNorm backward with persistent grid-stride post-BF16 ordered-int32 global amax."""
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n_rows_i64 = tl.cast(n_rows, tl.int64)
    width_i64 = tl.cast(width, tl.int64)
    groups_i64 = tl.cast(groups_per_row, tl.int64)
    out_dtype = dx_ptr.dtype.element_ty
    cta_max = tl.zeros((), dtype=tl.float32)
    cta_nan = tl.zeros((), dtype=tl.int32)
    row = pid
    while row < n_rows_i64:
        row_x_base = row * width_i64
        row_s_base = row * groups_i64
        rstd = tl.load(rstd_ptr + row)
        total = 0.0
        for g_start in range(0, groups_per_row, BLOCK_GROUPS):
            g_cols = g_start + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
            g_mask = g_cols < groups_per_row
            cols = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
            mask = g_mask[:, None]
            grad = tl.load(grad_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.load(q_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
            scale = tl.load(s_ptr + row_s_base + g_cols, mask=g_mask, other=0.0)
            x = (q * scale[:, None]).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            total += tl.sum(tl.reshape(grad * (1.0 + weight) * x, (BLOCK,)), axis=0)
        correction = rstd * rstd * rstd * total / width
        for g_start in range(0, groups_per_row, BLOCK_GROUPS):
            g_cols = g_start + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
            g_mask = g_cols < groups_per_row
            cols = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
            mask = g_mask[:, None]
            grad = tl.load(grad_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.load(q_ptr + row_x_base + cols, mask=mask, other=0.0).to(tl.float32)
            scale = tl.load(s_ptr + row_s_base + g_cols, mask=g_mask, other=0.0)
            x = (q * scale[:, None]).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dx = grad * (1.0 + weight) * rstd - x * correction
            dx_out = dx.to(out_dtype)
            tl.store(dx_ptr + row_x_base + cols, dx_out, mask=mask)
            dx_f32 = tl.reshape(tl.where(mask, dx_out.to(tl.float32), 0.0), (BLOCK,))
            cta_nan = cta_nan | (tl.sum((dx_f32 != dx_f32).to(tl.int32), axis=0) > 0).to(tl.int32)
            cta_max = tl.maximum(cta_max, tl.max(tl.abs(dx_f32), axis=0))
        row += num_progs
    local_bits = tl.where(cta_nan != 0, 0x7FC00000, cta_max.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_bits_ptr, local_bits, sem="relaxed", scope="gpu")


@triton.jit(do_not_specialize=["n_rows", "width", "groups_per_row"])
def _centered_norm_weight_bwd_coat_fp8_kernel(
    grad_ptr,
    q_ptr,
    s_ptr,
    rstd_ptr,
    dweight_ptr,
    n_rows,
    width,
    groups_per_row,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    g_cols = tl.program_id(0).to(tl.int64) * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_cols < groups_per_row
    cols = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]
    dweight = tl.zeros((BLOCK_GROUPS, GROUP_SIZE), dtype=tl.float32)
    for row in range(0, n_rows):
        row64 = tl.cast(row, tl.int64)
        grad = tl.load(grad_ptr + row64 * width + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.load(q_ptr + row64 * width + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(s_ptr + row64 * groups_per_row + g_cols, mask=g_mask, other=0.0)
        x = (q * scale[:, None]).to(tl.bfloat16).to(tl.float32)
        rstd = tl.load(rstd_ptr + row64)
        dweight += grad * (x * rstd)
    tl.store(dweight_ptr + cols, dweight, mask=mask)


def _launch_centered_norm_pack_coat_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    *,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, PackedCoatActivation, torch.Tensor]:
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Direct COAT centered_rms_norm expects torch.bfloat16, got {x.dtype}.")
    if _NORM_COLUMNS % group_size != 0 or x.shape[-1] % group_size != 0:
        raise ValueError(
            f"Direct COAT centered_rms_norm requires group_size={group_size} to divide both {_NORM_COLUMNS} and "
            f"width={x.shape[-1]}."
        )
    if residual is not None:
        _validate_residual(x, residual)
        residual = residual.contiguous()
    orig_shape = tuple(x.shape)
    x_c = x.contiguous()
    weight = weight.contiguous()
    width = x_c.shape[-1]
    n_rows = x_c.numel() // width
    groups_per_row = width // group_size
    n_groups = n_rows * groups_per_row
    out = torch.empty_like(x_c)
    rstd = torch.empty(n_rows, device=x_c.device, dtype=torch.float32)
    q_data = torch.empty((n_groups, group_size), device=x_c.device, dtype=COAT_FP8_DTYPE)
    scales = torch.empty((n_groups,), device=x_c.device, dtype=torch.float32)
    if n_rows > 0:
        block_h = _resolve_norm_1pass_block(width)
        if block_h is not None:
            _centered_norm_fwd_coat_fp8_1pass_kernel[(n_rows,)](
                x_c,
                weight,
                residual if residual is not None else x_c,
                out,
                rstd,
                q_data,
                scales,
                n_rows,
                width,
                groups_per_row,
                eps,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=block_h // group_size,
                BLOCK_H=block_h,
                HAS_RESIDUAL=residual is not None,
                num_warps=_norm_1pass_num_warps(block_h),
                num_stages=1,
            )
        else:
            _centered_norm_fwd_coat_fp8_kernel[(n_rows,)](
                x_c,
                weight,
                out,
                rstd,
                q_data,
                scales,
                n_rows,
                width,
                groups_per_row,
                eps,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=_NORM_COLUMNS // group_size,
                BLOCK=_NORM_COLUMNS,
            )
            if residual is not None:
                out = residual + out
    return out, PackedCoatActivation(q_data=q_data, scales=scales, orig_shape=orig_shape, group_size=group_size), rstd


def _launch_centered_norm_pack_coat_fp8_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    *,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, PackedCoatActivation, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.dtype != torch.bfloat16:
        raise ValueError(f"Direct COAT+MXFP8 centered_rms_norm expects torch.bfloat16, got {x.dtype}.")
    if _NORM_COLUMNS % group_size != 0 or x.shape[-1] % _NORM_COLUMNS != 0:
        raise ValueError(
            f"Direct COAT+MXFP8 centered_rms_norm requires group_size={group_size} dividing {_NORM_COLUMNS} and "
            f"width={x.shape[-1]} divisible by {_NORM_COLUMNS}."
        )
    if residual is not None:
        _validate_residual(x, residual)
        residual = residual.contiguous()
    orig_shape = tuple(x.shape)
    x_c = x.contiguous()
    weight = weight.contiguous()
    width = x_c.shape[-1]
    n_rows = x_c.numel() // width
    rk = width // _NORM_COLUMNS
    rm = (n_rows + 127) // 128
    groups_per_row = width // group_size
    n_groups = n_rows * groups_per_row
    out = torch.empty_like(x_c)
    rstd = torch.empty(n_rows, device=x_c.device, dtype=torch.float32)
    q_coat = torch.empty((n_groups, group_size), device=x_c.device, dtype=COAT_FP8_DTYPE)
    s_coat = torch.empty((n_groups,), device=x_c.device, dtype=torch.float32)
    q_mx = torch.empty((n_rows, width), device=x_c.device, dtype=torch.float8_e4m3fn)
    sf_mx = torch.empty((rm, rk, 32, 4, 4), device=x_c.device, dtype=torch.uint8)
    if n_rows > 0:
        block_h = _resolve_norm_1pass_block(width)
        if block_h is not None:
            _centered_norm_fwd_coat_fp8_mxfp8_1pass_kernel[(rm * 128,)](
                x_c,
                weight,
                residual if residual is not None else x_c,
                out,
                rstd,
                q_coat,
                s_coat,
                q_mx,
                sf_mx,
                n_rows,
                width,
                rk,
                groups_per_row,
                eps,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=block_h // group_size,
                BLOCK_H=block_h,
                BLOCK_RK=block_h // _NORM_COLUMNS,
                HAS_RESIDUAL=residual is not None,
                num_warps=_norm_1pass_num_warps(block_h),
                num_stages=1,
            )
        else:
            if residual is not None:
                raise ValueError(
                    "Strip-loop COAT+MXFP8 centered_rms_norm fallback does not support fused residual addition."
                )
            _centered_norm_fwd_coat_fp8_mxfp8_kernel[(rm * 128,)](
                x_c,
                weight,
                out,
                rstd,
                q_coat,
                s_coat,
                q_mx,
                sf_mx,
                n_rows,
                width,
                rk,
                groups_per_row,
                eps,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=_NORM_COLUMNS // group_size,
                BLOCK=_NORM_COLUMNS,
            )
    return (
        out,
        PackedCoatActivation(q_data=q_coat, scales=s_coat, orig_shape=orig_shape, group_size=group_size),
        rstd,
        q_mx,
        sf_mx,
    )


def _launch_centered_norm_backward_coat_fp8(
    grad: torch.Tensor,
    q_x: torch.Tensor,
    s_x: torch.Tensor,
    x_shape: tuple[int, ...],
    group_size: int,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    weight_grad: bool,
    *,
    emit_amax: bool = False,
    grad_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _validate_coat_fp8_storage(q_x, s_x, x_shape, group_size, "centered_rms_norm")
    if _NORM_COLUMNS % group_size != 0:
        raise ValueError(f"Direct COAT centered_rms_norm requires group_size={group_size} to divide {_NORM_COLUMNS}.")
    grad = grad.contiguous()
    q_x = q_x.contiguous()
    s_x = s_x.contiguous()
    weight = weight.contiguous()
    width = x_shape[-1]
    n_rows = math.prod(x_shape[:-1])
    groups_per_row = width // group_size
    block_groups = _NORM_COLUMNS // group_size
    dx = torch.empty(x_shape, device=q_x.device, dtype=torch.bfloat16)
    if grad_residual is not None:
        _validate_grad_residual(dx, grad_residual)
        if grad_residual.dtype != dx.dtype:
            grad_residual = grad_residual.to(dx.dtype)
        grad_residual = grad_residual.contiguous()
    block_h = _resolve_norm_1pass_block(width)
    if n_rows > 0:
        if emit_amax and dx.dtype == torch.bfloat16:
            amax_bits = torch.zeros((1,), dtype=torch.int32, device=dx.device)
            if block_h is not None and not muse_persistent_bwd_amax_enabled():
                _centered_norm_bwd_coat_fp8_amax_1pass_kernel[(n_rows,)](
                    grad,
                    q_x,
                    s_x,
                    weight,
                    rstd,
                    grad_residual if grad_residual is not None else grad,
                    dx,
                    amax_bits,
                    n_rows,
                    width,
                    groups_per_row,
                    GROUP_SIZE=group_size,
                    BLOCK_H=block_h,
                    HAS_GRAD_RESIDUAL=grad_residual is not None,
                    num_warps=_norm_1pass_num_warps(block_h),
                    num_stages=1,
                )
                attach_nvfp4_amax_bits(dx, amax_bits)
            else:
                grid = _bwd_amax_grid_size(n_rows, dx.device)
                _centered_norm_bwd_coat_fp8_amax_kernel[(grid,)](
                    grad,
                    q_x,
                    s_x,
                    weight,
                    rstd,
                    dx,
                    amax_bits,
                    n_rows,
                    width,
                    groups_per_row,
                    GROUP_SIZE=group_size,
                    BLOCK_GROUPS=block_groups,
                    BLOCK=_NORM_COLUMNS,
                )
                if grad_residual is not None:
                    dx = dx + grad_residual
                else:
                    attach_nvfp4_amax_bits(dx, amax_bits)
        elif block_h is not None:
            _centered_norm_bwd_coat_fp8_1pass_kernel[(n_rows,)](
                grad,
                q_x,
                s_x,
                weight,
                rstd,
                grad_residual if grad_residual is not None else grad,
                dx,
                n_rows,
                width,
                groups_per_row,
                GROUP_SIZE=group_size,
                BLOCK_H=block_h,
                HAS_GRAD_RESIDUAL=grad_residual is not None,
                num_warps=_norm_1pass_num_warps(block_h),
                num_stages=1,
            )
        else:
            _centered_norm_bwd_coat_fp8_kernel[(n_rows,)](
                grad,
                q_x,
                s_x,
                weight,
                rstd,
                dx,
                n_rows,
                width,
                groups_per_row,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=block_groups,
                BLOCK=_NORM_COLUMNS,
            )
            if grad_residual is not None:
                dx = dx + grad_residual
    if not weight_grad:
        return dx, None
    dweight = torch.empty_like(weight)
    if n_rows > 0:
        _centered_norm_weight_bwd_coat_fp8_kernel[(triton.cdiv(groups_per_row, block_groups),)](
            grad,
            q_x,
            s_x,
            rstd,
            dweight,
            n_rows,
            width,
            groups_per_row,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
        )
    else:
        dweight.zero_()
    return dx, dweight


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "heads",
        "seq_len",
        "stride_b",
        "stride_h",
        "stride_s",
        "stride_d",
        "cos_stride_b",
        "cos_stride_s",
        "cos_stride_d",
        "scale",
    ]
)
def _qk_norm_rope_fwd_kernel(
    x_ptr,
    out_ptr,
    rstd_ptr,
    cos_ptr,
    sin_ptr,
    n_rows,
    heads,
    seq_len,
    stride_b,
    stride_h,
    stride_s,
    stride_d,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    scale,
    eps,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALE_QUERY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // (heads * seq_len)
    head_seq = row % (heads * seq_len)
    seq = head_seq % seq_len
    head = head_seq // seq_len
    cols = tl.arange(0, BLOCK)
    in_col = cols < HEAD_DIM
    input_base = batch * stride_b + head * stride_h + seq * stride_s
    input_cells = input_base + cols * stride_d
    x = tl.load(x_ptr + input_cells, mask=in_col, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
    tl.store(rstd_ptr + row, rstd)
    input_dtype = x_ptr.dtype.element_ty
    output_dtype = out_ptr.dtype.element_ty
    normed = (x * rstd).to(input_dtype)
    if SCALE_QUERY:
        normed = (normed.to(tl.float32) * scale).to(input_dtype)
    if HAS_ROPE:
        partner_cols = tl.where(cols < HEAD_DIM // 2, cols + HEAD_DIM // 2, cols - HEAD_DIM // 2)
        partner = tl.load(x_ptr + input_base + partner_cols * stride_d, mask=in_col, other=0.0).to(tl.float32)
        partner_normed = (partner * rstd).to(input_dtype)
        if SCALE_QUERY:
            partner_normed = (partner_normed.to(tl.float32) * scale).to(input_dtype)
        rotated = tl.where(cols < HEAD_DIM // 2, -partner_normed.to(tl.float32), partner_normed.to(tl.float32)).to(
            input_dtype
        )
        cos_cells = batch * cos_stride_b + seq * cos_stride_s + cols * cos_stride_d
        cos = tl.load(cos_ptr + cos_cells, mask=in_col, other=0.0)
        sin = tl.load(sin_ptr + cos_cells, mask=in_col, other=0.0)
        first = (normed.to(tl.float32) * cos.to(tl.float32)).to(output_dtype)
        second = (rotated.to(tl.float32) * sin.to(tl.float32)).to(output_dtype)
        normed = (first.to(tl.float32) + second.to(tl.float32)).to(output_dtype)
    tl.store(out_ptr + row * HEAD_DIM + cols, normed, mask=in_col)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "heads",
        "seq_len",
        "stride_b",
        "stride_h",
        "stride_s",
        "stride_d",
        "cos_stride_b",
        "cos_stride_s",
        "cos_stride_d",
        "scale",
    ]
)
def _qk_norm_rope_bwd_kernel(
    grad_ptr,
    x_ptr,
    rstd_ptr,
    cos_ptr,
    sin_ptr,
    dx_ptr,
    n_rows,
    heads,
    seq_len,
    stride_b,
    stride_h,
    stride_s,
    stride_d,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    scale,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALE_QUERY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // (heads * seq_len)
    head_seq = row % (heads * seq_len)
    seq = head_seq % seq_len
    head = head_seq // seq_len
    cols = tl.arange(0, BLOCK)
    in_col = cols < HEAD_DIM
    grad = tl.load(grad_ptr + row * HEAD_DIM + cols, mask=in_col, other=0.0)
    dtype = grad_ptr.dtype.element_ty
    if HAS_ROPE:
        cos_cells = batch * cos_stride_b + seq * cos_stride_s + cols * cos_stride_d
        cos = tl.load(cos_ptr + cos_cells, mask=in_col, other=0.0)
        partner_cols = tl.where(cols < HEAD_DIM // 2, cols + HEAD_DIM // 2, cols - HEAD_DIM // 2)
        partner_cells = batch * cos_stride_b + seq * cos_stride_s + partner_cols * cos_stride_d
        partner_grad = tl.load(grad_ptr + row * HEAD_DIM + partner_cols, mask=in_col, other=0.0)
        partner_sin = tl.load(sin_ptr + partner_cells, mask=in_col, other=0.0)
        signed_partner = tl.where(cols < HEAD_DIM // 2, partner_grad.to(tl.float32), -partner_grad.to(tl.float32))
        grad_cos = (grad.to(tl.float32) * cos.to(tl.float32)).to(dtype)
        grad_sin = (signed_partner * partner_sin.to(tl.float32)).to(dtype)
        grad = (grad_cos.to(tl.float32) + grad_sin.to(tl.float32)).to(dtype)
    if SCALE_QUERY:
        grad = (grad.to(tl.float32) * scale).to(dtype)
    input_base = batch * stride_b + head * stride_h + seq * stride_s
    x = tl.load(x_ptr + input_base + cols * stride_d, mask=in_col, other=0.0).to(tl.float32)
    grad = grad.to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    total = tl.sum(grad * x, axis=0) / HEAD_DIM
    dx = grad * rstd - x * (rstd * rstd * rstd * total)
    tl.store(dx_ptr + row * HEAD_DIM + cols, dx, mask=in_col)


def _validate_qk(query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None) -> None:
    if query.ndim != 4 or key.ndim != 4 or query.shape[-1] != key.shape[-1]:
        raise ValueError("Muse Glimmer Q/K normalization takes [batch, heads, sequence, width] tensors")
    if query.shape[0] != key.shape[0] or query.shape[2] != key.shape[2]:
        raise ValueError("Muse Glimmer Q/K normalization requires matching batch and sequence dimensions")
    if query.shape[-1] % 2 or query.dtype != key.dtype or query.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("Muse Glimmer Q/K normalization takes an even head width in one floating dtype")
    if (cos is None) != (sin is None):
        raise ValueError("RoPE takes both cos and sin, or neither")
    if cos is not None:
        expected = (query.shape[0], query.shape[2], query.shape[3])
        if cos.shape[0] not in (1, query.shape[0]) or cos.shape[1:] != expected[1:] or sin.shape != cos.shape:
            raise ValueError("RoPE cos and sin must broadcast over [batch, sequence, head width]")


def _qk_norm_rope_fused_tile(head_dim: int) -> tuple[int, int]:
    """Return ``(block_m, num_warps)`` keeping register usage <= 64 with zero local spills."""
    if head_dim <= 128:
        return 8, 8
    if head_dim <= 256:
        return 4, 4
    return 1, 4


def _can_use_fused_qk_norm_rope(head_dim: int, gs_q: int | None, gs_k: int | None) -> bool:
    """Whether the single-read multi-row fused Q+K BHSD kernel handles this head width and COAT group-size pair."""
    if not muse_fused_qk_rope_enabled():
        return False
    if head_dim <= 0 or head_dim % 2 != 0:
        return False
    half = head_dim // 2
    block_half = triton.next_power_of_2(half)
    if gs_q is not None and (half % gs_q != 0 or block_half % gs_q != 0):
        return False
    if gs_k is not None and (half % gs_k != 0 or block_half % gs_k != 0):
        return False
    return not (gs_q is not None and gs_k is not None and gs_q != gs_k)


def _is_bshd_transposed(tensor: torch.Tensor) -> bool:
    """Return True when a non-contiguous 4-D BHSD tensor is contiguous in BSHD order."""
    return tensor.ndim == 4 and not tensor.is_contiguous() and tensor.transpose(1, 2).is_contiguous()


def _pack_qk_bhsd_strides(tensor: torch.Tensor, head_dim: int) -> tuple[bool, int, int, int, int]:
    """Return ``(row_aligned, sb, sh, ss, sd)`` for a 4-D BHSD tensor.

    Dividing outer strides by ``head_dim`` when ``sd == 1`` lets the Triton kernel multiply by constexpr ``HEAD_DIM``,
    proving cache-line alignment and unit-stride vectorization across both contiguous BHSD and BSHD-transposed BHSD
    views in a single compiled specialization.
    """
    sb, sh, ss, sd = tensor.stride()
    if sd == 1 and sb % head_dim == 0 and sh % head_dim == 0 and ss % head_dim == 0:
        return True, sb // head_dim, sh // head_dim, ss // head_dim, 1
    return False, sb, sh, ss, sd


def _pack_rope_strides(
    cos: torch.Tensor | None, sin: torch.Tensor | None, head_dim: int
) -> tuple[bool, int, int, int]:
    """Return ``(row_aligned, sb, ss, sd)`` for broadcast RoPE ``cos``/``sin`` tables."""
    if cos is None or sin is None:
        return True, 0, 0, 1
    cb, cs, cd = cos.stride()
    if cd == 1 and cb % head_dim == 0 and cs % head_dim == 0:
        return True, cb // head_dim, cs // head_dim, 1
    return False, cb, cs, cd


def _broadcast_rope_batch(
    batch_size: int, cos: torch.Tensor | None, sin: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if cos is not None and cos.shape[0] == 1 and batch_size != 1:
        return cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)
    return cos, sin


def _broadcast_rope(
    query: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    return _broadcast_rope_batch(query.shape[0], cos, sin)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "heads",
        "seq_len",
        "stride_b",
        "stride_h",
        "stride_s",
        "stride_d",
        "cos_stride_b",
        "cos_stride_s",
        "cos_stride_d",
        "scale",
        "eps",
    ]
)
def _qk_norm_rope_fwd_pack_coat_fp8_kernel(
    x_ptr,
    out_ptr,
    rstd_ptr,
    q_ptr,
    s_ptr,
    cos_ptr,
    sin_ptr,
    n_rows,
    heads,
    seq_len,
    stride_b,
    stride_h,
    stride_s,
    stride_d,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    scale,
    eps,
    HEAD_DIM: tl.constexpr,
    GROUPS_PER_ROW: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALE_QUERY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // (heads * seq_len)
    head_seq = row % (heads * seq_len)
    seq = head_seq % seq_len
    head = head_seq // seq_len
    g_cols = tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_cols < GROUPS_PER_ROW
    cols_2d = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask_2d = g_mask[:, None]
    input_base = batch * stride_b + head * stride_h + seq * stride_s
    x_2d = tl.load(x_ptr + input_base + cols_2d * stride_d, mask=mask_2d, other=0.0).to(tl.float32)

    amax = tl.max(tl.abs(x_2d), axis=1)
    coat_scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    inv_scale = 1.0 / coat_scale
    q_f = x_2d * inv_scale[:, None]
    q_f = tl.where(q_f > 448.0, 448.0, tl.where(q_f < -448.0, -448.0, q_f))
    tl.store(q_ptr + row * HEAD_DIM + cols_2d, q_f.to(tl.float8e4nv), mask=mask_2d)
    tl.store(s_ptr + row * GROUPS_PER_ROW + g_cols, coat_scale, mask=g_mask)

    cols = tl.arange(0, BLOCK).to(tl.int64)
    in_col = cols < HEAD_DIM
    x = tl.reshape(x_2d, (BLOCK,))
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps)
    tl.store(rstd_ptr + row, rstd)
    input_dtype = x_ptr.dtype.element_ty
    output_dtype = out_ptr.dtype.element_ty
    normed = (x * rstd).to(input_dtype)
    if SCALE_QUERY:
        normed = (normed.to(tl.float32) * scale).to(input_dtype)
    if HAS_ROPE:
        partner_cols = tl.where(cols < HEAD_DIM // 2, cols + HEAD_DIM // 2, cols - HEAD_DIM // 2)
        partner = tl.load(x_ptr + input_base + partner_cols * stride_d, mask=in_col, other=0.0).to(tl.float32)
        partner_normed = (partner * rstd).to(input_dtype)
        if SCALE_QUERY:
            partner_normed = (partner_normed.to(tl.float32) * scale).to(input_dtype)
        rotated = tl.where(cols < HEAD_DIM // 2, -partner_normed.to(tl.float32), partner_normed.to(tl.float32)).to(
            input_dtype
        )
        cos_cells = batch * cos_stride_b + seq * cos_stride_s + cols * cos_stride_d
        cos = tl.load(cos_ptr + cos_cells, mask=in_col, other=0.0)
        sin = tl.load(sin_ptr + cos_cells, mask=in_col, other=0.0)
        first = (normed.to(tl.float32) * cos.to(tl.float32)).to(output_dtype)
        second = (rotated.to(tl.float32) * sin.to(tl.float32)).to(output_dtype)
        normed = (first.to(tl.float32) + second.to(tl.float32)).to(output_dtype)
    tl.store(out_ptr + row * HEAD_DIM + cols, normed, mask=in_col)


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "heads",
        "seq_len",
        "cos_stride_b",
        "cos_stride_s",
        "cos_stride_d",
        "scale",
    ]
)
def _qk_norm_rope_bwd_coat_fp8_kernel(
    grad_ptr,
    q_ptr,
    s_ptr,
    rstd_ptr,
    cos_ptr,
    sin_ptr,
    dx_ptr,
    n_rows,
    heads,
    seq_len,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    scale,
    HEAD_DIM: tl.constexpr,
    GROUPS_PER_ROW: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALE_QUERY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // (heads * seq_len)
    head_seq = row % (heads * seq_len)
    seq = head_seq % seq_len
    cols = tl.arange(0, BLOCK).to(tl.int64)
    in_col = cols < HEAD_DIM
    grad = tl.load(grad_ptr + row * HEAD_DIM + cols, mask=in_col, other=0.0)
    dtype = grad_ptr.dtype.element_ty
    if HAS_ROPE:
        cos_cells = batch * cos_stride_b + seq * cos_stride_s + cols * cos_stride_d
        cos = tl.load(cos_ptr + cos_cells, mask=in_col, other=0.0)
        partner_cols = tl.where(cols < HEAD_DIM // 2, cols + HEAD_DIM // 2, cols - HEAD_DIM // 2)
        partner_cells = batch * cos_stride_b + seq * cos_stride_s + partner_cols * cos_stride_d
        partner_grad = tl.load(grad_ptr + row * HEAD_DIM + partner_cols, mask=in_col, other=0.0)
        partner_sin = tl.load(sin_ptr + partner_cells, mask=in_col, other=0.0)
        signed_partner = tl.where(cols < HEAD_DIM // 2, partner_grad.to(tl.float32), -partner_grad.to(tl.float32))
        grad_cos = (grad.to(tl.float32) * cos.to(tl.float32)).to(dtype)
        grad_sin = (signed_partner * partner_sin.to(tl.float32)).to(dtype)
        grad = (grad_cos.to(tl.float32) + grad_sin.to(tl.float32)).to(dtype)
    if SCALE_QUERY:
        grad = (grad.to(tl.float32) * scale).to(dtype)
    g_cols = tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_cols < GROUPS_PER_ROW
    cols_2d = g_cols[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask_2d = g_mask[:, None]
    q_x = tl.load(q_ptr + row * HEAD_DIM + cols_2d, mask=mask_2d, other=0.0).to(tl.float32)
    s_x = tl.load(s_ptr + row * GROUPS_PER_ROW + g_cols, mask=g_mask, other=0.0)
    x = tl.reshape((q_x * s_x[:, None]).to(tl.bfloat16).to(tl.float32), (BLOCK,))
    grad = grad.to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    total = tl.sum(grad * x, axis=0) / HEAD_DIM
    dx = grad * rstd - x * (rstd * rstd * rstd * total)
    tl.store(dx_ptr + row * HEAD_DIM + cols, dx, mask=in_col)


@triton.jit
def _qk_norm_rope_fused_fwd_rows(
    local_pid,
    x_ptr,
    out_ptr,
    rstd_ptr,
    coat_q_ptr,
    coat_s_ptr,
    cos_ptr,
    sin_ptr,
    n_rows,
    heads,
    seq_len,
    stride_b,
    stride_h,
    stride_s,
    stride_d,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    scale,
    eps,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROW_ALIGNED: tl.constexpr,
    COS_ROW_ALIGNED: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALE_QUERY: tl.constexpr,
    PACK_COAT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_GROUPS: tl.constexpr,
    BLOCK_HALF_GROUPS: tl.constexpr,
):
    rows = local_pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_HALF).to(tl.int64)
    in_half = cols < HALF
    mask_2d = row_mask[:, None] & in_half[None, :]

    batch_head = rows // seq_len
    seq = rows % seq_len
    batch = batch_head // heads
    head = batch_head % heads

    # Single HBM read split into [0:HALF) and [HALF:HEAD_DIM) in registers.
    if ROW_ALIGNED:
        input_base = (batch * stride_b + head * stride_h + seq * stride_s) * HEAD_DIM
        x_lo = tl.load(x_ptr + input_base[:, None] + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + input_base[:, None] + (cols + HALF)[None, :], mask=mask_2d, other=0.0).to(tl.float32)
    else:
        input_base = batch * stride_b + head * stride_h + seq * stride_s
        x_lo = tl.load(x_ptr + input_base[:, None] + cols[None, :] * stride_d, mask=mask_2d, other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + input_base[:, None] + (cols + HALF)[None, :] * stride_d, mask=mask_2d, other=0.0).to(
            tl.float32
        )

    out_row_offsets = rows[:, None] * HEAD_DIM
    if PACK_COAT:
        g_lo = tl.arange(0, BLOCK_HALF_GROUPS).to(tl.int64)
        g_mask = row_mask[:, None] & (g_lo < HALF_GROUPS)[None, :]
        groups_per_row = HALF_GROUPS * 2

        x_lo_g = tl.reshape(x_lo, (BLOCK_M, BLOCK_HALF_GROUPS, GROUP_SIZE))
        amax_lo = tl.max(tl.abs(x_lo_g), axis=2)
        scale_lo = tl.maximum(amax_lo * (1.0 / 448.0), 1e-12)
        q_lo = x_lo_g * (1.0 / scale_lo)[:, :, None]
        q_lo = tl.where(q_lo > 448.0, 448.0, tl.where(q_lo < -448.0, -448.0, q_lo))
        tl.store(
            coat_q_ptr + out_row_offsets + cols[None, :],
            tl.reshape(q_lo.to(tl.float8e4nv), (BLOCK_M, BLOCK_HALF)),
            mask=mask_2d,
        )
        tl.store(coat_s_ptr + rows[:, None] * groups_per_row + g_lo[None, :], scale_lo, mask=g_mask)

        x_hi_g = tl.reshape(x_hi, (BLOCK_M, BLOCK_HALF_GROUPS, GROUP_SIZE))
        amax_hi = tl.max(tl.abs(x_hi_g), axis=2)
        scale_hi = tl.maximum(amax_hi * (1.0 / 448.0), 1e-12)
        q_hi = x_hi_g * (1.0 / scale_hi)[:, :, None]
        q_hi = tl.where(q_hi > 448.0, 448.0, tl.where(q_hi < -448.0, -448.0, q_hi))
        tl.store(
            coat_q_ptr + out_row_offsets + (cols + HALF)[None, :],
            tl.reshape(q_hi.to(tl.float8e4nv), (BLOCK_M, BLOCK_HALF)),
            mask=mask_2d,
        )
        tl.store(coat_s_ptr + rows[:, None] * groups_per_row + (g_lo + HALF_GROUPS)[None, :], scale_hi, mask=g_mask)

    sum_sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)

    input_dtype = x_ptr.dtype.element_ty
    output_dtype = out_ptr.dtype.element_ty
    n_lo = (x_lo * rstd[:, None]).to(input_dtype)
    n_hi = (x_hi * rstd[:, None]).to(input_dtype)
    if SCALE_QUERY:
        n_lo = (n_lo.to(tl.float32) * scale).to(input_dtype)
        n_hi = (n_hi.to(tl.float32) * scale).to(input_dtype)

    if HAS_ROPE:
        n_lo_f = n_lo.to(tl.float32)
        n_hi_f = n_hi.to(tl.float32)
        if COS_ROW_ALIGNED:
            cos_base = (batch * cos_stride_b + seq * cos_stride_s) * HEAD_DIM
            cos_lo = tl.load(cos_ptr + cos_base[:, None] + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            sin_lo = tl.load(sin_ptr + cos_base[:, None] + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            out_lo = (
                (n_lo_f * cos_lo).to(output_dtype).to(tl.float32) + (-n_hi_f * sin_lo).to(output_dtype).to(tl.float32)
            ).to(output_dtype)
            tl.store(out_ptr + out_row_offsets + cols[None, :], out_lo, mask=mask_2d)

            cos_hi = tl.load(cos_ptr + cos_base[:, None] + (cols + HALF)[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            sin_hi = tl.load(sin_ptr + cos_base[:, None] + (cols + HALF)[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            out_hi = (
                (n_hi_f * cos_hi).to(output_dtype).to(tl.float32) + (n_lo_f * sin_hi).to(output_dtype).to(tl.float32)
            ).to(output_dtype)
            tl.store(out_ptr + out_row_offsets + (cols + HALF)[None, :], out_hi, mask=mask_2d)
        else:
            cos_base = batch * cos_stride_b + seq * cos_stride_s
            cos_lo = tl.load(cos_ptr + cos_base[:, None] + cols[None, :] * cos_stride_d, mask=mask_2d, other=0.0).to(
                tl.float32
            )
            sin_lo = tl.load(sin_ptr + cos_base[:, None] + cols[None, :] * cos_stride_d, mask=mask_2d, other=0.0).to(
                tl.float32
            )
            out_lo = (
                (n_lo_f * cos_lo).to(output_dtype).to(tl.float32) + (-n_hi_f * sin_lo).to(output_dtype).to(tl.float32)
            ).to(output_dtype)
            tl.store(out_ptr + out_row_offsets + cols[None, :], out_lo, mask=mask_2d)

            cos_hi = tl.load(
                cos_ptr + cos_base[:, None] + (cols + HALF)[None, :] * cos_stride_d, mask=mask_2d, other=0.0
            ).to(tl.float32)
            sin_hi = tl.load(
                sin_ptr + cos_base[:, None] + (cols + HALF)[None, :] * cos_stride_d, mask=mask_2d, other=0.0
            ).to(tl.float32)
            out_hi = (
                (n_hi_f * cos_hi).to(output_dtype).to(tl.float32) + (n_lo_f * sin_hi).to(output_dtype).to(tl.float32)
            ).to(output_dtype)
            tl.store(out_ptr + out_row_offsets + (cols + HALF)[None, :], out_hi, mask=mask_2d)
    else:
        tl.store(out_ptr + out_row_offsets + cols[None, :], n_lo.to(output_dtype), mask=mask_2d)
        tl.store(out_ptr + out_row_offsets + (cols + HALF)[None, :], n_hi.to(output_dtype), mask=mask_2d)


@triton.jit(
    do_not_specialize=[
        "grid_q",
        "n_q_rows",
        "n_k_rows",
        "q_heads",
        "k_heads",
        "seq_len",
        "q_stride_b",
        "q_stride_h",
        "q_stride_s",
        "q_stride_d",
        "k_stride_b",
        "k_stride_h",
        "k_stride_s",
        "k_stride_d",
        "cos_stride_b",
        "cos_stride_s",
        "cos_stride_d",
        "scale",
        "eps",
    ]
)
def _qk_norm_rope_fused_fwd_kernel(
    q_ptr,
    q_out_ptr,
    q_rstd_ptr,
    q_coat_q_ptr,
    q_coat_s_ptr,
    k_ptr,
    k_out_ptr,
    k_rstd_ptr,
    k_coat_q_ptr,
    k_coat_s_ptr,
    cos_ptr,
    sin_ptr,
    grid_q,
    n_q_rows,
    n_k_rows,
    q_heads,
    k_heads,
    seq_len,
    q_stride_b,
    q_stride_h,
    q_stride_s,
    q_stride_d,
    k_stride_b,
    k_stride_h,
    k_stride_s,
    k_stride_d,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    scale,
    eps,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    Q_ROW_ALIGNED: tl.constexpr,
    K_ROW_ALIGNED: tl.constexpr,
    COS_ROW_ALIGNED: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    PACK_Q_COAT: tl.constexpr,
    PACK_K_COAT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_GROUPS: tl.constexpr,
    BLOCK_HALF_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid < grid_q:
        _qk_norm_rope_fused_fwd_rows(
            pid,
            q_ptr,
            q_out_ptr,
            q_rstd_ptr,
            q_coat_q_ptr,
            q_coat_s_ptr,
            cos_ptr,
            sin_ptr,
            n_q_rows,
            q_heads,
            seq_len,
            q_stride_b,
            q_stride_h,
            q_stride_s,
            q_stride_d,
            cos_stride_b,
            cos_stride_s,
            cos_stride_d,
            scale,
            eps,
            HEAD_DIM=HEAD_DIM,
            HALF=HALF,
            BLOCK_HALF=BLOCK_HALF,
            BLOCK_M=BLOCK_M,
            ROW_ALIGNED=Q_ROW_ALIGNED,
            COS_ROW_ALIGNED=COS_ROW_ALIGNED,
            HAS_ROPE=HAS_ROPE,
            SCALE_QUERY=True,
            PACK_COAT=PACK_Q_COAT,
            GROUP_SIZE=GROUP_SIZE,
            HALF_GROUPS=HALF_GROUPS,
            BLOCK_HALF_GROUPS=BLOCK_HALF_GROUPS,
        )
    else:
        _qk_norm_rope_fused_fwd_rows(
            pid - grid_q,
            k_ptr,
            k_out_ptr,
            k_rstd_ptr,
            k_coat_q_ptr,
            k_coat_s_ptr,
            cos_ptr,
            sin_ptr,
            n_k_rows,
            k_heads,
            seq_len,
            k_stride_b,
            k_stride_h,
            k_stride_s,
            k_stride_d,
            cos_stride_b,
            cos_stride_s,
            cos_stride_d,
            scale,
            eps,
            HEAD_DIM=HEAD_DIM,
            HALF=HALF,
            BLOCK_HALF=BLOCK_HALF,
            BLOCK_M=BLOCK_M,
            ROW_ALIGNED=K_ROW_ALIGNED,
            COS_ROW_ALIGNED=COS_ROW_ALIGNED,
            HAS_ROPE=HAS_ROPE,
            SCALE_QUERY=False,
            PACK_COAT=PACK_K_COAT,
            GROUP_SIZE=GROUP_SIZE,
            HALF_GROUPS=HALF_GROUPS,
            BLOCK_HALF_GROUPS=BLOCK_HALF_GROUPS,
        )


@triton.jit
def _qk_norm_rope_fused_bwd_rows(
    local_pid,
    grad_ptr,
    x_ptr,
    coat_s_ptr,
    rstd_ptr,
    cos_ptr,
    sin_ptr,
    dx_ptr,
    n_rows,
    heads,
    seq_len,
    grad_stride_b,
    grad_stride_h,
    grad_stride_s,
    grad_stride_d,
    x_stride_b,
    x_stride_h,
    x_stride_s,
    x_stride_d,
    dx_stride_b,
    dx_stride_h,
    dx_stride_s,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    scale,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GRAD_ROW_ALIGNED: tl.constexpr,
    X_ROW_ALIGNED: tl.constexpr,
    COS_ROW_ALIGNED: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SCALE_QUERY: tl.constexpr,
    UNPACK_COAT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_GROUPS: tl.constexpr,
    BLOCK_HALF_GROUPS: tl.constexpr,
):
    rows = local_pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    row_mask = rows < n_rows
    cols = tl.arange(0, BLOCK_HALF).to(tl.int64)
    in_half = cols < HALF
    mask_2d = row_mask[:, None] & in_half[None, :]

    batch_head = rows // seq_len
    seq = rows % seq_len
    batch = batch_head // heads
    head = batch_head % heads

    if GRAD_ROW_ALIGNED:
        grad_base = (batch * grad_stride_b + head * grad_stride_h + seq * grad_stride_s) * HEAD_DIM
        g_lo = tl.load(grad_ptr + grad_base[:, None] + cols[None, :], mask=mask_2d, other=0.0)
        g_hi = tl.load(grad_ptr + grad_base[:, None] + (cols + HALF)[None, :], mask=mask_2d, other=0.0)
    else:
        grad_base = batch * grad_stride_b + head * grad_stride_h + seq * grad_stride_s
        g_lo = tl.load(grad_ptr + grad_base[:, None] + cols[None, :] * grad_stride_d, mask=mask_2d, other=0.0)
        g_hi = tl.load(grad_ptr + grad_base[:, None] + (cols + HALF)[None, :] * grad_stride_d, mask=mask_2d, other=0.0)
    dtype = grad_ptr.dtype.element_ty

    if HAS_ROPE:
        g_lo_f = g_lo.to(tl.float32)
        g_hi_f = g_hi.to(tl.float32)
        if COS_ROW_ALIGNED:
            cos_base = (batch * cos_stride_b + seq * cos_stride_s) * HEAD_DIM
            cos_lo = tl.load(cos_ptr + cos_base[:, None] + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            sin_hi = tl.load(sin_ptr + cos_base[:, None] + (cols + HALF)[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            g_lo_rot = ((g_lo_f * cos_lo).to(dtype).to(tl.float32) + (g_hi_f * sin_hi).to(dtype).to(tl.float32)).to(
                dtype
            )

            cos_hi = tl.load(cos_ptr + cos_base[:, None] + (cols + HALF)[None, :], mask=mask_2d, other=0.0).to(
                tl.float32
            )
            sin_lo = tl.load(sin_ptr + cos_base[:, None] + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            g_hi_rot = ((g_hi_f * cos_hi).to(dtype).to(tl.float32) + (-g_lo_f * sin_lo).to(dtype).to(tl.float32)).to(
                dtype
            )
        else:
            cos_base = batch * cos_stride_b + seq * cos_stride_s
            cos_lo = tl.load(cos_ptr + cos_base[:, None] + cols[None, :] * cos_stride_d, mask=mask_2d, other=0.0).to(
                tl.float32
            )
            sin_hi = tl.load(
                sin_ptr + cos_base[:, None] + (cols + HALF)[None, :] * cos_stride_d, mask=mask_2d, other=0.0
            ).to(tl.float32)
            g_lo_rot = ((g_lo_f * cos_lo).to(dtype).to(tl.float32) + (g_hi_f * sin_hi).to(dtype).to(tl.float32)).to(
                dtype
            )

            cos_hi = tl.load(
                cos_ptr + cos_base[:, None] + (cols + HALF)[None, :] * cos_stride_d, mask=mask_2d, other=0.0
            ).to(tl.float32)
            sin_lo = tl.load(sin_ptr + cos_base[:, None] + cols[None, :] * cos_stride_d, mask=mask_2d, other=0.0).to(
                tl.float32
            )
            g_hi_rot = ((g_hi_f * cos_hi).to(dtype).to(tl.float32) + (-g_lo_f * sin_lo).to(dtype).to(tl.float32)).to(
                dtype
            )
        g_lo = g_lo_rot
        g_hi = g_hi_rot

    if SCALE_QUERY:
        g_lo = (g_lo.to(tl.float32) * scale).to(dtype)
        g_hi = (g_hi.to(tl.float32) * scale).to(dtype)

    if UNPACK_COAT:
        row_offsets = rows[:, None] * HEAD_DIM
        g_idx = tl.arange(0, BLOCK_HALF_GROUPS).to(tl.int64)
        g_mask = row_mask[:, None] & (g_idx < HALF_GROUPS)[None, :]
        groups_per_row = HALF_GROUPS * 2

        q_lo = tl.load(x_ptr + row_offsets + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        s_lo = tl.load(coat_s_ptr + rows[:, None] * groups_per_row + g_idx[None, :], mask=g_mask, other=0.0)
        x_lo = tl.reshape(
            (tl.reshape(q_lo, (BLOCK_M, BLOCK_HALF_GROUPS, GROUP_SIZE)) * s_lo[:, :, None])
            .to(tl.bfloat16)
            .to(tl.float32),
            (BLOCK_M, BLOCK_HALF),
        )

        q_hi = tl.load(x_ptr + row_offsets + (cols + HALF)[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        s_hi = tl.load(
            coat_s_ptr + rows[:, None] * groups_per_row + (g_idx + HALF_GROUPS)[None, :], mask=g_mask, other=0.0
        )
        x_hi = tl.reshape(
            (tl.reshape(q_hi, (BLOCK_M, BLOCK_HALF_GROUPS, GROUP_SIZE)) * s_hi[:, :, None])
            .to(tl.bfloat16)
            .to(tl.float32),
            (BLOCK_M, BLOCK_HALF),
        )
    elif X_ROW_ALIGNED:
        input_base = (batch * x_stride_b + head * x_stride_h + seq * x_stride_s) * HEAD_DIM
        x_lo = tl.load(x_ptr + input_base[:, None] + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + input_base[:, None] + (cols + HALF)[None, :], mask=mask_2d, other=0.0).to(tl.float32)
    else:
        input_base = batch * x_stride_b + head * x_stride_h + seq * x_stride_s
        x_lo = tl.load(x_ptr + input_base[:, None] + cols[None, :] * x_stride_d, mask=mask_2d, other=0.0).to(
            tl.float32
        )
        x_hi = tl.load(x_ptr + input_base[:, None] + (cols + HALF)[None, :] * x_stride_d, mask=mask_2d, other=0.0).to(
            tl.float32
        )

    g_lo_f2 = g_lo.to(tl.float32)
    g_hi_f2 = g_hi.to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)
    total = tl.sum(g_lo_f2 * x_lo + g_hi_f2 * x_hi, axis=1) / HEAD_DIM
    coeff = rstd * rstd * rstd * total
    dx_lo = g_lo_f2 * rstd[:, None] - x_lo * coeff[:, None]
    dx_hi = g_hi_f2 * rstd[:, None] - x_hi * coeff[:, None]
    dx_base = (batch * dx_stride_b + head * dx_stride_h + seq * dx_stride_s) * HEAD_DIM
    tl.store(dx_ptr + dx_base[:, None] + cols[None, :], dx_lo, mask=mask_2d)
    tl.store(dx_ptr + dx_base[:, None] + (cols + HALF)[None, :], dx_hi, mask=mask_2d)


@triton.jit(
    do_not_specialize=[
        "grid_q",
        "n_q_rows",
        "n_k_rows",
        "q_heads",
        "k_heads",
        "seq_len",
        "gq_stride_b",
        "gq_stride_h",
        "gq_stride_s",
        "gq_stride_d",
        "gk_stride_b",
        "gk_stride_h",
        "gk_stride_s",
        "gk_stride_d",
        "qx_stride_b",
        "qx_stride_h",
        "qx_stride_s",
        "qx_stride_d",
        "kx_stride_b",
        "kx_stride_h",
        "kx_stride_s",
        "kx_stride_d",
        "dq_stride_b",
        "dq_stride_h",
        "dq_stride_s",
        "dk_stride_b",
        "dk_stride_h",
        "dk_stride_s",
        "cos_stride_b",
        "cos_stride_s",
        "cos_stride_d",
        "scale",
    ]
)
def _qk_norm_rope_fused_bwd_kernel(
    grad_q_ptr,
    q_x_ptr,
    q_coat_s_ptr,
    q_rstd_ptr,
    dq_ptr,
    grad_k_ptr,
    k_x_ptr,
    k_coat_s_ptr,
    k_rstd_ptr,
    dk_ptr,
    cos_ptr,
    sin_ptr,
    grid_q,
    n_q_rows,
    n_k_rows,
    q_heads,
    k_heads,
    seq_len,
    gq_stride_b,
    gq_stride_h,
    gq_stride_s,
    gq_stride_d,
    gk_stride_b,
    gk_stride_h,
    gk_stride_s,
    gk_stride_d,
    qx_stride_b,
    qx_stride_h,
    qx_stride_s,
    qx_stride_d,
    kx_stride_b,
    kx_stride_h,
    kx_stride_s,
    kx_stride_d,
    dq_stride_b,
    dq_stride_h,
    dq_stride_s,
    dk_stride_b,
    dk_stride_h,
    dk_stride_s,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    scale,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GQ_ROW_ALIGNED: tl.constexpr,
    GK_ROW_ALIGNED: tl.constexpr,
    QX_ROW_ALIGNED: tl.constexpr,
    KX_ROW_ALIGNED: tl.constexpr,
    COS_ROW_ALIGNED: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    UNPACK_Q_COAT: tl.constexpr,
    UNPACK_K_COAT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HALF_GROUPS: tl.constexpr,
    BLOCK_HALF_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if pid < grid_q:
        _qk_norm_rope_fused_bwd_rows(
            pid,
            grad_q_ptr,
            q_x_ptr,
            q_coat_s_ptr,
            q_rstd_ptr,
            cos_ptr,
            sin_ptr,
            dq_ptr,
            n_q_rows,
            q_heads,
            seq_len,
            gq_stride_b,
            gq_stride_h,
            gq_stride_s,
            gq_stride_d,
            qx_stride_b,
            qx_stride_h,
            qx_stride_s,
            qx_stride_d,
            dq_stride_b,
            dq_stride_h,
            dq_stride_s,
            cos_stride_b,
            cos_stride_s,
            cos_stride_d,
            scale,
            HEAD_DIM=HEAD_DIM,
            HALF=HALF,
            BLOCK_HALF=BLOCK_HALF,
            BLOCK_M=BLOCK_M,
            GRAD_ROW_ALIGNED=GQ_ROW_ALIGNED,
            X_ROW_ALIGNED=QX_ROW_ALIGNED,
            COS_ROW_ALIGNED=COS_ROW_ALIGNED,
            HAS_ROPE=HAS_ROPE,
            SCALE_QUERY=True,
            UNPACK_COAT=UNPACK_Q_COAT,
            GROUP_SIZE=GROUP_SIZE,
            HALF_GROUPS=HALF_GROUPS,
            BLOCK_HALF_GROUPS=BLOCK_HALF_GROUPS,
        )
    else:
        _qk_norm_rope_fused_bwd_rows(
            pid - grid_q,
            grad_k_ptr,
            k_x_ptr,
            k_coat_s_ptr,
            k_rstd_ptr,
            cos_ptr,
            sin_ptr,
            dk_ptr,
            n_k_rows,
            k_heads,
            seq_len,
            gk_stride_b,
            gk_stride_h,
            gk_stride_s,
            gk_stride_d,
            kx_stride_b,
            kx_stride_h,
            kx_stride_s,
            kx_stride_d,
            dk_stride_b,
            dk_stride_h,
            dk_stride_s,
            cos_stride_b,
            cos_stride_s,
            cos_stride_d,
            scale,
            HEAD_DIM=HEAD_DIM,
            HALF=HALF,
            BLOCK_HALF=BLOCK_HALF,
            BLOCK_M=BLOCK_M,
            GRAD_ROW_ALIGNED=GK_ROW_ALIGNED,
            X_ROW_ALIGNED=KX_ROW_ALIGNED,
            COS_ROW_ALIGNED=COS_ROW_ALIGNED,
            HAS_ROPE=HAS_ROPE,
            SCALE_QUERY=False,
            UNPACK_COAT=UNPACK_K_COAT,
            GROUP_SIZE=GROUP_SIZE,
            HALF_GROUPS=HALF_GROUPS,
            BLOCK_HALF_GROUPS=BLOCK_HALF_GROUPS,
        )


def _launch_qk_norm_rope_fused_fwd(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
    *,
    gs_q: int | None,
    gs_k: int | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    PackedCoatActivation | None,
    PackedCoatActivation | None,
]:
    if cos is not None and sin is not None and cos.stride() != sin.stride():
        cos = cos.contiguous()
        sin = sin.contiguous()
    head_dim = query.shape[-1]
    half = head_dim // 2
    block_half = triton.next_power_of_2(half)
    block_m, num_warps = _qk_norm_rope_fused_tile(head_dim)
    q_heads, seq_len = query.shape[1], query.shape[2]
    k_heads = key.shape[1]
    n_q_rows = query.numel() // head_dim
    n_k_rows = key.numel() // head_dim
    out_dtype = torch.promote_types(query.dtype, cos.dtype) if cos is not None else query.dtype
    q_out = torch.empty(query.shape, device=query.device, dtype=out_dtype)
    k_out = torch.empty(key.shape, device=key.device, dtype=out_dtype)
    q_rstd = torch.empty(n_q_rows, device=query.device, dtype=torch.float32)
    k_rstd = torch.empty(n_k_rows, device=key.device, dtype=torch.float32)

    shared_gs = gs_q if gs_q is not None else (gs_k if gs_k is not None else 1)
    half_groups = half // shared_gs if (gs_q is not None or gs_k is not None) else 1
    block_half_groups = block_half // shared_gs if (gs_q is not None or gs_k is not None) else 1
    groups_per_row = half_groups * 2

    packed_q: PackedCoatActivation | None = None
    q_coat_q = q_coat_s = None
    if gs_q is not None:
        if query.dtype != torch.bfloat16:
            raise ValueError(f"Direct COAT qk_norm_rope expects torch.bfloat16, got {query.dtype}.")
        n_q_groups = n_q_rows * groups_per_row
        q_coat_q = torch.empty((n_q_groups, gs_q), device=query.device, dtype=COAT_FP8_DTYPE)
        q_coat_s = torch.empty((n_q_groups,), device=query.device, dtype=torch.float32)
        packed_q = PackedCoatActivation(
            q_data=q_coat_q, scales=q_coat_s, orig_shape=tuple(query.shape), group_size=gs_q
        )

    packed_k: PackedCoatActivation | None = None
    k_coat_q = k_coat_s = None
    if gs_k is not None:
        if key.dtype != torch.bfloat16:
            raise ValueError(f"Direct COAT qk_norm_rope expects torch.bfloat16, got {key.dtype}.")
        n_k_groups = n_k_rows * groups_per_row
        k_coat_q = torch.empty((n_k_groups, gs_k), device=key.device, dtype=COAT_FP8_DTYPE)
        k_coat_s = torch.empty((n_k_groups,), device=key.device, dtype=torch.float32)
        packed_k = PackedCoatActivation(q_data=k_coat_q, scales=k_coat_s, orig_shape=tuple(key.shape), group_size=gs_k)

    q_aligned, *q_strides = _pack_qk_bhsd_strides(query, head_dim)
    k_aligned, *k_strides = _pack_qk_bhsd_strides(key, head_dim)
    cos_aligned, *cos_strides = _pack_rope_strides(cos, sin, head_dim)

    grid_q = triton.cdiv(n_q_rows, block_m) if n_q_rows > 0 else 0
    grid_k = triton.cdiv(n_k_rows, block_m) if n_k_rows > 0 else 0
    if grid_q + grid_k > 0:
        _qk_norm_rope_fused_fwd_kernel[(grid_q + grid_k,)](
            query,
            q_out,
            q_rstd,
            q_coat_q,
            q_coat_s,
            key,
            k_out,
            k_rstd,
            k_coat_q,
            k_coat_s,
            cos,
            sin,
            grid_q,
            n_q_rows,
            n_k_rows,
            q_heads,
            k_heads,
            seq_len,
            *q_strides,
            *k_strides,
            *cos_strides,
            scale,
            eps,
            HEAD_DIM=head_dim,
            HALF=half,
            BLOCK_HALF=block_half,
            BLOCK_M=block_m,
            Q_ROW_ALIGNED=q_aligned,
            K_ROW_ALIGNED=k_aligned,
            COS_ROW_ALIGNED=cos_aligned,
            HAS_ROPE=cos is not None,
            PACK_Q_COAT=gs_q is not None,
            PACK_K_COAT=gs_k is not None,
            GROUP_SIZE=shared_gs,
            HALF_GROUPS=half_groups,
            BLOCK_HALF_GROUPS=block_half_groups,
            num_warps=num_warps,
        )
    return q_out, k_out, q_rstd, k_rstd, packed_q, packed_k


def _launch_qk_norm_rope_fused_bwd(
    grad_query: torch.Tensor,
    grad_key: torch.Tensor,
    q_main: torch.Tensor,
    q_scales: torch.Tensor | None,
    gs_q: int | None,
    query_shape: tuple[int, ...],
    k_main: torch.Tensor,
    k_scales: torch.Tensor | None,
    gs_k: int | None,
    key_shape: tuple[int, ...],
    rstd_query: torch.Tensor,
    rstd_key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    *,
    q_bshd_out: bool = False,
    k_bshd_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cos is not None and sin is not None and cos.stride() != sin.stride():
        cos = cos.contiguous()
        sin = sin.contiguous()
    head_dim = query_shape[-1]
    half = head_dim // 2
    block_half = triton.next_power_of_2(half)
    block_m, num_warps = _qk_norm_rope_fused_tile(head_dim)
    batch, q_heads, seq_len, _ = query_shape
    k_heads = key_shape[1]
    n_q_rows = math.prod(query_shape[:-1])
    n_k_rows = math.prod(key_shape[:-1])

    shared_gs = gs_q if gs_q is not None else (gs_k if gs_k is not None else 1)
    half_groups = half // shared_gs if (gs_q is not None or gs_k is not None) else 1
    block_half_groups = block_half // shared_gs if (gs_q is not None or gs_k is not None) else 1

    if gs_q is not None:
        assert q_scales is not None
        _validate_coat_fp8_storage(q_main, q_scales, query_shape, gs_q, "qk_norm_rope")
        q_x = q_main.contiguous()
        q_s = q_scales.contiguous()
        qx_aligned = True
        qx_strides = (0, 0, 0, 1)
        q_dtype = torch.bfloat16
    else:
        q_x = q_main
        q_s = None
        qx_aligned, *qx_strides = _pack_qk_bhsd_strides(q_main, head_dim)
        q_dtype = q_main.dtype

    if gs_k is not None:
        assert k_scales is not None
        _validate_coat_fp8_storage(k_main, k_scales, key_shape, gs_k, "qk_norm_rope")
        k_x = k_main.contiguous()
        k_s = k_scales.contiguous()
        kx_aligned = True
        kx_strides = (0, 0, 0, 1)
        k_dtype = torch.bfloat16
    else:
        k_x = k_main
        k_s = None
        kx_aligned, *kx_strides = _pack_qk_bhsd_strides(k_main, head_dim)
        k_dtype = k_main.dtype

    if q_bshd_out:
        dq = torch.empty((batch, seq_len, q_heads, head_dim), device=q_x.device, dtype=q_dtype).transpose(1, 2)
    else:
        dq = torch.empty(query_shape, device=q_x.device, dtype=q_dtype)
    if k_bshd_out:
        dk = torch.empty((batch, seq_len, k_heads, head_dim), device=k_x.device, dtype=k_dtype).transpose(1, 2)
    else:
        dk = torch.empty(key_shape, device=k_x.device, dtype=k_dtype)

    gq_aligned, *gq_strides = _pack_qk_bhsd_strides(grad_query, head_dim)
    gk_aligned, *gk_strides = _pack_qk_bhsd_strides(grad_key, head_dim)
    _, dq_sb, dq_sh, dq_ss, _ = _pack_qk_bhsd_strides(dq, head_dim)
    _, dk_sb, dk_sh, dk_ss, _ = _pack_qk_bhsd_strides(dk, head_dim)
    cos_aligned, *cos_strides = _pack_rope_strides(cos, sin, head_dim)

    grid_q = triton.cdiv(n_q_rows, block_m) if n_q_rows > 0 else 0
    grid_k = triton.cdiv(n_k_rows, block_m) if n_k_rows > 0 else 0
    if grid_q + grid_k > 0:
        _qk_norm_rope_fused_bwd_kernel[(grid_q + grid_k,)](
            grad_query,
            q_x,
            q_s,
            rstd_query,
            dq,
            grad_key,
            k_x,
            k_s,
            rstd_key,
            dk,
            cos,
            sin,
            grid_q,
            n_q_rows,
            n_k_rows,
            q_heads,
            k_heads,
            seq_len,
            *gq_strides,
            *gk_strides,
            *qx_strides,
            *kx_strides,
            dq_sb,
            dq_sh,
            dq_ss,
            dk_sb,
            dk_sh,
            dk_ss,
            *cos_strides,
            scale,
            HEAD_DIM=head_dim,
            HALF=half,
            BLOCK_HALF=block_half,
            BLOCK_M=block_m,
            GQ_ROW_ALIGNED=gq_aligned,
            GK_ROW_ALIGNED=gk_aligned,
            QX_ROW_ALIGNED=qx_aligned,
            KX_ROW_ALIGNED=kx_aligned,
            COS_ROW_ALIGNED=cos_aligned,
            HAS_ROPE=cos is not None,
            UNPACK_Q_COAT=gs_q is not None,
            UNPACK_K_COAT=gs_k is not None,
            GROUP_SIZE=shared_gs,
            HALF_GROUPS=half_groups,
            BLOCK_HALF_GROUPS=block_half_groups,
            num_warps=num_warps,
        )
    return dq, dk


def _launch_qk_norm_rope_direct_coat(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
    *,
    gs_q: int | None,
    gs_k: int | None,
    use_fused: bool | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    PackedCoatActivation | None,
    PackedCoatActivation | None,
]:
    _validate_qk(query, key, cos, sin)
    cos, sin = _broadcast_rope(query, cos, sin)
    fused = _can_use_fused_qk_norm_rope(query.shape[-1], gs_q, gs_k) if use_fused is None else use_fused
    if fused:
        return _launch_qk_norm_rope_fused_fwd(query, key, cos, sin, scale, eps, gs_q=gs_q, gs_k=gs_k)
    outputs = []
    packed_out: list[PackedCoatActivation | None] = []
    for tensor, coat_gs, scale_query in ((query, gs_q, True), (key, gs_k, False)):
        head_dim = tensor.shape[-1]
        n_rows = tensor.numel() // head_dim
        out_dtype = torch.promote_types(tensor.dtype, cos.dtype) if cos is not None else tensor.dtype
        out = torch.empty(tensor.shape, device=tensor.device, dtype=out_dtype)
        rstd = torch.empty(n_rows, device=tensor.device, dtype=torch.float32)
        if coat_gs is not None:
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"Direct COAT qk_norm_rope expects torch.bfloat16, got {tensor.dtype}.")
            if head_dim % coat_gs != 0:
                raise ValueError(f"Direct COAT qk_norm_rope requires head_dim={head_dim} divisible by {coat_gs}.")
            groups_per_row = head_dim // coat_gs
            block_groups = triton.next_power_of_2(groups_per_row)
            n_groups = n_rows * groups_per_row
            q_data = torch.empty((n_groups, coat_gs), device=tensor.device, dtype=COAT_FP8_DTYPE)
            scales = torch.empty((n_groups,), device=tensor.device, dtype=torch.float32)
            if n_rows > 0:
                _qk_norm_rope_fwd_pack_coat_fp8_kernel[(n_rows,)](
                    tensor,
                    out,
                    rstd,
                    q_data,
                    scales,
                    cos,
                    sin,
                    n_rows,
                    tensor.shape[1],
                    tensor.shape[2],
                    *tensor.stride(),
                    *(cos.stride() if cos is not None else (0, 0, 0)),
                    scale,
                    eps,
                    HEAD_DIM=head_dim,
                    GROUPS_PER_ROW=groups_per_row,
                    GROUP_SIZE=coat_gs,
                    BLOCK_GROUPS=block_groups,
                    BLOCK=block_groups * coat_gs,
                    HAS_ROPE=cos is not None,
                    SCALE_QUERY=scale_query,
                )
            packed_out.append(
                PackedCoatActivation(q_data=q_data, scales=scales, orig_shape=tuple(tensor.shape), group_size=coat_gs)
            )
        else:
            if n_rows > 0:
                _qk_norm_rope_fwd_kernel[(n_rows,)](
                    tensor,
                    out,
                    rstd,
                    cos,
                    sin,
                    n_rows,
                    tensor.shape[1],
                    tensor.shape[2],
                    *tensor.stride(),
                    *(cos.stride() if cos is not None else (0, 0, 0)),
                    scale,
                    eps,
                    HEAD_DIM=head_dim,
                    BLOCK=triton.next_power_of_2(head_dim),
                    HAS_ROPE=cos is not None,
                    SCALE_QUERY=scale_query,
                )
            packed_out.append(None)
        outputs.extend((out, rstd))
    return outputs[0], outputs[2], outputs[1], outputs[3], packed_out[0], packed_out[1]


def _launch_qk_norm_rope_backward_direct_coat(
    grad_query: torch.Tensor,
    grad_key: torch.Tensor,
    q_main: torch.Tensor,
    q_scales: torch.Tensor | None,
    gs_q: int | None,
    query_shape: tuple[int, ...],
    k_main: torch.Tensor,
    k_scales: torch.Tensor | None,
    gs_k: int | None,
    key_shape: tuple[int, ...],
    rstd_query: torch.Tensor,
    rstd_key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    *,
    use_fused: bool | None = None,
    q_bshd_out: bool = False,
    k_bshd_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = _broadcast_rope_batch(query_shape[0], cos, sin)
    fused = _can_use_fused_qk_norm_rope(query_shape[-1], gs_q, gs_k) if use_fused is None else use_fused
    if fused:
        return _launch_qk_norm_rope_fused_bwd(
            grad_query,
            grad_key,
            q_main,
            q_scales,
            gs_q,
            query_shape,
            k_main,
            k_scales,
            gs_k,
            key_shape,
            rstd_query,
            rstd_key,
            cos,
            sin,
            scale,
            q_bshd_out=q_bshd_out,
            k_bshd_out=k_bshd_out,
        )
    grads = []
    for grad, main, scales, coat_gs, orig_shape, rstd, scale_query in (
        (grad_query, q_main, q_scales, gs_q, query_shape, rstd_query, True),
        (grad_key, k_main, k_scales, gs_k, key_shape, rstd_key, False),
    ):
        grad = grad.contiguous()
        head_dim = orig_shape[-1]
        n_rows = math.prod(orig_shape[:-1])
        if coat_gs is not None:
            assert scales is not None
            _validate_coat_fp8_storage(main, scales, orig_shape, coat_gs, "qk_norm_rope")
            q_flat = main.contiguous()
            s_flat = scales.contiguous()
            groups_per_row = head_dim // coat_gs
            block_groups = triton.next_power_of_2(groups_per_row)
            dx = torch.empty(orig_shape, device=q_flat.device, dtype=torch.bfloat16)
            if n_rows > 0:
                _qk_norm_rope_bwd_coat_fp8_kernel[(n_rows,)](
                    grad,
                    q_flat,
                    s_flat,
                    rstd,
                    cos,
                    sin,
                    dx,
                    n_rows,
                    orig_shape[1],
                    orig_shape[2],
                    *(cos.stride() if cos is not None else (0, 0, 0)),
                    scale,
                    HEAD_DIM=head_dim,
                    GROUPS_PER_ROW=groups_per_row,
                    GROUP_SIZE=coat_gs,
                    BLOCK_GROUPS=block_groups,
                    BLOCK=block_groups * coat_gs,
                    HAS_ROPE=cos is not None,
                    SCALE_QUERY=scale_query,
                )
        else:
            dx = torch.empty_like(main, memory_format=torch.contiguous_format)
            if n_rows > 0:
                _qk_norm_rope_bwd_kernel[(n_rows,)](
                    grad,
                    main,
                    rstd,
                    cos,
                    sin,
                    dx,
                    n_rows,
                    main.shape[1],
                    main.shape[2],
                    *main.stride(),
                    *(cos.stride() if cos is not None else (0, 0, 0)),
                    scale,
                    HEAD_DIM=head_dim,
                    BLOCK=triton.next_power_of_2(head_dim),
                    HAS_ROPE=cos is not None,
                    SCALE_QUERY=scale_query,
                )
        grads.append(dx)
    return grads[0], grads[1]


def _launch_qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
    *,
    use_fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_qk(query, key, cos, sin)
    cos, sin = _broadcast_rope(query, cos, sin)
    fused = _can_use_fused_qk_norm_rope(query.shape[-1], None, None) if use_fused is None else use_fused
    if fused:
        q_out, k_out, q_rstd, k_rstd, _, _ = _launch_qk_norm_rope_fused_fwd(
            query, key, cos, sin, scale, eps, gs_q=None, gs_k=None
        )
        return q_out, k_out, q_rstd, k_rstd
    outputs = []
    for tensor, scale_query in ((query, True), (key, False)):
        head_dim = tensor.shape[-1]
        n_rows = tensor.numel() // head_dim
        out_dtype = torch.promote_types(tensor.dtype, cos.dtype) if cos is not None else tensor.dtype
        out = torch.empty(tensor.shape, device=tensor.device, dtype=out_dtype)
        rstd = torch.empty(n_rows, device=tensor.device, dtype=torch.float32)
        _qk_norm_rope_fwd_kernel[(n_rows,)](
            tensor,
            out,
            rstd,
            cos,
            sin,
            n_rows,
            tensor.shape[1],
            tensor.shape[2],
            *tensor.stride(),
            *(cos.stride() if cos is not None else (0, 0, 0)),
            scale,
            eps,
            HEAD_DIM=head_dim,
            BLOCK=triton.next_power_of_2(head_dim),
            HAS_ROPE=cos is not None,
            SCALE_QUERY=scale_query,
        )
        outputs.extend((out, rstd))
    return outputs[0], outputs[2], outputs[1], outputs[3]


def _launch_qk_norm_rope_backward(
    grad_query: torch.Tensor,
    grad_key: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    rstd_query: torch.Tensor,
    rstd_key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    *,
    use_fused: bool | None = None,
    q_bshd_out: bool = False,
    k_bshd_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = _broadcast_rope(query, cos, sin)
    fused = _can_use_fused_qk_norm_rope(query.shape[-1], None, None) if use_fused is None else use_fused
    if fused:
        return _launch_qk_norm_rope_fused_bwd(
            grad_query,
            grad_key,
            query,
            None,
            None,
            tuple(query.shape),
            key,
            None,
            None,
            tuple(key.shape),
            rstd_query,
            rstd_key,
            cos,
            sin,
            scale,
            q_bshd_out=q_bshd_out,
            k_bshd_out=k_bshd_out,
        )
    grads = []
    for grad, tensor, rstd, scale_query in (
        (grad_query, query, rstd_query, True),
        (grad_key, key, rstd_key, False),
    ):
        grad = grad.contiguous()
        head_dim = tensor.shape[-1]
        n_rows = tensor.numel() // head_dim
        dx = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        _qk_norm_rope_bwd_kernel[(n_rows,)](
            grad,
            tensor,
            rstd,
            cos,
            sin,
            dx,
            n_rows,
            tensor.shape[1],
            tensor.shape[2],
            *tensor.stride(),
            *(cos.stride() if cos is not None else (0, 0, 0)),
            scale,
            HEAD_DIM=head_dim,
            BLOCK=triton.next_power_of_2(head_dim),
            HAS_ROPE=cos is not None,
            SCALE_QUERY=scale_query,
        )
        grads.append(dx)
    return grads[0], grads[1]


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_fwd_kernel(attention_ptr, gate_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < n_elements
    attention = tl.load(attention_ptr + cells, mask=in_cell, other=0.0)
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    dtype = out_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate).to(dtype)
    output = (attention.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
    tl.store(out_ptr + cells, output, mask=in_cell)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_bwd_kernel(
    grad_ptr, attention_ptr, gate_ptr, dattention_ptr, dgate_ptr, n_elements, BLOCK: tl.constexpr
):
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < n_elements
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0)
    attention = tl.load(attention_ptr + cells, mask=in_cell, other=0.0)
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    dtype = grad_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate).to(dtype)
    dattention = (grad.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
    tl.store(dattention_ptr + cells, dattention, mask=in_cell)
    grad_sigmoid = (grad.to(tl.float32) * attention.to(tl.float32)).to(dtype).to(tl.float32)
    sigmoid = sigmoid.to(tl.float32)
    dgate = grad_sigmoid * (1.0 - sigmoid) * sigmoid
    tl.store(dgate_ptr + cells, dgate, mask=in_cell)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_bwd_amax_kernel(
    grad_ptr,
    attention_ptr,
    gate_ptr,
    dattention_ptr,
    dgate_ptr,
    dgate_amax_bits_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    """Sigmoid-gate backward with persistent grid-stride post-BF16 ordered-int32 global amax on ``dgate``."""
    n_elems_i64 = tl.cast(n_elements, tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64) * BLOCK
    dtype = grad_ptr.dtype.element_ty
    cta_dgate_max = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    base = pid * BLOCK
    while base < n_elems_i64:
        cells = base + offs
        in_cell = cells < n_elems_i64
        grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0)
        attention = tl.load(attention_ptr + cells, mask=in_cell, other=0.0)
        gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate).to(dtype)
        dattention = (grad.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
        tl.store(dattention_ptr + cells, dattention, mask=in_cell)
        grad_sigmoid = (grad.to(tl.float32) * attention.to(tl.float32)).to(dtype).to(tl.float32)
        sigmoid = sigmoid.to(tl.float32)
        dgate_out = (grad_sigmoid * (1.0 - sigmoid) * sigmoid).to(dtype)
        tl.store(dgate_ptr + cells, dgate_out, mask=in_cell)
        dgate_abs = tl.where(in_cell, tl.abs(dgate_out.to(tl.float32)), 0.0)
        dgate_is_nan = (cta_dgate_max != cta_dgate_max) | (dgate_abs != dgate_abs)
        cta_dgate_max = tl.where(dgate_is_nan, cta_dgate_max + dgate_abs, tl.maximum(cta_dgate_max, dgate_abs))
        base += stride
    dgate_nan = tl.sum((cta_dgate_max != cta_dgate_max).to(tl.int32), axis=0) > 0
    dgate_max = tl.max(cta_dgate_max, axis=0)
    local_bits = tl.where(dgate_nan, 0x7FC00000, dgate_max.to(tl.int32, bitcast=True))
    tl.atomic_max(dgate_amax_bits_ptr, local_bits, sem="relaxed", scope="gpu")


def _launch_sigmoid_gate(
    attention: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attention = attention.contiguous()
    gate = gate.contiguous()
    out = torch.empty_like(attention)
    n_elements = attention.numel()
    _sigmoid_gate_fwd_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](
        attention, gate, out, n_elements, BLOCK=_POINTWISE_BLOCK
    )
    return out, attention, gate


def _launch_sigmoid_gate_backward(
    grad: torch.Tensor,
    attention: torch.Tensor,
    gate: torch.Tensor,
    *,
    emit_gate_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad = grad.contiguous()
    dattention = torch.empty_like(attention)
    dgate = torch.empty_like(gate)
    n_elements = attention.numel()
    if emit_gate_amax and dgate.dtype == torch.bfloat16 and grad.dtype == torch.bfloat16 and n_elements > 0:
        amax_bits = torch.zeros((1,), dtype=torch.int32, device=dgate.device)
        n_tiles = triton.cdiv(n_elements, _POINTWISE_BLOCK)
        _sigmoid_gate_bwd_amax_kernel[(_bwd_amax_grid_size(n_tiles, dgate.device),)](
            grad, attention, gate, dattention, dgate, amax_bits, n_elements, BLOCK=_POINTWISE_BLOCK
        )
        attach_nvfp4_amax_bits(dgate, amax_bits)
    else:
        _sigmoid_gate_bwd_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](
            grad, attention, gate, dattention, dgate, n_elements, BLOCK=_POINTWISE_BLOCK
        )
    return dattention, dgate


@triton.jit(do_not_specialize=["n_groups"])
def _sigmoid_gate_fwd_pack_coat_fp8_kernel(
    attention_ptr,
    gate_ptr,
    out_ptr,
    q_attn_ptr,
    s_attn_ptr,
    q_gate_ptr,
    s_gate_ptr,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups
    e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]

    attn_raw = tl.load(attention_ptr + e_offs, mask=mask, other=0.0)
    attn_f = attn_raw.to(tl.float32)
    gate_f = tl.load(gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    dtype = out_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate_f).to(dtype)
    output = (attn_f * sigmoid.to(tl.float32)).to(dtype)
    tl.store(out_ptr + e_offs, output, mask=mask)

    amax_a = tl.max(tl.abs(attn_f), axis=1)
    scale_a = tl.maximum(amax_a * (1.0 / 448.0), 1e-12)
    inv_scale_a = 1.0 / scale_a
    qa_f = attn_f * inv_scale_a[:, None]
    qa_f = tl.where(qa_f > 448.0, 448.0, tl.where(qa_f < -448.0, -448.0, qa_f))
    tl.store(q_attn_ptr + e_offs, qa_f.to(tl.float8e4nv), mask=mask)
    tl.store(s_attn_ptr + g_offs, scale_a, mask=g_mask)

    amax_g = tl.max(tl.abs(gate_f), axis=1)
    scale_g = tl.maximum(amax_g * (1.0 / 448.0), 1e-12)
    inv_scale_g = 1.0 / scale_g
    qg_f = gate_f * inv_scale_g[:, None]
    qg_f = tl.where(qg_f > 448.0, 448.0, tl.where(qg_f < -448.0, -448.0, qg_f))
    tl.store(q_gate_ptr + e_offs, qg_f.to(tl.float8e4nv), mask=mask)
    tl.store(s_gate_ptr + g_offs, scale_g, mask=g_mask)


@triton.jit(do_not_specialize=["n_groups"])
def _sigmoid_gate_fwd_pack_gate_only_coat_fp8_kernel(
    attention_ptr,
    gate_ptr,
    out_ptr,
    q_gate_ptr,
    s_gate_ptr,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    """Fused sigmoid gate forward that packs only ``gate`` when ``attention`` reuses a cached COAT FP8 entry."""
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups
    e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]

    attn_f = tl.load(attention_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    gate_f = tl.load(gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    dtype = out_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate_f).to(dtype)
    output = (attn_f * sigmoid.to(tl.float32)).to(dtype)
    tl.store(out_ptr + e_offs, output, mask=mask)

    amax_g = tl.max(tl.abs(gate_f), axis=1)
    scale_g = tl.maximum(amax_g * (1.0 / 448.0), 1e-12)
    inv_scale_g = 1.0 / scale_g
    qg_f = gate_f * inv_scale_g[:, None]
    qg_f = tl.where(qg_f > 448.0, 448.0, tl.where(qg_f < -448.0, -448.0, qg_f))
    tl.store(q_gate_ptr + e_offs, qg_f.to(tl.float8e4nv), mask=mask)
    tl.store(s_gate_ptr + g_offs, scale_g, mask=g_mask)


@triton.jit(do_not_specialize=["n_groups"])
def _sigmoid_gate_bwd_coat_fp8_kernel(
    grad_ptr,
    q_attn_ptr,
    s_attn_ptr,
    q_gate_ptr,
    s_gate_ptr,
    dattention_ptr,
    dgate_ptr,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups
    e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]

    grad = tl.load(grad_ptr + e_offs, mask=mask, other=0.0)
    qa = tl.load(q_attn_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    sa = tl.load(s_attn_ptr + g_offs, mask=g_mask, other=0.0)
    attention = (qa * sa[:, None]).to(tl.bfloat16)

    qg = tl.load(q_gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    sg = tl.load(s_gate_ptr + g_offs, mask=g_mask, other=0.0)
    gate = (qg * sg[:, None]).to(tl.bfloat16).to(tl.float32)

    dtype = grad_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate).to(dtype)
    dattention = (grad.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
    tl.store(dattention_ptr + e_offs, dattention, mask=mask)
    grad_sigmoid = (grad.to(tl.float32) * attention.to(tl.float32)).to(dtype).to(tl.float32)
    sigmoid = sigmoid.to(tl.float32)
    dgate = grad_sigmoid * (1.0 - sigmoid) * sigmoid
    tl.store(dgate_ptr + e_offs, dgate, mask=mask)


@triton.jit(do_not_specialize=["n_groups"])
def _sigmoid_gate_bwd_coat_fp8_amax_kernel(
    grad_ptr,
    q_attn_ptr,
    s_attn_ptr,
    q_gate_ptr,
    s_gate_ptr,
    dattention_ptr,
    dgate_ptr,
    dgate_amax_bits_ptr,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Direct-COAT FP8 sigmoid-gate backward with persistent grid-stride post-BF16 ordered-int32 global amax."""
    n_groups_i64 = tl.cast(n_groups, tl.int64)
    pid = tl.program_id(0).to(tl.int64)
    g_stride = tl.num_programs(0).to(tl.int64) * BLOCK_GROUPS
    dtype = grad_ptr.dtype.element_ty
    cta_dgate_max = tl.zeros((BLOCK_GROUPS, GROUP_SIZE), dtype=tl.float32)
    g_arange = tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    e_arange = tl.arange(0, GROUP_SIZE)
    g_base = pid * BLOCK_GROUPS
    while g_base < n_groups_i64:
        g_offs = g_base + g_arange
        g_mask = g_offs < n_groups_i64
        e_offs = g_offs[:, None] * GROUP_SIZE + e_arange[None, :]
        mask = g_mask[:, None]

        grad = tl.load(grad_ptr + e_offs, mask=mask, other=0.0)
        qa = tl.load(q_attn_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
        sa = tl.load(s_attn_ptr + g_offs, mask=g_mask, other=0.0)
        attention = (qa * sa[:, None]).to(tl.bfloat16)

        qg = tl.load(q_gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
        sg = tl.load(s_gate_ptr + g_offs, mask=g_mask, other=0.0)
        gate = (qg * sg[:, None]).to(tl.bfloat16).to(tl.float32)

        sigmoid = tl.sigmoid(gate).to(dtype)
        dattention = (grad.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
        tl.store(dattention_ptr + e_offs, dattention, mask=mask)
        grad_sigmoid = (grad.to(tl.float32) * attention.to(tl.float32)).to(dtype).to(tl.float32)
        sigmoid = sigmoid.to(tl.float32)
        dgate_out = (grad_sigmoid * (1.0 - sigmoid) * sigmoid).to(dtype)
        tl.store(dgate_ptr + e_offs, dgate_out, mask=mask)
        dgate_abs = tl.where(mask, tl.abs(dgate_out.to(tl.float32)), 0.0)
        dgate_is_nan = (cta_dgate_max != cta_dgate_max) | (dgate_abs != dgate_abs)
        cta_dgate_max = tl.where(dgate_is_nan, cta_dgate_max + dgate_abs, tl.maximum(cta_dgate_max, dgate_abs))
        g_base += g_stride
    dgate_flat = tl.reshape(cta_dgate_max, (BLOCK,))
    dgate_nan = tl.sum((dgate_flat != dgate_flat).to(tl.int32), axis=0) > 0
    dgate_max = tl.max(dgate_flat, axis=0)
    local_bits = tl.where(dgate_nan, 0x7FC00000, dgate_max.to(tl.int32, bitcast=True))
    tl.atomic_max(dgate_amax_bits_ptr, local_bits, sem="relaxed", scope="gpu")


def _launch_sigmoid_gate_pack_coat_fp8(
    attention: torch.Tensor, gate: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, PackedCoatActivation, PackedCoatActivation]:
    if attention.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError(f"Direct COAT sigmoid_gate expects torch.bfloat16, got {attention.dtype} and {gate.dtype}.")
    if _POINTWISE_BLOCK % group_size != 0 or attention.shape[-1] % group_size != 0:
        raise ValueError(
            f"Direct COAT sigmoid_gate requires group_size={group_size} dividing {_POINTWISE_BLOCK} and "
            f"last_dim={attention.shape[-1]}."
        )
    orig_shape = tuple(attention.shape)
    attn_c = attention.contiguous()
    gate_c = gate.contiguous()
    out = torch.empty_like(attn_c)
    n_groups = attn_c.numel() // group_size
    q_attn = torch.empty((n_groups, group_size), device=attn_c.device, dtype=COAT_FP8_DTYPE)
    s_attn = torch.empty((n_groups,), device=attn_c.device, dtype=torch.float32)
    q_gate = torch.empty((n_groups, group_size), device=gate_c.device, dtype=COAT_FP8_DTYPE)
    s_gate = torch.empty((n_groups,), device=gate_c.device, dtype=torch.float32)
    block_groups = _POINTWISE_BLOCK // group_size
    if n_groups > 0:
        _sigmoid_gate_fwd_pack_coat_fp8_kernel[(triton.cdiv(n_groups, block_groups),)](
            attn_c,
            gate_c,
            out,
            q_attn,
            s_attn,
            q_gate,
            s_gate,
            n_groups,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
        )
    return (
        out,
        PackedCoatActivation(q_data=q_attn, scales=s_attn, orig_shape=orig_shape, group_size=group_size),
        PackedCoatActivation(q_data=q_gate, scales=s_gate, orig_shape=orig_shape, group_size=group_size),
    )


def _launch_sigmoid_gate_pack_gate_only_coat_fp8(
    attention: torch.Tensor, gate: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, PackedCoatActivation]:
    if attention.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise ValueError(f"Direct COAT sigmoid_gate expects torch.bfloat16, got {attention.dtype} and {gate.dtype}.")
    if _POINTWISE_BLOCK % group_size != 0 or attention.shape[-1] % group_size != 0:
        raise ValueError(
            f"Direct COAT sigmoid_gate requires group_size={group_size} dividing {_POINTWISE_BLOCK} and "
            f"last_dim={attention.shape[-1]}."
        )
    orig_shape = tuple(attention.shape)
    attn_c = attention.contiguous()
    gate_c = gate.contiguous()
    out = torch.empty_like(attn_c)
    n_groups = attn_c.numel() // group_size
    q_gate = torch.empty((n_groups, group_size), device=gate_c.device, dtype=COAT_FP8_DTYPE)
    s_gate = torch.empty((n_groups,), device=gate_c.device, dtype=torch.float32)
    block_groups = _POINTWISE_BLOCK // group_size
    if n_groups > 0:
        _sigmoid_gate_fwd_pack_gate_only_coat_fp8_kernel[(triton.cdiv(n_groups, block_groups),)](
            attn_c,
            gate_c,
            out,
            q_gate,
            s_gate,
            n_groups,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
        )
    return (
        out,
        PackedCoatActivation(q_data=q_gate, scales=s_gate, orig_shape=orig_shape, group_size=group_size),
    )


def _launch_sigmoid_gate_backward_coat_fp8(
    grad: torch.Tensor,
    q_attn: torch.Tensor,
    s_attn: torch.Tensor,
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
    *,
    emit_gate_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_groups = _validate_coat_fp8_storage(q_attn, s_attn, orig_shape, group_size, "sigmoid_gate.attention")
    _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "sigmoid_gate.gate")
    if _POINTWISE_BLOCK % group_size != 0:
        raise ValueError(f"Direct COAT sigmoid_gate requires group_size={group_size} dividing {_POINTWISE_BLOCK}.")
    grad = grad.contiguous()
    q_attn = q_attn.contiguous()
    s_attn = s_attn.contiguous()
    q_gate = q_gate.contiguous()
    s_gate = s_gate.contiguous()
    dattention = torch.empty(orig_shape, device=q_attn.device, dtype=torch.bfloat16)
    dgate = torch.empty(orig_shape, device=q_gate.device, dtype=torch.bfloat16)
    block_groups = _POINTWISE_BLOCK // group_size
    if n_groups > 0:
        if emit_gate_amax and dgate.dtype == torch.bfloat16 and grad.dtype == torch.bfloat16:
            amax_bits = torch.zeros((1,), dtype=torch.int32, device=dgate.device)
            n_tiles = triton.cdiv(n_groups, block_groups)
            _sigmoid_gate_bwd_coat_fp8_amax_kernel[(_bwd_amax_grid_size(n_tiles, dgate.device),)](
                grad,
                q_attn,
                s_attn,
                q_gate,
                s_gate,
                dattention,
                dgate,
                amax_bits,
                n_groups,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=block_groups,
                BLOCK=_POINTWISE_BLOCK,
            )
            attach_nvfp4_amax_bits(dgate, amax_bits)
        else:
            _sigmoid_gate_bwd_coat_fp8_kernel[(triton.cdiv(n_groups, block_groups),)](
                grad,
                q_attn,
                s_attn,
                q_gate,
                s_gate,
                dattention,
                dgate,
                n_groups,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=block_groups,
            )
    return dattention, dgate


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < n_elements
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + cells, mask=in_cell, other=0.0)
    dtype = out_ptr.dtype.element_ty
    activated = (gate * tl.sigmoid(gate)).to(dtype)
    output = (activated.to(tl.float32) * up.to(tl.float32)).to(dtype)
    tl.store(out_ptr + cells, output, mask=in_cell)


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_bwd_kernel(grad_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, n_elements, BLOCK: tl.constexpr):
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < n_elements
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0)
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + cells, mask=in_cell, other=0.0)
    dtype = grad_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate)
    activated = (gate * sigmoid).to(dtype)
    dup = (grad.to(tl.float32) * activated.to(tl.float32)).to(dtype)
    tl.store(dup_ptr + cells, dup, mask=in_cell)
    grad_activated = (grad.to(tl.float32) * up.to(tl.float32)).to(dtype).to(tl.float32)
    dgate = grad_activated * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    tl.store(dgate_ptr + cells, dgate, mask=in_cell)


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_bwd_amax_kernel(
    grad_ptr,
    gate_ptr,
    up_ptr,
    dgate_ptr,
    dup_ptr,
    amax_pair_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    """SwiGLU backward with fused post-BF16 ordered-int32 global amax collection on ``dgate`` (slot 0) and ``dup``
    (slot 1)."""
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < n_elements
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0)
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + cells, mask=in_cell, other=0.0)
    dtype = grad_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate)
    activated = (gate * sigmoid).to(dtype)
    dup = (grad.to(tl.float32) * activated.to(tl.float32)).to(dtype)
    tl.store(dup_ptr + cells, dup, mask=in_cell)
    dup_f32 = tl.where(in_cell, dup.to(tl.float32), 0.0)
    dup_nan = tl.sum((dup_f32 != dup_f32).to(tl.int32), axis=0) > 0
    dup_max = tl.max(tl.abs(dup_f32), axis=0)
    dup_bits = tl.where(dup_nan, 0x7FC00000, dup_max.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_pair_ptr + 1, dup_bits, sem="relaxed", scope="gpu")
    grad_activated = (grad.to(tl.float32) * up.to(tl.float32)).to(dtype).to(tl.float32)
    dgate_out = (grad_activated * sigmoid * (1.0 + gate * (1.0 - sigmoid))).to(dtype)
    tl.store(dgate_ptr + cells, dgate_out, mask=in_cell)
    dgate_f32 = tl.where(in_cell, dgate_out.to(tl.float32), 0.0)
    dgate_nan = tl.sum((dgate_f32 != dgate_f32).to(tl.int32), axis=0) > 0
    dgate_max = tl.max(tl.abs(dgate_f32), axis=0)
    dgate_bits = tl.where(dgate_nan, 0x7FC00000, dgate_max.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_pair_ptr, dgate_bits, sem="relaxed", scope="gpu")


def _launch_swiglu(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gate = gate.contiguous()
    up = up.contiguous()
    out = torch.empty_like(gate)
    n_elements = gate.numel()
    _swiglu_fwd_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](gate, up, out, n_elements, BLOCK=_POINTWISE_BLOCK)
    return out, gate, up


def _launch_swiglu_backward(
    grad: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    emit_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad = grad.contiguous()
    dgate = torch.empty_like(gate)
    dup = torch.empty_like(up)
    n_elements = gate.numel()
    if (
        emit_amax
        and dgate.dtype == torch.bfloat16
        and dup.dtype == torch.bfloat16
        and grad.dtype == torch.bfloat16
        and n_elements > 0
    ):
        amax_pair = torch.zeros((2,), dtype=torch.int32, device=dgate.device)
        _swiglu_bwd_amax_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](
            grad, gate, up, dgate, dup, amax_pair, n_elements, BLOCK=_POINTWISE_BLOCK
        )
        attach_nvfp4_amax_bits(dgate, amax_pair[0:1])
        attach_nvfp4_amax_bits(dup, amax_pair[1:2])
    else:
        _swiglu_bwd_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](
            grad, gate, up, dgate, dup, n_elements, BLOCK=_POINTWISE_BLOCK
        )
    return dgate, dup


@triton.jit(do_not_specialize=["n_groups"])
def _swiglu_fwd_pack_coat_fp8_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    q_gate_ptr,
    s_gate_ptr,
    q_up_ptr,
    s_up_ptr,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups
    e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]

    gate_f = tl.load(gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    up_raw = tl.load(up_ptr + e_offs, mask=mask, other=0.0)
    up_f = up_raw.to(tl.float32)
    dtype = out_ptr.dtype.element_ty
    activated = (gate_f * tl.sigmoid(gate_f)).to(dtype)
    output = (activated.to(tl.float32) * up_f).to(dtype)
    tl.store(out_ptr + e_offs, output, mask=mask)

    amax_g = tl.max(tl.abs(gate_f), axis=1)
    scale_g = tl.maximum(amax_g * (1.0 / 448.0), 1e-12)
    inv_scale_g = 1.0 / scale_g
    qg_f = gate_f * inv_scale_g[:, None]
    qg_f = tl.where(qg_f > 448.0, 448.0, tl.where(qg_f < -448.0, -448.0, qg_f))
    tl.store(q_gate_ptr + e_offs, qg_f.to(tl.float8e4nv), mask=mask)
    tl.store(s_gate_ptr + g_offs, scale_g, mask=g_mask)

    amax_u = tl.max(tl.abs(up_f), axis=1)
    scale_u = tl.maximum(amax_u * (1.0 / 448.0), 1e-12)
    inv_scale_u = 1.0 / scale_u
    qu_f = up_f * inv_scale_u[:, None]
    qu_f = tl.where(qu_f > 448.0, 448.0, tl.where(qu_f < -448.0, -448.0, qu_f))
    tl.store(q_up_ptr + e_offs, qu_f.to(tl.float8e4nv), mask=mask)
    tl.store(s_up_ptr + g_offs, scale_u, mask=g_mask)


@triton.jit(do_not_specialize=["n_groups"])
def _swiglu_fwd_coat_fp8_kernel(
    q_gate_ptr,
    s_gate_ptr,
    q_up_ptr,
    s_up_ptr,
    out_ptr,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups
    e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]

    qg = tl.load(q_gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    sg = tl.load(s_gate_ptr + g_offs, mask=g_mask, other=0.0)
    gate = (qg * sg[:, None]).to(tl.bfloat16).to(tl.float32)

    qu = tl.load(q_up_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    su = tl.load(s_up_ptr + g_offs, mask=g_mask, other=0.0)
    up = (qu * su[:, None]).to(tl.bfloat16)

    dtype = out_ptr.dtype.element_ty
    activated = (gate * tl.sigmoid(gate)).to(dtype)
    output = (activated.to(tl.float32) * up.to(tl.float32)).to(dtype)
    tl.store(out_ptr + e_offs, output, mask=mask)


@triton.jit(do_not_specialize=["n_groups"])
def _swiglu_bwd_recompute_coat_fp8_kernel(
    grad_ptr,
    q_gate_ptr,
    s_gate_ptr,
    q_up_ptr,
    s_up_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    n_groups,
    WRITE_ACT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups
    e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]

    grad = tl.load(grad_ptr + e_offs, mask=mask, other=0.0)
    qg = tl.load(q_gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    sg = tl.load(s_gate_ptr + g_offs, mask=g_mask, other=0.0)
    gate = (qg * sg[:, None]).to(tl.bfloat16).to(tl.float32)

    qu = tl.load(q_up_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    su = tl.load(s_up_ptr + g_offs, mask=g_mask, other=0.0)
    up = (qu * su[:, None]).to(tl.bfloat16)

    dtype = grad_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate)
    activated = (gate * sigmoid).to(dtype)
    if WRITE_ACT:
        act = (activated.to(tl.float32) * up.to(tl.float32)).to(dtype)
        tl.store(act_ptr + e_offs, act, mask=mask)
    dup = (grad.to(tl.float32) * activated.to(tl.float32)).to(dtype)
    tl.store(dup_ptr + e_offs, dup, mask=mask)
    grad_activated = (grad.to(tl.float32) * up.to(tl.float32)).to(dtype).to(tl.float32)
    dgate = grad_activated * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    tl.store(dgate_ptr + e_offs, dgate, mask=mask)


@triton.jit(do_not_specialize=["n_groups"])
def _swiglu_bwd_recompute_coat_fp8_amax_kernel(
    grad_ptr,
    q_gate_ptr,
    s_gate_ptr,
    q_up_ptr,
    s_up_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    amax_pair_ptr,
    n_groups,
    WRITE_ACT: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Direct-COAT FP8 SwiGLU backward+recompute with fused post-BF16 ordered-int32 global amax on ``dgate`` (slot 0)
    and ``dup`` (slot 1)."""
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups
    e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]

    grad = tl.load(grad_ptr + e_offs, mask=mask, other=0.0)
    qg = tl.load(q_gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    sg = tl.load(s_gate_ptr + g_offs, mask=g_mask, other=0.0)
    gate = (qg * sg[:, None]).to(tl.bfloat16).to(tl.float32)

    qu = tl.load(q_up_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    su = tl.load(s_up_ptr + g_offs, mask=g_mask, other=0.0)
    up = (qu * su[:, None]).to(tl.bfloat16)

    dtype = grad_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate)
    activated = (gate * sigmoid).to(dtype)
    if WRITE_ACT:
        act = (activated.to(tl.float32) * up.to(tl.float32)).to(dtype)
        tl.store(act_ptr + e_offs, act, mask=mask)
    dup = (grad.to(tl.float32) * activated.to(tl.float32)).to(dtype)
    tl.store(dup_ptr + e_offs, dup, mask=mask)
    dup_f32 = tl.reshape(tl.where(mask, dup.to(tl.float32), 0.0), (BLOCK,))
    dup_nan = tl.sum((dup_f32 != dup_f32).to(tl.int32), axis=0) > 0
    dup_max = tl.max(tl.abs(dup_f32), axis=0)
    dup_bits = tl.where(dup_nan, 0x7FC00000, dup_max.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_pair_ptr + 1, dup_bits, sem="relaxed", scope="gpu")
    grad_activated = (grad.to(tl.float32) * up.to(tl.float32)).to(dtype).to(tl.float32)
    dgate_out = (grad_activated * sigmoid * (1.0 + gate * (1.0 - sigmoid))).to(dtype)
    tl.store(dgate_ptr + e_offs, dgate_out, mask=mask)
    dgate_f32 = tl.reshape(tl.where(mask, dgate_out.to(tl.float32), 0.0), (BLOCK,))
    dgate_nan = tl.sum((dgate_f32 != dgate_f32).to(tl.int32), axis=0) > 0
    dgate_max = tl.max(tl.abs(dgate_f32), axis=0)
    dgate_bits = tl.where(dgate_nan, 0x7FC00000, dgate_max.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_pair_ptr, dgate_bits, sem="relaxed", scope="gpu")


def _launch_swiglu_pack_coat_fp8(
    gate: torch.Tensor, up: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, PackedCoatActivation, PackedCoatActivation]:
    if gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16:
        raise ValueError(f"Direct COAT swiglu expects torch.bfloat16, got {gate.dtype} and {up.dtype}.")
    if _POINTWISE_BLOCK % group_size != 0 or gate.shape[-1] % group_size != 0:
        raise ValueError(
            f"Direct COAT swiglu requires group_size={group_size} dividing {_POINTWISE_BLOCK} and "
            f"last_dim={gate.shape[-1]}."
        )
    orig_shape = tuple(gate.shape)
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.empty_like(gate_c)
    n_groups = gate_c.numel() // group_size
    q_gate = torch.empty((n_groups, group_size), device=gate_c.device, dtype=COAT_FP8_DTYPE)
    s_gate = torch.empty((n_groups,), device=gate_c.device, dtype=torch.float32)
    q_up = torch.empty((n_groups, group_size), device=up_c.device, dtype=COAT_FP8_DTYPE)
    s_up = torch.empty((n_groups,), device=up_c.device, dtype=torch.float32)
    block_groups = _POINTWISE_BLOCK // group_size
    if n_groups > 0:
        _swiglu_fwd_pack_coat_fp8_kernel[(triton.cdiv(n_groups, block_groups),)](
            gate_c,
            up_c,
            out,
            q_gate,
            s_gate,
            q_up,
            s_up,
            n_groups,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
        )
    return (
        out,
        PackedCoatActivation(q_data=q_gate, scales=s_gate, orig_shape=orig_shape, group_size=group_size),
        PackedCoatActivation(q_data=q_up, scales=s_up, orig_shape=orig_shape, group_size=group_size),
    )


def _launch_swiglu_forward_coat_fp8(
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    q_up: torch.Tensor,
    s_up: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
) -> torch.Tensor:
    n_groups = _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "swiglu.gate")
    _validate_coat_fp8_storage(q_up, s_up, orig_shape, group_size, "swiglu.up")
    if _POINTWISE_BLOCK % group_size != 0:
        raise ValueError(f"Direct COAT swiglu requires group_size={group_size} dividing {_POINTWISE_BLOCK}.")
    q_gate = q_gate.contiguous()
    s_gate = s_gate.contiguous()
    q_up = q_up.contiguous()
    s_up = s_up.contiguous()
    out = torch.empty(orig_shape, device=q_gate.device, dtype=torch.bfloat16)
    block_groups = _POINTWISE_BLOCK // group_size
    if n_groups > 0:
        _swiglu_fwd_coat_fp8_kernel[(triton.cdiv(n_groups, block_groups),)](
            q_gate,
            s_gate,
            q_up,
            s_up,
            out,
            n_groups,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
        )
    return out


def _launch_swiglu_backward_recompute_coat_fp8(
    grad: torch.Tensor,
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    q_up: torch.Tensor,
    s_up: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
    *,
    need_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n_groups = _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "swiglu.gate")
    _validate_coat_fp8_storage(q_up, s_up, orig_shape, group_size, "swiglu.up")
    if _POINTWISE_BLOCK % group_size != 0:
        raise ValueError(f"Direct COAT swiglu requires group_size={group_size} dividing {_POINTWISE_BLOCK}.")
    grad = grad.contiguous()
    q_gate = q_gate.contiguous()
    s_gate = s_gate.contiguous()
    q_up = q_up.contiguous()
    s_up = s_up.contiguous()
    dgate = torch.empty(orig_shape, device=q_gate.device, dtype=torch.bfloat16)
    dup = torch.empty(orig_shape, device=q_up.device, dtype=torch.bfloat16)
    act = torch.empty(orig_shape, device=q_gate.device, dtype=torch.bfloat16) if need_act else None
    block_groups = _POINTWISE_BLOCK // group_size
    if n_groups > 0:
        _swiglu_bwd_recompute_coat_fp8_kernel[(triton.cdiv(n_groups, block_groups),)](
            grad,
            q_gate,
            s_gate,
            q_up,
            s_up,
            dgate,
            dup,
            act if act is not None else dgate,
            n_groups,
            WRITE_ACT=need_act,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
        )
    return dgate, dup, act


def _launch_swiglu_backward_recompute_coat_fp8_amax(
    grad: torch.Tensor,
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    q_up: torch.Tensor,
    s_up: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
    *,
    need_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    n_groups = _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "swiglu.gate")
    _validate_coat_fp8_storage(q_up, s_up, orig_shape, group_size, "swiglu.up")
    if _POINTWISE_BLOCK % group_size != 0:
        raise ValueError(f"Direct COAT swiglu requires group_size={group_size} dividing {_POINTWISE_BLOCK}.")
    grad = grad.contiguous()
    q_gate = q_gate.contiguous()
    s_gate = s_gate.contiguous()
    q_up = q_up.contiguous()
    s_up = s_up.contiguous()
    dgate = torch.empty(orig_shape, device=q_gate.device, dtype=torch.bfloat16)
    dup = torch.empty(orig_shape, device=q_up.device, dtype=torch.bfloat16)
    act = torch.empty(orig_shape, device=q_gate.device, dtype=torch.bfloat16) if need_act else None
    amax_pair = torch.zeros((2,), dtype=torch.int32, device=q_gate.device)
    block_groups = _POINTWISE_BLOCK // group_size
    if n_groups > 0:
        _swiglu_bwd_recompute_coat_fp8_amax_kernel[(triton.cdiv(n_groups, block_groups),)](
            grad,
            q_gate,
            s_gate,
            q_up,
            s_up,
            dgate,
            dup,
            act if act is not None else dgate,
            amax_pair,
            n_groups,
            WRITE_ACT=need_act,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
            BLOCK=_POINTWISE_BLOCK,
        )
    return dgate, dup, act, amax_pair[0:1], amax_pair[1:2]


@triton.jit
def _coat_pack_chunk_f32(
    val_f32,
    q_ptr,
    s_ptr,
    elem_offs,
    elem_mask,
    m_offs,
    m_mask,
    chunk_idx,
    groups_per_row_i64,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Pack one ``(BLOCK_M, 64)`` FP32 tile into per-group COAT FP8 ``e4m3fn`` + FP32 scales."""
    g_per_chunk: tl.constexpr = 64 // GROUP_SIZE
    v_blk = tl.reshape(val_f32, [BLOCK_M, g_per_chunk, GROUP_SIZE])
    amax = tl.max(tl.abs(v_blk), axis=2)
    scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
    qv = v_blk * (1.0 / scale)[:, :, None]
    qv = tl.where(qv > 448.0, 448.0, tl.where(qv < -448.0, -448.0, qv))
    tl.store(q_ptr + elem_offs, tl.reshape(qv, [BLOCK_M, 64]).to(tl.float8e4nv), mask=elem_mask)
    g_cols = chunk_idx * g_per_chunk + tl.arange(0, g_per_chunk).to(tl.int64)
    g_mask = m_mask[:, None] & (g_cols[None, :] < groups_per_row_i64)
    tl.store(s_ptr + m_offs[:, None] * groups_per_row_i64 + g_cols[None, :], scale, mask=g_mask)


@triton.jit
def _mxfp8_quant_chunk_bf16(
    val_bf16,
    q_ptr,
    sf_ptr,
    elem_offs,
    elem_mask,
    m_mask,
    rm_idx,
    r4,
    r32_offs,
    rk_idx,
    k_half,
    rk_i64,
    BLOCK_M: tl.constexpr,
):
    """Quantize one ``(BLOCK_M, 64)`` BF16 tile into SM120 blocked MXFP8 ``e4m3fn`` + swizzled UE8M0 scales."""
    val_blk = tl.reshape(val_bf16.to(tl.float32), [BLOCK_M, 2, 32])
    amax_mx = tl.max(tl.abs(val_blk), axis=2)
    code_u8, inv_scale_mx = e8m0_rceil_scale_and_inv(amax_mx)
    q_mx = tl.reshape(
        tl.minimum(tl.maximum(val_blk * inv_scale_mx[:, :, None], -448.0), 448.0),
        [BLOCK_M, 64],
    ).to(tl.float8e4nv)
    tl.store(q_ptr + elem_offs, q_mx, mask=elem_mask)
    if rk_idx < rk_i64:
        offs_k2 = tl.arange(0, 2).to(tl.int64)
        sf_base = (rm_idx * rk_i64 + rk_idx) * 512 + r4 * 4 + k_half
        sf_ptrs = sf_ptr + sf_base + r32_offs[:, None] * 16 + offs_k2[None, :]
        sc_out = tl.where(m_mask[:, None], code_u8, tl.zeros((BLOCK_M, 2), dtype=tl.uint8))
        tl.store(sf_ptrs, sc_out)


@triton.jit
def _zero_mxfp8_sf_256_tile(sf_ptr, rm_idx, r4, r32_offs, pid_n, rk_i64, BLOCK_M: tl.constexpr):
    """Zero SM120 blocked MXFP8 scale bytes for one ``(BLOCK_M, 256)`` padding-row tile."""
    offs_k4 = tl.arange(0, 4).to(tl.int64)
    rk0 = pid_n * 2
    if rk0 < rk_i64:
        sf_ptrs0 = sf_ptr + (rm_idx * rk_i64 + rk0) * 512 + r32_offs[:, None] * 16 + r4 * 4 + offs_k4[None, :]
        tl.store(sf_ptrs0, tl.zeros((BLOCK_M, 4), dtype=tl.uint8))
    rk1 = rk0 + 1
    if rk1 < rk_i64:
        sf_ptrs1 = sf_ptr + (rm_idx * rk_i64 + rk1) * 512 + r32_offs[:, None] * 16 + r4 * 4 + offs_k4[None, :]
        tl.store(sf_ptrs1, tl.zeros((BLOCK_M, 4), dtype=tl.uint8))


@triton.jit
def _philox_keep_1024_for_sub_pid(sub_pid, base_seed, drop_p):
    """Return ``(4, 4, 64)`` bool keep predicates matching ``_philox_dropout_fwd_kernel`` for 1024-elem tile ``sub_pid``."""
    pg_offs = sub_pid * 4 + tl.arange(0, 4).to(tl.int64)
    c_offs = tl.arange(0, 64).to(tl.int64)
    q_id = pg_offs[:, None] * 64 + c_offs[None, :]
    k0, k1, k2, k3 = philox_dropout_keep4x(base_seed, q_id, drop_p)
    c_idx = tl.arange(0, 4)[None, :, None]
    return tl.where(
        c_idx == 0,
        k0[:, None, :],
        tl.where(
            c_idx == 1,
            k1[:, None, :],
            tl.where(c_idx == 2, k2[:, None, :], k3[:, None, :]),
        ),
    )


@triton.jit
def _swiglu_midpass_chunk(
    gate_ptr,
    up_ptr,
    q_gate_ptr,
    s_gate_ptr,
    q_up_ptr,
    s_up_ptr,
    act_ptr,
    act_drop_ptr,
    q_act_ptr,
    sf_act_ptr,
    m_offs,
    m_mask,
    cols,
    n_i64,
    rk_i64,
    groups_per_row_i64,
    rm_idx,
    r4,
    r32_offs,
    chunk_idx,
    rk_idx,
    k_half,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SAVE_COAT: tl.constexpr,
    WRITE_ACT: tl.constexpr,
    WRITE_UNMODIFIED_DROP: tl.constexpr,
    EMIT_MXFP8: tl.constexpr,
):
    """Process one ``(BLOCK_M, 64)`` slice of the elementwise MLP mid-pass with non-overlapping live ranges."""
    elem_offs = m_offs[:, None] * n_i64 + cols[None, :]
    elem_mask = m_mask[:, None] & (cols[None, :] < n_i64)
    dtype = gate_ptr.dtype.element_ty

    gate_f = tl.load(gate_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
    if SAVE_COAT:
        _coat_pack_chunk_f32(
            gate_f,
            q_gate_ptr,
            s_gate_ptr,
            elem_offs,
            elem_mask,
            m_offs,
            m_mask,
            chunk_idx,
            groups_per_row_i64,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
        )
    activated = (gate_f * tl.sigmoid(gate_f)).to(dtype)

    up_f = tl.load(up_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
    if SAVE_COAT:
        _coat_pack_chunk_f32(
            up_f,
            q_up_ptr,
            s_up_ptr,
            elem_offs,
            elem_mask,
            m_offs,
            m_mask,
            chunk_idx,
            groups_per_row_i64,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
        )
    act_val = (activated.to(tl.float32) * up_f).to(dtype)
    if WRITE_ACT:
        tl.store(act_ptr + elem_offs, act_val, mask=elem_mask)
    if WRITE_UNMODIFIED_DROP:
        tl.store(act_drop_ptr + elem_offs, act_val.to(act_drop_ptr.dtype.element_ty), mask=elem_mask)
    if EMIT_MXFP8:
        _mxfp8_quant_chunk_bf16(
            act_val,
            q_act_ptr,
            sf_act_ptr,
            elem_offs,
            elem_mask,
            m_mask,
            rm_idx,
            r4,
            r32_offs,
            rk_idx,
            k_half,
            rk_i64,
            BLOCK_M=BLOCK_M,
        )
    return act_val


@triton.jit(do_not_specialize=["M", "N", "RK", "groups_per_row", "drop_p", "drop_ik"])
def _swiglu_midpass_fwd_kernel(
    gate_ptr,
    up_ptr,
    q_gate_ptr,
    s_gate_ptr,
    q_up_ptr,
    s_up_ptr,
    act_ptr,
    act_drop_ptr,
    q_act_ptr,
    sf_act_ptr,
    seed_src_ptr,
    seed_snap_ptr,
    M,
    N,
    RK,
    groups_per_row,
    drop_p,
    drop_ik,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SAVE_COAT: tl.constexpr,
    WRITE_ACT: tl.constexpr,
    WRITE_UNMODIFIED_DROP: tl.constexpr,
    EMIT_MXFP8: tl.constexpr,
    USE_DROPOUT: tl.constexpr,
    SAVE_SEED_SNAP: tl.constexpr,
):
    """Elementwise 256-column (4 x 64) MLP mid-pass fusing Direct-COAT FP8 packing, exact BF16 SwiGLU, SM120 blocked
    MXFP8 quantization for ``down_proj``, and full 4-lane Philox4x32-7 dropout for ``down_proj`` LoRA-A."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    m_i64 = M.to(tl.int64)
    rk_i64 = RK.to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
    row_base = pid_m * BLOCK_M
    rm_idx = row_base // 128
    row_in_128 = row_base % 128
    r4 = row_in_128 // 32
    r32_offs = (row_in_128 % 32) + offs_m

    if row_base >= m_i64:
        if EMIT_MXFP8:
            _zero_mxfp8_sf_256_tile(sf_act_ptr, rm_idx, r4, r32_offs, pid_n, rk_i64, BLOCK_M=BLOCK_M)
    else:
        n_i64 = N.to(tl.int64)
        groups_per_row_i64 = groups_per_row.to(tl.int64)
        m_offs = row_base + offs_m
        m_mask = m_offs < m_i64
        c_offs = tl.arange(0, 64).to(tl.int64)
        col_base = pid_n * 256
        chunk_base = pid_n * 4
        rk0 = pid_n * 2
        rk1 = rk0 + 1

        act0 = _swiglu_midpass_chunk(
            gate_ptr,
            up_ptr,
            q_gate_ptr,
            s_gate_ptr,
            q_up_ptr,
            s_up_ptr,
            act_ptr,
            act_drop_ptr,
            q_act_ptr,
            sf_act_ptr,
            m_offs,
            m_mask,
            col_base + c_offs,
            n_i64,
            rk_i64,
            groups_per_row_i64,
            rm_idx,
            r4,
            r32_offs,
            chunk_base,
            rk0,
            0,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
            SAVE_COAT=SAVE_COAT,
            WRITE_ACT=WRITE_ACT,
            WRITE_UNMODIFIED_DROP=WRITE_UNMODIFIED_DROP,
            EMIT_MXFP8=EMIT_MXFP8,
        )
        act1 = _swiglu_midpass_chunk(
            gate_ptr,
            up_ptr,
            q_gate_ptr,
            s_gate_ptr,
            q_up_ptr,
            s_up_ptr,
            act_ptr,
            act_drop_ptr,
            q_act_ptr,
            sf_act_ptr,
            m_offs,
            m_mask,
            col_base + 64 + c_offs,
            n_i64,
            rk_i64,
            groups_per_row_i64,
            rm_idx,
            r4,
            r32_offs,
            chunk_base + 1,
            rk0,
            2,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
            SAVE_COAT=SAVE_COAT,
            WRITE_ACT=WRITE_ACT,
            WRITE_UNMODIFIED_DROP=WRITE_UNMODIFIED_DROP,
            EMIT_MXFP8=EMIT_MXFP8,
        )
        act2 = _swiglu_midpass_chunk(
            gate_ptr,
            up_ptr,
            q_gate_ptr,
            s_gate_ptr,
            q_up_ptr,
            s_up_ptr,
            act_ptr,
            act_drop_ptr,
            q_act_ptr,
            sf_act_ptr,
            m_offs,
            m_mask,
            col_base + 128 + c_offs,
            n_i64,
            rk_i64,
            groups_per_row_i64,
            rm_idx,
            r4,
            r32_offs,
            chunk_base + 2,
            rk1,
            0,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
            SAVE_COAT=SAVE_COAT,
            WRITE_ACT=WRITE_ACT,
            WRITE_UNMODIFIED_DROP=WRITE_UNMODIFIED_DROP,
            EMIT_MXFP8=EMIT_MXFP8,
        )
        act3 = _swiglu_midpass_chunk(
            gate_ptr,
            up_ptr,
            q_gate_ptr,
            s_gate_ptr,
            q_up_ptr,
            s_up_ptr,
            act_ptr,
            act_drop_ptr,
            q_act_ptr,
            sf_act_ptr,
            m_offs,
            m_mask,
            col_base + 192 + c_offs,
            n_i64,
            rk_i64,
            groups_per_row_i64,
            rm_idx,
            r4,
            r32_offs,
            chunk_base + 3,
            rk1,
            2,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
            SAVE_COAT=SAVE_COAT,
            WRITE_ACT=WRITE_ACT,
            WRITE_UNMODIFIED_DROP=WRITE_UNMODIFIED_DROP,
            EMIT_MXFP8=EMIT_MXFP8,
        )

        if USE_DROPOUT:
            base_seed = tl.load(seed_src_ptr).to(tl.int32)
            if SAVE_SEED_SNAP:  # noqa: SIM102
                if pid_m == 0 and pid_n == 0:
                    tl.store(seed_snap_ptr, base_seed)
            k_groups = n_i64 // 256
            q_id = (m_offs[:, None] * k_groups + pid_n) * 64 + c_offs[None, :]
            k0, k1, k2, k3 = philox_dropout_keep4x(base_seed, q_id, drop_p)
            drop_ty = act_drop_ptr.dtype.element_ty
            row_col_base = m_offs[:, None] * n_i64 + col_base
            m_mask_2d = m_mask[:, None]
            tl.store(
                act_drop_ptr + row_col_base + c_offs[None, :],
                tl.where(k0, act0.to(drop_ty).to(tl.float32) * drop_ik, 0.0).to(drop_ty),
                mask=m_mask_2d,
            )
            tl.store(
                act_drop_ptr + row_col_base + 64 + c_offs[None, :],
                tl.where(k1, act1.to(drop_ty).to(tl.float32) * drop_ik, 0.0).to(drop_ty),
                mask=m_mask_2d,
            )
            tl.store(
                act_drop_ptr + row_col_base + 128 + c_offs[None, :],
                tl.where(k2, act2.to(drop_ty).to(tl.float32) * drop_ik, 0.0).to(drop_ty),
                mask=m_mask_2d,
            )
            tl.store(
                act_drop_ptr + row_col_base + 192 + c_offs[None, :],
                tl.where(k3, act3.to(drop_ty).to(tl.float32) * drop_ik, 0.0).to(drop_ty),
                mask=m_mask_2d,
            )


def _launch_swiglu_midpass_fwd(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    *,
    coat_group_size: int | None,
    emit_mxfp8: bool,
    need_act_drop: bool,
    lora_dtype: torch.dtype,
    dropout_p: float,
    seed_source: torch.Tensor | None,
    save_seed_snap: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor] | None,
    PackedCoatActivation | None,
    PackedCoatActivation | None,
    torch.Tensor | None,
]:
    """Launch ``_swiglu_midpass_fwd_kernel`` on CUDA with zero host syncs."""
    gate_c = gate_2d.contiguous()
    up_c = up_2d.contiguous()
    m_rows, n_dim = int(gate_c.shape[0]), int(gate_c.shape[1])
    use_dropout = need_act_drop and dropout_p > 0.0 and seed_source is not None
    if use_dropout and n_dim % _MIDPASS_BLOCK_N != 0:
        raise ValueError(f"Fused SwiGLU mid-pass dropout requires N divisible by {_MIDPASS_BLOCK_N}, got {n_dim}.")
    if emit_mxfp8 and n_dim % 128 != 0:
        raise ValueError(f"Fused SwiGLU mid-pass MXFP8 requires N divisible by 128, got {n_dim}.")

    save_coat = coat_group_size is not None
    if save_coat:
        assert coat_group_size is not None
        if _MIDPASS_CHUNK % coat_group_size != 0 or n_dim % coat_group_size != 0:
            raise ValueError(
                f"Fused SwiGLU mid-pass COAT requires group_size={coat_group_size} dividing {_MIDPASS_CHUNK} and "
                f"N={n_dim}."
            )
        gs = coat_group_size
        groups_per_row = n_dim // gs
        n_groups = m_rows * groups_per_row
        q_gate = torch.empty((n_groups, gs), device=gate_c.device, dtype=COAT_FP8_DTYPE)
        s_gate = torch.empty((n_groups,), device=gate_c.device, dtype=torch.float32)
        q_up = torch.empty((n_groups, gs), device=up_c.device, dtype=COAT_FP8_DTYPE)
        s_up = torch.empty((n_groups,), device=up_c.device, dtype=torch.float32)
    else:
        gs = 32
        groups_per_row = n_dim // gs
        q_gate = s_gate = q_up = s_up = None

    p_val, inv_keep = dropout_inv_keep(dropout_p) if use_dropout else (0.0, 1.0)
    seed_snap: torch.Tensor | None = None
    if use_dropout:
        assert seed_source is not None
        seed_snap = torch.empty((1,), dtype=torch.int32, device=gate_c.device) if save_seed_snap else seed_source

    write_act = not emit_mxfp8
    act_bf16 = torch.empty((m_rows, n_dim), device=gate_c.device, dtype=gate_c.dtype) if write_act else None
    if not need_act_drop:
        act_drop: torch.Tensor | None = None
        write_unmodified_drop = False
    elif use_dropout:
        act_drop = torch.empty((m_rows, n_dim), device=gate_c.device, dtype=lora_dtype)
        write_unmodified_drop = False
    elif act_bf16 is not None and lora_dtype == gate_c.dtype:
        act_drop = act_bf16
        write_unmodified_drop = False
    else:
        act_drop = torch.empty((m_rows, n_dim), device=gate_c.device, dtype=lora_dtype)
        write_unmodified_drop = True

    rk = n_dim // 128 if emit_mxfp8 else 0
    rm = (m_rows + 127) // 128
    if emit_mxfp8:
        q_act = torch.empty((m_rows, n_dim), device=gate_c.device, dtype=torch.float8_e4m3fn)
        sf_act = torch.empty((rm, rk, 32, 4, 4), device=gate_c.device, dtype=torch.uint8)
    else:
        q_act = sf_act = None

    if m_rows == 0 or n_dim == 0:
        if use_dropout and save_seed_snap:
            assert seed_snap is not None and seed_source is not None
            seed_snap.copy_(seed_source)
    else:
        grid_m = rm * (128 // _MIDPASS_BLOCK_M) if emit_mxfp8 else triton.cdiv(m_rows, _MIDPASS_BLOCK_M)
        grid = (grid_m, triton.cdiv(n_dim, _MIDPASS_BLOCK_N))
        dummy_bf16 = gate_c
        dummy_f32 = s_gate if s_gate is not None else gate_c
        dummy_u8 = sf_act if sf_act is not None else gate_c
        dummy_fp8 = q_gate if q_gate is not None else (q_act if q_act is not None else gate_c)
        dummy_seed = seed_source if seed_source is not None else gate_c
        _swiglu_midpass_fwd_kernel[grid](
            gate_c,
            up_c,
            q_gate if q_gate is not None else dummy_fp8,
            s_gate if s_gate is not None else dummy_f32,
            q_up if q_up is not None else dummy_fp8,
            s_up if s_up is not None else dummy_f32,
            act_bf16 if act_bf16 is not None else dummy_bf16,
            act_drop if act_drop is not None else dummy_bf16,
            q_act if q_act is not None else dummy_fp8,
            sf_act if sf_act is not None else dummy_u8,
            seed_source if seed_source is not None else dummy_seed,
            seed_snap if seed_snap is not None else dummy_seed,
            m_rows,
            n_dim,
            rk,
            groups_per_row,
            p_val,
            inv_keep,
            BLOCK_M=_MIDPASS_BLOCK_M,
            GROUP_SIZE=gs,
            SAVE_COAT=save_coat,
            WRITE_ACT=write_act,
            WRITE_UNMODIFIED_DROP=write_unmodified_drop,
            EMIT_MXFP8=emit_mxfp8,
            USE_DROPOUT=use_dropout,
            SAVE_SEED_SNAP=use_dropout and save_seed_snap,
            num_warps=4,
            num_stages=1,
        )

    packed_gate = (
        PackedCoatActivation(q_data=q_gate, scales=s_gate, orig_shape=(m_rows, n_dim), group_size=gs)
        if save_coat and q_gate is not None and s_gate is not None
        else None
    )
    packed_up = (
        PackedCoatActivation(q_data=q_up, scales=s_up, orig_shape=(m_rows, n_dim), group_size=gs)
        if save_coat and q_up is not None and s_up is not None
        else None
    )
    act_mxfp8 = (q_act, sf_act) if emit_mxfp8 and q_act is not None and sf_act is not None else None
    return act_bf16, act_drop, act_mxfp8, packed_gate, packed_up, seed_snap


def _apply_cpu_philox_dropout_2d(
    x_2d: torch.Tensor, dropout_p: float, seed_snap: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    m_rows, k_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    x_lora = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)
    mask = cpu_philox_mask(int(seed_snap.item()), m_rows, k_dim, dropout_p, x_2d.device)
    return (x_lora.float() * mask).to(out_dtype)


def _swiglu_midpass_fwd_cpu(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    *,
    coat_group_size: int | None,
    emit_mxfp8: bool,
    need_act_drop: bool,
    lora_dtype: torch.dtype,
    dropout_p: float,
    seed_source: torch.Tensor | None,
    save_seed_snap: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor] | None,
    PackedCoatActivation | None,
    PackedCoatActivation | None,
    torch.Tensor | None,
]:
    if coat_group_size is not None:
        packed_gate: PackedCoatActivation | None = _pack_coat_fp8_cpu(gate_2d, coat_group_size)
        packed_up: PackedCoatActivation | None = _pack_coat_fp8_cpu(up_2d, coat_group_size)
    else:
        packed_gate = packed_up = None

    act = _swiglu_eager(gate_2d, up_2d)
    if emit_mxfp8:
        q_act, sf_act = quantize_mxfp8_blocked_ref(act)
        act_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = (q_act, sf_act)
        act_bf16: torch.Tensor | None = None
    else:
        act_mxfp8 = None
        act_bf16 = act

    if not need_act_drop:
        act_drop: torch.Tensor | None = None
        seed_snap: torch.Tensor | None = None
    elif dropout_p > 0.0 and seed_source is not None:
        seed_snap = seed_source.clone() if save_seed_snap else seed_source
        act_drop = _apply_cpu_philox_dropout_2d(act, dropout_p, seed_snap, lora_dtype)
    else:
        seed_snap = None
        act_drop = act if act.dtype == lora_dtype else act.to(lora_dtype)

    return act_bf16, act_drop, act_mxfp8, packed_gate, packed_up, seed_snap


@triton.jit(do_not_specialize=["n_groups", "drop_p", "drop_ik"])
def _swiglu_bwd_recompute_coat_fp8_4096_kernel(
    grad_ptr,
    q_gate_ptr,
    s_gate_ptr,
    q_up_ptr,
    s_up_ptr,
    dgate_ptr,
    dup_ptr,
    act_out_ptr,
    amax_pair_ptr,
    seed_snap_ptr,
    n_groups,
    drop_p,
    drop_ik,
    WRITE_ACT: tl.constexpr,
    DROP_ACT: tl.constexpr,
    EMIT_AMAX: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
    SUB_TILES: tl.constexpr,
):
    """Non-persistent 4096-element (4 x 1024) Direct-COAT FP8 SwiGLU backward+recompute fusing 4-lane Philox4x32-7
    dropout onto recomputed ``act`` and one exit ``atomic_max`` per CTA for ``dgate`` (slot 0) and ``dup`` (slot 1)."""
    pid = tl.program_id(0).to(tl.int64)
    n_groups_i64 = n_groups.to(tl.int64)
    dtype = grad_ptr.dtype.element_ty
    g_arange = tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    e_arange = tl.arange(0, GROUP_SIZE).to(tl.int64)
    if DROP_ACT:
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)
    if EMIT_AMAX:
        cta_dup_max = tl.full((), 0.0, tl.float32)
        cta_dup_nan = tl.full((), 0, tl.int32)
        cta_dgate_max = tl.full((), 0.0, tl.float32)
        cta_dgate_nan = tl.full((), 0, tl.int32)

    for sub in range(SUB_TILES):
        sub_pid = pid * SUB_TILES + sub
        g_offs = sub_pid * BLOCK_GROUPS + g_arange
        g_mask = g_offs < n_groups_i64
        e_offs = g_offs[:, None] * GROUP_SIZE + e_arange[None, :]
        mask = g_mask[:, None]

        grad = tl.load(grad_ptr + e_offs, mask=mask, other=0.0)
        qg = tl.load(q_gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
        sg = tl.load(s_gate_ptr + g_offs, mask=g_mask, other=0.0)
        gate = (qg * sg[:, None]).to(tl.bfloat16).to(tl.float32)

        qu = tl.load(q_up_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
        su = tl.load(s_up_ptr + g_offs, mask=g_mask, other=0.0)
        up = (qu * su[:, None]).to(tl.bfloat16)

        sigmoid = tl.sigmoid(gate)
        activated = (gate * sigmoid).to(dtype)
        if WRITE_ACT:
            act = (activated.to(tl.float32) * up.to(tl.float32)).to(dtype)
            act_out_ty = act_out_ptr.dtype.element_ty
            act_cast = act.to(act_out_ty)
            if DROP_ACT:
                keep = tl.reshape(
                    _philox_keep_1024_for_sub_pid(sub_pid, base_seed, drop_p), (BLOCK_GROUPS, GROUP_SIZE)
                )
                act_cast = tl.where(keep, act_cast.to(tl.float32) * drop_ik, 0.0).to(act_out_ty)
            tl.store(act_out_ptr + e_offs, act_cast, mask=mask)

        dup = (grad.to(tl.float32) * activated.to(tl.float32)).to(dtype)
        tl.store(dup_ptr + e_offs, dup, mask=mask)
        if EMIT_AMAX:
            dup_f32 = tl.reshape(tl.where(mask, dup.to(tl.float32), 0.0), (SUB_BLOCK,))
            dup_is_nan = dup_f32 != dup_f32
            cta_dup_nan = cta_dup_nan | tl.sum(dup_is_nan.to(tl.int32), axis=0)
            cta_dup_max = tl.maximum(cta_dup_max, tl.max(tl.where(dup_is_nan, 0.0, tl.abs(dup_f32)), axis=0))

        grad_activated = (grad.to(tl.float32) * up.to(tl.float32)).to(dtype).to(tl.float32)
        dgate_out = (grad_activated * sigmoid * (1.0 + gate * (1.0 - sigmoid))).to(dtype)
        tl.store(dgate_ptr + e_offs, dgate_out, mask=mask)
        if EMIT_AMAX:
            dgate_f32 = tl.reshape(tl.where(mask, dgate_out.to(tl.float32), 0.0), (SUB_BLOCK,))
            dgate_is_nan = dgate_f32 != dgate_f32
            cta_dgate_nan = cta_dgate_nan | tl.sum(dgate_is_nan.to(tl.int32), axis=0)
            cta_dgate_max = tl.maximum(cta_dgate_max, tl.max(tl.where(dgate_is_nan, 0.0, tl.abs(dgate_f32)), axis=0))

    if EMIT_AMAX:
        dup_bits = tl.where(cta_dup_nan != 0, 0x7FC00000, cta_dup_max.to(tl.int32, bitcast=True))
        tl.atomic_max(amax_pair_ptr + 1, dup_bits, sem="relaxed", scope="gpu")
        dgate_bits = tl.where(cta_dgate_nan != 0, 0x7FC00000, cta_dgate_max.to(tl.int32, bitcast=True))
        tl.atomic_max(amax_pair_ptr, dgate_bits, sem="relaxed", scope="gpu")


@triton.jit(do_not_specialize=["n_elements", "drop_p", "drop_ik"])
def _swiglu_bwd_recompute_4096_kernel(
    grad_ptr,
    gate_ptr,
    up_ptr,
    dgate_ptr,
    dup_ptr,
    act_out_ptr,
    amax_pair_ptr,
    seed_snap_ptr,
    n_elements,
    drop_p,
    drop_ik,
    WRITE_ACT: tl.constexpr,
    DROP_ACT: tl.constexpr,
    EMIT_AMAX: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
    SUB_TILES: tl.constexpr,
):
    """Non-persistent 4096-element (4 x 1024) BF16 SwiGLU backward+recompute fusing 4-lane Philox4x32-7 dropout onto
    recomputed ``act`` and one exit ``atomic_max`` per CTA for ``dgate`` (slot 0) and ``dup`` (slot 1)."""
    pid = tl.program_id(0).to(tl.int64)
    n_elements_i64 = n_elements.to(tl.int64)
    dtype = grad_ptr.dtype.element_ty
    c_arange = tl.arange(0, SUB_BLOCK).to(tl.int64)
    if DROP_ACT:
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)
    if EMIT_AMAX:
        cta_dup_max = tl.full((), 0.0, tl.float32)
        cta_dup_nan = tl.full((), 0, tl.int32)
        cta_dgate_max = tl.full((), 0.0, tl.float32)
        cta_dgate_nan = tl.full((), 0, tl.int32)

    for sub in range(SUB_TILES):
        sub_pid = pid * SUB_TILES + sub
        cells = sub_pid * SUB_BLOCK + c_arange
        in_cell = cells < n_elements_i64

        grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0)
        gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + cells, mask=in_cell, other=0.0)
        sigmoid = tl.sigmoid(gate)
        activated = (gate * sigmoid).to(dtype)
        if WRITE_ACT:
            act = (activated.to(tl.float32) * up.to(tl.float32)).to(dtype)
            act_out_ty = act_out_ptr.dtype.element_ty
            act_cast = act.to(act_out_ty)
            if DROP_ACT:
                keep = tl.reshape(_philox_keep_1024_for_sub_pid(sub_pid, base_seed, drop_p), (SUB_BLOCK,))
                act_cast = tl.where(keep, act_cast.to(tl.float32) * drop_ik, 0.0).to(act_out_ty)
            tl.store(act_out_ptr + cells, act_cast, mask=in_cell)

        dup = (grad.to(tl.float32) * activated.to(tl.float32)).to(dtype)
        tl.store(dup_ptr + cells, dup, mask=in_cell)
        if EMIT_AMAX:
            dup_f32 = tl.where(in_cell, dup.to(tl.float32), 0.0)
            dup_is_nan = dup_f32 != dup_f32
            cta_dup_nan = cta_dup_nan | tl.sum(dup_is_nan.to(tl.int32), axis=0)
            cta_dup_max = tl.maximum(cta_dup_max, tl.max(tl.where(dup_is_nan, 0.0, tl.abs(dup_f32)), axis=0))

        grad_activated = (grad.to(tl.float32) * up.to(tl.float32)).to(dtype).to(tl.float32)
        dgate_out = (grad_activated * sigmoid * (1.0 + gate * (1.0 - sigmoid))).to(dtype)
        tl.store(dgate_ptr + cells, dgate_out, mask=in_cell)
        if EMIT_AMAX:
            dgate_f32 = tl.where(in_cell, dgate_out.to(tl.float32), 0.0)
            dgate_is_nan = dgate_f32 != dgate_f32
            cta_dgate_nan = cta_dgate_nan | tl.sum(dgate_is_nan.to(tl.int32), axis=0)
            cta_dgate_max = tl.maximum(cta_dgate_max, tl.max(tl.where(dgate_is_nan, 0.0, tl.abs(dgate_f32)), axis=0))

    if EMIT_AMAX:
        dup_bits = tl.where(cta_dup_nan != 0, 0x7FC00000, cta_dup_max.to(tl.int32, bitcast=True))
        tl.atomic_max(amax_pair_ptr + 1, dup_bits, sem="relaxed", scope="gpu")
        dgate_bits = tl.where(cta_dgate_nan != 0, 0x7FC00000, cta_dgate_max.to(tl.int32, bitcast=True))
        tl.atomic_max(amax_pair_ptr, dgate_bits, sem="relaxed", scope="gpu")


def _launch_swiglu_backward_recompute_coat_fp8_4096(
    grad: torch.Tensor,
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    q_up: torch.Tensor,
    s_up: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
    *,
    need_act: bool,
    dropout_p: float,
    seed_snap: torch.Tensor | None,
    act_dtype: torch.dtype,
    emit_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    n_groups = _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "swiglu.gate")
    _validate_coat_fp8_storage(q_up, s_up, orig_shape, group_size, "swiglu.up")
    if _POINTWISE_BLOCK % group_size != 0:
        raise ValueError(f"Direct COAT swiglu requires group_size={group_size} dividing {_POINTWISE_BLOCK}.")
    grad = grad.contiguous()
    q_gate = q_gate.contiguous()
    s_gate = s_gate.contiguous()
    q_up = q_up.contiguous()
    s_up = s_up.contiguous()
    dgate = torch.empty(orig_shape, device=q_gate.device, dtype=torch.bfloat16)
    dup = torch.empty(orig_shape, device=q_up.device, dtype=torch.bfloat16)
    act_out = torch.empty(orig_shape, device=q_gate.device, dtype=act_dtype) if need_act else None
    amax_pair = torch.zeros((2,), dtype=torch.int32, device=q_gate.device) if emit_amax else None
    drop_act = need_act and dropout_p > 0.0 and seed_snap is not None
    p_val, inv_keep = dropout_inv_keep(dropout_p) if drop_act else (0.0, 1.0)
    block_groups = _POINTWISE_BLOCK // group_size
    groups_per_cta = block_groups * _BWD_RECOMPUTE_SUB_TILES
    if n_groups > 0:
        dummy_i32 = amax_pair if amax_pair is not None else (seed_snap if seed_snap is not None else dgate)
        _swiglu_bwd_recompute_coat_fp8_4096_kernel[(triton.cdiv(n_groups, groups_per_cta),)](
            grad,
            q_gate,
            s_gate,
            q_up,
            s_up,
            dgate,
            dup,
            act_out if act_out is not None else dgate,
            amax_pair if amax_pair is not None else dummy_i32,
            seed_snap if seed_snap is not None else dummy_i32,
            n_groups,
            p_val,
            inv_keep,
            WRITE_ACT=need_act,
            DROP_ACT=drop_act,
            EMIT_AMAX=emit_amax,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
            SUB_BLOCK=_POINTWISE_BLOCK,
            SUB_TILES=_BWD_RECOMPUTE_SUB_TILES,
            num_warps=4,
            num_stages=1,
        )
    if amax_pair is not None:
        return dgate, dup, act_out, amax_pair[0:1], amax_pair[1:2]
    return dgate, dup, act_out, None, None


def _launch_swiglu_backward_recompute_4096(
    grad: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    need_act: bool,
    dropout_p: float,
    seed_snap: torch.Tensor | None,
    act_dtype: torch.dtype,
    emit_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    grad = grad.contiguous()
    dgate = torch.empty_like(gate)
    dup = torch.empty_like(up)
    act_out = torch.empty(gate.shape, device=gate.device, dtype=act_dtype) if need_act else None
    amax_pair = torch.zeros((2,), dtype=torch.int32, device=gate.device) if emit_amax else None
    drop_act = need_act and dropout_p > 0.0 and seed_snap is not None
    p_val, inv_keep = dropout_inv_keep(dropout_p) if drop_act else (0.0, 1.0)
    n_elements = gate.numel()
    if n_elements > 0:
        dummy_i32 = amax_pair if amax_pair is not None else (seed_snap if seed_snap is not None else dgate)
        _swiglu_bwd_recompute_4096_kernel[(triton.cdiv(n_elements, _BWD_RECOMPUTE_BLOCK),)](
            grad,
            gate,
            up,
            dgate,
            dup,
            act_out if act_out is not None else dgate,
            amax_pair if amax_pair is not None else dummy_i32,
            seed_snap if seed_snap is not None else dummy_i32,
            n_elements,
            p_val,
            inv_keep,
            WRITE_ACT=need_act,
            DROP_ACT=drop_act,
            EMIT_AMAX=emit_amax,
            SUB_BLOCK=_POINTWISE_BLOCK,
            SUB_TILES=_BWD_RECOMPUTE_SUB_TILES,
            num_warps=4,
            num_stages=1,
        )
    if amax_pair is not None:
        return dgate, dup, act_out, amax_pair[0:1], amax_pair[1:2]
    return dgate, dup, act_out, None, None


def _centered_norm_forward_impl(
    ctx,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    emit_mxfp8: bool,
    emit_bwd_amax: bool,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    if residual is not None:
        _validate_residual(x, residual)
    can_emit_mxfp8 = (
        emit_mxfp8
        and sm120_norm_quant_fusion_enabled()
        and not torch.is_inference_mode_enabled()
        and not x.is_inference()
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.numel() > 0
        and int(x.shape[-1]) % _NORM_COLUMNS == 0
        and (residual is None or not x.is_cuda or _resolve_norm_1pass_block(int(x.shape[-1])) is not None)
    )
    gs: int | None = None
    if bool(ctx.next_functions) and any(ctx.needs_input_grad[:2]) and muse_direct_coat_enabled():
        gs = resolve_active_coat_group_size(x, align_dim=x.shape[-1])
        if gs is not None and _NORM_COLUMNS % gs != 0:
            gs = None
    if gs is not None:
        if x.is_cuda:
            if can_emit_mxfp8:
                out, packed_x, rstd, q_f8, sf_u8 = _launch_centered_norm_pack_coat_fp8_mxfp8(
                    x, weight, eps, gs, residual=residual
                )
                publish_prequantized_mxfp8(out, q_f8, sf_u8)
            else:
                out, packed_x, rstd = _launch_centered_norm_pack_coat_fp8(x, weight, eps, gs, residual=residual)
        else:
            out = (
                _centered_norm_residual_eager(x, residual, weight, eps)
                if residual is not None
                else _centered_norm_eager(x, weight, eps)
            )
            if can_emit_mxfp8:
                out = out.contiguous()
                q_f8, sf_u8 = quantize_mxfp8_blocked_ref(out.reshape(-1, out.shape[-1]))
                publish_prequantized_mxfp8(out, q_f8, sf_u8)
            packed_x = _pack_coat_fp8_cpu(x, gs)
            rstd = (
                (x.float().pow(2).mean(dim=-1) + eps).rsqrt().reshape(-1)
                if residual is None and coat_lazy_norm_enabled()
                else None
            )
        record_active_coat_packed(x, packed_x)
        if coat_lazy_norm_enabled():
            register_active_coat_packed(x, packed_x)
            if residual is None and rstd is not None:
                _pending_lazy_norm_local.entry = (packed_x, rstd, weight)
        ctx.save_for_backward(packed_x.q_data, packed_x.scales, weight, rstd)
        ctx.x_coat_group_size = gs
        ctx.x_shape = tuple(x.shape)
    else:
        if x.is_cuda:
            if can_emit_mxfp8:
                out, x, rstd, q_f8, sf_u8 = _launch_centered_norm_mxfp8(x, weight, eps, residual=residual)
                publish_prequantized_mxfp8(out, q_f8, sf_u8)
            else:
                out, x, rstd = _launch_centered_norm(x, weight, eps, residual=residual)
        else:
            out = (
                _centered_norm_residual_eager(x, residual, weight, eps)
                if residual is not None
                else _centered_norm_eager(x, weight, eps)
            )
            if can_emit_mxfp8:
                out = out.contiguous()
                q_f8, sf_u8 = quantize_mxfp8_blocked_ref(out.reshape(-1, out.shape[-1]))
                publish_prequantized_mxfp8(out, q_f8, sf_u8)
            rstd = None
        if any(ctx.needs_input_grad[:2]):
            ctx.save_for_backward(x, weight, rstd)
        ctx.x_coat_group_size = None
        ctx.x_shape = tuple(x.shape)
    ctx.eps = eps
    ctx.emit_bwd_amax = emit_bwd_amax
    return out


def _centered_norm_backward_impl(
    ctx,
    grad: torch.Tensor,
    *,
    grad_residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    active_grad_res = grad_residual if ctx.needs_input_grad[0] else None
    if ctx.x_coat_group_size is not None:
        q_x, s_x, weight, rstd = ctx.saved_tensors
        emit_amax = bool(
            ctx.emit_bwd_amax
            and ctx.needs_input_grad[0]
            and sm120_bwd_amax_fusion_enabled()
            and math.prod(ctx.x_shape) > 0
        )
        if grad.is_cuda:
            return _launch_centered_norm_backward_coat_fp8(
                grad,
                q_x,
                s_x,
                ctx.x_shape,
                ctx.x_coat_group_size,
                weight,
                rstd,
                ctx.needs_input_grad[1],
                emit_amax=emit_amax,
                grad_residual=active_grad_res,
            )
        x_bf16 = _dequant_coat_fp8_cpu(q_x, s_x, ctx.x_shape, ctx.x_coat_group_size)
        dx, dweight = _cpu_backward(
            lambda x, weight: _centered_norm_eager(x, weight, ctx.eps),
            (x_bf16, weight),
            grad,
            ctx.needs_input_grad[:2],
        )
        if dx is not None and active_grad_res is not None:
            _validate_grad_residual(dx, active_grad_res)
            dx = dx + active_grad_res.to(dx.dtype)
        if emit_amax and dx is not None and dx.dtype == torch.bfloat16:
            dx = dx.contiguous()
            attach_nvfp4_amax_bits(dx, encode_nvfp4_amax_bits_ref(dx))
        return dx, dweight
    x, weight, rstd = ctx.saved_tensors
    emit_amax = bool(
        ctx.emit_bwd_amax
        and ctx.needs_input_grad[0]
        and sm120_bwd_amax_fusion_enabled()
        and x.dtype == torch.bfloat16
        and x.numel() > 0
    )
    if grad.is_cuda:
        return _launch_centered_norm_backward(
            grad,
            x,
            weight,
            rstd,
            ctx.needs_input_grad[1],
            emit_amax=emit_amax,
            grad_residual=active_grad_res,
        )
    dx, dweight = _cpu_backward(
        lambda x, weight: _centered_norm_eager(x, weight, ctx.eps),
        (x, weight),
        grad,
        ctx.needs_input_grad[:2],
    )
    if dx is not None and active_grad_res is not None:
        _validate_grad_residual(dx, active_grad_res)
        dx = dx + active_grad_res.to(dx.dtype)
    if emit_amax and dx is not None and dx.dtype == torch.bfloat16:
        dx = dx.contiguous()
        attach_nvfp4_amax_bits(dx, encode_nvfp4_amax_bits_ref(dx))
    return dx, dweight


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        emit_mxfp8: bool = False,
        emit_bwd_amax: bool = False,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _centered_norm_forward_impl(ctx, x, weight, eps, emit_mxfp8, emit_bwd_amax, residual)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        dresidual = grad if ctx.needs_input_grad[5] else None
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            return None, None, None, None, None, dresidual
        dx, dweight = _centered_norm_backward_impl(ctx, grad)
        return dx, dweight, None, None, None, dresidual


class _CenteredRMSNormWithResidual(torch.autograd.Function):
    """Centered RMSNorm returning ``(norm_out, residual_view)`` so backward fuses ``dx_norm + grad_residual`` in one pass."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        emit_mxfp8: bool = False,
        emit_bwd_amax: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        out = _centered_norm_forward_impl(ctx, x, weight, eps, emit_mxfp8, emit_bwd_amax, residual=None)
        residual_view = x.as_strided(x.shape, x.stride(), x.storage_offset())
        return out, residual_view

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor | None, grad_residual: torch.Tensor | None):
        if grad is None:
            dx = grad_residual if ctx.needs_input_grad[0] else None
            return dx, None, None, None, None
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            return None, None, None, None, None
        dx, dweight = _centered_norm_backward_impl(ctx, grad, grad_residual=grad_residual)
        return dx, dweight, None, None, None


class _QKNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        scale: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_qk(query, key, cos, sin)
        gs_q: int | None = None
        gs_k: int | None = None
        if bool(ctx.next_functions) and any(ctx.needs_input_grad[:2]) and muse_direct_coat_enabled():
            head_dim = query.shape[-1]
            gs_q = resolve_active_coat_group_size(query, align_dim=head_dim)
            gs_k = resolve_active_coat_group_size(key, align_dim=head_dim)
        use_fused = _can_use_fused_qk_norm_rope(query.shape[-1], gs_q, gs_k)
        q_bshd_out = _is_bshd_transposed(query)
        k_bshd_out = _is_bshd_transposed(key)
        if query.is_cuda:
            query_out, key_out, rstd_query, rstd_key, packed_q, packed_k = _launch_qk_norm_rope_direct_coat(
                query, key, cos, sin, scale, eps, gs_q=gs_q, gs_k=gs_k, use_fused=use_fused
            )
        else:
            query_out, key_out = _qk_norm_rope_eager(query, key, cos, sin, scale, eps)
            rstd_query = rstd_key = None
            packed_q = _pack_coat_fp8_cpu(query, gs_q) if gs_q is not None else None
            packed_k = _pack_coat_fp8_cpu(key, gs_k) if gs_k is not None else None
        if packed_q is not None:
            record_active_coat_packed(query, packed_q)
        if packed_k is not None:
            record_active_coat_packed(key, packed_k)
        ctx.q_coat_group_size = gs_q
        ctx.k_coat_group_size = gs_k
        ctx.query_shape = tuple(query.shape)
        ctx.key_shape = tuple(key.shape)
        ctx.scale = scale
        ctx.eps = eps
        ctx.use_fused = use_fused
        ctx.q_bshd_out = q_bshd_out
        ctx.k_bshd_out = k_bshd_out
        if packed_q is not None or packed_k is not None:
            q_main = packed_q.q_data if packed_q is not None else query
            q_scales = packed_q.scales if packed_q is not None else None
            k_main = packed_k.q_data if packed_k is not None else key
            k_scales = packed_k.scales if packed_k is not None else None
            ctx.save_for_backward(q_main, q_scales, k_main, k_scales, rstd_query, rstd_key, cos, sin)
        else:
            ctx.save_for_backward(query, key, rstd_query, rstd_key, cos, sin)
        return query_out, key_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_query: torch.Tensor, grad_key: torch.Tensor):
        if ctx.q_coat_group_size is not None or ctx.k_coat_group_size is not None:
            q_main, q_scales, k_main, k_scales, rstd_query, rstd_key, cos, sin = ctx.saved_tensors
            if grad_query.is_cuda:
                dq, dk = _launch_qk_norm_rope_backward_direct_coat(
                    grad_query,
                    grad_key,
                    q_main,
                    q_scales,
                    ctx.q_coat_group_size,
                    ctx.query_shape,
                    k_main,
                    k_scales,
                    ctx.k_coat_group_size,
                    ctx.key_shape,
                    rstd_query,
                    rstd_key,
                    cos,
                    sin,
                    ctx.scale,
                    use_fused=ctx.use_fused,
                    q_bshd_out=ctx.q_bshd_out,
                    k_bshd_out=ctx.k_bshd_out,
                )
            else:
                query = (
                    _dequant_coat_fp8_cpu(q_main, q_scales, ctx.query_shape, ctx.q_coat_group_size)
                    if ctx.q_coat_group_size is not None
                    else q_main
                )
                key = (
                    _dequant_coat_fp8_cpu(k_main, k_scales, ctx.key_shape, ctx.k_coat_group_size)
                    if ctx.k_coat_group_size is not None
                    else k_main
                )
                dq, dk = _cpu_backward(
                    lambda query, key: _qk_norm_rope_eager(query, key, cos, sin, ctx.scale, ctx.eps),
                    (query, key),
                    (grad_query, grad_key),
                    ctx.needs_input_grad[:2],
                )
            return dq, dk, None, None, None, None
        query, key, rstd_query, rstd_key, cos, sin = ctx.saved_tensors
        if grad_query.is_cuda:
            dq, dk = _launch_qk_norm_rope_backward(
                grad_query,
                grad_key,
                query,
                key,
                rstd_query,
                rstd_key,
                cos,
                sin,
                ctx.scale,
                use_fused=ctx.use_fused,
                q_bshd_out=ctx.q_bshd_out,
                k_bshd_out=ctx.k_bshd_out,
            )
        else:
            dq, dk = _cpu_backward(
                lambda query, key: _qk_norm_rope_eager(query, key, cos, sin, ctx.scale, ctx.eps),
                (query, key),
                (grad_query, grad_key),
                ctx.needs_input_grad[:2],
            )
        return dq, dk, None, None, None, None


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        attention: torch.Tensor,
        gate: torch.Tensor,
        emit_gate_bwd_amax: bool = False,
    ) -> torch.Tensor:
        gs = (
            _resolve_pair_coat_group_size(attention, gate)
            if bool(ctx.next_functions) and any(ctx.needs_input_grad[:2])
            else None
        )
        if gs is not None and _POINTWISE_BLOCK % gs != 0:
            gs = None
        if gs is not None:
            cached_attn = lookup_active_coat_packed(attention, group_size=gs) if coat_lazy_norm_enabled() else None
            if cached_attn is not None:
                if attention.is_cuda:
                    out, packed_gate = _launch_sigmoid_gate_pack_gate_only_coat_fp8(attention, gate, gs)
                else:
                    out = _sigmoid_gate_eager(attention, gate)
                    packed_gate = _pack_coat_fp8_cpu(gate, gs)
                packed_attn = cached_attn
                record_active_coat_dedup_hit(packed_attn)
                record_active_coat_packed(gate, packed_gate)
                register_active_coat_packed(gate, packed_gate)
            else:
                if attention.is_cuda:
                    out, packed_attn, packed_gate = _launch_sigmoid_gate_pack_coat_fp8(attention, gate, gs)
                else:
                    out = _sigmoid_gate_eager(attention, gate)
                    packed_attn = _pack_coat_fp8_cpu(attention, gs)
                    packed_gate = _pack_coat_fp8_cpu(gate, gs)
                record_active_coat_packed(attention, packed_attn)
                record_active_coat_packed(gate, packed_gate)
                if coat_lazy_norm_enabled():
                    register_active_coat_packed(attention, packed_attn)
                    register_active_coat_packed(gate, packed_gate)
            ctx.save_for_backward(packed_attn.q_data, packed_attn.scales, packed_gate.q_data, packed_gate.scales)
            ctx.coat_group_size = gs
            ctx.input_shape = tuple(attention.shape)
        else:
            if attention.is_cuda:
                out, attention, gate = _launch_sigmoid_gate(attention, gate)
            else:
                out = _sigmoid_gate_eager(attention, gate)
            ctx.save_for_backward(attention, gate)
            ctx.coat_group_size = None
            ctx.input_shape = tuple(attention.shape)
        ctx.emit_gate_bwd_amax = emit_gate_bwd_amax
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        if ctx.coat_group_size is not None:
            q_attn, s_attn, q_gate, s_gate = ctx.saved_tensors
            emit_gate_amax = bool(
                ctx.emit_gate_bwd_amax
                and ctx.needs_input_grad[1]
                and sm120_bwd_amax_fusion_enabled()
                and math.prod(ctx.input_shape) > 0
            )
            if grad.is_cuda:
                dattention, dgate = _launch_sigmoid_gate_backward_coat_fp8(
                    grad,
                    q_attn,
                    s_attn,
                    q_gate,
                    s_gate,
                    ctx.input_shape,
                    ctx.coat_group_size,
                    emit_gate_amax=emit_gate_amax,
                )
            else:
                attn_bf16 = _dequant_coat_fp8_cpu(q_attn, s_attn, ctx.input_shape, ctx.coat_group_size)
                gate_bf16 = _dequant_coat_fp8_cpu(q_gate, s_gate, ctx.input_shape, ctx.coat_group_size)
                dattention, dgate = _cpu_backward(
                    _sigmoid_gate_eager, (attn_bf16, gate_bf16), grad, ctx.needs_input_grad[:2]
                )
                if emit_gate_amax and dgate is not None and dgate.dtype == torch.bfloat16:
                    dgate = dgate.contiguous()
                    attach_nvfp4_amax_bits(dgate, encode_nvfp4_amax_bits_ref(dgate))
            return dattention, dgate, None
        attention, gate = ctx.saved_tensors
        emit_gate_amax = bool(
            ctx.emit_gate_bwd_amax
            and ctx.needs_input_grad[1]
            and sm120_bwd_amax_fusion_enabled()
            and gate.dtype == torch.bfloat16
            and gate.numel() > 0
        )
        if grad.is_cuda:
            dattention, dgate = _launch_sigmoid_gate_backward(grad, attention, gate, emit_gate_amax=emit_gate_amax)
        else:
            dattention, dgate = _cpu_backward(_sigmoid_gate_eager, (attention, gate), grad, ctx.needs_input_grad[:2])
            if emit_gate_amax and dgate is not None and dgate.dtype == torch.bfloat16:
                dgate = dgate.contiguous()
                attach_nvfp4_amax_bits(dgate, encode_nvfp4_amax_bits_ref(dgate))
        return dattention, dgate, None


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        emit_bwd_amax: bool = False,
    ) -> torch.Tensor:
        gs = (
            _resolve_pair_coat_group_size(gate, up)
            if bool(ctx.next_functions) and any(ctx.needs_input_grad[:2])
            else None
        )
        if gs is not None and _POINTWISE_BLOCK % gs != 0:
            gs = None
        if gs is not None:
            if gate.is_cuda:
                out, packed_gate, packed_up = _launch_swiglu_pack_coat_fp8(gate, up, gs)
            else:
                out = _swiglu_eager(gate, up)
                packed_gate = _pack_coat_fp8_cpu(gate, gs)
                packed_up = _pack_coat_fp8_cpu(up, gs)
            record_active_coat_packed(gate, packed_gate)
            record_active_coat_packed(up, packed_up)
            ctx.save_for_backward(packed_gate.q_data, packed_gate.scales, packed_up.q_data, packed_up.scales)
            ctx.coat_group_size = gs
            ctx.input_shape = tuple(gate.shape)
        else:
            if gate.is_cuda:
                out, gate, up = _launch_swiglu(gate, up)
            else:
                out = _swiglu_eager(gate, up)
            ctx.save_for_backward(gate, up)
            ctx.coat_group_size = None
            ctx.input_shape = tuple(gate.shape)
        ctx.emit_bwd_amax = emit_bwd_amax
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        if ctx.coat_group_size is not None:
            q_gate, s_gate, q_up, s_up = ctx.saved_tensors
            emit_amax = bool(
                ctx.emit_bwd_amax
                and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
                and sm120_bwd_amax_fusion_enabled()
                and math.prod(ctx.input_shape) > 0
            )
            if grad.is_cuda:
                if emit_amax and grad.dtype == torch.bfloat16:
                    dgate, dup, _, dgate_amax_bits, dup_amax_bits = _launch_swiglu_backward_recompute_coat_fp8_amax(
                        grad, q_gate, s_gate, q_up, s_up, ctx.input_shape, ctx.coat_group_size, need_act=False
                    )
                    attach_nvfp4_amax_bits(dgate, dgate_amax_bits)
                    attach_nvfp4_amax_bits(dup, dup_amax_bits)
                else:
                    dgate, dup, _ = _launch_swiglu_backward_recompute_coat_fp8(
                        grad, q_gate, s_gate, q_up, s_up, ctx.input_shape, ctx.coat_group_size, need_act=False
                    )
            else:
                gate_bf16 = _dequant_coat_fp8_cpu(q_gate, s_gate, ctx.input_shape, ctx.coat_group_size)
                up_bf16 = _dequant_coat_fp8_cpu(q_up, s_up, ctx.input_shape, ctx.coat_group_size)
                dgate, dup = _cpu_backward(_swiglu_eager, (gate_bf16, up_bf16), grad, ctx.needs_input_grad[:2])
                if emit_amax:
                    if dgate is not None and dgate.dtype == torch.bfloat16:
                        dgate = dgate.contiguous()
                        attach_nvfp4_amax_bits(dgate, encode_nvfp4_amax_bits_ref(dgate))
                    if dup is not None and dup.dtype == torch.bfloat16:
                        dup = dup.contiguous()
                        attach_nvfp4_amax_bits(dup, encode_nvfp4_amax_bits_ref(dup))
            return dgate, dup, None
        gate, up = ctx.saved_tensors
        emit_amax = bool(
            ctx.emit_bwd_amax
            and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
            and sm120_bwd_amax_fusion_enabled()
            and gate.dtype == torch.bfloat16
            and up.dtype == torch.bfloat16
            and gate.numel() > 0
        )
        if grad.is_cuda:
            dgate, dup = _launch_swiglu_backward(grad, gate, up, emit_amax=emit_amax)
        else:
            dgate, dup = _cpu_backward(_swiglu_eager, (gate, up), grad, ctx.needs_input_grad[:2])
            if emit_amax:
                if dgate is not None and dgate.dtype == torch.bfloat16:
                    dgate = dgate.contiguous()
                    attach_nvfp4_amax_bits(dgate, encode_nvfp4_amax_bits_ref(dgate))
                if dup is not None and dup.dtype == torch.bfloat16:
                    dup = dup.contiguous()
                    attach_nvfp4_amax_bits(dup, encode_nvfp4_amax_bits_ref(dup))
        return dgate, dup, None


def centered_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    residual: torch.Tensor | None = None,
    emit_mxfp8: bool = False,
    emit_bwd_amax: bool = False,
) -> torch.Tensor:
    _pending_lazy_norm_local.entry = None
    try:
        out = _CenteredRMSNorm.apply(x, weight, eps, emit_mxfp8, emit_bwd_amax, residual)
        pending = getattr(_pending_lazy_norm_local, "entry", None)
    finally:
        _pending_lazy_norm_local.entry = None
    if pending is not None:
        packed_x, rstd, norm_weight = pending
        register_active_lazy_centered_norm(out, packed_x=packed_x, rstd=rstd, weight=norm_weight)
    return out


def centered_rms_norm_with_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    emit_mxfp8: bool = False,
    emit_bwd_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _pending_lazy_norm_local.entry = None
    try:
        out, residual_view = _CenteredRMSNormWithResidual.apply(x, weight, eps, emit_mxfp8, emit_bwd_amax)
        pending = getattr(_pending_lazy_norm_local, "entry", None)
    finally:
        _pending_lazy_norm_local.entry = None
    if pending is not None:
        packed_x, rstd, norm_weight = pending
        register_active_lazy_centered_norm(out, packed_x=packed_x, rstd=rstd, weight=norm_weight)
    return out, residual_view


def qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _QKNormRoPE.apply(query, key, cos, sin, scale, eps)


def sigmoid_gate(
    attention: torch.Tensor,
    gate: torch.Tensor,
    *,
    emit_gate_bwd_amax: bool = False,
) -> torch.Tensor:
    return _SigmoidGate.apply(attention, gate, emit_gate_bwd_amax)


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_bwd_recompute_kernel(
    grad_ptr,
    gate_ptr,
    up_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    n_elements,
    WRITE_ACT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < n_elements
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0)
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + cells, mask=in_cell, other=0.0)
    dtype = grad_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate)
    activated = (gate * sigmoid).to(dtype)
    if WRITE_ACT:
        act = (activated.to(tl.float32) * up.to(tl.float32)).to(dtype)
        tl.store(act_ptr + cells, act, mask=in_cell)
    dup = (grad.to(tl.float32) * activated.to(tl.float32)).to(dtype)
    tl.store(dup_ptr + cells, dup, mask=in_cell)
    grad_activated = (grad.to(tl.float32) * up.to(tl.float32)).to(dtype).to(tl.float32)
    dgate = grad_activated * sigmoid * (1.0 + gate * (1.0 - sigmoid))
    tl.store(dgate_ptr + cells, dgate, mask=in_cell)


def _launch_swiglu_backward_recompute(
    grad: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, *, need_act: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    grad = grad.contiguous()
    dgate = torch.empty_like(gate)
    dup = torch.empty_like(up)
    act = torch.empty_like(gate) if need_act else None
    n_elements = gate.numel()
    _swiglu_bwd_recompute_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](
        grad,
        gate,
        up,
        dgate,
        dup,
        act if act is not None else dgate,
        n_elements,
        WRITE_ACT=need_act,
        BLOCK=_POINTWISE_BLOCK,
    )
    return dgate, dup, act


@triton.jit(do_not_specialize=["n_elements"])
def _swiglu_bwd_recompute_amax_kernel(
    grad_ptr,
    gate_ptr,
    up_ptr,
    dgate_ptr,
    dup_ptr,
    act_ptr,
    amax_pair_ptr,
    n_elements,
    WRITE_ACT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """SwiGLU backward+recompute with fused post-BF16 ordered-int32 global amax on ``dgate`` (0) and ``dup`` (1)."""
    cells = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_cell = cells < n_elements
    grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0)
    gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + cells, mask=in_cell, other=0.0)
    dtype = grad_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate)
    activated = (gate * sigmoid).to(dtype)
    if WRITE_ACT:
        act = (activated.to(tl.float32) * up.to(tl.float32)).to(dtype)
        tl.store(act_ptr + cells, act, mask=in_cell)
    dup = (grad.to(tl.float32) * activated.to(tl.float32)).to(dtype)
    tl.store(dup_ptr + cells, dup, mask=in_cell)
    dup_f32 = tl.where(in_cell, dup.to(tl.float32), 0.0)
    dup_nan = tl.sum((dup_f32 != dup_f32).to(tl.int32), axis=0) > 0
    dup_max = tl.max(tl.abs(dup_f32), axis=0)
    dup_bits = tl.where(dup_nan, 0x7FC00000, dup_max.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_pair_ptr + 1, dup_bits, sem="relaxed", scope="gpu")
    grad_activated = (grad.to(tl.float32) * up.to(tl.float32)).to(dtype).to(tl.float32)
    dgate_out = (grad_activated * sigmoid * (1.0 + gate * (1.0 - sigmoid))).to(dtype)
    tl.store(dgate_ptr + cells, dgate_out, mask=in_cell)
    dgate_f32 = tl.where(in_cell, dgate_out.to(tl.float32), 0.0)
    dgate_nan = tl.sum((dgate_f32 != dgate_f32).to(tl.int32), axis=0) > 0
    dgate_max = tl.max(tl.abs(dgate_f32), axis=0)
    dgate_bits = tl.where(dgate_nan, 0x7FC00000, dgate_max.to(tl.int32, bitcast=True))
    tl.atomic_max(amax_pair_ptr, dgate_bits, sem="relaxed", scope="gpu")


def _launch_swiglu_backward_recompute_amax(
    grad: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, *, need_act: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    grad = grad.contiguous()
    dgate = torch.empty_like(gate)
    dup = torch.empty_like(up)
    act = torch.empty_like(gate) if need_act else None
    amax_pair = torch.zeros((2,), dtype=torch.int32, device=gate.device)
    n_elements = gate.numel()
    if n_elements > 0:
        _swiglu_bwd_recompute_amax_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](
            grad,
            gate,
            up,
            dgate,
            dup,
            act if act is not None else dgate,
            amax_pair,
            n_elements,
            WRITE_ACT=need_act,
            BLOCK=_POINTWISE_BLOCK,
        )
    return dgate, dup, act, amax_pair[0:1], amax_pair[1:2]


def _swiglu_forward_2d(gate_2d: torch.Tensor, up_2d: torch.Tensor) -> torch.Tensor:
    if gate_2d.is_cuda:
        out, _, _ = _launch_swiglu(gate_2d, up_2d)
        return out
    return _swiglu_eager(gate_2d, up_2d)


def _swiglu_forward_pack_coat_fp8_2d(
    gate_2d: torch.Tensor, up_2d: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, PackedCoatActivation, PackedCoatActivation]:
    if gate_2d.is_cuda:
        return _launch_swiglu_pack_coat_fp8(gate_2d, up_2d, group_size)
    return (
        _swiglu_eager(gate_2d, up_2d),
        _pack_coat_fp8_cpu(gate_2d, group_size),
        _pack_coat_fp8_cpu(up_2d, group_size),
    )


def _swiglu_forward_coat_fp8_2d(
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    q_up: torch.Tensor,
    s_up: torch.Tensor,
    *,
    orig_shape: tuple[int, ...],
    group_size: int,
) -> torch.Tensor:
    if q_gate.is_cuda:
        return _launch_swiglu_forward_coat_fp8(q_gate, s_gate, q_up, s_up, orig_shape, group_size)
    _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "swiglu.gate")
    _validate_coat_fp8_storage(q_up, s_up, orig_shape, group_size, "swiglu.up")
    gate_bf16 = _dequant_coat_fp8_cpu(q_gate, s_gate, orig_shape, group_size)
    up_bf16 = _dequant_coat_fp8_cpu(q_up, s_up, orig_shape, group_size)
    return _swiglu_eager(gate_bf16, up_bf16)


def _swiglu_backward_recompute_2d(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    d_act_2d: torch.Tensor,
    *,
    need_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if gate_2d.is_cuda:
        return _launch_swiglu_backward_recompute(d_act_2d, gate_2d, up_2d, need_act=need_act)
    dgate, dup = _cpu_backward(_swiglu_eager, (gate_2d, up_2d), d_act_2d, (True, True))
    act = _swiglu_eager(gate_2d, up_2d) if need_act else None
    assert dgate is not None and dup is not None
    return dgate, dup, act


def _swiglu_backward_recompute_amax_2d(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    d_act_2d: torch.Tensor,
    *,
    need_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    if gate_2d.is_cuda:
        return _launch_swiglu_backward_recompute_amax(d_act_2d, gate_2d, up_2d, need_act=need_act)
    dgate, dup = _cpu_backward(_swiglu_eager, (gate_2d, up_2d), d_act_2d, (True, True))
    act = _swiglu_eager(gate_2d, up_2d) if need_act else None
    assert dgate is not None and dup is not None
    dgate = dgate.contiguous()
    dup = dup.contiguous()
    return dgate, dup, act, encode_nvfp4_amax_bits_ref(dgate), encode_nvfp4_amax_bits_ref(dup)


def _swiglu_backward_recompute_coat_fp8_2d(
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    q_up: torch.Tensor,
    s_up: torch.Tensor,
    d_act_2d: torch.Tensor,
    *,
    orig_shape: tuple[int, ...],
    group_size: int,
    need_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if q_gate.is_cuda:
        return _launch_swiglu_backward_recompute_coat_fp8(
            d_act_2d, q_gate, s_gate, q_up, s_up, orig_shape, group_size, need_act=need_act
        )
    _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "swiglu.gate")
    _validate_coat_fp8_storage(q_up, s_up, orig_shape, group_size, "swiglu.up")
    gate_bf16 = _dequant_coat_fp8_cpu(q_gate, s_gate, orig_shape, group_size)
    up_bf16 = _dequant_coat_fp8_cpu(q_up, s_up, orig_shape, group_size)
    dgate, dup = _cpu_backward(_swiglu_eager, (gate_bf16, up_bf16), d_act_2d, (True, True))
    act = _swiglu_eager(gate_bf16, up_bf16) if need_act else None
    assert dgate is not None and dup is not None
    return dgate, dup, act


def _swiglu_backward_recompute_coat_fp8_amax_2d(
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    q_up: torch.Tensor,
    s_up: torch.Tensor,
    d_act_2d: torch.Tensor,
    *,
    orig_shape: tuple[int, ...],
    group_size: int,
    need_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    if q_gate.is_cuda:
        return _launch_swiglu_backward_recompute_coat_fp8_amax(
            d_act_2d, q_gate, s_gate, q_up, s_up, orig_shape, group_size, need_act=need_act
        )
    _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "swiglu.gate")
    _validate_coat_fp8_storage(q_up, s_up, orig_shape, group_size, "swiglu.up")
    gate_bf16 = _dequant_coat_fp8_cpu(q_gate, s_gate, orig_shape, group_size)
    up_bf16 = _dequant_coat_fp8_cpu(q_up, s_up, orig_shape, group_size)
    dgate, dup = _cpu_backward(_swiglu_eager, (gate_bf16, up_bf16), d_act_2d, (True, True))
    act = _swiglu_eager(gate_bf16, up_bf16) if need_act else None
    assert dgate is not None and dup is not None
    dgate = dgate.contiguous()
    dup = dup.contiguous()
    return dgate, dup, act, encode_nvfp4_amax_bits_ref(dgate), encode_nvfp4_amax_bits_ref(dup)


def _as_contiguous_2d(x: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1]
    rows = x.numel() // width if width > 0 else 0
    return x.contiguous().view(rows, width)


def _cast_down_weight(down_weight: torch.Tensor, base_dtype: torch.dtype) -> torch.Tensor:
    if down_weight.dtype == base_dtype:
        return down_weight
    casted = down_weight.to(base_dtype)
    proj_names = get_sm120_weight_proj_names(down_weight)
    if proj_names:
        register_sm120_weight_proj_names(casted, proj_names)
    if is_sm120_w6a8_fwd_weight(down_weight):
        register_sm120_w6a8_fwd_weight(casted)
    return casted


def _swiglu_backward_recompute_4096_2d(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    d_act_2d: torch.Tensor,
    *,
    need_act: bool,
    dropout_p: float = 0.0,
    seed_snap: torch.Tensor | None = None,
    act_dtype: torch.dtype | None = None,
    emit_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    out_act_dtype = act_dtype if act_dtype is not None else gate_2d.dtype
    if gate_2d.is_cuda:
        return _launch_swiglu_backward_recompute_4096(
            d_act_2d,
            gate_2d,
            up_2d,
            need_act=need_act,
            dropout_p=dropout_p,
            seed_snap=seed_snap,
            act_dtype=out_act_dtype,
            emit_amax=emit_amax,
        )
    dgate, dup = _cpu_backward(_swiglu_eager, (gate_2d, up_2d), d_act_2d, (True, True))
    act = _swiglu_eager(gate_2d, up_2d) if need_act else None
    if act is not None:
        if dropout_p > 0.0 and seed_snap is not None:
            act = _apply_cpu_philox_dropout_2d(act, dropout_p, seed_snap, out_act_dtype)
        elif act.dtype != out_act_dtype:
            act = act.to(out_act_dtype)
    assert dgate is not None and dup is not None
    if emit_amax:
        dgate = dgate.contiguous()
        dup = dup.contiguous()
        return dgate, dup, act, encode_nvfp4_amax_bits_ref(dgate), encode_nvfp4_amax_bits_ref(dup)
    return dgate, dup, act, None, None


def _swiglu_backward_recompute_coat_fp8_4096_2d(
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    q_up: torch.Tensor,
    s_up: torch.Tensor,
    d_act_2d: torch.Tensor,
    *,
    orig_shape: tuple[int, ...],
    group_size: int,
    need_act: bool,
    dropout_p: float = 0.0,
    seed_snap: torch.Tensor | None = None,
    act_dtype: torch.dtype | None = None,
    emit_amax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    out_act_dtype = act_dtype if act_dtype is not None else torch.bfloat16
    if q_gate.is_cuda:
        return _launch_swiglu_backward_recompute_coat_fp8_4096(
            d_act_2d,
            q_gate,
            s_gate,
            q_up,
            s_up,
            orig_shape,
            group_size,
            need_act=need_act,
            dropout_p=dropout_p,
            seed_snap=seed_snap,
            act_dtype=out_act_dtype,
            emit_amax=emit_amax,
        )
    _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "swiglu.gate")
    _validate_coat_fp8_storage(q_up, s_up, orig_shape, group_size, "swiglu.up")
    gate_bf16 = _dequant_coat_fp8_cpu(q_gate, s_gate, orig_shape, group_size)
    up_bf16 = _dequant_coat_fp8_cpu(q_up, s_up, orig_shape, group_size)
    dgate, dup = _cpu_backward(_swiglu_eager, (gate_bf16, up_bf16), d_act_2d, (True, True))
    act = _swiglu_eager(gate_bf16, up_bf16) if need_act else None
    if act is not None:
        if dropout_p > 0.0 and seed_snap is not None:
            act = _apply_cpu_philox_dropout_2d(act, dropout_p, seed_snap, out_act_dtype)
        elif act.dtype != out_act_dtype:
            act = act.to(out_act_dtype)
    assert dgate is not None and dup is not None
    if emit_amax:
        dgate = dgate.contiguous()
        dup = dup.contiguous()
        return dgate, dup, act, encode_nvfp4_amax_bits_ref(dgate), encode_nvfp4_amax_bits_ref(dup)
    return dgate, dup, act, None, None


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
    base_dtype: torch.dtype
    lora_dtype: torch.dtype
    leading_shape: tuple[int, ...]
    allow_sm120_base: bool = True
    act_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None
    cast_down_weight: torch.Tensor | None = None
    cast_down_bias: torch.Tensor | None = None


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
    dropout_p: float,
    *,
    leading_shape: tuple[int, ...],
    grad_active: bool,
    allow_sm120_base: bool = True,
    coat_group_size: int | None = None,
) -> tuple[
    _DownProjOutputPlan,
    torch.Tensor | None,
    torch.Tensor | None,
    bool,
    torch.dtype,
    torch.dtype,
    PackedCoatActivation | None,
    PackedCoatActivation | None,
]:
    autocast_enabled = torch.is_autocast_enabled(gate_2d.device.type)
    autocast_dtype = torch.get_autocast_dtype(gate_2d.device.type) if autocast_enabled else None
    base_dtype = autocast_dtype if autocast_enabled else down_weight.dtype
    base_is_frozen = not down_weight.requires_grad and (down_bias is None or not down_bias.requires_grad)
    m_rows, n_dim = int(gate_2d.shape[0]), int(gate_2d.shape[1])

    def _resolve_mxfp8_base() -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if not (base_is_frozen and allow_sm120_base and base_dtype == torch.bfloat16 and not gate_2d.is_inference()):
            return None
        w_base = _cast_down_weight(down_weight, base_dtype)
        b_base = (
            None if down_bias is None else (down_bias if down_bias.dtype == base_dtype else down_bias.to(base_dtype))
        )
        if not is_sm120_mxfp8_fwd_ready(gate_2d.device, base_dtype, m_rows, n_dim, w_base, b_base):
            return None
        return w_base, b_base

    if lora_a_weight is None or lora_b_weight is None:
        if coat_group_size is not None:
            # Direct COAT only activates outside non-reentrant checkpointing; keep the lower-register COAT-pack
            # forward kernel here while backward still uses the 4096-element COAT recompute kernel.
            act, packed_gate, packed_up = _swiglu_forward_pack_coat_fp8_2d(gate_2d, up_2d, coat_group_size)
            act_base = act if act.dtype == base_dtype else act.to(base_dtype)
            plan = _DownProjOutputPlan(
                act=act_base,
                gate_2d=None,
                up_2d=None,
                down_weight=down_weight,
                down_bias=down_bias,
                h=None,
                lora_b_weight=None,
                lora_b_bias=None,
                scaling=scaling,
                base_dtype=base_dtype,
                lora_dtype=base_dtype,
                leading_shape=leading_shape,
                allow_sm120_base=allow_sm120_base,
            )
            return plan, None, None, False, base_dtype, base_dtype, packed_gate, packed_up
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
            base_dtype=base_dtype,
            lora_dtype=base_dtype,
            leading_shape=leading_shape,
            allow_sm120_base=allow_sm120_base,
        )
        return plan, None, None, False, base_dtype, base_dtype, None, None

    lora_dtype = autocast_dtype if autocast_enabled else lora_a_weight.dtype
    w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
    use_philox_dropout = dropout_p > 0.0
    can_fuse_midpass = (
        coat_group_size is None
        and muse_mlp_midpass_fusion_enabled()
        and gate_2d.dtype == torch.bfloat16
        and up_2d.dtype == torch.bfloat16
        and base_dtype == torch.bfloat16
        and lora_dtype in _SUPPORTED_DTYPES
        and (not use_philox_dropout or n_dim % _MIDPASS_BLOCK_N == 0)
    )
    if can_fuse_midpass:
        mxfp8_base = _resolve_mxfp8_base()
        seed_src, advance_counter, scope_slot = resolve_lora_dropout_seed(
            gate_2d.device, use_dropout=use_philox_dropout, grad_enabled=grad_active
        )
        fwd_fn = _launch_swiglu_midpass_fwd if gate_2d.is_cuda else _swiglu_midpass_fwd_cpu
        act_bf16, act_drop, act_mxfp8, packed_gate, packed_up, seed_snap = fwd_fn(
            gate_2d,
            up_2d,
            coat_group_size=coat_group_size,
            emit_mxfp8=mxfp8_base is not None,
            need_act_drop=True,
            lora_dtype=lora_dtype,
            dropout_p=dropout_p,
            seed_source=seed_src,
            save_seed_snap=advance_counter,
        )
        if scope_slot is not None:
            scope_slot["seed_snap"] = seed_snap
        assert act_drop is not None
        h = torch.mm(act_drop, w_a.t())
        if advance_counter:
            assert seed_src is not None
            seed_src.add_(1)
        plan = _DownProjOutputPlan(
            act=act_bf16,
            gate_2d=None,
            up_2d=None,
            down_weight=down_weight,
            down_bias=down_bias,
            h=h,
            lora_b_weight=lora_b_weight,
            lora_b_bias=lora_b_bias,
            scaling=scaling,
            base_dtype=base_dtype,
            lora_dtype=lora_dtype,
            leading_shape=leading_shape,
            allow_sm120_base=allow_sm120_base,
            act_mxfp8=act_mxfp8,
            cast_down_weight=mxfp8_base[0] if mxfp8_base is not None else None,
            cast_down_bias=mxfp8_base[1] if mxfp8_base is not None else None,
        )
        return plan, h, seed_snap, use_philox_dropout, base_dtype, lora_dtype, packed_gate, packed_up

    packed_gate: PackedCoatActivation | None = None
    packed_up: PackedCoatActivation | None = None
    if coat_group_size is not None:
        act, packed_gate, packed_up = _swiglu_forward_pack_coat_fp8_2d(gate_2d, up_2d, coat_group_size)
    else:
        act = _swiglu_forward_2d(gate_2d, up_2d)
    act_base = act if act.dtype == base_dtype else act.to(base_dtype)
    # Match stock PEFT: cast the activated tensor directly into lora_dtype rather than rounding through base_dtype.
    act_lora = act_base if base_dtype == lora_dtype else (act if act.dtype == lora_dtype else act.to(lora_dtype))
    seed_snap: torch.Tensor | None = None
    if use_philox_dropout:
        h, seed_snap = philox_dropout_lora_a_fwd(
            act_lora,
            w_a,
            dropout_p,
            lora_dtype=lora_dtype,
            grad_enabled=grad_active,
        )
    else:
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
        base_dtype=base_dtype,
        lora_dtype=lora_dtype,
        leading_shape=leading_shape,
        allow_sm120_base=allow_sm120_base,
    )
    return plan, h, seed_snap, use_philox_dropout, base_dtype, lora_dtype, packed_gate, packed_up


def _down_proj_compute_output(plan: _DownProjOutputPlan) -> torch.Tensor:
    w_base = (
        plan.cast_down_weight
        if plan.cast_down_weight is not None
        else _cast_down_weight(plan.down_weight, plan.base_dtype)
    )
    b_base = (
        plan.cast_down_bias
        if plan.cast_down_weight is not None
        else (
            None
            if plan.down_bias is None
            else (plan.down_bias if plan.down_bias.dtype == plan.base_dtype else plan.down_bias.to(plan.base_dtype))
        )
    )
    base_is_frozen = not plan.down_weight.requires_grad and (
        plan.down_bias is None or not plan.down_bias.requires_grad
    )
    if plan.act_mxfp8 is not None and base_is_frozen and plan.allow_sm120_base:
        q_act, sf_act = plan.act_mxfp8
        out = sm120_dense_linear_fwd_prequantized(q_act, sf_act, w_base, b_base, out_dtype=plan.base_dtype)
    elif (
        plan.act is None
        and plan.gate_2d is not None
        and plan.up_2d is not None
        and muse_mlp_midpass_fusion_enabled()
        and base_is_frozen
        and plan.allow_sm120_base
        and plan.base_dtype == torch.bfloat16
        and plan.gate_2d.dtype == torch.bfloat16
        and plan.up_2d.dtype == torch.bfloat16
        and not plan.gate_2d.is_inference()
        and is_sm120_mxfp8_fwd_ready(
            plan.gate_2d.device,
            plan.base_dtype,
            int(plan.gate_2d.shape[0]),
            int(plan.gate_2d.shape[1]),
            w_base,
            b_base,
        )
    ):
        fwd_fn = _launch_swiglu_midpass_fwd if plan.gate_2d.is_cuda else _swiglu_midpass_fwd_cpu
        _, _, act_mxfp8, _, _, _ = fwd_fn(
            plan.gate_2d,
            plan.up_2d,
            coat_group_size=None,
            emit_mxfp8=True,
            need_act_drop=False,
            lora_dtype=plan.base_dtype,
            dropout_p=0.0,
            seed_source=None,
            save_seed_snap=False,
        )
        assert act_mxfp8 is not None
        out = sm120_dense_linear_fwd_prequantized(
            act_mxfp8[0], act_mxfp8[1], w_base, b_base, out_dtype=plan.base_dtype
        )
    else:
        if plan.act is not None:
            act = plan.act
        else:
            assert plan.gate_2d is not None and plan.up_2d is not None
            act = _swiglu_forward_2d(plan.gate_2d, plan.up_2d)
        act_base = act if act.dtype == plan.base_dtype else act.to(plan.base_dtype)
        if base_is_frozen and plan.allow_sm120_base:
            out = sm120_dense_linear_fwd(act_base, w_base, b_base)
        elif w_base.device != act_base.device:
            out = temporary_offloaded_linear(act_base, w_base, b_base)
        else:
            out = F.linear(act_base, w_base, b_base)
    out_features = int(plan.down_weight.shape[0])
    if plan.h is None or plan.lora_b_weight is None:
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
    """Zero-save output contraction paired with :class:`_FusedSwiGLUDownProjFunction` so non-reentrant activation
    checkpointing halts before dead final ``down_proj`` GEMMs during backward replay."""

    @staticmethod
    def forward(ctx, anchor: torch.Tensor, plan: _DownProjOutputPlan) -> torch.Tensor:
        del ctx, anchor
        return _down_proj_compute_output(plan)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        del ctx
        return grad_out, None


class _FusedSwiGLUDownProjFunction(torch.autograd.Function):
    """Fused ``down_proj(silu(gate) * up)`` (plain linear or vanilla LoRA with optional Philox dropout) that drops
    the ``[N, I]`` activated tensor immediately after forward and recomputes it inside SwiGLU backward only when
    ``down_proj`` or ``lora_A`` needs a weight gradient."""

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
        allow_sm120_base: bool = True,
        emit_bwd_amax: bool = False,
    ) -> torch.Tensor:
        leading_shape = gate.shape[:-1]
        gate_2d = _as_contiguous_2d(gate)
        up_2d = _as_contiguous_2d(up)
        gate_up_needs_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        coat_gs = (
            _resolve_pair_coat_group_size(gate_2d, up_2d, is_activation=gate_up_needs_grad)
            if bool(ctx.next_functions) and any(ctx.needs_input_grad)
            else None
        )
        if coat_gs is not None and _POINTWISE_BLOCK % coat_gs != 0:
            coat_gs = None
        base_is_frozen = not down_weight.requires_grad and (down_bias is None or not down_bias.requires_grad)
        plan, h, seed_snap, use_philox_dropout, base_dtype, lora_dtype, packed_gate, packed_up = (
            _down_proj_prepare_forward(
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
                grad_active=bool(ctx.next_functions),
                allow_sm120_base=allow_sm120_base,
                coat_group_size=coat_gs,
            )
        )
        has_lora = lora_a_weight is not None and lora_b_weight is not None
        # Keep frozen down_weight outside saved_tensors_hooks so COAT bypass detach() preserves id(weight) for SM120.
        saved_down = None if base_is_frozen else down_weight
        if packed_gate is not None and packed_up is not None:
            record_active_coat_packed(gate_2d, packed_gate)
            record_active_coat_packed(up_2d, packed_up)
            if has_lora:
                ctx.save_for_backward(
                    packed_gate.q_data,
                    packed_gate.scales,
                    packed_up.q_data,
                    packed_up.scales,
                    saved_down,
                    h,
                    lora_a_weight,
                    lora_b_weight,
                    seed_snap,
                )
            else:
                ctx.save_for_backward(
                    packed_gate.q_data,
                    packed_gate.scales,
                    packed_up.q_data,
                    packed_up.scales,
                    saved_down,
                )
            ctx.coat_group_size = packed_gate.group_size
        else:
            if has_lora:
                ctx.save_for_backward(gate_2d, up_2d, saved_down, h, lora_a_weight, lora_b_weight, seed_snap)
            else:
                ctx.save_for_backward(gate_2d, up_2d, saved_down)
            ctx.coat_group_size = None
        ctx.gate_2d_shape = tuple(gate_2d.shape)
        ctx.gate_dtype = gate_2d.dtype
        ctx.frozen_down_weight = down_weight if base_is_frozen else None
        ctx.has_lora = has_lora
        ctx.base_is_frozen = base_is_frozen
        ctx.allow_sm120_base = allow_sm120_base
        ctx.emit_bwd_amax = emit_bwd_amax
        ctx.leading_shape = leading_shape
        ctx.base_dtype = base_dtype
        ctx.lora_dtype = lora_dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.use_philox_dropout = use_philox_dropout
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
        coat_group_size: int | None = ctx.coat_group_size
        if coat_group_size is not None:
            if ctx.has_lora:
                q_gate, s_gate, q_up, s_up, saved_down, h, lora_a_weight, lora_b_weight, seed_snap = ctx.saved_tensors
            else:
                q_gate, s_gate, q_up, s_up, saved_down = ctx.saved_tensors
                h = lora_a_weight = lora_b_weight = seed_snap = None
            gate_2d = up_2d = None
        else:
            if ctx.has_lora:
                gate_2d, up_2d, saved_down, h, lora_a_weight, lora_b_weight, seed_snap = ctx.saved_tensors
            else:
                gate_2d, up_2d, saved_down = ctx.saved_tensors
                h = lora_a_weight = lora_b_weight = seed_snap = None
            q_gate = s_gate = q_up = s_up = None
        down_weight = ctx.frozen_down_weight if ctx.frozen_down_weight is not None else saved_down
        need_gate, need_up, need_w_base, need_b_base, need_w_a, need_w_b, need_b_b, _, _, _, _, _ = (
            ctx.needs_input_grad
        )
        base_dtype = ctx.base_dtype
        lora_dtype = ctx.lora_dtype
        scaling = ctx.scaling

        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        g_base = grad_out_2d if grad_out_2d.dtype == base_dtype else grad_out_2d.to(base_dtype)
        need_dact = need_gate or need_up

        grad_h: torch.Tensor | None = None
        grad_w_b: torch.Tensor | None = None
        grad_b_b: torch.Tensor | None = None
        if ctx.has_lora:
            assert lora_a_weight is not None and lora_b_weight is not None
            g_lora = (
                g_base
                if base_dtype == lora_dtype
                else (grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype))
            )
            w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
            need_dh = need_dact or need_w_a
            need_db = bool(need_w_b and h is not None)
            if need_dh or need_db:
                assert ctx.lora_b_dtype is not None
                grad_h, grad_w_b = fused_lora_bwd_dy_dh_db(
                    g_lora,
                    h,
                    w_b,
                    scaling,
                    lora_dtype=lora_dtype,
                    lora_b_dtype=ctx.lora_b_dtype,
                    compute_dh=need_dh,
                    compute_db=need_db,
                )
            if ctx.lora_b_bias_dtype is not None and need_b_b:
                grad_b_b = g_lora.sum(dim=0)
                if scaling != 1.0:
                    grad_b_b = grad_b_b * scaling
                if grad_b_b.dtype != ctx.lora_b_bias_dtype:
                    grad_b_b = grad_b_b.to(ctx.lora_b_bias_dtype)

        d_act: torch.Tensor | None = None
        if need_dact:
            w_base = _cast_down_weight(down_weight, base_dtype)
            if ctx.base_is_frozen and ctx.allow_sm120_base:
                amax_bits = (
                    find_verified_nvfp4_amax_bits(grad_out, expected_dtype=base_dtype)
                    if grad_out_2d.dtype == base_dtype
                    else None
                )
                d_act = (
                    sm120_dense_linear_bwd_dx(g_base, w_base, amax_bits=amax_bits)
                    if amax_bits is not None
                    else sm120_dense_linear_bwd_dx(g_base, w_base)
                )
            elif w_base.device != g_base.device:
                w_tmp = w_base.detach().to(device=g_base.device, dtype=g_base.dtype, non_blocking=False)
                d_act = torch.mm(g_base, w_tmp)
                del w_tmp
            else:
                d_act = torch.mm(g_base, w_base)
            if ctx.has_lora and grad_h is not None:
                assert lora_a_weight is not None
                w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
                if base_dtype != lora_dtype and d_act.dtype != ctx.gate_dtype:
                    d_act = d_act.to(ctx.gate_dtype)
                if ctx.use_philox_dropout:
                    assert seed_snap is not None
                    d_act = philox_dropout_lora_bwd_dx_add(
                        d_act,
                        grad_h,
                        w_a,
                        ctx.dropout_p,
                        lora_dtype=lora_dtype,
                        seed_snap=seed_snap,
                    )
                elif d_act.dtype == lora_dtype:
                    d_act.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
                else:
                    d_act = d_act + torch.mm(grad_h, w_a).to(d_act.dtype)
            if d_act.dtype != ctx.gate_dtype:
                d_act = d_act.to(ctx.gate_dtype)

        need_act = need_w_base or need_w_a
        fuse_bwd_drop = bool(
            muse_mlp_midpass_fusion_enabled()
            and need_dact
            and need_w_a
            and not need_w_base
            and ctx.use_philox_dropout
            and seed_snap is not None
        )
        act_already_dropped = False
        if need_dact:
            assert d_act is not None
            emit_amax = bool(
                ctx.emit_bwd_amax
                and sm120_bwd_amax_fusion_enabled()
                and ctx.gate_dtype == torch.bfloat16
                and d_act.dtype == torch.bfloat16
                and math.prod(ctx.gate_2d_shape) > 0
            )
            use_4096_bwd = bool(muse_mlp_midpass_fusion_enabled() and (fuse_bwd_drop or emit_amax))
            if coat_group_size is not None:
                assert q_gate is not None and s_gate is not None and q_up is not None and s_up is not None
                if use_4096_bwd:
                    dgate_2d, dup_2d, act, dgate_amax_bits, dup_amax_bits = (
                        _swiglu_backward_recompute_coat_fp8_4096_2d(
                            q_gate,
                            s_gate,
                            q_up,
                            s_up,
                            d_act,
                            orig_shape=ctx.gate_2d_shape,
                            group_size=coat_group_size,
                            need_act=need_act,
                            dropout_p=ctx.dropout_p if fuse_bwd_drop else 0.0,
                            seed_snap=seed_snap if fuse_bwd_drop else None,
                            act_dtype=lora_dtype if fuse_bwd_drop else torch.bfloat16,
                            emit_amax=emit_amax,
                        )
                    )
                    act_already_dropped = fuse_bwd_drop
                elif emit_amax:
                    dgate_2d, dup_2d, act, dgate_amax_bits, dup_amax_bits = (
                        _swiglu_backward_recompute_coat_fp8_amax_2d(
                            q_gate,
                            s_gate,
                            q_up,
                            s_up,
                            d_act,
                            orig_shape=ctx.gate_2d_shape,
                            group_size=coat_group_size,
                            need_act=need_act,
                        )
                    )
                else:
                    dgate_2d, dup_2d, act = _swiglu_backward_recompute_coat_fp8_2d(
                        q_gate,
                        s_gate,
                        q_up,
                        s_up,
                        d_act,
                        orig_shape=ctx.gate_2d_shape,
                        group_size=coat_group_size,
                        need_act=need_act,
                    )
                    dgate_amax_bits = dup_amax_bits = None
            else:
                assert gate_2d is not None and up_2d is not None
                can_emit_amax = emit_amax and up_2d.dtype == torch.bfloat16
                if use_4096_bwd and (fuse_bwd_drop or can_emit_amax):
                    dgate_2d, dup_2d, act, dgate_amax_bits, dup_amax_bits = _swiglu_backward_recompute_4096_2d(
                        gate_2d,
                        up_2d,
                        d_act,
                        need_act=need_act,
                        dropout_p=ctx.dropout_p if fuse_bwd_drop else 0.0,
                        seed_snap=seed_snap if fuse_bwd_drop else None,
                        act_dtype=lora_dtype if fuse_bwd_drop else gate_2d.dtype,
                        emit_amax=can_emit_amax,
                    )
                    act_already_dropped = fuse_bwd_drop
                elif can_emit_amax:
                    dgate_2d, dup_2d, act, dgate_amax_bits, dup_amax_bits = _swiglu_backward_recompute_amax_2d(
                        gate_2d, up_2d, d_act, need_act=need_act
                    )
                else:
                    dgate_2d, dup_2d, act = _swiglu_backward_recompute_2d(gate_2d, up_2d, d_act, need_act=need_act)
                    dgate_amax_bits = dup_amax_bits = None
            grad_gate = dgate_2d.view(*ctx.leading_shape, ctx.gate_2d_shape[1]) if need_gate else None
            grad_up = dup_2d.view(*ctx.leading_shape, ctx.gate_2d_shape[1]) if need_up else None
            if grad_gate is not None and dgate_amax_bits is not None:
                attach_nvfp4_amax_bits(grad_gate, dgate_amax_bits)
            if grad_up is not None and dup_amax_bits is not None:
                attach_nvfp4_amax_bits(grad_up, dup_amax_bits)
        else:
            grad_gate = grad_up = None
            if need_act:
                if coat_group_size is not None:
                    assert q_gate is not None and s_gate is not None and q_up is not None and s_up is not None
                    act = _swiglu_forward_coat_fp8_2d(
                        q_gate, s_gate, q_up, s_up, orig_shape=ctx.gate_2d_shape, group_size=coat_group_size
                    )
                else:
                    assert gate_2d is not None and up_2d is not None
                    act = _swiglu_forward_2d(gate_2d, up_2d)
            else:
                act = None

        grad_w_base: torch.Tensor | None = None
        if need_w_base and act is not None:
            act_base = act if act.dtype == base_dtype else act.to(base_dtype)
            grad_w_base = torch.mm(g_base.t(), act_base)
            if grad_w_base.dtype != ctx.down_weight_dtype:
                grad_w_base = grad_w_base.to(ctx.down_weight_dtype)

        grad_b_base: torch.Tensor | None = None
        if ctx.down_bias_dtype is not None and need_b_base:
            grad_b_base = g_base.sum(dim=0)
            if grad_b_base.dtype != ctx.down_bias_dtype:
                grad_b_base = grad_b_base.to(ctx.down_bias_dtype)

        grad_w_a: torch.Tensor | None = None
        if need_w_a and grad_h is not None and act is not None and ctx.lora_a_dtype is not None:
            act_lora = act if act.dtype == lora_dtype else act.to(lora_dtype)
            if ctx.use_philox_dropout and not act_already_dropped:
                assert seed_snap is not None
                grad_w_a = philox_dropout_lora_bwd_da(
                    grad_h,
                    act_lora,
                    ctx.dropout_p,
                    lora_dtype=lora_dtype,
                    lora_a_dtype=ctx.lora_a_dtype,
                    seed_snap=seed_snap,
                )
            else:
                g_h = grad_h if grad_h.dtype == lora_dtype else grad_h.to(lora_dtype)
                grad_w_a = torch.mm(g_h.t(), act_lora)
                if grad_w_a.dtype != ctx.lora_a_dtype:
                    grad_w_a = grad_w_a.to(ctx.lora_a_dtype)

        return grad_gate, grad_up, grad_w_base, grad_b_base, grad_w_a, grad_w_b, grad_b_b, None, None, None, None, None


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
    *,
    allow_sm120_base: bool = True,
    emit_bwd_amax: bool = False,
) -> torch.Tensor:
    """Fused ``down_proj(silu(gate) * up)`` (plain linear or vanilla LoRA with optional Philox dropout) that drops
    the activated intermediate in forward and splits the final output contraction across a zero-save boundary when
    ``HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE=1``."""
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
            allow_sm120_base,
            emit_bwd_amax,
        )
        return _FusedDownProjOutputFunction.apply(anchor, output_plan_out.pop())
    return _FusedSwiGLUDownProjFunction.apply(
        gate,
        up,
        down_weight,
        down_bias,
        lora_a_weight,
        lora_b_weight,
        lora_b_bias,
        scaling,
        dropout_p,
        None,
        allow_sm120_base,
        emit_bwd_amax,
    )


def swiglu(gate: torch.Tensor, up: torch.Tensor, *, emit_bwd_amax: bool = False) -> torch.Tensor:
    return _SwiGLU.apply(gate, up, emit_bwd_amax)


@triton.jit
def _sigmoid_gate_oproj_chunk(
    attention_ptr,
    gate_ptr,
    out_ptr,
    drop_ptr,
    q_attn_ptr,
    s_attn_ptr,
    q_gate_ptr,
    s_gate_ptr,
    q_out_ptr,
    sf_out_ptr,
    m_offs,
    m_mask,
    cols,
    k_i64,
    rk_i64,
    groups_per_row_i64,
    rm_idx,
    r4,
    r32_offs,
    chunk_idx,
    rk_idx,
    k_half,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SAVE_COAT: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    WRITE_UNMODIFIED_DROP: tl.constexpr,
    EMIT_MXFP8: tl.constexpr,
):
    """Process one ``(BLOCK_M, 64)`` slice of fused attention sigmoid-gate + ``o_proj`` MXFP8 quantization."""
    elem_offs = m_offs[:, None] * k_i64 + cols[None, :]
    elem_mask = m_mask[:, None] & (cols[None, :] < k_i64)
    dtype = attention_ptr.dtype.element_ty

    gate_f = tl.load(gate_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
    if SAVE_COAT:
        _coat_pack_chunk_f32(
            gate_f,
            q_gate_ptr,
            s_gate_ptr,
            elem_offs,
            elem_mask,
            m_offs,
            m_mask,
            chunk_idx,
            groups_per_row_i64,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
        )
    sigmoid = tl.sigmoid(gate_f).to(dtype)

    attn_f = tl.load(attention_ptr + elem_offs, mask=elem_mask, other=0.0).to(tl.float32)
    if SAVE_COAT:
        _coat_pack_chunk_f32(
            attn_f,
            q_attn_ptr,
            s_attn_ptr,
            elem_offs,
            elem_mask,
            m_offs,
            m_mask,
            chunk_idx,
            groups_per_row_i64,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
        )
    out_val = (attn_f * sigmoid.to(tl.float32)).to(dtype)
    if WRITE_OUT:
        tl.store(out_ptr + elem_offs, out_val, mask=elem_mask)
    if WRITE_UNMODIFIED_DROP:
        tl.store(drop_ptr + elem_offs, out_val.to(drop_ptr.dtype.element_ty), mask=elem_mask)
    if EMIT_MXFP8:
        _mxfp8_quant_chunk_bf16(
            out_val,
            q_out_ptr,
            sf_out_ptr,
            elem_offs,
            elem_mask,
            m_mask,
            rm_idx,
            r4,
            r32_offs,
            rk_idx,
            k_half,
            rk_i64,
            BLOCK_M=BLOCK_M,
        )
    return out_val


@triton.jit(do_not_specialize=["M", "K", "RK", "groups_per_row", "drop_p", "drop_ik"])
def _sigmoid_gate_fwd_oproj_kernel(
    attention_ptr,
    gate_ptr,
    out_ptr,
    drop_ptr,
    q_attn_ptr,
    s_attn_ptr,
    q_gate_ptr,
    s_gate_ptr,
    q_out_ptr,
    sf_out_ptr,
    seed_src_ptr,
    seed_snap_ptr,
    M,
    K,
    RK,
    groups_per_row,
    drop_p,
    drop_ik,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SAVE_COAT: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    WRITE_UNMODIFIED_DROP: tl.constexpr,
    EMIT_MXFP8: tl.constexpr,
    USE_DROPOUT: tl.constexpr,
    SAVE_SEED_SNAP: tl.constexpr,
):
    """Elementwise 256-column (4 x 64) attention sigmoid-gate + ``o_proj`` MXFP8 quantization + full 4-lane
    Philox4x32-7 dropout kernel."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    m_i64 = M.to(tl.int64)
    rk_i64 = RK.to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
    row_base = pid_m * BLOCK_M
    rm_idx = row_base // 128
    row_in_128 = row_base % 128
    r4 = row_in_128 // 32
    r32_offs = (row_in_128 % 32) + offs_m

    if row_base >= m_i64:
        if EMIT_MXFP8:
            _zero_mxfp8_sf_256_tile(sf_out_ptr, rm_idx, r4, r32_offs, pid_k, rk_i64, BLOCK_M=BLOCK_M)
    else:
        k_i64 = K.to(tl.int64)
        groups_per_row_i64 = groups_per_row.to(tl.int64)
        m_offs = row_base + offs_m
        m_mask = m_offs < m_i64
        c_offs = tl.arange(0, 64).to(tl.int64)
        col_base = pid_k * 256
        chunk_base = pid_k * 4
        rk0 = pid_k * 2
        rk1 = rk0 + 1

        out0 = _sigmoid_gate_oproj_chunk(
            attention_ptr,
            gate_ptr,
            out_ptr,
            drop_ptr,
            q_attn_ptr,
            s_attn_ptr,
            q_gate_ptr,
            s_gate_ptr,
            q_out_ptr,
            sf_out_ptr,
            m_offs,
            m_mask,
            col_base + c_offs,
            k_i64,
            rk_i64,
            groups_per_row_i64,
            rm_idx,
            r4,
            r32_offs,
            chunk_base,
            rk0,
            0,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
            SAVE_COAT=SAVE_COAT,
            WRITE_OUT=WRITE_OUT,
            WRITE_UNMODIFIED_DROP=WRITE_UNMODIFIED_DROP,
            EMIT_MXFP8=EMIT_MXFP8,
        )
        out1 = _sigmoid_gate_oproj_chunk(
            attention_ptr,
            gate_ptr,
            out_ptr,
            drop_ptr,
            q_attn_ptr,
            s_attn_ptr,
            q_gate_ptr,
            s_gate_ptr,
            q_out_ptr,
            sf_out_ptr,
            m_offs,
            m_mask,
            col_base + 64 + c_offs,
            k_i64,
            rk_i64,
            groups_per_row_i64,
            rm_idx,
            r4,
            r32_offs,
            chunk_base + 1,
            rk0,
            2,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
            SAVE_COAT=SAVE_COAT,
            WRITE_OUT=WRITE_OUT,
            WRITE_UNMODIFIED_DROP=WRITE_UNMODIFIED_DROP,
            EMIT_MXFP8=EMIT_MXFP8,
        )
        out2 = _sigmoid_gate_oproj_chunk(
            attention_ptr,
            gate_ptr,
            out_ptr,
            drop_ptr,
            q_attn_ptr,
            s_attn_ptr,
            q_gate_ptr,
            s_gate_ptr,
            q_out_ptr,
            sf_out_ptr,
            m_offs,
            m_mask,
            col_base + 128 + c_offs,
            k_i64,
            rk_i64,
            groups_per_row_i64,
            rm_idx,
            r4,
            r32_offs,
            chunk_base + 2,
            rk1,
            0,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
            SAVE_COAT=SAVE_COAT,
            WRITE_OUT=WRITE_OUT,
            WRITE_UNMODIFIED_DROP=WRITE_UNMODIFIED_DROP,
            EMIT_MXFP8=EMIT_MXFP8,
        )
        out3 = _sigmoid_gate_oproj_chunk(
            attention_ptr,
            gate_ptr,
            out_ptr,
            drop_ptr,
            q_attn_ptr,
            s_attn_ptr,
            q_gate_ptr,
            s_gate_ptr,
            q_out_ptr,
            sf_out_ptr,
            m_offs,
            m_mask,
            col_base + 192 + c_offs,
            k_i64,
            rk_i64,
            groups_per_row_i64,
            rm_idx,
            r4,
            r32_offs,
            chunk_base + 3,
            rk1,
            2,
            BLOCK_M=BLOCK_M,
            GROUP_SIZE=GROUP_SIZE,
            SAVE_COAT=SAVE_COAT,
            WRITE_OUT=WRITE_OUT,
            WRITE_UNMODIFIED_DROP=WRITE_UNMODIFIED_DROP,
            EMIT_MXFP8=EMIT_MXFP8,
        )

        if USE_DROPOUT:
            base_seed = tl.load(seed_src_ptr).to(tl.int32)
            if SAVE_SEED_SNAP:  # noqa: SIM102
                if pid_m == 0 and pid_k == 0:
                    tl.store(seed_snap_ptr, base_seed)
            k_groups = k_i64 // 256
            q_id = (m_offs[:, None] * k_groups + pid_k) * 64 + c_offs[None, :]
            k0, k1, k2, k3 = philox_dropout_keep4x(base_seed, q_id, drop_p)
            drop_ty = drop_ptr.dtype.element_ty
            row_col_base = m_offs[:, None] * k_i64 + col_base
            m_mask_2d = m_mask[:, None]
            tl.store(
                drop_ptr + row_col_base + c_offs[None, :],
                tl.where(k0, out0.to(drop_ty).to(tl.float32) * drop_ik, 0.0).to(drop_ty),
                mask=m_mask_2d,
            )
            tl.store(
                drop_ptr + row_col_base + 64 + c_offs[None, :],
                tl.where(k1, out1.to(drop_ty).to(tl.float32) * drop_ik, 0.0).to(drop_ty),
                mask=m_mask_2d,
            )
            tl.store(
                drop_ptr + row_col_base + 128 + c_offs[None, :],
                tl.where(k2, out2.to(drop_ty).to(tl.float32) * drop_ik, 0.0).to(drop_ty),
                mask=m_mask_2d,
            )
            tl.store(
                drop_ptr + row_col_base + 192 + c_offs[None, :],
                tl.where(k3, out3.to(drop_ty).to(tl.float32) * drop_ik, 0.0).to(drop_ty),
                mask=m_mask_2d,
            )


@triton.jit(do_not_specialize=["n_groups"])
def _sigmoid_gate_fwd_coat_fp8_kernel(
    q_attn_ptr,
    s_attn_ptr,
    q_gate_ptr,
    s_gate_ptr,
    out_ptr,
    n_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    g_mask = g_offs < n_groups
    e_offs = g_offs[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = g_mask[:, None]

    qa = tl.load(q_attn_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    sa = tl.load(s_attn_ptr + g_offs, mask=g_mask, other=0.0)
    attention = (qa * sa[:, None]).to(tl.bfloat16)

    qg = tl.load(q_gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
    sg = tl.load(s_gate_ptr + g_offs, mask=g_mask, other=0.0)
    gate = (qg * sg[:, None]).to(tl.bfloat16).to(tl.float32)

    dtype = out_ptr.dtype.element_ty
    sigmoid = tl.sigmoid(gate).to(dtype)
    output = (attention.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
    tl.store(out_ptr + e_offs, output, mask=mask)


@triton.jit(do_not_specialize=["n_groups", "drop_p", "drop_ik"])
def _sigmoid_gate_bwd_recompute_coat_fp8_4096_kernel(
    grad_ptr,
    q_attn_ptr,
    s_attn_ptr,
    q_gate_ptr,
    s_gate_ptr,
    dattention_ptr,
    dgate_ptr,
    out_recomp_ptr,
    dgate_amax_bits_ptr,
    seed_snap_ptr,
    n_groups,
    drop_p,
    drop_ik,
    WRITE_OUT: tl.constexpr,
    DROP_OUT: tl.constexpr,
    EMIT_AMAX: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
    SUB_TILES: tl.constexpr,
):
    """Non-persistent 4096-element (4 x 1024) Direct-COAT FP8 sigmoid-gate backward recomputing ``o_in`` with optional
    4-lane Philox4x32-7 dropout and one exit ``atomic_max`` per CTA for ``dgate``."""
    pid = tl.program_id(0).to(tl.int64)
    n_groups_i64 = n_groups.to(tl.int64)
    dtype = grad_ptr.dtype.element_ty
    g_arange = tl.arange(0, BLOCK_GROUPS).to(tl.int64)
    e_arange = tl.arange(0, GROUP_SIZE).to(tl.int64)
    if DROP_OUT:
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)
    if EMIT_AMAX:
        cta_dgate_max = tl.full((), 0.0, tl.float32)
        cta_dgate_nan = tl.full((), 0, tl.int32)

    for sub in range(SUB_TILES):
        sub_pid = pid * SUB_TILES + sub
        g_offs = sub_pid * BLOCK_GROUPS + g_arange
        g_mask = g_offs < n_groups_i64
        e_offs = g_offs[:, None] * GROUP_SIZE + e_arange[None, :]
        mask = g_mask[:, None]

        grad = tl.load(grad_ptr + e_offs, mask=mask, other=0.0)
        qa = tl.load(q_attn_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
        sa = tl.load(s_attn_ptr + g_offs, mask=g_mask, other=0.0)
        attention = (qa * sa[:, None]).to(tl.bfloat16)

        qg = tl.load(q_gate_ptr + e_offs, mask=mask, other=0.0).to(tl.float32)
        sg = tl.load(s_gate_ptr + g_offs, mask=g_mask, other=0.0)
        gate = (qg * sg[:, None]).to(tl.bfloat16).to(tl.float32)

        sigmoid = tl.sigmoid(gate).to(dtype)
        if WRITE_OUT:
            o_in = (attention.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
            out_ty = out_recomp_ptr.dtype.element_ty
            o_in_cast = o_in.to(out_ty)
            if DROP_OUT:
                keep = tl.reshape(
                    _philox_keep_1024_for_sub_pid(sub_pid, base_seed, drop_p), (BLOCK_GROUPS, GROUP_SIZE)
                )
                o_in_cast = tl.where(keep, o_in_cast.to(tl.float32) * drop_ik, 0.0).to(out_ty)
            tl.store(out_recomp_ptr + e_offs, o_in_cast, mask=mask)

        dattention = (grad.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
        tl.store(dattention_ptr + e_offs, dattention, mask=mask)
        grad_sigmoid = (grad.to(tl.float32) * attention.to(tl.float32)).to(dtype).to(tl.float32)
        sigmoid_f = sigmoid.to(tl.float32)
        dgate_out = (grad_sigmoid * (1.0 - sigmoid_f) * sigmoid_f).to(dtype)
        tl.store(dgate_ptr + e_offs, dgate_out, mask=mask)
        if EMIT_AMAX:
            dgate_f32 = tl.reshape(tl.where(mask, dgate_out.to(tl.float32), 0.0), (SUB_BLOCK,))
            dgate_is_nan = dgate_f32 != dgate_f32
            cta_dgate_nan = cta_dgate_nan | tl.sum(dgate_is_nan.to(tl.int32), axis=0)
            cta_dgate_max = tl.maximum(cta_dgate_max, tl.max(tl.where(dgate_is_nan, 0.0, tl.abs(dgate_f32)), axis=0))

    if EMIT_AMAX:
        local_bits = tl.where(cta_dgate_nan != 0, 0x7FC00000, cta_dgate_max.to(tl.int32, bitcast=True))
        tl.atomic_max(dgate_amax_bits_ptr, local_bits, sem="relaxed", scope="gpu")


@triton.jit(do_not_specialize=["n_elements", "drop_p", "drop_ik"])
def _sigmoid_gate_bwd_recompute_4096_kernel(
    grad_ptr,
    attention_ptr,
    gate_ptr,
    dattention_ptr,
    dgate_ptr,
    out_recomp_ptr,
    dgate_amax_bits_ptr,
    seed_snap_ptr,
    n_elements,
    drop_p,
    drop_ik,
    WRITE_OUT: tl.constexpr,
    DROP_OUT: tl.constexpr,
    EMIT_AMAX: tl.constexpr,
    SUB_BLOCK: tl.constexpr,
    SUB_TILES: tl.constexpr,
):
    """Non-persistent 4096-element (4 x 1024) BF16 sigmoid-gate backward recomputing ``o_in`` with optional 4-lane
    Philox4x32-7 dropout and one exit ``atomic_max`` per CTA for ``dgate``."""
    pid = tl.program_id(0).to(tl.int64)
    n_elements_i64 = n_elements.to(tl.int64)
    dtype = grad_ptr.dtype.element_ty
    c_arange = tl.arange(0, SUB_BLOCK).to(tl.int64)
    if DROP_OUT:
        base_seed = tl.load(seed_snap_ptr).to(tl.int32)
    if EMIT_AMAX:
        cta_dgate_max = tl.full((), 0.0, tl.float32)
        cta_dgate_nan = tl.full((), 0, tl.int32)

    for sub in range(SUB_TILES):
        sub_pid = pid * SUB_TILES + sub
        cells = sub_pid * SUB_BLOCK + c_arange
        in_cell = cells < n_elements_i64

        grad = tl.load(grad_ptr + cells, mask=in_cell, other=0.0)
        attention = tl.load(attention_ptr + cells, mask=in_cell, other=0.0)
        gate = tl.load(gate_ptr + cells, mask=in_cell, other=0.0).to(tl.float32)

        sigmoid = tl.sigmoid(gate).to(dtype)
        if WRITE_OUT:
            o_in = (attention.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
            out_ty = out_recomp_ptr.dtype.element_ty
            o_in_cast = o_in.to(out_ty)
            if DROP_OUT:
                keep = tl.reshape(_philox_keep_1024_for_sub_pid(sub_pid, base_seed, drop_p), (SUB_BLOCK,))
                o_in_cast = tl.where(keep, o_in_cast.to(tl.float32) * drop_ik, 0.0).to(out_ty)
            tl.store(out_recomp_ptr + cells, o_in_cast, mask=in_cell)

        dattention = (grad.to(tl.float32) * sigmoid.to(tl.float32)).to(dtype)
        tl.store(dattention_ptr + cells, dattention, mask=in_cell)
        grad_sigmoid = (grad.to(tl.float32) * attention.to(tl.float32)).to(dtype).to(tl.float32)
        sigmoid_f = sigmoid.to(tl.float32)
        dgate_out = (grad_sigmoid * (1.0 - sigmoid_f) * sigmoid_f).to(dtype)
        tl.store(dgate_ptr + cells, dgate_out, mask=in_cell)
        if EMIT_AMAX:
            dgate_f32 = tl.where(in_cell, dgate_out.to(tl.float32), 0.0)
            dgate_is_nan = dgate_f32 != dgate_f32
            cta_dgate_nan = cta_dgate_nan | tl.sum(dgate_is_nan.to(tl.int32), axis=0)
            cta_dgate_max = tl.maximum(cta_dgate_max, tl.max(tl.where(dgate_is_nan, 0.0, tl.abs(dgate_f32)), axis=0))

    if EMIT_AMAX:
        local_bits = tl.where(cta_dgate_nan != 0, 0x7FC00000, cta_dgate_max.to(tl.int32, bitcast=True))
        tl.atomic_max(dgate_amax_bits_ptr, local_bits, sem="relaxed", scope="gpu")


def _launch_sigmoid_gate_fwd_oproj(
    attn_2d: torch.Tensor,
    gate_2d: torch.Tensor,
    *,
    coat_group_size: int | None,
    emit_mxfp8: bool,
    need_drop: bool,
    lora_dtype: torch.dtype,
    dropout_p: float,
    seed_source: torch.Tensor | None,
    save_seed_snap: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor] | None,
    PackedCoatActivation | None,
    PackedCoatActivation | None,
    torch.Tensor | None,
]:
    attn_c = attn_2d.contiguous()
    gate_c = gate_2d.contiguous()
    m_rows, k_dim = int(attn_c.shape[0]), int(attn_c.shape[1])
    use_dropout = need_drop and dropout_p > 0.0 and seed_source is not None
    if use_dropout and k_dim % _MIDPASS_BLOCK_N != 0:
        raise ValueError(f"SigmoidGate o_proj dropout fusion requires K divisible by {_MIDPASS_BLOCK_N}, got {k_dim}.")
    if emit_mxfp8 and k_dim % 128 != 0:
        raise ValueError(f"SigmoidGate o_proj MXFP8 fusion requires K divisible by 128, got {k_dim}.")

    save_coat = coat_group_size is not None
    if save_coat:
        assert coat_group_size is not None
        if _MIDPASS_CHUNK % coat_group_size != 0 or k_dim % coat_group_size != 0:
            raise ValueError(
                f"SigmoidGate o_proj COAT requires group_size={coat_group_size} dividing {_MIDPASS_CHUNK} and K={k_dim}."
            )
        gs = coat_group_size
        groups_per_row = k_dim // gs
        n_groups = m_rows * groups_per_row
        q_attn = torch.empty((n_groups, gs), device=attn_c.device, dtype=COAT_FP8_DTYPE)
        s_attn = torch.empty((n_groups,), device=attn_c.device, dtype=torch.float32)
        q_gate = torch.empty((n_groups, gs), device=gate_c.device, dtype=COAT_FP8_DTYPE)
        s_gate = torch.empty((n_groups,), device=gate_c.device, dtype=torch.float32)
    else:
        gs = 32
        groups_per_row = k_dim // gs
        q_attn = s_attn = q_gate = s_gate = None

    p_val, inv_keep = dropout_inv_keep(dropout_p) if use_dropout else (0.0, 1.0)
    seed_snap: torch.Tensor | None = None
    if use_dropout:
        assert seed_source is not None
        seed_snap = torch.empty((1,), dtype=torch.int32, device=attn_c.device) if save_seed_snap else seed_source

    write_out = not emit_mxfp8
    out_bf16 = torch.empty((m_rows, k_dim), device=attn_c.device, dtype=attn_c.dtype) if write_out else None
    if not need_drop:
        out_drop: torch.Tensor | None = None
        write_unmodified_drop = False
    elif use_dropout:
        out_drop = torch.empty((m_rows, k_dim), device=attn_c.device, dtype=lora_dtype)
        write_unmodified_drop = False
    elif out_bf16 is not None and lora_dtype == attn_c.dtype:
        out_drop = out_bf16
        write_unmodified_drop = False
    else:
        out_drop = torch.empty((m_rows, k_dim), device=attn_c.device, dtype=lora_dtype)
        write_unmodified_drop = True

    rk = k_dim // 128 if emit_mxfp8 else 0
    rm = (m_rows + 127) // 128
    if emit_mxfp8:
        q_out = torch.empty((m_rows, k_dim), device=attn_c.device, dtype=torch.float8_e4m3fn)
        sf_out = torch.empty((rm, rk, 32, 4, 4), device=attn_c.device, dtype=torch.uint8)
    else:
        q_out = sf_out = None

    if m_rows == 0 or k_dim == 0:
        if use_dropout and save_seed_snap:
            assert seed_snap is not None and seed_source is not None
            seed_snap.copy_(seed_source)
    else:
        grid_m = rm * (128 // _MIDPASS_BLOCK_M) if emit_mxfp8 else triton.cdiv(m_rows, _MIDPASS_BLOCK_M)
        grid = (grid_m, triton.cdiv(k_dim, _MIDPASS_BLOCK_N))
        dummy_bf16 = attn_c
        dummy_f32 = s_attn if s_attn is not None else attn_c
        dummy_u8 = sf_out if sf_out is not None else attn_c
        dummy_fp8 = q_attn if q_attn is not None else (q_out if q_out is not None else attn_c)
        dummy_seed = seed_source if seed_source is not None else attn_c
        _sigmoid_gate_fwd_oproj_kernel[grid](
            attn_c,
            gate_c,
            out_bf16 if out_bf16 is not None else dummy_bf16,
            out_drop if out_drop is not None else dummy_bf16,
            q_attn if q_attn is not None else dummy_fp8,
            s_attn if s_attn is not None else dummy_f32,
            q_gate if q_gate is not None else dummy_fp8,
            s_gate if s_gate is not None else dummy_f32,
            q_out if q_out is not None else dummy_fp8,
            sf_out if sf_out is not None else dummy_u8,
            seed_source if seed_source is not None else dummy_seed,
            seed_snap if seed_snap is not None else dummy_seed,
            m_rows,
            k_dim,
            rk,
            groups_per_row,
            p_val,
            inv_keep,
            BLOCK_M=_MIDPASS_BLOCK_M,
            GROUP_SIZE=gs,
            SAVE_COAT=save_coat,
            WRITE_OUT=write_out,
            WRITE_UNMODIFIED_DROP=write_unmodified_drop,
            EMIT_MXFP8=emit_mxfp8,
            USE_DROPOUT=use_dropout,
            SAVE_SEED_SNAP=use_dropout and save_seed_snap,
            num_warps=4,
            num_stages=1,
        )

    packed_attn = (
        PackedCoatActivation(q_data=q_attn, scales=s_attn, orig_shape=(m_rows, k_dim), group_size=gs)
        if save_coat and q_attn is not None and s_attn is not None
        else None
    )
    packed_gate = (
        PackedCoatActivation(q_data=q_gate, scales=s_gate, orig_shape=(m_rows, k_dim), group_size=gs)
        if save_coat and q_gate is not None and s_gate is not None
        else None
    )
    out_mxfp8 = (q_out, sf_out) if emit_mxfp8 and q_out is not None and sf_out is not None else None
    return out_bf16, out_drop, out_mxfp8, packed_attn, packed_gate, seed_snap


def _sigmoid_gate_fwd_oproj_cpu(
    attn_2d: torch.Tensor,
    gate_2d: torch.Tensor,
    *,
    coat_group_size: int | None,
    emit_mxfp8: bool,
    need_drop: bool,
    lora_dtype: torch.dtype,
    dropout_p: float,
    seed_source: torch.Tensor | None,
    save_seed_snap: bool,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor] | None,
    PackedCoatActivation | None,
    PackedCoatActivation | None,
    torch.Tensor | None,
]:
    out = _sigmoid_gate_eager(attn_2d, gate_2d)
    if coat_group_size is not None:
        packed_attn: PackedCoatActivation | None = _pack_coat_fp8_cpu(attn_2d, coat_group_size)
        packed_gate: PackedCoatActivation | None = _pack_coat_fp8_cpu(gate_2d, coat_group_size)
    else:
        packed_attn = packed_gate = None

    if emit_mxfp8:
        q_out, sf_out = quantize_mxfp8_blocked_ref(out)
        out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = (q_out, sf_out)
        out_bf16: torch.Tensor | None = None
    else:
        out_mxfp8 = None
        out_bf16 = out

    if not need_drop:
        out_drop: torch.Tensor | None = None
        seed_snap: torch.Tensor | None = None
    elif dropout_p > 0.0 and seed_source is not None:
        seed_snap = seed_source.clone() if save_seed_snap else seed_source
        out_drop = _apply_cpu_philox_dropout_2d(out, dropout_p, seed_snap, lora_dtype)
    else:
        seed_snap = None
        out_drop = out if out.dtype == lora_dtype else out.to(lora_dtype)

    return out_bf16, out_drop, out_mxfp8, packed_attn, packed_gate, seed_snap


def _sigmoid_gate_forward_coat_fp8_2d(
    q_attn: torch.Tensor,
    s_attn: torch.Tensor,
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    *,
    orig_shape: tuple[int, ...],
    group_size: int,
) -> torch.Tensor:
    n_groups = _validate_coat_fp8_storage(q_attn, s_attn, orig_shape, group_size, "sigmoid_gate.attention")
    _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "sigmoid_gate.gate")
    if q_attn.is_cuda:
        if _POINTWISE_BLOCK % group_size != 0:
            raise ValueError(f"Direct COAT sigmoid_gate requires group_size={group_size} dividing {_POINTWISE_BLOCK}.")
        out = torch.empty(orig_shape, device=q_attn.device, dtype=torch.bfloat16)
        block_groups = _POINTWISE_BLOCK // group_size
        if n_groups > 0:
            _sigmoid_gate_fwd_coat_fp8_kernel[(triton.cdiv(n_groups, block_groups),)](
                q_attn.contiguous(),
                s_attn.contiguous(),
                q_gate.contiguous(),
                s_gate.contiguous(),
                out,
                n_groups,
                GROUP_SIZE=group_size,
                BLOCK_GROUPS=block_groups,
            )
        return out
    a_bf16 = _dequant_coat_fp8_cpu(q_attn, s_attn, orig_shape, group_size)
    g_bf16 = _dequant_coat_fp8_cpu(q_gate, s_gate, orig_shape, group_size)
    return _sigmoid_gate_eager(a_bf16, g_bf16)


def _launch_sigmoid_gate_backward_recompute_coat_fp8_4096(
    grad: torch.Tensor,
    q_attn: torch.Tensor,
    s_attn: torch.Tensor,
    q_gate: torch.Tensor,
    s_gate: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int,
    *,
    need_out: bool,
    dropout_p: float,
    seed_snap: torch.Tensor | None,
    out_dtype: torch.dtype,
    emit_gate_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n_groups = _validate_coat_fp8_storage(q_attn, s_attn, orig_shape, group_size, "sigmoid_gate.attention")
    _validate_coat_fp8_storage(q_gate, s_gate, orig_shape, group_size, "sigmoid_gate.gate")
    if _POINTWISE_BLOCK % group_size != 0:
        raise ValueError(f"Direct COAT sigmoid_gate requires group_size={group_size} dividing {_POINTWISE_BLOCK}.")
    grad_c = grad.contiguous()
    qa_c = q_attn.contiguous()
    sa_c = s_attn.contiguous()
    qg_c = q_gate.contiguous()
    sg_c = s_gate.contiguous()
    dattention = torch.empty(orig_shape, device=qa_c.device, dtype=torch.bfloat16)
    dgate = torch.empty(orig_shape, device=qg_c.device, dtype=torch.bfloat16)
    o_recomp = torch.empty(orig_shape, device=qa_c.device, dtype=out_dtype) if need_out else None
    amax_bits = torch.zeros((1,), dtype=torch.int32, device=dgate.device) if emit_gate_amax else None
    drop_out = need_out and dropout_p > 0.0 and seed_snap is not None
    p_val, inv_keep = dropout_inv_keep(dropout_p) if drop_out else (0.0, 1.0)
    block_groups = _POINTWISE_BLOCK // group_size
    groups_per_cta = block_groups * _BWD_RECOMPUTE_SUB_TILES
    if n_groups > 0:
        dummy_i32 = amax_bits if amax_bits is not None else (seed_snap if seed_snap is not None else dgate)
        _sigmoid_gate_bwd_recompute_coat_fp8_4096_kernel[(triton.cdiv(n_groups, groups_per_cta),)](
            grad_c,
            qa_c,
            sa_c,
            qg_c,
            sg_c,
            dattention,
            dgate,
            o_recomp if o_recomp is not None else dattention,
            amax_bits if amax_bits is not None else dummy_i32,
            seed_snap if seed_snap is not None else dummy_i32,
            n_groups,
            p_val,
            inv_keep,
            WRITE_OUT=need_out,
            DROP_OUT=drop_out,
            EMIT_AMAX=emit_gate_amax,
            GROUP_SIZE=group_size,
            BLOCK_GROUPS=block_groups,
            SUB_BLOCK=_POINTWISE_BLOCK,
            SUB_TILES=_BWD_RECOMPUTE_SUB_TILES,
            num_warps=4,
            num_stages=1,
        )
    return dattention, dgate, o_recomp, amax_bits


def _launch_sigmoid_gate_backward_recompute_4096(
    grad: torch.Tensor,
    attention: torch.Tensor,
    gate: torch.Tensor,
    *,
    need_out: bool,
    dropout_p: float,
    seed_snap: torch.Tensor | None,
    out_dtype: torch.dtype,
    emit_gate_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    grad_c = grad.contiguous()
    dattention = torch.empty_like(attention)
    dgate = torch.empty_like(gate)
    o_recomp = torch.empty(attention.shape, device=attention.device, dtype=out_dtype) if need_out else None
    amax_bits = torch.zeros((1,), dtype=torch.int32, device=dgate.device) if emit_gate_amax else None
    drop_out = need_out and dropout_p > 0.0 and seed_snap is not None
    p_val, inv_keep = dropout_inv_keep(dropout_p) if drop_out else (0.0, 1.0)
    n_elements = attention.numel()
    if n_elements > 0:
        dummy_i32 = amax_bits if amax_bits is not None else (seed_snap if seed_snap is not None else dgate)
        _sigmoid_gate_bwd_recompute_4096_kernel[(triton.cdiv(n_elements, _BWD_RECOMPUTE_BLOCK),)](
            grad_c,
            attention,
            gate,
            dattention,
            dgate,
            o_recomp if o_recomp is not None else dattention,
            amax_bits if amax_bits is not None else dummy_i32,
            seed_snap if seed_snap is not None else dummy_i32,
            n_elements,
            p_val,
            inv_keep,
            WRITE_OUT=need_out,
            DROP_OUT=drop_out,
            EMIT_AMAX=emit_gate_amax,
            SUB_BLOCK=_POINTWISE_BLOCK,
            SUB_TILES=_BWD_RECOMPUTE_SUB_TILES,
            num_warps=4,
            num_stages=1,
        )
    return dattention, dgate, o_recomp, amax_bits


def _sigmoid_gate_backward_recompute_cpu(
    grad: torch.Tensor,
    attn_bf16: torch.Tensor,
    gate_bf16: torch.Tensor,
    *,
    need_out: bool,
    dropout_p: float,
    seed_snap: torch.Tensor | None,
    out_dtype: torch.dtype,
    emit_gate_amax: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    dattention, dgate = _cpu_backward(_sigmoid_gate_eager, (attn_bf16, gate_bf16), grad, (True, True))
    assert dattention is not None and dgate is not None
    o_recomp = _sigmoid_gate_eager(attn_bf16, gate_bf16) if need_out else None
    if o_recomp is not None and dropout_p > 0.0 and seed_snap is not None:
        o_recomp = _apply_cpu_philox_dropout_2d(o_recomp, dropout_p, seed_snap, out_dtype)
    elif o_recomp is not None and o_recomp.dtype != out_dtype:
        o_recomp = o_recomp.to(out_dtype)
    amax_bits = encode_nvfp4_amax_bits_ref(dgate.contiguous()) if emit_gate_amax else None
    return dattention, dgate, o_recomp, amax_bits


class _FusedSigmoidGateOProjFunction(torch.autograd.Function):
    """Fused ``o_proj(attention * sigmoid(gate))`` (plain linear or vanilla LoRA with optional 4-lane Philox4x32-7
    dropout) emitting Direct-COAT FP8 saved ``(attention, gate)`` and SM120 MXFP8 ``(q_o_in, sf_o_in)`` in one
    elementwise Triton kernel without materializing BF16 ``o_in`` when MXFP8 is active."""

    @staticmethod
    def forward(
        ctx,
        attention: torch.Tensor,
        gate: torch.Tensor,
        o_weight: torch.Tensor,
        o_bias: torch.Tensor | None,
        lora_a_weight: torch.Tensor | None = None,
        lora_b_weight: torch.Tensor | None = None,
        lora_b_bias: torch.Tensor | None = None,
        scaling: float = 1.0,
        dropout_p: float = 0.0,
        allow_sm120_base: bool = True,
        emit_gate_bwd_amax: bool = False,
    ) -> torch.Tensor:
        leading_shape = attention.shape[:-1]
        attn_2d = _as_contiguous_2d(attention)
        gate_2d = _as_contiguous_2d(gate)
        m_rows, k_dim = int(attn_2d.shape[0]), int(attn_2d.shape[1])
        autocast_enabled = torch.is_autocast_enabled(attn_2d.device.type)
        autocast_dtype = torch.get_autocast_dtype(attn_2d.device.type) if autocast_enabled else None
        base_dtype = autocast_dtype if autocast_enabled else o_weight.dtype
        has_lora = lora_a_weight is not None and lora_b_weight is not None
        lora_dtype = (autocast_dtype if autocast_enabled else lora_a_weight.dtype) if has_lora else base_dtype
        grad_active = bool(ctx.next_functions)

        base_is_frozen = not o_weight.requires_grad and (o_bias is None or not o_bias.requires_grad)
        w_o_c = _cast_down_weight(o_weight, base_dtype)
        b_o_c = None if o_bias is None else (o_bias if o_bias.dtype == base_dtype else o_bias.to(base_dtype))

        attn_gate_needs_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        coat_gs = (
            _resolve_pair_coat_group_size(attn_2d, gate_2d, is_activation=attn_gate_needs_grad)
            if grad_active and any(ctx.needs_input_grad)
            else None
        )
        if coat_gs is not None and (_MIDPASS_CHUNK % coat_gs != 0 or k_dim % coat_gs != 0):
            coat_gs = None

        use_philox_dropout = has_lora and dropout_p > 0.0
        h_o: torch.Tensor | None = None
        seed_snap: torch.Tensor | None = None
        out_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None
        packed_attn: PackedCoatActivation | None = None
        packed_gate: PackedCoatActivation | None = None

        reused_packed_attn = False
        if coat_gs is not None:
            # Keep the lower-register COAT-pack forward path on COAT=ON while still avoiding a third saved buffer,
            # reusing any already-packed attention activation from the sibling cache, and keeping the 4096-element
            # COAT recompute kernel in backward.
            cached_attn = lookup_active_coat_packed(attn_2d, group_size=coat_gs) if coat_lazy_norm_enabled() else None
            if cached_attn is not None:
                if attn_2d.is_cuda:
                    out_bf16, packed_gate = _launch_sigmoid_gate_pack_gate_only_coat_fp8(attn_2d, gate_2d, coat_gs)
                else:
                    out_bf16 = _sigmoid_gate_eager(attn_2d, gate_2d)
                    packed_gate = _pack_coat_fp8_cpu(gate_2d, coat_gs)
                packed_attn = cached_attn
                reused_packed_attn = True
            else:
                if attn_2d.is_cuda:
                    out_bf16, packed_attn, packed_gate = _launch_sigmoid_gate_pack_coat_fp8(attn_2d, gate_2d, coat_gs)
                else:
                    out_bf16 = _sigmoid_gate_eager(attn_2d, gate_2d)
                    packed_attn = _pack_coat_fp8_cpu(attn_2d, coat_gs)
                    packed_gate = _pack_coat_fp8_cpu(gate_2d, coat_gs)
            if has_lora:
                assert lora_a_weight is not None and lora_b_weight is not None
                wa_o_c = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
                out_lora = out_bf16 if out_bf16.dtype == lora_dtype else out_bf16.to(lora_dtype)
                if use_philox_dropout:
                    h_o, seed_snap = philox_dropout_lora_a_fwd(
                        out_lora,
                        wa_o_c,
                        dropout_p,
                        lora_dtype=lora_dtype,
                        grad_enabled=grad_active,
                    )
                else:
                    h_o = torch.mm(out_lora, wa_o_c.t())
        else:
            emit_mxfp8 = (
                base_is_frozen
                and allow_sm120_base
                and base_dtype == torch.bfloat16
                and attn_2d.dtype == torch.bfloat16
                and gate_2d.dtype == torch.bfloat16
                and not attention.is_inference()
                and is_sm120_mxfp8_fwd_ready(attn_2d.device, base_dtype, m_rows, k_dim, w_o_c, b_o_c)
            )
            seed_src, advance_counter, scope_slot = resolve_lora_dropout_seed(
                attn_2d.device, use_dropout=use_philox_dropout, grad_enabled=grad_active
            )

            fwd_fn = _launch_sigmoid_gate_fwd_oproj if attn_2d.is_cuda else _sigmoid_gate_fwd_oproj_cpu
            out_bf16, o_in_drop, out_mxfp8, packed_attn, packed_gate, seed_snap = fwd_fn(
                attn_2d,
                gate_2d,
                coat_group_size=None,
                emit_mxfp8=emit_mxfp8,
                need_drop=has_lora,
                lora_dtype=lora_dtype,
                dropout_p=dropout_p if has_lora else 0.0,
                seed_source=seed_src,
                save_seed_snap=advance_counter,
            )

            if scope_slot is not None:
                scope_slot["seed_snap"] = seed_snap

            if has_lora:
                assert lora_a_weight is not None and lora_b_weight is not None and o_in_drop is not None
                wa_o_c = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
                h_o = torch.mm(o_in_drop, wa_o_c.t())
                if advance_counter:
                    assert seed_src is not None
                    seed_src.add_(1)

        if out_mxfp8 is not None and base_is_frozen and allow_sm120_base:
            out = sm120_dense_linear_fwd_prequantized(out_mxfp8[0], out_mxfp8[1], w_o_c, b_o_c, out_dtype=base_dtype)
        else:
            assert out_bf16 is not None
            out_base = out_bf16 if out_bf16.dtype == base_dtype else out_bf16.to(base_dtype)
            if base_is_frozen and allow_sm120_base:
                out = sm120_dense_linear_fwd(out_base, w_o_c, b_o_c)
            elif w_o_c.device != out_base.device:
                out = temporary_offloaded_linear(out_base, w_o_c, b_o_c)
            else:
                out = F.linear(out_base, w_o_c, b_o_c)

        if has_lora and h_o is not None:
            assert lora_b_weight is not None
            wb_o_c = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
            bb_o_c = (
                None
                if lora_b_bias is None
                else (lora_b_bias if lora_b_bias.dtype == lora_dtype else lora_b_bias.to(lora_dtype))
            )
            if base_dtype == lora_dtype:
                out.addmm_(h_o, wb_o_c.t(), beta=1.0, alpha=scaling)
                if bb_o_c is not None:
                    out.add_(bb_o_c, alpha=scaling)
            else:
                out_lora = out.to(lora_dtype)
                out_lora.addmm_(h_o, wb_o_c.t(), beta=1.0, alpha=scaling)
                if bb_o_c is not None:
                    out_lora.add_(bb_o_c, alpha=scaling)
                out = out_lora.to(base_dtype)

        saved_o_weight = None if base_is_frozen else o_weight
        if packed_attn is not None and packed_gate is not None:
            if reused_packed_attn:
                record_active_coat_dedup_hit(packed_attn)
                record_active_coat_packed(gate_2d, packed_gate)
                register_active_coat_packed(gate_2d, packed_gate)
            else:
                record_active_coat_packed(attn_2d, packed_attn)
                record_active_coat_packed(gate_2d, packed_gate)
                if coat_lazy_norm_enabled():
                    register_active_coat_packed(attn_2d, packed_attn)
                    register_active_coat_packed(gate_2d, packed_gate)
            if has_lora:
                ctx.save_for_backward(
                    packed_attn.q_data,
                    packed_attn.scales,
                    packed_gate.q_data,
                    packed_gate.scales,
                    saved_o_weight,
                    h_o,
                    lora_a_weight,
                    lora_b_weight,
                    seed_snap,
                )
            else:
                ctx.save_for_backward(
                    packed_attn.q_data,
                    packed_attn.scales,
                    packed_gate.q_data,
                    packed_gate.scales,
                    saved_o_weight,
                )
            ctx.coat_group_size = packed_attn.group_size
        else:
            if has_lora:
                ctx.save_for_backward(attn_2d, gate_2d, saved_o_weight, h_o, lora_a_weight, lora_b_weight, seed_snap)
            else:
                ctx.save_for_backward(attn_2d, gate_2d, saved_o_weight)
            ctx.coat_group_size = None

        ctx.input_2d_shape = (m_rows, k_dim)
        ctx.input_dtype = attn_2d.dtype
        ctx.leading_shape = leading_shape
        ctx.frozen_o_weight = o_weight if base_is_frozen else None
        ctx.has_lora = has_lora
        ctx.base_is_frozen = base_is_frozen
        ctx.allow_sm120_base = allow_sm120_base
        ctx.emit_gate_bwd_amax = emit_gate_bwd_amax
        ctx.base_dtype = base_dtype
        ctx.lora_dtype = lora_dtype
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.use_philox_dropout = use_philox_dropout
        ctx.o_weight_dtype = o_weight.dtype
        ctx.o_bias_dtype = o_bias.dtype if o_bias is not None else None
        ctx.lora_a_dtype = lora_a_weight.dtype if lora_a_weight is not None else None
        ctx.lora_b_dtype = lora_b_weight.dtype if lora_b_weight is not None else None
        ctx.lora_b_bias_dtype = lora_b_bias.dtype if lora_b_bias is not None else None
        return out.view(*leading_shape, int(o_weight.shape[0]))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        coat_group_size: int | None = ctx.coat_group_size
        if coat_group_size is not None:
            if ctx.has_lora:
                q_attn, s_attn, q_gate, s_gate, saved_o_weight, h_o, lora_a_weight, lora_b_weight, seed_snap = (
                    ctx.saved_tensors
                )
            else:
                q_attn, s_attn, q_gate, s_gate, saved_o_weight = ctx.saved_tensors
                h_o = lora_a_weight = lora_b_weight = seed_snap = None
            attn_2d = gate_2d = None
        else:
            if ctx.has_lora:
                attn_2d, gate_2d, saved_o_weight, h_o, lora_a_weight, lora_b_weight, seed_snap = ctx.saved_tensors
            else:
                attn_2d, gate_2d, saved_o_weight = ctx.saved_tensors
                h_o = lora_a_weight = lora_b_weight = seed_snap = None
            q_attn = s_attn = q_gate = s_gate = None

        o_weight = ctx.frozen_o_weight if ctx.frozen_o_weight is not None else saved_o_weight
        need_attn, need_gate, need_w_base, need_b_base, need_w_a, need_w_b, need_b_b, _, _, _, _ = ctx.needs_input_grad
        base_dtype = ctx.base_dtype
        lora_dtype = ctx.lora_dtype
        scaling = ctx.scaling

        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        g_base = grad_out_2d if grad_out_2d.dtype == base_dtype else grad_out_2d.to(base_dtype)
        need_dout = need_attn or need_gate

        grad_h: torch.Tensor | None = None
        grad_w_b: torch.Tensor | None = None
        grad_b_b: torch.Tensor | None = None
        if ctx.has_lora:
            assert lora_a_weight is not None and lora_b_weight is not None
            g_lora = (
                g_base
                if base_dtype == lora_dtype
                else (grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype))
            )
            wb_c = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
            need_dh = need_dout or need_w_a
            need_db = bool(need_w_b and h_o is not None)
            if need_dh or need_db:
                assert ctx.lora_b_dtype is not None
                grad_h, grad_w_b = fused_lora_bwd_dy_dh_db(
                    g_lora,
                    h_o,
                    wb_c,
                    scaling,
                    lora_dtype=lora_dtype,
                    lora_b_dtype=ctx.lora_b_dtype,
                    compute_dh=need_dh,
                    compute_db=need_db,
                )
            if ctx.lora_b_bias_dtype is not None and need_b_b:
                grad_b_b = g_lora.sum(dim=0)
                if scaling != 1.0:
                    grad_b_b = grad_b_b * scaling
                if grad_b_b.dtype != ctx.lora_b_bias_dtype:
                    grad_b_b = grad_b_b.to(ctx.lora_b_bias_dtype)

        d_out: torch.Tensor | None = None
        if need_dout:
            w_base = _cast_down_weight(o_weight, base_dtype)
            if ctx.base_is_frozen and ctx.allow_sm120_base:
                amax_bits = (
                    find_verified_nvfp4_amax_bits(grad_out, expected_dtype=base_dtype)
                    if grad_out_2d.dtype == base_dtype
                    else None
                )
                d_out = (
                    sm120_dense_linear_bwd_dx(g_base, w_base, amax_bits=amax_bits)
                    if amax_bits is not None
                    else sm120_dense_linear_bwd_dx(g_base, w_base)
                )
            elif w_base.device != g_base.device:
                w_tmp = w_base.detach().to(device=g_base.device, dtype=g_base.dtype, non_blocking=False)
                d_out = torch.mm(g_base, w_tmp)
                del w_tmp
            else:
                d_out = torch.mm(g_base, w_base)
            if ctx.has_lora and grad_h is not None:
                assert lora_a_weight is not None
                wa_c = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
                if base_dtype != lora_dtype and d_out.dtype != ctx.input_dtype:
                    d_out = d_out.to(ctx.input_dtype)
                if ctx.use_philox_dropout:
                    assert seed_snap is not None
                    d_out = philox_dropout_lora_bwd_dx_add(
                        d_out,
                        grad_h,
                        wa_c,
                        ctx.dropout_p,
                        lora_dtype=lora_dtype,
                        seed_snap=seed_snap,
                    )
                elif d_out.dtype == lora_dtype:
                    d_out.addmm_(grad_h, wa_c, beta=1.0, alpha=1.0)
                else:
                    d_out = d_out + torch.mm(grad_h, wa_c).to(d_out.dtype)
            if d_out.dtype != ctx.input_dtype:
                d_out = d_out.to(ctx.input_dtype)

        need_o_in = need_w_base or need_w_a
        fuse_bwd_drop = bool(
            need_dout
            and need_o_in
            and need_w_a
            and not need_w_base
            and ctx.use_philox_dropout
            and seed_snap is not None
        )
        o_in_already_dropped = False
        grad_attn: torch.Tensor | None = None
        grad_gate: torch.Tensor | None = None
        o_in_recomp: torch.Tensor | None = None

        if need_dout:
            assert d_out is not None
            emit_gate_amax = bool(
                ctx.emit_gate_bwd_amax
                and need_gate
                and sm120_bwd_amax_fusion_enabled()
                and ctx.input_dtype == torch.bfloat16
                and d_out.dtype == torch.bfloat16
                and math.prod(ctx.input_2d_shape) > 0
            )
            drop_p_arg = ctx.dropout_p if fuse_bwd_drop else 0.0
            seed_arg = seed_snap if fuse_bwd_drop else None
            recomp_dtype = lora_dtype if fuse_bwd_drop else ctx.input_dtype
            if coat_group_size is not None:
                assert q_attn is not None and s_attn is not None and q_gate is not None and s_gate is not None
                if d_out.is_cuda:
                    dattn_2d, dgate_2d, o_in_recomp, dgate_amax_bits = (
                        _launch_sigmoid_gate_backward_recompute_coat_fp8_4096(
                            d_out,
                            q_attn,
                            s_attn,
                            q_gate,
                            s_gate,
                            ctx.input_2d_shape,
                            coat_group_size,
                            need_out=need_o_in,
                            dropout_p=drop_p_arg,
                            seed_snap=seed_arg,
                            out_dtype=recomp_dtype,
                            emit_gate_amax=emit_gate_amax,
                        )
                    )
                else:
                    _validate_coat_fp8_storage(
                        q_attn, s_attn, ctx.input_2d_shape, coat_group_size, "sigmoid_gate.attention"
                    )
                    _validate_coat_fp8_storage(
                        q_gate, s_gate, ctx.input_2d_shape, coat_group_size, "sigmoid_gate.gate"
                    )
                    a_bf16 = _dequant_coat_fp8_cpu(q_attn, s_attn, ctx.input_2d_shape, coat_group_size)
                    g_bf16 = _dequant_coat_fp8_cpu(q_gate, s_gate, ctx.input_2d_shape, coat_group_size)
                    dattn_2d, dgate_2d, o_in_recomp, dgate_amax_bits = _sigmoid_gate_backward_recompute_cpu(
                        d_out,
                        a_bf16,
                        g_bf16,
                        need_out=need_o_in,
                        dropout_p=drop_p_arg,
                        seed_snap=seed_arg,
                        out_dtype=recomp_dtype,
                        emit_gate_amax=emit_gate_amax,
                    )
            else:
                assert attn_2d is not None and gate_2d is not None
                if d_out.is_cuda:
                    dattn_2d, dgate_2d, o_in_recomp, dgate_amax_bits = _launch_sigmoid_gate_backward_recompute_4096(
                        d_out,
                        attn_2d,
                        gate_2d,
                        need_out=need_o_in,
                        dropout_p=drop_p_arg,
                        seed_snap=seed_arg,
                        out_dtype=recomp_dtype,
                        emit_gate_amax=emit_gate_amax,
                    )
                else:
                    dattn_2d, dgate_2d, o_in_recomp, dgate_amax_bits = _sigmoid_gate_backward_recompute_cpu(
                        d_out,
                        attn_2d,
                        gate_2d,
                        need_out=need_o_in,
                        dropout_p=drop_p_arg,
                        seed_snap=seed_arg,
                        out_dtype=recomp_dtype,
                        emit_gate_amax=emit_gate_amax,
                    )
            o_in_already_dropped = fuse_bwd_drop
            grad_attn = dattn_2d.view(*ctx.leading_shape, ctx.input_2d_shape[1]) if need_attn else None
            grad_gate = dgate_2d.view(*ctx.leading_shape, ctx.input_2d_shape[1]) if need_gate else None
            if grad_gate is not None and dgate_amax_bits is not None:
                attach_nvfp4_amax_bits(grad_gate, dgate_amax_bits)
        elif need_o_in:
            if coat_group_size is not None:
                assert q_attn is not None and s_attn is not None and q_gate is not None and s_gate is not None
                o_in_recomp = _sigmoid_gate_forward_coat_fp8_2d(
                    q_attn, s_attn, q_gate, s_gate, orig_shape=ctx.input_2d_shape, group_size=coat_group_size
                )
            else:
                assert attn_2d is not None and gate_2d is not None
                o_in_recomp = (
                    _launch_sigmoid_gate(attn_2d, gate_2d)[0]
                    if attn_2d.is_cuda
                    else _sigmoid_gate_eager(attn_2d, gate_2d)
                )

        grad_w_base: torch.Tensor | None = None
        if need_w_base and o_in_recomp is not None:
            o_base = o_in_recomp if o_in_recomp.dtype == base_dtype else o_in_recomp.to(base_dtype)
            grad_w_base = torch.mm(g_base.t(), o_base)
            if grad_w_base.dtype != ctx.o_weight_dtype:
                grad_w_base = grad_w_base.to(ctx.o_weight_dtype)

        grad_b_base: torch.Tensor | None = None
        if ctx.o_bias_dtype is not None and need_b_base:
            grad_b_base = g_base.sum(dim=0)
            if grad_b_base.dtype != ctx.o_bias_dtype:
                grad_b_base = grad_b_base.to(ctx.o_bias_dtype)

        grad_w_a: torch.Tensor | None = None
        if need_w_a and grad_h is not None and o_in_recomp is not None and ctx.lora_a_dtype is not None:
            o_lora = o_in_recomp if o_in_recomp.dtype == lora_dtype else o_in_recomp.to(lora_dtype)
            if ctx.use_philox_dropout and not o_in_already_dropped:
                assert seed_snap is not None
                grad_w_a = philox_dropout_lora_bwd_da(
                    grad_h,
                    o_lora,
                    ctx.dropout_p,
                    lora_dtype=lora_dtype,
                    lora_a_dtype=ctx.lora_a_dtype,
                    seed_snap=seed_snap,
                )
            else:
                g_h = grad_h if grad_h.dtype == lora_dtype else grad_h.to(lora_dtype)
                grad_w_a = torch.mm(g_h.t(), o_lora)
                if grad_w_a.dtype != ctx.lora_a_dtype:
                    grad_w_a = grad_w_a.to(ctx.lora_a_dtype)

        return grad_attn, grad_gate, grad_w_base, grad_b_base, grad_w_a, grad_w_b, grad_b_b, None, None, None, None


def fused_sigmoid_gate_o_proj(
    attention: torch.Tensor,
    gate: torch.Tensor,
    o_weight: torch.Tensor,
    o_bias: torch.Tensor | None = None,
    lora_a_weight: torch.Tensor | None = None,
    lora_b_weight: torch.Tensor | None = None,
    lora_b_bias: torch.Tensor | None = None,
    scaling: float = 1.0,
    dropout_p: float = 0.0,
    *,
    allow_sm120_base: bool = True,
    emit_gate_bwd_amax: bool = False,
) -> torch.Tensor:
    """Fused ``o_proj(attention * sigmoid(gate))`` emitting Direct-COAT FP8, SM120 MXFP8 ``(q_o_in, sf_o_in)``, and
    4-lane Philox4x32-7 ``o_in_drop`` in one elementwise Triton pass."""
    return _FusedSigmoidGateOProjFunction.apply(
        attention,
        gate,
        o_weight,
        o_bias,
        lora_a_weight,
        lora_b_weight,
        lora_b_bias,
        scaling,
        dropout_p,
        allow_sm120_base,
        emit_gate_bwd_amax,
    )


def warm_muse_mlp_midpass_kernels(
    device: torch.device,
    *,
    direct_coat: bool,
    bwd_amax_active: bool,
) -> None:
    """Precompile elementwise MLP mid-pass forward and 4096-element SwiGLU backward recompute kernels on ``device``."""
    if not (muse_mlp_midpass_fusion_enabled() and device.type == "cuda" and torch.cuda.is_available()):
        return
    with torch.no_grad():
        g_256 = torch.zeros((8, 256), device=device, dtype=torch.bfloat16)
        u_256 = torch.zeros((8, 256), device=device, dtype=torch.bfloat16)
        grad_256 = torch.ones_like(g_256)
        warm_seed = torch.ones((1,), dtype=torch.int32, device=device)
        mxfp8_options = (False, True) if is_sm120_dense_lowp_active(device) else (False,)
        amax_options = (False, True) if bwd_amax_active else (False,)
        for emit_mx in mxfp8_options:
            for need_drop, drop_p, save_snap in (
                (False, 0.0, False),
                (True, 0.0, False),
                (True, 0.05, False),
                (True, 0.05, True),
            ):
                _launch_swiglu_midpass_fwd(
                    g_256,
                    u_256,
                    coat_group_size=None,
                    emit_mxfp8=emit_mx,
                    need_act_drop=need_drop,
                    lora_dtype=torch.bfloat16,
                    dropout_p=drop_p,
                    seed_source=warm_seed if drop_p > 0.0 else None,
                    save_seed_snap=save_snap,
                )
        for emit_amax in amax_options:
            for need_act, drop_p in ((False, 0.0), (True, 0.0), (True, 0.05)):
                _launch_swiglu_backward_recompute_4096(
                    grad_256,
                    g_256,
                    u_256,
                    need_act=need_act,
                    dropout_p=drop_p,
                    seed_snap=warm_seed if drop_p > 0.0 else None,
                    act_dtype=torch.bfloat16,
                    emit_amax=emit_amax,
                )
            if direct_coat:
                for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                    _, packed_g, packed_u = _launch_swiglu_pack_coat_fp8(g_256, u_256, gs)
                    for need_act, drop_p in ((False, 0.0), (True, 0.0), (True, 0.05)):
                        _launch_swiglu_backward_recompute_coat_fp8_4096(
                            grad_256,
                            packed_g.q_data,
                            packed_g.scales,
                            packed_u.q_data,
                            packed_u.scales,
                            packed_g.orig_shape,
                            gs,
                            need_act=need_act,
                            dropout_p=drop_p,
                            seed_snap=warm_seed if drop_p > 0.0 else None,
                            act_dtype=torch.bfloat16,
                            emit_amax=emit_amax,
                        )


def warm_muse_sigmoid_gate_oproj_kernels(
    device: torch.device,
    *,
    direct_coat: bool,
    bwd_amax_active: bool,
) -> None:
    """Precompile fused attention sigmoid-gate + ``o_proj`` forward and 4096-element backward kernels on ``device``."""
    if not (muse_sigmoid_gate_fuse_oproj_enabled() and device.type == "cuda" and torch.cuda.is_available()):
        return
    with torch.no_grad():
        a_256 = torch.zeros((8, 256), device=device, dtype=torch.bfloat16)
        g_256 = torch.zeros((8, 256), device=device, dtype=torch.bfloat16)
        grad_256 = torch.ones_like(a_256)
        warm_seed = torch.ones((1,), dtype=torch.int32, device=device)
        mxfp8_options = (False, True) if is_sm120_dense_lowp_active(device) else (False,)
        amax_options = (False, True) if bwd_amax_active else (False,)
        for emit_mx in mxfp8_options:
            for need_drop, drop_p, save_snap in (
                (False, 0.0, False),
                (True, 0.0, False),
                (True, 0.05, False),
                (True, 0.05, True),
            ):
                _launch_sigmoid_gate_fwd_oproj(
                    a_256,
                    g_256,
                    coat_group_size=None,
                    emit_mxfp8=emit_mx,
                    need_drop=need_drop,
                    lora_dtype=torch.bfloat16,
                    dropout_p=drop_p,
                    seed_source=warm_seed if drop_p > 0.0 else None,
                    save_seed_snap=save_snap,
                )
        for emit_amax in amax_options:
            for need_out, drop_p in ((False, 0.0), (True, 0.0), (True, 0.05)):
                _launch_sigmoid_gate_backward_recompute_4096(
                    grad_256,
                    a_256,
                    g_256,
                    need_out=need_out,
                    dropout_p=drop_p,
                    seed_snap=warm_seed if drop_p > 0.0 else None,
                    out_dtype=torch.bfloat16,
                    emit_gate_amax=emit_amax,
                )
            if direct_coat:
                for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                    _, packed_a, packed_g = _launch_sigmoid_gate_pack_coat_fp8(a_256, g_256, gs)
                    _sigmoid_gate_forward_coat_fp8_2d(
                        packed_a.q_data,
                        packed_a.scales,
                        packed_g.q_data,
                        packed_g.scales,
                        orig_shape=packed_a.orig_shape,
                        group_size=gs,
                    )
                    for need_out, drop_p in ((False, 0.0), (True, 0.0), (True, 0.05)):
                        _launch_sigmoid_gate_backward_recompute_coat_fp8_4096(
                            grad_256,
                            packed_a.q_data,
                            packed_a.scales,
                            packed_g.q_data,
                            packed_g.scales,
                            packed_a.orig_shape,
                            gs,
                            need_out=need_out,
                            dropout_p=drop_p,
                            seed_snap=warm_seed if drop_p > 0.0 else None,
                            out_dtype=torch.bfloat16,
                            emit_gate_amax=emit_amax,
                        )
