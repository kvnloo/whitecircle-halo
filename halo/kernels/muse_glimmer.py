"""Muse Glimmer's pointwise fusions, with the eager BF16 rounding boundaries preserved. Each program owns one row
or column tile, and the sandwich norm's weight gradient reduces rows in a separate deterministic kernel."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import skip_checkpoint_down_proj_recompute
from halo.kernels.lora_dropout import (
    philox_dropout_lora_a_fwd,
    philox_dropout_lora_bwd_da,
    philox_dropout_lora_bwd_dx_add,
)
from halo.kernels.sm120_dense_lowp import (
    get_sm120_weight_proj_names,
    register_sm120_weight_proj_names,
    sm120_dense_linear_bwd_dx,
    sm120_dense_linear_fwd,
    temporary_offloaded_linear,
)

_NORM_COLUMNS = 128
_POINTWISE_BLOCK = 1024
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _centered_norm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    output = x.float()
    output = output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + eps)
    return (output * (1.0 + weight.float())).type_as(x)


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


def _cpu_backward(
    forward: Callable,
    tensors: Sequence[torch.Tensor],
    grad_outputs,
    needs_grad: Sequence[bool],
) -> tuple[torch.Tensor | None, ...]:
    """Re-run the eager graph on CPU, where the Triton kernels have no device to launch on."""
    with torch.enable_grad():
        leaves = [tensor.detach().requires_grad_(needed) for tensor, needed in zip(tensors, needs_grad, strict=True)]
        selected = [leaf for leaf, needed in zip(leaves, needs_grad, strict=True) if needed]
        grads = iter(torch.autograd.grad(forward(*leaves), selected, grad_outputs, allow_unused=True))
        return tuple(next(grads) if needed else None for needed in needs_grad)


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
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    weight = weight.contiguous()
    width = x.shape[-1]
    n_rows = x.numel() // width
    out = torch.empty_like(x)
    rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
    _centered_norm_fwd_kernel[(n_rows,)](x, weight, out, rstd, n_rows, width, eps, BLOCK=_NORM_COLUMNS)
    return out, x, rstd


def _launch_centered_norm_backward(
    grad: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor, weight_grad: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    grad = grad.contiguous()
    weight = weight.contiguous()
    width = x.shape[-1]
    n_rows = x.numel() // width
    dx = torch.empty_like(x)
    _centered_norm_bwd_kernel[(n_rows,)](grad, x, weight, rstd, dx, n_rows, width, BLOCK=_NORM_COLUMNS)
    if not weight_grad:
        return dx, None
    dweight = torch.empty_like(weight)
    _centered_norm_weight_bwd_kernel[(triton.cdiv(width, _NORM_COLUMNS),)](
        grad, x, rstd, dweight, n_rows, width, BLOCK=_NORM_COLUMNS
    )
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
    if query.shape[-1] % 2 or query.dtype != key.dtype or query.dtype not in _SUPPORTED_DTYPES:
        raise ValueError("Muse Glimmer Q/K normalization takes an even head width in one floating dtype")
    if (cos is None) != (sin is None):
        raise ValueError("RoPE takes both cos and sin, or neither")
    if cos is not None:
        expected = (query.shape[0], query.shape[2], query.shape[3])
        if cos.shape[0] not in (1, query.shape[0]) or cos.shape[1:] != expected[1:] or sin.shape != cos.shape:
            raise ValueError("RoPE cos and sin must broadcast over [batch, sequence, head width]")


def _broadcast_rope(
    query: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if cos is not None and cos.shape[0] == 1 and query.shape[0] != 1:
        return cos.expand(query.shape[0], -1, -1), sin.expand(query.shape[0], -1, -1)
    return cos, sin


def _launch_qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_qk(query, key, cos, sin)
    cos, sin = _broadcast_rope(query, cos, sin)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = _broadcast_rope(query, cos, sin)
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
    grad: torch.Tensor, attention: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    grad = grad.contiguous()
    dattention = torch.empty_like(attention)
    dgate = torch.empty_like(gate)
    n_elements = attention.numel()
    _sigmoid_gate_bwd_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](
        grad, attention, gate, dattention, dgate, n_elements, BLOCK=_POINTWISE_BLOCK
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


def _launch_swiglu(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gate = gate.contiguous()
    up = up.contiguous()
    out = torch.empty_like(gate)
    n_elements = gate.numel()
    _swiglu_fwd_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](gate, up, out, n_elements, BLOCK=_POINTWISE_BLOCK)
    return out, gate, up


def _launch_swiglu_backward(
    grad: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    grad = grad.contiguous()
    dgate = torch.empty_like(gate)
    dup = torch.empty_like(up)
    n_elements = gate.numel()
    _swiglu_bwd_kernel[(triton.cdiv(n_elements, _POINTWISE_BLOCK),)](
        grad, gate, up, dgate, dup, n_elements, BLOCK=_POINTWISE_BLOCK
    )
    return dgate, dup


class _CenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if x.is_cuda:
            out, x, rstd = _launch_centered_norm(x, weight, eps)
        else:
            out = _centered_norm_eager(x, weight, eps)
            rstd = None
        ctx.save_for_backward(x, weight, rstd)
        ctx.eps = eps
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        if grad.is_cuda:
            dx, dweight = _launch_centered_norm_backward(grad, x, weight, rstd, ctx.needs_input_grad[1])
        else:
            dx, dweight = _cpu_backward(
                lambda x, weight: _centered_norm_eager(x, weight, ctx.eps),
                (x, weight),
                grad,
                ctx.needs_input_grad[:2],
            )
        return dx, dweight, None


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
        if query.is_cuda:
            query_out, key_out, rstd_query, rstd_key = _launch_qk_norm_rope(query, key, cos, sin, scale, eps)
        else:
            _validate_qk(query, key, cos, sin)
            query_out, key_out = _qk_norm_rope_eager(query, key, cos, sin, scale, eps)
            rstd_query = rstd_key = None
        ctx.save_for_backward(query, key, rstd_query, rstd_key, cos, sin)
        ctx.scale = scale
        ctx.eps = eps
        return query_out, key_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_query: torch.Tensor, grad_key: torch.Tensor):
        query, key, rstd_query, rstd_key, cos, sin = ctx.saved_tensors
        if grad_query.is_cuda:
            dq, dk = _launch_qk_norm_rope_backward(
                grad_query, grad_key, query, key, rstd_query, rstd_key, cos, sin, ctx.scale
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
    def forward(ctx, attention: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if attention.is_cuda:
            out, attention, gate = _launch_sigmoid_gate(attention, gate)
        else:
            out = _sigmoid_gate_eager(attention, gate)
        ctx.save_for_backward(attention, gate)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        attention, gate = ctx.saved_tensors
        if grad.is_cuda:
            dattention, dgate = _launch_sigmoid_gate_backward(grad, attention, gate)
        else:
            dattention, dgate = _cpu_backward(_sigmoid_gate_eager, (attention, gate), grad, ctx.needs_input_grad[:2])
        return dattention, dgate


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda:
            out, gate, up = _launch_swiglu(gate, up)
        else:
            out = _swiglu_eager(gate, up)
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        gate, up = ctx.saved_tensors
        if grad.is_cuda:
            dgate, dup = _launch_swiglu_backward(grad, gate, up)
        else:
            dgate, dup = _cpu_backward(_swiglu_eager, (gate, up), grad, ctx.needs_input_grad[:2])
        return dgate, dup


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _CenteredRMSNorm.apply(x, weight, eps)


def qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _QKNormRoPE.apply(query, key, cos, sin, scale, eps)


def sigmoid_gate(attention: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return _SigmoidGate.apply(attention, gate)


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


def _swiglu_forward_2d(gate_2d: torch.Tensor, up_2d: torch.Tensor) -> torch.Tensor:
    if gate_2d.is_cuda:
        out, _, _ = _launch_swiglu(gate_2d, up_2d)
        return out
    return _swiglu_eager(gate_2d, up_2d)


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
    return casted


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
) -> tuple[_DownProjOutputPlan, torch.Tensor | None, torch.Tensor | None, bool, torch.dtype, torch.dtype]:
    autocast_enabled = torch.is_autocast_enabled(gate_2d.device.type)
    autocast_dtype = torch.get_autocast_dtype(gate_2d.device.type) if autocast_enabled else None
    base_dtype = autocast_dtype if autocast_enabled else down_weight.dtype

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
            base_dtype=base_dtype,
            lora_dtype=base_dtype,
            leading_shape=leading_shape,
            allow_sm120_base=allow_sm120_base,
        )
        return plan, None, None, False, base_dtype, base_dtype

    act = _swiglu_forward_2d(gate_2d, up_2d)
    act_base = act if act.dtype == base_dtype else act.to(base_dtype)
    lora_dtype = autocast_dtype if autocast_enabled else lora_a_weight.dtype
    w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
    # Match stock PEFT: cast the activated tensor directly into lora_dtype rather than rounding through base_dtype.
    act_lora = act_base if base_dtype == lora_dtype else (act if act.dtype == lora_dtype else act.to(lora_dtype))
    use_philox_dropout = dropout_p > 0.0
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
    return plan, h, seed_snap, use_philox_dropout, base_dtype, lora_dtype


def _down_proj_compute_output(plan: _DownProjOutputPlan) -> torch.Tensor:
    if plan.act is not None:
        act = plan.act
    else:
        assert plan.gate_2d is not None and plan.up_2d is not None
        act = _swiglu_forward_2d(plan.gate_2d, plan.up_2d)
    act_base = act if act.dtype == plan.base_dtype else act.to(plan.base_dtype)
    w_base = _cast_down_weight(plan.down_weight, plan.base_dtype)
    b_base = (
        None
        if plan.down_bias is None
        else (plan.down_bias if plan.down_bias.dtype == plan.base_dtype else plan.down_bias.to(plan.base_dtype))
    )
    base_is_frozen = not plan.down_weight.requires_grad and (
        plan.down_bias is None or not plan.down_bias.requires_grad
    )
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
    ) -> torch.Tensor:
        leading_shape = gate.shape[:-1]
        gate_2d = _as_contiguous_2d(gate)
        up_2d = _as_contiguous_2d(up)
        base_is_frozen = not down_weight.requires_grad and (down_bias is None or not down_bias.requires_grad)
        plan, h, seed_snap, use_philox_dropout, base_dtype, lora_dtype = _down_proj_prepare_forward(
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
        )
        has_lora = lora_a_weight is not None and lora_b_weight is not None
        # Keep frozen down_weight outside saved_tensors_hooks so COAT bypass detach() preserves id(weight) for SM120.
        saved_down = None if base_is_frozen else down_weight
        if has_lora:
            ctx.save_for_backward(gate_2d, up_2d, saved_down, h, lora_a_weight, lora_b_weight, seed_snap)
        else:
            ctx.save_for_backward(gate_2d, up_2d, saved_down)
        ctx.frozen_down_weight = down_weight if base_is_frozen else None
        ctx.has_lora = has_lora
        ctx.base_is_frozen = base_is_frozen
        ctx.allow_sm120_base = allow_sm120_base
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
        if ctx.has_lora:
            gate_2d, up_2d, saved_down, h, lora_a_weight, lora_b_weight, seed_snap = ctx.saved_tensors
        else:
            gate_2d, up_2d, saved_down = ctx.saved_tensors
            h = lora_a_weight = lora_b_weight = seed_snap = None
        down_weight = ctx.frozen_down_weight if ctx.frozen_down_weight is not None else saved_down
        need_gate, need_up, need_w_base, need_b_base, need_w_a, need_w_b, need_b_b, _, _, _, _ = ctx.needs_input_grad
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
            if need_dact or need_w_a:
                grad_h = torch.mm(g_lora, w_b)
                if scaling != 1.0:
                    grad_h.mul_(scaling)
            if need_w_b and h is not None:
                h_scaled = h if scaling == 1.0 else h * scaling
                grad_w_b = torch.mm(g_lora.t(), h_scaled)
                if grad_w_b.dtype != ctx.lora_b_dtype:
                    grad_w_b = grad_w_b.to(ctx.lora_b_dtype)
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
                d_act = sm120_dense_linear_bwd_dx(g_base, w_base)
            elif w_base.device != g_base.device:
                w_tmp = w_base.detach().to(device=g_base.device, dtype=g_base.dtype, non_blocking=False)
                d_act = torch.mm(g_base, w_tmp)
                del w_tmp
            else:
                d_act = torch.mm(g_base, w_base)
            if ctx.has_lora and grad_h is not None:
                assert lora_a_weight is not None
                w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
                if base_dtype != lora_dtype and d_act.dtype != gate_2d.dtype:
                    d_act = d_act.to(gate_2d.dtype)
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
            if d_act.dtype != gate_2d.dtype:
                d_act = d_act.to(gate_2d.dtype)

        need_act = need_w_base or need_w_a
        if need_dact:
            assert d_act is not None
            dgate_2d, dup_2d, act = _swiglu_backward_recompute_2d(gate_2d, up_2d, d_act, need_act=need_act)
            grad_gate = dgate_2d.view(*ctx.leading_shape, -1) if need_gate else None
            grad_up = dup_2d.view(*ctx.leading_shape, -1) if need_up else None
        else:
            grad_gate = grad_up = None
            act = _swiglu_forward_2d(gate_2d, up_2d) if need_act else None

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
            if ctx.use_philox_dropout:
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
                grad_w_a = torch.mm(grad_h.t(), act_lora)
                if grad_w_a.dtype != ctx.lora_a_dtype:
                    grad_w_a = grad_w_a.to(ctx.lora_a_dtype)

        return grad_gate, grad_up, grad_w_base, grad_b_base, grad_w_a, grad_w_b, grad_b_b, None, None, None, None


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
    )


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _SwiGLU.apply(gate, up)
