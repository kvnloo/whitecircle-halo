"""``torch.nn.functional.grouped_mm`` with a persistent SM120 CuTeDSL (``quack.GemmSm120``) fast path
that avoids PyTorch's host-synced per-expert fallback, plus a backward that materializes broadcast
(zero-stride) grads SM100+ rejects and casts offsets to int32."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.sm120_grouped_mm import (
    can_use_sm120_varlen_k,
    can_use_sm120_varlen_m,
    offs_to_cu_seqlens,
    sm120_grouped_mm_varlen_k,
    sm120_grouped_mm_varlen_m,
)

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def grouped_mm_forward(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: Optional[torch.Tensor] = None,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    a_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-op grouped GEMM dispatch: SM120 persistent ``GemmSm120`` when eligible, else ``F.grouped_mm``."""
    if can_use_sm120_varlen_m(mat_a, mat_b, offs, a_idx=a_idx):
        if cu_seqlens is None:
            cu_seqlens = offs_to_cu_seqlens(offs)
        return sm120_grouped_mm_varlen_m(mat_a, mat_b, cu_seqlens, a_idx=a_idx)
    if a_idx is not None:
        mat_a = mat_a.index_select(0, a_idx.to(torch.int64))
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(
    mat_a,
    mat_b,
    grad_output,
    offs,
    needs_a: bool,
    needs_b: bool,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    if needs_a:
        mat_b_t = mat_b.transpose(-2, -1)
        if can_use_sm120_varlen_m(grad_output, mat_b_t, offs):
            if cu_seqlens is None:
                cu_seqlens = offs_to_cu_seqlens(offs)
            grad_a = sm120_grouped_mm_varlen_m(grad_output, mat_b_t, cu_seqlens)
        else:
            grad_a = F.grouped_mm(grad_output, mat_b_t, offs=offs)
    else:
        grad_a = None
    if needs_b:
        mat_a_t = mat_a.transpose(-2, -1)
        if can_use_sm120_varlen_k(mat_a_t, grad_output, offs):
            if cu_seqlens is None:
                cu_seqlens = offs_to_cu_seqlens(offs)
            grad_b = sm120_grouped_mm_varlen_k(mat_a_t, grad_output, cu_seqlens)
        else:
            grad_b = F.grouped_mm(mat_a_t, grad_output, offs=offs)
    else:
        grad_b = None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        if can_use_sm120_varlen_m(mat_a, mat_b, offs):
            cu_seqlens = offs_to_cu_seqlens(offs)
            ctx.save_for_backward(mat_a, mat_b, offs, cu_seqlens)
            return sm120_grouped_mm_varlen_m(mat_a, mat_b, cu_seqlens)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        if len(saved) == 4:
            mat_a, mat_b, offs, cu_seqlens = saved
        else:
            mat_a, mat_b, offs = saved
            cu_seqlens = None
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a,
            mat_b,
            grad_output,
            offs,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            cu_seqlens=cu_seqlens,
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
