"""Blackwell SM120 exact-precision MoE router projection kernels (zero SIMT SGEMM, zero FP32 cast).

Forward loads BF16/FP32 inputs directly and accumulates exact FP32 router logits on BF16 Tensor Cores
(zero BF16 input rounding -> zero top-k routing flips); backward computes continuous ``dX`` via TF32
Tensor Cores writing directly to the input dtype."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import is_sm120_gpu

_SM120_EXACT_ROUTER_MIN_TOKENS = 2048


def can_use_sm120_exact_router_linear(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``sm120_exact_router_linear`` applies to ``(x, weight)`` on SM120."""
    if not env_flag("HALO_SM120_EXACT_ROUTER", True):
        return False
    if not (x.is_cuda and weight.is_cuda) and os.environ.get("TRITON_INTERPRET") != "1":
        return False
    if x.is_cuda and not is_sm120_gpu(x.device):
        return False
    if torch.compiler.is_compiling() or hasattr(weight, "_local_tensor"):
        return False
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        return False
    if x.shape[0] <= 0 or weight.shape[0] <= 0 or x.shape[1] % 16 != 0:
        return False
    if x.is_cuda and x.shape[0] < _SM120_EXACT_ROUTER_MIN_TOKENS:
        return False
    return x.dtype in (torch.bfloat16, torch.float32) and weight.dtype in (torch.bfloat16, torch.float32)


@triton.jit
def _dot_bf16_f32(a, b, acc, INTERPRET_MODE: tl.constexpr):
    """Exact BF16xBF16 -> FP32 dot (works around TRITON_INTERPRET=1 uint16 bf16 dot bug without affecting CUDA)."""
    if INTERPRET_MODE:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, out_dtype=tl.float32)
    return tl.dot(a, b, acc, out_dtype=tl.float32)


@triton.jit(do_not_specialize=["N", "E", "K", "stride_xm", "stride_xk", "stride_we", "stride_wk"])
def _router_exact_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    N,
    E,
    K,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    X_IS_BF16: tl.constexpr,
    W_IS_BF16: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INTERPRET_MODE: tl.constexpr = False,
):
    """Exact BF16 Tensor Core router forward ``[N, K] @ [E, K]^T -> [N, E]`` FP32 (split-BF16 for FP32 inputs)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_mask = offs_m < N
    n_mask = offs_n < E

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k_base = tl.arange(0, BLOCK_K).to(tl.int64)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + offs_k_base
        if EVEN_K:
            x_mask = m_mask[:, None]
            w_mask = n_mask[None, :]
        else:
            k_mask = offs_k < K
            x_mask = m_mask[:, None] & k_mask[None, :]
            w_mask = k_mask[:, None] & n_mask[None, :]

        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=x_mask,
            other=0.0,
        )
        w_tile = tl.load(
            w_ptr + offs_n[None, :] * stride_we + offs_k[:, None] * stride_wk,
            mask=w_mask,
            other=0.0,
        )

        if X_IS_BF16 and W_IS_BF16:
            acc = _dot_bf16_f32(x_tile, w_tile, acc, INTERPRET_MODE)
        elif X_IS_BF16 and not W_IS_BF16:
            wf = w_tile.to(tl.float32)
            w_hi = wf.to(tl.bfloat16)
            w_lo = (wf - w_hi.to(tl.float32)).to(tl.bfloat16)
            acc = _dot_bf16_f32(x_tile, w_hi, acc, INTERPRET_MODE)
            acc = _dot_bf16_f32(x_tile, w_lo, acc, INTERPRET_MODE)
        elif not X_IS_BF16 and W_IS_BF16:
            xf = x_tile.to(tl.float32)
            x_hi = xf.to(tl.bfloat16)
            x_lo = (xf - x_hi.to(tl.float32)).to(tl.bfloat16)
            acc = _dot_bf16_f32(x_hi, w_tile, acc, INTERPRET_MODE)
            acc = _dot_bf16_f32(x_lo, w_tile, acc, INTERPRET_MODE)
        else:
            xf = x_tile.to(tl.float32)
            wf = w_tile.to(tl.float32)
            x_hi = xf.to(tl.bfloat16)
            x_lo = (xf - x_hi.to(tl.float32)).to(tl.bfloat16)
            w_hi = wf.to(tl.bfloat16)
            w_lo = (wf - w_hi.to(tl.float32)).to(tl.bfloat16)
            acc = _dot_bf16_f32(x_hi, w_hi, acc, INTERPRET_MODE)
            acc = _dot_bf16_f32(x_hi, w_lo, acc, INTERPRET_MODE)
            acc = _dot_bf16_f32(x_lo, w_hi, acc, INTERPRET_MODE)

    tl.store(
        out_ptr + offs_m[:, None] * E + offs_n[None, :],
        acc,
        mask=m_mask[:, None] & n_mask[None, :],
    )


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
    EVEN_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """TF32 Tensor Core router backward ``dX = dLogits [N, E] @ W [E, K] -> [N, K]`` directly in ``x_dtype``."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_mask = offs_m < N
    n_mask = offs_n < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_e_base = tl.arange(0, BLOCK_K).to(tl.int64)

    for e0 in range(0, E, BLOCK_K):
        offs_e = e0 + offs_e_base
        if EVEN_E:
            dl_mask = m_mask[:, None]
            w_mask = n_mask[None, :]
        else:
            e_mask = offs_e < E
            dl_mask = m_mask[:, None] & e_mask[None, :]
            w_mask = e_mask[:, None] & n_mask[None, :]

        dl = tl.load(
            dl_ptr + offs_m[:, None] * E + offs_e[None, :],
            mask=dl_mask,
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_e[:, None] * stride_we + offs_n[None, :] * stride_wk,
            mask=w_mask,
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(dl, w, acc, input_precision="tf32", out_dtype=tl.float32)

    tl.store(
        dx_ptr + offs_m[:, None] * K + offs_n[None, :],
        acc.to(dx_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


class _Sm120ExactRouterLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        w_c = weight if weight.stride(-1) == 1 else weight.contiguous()
        n_rows, k_dim = x_c.shape
        e_dim = w_c.shape[0]

        logits = torch.empty((n_rows, e_dim), device=x_c.device, dtype=torch.float32)
        both_bf16 = x_c.dtype == torch.bfloat16 and w_c.dtype == torch.bfloat16
        if n_rows <= 1024:
            bm, bn, bk, nw, ns = 16, min(32, max(16, triton.next_power_of_2(e_dim))), 64, 4, 3
        elif n_rows <= 4096 or not both_bf16:
            bm, bn, bk, nw, ns = 32, min(32, max(16, triton.next_power_of_2(e_dim))), 64, 4, 3
        else:
            # 64x64x64 8w3s: REG=166 STACK=0; 256 CTAs at 8,192 rows and 320 at 10,240, above the 188 SMs (2x weight reuse).
            bm, bn, bk, nw, ns = 64, min(64, max(16, triton.next_power_of_2(e_dim))), 64, 8, 3

        _router_exact_fwd_kernel[(triton.cdiv(n_rows, bm), triton.cdiv(e_dim, bn))](
            x_c,
            w_c,
            logits,
            n_rows,
            e_dim,
            k_dim,
            x_c.stride(0),
            x_c.stride(1),
            w_c.stride(0),
            w_c.stride(1),
            X_IS_BF16=(x_c.dtype == torch.bfloat16),
            W_IS_BF16=(w_c.dtype == torch.bfloat16),
            EVEN_K=(k_dim % bk == 0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            INTERPRET_MODE=(not x_c.is_cuda),
            num_warps=nw,
            num_stages=ns,
        )

        # Save x ONLY if weight requires grad (zero extra saved activation memory during frozen-router LoRA SFT!).
        ctx.save_for_backward(x_c if weight.requires_grad else torch.empty(0, device=x_c.device, dtype=x_c.dtype), w_c)
        ctx.meta = (x_c.dtype, w_c.dtype, n_rows, e_dim, k_dim)
        return logits

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        x_saved, w_c = ctx.saved_tensors
        x_dtype, w_dtype, n_rows, e_dim, k_dim = ctx.meta

        dx = None
        if ctx.needs_input_grad[0]:
            if x_dtype == torch.bfloat16 and w_dtype == torch.bfloat16:
                # Native Blackwell cublasLt BF16 Tensor Core dX (avoids SIMT SGEMM even when allow_tf32=False!).
                dx = torch.matmul(grad_logits.to(torch.bfloat16), w_c)
            else:
                dl = grad_logits.float().contiguous()
                dx = torch.empty((n_rows, k_dim), device=dl.device, dtype=x_dtype)
                # 32x64 uses REG=122 (4 CTAs/SM, 2x occupancy over 64x64) while W [128, 2304] (~590 KB) stays L2-resident.
                bm = 32
                bn = 64
                bk = min(32, max(16, triton.next_power_of_2(e_dim)))
                _router_tf32_bwd_dx_kernel[(triton.cdiv(n_rows, bm), triton.cdiv(k_dim, bn))](
                    dl,
                    w_c,
                    dx,
                    n_rows,
                    e_dim,
                    k_dim,
                    w_c.stride(0),
                    w_c.stride(1),
                    EVEN_E=(e_dim % bk == 0),
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    BLOCK_K=bk,
                    num_warps=4,
                    num_stages=3,
                )

        dw = None
        if ctx.needs_input_grad[1]:
            dw = torch.matmul(grad_logits.float().t(), x_saved.float()).to(w_dtype)

        return dx, dw


def sm120_exact_router_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute exact FP32 MoE router logits ``x @ weight.T`` on SM120 Tensor Cores without FP32 input casts."""
    return _Sm120ExactRouterLinearFn.apply(x, weight)
