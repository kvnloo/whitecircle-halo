"""Zero-sync masked chunked linear cross-entropy for static-shape CUDA Graph capture and replay.
Computes exact fp32 online softmax, optional softcap, optional DFT token scaling, token accuracy,
and in-place logit gradients without ``torch.nonzero`` or host synchronizations."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

# Thread-local nesting counter set during CUDA Graph side-stream warmup and capture so warmup
# precompiles the exact zero-sync Triton kernel captured inside ``torch.cuda.graph``.
_scope_state = threading.local()


def _scope_depth() -> int:
    return int(getattr(_scope_state, "depth", 0))


@contextlib.contextmanager
def zero_sync_ce_scope() -> Iterator[None]:
    """Force zero-sync masked chunked cross-entropy inside this thread (nestable)."""
    _scope_state.depth = _scope_depth() + 1
    try:
        yield
    finally:
        _scope_state.depth = max(0, _scope_depth() - 1)


def is_zero_sync_ce_active() -> bool:
    """Whether callers must avoid ``torch.nonzero`` / D2H syncs in causal-LM loss evaluation."""
    if _scope_depth() > 0:
        return True
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


if _HAS_TRITON:

    @triton.jit
    def _pure_tanh(x):
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit(do_not_specialize=["n_rows", "n_cols", "stride_x_row", "ignore_index"])
    def _masked_ce_inplace_kernel(
        x_ptr,
        y_ptr,
        loss_ptr,
        hit_ptr,
        stride_x_row,
        n_rows,
        n_cols,
        ignore_index,
        softcap,
        HAS_SOFTCAP: tl.constexpr,
        USE_TOKEN_SCALING: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        RETURN_HITS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Online fp32 masked cross-entropy and in-place logit gradient with zero host syncs.

        Rows with ``y == ignore_index`` write zero loss, zero accuracy hit, and exact zero gradient
        in-place so downstream ``dH = dLogits @ W`` and ``dW = dLogits.T @ H`` ignore masked rows
        without dynamic compaction or ``torch.nonzero``.
        """
        row = tl.program_id(0).to(tl.int64)
        stride_i64 = tl.zeros((), dtype=tl.int64) + stride_x_row
        row_ptr = x_ptr + row * stride_i64
        y = tl.load(y_ptr + row).to(tl.int64)

        if y == ignore_index:
            tl.store(loss_ptr + row, 0.0)
            if RETURN_HITS:
                tl.store(hit_ptr + row, 0.0)
            if COMPUTE_GRAD:
                zero_vec = tl.zeros((BLOCK_SIZE,), dtype=tl.float32).to(x_ptr.dtype.element_ty)
                for col0 in range(0, n_cols, BLOCK_SIZE):
                    offs = col0 + tl.arange(0, BLOCK_SIZE)
                    mask = offs < n_cols
                    tl.store(row_ptr + offs, zero_vec, mask=mask)
        else:
            target_val = tl.load(row_ptr + y).to(tl.float32)
            target_logit = softcap * _pure_tanh(target_val / softcap) if HAS_SOFTCAP else target_val

            m = float("-inf")
            d = 0.0
            argmax_idx = tl.zeros((), dtype=tl.int64)
            for col0 in range(0, n_cols, BLOCK_SIZE):
                offs = col0 + tl.arange(0, BLOCK_SIZE)
                mask = offs < n_cols
                x = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    x = softcap * _pure_tanh(x / softcap)
                # Re-mask tail lanes AFTER softcap so padded lanes never become finite -softcap.
                x = tl.where(mask, x, float("-inf"))
                block_max = tl.max(x, axis=0)
                if RETURN_HITS:
                    is_max = x == block_max
                    first_idx = tl.min(tl.where(is_max, offs, n_cols), axis=0).to(tl.int64)
                    argmax_idx = tl.where(block_max > m, first_idx, argmax_idx)
                m_new = tl.maximum(m, block_max)
                d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
                m = m_new

            lse = m + tl.log(d)
            ce = lse - target_logit
            scale = tl.exp(-ce) if USE_TOKEN_SCALING else 1.0
            tl.store(loss_ptr + row, ce * scale)
            if RETURN_HITS:
                tl.store(hit_ptr + row, (argmax_idx == y).to(tl.float32))

            if COMPUTE_GRAD:
                for col0 in range(0, n_cols, BLOCK_SIZE):
                    offs = col0 + tl.arange(0, BLOCK_SIZE)
                    mask = offs < n_cols
                    x_raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    if HAS_SOFTCAP:
                        t = _pure_tanh(x_raw / softcap)
                        logit = softcap * t
                    else:
                        logit = x_raw
                    prob = tl.exp(logit - lse)
                    dx = tl.where(offs.to(tl.int64) == y, prob - 1.0, prob) * scale
                    if HAS_SOFTCAP:
                        dx = dx * (1.0 - t * t)
                    tl.store(row_ptr + offs, dx.to(x_ptr.dtype.element_ty), mask=mask)


def _resolve_compute_dtype(hidden: torch.Tensor) -> torch.dtype:
    if torch.is_autocast_enabled(hidden.device.type):
        return torch.get_autocast_dtype(hidden.device.type)
    return hidden.dtype


class _ZeroSyncChunkedLinearCE(torch.autograd.Function):
    """Static-shape chunked ``F.linear`` + masked cross-entropy sum with strict fp32 multi-chunk
    ``dW``/``dBias`` accumulation and zero host synchronizations."""

    @staticmethod
    def forward(
        ctx,
        flat_hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        flat_targets: torch.Tensor,
        ignore_index: int,
        softcap: float | None,
        return_token_accuracy: bool,
        use_token_scaling: bool,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = flat_hidden.shape[0]
        vocab_size = weight.shape[0]
        device = flat_hidden.device
        compute_dtype = _resolve_compute_dtype(flat_hidden)
        need_hidden_grad = ctx.needs_input_grad[0]
        need_weight_grad = ctx.needs_input_grad[1]
        need_bias_grad = bias is not None and ctx.needs_input_grad[2]
        need_grad = need_hidden_grad or need_weight_grad or need_bias_grad

        if num_tokens == 0:
            zero_loss = flat_hidden.new_zeros((), dtype=torch.float32)
            zero_hits = flat_hidden.new_zeros((), dtype=torch.float32)
            ctx.mark_non_differentiable(zero_hits)
            ctx.hidden_dtype = flat_hidden.dtype
            ctx.weight_dtype = weight.dtype
            ctx.bias_dtype = bias.dtype if bias is not None else None
            ctx.save_for_backward(
                torch.zeros_like(flat_hidden) if need_hidden_grad else None,
                torch.zeros_like(weight, dtype=torch.float32) if need_weight_grad else None,
                torch.zeros_like(bias, dtype=torch.float32) if need_bias_grad else None,
            )
            return zero_loss, zero_hits

        w_compute = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        b_compute = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))

        grad_hidden = (
            torch.empty(flat_hidden.shape, device=device, dtype=compute_dtype) if need_hidden_grad else None
        )
        grad_weight: torch.Tensor | None = None
        grad_bias: torch.Tensor | None = None
        # Accumulate multi-chunk weight/bias grads in fp32 so repeated bf16 additions never drift.
        multi_chunk = num_tokens > chunk_rows
        acc_dtype = (
            torch.float32 if multi_chunk and compute_dtype in (torch.bfloat16, torch.float16) else compute_dtype
        )

        total_loss = flat_hidden.new_zeros((), dtype=torch.float32)
        total_hits = flat_hidden.new_zeros((), dtype=torch.float32) if return_token_accuracy else None

        has_softcap = softcap is not None
        softcap_f = float(softcap) if has_softcap else 0.0
        use_triton = _HAS_TRITON and flat_hidden.is_cuda

        if use_triton:
            block_size = min(4096, max(128, triton.next_power_of_2(vocab_size)))
            num_warps = 8 if block_size >= 2048 else 4
            targets_c = flat_targets.contiguous()

            for start in range(0, num_tokens, chunk_rows):
                end = min(start + chunk_rows, num_tokens)
                m_rows = end - start
                c_hidden = flat_hidden[start:end]
                if c_hidden.dtype != compute_dtype:
                    c_hidden = c_hidden.to(compute_dtype)
                c_targets = targets_c[start:end]

                raw = F.linear(c_hidden, w_compute, b_compute)
                if raw.stride(-1) != 1:
                    raw = raw.contiguous()

                loss_1d = torch.empty((m_rows,), device=device, dtype=torch.float32)
                hit_1d = torch.empty((m_rows,), device=device, dtype=torch.float32) if return_token_accuracy else loss_1d

                _masked_ce_inplace_kernel[(m_rows,)](
                    raw,
                    c_targets,
                    loss_1d,
                    hit_1d,
                    raw.stride(0),
                    m_rows,
                    vocab_size,
                    int(ignore_index),
                    softcap_f,
                    HAS_SOFTCAP=has_softcap,
                    USE_TOKEN_SCALING=use_token_scaling,
                    COMPUTE_GRAD=need_grad,
                    RETURN_HITS=return_token_accuracy,
                    BLOCK_SIZE=block_size,
                    num_warps=num_warps,
                )

                total_loss = total_loss + loss_1d.sum()
                if total_hits is not None:
                    total_hits = total_hits + hit_1d.sum()

                if grad_hidden is not None:
                    torch.mm(raw, w_compute, out=grad_hidden[start:end])
                if need_weight_grad:
                    chunk_dw = torch.mm(raw.t(), c_hidden)
                    if grad_weight is None:
                        grad_weight = chunk_dw if chunk_dw.dtype == acc_dtype else chunk_dw.to(acc_dtype)
                    else:
                        grad_weight.add_(chunk_dw)
                if need_bias_grad:
                    chunk_db = raw.sum(dim=0)
                    if grad_bias is None:
                        grad_bias = chunk_db if chunk_db.dtype == acc_dtype else chunk_db.to(acc_dtype)
                    else:
                        grad_bias.add_(chunk_db)
                del raw, loss_1d, hit_1d
        else:
            for start in range(0, num_tokens, chunk_rows):
                end = min(start + chunk_rows, num_tokens)
                c_hidden = flat_hidden[start:end]
                if c_hidden.dtype != compute_dtype:
                    c_hidden = c_hidden.to(compute_dtype)
                c_targets = flat_targets[start:end]
                valid_row = c_targets != ignore_index
                valid_f = valid_row.to(torch.float32)
                safe_targets = torch.where(valid_row, c_targets.to(torch.int64), 0)

                raw_f = F.linear(c_hidden, w_compute, b_compute).float()
                if has_softcap:
                    t_val = torch.tanh(raw_f / softcap_f)
                    logits = t_val * softcap_f
                else:
                    t_val = None
                    logits = raw_f

                lse = torch.logsumexp(logits, dim=-1)
                target_logit = logits.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
                ce = lse - target_logit
                scale = torch.exp(-ce) if use_token_scaling else None
                row_loss = (ce * scale if scale is not None else ce) * valid_f
                total_loss = total_loss + row_loss.sum()

                if total_hits is not None:
                    row_hit = (logits.argmax(dim=-1) == safe_targets).to(torch.float32) * valid_f
                    total_hits = total_hits + row_hit.sum()

                if need_grad:
                    probs = torch.exp(logits - lse.unsqueeze(-1))
                    probs.scatter_add_(
                        1,
                        safe_targets.unsqueeze(1),
                        torch.full((end - start, 1), -1.0, device=device, dtype=torch.float32),
                    )
                    if scale is not None:
                        probs = probs * scale.unsqueeze(-1)
                    if has_softcap and t_val is not None:
                        probs = probs * (1.0 - t_val * t_val)
                    d_logits_f = probs * valid_f.unsqueeze(-1)
                    d_logits = d_logits_f.to(compute_dtype)
                    if grad_hidden is not None:
                        torch.mm(d_logits, w_compute, out=grad_hidden[start:end])
                    if need_weight_grad:
                        chunk_dw = torch.mm(d_logits.t(), c_hidden)
                        if grad_weight is None:
                            grad_weight = chunk_dw if chunk_dw.dtype == acc_dtype else chunk_dw.to(acc_dtype)
                        else:
                            grad_weight.add_(chunk_dw)
                    if need_bias_grad:
                        chunk_db = d_logits.sum(dim=0)
                        if grad_bias is None:
                            grad_bias = chunk_db if chunk_db.dtype == acc_dtype else chunk_db.to(acc_dtype)
                        else:
                            grad_bias.add_(chunk_db)
                    del probs, d_logits_f, d_logits
                del raw_f, logits

        hits_out = total_hits if total_hits is not None else flat_hidden.new_zeros((), dtype=torch.float32)
        ctx.mark_non_differentiable(hits_out)
        ctx.hidden_dtype = flat_hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(grad_hidden, grad_weight, grad_bias)
        return total_loss, hits_out

    @staticmethod
    def backward(ctx, grad_loss_sum: torch.Tensor | None, _grad_hits: torch.Tensor | None):
        if grad_loss_sum is None:
            return None, None, None, None, None, None, None, None, None
        grad_hidden, grad_weight, grad_bias = ctx.saved_tensors
        scale_fp32 = grad_loss_sum.float()

        d_hidden = None
        if grad_hidden is not None:
            d_hidden = (grad_hidden * scale_fp32.to(grad_hidden.dtype)).to(ctx.hidden_dtype)
        d_weight = None
        if grad_weight is not None:
            d_weight = (grad_weight * scale_fp32.to(grad_weight.dtype)).to(ctx.weight_dtype)
        d_bias = None
        if grad_bias is not None:
            d_bias = (grad_bias * scale_fp32.to(grad_bias.dtype)).to(ctx.bias_dtype)
        return d_hidden, d_weight, d_bias, None, None, None, None, None, None


def zero_sync_chunked_linear_ce(
    flat_hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    flat_targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    softcap: float | None = None,
    return_token_accuracy: bool = False,
    use_token_scaling: bool = False,
    chunk_rows: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unnormalized masked CE loss sum and correct-token count with zero host syncs."""
    return _ZeroSyncChunkedLinearCE.apply(
        flat_hidden,
        weight,
        bias,
        flat_targets,
        int(ignore_index),
        softcap,
        bool(return_token_accuracy),
        bool(use_token_scaling),
        int(chunk_rows),
    )
