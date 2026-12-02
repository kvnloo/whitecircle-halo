"""Active-token-compacted, memory-bounded chunked linear cross-entropy for Liger causal-LM heads.
Drops ignored (``-100``) positions before the output projection and runs Tensor-Core-sized chunks
through ``F.linear`` + in-place Liger CE instead of re-reading ``lm_head.weight`` dozens of times."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from torch.utils.checkpoint import checkpoint

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.sm120_dense_lowp import (
    get_or_build_sm120_mxfp8_weight,
    restore_offloaded_sm120_weight,
    supports_sm120_mxfp8_lm_head,
)
from halo.kernels.zero_sync_ce import is_zero_sync_ce_active, sm120_mxfp8_w8a16_mm, zero_sync_chunked_linear_ce
from halo.models.head_transform import HeadTransform

# Captured before any scoped CE override so CPU and DFT paths cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy

# Target peak size for one chunk's materialized logits tensor: small enough to eliminate the
# [N, V] logits bottleneck across 1k-128k sequences, large enough to keep cuBLAS Tensor Cores
# saturated and avoid Liger FLCE's ~60x lm_head.weight HBM re-reads.
COMPACTED_LOGIT_CHUNK_BYTES = 512 * 1024 * 1024
_MIN_CHUNK_ROWS = 128
_MAX_CHUNK_ROWS = 4096
_CHUNK_ROW_ALIGNMENT = 128


@functools.lru_cache(maxsize=4)
def _sum_liger_ce(ignore_index: int) -> LigerCrossEntropyLoss:
    return LigerCrossEntropyLoss(ignore_index=ignore_index, reduction="sum")


def resolve_compacted_chunk_rows(vocab_size: int, dtype: torch.dtype) -> int:
    """Chunk height in tokens targeting :data:`COMPACTED_LOGIT_CHUNK_BYTES` of logits, aligned to 128."""
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    row_bytes = max(vocab_size * elem_bytes, 1)
    raw_rows = COMPACTED_LOGIT_CHUNK_BYTES // row_bytes
    aligned = (raw_rows // _CHUNK_ROW_ALIGNMENT) * _CHUNK_ROW_ALIGNMENT
    return max(_MIN_CHUNK_ROWS, min(_MAX_CHUNK_ROWS, aligned))


def _align_hidden_and_targets(
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten ``hidden_states`` and target tokens to ``([N, H], [N])``, matching ``ForCausalLMLoss`` shifting
    and trimming any prepended prompt-learning virtual tokens."""
    if shift_labels is not None:
        if hidden_states.dim() == 3 and shift_labels.dim() == 2 and hidden_states.size(1) > shift_labels.size(1):
            hidden_states = hidden_states[:, hidden_states.size(1) - shift_labels.size(1) :, :]
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_targets = shift_labels.reshape(-1)
    else:
        if labels is None:
            raise ValueError("compacted_fused_causal_lm_loss requires labels or shift_labels")
        offset = max(hidden_states.size(1) - labels.size(1), 0)
        flat_hidden = hidden_states[:, offset:-1, :].reshape(-1, hidden_states.shape[-1])
        flat_targets = labels[:, 1:].reshape(-1)
    if flat_targets.device != flat_hidden.device:
        flat_targets = flat_targets.to(flat_hidden.device)
    if flat_hidden.shape[0] != flat_targets.shape[0]:
        raise ValueError(
            f"aligned hidden rows ({flat_hidden.shape[0]}) and targets ({flat_targets.shape[0]}) do not match"
        )
    return flat_hidden, flat_targets


def _zero_head_loss(flat_hidden: torch.Tensor, head: nn.Module) -> torch.Tensor:
    """Graph-connected fp32 zero loss for an all-ignored micro-batch so backward produces zero grads without NaN."""
    zero = flat_hidden.sum().float() * 0.0
    for param in head.parameters():
        if param.requires_grad:
            zero = zero + param.reshape(-1)[:1].sum().float() * 0.0
    return zero


def _is_plain_unsharded_linear(head: nn.Module, model: nn.Module | None) -> bool:
    """Plain ``nn.Linear`` whose weight/bias are regular tensors (not PEFT-wrapped, quantized, or DTensor)."""
    if type(head) is not nn.Linear or type(head).forward is not nn.Linear.forward:
        return False
    if type(head.weight.data) is not torch.Tensor:
        return False
    if head.bias is not None and type(head.bias.data) is not torch.Tensor:
        return False
    return not (isinstance(model, nn.Module) and any(getattr(m, "base_layer", None) is head for m in model.modules()))


def _resolve_compute_dtype(hidden: torch.Tensor) -> torch.dtype:
    if torch.is_autocast_enabled(hidden.device.type):
        return torch.get_autocast_dtype(hidden.device.type)
    return hidden.dtype


def _chunk_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    use_liger_ce: bool,
    use_token_scaling: bool,
) -> torch.Tensor:
    if use_liger_ce:
        return _sum_liger_ce(ignore_index)(logits, targets)
    logits_fp32 = logits.float()
    if use_token_scaling:
        per_token = _TORCH_CROSS_ENTROPY(logits_fp32, targets, ignore_index=ignore_index, reduction="none")
        return (per_token * torch.exp(-per_token.detach())).sum()
    return _TORCH_CROSS_ENTROPY(logits_fp32, targets, ignore_index=ignore_index, reduction="sum")


class _CompactedChunkedLinearCE(torch.autograd.Function):
    """Chunked ``F.linear`` + CE sum over active tokens with immediate per-chunk gradient contraction.
    On CUDA, ``LigerCrossEntropyLoss`` computes fp32 softmax/CE in registers and writes ``dLogits`` in-place
    into the chunk's storage-dtype logits buffer, avoiding any ``[N, V]`` fp32 allocation."""

    @staticmethod
    def forward(
        ctx,
        active_hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        active_targets: torch.Tensor,
        ignore_index: int,
        return_token_accuracy: bool,
        use_token_scaling: bool,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = active_hidden.shape[0]
        compute_dtype = _resolve_compute_dtype(active_hidden)
        need_hidden_grad = ctx.needs_input_grad[0]
        need_weight_grad = ctx.needs_input_grad[1]
        need_bias_grad = bias is not None and ctx.needs_input_grad[2]
        need_grad = need_hidden_grad or need_weight_grad or need_bias_grad
        use_liger_ce = active_hidden.is_cuda and not use_token_scaling

        frozen_mxfp8 = None
        if (
            active_hidden.is_cuda
            and not need_weight_grad
            and weight.dtype == compute_dtype
            and supports_sm120_mxfp8_lm_head(active_hidden[:1].to(compute_dtype), weight)
        ):
            frozen_mxfp8 = get_or_build_sm120_mxfp8_weight(weight)
        if frozen_mxfp8 is None and weight.untyped_storage().nbytes() == 0:
            restore_offloaded_sm120_weight(weight)

        w_compute = None if frozen_mxfp8 is not None else (weight if weight.dtype == compute_dtype else weight.to(compute_dtype))
        b_compute = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))
        vocab_size = weight.shape[0]
        hidden_size = weight.shape[1]

        grad_hidden = (
            torch.empty(active_hidden.shape, device=active_hidden.device, dtype=compute_dtype)
            if need_hidden_grad
            else None
        )
        grad_weight: torch.Tensor | None = None
        grad_bias: torch.Tensor | None = None
        # Accumulate multi-chunk weight/bias grads in fp32: repeated bf16 addmm_/add_ rounds the
        # running total once per chunk and drifts on long rows. A single chunk needs no accumulator.
        multi_chunk = num_tokens > chunk_rows
        acc_dtype = (
            torch.float32 if multi_chunk and compute_dtype in (torch.bfloat16, torch.float16) else compute_dtype
        )

        total_loss = active_hidden.new_zeros((), dtype=torch.float32)
        correct_tokens = active_hidden.new_zeros((), dtype=torch.long) if return_token_accuracy else None

        for start in range(0, num_tokens, chunk_rows):
            end = min(start + chunk_rows, num_tokens)
            c_hidden = active_hidden[start:end]
            if c_hidden.dtype != compute_dtype:
                c_hidden = c_hidden.to(compute_dtype)
            c_targets = active_targets[start:end]

            if frozen_mxfp8 is not None:
                chunk_logits = sm120_mxfp8_w8a16_mm(
                    c_hidden, frozen_mxfp8.fwd.qdata, frozen_mxfp8.fwd.scale, vocab_size, bias=b_compute
                )
            else:
                chunk_logits = F.linear(c_hidden, w_compute, b_compute)
            if correct_tokens is not None:
                correct_tokens = correct_tokens + (chunk_logits.argmax(dim=-1) == c_targets).sum()

            if need_grad:
                with torch.enable_grad():
                    logits_leaf = chunk_logits.detach().requires_grad_(True)
                    chunk_loss = _chunk_ce_loss(
                        logits_leaf,
                        c_targets,
                        ignore_index=ignore_index,
                        use_liger_ce=use_liger_ce,
                        use_token_scaling=use_token_scaling,
                    )
                    (d_logits,) = torch.autograd.grad(chunk_loss, logits_leaf)
                if d_logits.dtype != compute_dtype:
                    d_logits = d_logits.to(compute_dtype)
                if grad_hidden is not None:
                    if frozen_mxfp8 is not None:
                        sm120_mxfp8_w8a16_mm(
                            d_logits,
                            frozen_mxfp8.bwd_t.qdata,
                            frozen_mxfp8.bwd_t.scale,
                            hidden_size,
                            out=grad_hidden[start:end],
                        )
                    else:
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
                del logits_leaf, d_logits
            else:
                chunk_loss = _chunk_ce_loss(
                    chunk_logits,
                    c_targets,
                    ignore_index=ignore_index,
                    use_liger_ce=use_liger_ce,
                    use_token_scaling=use_token_scaling,
                )

            total_loss = total_loss + chunk_loss.detach().float()
            del chunk_logits, chunk_loss

        token_accuracy = (
            correct_tokens.float() / num_tokens
            if correct_tokens is not None
            else active_hidden.new_zeros((), dtype=torch.float32)
        )
        ctx.mark_non_differentiable(token_accuracy)
        ctx.hidden_dtype = active_hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(grad_hidden, grad_weight, grad_bias)
        return total_loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss_sum: torch.Tensor | None, _grad_accuracy: torch.Tensor | None):
        if grad_loss_sum is None:
            return None, None, None, None, None, None, None, None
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
        return d_hidden, d_weight, d_bias, None, None, None, None, None


def _checkpointed_chunked_head_ce(
    head: nn.Module,
    transform: HeadTransform,
    active_hidden: torch.Tensor,
    active_targets: torch.Tensor,
    *,
    ignore_index: int,
    return_token_accuracy: bool,
    use_token_scaling: bool,
    chunk_rows: int,
    n_valid: torch.Tensor | int | None = None,
    allow_liger_ce: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fallback for PEFT-wrapped, sharded-DTensor, or biased-with-logit-scale heads: still compacts active
    tokens and bounds logit memory with per-chunk activation checkpointing."""
    correct_by_chunk: dict[int, torch.Tensor] = {}

    def score_chunk(chunk_index: int, c_hidden: torch.Tensor, c_targets: torch.Tensor) -> torch.Tensor:
        logits = transform.project(head, c_hidden)
        if return_token_accuracy and chunk_index not in correct_by_chunk:
            with torch.no_grad():
                correct_by_chunk[chunk_index] = (
                    (logits.detach().argmax(dim=-1) == c_targets) & (c_targets != ignore_index)
                ).sum()
        return _chunk_ce_loss(
            logits,
            c_targets,
            ignore_index=ignore_index,
            use_liger_ce=allow_liger_ce and logits.is_cuda and not use_token_scaling,
            use_token_scaling=use_token_scaling,
        )

    total = active_hidden.new_zeros((), dtype=torch.float32)
    if active_targets.shape[0] <= chunk_rows:
        total = total + score_chunk(0, active_hidden, active_targets)
    else:
        for chunk_index, (c_hidden, c_targets) in enumerate(
            zip(active_hidden.split(chunk_rows), active_targets.split(chunk_rows), strict=True)
        ):
            if torch.is_grad_enabled():
                chunk_loss = checkpoint(
                    functools.partial(score_chunk, chunk_index), c_hidden, c_targets, use_reentrant=False
                )
            else:
                chunk_loss = score_chunk(chunk_index, c_hidden, c_targets)
            total = total + chunk_loss

    token_accuracy = None
    if return_token_accuracy:
        with torch.no_grad():
            correct = sum(correct_by_chunk.values(), active_hidden.new_zeros((), dtype=torch.float32))
            if torch.is_tensor(n_valid):
                n_valid_f = n_valid.to(device=total.device, dtype=torch.float32)
                token_accuracy = torch.where(
                    n_valid_f > 0.0,
                    correct.float() / n_valid_f.clamp_min(1.0),
                    active_hidden.new_zeros((), dtype=torch.float32),
                )
            else:
                denom = active_targets.shape[0] if n_valid is None else n_valid
                token_accuracy = correct.float() / denom
    return total, token_accuracy


def _normalize_loss(
    loss_sum: torch.Tensor,
    num_valid: int,
    num_items_in_batch: torch.Tensor | int | None,
) -> torch.Tensor:
    if num_items_in_batch is None:
        return loss_sum / num_valid
    if torch.is_tensor(num_items_in_batch):
        return loss_sum / num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
    return loss_sum / num_items_in_batch


def _normalize_loss_zero_sync(
    loss_sum: torch.Tensor,
    n_valid: torch.Tensor,
    num_items_in_batch: torch.Tensor | int | None,
) -> torch.Tensor:
    """Device-only loss normalization safe for static CUDA Graph capture (zero host syncs, zero NaN on 0 valid)."""
    if num_items_in_batch is None:
        denom = n_valid.to(device=loss_sum.device, dtype=loss_sum.dtype)
    elif torch.is_tensor(num_items_in_batch):
        denom = num_items_in_batch.to(device=loss_sum.device, dtype=loss_sum.dtype)
    else:
        val = float(num_items_in_batch)
        return loss_sum / val if val > 0.0 else loss_sum * 0.0
    return torch.where(denom > 0.0, loss_sum / denom.clamp_min(1.0), loss_sum * 0.0)


def compacted_fused_causal_lm_loss(
    model: nn.Module,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    kwargs: dict,
    *,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compacted causal-LM loss and optional token accuracy for standard and logit-scaled Liger heads.
    Drops ``ignore_index`` rows before the ``lm_head`` GEMM and scores active rows in Tensor-Core-sized chunks
    without materializing a full ``[N, V]`` fp32 logits plane; switches to zero-sync masked chunked CE when
    capturing or warming up a static CUDA Graph."""
    head = model.lm_head
    ignore_index = int(kwargs.get("ignore_index", LABEL_IGNORE_INDEX))
    return_token_accuracy = bool(kwargs.get("return_token_accuracy", False))
    use_token_scaling = bool(kwargs.get("use_token_scaling", False))
    num_items_in_batch = kwargs.get("num_items_in_batch")

    flat_hidden, flat_targets = _align_hidden_and_targets(hidden_states, labels, shift_labels)
    out_features = getattr(head, "out_features", None)
    if out_features is None:
        out_features = getattr(getattr(head, "base_layer", None), "out_features", None)
    vocab_size = transform.vocab_size or out_features or 1
    resolved_chunk_rows = (
        chunk_rows if chunk_rows is not None else resolve_compacted_chunk_rows(vocab_size, flat_hidden.dtype)
    )

    if is_zero_sync_ce_active():
        n_valid = (flat_targets != ignore_index).sum()
        can_fold_direct_zs = _is_plain_unsharded_linear(head, model) and (
            transform.logit_scale is None or head.bias is None
        )
        if can_fold_direct_zs:
            weight, bias = transform.kept_rows(head.weight, head.bias)
            fused_hidden = transform.scale_hidden(flat_hidden)
            if transform.logit_scale is not None:
                fused_hidden = fused_hidden * transform.logit_scale
            loss_sum, raw_hits = zero_sync_chunked_linear_ce(
                fused_hidden,
                weight,
                bias,
                flat_targets,
                ignore_index=ignore_index,
                softcap=transform.softcap,
                return_token_accuracy=return_token_accuracy,
                use_token_scaling=use_token_scaling,
                chunk_rows=resolved_chunk_rows,
            )
            if return_token_accuracy:
                n_valid_f = n_valid.to(device=loss_sum.device, dtype=torch.float32)
                token_accuracy = torch.where(
                    n_valid_f > 0.0,
                    raw_hits / n_valid_f.clamp_min(1.0),
                    loss_sum.new_zeros((), dtype=torch.float32),
                )
            else:
                token_accuracy = None
        else:
            loss_sum, token_accuracy = _checkpointed_chunked_head_ce(
                head,
                transform,
                flat_hidden,
                flat_targets,
                ignore_index=ignore_index,
                return_token_accuracy=return_token_accuracy,
                use_token_scaling=use_token_scaling,
                chunk_rows=resolved_chunk_rows,
                n_valid=n_valid,
                allow_liger_ce=False,
            )
        return _normalize_loss_zero_sync(loss_sum, n_valid, num_items_in_batch), token_accuracy

    valid_indices = torch.nonzero(flat_targets != ignore_index, as_tuple=False).squeeze(-1)
    num_valid = int(valid_indices.shape[0])
    if num_valid == 0:
        loss = _zero_head_loss(flat_hidden, head)
        token_accuracy = flat_hidden.new_zeros((), dtype=torch.float32) if return_token_accuracy else None
        return loss, token_accuracy

    if num_valid < flat_targets.shape[0]:
        active_hidden = flat_hidden.index_select(0, valid_indices)
        active_targets = flat_targets.index_select(0, valid_indices)
    else:
        active_hidden, active_targets = flat_hidden, flat_targets

    can_fold_direct = (
        _is_plain_unsharded_linear(head, model)
        and transform.softcap is None
        and (transform.logit_scale is None or head.bias is None)
    )
    if can_fold_direct:
        weight, bias = transform.kept_rows(head.weight, head.bias)
        fused_hidden = transform.scale_hidden(active_hidden)
        if transform.logit_scale is not None:
            fused_hidden = fused_hidden * transform.logit_scale
        loss_sum, raw_accuracy = _CompactedChunkedLinearCE.apply(
            fused_hidden,
            weight,
            bias,
            active_targets,
            ignore_index,
            return_token_accuracy,
            use_token_scaling,
            resolved_chunk_rows,
        )
        token_accuracy = raw_accuracy if return_token_accuracy else None
    else:
        loss_sum, token_accuracy = _checkpointed_chunked_head_ce(
            head,
            transform,
            active_hidden,
            active_targets,
            ignore_index=ignore_index,
            return_token_accuracy=return_token_accuracy,
            use_token_scaling=use_token_scaling,
            chunk_rows=resolved_chunk_rows,
        )

    return _normalize_loss(loss_sum, num_valid, num_items_in_batch), token_accuracy
