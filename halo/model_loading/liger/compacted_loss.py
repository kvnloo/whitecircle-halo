"""Active-token-compacted, memory-bounded chunked linear cross-entropy for Liger causal-LM heads.
Drops ignored (``-100``) positions before the output projection and runs Tensor-Core-sized chunks
through ``F.linear`` + in-place Liger CE instead of re-reading ``lm_head.weight`` dozens of times."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.sm120_dense_lowp import (
    clear_sm120_mutable_storage_alias,
    get_or_build_sm120_lm_head_bwd_mxfp8_weight,
    get_or_build_sm120_mxfp8_weight,
    has_trainable_storage_alias,
    is_sm120_lm_head_bf16_fwd_mxfp8_bwd_token_count_eligible,
    register_sm120_mutable_storage_alias,
    resolve_lm_head_mxfp8_vocab_pad,
    restore_offloaded_sm120_weight,
    sm120_mxfp8_bwd_dx,
    sm120_mxfp8_prequant_bwd_dx,
    supports_sm120_lm_head_bf16_fwd_mxfp8_bwd_weight,
    supports_sm120_mxfp8_lm_head,
)
from halo.kernels.zero_sync_ce import (
    fused_ce_to_mxfp8,
    has_fused_ce_to_mxfp8_kernel,
    is_zero_sync_ce_active,
    project_bf16_logits_aligned,
    resolve_fused_mxfp8_chunk_rows,
    sm120_mxfp8_w8a16_mm,
    zero_sync_chunked_linear_ce,
)
from halo.models.head_transform import HeadTransform

try:
    from liger_kernel.ops.cross_entropy import (
        MAX_FUSED_SIZE as _LIGER_CE_MAX_FUSED_SIZE,
    )
    from liger_kernel.ops.cross_entropy import (
        liger_cross_entropy_kernel as _liger_ce_kernel,
    )
    from liger_kernel.ops.utils import (
        element_mul_kernel as _liger_element_mul_kernel,
    )
    from liger_kernel.ops.utils import (
        is_hip as _liger_is_hip,
    )
    from liger_kernel.utils import infer_device_arch as _liger_infer_device_arch

    _HAS_LIGER_CE_KERNEL = True
except ImportError:
    _LIGER_CE_MAX_FUSED_SIZE = 32768
    _liger_ce_kernel = None
    _liger_element_mul_kernel = None
    _liger_is_hip = None
    _liger_infer_device_arch = None
    _HAS_LIGER_CE_KERNEL = False

# Captured before any scoped CE override so CPU and DFT paths cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy

# Target peak size for one chunk's materialized logits tensor: small enough to eliminate the
# [N, V] logits bottleneck across 1k-128k sequences, large enough to keep cuBLAS Tensor Cores
# saturated and avoid Liger FLCE's ~60x lm_head.weight HBM re-reads.
COMPACTED_LOGIT_CHUNK_BYTES = 512 * 1024 * 1024
_MIN_CHUNK_ROWS = 128
_MAX_CHUNK_ROWS = 4096
_CHUNK_ROW_ALIGNMENT = 128


def _next_power_of_2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _liger_ce_num_warps(logits: torch.Tensor) -> int:
    """Match Liger's arch/dtype warp heuristic (8 for bf16/fp16 on Blackwell, 32 on Hopper/fp32, 16 on HIP)."""
    if _liger_is_hip is not None and _liger_is_hip():
        return 16
    is_blackwell = _liger_infer_device_arch is not None and _liger_infer_device_arch().startswith("blackwell")
    return 8 if (logits.element_size() == 2 and is_blackwell) else 32


def _fp32_sum_liger_ce_and_grad(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    compute_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Liger's in-place Triton CE kernel with a strictly fp32 per-row loss buffer and sum.

    Upstream ``LigerCrossEntropyLoss(reduction="sum")`` allocates ``loss_1d`` in ``logits.dtype`` and sums in bf16,
    where 1 ULP around 1655 is 8.0. Allocating ``loss_1d`` in fp32 keeps ``loss_sum`` exact with zero extra kernels
    and zero host syncs while writing ``dLogits`` in-place in ``logits.dtype``."""
    n_rows, vocab_size = logits.shape
    if n_rows == 0:
        zero_loss = logits.new_zeros((), dtype=torch.float32)
        return zero_loss, torch.zeros_like(logits) if compute_grad else logits

    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    if targets.stride(-1) != 1:
        targets = targets.contiguous()

    loss_1d = torch.zeros(n_rows, dtype=torch.float32, device=logits.device)
    block_size = min(_LIGER_CE_MAX_FUSED_SIZE, _next_power_of_2(vocab_size))
    _liger_ce_kernel[(n_rows,)](
        X_ptr=logits,
        X_stride=logits.stride(-2),
        Y_ptr=targets,
        Y_stride=targets.stride(-1),
        weight_ptr=None,
        loss_ptr=loss_1d,
        z_loss_ptr=None,
        loss_stride=loss_1d.stride(-1),
        token_accuracy_ptr=None,
        token_accuracy_stride=0,
        predicted_tokens_ptr=None,
        predicted_tokens_stride=0,
        n_cols=vocab_size,
        n_non_ignore=n_rows,
        sum_non_ignore_weight=n_rows,
        weight_sum=0.0,
        ignore_index=ignore_index,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="sum",
        softcap=None,
        RETURN_Z_LOSS=False,
        RETURN_TOKEN_ACCURACY=False,
        RETURN_PREDICTED_TOKENS=False,
        BLOCK_SIZE=block_size,
        HAS_WEIGHT=False,
        HAS_SOFTCAPPING=False,
        HAS_GRADIENTS=compute_grad,
        num_warps=_liger_ce_num_warps(logits),
    )
    return loss_1d.sum(), logits


class _Fp32SumLigerCrossEntropy(torch.autograd.Function):
    """Differentiable wrapper around Liger's in-place Triton CE kernel keeping ``loss_sum`` strictly fp32."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
        need_grad = ctx.needs_input_grad[0]
        loss_sum, d_logits = _fp32_sum_liger_ce_and_grad(
            logits,
            targets,
            ignore_index=ignore_index,
            compute_grad=need_grad,
        )
        if need_grad:
            ctx.save_for_backward(d_logits.detach())
        return loss_sum

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor | None):
        if grad_output is None:
            return None, None, None
        (d_logits,) = ctx.saved_tensors
        n_rows, vocab_size = d_logits.shape
        if n_rows == 0:
            return d_logits, None, None
        grad_scalar = grad_output.reshape(()).to(device=d_logits.device, dtype=torch.float32)
        block_size = min(_LIGER_CE_MAX_FUSED_SIZE, _next_power_of_2(vocab_size))
        _liger_element_mul_kernel[(n_rows,)](
            d_logits,
            d_logits.stride(-2),
            grad_scalar,
            vocab_size,
            BLOCK_SIZE=block_size,
            num_warps=16 if (_liger_is_hip is not None and _liger_is_hip()) else 32,
        )
        return d_logits, None, None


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
    if use_liger_ce and _HAS_LIGER_CE_KERNEL:
        return _Fp32SumLigerCrossEntropy.apply(logits, targets, ignore_index)
    logits_fp32 = logits.float()
    if use_token_scaling:
        per_token = _TORCH_CROSS_ENTROPY(logits_fp32, targets, ignore_index=ignore_index, reduction="none")
        return (per_token * torch.exp(-per_token.detach())).sum()
    return _TORCH_CROSS_ENTROPY(logits_fp32, targets, ignore_index=ignore_index, reduction="sum")


class _CompactedChunkedLinearCE(torch.autograd.Function):
    """Chunked ``F.linear`` + fp32 CE sum over active tokens with immediate per-chunk gradient contraction.
    On CUDA, Liger's Triton CE kernel computes fp32 softmax/CE in registers, writes fp32 per-row losses, and writes
    ``dLogits`` in-place into the chunk's storage-dtype logits buffer without any ``[N, V]`` fp32 allocation."""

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
        use_liger_ce = active_hidden.is_cuda and not use_token_scaling and _HAS_LIGER_CE_KERNEL

        frozen_mxfp8 = None
        if (
            active_hidden.is_cuda
            and not need_weight_grad
            and weight.dtype == compute_dtype
            and supports_sm120_mxfp8_lm_head(active_hidden[:1].to(compute_dtype), weight)
        ):
            frozen_mxfp8 = get_or_build_sm120_mxfp8_weight(weight)

        frozen_bwd_mxfp8 = None
        if (
            frozen_mxfp8 is None
            and active_hidden.is_cuda
            and need_hidden_grad
            and not need_weight_grad
            and not need_bias_grad
            and compute_dtype == torch.bfloat16
            and weight.dtype == compute_dtype
            and is_sm120_lm_head_bf16_fwd_mxfp8_bwd_token_count_eligible(num_tokens)
            and supports_sm120_lm_head_bf16_fwd_mxfp8_bwd_weight(weight)
        ):
            frozen_bwd_mxfp8 = get_or_build_sm120_lm_head_bwd_mxfp8_weight(weight)

        if frozen_mxfp8 is None and weight.untyped_storage().nbytes() == 0:
            restore_offloaded_sm120_weight(weight)

        w_compute = None if frozen_mxfp8 is not None else (weight if weight.dtype == compute_dtype else weight.to(compute_dtype))
        b_compute = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))
        vocab_size = weight.shape[0]
        hidden_size = weight.shape[1]
        vocab_pad = resolve_lm_head_mxfp8_vocab_pad(vocab_size)
        can_fuse_ce_mxfp8 = (
            frozen_bwd_mxfp8 is not None
            and need_hidden_grad
            and not need_weight_grad
            and not need_bias_grad
            and has_fused_ce_to_mxfp8_kernel()
        )
        eff_chunk_rows = resolve_fused_mxfp8_chunk_rows(chunk_rows) if can_fuse_ce_mxfp8 else chunk_rows

        grad_hidden = (
            torch.empty(active_hidden.shape, device=active_hidden.device, dtype=compute_dtype)
            if need_hidden_grad
            else None
        )
        grad_weight: torch.Tensor | None = None
        grad_bias: torch.Tensor | None = None
        # Accumulate multi-chunk weight/bias grads in fp32: repeated bf16 addmm_/add_ rounds the
        # running total once per chunk and drifts on long rows. A single chunk needs no accumulator.
        multi_chunk = num_tokens > eff_chunk_rows
        acc_dtype = (
            torch.float32 if multi_chunk and compute_dtype in (torch.bfloat16, torch.float16) else compute_dtype
        )

        total_loss = active_hidden.new_zeros((), dtype=torch.float32)
        correct_tokens = active_hidden.new_zeros((), dtype=torch.long) if return_token_accuracy else None

        for start in range(0, num_tokens, eff_chunk_rows):
            end = min(start + eff_chunk_rows, num_tokens)
            c_hidden = active_hidden[start:end]
            if c_hidden.dtype != compute_dtype:
                c_hidden = c_hidden.to(compute_dtype)
            c_targets = active_targets[start:end]

            if frozen_mxfp8 is not None:
                chunk_logits = sm120_mxfp8_w8a16_mm(
                    c_hidden, frozen_mxfp8.fwd.qdata, frozen_mxfp8.fwd.scale, vocab_size, bias=b_compute
                )
            else:
                chunk_logits = project_bf16_logits_aligned(
                    c_hidden,
                    w_compute,
                    b_compute,
                    vocab_size=vocab_size,
                    vocab_pad=vocab_pad,
                    align_ldc=can_fuse_ce_mxfp8,
                )

            raw_stride0 = chunk_logits.stride(0)
            n_cols_load = min(raw_stride0, vocab_pad)
            if (
                can_fuse_ce_mxfp8
                and frozen_bwd_mxfp8 is not None
                and grad_hidden is not None
                and raw_stride0 % 16 == 0
                and n_cols_load >= vocab_size
                and n_cols_load % 16 == 0
            ):
                loss_1d, hit_1d, q_f8, sf_u8 = fused_ce_to_mxfp8(
                    chunk_logits,
                    c_targets.contiguous(),
                    vocab_size=vocab_size,
                    vocab_pad=vocab_pad,
                    n_valid=None,
                    row_offset=0,
                    softcap=None,
                    use_token_scaling=use_token_scaling,
                    return_token_accuracy=return_token_accuracy,
                )
                del chunk_logits
                total_loss = total_loss + loss_1d.sum().detach().float()
                if correct_tokens is not None:
                    correct_tokens = correct_tokens + hit_1d.sum().to(torch.long)
                dh_c = sm120_mxfp8_prequant_bwd_dx(q_f8, sf_u8, frozen_bwd_mxfp8, out_dtype=compute_dtype)
                del q_f8, sf_u8, loss_1d, hit_1d
                grad_hidden[start:end] = dh_c
                del dh_c
                continue

            if correct_tokens is not None:
                correct_tokens = correct_tokens + (chunk_logits.argmax(dim=-1) == c_targets).sum()

            if need_grad:
                if use_liger_ce:
                    chunk_loss, d_logits = _fp32_sum_liger_ce_and_grad(
                        chunk_logits,
                        c_targets,
                        ignore_index=ignore_index,
                        compute_grad=True,
                    )
                else:
                    with torch.enable_grad():
                        logits_leaf = chunk_logits.detach().requires_grad_(True)
                        chunk_loss = _chunk_ce_loss(
                            logits_leaf,
                            c_targets,
                            ignore_index=ignore_index,
                            use_liger_ce=False,
                            use_token_scaling=use_token_scaling,
                        )
                        (d_logits,) = torch.autograd.grad(chunk_loss, logits_leaf)
                        del logits_leaf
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
                    elif frozen_bwd_mxfp8 is not None:
                        grad_hidden[start:end] = sm120_mxfp8_bwd_dx(d_logits, frozen_bwd_mxfp8)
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
                del d_logits
            else:
                if use_liger_ce:
                    chunk_loss, _ = _fp32_sum_liger_ce_and_grad(
                        chunk_logits,
                        c_targets,
                        ignore_index=ignore_index,
                        compute_grad=False,
                    )
                else:
                    chunk_loss = _chunk_ce_loss(
                        chunk_logits,
                        c_targets,
                        ignore_index=ignore_index,
                        use_liger_ce=False,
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
    loss_sum_fp32 = loss_sum.float()
    if num_items_in_batch is None:
        return loss_sum_fp32 / num_valid
    if torch.is_tensor(num_items_in_batch):
        return loss_sum_fp32 / num_items_in_batch.to(device=loss_sum_fp32.device, dtype=torch.float32)
    return loss_sum_fp32 / num_items_in_batch


def _normalize_loss_zero_sync(
    loss_sum: torch.Tensor,
    n_valid: torch.Tensor,
    num_items_in_batch: torch.Tensor | int | None,
) -> torch.Tensor:
    """Device-only loss normalization safe for static CUDA Graph capture (zero host syncs, zero NaN on 0 valid)."""
    loss_sum_fp32 = loss_sum.float()
    if num_items_in_batch is None:
        denom = n_valid.to(device=loss_sum_fp32.device, dtype=torch.float32)
    elif torch.is_tensor(num_items_in_batch):
        denom = num_items_in_batch.to(device=loss_sum_fp32.device, dtype=torch.float32)
    else:
        val = float(num_items_in_batch)
        return loss_sum_fp32 / val if val > 0.0 else loss_sum_fp32 * 0.0
    return torch.where(denom > 0.0, loss_sum_fp32 / denom.clamp_min(1.0), loss_sum_fp32 * 0.0)


def _sync_lm_head_mutable_alias_state(model: nn.Module, head: nn.Module, weight: torch.Tensor) -> None:
    """Mark or clear ``weight``'s SM120 mutable-storage alias bit against trainable parameters on ``model``."""
    if not isinstance(model, nn.Module) or weight.requires_grad:
        return
    if has_trainable_storage_alias(model, weight):
        register_sm120_mutable_storage_alias(weight)
        if weight is not head.weight:
            register_sm120_mutable_storage_alias(head.weight)
    else:
        clear_sm120_mutable_storage_alias(weight)
        if weight is not head.weight:
            clear_sm120_mutable_storage_alias(head.weight)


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
            _sync_lm_head_mutable_alias_state(model, head, weight)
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
        _sync_lm_head_mutable_alias_state(model, head, weight)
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
