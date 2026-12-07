"""Bound the logits and frozen media weights of an unsharded Muse Glimmer training forward."""

import contextlib
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from functools import wraps

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerCausalLMOutputWithPast,
    MuseGlimmerForConditionalGeneration,
)
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.head_transform import HeadTransform, resolve_head_transform_spec

# Bound the working set of the head, softcap and fp32 cross-entropy, not just one logits tensor.
_LOGIT_TILE_ELEMENTS = 48 * 1024 * 1024
_static_loss_local = threading.local()


def _identity_saved_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


@contextlib.contextmanager
def static_muse_chunked_loss(enabled: bool = True) -> Iterator[None]:
    """Use the static-shape (zero-sync, uncompacted) chunked CE path inside CUDA Graph warmup and capture."""
    prev = getattr(_static_loss_local, "enabled", False)
    _static_loss_local.enabled = bool(enabled)
    try:
        yield
    finally:
        _static_loss_local.enabled = prev


def _use_static_chunked_loss(tensor: torch.Tensor) -> bool:
    if getattr(_static_loss_local, "enabled", False):
        return True
    return tensor.is_cuda and torch.cuda.is_current_stream_capturing()


@dataclass
class _ChunkedMuseOutput(MuseGlimmerCausalLMOutputWithPast):
    chunked_loss_metrics: tuple[torch.Tensor, torch.Tensor, int | torch.Tensor] | None = None


class _ChunkedMuseLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, denominator, transform, chunk_rows):
        ctx.save_for_backward(hidden, weight, targets)
        ctx.denominator, ctx.transform, ctx.chunk_rows = denominator, transform, chunk_rows
        ctx.autocast = torch.is_autocast_enabled(hidden.device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(hidden.device.type)
        total = hidden.new_zeros((), dtype=torch.float32)
        hits = targets.new_zeros(())
        entropies = []
        for i in range(0, targets.numel(), chunk_rows):
            end = i + chunk_rows
            labels = targets[i:end]
            logits = transform.scale_logits(F.linear(hidden[i:end], weight))
            total.add_(F.cross_entropy(logits.float(), labels, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"))
            valid = labels != LABEL_IGNORE_INDEX
            hits.add_(((logits.argmax(dim=-1) == labels) & valid).sum())
            ent = entropy_from_logits(logits)
            entropies.append(torch.where(valid, ent, ent.new_zeros(())))
            del logits
        entropy = torch.cat(entropies) if entropies else total.new_empty(0)
        ctx.mark_non_differentiable(hits, entropy)
        return total / denominator, hits, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, _grad_hits, _grad_entropy):
        hidden, weight, targets = ctx.saved_tensors
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        device_type = hidden.device.type
        weight_compute = weight
        for i in range(0, targets.numel(), ctx.chunk_rows):
            end = i + ctx.chunk_rows
            rows, labels = hidden[i:end], targets[i:end]
            with torch.autocast(device_type, enabled=ctx.autocast, dtype=ctx.autocast_dtype):
                raw = F.linear(rows, weight)
            # Bypass any outer saved-tensors hooks (e.g. COAT FP8) for this transient 1-tile recompute.
            with (
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(_identity_saved_tensor, _identity_saved_tensor),
            ):
                raw.requires_grad_()
                logits = ctx.transform.scale_logits(raw)
                loss = (
                    F.cross_entropy(logits.float(), labels, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
                    / ctx.denominator
                )
                (grad_raw,) = torch.autograd.grad(loss, raw, grad_loss)
            del raw, logits, loss
            with torch.autocast(device_type, enabled=False):
                if grad_hidden is not None:
                    weight_compute = weight_compute.to(grad_raw.dtype)
                    grad_hidden[i:end] = grad_raw @ weight_compute
                if grad_weight is not None:
                    # Round the projection inputs as in the forward, but the accumulated weight gradient only once.
                    grad_weight.addmm_(grad_raw.T.float(), rows.to(grad_raw.dtype).float())
        return grad_hidden, None if grad_weight is None else grad_weight.to(weight.dtype), None, None, None, None


def _chunked_causal_loss(hidden, weight, labels, transform: HeadTransform, num_items_in_batch=None):
    targets = labels[:, 1:]
    chunk_rows = max(1, _LOGIT_TILE_ELEMENTS // weight.shape[0])
    if _use_static_chunked_loss(hidden):
        flat_hidden = hidden[:, :-1].reshape(-1, hidden.shape[-1])
        flat_targets = targets.reshape(-1)
        tokens = (flat_targets != LABEL_IGNORE_INDEX).sum()
        denominator = tokens if num_items_in_batch is None else num_items_in_batch
        if torch.is_tensor(denominator) and denominator.device != hidden.device:
            denominator = denominator.to(hidden.device)
        loss, hits, entropy = _ChunkedMuseLoss.apply(
            flat_hidden, weight, flat_targets, denominator, transform, chunk_rows
        )
        return loss, (hits, entropy.reshape(targets.shape).sum(), tokens)
    batch, positions = torch.where(targets != LABEL_IGNORE_INDEX)
    active_targets = targets[batch, positions]
    tokens = active_targets.numel()
    denominator = tokens if num_items_in_batch is None else num_items_in_batch
    if torch.is_tensor(denominator) and denominator.device != hidden.device:
        denominator = denominator.to(hidden.device)
    loss, hits, entropy = _ChunkedMuseLoss.apply(
        hidden[batch, positions], weight, active_targets, denominator, transform, chunk_rows
    )
    # Match the stock metric's reduction over the shifted grid, including its zeros and its dtype.
    shifted_entropy = entropy.new_zeros(targets.shape)
    shifted_entropy[batch, positions] = entropy
    return loss, (hits, shifted_entropy.sum(), tokens)


def install_muse_chunked_loss(model: MuseGlimmerForConditionalGeneration) -> None:
    """Use the compacted NLL only for ordinary labeled training forwards with a stock output projection."""
    head = model.lm_head
    if type(head) is not nn.Linear or head.bias is not None:
        return
    stock_forward = model.forward
    transform = resolve_head_transform_spec(type(model)).transform(model.config)

    @wraps(stock_forward)
    def forward(*args, labels=None, **kwargs):
        return_dict = kwargs.get("return_dict")
        if (
            not model.training
            or labels is None
            or args
            or not (model.config.return_dict if return_dict is None else return_dict)
            or any(key in kwargs for key in ("logits_to_keep", "shift_labels", "ignore_index", "past_key_values"))
        ):
            if labels is not None:
                kwargs["labels"] = labels
            return stock_forward(*args, **kwargs)

        kwargs.pop("return_dict", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        outputs = model.model(**kwargs)
        loss, metrics = _chunked_causal_loss(
            outputs.last_hidden_state, head.weight, labels, transform, num_items_in_batch
        )
        return _ChunkedMuseOutput(
            loss=loss,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            chunked_loss_metrics=metrics,
        )

    model.forward = forward


def install_frozen_vision_residency(backbone: nn.Module, media_modules: tuple[nn.Module, ...]) -> None:
    """Move an entirely frozen media subgraph at the forward boundary, after Trainer's device placement."""
    if any(param.requires_grad for module in media_modules for param in module.parameters()):
        return
    cpu = torch.device("cpu")

    def place_vision(_module, _args, kwargs):
        pixels = kwargs.get("pixel_values")
        if pixels is None:
            pixels = kwargs.get("pixel_values_videos")
        device = cpu if pixels is None else pixels.device
        moved = False
        for module in media_modules:
            first_param = next(module.parameters(), None)
            if first_param is not None and first_param.device != device:
                module.to(device)
                moved = True
        if moved and device == cpu and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            torch.cuda.empty_cache()

    backbone.register_forward_pre_hook(place_vision, with_kwargs=True)
