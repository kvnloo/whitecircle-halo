"""Compare Muse's chunked loss and frozen vision placement with the upstream composite."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from transformers.loss.loss_utils import ForCausalLMLoss
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.introspection.module_tree import media_module_names
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream import muse_glimmer
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)


def _muse(dtype=torch.float32, *, lora=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        config = MuseGlimmerConfig(
            **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
            text_config={**TINY_MUSE_GLIMMER_TEXT_CONFIG, "output_multiplier": 1 / 26**0.5},
            vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        )
        model = MuseGlimmerForConditionalGeneration(config).to(dtype=dtype)
        if lora:
            model = get_peft_model(
                model, LoraConfig(task_type="CAUSAL_LM", target_modules=r".*language_model.*q_proj", r=2)
            )
    return model.train()


def _forward_with_hidden(model, ids, labels, **kwargs):
    hidden = []

    def retain(_module, _args, outputs):
        hidden.append(outputs.last_hidden_state)
        hidden[-1].retain_grad()

    base = base_transformers_model(model)
    with base.model.register_forward_hook(retain):
        output = model(input_ids=ids, labels=labels, use_cache=False, **kwargs)
    return output, hidden[0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("lora", [False, True], ids=["full-head", "peft"])
@pytest.mark.parametrize("normalized", [False, True], ids=["mean", "num-items"])
@pytest.mark.parametrize("chunk_rows", [None, 3], ids=["default", "forced-multiple"])
def test_chunked_forward_matches_stock_loss_gradients_and_metrics(dtype, lora, normalized, chunk_rows, monkeypatch):
    stock = _muse(dtype, lora=lora)
    candidate = copy.deepcopy(stock)
    base = base_transformers_model(candidate)
    muse_glimmer.install_muse_chunked_loss(base)
    if chunk_rows is not None:
        monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", chunk_rows * base.lm_head.out_features)
    ids = torch.arange(24).reshape(2, 12) + 1
    with torch.no_grad():
        labels = (stock(input_ids=ids, use_cache=False).logits.argmax(dim=-1).roll(1, dims=1) + ids % 2).remainder(
            base.lm_head.out_features
        )
    labels[:, ::3] = LABEL_IGNORE_INDEX
    labels[0, 0] = 9  # The first label of each row must never be scored.
    kwargs = {"num_items_in_batch": torch.tensor(31)} if normalized else {}
    expected, stock_hidden = _forward_with_hidden(stock, ids, labels, **kwargs)
    targets = labels[:, 1:]
    valid = targets != LABEL_IGNORE_INDEX
    shifted = expected.logits[:, :-1]
    expected_hits = ((shifted.argmax(dim=-1) == targets) & valid).sum()
    expected_entropy = (entropy_from_logits(shifted) * valid).sum()
    assert 0 < expected_hits < valid.sum()

    projection_rows = []
    linear = F.linear

    def count_rows(input, weight, bias=None):
        if weight is base.lm_head.weight:
            projection_rows.append(input.size(0))
        return linear(input, weight, bias)

    with patch.object(F, "linear", side_effect=count_rows):
        actual, hidden = _forward_with_hidden(candidate, ids, labels, **kwargs)
    assert actual.logits is None
    if chunk_rows is not None:
        assert max(projection_rows) <= chunk_rows
    assert sum(projection_rows) == valid.sum()
    hits, entropy, count = actual.chunked_loss_metrics
    assert count == valid.sum()
    torch.testing.assert_close(hits, expected_hits, atol=0, rtol=0)
    torch.testing.assert_close(entropy, expected_entropy, atol=1e-5, rtol=0)

    # An external loss scale must be applied before the projection gradients round to BF16.
    (expected.loss * 0.73).backward()
    (actual.loss * 0.73).backward()
    stock_head = base_transformers_model(stock).lm_head
    pairs = {"loss": (actual.loss, expected.loss), "hidden": (hidden.grad, stock_hidden.grad)}
    if lora:
        pairs.update(
            (name, (parameter.grad, reference.grad))
            for (name, parameter), (_, reference) in zip(
                candidate.named_parameters(), stock.named_parameters(), strict=True
            )
            if parameter.requires_grad
        )
    else:
        pairs["head"] = (base.lm_head.weight.grad, stock_head.weight.grad)
    maxima = {name: float((a.detach() - b.detach()).abs().max()) for name, (a, b) in pairs.items()}
    summary = {name: maxima[name] for name in ("loss", "hidden", "head") if name in maxima}
    if lora:
        summary["adapter"] = max(value for name, value in maxima.items() if ".lora_" in name)
    print(dtype, "peft" if lora else "full-head", "num-items" if normalized else "mean", summary)
    for name, (a, b) in pairs.items():
        atol, rtol = (1e-4, 0) if dtype == torch.float32 else (1e-6, 8e-3)
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=f"{name} max diff: {maxima[name]}")


@pytest.mark.parametrize("length", [1, 7])
@pytest.mark.parametrize("num_items", [None, 19])
def test_no_active_labels_preserves_stock_loss_and_zero_grads(length, num_items):
    hidden = torch.randn((2, length, 8), generator=torch.Generator().manual_seed(7)).requires_grad_()
    weight = torch.randn((16, 8), generator=torch.Generator().manual_seed(8)).requires_grad_()
    labels = torch.full((2, length), LABEL_IGNORE_INDEX)
    transform = muse_glimmer.HeadTransform(logit_scale=1 / 26**0.5, softcap=20.0)
    expected = ForCausalLMLoss(transform.scale_logits(F.linear(hidden, weight)), labels, 16, num_items)
    actual, _ = muse_glimmer._chunked_causal_loss(hidden, weight, labels, transform, num_items)
    torch.testing.assert_close(actual, expected, equal_nan=True)
    grads = torch.autograd.grad(actual, (hidden, weight))
    for actual_grad, expected_grad in zip(grads, torch.autograd.grad(expected, (hidden, weight)), strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)


@pytest.mark.parametrize("video", [False, True], ids=["image", "video"])
def test_frozen_media_preserves_muse_pixels_and_eval_logits(video):
    stock = _muse().requires_grad_(False).eval()
    candidate = copy.deepcopy(stock)
    backbone = candidate.model
    media = tuple(backbone.get_submodule(name) for name in media_module_names(backbone))
    muse_glimmer.install_frozen_vision_residency(backbone, media)
    muse_glimmer.install_muse_chunked_loss(candidate)
    config = stock.config
    token = config.video_token_id if video else config.image_token_id
    vision = config.vision_config
    grid = torch.tensor([[1, 4, 4]])
    pixels = torch.randn(
        (16, vision.patch_temporal * 3 * vision.patch_size**2), generator=torch.Generator().manual_seed(4)
    )
    ids = torch.tensor([[1, token, token, token, token, 3, 5]])
    text_ids = ids.masked_fill(ids == token, 2)
    kwargs = (
        {"pixel_values_videos": pixels, "video_grid_thw": grid}
        if video
        else {"pixel_values": pixels, "image_grid_thw": grid}
    )
    expected = stock(input_ids=ids, use_cache=False, **kwargs).logits
    assert not torch.equal(expected, stock(input_ids=ids, use_cache=False).logits)
    torch.testing.assert_close(candidate(input_ids=text_ids).logits, stock(input_ids=text_ids).logits, atol=0, rtol=0)
    torch.testing.assert_close(candidate(input_ids=ids, use_cache=False, **kwargs).logits, expected, atol=0, rtol=0)


class _VirtualLinear(nn.Linear):
    def _apply(self, fn, recurse=True):
        # FakeTensorMode holds weakrefs, so Module._apply cannot use its parameter swap.
        self.weight = nn.Parameter(fn(self.weight), requires_grad=self.weight.requires_grad)
        return self


class _MediaBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = _VirtualLinear(3, 4, bias=False)
        self.multi_modal_projector = _VirtualLinear(4, 5, bias=False)

    def forward(self, *, pixel_values=None):
        if pixel_values is not None:
            return self.multi_modal_projector(self.vision_tower(pixel_values))
        return torch.zeros(1)


@pytest.mark.parametrize("trainable", [False, True])
def test_frozen_vision_is_on_cpu_until_pixels_and_trainable_vision_stays_put(trainable):
    with FakeTensorMode(), torch.no_grad():
        model = _MediaBackbone().requires_grad_(False).to("meta")
        model.multi_modal_projector.requires_grad_(trainable)
        muse_glimmer.install_frozen_vision_residency(model, (model.vision_tower, model.multi_modal_projector))
        model()
        assert {param.device.type for param in model.parameters()} == {"meta" if trainable else "cpu"}
        assert model(pixel_values=torch.zeros(1, 3, device="meta")).device.type == "meta"
        assert {param.device.type for param in model.parameters()} == {"meta"}
        model()
        assert {param.device.type for param in model.parameters()} == {"meta" if trainable else "cpu"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
