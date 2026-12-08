#!/usr/bin/env python
"""Muse Glimmer's instance patches through the composite, PEFT and gradient checkpointing, against eager twins."""

import copy

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model

from halo.models.families import muse_glimmer as patches
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FAMILY = TINY_DENSE_FAMILIES["muse_glimmer"]
LAYERS = 8


class _CudaParameter(torch.nn.Parameter):
    """Reports CUDA for layout selection while retaining CPU storage for the no-GPU test."""

    @property
    def is_cuda(self):
        return True


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(FAMILY).float().train()
    model.config.text_config._attn_implementation = "eager"
    model.config.text_config.use_cache = False
    return model


def _ids():
    return torch.randint(0, 1024, (2, 8), generator=torch.Generator().manual_seed(4))


def _grads(model):
    return {name: parameter.grad for name, parameter in model.named_parameters() if parameter.grad is not None}


def _assert_same_grads(reference, actual):
    expected = _grads(reference)
    received = _grads(actual)
    assert received.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(
            received[name], expected[name], rtol=1e-5, atol=1e-7, msg=lambda m, n=name: f"{n}: {m}"
        )


def _forward(model, ids):
    return model(input_ids=ids, use_cache=False).logits


def _patch_with_spies(model, monkeypatch):
    calls = dict.fromkeys(
        (
            "centered_rms_norm",
            "centered_rms_norm_with_residual",
            "qk_norm_rope",
            "sigmoid_gate",
            "swiglu",
            "fused_swiglu_down_proj",
        ),
        0,
    )
    for name in calls:
        original = getattr(patches, name)

        def counted(*args, _original=original, _name=name, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(patches, name, counted)
    patches.apply_muse_glimmer_pointwise(model)
    return calls


def test_composite_matches_eager_through_gradient_checkpoint_recompute(monkeypatch):
    reference = _model()
    actual = copy.deepcopy(reference)
    reference.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    actual.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    calls = _patch_with_spies(actual, monkeypatch)
    ids = _ids()

    expected_logits = _forward(reference, ids)
    actual_logits = _forward(actual, ids)
    assert torch.equal(actual_logits, expected_logits)
    assert calls == {
        "centered_rms_norm": 2 * LAYERS,
        "centered_rms_norm_with_residual": 2 * LAYERS,
        "qk_norm_rope": LAYERS,
        "sigmoid_gate": LAYERS,
        "swiglu": 0,
        "fused_swiglu_down_proj": LAYERS,
    }

    expected_logits.square().mean().backward()
    actual_logits.square().mean().backward()
    _assert_same_grads(reference, actual)
    assert calls == {
        "centered_rms_norm": 4 * LAYERS,
        "centered_rms_norm_with_residual": 4 * LAYERS,
        "qk_norm_rope": 2 * LAYERS,
        "sigmoid_gate": 2 * LAYERS,
        "swiglu": 0,
        "fused_swiglu_down_proj": 2 * LAYERS,
    }


def test_peft_wrapped_composite_matches_eager_and_keeps_adapter_grads(monkeypatch):
    config = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    reference = get_peft_model(_model(), config)
    actual = copy.deepcopy(reference)
    assert isinstance(actual, PeftModel)
    calls = _patch_with_spies(actual, monkeypatch)
    ids = _ids()

    expected_logits = _forward(reference, ids)
    actual_logits = _forward(actual, ids)
    assert torch.equal(actual_logits, expected_logits)
    expected_logits.square().mean().backward()
    actual_logits.square().mean().backward()
    _assert_same_grads(reference, actual)
    assert any("lora_" in name for name in _grads(actual))
    assert calls == {
        "centered_rms_norm": 2 * LAYERS,
        "centered_rms_norm_with_residual": 2 * LAYERS,
        "qk_norm_rope": LAYERS,
        "sigmoid_gate": LAYERS,
        "swiglu": 0,
        "fused_swiglu_down_proj": LAYERS,
    }


def _warmup_factory_calls(monkeypatch):
    calls = []
    for name in ("randn", "zeros"):
        original = getattr(patches.torch, name)

        def record(*args, _original=original, _name=name, **kwargs):
            calls.append((_name, kwargs.get("dtype")))
            return _original(*args, **kwargs)

        monkeypatch.setattr(patches.torch, name, record)
    return calls


def test_warmup_skips_a_nonfloating_quantized_projection(monkeypatch):
    model = _model()
    model.config.dtype = torch.bfloat16
    patches.apply_muse_glimmer_pointwise(model)
    attention = model.model.language_model.layers[0].self_attn
    attention.q_proj.weight = _CudaParameter(attention.q_proj.weight.detach().to(torch.uint8), requires_grad=False)
    calls = _warmup_factory_calls(monkeypatch)

    patches._warm_attention(model)
    assert calls == []


def test_warmup_uses_bf16_compute_with_fp32_master_projections(monkeypatch):
    model = _model()
    model.config.dtype = torch.bfloat16
    patches.apply_muse_glimmer_pointwise(model)
    attention = model.model.language_model.layers[0].self_attn
    attention.q_proj.weight = _CudaParameter(attention.q_proj.weight.detach().float())
    calls = _warmup_factory_calls(monkeypatch)

    patches._warm_attention(model)
    assert calls and all(dtype is torch.bfloat16 for _, dtype in calls)


def test_warmup_separates_norm_compute_and_master_weight_dtypes(monkeypatch):
    model = _model()
    model.config.dtype = torch.bfloat16
    patches.apply_muse_glimmer_pointwise(model)
    norm = model.model.language_model.layers[0].input_layernorm
    norm.weight = _CudaParameter(norm.weight.detach().float())
    calls = _warmup_factory_calls(monkeypatch)

    patches._warm_centered_norms(model)
    assert calls == [("randn", torch.bfloat16), ("zeros", torch.float32)]


def test_env_off_restores_eager_calls_without_reinstalling(monkeypatch):
    reference = _model()
    actual = copy.deepcopy(reference)
    calls = _patch_with_spies(actual, monkeypatch)
    monkeypatch.setenv("HALO_MUSE_GLIMMER_POINTWISE", "0")

    expected_logits = _forward(reference, _ids())
    actual_logits = _forward(actual, _ids())
    assert torch.equal(actual_logits, expected_logits)
    assert not any(calls.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
