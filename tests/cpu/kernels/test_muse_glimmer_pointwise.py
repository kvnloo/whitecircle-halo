#!/usr/bin/env python
"""Muse Glimmer's fused pointwise autograd against the eager modules on CPU, including every BF16 cast boundary."""

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.muse_glimmer import centered_rms_norm, qk_norm_rope, sigmoid_gate, swiglu


def _tensor(shape, seed=0, dtype=torch.bfloat16):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def _leaves(*tensors):
    return [tensor.detach().requires_grad_(True) for tensor in tensors]


def _assert_grads(reference, fused, names):
    for name, expected, actual in zip(names, reference, fused, strict=True):
        assert torch.equal(expected.grad, actual.grad), name


def test_centered_norm_matches_trainable_weight_forward_and_backward_bitwise():
    torch.manual_seed(0)
    reference = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(19, eps=1e-5).to(torch.bfloat16)
    with torch.no_grad():
        reference.weight.copy_(_tensor((19,), seed=2) * 0.02)
    x = _tensor((2, 3, 19), seed=3)
    grad = _tensor((2, 3, 19), seed=4)
    reference_x, fused_x = _leaves(x, x)
    reference_weight = reference.weight
    fused_weight = reference_weight.detach().clone().requires_grad_(True)

    expected = reference(reference_x)
    actual = centered_rms_norm(fused_x, fused_weight, reference.eps)
    assert torch.equal(actual, expected)
    expected.backward(grad)
    actual.backward(grad)
    _assert_grads((reference_x, reference_weight), (fused_x, fused_weight), ("x", "weight"))


def test_centered_norm_matches_with_a_frozen_weight():
    reference = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(17, eps=1e-8).to(torch.bfloat16)
    reference.weight.requires_grad_(False)
    x = _tensor((3, 17), seed=5)
    grad = _tensor((3, 17), seed=6)
    reference_x, fused_x = _leaves(x, x)

    expected = reference(reference_x)
    actual = centered_rms_norm(fused_x, reference.weight, reference.eps)
    assert torch.equal(actual, expected)
    expected.backward(grad)
    actual.backward(grad)
    assert torch.equal(fused_x.grad, reference_x.grad)
    assert reference.weight.grad is None


def test_centered_norm_does_not_round_one_plus_weight_before_the_fp32_multiply():
    """This input distinguishes `(1 + w.float())` from `(1 + w).float()` in BF16."""
    weight = torch.tensor([0.005859375], dtype=torch.bfloat16)
    x = torch.tensor([[1.25, -0.75]], dtype=torch.bfloat16)
    weight_fused = weight.repeat(2).requires_grad_(True)
    fused = centered_rms_norm(x, weight_fused, 1e-5)

    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)
    expected = (normed * (1.0 + weight_fused.float())).type_as(x)
    wrong_cast = (normed * (1.0 + weight_fused).float()).type_as(x)
    assert torch.equal(fused, expected)
    assert not torch.equal(fused, wrong_cast)

    fused.sum().backward()
    expected_weight = weight.repeat(2).requires_grad_(True)
    expected = (normed * (1.0 + expected_weight.float())).type_as(x)
    expected.sum().backward()
    assert torch.equal(weight_fused.grad, expected_weight.grad)


@pytest.mark.parametrize("rope", [False, True], ids=["nope", "rope"])
def test_qk_norm_matches_the_eager_modules_with_and_without_rope(rope):
    eps = 1e-5
    scale = 3.87
    query = _tensor((2, 5, 3, 8), seed=7).transpose(1, 2)
    key = _tensor((2, 5, 2, 8), seed=8).transpose(1, 2)
    cos = _tensor((2, 5, 8), seed=9) if rope else None
    sin = _tensor((2, 5, 8), seed=10) if rope else None
    reference_q, fused_q = _leaves(query, query)
    reference_k, fused_k = _leaves(key, key)
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=eps, with_scale=False)

    expected_q = norm(reference_q) * scale
    expected_k = norm(reference_k)
    if rope:
        expected_q, expected_k = modeling_muse_glimmer.apply_rotary_pos_emb(expected_q, expected_k, cos, sin)
    actual_q, actual_k = qk_norm_rope(fused_q, fused_k, cos, sin, scale, eps)
    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_k, expected_k)

    grad_q = _tensor(expected_q.shape, seed=11)
    grad_k = _tensor(expected_k.shape, seed=12)
    ((expected_q * grad_q).sum() + (expected_k * grad_k).sum()).backward()
    ((actual_q * grad_q).sum() + (actual_k * grad_k).sum()).backward()
    _assert_grads((reference_q, reference_k), (fused_q, fused_k), ("query", "key"))


def test_mixed_bf16_qk_and_fp32_rope_preserve_fp32_products_and_addition():
    eps = 1e-5
    scale = 3.87
    query = _tensor((1, 4, 2, 8), seed=21).transpose(1, 2)
    key = _tensor((1, 4, 2, 8), seed=22).transpose(1, 2)
    cos = _tensor((1, 4, 8), seed=23).float()
    sin = _tensor((1, 4, 8), seed=24).float()
    reference_q, fused_q = _leaves(query, query)
    reference_k, fused_k = _leaves(key, key)
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=eps, with_scale=False)

    normed_q = norm(reference_q) * scale
    normed_k = norm(reference_k)
    expected_q, expected_k = modeling_muse_glimmer.apply_rotary_pos_emb(normed_q, normed_k, cos, sin)
    actual_q, actual_k = qk_norm_rope(fused_q, fused_k, cos, sin, scale, eps)
    assert expected_q.dtype == expected_k.dtype == actual_q.dtype == actual_k.dtype == torch.float32
    assert torch.equal(actual_q, expected_q)
    assert torch.equal(actual_k, expected_k)

    wrong_q = ((normed_q * cos).bfloat16() + (modeling_muse_glimmer.rotate_half(normed_q) * sin).bfloat16()).bfloat16()
    assert not torch.equal(actual_q, wrong_q)
    grad_q = _tensor(expected_q.shape, seed=25).float()
    grad_k = _tensor(expected_k.shape, seed=26).float()
    ((expected_q * grad_q).sum() + (expected_k * grad_k).sum()).backward()
    ((actual_q * grad_q).sum() + (actual_k * grad_k).sum()).backward()
    _assert_grads((reference_q, reference_k), (fused_q, fused_k), ("query", "key"))


def test_sigmoid_attention_gate_matches_forward_and_backward_bitwise():
    attention = _tensor((2, 3, 16), seed=13)
    gate = _tensor((2, 3, 16), seed=14)
    grad = _tensor((2, 3, 16), seed=15)
    reference_attention, fused_attention = _leaves(attention, attention)
    reference_gate, fused_gate = _leaves(gate, gate)

    expected = reference_attention * torch.sigmoid(reference_gate)
    actual = sigmoid_gate(fused_attention, fused_gate)
    assert torch.equal(actual, expected)
    expected.backward(grad)
    actual.backward(grad)
    _assert_grads((reference_attention, reference_gate), (fused_attention, fused_gate), ("attention", "gate"))


def test_swiglu_matches_forward_and_backward_bitwise():
    gate = _tensor((2, 3, 16), seed=16)
    up = _tensor((2, 3, 16), seed=17)
    grad = _tensor((2, 3, 16), seed=18)
    reference_gate, fused_gate = _leaves(gate, gate)
    reference_up, fused_up = _leaves(up, up)

    expected = torch.nn.functional.silu(reference_gate) * reference_up
    actual = swiglu(fused_gate, fused_up)
    assert torch.equal(actual, expected)
    expected.backward(grad)
    actual.backward(grad)
    _assert_grads((reference_gate, reference_up), (fused_gate, fused_up), ("gate", "up"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
