"""CPU-side reference checks for the interpreted Muse Glimmer Triton kernels."""

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels import muse_glimmer as fused


def _tensor(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def _check(findings, name, actual, expected):
    try:
        # Torch and Triton order reductions and transcendental approximations differently; composed RoPE backward can
        # differ by a few BF16 ULP. Indexing, dtype and cast-order mistakes exceed this bound by orders of magnitude.
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.08)
    except AssertionError as error:
        findings.append(f"{name}: {error}")


def _check_centered_norm(findings):
    x = _tensor((2, 19), 31)
    weight = _tensor((19,), 32) * 0.02
    grad = _tensor((2, 19), 33)
    reference = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(19, eps=1e-5).to(torch.bfloat16)
    reference.weight.detach().copy_(weight)
    reference_x = x.detach().requires_grad_(True)
    expected = reference(reference_x)
    expected.backward(grad)

    actual, saved_x, rstd = fused._launch_centered_norm(x, weight, reference.eps)
    dx, dweight = fused._launch_centered_norm_backward(grad, saved_x, weight, rstd, True)
    _check(findings, "centered output", actual, expected)
    _check(findings, "centered dx", dx, reference_x.grad)
    _check(findings, "centered dweight", dweight, reference.weight.grad)


def _check_qk_norm(findings, rope, mixed=False):
    query = _tensor((2, 5, 3, 8), 34).transpose(1, 2)
    key = _tensor((2, 5, 2, 8), 35).transpose(1, 2)
    cos = _tensor((2, 5, 8), 36) if rope else None
    sin = _tensor((2, 5, 8), 37) if rope else None
    if mixed:
        cos = cos.float()
        sin = sin.float()
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
    reference_q = query.detach().requires_grad_(True)
    reference_k = key.detach().requires_grad_(True)
    expected_q = norm(reference_q) * 3.87
    expected_k = norm(reference_k)
    if rope:
        expected_q, expected_k = modeling_muse_glimmer.apply_rotary_pos_emb(expected_q, expected_k, cos, sin)
    grad_q = _tensor(expected_q.shape, 38)
    grad_k = _tensor(expected_k.shape, 39)
    if mixed:
        grad_q = grad_q.float()
        grad_k = grad_k.float()
    ((expected_q * grad_q).sum() + (expected_k * grad_k).sum()).backward()

    actual_q, actual_k, rstd_q, rstd_k = fused._launch_qk_norm_rope(query, key, cos, sin, 3.87, 1e-5)
    dq, dk = fused._launch_qk_norm_rope_backward(grad_q, grad_k, query, key, rstd_q, rstd_k, cos, sin, 3.87)
    label = "mixed rope" if mixed else "rope" if rope else "nope"
    _check(findings, f"{label} query", actual_q, expected_q)
    _check(findings, f"{label} key", actual_k, expected_k)
    _check(findings, f"{label} dq", dq, reference_q.grad)
    _check(findings, f"{label} dk", dk, reference_k.grad)


def _check_gate_and_glu(findings):
    attention = _tensor((2, 16), 40)
    gate = _tensor((2, 16), 41)
    up = _tensor((2, 16), 42)
    grad = _tensor((2, 16), 43)
    reference_attention = attention.detach().requires_grad_(True)
    reference_gate = gate.detach().requires_grad_(True)
    expected = reference_attention * torch.sigmoid(reference_gate)
    expected.backward(grad)
    actual, saved_attention, saved_gate = fused._launch_sigmoid_gate(attention, gate)
    dattention, dgate = fused._launch_sigmoid_gate_backward(grad, saved_attention, saved_gate)
    _check(findings, "gate output", actual, expected)
    _check(findings, "gate dattention", dattention, reference_attention.grad)
    _check(findings, "gate dgate", dgate, reference_gate.grad)

    reference_gate = gate.detach().requires_grad_(True)
    reference_up = up.detach().requires_grad_(True)
    expected = torch.nn.functional.silu(reference_gate) * reference_up
    expected.backward(grad)
    actual, saved_gate, saved_up = fused._launch_swiglu(gate, up)
    dgate, dup = fused._launch_swiglu_backward(grad, saved_gate, saved_up)
    _check(findings, "swiglu output", actual, expected)
    _check(findings, "swiglu dgate", dgate, reference_gate.grad)
    _check(findings, "swiglu dup", dup, reference_up.grad)


def kernel_findings():
    findings = []
    _check_centered_norm(findings)
    _check_qk_norm(findings, False)
    _check_qk_norm(findings, True)
    _check_qk_norm(findings, True, mixed=True)
    _check_gate_and_glu(findings)
    return findings
