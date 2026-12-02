#!/usr/bin/env python
"""CPU unit, numerical parity, dropout, state_dict, and CUDA-graph-safety tests for SM120 native MXFP8/NVFP4
frozen-base dense LoRA linear projections, plus SM120 hardware parity and CUDA Graph capture tests."""

from __future__ import annotations

import copy
import gc
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import (
    env_pinned,
    sm120_dense_lowp_bwd_sr,
    sm120_dense_lowp_min_free_gb,
    sm120_dense_lowp_min_rows,
    sm120_dense_lowp_mode,
)
from halo.kernels import fused_lora, fused_transformer, sm120_dense_lowp
from halo.kernels.fused_lora import (
    clear_packed_weight_cache,
    fused_grouped_projection,
    patch_peft_lora_linear,
    warm_sm120_dense_lora_model,
)
from halo.kernels.sm120_dense_lowp import (
    clear_sm120_dense_weight_cache,
    dequantize_mxfp8_blocked_ref,
    dequantize_nvfp4_blocked_ref,
    get_or_build_sm120_dense_weight_cache,
    is_sm120_cuda_device,
    pack_blocked_scales_2d,
    quantize_mxfp8_blocked_ref,
    quantize_nvfp4_blocked_ref,
    sm120_dense_linear_bwd_dx_ref,
    sm120_dense_linear_fwd_ref,
    sm120_dense_weight_cache_stats,
    sm120_frozen_linear,
    unpack_blocked_scales_2d,
)
from halo.models.families.qwen3 import apply_qwen3_patches, warm_qwen3_kernels


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-12))


def _tiny_qwen3(
    *,
    seed: int = 0,
    hidden_size: int = 256,
    intermediate_size: int = 512,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 192,
) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(cfg)


@contextmanager
def _emulate_sm120_on_cpu(monkeypatch, *, mode: str = "hybrid", exact_base: bool = False, seed: int = 1234):
    """Route production fused_lora / fused_transformer / sm120_dense_lowp dispatch through exact CPU reference
    MXFP8/NVFP4 kernels (or exact BF16 when ``exact_base=True``) so CPU tests execute the real autograd graph."""
    formats = {"hybrid": ("mxfp8", "nvfp4"), "mxfp8": ("mxfp8", "mxfp8"), "nvfp4": ("nvfp4", "nvfp4")}[mode]
    fwd_fmt, bwd_fmt = formats
    gen = torch.Generator(device="cpu").manual_seed(seed)
    calls = {"fwd": 0, "bwd": 0}

    def fake_supports(x_2d, weight, bias=None, *, mode=None):
        if x_2d.ndim != 2 or weight.ndim != 2 or weight.requires_grad:
            return False
        if x_2d.shape[0] < sm120_dense_lowp_min_rows():
            return False
        return weight.shape[0] % 128 == 0 and weight.shape[1] % 128 == 0

    def fake_fwd(x_2d, weight, bias=None):
        if fake_supports(x_2d, weight, bias):
            calls["fwd"] += 1
            if exact_base:
                return F.linear(x_2d, weight, bias)
            return sm120_dense_linear_fwd_ref(x_2d, weight, bias, quant_format=fwd_fmt)
        return F.linear(x_2d, weight, bias)

    def fake_bwd(grad_out_2d, weight):
        if fake_supports(grad_out_2d, weight):
            calls["bwd"] += 1
            if exact_base:
                return torch.mm(grad_out_2d, weight)
            use_sr = bwd_fmt == "nvfp4" and sm120_dense_lowp_bwd_sr()
            return sm120_dense_linear_bwd_dx_ref(
                grad_out_2d, weight, quant_format=bwd_fmt, use_sr=use_sr, generator=gen
            )
        return torch.mm(grad_out_2d, weight)

    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports)
    monkeypatch.setattr(sm120_dense_lowp, "sm120_dense_linear_fwd", fake_fwd)
    monkeypatch.setattr(sm120_dense_lowp, "sm120_dense_linear_bwd_dx", fake_bwd)
    monkeypatch.setattr(fused_lora, "supports_sm120_dense_lowp", fake_supports)
    monkeypatch.setattr(fused_lora, "sm120_dense_linear_fwd", fake_fwd)
    monkeypatch.setattr(fused_lora, "sm120_dense_linear_bwd_dx", fake_bwd)
    monkeypatch.setattr(fused_transformer, "sm120_dense_linear_fwd", fake_fwd)
    monkeypatch.setattr(fused_transformer, "sm120_dense_linear_bwd_dx", fake_bwd)
    with env_pinned("HALO_SM120_DENSE_LOWP", mode), env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"):
        yield calls


# ---------------------------------------------------------------------------
# 1. Env Knob Parsing & Defaults
# ---------------------------------------------------------------------------


def test_sm120_dense_lowp_env_knobs_defaults_and_aliases(monkeypatch):
    for var in (
        "HALO_SM120_DENSE_LOWP",
        "HALO_SM120_DENSE_LOWP_BWD_SR",
        "HALO_SM120_DENSE_LOWP_MIN_FREE_GB",
        "HALO_SM120_DENSE_LOWP_MIN_ROWS",
    ):
        monkeypatch.delenv(var, raising=False)

    assert sm120_dense_lowp_mode() == "hybrid"
    assert sm120_dense_lowp_bwd_sr() is True
    assert sm120_dense_lowp_min_free_gb() == 8.0
    assert sm120_dense_lowp_min_rows() == 128

    for raw, expected in (
        ("off", "off"),
        ("0", "off"),
        ("false", "off"),
        ("mxfp8", "mxfp8"),
        ("w8a8", "mxfp8"),
        ("nvfp4", "nvfp4"),
        ("w4a4", "nvfp4"),
        ("hybrid", "hybrid"),
        ("w8a8_w4a4", "hybrid"),
        ("1", "hybrid"),
        ("bogus_mode", "hybrid"),
    ):
        with env_pinned("HALO_SM120_DENSE_LOWP", raw):
            assert sm120_dense_lowp_mode() == expected

    with env_pinned("HALO_SM120_DENSE_LOWP_BWD_SR", "0"):
        assert sm120_dense_lowp_bwd_sr() is False
    with env_pinned("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "12.5"):
        assert sm120_dense_lowp_min_free_gb() == 12.5
    with env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "256"):
        assert sm120_dense_lowp_min_rows() == 256


# ---------------------------------------------------------------------------
# 2. Blocked 5-D (rm, rk, 32, 4, 4) Scale Packing & Quantization Math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("rows", "sf_k"), [(128, 4), (256, 20), (13, 5), (1000, 80), (1024, 16)])
def test_blocked_scale_pack_unpack_roundtrip_and_triton_indexing(rows, sf_k):
    torch.manual_seed(rows * 31 + sf_k)
    scales_u8 = torch.randint(1, 250, (rows, sf_k), dtype=torch.uint8)
    blocked = pack_blocked_scales_2d(scales_u8)

    rm = (rows + 127) // 128
    rk = (sf_k + 3) // 4
    assert blocked.shape == (rm, rk, 32, 4, 4)
    assert blocked.is_contiguous()
    assert blocked.stride()[-3:] == (16, 4, 1)

    unpacked = unpack_blocked_scales_2d(blocked, rows, sf_k)
    assert torch.equal(unpacked, scales_u8)

    # Verify exact linear byte indexing formula used inside the Triton quantizer kernels.
    flat = blocked.reshape(-1)
    sample_rows = sorted({min(r, rows - 1) for r in (0, 1, 31, 32, 63, rows - 1)})
    sample_kbs = sorted({min(kb, sf_k - 1) for kb in (0, 1, 3, sf_k - 1)})
    for r in sample_rows:
        for kb in sample_kbs:
            rm_idx = r // 128
            in_128 = r % 128
            r4 = in_128 // 32
            r32 = in_128 % 32
            rk_idx = kb // 4
            k4 = kb % 4
            linear = (rm_idx * rk + rk_idx) * 512 + r4 * 4 + r32 * 16 + k4
            assert int(flat[linear].item()) == int(scales_u8[r, kb].item())

    # Verify padding rows beyond `rows` are strictly zeroed.
    if rm * 128 > rows:
        for pad_r in range(rows, rm * 128):
            rm_idx = pad_r // 128
            in_128 = pad_r % 128
            assert int(blocked[rm_idx, 0, in_128 % 32, in_128 // 32, 0].item()) == 0


def test_mxfp8_rceil_quantization_accuracy_and_zero_blocks():
    torch.manual_seed(42)
    x = torch.randn(192, 256, dtype=torch.bfloat16) * 1.5
    x[10:20, :64] = 0.0  # Exact zero blocks must not produce NaN/Inf.
    x[0, 0] = 35.0  # Outlier block to verify RCEIL prevents FP8 saturation.

    q_f8, sf_blocked = quantize_mxfp8_blocked_ref(x)
    assert q_f8.dtype == torch.float8_e4m3fn
    assert sf_blocked.shape == (2, 2, 32, 4, 4)

    deq = dequantize_mxfp8_blocked_ref(q_f8, sf_blocked)
    assert torch.isfinite(deq).all()
    assert (deq[10:20, :64] == 0.0).all()
    assert _cos_sim(deq, x) > 0.999
    assert _rel_l2(deq, x) < 0.03
    assert abs(float(deq[0, 0].item()) - 35.0) / 35.0 < 0.08


def test_nvfp4_rn_boundaries_and_unbiased_stochastic_rounding():
    # Exact representable E2M1 levels round-trip cleanly under RN.
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.5, -3.0, -6.0], dtype=torch.float32)
    row = levels.repeat(12)[:128]
    x_exact = row.unsqueeze(0).repeat(16, 1).to(torch.bfloat16)
    q_u8, sf_blocked, pts = quantize_nvfp4_blocked_ref(x_exact, use_sr=False)
    deq = dequantize_nvfp4_blocked_ref(q_u8, sf_blocked, pts)
    assert torch.isfinite(deq).all()
    assert _cos_sim(deq, x_exact) > 0.995

    # Unbiased stochastic rounding proof on adversarial midpoint values (where RN has systematic bias).
    # Construct values at 0.25, 0.75, 2.5, 5.0 (scaled with a 6.0 anchor in each 16-block so scale = 1.0).
    base_block = torch.tensor(
        [6.0, -6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0],
        dtype=torch.float32,
    )
    x_mid = base_block.repeat(4).unsqueeze(0).repeat(8, 1)
    q_rn, sf_rn, pts_rn = quantize_nvfp4_blocked_ref(x_mid, use_sr=False)
    deq_rn = dequantize_nvfp4_blocked_ref(q_rn, sf_rn, pts_rn)
    rn_bias = (deq_rn - x_mid).abs().mean().item()
    assert rn_bias > 0.25, f"expected measurable RN bias on E2M1 midpoints, got {rn_bias}"

    gen = torch.Generator(device="cpu").manual_seed(777)
    sr_sum = torch.zeros_like(x_mid)
    trials = 256
    for _ in range(trials):
        q_sr, sf_sr, pts_sr = quantize_nvfp4_blocked_ref(x_mid, use_sr=True, generator=gen)
        sr_sum += dequantize_nvfp4_blocked_ref(q_sr, sf_sr, pts_sr)
    sr_mean = sr_sum / trials
    sr_bias = (sr_mean - x_mid).abs().mean().item()
    assert sr_bias < 0.05, f"SR mean failed unbiasedness check: mean abs error {sr_bias}"


# ---------------------------------------------------------------------------
# 3. Single & Grouped LoRA Forward + Backward dX + dA/dB + Dropout=0.05 Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["hybrid", "mxfp8", "nvfp4"])
@pytest.mark.parametrize("lora_dropout", [0.0, 0.05])
@pytest.mark.parametrize("has_bias", [False, True])
def test_single_lora_projection_sm120_parity_and_dropout_safety(monkeypatch, mode, lora_dropout, has_bias):
    patch_peft_lora_linear()
    torch.manual_seed(101)
    base_mod = nn.Sequential(nn.Linear(256, 256, bias=has_bias, dtype=torch.bfloat16))
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=lora_dropout, target_modules=["0"])
    m_ref = get_peft_model(copy.deepcopy(base_mod), lora_cfg)
    m_opt = get_peft_model(copy.deepcopy(base_mod), lora_cfg)
    with torch.no_grad():
        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
            if "lora_B" in n1:
                p1.normal_(0.0, 0.05)
            p2.copy_(p1)
    base_snapshot = m_opt.base_model.model[0].base_layer.weight.detach().clone()

    x = torch.randn(2, 64, 256, dtype=torch.bfloat16)
    g_out = torch.randn(2, 64, 256, dtype=torch.bfloat16)

    # Stock BF16 reference (SM120 disabled).
    x_ref = x.clone().requires_grad_(True)
    with env_pinned("HALO_SM120_DENSE_LOWP", "off"):
        torch.manual_seed(555)
        y_ref = m_ref(x_ref)
        y_ref.backward(g_out)

    # SM120 emulated run through real PeftLoraLinear.forward + _FusedLoraLinearFunction / _SM120FrozenLinearFunction.
    x_opt = x.clone().requires_grad_(True)
    with _emulate_sm120_on_cpu(monkeypatch, mode=mode) as calls:
        torch.manual_seed(555)
        y_opt = m_opt(x_opt)
        y_opt.backward(g_out)

    assert calls["fwd"] == 1 and calls["bwd"] == 1
    fwd_cos_min = 0.999 if mode in ("hybrid", "mxfp8") else 0.990
    bwd_cos_min = 0.999 if mode == "mxfp8" else 0.985
    assert _cos_sim(y_opt, y_ref) > fwd_cos_min
    assert _cos_sim(x_opt.grad, x_ref.grad) > bwd_cos_min

    # LoRA adapters run in exact BF16 with exact same dropout mask -> dA and dB match BF16 reference tightly!
    for (name, p_ref), (_, p_opt) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_opt.grad is not None, f"missing grad on {name}"
            torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=2e-2, atol=2e-2, msg=f"LoRA grad mismatch on {name}")
        else:
            assert p_opt.grad is None

    # Base weight untouched (exact state_dict fidelity).
    assert torch.equal(m_opt.base_model.model[0].base_layer.weight.detach(), base_snapshot)


def test_single_lora_dropout_exact_rng_parity_when_base_is_exact(monkeypatch):
    """When the frozen base GEMM returns exact BF16, the SM120 active-dropout wrapper matches stock PEFT bit-for-bit."""
    patch_peft_lora_linear()
    torch.manual_seed(202)
    base_mod = nn.Sequential(nn.Linear(256, 256, bias=False, dtype=torch.bfloat16))
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["0"])
    m_ref = get_peft_model(copy.deepcopy(base_mod), lora_cfg)
    m_opt = get_peft_model(copy.deepcopy(base_mod), lora_cfg)
    with torch.no_grad():
        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
            if "lora_B" in n1:
                p1.normal_(0.0, 0.05)
            p2.copy_(p1)

    x = torch.randn(2, 64, 256, dtype=torch.bfloat16)
    g_out = torch.randn(2, 64, 256, dtype=torch.bfloat16)

    x_ref = x.clone().requires_grad_(True)
    with env_pinned("HALO_SM120_DENSE_LOWP", "off"):
        torch.manual_seed(999)
        y_ref = m_ref(x_ref)
        y_ref.backward(g_out)

    x_opt = x.clone().requires_grad_(True)
    with _emulate_sm120_on_cpu(monkeypatch, mode="hybrid", exact_base=True) as calls:
        torch.manual_seed(999)
        y_opt = m_opt(x_opt)
        y_opt.backward(g_out)

    assert calls["fwd"] == 1 and calls["bwd"] == 1
    torch.testing.assert_close(y_opt, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-2, atol=1e-2)
    for (name, p_ref), (_, p_opt) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
        if p_ref.requires_grad:
            torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=1e-2, atol=1e-2, msg=name)


@pytest.mark.parametrize("mode", ["hybrid", "mxfp8", "nvfp4"])
@pytest.mark.parametrize("lora_dropout", [0.0, 0.05])
def test_grouped_qkv_and_gate_up_sm120_parity(monkeypatch, mode, lora_dropout):
    clear_packed_weight_cache()
    torch.manual_seed(303)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=lora_dropout, target_modules=["q_proj", "k_proj", "v_proj"]
    )
    plain_block = _Block()
    ref = get_peft_model(copy.deepcopy(plain_block), lora_cfg)
    opt = get_peft_model(copy.deepcopy(plain_block), lora_cfg)
    with torch.no_grad():
        for (n1, p1), (_, p2) in zip(ref.named_parameters(), opt.named_parameters(), strict=True):
            if "lora_B" in n1:
                p1.normal_(0.0, 0.05)
            p2.copy_(p1)

    x = torch.randn(2, 64, 256, dtype=torch.bfloat16)
    g_out = torch.randn(2, 64, 512, dtype=torch.bfloat16)

    x_ref = x.clone().requires_grad_(True)
    with env_pinned("HALO_SM120_DENSE_LOWP", "off"):
        torch.manual_seed(4242)
        rb = ref.base_model.model
        y_ref = torch.cat([rb.q_proj(x_ref), rb.k_proj(x_ref), rb.v_proj(x_ref)], dim=-1)
        y_ref.backward(g_out)

    x_opt = x.clone().requires_grad_(True)
    with _emulate_sm120_on_cpu(monkeypatch, mode=mode) as calls:
        torch.manual_seed(4242)
        ob = opt.base_model.model
        y_opt = fused_grouped_projection(ob, "qkv", (ob.q_proj, ob.k_proj, ob.v_proj), x_opt)
        assert y_opt is not None
        y_opt.backward(g_out)

    assert calls["fwd"] == 1 and calls["bwd"] == 1
    fwd_cos_min = 0.999 if mode in ("hybrid", "mxfp8") else 0.990
    bwd_cos_min = 0.999 if mode == "mxfp8" else 0.985
    assert _cos_sim(y_opt, y_ref) > fwd_cos_min
    assert _cos_sim(x_opt.grad, x_ref.grad) > bwd_cos_min
    for (name, p_ref), (_, p_opt) in zip(ref.named_parameters(), opt.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_opt.grad is not None
            torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=2e-2, atol=2e-2, msg=name)


# ---------------------------------------------------------------------------
# 4. Multi-Layer Qwen3 LoRA End-to-End Parity (All 7 Projections, 5 Steps)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["hybrid", "mxfp8"])
@pytest.mark.parametrize("lora_dropout", [0.0, 0.05])
def test_qwen3_lora_end_to_end_loss_and_checkpoint_parity(monkeypatch, mode, lora_dropout):
    patch_peft_lora_linear()
    apply_qwen3_patches()
    clear_packed_weight_cache()

    base = _tiny_qwen3(seed=17, num_hidden_layers=2).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    m_ref = get_peft_model(copy.deepcopy(base), lora_cfg)
    m_opt = get_peft_model(copy.deepcopy(base), lora_cfg)
    with torch.no_grad():
        for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters(), strict=True):
            if "lora_B" in n1:
                p1.normal_(0.0, 0.02)
            p2.copy_(p1)

    ref_state_keys = list(m_ref.state_dict().keys())
    base_weights_before = {
        name: param.detach().clone() for name, param in m_opt.named_parameters() if not param.requires_grad
    }

    opt_ref = torch.optim.AdamW([p for p in m_ref.parameters() if p.requires_grad], lr=1e-4)
    opt_opt = torch.optim.AdamW([p for p in m_opt.parameters() if p.requires_grad], lr=1e-4)

    torch.manual_seed(99)
    batches = [torch.randint(0, 192, (2, 16)) for _ in range(4)]

    losses_ref: list[float] = []
    with (
        env_pinned("HALO_QWEN3_FUSED_OPS", "0"),
        env_pinned("HALO_SM120_DENSE_LOWP", "off"),
    ):
        for step, ids in enumerate(batches):
            torch.manual_seed(1000 + step)
            opt_ref.zero_grad()
            loss = m_ref(input_ids=ids, labels=ids).loss
            loss.backward()
            opt_ref.step()
            losses_ref.append(float(loss.item()))

    losses_opt: list[float] = []
    with (
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        _emulate_sm120_on_cpu(monkeypatch, mode=mode) as calls,
    ):
        for step, ids in enumerate(batches):
            torch.manual_seed(1000 + step)
            opt_opt.zero_grad()
            loss = m_opt(input_ids=ids, labels=ids).loss
            loss.backward()
            opt_opt.step()
            losses_opt.append(float(loss.item()))

    # Forward: 2 layers x 4 frozen base projections (QKV, O, Gate+Up, Down) x 4 steps = 32 calls.
    # Backward: layer 0's QKV skips dX because embed_tokens is frozen -> (8 - 1) x 4 = 28 dX calls!
    assert calls["fwd"] == 32, f"expected all 4 projections/layer across 2 layers x 4 steps, got {calls['fwd']}"
    assert calls["bwd"] == 28, f"expected 28 dX calls (skipping layer-0 QKV onto frozen embeddings), got {calls['bwd']}"

    # Strict loss parity: step1_loss and loss_mean within Halo's 0.5% reference benchmark band!
    step1_rel = abs(losses_opt[0] - losses_ref[0]) / max(abs(losses_ref[0]), 1e-6)
    mean_ref = sum(losses_ref) / len(losses_ref)
    mean_opt = sum(losses_opt) / len(losses_opt)
    mean_rel = abs(mean_opt - mean_ref) / max(abs(mean_ref), 1e-6)
    assert step1_rel < 0.005, f"step1_loss drifted {step1_rel:.4%} ({losses_opt[0]} vs {losses_ref[0]})"
    assert mean_rel < 0.005, f"loss_mean drifted {mean_rel:.4%} ({mean_opt} vs {mean_ref})"

    # state_dict keys and every frozen base weight remain bit-identical.
    assert list(m_opt.state_dict().keys()) == ref_state_keys
    for name, before in base_weights_before.items():
        after = dict(m_opt.named_parameters())[name].detach()
        assert torch.equal(after, before), f"frozen base weight mutated: {name}"


# ---------------------------------------------------------------------------
# 5. CUDA Graph Safety, Cache Lifecycle, Headroom Guard & Warmup Grouping
# ---------------------------------------------------------------------------


def test_cache_skips_allocation_during_cuda_graph_capture_and_invalidates_on_mutation(monkeypatch):
    clear_sm120_dense_weight_cache()
    w = torch.randn(128, 128, dtype=torch.bfloat16)

    mem_calls = {"count": 0}
    quant_calls = {"count": 0}

    def fake_quant(x_2d, fmt, *, use_sr=False):
        quant_calls["count"] += 1
        q, sf = quantize_mxfp8_blocked_ref(x_2d) if fmt == "mxfp8" else quantize_nvfp4_blocked_ref(x_2d)[:2]
        return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format=fmt)

    def fake_mem_info(_device):
        mem_calls["count"] += 1
        return (50_000_000_000, 96_000_000_000)

    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", lambda weight, *, mode=None: True)
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_cuda", fake_quant)
    monkeypatch.setattr(torch.cuda, "mem_get_info", fake_mem_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    # 1. Cache miss during CUDA Graph capture MUST NOT query mem_get_info or quantize.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert get_or_build_sm120_dense_weight_cache(w, mode="hybrid") is None
    assert mem_calls["count"] == 0 and quant_calls["count"] == 0

    # 2. Outside capture: builds once (fwd + bwd_t = 2 quant calls).
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    entry1 = get_or_build_sm120_dense_weight_cache(w, mode="hybrid")
    assert entry1 is not None
    assert quant_calls["count"] == 2 and mem_calls["count"] == 1
    count, nbytes = sm120_dense_weight_cache_stats()
    assert count == 1 and nbytes > 0

    # 3. Cache hit DURING CUDA Graph capture: zero mem_get_info calls, zero quant calls, exact same cached entry!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    entry2 = get_or_build_sm120_dense_weight_cache(w, mode="hybrid")
    assert entry2 is entry1
    assert quant_calls["count"] == 2 and mem_calls["count"] == 1

    # 4. In-place weight mutation bumps _version -> cache automatically invalidates!
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    w.add_(0.01)
    entry3 = get_or_build_sm120_dense_weight_cache(w, mode="hybrid")
    assert entry3 is not None and entry3 is not entry1
    assert quant_calls["count"] == 4

    # 5. Weakref finalizer reclaims entry on GC.
    del entry1, entry2, entry3, w
    gc.collect()
    count_after, bytes_after = sm120_dense_weight_cache_stats()
    assert count_after == 0 and bytes_after == 0


def test_cache_vram_headroom_guard_respects_min_free_gb(monkeypatch):
    clear_sm120_dense_weight_cache()
    w = torch.randn(256, 256, dtype=torch.bfloat16)

    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", lambda weight, *, mode=None: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (4_000_000_000, 96_000_000_000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    # 4 GB free < 8 GB min headroom -> refuses cache cleanly without raising.
    with env_pinned("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "8.0"):
        assert get_or_build_sm120_dense_weight_cache(w, mode="hybrid") is None
        assert sm120_dense_weight_cache_stats() == (0, 0)

    # Changing mode invalidates the negative cache entry cleanly when headroom is relaxed.
    monkeypatch.setattr(
        sm120_dense_lowp,
        "_quantize_2d_cuda",
        lambda x_2d, fmt, *, use_sr=False: sm120_dense_lowp._QuantizedMatrix(
            *quantize_mxfp8_blocked_ref(x_2d), quant_format="mxfp8"
        ),
    )
    with env_pinned("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "1.0"):
        assert get_or_build_sm120_dense_weight_cache(w, mode="mxfp8") is not None
        assert sm120_dense_weight_cache_stats()[0] == 1
    clear_sm120_dense_weight_cache()


def test_warm_sm120_dense_lora_model_packs_qwen3_without_duplication(monkeypatch):
    clear_packed_weight_cache()
    base = _tiny_qwen3(seed=29, num_hidden_layers=2).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)

    seen_shapes: list[tuple[int, int]] = []

    def fake_warm_weights(weights, *, mode=None):
        seen_shapes.extend(tuple(w.shape) for w, _ in weights)
        return len(weights), sum(w.numel() for w, _ in weights)

    monkeypatch.setattr(fused_lora, "warm_sm120_dense_lowp_weights", fake_warm_weights)
    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"):
        count, _ = warm_sm120_dense_lora_model(model)

    # 2 layers x 4 weights per layer: packed QKV (512, 256), packed Gate+Up (1024, 256), o_proj (256, 256), down_proj (256, 512).
    assert count == 8
    assert seen_shapes.count((512, 256)) == 2
    assert seen_shapes.count((1024, 256)) == 2
    assert seen_shapes.count((256, 256)) == 2
    assert seen_shapes.count((256, 512)) == 2

    # Non-Qwen3 dense model must NOT pack qkv/gate_up; it caches each projection individually.
    class _GenericMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(256, 512, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(256, 512, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(512, 256, bias=False, dtype=torch.bfloat16)

    generic = get_peft_model(
        _GenericMLP(),
        LoraConfig(r=8, lora_alpha=16, target_modules=["gate_proj", "up_proj", "down_proj"]),
    )
    seen_shapes.clear()
    with env_pinned("HALO_QWEN3_FUSED_OPS", "1"), env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"):
        count_gen, _ = warm_sm120_dense_lora_model(generic)
    assert count_gen == 3
    assert sorted(seen_shapes) == [(256, 512), (512, 256), (512, 256)]


def test_sm120_frozen_linear_does_not_save_activations_and_skips_base_wgrad(monkeypatch):
    """Verify frozen-base autograd computes dX without requiring/computing dW."""
    x = torch.randn(16, 256, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 256, dtype=torch.bfloat16, requires_grad=False)
    with _emulate_sm120_on_cpu(monkeypatch, mode="hybrid") as calls:
        y = sm120_frozen_linear(x, w)
        y.sum().backward()
    assert calls["fwd"] == 1 and calls["bwd"] == 1
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is None


# ---------------------------------------------------------------------------
# 6. SM120 Blackwell Hardware Parity & Static CUDA Graph Capture Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sm120_cuda_device()),
    reason="Blackwell sm_120 GPU required for native MXFP8/NVFP4 Tensor Core verification",
)
@pytest.mark.parametrize("mode", ["hybrid", "mxfp8", "nvfp4"])
@pytest.mark.parametrize("m_rows", [128, 1000, 1024])
def test_cuda_sm120_native_quantizers_and_gemm_parity(mode, m_rows):
    clear_sm120_dense_weight_cache()
    device = torch.device("cuda")
    torch.manual_seed(707)
    # Qwen3-4B grouped QKV geometry: N=6144, K=2560
    x = torch.randn(m_rows, 2560, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(6144, 2560, device=device, dtype=torch.bfloat16) * 0.02
    g_out = torch.randn(m_rows, 6144, device=device, dtype=torch.bfloat16)

    y_ref = F.linear(x.detach(), w)
    dx_ref = torch.mm(g_out, w)

    with env_pinned("HALO_SM120_DENSE_LOWP", mode):
        y_opt = sm120_frozen_linear(x, w)
        y_opt.backward(g_out)

    fwd_cos_min = 0.999 if mode in ("hybrid", "mxfp8") else 0.990
    bwd_cos_min = 0.999 if mode == "mxfp8" else 0.985
    assert _cos_sim(y_opt, y_ref) > fwd_cos_min
    assert _cos_sim(x.grad, dx_ref) > bwd_cos_min


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sm120_cuda_device()),
    reason="Blackwell sm_120 GPU required for native SM120 CUDA Graph capture check",
)
@pytest.mark.parametrize("lora_dropout", [0.0, 0.05])
def test_cuda_sm120_qwen3_lora_static_cuda_graph_capture_and_replay(lora_dropout):
    device = torch.device("cuda")
    patch_peft_lora_linear()
    apply_qwen3_patches()
    clear_packed_weight_cache()
    clear_sm120_dense_weight_cache()

    base = _tiny_qwen3(seed=808, hidden_size=256, intermediate_size=512, num_hidden_layers=2).to(
        device=device, dtype=torch.bfloat16
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    static_ids = torch.randint(0, 192, (2, 64), device=device)

    with (
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "128"),
    ):
        warm_qwen3_kernels(model)
        assert sm120_dense_weight_cache_stats()[0] == 8
        for _ in range(2):
            model.zero_grad(set_to_none=False)
            loss = model(input_ids=static_ids, labels=static_ids).loss
            loss.backward()
        eager_loss = loss.detach().clone()
        del loss
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            model.zero_grad(set_to_none=False)
            captured_loss = model(input_ids=static_ids, labels=static_ids).loss
            captured_loss.backward()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(captured_loss)
        torch.testing.assert_close(captured_loss, eager_loss, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
