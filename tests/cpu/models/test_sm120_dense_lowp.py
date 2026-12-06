#!/usr/bin/env python
"""CPU unit, numerical parity, dropout, state_dict, and CUDA-graph-safety tests for SM120 native MXFP8/NVFP4
frozen-base dense LoRA linear projections, plus SM120 hardware parity and CUDA Graph capture tests."""

from __future__ import annotations

import copy
import gc
import importlib
import sys
import types
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import (
    env_pinned,
    sm120_dense_lowp_bwd_sr,
    sm120_dense_lowp_min_free_gb,
    sm120_dense_lowp_min_rows,
    sm120_dense_lowp_mode,
)
from halo.kernels import fused_lora, fused_transformer, sm120_dense_lowp
from halo.kernels.fused_lora import (
    _packed_weight_cache,
    clear_packed_weight_cache,
    fused_grouped_projection,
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
from halo.models.peft_adapters import patch_peft_lora_linear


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
    calls = {"fwd": 0, "bwd": 0, "bwd_partials": 0}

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

    def fake_bwd(grad_out_2d, weight, *, amax_partials=None):
        if fake_supports(grad_out_2d, weight):
            calls["bwd"] += 1
            if amax_partials is not None:
                calls["bwd_partials"] += 1
            if exact_base:
                return torch.mm(grad_out_2d, weight)
            use_sr = bwd_fmt == "nvfp4" and sm120_dense_lowp_bwd_sr()
            return sm120_dense_linear_bwd_dx_ref(
                grad_out_2d,
                weight,
                quant_format=bwd_fmt,
                use_sr=use_sr,
                generator=gen,
                amax_partials=amax_partials,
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
    q_rn, sf_rn, pts_rn = quantize_nvfp4_blocked_ref(x_mid, use_sr=False, use_four_six=False)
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
            torch.testing.assert_close(
                p_opt.grad, p_ref.grad, rtol=2e-2, atol=2e-2, msg=f"LoRA grad mismatch on {name}"
            )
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
    assert calls["bwd"] == 28, (
        f"expected 28 dX calls (skipping layer-0 QKV onto frozen embeddings), got {calls['bwd']}"
    )

    # Compare both the initial loss and the mean across optimizer steps against BF16.
    step1_rel = abs(losses_opt[0] - losses_ref[0]) / max(abs(losses_ref[0]), 1e-6)
    mean_ref = sum(losses_ref) / len(losses_ref)
    mean_opt = sum(losses_opt) / len(losses_opt)
    mean_rel = abs(mean_opt - mean_ref) / max(abs(mean_ref), 1e-6)
    assert step1_rel < 0.005, f"Initial loss drifted {step1_rel:.4%} ({losses_opt[0]} vs {losses_ref[0]})"
    assert mean_rel < 0.005, f"Mean loss drifted {mean_rel:.4%} ({mean_opt} vs {mean_ref})"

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

    def fake_quant(x_2d, fmt, *, use_sr=False, use_four_six=None):
        quant_calls["count"] += 1
        q, sf = (
            quantize_mxfp8_blocked_ref(x_2d)
            if fmt == "mxfp8"
            else quantize_nvfp4_blocked_ref(x_2d, use_sr=use_sr, use_four_six=use_four_six)[:2]
        )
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


def test_triton_quantize_kernels_avoid_scalar_int_to_calls():
    """Triton ``equal_to_1`` specialization binds specialized scalar args (e.g. ``RK=1`` at ``K=128``) as Python
    ``int``, which has no ``.to()`` method. Verify that every ``@triton.jit`` kernel calling ``<param>.to(...)``
    lists ``<param>`` in ``do_not_specialize``, while specialized kernels widen ``K``/``RK`` via ``tl.zeros``."""
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    src = inspect.getsource(sm120_dense_lowp)
    tree = ast.parse(src)
    checked_kernels = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        jit_dec = None
        for dec in node.decorator_list:
            if (isinstance(dec, ast.Attribute) and dec.attr == "jit") or (
                isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "jit"
            ):
                jit_dec = dec
        if jit_dec is None:
            continue
        checked_kernels += 1
        do_not_spec: set[str] = set()
        if isinstance(jit_dec, ast.Call):
            for kw in jit_dec.keywords:
                if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.List, ast.Tuple)):
                    for elt in kw.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            do_not_spec.add(elt.value)
        param_names = {arg.arg for arg in node.args.args}
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "to"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id in param_names
            ):
                pname = sub.func.value.id
                assert pname in do_not_spec, (
                    f"{node.name} calls `{pname}.to(...)` without listing `{pname}` in do_not_specialize"
                )
        if node.name == "_quantize_2d_mxfp8_blocked_kernel":
            fn_src = ast.unparse(node)
            assert "K.to(" not in fn_src and "RK.to(" not in fn_src
            assert "tl.zeros((), dtype=tl.int64) + K" in fn_src
            assert "tl.zeros((), dtype=tl.int64) + RK" in fn_src
    assert checked_kernels >= 4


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
        lambda x_2d, fmt, *, use_sr=False, use_four_six=None: sm120_dense_lowp._QuantizedMatrix(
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
    seen_lm_head_modes: list[tuple[str, tuple[int, int], bool]] = []

    def fake_warm_weights(weights, *, mode=None, offload_members=None, **_kw):
        if mode in ("mxfp8", "bf16_fwd_mxfp8_bwd"):
            seen_lm_head_modes.extend((mode, tuple(w.shape), offload_members is not None) for w, _ in weights)
            return 0, 0
        seen_shapes.extend(tuple(w.shape) for w, _ in weights)
        return len(weights), sum(w.numel() for w, _ in weights)

    monkeypatch.setattr(fused_lora, "warm_sm120_dense_lowp_weights", fake_warm_weights)
    with (
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        env_pinned("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", "0"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"),
    ):
        count, _ = warm_sm120_dense_lora_model(model)

    # 2 layers x 4 weights per layer: packed QKV (512, 256), packed Gate+Up (1024, 256), o_proj (256, 256), down_proj (256, 512).
    assert count == 8
    assert seen_shapes.count((512, 256)) == 2
    assert seen_shapes.count((1024, 256)) == 2
    assert seen_shapes.count((256, 256)) == 2
    assert seen_shapes.count((256, 512)) == 2
    # Default pre-caches only transposed W^T MXFP8 for frozen lm_head with zero BF16 offload.
    assert seen_lm_head_modes == [("bf16_fwd_mxfp8_bwd", (192, 256), False)]

    # Disabling HALO_LM_HEAD_BF16_FWD_MXFP8_BWD skips lm_head MXFP8 warmup completely.
    seen_lm_head_modes.clear()
    with (
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        env_pinned("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", "0"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "0"),
    ):
        warm_sm120_dense_lora_model(model)
    assert seen_lm_head_modes == []

    # Opt-in HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD=1 takes precedence and offers frozen lm_head to full MXFP8 warmup.
    seen_shapes.clear()
    with (
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        env_pinned("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", "1"),
    ):
        warm_sm120_dense_lora_model(model)
    assert seen_lm_head_modes == [("mxfp8", (192, 256), True)]

    # Trainable lm_head (full SFT) must NEVER be pre-packed into MXFP8.
    seen_lm_head_modes.clear()
    model.base_model.model.lm_head.weight.requires_grad_(True)
    try:
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", "0"),
            env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"),
        ):
            warm_sm120_dense_lora_model(model)
        assert seen_lm_head_modes == []
    finally:
        model.base_model.model.lm_head.weight.requires_grad_(False)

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


def _has_real_pkg(name: str) -> bool:
    mod = sys.modules.get(name)
    if mod is not None:
        return getattr(mod, "__file__", None) is not None
    return importlib.util.find_spec(name) is not None


def _ensure_stub_module(monkeypatch, name: str, attrs: dict[str, object]) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    for k, v in attrs.items():
        if not hasattr(mod, k):
            monkeypatch.setattr(mod, k, v, raising=False)
    return mod


def _import_distributed_sft_trainer(monkeypatch):
    """Import ``DistributedSFTTrainer`` on hosts without CUDA-only packages by stubbing import-time symbols."""
    if not _has_real_pkg("triton"):
        import torch._inductor.compile_fx  # noqa: F401, PLC0415
        from trl import SFTTrainer as _SftTrainer  # noqa: F401, PLC0415

        class _Constexpr:
            def __init__(self, value=None):
                self.value = value

        libdevice_mod = _ensure_stub_module(monkeypatch, "triton.language.extra.libdevice", {"tanh": lambda x: x})
        extra_mod = _ensure_stub_module(monkeypatch, "triton.language.extra", {"libdevice": libdevice_mod})
        tl_mod = _ensure_stub_module(
            monkeypatch, "triton.language", {"constexpr": _Constexpr, "dtype": object, "extra": extra_mod}
        )
        jit_mod = _ensure_stub_module(monkeypatch, "triton.runtime.jit", {"JITFunction": type("JITFunction", (), {})})
        autotuner_mod = _ensure_stub_module(
            monkeypatch, "triton.runtime.autotuner", {"Autotuner": type("Autotuner", (), {})}
        )
        runtime_mod = _ensure_stub_module(monkeypatch, "triton.runtime", {"jit": jit_mod, "autotuner": autotuner_mod})
        errors_mod = _ensure_stub_module(
            monkeypatch, "triton.errors", {"TritonError": type("TritonError", (Exception,), {})}
        )
        _ensure_stub_module(
            monkeypatch,
            "triton",
            {
                "__version__": "0.0.0",
                "jit": lambda fn=None, **_kw: fn if fn is not None else (lambda f: f),
                "autotune": lambda **_kw: lambda f: f,
                "constexpr_function": lambda f: f,
                "Config": lambda *args, **kw: (args, kw),
                "language": tl_mod,
                "runtime": runtime_mod,
                "errors": errors_mod,
            },
        )
    if not _has_real_pkg("gram_newton_schulz"):
        for mod_name, attrs in (
            ("gram_newton_schulz", {"Muon": type("Muon", (torch.optim.Optimizer,), {})}),
            ("gram_newton_schulz.muon", {}),
            ("gram_newton_schulz.muon.muon_utils", {}),
            (
                "gram_newton_schulz.muon.muon_utils.muon_matrix_split_utils",
                {"get_newton_schulz_inputs_from_gradients": lambda *a, **k: ()},
            ),
            ("gram_newton_schulz.muon.muon_utils.muon_opt_utils", {"adjust_lr_rms_norm": lambda *a, **k: 1.0}),
        ):
            _ensure_stub_module(monkeypatch, mod_name, attrs)
    if not _has_real_pkg("liger_kernel"):

        def _noop_liger(*_a, **_k):
            return None

        class _LigerRegistry(dict):
            def get(self, _key, _default=None):
                return _noop_liger

        _ensure_stub_module(monkeypatch, "liger_kernel", {})
        _ensure_stub_module(
            monkeypatch,
            "liger_kernel.transformers",
            {
                "LigerCrossEntropyLoss": type("LigerCrossEntropyLoss", (nn.Module,), {}),
                "LigerRMSNorm": type("LigerRMSNorm", (nn.Module,), {}),
            },
        )
        _ensure_stub_module(
            monkeypatch, "liger_kernel.transformers.auto_model", {"MODEL_TYPE_TO_APPLY_LIGER_FN": _LigerRegistry()}
        )
        _ensure_stub_module(
            monkeypatch,
            "liger_kernel.transformers.functional",
            {"liger_fused_linear_cross_entropy": lambda *a, **k: None},
        )
        _ensure_stub_module(
            monkeypatch, "liger_kernel.transformers.rope", {"liger_rotary_pos_emb": lambda *a, **k: None}
        )
        smolvlm_mod = _ensure_stub_module(monkeypatch, "liger_kernel.transformers.model.smolvlm", {})
        _ensure_stub_module(
            monkeypatch,
            "liger_kernel.transformers.model.loss_utils",
            {"LigerForCausalLMLoss": lambda *a, **k: None, "unpack_cross_entropy_result": lambda x: (x, None, None)},
        )
        out_mod = _ensure_stub_module(
            monkeypatch,
            "liger_kernel.transformers.model.output_classes",
            {
                "LigerCausalLMOutputWithPast": type("LigerCausalLMOutputWithPast", (), {}),
                "LigerMoeCausalLMOutputWithPast": type("LigerMoeCausalLMOutputWithPast", (), {}),
            },
        )
        _ensure_stub_module(
            monkeypatch,
            "liger_kernel.transformers.model",
            {"output_classes": out_mod, "smolvlm": smolvlm_mod},
        )
    if not _has_real_pkg("fla"):
        _ensure_stub_module(monkeypatch, "fla", {})
        _ensure_stub_module(
            monkeypatch,
            "fla.modules",
            {
                "FusedRMSNormGated": type("FusedRMSNormGated", (nn.Module,), {}),
                "l2norm": types.SimpleNamespace(),
            },
        )
    from halo.trainers.sft import DistributedSFTTrainer  # noqa: PLC0415

    return DistributedSFTTrainer


@pytest.mark.parametrize("lora_dropout", [0.0, 0.05])
def test_sft_trainer_post_peft_wrap_prewarms_sm120_before_capture(monkeypatch, tmp_path, lora_dropout):
    """Simulate ``scripts/training/sft.py`` handing ``peft_config`` directly to ``DistributedSFTTrainer``:
    pre-PEFT load warmup caches nothing, then trainer post-PEFT setup packs QKV/Gate+Up, populates all 8 SM120
    weight caches, and precompiles kernels so an immediate CUDA Graph capture hits 100% cache with zero BF16 fallback."""
    distributed_sft_trainer = _import_distributed_sft_trainer(monkeypatch)
    apply_qwen3_patches()
    clear_packed_weight_cache()
    clear_sm120_dense_weight_cache()

    base = _tiny_qwen3(seed=41, num_hidden_layers=2).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    kernel_warms: list[tuple[str, str, bool]] = []
    quack_calls = {"count": 0}
    capturing = {"active": False}

    def fake_supports_weight(weight, *, mode=None):
        return (
            weight.ndim == 2
            and not weight.requires_grad
            and weight.dtype == torch.bfloat16
            and weight.shape[0] % 128 == 0
            and weight.shape[1] % 128 == 0
        )

    def fake_supports_op(x_2d, weight, bias=None, *, mode=None):
        return x_2d.ndim == 2 and x_2d.shape[0] >= sm120_dense_lowp_min_rows() and fake_supports_weight(weight)

    def fake_quant_cuda(x_2d, fmt, *, use_sr=False, use_four_six=None, amax_partials=None):
        if fmt == "mxfp8":
            q, sf = quantize_mxfp8_blocked_ref(x_2d)
            return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="mxfp8")
        q, sf, pts = quantize_nvfp4_blocked_ref(
            x_2d, use_sr=use_sr, use_four_six=use_four_six, amax_partials=amax_partials
        )
        return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="nvfp4", per_tensor_scale=pts)

    def fake_quack_mm(a_q, b_q, *, out_dtype, bias=None):
        quack_calls["count"] += 1
        if a_q.quant_format == "mxfp8":
            a_f = dequantize_mxfp8_blocked_ref(a_q.qdata, a_q.scale)
            b_f = dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale)
        else:
            a_f = dequantize_nvfp4_blocked_ref(a_q.qdata, a_q.scale, a_q.per_tensor_scale)
            b_f = dequantize_nvfp4_blocked_ref(b_q.qdata, b_q.scale, b_q.per_tensor_scale)
        out = torch.mm(a_f, b_f.t())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype)

    def fake_warm_kernels(_device, fwd_fmt, bwd_fmt, *, has_bias):
        kernel_warms.append((fwd_fmt, bwd_fmt, has_bias))

    def guarded_mem_get_info(_device):
        if capturing["active"]:
            raise AssertionError("CUDA Graph capture must never query mem_get_info on pre-warmed weights")
        return (80_000_000_000, 96_000_000_000)

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", fake_supports_weight)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(fused_lora, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_cuda", fake_quant_cuda)
    monkeypatch.setattr(sm120_dense_lowp, "_quack_blockscaled_mm", fake_quack_mm)
    monkeypatch.setattr(sm120_dense_lowp, "_warm_sm120_dense_kernels", fake_warm_kernels)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["active"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", guarded_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    from datasets import Dataset  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.models import WordLevel  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    vocab = {"<pad>": 0, "<eos>": 1, **{f"t{i}": i for i in range(2, 16)}}
    dummy_tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>")),
        pad_token="<pad>",
        eos_token="<eos>",
    )

    sft_args = SFTConfig(
        output_dir=str(tmp_path / "out"),
        use_cpu=True,
        bf16=False,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        per_device_train_batch_size=1,
        max_steps=1,
        report_to="none",
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    train_rows = Dataset.from_list([{"input_ids": [1, 2, 3, 4, 5, 6, 7, 8], "attention_mask": [1] * 8}])

    with (
        env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
        env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
        env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "0"),
    ):
        # Step 1 (model load): pre-PEFT warm_qwen3_kernels sees no PeftLoraLinear -> 0 caches built.
        warm_qwen3_kernels(base)
        assert sm120_dense_weight_cache_stats() == (0, 0)

        # Step 2 (SFT trainer init): TRL wraps PEFT in super().__init__(), then _configure_wrapped_model() warms SM120.
        trainer = distributed_sft_trainer(
            model=base,
            args=sft_args,
            train_dataset=train_rows,
            processing_class=dummy_tok,
            peft_config=lora_cfg,
            parallelism_config=ParallelismConfig(),
        )
        # All 2 layers x 4 projections (QKV, O, Gate+Up, Down) pre-packed & pre-quantized before step 1!
        assert sm120_dense_weight_cache_stats()[0] == 8
        assert len(_packed_weight_cache) == 4  # 2 self_attn (qkv) + 2 mlp (gate_up)
        assert kernel_warms == [("mxfp8", "nvfp4", False)]

        # Step 3 (immediate CUDA Graph capture on step 1): 100% cache hit, zero mem_get_info, zero BF16 fallback!
        capturing["active"] = True
        ids = torch.randint(0, 192, (2, 16))
        loss = trainer.model(input_ids=ids, labels=ids).loss
        loss.backward()
        assert torch.isfinite(loss)
        # 2 layers x 4 fwd (8) + 2 layers x 4 bwd minus layer-0 QKV onto frozen embeddings (7) = 15 native GEMMs.
        assert quack_calls["count"] == 15

    clear_sm120_dense_weight_cache()
    clear_packed_weight_cache()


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
        # 2 layers x 4 projections (QKV, O, Gate+Up, Down) + 1 frozen lm_head backward MXFP8 weight cache = 9.
        assert sm120_dense_weight_cache_stats()[0] == 9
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


def test_nvfp4_four_six_adaptive_scaling_reduces_mse_and_handles_zeros():
    """Adaptive 4/6 block-16 scaling (256.0 E4M3 ceiling) strictly lowers NVFP4 MSE vs fixed max-6 scaling,
    stays finite on all-zero/subnormal blocks, and leaves stochastic-rounded backward strictly unbiased."""
    torch.manual_seed(46)
    x = torch.randn((256, 256), dtype=torch.float32)

    q_std, sf_std, pts_std = quantize_nvfp4_blocked_ref(x, use_sr=False, use_four_six=False)
    q_46, sf_46, pts_46 = quantize_nvfp4_blocked_ref(x, use_sr=False, use_four_six=True)
    deq_std = dequantize_nvfp4_blocked_ref(q_std, sf_std, pts_std)
    deq_46 = dequantize_nvfp4_blocked_ref(q_46, sf_46, pts_46)

    mse_std = float(((deq_std - x) ** 2).mean().item())
    mse_46 = float(((deq_46 - x) ** 2).mean().item())
    assert mse_46 < mse_std * 0.90, f"expected >=10% MSE drop with 4/6 scaling: {mse_46:.6f} vs {mse_std:.6f}"
    # Global ceiling 256 vs 448 gives exact 448/256 = 1.75x larger pts so 4.0-scaled micro-scales never saturate E4M3.
    assert pts_46.item() == pytest.approx(pts_std.item() * (448.0 / 256.0), rel=1e-5)

    # Zero and subnormal blocks stay strictly finite.
    x_zero = torch.zeros((16, 64), dtype=torch.float32)
    x_zero[0, 0] = 1e-42
    qz, sfz, ptsz = quantize_nvfp4_blocked_ref(x_zero, use_sr=False, use_four_six=True)
    deq_z = dequantize_nvfp4_blocked_ref(qz, sfz, ptsz)
    assert torch.isfinite(deq_z).all()

    # Forward NVFP4 GEMM parity improves under 4/6 adaptive scaling.
    w = torch.randn((256, 256), dtype=torch.bfloat16) * 0.05
    act = torch.randn((128, 256), dtype=torch.bfloat16)
    y_ref = F.linear(act, w)
    y_std = sm120_dense_linear_fwd_ref(act, w, quant_format="nvfp4", use_four_six=False)
    y_46 = sm120_dense_linear_fwd_ref(act, w, quant_format="nvfp4", use_four_six=True)
    assert ((y_46.float() - y_ref.float()) ** 2).mean().item() < ((y_std.float() - y_ref.float()) ** 2).mean().item()


def test_exclusive_bf16_offload_standalone_grouped_and_tied_skip():
    """Exclusive standalone and grouped-packed frozen BF16 weights offload to CPU backups with transparent
    ``state_dict``, ``load_state_dict``, and fallback-forward restore, while tied weights are strictly skipped."""
    torch.manual_seed(91)

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(128, 128).to(torch.bfloat16)
            self.q_proj = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
            self.k_proj = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
            self.v_proj = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
            self.o_proj = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
            self.lm_head = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
            # Tie lm_head with embed_tokens (like Qwen3-4B).
            self.lm_head.weight = self.embed.weight

    model = _MiniModel()
    for p in model.parameters():
        p.requires_grad_(False)

    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    # Pack QKV into one contiguous storage rebound into q/k/v views.
    qkv_weights = (model.q_proj.weight, model.k_proj.weight, model.v_proj.weight)
    packed_qkv, _ = fused_lora._cached_packed_weights(model, "qkv", qkv_weights, (None, None, None))
    refcounts = sm120_dense_lowp.compute_storage_refcounts(model)

    try:
        # 1. Tied lm_head/embed_tokens MUST be skipped (refcount == 2).
        assert not sm120_dense_lowp.offload_frozen_bf16_weight(
            model.lm_head.weight, [(model.lm_head, 0, 128)], refcounts, allow_cpu=True
        )
        assert model.embed.weight.untyped_storage().nbytes() == 128 * 128 * 2

        # 2. Standalone exclusive o_proj offloads cleanly to 0 bytes; internal restore hook does NOT block fused_lora.
        assert sm120_dense_lowp.offload_frozen_bf16_weight(
            model.o_proj.weight, [(model.o_proj, 0, 128)], refcounts, allow_cpu=True
        )
        assert model.o_proj.weight.untyped_storage().nbytes() == 0
        assert not fused_lora._has_module_hooks(model.o_proj)

        # 3. Grouped packed QKV offloads cleanly to 0 bytes across all 3 member views.
        assert sm120_dense_lowp.offload_frozen_bf16_weight(
            packed_qkv,
            [(model.q_proj, 0, 128), (model.k_proj, 128, 256), (model.v_proj, 256, 384)],
            refcounts,
            allow_cpu=True,
        )
        assert packed_qkv.untyped_storage().nbytes() == 0
        assert model.q_proj.weight.untyped_storage().nbytes() == 0
        assert model.k_proj.weight.untyped_storage().nbytes() == 0
        assert model.v_proj.weight.untyped_storage().nbytes() == 0
        assert not fused_lora._has_module_hooks(model.q_proj)

        # 4. state_dict() transparently recovers exact bit-identical BF16 tensors for standalone AND every QKV slice!
        recovered_sd = model.state_dict()
        for key, expected in orig_sd.items():
            assert torch.equal(recovered_sd[key], expected), f"state_dict mismatch for {key}"

        # 5. Direct fallback forward on any offloaded linear transparently restores storage and produces exact output.
        x = torch.randn(4, 128, dtype=torch.bfloat16)
        out_o = model.o_proj(x)
        torch.testing.assert_close(out_o, F.linear(x, orig_sd["o_proj.weight"]))
        assert model.o_proj.weight.untyped_storage().nbytes() == 128 * 128 * 2

        out_k = model.k_proj(x)
        torch.testing.assert_close(out_k, F.linear(x, orig_sd["k_proj.weight"]))
        assert packed_qkv.untyped_storage().nbytes() == 384 * 128 * 2
        assert torch.equal(model.q_proj.weight, orig_sd["q_proj.weight"])
        assert torch.equal(model.v_proj.weight, orig_sd["v_proj.weight"])

        # 6. load_state_dict() into an offloaded module cleanly restores storage and writes new values.
        refcounts_after = sm120_dense_lowp.compute_storage_refcounts(model)
        assert sm120_dense_lowp.offload_frozen_bf16_weight(
            model.o_proj.weight, [(model.o_proj, 0, 128)], refcounts_after, allow_cpu=True
        )
        assert model.o_proj.weight.untyped_storage().nbytes() == 0
        new_w = torch.randn_like(orig_sd["o_proj.weight"])
        model.o_proj.load_state_dict({"weight": new_w})
        assert torch.equal(model.o_proj.weight, new_w)
    finally:
        clear_packed_weight_cache(model)


def test_sm120_dense_lowp_skip_edge_layers_pins_edge_layers_to_bf16(monkeypatch):
    """``HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS`` (default ``0``) keeps leading and trailing decoder layers on
    exact resident GPU BF16 cuBLAS (zero quantization, zero offload, O(1) negative cache hit during capture)
    when opted in (``k > 0``) and interior layers exist (``num_layers > 2 * k``)."""
    from halo.env import sm120_dense_lowp_skip_edge_layers  # noqa: PLC0415

    apply_qwen3_patches()
    patch_peft_lora_linear()

    with env_pinned("HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS", ""):
        assert sm120_dense_lowp_skip_edge_layers() == 0

    capturing = {"active": False}
    quack_calls = {"count": 0}

    def fake_supports_weight(weight, *, mode=None):
        return (
            weight.ndim == 2
            and not weight.requires_grad
            and weight.dtype == torch.bfloat16
            and weight.shape[0] % 128 == 0
            and weight.shape[1] % 128 == 0
        )

    def fake_supports_op(x_2d, weight, bias=None, *, mode=None):
        return x_2d.ndim == 2 and x_2d.shape[0] >= 1 and fake_supports_weight(weight)

    def fake_quant_cuda(x_2d, fmt, *, use_sr=False, use_four_six=None, amax_partials=None):
        if fmt == "mxfp8":
            q, sf = quantize_mxfp8_blocked_ref(x_2d)
            return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="mxfp8")
        q, sf, pts = quantize_nvfp4_blocked_ref(
            x_2d, use_sr=use_sr, use_four_six=use_four_six, amax_partials=amax_partials
        )
        return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="nvfp4", per_tensor_scale=pts)

    def fake_quack_mm(a_q, b_q, *, out_dtype, bias=None):
        quack_calls["count"] += 1
        if a_q.quant_format == "mxfp8":
            a_f = dequantize_mxfp8_blocked_ref(a_q.qdata, a_q.scale)
            b_f = dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale)
        else:
            a_f = dequantize_nvfp4_blocked_ref(a_q.qdata, a_q.scale, a_q.per_tensor_scale)
            b_f = dequantize_nvfp4_blocked_ref(b_q.qdata, b_q.scale, b_q.per_tensor_scale)
        out = torch.mm(a_f, b_f.t())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype)

    def guarded_mem_get_info(_device):
        if capturing["active"]:
            raise AssertionError("CUDA Graph capture must never query mem_get_info on warmed or edge-skipped weights")
        return (80_000_000_000, 96_000_000_000)

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", fake_supports_weight)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(fused_lora, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_cuda", fake_quant_cuda)
    monkeypatch.setattr(sm120_dense_lowp, "_quack_blockscaled_mm", fake_quack_mm)
    monkeypatch.setattr(sm120_dense_lowp, "_warm_sm120_dense_kernels", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["active"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", guarded_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    try:
        # 1. 4-layer Qwen3 LoRA with opt-in skip_edge=1: Layers 0 & 3 stay BF16, Layers 1 & 2 (8 weights) run lowp.
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m4 = get_peft_model(_tiny_qwen3(seed=51, num_hidden_layers=4).to(torch.bfloat16), lora_cfg)
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "0"),
            env_pinned("HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
        ):
            count, _ = warm_sm120_dense_lora_model(m4)
            assert count == 8  # Only interior Layers 1 & 2 (2 x 4 projections) cached!
            assert sm120_dense_weight_cache_stats()[0] == 8
            # Verify negative cache entries keep Layer 0 & Layer 3 on BF16 even under capture!
            layers = m4.base_model.model.model.layers
            for edge_idx in (0, 3):
                assert (
                    get_or_build_sm120_dense_weight_cache(layers[edge_idx].self_attn.o_proj.base_layer.weight) is None
                )
                assert get_or_build_sm120_dense_weight_cache(layers[edge_idx].mlp.down_proj.base_layer.weight) is None
            for mid_idx in (1, 2):
                assert (
                    get_or_build_sm120_dense_weight_cache(layers[mid_idx].self_attn.o_proj.base_layer.weight)
                    is not None
                )

            capturing["active"] = True
            quack_calls["count"] = 0
            ids = torch.randint(0, 192, (2, 16))
            loss = m4(input_ids=ids, labels=ids).loss
            loss.backward()
            capturing["active"] = False
            assert torch.isfinite(loss)
            # Only interior Layers 1 & 2 run SM120 lowp: 2 layers x 4 fwd (8) + 2 layers x 4 bwd (8) = 16!
            assert quack_calls["count"] == 16

        # 2. Default (unset -> skip_edge=0) quantizes all 4 layers (16 weights).
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m4_all = get_peft_model(_tiny_qwen3(seed=51, num_hidden_layers=4).to(torch.bfloat16), lora_cfg)
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS", ""),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
        ):
            count_all, _ = warm_sm120_dense_lora_model(m4_all)
            assert count_all == 16

        # 3. 6-layer Qwen3 LoRA with skip_edge=2 skips Layers 0, 1, 4, 5 and caches only Layers 2 & 3 (8 weights).
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m6 = get_peft_model(_tiny_qwen3(seed=52, num_hidden_layers=6).to(torch.bfloat16), lora_cfg)
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS", "2"),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
        ):
            count_k2, _ = warm_sm120_dense_lora_model(m6)
            assert count_k2 == 8

        # 4. Tiny 2-layer model (num_layers <= 2 * k) has no interior layers so skip_edge=1 keeps all 8 weights lowp.
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m2 = get_peft_model(_tiny_qwen3(seed=53, num_hidden_layers=2).to(torch.bfloat16), lora_cfg)
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
        ):
            count_m2, _ = warm_sm120_dense_lora_model(m2)
            assert count_m2 == 8
    finally:
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()


def test_sm120_edge_layer_bf16_reduces_initial_loss_drift(monkeypatch):
    """Keeping edge layers (0 and L-1) on exact BF16 reduces step-1 forward CE drift under MXFP8."""
    apply_qwen3_patches()
    patch_peft_lora_linear()

    torch.manual_seed(60)
    base = _tiny_qwen3(seed=60, num_hidden_layers=6).to(torch.bfloat16)
    with torch.no_grad():
        base.model.embed_tokens.weight.mul_(2.0)
        base.model.embed_tokens.weight[:, :4].mul_(8.0)
        base.model.layers[0].mlp.down_proj.weight.mul_(3.0)
        base.model.layers[-1].mlp.down_proj.weight.mul_(3.0)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    ids = torch.randint(0, 192, (1, 64))

    def fake_supports_weight(weight, *, mode=None):
        return (
            weight.ndim == 2
            and not weight.requires_grad
            and weight.dtype == torch.bfloat16
            and weight.shape[0] % 128 == 0
            and weight.shape[1] % 128 == 0
        )

    def fake_supports_op(x_2d, weight, bias=None, *, mode=None):
        return x_2d.ndim == 2 and x_2d.shape[0] >= 1 and fake_supports_weight(weight)

    def fake_quant_cuda(x_2d, fmt, *, use_sr=False, use_four_six=None, amax_partials=None):
        if fmt == "mxfp8":
            q, sf = quantize_mxfp8_blocked_ref(x_2d)
            return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="mxfp8")
        q, sf, pts = quantize_nvfp4_blocked_ref(
            x_2d, use_sr=use_sr, use_four_six=use_four_six, amax_partials=amax_partials
        )
        return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="nvfp4", per_tensor_scale=pts)

    def fake_quack_mm(a_q, b_q, *, out_dtype, bias=None):
        a_f = dequantize_mxfp8_blocked_ref(a_q.qdata, a_q.scale)
        b_f = dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale)
        out = torch.mm(a_f, b_f.t())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype)

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", fake_supports_weight)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(fused_lora, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_cuda", fake_quant_cuda)
    monkeypatch.setattr(sm120_dense_lowp, "_quack_blockscaled_mm", fake_quack_mm)
    monkeypatch.setattr(sm120_dense_lowp, "_warm_sm120_dense_kernels", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (80_000_000_000, 96_000_000_000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    with env_pinned("HALO_SM120_DENSE_LOWP", "off"), torch.no_grad():
        out_bf16 = base(input_ids=ids, labels=ids)
    loss_bf16 = out_bf16.loss.item()
    logits_bf16 = out_bf16.logits.float()

    losses: dict[int, float] = {}
    logit_rel_l2: dict[int, float] = {}
    try:
        for skip_k in (0, 1, 2):
            clear_sm120_dense_weight_cache()
            clear_packed_weight_cache()
            m = get_peft_model(copy.deepcopy(base), lora_cfg)
            with (
                env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
                env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
                env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
                env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
                env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "0"),
                env_pinned("HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS", str(skip_k)),
                env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
                torch.no_grad(),
            ):
                warm_sm120_dense_lora_model(m)
                out_k = m(input_ids=ids, labels=ids)
                losses[skip_k] = out_k.loss.item()
                logit_rel_l2[skip_k] = (out_k.logits.float() - logits_bf16).norm().item() / logits_bf16.norm().item()
    finally:
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()

    assert logit_rel_l2[2] < logit_rel_l2[1] < logit_rel_l2[0], (
        f"Expected monotonic logit_rel_l2 drop across skip_edge=0,1,2, got {logit_rel_l2}"
    )
    err_skip1 = abs(losses[1] - loss_bf16) / loss_bf16
    assert err_skip1 < 0.005, f"skip_edge=1 initial loss relative error too large: {err_skip1:.6%}"


# ---------------------------------------------------------------------------
# 7. Philox4_32_7 rand4x SR + LDG.E.128 Vectorization, Tails, Safety & SwiGLU Amax Composition
# ---------------------------------------------------------------------------


def test_sm120_nvfp4_philox4x_ldg128_env_toggle(monkeypatch):
    """``HALO_SM120_NVFP4_PHILOX4X_LDG128`` defaults to on, honors all boolean spellings, and keeps default on typos."""
    from halo.env import sm120_nvfp4_philox4x_ldg128_enabled  # noqa: PLC0415

    monkeypatch.delenv("HALO_SM120_NVFP4_PHILOX4X_LDG128", raising=False)
    assert sm120_nvfp4_philox4x_ldg128_enabled() is True

    for raw, expected in (
        ("0", False),
        ("false", False),
        ("off", False),
        ("no", False),
        ("1", True),
        ("true", True),
        ("on", True),
        ("yes", True),
        ("", True),
        ("invalid_spelling", True),
    ):
        with env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", raw):
            assert sm120_nvfp4_philox4x_ldg128_enabled() is expected


def test_philox4x32_7_quads_matches_scalar_triton_reference_and_is_step_deterministic():
    """``_philox4x32_7_quads_u01_ref`` matches scalar 7-round Triton Philox4x32-7 bit-for-bit across positive and
    negative ``int32`` seeds, stays strictly in ``[0, 1)``, and advances cleanly across consecutive seeds."""

    def _scalar_philox4x32_7(seed: int, quad_id: int) -> tuple[float, float, float, float]:
        mask32 = 0xFFFFFFFF
        seed_i32 = ((seed + 0x80000000) & mask32) - 0x80000000
        seed_u64 = seed_i32 & 0xFFFFFFFFFFFFFFFF
        k0 = seed_u64 & mask32
        k1 = (seed_u64 >> 32) & mask32
        c0, c1, c2, c3 = quad_id & mask32, 0, 0, 0
        for _ in range(7):
            p0 = c0 * 0xD2511F53
            p1 = c2 * 0xCD9E8D57
            c0 = (((p1 >> 32) & mask32) ^ c1 ^ k0) & mask32
            c1 = p1 & mask32
            c2 = (((p0 >> 32) & mask32) ^ c3 ^ k1) & mask32
            c3 = p0 & mask32
            k0 = (k0 + 0x9E3779B9) & mask32
            k1 = (k1 + 0xBB67AE85) & mask32
        out = []
        scale_f32 = torch.tensor(4.6566127342e-10, dtype=torch.float32)
        for c_lane in (c0, c1, c2, c3):
            nonneg = (c_lane ^ mask32) if c_lane >= 0x80000000 else c_lane
            out.append(float((torch.tensor(nonneg, dtype=torch.float32) * scale_f32).item()))
        return (out[0], out[1], out[2], out[3])

    rows, rk = 5, 2
    for seed in (0, 1, 42, -1, -123456789, 2**31 - 1):
        u = sm120_dense_lowp._philox4x32_7_quads_u01_ref(seed, rows, rk, torch.device("cpu"))
        assert u.shape == (rows, rk * 64)
        assert u.dtype == torch.float32
        assert bool(((u >= 0.0) & (u < 1.0)).all().item())
        # Verify exact bit-for-bit equality against scalar Philox4x32-7 on sampled quads.
        for r in (0, 2, rows - 1):
            for q in (0, 1, 7, rk * 16 - 1):
                qid = r * (rk * 16) + q
                expected = _scalar_philox4x32_7(seed, qid)
                actual = tuple(float(u[r, 4 * q + lane].item()) for lane in range(4))
                assert actual == expected, f"Philox4x32-7 mismatch at seed={seed}, r={r}, q={q}"

    # Determinism: same seed reproduces bit-identical outputs; consecutive steps (seed -> seed+1) differ cleanly.
    x = torch.randn((16, 128), dtype=torch.bfloat16)
    q1a, sf1a, pts1a = quantize_nvfp4_blocked_ref(x, use_sr=True, sr_seed=101)
    q1b, sf1b, pts1b = quantize_nvfp4_blocked_ref(x, use_sr=True, sr_seed=101)
    q2, sf2, pts2 = quantize_nvfp4_blocked_ref(x, use_sr=True, sr_seed=102)
    assert torch.equal(q1a, q1b) and torch.equal(sf1a.view(torch.uint8), sf1b.view(torch.uint8))
    assert torch.equal(pts1a, pts1b)
    assert torch.equal(sf1a.view(torch.uint8), sf2.view(torch.uint8))
    assert torch.equal(pts1a, pts2)
    assert not torch.equal(q1a, q2), "consecutive SR seeds must yield distinct stochastic rounding draws"


def test_philox4x32_7_nvfp4_sr_unbiased_expectation_midpoints_and_gaussian():
    """Verify exact unbiasedness of 7-round ``Philox4_32_7`` NVFP4 SR across consecutive step seeds on both
    adversarial E2M1 midpoints and realistic BF16 Gaussian gradients."""
    # 1. Adversarial E2M1 midpoints anchored at +-6.0 (exact scale=1.0 -> zero E4M3 scale clipping).
    base_block = torch.tensor(
        [6.0, -6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0],
        dtype=torch.float32,
    )
    x_mid = base_block.repeat(4).unsqueeze(0).repeat(8, 1)
    acc_mid = torch.zeros_like(x_mid, dtype=torch.float64)
    n_steps = 256
    for step_seed in range(1, n_steps + 1):
        q, sf, pts = quantize_nvfp4_blocked_ref(x_mid, use_sr=True, sr_seed=step_seed)
        acc_mid += dequantize_nvfp4_blocked_ref(q, sf, pts).double()
    mean_mid = (acc_mid / n_steps).float()
    mid_bias = float((mean_mid - x_mid).abs().mean().item())
    assert mid_bias < 0.05, f"Philox4_32_7 midpoint SR mean drifted: {mid_bias}"

    # 2. Realistic BF16 Gaussian backward gradient tensor across 128 consecutive step seeds.
    gen = torch.Generator(device="cpu").manual_seed(2026)
    x_bf16 = torch.randn((32, 128), generator=gen, dtype=torch.bfloat16)
    acc_g = torch.zeros((32, 128), dtype=torch.float64)
    for step_seed in range(1, 129):
        q, sf, pts = quantize_nvfp4_blocked_ref(x_bf16, use_sr=True, sr_seed=step_seed)
        acc_g += dequantize_nvfp4_blocked_ref(q, sf, pts).double()
    mean_g = (acc_g / 128).float()
    assert _cos_sim(mean_g, x_bf16) > 0.9994
    assert _rel_l2(mean_g, x_bf16) < 0.03


@pytest.mark.parametrize(
    ("m_rows", "k_cols"),
    [(1, 1), (3, 5), (7, 13), (17, 19), (33, 65), (70, 134), (70, 152), (129, 193)],
)
def test_philox4x32_7_nvfp4_non_aligned_tails_exact_zero_pad_and_unbiased(m_rows: int, k_cols: int):
    """Non-multiple-of-4/8/16/64 column and row tails must never pollute valid blocks, must emit strictly zero
    nibbles in tail columns and zero blocked scales in padding rows, and stay unbiased under Philox4_32_7 SR."""
    gen = torch.Generator(device="cpu").manual_seed(m_rows * 97 + k_cols * 13)
    x = (torch.randn((m_rows, k_cols), generator=gen) * 1.5).to(torch.bfloat16)
    rm = (m_rows + 127) // 128
    rk = (k_cols + 63) // 64
    cols_pad = rk * 64

    # RTNE (4/6) and SR (Philox4_32_7) both produce exact shapes and zero padding outside (m_rows, k_cols).
    for use_sr in (False, True):
        q_u8, sf_blocked, pts = quantize_nvfp4_blocked_ref(x, use_sr=use_sr, sr_seed=(7 if use_sr else None))
        assert q_u8.shape == (m_rows, rk * 32)
        assert sf_blocked.shape == (rm, rk, 32, 4, 4)
        assert pts.shape == (1,) and torch.isfinite(pts).all()
        deq_full = dequantize_nvfp4_blocked_ref(q_u8, sf_blocked, pts)
        assert deq_full.shape == (m_rows, cols_pad)
        assert torch.isfinite(deq_full).all()
        # Tail columns [k_cols:cols_pad] must be identically zero (even under stochastic rounding!).
        if cols_pad > k_cols:
            assert torch.all(deq_full[:, k_cols:] == 0.0), f"non-zero tail column for {(m_rows, k_cols)}, sr={use_sr}"
        # Padding rows [m_rows:rm*128] in blocked SF must be strictly zero.
        unpacked_all = unpack_blocked_scales_2d(sf_blocked, rm * 128, rk * 4)
        if rm * 128 > m_rows:
            assert torch.all(unpacked_all[m_rows:].view(torch.uint8) == 0)

    # Multi-step Philox4_32_7 SR average on unaligned tail converges closely to x.
    if m_rows * k_cols >= 64:
        acc = torch.zeros((m_rows, k_cols), dtype=torch.float64)
        for seed in range(1, 129):
            q, sf, pts = quantize_nvfp4_blocked_ref(x, use_sr=True, sr_seed=seed)
            acc += dequantize_nvfp4_blocked_ref(q, sf, pts, cols=k_cols).double()
        mean_dq = (acc / 128).float()
        assert _cos_sim(mean_dq, x) > 0.998


@pytest.mark.parametrize(
    "case",
    ["all_pos_zero", "all_neg_zero", "mixed_signed_zero", "subnormal", "pos_inf", "neg_inf", "nan", "nan_and_inf"],
)
def test_philox4x32_7_nvfp4_special_floats_and_swiglu_partial_amax_safety(case: str):
    """Verify NaN, +-Inf, +0.0, -0.0, mixed signed zero, and subnormals behave identically across full scan and
    SwiGLU partial-amax handoff under Philox4_32_7 SR."""
    from halo.kernels.fused_transformer import _collect_swiglu_bwd_amax_partials_ref  # noqa: PLC0415

    x = torch.zeros((17, 134), dtype=torch.bfloat16)
    if case == "all_pos_zero":
        x.fill_(0.0)
    elif case == "all_neg_zero":
        x.fill_(-0.0)
    elif case == "mixed_signed_zero":
        x[:, 1::2] = -0.0
    elif case == "subnormal":
        x[0, 0] = torch.tensor(1e-38, dtype=torch.bfloat16)
    elif case == "pos_inf":
        x[0, 0] = float("inf")
        x[1, 1] = 2.0
    elif case == "neg_inf":
        x[-1, -1] = float("-inf")
        x[1, 1] = -2.0
    elif case == "nan":
        x[5, 19] = float("nan")
        x[0, 0] = 3.0
    elif case == "nan_and_inf":
        x[0, 0] = float("inf")
        x[-1, -1] = float("nan")

    q_full, sf_full, pts_full = quantize_nvfp4_blocked_ref(x, use_sr=True, sr_seed=19)
    # Emulate SwiGLU partial-amax handoff on the exact same post-BF16 tensor (even width required by SwiGLU split).
    half = x.shape[1] // 2
    partials = _collect_swiglu_bwd_amax_partials_ref(x[:, :half], x[:, half:])
    q_part, sf_part, pts_part = quantize_nvfp4_blocked_ref(x, use_sr=True, sr_seed=19, amax_partials=partials)

    if case in ("nan", "nan_and_inf"):
        assert torch.isnan(pts_full).item() and torch.isnan(pts_part).item()
    elif case in ("pos_inf", "neg_inf"):
        assert torch.isinf(pts_full).item() and pts_full.item() > 0
        assert torch.isinf(pts_part).item() and pts_part.item() > 0
    else:
        assert torch.equal(pts_full, pts_part)
        assert torch.equal(q_full, q_part)
        assert torch.equal(sf_full.view(torch.uint8), sf_part.view(torch.uint8))
        deq = dequantize_nvfp4_blocked_ref(q_full, sf_full, pts_full, cols=x.shape[1])
        assert torch.isfinite(deq).all()
        if case in ("all_pos_zero", "all_neg_zero", "mixed_signed_zero"):
            assert torch.all(deq == 0.0)
            assert torch.equal(pts_full, torch.tensor([1e-12], dtype=torch.float32))


def test_nvfp4_cuda_launch_contract_alignment_flags_toggle_and_swiglu_partials(monkeypatch):
    """Verify ``compute_nvfp4_per_tensor_scale`` and ``_quantize_2d_cuda`` pass exact ``LDG.E.128`` alignment hints,
    ``USE_PHILOX4X`` toggle flags, and compose cleanly with SwiGLU ``amax_partials`` without rescanning."""
    amax_calls: list[dict[str, object]] = []
    partial_calls: list[dict[str, object]] = []
    quant_calls: list[dict[str, object]] = []

    class _FakeKernel:
        def __init__(self, log: list[dict[str, object]]):
            self._log = log

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self._log.append({"grid": grid, "args": args, "kwargs": kwargs})

            return _launch

    class _FakeCudaTensor:
        def __init__(self, t: torch.Tensor, *, ptr: int):
            self._t = t
            self._ptr = ptr
            self.device = t.device
            self.dtype = t.dtype
            self.shape = t.shape
            self.ndim = t.ndim

        @property
        def is_cuda(self) -> bool:
            return True

        def contiguous(self):
            return self

        def numel(self) -> int:
            return self._t.numel()

        def element_size(self) -> int:
            return self._t.element_size()

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self, dim: int | None = None):
            return self._t.stride() if dim is None else self._t.stride(dim)

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_fused_nvfp4_amax_pts_kernel", _FakeKernel(amax_calls), raising=False)
    monkeypatch.setattr(
        sm120_dense_lowp, "_reduce_nvfp4_amax_partials_pts_kernel", _FakeKernel(partial_calls), raising=False
    )
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_nvfp4_blocked_kernel", _FakeKernel(quant_calls), raising=False)
    monkeypatch.setattr(
        sm120_dense_lowp,
        "_get_nvfp4_amax_scratch",
        lambda dev: (torch.empty((256,), dtype=torch.float32), torch.zeros((1,), dtype=torch.int32)),
    )
    seed_t = torch.tensor([1], dtype=torch.int32)
    monkeypatch.setattr(sm120_dense_lowp, "_get_sr_seed_counter", lambda dev: seed_t)

    # 1. Aligned Qwen3 shape [128, 2560], toggle ON -> ALIGNED_N8=True, ALIGNED_XM=True, ALIGNED_K8=True, ALIGNED_K64=True, USE_PHILOX4X=True.
    x_aligned = _FakeCudaTensor(torch.zeros((128, 2560), dtype=torch.bfloat16), ptr=4096)
    with env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", "1"), env_pinned("HALO_SM120_FUSED_NVFP4_AMAX", "1"):
        sm120_dense_lowp._quantize_2d_cuda(x_aligned, "nvfp4", use_sr=True)
    assert len(amax_calls) == 1 and amax_calls[-1]["kwargs"]["ALIGNED_N8"] is True
    assert amax_calls[-1]["kwargs"]["INC_SEED"] is True
    assert len(quant_calls) == 1
    qkw = quant_calls[-1]["kwargs"]
    assert qkw["USE_SR"] is True and qkw["USE_PHILOX4X"] is True
    assert qkw["ALIGNED_XM"] is True and qkw["ALIGNED_K8"] is True and qkw["ALIGNED_K64"] is True
    assert quant_calls[-1]["grid"] == (4, 40)

    # 2. Same aligned shape, toggle OFF -> all LDG128/Philox4x flags cleanly disabled for 1-flag A/B!
    with env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", "0"), env_pinned("HALO_SM120_FUSED_NVFP4_AMAX", "1"):
        sm120_dense_lowp._quantize_2d_cuda(x_aligned, "nvfp4", use_sr=True)
    assert amax_calls[-1]["kwargs"]["ALIGNED_N8"] is False
    qkw_off = quant_calls[-1]["kwargs"]
    assert qkw_off["USE_PHILOX4X"] is False and qkw_off["ALIGNED_XM"] is False and qkw_off["ALIGNED_K8"] is False

    # 3. Unaligned tail [17, 19] -> ALIGNED_N8=False, ALIGNED_XM=False, ALIGNED_K8=False, ALIGNED_K64=False, USE_PHILOX4X=True, rk=1!
    x_tail = _FakeCudaTensor(torch.zeros((17, 19), dtype=torch.bfloat16), ptr=4096)
    with env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", "1"), env_pinned("HALO_SM120_FUSED_NVFP4_AMAX", "1"):
        out_tail = sm120_dense_lowp._quantize_2d_cuda(x_tail, "nvfp4", use_sr=True)
    assert amax_calls[-1]["kwargs"]["ALIGNED_N8"] is False
    qkw_tail = quant_calls[-1]["kwargs"]
    assert qkw_tail["USE_PHILOX4X"] is True
    assert qkw_tail["ALIGNED_XM"] is False and qkw_tail["ALIGNED_K8"] is False and qkw_tail["ALIGNED_K64"] is False
    assert quant_calls[-1]["grid"] == (4, 1)
    assert out_tail.qdata.shape == (17, 32) and out_tail.scale.shape == (1, 1, 32, 4, 4)

    # 4. Misaligned pointer (ptr % 16 != 0) on aligned shape -> ALIGNED_N8=False, ALIGNED_XM=False, ALIGNED_K8=True.
    x_unaligned_ptr = _FakeCudaTensor(torch.zeros((128, 256), dtype=torch.bfloat16), ptr=4098)
    with env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", "1"), env_pinned("HALO_SM120_FUSED_NVFP4_AMAX", "1"):
        sm120_dense_lowp._quantize_2d_cuda(x_unaligned_ptr, "nvfp4", use_sr=True)
    assert amax_calls[-1]["kwargs"]["ALIGNED_N8"] is False
    assert quant_calls[-1]["kwargs"]["ALIGNED_XM"] is False
    assert quant_calls[-1]["kwargs"]["ALIGNED_K8"] is True

    # 5. Composition with SwiGLU partial amax: skips full-tensor amax scan, runs partial reducer with INC_SEED=True,
    #    and still quantizes dY with LDG.E.128 + Philox4_32_7!
    amax_count_before = len(amax_calls)
    partials = torch.ones((16,), dtype=torch.float32)
    with (
        env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", "1"),
        env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", "1"),
    ):
        sm120_dense_lowp._quantize_2d_cuda(x_aligned, "nvfp4", use_sr=True, amax_partials=partials)
    assert len(amax_calls) == amax_count_before, "SwiGLU partial amax path must skip full-tensor amax scan"
    assert len(partial_calls) == 1 and partial_calls[-1]["kwargs"]["INC_SEED"] is True
    assert quant_calls[-1]["kwargs"]["USE_PHILOX4X"] is True and quant_calls[-1]["kwargs"]["ALIGNED_XM"] is True


def test_triton_nvfp4_and_amax_kernels_static_philox4x_and_ldg128_contract():
    """Verify statically that NVFP4 quantizer and fused amax kernels use 7-round ``tl.rand4x``, ``tl.multiple_of``,
    ``do_not_specialize``, zero-barrier vector max with NaN preservation, and intact SwiGLU partial reducer."""
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    tree = ast.parse(inspect.getsource(sm120_dense_lowp))

    def _find_fn(name: str) -> ast.FunctionDef:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
        raise AssertionError(f"missing kernel {name}")

    q_src = ast.unparse(_find_fn("_quantize_2d_nvfp4_blocked_kernel"))
    a_src = ast.unparse(_find_fn("_fused_nvfp4_amax_pts_kernel"))
    p_src = ast.unparse(_find_fn("_reduce_nvfp4_amax_partials_pts_kernel"))

    assert "tl.rand4x(" in q_src and "n_rounds=7" in q_src
    assert "tl.multiple_of(" in q_src and "do_not_specialize" in q_src
    assert "USE_PHILOX4X" in q_src and "ALIGNED_XM" in q_src and "ALIGNED_K8" in q_src and "ALIGNED_K64" in q_src
    assert "tl.multiple_of(" in a_src and "ALIGNED_N8" in a_src and "local_max_vec" in a_src
    assert "atomic_xchg(done_counter_ptr, 0" in a_src and "if INC_SEED:" in a_src
    assert "INC_SEED" in p_src and "partials_ptr" in p_src


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sm120_cuda_device()),
    reason="Blackwell sm_120 GPU required for Philox4_32_7 + LDG.E.128 hardware verification",
)
def test_cuda_sm120_philox4x_ldg128_parity_tails_and_cuobjdump_sass():
    """Verify SM120 GPU parity (bit-exact Philox4_32_7 vs CPU ref, 0-ULP RTNE/4-6 toggle parity, tail safety,
    CUDA Graph replay seed increment) and assert ``LDG.E.128`` / zero ``LDG.E.U16`` / ``STACK:0`` via ``cuobjdump``."""
    import re  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import triton  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    device = torch.device("cuda")
    torch.manual_seed(4242)
    for m_rows, k_cols in ((128, 256), (70, 152), (17, 19)):
        x = torch.randn((m_rows, k_cols), device=device, dtype=torch.bfloat16)
        # 1. Bit-exact RTNE 4/6 parity between toggle ON and toggle OFF.
        with env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", "1"):
            q_on = sm120_dense_lowp._quantize_2d_cuda(x, "nvfp4", use_sr=False, use_four_six=True)
        with env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", "0"):
            q_off = sm120_dense_lowp._quantize_2d_cuda(x, "nvfp4", use_sr=False, use_four_six=True)
        assert torch.equal(q_on.qdata, q_off.qdata)
        assert torch.equal(q_on.scale.view(torch.uint8), q_off.scale.view(torch.uint8))
        assert torch.equal(q_on.per_tensor_scale, q_off.per_tensor_scale)

        # 2. Bit-exact Philox4_32_7 SR parity vs CPU reference!
        seed_counter = sm120_dense_lowp._get_sr_seed_counter(device)
        seed_counter.fill_(10)
        with env_pinned("HALO_SM120_NVFP4_PHILOX4X_LDG128", "1"):
            q_gpu = sm120_dense_lowp._quantize_2d_cuda(x, "nvfp4", use_sr=True)
        assert int(seed_counter.item()) == 11
        q_ref, sf_ref, pts_ref = quantize_nvfp4_blocked_ref(x.cpu(), use_sr=True, sr_seed=11)
        assert torch.equal(q_gpu.qdata.cpu(), q_ref)
        assert torch.equal(q_gpu.scale.cpu().view(torch.uint8), sf_ref.view(torch.uint8))
        torch.testing.assert_close(q_gpu.per_tensor_scale.cpu(), pts_ref, rtol=1e-6, atol=1e-12)

    if shutil.which("cuobjdump") is not None:
        target = GPUTarget("cuda", 120, 32)
        sig_q = {
            "x_ptr": "*bf16",
            "pts_ptr": "*fp32",
            "q_ptr": "*u8",
            "sf_ptr": "*fp8e4nv",
            "sr_seed_ptr": "*i32",
            "M": "i32",
            "K": "i32",
            "RK": "i32",
            "stride_xm": "i32",
        }
        attrs_q = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig_q.items()) if v.startswith("*")}
        for variant_name, consts_q in (
            (
                "bwd_sr_k64",
                {
                    "USE_SR": True,
                    "USE_FOUR_SIX": False,
                    "USE_PHILOX4X": True,
                    "ALIGNED_XM": True,
                    "ALIGNED_K8": True,
                    "ALIGNED_K64": True,
                },
            ),
            (
                "bwd_sr_k8_tail",
                {
                    "USE_SR": True,
                    "USE_FOUR_SIX": False,
                    "USE_PHILOX4X": True,
                    "ALIGNED_XM": True,
                    "ALIGNED_K8": True,
                    "ALIGNED_K64": False,
                },
            ),
            (
                "fwd_46_k64",
                {
                    "USE_SR": False,
                    "USE_FOUR_SIX": True,
                    "USE_PHILOX4X": True,
                    "ALIGNED_XM": True,
                    "ALIGNED_K8": True,
                    "ALIGNED_K64": True,
                },
            ),
        ):
            comp_q = triton.compile(
                ASTSource(
                    sm120_dense_lowp._quantize_2d_nvfp4_blocked_kernel,
                    sig_q,
                    consts_q,
                    attrs_q,
                ),
                target=target,
                options={"num_warps": 4, "num_stages": 2},
            )
            with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
                f.write(comp_q.asm["cubin"])
                f.flush()
                res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
                sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
            assert "STACK:0" in res and "LOCAL:0" in res, f"nvfp4 {variant_name} spilled:\n{res}"
            assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) >= 2, (
                f"nvfp4 {variant_name} missing LDG.E.128"
            )
            assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.U16", sass)) == 0, (
                f"nvfp4 {variant_name} emitted scalar LDG.E.U16"
            )
            assert len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.(?:64|128)", sass)) >= 1, (
                f"nvfp4 {variant_name} missing STG.E.64/128"
            )

        sig_a = {
            "x_ptr": "*bf16",
            "partial_amax_ptr": "*fp32",
            "done_counter_ptr": "*i32",
            "pts_out_ptr": "*fp32",
            "seed_counter_ptr": "*i32",
            "numel": "i32",
            "num_ctas": "i32",
            "inv_denom": "fp32",
            "min_pts": "fp32",
        }
        attrs_a = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig_a.items()) if v.startswith("*")}
        comp_a = triton.compile(
            ASTSource(
                sm120_dense_lowp._fused_nvfp4_amax_pts_kernel,
                sig_a,
                {"INC_SEED": True, "BLOCK_SIZE": 4096, "MAX_CTAS": 256, "ALIGNED_N8": True},
                attrs_a,
            ),
            target=target,
            options={"num_warps": 8, "num_stages": 2},
        )
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(comp_a.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"fused_nvfp4_amax spilled:\n{res}"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) >= 2, "fused_nvfp4_amax missing LDG.E.128"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.U16", sass)) == 0, "fused_nvfp4_amax emitted scalar LDG.E.U16"


def test_sm120_nvfp4_multiple_of_attaches_to_extsi_not_zero_add():
    """Guard against MLIR ``0 + x`` folding stripping ``tt.divisibility`` from ``tl.multiple_of`` in SM120 NVFP4
    Triton kernels (which causes ``LDG.E.128`` to silently regress to 16 scalar ``LDG.E.U16`` loads)."""
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    src = inspect.getsource(sm120_dense_lowp)
    tree = ast.parse(src)
    targets = {
        "_quantize_2d_nvfp4_blocked_kernel": {"K", "stride_xm"},
        "_fused_nvfp4_amax_pts_kernel": {"numel"},
    }
    found: dict[str, set[str]] = {name: set() for name in targets}

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name not in targets:
            continue
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "multiple_of"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "tl"
            ):
                arg0 = sub.args[0]
                assert (
                    isinstance(arg0, ast.Call)
                    and isinstance(arg0.func, ast.Attribute)
                    and arg0.func.attr == "to"
                    and isinstance(arg0.func.value, ast.Name)
                    and len(arg0.args) == 1
                    and isinstance(arg0.args[0], ast.Attribute)
                    and arg0.args[0].attr == "int64"
                ), (
                    f"{node.name} must pass `<arg>.to(tl.int64)` directly to tl.multiple_of "
                    f"(so tt.divisibility attaches to arith.extsi and survives MLIR folding), "
                    f"got {ast.unparse(sub)}"
                )
                found[node.name].add(arg0.func.value.id)

    assert found == targets, f"Expected tl.multiple_of(<arg>.to(tl.int64), 8) hints {targets}, got {found}"


# ---------------------------------------------------------------------------
# 8. Small-Batch down_proj & Excluded-Projection Forward BF16 Precision Gates
# ---------------------------------------------------------------------------


def test_sm120_dense_lowp_fwd_gate_env_readers():
    """Verify defaults, parsing, and fallback rules for ``HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS`` and
    ``HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS``."""
    from halo.env import sm120_dense_lowp_down_min_tokens, sm120_dense_lowp_fwd_exclude_projs  # noqa: PLC0415

    with env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", ""):
        assert sm120_dense_lowp_down_min_tokens() == 2048
    with env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "0"):
        assert sm120_dense_lowp_down_min_tokens() == 0
    with env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "4096"):
        assert sm120_dense_lowp_down_min_tokens() == 4096
    with env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "-128"):
        assert sm120_dense_lowp_down_min_tokens() == 2048
    with env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "bogus"):
        assert sm120_dense_lowp_down_min_tokens() == 2048

    for empty_val in ("", "   ", "0", "none", "OFF", "false", ","):
        with env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", empty_val):
            assert sm120_dense_lowp_fwd_exclude_projs() == frozenset()
    with env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", "down_proj"):
        assert sm120_dense_lowp_fwd_exclude_projs() == frozenset({"down_proj"})
    with env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", " down_proj , O_Proj , "):
        assert sm120_dense_lowp_fwd_exclude_projs() == frozenset({"down_proj", "o_proj"})


def test_sm120_dense_lowp_down_min_tokens_and_fwd_exclude_projs_dispatch(monkeypatch):
    """Verify projection-selective and token-threshold MXFP8 forward gating on dense Qwen3 LoRA:
    - ``HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS`` keeps ``down_proj`` forward in exact BF16 below ``M`` while keeping
      ``qkv``/``o_proj``/``gate_up`` MXFP8 forward and all backward ``dX`` (including ``down_proj``) in SR NVFP4,
      and restores full MXFP8 forward at ``M >= threshold``.
    - ``HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS`` skips forward quantization and BF16 offload for excluded
      projections (including grouped members like ``q_proj`` -> ``qkv``) while retaining SR NVFP4 backward ``dX``.
    - Both work safely under simulated CUDA Graph capture and even without prior warmup."""
    apply_qwen3_patches()
    patch_peft_lora_linear()

    capturing = {"active": False}
    events: list[tuple[str, str, int]] = []

    def fake_supports_weight(weight, *, mode=None):
        return (
            weight.ndim == 2
            and not weight.requires_grad
            and weight.dtype == torch.bfloat16
            and weight.shape[0] % 128 == 0
            and weight.shape[1] % 128 == 0
        )

    def fake_supports_op(x_2d, weight, bias=None, *, mode=None):
        return x_2d.ndim == 2 and x_2d.shape[0] >= 1 and fake_supports_weight(weight)

    def fake_quant_cuda(x_2d, fmt, *, use_sr=False, use_four_six=None, amax_partials=None):
        if fmt == "mxfp8":
            q, sf = quantize_mxfp8_blocked_ref(x_2d)
            return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="mxfp8")
        q, sf, pts = quantize_nvfp4_blocked_ref(
            x_2d, use_sr=use_sr, use_four_six=use_four_six, amax_partials=amax_partials
        )
        return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="nvfp4", per_tensor_scale=pts)

    def fake_quack_mm(a_q, b_q, *, out_dtype, bias=None):
        events.append(("fwd" if a_q.quant_format == "mxfp8" else "bwd", a_q.quant_format, int(a_q.qdata.shape[0])))
        if a_q.quant_format == "mxfp8":
            a_f = dequantize_mxfp8_blocked_ref(a_q.qdata, a_q.scale)
            b_f = dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale)
        else:
            a_f = dequantize_nvfp4_blocked_ref(a_q.qdata, a_q.scale, a_q.per_tensor_scale)
            b_f = dequantize_nvfp4_blocked_ref(b_q.qdata, b_q.scale, b_q.per_tensor_scale)
        out = torch.mm(a_f, b_f.t())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype)

    def guarded_mem_get_info(_device):
        if capturing["active"]:
            raise AssertionError("CUDA Graph capture must never query mem_get_info on warmed weights")
        return (80_000_000_000, 96_000_000_000)

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", fake_supports_weight)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(fused_lora, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_cuda", fake_quant_cuda)
    monkeypatch.setattr(sm120_dense_lowp, "_quack_blockscaled_mm", fake_quack_mm)
    monkeypatch.setattr(sm120_dense_lowp, "_warm_sm120_dense_kernels", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["active"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", guarded_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    try:
        # 1. DOWN_MIN_TOKENS=64 on 2-layer Qwen3 LoRA (8 total projections: 2x qkv, 2x o_proj, 2x gate_up, 2x down_proj).
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m = get_peft_model(_tiny_qwen3(seed=71, num_hidden_layers=2).to(torch.bfloat16), lora_cfg)
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "64"),
            env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", ""),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
        ):
            count, _ = warm_sm120_dense_lora_model(m)
            assert count == 8
            layers = m.base_model.model.model.layers
            assert sm120_dense_lowp.get_sm120_weight_proj_names(layers[0].mlp.down_proj.base_layer.weight) == (
                "down_proj",
            )
            assert sm120_dense_lowp.get_sm120_weight_proj_names(layers[0].self_attn.o_proj.base_layer.weight) == (
                "o_proj",
            )
            qkv_weight = _packed_weight_cache[layers[0].self_attn]["qkv"][1]
            gate_up_weight = _packed_weight_cache[layers[0].mlp]["gate_up"][1]
            assert sm120_dense_lowp.get_sm120_weight_proj_names(qkv_weight) == (
                "qkv",
                "q_proj",
                "k_proj",
                "v_proj",
            )
            assert sm120_dense_lowp.get_sm120_weight_proj_names(gate_up_weight) == (
                "gate_up",
                "gate_proj",
                "up_proj",
            )

            # M=32 (< 64): down_proj forward stays BF16 (6 fwd MXFP8 instead of 8), all 7 active bwd stay SR NVFP4
            # (2 layers x 4 bwd minus layer-0 QKV onto frozen embeddings = 7).
            capturing["active"] = True
            events.clear()
            ids_small = torch.randint(0, 192, (1, 32))
            loss_small = m(input_ids=ids_small, labels=ids_small).loss
            loss_small.backward()
            capturing["active"] = False
            assert torch.isfinite(loss_small)
            assert sum(1 for d, _, _ in events if d == "fwd") == 6
            assert sum(1 for d, _, _ in events if d == "bwd") == 7

            # M=64 (>= 64): full 8 fwd MXFP8 + 7 active bwd SR NVFP4!
            capturing["active"] = True
            events.clear()
            ids_large = torch.randint(0, 192, (2, 32))
            loss_large = m(input_ids=ids_large, labels=ids_large).loss
            loss_large.backward()
            capturing["active"] = False
            assert torch.isfinite(loss_large)
            assert sum(1 for d, _, _ in events if d == "fwd") == 8
            assert sum(1 for d, _, _ in events if d == "bwd") == 7

        # 2. FWD_EXCLUDE_PROJS="down_proj,o_proj": skips fwd cache & BF16 offload for down_proj+o_proj, keeps bwd_t!
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m_excl = get_peft_model(_tiny_qwen3(seed=72, num_hidden_layers=2).to(torch.bfloat16), lora_cfg)
        orig_offload = sm120_dense_lowp.offload_frozen_bf16_weight
        monkeypatch.setattr(
            sm120_dense_lowp,
            "offload_frozen_bf16_weight",
            lambda owner_w, members, refcounts, *, allow_cpu=False: orig_offload(
                owner_w, members, refcounts, allow_cpu=True
            ),
        )
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "0"),
            env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", "down_proj,o_proj"),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "1"),
        ):
            count_excl, _ = warm_sm120_dense_lora_model(m_excl)
            assert count_excl == 8
            layers_excl = m_excl.base_model.model.model.layers
            for layer in layers_excl:
                down_w = layer.mlp.down_proj.base_layer.weight
                o_w = layer.self_attn.o_proj.base_layer.weight
                down_entry = get_or_build_sm120_dense_weight_cache(down_w)
                o_entry = get_or_build_sm120_dense_weight_cache(o_w)
                assert down_entry is not None and down_entry.fwd is None and down_entry.bwd_t is not None
                assert o_entry is not None and o_entry.fwd is None and o_entry.bwd_t is not None
                # Excluded projections keep GPU BF16 storage resident (never offloaded); qkv/gate_up still offload.
                assert down_w.untyped_storage().nbytes() > 0
                assert o_w.untyped_storage().nbytes() > 0
                assert layer.self_attn.q_proj.base_layer.weight.untyped_storage().nbytes() == 0
                assert layer.mlp.gate_proj.base_layer.weight.untyped_storage().nbytes() == 0

            # Capture directly without eager warmup succeeds because excluded projections stayed resident!
            capturing["active"] = True
            events.clear()
            ids = torch.randint(0, 192, (2, 32))
            loss_excl = m_excl(input_ids=ids, labels=ids).loss
            loss_excl.backward()
            capturing["active"] = False
            assert torch.isfinite(loss_excl)
            # Only qkv + gate_up (4) run MXFP8 fwd; all 7 active bwd run SR NVFP4!
            assert sum(1 for d, _, _ in events if d == "fwd") == 4
            assert sum(1 for d, _, _ in events if d == "bwd") == 7

        # 3. Excluding a grouped member ("q_proj") excludes packed qkv forward; pre-warmup qwen3 tagging also works.
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m_prewarm = get_peft_model(_tiny_qwen3(seed=73, num_hidden_layers=2).to(torch.bfloat16), lora_cfg)
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "64"),
            env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", "q_proj,o_proj"),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
        ):
            events.clear()
            ids_32 = torch.randint(0, 192, (1, 32))
            loss_pw = m_prewarm(input_ids=ids_32, labels=ids_32).loss
            loss_pw.backward()
            assert torch.isfinite(loss_pw)
            # qkv excluded (q_proj), o_proj excluded, down_proj gated (32 < 64) -> only gate_up (2) runs MXFP8 fwd; all 7 bwd!
            assert sum(1 for d, _, _ in events if d == "fwd") == 2
            assert sum(1 for d, _, _ in events if d == "bwd") == 7

        # 3b. Unfused weights (HALO_QWEN3_FUSED_WEIGHTS=0): down_proj + o_proj exclusion leaves 2*(q,k,v,gate,up)=10 fwd!
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m_unfused = get_peft_model(_tiny_qwen3(seed=75, num_hidden_layers=2).to(torch.bfloat16), lora_cfg)
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "0"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "64"),
            env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", "o_proj"),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
        ):
            events.clear()
            ids_32 = torch.randint(0, 192, (1, 32))
            loss_uf = m_unfused(input_ids=ids_32, labels=ids_32).loss
            loss_uf.backward()
            assert torch.isfinite(loss_uf)
            # 2 layers x 7 projs = 14 total; 2 down_proj (M<64) + 2 o_proj (excluded) stay BF16 -> 10 MXFP8 fwd;
            # 14 bwd minus layer-0 q,k,v onto frozen embeddings (3) = 11 SR NVFP4 bwd!
            assert sum(1 for d, _, _ in events if d == "fwd") == 10
            assert sum(1 for d, _, _ in events if d == "bwd") == 11

        # 4. Offloaded down_proj with DOWN_MIN_TOKENS=64: stays offloaded at M=64, restores cleanly on eager M=32
        # and stays a 0-alloc bwd_t hit during subsequent capture!
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()
        m_off = get_peft_model(_tiny_qwen3(seed=74, num_hidden_layers=2).to(torch.bfloat16), lora_cfg)
        with (
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", "64"),
            env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", ""),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "1"),
        ):
            warm_sm120_dense_lora_model(m_off)
            down0 = m_off.base_model.model.model.layers[0].mlp.down_proj.base_layer.weight
            assert down0.untyped_storage().nbytes() == 0

            # Large M=64: stays offloaded on CPU!
            ids_64 = torch.randint(0, 192, (2, 32))
            m_off(input_ids=ids_64, labels=ids_64).loss.backward()
            assert down0.untyped_storage().nbytes() == 0

            # Eager warmup at M=32 (< 64): transparently restores down_proj BF16 and rekeys cache!
            ids_32 = torch.randint(0, 192, (1, 32))
            m_off(input_ids=ids_32, labels=ids_32).loss.backward()
            assert down0.untyped_storage().nbytes() > 0

            # Subsequent CUDA Graph capture at M=32 runs zero-alloc with BF16 down_proj fwd + SR NVFP4 bwd!
            capturing["active"] = True
            events.clear()
            m_off(input_ids=ids_32, labels=ids_32).loss.backward()
            capturing["active"] = False
            assert sum(1 for d, _, _ in events if d == "fwd") == 6
            assert sum(1 for d, _, _ in events if d == "bwd") == 7
    finally:
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()


def test_sm120_down_and_o_proj_bf16_gate_reduces_initial_loss_drift(monkeypatch):
    """Keeping heavy-tailed ``down_proj`` (and optionally ``o_proj``) forward in exact BF16 reduces step-1 CE drift
    relative to full BF16 while leaving ``qkv``/``gate_up`` on MXFP8."""
    apply_qwen3_patches()
    patch_peft_lora_linear()

    torch.manual_seed(80)
    base = _tiny_qwen3(seed=80, num_hidden_layers=4).to(torch.bfloat16)
    with torch.no_grad():
        for layer in base.model.layers:
            # Amplify heavy-tailed MLP gate/down and attention o_proj outlier channels.
            layer.mlp.gate_proj.weight[:8].mul_(5.0)
            layer.mlp.down_proj.weight[:, :8].mul_(4.0)
            layer.self_attn.o_proj.weight[:, :8].mul_(4.0)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    ids = torch.randint(0, 192, (1, 32))

    def fake_supports_weight(weight, *, mode=None):
        return (
            weight.ndim == 2
            and not weight.requires_grad
            and weight.dtype == torch.bfloat16
            and weight.shape[0] % 128 == 0
            and weight.shape[1] % 128 == 0
        )

    def fake_supports_op(x_2d, weight, bias=None, *, mode=None):
        return x_2d.ndim == 2 and x_2d.shape[0] >= 1 and fake_supports_weight(weight)

    def fake_quant_cuda(x_2d, fmt, *, use_sr=False, use_four_six=None, amax_partials=None):
        if fmt == "mxfp8":
            q, sf = quantize_mxfp8_blocked_ref(x_2d)
            return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="mxfp8")
        q, sf, pts = quantize_nvfp4_blocked_ref(
            x_2d, use_sr=use_sr, use_four_six=use_four_six, amax_partials=amax_partials
        )
        return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="nvfp4", per_tensor_scale=pts)

    def fake_quack_mm(a_q, b_q, *, out_dtype, bias=None):
        a_f = dequantize_mxfp8_blocked_ref(a_q.qdata, a_q.scale)
        b_f = dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale)
        out = torch.mm(a_f, b_f.t())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype)

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", fake_supports_weight)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(fused_lora, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_cuda", fake_quant_cuda)
    monkeypatch.setattr(sm120_dense_lowp, "_quack_blockscaled_mm", fake_quack_mm)
    monkeypatch.setattr(sm120_dense_lowp, "_warm_sm120_dense_kernels", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (80_000_000_000, 96_000_000_000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    with env_pinned("HALO_SM120_DENSE_LOWP", "off"), torch.no_grad():
        out_bf16 = base(input_ids=ids, labels=ids)
    logits_bf16 = out_bf16.logits.float()

    rel_l2: dict[str, float] = {}
    try:
        for label, down_min, exclude in (
            ("all_mxfp8", "0", ""),
            ("down_bf16", "2048", ""),
            ("down_o_bf16", "2048", "down_proj,o_proj"),
        ):
            clear_sm120_dense_weight_cache()
            clear_packed_weight_cache()
            m = get_peft_model(copy.deepcopy(base), lora_cfg)
            with (
                env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
                env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
                env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
                env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
                env_pinned("HALO_SM120_DENSE_LOWP_DOWN_MIN_TOKENS", down_min),
                env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", exclude),
                env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0"),
                torch.no_grad(),
            ):
                warm_sm120_dense_lora_model(m)
                out = m(input_ids=ids, labels=ids)
                rel_l2[label] = (out.logits.float() - logits_bf16).norm().item() / logits_bf16.norm().item()
    finally:
        clear_sm120_dense_weight_cache()
        clear_packed_weight_cache()

    assert rel_l2["down_o_bf16"] < rel_l2["down_bf16"] < rel_l2["all_mxfp8"], (
        f"Expected monotonic logit_rel_l2 reduction as down_proj and o_proj move to BF16, got {rel_l2}"
    )


def test_sm120_dense_nvfp4_bwd_max_tokens_env_and_format_resolution():
    """Verify ``HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS`` default, env overrides, format resolution, and SwiGLU
    amax gating across token counts and modes."""
    from halo.env import sm120_dense_nvfp4_bwd_max_tokens  # noqa: PLC0415
    from halo.kernels.sm120_dense_lowp import resolve_sm120_dense_bwd_format, supports_swiglu_bwd_amax  # noqa: PLC0415

    with env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", ""):
        assert sm120_dense_nvfp4_bwd_max_tokens() == 32768
    with env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "16384"):
        assert sm120_dense_nvfp4_bwd_max_tokens() == 16384
    with env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "0"):
        assert sm120_dense_nvfp4_bwd_max_tokens() == 0
    with env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "-64"):
        assert sm120_dense_nvfp4_bwd_max_tokens() == 0
    with env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "bogus"):
        assert sm120_dense_nvfp4_bwd_max_tokens() == 32768

    with env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"), env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", ""):
        assert resolve_sm120_dense_bwd_format(128) == "nvfp4"
        assert resolve_sm120_dense_bwd_format(32768) == "nvfp4"
        assert resolve_sm120_dense_bwd_format(32769) == "mxfp8"
        assert resolve_sm120_dense_bwd_format(65536) == "mxfp8"

    with env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"), env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "0"):
        assert resolve_sm120_dense_bwd_format(65536) == "nvfp4"

    with env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"), env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "-1"):
        assert resolve_sm120_dense_bwd_format(65536) == "nvfp4"

    with env_pinned("HALO_SM120_DENSE_LOWP", "nvfp4"), env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "64"):
        assert resolve_sm120_dense_bwd_format(128) == "nvfp4"

    with env_pinned("HALO_SM120_DENSE_LOWP", "mxfp8"), env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "0"):
        assert resolve_sm120_dense_bwd_format(128) == "mxfp8"

    with env_pinned("HALO_SM120_DENSE_LOWP", "off"):
        assert resolve_sm120_dense_bwd_format(128) is None

    with (
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", "1"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "64"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_CAP_PROJS", ""),
    ):
        assert supports_swiglu_bwd_amax(torch.empty((64, 256), dtype=torch.bfloat16)) is True
        assert supports_swiglu_bwd_amax(torch.empty((65, 256), dtype=torch.bfloat16)) is True

    with (
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", "1"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "64"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_CAP_PROJS", "gate_up"),
    ):
        assert supports_swiglu_bwd_amax(torch.empty((65, 256), dtype=torch.bfloat16)) is False

    with (
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", "1"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "0"),
    ):
        assert supports_swiglu_bwd_amax(torch.empty((65, 256), dtype=torch.bfloat16)) is True


def test_sm120_dense_nvfp4_bwd_cap_projs_resolution():
    """Only selected registered projections switch to MXFP8 above the token cap."""
    from halo.env import sm120_dense_nvfp4_bwd_cap_projs  # noqa: PLC0415
    from halo.kernels.sm120_dense_lowp import resolve_sm120_dense_bwd_format  # noqa: PLC0415

    weight = torch.empty(1)
    registered_names = (
        ("qkv", "q_proj", "k_proj", "v_proj"),
        ("o_proj",),
        ("gate_up", "gate_proj", "up_proj"),
        ("down_proj",),
    )
    with (
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "32768"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_CAP_PROJS", ""),
    ):
        assert sm120_dense_nvfp4_bwd_cap_projs() == frozenset({"down_proj", "o_proj"})
        assert resolve_sm120_dense_bwd_format(32768, proj_names=("down_proj",)) == "nvfp4"
        assert resolve_sm120_dense_bwd_format(32768, proj_names=("o_proj",)) == "nvfp4"
        assert resolve_sm120_dense_bwd_format(32769, proj_names=("down_proj",)) == "mxfp8"
        assert resolve_sm120_dense_bwd_format(32769, proj_names=("o_proj",)) == "mxfp8"
        for names in (registered_names[0], registered_names[2]):
            assert resolve_sm120_dense_bwd_format(32769, proj_names=names) == "nvfp4"
        assert resolve_sm120_dense_bwd_format(32769) == "mxfp8"
        assert resolve_sm120_dense_bwd_format(32769, proj_names=()) == "mxfp8"

    with (
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "32768"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_CAP_PROJS", "all"),
    ):
        for names in registered_names:
            sm120_dense_lowp.register_sm120_weight_proj_names(weight, names)
            resolved_names = sm120_dense_lowp.get_sm120_weight_proj_names(weight)
            assert resolve_sm120_dense_bwd_format(65536, proj_names=resolved_names) == "mxfp8"

    with (
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "32768"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_CAP_PROJS", "down_proj, o_proj"),
    ):
        assert sm120_dense_nvfp4_bwd_cap_projs() == frozenset({"down_proj", "o_proj"})
        assert resolve_sm120_dense_bwd_format(65536, proj_names=("down_proj",)) == "mxfp8"
        assert resolve_sm120_dense_bwd_format(65536, proj_names=("o_proj",)) == "mxfp8"
        assert resolve_sm120_dense_bwd_format(65536, proj_names=("qkv", "q_proj")) == "nvfp4"
        assert resolve_sm120_dense_bwd_format(65536, proj_names=("gate_up", "up_proj")) == "nvfp4"


def test_sm120_dense_nvfp4_bwd_cap_projs_survive_mixed_dtype_casts(monkeypatch):
    """FP32-to-BF16 backward casts retain projection names for unpacked and packed LoRA weights."""
    observed: list[tuple[torch.dtype, tuple[str, ...], str | None]] = []

    def record_bwd(grad_out_2d, weight, *, amax_partials=None):
        names = sm120_dense_lowp.get_sm120_weight_proj_names(weight)
        fmt = sm120_dense_lowp.resolve_sm120_dense_bwd_format(grad_out_2d.shape[0], proj_names=names)
        observed.append((weight.dtype, names, fmt))
        return torch.mm(grad_out_2d, weight)

    monkeypatch.setattr(fused_lora, "sm120_dense_linear_bwd_dx", record_bwd)
    with (
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "64"),
        env_pinned("HALO_SM120_DENSE_NVFP4_BWD_CAP_PROJS", ""),
    ):
        base_weight = torch.randn(128, 128, requires_grad=False)
        sm120_dense_lowp.register_sm120_weight_proj_names(base_weight, "o_proj")
        x = torch.randn(65, 128, requires_grad=True)
        lora_a = torch.randn(8, 128, requires_grad=True)
        lora_b = torch.randn(128, 8, requires_grad=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = fused_lora.fused_lora_linear(x, base_weight, None, lora_a, lora_b, None, 1.0)
        out.sum().backward()
        assert observed == [(torch.bfloat16, ("o_proj",), "mxfp8")]

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(128, 128, bias=False)
                self.k_proj = nn.Linear(128, 128, bias=False)
                self.v_proj = nn.Linear(128, 128, bias=False)

        clear_packed_weight_cache()
        try:
            model = get_peft_model(
                _Block(),
                LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj"]),
            )
            block = model.base_model.model
            x_grouped = torch.randn(65, 128, requires_grad=True)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                grouped = fused_grouped_projection(block, "qkv", (block.q_proj, block.k_proj, block.v_proj), x_grouped)
            assert grouped is not None
            grouped.sum().backward()
            assert observed == [
                (torch.bfloat16, ("o_proj",), "mxfp8"),
                (torch.bfloat16, ("qkv", "q_proj", "k_proj", "v_proj"), "nvfp4"),
            ]
        finally:
            clear_packed_weight_cache()


def test_sm120_dense_nvfp4_bwd_max_tokens_dispatch_offload_and_capture(monkeypatch):
    """Verify ``hybrid`` backward switches cleanly from SR NVFP4 (``M <= cap``) to MXFP8 (``M > cap``) while keeping
    MXFP8 forward, CPU BF16 offload, and static CUDA Graph capture intact."""
    capturing = {"active": False}
    quant_events: list[tuple[str, bool, int]] = []
    mm_events: list[tuple[str, str, int]] = []
    warm_calls: list[tuple[str, str, bool]] = []

    def fake_supports_weight(weight, *, mode=None):
        return (
            weight.ndim == 2
            and not weight.requires_grad
            and weight.dtype == torch.bfloat16
            and weight.shape[0] % 128 == 0
            and weight.shape[1] % 128 == 0
        )

    def fake_supports_op(x_2d, weight, bias=None, *, mode=None):
        return x_2d.ndim == 2 and x_2d.shape[0] >= 1 and fake_supports_weight(weight)

    def fake_quant_cuda(x_2d, fmt, *, use_sr=False, use_four_six=None, amax_partials=None):
        quant_events.append((fmt, bool(use_sr), int(x_2d.shape[0])))
        if fmt == "mxfp8":
            q, sf = quantize_mxfp8_blocked_ref(x_2d)
            return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="mxfp8")
        q, sf, pts = quantize_nvfp4_blocked_ref(
            x_2d, use_sr=use_sr, use_four_six=use_four_six, amax_partials=amax_partials
        )
        return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="nvfp4", per_tensor_scale=pts)

    def fake_quack_mm(a_q, b_q, *, out_dtype, bias=None):
        mm_events.append((a_q.quant_format, b_q.quant_format, int(a_q.qdata.shape[0])))
        if a_q.quant_format == "mxfp8":
            a_f = dequantize_mxfp8_blocked_ref(a_q.qdata, a_q.scale)
            b_f = dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale)
        else:
            a_f = dequantize_nvfp4_blocked_ref(a_q.qdata, a_q.scale, a_q.per_tensor_scale)
            b_f = dequantize_nvfp4_blocked_ref(b_q.qdata, b_q.scale, b_q.per_tensor_scale)
        out = torch.mm(a_f, b_f.t())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype)

    def guarded_mem_get_info(_device):
        if capturing["active"]:
            raise AssertionError("CUDA Graph capture must never query mem_get_info")
        return (80_000_000_000, 96_000_000_000)

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", fake_supports_weight)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_cuda", fake_quant_cuda)
    monkeypatch.setattr(sm120_dense_lowp, "_quack_blockscaled_mm", fake_quack_mm)
    monkeypatch.setattr(
        sm120_dense_lowp,
        "_warm_sm120_dense_kernels",
        lambda _dev, fwd_fmt, bwd_fmt, *, has_bias: warm_calls.append((fwd_fmt, bwd_fmt, has_bias)),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["active"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", guarded_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    try:
        clear_sm120_dense_weight_cache()
        lin = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
        lin.weight.requires_grad_(False)
        w = lin.weight

        with (
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_BWD_SR", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "1"),
            env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "64"),
        ):
            count, _ = sm120_dense_lowp.warm_sm120_dense_lowp_weights([(w, True)])
            assert count == 1
            assert ("mxfp8", "nvfp4", True) in warm_calls
            assert ("bf16", "mxfp8", False) in warm_calls
            warm_calls.clear()
            sm120_dense_lowp.warm_sm120_dense_lowp_weights([(w, False)])
            assert warm_calls == [("mxfp8", "nvfp4", False)]

            # Offload GPU BF16 storage to CPU backup; subsequent format swaps must keep it offloaded.
            refcounts = sm120_dense_lowp.compute_storage_refcounts(lin)
            assert sm120_dense_lowp.offload_frozen_bf16_weight(w, [(lin, 0, 128)], refcounts, allow_cpu=True)
            assert w.untyped_storage().nbytes() == 0

            # 1. M=64 (<= cap): forward MXFP8, backward SR NVFP4, zero cache mutation during capture.
            x_small = torch.randn(64, 128, dtype=torch.bfloat16)
            dy_small = torch.randn(64, 128, dtype=torch.bfloat16)
            capturing["active"] = True
            mm_events.clear()
            quant_events.clear()
            out_small = sm120_dense_lowp.sm120_dense_linear_fwd(x_small, w)
            dx_small = sm120_dense_lowp.sm120_dense_linear_bwd_dx(dy_small, w)
            capturing["active"] = False
            assert out_small.shape == (64, 128) and dx_small.shape == (64, 128)
            assert mm_events == [("mxfp8", "mxfp8", 64), ("nvfp4", "nvfp4", 64)]
            assert quant_events == [("mxfp8", False, 64), ("nvfp4", True, 64)]

            # 2. Attempting to switch backward format mid-capture without eager warmup fails loud.
            dy_large = torch.randn(128, 128, dtype=torch.bfloat16)
            capturing["active"] = True
            with pytest.raises(RuntimeError, match="CUDA Graph capture"):
                sm120_dense_lowp.sm120_dense_linear_bwd_dx(dy_large, w)
            capturing["active"] = False

            # 3. Eager warmup at M=128 (> cap): forward stays MXFP8, backward caches alternate MXFP8 pack
            #    while retaining the prior NVFP4 pack for live CUDA graphs and keeping BF16 offloaded.
            x_large = torch.randn(128, 128, dtype=torch.bfloat16)
            mm_events.clear()
            quant_events.clear()
            cached_before = get_or_build_sm120_dense_weight_cache(w)
            assert cached_before is not None and cached_before.bwd_t.quant_format == "nvfp4"
            old_nvfp4_pack = cached_before.bwd_t
            out_large = sm120_dense_lowp.sm120_dense_linear_fwd(x_large, w)
            dx_large = sm120_dense_lowp.sm120_dense_linear_bwd_dx(dy_large, w)
            assert out_large.shape == (128, 128) and dx_large.shape == (128, 128)
            assert w.untyped_storage().nbytes() == 0
            cached_after = get_or_build_sm120_dense_weight_cache(w)
            assert cached_after is not None and cached_after.fwd is cached_before.fwd
            assert cached_after.bwd_t is old_nvfp4_pack
            assert cached_after.alt_bwd_t is not None and cached_after.alt_bwd_t.quant_format == "mxfp8"
            assert (
                cached_after.nbytes == cached_after.fwd.nbytes + old_nvfp4_pack.nbytes + cached_after.alt_bwd_t.nbytes
            )
            assert mm_events == [("mxfp8", "mxfp8", 128), ("mxfp8", "mxfp8", 128)]
            assert quant_events[-1] == ("mxfp8", False, 128)

            # 4. Subsequent CUDA Graph capture at M=128 hits cache in O(1) with zero weight re-quantization,
            #    and older M=64 capture still reuses the retained NVFP4 pack at its exact tensor identity.
            capturing["active"] = True
            mm_events.clear()
            quant_events.clear()
            sm120_dense_lowp.sm120_dense_linear_fwd(x_large, w)
            sm120_dense_lowp.sm120_dense_linear_bwd_dx(dy_large, w)
            sm120_dense_lowp.sm120_dense_linear_bwd_dx(dy_small, w)
            capturing["active"] = False
            assert mm_events == [("mxfp8", "mxfp8", 128), ("mxfp8", "mxfp8", 128), ("nvfp4", "nvfp4", 64)]
            assert quant_events == [("mxfp8", False, 128), ("mxfp8", False, 128), ("nvfp4", True, 64)]
            assert get_or_build_sm120_dense_weight_cache(w) is cached_after
            assert cached_after.bwd_for("nvfp4") is old_nvfp4_pack

        # 5. Env override to 0 (unlimited) reuses retained NVFP4 pack for M=128 with zero weight re-quantization.
        with (
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_BWD_SR", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "0"),
        ):
            mm_events.clear()
            quant_events.clear()
            sm120_dense_lowp.sm120_dense_linear_bwd_dx(dy_large, w)
            assert mm_events == [("nvfp4", "nvfp4", 128)]
            assert quant_events == [("nvfp4", True, 128)]
            assert w.untyped_storage().nbytes() == 0
    finally:
        clear_sm120_dense_weight_cache()
        sm120_dense_lowp._offloaded_bf16_backups.clear()
        sm120_dense_lowp._packed_member_offloads.clear()


def test_sm120_dense_nvfp4_bwd_alt_pack_respects_vram_headroom_guard(monkeypatch):
    """When VRAM headroom cannot fit the alternate MXFP8 pack plus temporary BF16 transpose staging, skip caching
    and fall back cleanly to exact BF16 (streaming transiently if offloaded, never un-offloading)."""
    quant_calls = {"count": 0}
    free_bytes = {"value": 80_000_000_000}

    def fake_supports_weight(weight, *, mode=None):
        return weight.ndim == 2 and not weight.requires_grad and weight.dtype == torch.bfloat16

    def fake_supports_op(x_2d, weight, bias=None, *, mode=None):
        return x_2d.ndim == 2 and x_2d.shape[0] >= 1 and fake_supports_weight(weight)

    def fake_quant_cuda(x_2d, fmt, *, use_sr=False, use_four_six=None, amax_partials=None):
        quant_calls["count"] += 1
        if fmt == "mxfp8":
            q, sf = quantize_mxfp8_blocked_ref(x_2d)
            return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="mxfp8")
        q, sf, pts = quantize_nvfp4_blocked_ref(
            x_2d, use_sr=use_sr, use_four_six=use_four_six, amax_partials=amax_partials
        )
        return sm120_dense_lowp._QuantizedMatrix(qdata=q, scale=sf, quant_format="nvfp4", per_tensor_scale=pts)

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", fake_supports_weight)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports_op)
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_2d_cuda", fake_quant_cuda)
    monkeypatch.setattr(sm120_dense_lowp, "_warm_sm120_dense_kernels", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (free_bytes["value"], 96_000_000_000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d: 0)

    try:
        clear_sm120_dense_weight_cache()
        lin = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
        lin.weight.requires_grad_(False)
        w = lin.weight
        w_ref = w.detach().clone()
        dy = torch.randn(128, 128, dtype=torch.bfloat16)

        with (
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "8.0"),
            env_pinned("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "1"),
            env_pinned("HALO_SM120_DENSE_NVFP4_BWD_MAX_TOKENS", "64"),
        ):
            assert sm120_dense_lowp.warm_sm120_dense_lowp_weights([(w, False)])[0] == 1
            refcounts = sm120_dense_lowp.compute_storage_refcounts(lin)
            assert sm120_dense_lowp.offload_frozen_bf16_weight(w, [(lin, 0, 128)], refcounts, allow_cpu=True)
            cached_before = get_or_build_sm120_dense_weight_cache(w)
            assert cached_before is not None and cached_before.alt_bwd_t is None

            # Free memory fits min_free + pack_bytes, but NOT pack_bytes + BF16 staging -> guard refuses caching.
            pack_bytes = sm120_dense_lowp._estimated_cache_bytes(128, 128, "bf16", "mxfp8", exclude_fwd=True)
            free_bytes["value"] = 8_000_000_000 + pack_bytes + 1
            quant_calls["count"] = 0
            dx = sm120_dense_lowp.sm120_dense_linear_bwd_dx(dy, w)
            assert torch.equal(dx, torch.mm(dy, w_ref))
            assert quant_calls["count"] == 0
            assert w.untyped_storage().nbytes() == 0
            cached_after = get_or_build_sm120_dense_weight_cache(w)
            assert cached_after is cached_before and cached_after.alt_bwd_t is None
    finally:
        clear_sm120_dense_weight_cache()
        sm120_dense_lowp._offloaded_bf16_backups.clear()
        sm120_dense_lowp._packed_member_offloads.clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
