#!/usr/bin/env python
"""CPU and CUDA-conditional tests for Muse-WS9 norm->MXFP8 fusion, shared-input MXFP8 deduplication across sibling
projections (q_proj + self_attn.gate_proj; mlp.gate_proj + mlp.up_proj), and fused backward NVFP4 global-amax
collection (centered norm, sigmoid gate, and SwiGLU backward producers)."""

from __future__ import annotations

import gc
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

from halo import env as halo_env
from halo.kernels import fused_lora, lora_dropout, sm120_dense_lowp
from halo.kernels import muse_glimmer as muse_kernels
from halo.kernels.coat_actcomp import coat_actcomp_context
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.models.peft_adapters import patch_peft_lora_linear
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)

_MUSE_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def _aligned_muse_model(
    *, num_layers: int = 2, dtype: torch.dtype = torch.bfloat16
) -> MuseGlimmerForConditionalGeneration:
    """Muse Glimmer model with 128-aligned hidden/q/intermediate dims matching SM120 block-scaled constraints."""
    text_cfg = {
        **TINY_MUSE_GLIMMER_TEXT_CONFIG,
        "num_hidden_layers": num_layers,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "layer_types": ["sliding_attention", "full_attention"][:num_layers],
        "layer_rope_theta": [10000.0, 0][:num_layers],
    }
    cfg = MuseGlimmerConfig(
        text_config=text_cfg,
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
    torch.manual_seed(7)
    return MuseGlimmerForConditionalGeneration(cfg).to(dtype=dtype)


def _wrap_muse_lora_with_plain_gate(
    *,
    num_layers: int = 2,
    lora_dropout: float = 0.05,
    checkpointing: bool = False,
):
    base = _aligned_muse_model(num_layers=num_layers, dtype=torch.bfloat16)
    apply_muse_glimmer_pointwise(base)
    if checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=lora_dropout, target_modules=_MUSE_LORA_REGEX),
    ).train()
    patch_peft_lora_linear()
    if checkpointing:
        install_recompute_scopes(model)
    lora_mods = fused_lora.discover_sm120_dense_lora_modules(model, respect_min_params=False)
    lora_wids = {id(b.weight) for _, _, b in lora_mods}
    plain_mods = fused_lora.discover_sm120_dense_plain_linear_modules(
        model, respect_min_params=False, exclude_weight_ids=lora_wids
    )
    for _, _, lin in plain_mods:
        fused_lora.install_sm120_plain_linear_forward(lin)
    return model, lora_mods, plain_mods


def _make_fake_sm120_cache(weight: torch.Tensor, *, mode: str | None = None):
    formats = sm120_dense_lowp.resolve_sm120_dense_formats(
        proj_names=sm120_dense_lowp.get_sm120_weight_proj_names(weight), mode=mode
    )
    if formats is None:
        return None
    fwd_fmt, bwd_fmt = formats
    if not sm120_dense_lowp.is_sm120_eligible_weight_shape(
        weight.shape[0], weight.shape[1], fwd_fmt=fwd_fmt, bwd_fmt=bwd_fmt
    ):
        return None
    if fwd_fmt == "mxfp8":
        qf, sf = sm120_dense_lowp.quantize_mxfp8_blocked_ref(weight)
        fwd_mat = sm120_dense_lowp._QuantizedMatrix(qf, sf.view(torch.float8_e8m0fnu), "mxfp8")
    else:
        qf, sf, pts = sm120_dense_lowp.quantize_nvfp4_blocked_ref(weight, use_sr=False)
        fwd_mat = sm120_dense_lowp._QuantizedMatrix(qf, sf, "nvfp4", pts)
    wt = weight.t().contiguous()
    if bwd_fmt == "mxfp8":
        qb, sb = sm120_dense_lowp.quantize_mxfp8_blocked_ref(wt)
        bwd_mat = sm120_dense_lowp._QuantizedMatrix(qb, sb.view(torch.float8_e8m0fnu), "mxfp8")
    else:
        qb, sb, pts_b = sm120_dense_lowp.quantize_nvfp4_blocked_ref(wt, use_sr=False)
        bwd_mat = sm120_dense_lowp._QuantizedMatrix(qb, sb, "nvfp4", pts_b)
    return sm120_dense_lowp._CachedDenseWeight(fingerprint=(id(weight),), fwd=fwd_mat, bwd_t=bwd_mat)


def _fake_quack_mm(a_q, b_q, *, out_dtype, bias=None):
    if a_q.quant_format == "mxfp8":
        a_f32 = sm120_dense_lowp.dequantize_mxfp8_blocked_ref(a_q.qdata, a_q.scale.view(torch.uint8))
        b_f32 = sm120_dense_lowp.dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale.view(torch.uint8))
    else:
        a_f32 = sm120_dense_lowp.dequantize_nvfp4_blocked_ref(a_q.qdata, a_q.scale, a_q.per_tensor_scale)
        b_f32 = sm120_dense_lowp.dequantize_nvfp4_blocked_ref(b_q.qdata, b_q.scale, b_q.per_tensor_scale)
    out = torch.mm(a_f32, b_f32.t())
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


def _fake_quantize_2d_cpu(x_2d, quant_format, *, use_sr=False, use_four_six=None, amax_bits=None):
    if quant_format == "mxfp8":
        q, sf = sm120_dense_lowp.quantize_mxfp8_blocked_ref(x_2d)
        return sm120_dense_lowp._QuantizedMatrix(q, sf.view(torch.float8_e8m0fnu), "mxfp8")
    q, sf, pts = sm120_dense_lowp.quantize_nvfp4_blocked_ref(
        x_2d, use_sr=use_sr, use_four_six=use_four_six, sr_seed=13 if use_sr else None, amax_bits=amax_bits
    )
    return sm120_dense_lowp._QuantizedMatrix(q, sf, "nvfp4", pts)


# --- 1. Env Switches ------------------------------------------------------------------------------------------------


def test_ws9_env_switches_default_on_and_respect_kill_switches(monkeypatch):
    monkeypatch.delenv("HALO_SM120_NORM_QUANT_FUSION", raising=False)
    monkeypatch.delenv("HALO_SM120_BWD_AMAX_FUSION", raising=False)
    assert halo_env.sm120_norm_quant_fusion_enabled() is True
    assert halo_env.sm120_bwd_amax_fusion_enabled() is True

    for off_val in ("0", "false", "off", "no"):
        monkeypatch.setenv("HALO_SM120_NORM_QUANT_FUSION", off_val)
        monkeypatch.setenv("HALO_SM120_BWD_AMAX_FUSION", off_val)
        assert halo_env.sm120_norm_quant_fusion_enabled() is False
        assert halo_env.sm120_bwd_amax_fusion_enabled() is False

    monkeypatch.setenv("HALO_SM120_NORM_QUANT_FUSION", "not-a-bool")
    monkeypatch.setenv("HALO_SM120_BWD_AMAX_FUSION", "not-a-bool")
    assert halo_env.sm120_norm_quant_fusion_enabled() is True
    assert halo_env.sm120_bwd_amax_fusion_enabled() is True


# --- 2. Part 1: Fused Centered-Norm -> MXFP8 & Shared-Input Sibling Deduplication -----------------------------------


@pytest.mark.parametrize("rows", [3, 128, 130])
def test_centered_norm_mxfp8_matches_separate_bf16_rounded_quant_bitwise(rows):
    """Fused centered_rms_norm(..., emit_mxfp8=True) must preserve bit-exact BF16 output y AND publish bit-exact
    MXFP8 (qdata, blocked E8M0 scales including zeroed M-padding rows) computed from the BF16-rounded y."""
    sm120_dense_lowp.clear_prequantized_mxfp8()
    gen = torch.Generator().manual_seed(101 + rows)
    x = torch.randn((rows, 256), generator=gen, dtype=torch.bfloat16)
    weight = torch.randn((256,), generator=gen, dtype=torch.bfloat16) * 0.05

    y_ref = muse_kernels.centered_rms_norm(x, weight, 1e-6, emit_mxfp8=False)
    assert sm120_dense_lowp.find_prequantized_mxfp8(y_ref) is None

    y_fused = muse_kernels.centered_rms_norm(x, weight, 1e-6, emit_mxfp8=True)
    assert torch.equal(y_fused.view(torch.int16), y_ref.view(torch.int16))

    slot_q = sm120_dense_lowp.find_prequantized_mxfp8(y_fused)
    assert slot_q is not None
    q_ref, sf_ref = sm120_dense_lowp.quantize_mxfp8_blocked_ref(y_ref)
    assert torch.equal(slot_q.qdata.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(slot_q.scale.view(torch.uint8), sf_ref)
    sm120_dense_lowp.clear_prequantized_mxfp8()


def test_centered_norm_mxfp8_rounds_to_bf16_before_quantizing():
    """Verify MXFP8 quantization runs on BF16-rounded norm output, not unrounded FP32 intermediate."""
    sm120_dense_lowp.clear_prequantized_mxfp8()
    # Construct a row whose FP32 centered norm output lands at 448.1 (would bump E8M0 scale if unrounded FP32)
    # while BF16 rounding pulls it to 448.0 (keeps the lower E8M0 exponent).
    width = 128
    x = torch.zeros((1, width), dtype=torch.bfloat16)
    x[0, 0] = 1.0
    # rms = sqrt(1/128) = 1 / sqrt(128) -> x * rstd = sqrt(128) at col 0.
    # Choose weight[0] so FP32 output is just above 448.0 and rounds to 448.0 in BF16.
    scale_target = 448.2 / (width**0.5) - 1.0
    weight = torch.zeros((width,), dtype=torch.float32)
    weight[0] = scale_target
    fp32_unrounded = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * (1.0 + weight)
    bf16_rounded = fp32_unrounded.to(torch.bfloat16)
    assert float(fp32_unrounded[0, 0]) > 448.0
    assert float(bf16_rounded[0, 0]) == 448.0

    y = muse_kernels.centered_rms_norm(x, weight, 1e-6, emit_mxfp8=True)
    slot_q = sm120_dense_lowp.find_prequantized_mxfp8(y)
    assert slot_q is not None
    _, sf_from_bf16 = sm120_dense_lowp.quantize_mxfp8_blocked_ref(bf16_rounded)
    _, sf_from_fp32 = sm120_dense_lowp.quantize_mxfp8_blocked_ref(fp32_unrounded)
    assert not torch.equal(sf_from_bf16, sf_from_fp32)
    assert torch.equal(slot_q.scale.view(torch.uint8), sf_from_bf16)
    sm120_dense_lowp.clear_prequantized_mxfp8()


def test_prequantized_mxfp8_slot_rejects_mutation_gc_and_clears_on_exception():
    """Slot rejects in-place mutated tensors, dead weakrefs (preventing allocator-reuse false hits), and always
    clears on scope exit even when an exception interrupts sibling projections."""
    sm120_dense_lowp.clear_prequantized_mxfp8()
    x = torch.randn((4, 128), dtype=torch.bfloat16)
    q, sf = sm120_dense_lowp.quantize_mxfp8_blocked_ref(x)
    sm120_dense_lowp.publish_prequantized_mxfp8(x, q, sf)
    assert sm120_dense_lowp.find_prequantized_mxfp8(x) is not None
    # Contiguous 2-D reshape view hits the same published slot.
    assert sm120_dense_lowp.find_prequantized_mxfp8(x.reshape(2, 2, 128).reshape(-1, 128)) is not None

    # In-place mutation increments _version -> immediate miss.
    x.add_(0.25)
    assert sm120_dense_lowp.find_prequantized_mxfp8(x) is None

    # Dead weakref clears the slot cleanly.
    temp = torch.randn((4, 128), dtype=torch.bfloat16)
    qt, sft = sm120_dense_lowp.quantize_mxfp8_blocked_ref(temp)
    sm120_dense_lowp.publish_prequantized_mxfp8(temp, qt, sft)
    del temp
    gc.collect()
    probe = torch.randn((4, 128), dtype=torch.bfloat16)
    assert sm120_dense_lowp.find_prequantized_mxfp8(probe) is None
    assert getattr(sm120_dense_lowp._prequant_mxfp8_local, "slot", None) is None

    # Exception inside share_mxfp8_input still clears the adopted slot.
    x2 = torch.randn((4, 128), dtype=torch.bfloat16)
    q2, sf2 = sm120_dense_lowp.quantize_mxfp8_blocked_ref(x2)
    sm120_dense_lowp.publish_prequantized_mxfp8(x2, q2, sf2)
    with pytest.raises(RuntimeError, match="boom"):
        with sm120_dense_lowp.share_mxfp8_input(x2):
            assert sm120_dense_lowp.find_prequantized_mxfp8(x2) is not None
            raise RuntimeError("boom")
    assert getattr(sm120_dense_lowp._prequant_mxfp8_local, "slot", None) is None


def test_standalone_share_mxfp8_input_deduplicates_two_siblings_to_one_quant(monkeypatch):
    """Without a preceding fused norm, share_mxfp8_input quantizes the shared input once on the first sibling and
    reuses it on the second sibling, then frees the cached quantized tensor on exit."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    monkeypatch.delenv("HALO_SM120_NORM_QUANT_FUSION", raising=False)
    sm120_dense_lowp.clear_prequantized_mxfp8()

    x = torch.randn((2, 4, 128), dtype=torch.bfloat16)
    w1 = torch.randn((128, 128), dtype=torch.bfloat16)
    w2 = torch.randn((128, 128), dtype=torch.bfloat16)
    quant_calls = 0

    def _counting_quant(x_2d, quant_format, *, use_sr=False, use_four_six=None, amax_bits=None):
        nonlocal quant_calls
        quant_calls += 1
        return _fake_quantize_2d_cpu(x_2d, quant_format, use_sr=use_sr, use_four_six=use_four_six, amax_bits=amax_bits)

    with (
        patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp", return_value=True),
        patch.object(sm120_dense_lowp, "get_or_build_sm120_dense_weight_cache", side_effect=_make_fake_sm120_cache),
        patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_counting_quant),
        patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", side_effect=_fake_quack_mm),
    ):
        with sm120_dense_lowp.share_mxfp8_input(x):
            y1 = sm120_dense_lowp.sm120_dense_linear_fwd(x.reshape(-1, 128), w1)
            y2 = sm120_dense_lowp.sm120_dense_linear_fwd(x.reshape(-1, 128), w2)
        assert getattr(sm120_dense_lowp._prequant_mxfp8_local, "slot", None) is None

    assert quant_calls == 1
    assert torch.equal(y1, sm120_dense_lowp.sm120_dense_linear_fwd_ref(x.reshape(-1, 128), w1, quant_format="mxfp8"))
    assert torch.equal(y2, sm120_dense_lowp.sm120_dense_linear_fwd_ref(x.reshape(-1, 128), w2, quant_format="mxfp8"))


# --- 3. Part 2: Ordered-Int32 Global-Amax Bits Reference & Guards ---------------------------------------------------


def test_nvfp4_amax_bits_reference_matches_full_scan_for_finite_zero_inf_and_nan():
    """Ordered-int32 amax encoding and finalization must match full-tensor per_tensor_scale bit-for-bit across finite
    values, zeros/-0.0, tiny sub-floor values, +-Inf, and NaN."""
    inv_denom = 1.0 / (448.0 * 6.0)
    cases = [
        torch.randn((8, 128), generator=torch.Generator().manual_seed(55), dtype=torch.bfloat16),
        torch.zeros((4, 128), dtype=torch.bfloat16),
        torch.full((4, 128), -0.0, dtype=torch.bfloat16),
        torch.full((4, 128), 1e-20, dtype=torch.bfloat16),
        torch.tensor([[1.0, float("-inf"), -3.0, 0.0]], dtype=torch.bfloat16),
        torch.tensor([[1.0, float("inf"), float("nan"), -2.0]], dtype=torch.bfloat16),
        torch.tensor([[float("-nan"), 0.5, -0.5, 0.0]], dtype=torch.bfloat16),
    ]
    for tensor in cases:
        bits = sm120_dense_lowp.encode_nvfp4_amax_bits_ref(tensor)
        assert bits.shape == (1,) and bits.dtype == torch.int32
        pts_from_bits = sm120_dense_lowp.finalize_nvfp4_pts_from_amax_bits_ref(bits, inv_denom=inv_denom)
        seed_a = torch.tensor([9], dtype=torch.int32)
        seed_b = torch.tensor([9], dtype=torch.int32)
        pts_direct = sm120_dense_lowp.compute_nvfp4_per_tensor_scale(
            tensor, e4m3_cap=448.0, use_sr=True, seed_counter=seed_a
        )
        pts_fused = sm120_dense_lowp.compute_nvfp4_per_tensor_scale(
            tensor, e4m3_cap=448.0, use_sr=True, seed_counter=seed_b, amax_bits=bits
        )
        assert int(seed_a.item()) == int(seed_b.item()) == 10
        if torch.isnan(tensor.float()).any():
            assert int(bits.item()) == 0x7FC00000
            assert torch.isnan(pts_from_bits).all()
            assert torch.isnan(pts_fused).all()
        else:
            assert torch.equal(pts_from_bits.view(torch.int32), pts_direct.view(torch.int32))
            assert torch.equal(pts_fused.view(torch.int32), pts_direct.view(torch.int32))

    # Bit-exact NVFP4-SR quantization parity with identical sr_seed.
    grad = torch.randn((16, 128), generator=torch.Generator().manual_seed(77), dtype=torch.bfloat16)
    bits = sm120_dense_lowp.encode_nvfp4_amax_bits_ref(grad)
    q1, sf1, pts1 = sm120_dense_lowp.quantize_nvfp4_blocked_ref(grad, use_sr=True, sr_seed=42)
    q2, sf2, pts2 = sm120_dense_lowp.quantize_nvfp4_blocked_ref(grad, use_sr=True, sr_seed=42, amax_bits=bits)
    assert torch.equal(q1, q2)
    assert torch.equal(sf1.view(torch.uint8), sf2.view(torch.uint8))
    assert torch.equal(pts1.view(torch.int32), pts2.view(torch.int32))


def test_verified_amax_bits_guards_reject_mutation_cast_accumulation_and_kill_switch(monkeypatch):
    dy = torch.randn((4, 128), dtype=torch.bfloat16)
    bits = sm120_dense_lowp.encode_nvfp4_amax_bits_ref(dy)
    sm120_dense_lowp.attach_nvfp4_amax_bits(dy, bits)
    assert sm120_dense_lowp.find_verified_nvfp4_amax_bits(dy, expected_dtype=torch.bfloat16) is bits
    assert sm120_dense_lowp.find_verified_nvfp4_amax_bits(dy, expected_dtype=torch.float32) is None

    # Gradient accumulation creates a fresh tensor without metadata.
    summed = dy + torch.ones_like(dy)
    assert sm120_dense_lowp.find_verified_nvfp4_amax_bits(summed, expected_dtype=torch.bfloat16) is None

    # Kill-switch disables consumption.
    with monkeypatch.context() as mp:
        mp.setenv("HALO_SM120_BWD_AMAX_FUSION", "0")
        assert sm120_dense_lowp.find_verified_nvfp4_amax_bits(dy, expected_dtype=torch.bfloat16) is None

    # In-place mutation increments version -> rejected.
    dy.mul_(0.5)
    assert sm120_dense_lowp.find_verified_nvfp4_amax_bits(dy, expected_dtype=torch.bfloat16) is None


# --- 4. End-to-End Muse Glimmer 2-Layer Forward + Backward Verification (COAT + RecomputeScope + Dropout) -----------


@pytest.mark.parametrize("skip_ckpt_down", ["1", "0"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_muse_decoder_eliminates_sibling_mxfp8_quants_and_delivers_all_five_bwd_amax_edges(
    monkeypatch, skip_ckpt_down, checkpointing
):
    """End-to-end 2-layer Muse Glimmer LoRA + plain frozen self_attn.gate_proj test under COAT + optional
    RecomputeScope checkpointing:
    - Forward: input_layernorm + pre_feedforward_layernorm emit MXFP8 once; q_proj, self_attn.gate_proj,
      mlp.gate_proj, and mlp.up_proj launch ZERO separate MXFP8 quantizations (o_proj and down_proj still quantize).
    - Backward: all 5 covered projections per layer (mlp.down_proj, mlp.gate_proj, mlp.up_proj, self_attn.o_proj,
      self_attn.gate_proj) receive verified bit-exact amax_bits directly across their autograd edges!
    - Slot cleanup: zero pre-quantized MXFP8 slot state survives after forward or backward.
    - Numerical parity: gradients with WS9 ON match WS9 OFF bit-for-bit!
    """
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "hybrid")
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    monkeypatch.setenv("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", skip_ckpt_down)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    monkeypatch.delenv("HALO_SM120_NORM_QUANT_FUSION", raising=False)
    monkeypatch.delenv("HALO_SM120_BWD_AMAX_FUSION", raising=False)
    sm120_dense_lowp.clear_prequantized_mxfp8()

    num_layers = 2
    model, lora_mods, plain_mods = _wrap_muse_lora_with_plain_gate(
        num_layers=num_layers, lora_dropout=0.05, checkpointing=checkpointing
    )
    assert len(plain_mods) == num_layers

    # Map weight id -> canonical leaf name for accounting (q_proj, o_proj, self_attn.gate_proj, mlp.gate_proj, ...).
    wid_to_label: dict[int, str] = {}
    for path, leaf, base in (*lora_mods, *plain_mods):
        section = "self_attn" if "self_attn" in path else "mlp"
        wid_to_label[id(base.weight)] = f"{section}.{leaf}"

    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (2, 8), generator=torch.Generator().manual_seed(123))

    def _run_step(*, ws9_on: bool):
        sm120_dense_lowp.clear_prequantized_mxfp8()
        model.zero_grad(set_to_none=True)
        torch.manual_seed(999)
        lora_dropout.reset_lora_dropout_seed_counter(torch.device("cpu"), 999)
        fwd_quant_by_proj: dict[str, int] = {}
        bwd_amax_hits: dict[str, int] = {}
        bwd_amax_misses: dict[str, int] = {}
        real_fwd = sm120_dense_lowp.sm120_dense_linear_fwd
        real_bwd = sm120_dense_lowp.sm120_dense_linear_bwd_dx

        def _spy_fwd(x_2d, weight, bias=None):
            label = wid_to_label.get(id(weight), "other")
            # Track whether _quantize_2d_cuda was actually invoked for this projection.
            called = [0]

            def _counting_quant(*a, **kw):
                called[0] += 1
                return _fake_quantize_2d_cpu(*a, **kw)

            with patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_counting_quant):
                out = real_fwd(x_2d, weight, bias)
            fwd_quant_by_proj[label] = fwd_quant_by_proj.get(label, 0) + called[0]
            return out

        def _spy_bwd(grad_out_2d, weight, *, amax_bits=None):
            label = wid_to_label.get(id(weight), "other")
            if amax_bits is not None:
                expected = sm120_dense_lowp.encode_nvfp4_amax_bits_ref(grad_out_2d)
                assert torch.equal(amax_bits, expected), f"amax_bits mismatch on {label}"
                bwd_amax_hits[label] = bwd_amax_hits.get(label, 0) + 1
            else:
                bwd_amax_misses[label] = bwd_amax_misses.get(label, 0) + 1
            return real_bwd(grad_out_2d, weight, amax_bits=amax_bits)

        with monkeypatch.context() as mp:
            mp.setenv("HALO_SM120_NORM_QUANT_FUSION", "1" if ws9_on else "0")
            mp.setenv("HALO_SM120_BWD_AMAX_FUSION", "1" if ws9_on else "0")
            with (
                patch.object(sm120_dense_lowp, "is_sm120_cuda_device", return_value=True),
                patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp", return_value=True),
                patch.object(
                    sm120_dense_lowp, "get_or_build_sm120_dense_weight_cache", side_effect=_make_fake_sm120_cache
                ),
                patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_fake_quantize_2d_cpu),
                patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", side_effect=_fake_quack_mm),
                patch.object(sm120_dense_lowp, "sm120_dense_linear_fwd", side_effect=_spy_fwd),
                patch.object(sm120_dense_lowp, "sm120_dense_linear_bwd_dx", side_effect=_spy_bwd),
                patch.object(fused_lora, "sm120_dense_linear_fwd", side_effect=_spy_fwd),
                patch.object(fused_lora, "sm120_dense_linear_bwd_dx", side_effect=_spy_bwd),
                patch.object(muse_kernels, "sm120_dense_linear_fwd", side_effect=_spy_fwd),
                patch.object(muse_kernels, "sm120_dense_linear_bwd_dx", side_effect=_spy_bwd),
                patch("halo.models.families.muse_glimmer.is_sm120_dense_lowp_active", return_value=True),
                coat_actcomp_context(model, enabled=True, min_numel=1, min_last_dim=16),
            ):
                out = model(input_ids=ids, use_cache=False)
                assert getattr(sm120_dense_lowp._prequant_mxfp8_local, "slot", None) is None
                loss = out.logits.float().pow(2).mean()
                loss.backward()
                assert getattr(sm120_dense_lowp._prequant_mxfp8_local, "slot", None) is None
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
        return loss.detach().clone(), grads, fwd_quant_by_proj, bwd_amax_hits, bwd_amax_misses

    loss_on, grads_on, fwd_on, hits_on, misses_on = _run_step(ws9_on=True)
    loss_off, grads_off, fwd_off, hits_off, misses_off = _run_step(ws9_on=False)

    # Part 1: zero redundant MXFP8 forward quantizations on all 4 sibling projections (even across checkpoint replay!).
    for sibling in ("self_attn.q_proj", "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj"):
        assert fwd_on.get(sibling, 0) == 0, f"expected 0 MXFP8 quant calls for {sibling}, got {fwd_on}"
        expected_off = num_layers * (2 if checkpointing else 1)
        assert fwd_off.get(sibling, 0) == expected_off, f"kill-switch failed for {sibling}: {fwd_off}"
    # o_proj and down_proj are non-sibling consumers and still quantize normally.
    assert fwd_on.get("self_attn.o_proj", 0) == fwd_off.get("self_attn.o_proj", 0)
    assert fwd_on.get("mlp.down_proj", 0) == fwd_off.get("mlp.down_proj", 0)

    # Part 2: all 5 covered backward projections receive verified amax_bits on every layer that runs backward!
    # Without gradient checkpointing (which enables input_require_grads on embed_tokens), layer 0's frozen
    # self_attn.gate_proj receives frozen embed_tokens input and skips backward (num_layers - 1 calls).
    expected_bwd = {
        "mlp.down_proj": num_layers,
        "mlp.gate_proj": num_layers,
        "mlp.up_proj": num_layers,
        "self_attn.o_proj": num_layers,
        "self_attn.gate_proj": num_layers if checkpointing else num_layers - 1,
    }
    for proj, expected_count in expected_bwd.items():
        assert hits_on.get(proj, 0) == expected_count, (
            f"expected {expected_count} bwd amax hits on {proj}, got {hits_on}"
        )
        assert misses_on.get(proj, 0) == 0, f"unexpected bwd amax miss on {proj}: {misses_on}"
        assert hits_off.get(proj, 0) == 0, f"kill-switch failed for bwd amax on {proj}: {hits_off}"
        assert misses_off.get(proj, 0) == expected_count

    # Exact bit-for-bit forward loss and LoRA gradient parity between WS9 ON and WS9 OFF!
    assert torch.equal(loss_on, loss_off)
    assert grads_on.keys() == grads_off.keys() and len(grads_on) > 0
    for name, g_off in grads_off.items():
        assert torch.equal(grads_on[name], g_off), f"gradient drift on {name}"


def test_mxfp8_bwd_override_skips_amax_emission_for_overridden_projection(monkeypatch):
    """When HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS=o_proj, post_attention_layernorm must not waste work emitting
    NVFP4 amax bits while post_feedforward_layernorm, SwiGLU, and sigmoid_gate continue emitting them."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "hybrid")
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", "o_proj")

    model, lora_mods, plain_mods = _wrap_muse_lora_with_plain_gate(num_layers=2, lora_dropout=0.0)
    wid_to_label = {
        id(b.weight): f"{'self_attn' if 'self_attn' in path else 'mlp'}.{leaf}"
        for path, leaf, b in (*lora_mods, *plain_mods)
    }
    bwd_amax_hits: dict[str, int] = {}
    real_bwd = sm120_dense_lowp.sm120_dense_linear_bwd_dx

    def _spy_bwd(grad_out_2d, weight, *, amax_bits=None):
        label = wid_to_label.get(id(weight), "other")
        if amax_bits is not None:
            bwd_amax_hits[label] = bwd_amax_hits.get(label, 0) + 1
        return real_bwd(grad_out_2d, weight, amax_bits=amax_bits)

    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (1, 8), generator=torch.Generator().manual_seed(17))
    with (
        patch.object(sm120_dense_lowp, "is_sm120_cuda_device", return_value=True),
        patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp", return_value=True),
        patch.object(sm120_dense_lowp, "get_or_build_sm120_dense_weight_cache", side_effect=_make_fake_sm120_cache),
        patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_fake_quantize_2d_cpu),
        patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", side_effect=_fake_quack_mm),
        patch.object(sm120_dense_lowp, "sm120_dense_linear_bwd_dx", side_effect=_spy_bwd),
        patch.object(fused_lora, "sm120_dense_linear_bwd_dx", side_effect=_spy_bwd),
        patch.object(muse_kernels, "sm120_dense_linear_bwd_dx", side_effect=_spy_bwd),
        patch("halo.models.families.muse_glimmer.is_sm120_dense_lowp_active", return_value=True),
    ):
        model(input_ids=ids, use_cache=False).logits.float().pow(2).mean().backward()

    assert bwd_amax_hits.get("self_attn.o_proj", 0) == 0
    assert bwd_amax_hits.get("mlp.down_proj", 0) == 2
    assert bwd_amax_hits.get("mlp.gate_proj", 0) == 2
    assert bwd_amax_hits.get("mlp.up_proj", 0) == 2
    assert bwd_amax_hits.get("self_attn.gate_proj", 0) == 1


def test_warm_sm120_dense_kernels_warms_amax_bits_finalizer_without_shifting_sr_counter(monkeypatch):
    """_warm_sm120_dense_kernels precompiles the amax_bits finalizer for both INC_SEED=False and INC_SEED=True while
    preserving the live SM120 SR seed counter."""
    monkeypatch.delenv("HALO_SM120_BWD_AMAX_FUSION", raising=False)
    fake_dev = SimpleNamespace(type="cuda", index=0)
    counter = torch.tensor([23], dtype=torch.int32)
    sm120_dense_lowp._sr_seed_counters[0] = counter
    sm120_dense_lowp._warmed_gemm_variants.clear()
    real_ones, real_zeros = torch.ones, torch.zeros
    seen_amax_bits_calls: list[tuple[bool, int]] = []
    real_compute_pts = sm120_dense_lowp.compute_nvfp4_per_tensor_scale

    def _spy_pts(x_c, *, e4m3_cap, use_sr=False, seed_counter=None, amax_bits=None):
        if amax_bits is not None:
            seen_amax_bits_calls.append((use_sr, int(amax_bits.storage_offset())))
        return real_compute_pts(x_c, e4m3_cap=e4m3_cap, use_sr=use_sr, seed_counter=seed_counter, amax_bits=amax_bits)

    try:
        with (
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch, "ones", lambda shape, dtype=None, device=None: real_ones(shape, dtype=dtype)),
            patch.object(torch, "zeros", lambda shape, dtype=None, device=None: real_zeros(shape, dtype=dtype)),
            patch.object(sm120_dense_lowp, "compute_nvfp4_per_tensor_scale", side_effect=_spy_pts),
            patch.object(
                sm120_dense_lowp,
                "_quantize_2d_cuda",
                side_effect=lambda x, fmt, **kw: (
                    counter.add_(1) if kw.get("use_sr") else None,
                    sm120_dense_lowp._QuantizedMatrix(torch.empty((1,)), torch.empty((1,)), fmt),
                )[1],
            ),
            patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", return_value=real_zeros((1, 1))),
        ):
            sm120_dense_lowp._warm_sm120_dense_kernels(fake_dev, "mxfp8", "nvfp4", has_bias=False)  # type: ignore[arg-type]
        assert seen_amax_bits_calls == [(False, 1), (True, 1)]
        assert int(counter.item()) == 23
    finally:
        sm120_dense_lowp._sr_seed_counters.pop(0, None)
        sm120_dense_lowp._warmed_gemm_variants.clear()


def test_inference_mode_bf16_muse_forward_and_mxfp8_slot_never_read_version(monkeypatch):
    """BF16 Muse Glimmer forward and MXFP8/amax handoff helpers never read ``._version`` on inference tensors."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "hybrid")
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    monkeypatch.delenv("HALO_SM120_NORM_QUANT_FUSION", raising=False)
    sm120_dense_lowp.clear_prequantized_mxfp8()

    model, _, _ = _wrap_muse_lora_with_plain_gate(num_layers=1, lora_dropout=0.0)
    model.eval()
    vocab = model.config.text_config.vocab_size
    ids = torch.randint(0, vocab, (1, 8), generator=torch.Generator().manual_seed(29))

    with (
        patch.object(sm120_dense_lowp, "is_sm120_cuda_device", return_value=True),
        patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp", return_value=True),
        patch.object(sm120_dense_lowp, "get_or_build_sm120_dense_weight_cache", side_effect=_make_fake_sm120_cache),
        patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_fake_quantize_2d_cpu),
        patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", side_effect=_fake_quack_mm),
        patch("halo.models.families.muse_glimmer.is_sm120_dense_lowp_active", return_value=True),
        torch.inference_mode(),
    ):
        x_inf = torch.randn((4, 128), dtype=torch.bfloat16)
        w_inf = torch.zeros((128,), dtype=torch.bfloat16)
        q_inf, sf_inf = sm120_dense_lowp.quantize_mxfp8_blocked_ref(x_inf)
        sm120_dense_lowp.publish_prequantized_mxfp8(x_inf, q_inf, sf_inf)
        assert sm120_dense_lowp.find_prequantized_mxfp8(x_inf) is None
        with sm120_dense_lowp.share_mxfp8_input(x_inf):
            assert sm120_dense_lowp.find_prequantized_mxfp8(x_inf) is None
        sm120_dense_lowp.attach_nvfp4_amax_bits(x_inf, torch.zeros((1,), dtype=torch.int32))
        assert sm120_dense_lowp.find_verified_nvfp4_amax_bits(x_inf) is None
        y_inf = muse_kernels.centered_rms_norm(x_inf, w_inf, 1e-6, emit_mxfp8=True)
        assert sm120_dense_lowp.find_prequantized_mxfp8(y_inf) is None

        out_on = model(input_ids=ids, use_cache=False).logits
        with monkeypatch.context() as mp:
            mp.setenv("HALO_SM120_NORM_QUANT_FUSION", "0")
            out_off = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(out_on, out_off)
    assert getattr(sm120_dense_lowp._prequant_mxfp8_local, "slot", None) is None


def test_amax_bits_offset_slice_rebases_to_aligned_storage_base_and_offset():
    """Odd-slot slices like ``amax_pair[1:2]`` rebase to the aligned base pointer + integer element offset so Triton
    never compiles a second pointer-alignment variant on ``up_proj`` backward."""
    amax_pair = torch.tensor([0x3F800000, 0x40000000], dtype=torch.int32)
    base0, off0 = sm120_dense_lowp._aligned_amax_bits_base_and_offset(amax_pair[0:1])
    base1, off1 = sm120_dense_lowp._aligned_amax_bits_base_and_offset(amax_pair[1:2])
    assert off0 == 0 and off1 == 1
    assert base0.data_ptr() == amax_pair.data_ptr()
    assert base1.data_ptr() == amax_pair.data_ptr()
    assert int(base0[off0].item()) == 0x3F800000
    assert int(base1[off1].item()) == 0x40000000
    # Finalizer reference reads exact slot value for both slots.
    inv_denom = 1.0 / (448.0 * 6.0)
    pts0 = sm120_dense_lowp.finalize_nvfp4_pts_from_amax_bits_ref(amax_pair[0:1], inv_denom=inv_denom)
    pts1 = sm120_dense_lowp.finalize_nvfp4_pts_from_amax_bits_ref(amax_pair[1:2], inv_denom=inv_denom)
    assert float(pts0.item()) == pytest.approx(1.0 * inv_denom)
    assert float(pts1.item()) == pytest.approx(2.0 * inv_denom)


# --- 5. CUDA-Conditional SM120 Bit-Exact Triton Kernel & CUDA Graph Tests -------------------------------------------


@pytest.mark.skipif(not sm120_dense_lowp.is_sm120_cuda_device(), reason="requires Blackwell sm_120 CUDA GPU")
@pytest.mark.parametrize("rows,width", [(3, 128), (130, 256), (256, 6656)])
def test_cuda_fused_centered_norm_mxfp8_matches_separate_kernels_bitwise(rows, width):
    """On SM120 GPU, _launch_centered_norm_mxfp8 must match _launch_centered_norm + _quantize_2d_cuda('mxfp8')
    bit-for-bit across y_bf16, rstd, q_f8, and blocked E8M0 scale factors (including M-padding zeros)."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(303 + rows + width)
    x = torch.randn((rows, width), generator=gen, device=device, dtype=torch.bfloat16)
    weight = torch.randn((width,), generator=gen, device=device, dtype=torch.bfloat16) * 0.05

    y_ref, _, rstd_ref = muse_kernels._launch_centered_norm(x, weight, 1e-6)
    qmat_ref = sm120_dense_lowp._quantize_2d_cuda(y_ref, "mxfp8")

    y_fused, _, rstd_fused, q_fused, sf_fused = muse_kernels._launch_centered_norm_mxfp8(x, weight, 1e-6)
    assert torch.equal(y_fused.view(torch.int16), y_ref.view(torch.int16))
    assert torch.equal(rstd_fused.view(torch.int32), rstd_ref.view(torch.int32))
    assert torch.equal(q_fused.view(torch.uint8), qmat_ref.qdata.view(torch.uint8))
    assert torch.equal(sf_fused, qmat_ref.scale.view(torch.uint8))


@pytest.mark.skipif(not sm120_dense_lowp.is_sm120_cuda_device(), reason="requires Blackwell sm_120 CUDA GPU")
def test_cuda_fused_bwd_amax_producers_match_full_scan_bitwise_and_capture_in_cuda_graph():
    """On SM120 GPU, every fused backward amax producer (centered norm, sigmoid gate, SwiGLU, SwiGLU recompute)
    matches _fused_nvfp4_amax_pts_kernel bit-for-bit (including NaN and +Inf) and captures cleanly in a CUDA Graph."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(404)

    # 1) Centered norm backward amax
    x = torch.randn((130, 256), generator=gen, device=device, dtype=torch.bfloat16)
    w = torch.randn((256,), generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    grad = torch.randn((130, 256), generator=gen, device=device, dtype=torch.bfloat16)
    _, saved_x, rstd = muse_kernels._launch_centered_norm(x, w, 1e-6)
    dx_ref, _ = muse_kernels._launch_centered_norm_backward(grad, saved_x, w, rstd, False, emit_amax=False)
    dx_fused, _ = muse_kernels._launch_centered_norm_backward(grad, saved_x, w, rstd, False, emit_amax=True)
    assert torch.equal(dx_fused.view(torch.int16), dx_ref.view(torch.int16))
    bits = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_fused, expected_dtype=torch.bfloat16)
    assert bits is not None
    pts_ref = sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dx_ref, e4m3_cap=448.0, use_sr=False)
    pts_fused = sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dx_fused, e4m3_cap=448.0, use_sr=False, amax_bits=bits)
    assert torch.equal(pts_fused.view(torch.int32), pts_ref.view(torch.int32))

    # 2) Sigmoid gate backward amax
    attn = torch.randn((130, 256), generator=gen, device=device, dtype=torch.bfloat16)
    gate = torch.randn((130, 256), generator=gen, device=device, dtype=torch.bfloat16)
    _, dgate_ref = muse_kernels._launch_sigmoid_gate_backward(grad, attn, gate, emit_gate_amax=False)
    _, dgate_fused = muse_kernels._launch_sigmoid_gate_backward(grad, attn, gate, emit_gate_amax=True)
    assert torch.equal(dgate_fused.view(torch.int16), dgate_ref.view(torch.int16))
    bits_sg = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dgate_fused, expected_dtype=torch.bfloat16)
    assert bits_sg is not None
    assert torch.equal(
        sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dgate_fused, e4m3_cap=448.0, amax_bits=bits_sg).view(
            torch.int32
        ),
        sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dgate_ref, e4m3_cap=448.0).view(torch.int32),
    )

    # 3) SwiGLU recompute backward amax (including NaN propagation)
    up = torch.randn((130, 256), generator=gen, device=device, dtype=torch.bfloat16)
    for need_act in (False, True):
        dg_ref, du_ref, act_ref = muse_kernels._launch_swiglu_backward_recompute(grad, gate, up, need_act=need_act)
        dg_f, du_f, act_f, b_dg, b_du = muse_kernels._launch_swiglu_backward_recompute_amax(
            grad, gate, up, need_act=need_act
        )
        assert torch.equal(dg_f.view(torch.int16), dg_ref.view(torch.int16))
        assert torch.equal(du_f.view(torch.int16), du_ref.view(torch.int16))
        if need_act:
            assert act_f is not None and act_ref is not None
            assert torch.equal(act_f.view(torch.int16), act_ref.view(torch.int16))
        assert torch.equal(
            sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dg_f, e4m3_cap=448.0, amax_bits=b_dg).view(torch.int32),
            sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dg_ref, e4m3_cap=448.0).view(torch.int32),
        )
        assert torch.equal(
            sm120_dense_lowp.compute_nvfp4_per_tensor_scale(du_f, e4m3_cap=448.0, amax_bits=b_du).view(torch.int32),
            sm120_dense_lowp.compute_nvfp4_per_tensor_scale(du_ref, e4m3_cap=448.0).view(torch.int32),
        )

    # NaN propagation check
    grad_nan = grad.clone()
    grad_nan[17, 5] = float("nan")
    _, _, _, b_dg_nan, b_du_nan = muse_kernels._launch_swiglu_backward_recompute_amax(
        grad_nan, gate, up, need_act=False
    )
    assert int(b_dg_nan.item()) == 0x7FC00000 and int(b_du_nan.item()) == 0x7FC00000
    assert torch.isnan(
        sm120_dense_lowp.compute_nvfp4_per_tensor_scale(grad_nan, e4m3_cap=448.0, amax_bits=b_dg_nan)
    ).all()

    # 4) CUDA Graph capture + replay safety (zero leaked slot state, bit-exact replay)
    static_x = x.clone()
    static_w = w.clone()
    static_g = grad.clone()
    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        y_w, _, rstd_w, q_w, sf_w = muse_kernels._launch_centered_norm_mxfp8(static_x, static_w, 1e-6)
        sm120_dense_lowp.publish_prequantized_mxfp8(y_w, q_w, sf_w)
        with sm120_dense_lowp.share_mxfp8_input(y_w):
            _ = sm120_dense_lowp.find_prequantized_mxfp8(y_w)
        dx_w, _ = muse_kernels._launch_centered_norm_backward(
            static_g, static_x, static_w, rstd_w, False, emit_amax=True
        )
        bits_w = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_w, expected_dtype=torch.bfloat16)
        _ = sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dx_w, e4m3_cap=448.0, amax_bits=bits_w)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_cap, _, rstd_cap, q_cap, sf_cap = muse_kernels._launch_centered_norm_mxfp8(static_x, static_w, 1e-6)
        sm120_dense_lowp.publish_prequantized_mxfp8(y_cap, q_cap, sf_cap)
        with sm120_dense_lowp.share_mxfp8_input(y_cap):
            hit = sm120_dense_lowp.find_prequantized_mxfp8(y_cap)
            assert hit is not None
        dx_cap, _ = muse_kernels._launch_centered_norm_backward(
            static_g, static_x, static_w, rstd_cap, False, emit_amax=True
        )
        bits_cap = sm120_dense_lowp.find_verified_nvfp4_amax_bits(dx_cap, expected_dtype=torch.bfloat16)
        assert bits_cap is not None
        pts_cap = sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dx_cap, e4m3_cap=448.0, amax_bits=bits_cap)
    assert getattr(sm120_dense_lowp._prequant_mxfp8_local, "slot", None) is None

    # Replay with updated inputs and verify bit-exact parity against eager!
    static_x.mul_(1.75)
    static_g.mul_(-2.25)
    graph.replay()
    y_eag, _, rstd_eag, q_eag, sf_eag = muse_kernels._launch_centered_norm_mxfp8(static_x, static_w, 1e-6)
    dx_eag, _ = muse_kernels._launch_centered_norm_backward(
        static_g, static_x, static_w, rstd_eag, False, emit_amax=True
    )
    pts_eag = sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dx_eag, e4m3_cap=448.0)
    assert torch.equal(y_cap.view(torch.int16), y_eag.view(torch.int16))
    assert torch.equal(q_cap.view(torch.uint8), q_eag.view(torch.uint8))
    assert torch.equal(sf_cap, sf_eag)
    assert torch.equal(pts_cap.view(torch.int32), pts_eag.view(torch.int32))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
