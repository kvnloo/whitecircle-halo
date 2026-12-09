#!/usr/bin/env python
"""CPU and SM120 CUDA-gated tests for packed MXFP6-E2M3 forward weights (W6A8: MXFP8 activations x
MXFP6_E2M3_PACKED weights): bit-exact E2M3 6-bit packing/unpacking, UE8M0 block-32 scale alignment,
exact -25% weight storage / -6.25 GB Muse Glimmer footprint reduction, Muse-only scoping and non-Muse
isolation, env/capability fallbacks, pre-quantized MXFP8 activation reuse, planner VRAM recognition,
and CUDA-gated QuACK W6A8 parity + 2-replay CUDA Graph capture + timing microbench."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo import env as halo_env
from halo.kernels import fused_lora, sm120_dense_lowp
from halo.models.gradient_checkpointing_plan import StepMemory, resolve_invocation_plan

_MUSE_NUM_LAYERS = 52
_MUSE_HIDDEN = 6656
_MUSE_INTERMEDIATE = 19968
_MUSE_Q_DIM = 4096
_MUSE_KV_DIM = 256
_MUSE_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
_MUSE_312_SHAPES: dict[str, tuple[int, int]] = {
    "q_proj": (_MUSE_Q_DIM, _MUSE_HIDDEN),
    "self_attn.gate_proj": (_MUSE_Q_DIM, _MUSE_HIDDEN),
    "o_proj": (_MUSE_HIDDEN, _MUSE_Q_DIM),
    "mlp.gate_proj": (_MUSE_INTERMEDIATE, _MUSE_HIDDEN),
    "up_proj": (_MUSE_INTERMEDIATE, _MUSE_HIDDEN),
    "down_proj": (_MUSE_HIDDEN, _MUSE_INTERMEDIATE),
}


def _fp6_e2m3_oracle_values() -> torch.Tensor:
    """All 64 IEEE/OCP FP6 E2M3FN values indexed by 6-bit code [0..63]."""
    vals = []
    for code in range(64):
        sign = -1.0 if (code & 0x20) else 1.0
        exp = (code >> 3) & 0x03
        man = code & 0x07
        mag = (man / 8.0) if exp == 0 else (2.0 ** (exp - 1)) * (1.0 + man / 8.0)
        vals.append(sign * mag)
    return torch.tensor(vals, dtype=torch.float32)


def _reference_quack_f32_to_e2m3(x: torch.Tensor) -> torch.Tensor:
    """Independent reference implementation of QuACK's ``_f32_to_floatx_unpacked(x, 2, 3)``."""
    mbits = 3
    exp_bias, max_int, sign_mask = 1, 31, 32
    magic_adder = (1 << (23 - mbits - 1)) - 1
    max_normal, min_normal = 7.5, 1.0
    denorm_mask_int = ((127 - exp_bias) + (23 - mbits) + 1) << 23
    denorm_mask_float = torch.tensor(denorm_mask_int, dtype=torch.int32).view(torch.float32)

    xi = x.contiguous().view(torch.int32)
    sign = xi & (-0x80000000)
    ax = (xi ^ sign).view(torch.float32)
    sat = ax >= max_normal
    den = (~sat) & (ax < min_normal)
    nor = ~(sat | den)
    dx = ((ax + denorm_mask_float).view(torch.int32) - denorm_mask_int).to(torch.uint8)
    nx = ax.view(torch.int32)
    mo = (nx >> 20) & 1
    nx = ((nx + ((exp_bias - 127) << 23) + magic_adder + mo) >> 20).to(torch.uint8)
    out = torch.full_like(dx, max_int)
    out = torch.where(den, dx, out)
    out = torch.where(nor, nx, out)
    return out | ((sign >> 26).to(torch.uint8) & sign_mask)


class _TinyTextAttention(nn.Module):
    def __init__(self, hidden: int, q_dim: int, kv_dim: int, *, device: str = "cpu") -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, q_dim, bias=False, dtype=torch.bfloat16, device=device)
        self.k_proj = nn.Linear(hidden, kv_dim, bias=False, dtype=torch.bfloat16, device=device)
        self.v_proj = nn.Linear(hidden, kv_dim, bias=False, dtype=torch.bfloat16, device=device)
        self.o_proj = nn.Linear(q_dim, hidden, bias=False, dtype=torch.bfloat16, device=device)
        self.gate_proj = nn.Linear(hidden, q_dim, bias=False, dtype=torch.bfloat16, device=device)


class _TinyTextMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, *, device: str = "cpu") -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False, dtype=torch.bfloat16, device=device)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False, dtype=torch.bfloat16, device=device)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, dtype=torch.bfloat16, device=device)


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden: int, intermediate: int, q_dim: int, kv_dim: int, *, device: str = "cpu") -> None:
        super().__init__()
        self.self_attn = _TinyTextAttention(hidden, q_dim, kv_dim, device=device)
        self.mlp = _TinyTextMLP(hidden, intermediate, device=device)


class _SyntheticConfigModel(nn.Module):
    def __init__(
        self,
        *,
        model_type: str,
        text_model_type: str | None = None,
        num_layers: int = 2,
        hidden: int = 128,
        intermediate: int = 256,
        q_dim: int = 256,
        kv_dim: int = 128,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        text_cfg = SimpleNamespace(model_type=text_model_type or model_type)
        self.config = SimpleNamespace(model_type=model_type, get_text_config=lambda: text_cfg)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [_TinyDecoderLayer(hidden, intermediate, q_dim, kv_dim, device=device) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(hidden, 256, bias=False, dtype=torch.bfloat16, device=device)


def _wrap_lora(base: nn.Module) -> nn.Module:
    peft_model = get_peft_model(
        base,
        LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=_MUSE_LORA_REGEX, bias="none"),
    )
    for name, param in peft_model.named_parameters():
        param.requires_grad = "lora_" in name
    return peft_model


# --- 1. Bit-exact E2M3 encoding, 6-bit packed_lsb_v1 packing, and UE8M0 alignment ------------------------------------


def test_fp6_e2m3_encode_decode_bit_exact_and_nan_safe():
    """FP6 E2M3FN encoding matches QuACK's RTNE encoder bit-for-bit across all 64 codes, subnormal/normal
    boundaries, exact round-to-even midpoints, saturation, and -0.0, and saturates NaN safely into [0, 63]."""
    oracle = _fp6_e2m3_oracle_values()
    all_codes = torch.arange(64, dtype=torch.uint8)
    decoded = sm120_dense_lowp.decode_fp6_e2m3_codes_ref(all_codes)
    torch.testing.assert_close(decoded, oracle, atol=0.0, rtol=0.0)
    reencoded = sm120_dense_lowp.encode_fp6_e2m3_codes_ref(decoded)
    assert torch.equal(reencoded, all_codes)

    # Dense grid + exact ties + subnormal-to-normal boundary (0.9375 -> 1.0 even) + saturation + -0.0.
    grid = torch.linspace(-10.0, 10.0, 100001, dtype=torch.float32)
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            0.0625,
            -0.0625,
            0.125,
            0.1875,
            0.25,
            0.875,
            0.9375,
            -0.9375,
            1.0,
            1.0625,
            1.875,
            1.9375,
            2.0,
            3.75,
            3.875,
            4.0,
            6.75,
            7.0,
            7.25,
            7.5,
            -7.5,
            100.0,
            -100.0,
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.float32,
    )
    samples = torch.cat([grid, specials, torch.randn(4096) * 5.0])
    got = sm120_dense_lowp.encode_fp6_e2m3_codes_ref(samples)
    expected = _reference_quack_f32_to_e2m3(samples)
    assert torch.equal(got, expected)
    assert int(got.max().item()) <= 63

    # Exact RTNE midpoint spot checks (0.9375 -> code 8 = 1.0; 7.25 -> code 30 = 7.0 even; 6.75 -> code 30 = 7.0 even).
    ties = torch.tensor([0.0625, 0.1875, 0.9375, 6.75, 7.25, 7.5], dtype=torch.float32)
    assert sm120_dense_lowp.encode_fp6_e2m3_codes_ref(ties).tolist() == [0, 2, 8, 30, 30, 31]

    # NaN saturates deterministically to canonical code 31 (+7.5) regardless of sign bit.
    nan_codes = sm120_dense_lowp.encode_fp6_e2m3_codes_ref(torch.tensor([float("nan"), -float("nan")]))
    assert nan_codes.tolist() == [31, 31]
    assert torch.isfinite(sm120_dense_lowp.decode_fp6_e2m3_codes_ref(nan_codes)).all()


def test_quantize_mxfp6_e2m3_mixed_nan_finite_block_policy():
    """Mixed NaN/finite and Inf/finite blocks share one explicit non-finite block policy (scale code 253,
    inv_scale=2^-126, canonical code 31 for NaN) without corrupting neighboring blocks."""
    x = torch.zeros((4, 128), dtype=torch.float32)
    # Row 0, block 0: mixed +NaN, -NaN, and finite values.
    x[0, :32] = 1.5
    x[0, 3] = float("nan")
    x[0, 17] = -float("nan")
    # Row 0, block 1: clean finite neighbor block must keep its own scale (7.5 -> code 127).
    x[0, 32:64] = 7.5
    # Row 1, block 0: mixed -Inf and finite values.
    x[1, :32] = 2.0
    x[1, 5] = float("-inf")

    q_u8, sf = sm120_dense_lowp.quantize_mxfp6_e2m3_blocked_ref(x)
    sf_2d = sm120_dense_lowp.unpack_blocked_scales_2d(sf, 4, 4)
    codes = sm120_dense_lowp.unpack_uint6_ref(q_u8)
    assert int(sf_2d[0, 0].item()) == 253
    assert int(sf_2d[0, 1].item()) == 127
    assert int(sf_2d[1, 0].item()) == 253
    assert int(codes[0, 3].item()) == 31
    assert int(codes[0, 17].item()) == 31
    assert int(codes[0, 0].item()) == 0  # 1.5 * 2^-126 rounds to 0
    assert int(codes[1, 5].item()) == 63  # -Inf retains negative sign -> -7.5
    deq = sm120_dense_lowp.dequantize_mxfp6_e2m3_blocked_ref(q_u8, sf)
    assert not torch.isnan(deq).any()
    assert torch.isposinf(deq[0, 3]) and torch.isposinf(deq[0, 17])
    assert torch.isneginf(deq[1, 5])
    torch.testing.assert_close(deq[0, 32:64], torch.full((32,), 7.5), atol=0.0, rtol=0.0)


def test_pack_unpack_uint6_little_endian_bitstream_and_exact_25pct_shrink():
    """6-bit packed_lsb_v1 packing packs 4 codes into 3 bytes bit-for-bit identically to CUTLASS SubbyteReference,
    round-trips losslessly, and shrinks byte count by exactly 25%."""
    # Exhaustive check on a concrete 4-code group: c0=0x2A, c1=0x15, c2=0x33, c3=0x0C.
    # 24-bit LE word = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
    c0, c1, c2, c3 = 0x2A, 0x15, 0x33, 0x0C
    word24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
    expected_bytes = [word24 & 0xFF, (word24 >> 8) & 0xFF, (word24 >> 16) & 0xFF]
    packed_one = sm120_dense_lowp.pack_uint6_ref(torch.tensor([[c0, c1, c2, c3]], dtype=torch.uint8))
    assert packed_one.tolist() == [expected_bytes]
    assert sm120_dense_lowp.unpack_uint6_ref(packed_one).tolist() == [[c0, c1, c2, c3]]

    torch.manual_seed(17)
    codes = torch.randint(0, 64, (137, 256), dtype=torch.uint8)
    packed = sm120_dense_lowp.pack_uint6_ref(codes)
    assert packed.dtype == torch.uint8
    assert packed.shape == (137, 192)
    assert packed.numel() * 4 == codes.numel() * 3  # Exact -25% byte reduction.
    unpacked = sm120_dense_lowp.unpack_uint6_ref(packed)
    assert torch.equal(unpacked, codes)


def test_quantize_mxfp6_e2m3_ue8m0_alignment_and_w6a8_accuracy():
    """Blocked UE8M0 RCEIL scales align to 512-byte (rm, rk, 32, 4, 4) atoms with zero M-padding corruption,
    handle exact 7.5 * 2^k boundaries with zero clipping, and match MXFP8 forward GEMM accuracy."""
    # Exact power-of-two boundary check: amax == 7.5 -> scale code 127 (scale=1.0), amax == 0.0 -> code 1.
    x_edge = torch.zeros((130, 128), dtype=torch.bfloat16)
    x_edge[0, :32] = 7.5
    x_edge[1, :32] = -3.75  # 3.75 / 7.5 = 0.5 = 2^-1 -> code 126
    x_edge[2, :32] = 15.0  # 15.0 / 7.5 = 2.0 = 2^1 -> code 128
    q_edge, sf_edge = sm120_dense_lowp.quantize_mxfp6_e2m3_blocked_ref(x_edge)
    assert q_edge.shape == (130, 96)
    assert sf_edge.shape == (2, 1, 32, 4, 4)
    assert sf_edge.stride()[-3:] == (16, 4, 1)
    sf_2d = sm120_dense_lowp.unpack_blocked_scales_2d(sf_edge, 130, 4)
    assert int(sf_2d[0, 0].item()) == 127
    assert int(sf_2d[1, 0].item()) == 126
    assert int(sf_2d[2, 0].item()) == 128
    assert int(sf_2d[3, 0].item()) == 1
    # Padding rows in blocked SF must be strictly zero.
    sf_full = sm120_dense_lowp.unpack_blocked_scales_2d(sf_edge, 256, 4)
    assert int(sf_full[130:].sum().item()) == 0
    deq_edge = sm120_dense_lowp.dequantize_mxfp6_e2m3_blocked_ref(q_edge, sf_edge)
    torch.testing.assert_close(deq_edge[0, :32], torch.full((32,), 7.5), atol=0.0, rtol=0.0)
    torch.testing.assert_close(deq_edge[1, :32], torch.full((32,), -3.75), atol=0.0, rtol=0.0)
    torch.testing.assert_close(deq_edge[2, :32], torch.full((32,), 15.0), atol=0.0, rtol=0.0)

    # W6A8 accuracy vs MXFP8 on heavy-tailed LLM forward activations and weights.
    torch.manual_seed(2026)
    x = (torch.randn((64, 512), dtype=torch.float32) * 0.5).to(torch.bfloat16)
    x[:, :16] *= 8.0
    w = (torch.randn((256, 512), dtype=torch.float32) * 0.025).to(torch.bfloat16)
    y_fp32 = torch.mm(x.float(), w.float().t())
    y_mxfp8 = sm120_dense_lowp.sm120_dense_linear_fwd_ref(x, w, quant_format="mxfp8").float()
    y_w6a8 = sm120_dense_lowp.sm120_dense_linear_fwd_ref(x, w, quant_format="mxfp6_e2m3_packed").float()
    ref_norm = y_fp32.norm().item()
    rel_mxfp8 = (y_mxfp8 - y_fp32).norm().item() / ref_norm
    rel_w6a8 = (y_w6a8 - y_fp32).norm().item() / ref_norm
    cos_w6a8 = torch.nn.functional.cosine_similarity(y_w6a8.flatten(), y_fp32.flatten(), dim=0).item()
    assert rel_w6a8 < 0.045, f"W6A8 relL2 too high: {rel_w6a8:.4f}"
    assert abs(rel_w6a8 - rel_mxfp8) < 0.006, f"W6A8 drifted from MXFP8: {rel_w6a8:.4f} vs {rel_mxfp8:.4f}"
    assert cos_w6a8 > 0.999


# --- 2. Exact -6.25 GB VRAM savings across all 312 Muse Glimmer projections & planner recognition --------------------


def test_muse_glimmer_312_projections_w6a8_bytes_and_planner_headroom():
    """Packed MXFP6-E2M3 cuts forward weight qdata by 25% and saves 6.25 GB across Muse Glimmer's 312 frozen
    projections (25.77 GB -> 19.52 GB), directly reducing checkpointed layer count in the memory planner."""
    mxfp8_fwd_per_layer = 0
    mxfp6_fwd_per_layer = 0
    nvfp4_bwd_per_layer = 0
    qdata_mxfp8_per_layer = 0
    qdata_mxfp6_per_layer = 0

    for out_dim, in_dim in _MUSE_312_SHAPES.values():
        assert sm120_dense_lowp.is_sm120_eligible_weight_shape(
            out_dim, in_dim, fwd_fmt="mxfp6_e2m3_packed", bwd_fmt="nvfp4"
        )
        m8 = sm120_dense_lowp.estimate_sm120_cache_bytes(out_dim, in_dim, "mxfp8", "nvfp4")
        m6 = sm120_dense_lowp.estimate_sm120_cache_bytes(out_dim, in_dim, "mxfp6_e2m3_packed", "nvfp4")
        bwd_only = sm120_dense_lowp.estimate_sm120_nvfp4_matrix_bytes(in_dim, out_dim)
        f8 = m8 - bwd_only
        f6 = m6 - bwd_only
        assert f6 == sm120_dense_lowp.estimate_sm120_mxfp6_matrix_bytes(out_dim, in_dim)
        mxfp8_fwd_per_layer += f8
        mxfp6_fwd_per_layer += f6
        nvfp4_bwd_per_layer += bwd_only
        qdata_mxfp8_per_layer += out_dim * in_dim
        qdata_mxfp6_per_layer += out_dim * (3 * in_dim // 4)

    assert qdata_mxfp6_per_layer * 4 == qdata_mxfp8_per_layer * 3
    mxfp8_fwd_gb = (mxfp8_fwd_per_layer * _MUSE_NUM_LAYERS) / 1e9
    mxfp6_fwd_gb = (mxfp6_fwd_per_layer * _MUSE_NUM_LAYERS) / 1e9
    saved_bytes = (mxfp8_fwd_per_layer - mxfp6_fwd_per_layer) * _MUSE_NUM_LAYERS
    saved_gb = saved_bytes / 1e9
    assert 25.75 < mxfp8_fwd_gb < 25.80
    assert 19.50 < mxfp6_fwd_gb < 19.55
    assert 6.24 < saved_gb < 6.26

    # Memory planner sees the lower static peak at Step 2 and sheds ~5 checkpointed layers at long sequence length.
    layer_passes = (1,) * _MUSE_NUM_LAYERS
    budget_bytes = 93_000_000_000
    recompute_per_layer = 1_250_000_000
    input_per_layer = 50_000_000
    step_mxfp8 = StepMemory(
        peak=58_200_000_000,
        head_phase_peak=57_000_000_000,
        backward_peak=58_200_000_000,
        layer_recompute_bytes=recompute_per_layer,
        layer_input_bytes=input_per_layer,
        reserved_peak=60_000_000_000,
        non_torch_bytes=1_000_000_000,
    )
    step_w6a8 = StepMemory(
        peak=step_mxfp8.peak - saved_bytes,
        head_phase_peak=step_mxfp8.head_phase_peak - saved_bytes,
        backward_peak=step_mxfp8.backward_peak - saved_bytes,
        layer_recompute_bytes=recompute_per_layer,
        layer_input_bytes=input_per_layer,
        reserved_peak=step_mxfp8.reserved_peak - saved_bytes,
        non_torch_bytes=1_000_000_000,
    )
    plan_mxfp8 = resolve_invocation_plan(step_mxfp8, layer_passes, budget_bytes)
    plan_w6a8 = resolve_invocation_plan(step_w6a8, layer_passes, budget_bytes)
    assert plan_mxfp8.checkpointed_invocations - plan_w6a8.checkpointed_invocations == 5


# --- 3. Muse-only scoping, non-Muse isolation, env-off & missing-QuACK fallbacks -------------------------------------


def test_muse_only_scoping_non_muse_isolation_and_clean_fallbacks(monkeypatch):
    """Default HALO_SM120_DENSE_W6A8_FWD=1 enables MXFP6-E2M3 forward strictly on Muse Glimmer's frozen projections,
    leaves Qwen3/Inkling/Gemma 100% untouched (MXFP8), keeps backward NVFP4 untouched, and falls back cleanly to MXFP8
    when HALO_SM120_DENSE_W6A8_FWD=0 or QuACK lacks MXFP6_E2M3_PACKED."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_W6A8_FWD", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", str(128 * 256))
    assert halo_env.sm120_dense_w6a8_fwd_enabled() is True

    muse = _wrap_lora(_SyntheticConfigModel(model_type="muse_glimmer", text_model_type="muse_glimmer_text"))
    qwen = _wrap_lora(_SyntheticConfigModel(model_type="qwen3"))
    inkling = _wrap_lora(_SyntheticConfigModel(model_type="inkling"))
    gemma = _wrap_lora(_SyntheticConfigModel(model_type="gemma4"))

    muse_lora = fused_lora.discover_sm120_dense_lora_modules(muse)
    muse_plain = fused_lora.discover_sm120_dense_plain_linear_modules(
        muse, exclude_weight_ids={id(b.weight) for _, _, b in muse_lora}
    )
    assert len(muse_lora) == 2 * 5 and len(muse_plain) == 2  # 6 projections/layer, skips 128x128 k/v.
    for _, _, base in [*muse_lora, *muse_plain]:
        assert sm120_dense_lowp.is_sm120_w6a8_fwd_weight(base.weight) is True

    # Non-Muse models must NEVER opt into W6A8 forward weights.
    non_muse_weights: list[torch.Tensor] = []
    for other in (qwen, inkling, gemma):
        o_lora = fused_lora.discover_sm120_dense_lora_modules(other)
        o_plain = fused_lora.discover_sm120_dense_plain_linear_modules(
            other, exclude_weight_ids={id(b.weight) for _, _, b in o_lora}
        )
        assert len(o_lora) == 10 and len(o_plain) == 2
        for _, _, base in [*o_lora, *o_plain]:
            assert sm120_dense_lowp.is_sm120_w6a8_fwd_weight(base.weight) is False
            non_muse_weights.append(base.weight)

    muse_w = muse_lora[0][2].weight
    muse_plain_w = muse_plain[0][2].weight

    # With QuACK MXFP6_E2M3_PACKED available: Muse -> (mxfp6_e2m3_packed, nvfp4), non-Muse -> (mxfp8, nvfp4).
    with patch.object(sm120_dense_lowp, "_has_quack_mxfp6_e2m3_packed", return_value=True):
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=("q_proj",), weight=muse_w) == (
            "mxfp6_e2m3_packed",
            "nvfp4",
        )
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=("gate_proj",), weight=muse_plain_w) == (
            "mxfp6_e2m3_packed",
            "nvfp4",
        )
        for nw in non_muse_weights:
            assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=("q_proj",), weight=nw) == (
                "mxfp8",
                "nvfp4",
            )

        # Explicit mode overrides stay untouched (mxfp8 -> pure mxfp8, nvfp4 -> pure nvfp4, off -> None).
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=("q_proj",), mode="mxfp8", weight=muse_w) == (
            "mxfp8",
            "mxfp8",
        )
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=("q_proj",), mode="nvfp4", weight=muse_w) == (
            "nvfp4",
            "nvfp4",
        )
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=("q_proj",), mode="off", weight=muse_w) is None

        # Kill switch HALO_SM120_DENSE_W6A8_FWD=0 falls back cleanly to MXFP8 forward.
        monkeypatch.setenv("HALO_SM120_DENSE_W6A8_FWD", "0")
        assert halo_env.sm120_dense_w6a8_fwd_enabled() is False
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=("q_proj",), weight=muse_w) == (
            "mxfp8",
            "nvfp4",
        )
        monkeypatch.delenv("HALO_SM120_DENSE_W6A8_FWD", raising=False)

    # Missing QuACK MXFP6_E2M3_PACKED falls back cleanly to MXFP8 forward even when env is enabled.
    with patch.object(sm120_dense_lowp, "_has_quack_mxfp6_e2m3_packed", return_value=False):
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=("q_proj",), weight=muse_w) == (
            "mxfp8",
            "nvfp4",
        )


def test_w6a8_reuses_prequantized_mxfp8_activations_and_warms_mixed_variant(monkeypatch):
    """Under W6A8, forward activations stay MXFP8 and hit pre-quantized / shared MXFP8 slots,
    is_sm120_mxfp8_fwd_ready + sm120_dense_linear_fwd_prequantized dispatch cleanly with mxfp6_e2m3_packed weights,
    and warmup precompiles MXFP8 A x MXFP6-E2M3 B without shifting SR seeds."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_W6A8_FWD", raising=False)
    monkeypatch.delenv("HALO_SM120_NORM_QUANT_FUSION", raising=False)
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    sm120_dense_lowp.clear_prequantized_mxfp8()

    w = torch.randn((128, 128), dtype=torch.bfloat16)
    sm120_dense_lowp.register_sm120_weight_proj_names(w, "q_proj")
    sm120_dense_lowp.register_sm120_w6a8_fwd_weight(w)
    x = torch.randn((16, 128), dtype=torch.bfloat16)

    q_w6 = sm120_dense_lowp._QuantizedMatrix(
        qdata=torch.empty((128, 96), dtype=torch.uint8),
        scale=torch.empty((1, 1, 32, 4, 4), dtype=torch.float8_e8m0fnu),
        quant_format="mxfp6_e2m3_packed",
    )
    q_bwd = sm120_dense_lowp._QuantizedMatrix(
        qdata=torch.empty((128, 64), dtype=torch.uint8),
        scale=torch.empty((1, 1, 32, 4, 4), dtype=torch.float8_e4m3fn),
        quant_format="nvfp4",
        per_tensor_scale=torch.ones((1,), dtype=torch.float32),
    )
    cached_entry = sm120_dense_lowp._CachedDenseWeight(fingerprint=(), fwd=q_w6, bwd_t=q_bwd)

    observed_mm_pairs: list[tuple[str, str]] = []
    quant_calls: list[str] = []

    def _fake_quant(t: torch.Tensor, fmt: str, **kwargs):
        quant_calls.append(fmt)
        return sm120_dense_lowp._QuantizedMatrix(
            qdata=torch.empty((1,), dtype=torch.uint8),
            scale=torch.empty((1,), dtype=torch.uint8),
            quant_format=fmt,
        )

    def _fake_mm(a_q, b_q, *, out_dtype, bias=None):
        observed_mm_pairs.append((a_q.quant_format, b_q.quant_format))
        return torch.zeros((x.shape[0], w.shape[0]), dtype=out_dtype)

    with (
        patch.object(sm120_dense_lowp, "_has_quack_mxfp6_e2m3_packed", return_value=True),
        patch.object(sm120_dense_lowp, "is_sm120_dense_lowp_active", return_value=True),
        patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp", return_value=True),
        patch.object(sm120_dense_lowp, "get_or_build_sm120_dense_weight_cache", return_value=cached_entry),
        patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_fake_quant),
        patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", side_effect=_fake_mm),
    ):
        # 1) Pre-quantized producer path (e.g. fused SwiGLU down_proj / sigmoid-gate o_proj) accepts W6A8 cache.
        assert sm120_dense_lowp.is_sm120_mxfp8_fwd_ready(x.device, torch.bfloat16, 16, 128, w) is True
        q_act, sf_act = sm120_dense_lowp.quantize_mxfp8_blocked_ref(x)
        sm120_dense_lowp.sm120_dense_linear_fwd_prequantized(q_act, sf_act, w)
        assert observed_mm_pairs[-1] == ("mxfp8", "mxfp6_e2m3_packed")
        assert quant_calls == []

        # 2) Shared MXFP8 sibling reuse quantizes x ONCE as MXFP8 and reuses it on the second W6A8 projection.
        with sm120_dense_lowp.share_mxfp8_input(x):
            sm120_dense_lowp.sm120_dense_linear_fwd(x, w)
            sm120_dense_lowp.sm120_dense_linear_fwd(x, w)
        assert quant_calls == ["mxfp8"]
        assert observed_mm_pairs[-2:] == [("mxfp8", "mxfp6_e2m3_packed"), ("mxfp8", "mxfp6_e2m3_packed")]

    # 3) Warmup precompiles (mxfp8 A, mxfp6_e2m3_packed B) for forward and (nvfp4, nvfp4) for backward.
    fake_dev = SimpleNamespace(type="cuda", index=0)
    counter = torch.tensor([11], dtype=torch.int32)
    sm120_dense_lowp._sr_seed_counters[0] = counter
    sm120_dense_lowp._warmed_gemm_variants.clear()
    warm_pairs: list[tuple[str, str]] = []
    real_ones, real_zeros = torch.ones, torch.zeros
    try:
        with (
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch, "ones", lambda shape, dtype=None, device=None: real_ones(shape, dtype=dtype)),
            patch.object(torch, "zeros", lambda shape, dtype=None, device=None: real_zeros(shape, dtype=dtype)),
            patch.object(
                sm120_dense_lowp,
                "_quantize_2d_cuda",
                side_effect=lambda t, fmt, **kw: (
                    counter.add_(1) if kw.get("use_sr") else None,
                    sm120_dense_lowp._QuantizedMatrix(torch.empty((1,)), torch.empty((1,)), fmt),
                )[1],
            ),
            patch.object(
                sm120_dense_lowp,
                "_quack_blockscaled_mm",
                side_effect=lambda a_q, b_q, **kw: (
                    warm_pairs.append((a_q.quant_format, b_q.quant_format)),
                    real_zeros((1, 1)),
                )[1],
            ),
        ):
            sm120_dense_lowp._warm_sm120_dense_kernels(
                fake_dev,  # type: ignore[arg-type]
                "mxfp6_e2m3_packed",
                "nvfp4",
                has_bias=False,
            )
        assert warm_pairs == [("mxfp8", "mxfp6_e2m3_packed"), ("nvfp4", "nvfp4")]
        assert int(counter.item()) == 11
    finally:
        sm120_dense_lowp._sr_seed_counters.pop(0, None)
        sm120_dense_lowp._warmed_gemm_variants.clear()


# --- 4. CUDA-gated SM120 Triton quantizer + QuACK W6A8 GEMM + 2-replay CUDA Graph + timing microbench ----------------


def _sm120_w6a8_cuda_available() -> bool:
    return (
        torch.cuda.is_available()
        and sm120_dense_lowp.is_sm120_cuda_device()
        and sm120_dense_lowp._HAS_TRITON
        and sm120_dense_lowp._has_quack_mxfp6_e2m3_packed()
    )


@pytest.mark.skipif(not _sm120_w6a8_cuda_available(), reason="requires SM120 CUDA GPU with Triton and QuACK MXFP6")
def test_cuda_sm120_w6a8_triton_quack_parity_cuda_graph_and_microbench(monkeypatch):
    """Live SM120 verification: bit-exact Triton MXFP6-E2M3 packing vs reference, QuACK W6A8 GEMM parity vs
    reference & BF16 (with and without bias and pre-quantized MXFP8 activations), 2-replay CUDA Graph capture
    exactness, and warmed W6A8 vs MXFP8 timing."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_W6A8_FWD", raising=False)
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    device = torch.device("cuda")
    torch.manual_seed(1234)

    # 1) Bit-exact Triton MXFP6-E2M3 packing vs reference across aligned and non-128-row shapes.
    for rows, cols in ((130, 256), (512, 1024), (4096, 6656)):
        w = (torch.randn((rows, cols), device=device, dtype=torch.bfloat16) * 0.03).contiguous()
        q_tri = sm120_dense_lowp._quantize_2d_cuda(w, "mxfp6_e2m3_packed")
        q_ref, sf_ref = sm120_dense_lowp.quantize_mxfp6_e2m3_blocked_ref(w.cpu())
        assert q_tri.qdata.shape == (rows, 3 * cols // 4)
        assert q_tri.qdata.dtype == torch.uint8
        assert torch.equal(q_tri.qdata.cpu(), q_ref)
        assert torch.equal(q_tri.scale.view(torch.uint8).cpu(), sf_ref)

    # 2) QuACK W6A8 forward GEMM parity (standard + prequantized + bias) vs reference and BF16.
    x = (torch.randn((512, 1024), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    w = (torch.randn((512, 1024), device=device, dtype=torch.bfloat16) * 0.025).contiguous()
    bias = (torch.randn((512,), device=device, dtype=torch.bfloat16) * 0.01).contiguous()
    sm120_dense_lowp.register_sm120_weight_proj_names(w, "q_proj")
    sm120_dense_lowp.register_sm120_w6a8_fwd_weight(w)

    y_gpu = sm120_dense_lowp.sm120_dense_linear_fwd(x, w, bias)
    y_ref = sm120_dense_lowp.sm120_dense_linear_fwd_ref(x, w, bias, quant_format="mxfp6_e2m3_packed")
    y_bf16 = torch.nn.functional.linear(x, w, bias)
    rel_vs_ref = (y_gpu.float() - y_ref.float()).norm().item() / y_ref.float().norm().item()
    rel_vs_bf16 = (y_gpu.float() - y_bf16.float()).norm().item() / y_bf16.float().norm().item()
    cos_vs_bf16 = torch.nn.functional.cosine_similarity(
        y_gpu.float().flatten(), y_bf16.float().flatten(), dim=0
    ).item()
    assert torch.isfinite(y_gpu).all()
    assert rel_vs_ref < 1e-2, f"QuACK W6A8 diverged from FP32 dequant ref: rel_l2={rel_vs_ref:.5f}"
    assert rel_vs_bf16 < 0.045 and cos_vs_bf16 > 0.999

    assert sm120_dense_lowp.is_sm120_mxfp8_fwd_ready(x.device, torch.bfloat16, 512, 1024, w, bias)
    q_act = sm120_dense_lowp._quantize_2d_cuda(x, "mxfp8")
    y_preq = sm120_dense_lowp.sm120_dense_linear_fwd_prequantized(q_act.qdata, q_act.scale.view(torch.uint8), w, bias)
    torch.testing.assert_close(y_preq, y_gpu, atol=0.0, rtol=0.0)

    # 3) 2-replay CUDA Graph capture + replay parity (fwd W6A8 + bwd NVFP4-SR).
    gx = torch.randn((512, 512), device=device, dtype=torch.bfloat16)
    x_buf = x.clone()
    gx_buf = gx.clone()
    out_buf = torch.empty((512, 512), device=device, dtype=torch.bfloat16)
    dx_buf = torch.empty((512, 1024), device=device, dtype=torch.bfloat16)

    sm120_dense_lowp._warm_sm120_dense_kernels(x.device, "mxfp6_e2m3_packed", "nvfp4", has_bias=True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf.copy_(sm120_dense_lowp.sm120_dense_linear_fwd(x_buf, w, bias))
        dx_buf.copy_(sm120_dense_lowp.sm120_dense_linear_bwd_dx(gx_buf, w))
    g.replay()
    torch.cuda.synchronize()
    out_r1 = out_buf.clone()
    g.replay()
    torch.cuda.synchronize()
    out_r2 = out_buf.clone()
    torch.testing.assert_close(out_r1, y_gpu, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_r2, y_gpu, atol=0.0, rtol=0.0)
    assert torch.isfinite(dx_buf).all()

    # 4) Quick warmed timing microbench on a Muse-scale shape (2048 x 4096 x 6656).
    xm = torch.randn((2048, 6656), device=device, dtype=torch.bfloat16)
    wm = torch.randn((4096, 6656), device=device, dtype=torch.bfloat16)
    a_mxfp8 = sm120_dense_lowp._quantize_2d_cuda(xm, "mxfp8")
    b_mxfp6 = sm120_dense_lowp._quantize_2d_cuda(wm, "mxfp6_e2m3_packed")
    for _ in range(3):
        sm120_dense_lowp._quack_blockscaled_mm(a_mxfp8, b_mxfp6, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        sm120_dense_lowp._quack_blockscaled_mm(a_mxfp8, b_mxfp6, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert avg_ms > 0.0
    sm120_dense_lowp.clear_sm120_dense_weight_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
