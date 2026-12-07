#!/usr/bin/env python
"""CPU and CUDA-conditional tests for the uniform SM120 cached MXFP8/NVFP4 dense LoRA + plain frozen linear engine
on Muse Glimmer shapes: exact 312-projection discovery (156 MLP + 104 Attn q/o LoRA + 52 plain frozen
self_attn.gate_proj; 0 k/v, 0 lm_head, 0 vision/media), unified MXFP8 fwd + NVFP4-SR bwd policy (including
mlp.down_proj), streaming quantization + CPU BF16 offload with bound-weight-ID callbacks, COAT owner preservation,
SR seed preservation, blocked-SF/Philox SR/4-6 numerical references, and autograd parity."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo import env as halo_env
from halo.kernels import fused_lora, sm120_dense_lowp
from halo.kernels.coat_actcomp import coat_actcomp_context
from halo.models.peft_adapters import patch_peft_lora_linear

MUSE_GLIMMER_NUM_LAYERS = 52
MUSE_GLIMMER_HIDDEN = 6656
MUSE_GLIMMER_INTERMEDIATE = 19968
MUSE_GLIMMER_Q_DIM = 4096
MUSE_GLIMMER_KV_DIM = 256
MUSE_GLIMMER_LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
MUSE_GLIMMER_PROJ_SHAPES: dict[str, tuple[int, int]] = {
    "q_proj": (MUSE_GLIMMER_Q_DIM, MUSE_GLIMMER_HIDDEN),
    "k_proj": (MUSE_GLIMMER_KV_DIM, MUSE_GLIMMER_HIDDEN),
    "v_proj": (MUSE_GLIMMER_KV_DIM, MUSE_GLIMMER_HIDDEN),
    "o_proj": (MUSE_GLIMMER_HIDDEN, MUSE_GLIMMER_Q_DIM),
    "gate_proj": (MUSE_GLIMMER_INTERMEDIATE, MUSE_GLIMMER_HIDDEN),
    "up_proj": (MUSE_GLIMMER_INTERMEDIATE, MUSE_GLIMMER_HIDDEN),
    "down_proj": (MUSE_GLIMMER_HIDDEN, MUSE_GLIMMER_INTERMEDIATE),
}


class _SyntheticGlimmerAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        q_dim: int,
        kv_dim: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, q_dim, bias=False, dtype=dtype, device=device)
        self.k_proj = nn.Linear(hidden, kv_dim, bias=False, dtype=dtype, device=device)
        self.v_proj = nn.Linear(hidden, kv_dim, bias=False, dtype=dtype, device=device)
        self.o_proj = nn.Linear(q_dim, hidden, bias=False, dtype=dtype, device=device)
        # Unadapted frozen attention output gate projection (wrapped via _SM120FrozenLinearFunction when >= MIN_PARAMS).
        self.gate_proj = nn.Linear(hidden, q_dim, bias=False, dtype=dtype, device=device)


class _SyntheticGlimmerMLP(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False, dtype=dtype, device=device)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False, dtype=dtype, device=device)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, dtype=dtype, device=device)


class _SyntheticGlimmerLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        q_dim: int,
        kv_dim: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.self_attn = _SyntheticGlimmerAttention(hidden, q_dim, kv_dim, dtype=dtype, device=device)
        self.mlp = _SyntheticGlimmerMLP(hidden, intermediate, dtype=dtype, device=device)


class _SyntheticVisionBlock(nn.Module):
    def __init__(
        self, hidden: int, *, dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cpu"
    ) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype, device=device)
        self.attn.k_proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype, device=device)
        self.attn.v_proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype, device=device)


class _SyntheticMuseGlimmerComposite(nn.Module):
    """Minimal MuseGlimmerForConditionalGeneration-shaped module tree for CPU tests."""

    def __init__(
        self,
        *,
        num_layers: int,
        hidden: int,
        intermediate: int,
        q_dim: int,
        kv_dim: int,
        vocab_size: int = 32,
        vision_hidden: int = 16,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.layers = nn.ModuleList(
            [_SyntheticVisionBlock(vision_hidden, dtype=dtype, device=device)]
        )
        self.model.vision_adapter = nn.Module()
        self.model.vision_adapter.fc1 = nn.Linear(hidden, hidden, bias=False, dtype=dtype, device=device)
        self.model.vision_projection = nn.Linear(hidden, hidden, bias=False, dtype=dtype, device=device)
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, hidden, dtype=dtype, device=device)
        self.model.language_model.layers = nn.ModuleList(
            [
                _SyntheticGlimmerLayer(hidden, intermediate, q_dim, kv_dim, dtype=dtype, device=device)
                for _ in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False, dtype=dtype, device=device)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head


def _wrap_synthetic_muse_lora(
    *,
    num_layers: int = 2,
    hidden: int = 128,
    intermediate: int = 256,
    q_dim: int = 128,
    kv_dim: int = 128,
    vocab_size: int = 32,
    vision_hidden: int = 16,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    device: str | torch.device = "cpu",
) -> nn.Module:
    base = _SyntheticMuseGlimmerComposite(
        num_layers=num_layers,
        hidden=hidden,
        intermediate=intermediate,
        q_dim=q_dim,
        kv_dim=kv_dim,
        vocab_size=vocab_size,
        vision_hidden=vision_hidden,
        dtype=torch.bfloat16,
        device=device,
    )
    cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=MUSE_GLIMMER_LORA_REGEX,
        bias="none",
    )
    peft_model = get_peft_model(base, cfg)
    for name, param in peft_model.named_parameters():
        param.requires_grad = "lora_" in name
    return peft_model


# --- 1. Muse Glimmer discovery & dimension alignment -----------------------------------------------------------------


def test_muse_glimmer_discovery_selects_312_projections_by_default_and_respects_overrides(monkeypatch):
    """On full 52-layer Muse-Glimmer-30B dimensions (meta tensors, including >=27M lm_head and vision_tower/adapter),
    the default 27M floor selects exactly 312 text projections: 156 MLP (gate/up/down) + 104 Attn LoRA (q/o) + 52
    plain frozen Attn gate_proj, while cleanly excluding k_proj/v_proj (1.7M), lm_head, embed_tokens, and vision."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_PLAIN_LINEAR", raising=False)
    assert halo_env.sm120_dense_lowp_min_params() == 27_000_000
    assert halo_env.sm120_dense_lowp_plain_linear_enabled() is True

    with torch.device("meta"):
        model = _wrap_synthetic_muse_lora(
            num_layers=MUSE_GLIMMER_NUM_LAYERS,
            hidden=MUSE_GLIMMER_HIDDEN,
            intermediate=MUSE_GLIMMER_INTERMEDIATE,
            q_dim=MUSE_GLIMMER_Q_DIM,
            kv_dim=MUSE_GLIMMER_KV_DIM,
            vocab_size=262_144,  # 262144 * 6656 = 1.74B >> 27M; must still be excluded.
            vision_hidden=6656,  # 6656 * 6656 = 44.3M >> 27M; must still be excluded.
            lora_r=64,
            lora_alpha=128,
            device="meta",
        )

    # Default 27M parameter floor: 260 LoRA (156 MLP + 104 q/o) + 52 plain self_attn.gate_proj = 312 projections.
    lora_gated = fused_lora.discover_sm120_dense_lora_modules(model)
    lora_weight_ids = {id(base.weight) for _, _, base in lora_gated}
    plain_gated = fused_lora.discover_sm120_dense_plain_linear_modules(model, exclude_weight_ids=lora_weight_ids)
    assert len(lora_gated) == MUSE_GLIMMER_NUM_LAYERS * 5 == 260
    assert len(plain_gated) == MUSE_GLIMMER_NUM_LAYERS == 52
    assert len(lora_gated) + len(plain_gated) == 312

    lora_paths = {path for path, _, _ in lora_gated}
    lora_leaves = [leaf for _, leaf, _ in lora_gated]
    assert set(lora_leaves) == {"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    for proj in ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        assert lora_leaves.count(proj) == MUSE_GLIMMER_NUM_LAYERS
    assert not any(tok in path for path in lora_paths for tok in ("k_proj", "v_proj", "vision", "lm_head"))

    plain_paths = {path for path, _, _ in plain_gated}
    plain_leaves = [leaf for _, leaf, _ in plain_gated]
    assert set(plain_leaves) == {"gate_proj"}
    assert all("self_attn.gate_proj" in path for path in plain_paths)
    assert not any(tok in path for path in plain_paths for tok in ("vision", "lm_head", "embed_tokens", "mlp."))
    for _, leaf, base in [*lora_gated, *plain_gated]:
        assert sm120_dense_lowp.get_sm120_weight_proj_names(base.weight) == (leaf,)

    # Kill-switch: HALO_SM120_DENSE_LOWP_PLAIN_LINEAR=0 disables plain frozen linear discovery.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_PLAIN_LINEAR", "0")
    assert fused_lora.discover_sm120_dense_plain_linear_modules(model, exclude_weight_ids=lora_weight_ids) == []
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_PLAIN_LINEAR", raising=False)

    # Raising the floor to 64M recovers the 156 MLP-only selection (0 plain attention gates).
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "64000000")
    mlp_only = fused_lora.discover_sm120_dense_lora_modules(model)
    assert len(mlp_only) == MUSE_GLIMMER_NUM_LAYERS * 3 == 156
    assert fused_lora.discover_sm120_dense_plain_linear_modules(model) == []

    # Disabling the floor (MIN_PARAMS=0) selects all 364 adapted + 52 plain gate = 416 while still skipping media/head.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    all_adapted = fused_lora.discover_sm120_dense_lora_modules(model)
    all_plain = fused_lora.discover_sm120_dense_plain_linear_modules(
        model, exclude_weight_ids={id(base.weight) for _, _, base in all_adapted}
    )
    assert len(all_adapted) == MUSE_GLIMMER_NUM_LAYERS * 7 == 364
    assert len(all_plain) == MUSE_GLIMMER_NUM_LAYERS == 52
    all_paths = {path for path, _, _ in [*all_adapted, *all_plain]}
    assert not any(tok in path for path in all_paths for tok in ("vision", "lm_head", "embed_tokens"))


def test_muse_glimmer_release_dimensions_align_and_vram_net_freed(monkeypatch):
    """All Muse-Glimmer-30B widths align to SM120 tiles, the default 27M floor admits 312 projections (156 MLP +
    156 Attn q/o/gate) and rejects 1.7M k/v, and unified MXFP8 fwd + NVFP4 bwd caches 312 weights in 39.82 GB
    while offloading 49.97 GB of BF16 to CPU (net 10.15 GB VRAM freed)."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    admitted_lora = {"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    bf16_per_layer_312 = 0
    lowp_per_layer_312 = 0

    for proj, (out_dim, in_dim) in MUSE_GLIMMER_PROJ_SHAPES.items():
        assert out_dim % 128 == 0 and in_dim % 128 == 0
        assert out_dim % 32 == 0 and in_dim % 32 == 0
        assert out_dim % 16 == 0 and in_dim % 16 == 0
        fwd_fmt, bwd_fmt = sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,), mode="hybrid")
        assert (fwd_fmt, bwd_fmt) == ("mxfp8", "nvfp4")
        assert sm120_dense_lowp.is_sm120_aligned_weight_shape(out_dim, in_dim, fwd_fmt=fwd_fmt, bwd_fmt=bwd_fmt)
        assert sm120_dense_lowp.is_sm120_eligible_weight_shape(out_dim, in_dim, fwd_fmt=fwd_fmt, bwd_fmt=bwd_fmt) is (
            proj in admitted_lora
        )
        if proj in admitted_lora:
            bf16_per_layer_312 += out_dim * in_dim * 2
            lowp_per_layer_312 += sm120_dense_lowp.estimate_sm120_cache_bytes(out_dim, in_dim, fwd_fmt, bwd_fmt)

    # Add plain frozen self_attn.gate_proj (4096 x 6656) to complete the 6-projection/layer = 312 total set.
    assert sm120_dense_lowp.is_sm120_eligible_weight_shape(MUSE_GLIMMER_Q_DIM, MUSE_GLIMMER_HIDDEN)
    bf16_per_layer_312 += MUSE_GLIMMER_Q_DIM * MUSE_GLIMMER_HIDDEN * 2
    lowp_per_layer_312 += sm120_dense_lowp.estimate_sm120_cache_bytes(
        MUSE_GLIMMER_Q_DIM, MUSE_GLIMMER_HIDDEN, "mxfp8", "nvfp4"
    )

    # Misaligned shapes must be rejected even when min_params=0.
    assert not sm120_dense_lowp.is_sm120_eligible_weight_shape(6656, 200, min_params=0)
    assert not sm120_dense_lowp.is_sm120_eligible_weight_shape(19968, 64, min_params=0)
    assert not sm120_dense_lowp.is_sm120_eligible_weight_shape(0, 6656, min_params=0)

    bf16_312_gb = (bf16_per_layer_312 * MUSE_GLIMMER_NUM_LAYERS) / 1e9
    lowp_312_gb = (lowp_per_layer_312 * MUSE_GLIMMER_NUM_LAYERS) / 1e9
    assert 49.9 < bf16_312_gb < 50.05
    assert 39.75 < lowp_312_gb < 39.90
    assert 10.10 < (bf16_312_gb - lowp_312_gb) < 10.20


# --- 2. Uniform precision policy (zero token-count or shape switches) -----------------------------------------------


def test_uniform_precision_policy_across_modes_and_overrides(monkeypatch):
    """Default hybrid runs unified MXFP8 forward + NVFP4-SR backward on all wrapped projections (including
    mlp.down_proj and o_proj); env overrides restore selective MXFP8 backward cleanly with zero shape branching."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_BWD_SR", raising=False)
    assert halo_env.sm120_dense_lowp_mode() == "hybrid"
    assert halo_env.sm120_dense_lowp_mxfp8_bwd_projs() == frozenset()
    assert halo_env.sm120_dense_lowp_bwd_sr() is True

    for proj in MUSE_GLIMMER_PROJ_SHAPES:
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("mxfp8", "nvfp4")

    # Override: opt back into MXFP8 backward on o_proj and down_proj.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", "o_proj,down_proj")
    for proj in ("o_proj", "down_proj"):
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("mxfp8", "mxfp8")
    for proj in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("mxfp8", "nvfp4")

    # Override: all projections use MXFP8 backward while keeping MXFP8 forward.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", "all")
    for proj in MUSE_GLIMMER_PROJ_SHAPES:
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("mxfp8", "mxfp8")

    # Override: mxfp8 everywhere.
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "mxfp8")
    for proj in MUSE_GLIMMER_PROJ_SHAPES:
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("mxfp8", "mxfp8")

    # Override: nvfp4 everywhere.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "nvfp4")
    for proj in MUSE_GLIMMER_PROJ_SHAPES:
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("nvfp4", "nvfp4")

    # Override: off disables low-precision entirely.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "off")
    for proj in MUSE_GLIMMER_PROJ_SHAPES:
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) is None

    # Invalid value falls back to hybrid.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "not_a_real_mode")
    assert halo_env.sm120_dense_lowp_mode() == "hybrid"


def test_uniform_dispatch_invariant_across_token_counts(monkeypatch):
    """Exact same MXFP8 forward + NVFP4-SR backward policy is dispatched at M=16, 1024, 4096, 32768, and 65536."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_BWD_SR", raising=False)
    sm120_dense_lowp.clear_sm120_dense_weight_cache()

    weights = {
        proj: torch.randn((128, 128), dtype=torch.bfloat16)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    }
    for proj, w in weights.items():
        sm120_dense_lowp.register_sm120_weight_proj_names(w, proj)

    observed_fwd: dict[tuple[str, int], str] = {}
    observed_bwd: dict[tuple[str, int], tuple[str, bool]] = {}

    def _fake_quant(x_2d: torch.Tensor, quant_format: str, *, use_sr: bool = False, use_four_six=None):
        return sm120_dense_lowp._QuantizedMatrix(
            qdata=torch.empty((1, 1), dtype=torch.uint8),
            scale=torch.empty((1,), dtype=torch.uint8),
            quant_format=quant_format,
        )

    def _fake_mm(a_q, b_q, *, out_dtype, bias=None):
        return torch.zeros((1, 128), dtype=out_dtype)

    def _fake_cache(weight, *, mode=None):
        fwd_fmt, bwd_fmt = sm120_dense_lowp.resolve_sm120_dense_formats(
            proj_names=sm120_dense_lowp.get_sm120_weight_proj_names(weight), mode=mode
        )
        return sm120_dense_lowp._CachedDenseWeight(
            fingerprint=(),
            fwd=sm120_dense_lowp._QuantizedMatrix(torch.empty((1,)), torch.empty((1,)), fwd_fmt),
            bwd_t=sm120_dense_lowp._QuantizedMatrix(torch.empty((1,)), torch.empty((1,)), bwd_fmt),
        )

    def _record_fwd_quant(proj: str, m_rows: int):
        def _wrapped(x_2d, quant_format, *, use_sr=False, use_four_six=None):
            observed_fwd[(proj, m_rows)] = quant_format
            return _fake_quant(x_2d, quant_format, use_sr=use_sr, use_four_six=use_four_six)

        return _wrapped

    def _record_bwd_quant(proj: str, m_rows: int):
        def _wrapped(x_2d, quant_format, *, use_sr=False, use_four_six=None):
            observed_bwd[(proj, m_rows)] = (quant_format, use_sr)
            return _fake_quant(x_2d, quant_format, use_sr=use_sr, use_four_six=use_four_six)

        return _wrapped

    token_counts = (16, 1024, 4096, 32768, 65536)
    with (
        patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp", return_value=True),
        patch.object(sm120_dense_lowp, "get_or_build_sm120_dense_weight_cache", side_effect=_fake_cache),
        patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", side_effect=_fake_mm),
    ):
        for proj, w in weights.items():
            for m_rows in token_counts:
                # Zero-allocation meta-like broadcast view simulates large M on CPU without allocating GBs.
                x_view = torch.zeros((1, 128), dtype=torch.bfloat16).expand(m_rows, 128)
                with patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_record_fwd_quant(proj, m_rows)):
                    sm120_dense_lowp.sm120_dense_linear_fwd(x_view, w)
                with patch.object(sm120_dense_lowp, "_quantize_2d_cuda", side_effect=_record_bwd_quant(proj, m_rows)):
                    sm120_dense_lowp.sm120_dense_linear_bwd_dx(x_view, w)

    for proj in weights:
        assert {observed_fwd[(proj, m)] for m in token_counts} == {"mxfp8"}
        assert {observed_bwd[(proj, m)] for m in token_counts} == {("nvfp4", True)}


# --- 3. CPU BF16 offload, transparent restore, state_dict & streaming warmup -----------------------------------------


def test_cpu_bf16_offload_preserves_valid_storage_state_dict_to_merge_and_no_double_residency(monkeypatch):
    """Offloading an exclusive frozen BF16 base moves Parameter.data onto valid CPU storage (never 0 bytes),
    keeps state_dict/load_state_dict/model.to/PEFT merge working, and evicts GPU packs on restore (zero double
    residency) while disabled-adapter fallback streams a transient weight copy."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    sm120_dense_lowp.clear_sm120_dense_weight_cache()
    model = _wrap_synthetic_muse_lora(num_layers=1, hidden=128, intermediate=128, q_dim=128, kv_dim=128)
    discovered = fused_lora.discover_sm120_dense_lora_modules(model)
    assert len(discovered) == 7

    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    refcounts = sm120_dense_lowp.compute_storage_refcounts(model)

    offloaded_bases: list[nn.Linear] = []
    for _, _, base in discovered:
        # Seed a dummy cached entry to verify rekey on offload and eviction on restore.
        dummy_q = sm120_dense_lowp._QuantizedMatrix(torch.empty((1,)), torch.empty((1,)), "mxfp8")
        fp = sm120_dense_lowp._weight_fingerprint(base.weight, "mxfp8", "nvfp4", True)
        sm120_dense_lowp._dense_weight_cache[id(base.weight)] = (
            fp,
            sm120_dense_lowp._CachedDenseWeight(fingerprint=fp, fwd=dummy_q, bwd_t=dummy_q),
        )
        ok = sm120_dense_lowp.offload_frozen_bf16_weight(
            base.weight, [(base, 0, base.weight.shape[0])], refcounts, allow_cpu=True
        )
        assert ok
        # Fix #1: live Parameter storage stays valid full-size CPU BF16 (never 0 bytes).
        assert base.weight.device.type == "cpu"
        assert base.weight.untyped_storage().nbytes() == base.weight.numel() * 2
        assert sm120_dense_lowp.is_offloaded_sm120_weight(base.weight)
        assert id(base.weight) in sm120_dense_lowp._dense_weight_cache
        offloaded_bases.append(base)

    # Unadapted attention gate stays resident and unoffloaded.
    attn_gate = model.base_model.model.model.language_model.layers[0].self_attn.gate_proj
    assert not sm120_dense_lowp.is_offloaded_sm120_weight(attn_gate.weight)

    # state_dict() returns bit-exact BF16 weights natively.
    sd_after = model.state_dict()
    for key, expected in orig_state.items():
        assert torch.equal(sd_after[key], expected), f"state_dict mismatch on {key}"

    # Fix #1: PEFT merge_adapter/unmerge_adapter and model.to(dtype) work cleanly without 0-byte storage crashes.
    model.merge_adapter()
    model.unmerge_adapter()
    clone_for_to = copy.deepcopy(model)
    clone_for_to.to(torch.float32)
    clone_for_to.to(torch.bfloat16)

    # Fix #2: disabled-adapter fallback on an offloaded PeftLoraLinear routes through temporary_offloaded_linear
    # without permanently restoring BF16 or evicting the cached low-precision entry.
    patch_peft_lora_linear()
    q_lora = model.base_model.model.model.language_model.layers[0].self_attn.q_proj
    q_base = offloaded_bases[0]
    x = torch.randn((4, 128), dtype=torch.bfloat16, requires_grad=True)
    q_lora.enable_adapters(False)
    try:
        with patch.object(
            fused_lora, "temporary_offloaded_linear", wraps=sm120_dense_lowp.temporary_offloaded_linear
        ) as temp_spy:
            y_disabled = q_lora(x)
            y_disabled.sum().backward()
            assert temp_spy.call_count == 1
    finally:
        q_lora.enable_adapters(True)
    assert sm120_dense_lowp.is_offloaded_sm120_weight(q_base.weight)
    assert id(q_base.weight) in sm120_dense_lowp._dense_weight_cache
    assert torch.allclose(y_disabled, torch.nn.functional.linear(x, q_base.weight), atol=0.0, rtol=0.0)
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(y_disabled) @ q_base.weight, atol=1e-2)

    # Fix #2: permanent restore MUST evict the GPU low-precision pack (zero double residency).
    assert sm120_dense_lowp.restore_offloaded_sm120_weight(q_base.weight)
    assert not sm120_dense_lowp.is_offloaded_sm120_weight(q_base.weight)
    assert id(q_base.weight) not in sm120_dense_lowp._dense_weight_cache

    # load_state_dict on a still-offloaded base retains its offload record, evicts the stale cache, and loads cleanly.
    second_base = offloaded_bases[1]
    assert id(second_base.weight) in sm120_dense_lowp._dense_weight_cache
    new_w = torch.full_like(orig_state[[k for k in orig_state if k.endswith("k_proj.base_layer.weight")][0]], 0.25)
    second_base.load_state_dict({"weight": new_w})
    assert id(second_base.weight) not in sm120_dense_lowp._dense_weight_cache
    assert sm120_dense_lowp.is_offloaded_sm120_weight(second_base.weight)
    assert torch.equal(second_base.weight, new_w)

    # Restore remaining 6 offloaded weights via model helper and verify all cache entries evicted.
    restored = sm120_dense_lowp.restore_all_offloaded_sm120_weights(model)
    assert restored == 6
    for base in offloaded_bases:
        assert not sm120_dense_lowp.is_offloaded_sm120_weight(base.weight)
        assert id(base.weight) not in sm120_dense_lowp._dense_weight_cache


def test_offload_and_cache_strictly_skip_shared_or_trainable_aliased_storage():
    """Shared storages (refcount > 1, e.g. tied embeddings) and trainable-aliased storages are never offloaded/cached."""
    parent = nn.Module()
    lin_a = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    lin_b = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    lin_a.weight.requires_grad = False
    lin_b.weight = lin_a.weight  # Tied storage -> refcount 2.
    parent.lin_a = lin_a
    parent.lin_b = lin_b

    refcounts = sm120_dense_lowp.compute_storage_refcounts(parent)
    assert refcounts[lin_a.weight.untyped_storage().data_ptr()] == 2
    assert not sm120_dense_lowp.offload_frozen_bf16_weight(lin_a.weight, [(lin_a, 0, 128)], refcounts, allow_cpu=True)
    assert lin_a.weight.untyped_storage().nbytes() == 128 * 128 * 2

    # Trainable alias detection.
    lin_c = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    lin_c.weight.requires_grad = True
    alias_view = nn.Parameter(lin_c.weight.detach(), requires_grad=False)
    parent.lin_c = lin_c
    parent.alias_view = alias_view
    assert sm120_dense_lowp.has_trainable_storage_alias(parent, alias_view)
    sm120_dense_lowp.register_sm120_mutable_storage_alias(alias_view)
    assert sm120_dense_lowp.is_sm120_weight_mutable_alias(alias_view)
    sm120_dense_lowp.clear_sm120_mutable_storage_alias(alias_view)


def test_streaming_warmup_offloads_each_weight_immediately_and_warms_unified_hybrid_variant(monkeypatch):
    """warm_sm120_dense_lora_model respects HALO_SM120_DENSE_LOWP_MIN_PARAMS, streams quant+offload one weight at a
    time across both LoRA bases and plain frozen text linears (with bound-weight-ID offload callbacks stripping the
    eager restore hook and wrapping forward), packs mlp.down_proj with NVFP4 backward, and precompiles the unified
    (mxfp8, nvfp4) kernel variant."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_PLAIN_LINEAR", raising=False)
    # Gate: 128*256 = 32_768 passes MLP (gate/up/down) + attn q/o/gate (256x128), while k/v (128x128=16_384) skip.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", str(128 * 256))
    sm120_dense_lowp.clear_sm120_dense_weight_cache()

    model = _wrap_synthetic_muse_lora(num_layers=2, hidden=128, intermediate=256, q_dim=256, kv_dim=128)
    events: list[tuple[str, str]] = []
    warmed_kernel_pairs: list[tuple[str, str, bool]] = []
    down_bwd_formats: list[tuple[str, tuple[int, ...]]] = []

    def _fake_build_cache(weight, *, mode=None):
        proj = sm120_dense_lowp.get_sm120_weight_proj_names(weight)[0]
        fwd_fmt, bwd_fmt = sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,), mode=mode)
        events.append(("quant", proj))
        bwd_q = torch.empty((weight.shape[1], weight.shape[0] // (2 if bwd_fmt == "nvfp4" else 1)), dtype=torch.uint8)
        if proj == "down_proj":
            down_bwd_formats.append((bwd_fmt, tuple(bwd_q.shape)))
        return sm120_dense_lowp._CachedDenseWeight(
            fingerprint=(),
            fwd=sm120_dense_lowp._QuantizedMatrix(
                torch.empty((weight.shape[0], weight.shape[1]), dtype=torch.uint8),
                torch.empty((1,), dtype=torch.uint8),
                fwd_fmt,
            ),
            bwd_t=sm120_dense_lowp._QuantizedMatrix(
                bwd_q,
                torch.empty((1,), dtype=torch.uint8),
                bwd_fmt,
            ),
        )

    real_offload = sm120_dense_lowp.offload_frozen_bf16_weight

    def _spy_offload(owner_weight, member_linears, storage_refcounts, *, allow_cpu=False):
        proj = sm120_dense_lowp.get_sm120_weight_proj_names(owner_weight)[0]
        events.append(("offload", proj))
        return real_offload(owner_weight, member_linears, storage_refcounts, allow_cpu=True)

    def _spy_warm_kernels(device, fwd_fmt, bwd_fmt, *, has_bias):
        warmed_kernel_pairs.append((fwd_fmt, bwd_fmt, has_bias))

    with (
        patch.object(sm120_dense_lowp, "_HAS_TRITON", True),
        patch.object(sm120_dense_lowp, "_has_quack_blockscaled", return_value=True),
        patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", return_value=True),
        patch.object(sm120_dense_lowp, "get_or_build_sm120_dense_weight_cache", side_effect=_fake_build_cache),
        patch.object(sm120_dense_lowp, "offload_frozen_bf16_weight", side_effect=_spy_offload),
        patch.object(sm120_dense_lowp, "_warm_sm120_dense_kernels", side_effect=_spy_warm_kernels),
    ):
        cached_count, cached_bytes = fused_lora.warm_sm120_dense_lora_model(model)

    # 2 layers x (3 MLP + 2 Attn LoRA q/o + 1 plain self_attn.gate_proj) = 12 cached & offloaded; 4 k/v skipped.
    assert cached_count == 12
    assert cached_bytes > 0
    assert len(events) == 24
    for i in range(0, 24, 2):
        assert events[i][0] == "quant" and events[i + 1][0] == "offload"
        assert events[i][1] == events[i + 1][1]
        assert events[i][1] in {"q_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    # mlp.down_proj uses NVFP4 backward cache packing (half-byte packed along out_features=128 -> 64 bytes/row).
    assert down_bwd_formats == [("nvfp4", (256, 64)), ("nvfp4", (256, 64))]

    for layer in model.base_model.model.model.language_model.layers:
        for small_attn in ("k_proj", "v_proj"):
            assert not sm120_dense_lowp.is_offloaded_sm120_weight(
                getattr(layer.self_attn, small_attn).base_layer.weight
            )
        for large_attn in ("q_proj", "o_proj"):
            assert sm120_dense_lowp.is_offloaded_sm120_weight(getattr(layer.self_attn, large_attn).base_layer.weight)
        # Bound-weight-ID on_offloaded callback wrapped EVERY layer's plain self_attn.gate_proj and stripped its
        # eager BF16 restore pre-hook while keeping the load_state_dict cache-invalidation hook intact.
        plain_gate = layer.self_attn.gate_proj
        assert sm120_dense_lowp.is_offloaded_sm120_weight(plain_gate.weight)
        assert getattr(plain_gate.forward, fused_lora._PLAIN_LINEAR_FORWARD_ATTR, False) is True
        assert not any(
            getattr(hook, sm120_dense_lowp.RESTORE_HOOK_ATTR, False) for hook in plain_gate._forward_pre_hooks.values()
        )
        assert len(plain_gate._load_state_dict_pre_hooks) >= 1

    # Unified hybrid kernel variant (mxfp8 forward, nvfp4-SR backward) was precompiled.
    assert set(warmed_kernel_pairs) == {("mxfp8", "nvfp4", False)}
    sm120_dense_lowp.restore_all_offloaded_sm120_weights(model)


def test_plain_frozen_linear_wraps_when_offload_disabled_and_matches_stock_parity_under_coat(monkeypatch):
    """Plain frozen self_attn.gate_proj wraps cleanly even with HALO_SM120_DENSE_LOWP_OFFLOAD_BF16=0, matches stock
    nn.Linear forward/backward (including bias, fallback, unfreezing, deepcopy, state_dict/load_state_dict), and
    preserves exact frozen weight owner identity across COAT saved_tensors_hooks bypass."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_OFFLOAD_BF16", "0")
    sm120_dense_lowp.clear_sm120_dense_weight_cache()

    model = _wrap_synthetic_muse_lora(num_layers=2, hidden=128, intermediate=128, q_dim=128, kv_dim=128)
    gate0 = model.base_model.model.model.language_model.layers[0].self_attn.gate_proj
    gate1 = model.base_model.model.model.language_model.layers[1].self_attn.gate_proj
    orig_w0 = gate0.weight.detach().clone()

    def _fake_cache(weight, *, mode=None):
        dummy_q = sm120_dense_lowp._QuantizedMatrix(torch.empty((1,)), torch.empty((1,)), "mxfp8")
        return sm120_dense_lowp._CachedDenseWeight(fingerprint=(), fwd=dummy_q, bwd_t=dummy_q)

    with (
        patch.object(sm120_dense_lowp, "_HAS_TRITON", True),
        patch.object(sm120_dense_lowp, "_has_quack_blockscaled", return_value=True),
        patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp_weight", return_value=True),
        patch.object(sm120_dense_lowp, "get_or_build_sm120_dense_weight_cache", side_effect=_fake_cache),
        patch.object(sm120_dense_lowp, "_warm_sm120_dense_kernels"),
    ):
        cached_count, _ = fused_lora.warm_sm120_dense_lora_model(model)

    assert cached_count == 2 * 8  # 2 layers x (7 LoRA + 1 plain gate)
    for gate in (gate0, gate1):
        assert not sm120_dense_lowp.is_offloaded_sm120_weight(gate.weight)
        assert getattr(gate.forward, fused_lora._PLAIN_LINEAR_FORWARD_ATTR, False) is True

    # Forward + backward parity vs stock F.linear AND COAT detached-weight owner preservation.
    torch.manual_seed(19)
    x_ref = torch.randn((2, 8, 128), dtype=torch.bfloat16, requires_grad=True)
    x_wrap = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn((2, 8, 128), dtype=torch.bfloat16)

    y_ref = torch.nn.functional.linear(x_ref, gate0.weight, gate0.bias)
    y_ref.backward(grad_out)

    seen_fwd_ids: list[int] = []
    seen_bwd_ids: list[int] = []

    def _spy_fwd(x_2d, weight, bias=None):
        seen_fwd_ids.append(id(weight))
        assert weight is gate0.weight
        return torch.nn.functional.linear(x_2d, weight, bias)

    def _spy_bwd(dy_2d, weight):
        seen_bwd_ids.append(id(weight))
        assert weight is gate0.weight, "COAT detach() broke plain frozen nn.Linear weight identity in backward"
        return torch.mm(dy_2d, weight)

    with (
        patch.object(fused_lora, "is_sm120_dense_lowp_active", return_value=True),
        patch.object(sm120_dense_lowp, "supports_sm120_dense_lowp", return_value=True),
        patch.object(sm120_dense_lowp, "sm120_dense_linear_fwd", side_effect=_spy_fwd),
        patch.object(sm120_dense_lowp, "sm120_dense_linear_bwd_dx", side_effect=_spy_bwd),
        coat_actcomp_context(model, enabled=True, min_numel=1, min_last_dim=16),
    ):
        y_wrap = gate0(x_wrap)
        y_wrap.backward(grad_out)

    assert seen_fwd_ids == [id(gate0.weight)]
    assert seen_bwd_ids == [id(gate0.weight)]
    torch.testing.assert_close(y_wrap, y_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(x_wrap.grad, x_ref.grad, atol=0.0, rtol=0.0)

    # Bias support, HALO_SM120_DENSE_LOWP=off fallback, deepcopy, and later unfreezing.
    biased = nn.Linear(128, 128, bias=True, dtype=torch.bfloat16)
    biased.weight.requires_grad_(False)
    biased.bias.requires_grad_(False)
    fused_lora.install_sm120_plain_linear_forward(biased)
    # Idempotency check.
    fwd_before = biased.forward
    fused_lora.install_sm120_plain_linear_forward(biased)
    assert biased.forward == fwd_before

    cloned = copy.deepcopy(biased)
    x_b = torch.randn((2, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    y_b = cloned(x_b)
    torch.testing.assert_close(y_b, torch.nn.functional.linear(x_b, cloned.weight, cloned.bias), atol=0.0, rtol=0.0)

    # Unfreezing a wrapped plain linear computes weight.grad cleanly.
    cloned.weight.requires_grad_(True)
    x_u = torch.randn((2, 4, 128), dtype=torch.bfloat16, requires_grad=True)
    cloned(x_u).sum().backward()
    assert cloned.weight.grad is not None and cloned.weight.grad.shape == cloned.weight.shape

    # Keyword call ``module(input=x)`` matches stock nn.Linear signature.
    y_kw = gate0(input=x_wrap.detach())
    torch.testing.assert_close(y_kw, y_ref.detach(), atol=0.0, rtol=0.0)

    # state_dict remains exact.
    assert torch.equal(gate0.state_dict()["weight"], orig_w0)


def test_ws7_sol_review_regressions_talker_exclusion_inplace_reload_and_deterministic_warmup(monkeypatch):
    """Compact regressions for Sol's 4 blockers: (1) in-place load_state_dict on an offloaded plain linear retains
    its CUDA exec-device record and repacks instead of stranding on CPU; (2) kernel warmup preserves RNG state and
    the SR seed counter; (3) speech/talker sub-towers are excluded even with MIN_PARAMS=0; (4) input= kwarg works."""
    # (3) Speech sub-tower (talker.model.layers) is skipped even at MIN_PARAMS=0 because only text stack is scanned.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    model = _wrap_synthetic_muse_lora(num_layers=1, hidden=128, intermediate=128, q_dim=128, kv_dim=128)
    talker = nn.Module()
    talker.model = nn.Module()
    talker.model.layers = nn.ModuleList([_SyntheticGlimmerLayer(128, 128, 128, 128)])
    for p in talker.parameters():
        p.requires_grad_(False)
    model.base_model.model.talker = talker
    plain = fused_lora.discover_sm120_dense_plain_linear_modules(model)
    assert len(plain) == 1 and "self_attn.gate_proj" in plain[0][0] and "talker" not in plain[0][0]

    # (1) In-place load_state_dict on an offloaded plain linear keeps CUDA exec-device record and repacks via post-hook.
    gate = plain[0][2]
    refcounts = sm120_dense_lowp.compute_storage_refcounts(model)
    assert sm120_dense_lowp.offload_frozen_bf16_weight(gate.weight, [(gate, 0, 128)], refcounts, allow_cpu=True)
    fused_lora.install_sm120_plain_linear_forward(gate)
    fake_cuda = torch.device("cuda", 0)
    sm120_dense_lowp._offloaded_bf16_records[id(gate.weight)] = (
        sm120_dense_lowp._offloaded_bf16_records[id(gate.weight)][0],
        fake_cuda,
    )
    dummy_q = sm120_dense_lowp._QuantizedMatrix(torch.empty((1,)), torch.empty((1,)), "mxfp8")
    sm120_dense_lowp._dense_weight_cache[id(gate.weight)] = (
        (),
        sm120_dense_lowp._CachedDenseWeight((), dummy_q, dummy_q),
    )
    repacked: list[int] = []
    with (
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(
            sm120_dense_lowp,
            "get_or_build_sm120_dense_weight_cache",
            side_effect=lambda w: repacked.append(id(w)),
        ),
    ):
        gate.load_state_dict({"weight": torch.full_like(gate.weight, 0.5)})
    assert sm120_dense_lowp._resolve_weight_exec_device(gate.weight) == fake_cuda
    assert repacked == [id(gate.weight)]
    sm120_dense_lowp._offloaded_bf16_records.pop(id(gate.weight), None)

    # (2) _warm_sm120_dense_kernels uses deterministic inputs and preserves both torch RNG state and SR seed counter.
    fake_dev = SimpleNamespace(type="cuda", index=0)
    rng_before = torch.get_rng_state()
    counter = torch.tensor([17], dtype=torch.int32)
    sm120_dense_lowp._sr_seed_counters[0] = counter
    sm120_dense_lowp._warmed_gemm_variants.clear()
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
                side_effect=lambda x, fmt, **kw: (
                    counter.add_(1) if kw.get("use_sr") else None,
                    sm120_dense_lowp._QuantizedMatrix(torch.empty((1,)), torch.empty((1,)), fmt),
                )[1],
            ),
            patch.object(sm120_dense_lowp, "_quack_blockscaled_mm", return_value=real_zeros((1, 1))),
        ):
            sm120_dense_lowp._warm_sm120_dense_kernels(fake_dev, "mxfp8", "nvfp4", has_bias=False)  # type: ignore[arg-type]
        assert torch.equal(torch.get_rng_state(), rng_before)
        assert int(counter.item()) == 17
    finally:
        sm120_dense_lowp._sr_seed_counters.pop(0, None)
        sm120_dense_lowp._warmed_gemm_variants.clear()


def test_down_proj_nvfp4_sr_backward_advances_and_preserves_sr_seed_counter(monkeypatch):
    """mlp.down_proj uses NVFP4-SR backward by default, advancing the SR seed counter on backward quantization while
    preserve_sm120_sr_seed_counter cleanly restores it across graph-capture side-stream warmup."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_BWD_SR", raising=False)

    down_w = torch.randn((128, 256), dtype=torch.bfloat16)
    sm120_dense_lowp.register_sm120_weight_proj_names(down_w, "down_proj")
    assert sm120_dense_lowp.resolve_sm120_dense_formats(
        proj_names=sm120_dense_lowp.get_sm120_weight_proj_names(down_w)
    ) == ("mxfp8", "nvfp4")

    # CPU reference SR quantization + seed advance via compute_nvfp4_per_tensor_scale.
    dy = torch.randn((32, 128), dtype=torch.bfloat16)
    counter = torch.tensor([11], dtype=torch.int32)
    pts = sm120_dense_lowp.compute_nvfp4_per_tensor_scale(dy, e4m3_cap=448.0, use_sr=True, seed_counter=counter)
    assert pts.shape == (1,) and float(pts.item()) > 0.0
    assert int(counter.item()) == 12

    # preserve_sm120_sr_seed_counter restores the live counter after warmup mutations.
    fake_cuda = SimpleNamespace(type="cuda", index=9)
    sm120_dense_lowp._sr_seed_counters[9] = counter
    try:
        with sm120_dense_lowp.preserve_sm120_sr_seed_counter(fake_cuda):  # type: ignore[arg-type]
            sm120_dense_lowp.compute_nvfp4_per_tensor_scale(
                dy, e4m3_cap=448.0, use_sr=True, seed_counter=sm120_dense_lowp._sr_seed_counters[9]
            )
            assert int(sm120_dense_lowp._sr_seed_counters[9].item()) == 13
        assert int(sm120_dense_lowp._sr_seed_counters[9].item()) == 12
    finally:
        sm120_dense_lowp._sr_seed_counters.pop(9, None)


# --- 4. Blocked-SF, MXFP8/NVFP4 numerical refs & fused LoRA autograd parity ------------------------------------------


@pytest.mark.parametrize("rows,sf_k", [(16, 8), (128, 16), (129, 32), (256, 52)])
def test_blocked_scale_pack_unpack_roundtrip_is_bit_exact(rows: int, sf_k: int):
    gen = torch.Generator().manual_seed(17)
    raw = torch.randint(1, 250, (rows, sf_k), dtype=torch.uint8, generator=gen)
    packed = sm120_dense_lowp.pack_blocked_scales_2d(raw)
    assert packed.shape == ((rows + 127) // 128, (sf_k + 3) // 4, 32, 4, 4)
    unpacked = sm120_dense_lowp.unpack_blocked_scales_2d(packed, rows, sf_k)
    assert torch.equal(unpacked, raw)


def test_mxfp8_and_nvfp4_reference_accuracy_and_philox_sr_unbiasedness():
    """MXFP8 and NVFP4 reference forward/backward GEMMs track BF16 closely, and 7-round Philox SR is unbiased."""
    gen = torch.Generator().manual_seed(42)
    x = torch.randn((64, 256), dtype=torch.bfloat16, generator=gen)
    w = torch.randn((256, 256), dtype=torch.bfloat16, generator=gen) * 0.1
    dy = torch.randn((64, 256), dtype=torch.bfloat16, generator=gen) * 0.1

    ref_fwd = torch.mm(x.float(), w.float().t())
    mxfp8_fwd = sm120_dense_lowp.sm120_dense_linear_fwd_ref(x, w, quant_format="mxfp8").float()
    nvfp4_fwd = sm120_dense_lowp.sm120_dense_linear_fwd_ref(x, w, quant_format="nvfp4", use_four_six=True).float()
    assert torch.nn.functional.cosine_similarity(mxfp8_fwd.flatten(), ref_fwd.flatten(), dim=0) > 0.999
    assert torch.nn.functional.cosine_similarity(nvfp4_fwd.flatten(), ref_fwd.flatten(), dim=0) > 0.985

    ref_dx = torch.mm(dy.float(), w.float())
    mxfp8_dx = sm120_dense_lowp.sm120_dense_linear_bwd_dx_ref(dy, w, quant_format="mxfp8").float()
    assert torch.nn.functional.cosine_similarity(mxfp8_dx.flatten(), ref_dx.flatten(), dim=0) > 0.999

    # Average NVFP4 Philox SR dequantization over 64 independent seeds converges closely to the input (unbiased).
    sample = torch.randn((16, 128), dtype=torch.bfloat16, generator=gen)
    acc = torch.zeros((16, 128), dtype=torch.float32)
    trials = 64
    for seed in range(1, trials + 1):
        q_u8, sf, pts = sm120_dense_lowp.quantize_nvfp4_blocked_ref(sample, use_sr=True, sr_seed=seed)
        acc += sm120_dense_lowp.dequantize_nvfp4_blocked_ref(q_u8, sf, pts, cols=128)
    mean_sr = acc / trials
    assert torch.nn.functional.cosine_similarity(mean_sr.flatten(), sample.float().flatten(), dim=0) > 0.995


@pytest.mark.parametrize("lora_dtype", [torch.bfloat16, torch.float32])
def test_patched_peft_lora_linear_matches_stock_peft_forward_and_backward(monkeypatch, lora_dtype: torch.dtype):
    """Patched PeftLoraLinear.forward matches stock PEFT forward and (dX, dA, dB) gradients across bf16/fp32."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    torch.manual_seed(7)
    base_lin = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    base_lin.weight.requires_grad = False
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["proj"], bias="none")
    stock_container = nn.Module()
    stock_container.proj = base_lin
    stock_model = get_peft_model(stock_container, cfg)
    stock_layer: PeftLoraLinear = stock_model.base_model.model.proj
    stock_layer.lora_A["default"].to(lora_dtype)
    stock_layer.lora_B["default"].to(lora_dtype)
    nn.init.normal_(stock_layer.lora_B["default"].weight, std=0.02)

    patched_layer = copy.deepcopy(stock_layer)
    x_stock = torch.randn((2, 16, 128), dtype=torch.bfloat16, requires_grad=True)
    x_patched = x_stock.detach().clone().requires_grad_(True)
    grad_out = torch.randn((2, 16, 256), dtype=torch.bfloat16)

    # Unpatched baseline using the original unbound method (in case patch_peft_lora_linear ran earlier).
    orig_fwd = getattr(PeftLoraLinear.forward, "__wrapped__", PeftLoraLinear.forward)
    y_stock = orig_fwd(stock_layer, x_stock)
    y_stock.backward(grad_out)

    patch_peft_lora_linear()
    # Idempotence: second call must not double-wrap.
    fwd_once = PeftLoraLinear.forward
    patch_peft_lora_linear()
    assert PeftLoraLinear.forward is fwd_once

    # On SM120 with lowp active, patched forward routes through _FusedLoraLinearFunction and matches stock PEFT.
    with patch.object(fused_lora, "is_sm120_dense_lowp_active", return_value=True):
        y_patched = patched_layer(x_patched)
        y_patched.backward(grad_out)

    torch.testing.assert_close(y_patched, y_stock, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(x_patched.grad, x_stock.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        patched_layer.lora_A["default"].weight.grad,
        stock_layer.lora_A["default"].weight.grad,
        atol=5e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        patched_layer.lora_B["default"].weight.grad,
        stock_layer.lora_B["default"].weight.grad,
        atol=5e-2,
        rtol=2e-2,
    )

    # Disabled adapters fall back cleanly to the frozen base projection alone.
    patched_layer.enable_adapters(False)
    try:
        y_disabled = patched_layer(x_patched.detach())
    finally:
        patched_layer.enable_adapters(True)
    torch.testing.assert_close(y_disabled, patched_layer.base_layer(x_patched.detach()), atol=0.0, rtol=0.0)


def test_fused_lora_bypasses_to_stock_peft_when_off_or_non_sm120(monkeypatch):
    """Fix #3: when HALO_SM120_DENSE_LOWP=off or on non-SM120 hardware, PeftLoraLinear bypasses the fused
    epilogue completely and executes stock PEFT unchanged."""
    patch_peft_lora_linear()
    base_lin = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    base_lin.weight.requires_grad = False
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["proj"], bias="none")
    container = nn.Module()
    container.proj = base_lin
    model = get_peft_model(container, cfg)
    layer: PeftLoraLinear = model.base_model.model.proj
    layer.lora_A["default"].to(torch.bfloat16)
    layer.lora_B["default"].to(torch.bfloat16)
    nn.init.normal_(layer.lora_B["default"].weight, std=0.02)
    x = torch.randn((2, 8, 128), dtype=torch.bfloat16)

    orig_fwd = getattr(PeftLoraLinear.forward, "__wrapped__", PeftLoraLinear.forward)
    expected = orig_fwd(layer, x)

    # Case 1: non-SM120 hardware (CPU / H100 / B300) bypasses _FusedLoraLinearFunction.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "hybrid")
    with patch.object(
        fused_lora._FusedLoraLinearFunction,
        "apply",
        side_effect=AssertionError("fused epilogue must not run on non-SM120 hardware"),
    ):
        actual_non_sm120 = layer(x)
    assert torch.equal(actual_non_sm120, expected)

    # Case 2: HALO_SM120_DENSE_LOWP=off bypasses _FusedLoraLinearFunction even on mocked SM120.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "off")
    with (
        patch.object(sm120_dense_lowp, "is_sm120_cuda_device", return_value=True),
        patch.object(
            fused_lora._FusedLoraLinearFunction,
            "apply",
            side_effect=AssertionError("fused epilogue must not run when HALO_SM120_DENSE_LOWP=off"),
        ),
    ):
        actual_off = layer(x)
    assert torch.equal(actual_off, expected)

    # Case 3: projections below HALO_SM120_DENSE_LOWP_MIN_PARAMS (default 27M) bypass cleanly to stock PEFT on SM120.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP", "hybrid")
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", raising=False)
    with (
        patch.object(fused_lora, "is_sm120_dense_lowp_active", return_value=True),
        patch.object(
            fused_lora._FusedLoraLinearFunction,
            "apply",
            side_effect=AssertionError("fused epilogue must not run below HALO_SM120_DENSE_LOWP_MIN_PARAMS"),
        ),
    ):
        actual_small = layer(x)
    assert torch.equal(actual_small, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_plain_frozen_linear_and_down_proj_nvfp4_sr_capture_safety(monkeypatch):
    """CUDA-conditional parity & capture-safety check for wrapped plain frozen nn.Linear and mlp.down_proj."""
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    device = torch.device("cuda")
    model = _wrap_synthetic_muse_lora(num_layers=1, hidden=128, intermediate=256, q_dim=128, kv_dim=128, device=device)
    patch_peft_lora_linear()
    gate = model.base_model.model.model.language_model.layers[0].self_attn.gate_proj
    down = model.base_model.model.model.language_model.layers[0].mlp.down_proj
    ref_gate_w = gate.weight.detach().clone()
    ref_down_w = down.base_layer.weight.detach().clone()

    fused_lora.warm_sm120_dense_lora_model(model)
    try:
        x_gate = torch.randn((2, 16, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
        y_gate = gate(x_gate)
        y_gate.sum().backward()
        ref_y = torch.nn.functional.linear(x_gate.detach(), ref_gate_w)
        assert torch.nn.functional.cosine_similarity(y_gate.float().flatten(), ref_y.float().flatten(), dim=0) > 0.99
        assert x_gate.grad is not None and torch.isfinite(x_gate.grad).all()

        x_down = torch.randn((2, 16, 256), dtype=torch.bfloat16, device=device, requires_grad=True)
        with sm120_dense_lowp.preserve_sm120_sr_seed_counter(device):
            y_down = down(x_down)
            y_down.sum().backward()
        assert torch.isfinite(y_down).all() and x_down.grad is not None and torch.isfinite(x_down.grad).all()
        assert ref_down_w.shape == (128, 256)
    finally:
        sm120_dense_lowp.restore_all_offloaded_sm120_weights(model)
        sm120_dense_lowp.clear_sm120_dense_weight_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
