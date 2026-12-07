#!/usr/bin/env python
"""CPU tests for the uniform SM120 cached MXFP8/NVFP4 dense LoRA engine on Muse Glimmer shapes:
module discovery (364 adapted decoder projections, unadapted attention output gate/vision tower/lm_head skipped),
shape-invariant precision policy, layer-by-layer streaming quantization + CPU BF16 offload, transparent restore and
state_dict preservation, blocked-SF / Philox SR / 4-6 numerical references, and fused LoRA autograd parity."""

from __future__ import annotations

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo import env as halo_env
from halo.kernels import fused_lora, sm120_dense_lowp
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
        # Unadapted attention output gate projection (same leaf name as MLP gate_proj, must stay plain BF16).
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
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.layers = nn.ModuleList([_SyntheticVisionBlock(16, dtype=dtype, device=device)])
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [
                _SyntheticGlimmerLayer(hidden, intermediate, q_dim, kv_dim, dtype=dtype, device=device)
                for _ in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(hidden, 32, bias=False, dtype=dtype, device=device)


def _wrap_synthetic_muse_lora(
    *,
    num_layers: int = 2,
    hidden: int = 128,
    intermediate: int = 256,
    q_dim: int = 128,
    kv_dim: int = 128,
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


def test_muse_glimmer_discovery_gates_156_mlp_projections_by_default_and_364_when_unfloored(monkeypatch):
    """On full 52-layer Muse-Glimmer-30B dimensions (meta tensors), the default 64M hardware-width gate selects
    exactly 156 MLP projections (gate_proj/up_proj/down_proj) and leaves all 208 smaller attention projections
    (q/k/v/o) in exact BF16; HALO_SM120_DENSE_LOWP_MIN_PARAMS=0 unlocks all 364 adapted projections while still
    skipping unadapted self_attn.gate_proj, vision tower, and lm_head."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", raising=False)
    assert halo_env.sm120_dense_lowp_min_params() == 64_000_000

    with torch.device("meta"):
        model = _wrap_synthetic_muse_lora(
            num_layers=MUSE_GLIMMER_NUM_LAYERS,
            hidden=MUSE_GLIMMER_HIDDEN,
            intermediate=MUSE_GLIMMER_INTERMEDIATE,
            q_dim=MUSE_GLIMMER_Q_DIM,
            kv_dim=MUSE_GLIMMER_KV_DIM,
            lora_r=64,
            lora_alpha=128,
            device="meta",
        )

    # Default 64M parameter floor: exactly 52 x 3 = 156 MLP projections selected; 208 attn projections stay BF16.
    gated = fused_lora.discover_sm120_dense_lora_modules(model)
    assert len(gated) == MUSE_GLIMMER_NUM_LAYERS * 3 == 156
    gated_paths = {path for path, _, _ in gated}
    gated_leaves = [leaf for _, leaf, _ in gated]
    assert set(gated_leaves) == {"gate_proj", "up_proj", "down_proj"}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        assert gated_leaves.count(proj) == MUSE_GLIMMER_NUM_LAYERS
    assert not any("self_attn." in path for path in gated_paths)
    assert not any("vision_tower" in path for path in gated_paths)
    assert not any("lm_head" in path for path in gated_paths)
    for _, leaf, base in gated:
        assert sm120_dense_lowp.get_sm120_weight_proj_names(base.weight) == (leaf,)

    # Disabling the floor (MIN_PARAMS=0) selects all 52 x 7 = 364 adapted projections and still skips attn gate/vision/lm_head.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", "0")
    all_adapted = fused_lora.discover_sm120_dense_lora_modules(model)
    assert len(all_adapted) == MUSE_GLIMMER_NUM_LAYERS * 7 == 364
    all_paths = {path for path, _, _ in all_adapted}
    all_leaves = [leaf for _, leaf, _ in all_adapted]
    assert set(all_leaves) == set(MUSE_GLIMMER_PROJ_SHAPES)
    for proj in MUSE_GLIMMER_PROJ_SHAPES:
        assert all_leaves.count(proj) == MUSE_GLIMMER_NUM_LAYERS
    assert not any("self_attn.gate_proj" in path for path in all_paths)
    assert not any("vision_tower" in path for path in all_paths)
    assert not any("lm_head" in path for path in all_paths)


def test_muse_glimmer_release_dimensions_align_and_vram_net_freed(monkeypatch):
    """All Muse-Glimmer-30B widths align to SM120 tiles, the default 64M width gate admits only gate/up/down
    (132.9M params each), and single-pack caching + CPU BF16 offload frees ~5.18 GB (156 MLP) to 5.74 GB (364 all)."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", raising=False)
    mlp_projs = {"gate_proj", "up_proj", "down_proj"}
    mlp_bf16_per_layer = 0
    mlp_hybrid_per_layer = 0
    all_bf16_per_layer = 0
    all_hybrid_per_layer = 0

    for proj, (out_dim, in_dim) in MUSE_GLIMMER_PROJ_SHAPES.items():
        assert out_dim % 128 == 0 and in_dim % 128 == 0
        assert out_dim % 32 == 0 and in_dim % 32 == 0
        assert out_dim % 16 == 0 and in_dim % 16 == 0
        fwd_fmt, bwd_fmt = sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,), mode="hybrid")
        assert sm120_dense_lowp.is_sm120_aligned_weight_shape(out_dim, in_dim, fwd_fmt=fwd_fmt, bwd_fmt=bwd_fmt)
        assert sm120_dense_lowp.is_sm120_eligible_weight_shape(out_dim, in_dim, fwd_fmt=fwd_fmt, bwd_fmt=bwd_fmt) is (
            proj in mlp_projs
        )

        bf16_b = out_dim * in_dim * 2
        hybrid_b = sm120_dense_lowp.estimate_sm120_cache_bytes(out_dim, in_dim, fwd_fmt, bwd_fmt)
        all_bf16_per_layer += bf16_b
        all_hybrid_per_layer += hybrid_b
        if proj in mlp_projs:
            mlp_bf16_per_layer += bf16_b
            mlp_hybrid_per_layer += hybrid_b

    # Misaligned shapes must be rejected even when min_params=0.
    assert not sm120_dense_lowp.is_sm120_eligible_weight_shape(6656, 200, min_params=0)
    assert not sm120_dense_lowp.is_sm120_eligible_weight_shape(19968, 64, min_params=0)
    assert not sm120_dense_lowp.is_sm120_eligible_weight_shape(0, 6656, min_params=0)

    mlp_bf16_gb = (mlp_bf16_per_layer * MUSE_GLIMMER_NUM_LAYERS) / 1e9
    mlp_hybrid_gb = (mlp_hybrid_per_layer * MUSE_GLIMMER_NUM_LAYERS) / 1e9
    all_bf16_gb = (all_bf16_per_layer * MUSE_GLIMMER_NUM_LAYERS) / 1e9
    all_hybrid_gb = (all_hybrid_per_layer * MUSE_GLIMMER_NUM_LAYERS) / 1e9
    assert 41.4 < mlp_bf16_gb < 41.6
    assert 5.10 < (mlp_bf16_gb - mlp_hybrid_gb) < 5.25
    assert 5.70 < (all_bf16_gb - all_hybrid_gb) < 5.80


# --- 2. Uniform precision policy (zero token-count or shape switches) -----------------------------------------------


def test_uniform_precision_policy_across_modes_and_overrides(monkeypatch):
    """Hybrid runs MXFP8 fwd on all 7 projections, MXFP8 bwd on o_proj/down_proj, NVFP4 bwd on Q/K/V/Gate/Up;
    env overrides support clean A/B falsification with zero shape-based branching."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    assert halo_env.sm120_dense_lowp_mode() == "hybrid"

    for proj in ("o_proj", "down_proj"):
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("mxfp8", "mxfp8")
    for proj in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("mxfp8", "nvfp4")

    # Override: all projections use NVFP4 backward while keeping MXFP8 forward.
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", "none")
    for proj in MUSE_GLIMMER_PROJ_SHAPES:
        assert sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,)) == ("mxfp8", "nvfp4")

    # Override: mxfp8 everywhere.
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
    """Exact same forward/backward precision policy is dispatched at M=16, 1024, 4096, 32768, and 65536."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    sm120_dense_lowp.clear_sm120_dense_weight_cache()

    weights = {
        proj: torch.randn((128, 128), dtype=torch.bfloat16)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    }
    for proj, w in weights.items():
        sm120_dense_lowp.register_sm120_weight_proj_names(w, proj)

    observed_fwd: dict[tuple[str, int], str] = {}
    observed_bwd: dict[tuple[str, int], str] = {}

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
            observed_bwd[(proj, m_rows)] = quant_format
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
        expected_fwd = "mxfp8"
        expected_bwd = "mxfp8" if proj in ("o_proj", "down_proj") else "nvfp4"
        assert {observed_fwd[(proj, m)] for m in token_counts} == {expected_fwd}
        assert {observed_bwd[(proj, m)] for m in token_counts} == {expected_bwd}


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

    # load_state_dict on a still-offloaded base evicts its stale cache entry and loads new weights cleanly.
    second_base = offloaded_bases[1]
    assert id(second_base.weight) in sm120_dense_lowp._dense_weight_cache
    new_w = torch.full_like(orig_state[[k for k in orig_state if k.endswith("k_proj.base_layer.weight")][0]], 0.25)
    second_base.load_state_dict({"weight": new_w})
    assert id(second_base.weight) not in sm120_dense_lowp._dense_weight_cache
    assert not sm120_dense_lowp.is_offloaded_sm120_weight(second_base.weight)
    assert torch.equal(second_base.weight, new_w)

    # Restore remaining 5 offloaded weights via model helper and verify all cache entries evicted.
    restored = sm120_dense_lowp.restore_all_offloaded_sm120_weights(model)
    assert restored == 5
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


def test_streaming_warmup_offloads_each_weight_immediately_and_warms_both_hybrid_variants(monkeypatch):
    """warm_sm120_dense_lora_model respects HALO_SM120_DENSE_LOWP_MIN_PARAMS (skipping smaller projections),
    quantizes and immediately offloads one weight at a time, holds a single backward pack per weight, and precompiles
    both (mxfp8, nvfp4) and (mxfp8, mxfp8) kernel variants."""
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP_MXFP8_BWD_PROJS", raising=False)
    # Gate: 128*256 = 32_768 passes MLP (gate/up/down), while 128*128 = 16_384 skips attn (q/k/v/o).
    monkeypatch.setenv("HALO_SM120_DENSE_LOWP_MIN_PARAMS", str(128 * 256))
    sm120_dense_lowp.clear_sm120_dense_weight_cache()

    model = _wrap_synthetic_muse_lora(num_layers=2, hidden=128, intermediate=256, q_dim=128, kv_dim=128)
    events: list[tuple[str, str]] = []
    warmed_kernel_pairs: list[tuple[str, str, bool]] = []

    def _fake_build_cache(weight, *, mode=None):
        proj = sm120_dense_lowp.get_sm120_weight_proj_names(weight)[0]
        fwd_fmt, bwd_fmt = sm120_dense_lowp.resolve_sm120_dense_formats(proj_names=(proj,), mode=mode)
        events.append(("quant", proj))
        return sm120_dense_lowp._CachedDenseWeight(
            fingerprint=(),
            fwd=sm120_dense_lowp._QuantizedMatrix(
                torch.empty((weight.shape[0], weight.shape[1]), dtype=torch.uint8),
                torch.empty((1,), dtype=torch.uint8),
                fwd_fmt,
            ),
            bwd_t=sm120_dense_lowp._QuantizedMatrix(
                torch.empty((weight.shape[1], weight.shape[0] // (2 if bwd_fmt == "nvfp4" else 1)), dtype=torch.uint8),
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

    # 2 layers x 3 MLP projections = 6 cached & offloaded; 2 x 4 = 8 smaller attn projections skipped.
    assert cached_count == 6
    assert cached_bytes > 0
    assert len(events) == 12
    for i in range(0, 12, 2):
        assert events[i][0] == "quant" and events[i + 1][0] == "offload"
        assert events[i][1] == events[i + 1][1]
        assert events[i][1] in {"gate_proj", "up_proj", "down_proj"}
    for layer in model.base_model.model.model.language_model.layers:
        for attn_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert not sm120_dense_lowp.is_offloaded_sm120_weight(
                getattr(layer.self_attn, attn_name).base_layer.weight
            )

    # Both uniform hybrid kernel variants (mxfp8/nvfp4 for gate/up and mxfp8/mxfp8 for down) were precompiled.
    assert set(warmed_kernel_pairs) == {("mxfp8", "nvfp4", False), ("mxfp8", "mxfp8", False)}
    sm120_dense_lowp.restore_all_offloaded_sm120_weights(model)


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

    # Case 3: projections below HALO_SM120_DENSE_LOWP_MIN_PARAMS (default 64M) bypass cleanly to stock PEFT on SM120.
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
