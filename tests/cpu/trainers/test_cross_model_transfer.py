#!/usr/bin/env python
"""CPU unit and numerical parity tests for cross-model SM120 dense LoRA, CUDA Graph adapters, and Liger specs."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerTextModel,
    MuseSparkConfig,
    MuseSparkForConditionalGeneration,
    MuseSparkTextConfig,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from halo.callbacks.gradient_checkpointing_plan import (
    MEASURE_STEP,
    DynamicCheckpointingControllerCallback,
    MemoryReader,
)
from halo.kernels import sm120_dense_adapter as sda
from halo.model_loading.liger.dispatch import _TOOLKIT_LIGER_APPLIERS
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    predict_peak_for_mask,
    resolve_decoder_gc_and_compression,
    resolve_layer_mask,
)
from halo.trainers import cuda_graph_decoder as cgd
from halo.trainers import distributed_trainer as dt


def _tiny_glimmer_text_config() -> MuseGlimmerTextConfig:
    return MuseGlimmerTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        sliding_window=128,
        attn_implementation="eager",
        dtype=torch.bfloat16,
    )


def _tiny_qwen3_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        attn_implementation="eager",
        dtype=torch.bfloat16,
    )


def _tiny_llama_config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        attn_implementation="eager",
        dtype=torch.bfloat16,
    )


def test_sm120_dense_adapter_skips_non_sm120_and_unsupported_shapes(monkeypatch):
    cfg = _tiny_qwen3_config()
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)

    # Non-SM120 default skips cleanly with zero modifications.
    monkeypatch.setattr(sda, "is_sm120_gpu", lambda: False)
    assert sda.install_sm120_dense_lora_adapters(peft_model, require_sm120=True) == {
        "packed_qkv": 0,
        "o_proj_sigmoid": 0,
        "packed_mlp": 0,
        "dense_lora": 0,
    }

    # Misaligned shapes (not divisible by 128), biased linears, non-LoRA modules, and Inkling2* are skipped cleanly.
    bad_cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=1,
        num_attention_heads=3,
        num_key_value_heads=1,
        head_dim=32,
        attention_bias=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
    )
    bad_peft = get_peft_model(Qwen3ForCausalLM(bad_cfg).to(torch.bfloat16), lora_cfg)
    assert sda.install_sm120_dense_lora_adapters(bad_peft, require_sm120=False) == {
        "packed_qkv": 0,
        "o_proj_sigmoid": 0,
        "packed_mlp": 0,
        "dense_lora": 0,
    }

    class Inkling2LoopDummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

    dummy = Inkling2LoopDummy()
    for p in dummy.parameters():
        p.requires_grad_(False)
    assert sda.install_sm120_dense_lora_adapters(dummy, require_sm120=False) == {
        "packed_qkv": 0,
        "o_proj_sigmoid": 0,
        "packed_mlp": 0,
        "dense_lora": 0,
    }


def test_sm120_dense_adapter_glimmer_and_qwen3_wiring_and_state_dict():
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj", "up_proj", "down_proj"],
        bias="none",
    )

    glimmer = get_peft_model(MuseGlimmerTextModel(_tiny_glimmer_text_config()).to(torch.bfloat16), lora_cfg)
    ref_sd = {k: v.clone() for k, v in glimmer.state_dict().items()}
    counts_g = sda.install_sm120_dense_lora_adapters(glimmer, require_sm120=False)
    assert counts_g == {"packed_qkv": 4, "o_proj_sigmoid": 4, "packed_mlp": 4, "dense_lora": 0}
    for k, v in glimmer.state_dict().items():
        assert torch.equal(v, ref_sd[k]), f"state_dict drifted for {k}"

    qwen = get_peft_model(Qwen3ForCausalLM(_tiny_qwen3_config()).to(torch.bfloat16), lora_cfg)
    counts_q = sda.install_sm120_dense_lora_adapters(qwen, require_sm120=False)
    assert counts_q == {"packed_qkv": 2, "o_proj_sigmoid": 0, "packed_mlp": 2, "dense_lora": 0}


def test_sm120_dense_adapter_autograd_exact_fwd_and_bwd_parity():
    torch.manual_seed(7)
    dtype = torch.float32
    x = torch.randn(2, 16, 256, dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    # 1. Single DenseLoRALinearFn
    base_w = torch.randn(256, 256, dtype=dtype)
    a_w = torch.randn(8, 256, dtype=dtype, requires_grad=True)
    b_w = torch.randn(256, 8, dtype=dtype, requires_grad=True)
    a_ref = a_w.detach().clone().requires_grad_(True)
    b_ref = b_w.detach().clone().requires_grad_(True)
    scaling = 2.0

    y = sda._DenseLoRALinearFn.apply(x, base_w, a_w, b_w, scaling, True)
    y_ref = F.linear(x_ref, base_w) + F.linear(F.linear(x_ref, a_ref), b_ref) * scaling
    assert torch.allclose(y, y_ref, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(y)
    y.backward(g)
    y_ref.backward(g)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(a_w.grad, a_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(b_w.grad, b_ref.grad, atol=1e-4, rtol=1e-4)

    # 2. 4-way PackedDenseLoRALinearFn (Q, K, V, Gate) + SigmoidGateDenseLoRALinearFn (o_proj)
    splits = (256, 128, 128, 256)
    ws = [torch.randn(s, 256, dtype=dtype) for s in splits]
    w_cat = torch.cat(ws, dim=0)
    as_ = [torch.randn(8, 256, dtype=dtype, requires_grad=True) for _ in splits]
    bs_ = [torch.randn(s, 8, dtype=dtype, requires_grad=True) for s in splits]
    o_w = torch.randn(256, 256, dtype=dtype)
    oa_w = torch.randn(8, 256, dtype=dtype, requires_grad=True)
    ob_w = torch.randn(256, 8, dtype=dtype, requires_grad=True)

    as_ref = [t.detach().clone().requires_grad_(True) for t in as_]
    bs_ref = [t.detach().clone().requires_grad_(True) for t in bs_]
    oa_ref = oa_w.detach().clone().requires_grad_(True)
    ob_ref = ob_w.detach().clone().requires_grad_(True)

    xp = torch.randn(2, 16, 256, dtype=dtype, requires_grad=True)
    xp_ref = xp.detach().clone().requires_grad_(True)
    attn_o = torch.randn(2, 16, 256, dtype=dtype, requires_grad=True)
    attn_o_ref = attn_o.detach().clone().requires_grad_(True)

    ab_flat = [t for pair in zip(as_, bs_, strict=True) for t in pair]
    q_o, k_o, v_o, g_o = sda._PackedDenseLoRALinearFn.apply(
        xp, w_cat, splits, (0, 1, 2, 3), scaling, True, False, *ab_flat
    )
    out = sda._SigmoidGateDenseLoRALinearFn.apply(attn_o, g_o, o_w, oa_w, ob_w, scaling, True)

    q_r, k_r, v_r, g_r = [
        F.linear(xp_ref, w) + F.linear(F.linear(xp_ref, ar), br) * scaling
        for w, ar, br in zip(ws, as_ref, bs_ref, strict=True)
    ]
    gated_r = attn_o_ref * torch.sigmoid(g_r)
    out_r = F.linear(gated_r, o_w) + F.linear(F.linear(gated_r, oa_ref), ob_ref) * scaling

    assert torch.allclose(q_o, q_r, atol=1e-3, rtol=1e-4)
    assert torch.allclose(k_o, k_r, atol=1e-3, rtol=1e-4)
    assert torch.allclose(v_o, v_r, atol=1e-3, rtol=1e-4)
    assert torch.allclose(out, out_r, atol=1e-3, rtol=1e-4)

    loss = out.sum() + q_o.sum() + k_o.sum() + v_o.sum()
    loss_r = out_r.sum() + q_r.sum() + k_r.sum() + v_r.sum()
    loss.backward()
    loss_r.backward()

    assert torch.allclose(xp.grad, xp_ref.grad, atol=1e-2, rtol=1e-3)
    assert torch.allclose(attn_o.grad, attn_o_ref.grad, atol=1e-2, rtol=1e-3)
    assert torch.allclose(oa_w.grad, oa_ref.grad, atol=1e-2, rtol=1e-3)
    assert torch.allclose(ob_w.grad, ob_ref.grad, atol=1e-2, rtol=1e-3)
    for a, ar, b, br in zip(as_, as_ref, bs_, bs_ref, strict=True):
        assert torch.allclose(a.grad, ar.grad, atol=1e-2, rtol=1e-3)
        assert torch.allclose(b.grad, br.grad, atol=1e-2, rtol=1e-3)


def test_standard_causal_decoder_adapter_discovery_and_masks():
    # 1. Standalone MuseGlimmerTextModel
    glimmer_text = MuseGlimmerTextModel(_tiny_glimmer_text_config())
    ad_g = cgd.StandardCausalDecoderAdapter.find_backbone(glimmer_text)
    assert ad_g is not None
    assert ad_g.backbone is glimmer_text
    assert ad_g.mm_parent is None
    assert ad_g.has_layer_types is True
    assert ad_g.layer_types == ("sliding_attention", "sliding_attention", "sliding_attention", "full_attention")
    assert ad_g.layer_rope_theta is not None and ad_g.layer_rope_theta[-1] == 0

    pos = torch.arange(8).unsqueeze(0)
    attn_mask_2d = torch.ones((2, 8), dtype=torch.long)
    attn_mask_2d[0, :2] = 0
    embeds = torch.zeros((2, 8, 256), dtype=torch.bfloat16)
    mask_map = ad_g.build_mask_mapping(attn_mask_2d, pos, lambda: embeds)
    assert mask_map is not None
    assert "full_attention" in mask_map and "sliding_attention" in mask_map
    assert isinstance(mask_map["full_attention"], torch.Tensor)
    assert isinstance(mask_map["sliding_attention"], torch.Tensor)
    # Non-tensor BlockMask triggers clean fallback (None).
    assert ad_g.build_mask_mapping({"full_attention": object()}, pos, lambda: embeds) is None

    # 2. Multimodal MuseGlimmerForConditionalGeneration finds text backbone + mm_parent
    mm_cfg = MuseGlimmerConfig(
        text_config=_tiny_glimmer_text_config().to_dict(),
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "depth": 1,
            "num_heads": 2,
            "patch_size": 14,
            "in_channels": 3,
        },
        out_hidden_size=64,
        projector_hidden_size=64,
    )
    mm_glimmer = MuseGlimmerForConditionalGeneration(mm_cfg)
    ad_mm = cgd.StandardCausalDecoderAdapter.find_backbone(mm_glimmer)
    assert ad_mm is not None
    assert ad_mm.backbone is mm_glimmer.model.language_model
    assert ad_mm.mm_parent is mm_glimmer.model

    # 3. Qwen3ForCausalLM wrapped in PEFT
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none")
    qwen_peft = get_peft_model(Qwen3ForCausalLM(_tiny_qwen3_config()), lora_cfg)
    ad_q = cgd.StandardCausalDecoderAdapter.find_backbone(qwen_peft)
    assert ad_q is not None
    assert ad_q.backbone is qwen_peft.base_model.model.model
    assert ad_q.mm_parent is None

    # 4. LlamaForCausalLM (no layer_types)
    llama = LlamaForCausalLM(_tiny_llama_config())
    ad_l = cgd.StandardCausalDecoderAdapter.find_backbone(llama)
    assert ad_l is not None
    assert ad_l.backbone is llama.model
    assert ad_l.has_layer_types is False
    assert ad_l.run_backbone(llama.model.forward, embeds, pos, {"full_attention": None}).shape == embeds.shape

    # 5. MuseSparkForConditionalGeneration (MoE)
    spark_cfg = MuseSparkConfig(
        text_config=MuseSparkTextConfig(
            vocab_size=256,
            hidden_size=256,
            intermediate_size=512,
            moe_hidden_size=128,
            moe_intermediate_size=128,
            num_local_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            mlp_layer_types=["dense", "sparse"],
            attn_implementation="eager",
        ).to_dict(),
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "depth": 1,
            "num_heads": 2,
            "patch_size": 14,
            "in_channels": 3,
        },
        audio_config={
            "patch_sizes": [4],
            "hidden_sizes": [32],
            "depths": [1],
            "num_hidden_layers": 1,
            "conv_kernel_size": 3,
            "out_hidden_size": 256,
        },
        out_hidden_size=64,
        projector_hidden_size=64,
    )
    mm_spark = MuseSparkForConditionalGeneration(spark_cfg)
    ad_s = cgd.StandardCausalDecoderAdapter.find_backbone(mm_spark)
    assert ad_s is not None
    assert ad_s.is_moe is True
    assert ad_s.mm_parent is mm_spark.model

    # 6. Inkling2LoopTextModel is excluded from StandardCausalDecoderAdapter
    class Inkling2LoopTextModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4)])
            self.embed_tokens = nn.Embedding(8, 4)
            self.norm = nn.Identity()
            self.rotary_emb = nn.Identity()
            self.config = SimpleNamespace()

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, use_cache=None):
            return inputs_embeds

    assert cgd.StandardCausalDecoderAdapter.find_backbone(Inkling2LoopTextModel()) is None


def test_multimodal_guard_and_unsupported_kwargs_fallback():
    assert cgd._has_unsupported_standard_kwargs({}) is False
    assert cgd._has_unsupported_standard_kwargs({"return_dict": True, "past_key_values": None}) is False
    assert cgd._has_unsupported_standard_kwargs({"pixel_values": torch.zeros(1)}) is True
    assert cgd._has_unsupported_standard_kwargs({"pixel_values_videos": torch.zeros(1)}) is True
    assert cgd._has_unsupported_standard_kwargs({"input_values": torch.zeros(1)}) is True
    assert cgd._has_unsupported_standard_kwargs({"cache_position": torch.arange(4)}) is True

    observed_fallback_states: list[bool] = []
    backbone = nn.Module()

    class _DummyMMParent(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = backbone

        def forward(self, input_ids=None, pixel_values=None):
            observed_fallback_states.append(bool(getattr(self.language_model, "_halo_mm_eager_fallback", False)))
            return "ok"

    mm = _DummyMMParent()
    cgd._install_mm_parent_guard(mm, backbone)
    assert mm(input_ids=torch.ones(1, 2)) == "ok"
    assert mm(input_ids=torch.ones(1, 2), pixel_values=torch.zeros(1, 3, 4, 4)) == "ok"
    assert mm(input_ids=torch.ones(1, 2), pixel_values=None) == "ok"
    assert observed_fallback_states == [False, True, False]
    assert getattr(backbone, "_halo_mm_eager_fallback", False) is False


def test_inkling2_compatibility_and_trainer_callsite(monkeypatch):
    # Backward-compatible alias remains intact for existing callers/tests.
    assert callable(cgd.install_inkling2_decoder_cuda_graphs)
    assert callable(cgd.install_decoder_cuda_graphs)
    assert "install_decoder_cuda_graphs(" in inspect.getsource(dt.DistributedTrainerMixin)

    # Inkling2LoopTextModel routes directly to install_inkling2_decoder_cuda_graphs.
    called: list[bool] = []

    class Inkling2LoopTextModel(nn.Module):
        pass

    dummy = Inkling2LoopTextModel()
    monkeypatch.setattr(cgd, "is_sm120_gpu", lambda: True)
    monkeypatch.setattr(
        cgd, "install_inkling2_decoder_cuda_graphs", lambda m, clone_grads=False: called.append(clone_grads) or True
    )
    assert cgd.install_decoder_cuda_graphs(dummy, clone_grads=True) is True
    assert called == [True]


def test_liger_family_specs_muse_glimmer_and_spark():
    glimmer_spec = next(s for s in LIGER_FAMILY_SPECS if "muse_glimmer_text" in s.model_types)
    assert glimmer_spec.model_types == ("muse_glimmer_text", "muse_glimmer")
    assert glimmer_spec.rms_norm == ("MuseGlimmerTextCenteredRMSNorm",)
    assert glimmer_spec.rms_norm_casting_mode == "gemma"
    assert glimmer_spec.rms_norm_offset == 1.0
    assert glimmer_spec.glu_mlp == ("MuseGlimmerTextMLP",)
    assert glimmer_spec.causal_lm == ()

    spark_spec = next(s for s in LIGER_FAMILY_SPECS if "muse_spark_text" in s.model_types)
    assert spark_spec.model_types == ("muse_spark_text", "muse_spark")
    assert spark_spec.rms_norm == ()
    assert spark_spec.glu_mlp == ("MuseSparkTextMLP",)
    assert spark_spec.causal_lm == ()

    for mt in ("muse_glimmer_text", "muse_glimmer", "muse_spark_text", "muse_spark"):
        assert mt in _TOOLKIT_LIGER_APPLIERS


def test_sm120_dense_adapter_fp32_lora_with_bf16_base_parity():
    torch.manual_seed(11)
    x = torch.randn(2, 8, 256, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    base_w = torch.randn(256, 256, dtype=torch.bfloat16) * 0.05
    a_w = (torch.randn(8, 256, dtype=torch.float32) * 0.05).requires_grad_(True)
    b_w = (torch.randn(256, 8, dtype=torch.float32) * 0.05).requires_grad_(True)
    a_ref = a_w.detach().clone().requires_grad_(True)
    b_ref = b_w.detach().clone().requires_grad_(True)

    y = sda._DenseLoRALinearFn.apply(x, base_w, a_w, b_w, 2.0, True)
    y_ref = F.linear(x_ref, base_w) + (F.linear(F.linear(x_ref.float(), a_ref), b_ref) * 2.0).to(torch.bfloat16)
    assert y.dtype == torch.bfloat16
    assert torch.equal(y, y_ref)

    y.sum().backward()
    y_ref.sum().backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-2, rtol=1e-2)
    assert torch.allclose(a_w.grad, a_ref.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(b_w.grad, b_ref.grad, atol=1e-3, rtol=1e-3)


def test_glimmer_swa_flash_attn_and_rmsnorm_gating(monkeypatch):
    cfg = _tiny_glimmer_text_config()
    cfg._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj", "up_proj", "down_proj"],
        bias="none",
    )
    glimmer = get_peft_model(MuseGlimmerTextModel(cfg).to(torch.bfloat16), lora_cfg)
    monkeypatch.setattr(sda, "_flash_attn_func", lambda *a, **k: None)
    sda.install_sm120_dense_lora_adapters(glimmer, require_sm120=False)

    backbone = glimmer.base_model.model
    assert getattr(backbone, "_halo_sm120_swa_backbone_installed", False) is True
    assert getattr(backbone.norm, "_halo_sm120_rmsnorm_installed", False) is True
    assert [getattr(l.self_attn, "_halo_sm120_swa_flash_installed", False) for l in backbone.layers] == [
        True,
        True,
        True,
        False,
    ]

    q_cpu = torch.zeros((2, 4, 16, 64), dtype=torch.bfloat16)
    k_cpu = torch.zeros((2, 2, 16, 64), dtype=torch.bfloat16)
    v_cpu = torch.zeros((2, 2, 16, 64), dtype=torch.bfloat16)
    q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(2, 4, 16, 64))
    k = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(2, 2, 16, 64))
    v = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(2, 2, 16, 64))
    swa_attn = backbone.layers[0].self_attn
    full_attn = backbone.layers[3].self_attn
    assert sda._can_use_flash_swa(swa_attn, q_cpu, k_cpu, v_cpu, None, {}) is False
    assert sda._can_use_flash_swa(swa_attn, q, k, v, None, {}) is True
    assert sda._can_use_flash_swa(full_attn, q, k, v, None, {}) is False
    assert sda._can_use_flash_swa(swa_attn, q, k, v, torch.ones((1, 1, 16, 16), dtype=torch.bool), {}) is False
    assert sda._can_use_flash_swa(swa_attn, q, k, v, None, {"pixel_values": torch.zeros(1)}) is False
    assert sda._can_use_flash_swa(swa_attn, q, k, v, None, {"output_attentions": True}) is False
    assert (
        sda._can_use_flash_swa(
            swa_attn, SimpleNamespace(is_cuda=True, dtype=torch.float32, shape=(2, 4, 16, 64)), k, v, None, {}
        )
        is False
    )

    # Backbone mask elision respects CUDA Graph dict masks, padding, packed position_ids, cache, and multimodal guards.
    assert (
        sda._can_elide_glimmer_swa_mask(
            backbone, None, {"full_attention": None, "sliding_attention": torch.zeros(1)}, None, None, None, False, {}
        )
        is True
    )
    assert (
        sda._can_elide_glimmer_swa_mask(
            backbone,
            None,
            {"full_attention": torch.zeros(1), "sliding_attention": torch.zeros(1)},
            None,
            None,
            None,
            False,
            {},
        )
        is False
    )
    assert (
        sda._can_elide_glimmer_swa_mask(
            backbone, None, {"full_attention": None, "sliding_attention": None}, None, object(), None, False, {}
        )
        is False
    )
    assert (
        sda._can_elide_glimmer_swa_mask(
            backbone, None, {"full_attention": None, "sliding_attention": None}, None, None, None, True, {}
        )
        is False
    )
    backbone._halo_mm_eager_fallback = True
    assert (
        sda._can_elide_glimmer_swa_mask(
            backbone, None, {"full_attention": None, "sliding_attention": None}, None, None, None, False, {}
        )
        is False
    )
    backbone._halo_mm_eager_fallback = False

    pos_ok = torch.arange(16).unsqueeze(0)
    pos_packed = torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0)
    assert sda._is_trivial_position_ids(pos_ok, 16) is True
    assert sda._is_trivial_position_ids(pos_packed, 16) is False


def test_standard_decoder_selective_gc_and_fp8_coat_planning():
    gib = 2**30
    per_layer = tuple(int(0.85 * gib) for _ in range(12))
    step = StepMemory(
        peak=65 * gib,
        head_phase_peak=65 * gib,
        backward_peak=65 * gib,
        layer_recompute_bytes=int(0.85 * gib),
        layer_input_bytes=int(0.05 * gib),
        reserved_peak=66 * gib,
        non_torch_bytes=1 * gib,
        per_layer_recompute_bytes=per_layer,
    )
    full_layers = frozenset({3, 7, 11})

    # 1. Roomy budget -> 0/12 ckpt in raw BF16, compression stays "off".
    mask_roomy, pred_roomy, comp_roomy, _, scale_roomy = resolve_decoder_gc_and_compression(
        step, 12, 85 * gib, full_attn_layers=full_layers, allow_act_compress=True
    )
    assert not any(mask_roomy)
    assert comp_roomy == "off"
    assert scale_roomy == 1.0
    assert pred_roomy == predict_peak_for_mask(step, mask_roomy, scale=1.0)

    # 2. Tight budget where raw BF16 fits ~5/12 uncheckpointed, FP8 COAT fits ~10/12 -> picks "fp8" & full_attn first.
    mask_fp8, pred_fp8, comp_fp8, budget_fp8, scale_fp8 = resolve_decoder_gc_and_compression(
        step, 12, 78 * gib, full_attn_layers=full_layers, allow_act_compress=True
    )
    assert comp_fp8 == "fp8"
    assert 0.5 < scale_fp8 < 1.0
    assert pred_fp8 == predict_peak_for_mask(step, mask_fp8, scale=scale_fp8)
    assert pred_fp8 <= budget_fp8
    mask_raw_only, _ = resolve_layer_mask(step, 12, budget_fp8, full_attn_layers=full_layers, scale=1.0)
    assert sum(mask_fp8) < sum(mask_raw_only)
    for idx in full_layers:
        assert mask_fp8[idx] is False

    # 3. DynamicCheckpointingControllerCallback drives Step-2 FP8 COAT + Step-3 calibration on standard decoders.
    cfg = _tiny_glimmer_text_config()
    glimmer = MuseGlimmerTextModel(cfg)
    for layer in glimmer.layers:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)

    step4 = StepMemory(
        peak=65 * gib,
        head_phase_peak=65 * gib,
        backward_peak=65 * gib,
        layer_recompute_bytes=int(4.0 * gib),
        layer_input_bytes=int(0.1 * gib),
        reserved_peak=66 * gib,
        non_torch_bytes=1 * gib,
        per_layer_recompute_bytes=(int(4.0 * gib),) * 4,
    )
    alloc_now = [int(69.5 * gib)]
    res_now = [int(70.5 * gib)]
    reader = MemoryReader(
        allocated=lambda: alloc_now[0],
        peak=lambda: alloc_now[0],
        reserved_peak=lambda: res_now[0],
        reset_peak=lambda: None,
        non_torch=lambda: int(1 * gib),
    )
    cb = DynamicCheckpointingControllerCallback(
        num_layers=4, layer_passes_tuple=(1, 1, 1, 1), total_device_bytes=78 * gib, reader=reader
    )
    cb.on_step_begin(SimpleNamespace(), SimpleNamespace(global_step=1), SimpleNamespace(), model=glimmer)
    assert getattr(glimmer, "_halo_has_dynamic_ckpt_callback", False) is True

    cb._steps_begun = MEASURE_STEP
    cb._probe = SimpleNamespace(close=lambda: step4)
    cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=2), SimpleNamespace(), model=glimmer)
    assert getattr(glimmer, "_halo_decoder_act_compress_fp8", False) is True
    assert getattr(glimmer, "_halo_act_compress_override", None) is None
    assert glimmer.layers[3].gradient_checkpointing is False  # full_attention layer prioritized first
    assert sum(cb._mask) > 0

    # Step 3 actual alloc is lower than predicted -> Step 3 calibration relaxes even more layers!
    cb._steps_begun = MEASURE_STEP + 1
    alloc_now[0] = int(66.5 * gib)
    res_now[0] = int(67.5 * gib)
    old_ckpt = sum(cb._mask)
    cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=3), SimpleNamespace(), model=glimmer)
    assert sum(cb._mask) < old_ckpt


def test_sm120_dense_adapter_mxfp8_mode_fallback_and_no_quack_overlap(monkeypatch):
    monkeypatch.delenv("HALO_DENSE_MXFP8", raising=False)
    monkeypatch.delenv("HALO_DENSE_MXFP8_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_DENSE_NVFP4_PROJ", raising=False)
    monkeypatch.delenv("HALO_DENSE_NVFP4_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_DENSE_NVFP4_BWD_MIN_TOKENS", raising=False)

    assert sda._resolve_adapter_pair_mode(4096, 4096, 4096, exact_fwd=True) == "bf16_fwd_nvfp4_bwd"
    assert sda._resolve_adapter_pair_mode(4096, 4096, 4096, exact_fwd=False) == "mxfp8_fwd_nvfp4_bwd"
    assert sda._resolve_adapter_pair_mode(2048, 4096, 4096, exact_fwd=False) == "mxfp8_fwd_nvfp4_bwd"
    monkeypatch.setenv("HALO_DENSE_MXFP8_MIN_TOKENS", "4096")
    assert sda._resolve_adapter_pair_mode(2048, 4096, 4096, exact_fwd=False) == "bf16_fwd_nvfp4_bwd"

    # When HALO_DENSE_OFFLOAD_FROZEN_BF16=0 and mxfp8_fwd_nvfp4_bwd exceeds MXFP8 headroom, fall back to bf16_fwd_nvfp4_bwd.
    calls: list[tuple[str, int]] = []
    sentinel_pair = SimpleNamespace(
        mode="bf16_fwd_nvfp4_bwd",
        fwd_fmt="bf16",
        bwd_fmt="nvfp4",
        n_out=4096,
        k_in=4096,
        op_w_fwd=None,
        op_wt_bwd=object(),
    )

    def _fake_get_pair(w, *, mode, min_free_vram_bytes):
        calls.append((mode, min_free_vram_bytes))
        return sentinel_pair if mode == "bf16_fwd_nvfp4_bwd" else None

    monkeypatch.setattr(sda, "get_dense_lowp_weight_pair", _fake_get_pair)
    fake_w = SimpleNamespace(
        is_cuda=True, dtype=torch.bfloat16, requires_grad=False, shape=(4096, 4096), dim=lambda: 2
    )
    monkeypatch.setenv("HALO_DENSE_OFFLOAD_FROZEN_BF16", "0")
    pair = sda._get_adapter_pair(fake_w, 4096, exact_fwd=False)
    assert pair is sentinel_pair
    expected_fwd_min_free = (
        sda._DENSE_ADAPTER_MXFP8_FWD_BASE_FREE_BYTES + 4096 * sda._DENSE_ADAPTER_MXFP8_FWD_BYTES_PER_TOKEN
    )
    assert calls == [
        ("mxfp8_fwd_nvfp4_bwd", expected_fwd_min_free),
        ("bf16_fwd_nvfp4_bwd", sda._DENSE_ADAPTER_MIN_FREE_VRAM_BYTES),
    ]

    # When HALO_DENSE_OFFLOAD_FROZEN_BF16=1 (default), mxfp8_fwd_nvfp4_bwd uses _DENSE_ADAPTER_MIN_FREE_VRAM_BYTES
    # and _get_adapter_pair resolves offloaded CPU shadows from _offloaded_pair_cache.
    calls.clear()
    monkeypatch.setenv("HALO_DENSE_OFFLOAD_FROZEN_BF16", "1")
    pair2 = sda._get_adapter_pair(fake_w, 4096, exact_fwd=False)
    assert pair2 is sentinel_pair
    assert calls == [
        ("mxfp8_fwd_nvfp4_bwd", sda._DENSE_ADAPTER_MIN_FREE_VRAM_BYTES),
        ("bf16_fwd_nvfp4_bwd", sda._DENSE_ADAPTER_MIN_FREE_VRAM_BYTES),
    ]
    cpu_shadow = torch.zeros(4096, 4096, dtype=torch.bfloat16)
    offloaded_pair = SimpleNamespace(
        mode="mxfp8_fwd_nvfp4_bwd",
        fwd_fmt="mxfp8",
        bwd_fmt="nvfp4",
        n_out=4096,
        k_in=4096,
        op_w_fwd=object(),
        op_wt_bwd=object(),
    )
    sda._register_offloaded_pair(cpu_shadow, offloaded_pair)
    assert sda._get_adapter_pair(cpu_shadow, 4096, exact_fwd=False) is offloaded_pair
    assert sda._get_adapter_pair(cpu_shadow, 4096, exact_fwd=True) is None
    del cpu_shadow
    monkeypatch.delenv("HALO_DENSE_OFFLOAD_FROZEN_BF16", raising=False)

    # Guardrail (#975): never invoke aux stream overlap against persistent quack NVFP4/MXFP8 backward GEMM.
    aux_calls: list[int] = []
    sda.set_aux_stream_provider(lambda dev, m: aux_calls.append(m) or object())
    try:
        x = torch.randn(4, 256, dtype=torch.float32, requires_grad=True)
        w = torch.randn(256, 256, dtype=torch.float32)
        a = torch.randn(4, 256, dtype=torch.float32, requires_grad=True)
        b = torch.randn(256, 4, dtype=torch.float32, requires_grad=True)
        # Simulate CPU tensor with fake pair.bwd_fmt='nvfp4' check via inspect/source + direct CPU smoke.
        y = sda._DenseLoRALinearFn.apply(x, w, a, b, 1.0, True)
        y.sum().backward()
        assert aux_calls == []
    finally:
        sda.set_aux_stream_provider(None)
    assert "use_persistent_lowp_bwd" in inspect.getsource(sda._DenseLoRALinearFn.backward)
    assert "use_persistent_lowp_bwd" in inspect.getsource(sda._PackedDenseLoRALinearFn.backward)


def test_sm120_dense_adapter_compacted_softcap_ce_glimmer_and_qwen3(monkeypatch):
    monkeypatch.delenv("HALO_DENSE_EXACT_FWD", raising=False)
    monkeypatch.delenv("HALO_COMPACTED_FP32_CE", raising=False)

    mm_cfg = MuseGlimmerConfig(
        text_config=_tiny_glimmer_text_config().to_dict(),
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "depth": 1,
            "num_heads": 2,
            "patch_size": 14,
            "in_channels": 3,
        },
        out_hidden_size=64,
        projector_hidden_size=64,
    )
    mm_cfg.text_config.final_logit_softcapping = 20.0
    mm_cfg.text_config.output_multiplier = 0.5
    lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none")
    glimmer_mm = get_peft_model(MuseGlimmerForConditionalGeneration(mm_cfg).to(torch.bfloat16), lora_cfg)
    sda.install_sm120_dense_lora_adapters(glimmer_mm, require_sm120=False)

    base_mm = glimmer_mm.base_model.model
    assert getattr(base_mm.forward, "_halo_compacted_fp32_ce", False) is True

    torch.manual_seed(3)
    input_ids = torch.randint(0, 256, (2, 12))
    labels = input_ids.clone()
    labels[:, :4] = -100

    # Reference upstream logits path (skip_logits=False) vs compacted chunked softcap CE (skip_logits=True).
    out_ref = glimmer_mm(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=False)
    out_cmp = glimmer_mm(
        input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True, return_token_accuracy=True
    )
    assert out_ref.logits is not None
    assert out_cmp.logits is None
    assert torch.allclose(out_cmp.loss.float(), out_ref.loss.float(), atol=1e-2, rtol=1e-2)
    assert getattr(out_cmp, "token_accuracy", None) is not None

    # Verify HALO_DENSE_EXACT_FWD=0 overrides exact_fwd=True cleanly.
    recorded_exact: list[bool] = []
    orig_wrap = sda._wrap_dense_lora_linear

    def _spy_wrap(mod, *, exact_fwd):
        recorded_exact.append(exact_fwd)
        return orig_wrap(mod, exact_fwd=exact_fwd)

    monkeypatch.setattr(sda, "_wrap_dense_lora_linear", _spy_wrap)
    monkeypatch.setenv("HALO_DENSE_EXACT_FWD", "0")
    qwen = get_peft_model(Qwen3ForCausalLM(_tiny_qwen3_config()).to(torch.bfloat16), lora_cfg)
    sda.install_sm120_dense_lora_adapters(qwen, exact_fwd=True, require_sm120=False)
    assert recorded_exact and all(flag is False for flag in recorded_exact)

    # Compacted CE falls back cleanly when output_router_logits=True (kwarg or config) or output_multiplier!=1 with bias.
    calls_upstream: list[tuple[bool, float | None]] = []

    class _FakeMoECausalLM(torch.nn.Module):
        def __init__(
            self, *, cfg_router_logits: bool = False, bias: bool = False, output_multiplier: float | None = None
        ):
            super().__init__()
            self.config = SimpleNamespace(output_router_logits=cfg_router_logits, output_multiplier=output_multiplier)
            self.model = torch.nn.Linear(64, 64, bias=False)
            self.lm_head = torch.nn.Linear(64, 128, bias=bias)

        def forward(self, input_ids=None, labels=None, **kwargs):
            calls_upstream.append((bool(kwargs.get("output_router_logits", False)), self.config.output_multiplier))
            return {"loss": torch.tensor(0.0), "logits": torch.zeros(1, 2, 128)}

    m_router_kw = _FakeMoECausalLM()
    assert sda._wrap_causal_lm_compacted_ce(m_router_kw) is True
    out_kw = m_router_kw(
        input_ids=torch.zeros(1, 2, dtype=torch.long),
        labels=torch.zeros(1, 2, dtype=torch.long),
        skip_logits=True,
        output_router_logits=True,
    )
    assert out_kw["logits"] is not None

    m_router_cfg = _FakeMoECausalLM(cfg_router_logits=True)
    assert sda._wrap_causal_lm_compacted_ce(m_router_cfg) is True
    out_cfg = m_router_cfg(
        input_ids=torch.zeros(1, 2, dtype=torch.long), labels=torch.zeros(1, 2, dtype=torch.long), skip_logits=True
    )
    assert out_cfg["logits"] is not None

    m_mult_bias = _FakeMoECausalLM(bias=True, output_multiplier=0.5)
    assert sda._wrap_causal_lm_compacted_ce(m_mult_bias) is True
    out_mb = m_mult_bias(
        input_ids=torch.zeros(1, 2, dtype=torch.long), labels=torch.zeros(1, 2, dtype=torch.long), skip_logits=True
    )
    assert out_mb["logits"] is not None
    assert len(calls_upstream) == 3

    # Verify _ensure_base_on_device evicts _offloaded_pair_cache when restoring offloaded weights.
    lin = torch.nn.Linear(128, 128, bias=False)
    sda._register_offloaded_pair(lin.weight, SimpleNamespace(mode="mxfp8_fwd_nvfp4_bwd"))
    assert id(lin.weight) in sda._offloaded_pair_cache
    moved_devices: list[torch.device] = []
    orig_to = torch.Tensor.to

    def _spy_to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device):
            moved_devices.append(args[0])
            return self.clone()
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _spy_to)
    sda._ensure_base_on_device(lin, torch.device("cuda", 0))
    assert moved_devices == [torch.device("cuda", 0)]
    assert id(lin.weight) not in sda._offloaded_pair_cache


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
