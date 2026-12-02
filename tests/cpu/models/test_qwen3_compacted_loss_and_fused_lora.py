#!/usr/bin/env python
"""CPU parity and CUDA GPU-0 microbenchmark tests for WS10 cross-model Qwen3 / opt-hf optimizations:
compacted chunked linear cross-entropy, fused PEFT LoRA linear fast path, Qwen3 native RMSNorm + default FLCE,
and SM120 workstation Blackwell cuDNN SDPA selection."""

from __future__ import annotations

import importlib.util
import sys
import time
import types
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers import Gemma2Config, GptOssConfig, Qwen3Config, Qwen3ForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

# On CPU-only hosts without liger_kernel installed, register minimal stand-in modules before importing
# halo.model_loading.liger.*; inside the Halo Docker image the real liger_kernel package is used.
if importlib.util.find_spec("liger_kernel") is None:

    @dataclass
    class _ShimCrossEntropyOutput:
        loss: torch.Tensor
        predicted_tokens: torch.Tensor | None = None

    @dataclass
    class _ShimMoeOutput:
        loss: torch.Tensor | None = None
        aux_loss: torch.Tensor | None = None
        token_accuracy: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        cache: object = None
        hidden_states: object = None
        attentions: object = None
        router_logits: object = None

    def _shim_liger_flce(*args, **kwargs):
        raise RuntimeError("liger_fused_linear_cross_entropy requires CUDA and liger_kernel")

    _liger_root = types.ModuleType("liger_kernel")
    _liger_tf = types.ModuleType("liger_kernel.transformers")
    _liger_tf.LigerCrossEntropyLoss = object
    _liger_func = types.ModuleType("liger_kernel.transformers.functional")
    _liger_func.CrossEntropyOutput = _ShimCrossEntropyOutput
    _liger_func.liger_fused_linear_cross_entropy = _shim_liger_flce
    _liger_model = types.ModuleType("liger_kernel.transformers.model")
    _liger_loss = types.ModuleType("liger_kernel.transformers.model.loss_utils")
    _liger_loss.LigerForCausalLMLoss = _shim_liger_flce
    _liger_loss.unpack_cross_entropy_result = lambda result: (result, None, None, None)
    _liger_out = types.ModuleType("liger_kernel.transformers.model.output_classes")
    _liger_out.LigerMoeCausalLMOutputWithPast = _ShimMoeOutput

    for _name, _mod in (
        ("liger_kernel", _liger_root),
        ("liger_kernel.transformers", _liger_tf),
        ("liger_kernel.transformers.functional", _liger_func),
        ("liger_kernel.transformers.model", _liger_model),
        ("liger_kernel.transformers.model.loss_utils", _liger_loss),
        ("liger_kernel.transformers.model.output_classes", _liger_out),
    ):
        sys.modules.setdefault(_name, _mod)

from halo import hardware
from halo.kernels.fused_lora import _can_use_fused_lora, fused_lora_linear, patch_peft_lora_linear
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.compacted_loss import (
    COMPACTED_LOGIT_CHUNK_BYTES,
    compacted_fused_causal_lm_loss,
    resolve_compacted_chunk_rows,
)
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.models.attention.selection import workstation_blackwell_prefers_sdpa
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform

_TINY_QWEN3_KWARGS = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 192,
}


def _tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(Qwen3Config(**_TINY_QWEN3_KWARGS))


def _masked_labels(batch: int, seq: int, vocab: int, ignore_frac: float, seed: int = 7) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, vocab, (batch, seq), generator=gen)
    if ignore_frac > 0.0:
        mask = torch.rand((batch, seq), generator=gen) < ignore_frac
        labels[mask] = LABEL_IGNORE_INDEX
        # Guarantee at least one supervised shifted position unless ignore_frac >= 1.0.
        if ignore_frac < 1.0:
            labels[0, -1] = 1
    return labels


# ---------------------------------------------------------------------------
# Compacted chunked causal-LM loss parity
# ---------------------------------------------------------------------------


def test_resolve_compacted_chunk_rows_scales_with_vocab_and_aligns():
    rows_qwen3 = resolve_compacted_chunk_rows(151_936, torch.bfloat16)
    rows_large = resolve_compacted_chunk_rows(262_144, torch.bfloat16)
    rows_small = resolve_compacted_chunk_rows(32_000, torch.bfloat16)
    assert rows_qwen3 % 128 == 0 and 1024 <= rows_qwen3 <= 2048
    assert rows_qwen3 * 151_936 * 2 <= COMPACTED_LOGIT_CHUNK_BYTES
    assert rows_large == 1024
    assert rows_small == 4096


@pytest.mark.parametrize("ignore_frac", [0.0, 0.5, 0.85])
@pytest.mark.parametrize("chunk_rows", [1024, 7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("frozen_head", [False, True])
def test_compacted_loss_matches_for_causal_lm_loss(ignore_frac, chunk_rows, dtype, frozen_head):
    torch.manual_seed(0)
    batch, seq, hidden_dim, vocab = 2, 25, 32, 97
    head_ref = nn.Linear(hidden_dim, vocab, bias=False).to(dtype)
    head_opt = nn.Linear(hidden_dim, vocab, bias=False).to(dtype)
    with torch.no_grad():
        head_opt.weight.copy_(head_ref.weight)
    head_ref.weight.requires_grad_(not frozen_head)
    head_opt.weight.requires_grad_(not frozen_head)

    hidden_base = torch.randn(batch, seq, hidden_dim, dtype=dtype)
    h_ref = hidden_base.clone().requires_grad_(True)
    h_opt = hidden_base.clone().requires_grad_(True)
    labels = _masked_labels(batch, seq, vocab, ignore_frac)

    logits_ref = head_ref(h_ref)
    loss_ref = ForCausalLMLoss(logits_ref, labels, vocab_size=vocab)
    loss_ref.backward()

    model_stub = types.SimpleNamespace(lm_head=head_opt)
    loss_opt, acc_opt = compacted_fused_causal_lm_loss(
        model_stub,
        IDENTITY_HEAD_TRANSFORM,
        h_opt,
        labels,
        None,
        {"return_token_accuracy": True},
        chunk_rows=chunk_rows,
    )
    loss_opt.backward()

    with torch.no_grad():
        shift_logits = logits_ref[:, :-1, :].detach()
        shift_labels = labels[:, 1:]
        valid = shift_labels != LABEL_IGNORE_INDEX
        expected_acc = ((shift_logits.argmax(dim=-1) == shift_labels) & valid).float().sum() / valid.sum()

    tol = {"rtol": 1e-5, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(loss_opt, loss_ref, **tol)
    torch.testing.assert_close(acc_opt, expected_acc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, **tol)
    if frozen_head:
        assert head_opt.weight.grad is None
        assert head_ref.weight.grad is None
    else:
        torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, **tol)


def test_compacted_loss_multichunk_bf16_weight_bias_grads_match_single_shot():
    """Multi-chunk bf16 rows must accumulate dW/dbias in fp32 so they stay close to a single-shot
    full-size linear backward instead of drifting from per-chunk bf16 rounding.

    Measured at this shape (chunk_rows=5): bf16-accumulating dW err ~5.3e-5 / dbias err ~4.8e-4;
    fp32-accumulating dW err ~1.5e-5 / dbias err ~7.6e-6. Thresholds sit between the two."""
    batch, seq, hidden_dim, vocab = 4, 1024, 256, 2048
    chunk_rows = 5  # hundreds of chunks over the row count

    def run(chunk_rows_arg: int):
        torch.manual_seed(11)
        head = nn.Linear(hidden_dim, vocab, bias=True).to(torch.bfloat16)
        torch.manual_seed(12)
        hidden = torch.randn(batch, seq, hidden_dim, dtype=torch.bfloat16).requires_grad_(True)
        labels = _masked_labels(batch, seq, vocab, 0.0)
        model_stub = types.SimpleNamespace(lm_head=head)
        loss, _ = compacted_fused_causal_lm_loss(
            model_stub,
            IDENTITY_HEAD_TRANSFORM,
            hidden,
            labels,
            None,
            {"return_token_accuracy": False},
            chunk_rows=chunk_rows_arg,
        )
        loss.backward()
        return head.weight.grad.float(), head.bias.grad.float()

    # Single-shot reference: one chunk covering every active token (no accumulation rounding).
    dw_single, db_single = run(10_000_000)
    dw_multi, db_multi = run(chunk_rows)

    assert (dw_multi - dw_single).abs().max().item() < 3e-5
    assert (db_multi - db_single).abs().max().item() < 5e-5


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("use_token_scaling", [False, True])
@pytest.mark.parametrize("num_items_in_batch", [None, 40, torch.tensor(40)])
def test_compacted_loss_handles_bias_dft_and_num_items_in_batch(use_bias, use_token_scaling, num_items_in_batch):
    torch.manual_seed(3)
    batch, seq, hidden_dim, vocab = 2, 19, 24, 64
    head_ref = nn.Linear(hidden_dim, vocab, bias=use_bias)
    head_opt = nn.Linear(hidden_dim, vocab, bias=use_bias)
    head_opt.load_state_dict(head_ref.state_dict())

    h_base = torch.randn(batch, seq, hidden_dim)
    h_ref = h_base.clone().requires_grad_(True)
    h_opt = h_base.clone().requires_grad_(True)
    labels = _masked_labels(batch, seq, vocab, 0.55)

    logits_ref = head_ref(h_ref)[:, :-1, :].reshape(-1, vocab).float()
    targets_ref = labels[:, 1:].reshape(-1)
    if use_token_scaling:
        per_tok = F.cross_entropy(logits_ref, targets_ref, ignore_index=LABEL_IGNORE_INDEX, reduction="none")
        valid = targets_ref != LABEL_IGNORE_INDEX
        loss_sum = (per_tok[valid] * torch.exp(-per_tok[valid].detach())).sum()
        denom = valid.sum() if num_items_in_batch is None else num_items_in_batch
        loss_ref = loss_sum / denom
    else:
        loss_ref = ForCausalLMLoss(head_ref(h_ref), labels, vocab_size=vocab, num_items_in_batch=num_items_in_batch)
    loss_ref.backward()

    loss_opt, _ = compacted_fused_causal_lm_loss(
        types.SimpleNamespace(lm_head=head_opt),
        IDENTITY_HEAD_TRANSFORM,
        h_opt,
        labels,
        None,
        {"num_items_in_batch": num_items_in_batch, "use_token_scaling": use_token_scaling},
        chunk_rows=5,
    )
    loss_opt.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, rtol=1e-5, atol=1e-5)
    if use_bias:
        torch.testing.assert_close(head_opt.bias.grad, head_ref.bias.grad, rtol=1e-5, atol=1e-5)


def test_compacted_loss_handles_shift_labels_prefix_offset_and_head_transform():
    torch.manual_seed(5)
    batch, prefix, seq, hidden_dim, vocab = 2, 4, 12, 24, 64
    transform = HeadTransform(hidden_scale=0.5, logit_scale=0.25)
    head_ref = nn.Linear(hidden_dim, vocab, bias=False)
    head_opt = nn.Linear(hidden_dim, vocab, bias=False)
    head_opt.load_state_dict(head_ref.state_dict())

    h_base = torch.randn(batch, prefix + seq, hidden_dim)
    h_ref = h_base.clone().requires_grad_(True)
    h_opt = h_base.clone().requires_grad_(True)
    shift_labels = _masked_labels(batch, seq, vocab, 0.4)

    logits_ref = transform.project(head_ref, h_ref[:, prefix:, :])
    loss_ref = ForCausalLMLoss(logits_ref, None, vocab_size=vocab, shift_labels=shift_labels)
    loss_ref.backward()

    loss_opt, _ = compacted_fused_causal_lm_loss(
        types.SimpleNamespace(lm_head=head_opt),
        transform,
        h_opt,
        None,
        shift_labels,
        {},
        chunk_rows=6,
    )
    loss_opt.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, rtol=1e-5, atol=1e-5)


def test_compacted_loss_all_ignored_returns_graph_connected_zero_without_nan():
    torch.manual_seed(9)
    head = nn.Linear(16, 48, bias=True)
    h = torch.randn(2, 10, 16, requires_grad=True)
    labels = torch.full((2, 10), LABEL_IGNORE_INDEX, dtype=torch.long)

    loss, acc = compacted_fused_causal_lm_loss(
        types.SimpleNamespace(lm_head=head),
        IDENTITY_HEAD_TRANSFORM,
        h,
        labels,
        None,
        {"return_token_accuracy": True},
    )
    assert loss.dtype == torch.float32 and loss.item() == 0.0 and torch.isfinite(loss)
    assert acc is not None and acc.item() == 0.0 and torch.isfinite(acc)
    loss.backward()
    assert h.grad is not None and torch.equal(h.grad, torch.zeros_like(h))
    assert head.weight.grad is not None and torch.equal(head.weight.grad, torch.zeros_like(head.weight))


def test_compacted_loss_falls_back_cleanly_for_peft_adapted_lm_head():
    torch.manual_seed(11)
    model_ref = _tiny_qwen3(11)
    model_opt = _tiny_qwen3(11)
    lcfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["lm_head"])
    peft_ref = get_peft_model(model_ref, lcfg)
    peft_opt = get_peft_model(model_opt, lcfg)
    peft_opt.load_state_dict(peft_ref.state_dict())

    head_ref = peft_ref.base_model.model.lm_head
    head_opt = peft_opt.base_model.model.lm_head
    h_base = torch.randn(2, 14, _TINY_QWEN3_KWARGS["hidden_size"])
    h_ref = h_base.clone().requires_grad_(True)
    h_opt = h_base.clone().requires_grad_(True)
    labels = _masked_labels(2, 14, _TINY_QWEN3_KWARGS["vocab_size"], 0.5)

    loss_ref = ForCausalLMLoss(head_ref(h_ref), labels, vocab_size=_TINY_QWEN3_KWARGS["vocab_size"])
    loss_ref.backward()

    loss_opt, _ = compacted_fused_causal_lm_loss(
        peft_opt.base_model.model,
        IDENTITY_HEAD_TRANSFORM,
        h_opt,
        labels,
        None,
        {"return_token_accuracy": True},
        chunk_rows=4,
    )
    loss_opt.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    for name, p_ref in head_ref.named_parameters():
        if p_ref.requires_grad:
            p_opt = dict(head_opt.named_parameters())[name]
            torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=1e-5, atol=1e-5)


def test_qwen3_end_to_end_compacted_lce_forward_matches_stock_qwen3():
    model_ref = _tiny_qwen3(17).train()
    model_opt = _tiny_qwen3(17).train()
    model_opt.forward = types.MethodType(build_lce_forward(), model_opt)

    input_ids = torch.randint(0, _TINY_QWEN3_KWARGS["vocab_size"], (2, 16))
    labels = input_ids.clone()
    labels[:, :7] = LABEL_IGNORE_INDEX

    out_ref = model_ref(input_ids=input_ids, labels=labels)
    out_ref.loss.backward()

    out_opt = model_opt(input_ids=input_ids, labels=labels, skip_logits=True, return_token_accuracy=True)
    out_opt.loss.backward()

    assert out_opt.logits is None
    assert out_opt.token_accuracy is not None
    torch.testing.assert_close(out_opt.loss, out_ref.loss, rtol=1e-5, atol=1e-5)
    for (name, p_ref), (_, p_opt) in zip(model_ref.named_parameters(), model_opt.named_parameters(), strict=True):
        torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=1e-4, atol=1e-4, msg=f"grad mismatch on {name}")


def test_qwen3_liger_family_spec_declares_native_norm_and_default_flce():
    spec = next((s for s in LIGER_FAMILY_SPECS if "qwen3" in s.model_types), None)
    assert spec is not None
    assert spec.rms_norm == ("Qwen3RMSNorm",)
    assert spec.rms_norm_kernel == "native"
    assert spec.rms_norm_casting_mode == "llama"
    assert spec.causal_lm == ("Qwen3ForCausalLM",)
    assert spec.flce_default is True
    assert spec.delegates_to_upstream is True
    assert set(spec.upstream_off) == {"rms_norm", "fused_linear_cross_entropy"}

    # Verify native llama-mode F.rms_norm matches eager Qwen3RMSNorm forward + backward.
    torch.manual_seed(0)
    eager = Qwen3RMSNorm(64, eps=1e-6).to(torch.bfloat16)
    with torch.no_grad():
        eager.weight.normal_(1.0, 0.2)
    x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
    x_eager = x.clone().requires_grad_(True)
    x_native = x.clone().requires_grad_(True)
    w_native = eager.weight.detach().clone().requires_grad_(True)
    grad = torch.randn_like(x)

    y_eager = eager(x_eager)
    y_eager.backward(grad)
    y_native = w_native * F.rms_norm(x_native, (64,), None, 1e-6)
    y_native.backward(grad)

    torch.testing.assert_close(y_native, y_eager, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_native.grad, x_eager.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w_native.grad, eager.weight.grad, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# Fused PEFT LoRA linear parity and guard tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("adapter_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_autocast", [False, True])
@pytest.mark.parametrize("base_bias", [False, True])
@pytest.mark.parametrize("lora_bias", [False, True])
def test_fused_lora_linear_matches_stock_peft(base_dtype, adapter_dtype, use_autocast, base_bias, lora_bias):
    if base_dtype == torch.float32 and adapter_dtype == torch.bfloat16 and not use_autocast:
        pytest.skip("unusual fp32 base + bf16 adapter without autocast")
    torch.manual_seed(42)
    in_dim, out_dim, rank = 32, 48, 8
    scaling = 2.0

    base_ref = nn.Linear(in_dim, out_dim, bias=base_bias).to(base_dtype)
    base_opt = nn.Linear(in_dim, out_dim, bias=base_bias).to(base_dtype)
    base_opt.load_state_dict(base_ref.state_dict())
    base_ref.weight.requires_grad_(False)
    base_opt.weight.requires_grad_(False)
    if base_bias:
        base_ref.bias.requires_grad_(False)
        base_opt.bias.requires_grad_(False)

    lora_a_ref = nn.Linear(in_dim, rank, bias=False).to(adapter_dtype)
    lora_b_ref = nn.Linear(rank, out_dim, bias=lora_bias).to(adapter_dtype)
    with torch.no_grad():
        lora_b_ref.weight.normal_(0.0, 0.1)
        if lora_bias:
            lora_b_ref.bias.normal_(0.0, 0.1)

    lora_a_opt = nn.Linear(in_dim, rank, bias=False).to(adapter_dtype)
    lora_b_opt = nn.Linear(rank, out_dim, bias=lora_bias).to(adapter_dtype)
    lora_a_opt.load_state_dict(lora_a_ref.state_dict())
    lora_b_opt.load_state_dict(lora_b_ref.state_dict())

    x_init = torch.randn(2, 11, in_dim, dtype=base_dtype)
    x_ref = x_init.clone().requires_grad_(True)
    x_opt = x_init.clone().requires_grad_(True)
    grad_out = torch.randn(2, 11, out_dim, dtype=base_dtype)

    ctx = torch.autocast("cpu", dtype=torch.bfloat16) if use_autocast else torch.enable_grad()
    with ctx:
        base_out = base_ref(x_ref)
        x_cast = x_ref if x_ref.dtype == lora_a_ref.weight.dtype else x_ref.to(lora_a_ref.weight.dtype)
        y_ref = (base_out + lora_b_ref(lora_a_ref(x_cast)) * scaling).to(base_out.dtype)
        y_opt = fused_lora_linear(
            x_opt,
            base_opt.weight,
            base_opt.bias,
            lora_a_opt.weight,
            lora_b_opt.weight,
            lora_b_opt.bias,
            scaling,
        )

    y_ref.backward(grad_out.to(y_ref.dtype))
    y_opt.backward(grad_out.to(y_opt.dtype))

    assert y_opt.dtype == y_ref.dtype
    tol = (
        {"rtol": 1e-5, "atol": 1e-5}
        if (base_dtype == torch.float32 and adapter_dtype == torch.float32 and not use_autocast)
        else {"rtol": 2e-2, "atol": 2e-2}
    )
    torch.testing.assert_close(y_opt, y_ref, **tol)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, **tol)
    torch.testing.assert_close(lora_a_opt.weight.grad, lora_a_ref.weight.grad, **tol)
    torch.testing.assert_close(lora_b_opt.weight.grad, lora_b_ref.weight.grad, **tol)
    if lora_bias:
        torch.testing.assert_close(lora_b_opt.bias.grad, lora_b_ref.bias.grad, **tol)


def test_patch_peft_lora_linear_guards_non_vanilla_and_matches_end_to_end():
    orig_forward = PeftLoraLinear.forward
    try:
        model_ref = _tiny_qwen3(23).to(torch.bfloat16)
        model_opt = _tiny_qwen3(23).to(torch.bfloat16)
        lcfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_ref = get_peft_model(model_ref, lcfg).to(torch.bfloat16)
        peft_opt = get_peft_model(model_opt, lcfg).to(torch.bfloat16)
        with torch.no_grad():
            for name, p in peft_ref.named_parameters():
                if "lora_B" in name:
                    p.normal_(0.0, 0.05)
        peft_opt.load_state_dict(peft_ref.state_dict())

        input_ids = torch.randint(0, _TINY_QWEN3_KWARGS["vocab_size"], (2, 12))
        labels = input_ids.clone()
        labels[:, :4] = LABEL_IGNORE_INDEX

        # Run stock PEFT reference before patching.
        out_ref = peft_ref(input_ids=input_ids, labels=labels)
        out_ref.loss.backward()

        # Patch PEFT LoRA Linear (idempotent).
        patch_peft_lora_linear()
        patch_peft_lora_linear()

        q_layer = peft_opt.base_model.model.model.layers[0].self_attn.q_proj
        x_probe = torch.randn(2, 12, _TINY_QWEN3_KWARGS["hidden_size"], dtype=torch.bfloat16)
        assert _can_use_fused_lora(q_layer, x_probe, (), {}) is True

        # Non-vanilla guards must return False so stock PEFT executes.
        q_layer.lora_dropout["default"] = nn.Dropout(0.1)
        assert _can_use_fused_lora(q_layer, x_probe, (), {}) is False
        q_layer.eval()
        assert _can_use_fused_lora(q_layer, x_probe, (), {}) is True
        q_layer.train()
        q_layer.lora_dropout["default"] = nn.Identity()

        hook = q_layer.lora_A["default"].register_forward_hook(lambda *a: None)
        assert _can_use_fused_lora(q_layer, x_probe, (), {}) is False
        hook.remove()
        assert _can_use_fused_lora(q_layer, x_probe, (), {}) is True

        assert _can_use_fused_lora(q_layer, x_probe, (), {"adapter_names": ["default"]}) is False

        # End-to-end forward + backward parity on patched Qwen3 LoRA model.
        out_opt = peft_opt(input_ids=input_ids, labels=labels)
        out_opt.loss.backward()

        torch.testing.assert_close(out_opt.loss, out_ref.loss, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(out_opt.logits, out_ref.logits, rtol=2e-2, atol=2e-2)
        for name, p_ref in peft_ref.named_parameters():
            if p_ref.requires_grad:
                p_opt = dict(peft_opt.named_parameters())[name]
                torch.testing.assert_close(p_opt.grad, p_ref.grad, rtol=5e-2, atol=5e-2, msg=f"grad mismatch: {name}")
    finally:
        PeftLoraLinear.forward = orig_forward


# ---------------------------------------------------------------------------
# SM120 workstation Blackwell hardware predicate & SDPA selection tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("capability", "is_datacenter_bw", "is_workstation_bw"),
    [
        ((8, 0), False, False),
        ((9, 0), False, False),
        ((10, 0), True, False),
        ((10, 3), True, False),
        ((11, 0), True, False),
        ((12, 0), False, True),
        ((12, 1), False, True),
    ],
)
def test_hardware_classifies_sm120_workstation_blackwell(capability, is_datacenter_bw, is_workstation_bw):
    with (
        patch.object(hardware.torch.cuda, "is_available", lambda: True),
        patch.object(hardware.torch.cuda, "get_device_capability", lambda *a, **k: capability),
    ):
        assert hardware.is_blackwell_gpu() is is_datacenter_bw
        assert hardware.is_workstation_blackwell_gpu() is is_workstation_bw


def test_workstation_blackwell_sdpa_eligibility():
    """Single-document head_dim<=128 checkpoints without softcap/sliding/sinks take SDPA on SM120."""
    qwen3_128 = Qwen3Config(
        hidden_size=2560, num_attention_heads=20, num_key_value_heads=4, head_dim=128, num_hidden_layers=2
    )
    qwen3_256 = Qwen3Config(
        hidden_size=2560, num_attention_heads=10, num_key_value_heads=2, head_dim=256, num_hidden_layers=2
    )
    gemma2_softcap = Gemma2Config(
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_hidden_layers=2,
        attn_logit_softcapping=50.0,
    )
    gpt_oss = GptOssConfig(
        hidden_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=64, num_hidden_layers=2
    )

    assert workstation_blackwell_prefers_sdpa(qwen3_128) is True
    assert workstation_blackwell_prefers_sdpa(qwen3_256) is False
    assert workstation_blackwell_prefers_sdpa(gemma2_softcap) is False
    assert workstation_blackwell_prefers_sdpa(gpt_oss) is False

    # Inside the Halo Docker image (where triton is installed), also verify default_training_rows_attn_implementation.
    if importlib.util.find_spec("triton") is not None:
        from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415
        from halo.entrypoints import model_setup  # noqa: PLC0415

        with (
            patch.object(hardware.torch.cuda, "is_available", lambda: True),
            patch.object(hardware.torch.cuda, "get_device_capability", lambda *a, **k: (12, 0)),
        ):
            unpinned = ModelArguments(model_name_or_path="Qwen/Qwen3-4B-Instruct-2507")
            pinned_fa2 = ModelArguments(
                model_name_or_path="Qwen/Qwen3-4B-Instruct-2507", attn_implementation="flash_attention_2"
            )
            assert (
                model_setup.default_training_rows_attn_implementation(
                    unpinned,
                    packing=False,
                    padding_free=False,
                    per_device_train_batch_size=1,
                    dtype=torch.bfloat16,
                    checkpoint_config=qwen3_128,
                    context_parallel=False,
                )
                == "sdpa"
            )
            assert (
                model_setup.default_training_rows_attn_implementation(
                    pinned_fa2,
                    packing=False,
                    padding_free=False,
                    per_device_train_batch_size=1,
                    dtype=torch.bfloat16,
                    checkpoint_config=qwen3_128,
                    context_parallel=False,
                )
                == "flash_attention_2"
            )
            assert (
                model_setup.default_training_rows_attn_implementation(
                    unpinned,
                    packing=True,
                    padding_free=False,
                    per_device_train_batch_size=1,
                    dtype=torch.bfloat16,
                    checkpoint_config=qwen3_128,
                    context_parallel=False,
                )
                is None
            )
            assert (
                model_setup.default_training_rows_attn_implementation(
                    unpinned,
                    packing=False,
                    padding_free=False,
                    per_device_train_batch_size=1,
                    dtype=torch.bfloat16,
                    checkpoint_config=qwen3_128,
                    context_parallel=True,
                )
                is None
            )
            assert (
                model_setup.default_training_rows_attn_implementation(
                    unpinned,
                    packing=False,
                    padding_free=False,
                    per_device_train_batch_size=1,
                    dtype=torch.bfloat16,
                    checkpoint_config=qwen3_256,
                    context_parallel=False,
                )
                is None
            )


# ---------------------------------------------------------------------------
# CUDA GPU-0 microbenchmark (skipped on CPU-only hosts)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU 0 microbenchmark requires CUDA")
def test_gpu0_qwen3_compacted_loss_and_fused_lora_microbenchmark():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    seq_len, hidden_dim, vocab_size = 8192, 2560, 151_936

    # 1. Compacted chunked linear CE vs unfused lm_head + fp32 CE on Qwen3-4B 8192x1 (50% masked).
    torch.manual_seed(0)
    head = nn.Linear(hidden_dim, vocab_size, bias=False, device=device, dtype=dtype)
    head.weight.requires_grad_(False)
    h = torch.randn(1, seq_len, hidden_dim, device=device, dtype=dtype)
    labels = torch.randint(0, vocab_size, (1, seq_len), device=device)
    labels[:, : seq_len // 2] = LABEL_IGNORE_INDEX

    def _run_unfused():
        x = h.detach().clone().requires_grad_(True)
        loss = ForCausalLMLoss(head(x), labels, vocab_size=vocab_size)
        loss.backward()
        return loss.detach(), x.grad.detach()

    def _run_compacted():
        x = h.detach().clone().requires_grad_(True)
        loss, _ = compacted_fused_causal_lm_loss(
            types.SimpleNamespace(lm_head=head),
            IDENTITY_HEAD_TRANSFORM,
            x,
            labels,
            None,
            {"return_token_accuracy": True},
        )
        loss.backward()
        return loss.detach(), x.grad.detach()

    loss_ref, gx_ref = _run_unfused()
    loss_opt, gx_opt = _run_compacted()
    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(gx_opt, gx_ref, rtol=2e-2, atol=2e-2)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(5):
        _run_unfused()
    torch.cuda.synchronize()
    unfused_ms = (time.perf_counter() - t0) * 1000.0 / 5
    unfused_peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(5):
        _run_compacted()
    torch.cuda.synchronize()
    compacted_ms = (time.perf_counter() - t0) * 1000.0 / 5
    compacted_peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

    print(
        f"\n[GPU0 Qwen3-4B 8192x1 head] unfused={unfused_ms:.2f} ms ({unfused_peak_gb:.2f} GB) -> "
        f"compacted={compacted_ms:.2f} ms ({compacted_peak_gb:.2f} GB), speedup={unfused_ms / compacted_ms:.2f}x"
    )
    assert compacted_peak_gb < unfused_peak_gb

    # 2. Fused LoRA linear vs stock PEFT LoRA linear on Qwen3-4B gate_proj (8192x2560 -> 9728, r=64).
    out_dim, rank, scaling = 9728, 64, 2.0
    base_w = torch.randn(out_dim, hidden_dim, device=device, dtype=dtype)
    lora_a = torch.randn(rank, hidden_dim, device=device, dtype=dtype) * 0.02
    lora_b = torch.randn(out_dim, rank, device=device, dtype=dtype) * 0.02
    x_in = torch.randn(1, seq_len, hidden_dim, device=device, dtype=dtype)
    g_out = torch.randn(1, seq_len, out_dim, device=device, dtype=dtype)

    def _run_stock_lora():
        x = x_in.detach().clone().requires_grad_(True)
        a = lora_a.detach().clone().requires_grad_(True)
        b = lora_b.detach().clone().requires_grad_(True)
        y = F.linear(x, base_w) + F.linear(F.linear(x, a), b) * scaling
        y.backward(g_out)
        return y.detach(), x.grad, a.grad, b.grad

    def _run_fused_lora():
        x = x_in.detach().clone().requires_grad_(True)
        a = lora_a.detach().clone().requires_grad_(True)
        b = lora_b.detach().clone().requires_grad_(True)
        y = fused_lora_linear(x, base_w, None, a, b, None, scaling)
        y.backward(g_out)
        return y.detach(), x.grad, a.grad, b.grad

    y_ref, dx_ref, da_ref, db_ref = _run_stock_lora()
    y_opt, dx_opt, da_opt, db_opt = _run_fused_lora()
    torch.testing.assert_close(y_opt, y_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dx_opt, dx_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(da_opt, da_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(db_opt, db_ref, rtol=2e-2, atol=2e-2)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _run_stock_lora()
    torch.cuda.synchronize()
    stock_ms = (time.perf_counter() - t0) * 1000.0 / 10

    t0 = time.perf_counter()
    for _ in range(10):
        _run_fused_lora()
    torch.cuda.synchronize()
    fused_ms = (time.perf_counter() - t0) * 1000.0 / 10

    print(
        f"[GPU0 Qwen3-4B 8192x1 LoRA gate_proj r64] stock={stock_ms:.2f} ms -> "
        f"fused={fused_ms:.2f} ms, speedup={stock_ms / fused_ms:.2f}x"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
