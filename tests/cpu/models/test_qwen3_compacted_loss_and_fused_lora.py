#!/usr/bin/env python
"""CPU parity and CUDA GPU-0 microbenchmark tests for cross-model Qwen3 / opt-hf optimizations:
compacted chunked linear cross-entropy, fused PEFT LoRA linear fast path, Qwen3 native RMSNorm + default FLCE,
and SM120 workstation Blackwell cuDNN SDPA selection."""

from __future__ import annotations

import importlib.util
import inspect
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
from halo.env import env_pinned
from halo.kernels import sm120_dense_lowp
from halo.kernels.fused_lora import _can_use_fused_lora, fused_lora_linear
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.zero_sync_ce import zero_sync_ce_scope
from halo.model_loading.liger import compacted_loss as compacted_loss_mod
from halo.model_loading.liger.compacted_loss import (
    COMPACTED_LOGIT_CHUNK_BYTES,
    _checkpointed_chunked_head_ce,
    _fp32_sum_liger_ce_and_grad,
    compacted_fused_causal_lm_loss,
    resolve_compacted_chunk_rows,
)
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.models.attention.selection import workstation_blackwell_prefers_sdpa
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform
from halo.models.peft_adapters import patch_peft_lora_linear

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


def _make_fake_liger_ce_kernels(recorded: list[dict]):
    """Faithful CPU stand-ins for Liger's Triton CE and element-mul kernels.

    Writes per-row fp32 CE into ``loss_ptr`` in ``loss_ptr.dtype`` (so a bf16 ``loss_1d`` regression quantizes to
    multiples of 8.0 around 1655 and immediately fails the precision test) and overwrites ``X_ptr`` in-place with
    ``dLogits`` in ``X_ptr.dtype``."""

    class _FakeKernel:
        def __init__(self, fn):
            self._fn = fn

        def __getitem__(self, grid):
            return lambda *args, **kwargs: self._fn(grid, *args, **kwargs)

    def _run_ce(grid, **kw):
        recorded.append(
            {
                "op": "ce",
                "grid": grid,
                "loss_dtype": kw["loss_ptr"].dtype,
                "logits_dtype": kw["X_ptr"].dtype,
                "reduction": kw["reduction"],
                "has_gradients": kw["HAS_GRADIENTS"],
                "block_size": kw["BLOCK_SIZE"],
                "num_warps": kw["num_warps"],
            }
        )
        x = kw["X_ptr"]
        y = kw["Y_ptr"]
        loss_ptr = kw["loss_ptr"]
        ignore_index = kw["ignore_index"]
        with torch.no_grad():
            valid = y != ignore_index
            x_fp32 = x.float()
            lse = torch.logsumexp(x_fp32, dim=-1)
            safe_y = torch.where(valid, y, torch.zeros_like(y))
            target_logit = x_fp32.gather(1, safe_y.unsqueeze(1)).squeeze(1)
            ce = torch.where(valid, lse - target_logit, torch.zeros_like(lse))
            loss_ptr.copy_(ce.to(loss_ptr.dtype))
            if kw["HAS_GRADIENTS"]:
                probs = torch.exp(x_fp32 - lse.unsqueeze(-1))
                probs.scatter_add_(1, safe_y.unsqueeze(1), torch.full((x.shape[0], 1), -1.0, dtype=torch.float32))
                probs = probs * valid.unsqueeze(-1).float()
                x.copy_(probs.to(x.dtype))
            else:
                x[~valid] = 0.0

    def _run_mul(grid, x_ptr, _x_stride, grad_output_ptr, _n_cols, **kw):
        recorded.append(
            {
                "op": "mul",
                "grid": grid,
                "grad_dtype": grad_output_ptr.dtype,
                "block_size": kw["BLOCK_SIZE"],
                "num_warps": kw["num_warps"],
            }
        )
        with torch.no_grad():
            x_ptr.copy_((x_ptr.float() * grad_output_ptr.float()).to(x_ptr.dtype))

    return _FakeKernel(_run_ce), _FakeKernel(_run_mul)


def test_compacted_loss_fp32_loss_sum_precision_at_1655_over_782_and_grad_parity(monkeypatch):
    """Verify exact fp32 ``loss_sum`` (~1655.38 / 782, NOT quantized to multiples of 8.0 / 782) and exact gradient
    parity (``d_hidden_states``, ``d_lm_head_weight``) across Liger Triton CE, direct compacted CE, checkpointed
    fallback CE, and zero-sync CE."""
    torch.manual_seed(42)
    seq_len = 1024
    num_valid = 782
    hidden_dim = 64
    vocab = 320

    # Construct bf16 logits whose true fp32 CE sum across 782 valid tokens lands right around ~1655.38
    # (far from any bf16 multiple of 8.0: 1648.0 or 1656.0).
    head_ref = nn.Linear(hidden_dim, vocab, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        head_ref.weight.mul_(0.4)
    hidden_base = torch.randn(1, seq_len, hidden_dim, dtype=torch.bfloat16)
    labels = torch.full((1, seq_len), LABEL_IGNORE_INDEX, dtype=torch.long)
    # Unmask shifted labels only, so the loss reduction sums exactly num_valid terms.
    labels[0, 1 : 1 + num_valid] = torch.randint(0, vocab, (num_valid,))

    # Adjust target logits slightly via a deterministic hidden offset so true fp32 loss_sum sits near ~1655.38
    # (specifically with fractional remainder ~2.6..5.4 mod 8.0 so any bf16 rounding to a multiple of 8.0 is unmistakable).
    with torch.no_grad():
        raw_logits = head_ref(hidden_base[:, :-1, :]).reshape(-1, vocab).float()
        targets_flat = labels[:, 1:].reshape(-1)
        init_sum = F.cross_entropy(raw_logits, targets_flat, ignore_index=LABEL_IGNORE_INDEX, reduction="sum").item()
        # Scale weights so mean per-token CE moves toward 1655.38 / 782 ~= 2.11685.
        target_ce = 1655.38 / num_valid
        # Bias hidden states along the target weight directions to land accurately near 1655.38.
        cur_mean = init_sum / num_valid
        if cur_mean > target_ce:
            w_norm_sq = head_ref.weight.float().pow(2).sum(dim=-1).clamp_min(1e-6)
            valid_pos = torch.arange(num_valid)
            tgt = labels[0, 1 : 1 + num_valid]
            alpha = 3.8
            delta = head_ref.weight.float()[tgt] * (alpha / w_norm_sq[tgt]).unsqueeze(-1)
            hidden_base[0, valid_pos, :] = (hidden_base[0, valid_pos, :].float() + delta).to(torch.bfloat16)

    # Exact FP32 baseline via HF ForCausalLMLoss.
    h_ref = hidden_base.clone().requires_grad_(True)
    logits_ref = head_ref(h_ref)
    loss_ref = ForCausalLMLoss(logits_ref, labels, vocab_size=vocab)
    loss_ref.backward()

    loss_sum_ref = loss_ref.item() * num_valid
    assert 1500.0 < loss_sum_ref < 1900.0, f"expected loss_sum near ~1655, got {loss_sum_ref}"
    # Confirm bf16 would round this exact sum to a multiple of 8.0 by > 1.0 (proving the test catches regressions).
    bf16_quantized = torch.tensor(loss_sum_ref, dtype=torch.bfloat16).item()
    assert bf16_quantized % 8.0 == 0.0
    assert abs(loss_sum_ref - bf16_quantized) > 1.0, (
        f"test setup sum {loss_sum_ref} accidentally too close to bf16 multiple {bf16_quantized}"
    )

    # 1) Direct Liger Triton kernel path (_fp32_sum_liger_ce_and_grad + _Fp32SumLigerCrossEntropy via fake kernels).
    recorded: list[dict] = []
    fake_ce, fake_mul = _make_fake_liger_ce_kernels(recorded)
    monkeypatch.setattr(compacted_loss_mod, "_liger_ce_kernel", fake_ce)
    monkeypatch.setattr(compacted_loss_mod, "_liger_element_mul_kernel", fake_mul)
    monkeypatch.setattr(compacted_loss_mod, "_HAS_LIGER_CE_KERNEL", True)
    monkeypatch.setattr(compacted_loss_mod, "_liger_is_hip", lambda: False)
    monkeypatch.setattr(compacted_loss_mod, "_liger_infer_device_arch", lambda: "blackwell_consumer")

    # 1a) Direct _fp32_sum_liger_ce_and_grad (what _CompactedChunkedLinearCE calls on CUDA).
    active_h = hidden_base[:, :num_valid, :].reshape(-1, hidden_dim)
    active_t = labels[:, 1 : 1 + num_valid].reshape(-1)
    chunk_logits_direct = F.linear(active_h, head_ref.weight)
    loss_sum_liger, d_logits_liger = _fp32_sum_liger_ce_and_grad(
        chunk_logits_direct, active_t, ignore_index=LABEL_IGNORE_INDEX, compute_grad=True
    )
    assert loss_sum_liger.dtype == torch.float32
    assert recorded[-1]["loss_dtype"] == torch.float32
    assert recorded[-1]["reduction"] == "sum"
    assert recorded[-1]["num_warps"] == 8  # Blackwell bf16 heuristic
    assert abs(loss_sum_liger.item() - loss_sum_ref) < 1e-3
    assert abs(loss_sum_liger.item() - bf16_quantized) > 1.0

    # Verify gradients computed from d_logits_liger match baseline ForCausalLMLoss.
    d_hidden_liger = torch.mm(d_logits_liger, head_ref.weight) / num_valid
    d_weight_liger = torch.mm(d_logits_liger.t(), active_h) / num_valid
    torch.testing.assert_close(d_hidden_liger, h_ref.grad[0, :num_valid], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(d_weight_liger, head_ref.weight.grad, rtol=2e-2, atol=2e-2)

    # 1b) Differentiable _Fp32SumLigerCrossEntropy via _checkpointed_chunked_head_ce (exercises backward mul kernel).
    head_ckpt = nn.Linear(hidden_dim, vocab, bias=False).to(torch.bfloat16)
    head_ckpt.load_state_dict(head_ref.state_dict())
    h_ckpt = hidden_base.clone().requires_grad_(True)
    # Force use_liger_ce=True inside _chunk_ce_loss by testing _Fp32SumLigerCrossEntropy directly with normalization.
    active_h_ckpt = h_ckpt[0, :num_valid, :]
    logits_ckpt = head_ckpt(active_h_ckpt)
    loss_sum_ckpt = compacted_loss_mod._Fp32SumLigerCrossEntropy.apply(logits_ckpt, active_t, LABEL_IGNORE_INDEX)
    assert loss_sum_ckpt.dtype == torch.float32
    loss_ckpt = compacted_loss_mod._normalize_loss(loss_sum_ckpt, num_valid, None)
    assert loss_ckpt.dtype == torch.float32
    loss_ckpt.backward()
    assert abs(loss_ckpt.item() * num_valid - loss_sum_ref) < 1e-3
    assert any(rec["op"] == "mul" and rec["grad_dtype"] == torch.float32 for rec in recorded)
    torch.testing.assert_close(h_ckpt.grad, h_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(head_ckpt.weight.grad, head_ref.weight.grad, rtol=2e-2, atol=2e-2)

    # 1c) No-grad forward and empty-chunk edge cases keep strict fp32.
    loss_sum_nograd, _ = _fp32_sum_liger_ce_and_grad(
        F.linear(active_h, head_ref.weight), active_t, ignore_index=LABEL_IGNORE_INDEX, compute_grad=False
    )
    assert loss_sum_nograd.dtype == torch.float32
    assert abs(loss_sum_nograd.item() - loss_sum_ref) < 1e-3
    empty_loss, empty_d = _fp32_sum_liger_ce_and_grad(
        torch.empty((0, vocab), dtype=torch.bfloat16),
        torch.empty((0,), dtype=torch.long),
        ignore_index=LABEL_IGNORE_INDEX,
        compute_grad=True,
    )
    assert empty_loss.dtype == torch.float32 and empty_loss.item() == 0.0 and empty_d.shape == (0, vocab)

    # 2) Full compacted_fused_causal_lm_loss eager + zero-sync paths end-to-end.
    for use_zero_sync in (False, True):
        head_opt = nn.Linear(hidden_dim, vocab, bias=False).to(torch.bfloat16)
        head_opt.load_state_dict(head_ref.state_dict())
        h_opt = hidden_base.clone().requires_grad_(True)
        ctx = (
            zero_sync_ce_scope() if use_zero_sync else patch.object(compacted_loss_mod, "_HAS_LIGER_CE_KERNEL", False)
        )
        with ctx:
            loss_opt, _ = compacted_fused_causal_lm_loss(
                types.SimpleNamespace(lm_head=head_opt),
                IDENTITY_HEAD_TRANSFORM,
                h_opt,
                labels,
                None,
                {"num_items_in_batch": torch.tensor(num_valid, dtype=torch.long)},
                chunk_rows=1024,
            )
            loss_opt.backward()
        assert loss_opt.dtype == torch.float32
        scaled_sum = loss_opt.item() * num_valid
        assert abs(scaled_sum - loss_sum_ref) < 1e-3
        assert abs(scaled_sum - bf16_quantized) > 1.0
        torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, rtol=2e-2, atol=2e-2)

    # 3) Checkpointed fallback helper keeps strict fp32 loss_sum even under bf16 inputs.
    head_fb = nn.Linear(hidden_dim, vocab, bias=False).to(torch.bfloat16)
    head_fb.load_state_dict(head_ref.state_dict())
    h_fb = hidden_base.clone().requires_grad_(True)
    fb_loss_sum, _ = _checkpointed_chunked_head_ce(
        head_fb,
        IDENTITY_HEAD_TRANSFORM,
        h_fb[0, :num_valid, :],
        active_t,
        ignore_index=LABEL_IGNORE_INDEX,
        return_token_accuracy=False,
        use_token_scaling=False,
        chunk_rows=256,
        allow_liger_ce=False,
    )
    assert fb_loss_sum.dtype == torch.float32
    assert abs(fb_loss_sum.item() - loss_sum_ref) < 1e-3
    (fb_loss_sum / num_valid).backward()
    torch.testing.assert_close(h_fb.grad, h_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(head_fb.weight.grad, head_ref.weight.grad, rtol=2e-2, atol=2e-2)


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
def test_gpu0_qwen3_compacted_loss_microbenchmark():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    seq_len, hidden_dim, vocab_size = 8192, 2560, 151_936

    # Compare compacted and dense head loss with half the targets masked.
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
        f"\n[Qwen3-4B head, {seq_len} rows] unfused={unfused_ms:.2f} ms ({unfused_peak_gb:.2f} GB) -> "
        f"compacted={compacted_ms:.2f} ms ({compacted_peak_gb:.2f} GB), speedup={unfused_ms / compacted_ms:.2f}x"
    )
    assert compacted_peak_gb < unfused_peak_gb


@pytest.mark.parametrize(
    ("device_type", "projection", "backward_format"),
    [
        ("cpu", "gate_proj", None),
        ("cuda", "gate_proj", None),
        ("cuda", "gate_proj", "nvfp4"),
        ("cuda", "down_proj", "mxfp8"),
    ],
)
def test_fused_lora_matches_precision_specific_oracle(monkeypatch, device_type, projection, backward_format):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device(device_type)
    if backward_format is not None and not sm120_dense_lowp.is_sm120_cuda_device(device):
        pytest.skip("native dense low precision requires SM12x")

    rng = torch.Generator(device=device).manual_seed(7)
    dtype = torch.bfloat16
    width, rank, rows = 128, 4, 129
    base = nn.Linear(width, width, bias=False, device=device, dtype=dtype).requires_grad_(False)
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0)
    peft = PeftLoraLinear(base, "default", config, r=rank, lora_alpha=config.lora_alpha).to(dtype)
    a = peft.lora_A["default"].weight
    b = peft.lora_B["default"].weight
    scaling = peft.scaling["default"]

    def values(shape):
        if backward_format is None:
            # Dyadic operands make PEFT's separate BF16 add and the fused addmm round identically.
            return (torch.randint(0, 2, shape, device=device, generator=rng).to(dtype) * 2 - 1) / 8
        return torch.randn(shape, device=device, dtype=dtype, generator=rng)

    with torch.no_grad():
        base.weight.copy_(values(base.weight.shape))
        if backward_format is None:
            a.copy_(torch.eye(rank, width, device=device, dtype=dtype) / 4)
        else:
            a.copy_(values(a.shape) / 16)
        b.copy_(values(b.shape))

    x_ref = values((rows, width)).requires_grad_()
    x_opt = x_ref.detach().clone().requires_grad_()
    dy = values((rows, width))
    sm120_dense_lowp.register_sm120_weight_proj_names(base.weight, projection)

    if backward_format is None:
        y_ref = inspect.unwrap(PeftLoraLinear.forward)(peft, x_ref)
        dx_ref, da_ref, db_ref = torch.autograd.grad(y_ref, (x_ref, a, b), dy)

    operands = []
    blockscaled_mm = sm120_dense_lowp._quack_blockscaled_mm

    def record_blockscaled_mm(lhs, rhs, **kwargs):
        operands.append((lhs, rhs))
        return blockscaled_mm(lhs, rhs, **kwargs)

    monkeypatch.setattr(sm120_dense_lowp, "_quack_blockscaled_mm", record_blockscaled_mm)

    with (
        env_pinned("HALO_SM120_DENSE_LOWP", "off" if backward_format is None else ""),
        env_pinned("HALO_SM120_DENSE_LOWP_BWD_SR", ""),
        env_pinned("HALO_SM120_DENSE_LOWP_FOUR_SIX", "1"),
        env_pinned("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "0"),
        env_pinned("HALO_SM120_DENSE_LOWP_RESIDUAL_MIN_TOKENS", "0"),
        env_pinned("HALO_SM120_DENSE_LOWP_FWD_EXCLUDE_PROJS", ""),
        env_pinned("HALO_QWEN3_LORAFUSION_BWD", "0"),
    ):
        y_opt = fused_lora_linear(x_opt, base.weight, None, a, b, None, scaling)
        dx_opt, da_opt, db_opt = torch.autograd.grad(y_opt, (x_opt, a, b), dy)
    formats = [(lhs.quant_format, rhs.quant_format) for lhs, rhs in operands]
    expected_formats = [] if backward_format is None else [("mxfp8", "mxfp8"), (backward_format, backward_format)]
    assert formats == expected_formats

    if backward_format is not None:

        def dequantize(operand):
            packed, scale = operand.qdata.cpu(), operand.scale.cpu()
            if operand.quant_format == "nvfp4":
                return sm120_dense_lowp.dequantize_nvfp4_blocked_ref(packed, scale, operand.per_tensor_scale.cpu())
            return sm120_dense_lowp.dequantize_mxfp8_blocked_ref(packed, scale)

        # Compare the GEMMs using the actual encoded operands. Independently re-quantizing would
        # compare different samples with SR, or different scale choices near a CUDA/CPU 4/6 tie.
        y_base, dx_base = [
            (dequantize(lhs) @ dequantize(rhs).T).to(device=device, dtype=dtype) for lhs, rhs in operands
        ]
        h = peft.lora_A["default"](x_ref)
        delta = peft.lora_B["default"](h) * scaling
        dh, da_ref, db_ref = torch.autograd.grad(delta, (h, a, b), dy)
        y_ref = torch.addmm(y_base.float(), h.float(), b.float().T, alpha=scaling).to(dtype)
        dx_ref = torch.addmm(dx_base.float(), dh.float(), a.float()).to(dtype)

    tolerance = 0 if backward_format is None else 2e-2
    for actual, expected in ((y_opt, y_ref), (dx_opt, dx_ref), (da_opt, da_ref), (db_opt, db_ref)):
        torch.testing.assert_close(actual, expected.detach(), rtol=tolerance, atol=tolerance)
    assert torch.count_nonzero(da_ref) > 0 and torch.count_nonzero(db_ref) > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
