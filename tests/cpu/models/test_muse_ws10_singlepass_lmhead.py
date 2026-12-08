"""Tests for WS10 (M4 Phase 4A): single-pass frozen LM-head analytic dH on Muse Glimmer."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from accelerate.utils import DistributedType
from peft import LoraConfig, get_peft_model
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.env import env_pinned, muse_single_pass_lm_head_enabled
from halo.kernels.coat_actcomp import CoatActCompStats, coat_actcomp_context
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.head_transform import HeadTransform
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream import muse_glimmer
from halo.models.upstream.muse_glimmer import (
    install_muse_chunked_loss,
    muse_single_pass_lm_head_scale,
    static_muse_chunked_loss,
)
from halo.trainers.cuda_graph_runner import CudaGraphSftRunner
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)

_MUSE_OUTPUT_MULT = 0.19611613513818404
_MUSE_SOFTCAP = 20.0
_TRANSFORM = HeadTransform(logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP)


def _make_head_fixture(
    *,
    batch: int = 2,
    seq: int = 12,
    hidden_dim: int = 32,
    vocab: int = 48,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
    label_mode: str = "sparse",
    weight_requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(42)
    hidden = (torch.randn((batch, seq, hidden_dim), generator=gen, dtype=torch.float32) * 3.0).to(
        device=device, dtype=dtype
    )
    weight = torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    if label_mode == "dense":
        labels = torch.randint(0, vocab, (batch, seq), generator=gen, dtype=torch.long).to(device=device)
    elif label_mode == "sparse":
        labels = torch.randint(0, vocab, (batch, seq), generator=gen, dtype=torch.long)
        labels[:, 1::3] = LABEL_IGNORE_INDEX
        labels = labels.to(device=device)
    elif label_mode == "all_ignored":
        labels = torch.full((batch, seq), LABEL_IGNORE_INDEX, dtype=torch.long, device=device)
    else:
        raise ValueError(f"Unknown label_mode: {label_mode!r}")
    hidden.requires_grad_(True)
    weight.requires_grad_(weight_requires_grad)
    return hidden, weight, labels


def _run_head_pass(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_items: torch.Tensor | int | None,
    upstream_scale: float | torch.Tensor,
    static: bool,
    single_pass_flag: str,
    declared_scale: float | torch.Tensor | None,
    count_ops: bool = False,
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor, int | torch.Tensor],
    torch.Tensor,
    torch.Tensor | None,
    dict[str, int],
]:
    h = hidden.detach().clone().requires_grad_(True)
    w = weight.detach().clone().requires_grad_(weight.requires_grad)
    counts = {
        "fwd_linear": 0,
        "bwd_linear": 0,
        "fwd_ce": 0,
        "bwd_ce": 0,
        "fwd_tanh": 0,
        "bwd_tanh": 0,
    }
    phase = "fwd"
    orig_linear = F.linear
    orig_ce = F.cross_entropy
    orig_tanh = torch.tanh

    def _wrap_linear(inp, wt, bias=None):
        if wt is w:
            counts[f"{phase}_linear"] += 1
        return orig_linear(inp, wt, bias)

    def _wrap_ce(*args, **kwargs):
        counts[f"{phase}_ce"] += 1
        return orig_ce(*args, **kwargs)

    def _wrap_tanh(*args, **kwargs):
        counts[f"{phase}_tanh"] += 1
        return orig_tanh(*args, **kwargs)

    with (
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", single_pass_flag),
        static_muse_chunked_loss(static),
        muse_single_pass_lm_head_scale(declared_scale),
    ):
        if count_ops:
            with (
                patch.object(F, "linear", side_effect=_wrap_linear),
                patch.object(F, "cross_entropy", side_effect=_wrap_ce),
                patch.object(torch, "tanh", side_effect=_wrap_tanh),
            ):
                loss, metrics = muse_glimmer._chunked_causal_loss(h, w, labels, _TRANSFORM, num_items)
                phase = "bwd"
                (loss * upstream_scale).backward()
        else:
            loss, metrics = muse_glimmer._chunked_causal_loss(h, w, labels, _TRANSFORM, num_items)
            (loss * upstream_scale).backward()

    assert h.grad is not None
    return loss.detach(), metrics, h.grad.detach(), None if w.grad is None else w.grad.detach(), counts


def test_env_flag_defaults_on_and_kill_switch_restores_two_pass(monkeypatch):
    with env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", ""):
        assert muse_single_pass_lm_head_enabled() is True
    with env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "0"):
        assert muse_single_pass_lm_head_enabled() is False
    with env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"):
        assert muse_single_pass_lm_head_enabled() is True

    hidden, weight, labels = _make_head_fixture(batch=2, seq=12, hidden_dim=32, vocab=48)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])

    _, _, dh_stock, _, counts_stock = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=None,
        upstream_scale=1.0,
        static=True,
        single_pass_flag="0",
        declared_scale=1.0,
        count_ops=True,
    )
    _, _, dh_single, _, counts_single = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=None,
        upstream_scale=1.0,
        static=True,
        single_pass_flag="1",
        declared_scale=1.0,
        count_ops=True,
    )

    assert counts_stock["fwd_linear"] == 5
    assert counts_stock["bwd_linear"] == 5
    assert counts_stock["bwd_ce"] == 5
    assert counts_stock["bwd_tanh"] == 5

    assert counts_single["fwd_linear"] == 5
    assert counts_single["bwd_linear"] == 0
    assert counts_single["bwd_ce"] == 0
    assert counts_single["bwd_tanh"] == 0
    assert torch.equal(dh_single, dh_stock)


@pytest.mark.parametrize("static", [True, False], ids=["static", "eager"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("label_mode", ["dense", "sparse", "all_ignored"])
@pytest.mark.parametrize("denom_kind", ["default", "exact_count", "external_plus11"])
@pytest.mark.parametrize("upstream", [1.0, 0.3, -0.75, 0.125, 0.0, 1.0 / 3.0])
def test_single_pass_is_bit_exact_against_stock_across_labels_denoms_and_scales(
    monkeypatch, static, dtype, label_mode, denom_kind, upstream
):
    hidden, weight, labels = _make_head_fixture(
        batch=2, seq=12, hidden_dim=32, vocab=48, dtype=dtype, label_mode=label_mode
    )
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    valid_count = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item())
    if denom_kind == "default":
        num_items = None
    elif denom_kind == "exact_count":
        num_items = torch.tensor(float(max(1, valid_count)), dtype=torch.float32)
    else:
        num_items = torch.tensor(float(valid_count + 11), dtype=torch.float32)

    loss_ref, (hits_ref, ent_ref, tok_ref), dh_ref, _, counts_ref = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=num_items,
        upstream_scale=upstream,
        static=static,
        single_pass_flag="0",
        declared_scale=None,
        count_ops=True,
    )
    scale_tensor = torch.tensor(upstream, dtype=torch.float32)
    loss_sp, (hits_sp, ent_sp, tok_sp), dh_sp, _, counts_sp = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=num_items,
        upstream_scale=scale_tensor,
        static=static,
        single_pass_flag="1",
        declared_scale=scale_tensor,
        count_ops=True,
    )

    assert counts_sp["bwd_linear"] == 0
    assert counts_sp["bwd_ce"] == 0
    assert counts_sp["bwd_tanh"] == 0
    if static or valid_count > 0:
        assert counts_ref["bwd_linear"] > 0
        assert counts_sp["fwd_linear"] == counts_ref["fwd_linear"]

    if label_mode == "all_ignored" and denom_kind == "default":
        assert torch.isnan(loss_ref) and torch.isnan(loss_sp)
    else:
        assert torch.equal(loss_sp, loss_ref)
        if label_mode == "all_ignored":
            assert loss_sp.item() == 0.0
    assert torch.equal(hits_sp, hits_ref)
    assert torch.equal(ent_sp, ent_ref)
    assert (int(tok_sp.item()) if torch.is_tensor(tok_sp) else tok_sp) == (
        int(tok_ref.item()) if torch.is_tensor(tok_ref) else tok_ref
    )
    assert torch.equal(dh_sp, dh_ref)
    if label_mode == "all_ignored":
        assert not dh_sp.isnan().any()
        assert dh_sp.abs().max().item() == 0.0


def test_late_bf16_scaling_fails_parity_while_early_single_pass_is_bit_exact(monkeypatch):
    """Negative control matching Sol's W1 CPU counterexample: late BF16 scaling diverges, early scaling matches."""
    hidden, weight, labels = _make_head_fixture(batch=2, seq=12, hidden_dim=32, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    for denom in (None, torch.tensor(25.0, dtype=torch.float32)):
        for upstream in (0.3, -0.75):
            _, _, dh_unit, _, _ = _run_head_pass(
                hidden,
                weight,
                labels,
                num_items=denom,
                upstream_scale=1.0,
                static=True,
                single_pass_flag="0",
                declared_scale=None,
            )
            _, _, dh_stock, _, _ = _run_head_pass(
                hidden,
                weight,
                labels,
                num_items=denom,
                upstream_scale=upstream,
                static=True,
                single_pass_flag="0",
                declared_scale=None,
            )
            _, _, dh_single, _, _ = _run_head_pass(
                hidden,
                weight,
                labels,
                num_items=denom,
                upstream_scale=upstream,
                static=True,
                single_pass_flag="1",
                declared_scale=upstream,
            )
            late_scaled = (dh_unit * upstream).to(torch.bfloat16)
            assert not torch.equal(late_scaled, dh_stock), "fixture must expose late-scale BF16 rounding drift"
            assert torch.equal(dh_single, dh_stock)


@pytest.mark.parametrize("num_items", [None, torch.tensor(19.0, dtype=torch.float32)])
def test_length_one_sequence_zero_shifted_tokens(num_items):
    hidden, weight, labels = _make_head_fixture(batch=2, seq=1, hidden_dim=16, vocab=32, label_mode="all_ignored")
    loss_ref, (hits_ref, ent_ref, _), dh_ref, _, _ = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=num_items,
        upstream_scale=0.3,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
    )
    loss_sp, (hits_sp, ent_sp, _), dh_sp, _, counts_sp = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=num_items,
        upstream_scale=0.3,
        static=True,
        single_pass_flag="1",
        declared_scale=0.3,
        count_ops=True,
    )
    assert counts_sp["bwd_linear"] == 0
    if num_items is None:
        assert torch.isnan(loss_ref) and torch.isnan(loss_sp)
    else:
        assert torch.equal(loss_sp, loss_ref)
    assert torch.equal(hits_sp, hits_ref)
    assert torch.equal(ent_sp, ent_ref)
    assert torch.equal(dh_sp, dh_ref)


def test_trainable_head_falls_back_to_stock_and_computes_exact_dw(monkeypatch):
    hidden, weight, labels = _make_head_fixture(
        batch=2, seq=12, hidden_dim=32, vocab=48, dtype=torch.bfloat16, weight_requires_grad=True
    )
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    loss_ref, _, dh_ref, dw_ref, counts_ref = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=0.3,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
        count_ops=True,
    )
    loss_cand, _, dh_cand, dw_cand, counts_cand = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=0.3,
        static=True,
        single_pass_flag="1",
        declared_scale=0.3,
        count_ops=True,
    )
    assert counts_cand["bwd_linear"] == counts_ref["bwd_linear"] > 0
    assert torch.equal(loss_cand, loss_ref)
    assert torch.equal(dh_cand, dh_ref)
    assert dw_cand is not None and dw_ref is not None
    assert torch.equal(dw_cand, dw_ref)
    assert dw_cand.abs().max().item() > 0


@pytest.mark.parametrize(
    "bad_scale",
    [
        None,
        True,
        float("nan"),
        float("inf"),
        torch.tensor([0.3], dtype=torch.float32),
        torch.tensor(0.3, dtype=torch.float32, requires_grad=True),
        torch.tensor(1, dtype=torch.int64),
    ],
    ids=["none", "bool", "nan", "inf", "1d-tensor", "diff-tensor", "int-tensor"],
)
def test_unsupported_or_missing_scale_falls_back_to_stock_two_pass(monkeypatch, bad_scale):
    hidden, weight, labels = _make_head_fixture(batch=2, seq=12, hidden_dim=32, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    loss_ref, _, dh_ref, _, counts_ref = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=0.3,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
        count_ops=True,
    )
    loss_cand, _, dh_cand, _, counts_cand = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=0.3,
        static=True,
        single_pass_flag="1",
        declared_scale=bad_scale,
        count_ops=True,
    )
    assert counts_cand["bwd_linear"] == counts_ref["bwd_linear"] > 0
    assert torch.equal(loss_cand, loss_ref)
    assert torch.equal(dh_cand, dh_ref)


def test_differentiable_denominator_falls_back_to_stock_two_pass(monkeypatch):
    hidden, weight, labels = _make_head_fixture(batch=2, seq=12, hidden_dim=32, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    denom_ref = torch.tensor(25.0, dtype=torch.float32, requires_grad=True)
    denom_cand = torch.tensor(25.0, dtype=torch.float32, requires_grad=True)
    loss_ref, _, dh_ref, _, counts_ref = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=denom_ref,
        upstream_scale=1.0,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
        count_ops=True,
    )
    loss_cand, _, dh_cand, _, counts_cand = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=denom_cand,
        upstream_scale=1.0,
        static=True,
        single_pass_flag="1",
        declared_scale=1.0,
        count_ops=True,
    )
    assert counts_cand["bwd_linear"] == counts_ref["bwd_linear"] > 0
    assert torch.equal(loss_cand, loss_ref)
    assert torch.equal(dh_cand, dh_ref)


def test_non_scalar_vector_denominator_falls_back_to_stock_two_pass(monkeypatch):
    """A 1-element vector denominator produces a vector loss and must fall back to two-pass."""
    hidden, weight, labels = _make_head_fixture(batch=2, seq=12, hidden_dim=32, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    denom_vec = torch.tensor([25.0], dtype=torch.float32)
    loss_ref, _, dh_ref, _, counts_ref = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=denom_vec,
        upstream_scale=1.0,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
        count_ops=True,
    )
    assert loss_ref.shape == (1,)
    for guaranteed in (False, True):
        h = hidden.detach().clone().requires_grad_(True)
        bwd_linear = 0
        phase = "fwd"
        orig_linear = F.linear

        def _count(inp, wt, bias=None):
            nonlocal bwd_linear
            if phase == "bwd" and wt is weight:
                bwd_linear += 1
            return orig_linear(inp, wt, bias)

        with (
            env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(1.0, guaranteed=guaranteed),
            patch.object(F, "linear", side_effect=_count),
        ):
            loss_cand, _ = muse_glimmer._chunked_causal_loss(h, weight, labels, _TRANSFORM, denom_vec)
            phase = "bwd"
            loss_cand.backward()
        assert bwd_linear == counts_ref["bwd_linear"] > 0
        assert loss_cand.shape == (1,)
        assert torch.equal(loss_cand.detach(), loss_ref)
        assert h.grad is not None and torch.equal(h.grad, dh_ref)


@pytest.mark.parametrize("actual_scale", [0.3, -0.75], ids=["0.3", "-0.75"])
def test_mismatched_upstream_scale_falls_back_to_exact_two_pass(monkeypatch, actual_scale):
    """Default (unverified) single-pass falls back cleanly to exact two-pass on grad_loss mismatch."""
    hidden, weight, labels = _make_head_fixture(batch=2, seq=12, hidden_dim=32, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    loss_ref, _, dh_ref, _, counts_ref = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=actual_scale,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
        count_ops=True,
    )
    h = hidden.detach().clone().requires_grad_(True)
    bwd_linear = 0
    phase = "fwd"
    orig_linear = F.linear

    def _count(inp, wt, bias=None):
        nonlocal bwd_linear
        if phase == "bwd" and wt is weight:
            bwd_linear += 1
        return orig_linear(inp, wt, bias)

    with (
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(1.0),
        patch.object(F, "linear", side_effect=_count),
    ):
        loss_cand, _ = muse_glimmer._chunked_causal_loss(h, weight, labels, _TRANSFORM, torch.tensor(25.0))
        phase = "bwd"
        (loss_cand * actual_scale).backward()
    assert bwd_linear == counts_ref["bwd_linear"] > 0
    assert torch.equal(loss_cand.detach(), loss_ref)
    assert h.grad is not None and torch.equal(h.grad, dh_ref)


def test_inplace_scale_mutation_falls_back_unverified_and_raises_when_guaranteed(monkeypatch):
    hidden, weight, labels = _make_head_fixture(batch=2, seq=12, hidden_dim=32, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    _, _, dh_ref, _, _ = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=0.3,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
    )
    scale_buf = torch.tensor(1.0, dtype=torch.float32)
    h_unverified = hidden.detach().clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(scale_buf),
    ):
        loss_u, _ = muse_glimmer._chunked_causal_loss(h_unverified, weight, labels, _TRANSFORM, torch.tensor(25.0))
    scale_buf.fill_(0.3)
    (loss_u * scale_buf).backward()
    assert h_unverified.grad is not None and torch.equal(h_unverified.grad, dh_ref)

    scale_buf.fill_(1.0)
    h_guaranteed = hidden.detach().clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(scale_buf, guaranteed=True),
    ):
        loss_g, _ = muse_glimmer._chunked_causal_loss(h_guaranteed, weight, labels, _TRANSFORM, torch.tensor(25.0))
    scale_buf.fill_(0.3)
    with pytest.raises(RuntimeError, match="inplace"):
        (loss_g * scale_buf).backward()


def test_single_pass_respects_disabled_and_custom_saved_tensors_hooks(monkeypatch):
    """COAT bypass must only activate when COAT owns the innermost hook so disabled and custom hooks stay intact."""
    hidden, weight, labels = _make_head_fixture(batch=2, seq=16, hidden_dim=64, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 6 * weight.shape[0])
    _, _, dh_ref, _, _ = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=0.3,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
    )

    for guaranteed in (False, True):
        h = hidden.detach().clone().requires_grad_(True)
        with (
            env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(0.3, guaranteed=guaranteed),
            torch.autograd.graph.disable_saved_tensors_hooks("hooks disabled"),
        ):
            loss, _ = muse_glimmer._chunked_causal_loss(h, weight, labels, _TRANSFORM, torch.tensor(25.0))
            (loss * 0.3).backward()
        assert h.grad is not None and torch.equal(h.grad, dh_ref)

    for wrap_coat in (False, True):
        packed, unpacked = [], []
        coat_stats = CoatActCompStats()
        h = hidden.detach().clone().requires_grad_(True)
        outer_ctx = (
            coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=coat_stats)
            if wrap_coat
            else torch.enable_grad()
        )
        with (
            env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(0.3, guaranteed=True),
            outer_ctx,
            torch.autograd.graph.saved_tensors_hooks(
                lambda t: (packed.append(t.shape), t)[1],
                lambda t: (unpacked.append(t.shape), t)[1],
            ),
        ):
            loss, _ = muse_glimmer._chunked_causal_loss(h, weight, labels, _TRANSFORM, torch.tensor(25.0))
            (loss * 0.3).backward()
        assert len(packed) > 0 and len(unpacked) == len(packed)
        assert coat_stats.packed_count == 0
        assert h.grad is not None and torch.equal(h.grad, dh_ref)


def test_saved_dh_is_excluded_from_coat_fp8_compression_hooks(monkeypatch):
    """Saved BF16 dH must never pass through COAT FP8 pack/unpack hooks."""
    hidden, weight, labels = _make_head_fixture(batch=2, seq=16, hidden_dim=64, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 6 * weight.shape[0])

    # Non-vacuous control: an ordinary BF16 matmul under the same COAT config DOES pack its saved activation.
    ctrl_stats = CoatActCompStats()
    ctrl_x = torch.randn((32, 64), dtype=torch.bfloat16, requires_grad=True)
    ctrl_w = torch.randn((64, 64), dtype=torch.bfloat16, requires_grad=True)
    with coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=ctrl_stats):
        (ctrl_x @ ctrl_w.T).sum().backward()
    assert ctrl_stats.packed_count > 0

    _, _, dh_ref, _, _ = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=0.3,
        static=True,
        single_pass_flag="0",
        declared_scale=None,
    )

    coat_stats = CoatActCompStats()
    h = hidden.detach().clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(0.3),
        coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=coat_stats),
    ):
        loss, _ = muse_glimmer._chunked_causal_loss(h, weight, labels, _TRANSFORM, torch.tensor(25.0))
        (loss * 0.3).backward()

    assert coat_stats.packed_count == 0
    assert h.grad is not None
    assert torch.equal(h.grad, dh_ref)


def test_static_single_pass_has_zero_nonzero_where_syncs(monkeypatch):
    hidden, weight, labels = _make_head_fixture(batch=2, seq=12, hidden_dim=32, vocab=48, dtype=torch.bfloat16)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 5 * weight.shape[0])
    orig_where = torch.where

    def _no_nonzero_where(*args, **kwargs):
        if len(args) == 1 and not kwargs:
            raise AssertionError("1-arg torch.where (nonzero D2H sync) is forbidden on static single-pass path")
        return orig_where(*args, **kwargs)

    monkeypatch.setattr(torch, "where", _no_nonzero_where)
    _, _, dh, _, counts = _run_head_pass(
        hidden,
        weight,
        labels,
        num_items=torch.tensor(25.0),
        upstream_scale=0.3,
        static=True,
        single_pass_flag="1",
        declared_scale=0.3,
        count_ops=True,
    )
    assert counts["bwd_linear"] == 0
    assert torch.isfinite(dh).all()


@pytest.mark.parametrize("loss_is_scaled_for_ga", [True, False], ids=["num-items", "ga-scaled"])
def test_cuda_graph_runner_forward_and_scale_uses_single_pass_and_matches_stock(monkeypatch, loss_is_scaled_for_ga):
    """CudaGraphSftRunner._forward_and_scale supplies static_loss_scale so Muse frozen head skips backward recompute."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        cfg = MuseGlimmerConfig(
            **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
            text_config={
                **TINY_MUSE_GLIMMER_TEXT_CONFIG,
                "num_hidden_layers": 2,
                "output_multiplier": _MUSE_OUTPUT_MULT,
            },
            vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        )
        cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
        stock = get_peft_model(
            MuseGlimmerForConditionalGeneration(cfg).to(dtype=torch.bfloat16),
            LoraConfig(task_type="CAUSAL_LM", target_modules=r".*language_model.*q_proj", r=2),
        ).train()
    cand = copy.deepcopy(stock)
    base_stock = base_transformers_model(stock)
    base_cand = base_transformers_model(cand)
    install_muse_chunked_loss(base_stock)
    install_muse_chunked_loss(base_cand)
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 4 * base_cand.lm_head.out_features)

    vocab = base_cand.lm_head.out_features
    ids = torch.randint(0, vocab, (2, 10), generator=torch.Generator().manual_seed(9))
    labels = ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    num_items = torch.tensor(float((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item()), dtype=torch.float32)

    def _make_stub_trainer():
        def _forward_sft_loss(
            model, inputs, *, num_items_in_batch=None, record_metrics=False, accumulation_divisor=None
        ):
            call_kw = dict(inputs)
            if num_items_in_batch is not None:
                call_kw["num_items_in_batch"] = num_items_in_batch
            out = model(**call_kw)
            return out.loss, out

        return SimpleNamespace(
            args=SimpleNamespace(n_gpu=1, fp16=False),
            accelerator=SimpleNamespace(num_processes=1, scaler=None),
            label_smoother=None,
            compute_loss_func=None,
            compute_loss_context_manager=torch.enable_grad,
            _add_trl_forward_inputs=lambda _inputs, _pred: None,
            _forward_sft_loss=_forward_sft_loss,
        )

    runner = CudaGraphSftRunner(_make_stub_trainer())
    ga_steps = 1 if loss_is_scaled_for_ga else 3
    static_scale = torch.tensor(1.0 / ga_steps, dtype=torch.float32)
    static_ga = torch.tensor(float(ga_steps), dtype=torch.float32)
    static_num_items = num_items if loss_is_scaled_for_ga else None

    with env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "0"), static_muse_chunked_loss(True):
        loss_ref, _ = runner._forward_and_scale(
            stock,
            {"input_ids": ids, "labels": labels},
            static_num_items=static_num_items,
            static_loss_scale=static_scale,
            static_ga_divisor=static_ga,
            loss_is_scaled_for_ga=loss_is_scaled_for_ga,
        )
        loss_ref.backward()

    bwd_head_calls = 0
    phase = "fwd"
    orig_linear = F.linear

    def _count_head(inp, wt, bias=None):
        nonlocal bwd_head_calls
        if phase == "bwd" and wt is base_cand.lm_head.weight:
            bwd_head_calls += 1
        return orig_linear(inp, wt, bias)

    with (
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        static_muse_chunked_loss(True),
        patch.object(F, "linear", side_effect=_count_head),
    ):
        loss_cand, _ = runner._forward_and_scale(
            cand,
            {"input_ids": ids, "labels": labels},
            static_num_items=static_num_items,
            static_loss_scale=static_scale,
            static_ga_divisor=static_ga,
            loss_is_scaled_for_ga=loss_is_scaled_for_ga,
        )
        phase = "bwd"
        loss_cand.backward()

    assert bwd_head_calls == 0
    assert torch.equal(loss_cand.detach(), loss_ref.detach())
    for (name, p_cand), (_, p_ref) in zip(cand.named_parameters(), stock.named_parameters(), strict=True):
        if p_ref.requires_grad:
            assert p_cand.grad is not None and p_ref.grad is not None
            assert torch.equal(p_cand.grad, p_ref.grad), f"gradient mismatch on {name}"


def test_eager_sft_trainer_scale_resolver_guards():
    """DistributedSFTTrainer._resolve_eager_muse_single_pass_scale emits exact 1/ga only on single-GPU unscaled SFT."""
    trainer = DistributedSFTTrainer.__new__(DistributedSFTTrainer)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.accelerator = SimpleNamespace(
        num_processes=1,
        scaler=None,
        distributed_type=DistributedType.NO,
        gradient_accumulation_steps=1,
    )
    trainer.args = SimpleNamespace(n_gpu=1, fp16=False, torch_compile=False, optim="adamw_torch_fused")
    trainer.is_deepspeed_enabled = False
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer.loss_is_scaled_for_ga = None
    trainer.model_accepts_loss_kwargs = True
    trainer.current_gradient_accumulation_steps = 4

    assert trainer._resolve_eager_muse_single_pass_scale(torch.tensor(32.0)) == 1.0
    assert trainer._resolve_eager_muse_single_pass_scale(None) == pytest.approx(0.25)

    trainer.args.fp16 = True
    assert trainer._resolve_eager_muse_single_pass_scale(None) is None
    trainer.args.fp16 = False

    trainer.accelerator.scaler = object()
    assert trainer._resolve_eager_muse_single_pass_scale(None) is None
    trainer.accelerator.scaler = None

    trainer.parallelism_config.is_cp_mode = True
    assert trainer._resolve_eager_muse_single_pass_scale(None) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_head_only_graph_capture_and_multi_batch_replay_parity(monkeypatch):
    """60-second falsifier contract on CUDA: capture once, replay dense -> sparse -> all-ignored with changing
    denominators and non-binary scales, zero D2H sync, COAT exclusion, and bit-exact parity vs stock."""
    device = torch.device("cuda")
    batch, seq, hidden_dim, vocab = 2, 16, 64, 96
    hidden_init, weight, labels_dense = _make_head_fixture(
        batch=batch,
        seq=seq,
        hidden_dim=hidden_dim,
        vocab=vocab,
        dtype=torch.bfloat16,
        device=device,
        label_mode="dense",
    )
    _, _, labels_sparse = _make_head_fixture(
        batch=batch,
        seq=seq,
        hidden_dim=hidden_dim,
        vocab=vocab,
        dtype=torch.bfloat16,
        device=device,
        label_mode="sparse",
    )
    _, _, labels_ignored = _make_head_fixture(
        batch=batch,
        seq=seq,
        hidden_dim=hidden_dim,
        vocab=vocab,
        dtype=torch.bfloat16,
        device=device,
        label_mode="all_ignored",
    )
    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 6 * vocab)

    static_hidden = hidden_init.detach().clone().requires_grad_(True)
    static_labels = labels_dense.clone()
    static_denom = torch.tensor(float(batch * (seq - 1)), device=device, dtype=torch.float32)
    static_scale = torch.tensor(1.0, device=device, dtype=torch.float32)

    capture_stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    coat_stats = CoatActCompStats()

    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with (
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(static_scale, guaranteed=True),
        coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=coat_stats),
        torch.cuda.stream(capture_stream),
    ):
        for _ in range(2):
            static_hidden.grad = None
            warm_loss, _ = muse_glimmer._chunked_causal_loss(
                static_hidden, weight, static_labels, _TRANSFORM, static_denom
            )
            (warm_loss * static_scale).backward()
        static_hidden.grad = torch.zeros_like(static_hidden)

        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd_graph, pool=pool, stream=capture_stream, capture_error_mode="thread_local"):
            cap_loss, (cap_hits, cap_ent, cap_tok) = muse_glimmer._chunked_causal_loss(
                static_hidden, weight, static_labels, _TRANSFORM, static_denom
            )
            cap_scaled = cap_loss * static_scale
        with torch.cuda.graph(bwd_graph, pool=pool, stream=capture_stream, capture_error_mode="thread_local"):
            cap_scaled.backward()

    torch.cuda.current_stream(device).wait_stream(capture_stream)
    assert coat_stats.packed_count == 0

    replay_cases = [
        (labels_dense, float(batch * (seq - 1)), 1.0),
        (labels_sparse, float((labels_sparse[:, 1:] != LABEL_IGNORE_INDEX).sum().item()), 0.3),
        (labels_sparse, float((labels_sparse[:, 1:] != LABEL_IGNORE_INDEX).sum().item() + 11), -0.75),
        (labels_ignored, 25.0, 0.3),
    ]
    for replay_labels, denom_val, scale_val in replay_cases:
        static_labels.copy_(replay_labels)
        static_denom.fill_(denom_val)
        static_scale.fill_(scale_val)
        static_hidden.grad.zero_()
        fwd_graph.replay()
        bwd_graph.replay()
        torch.cuda.synchronize(device)

        loss_ref, (hits_ref, ent_ref, tok_ref), dh_ref, _, _ = _run_head_pass(
            static_hidden,
            weight,
            replay_labels,
            num_items=torch.tensor(denom_val, device=device, dtype=torch.float32),
            upstream_scale=torch.tensor(scale_val, device=device, dtype=torch.float32),
            static=True,
            single_pass_flag="0",
            declared_scale=None,
        )
        assert torch.equal(cap_loss.detach(), loss_ref)
        assert torch.equal(cap_hits.detach(), hits_ref)
        assert torch.equal(cap_ent.detach(), ent_ref)
        assert torch.equal(cap_tok.detach(), tok_ref)
        assert torch.equal(static_hidden.grad, dh_ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
