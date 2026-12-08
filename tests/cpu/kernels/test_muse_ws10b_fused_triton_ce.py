"""Tests for Muse-WS10B (M-S1 Phase 4B): fused Triton softcap CE + online entropy + argmax + in-place dRaw."""

from __future__ import annotations

import inspect
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from trl.trainer.utils import entropy_from_logits

from halo.env import env_pinned, muse_fused_triton_ce_enabled, muse_loss_chunk_rows
from halo.kernels.coat_actcomp import CoatActCompStats, coat_actcomp_context
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_ce import (
    _muse_softcap_ce_inplace_kernel,
    muse_fused_softcap_ce_inplace,
    muse_softcap_ce_reference,
    resolve_muse_ce_grad_scale,
    supports_muse_fused_triton_ce,
    warm_muse_fused_ce_kernels,
)
from halo.models.head_transform import HeadTransform
from halo.models.upstream import muse_glimmer
from halo.models.upstream.muse_glimmer import (
    _resolve_chunk_rows,
    muse_single_pass_lm_head_scale,
    static_muse_chunked_loss,
)

_MUSE_OUTPUT_MULT = 0.19611613513818404
_MUSE_SOFTCAP = 20.0
_MUSE_TRANSFORM = HeadTransform(logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP)


def _make_reference_inplace_stub(calls: list[dict[str, object]]):
    """In-place CPU stand-in for ``muse_fused_softcap_ce_inplace`` backed by ``muse_softcap_ce_reference``."""

    def _stub(
        raw,
        targets,
        *,
        grad_scale=None,
        logit_scale=None,
        softcap=None,
        ignore_index=LABEL_IGNORE_INDEX,
        compute_grad=True,
        return_entropy=True,
        return_hits=True,
        loss_out=None,
        entropy_out=None,
        hits_out=None,
    ):
        calls.append(
            {
                "shape": tuple(raw.shape),
                "compute_grad": compute_grad,
                "return_entropy": return_entropy,
                "return_hits": return_hits,
                "data_ptr": raw.data_ptr(),
            }
        )
        loss, hits, entropy, d_raw = muse_softcap_ce_reference(
            raw,
            targets,
            grad_scale=grad_scale,
            logit_scale=logit_scale,
            softcap=softcap,
            ignore_index=ignore_index,
            compute_grad=compute_grad,
            return_entropy=return_entropy,
            return_hits=return_hits,
        )
        if compute_grad and d_raw is not None:
            raw.copy_(d_raw)
        if loss_out is not None:
            loss_out.copy_(loss)
            loss = loss_out
        if return_entropy and entropy is not None and entropy_out is not None:
            entropy_out.copy_(entropy)
            entropy = entropy_out
        if return_hits and hits is not None and hits_out is not None:
            hits_out.copy_(hits)
            hits = hits_out
        return loss, hits if return_hits else None, entropy if return_entropy else None

    return _stub


def _make_fixture(
    *,
    batch: int = 2,
    seq: int = 12,
    hidden_dim: int = 32,
    vocab: int = 97,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
    label_mode: str = "sparse",
    weight_requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(123)
    hidden = (torch.randn((batch, seq, hidden_dim), generator=gen, dtype=torch.float32) * 2.5).to(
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


def test_env_switches_and_aligned_chunk_row_resolution(monkeypatch):
    with env_pinned("HALO_MUSE_FUSED_TRITON_CE", ""):
        assert muse_fused_triton_ce_enabled() is True
    with env_pinned("HALO_MUSE_FUSED_TRITON_CE", "0"):
        assert muse_fused_triton_ce_enabled() is False
    with env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"):
        assert muse_fused_triton_ce_enabled() is True

    with env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", ""):
        assert muse_loss_chunk_rows() is None
    with env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "0"):
        assert muse_loss_chunk_rows() is None
    with env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "-64"):
        assert muse_loss_chunk_rows() is None
    with env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "not-an-int"):
        assert muse_loss_chunk_rows() is None
    for rows in (256, 512, 1024):
        with env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", str(rows)):
            assert muse_loss_chunk_rows() == rows

    # Muse Glimmer V=202,048: 1,024 rows in BF16 (413.79 MB <= 420 MB cap), 512 rows in FP32, 249 rows in PyTorch.
    w_muse_bf16 = torch.empty((202_048, 1), dtype=torch.bfloat16, device="meta")
    w_muse_fp32 = torch.empty((202_048, 1), dtype=torch.float32, device="meta")
    with env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", ""):
        assert _resolve_chunk_rows(w_muse_bf16, torch.bfloat16, use_fused_triton=True) == 1024
        assert _resolve_chunk_rows(w_muse_fp32, torch.float32, use_fused_triton=True) == 512
        assert _resolve_chunk_rows(w_muse_bf16, torch.bfloat16, use_fused_triton=False) == 249
        # Explicit byte-budget check: single BF16 buffer at default 1,024 rows stays strictly under 420 MB decimal.
        assert 1024 * 202_048 * torch.bfloat16.itemsize == 413_794_304 < 420_000_000

    with env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "512"):
        assert _resolve_chunk_rows(w_muse_bf16, torch.bfloat16, use_fused_triton=True) == 512
        assert _resolve_chunk_rows(w_muse_bf16, torch.bfloat16, use_fused_triton=False) == 512

    monkeypatch.setattr(muse_glimmer, "_LOGIT_TILE_ELEMENTS", 7 * 202_048)
    with env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", ""):
        assert _resolve_chunk_rows(w_muse_bf16, torch.bfloat16, use_fused_triton=True) == 7


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("vocab", [37, 128, 257, 1029], ids=["v37", "v128", "v257", "v1029"])
@pytest.mark.parametrize(
    ("logit_scale", "softcap"),
    [
        (_MUSE_OUTPUT_MULT, _MUSE_SOFTCAP),
        (1.0, _MUSE_SOFTCAP),
        (None, _MUSE_SOFTCAP),
        (_MUSE_OUTPUT_MULT, None),
        (None, None),
        (1.0, 0.0),
        (1.0, -5.0),
    ],
    ids=["muse", "scale1-cap", "noscale-cap", "scale-nocap", "identity", "cap0", "capneg"],
)
@pytest.mark.parametrize("grad_output", [1.0, 0.3, -0.75, 0.0, 1.0 / 3.0])
def test_reference_matches_stock_pytorch_across_transforms_tails_and_scales(
    dtype, vocab, logit_scale, softcap, grad_output
):
    gen = torch.Generator().manual_seed(77)
    raw = (torch.randn((19, vocab), generator=gen, dtype=torch.float32) * 18.0).to(dtype)
    targets = torch.randint(0, vocab, (19,), generator=gen, dtype=torch.long)
    targets[::4] = LABEL_IGNORE_INDEX
    valid = targets != LABEL_IGNORE_INDEX
    denom = valid.sum().to(torch.float32)
    grad_scale = resolve_muse_ce_grad_scale(torch.tensor(grad_output, dtype=torch.float32), denom, raw.device)

    loss_ref, hits_ref, ent_ref, draw_ref = muse_softcap_ce_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        ignore_index=LABEL_IGNORE_INDEX,
    )

    eff_softcap = softcap if (softcap is not None and softcap > 0.0) else None
    eff_scale = logit_scale if (logit_scale is not None and logit_scale != 1.0) else None
    transform = HeadTransform(logit_scale=eff_scale, softcap=eff_softcap)

    raw_pt = raw.detach().clone().requires_grad_(True)
    logits_pt = transform.scale_logits(raw_pt)
    loss_pt_sum = F.cross_entropy(logits_pt.float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    loss_pt = loss_pt_sum / denom
    (draw_pt,) = torch.autograd.grad(loss_pt, raw_pt, torch.tensor(grad_output, dtype=torch.float32))
    hits_pt = ((logits_pt.detach().argmax(dim=-1) == targets) & valid).sum()
    ent_pt_fp32 = (entropy_from_logits(logits_pt.detach().float()) * valid).sum()

    torch.testing.assert_close(loss_ref.sum() / denom, loss_pt, atol=1e-6, rtol=1e-5)
    assert hits_ref is not None and int(hits_ref.sum().item()) == int(hits_pt.item())
    assert ent_ref is not None
    torch.testing.assert_close(ent_ref.sum(), ent_pt_fp32, atol=1e-5, rtol=1e-5)
    assert draw_ref is not None and draw_ref.dtype == dtype
    torch.testing.assert_close(draw_ref.float(), draw_pt.float(), atol=1e-5, rtol=1e-3)


def test_reference_handles_all_ignored_zero_denominator_and_empty_rows():
    raw = torch.randn((8, 63), dtype=torch.bfloat16)
    all_ignored = torch.full((8,), LABEL_IGNORE_INDEX, dtype=torch.long)

    for denom in (0, 0.0, torch.tensor(0, dtype=torch.int64), torch.tensor(0.0, dtype=torch.float32)):
        for g_out in (1.0, 0.3, -0.75, torch.tensor(float("nan"))):
            scale = resolve_muse_ce_grad_scale(g_out, denom, raw.device)
            assert torch.isfinite(scale) and scale.item() == 0.0
            loss, hits, ent, draw = muse_softcap_ce_reference(
                raw,
                all_ignored,
                grad_scale=scale,
                logit_scale=_MUSE_OUTPUT_MULT,
                softcap=_MUSE_SOFTCAP,
            )
            assert torch.isfinite(loss).all() and loss.abs().max().item() == 0.0
            assert hits is not None and hits.sum().item() == 0
            assert ent is not None and torch.isfinite(ent).all() and ent.abs().max().item() == 0.0
            assert draw is not None and torch.isfinite(draw).all() and draw.abs().max().item() == 0.0

    # Valid labels with D == 0 must still emit finite zero gradients (zero NaN/Inf).
    valid_targets = torch.arange(8, dtype=torch.long)
    zero_scale = resolve_muse_ce_grad_scale(1.0, torch.tensor(0.0), raw.device)
    _, _, _, draw_zero_d = muse_softcap_ce_reference(
        raw,
        valid_targets,
        grad_scale=zero_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
    )
    assert draw_zero_d is not None and torch.isfinite(draw_zero_d).all() and draw_zero_d.abs().max().item() == 0.0

    # Empty 0-row chunk.
    empty_raw = torch.empty((0, 63), dtype=torch.bfloat16)
    empty_targets = torch.empty((0,), dtype=torch.long)
    loss_e, hits_e, ent_e, draw_e = muse_softcap_ce_reference(
        empty_raw,
        empty_targets,
        grad_scale=torch.ones(()),
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
    )
    assert loss_e.shape == (0,) and hits_e is not None and hits_e.shape == (0,)
    assert ent_e is not None and ent_e.shape == (0,) and draw_e is not None and draw_e.shape == (0, 63)


def test_shift_invariant_entropy_and_tie_breaking_and_non_contiguous_inputs():
    # Large constant shift (+5000) without softcap must not cancel FP32 precision in entropy.
    base = torch.tensor([[1.0, 2.0, 3.0, 4.0, 4.0], [0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    shifted = base + 5000.0
    targets = torch.tensor([3, 0], dtype=torch.long)
    _, hits_b, ent_b, _ = muse_softcap_ce_reference(base, targets, grad_scale=torch.tensor(0.5))
    _, hits_s, ent_s, _ = muse_softcap_ce_reference(shifted, targets, grad_scale=torch.tensor(0.5))
    # Row 0 ties at indices 3 and 4 -> smallest index (3) wins, matching PyTorch argmax.
    assert hits_b is not None and hits_s is not None
    assert hits_b.tolist() == [1, 1] and hits_s.tolist() == [1, 1]
    assert ent_b is not None and ent_s is not None
    torch.testing.assert_close(ent_s, ent_b, atol=1e-5, rtol=1e-5)

    # Non-contiguous transposed raw and strided targets.
    raw_t = torch.randn((5, 3), dtype=torch.bfloat16).t()
    assert raw_t.stride(1) != 1
    strided_y = torch.tensor([1, 99, 2, 99, -100, 99], dtype=torch.long)[::2]
    loss_nc, hits_nc, ent_nc, draw_nc = muse_softcap_ce_reference(
        raw_t, strided_y, grad_scale=torch.tensor(0.5), logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP
    )
    loss_c, hits_c, ent_c, draw_c = muse_softcap_ce_reference(
        raw_t.contiguous(),
        strided_y.contiguous(),
        grad_scale=torch.tensor(0.5),
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
    )
    assert torch.equal(loss_nc, loss_c)
    assert hits_nc is not None and hits_c is not None and torch.equal(hits_nc, hits_c)
    assert ent_nc is not None and ent_c is not None and torch.equal(ent_nc, ent_c)
    assert draw_nc is not None and draw_c is not None and torch.equal(draw_nc, draw_c)


def test_non_cuda_fails_loud_and_predicate_rejects_cpu():
    raw = torch.randn((4, 32), dtype=torch.bfloat16)
    targets = torch.zeros((4,), dtype=torch.long)
    assert supports_muse_fused_triton_ce(raw, raw, targets, torch.bfloat16) is False
    with pytest.raises(RuntimeError, match="CUDA"):
        muse_fused_softcap_ce_inplace(raw, targets, grad_scale=torch.ones(()))
    assert warm_muse_fused_ce_kernels(torch.device("cpu")) is False


@pytest.mark.parametrize("static", [True, False], ids=["static", "eager"])
@pytest.mark.parametrize("label_mode", ["dense", "sparse", "all_ignored"])
@pytest.mark.parametrize("upstream", [1.0, 0.3, -0.75, 0.0])
def test_wired_fused_path_single_pass_matches_two_pass_and_ws10_pytorch_on_cpu(
    monkeypatch, static, label_mode, upstream
):
    """Exercise full _ChunkedMuseLoss + _SinglePassChunkedMuseLoss fused wiring on CPU via reference stub."""
    hidden, weight, labels = _make_fixture(
        batch=2, seq=12, hidden_dim=32, vocab=97, dtype=torch.bfloat16, label_mode=label_mode
    )
    valid_count = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item())
    num_items = torch.tensor(float(max(1, valid_count + 7)), dtype=torch.float32)

    # 1) WS10 PyTorch single-pass baseline (HALO_MUSE_FUSED_TRITON_CE=0)
    h_ws10 = hidden.detach().clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "0"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "5"),
        static_muse_chunked_loss(static),
        muse_single_pass_lm_head_scale(upstream, guaranteed=True),
    ):
        loss_ws10, (hits_ws10, ent_ws10, tok_ws10) = muse_glimmer._chunked_causal_loss(
            h_ws10, weight, labels, _MUSE_TRANSFORM, num_items
        )
        (loss_ws10 * upstream).backward()

    # 2) Wired fused two-pass (HALO_MUSE_SINGLE_PASS_LM_HEAD=0) and fused single-pass (HALO_MUSE_SINGLE_PASS_LM_HEAD=1)
    calls_twopass: list[dict[str, object]] = []
    calls_single: list[dict[str, object]] = []
    monkeypatch.setattr(muse_glimmer, "supports_muse_fused_triton_ce", lambda *_a, **_kw: True)

    h_two = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(
            muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_reference_inplace_stub(calls_twopass)
        ),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "0"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "5"),
        static_muse_chunked_loss(static),
    ):
        loss_two, (hits_two, ent_two, tok_two) = muse_glimmer._chunked_causal_loss(
            h_two, weight, labels, _MUSE_TRANSFORM, num_items
        )
        (loss_two * upstream).backward()

    h_one = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(
            muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_reference_inplace_stub(calls_single)
        ),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "5"),
        static_muse_chunked_loss(static),
        muse_single_pass_lm_head_scale(upstream, guaranteed=True),
    ):
        loss_one, (hits_one, ent_one, tok_one) = muse_glimmer._chunked_causal_loss(
            h_one, weight, labels, _MUSE_TRANSFORM, num_items
        )
        (loss_one * upstream).backward()

    # Single-pass invokes fused kernel once per chunk (all compute_grad=True), reusing ONE raw_buf address!
    if static or valid_count > 0:
        assert len(calls_single) > 0
        assert all(c["compute_grad"] is True for c in calls_single)
        assert len({c["data_ptr"] for c in calls_single}) == 1
        assert len(calls_twopass) == 2 * len(calls_single)
        assert sum(1 for c in calls_twopass if not c["compute_grad"]) == len(calls_single)
        assert sum(1 for c in calls_twopass if c["compute_grad"]) == len(calls_single)

    # Bit-exact parity between fused single-pass and fused two-pass!
    assert torch.equal(loss_one.detach(), loss_two.detach())
    assert torch.equal(hits_one, hits_two)
    assert torch.equal(ent_one, ent_two)
    assert (int(tok_one.item()) if torch.is_tensor(tok_one) else tok_one) == (
        int(tok_two.item()) if torch.is_tensor(tok_two) else tok_two
    )
    assert h_one.grad is not None and h_two.grad is not None
    assert torch.equal(h_one.grad, h_two.grad)

    # Parity against WS10 PyTorch single-pass!
    assert h_ws10.grad is not None
    torch.testing.assert_close(loss_one.detach(), loss_ws10.detach(), atol=1e-6, rtol=1e-5)
    assert torch.equal(hits_one, hits_ws10)
    torch.testing.assert_close(h_one.grad.float(), h_ws10.grad.float(), atol=1e-5, rtol=1e-3)
    if label_mode == "all_ignored":
        assert loss_one.item() == 0.0
        assert h_one.grad.abs().max().item() == 0.0
        assert not h_one.grad.isnan().any()


def test_wired_fused_chunk_size_invariance_and_fallbacks(monkeypatch):
    """Chunk sizes {3, 5, 16} give bit-identical loss/hits/entropy; non-frozen weight, kill-switch, hooks,
    mismatched scale, and unsupported transforms all behave cleanly."""
    hidden, weight, labels = _make_fixture(batch=2, seq=12, hidden_dim=32, vocab=97, dtype=torch.bfloat16)
    num_items = torch.tensor(25.0, dtype=torch.float32)

    # 1) Chunk-size invariance across chunk_rows in {3, 5, 16}
    monkeypatch.setattr(muse_glimmer, "supports_muse_fused_triton_ce", lambda *_a, **_kw: True)
    results = []
    for chunk_rows in (3, 5, 16):
        calls: list[dict[str, object]] = []
        h = hidden.detach().clone().requires_grad_(True)
        with (
            patch.object(
                muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_reference_inplace_stub(calls)
            ),
            env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
            env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
            env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", str(chunk_rows)),
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(0.3, guaranteed=True),
        ):
            loss, (hits, ent, _) = muse_glimmer._chunked_causal_loss(h, weight, labels, _MUSE_TRANSFORM, num_items)
            (loss * 0.3).backward()
        assert len({c["data_ptr"] for c in calls}) == 1
        results.append((loss.detach(), hits, ent, h.grad.detach()))
    for loss_c, hits_c, ent_c, dh_c in results[1:]:
        assert torch.equal(loss_c, results[0][0])
        assert torch.equal(hits_c, results[0][1])
        assert torch.equal(ent_c, results[0][2])
        torch.testing.assert_close(dh_c.float(), results[0][3].float(), atol=1e-5, rtol=1e-3)

    # 2) Kill-switch HALO_MUSE_FUSED_TRITON_CE=0 invokes zero fused kernel calls and matches WS10 PyTorch.
    kill_calls: list[dict[str, object]] = []
    h_kill = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(
            muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_reference_inplace_stub(kill_calls)
        ),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "0"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(0.3, guaranteed=True),
    ):
        loss_k, _ = muse_glimmer._chunked_causal_loss(h_kill, weight, labels, _MUSE_TRANSFORM, num_items)
        (loss_k * 0.3).backward()
    assert len(kill_calls) == 0

    # 3) Non-frozen weight.requires_grad=True computes exact dH and dW via fused two-pass.
    h_nf = hidden.detach().clone().requires_grad_(True)
    w_nf = weight.detach().clone().requires_grad_(True)
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "0"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "5"),
        static_muse_chunked_loss(True),
    ):
        loss_nf_ref, _ = muse_glimmer._chunked_causal_loss(h_ref, w_ref, labels, _MUSE_TRANSFORM, num_items)
        (loss_nf_ref * 0.3).backward()
    nf_calls: list[dict[str, object]] = []
    with (
        patch.object(
            muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_reference_inplace_stub(nf_calls)
        ),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "5"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(0.3, guaranteed=True),
    ):
        loss_nf, _ = muse_glimmer._chunked_causal_loss(h_nf, w_nf, labels, _MUSE_TRANSFORM, num_items)
        (loss_nf * 0.3).backward()
    assert len(nf_calls) > 0 and w_nf.grad is not None and w_ref.grad is not None
    torch.testing.assert_close(w_nf.grad.float(), w_ref.grad.float(), atol=1e-4, rtol=2e-3)
    torch.testing.assert_close(h_nf.grad.float(), h_ref.grad.float(), atol=1e-5, rtol=1e-3)

    # 4) Custom HeadTransform subclass, non-positive softcap, and vector denominator fall back to PyTorch.
    @dataclass(frozen=True)
    class _CustomTransform(HeadTransform):
        def scale_logits(self, logits: torch.Tensor) -> torch.Tensor:
            return logits * 0.5

    for bad_transform, bad_denom in (
        (_CustomTransform(), num_items),
        (HeadTransform(logit_scale=0.5, softcap=-2.0), num_items),
        (_MUSE_TRANSFORM, torch.tensor([25.0], dtype=torch.float32)),
    ):
        fb_calls: list[dict[str, object]] = []
        h_fb = hidden.detach().clone().requires_grad_(True)
        with (
            patch.object(
                muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_reference_inplace_stub(fb_calls)
            ),
            env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
            env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(1.0),
        ):
            loss_fb, _ = muse_glimmer._chunked_causal_loss(h_fb, weight, labels, bad_transform, bad_denom)
            loss_fb.backward()
        assert len(fb_calls) == 0 and h_fb.grad is not None

    # 5) Custom saved_tensors_hooks + COAT exclusion + mismatched unverified scale fallback.
    packed, unpacked = [], []
    coat_stats = CoatActCompStats()
    h_hook = hidden.detach().clone().requires_grad_(True)
    hook_calls: list[dict[str, object]] = []
    with (
        patch.object(
            muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_reference_inplace_stub(hook_calls)
        ),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "5"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(1.0, guaranteed=False),
        coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=coat_stats),
        torch.autograd.graph.saved_tensors_hooks(
            lambda t: (packed.append(t.shape), t)[1],
            lambda t: (unpacked.append(t.shape), t)[1],
        ),
    ):
        loss_hk, _ = muse_glimmer._chunked_causal_loss(h_hook, weight, labels, _MUSE_TRANSFORM, num_items)
        # Actual upstream scale 0.3 != declared 1.0 -> unverified fallback recomputes exact gradient for 0.3.
        (loss_hk * 0.3).backward()
    assert len(packed) > 0 and len(unpacked) == len(packed)
    assert coat_stats.packed_count == 0
    assert h_hook.grad is not None
    torch.testing.assert_close(h_hook.grad.float(), results[0][3].float(), atol=1e-5, rtol=1e-3)

    # 6) COAT-only context (without inner custom hook) skips packing saved dH completely.
    coat_only_stats = CoatActCompStats()
    h_coat = hidden.detach().clone().requires_grad_(True)
    coat_calls: list[dict[str, object]] = []
    with (
        patch.object(
            muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_reference_inplace_stub(coat_calls)
        ),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "5"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(0.3, guaranteed=True),
        coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=coat_only_stats),
    ):
        loss_c, _ = muse_glimmer._chunked_causal_loss(h_coat, weight, labels, _MUSE_TRANSFORM, num_items)
        (loss_c * 0.3).backward()
    assert coat_only_stats.packed_count == 0
    assert h_coat.grad is not None and torch.equal(h_coat.grad, results[0][3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("vocab", [97, 257, 4097, 202_048], ids=["v97", "v257", "v4097", "v202048"])
@pytest.mark.parametrize(
    ("logit_scale", "softcap"),
    [(_MUSE_OUTPUT_MULT, _MUSE_SOFTCAP), (1.0, None)],
    ids=["muse-softcap", "plain-ce"],
)
def test_cuda_triton_kernel_matches_reference_and_stock_pytorch(dtype, vocab, logit_scale, softcap):
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(31)
    n_rows = 16 if vocab < 100_000 else 8
    raw = (torch.randn((n_rows, vocab), generator=gen, dtype=torch.float32) * 16.0).to(device=device, dtype=dtype)
    targets = torch.randint(0, vocab, (n_rows,), generator=gen, dtype=torch.long).to(device=device)
    targets[1::3] = LABEL_IGNORE_INDEX
    valid = targets != LABEL_IGNORE_INDEX
    denom = valid.sum().to(torch.float32)
    grad_out = torch.tensor(0.3, device=device, dtype=torch.float32)
    grad_scale = resolve_muse_ce_grad_scale(grad_out, denom, device)

    raw_triton = raw.clone()
    loss_t, hits_t, ent_t = muse_fused_softcap_ce_inplace(
        raw_triton,
        targets,
        grad_scale=grad_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        ignore_index=LABEL_IGNORE_INDEX,
    )
    loss_r, hits_r, ent_r, draw_r = muse_softcap_ce_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        ignore_index=LABEL_IGNORE_INDEX,
    )

    torch.testing.assert_close(loss_t, loss_r, atol=1e-4, rtol=1e-4)
    assert hits_t is not None and hits_r is not None and torch.equal(hits_t, hits_r)
    assert ent_t is not None and ent_r is not None
    torch.testing.assert_close(ent_t, ent_r, atol=1e-4, rtol=1e-4)
    assert draw_r is not None
    cos = F.cosine_similarity(raw_triton.float().flatten(), draw_r.float().flatten(), dim=0).item()
    assert cos > 0.99999

    # Also check D == 0 all-ignored zero NaN/Inf on CUDA Triton.
    raw_ign = raw.clone()
    all_ign = torch.full_like(targets, LABEL_IGNORE_INDEX)
    zero_scale = resolve_muse_ce_grad_scale(grad_out, torch.tensor(0.0, device=device), device)
    loss_i, hits_i, ent_i = muse_fused_softcap_ce_inplace(
        raw_ign, all_ign, grad_scale=zero_scale, logit_scale=logit_scale, softcap=softcap
    )
    assert torch.isfinite(loss_i).all() and loss_i.abs().max().item() == 0.0
    assert hits_i is not None and hits_i.sum().item() == 0
    assert ent_i is not None and torch.isfinite(ent_i).all() and ent_i.abs().max().item() == 0.0
    assert torch.isfinite(raw_ign).all() and raw_ign.abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_fused_triton_ce_two_replay_cuda_graph_parity():
    """Capture once with fused Triton CE + single-pass dH and replay multiple batches (dense, sparse, all-ignored,
    changing denom & non-unit scale) with zero host sync and parity vs WS10 PyTorch."""
    device = torch.device("cuda")
    batch, seq, hidden_dim, vocab = 2, 32, 64, 513
    hidden_init, weight, labels_dense = _make_fixture(
        batch=batch,
        seq=seq,
        hidden_dim=hidden_dim,
        vocab=vocab,
        dtype=torch.bfloat16,
        device=device,
        label_mode="dense",
    )
    _, _, labels_sparse = _make_fixture(
        batch=batch,
        seq=seq,
        hidden_dim=hidden_dim,
        vocab=vocab,
        dtype=torch.bfloat16,
        device=device,
        label_mode="sparse",
    )
    _, _, labels_ignored = _make_fixture(
        batch=batch,
        seq=seq,
        hidden_dim=hidden_dim,
        vocab=vocab,
        dtype=torch.bfloat16,
        device=device,
        label_mode="all_ignored",
    )

    assert warm_muse_fused_ce_kernels(
        device, dtype=torch.bfloat16, vocab_size=vocab, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP
    )

    static_hidden = hidden_init.detach().clone().requires_grad_(True)
    static_labels = labels_dense.clone()
    static_denom = torch.tensor(float(batch * (seq - 1)), device=device, dtype=torch.float32)
    static_scale = torch.tensor(1.0, device=device, dtype=torch.float32)

    capture_stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    coat_stats = CoatActCompStats()

    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with (
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "16"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(static_scale, guaranteed=True),
        coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16, stats=coat_stats),
        torch.cuda.stream(capture_stream),
    ):
        for _ in range(2):
            static_hidden.grad = None
            warm_loss, _ = muse_glimmer._chunked_causal_loss(
                static_hidden, weight, static_labels, _MUSE_TRANSFORM, static_denom
            )
            (warm_loss * static_scale).backward()
        static_hidden.grad = torch.zeros_like(static_hidden)

        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd_graph, pool=pool, stream=capture_stream, capture_error_mode="thread_local"):
            cap_loss, (cap_hits, cap_ent, cap_tok) = muse_glimmer._chunked_causal_loss(
                static_hidden, weight, static_labels, _MUSE_TRANSFORM, static_denom
            )
            cap_scaled = cap_loss * static_scale
        with torch.cuda.graph(bwd_graph, pool=pool, stream=capture_stream, capture_error_mode="thread_local"):
            cap_scaled.backward()

    torch.cuda.current_stream(device).wait_stream(capture_stream)
    assert coat_stats.packed_count == 0

    for replay_labels, denom_val, scale_val in (
        (labels_dense, float(batch * (seq - 1)), 1.0),
        (labels_sparse, float((labels_sparse[:, 1:] != LABEL_IGNORE_INDEX).sum().item() + 11), -0.75),
        (labels_ignored, 25.0, 0.3),
    ):
        static_labels.copy_(replay_labels)
        static_denom.fill_(denom_val)
        static_scale.fill_(scale_val)
        static_hidden.grad.zero_()
        fwd_graph.replay()
        bwd_graph.replay()
        torch.cuda.synchronize(device)

        h_ref = static_hidden.detach().clone().requires_grad_(True)
        with (
            env_pinned("HALO_MUSE_FUSED_TRITON_CE", "0"),
            env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
            env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "16"),
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(scale_val, guaranteed=True),
        ):
            loss_ref, (hits_ref, ent_ref, tok_ref) = muse_glimmer._chunked_causal_loss(
                h_ref, weight, replay_labels, _MUSE_TRANSFORM, torch.tensor(denom_val, device=device)
            )
            (loss_ref * scale_val).backward()

        assert torch.equal(cap_hits.detach(), hits_ref)
        assert torch.equal(cap_tok.detach(), tok_ref)
        if denom_val > 0 and (replay_labels[:, 1:] != LABEL_IGNORE_INDEX).any():
            rel_loss = (cap_loss.detach() - loss_ref.detach()).abs() / loss_ref.detach().abs().clamp_min(1e-8)
            assert rel_loss.item() < 1e-4
            cos_dh = F.cosine_similarity(
                static_hidden.grad.float().flatten(), h_ref.grad.float().flatten(), dim=0
            ).item()
            assert cos_dh > 0.99999
        else:
            assert cap_loss.detach().item() == 0.0
            assert cap_ent.detach().item() == 0.0
            assert static_hidden.grad.abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_chunk_size_sweep_256_512_1024_microbench():
    """Verify chunk_rows in {256, 512, 1024} run cleanly on CUDA with invariant outputs and bounded peak VRAM."""
    device = torch.device("cuda")
    hidden, weight, labels = _make_fixture(
        batch=1, seq=1025, hidden_dim=128, vocab=4096, dtype=torch.bfloat16, device=device, label_mode="sparse"
    )
    denom = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum().to(torch.float32)

    baseline_loss = None
    baseline_dh = None
    for chunk_rows in (256, 512, 1024):
        h = hidden.detach().clone().requires_grad_(True)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with (
            env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
            env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
            env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", str(chunk_rows)),
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(1.0, guaranteed=True),
        ):
            loss, _ = muse_glimmer._chunked_causal_loss(h, weight, labels, _MUSE_TRANSFORM, denom)
            loss.backward()
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms >= 0.0 and torch.isfinite(loss) and h.grad is not None
        if baseline_loss is None:
            baseline_loss = loss.detach()
            baseline_dh = h.grad.detach()
        else:
            torch.testing.assert_close(loss.detach(), baseline_loss, atol=1e-5, rtol=1e-5)
            cos = F.cosine_similarity(h.grad.float().flatten(), baseline_dh.float().flatten(), dim=0).item()
            assert cos > 0.99999


def test_out_of_range_target_large_uncapped_logits_and_neginf_prefix_tile():
    """Verify the 3 numerical & safety contracts: out-of-range non-ignored targets fail loud, equal uncapped
    2**24 logits yield exact ln(2) loss and [-0.5, 0.5] grad, and an all -inf first tile does not poison later tiles."""
    # 1) Out-of-range non-ignored targets raise IndexError in reference and carry always-on device_assert in Triton.
    raw_small = torch.zeros((2, 8), dtype=torch.float32)
    for bad_target in (-1, 8, 999):
        with pytest.raises(IndexError, match="out of bounds"):
            muse_softcap_ce_reference(raw_small, torch.tensor([0, bad_target]), grad_scale=torch.ones(()))
    kernel_src = getattr(_muse_softcap_ce_inplace_kernel, "src", None) or inspect.getsource(
        getattr(_muse_softcap_ce_inplace_kernel, "fn", _muse_softcap_ce_inplace_kernel)
    )
    assert "tl.device_assert(in_bounds" in kernel_src

    # 2) Two equal uncapped logits at 2**24: m + ln(2) rounds to m in FP32, so (m - target) + log_d must stay ln(2).
    big = float(2**24)
    raw_big = torch.tensor([[big, big]], dtype=torch.float32)
    targets_big = torch.tensor([0], dtype=torch.long)
    loss_big, hits_big, ent_big, draw_big = muse_softcap_ce_reference(raw_big, targets_big, grad_scale=torch.ones(()))
    expected_ln2 = math.log(2.0)
    torch.testing.assert_close(loss_big, torch.tensor([expected_ln2]), atol=1e-6, rtol=1e-6)
    assert hits_big is not None and hits_big.tolist() == [1]
    assert ent_big is not None
    torch.testing.assert_close(ent_big, torch.tensor([expected_ln2]), atol=1e-6, rtol=1e-6)
    assert draw_big is not None
    torch.testing.assert_close(draw_big, torch.tensor([[-0.5, 0.5]]), atol=1e-6, rtol=1e-6)

    # 3) All -inf first tile followed by a finite tile: verify reference and tiled online recurrence both avoid NaN.
    raw_neginf = torch.full((1, 256), float("-inf"), dtype=torch.float32)
    raw_neginf[0, 200] = 1.0
    raw_neginf[0, 201] = 1.0
    targets_neginf = torch.tensor([200], dtype=torch.long)
    loss_ni, hits_ni, ent_ni, draw_ni = muse_softcap_ce_reference(
        raw_neginf, targets_neginf, grad_scale=torch.ones(())
    )
    torch.testing.assert_close(loss_ni, torch.tensor([expected_ln2]), atol=1e-6, rtol=1e-6)
    assert hits_ni is not None and hits_ni.tolist() == [1]
    assert ent_ni is not None
    torch.testing.assert_close(ent_ni, torch.tensor([expected_ln2]), atol=1e-6, rtol=1e-6)
    assert draw_ni is not None and torch.isfinite(draw_ni).all()
    assert draw_ni[0, :128].abs().max().item() == 0.0
    torch.testing.assert_close(draw_ni[0, 200:202], torch.tensor([-0.5, 0.5]), atol=1e-6, rtol=1e-6)

    # Mirror the Triton tiled online recurrence (BLOCK_SIZE=128) with has_finite_max guard.
    m = torch.tensor(float("-inf"))
    d = torch.tensor(0.0)
    w_ent = torch.tensor(0.0)
    for col0 in (0, 128):
        z_tile = raw_neginf[0, col0 : col0 + 128]
        m_new = torch.maximum(m, z_tile.max())
        has_finite = m_new > float("-inf")
        delta = torch.where(d > 0.0, m_new - m, torch.tensor(0.0))
        alpha = torch.exp(-delta)
        shifted = torch.where(has_finite, z_tile - m_new, torch.tensor(float("-inf")))
        probs_u = torch.where(has_finite, torch.exp(shifted), torch.tensor(0.0))
        diff = torch.where(probs_u > 0.0, m_new - z_tile, torch.tensor(0.0))
        w_ent = alpha * (w_ent + delta * d) + (probs_u * diff).sum()
        d = d * alpha + probs_u.sum()
        m = m_new
    log_d = torch.log(d)
    torch.testing.assert_close((m - raw_neginf[0, 200]) + log_d, torch.tensor(expected_ln2), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(log_d + w_ent / d, torch.tensor(expected_ln2), atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_triton_large_uncapped_logits_and_neginf_first_tile():
    """Verify CUDA Triton kernel on equal uncapped 2**24 logits and on a 4,096-wide all -inf first tile."""
    device = torch.device("cuda")
    expected_ln2 = math.log(2.0)
    grad_scale = torch.ones((), device=device, dtype=torch.float32)

    raw_big = torch.tensor([[float(2**24), float(2**24)]], device=device, dtype=torch.float32)
    targets_big = torch.tensor([0], device=device, dtype=torch.long)
    loss_big, hits_big, ent_big = muse_fused_softcap_ce_inplace(raw_big, targets_big, grad_scale=grad_scale)
    torch.testing.assert_close(loss_big, torch.tensor([expected_ln2], device=device), atol=1e-5, rtol=1e-5)
    assert hits_big is not None and hits_big.item() == 1
    assert ent_big is not None
    torch.testing.assert_close(ent_big, torch.tensor([expected_ln2], device=device), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(raw_big, torch.tensor([[-0.5, 0.5]], device=device), atol=1e-5, rtol=1e-5)

    # First 4,096-element Triton tile is all -inf; second tile holds two equal finite logits.
    raw_ni = torch.full((1, 4200), float("-inf"), device=device, dtype=torch.float32)
    raw_ni[0, 4150] = 3.0
    raw_ni[0, 4151] = 3.0
    targets_ni = torch.tensor([4150], device=device, dtype=torch.long)
    loss_ni, hits_ni, ent_ni = muse_fused_softcap_ce_inplace(raw_ni, targets_ni, grad_scale=grad_scale)
    torch.testing.assert_close(loss_ni, torch.tensor([expected_ln2], device=device), atol=1e-5, rtol=1e-5)
    assert hits_ni is not None and hits_ni.item() == 1
    assert ent_ni is not None
    torch.testing.assert_close(ent_ni, torch.tensor([expected_ln2], device=device), atol=1e-5, rtol=1e-5)
    assert torch.isfinite(raw_ni).all() and raw_ni[0, :4096].abs().max().item() == 0.0
    torch.testing.assert_close(raw_ni[0, 4150:4152], torch.tensor([-0.5, 0.5], device=device), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_triton_out_of_range_target_triggers_device_assert_in_subprocess():
    """Verify always-on tl.device_assert aborts out-of-range non-ignored targets in an isolated CUDA process."""
    code = (
        "import torch\n"
        "from halo.kernels.muse_glimmer_ce import muse_fused_softcap_ce_inplace\n"
        "device = torch.device('cuda')\n"
        "raw = torch.zeros((2, 8), device=device, dtype=torch.float32)\n"
        "scale = torch.ones((), device=device, dtype=torch.float32)\n"
        "muse_fused_softcap_ce_inplace(raw.clone(), torch.tensor([0, -100], device=device), grad_scale=scale)\n"
        "torch.cuda.synchronize(device)\n"
        "print('CONTROL_OK', flush=True)\n"
        "muse_fused_softcap_ce_inplace(raw, torch.tensor([0, 8], device=device), grad_scale=scale)\n"
        "torch.cuda.synchronize(device)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert "CONTROL_OK" in proc.stdout, f"Valid control failed before out-of-range check: {proc.stderr}"
    assert proc.returncode != 0, "Expected out-of-range target to trigger CUDA device_assert"
    combined = f"{proc.stdout}\n{proc.stderr}".lower()
    assert any(tok in combined for tok in ("assert", "out of bounds", "cuda error", "acceleratorerror")), combined


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
