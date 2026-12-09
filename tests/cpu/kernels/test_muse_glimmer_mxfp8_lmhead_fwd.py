"""CPU and SM120 CUDA tests for unpadded QuACK MXFP8 LM-head forward on Muse Glimmer."""

from __future__ import annotations

import gc
import inspect
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_pinned, muse_lm_head_fwd_lowp_mode
from halo.kernels import sm120_dense_lowp
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_ce import (
    MUSE_CE_SPLIT_TOP_K,
    muse_lm_head_add_target_rows_reference,
    muse_softcap_ce_reference,
    muse_softcap_ce_split_reference,
    resolve_muse_ce_grad_scale,
)
from halo.kernels.sm120_dense_lowp import (
    _MXFP8_BLOCK_SIZE,
    _MXFP8_K_ALIGN,
    _quantize_2d_mxfp8_blocked_kernel,
    clear_sm120_dense_weight_cache,
    dequantize_mxfp8_blocked_ref,
    dequantize_nvfp4_blocked_ref,
    estimate_sm120_mxfp8_matrix_bytes,
    evict_sm120_mxfp8_fwd_weight,
    get_or_build_sm120_mxfp8_fwd_weight,
    is_sm120_cuda_device,
    pin_sm120_mxfp8_fwd_weight,
    quantize_2d_mxfp8_cuda,
    quantize_mxfp8_blocked_ref,
    quantize_nvfp4_blocked_ref,
    supports_sm120_mxfp8_fwd_only_weight,
    warm_sm120_mxfp8_fwd_gemm,
)
from halo.kernels.sm120_wt_stream import QuantizedMatrix
from halo.models.head_transform import HeadTransform
from halo.models.upstream import muse_glimmer
from halo.models.upstream.muse_glimmer import (
    muse_single_pass_lm_head_scale,
    release_muse_mxfp8_fwd_captured_pins,
    static_muse_chunked_loss,
    warm_muse_lm_head_mxfp8_fwd,
)

_MUSE_OUTPUT_MULT = 0.19611613513818404
_MUSE_SOFTCAP = 20.0
_MUSE_TRANSFORM = HeadTransform(logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP)


def _make_ce_bf16_stub(calls: list[dict[str, object]]):
    def _bf16_stub(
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
        calls.append({"shape": tuple(raw.shape), "raw_ptr": raw.data_ptr()})
        loss, hits, ent, d_raw = muse_softcap_ce_reference(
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
        if return_entropy and ent is not None and entropy_out is not None:
            entropy_out.copy_(ent)
            ent = entropy_out
        if return_hits and hits is not None and hits_out is not None:
            hits_out.copy_(hits)
            hits = hits_out
        return loss, hits if return_hits else None, ent if return_entropy else None

    return _bf16_stub


def _make_mxfp8_fwd_cpu_stubs(calls: list[dict[str, object]]):
    def _quant_stub(x_2d, *, q_out=None, sf_out=None):
        q_f8, sf_u8 = quantize_mxfp8_blocked_ref(x_2d)
        if q_out is not None:
            q_out.copy_(q_f8)
            q_f8 = q_out
        if sf_out is not None:
            dst = sf_out.view(torch.uint8) if sf_out.dtype != torch.uint8 else sf_out
            dst.copy_(sf_u8)
            sf_u8 = dst
        return q_f8, sf_u8.view(torch.float8_e8m0fnu)

    def _mm_stub(a_qdata, a_scale, b_q, *, out_dtype=torch.bfloat16, out=None):
        calls.append(
            {
                "a_shape": tuple(a_qdata.shape),
                "b_shape": tuple(b_q.qdata.shape),
                "a_q_ptr": a_qdata.data_ptr(),
                "a_sf_ptr": a_scale.data_ptr(),
                "out_ptr": None if out is None else out.data_ptr(),
            }
        )
        a_f32 = dequantize_mxfp8_blocked_ref(a_qdata, a_scale)
        b_f32 = dequantize_mxfp8_blocked_ref(b_q.qdata, b_q.scale)
        res = torch.mm(a_f32, b_f32.t()).to(out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    return _quant_stub, _mm_stub


def test_env_knob_parsing_and_muse_unpadded_shape_and_footprint():
    with env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", ""):
        assert muse_lm_head_fwd_lowp_mode() == "mxfp8"
    for off_val in ("0", "off", "OFF", "false", "no", "none", "bf16"):
        with env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", off_val):
            assert muse_lm_head_fwd_lowp_mode() == "off"
    for on_val in ("1", "on", "true", "yes", "auto", "mxfp8", "MXFP8", "fp8"):
        with env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", on_val):
            assert muse_lm_head_fwd_lowp_mode() == "mxfp8"
    with env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "bogus_mode"):
        assert muse_lm_head_fwd_lowp_mode() == "mxfp8"

    # Muse Glimmer N=202,048 is unpadded (N % 32 == 0, N % 64 == 0, N % 128 == 64), K=6,656 aligns to 128.
    vocab, hidden = 202_048, 6_656
    assert vocab % _MXFP8_BLOCK_SIZE == 0
    assert vocab % 64 == 0
    assert vocab % 128 == 64
    assert hidden % _MXFP8_K_ALIGN == 0
    expected_bytes = vocab * hidden + ((vocab + 127) // 128) * (hidden // 128) * 512
    assert estimate_sm120_mxfp8_matrix_bytes(vocab, hidden) == expected_bytes == 1_386_870_784

    # CPU tensors are cleanly rejected by predicates and warmups.
    w_cpu = torch.zeros((192, 128), dtype=torch.bfloat16)
    assert supports_sm120_mxfp8_fwd_only_weight(w_cpu) is False
    assert get_or_build_sm120_mxfp8_fwd_weight(w_cpu) is None
    assert warm_sm120_mxfp8_fwd_gemm(torch.device("cpu")) is False
    assert warm_muse_lm_head_mxfp8_fwd(w_cpu) is False


def test_supports_predicate_rejects_trainable_unaligned_wrong_dtype_and_alias(monkeypatch):
    class _FakeCudaTensor:
        """Minimal shape/dtype/device wrapper isn't needed; test directly via monkeypatched is_cuda/sm120 checks."""

    monkeypatch.setattr(sm120_dense_lowp, "_HAS_TRITON", True)
    monkeypatch.setattr(sm120_dense_lowp, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(sm120_dense_lowp, "is_sm120_cuda_device", lambda _dev: True)

    # Patch only the is_cuda check by checking real CPU rejections first, then verifying non-device gates.
    w_ok = torch.zeros((192, 128), dtype=torch.bfloat16)
    assert supports_sm120_mxfp8_fwd_only_weight(w_ok) is False  # CPU rejected

    # Verify non-device gates by testing with a mocked CUDA-like predicate path.
    with patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)):
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((192, 128), dtype=torch.bfloat16)) is True
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((96, 256), dtype=torch.bfloat16)) is True
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((202_048, 6_656), dtype=torch.bfloat16)) is True
        # Trainable weight MUST be rejected.
        assert (
            supports_sm120_mxfp8_fwd_only_weight(torch.zeros((192, 128), dtype=torch.bfloat16, requires_grad=True))
            is False
        )
        # Unaligned N or K MUST be rejected.
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((190, 128), dtype=torch.bfloat16)) is False
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((192, 96), dtype=torch.bfloat16)) is False
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((192, 64), dtype=torch.bfloat16)) is False
        # Wrong dtype or rank MUST be rejected.
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((192, 128), dtype=torch.float32)) is False
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((192, 128), dtype=torch.float16)) is False
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((192,), dtype=torch.bfloat16)) is False
        # Mutable storage alias MUST be rejected.
        w_alias = torch.zeros((192, 128), dtype=torch.bfloat16)
        sm120_dense_lowp.register_sm120_mutable_storage_alias(w_alias)
        try:
            assert supports_sm120_mxfp8_fwd_only_weight(w_alias) is False
        finally:
            sm120_dense_lowp.clear_sm120_mutable_storage_alias(w_alias)
        # Non-SM120 device MUST be rejected.
        monkeypatch.setattr(sm120_dense_lowp, "is_sm120_cuda_device", lambda _dev: False)
        assert supports_sm120_mxfp8_fwd_only_weight(torch.zeros((192, 128), dtype=torch.bfloat16)) is False


def test_mxfp8_reference_accuracy_on_muse_softcap_ce_and_bf16_bwd():
    """Pure-PyTorch MXFP8 forward logits + exact BF16 CE & backward dH meets Muse accuracy targets."""
    gen = torch.Generator().manual_seed(3401)
    n_rows, vocab, hidden_dim = 64, 2048, 256
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.04).to(torch.bfloat16)
    hidden = (torch.randn((n_rows, hidden_dim), generator=gen, dtype=torch.float32) * 0.8).to(torch.bfloat16)
    targets = torch.randint(0, vocab, (n_rows,), generator=gen, dtype=torch.int64)
    targets[::8] = LABEL_IGNORE_INDEX
    targets[1] = 0
    targets[2] = vocab - 1
    # Inject sharp SFT peaks so logits span realistic softcap range.
    for r in range(n_rows):
        if int(targets[r].item()) != LABEL_IGNORE_INDEX:
            w_t = weight[targets[r]].float()
            hidden[r] = (hidden[r].float() + 30.0 * w_t / w_t.norm().clamp_min(1e-6)).to(torch.bfloat16)

    denom = (targets != LABEL_IGNORE_INDEX).sum().to(torch.float32)
    grad_scale = resolve_muse_ce_grad_scale(torch.tensor(1.0, dtype=torch.float32), denom, hidden.device)

    raw_bf16 = torch.mm(hidden, weight.t())
    qa, sfa = quantize_mxfp8_blocked_ref(hidden)
    qw, sfw = quantize_mxfp8_blocked_ref(weight)
    raw_mxfp8 = torch.mm(dequantize_mxfp8_blocked_ref(qa, sfa), dequantize_mxfp8_blocked_ref(qw, sfw).t()).to(
        torch.bfloat16
    )

    logit_rel_l2 = ((raw_mxfp8.float() - raw_bf16.float()).norm() / raw_bf16.float().norm()).item()
    logit_cos = F.cosine_similarity(raw_mxfp8.float().flatten(), raw_bf16.float().flatten(), dim=0).item()
    assert logit_rel_l2 < 0.045
    assert logit_cos > 0.999

    loss_b, hits_b, _ent_b, draw_b = muse_softcap_ce_reference(
        raw_bf16, targets, grad_scale=grad_scale, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP
    )
    loss_m, hits_m, _ent_m, draw_m = muse_softcap_ce_reference(
        raw_mxfp8, targets, grad_scale=grad_scale, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP
    )
    assert draw_b is not None and draw_m is not None
    dh_b = torch.mm(draw_b, weight)
    dh_m = torch.mm(draw_m, weight)

    mean_loss_b = (loss_b.sum() / denom).item()
    mean_loss_m = (loss_m.sum() / denom).item()
    loss_rel_diff = abs(mean_loss_m - mean_loss_b) / max(abs(mean_loss_b), 1e-8)
    dh_rel_l2 = ((dh_m.float() - dh_b.float()).norm() / dh_b.float().norm()).item()
    dh_cos = F.cosine_similarity(dh_m.float().flatten(), dh_b.float().flatten(), dim=0).item()
    assert loss_rel_diff < 0.005, f"Expected MXFP8 loss rel diff < 0.5%, got {loss_rel_diff:.5f}"
    assert dh_rel_l2 < 0.025, f"Expected MXFP8 dH relL2 < 2.5%, got {dh_rel_l2:.5f}"
    assert dh_cos > 0.9995
    assert hits_b is not None and hits_m is not None
    assert (hits_b == hits_m).float().mean().item() >= 0.98
    ignored = targets == LABEL_IGNORE_INDEX
    assert dh_m[ignored].abs().max().item() == 0.0


@pytest.mark.parametrize("upstream", [1.0, -0.75, 0.0])
@pytest.mark.parametrize("label_mode", ["sparse_odd_tail", "all_ignored"])
@pytest.mark.parametrize("single_pass", [True, False], ids=["single_pass", "two_pass"])
def test_wired_chunked_loss_mxfp8_fwd_rollback_and_trainable_guard_on_cpu(
    monkeypatch, upstream, label_mode, single_pass
):
    """Exercise full ``_SinglePassChunkedMuseLoss`` & ``_ChunkedMuseLoss`` wiring on CPU with MXFP8 forward stubs:
    default-ON MXFP8 forward, odd-M tail chunks, single scratch reuse, clean ``off`` rollback, and trainable guard."""
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()
    gen = torch.Generator().manual_seed(3402)
    batch, seq, hidden_dim, vocab = 1, 32, 128, 192  # num_rows = 31 (odd tail m=7 with chunk_rows=8)
    hidden = (torch.randn((batch, seq, hidden_dim), generator=gen, dtype=torch.float32) * 0.6).to(torch.bfloat16)
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.12).to(torch.bfloat16)
    if label_mode == "sparse_odd_tail":
        labels = torch.randint(0, vocab, (batch, seq), generator=gen, dtype=torch.int64)
        labels[:, 1::4] = LABEL_IGNORE_INDEX
        labels[0, 1] = 0
        labels[0, 2] = vocab - 1
    else:
        labels = torch.full((batch, seq), LABEL_IGNORE_INDEX, dtype=torch.int64)
    denom = torch.tensor(
        float(max(1, int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item()) + 2)), dtype=torch.float32
    )

    qw, sfw = quantize_mxfp8_blocked_ref(weight)
    fake_w_fwd = QuantizedMatrix(qdata=qw, scale=sfw.view(torch.float8_e8m0fnu), quant_format="mxfp8")

    monkeypatch.setattr(muse_glimmer, "supports_muse_fused_triton_ce", lambda *_a, **_kw: True)
    monkeypatch.setattr(muse_glimmer, "supports_sm120_mxfp8_fwd_only_weight", lambda w: not w.requires_grad)
    monkeypatch.setattr(
        muse_glimmer, "get_or_build_sm120_mxfp8_fwd_weight", lambda w, **_kw: None if w.requires_grad else fake_w_fwd
    )

    ce_calls_bf16: list[dict[str, object]] = []
    ce_calls_mx: list[dict[str, object]] = []
    mx_calls: list[dict[str, object]] = []
    quant_stub, mm_stub = _make_mxfp8_fwd_cpu_stubs(mx_calls)

    sp_flag = "1" if single_pass else "0"

    # 1) BF16 rollback (HALO_MUSE_LM_HEAD_FWD_LOWP=off)
    h_bf16 = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_ce_bf16_stub(ce_calls_bf16)),
        patch.object(muse_glimmer, "quantize_2d_mxfp8_cuda", side_effect=quant_stub),
        patch.object(muse_glimmer, "quack_mxfp8_mm", side_effect=mm_stub),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", sp_flag),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
        env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "off"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "8"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(upstream, guaranteed=True),
    ):
        loss_bf16, (hits_bf16, _ent_bf16, tok_bf16) = muse_glimmer._chunked_causal_loss(
            h_bf16, weight, labels, _MUSE_TRANSFORM, denom
        )
        (loss_bf16 * upstream).backward()

    assert len(mx_calls) == 0 and len(ce_calls_bf16) > 0

    # 2) Default-ON MXFP8 forward (HALO_MUSE_LM_HEAD_FWD_LOWP unset)
    h_mx = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_ce_bf16_stub(ce_calls_mx)),
        patch.object(muse_glimmer, "quantize_2d_mxfp8_cuda", side_effect=quant_stub),
        patch.object(muse_glimmer, "quack_mxfp8_mm", side_effect=mm_stub),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", sp_flag),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
        env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", ""),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "8"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(upstream, guaranteed=True),
    ):
        loss_mx, (hits_mx, _ent_mx, tok_mx) = muse_glimmer._chunked_causal_loss(
            h_mx, weight, labels, _MUSE_TRANSFORM, denom
        )
        (loss_mx * upstream).backward()

    # 31 rows with chunk=8 -> 4 chunks (8, 8, 8, 7); two-pass calls forward + backward = 8 calls.
    expected_calls = 4 if single_pass else 8
    assert len(mx_calls) == expected_calls
    assert [c["a_shape"][0] for c in mx_calls[:4]] == [8, 8, 8, 7]
    # Single persistent MXFP8 scratch reused across every chunk and single raw_buf reused across chunks.
    assert len({c["a_q_ptr"] for c in mx_calls}) == 1
    assert len({c["a_sf_ptr"] for c in mx_calls}) == 1
    assert len({c["out_ptr"] for c in mx_calls[:4]}) == 1
    assert torch.equal(tok_mx, tok_bf16)
    assert h_mx.grad is not None and h_bf16.grad is not None

    if label_mode == "all_ignored" or upstream == 0.0:
        assert h_mx.grad.abs().max().item() == 0.0
        assert not h_mx.grad.isnan().any()
        if label_mode == "all_ignored":
            assert loss_mx.item() == 0.0
    else:
        loss_rel = abs(loss_mx.item() - loss_bf16.item()) / max(abs(loss_bf16.item()), 1e-8)
        dh_rel = ((h_mx.grad.float() - h_bf16.grad.float()).norm() / h_bf16.grad.float().norm()).item()
        assert loss_rel < 0.01
        assert dh_rel < 0.03
        assert hits_mx.dtype == hits_bf16.dtype

    # 3) Trainable lm_head (weight.requires_grad=True) MUST NEVER fire MXFP8 forward.
    mx_calls.clear()
    ce_calls_tr: list[dict[str, object]] = []
    h_tr = hidden.detach().clone().requires_grad_(True)
    w_tr = weight.detach().clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_ce_bf16_stub(ce_calls_tr)),
        patch.object(muse_glimmer, "quantize_2d_mxfp8_cuda", side_effect=quant_stub),
        patch.object(muse_glimmer, "quack_mxfp8_mm", side_effect=mm_stub),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", sp_flag),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
        env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "mxfp8"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "8"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(upstream, guaranteed=True),
    ):
        loss_tr, _ = muse_glimmer._chunked_causal_loss(h_tr, w_tr, labels, _MUSE_TRANSFORM, denom)
        (loss_tr * upstream).backward()

    assert len(mx_calls) == 0 and len(ce_calls_tr) > 0
    assert w_tr.grad is not None
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()


def test_mxfp8_fwd_composes_cleanly_with_nvfp4_bwd(monkeypatch):
    """Verify MXFP8 forward composes cleanly with NVFP4-SR backward in the same chunk loop."""
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()
    muse_glimmer._clear_nvfp4_chunk_scratch()
    gen = torch.Generator().manual_seed(3403)
    batch, seq, hidden_dim, vocab = 1, 17, 128, 192
    hidden = (torch.randn((batch, seq, hidden_dim), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.14).to(torch.bfloat16)
    labels = torch.randint(0, vocab, (batch, seq), generator=gen, dtype=torch.int64)
    labels[:, 1::4] = LABEL_IGNORE_INDEX
    denom = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum().to(torch.float32)

    qw_fwd, sfw_fwd = quantize_mxfp8_blocked_ref(weight)
    fake_w_fwd = QuantizedMatrix(qdata=qw_fwd, scale=sfw_fwd.view(torch.float8_e8m0fnu), quant_format="mxfp8")
    qw_bwd, sfw_bwd, ptsw_bwd = quantize_nvfp4_blocked_ref(weight.t().contiguous(), use_sr=False, use_four_six=True)
    fake_w_bwd = QuantizedMatrix(qdata=qw_bwd, scale=sfw_bwd, quant_format="nvfp4", per_tensor_scale=ptsw_bwd)

    monkeypatch.setattr(muse_glimmer, "supports_muse_fused_triton_ce", lambda *_a, **_kw: True)
    monkeypatch.setattr(muse_glimmer, "supports_sm120_mxfp8_fwd_only_weight", lambda *_a, **_kw: True)
    monkeypatch.setattr(muse_glimmer, "get_or_build_sm120_mxfp8_fwd_weight", lambda *_a, **_kw: fake_w_fwd)
    monkeypatch.setattr(muse_glimmer, "supports_sm120_nvfp4_bwd_only_weight", lambda *_a, **_kw: True)
    monkeypatch.setattr(muse_glimmer, "get_or_build_sm120_nvfp4_bwd_weight", lambda *_a, **_kw: fake_w_bwd)

    mx_calls: list[dict[str, object]] = []
    nvfp4_calls: list[int] = []
    quant_stub, mx_mm_stub = _make_mxfp8_fwd_cpu_stubs(mx_calls)

    def _split_stub(
        raw,
        targets,
        *,
        grad_scale,
        logit_scale=None,
        softcap=None,
        ignore_index=LABEL_IGNORE_INDEX,
        return_entropy=True,
        return_hits=True,
        loss_out=None,
        entropy_out=None,
        hits_out=None,
        q_out=None,
        sf_out=None,
        pts_out=None,
        row_m_out=None,
        row_log_d_out=None,
        row_amax_out=None,
        target_coeff_out=None,
        topk_idx_out=None,
        topk_coeff_out=None,
    ):
        nvfp4_calls.append(raw.shape[0])
        loss, hits, ent, d_smooth, coeff, _amax, topk_idx, topk_coeff = muse_softcap_ce_split_reference(
            raw,
            targets,
            grad_scale=grad_scale,
            logit_scale=logit_scale,
            softcap=softcap,
            ignore_index=ignore_index,
            return_entropy=return_entropy,
            return_hits=return_hits,
            top_k=MUSE_CE_SPLIT_TOP_K,
        )
        q_u8, sf_fp8, pts = quantize_nvfp4_blocked_ref(d_smooth, use_sr=True, use_four_six=False, sr_seed=7)
        loss_out.copy_(loss)
        if entropy_out is not None and ent is not None:
            entropy_out.copy_(ent)
        if hits_out is not None and hits is not None:
            hits_out.copy_(hits)
        q_out.copy_(q_u8)
        sf_out.copy_(sf_fp8)
        pts_out.copy_(pts)
        target_coeff_out.copy_(coeff)
        topk_idx_out.copy_(topk_idx)
        topk_coeff_out.copy_(topk_coeff)
        return (
            loss_out,
            hits_out,
            entropy_out,
            q_out,
            sf_out,
            pts_out,
            target_coeff_out,
            topk_idx_out,
            topk_coeff_out,
        )

    def _nvfp4_mm_stub(qdata, scale, pts, b_q, *, out_dtype=torch.bfloat16, out=None):
        res = torch.mm(
            dequantize_nvfp4_blocked_ref(qdata, scale, pts),
            dequantize_nvfp4_blocked_ref(b_q.qdata, b_q.scale, b_q.per_tensor_scale).t(),
        ).to(out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _add_stub(
        dh_smooth,
        weight_t,
        targets,
        target_coeff,
        *,
        topk_idx=None,
        topk_coeff=None,
        out=None,
        ignore_index=LABEL_IGNORE_INDEX,
    ):
        res = muse_lm_head_add_target_rows_reference(
            dh_smooth,
            weight_t,
            targets,
            target_coeff,
            topk_idx=topk_idx,
            topk_coeff=topk_coeff,
            ignore_index=ignore_index,
            out_dtype=out.dtype if out is not None else dh_smooth.dtype,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    # Compare MXFP8+NVFP4 combined against BF16+BF16 baseline.
    h_ref = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_ce_bf16_stub([])),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
        env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "off"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "8"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(1.0, guaranteed=True),
    ):
        loss_ref, _ = muse_glimmer._chunked_causal_loss(h_ref, weight, labels, _MUSE_TRANSFORM, denom)
        loss_ref.backward()

    h_both = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "quantize_2d_mxfp8_cuda", side_effect=quant_stub),
        patch.object(muse_glimmer, "quack_mxfp8_mm", side_effect=mx_mm_stub),
        patch.object(muse_glimmer, "muse_fused_softcap_ce_split_nvfp4_sr", side_effect=_split_stub),
        patch.object(muse_glimmer, "quack_nvfp4_mm", side_effect=_nvfp4_mm_stub),
        patch.object(muse_glimmer, "muse_lm_head_add_target_rows", side_effect=_add_stub),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "mxfp8"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "8"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(1.0, guaranteed=True),
    ):
        loss_both, _ = muse_glimmer._chunked_causal_loss(h_both, weight, labels, _MUSE_TRANSFORM, denom)
        loss_both.backward()

    assert len(mx_calls) == 2 and nvfp4_calls == [8, 8]
    assert h_both.grad is not None and h_ref.grad is not None
    loss_rel = abs(loss_both.item() - loss_ref.item()) / max(abs(loss_ref.item()), 1e-8)
    dh_rel = ((h_both.grad.float() - h_ref.grad.float()).norm() / h_ref.grad.float().norm()).item()
    assert loss_rel < 0.01
    assert dh_rel < 0.05
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()
    muse_glimmer._clear_nvfp4_chunk_scratch()


def test_fwd_only_weight_cache_headroom_oom_version_invalidation_and_capture_pin(monkeypatch):
    """Verify real driver_free admission, OOM fallback, version invalidation, non-contiguous stripped build,
    capture-miss safety, and capture-pin protection across eager opt-out."""
    clear_sm120_dense_weight_cache()
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()
    w = torch.randn((192, 128), dtype=torch.bfloat16)

    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_mxfp8_fwd_only_weight", lambda _t: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    # Capture miss returns None without querying mem_get_info or allocating.
    assert get_or_build_sm120_mxfp8_fwd_weight(w) is None
    with patch.object(torch.Tensor, "is_cuda", property(lambda _self: True)):
        assert muse_glimmer._get_or_alloc_mxfp8_fwd_chunk_scratch(torch.device("cuda", 0), 8, 128) is None

    # Low driver_free must reject even when allocator has large reserved-but-unallocated bytes.
    mem_calls = [0]
    quant_calls = [0]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _dev: mem_calls.__setitem__(0, mem_calls[0] + 1) or (100_000, 1_000_000)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 20_000_000_000)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 0)
    monkeypatch.setattr(
        sm120_dense_lowp,
        "_quantize_mxfp8_fwd_weight_cuda",
        lambda *_a, **_kw: quant_calls.__setitem__(0, quant_calls[0] + 1),
    )
    with env_pinned("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "4.0"):
        assert get_or_build_sm120_mxfp8_fwd_weight(w) is None
        assert get_or_build_sm120_mxfp8_fwd_weight(w) is None
    assert mem_calls[0] == 1 and quant_calls[0] == 0
    clear_sm120_dense_weight_cache(w)

    # OOM during quantization falls back cleanly to None and memoizes the miss.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (40_000_000_000, 80_000_000_000))

    def _raise_oom(*_a, **_kw):
        raise torch.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(sm120_dense_lowp, "_quantize_mxfp8_fwd_weight_cuda", _raise_oom)
    assert get_or_build_sm120_mxfp8_fwd_weight(w) is None
    clear_sm120_dense_weight_cache(w)

    # Successful cache hit, version invalidation, and unpinned eviction.
    build_count = [0]

    def _fake_build(t):
        build_count[0] += 1
        q, sf = quantize_mxfp8_blocked_ref(t)
        return QuantizedMatrix(qdata=q, scale=sf.view(torch.float8_e8m0fnu), quant_format="mxfp8")

    monkeypatch.setattr(sm120_dense_lowp, "_quantize_mxfp8_fwd_weight_cuda", _fake_build)
    entry1 = get_or_build_sm120_mxfp8_fwd_weight(w)
    entry1_again = get_or_build_sm120_mxfp8_fwd_weight(w)
    assert entry1 is not None and entry1_again is entry1 and build_count[0] == 1

    # In-place weight version bump invalidates fingerprint and rebuilds.
    w.add_(0.0)
    entry2 = get_or_build_sm120_mxfp8_fwd_weight(w)
    assert entry2 is not None and entry2 is not entry1 and build_count[0] == 2

    # Unpinned entry IS evicted on eager opt-out.
    assert evict_sm120_mxfp8_fwd_weight(w) is True
    assert id(w) not in sm120_dense_lowp._mxfp8_fwd_only_weight_cache

    # Captured-graph pin protects cached pack from eager opt-out eviction & avoids duplicate reallocation!
    entry3 = get_or_build_sm120_mxfp8_fwd_weight(w)
    assert entry3 is not None and build_count[0] == 3
    pin_sm120_mxfp8_fwd_weight(w, entry3)
    assert evict_sm120_mxfp8_fwd_weight(w) is False
    assert id(w) in sm120_dense_lowp._mxfp8_fwd_only_weight_cache
    # Re-enabling MXFP8 reuses the exact same pinned pack (zero duplicate 1.39 GB allocation).
    assert get_or_build_sm120_mxfp8_fwd_weight(w) is entry3
    assert build_count[0] == 3

    # Persistent scratch keeps smaller captured bucket alive on resize and preserves pinned refs on device clear.
    s1 = muse_glimmer._get_or_alloc_mxfp8_fwd_chunk_scratch(torch.device("cpu"), 8, 128)
    s2 = muse_glimmer._get_or_alloc_mxfp8_fwd_chunk_scratch(torch.device("cpu"), 8, 128)
    assert s1 is not None and s2 is s1
    s_small = muse_glimmer._get_or_alloc_mxfp8_fwd_chunk_scratch(torch.device("cpu"), 4, 128)
    assert s_small is s1
    s_large = muse_glimmer._get_or_alloc_mxfp8_fwd_chunk_scratch(torch.device("cpu"), 16, 128)
    assert s_large is not None and s_large is not s1
    muse_glimmer._pin_mxfp8_fwd_captured_buffers(w, entry3, s1)
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch(torch.device("cpu"))
    assert torch.device("cpu") not in muse_glimmer._mxfp8_fwd_chunk_scratch_cache
    assert s1 in muse_glimmer._mxfp8_fwd_captured_graph_pins[id(w)]

    # Explicit teardown release unpins pack/scratch so opt-out eviction succeeds; weight GC also auto-releases pins.
    release_muse_mxfp8_fwd_captured_pins(w)
    assert id(w) not in muse_glimmer._mxfp8_fwd_captured_graph_pins
    assert id(w) not in sm120_dense_lowp._mxfp8_fwd_only_captured_pins
    assert evict_sm120_mxfp8_fwd_weight(w) is True

    w_ephemeral = torch.randn((192, 128), dtype=torch.bfloat16)
    wid_eph = id(w_ephemeral)
    e_eph = get_or_build_sm120_mxfp8_fwd_weight(w_ephemeral)
    assert e_eph is not None
    pin_sm120_mxfp8_fwd_weight(w_ephemeral, e_eph)
    muse_glimmer._pin_mxfp8_fwd_captured_buffers(w_ephemeral, e_eph, s1)
    del e_eph, w_ephemeral
    gc.collect()
    assert wid_eph not in sm120_dense_lowp._mxfp8_fwd_only_captured_pins
    assert wid_eph not in muse_glimmer._mxfp8_fwd_captured_graph_pins
    assert len(sm120_dense_lowp._mxfp8_fwd_only_captured_pin_ids) == 0

    # Global clear resets pins cleanly for test teardown.
    clear_sm120_dense_weight_cache()
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()
    assert len(sm120_dense_lowp._mxfp8_fwd_only_captured_pins) == 0
    assert len(sm120_dense_lowp._mxfp8_fwd_only_captured_pin_ids) == 0
    assert len(muse_glimmer._mxfp8_fwd_captured_graph_pins) == 0


def test_two_pass_ctx_consistency_scratch_admission_oom_evict_and_noncontig_gate(monkeypatch):
    """Verify two-pass ctx plan consistency across env flips, scratch bytes in driver_free admission, scratch OOM
    pack eviction, and non-contiguous hidden gating / prealloc rejection."""
    clear_sm120_dense_weight_cache()
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()
    w = torch.randn((192, 128), dtype=torch.bfloat16)
    h = torch.randn((16, 128), dtype=torch.bfloat16)
    targets = torch.randint(0, 192, (16,), dtype=torch.int64)
    denom = torch.tensor(16.0, dtype=torch.float32)

    h_nc = h.t().contiguous().t()
    assert not h_nc.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        quantize_2d_mxfp8_cuda(h_nc, q_out=torch.empty((16, 128), dtype=torch.float8_e4m3fn))

    monkeypatch.setattr(muse_glimmer, "supports_sm120_mxfp8_fwd_only_weight", lambda _w: True)
    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_mxfp8_fwd_only_weight", lambda _w: True)
    assert (
        muse_glimmer._resolve_mxfp8_fwd_plan(h_nc, w, 8, 128, out_dtype=torch.bfloat16, need_weight_grad=False)[0]
        is False
    )

    pack_bytes = estimate_sm120_mxfp8_matrix_bytes(192, 128)
    scratch_bytes = estimate_sm120_mxfp8_matrix_bytes(8, 128)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (pack_bytes + scratch_bytes - 1, 80_000_000_000))
    with env_pinned("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "0"):
        assert (
            muse_glimmer._resolve_mxfp8_fwd_plan(h, w, 8, 128, out_dtype=torch.bfloat16, need_weight_grad=False)[0]
            is False
        )
    clear_sm120_dense_weight_cache(w)

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (40_000_000_000, 80_000_000_000))
    qw, sfw = quantize_mxfp8_blocked_ref(w)
    fake_pack = QuantizedMatrix(qdata=qw, scale=sfw.view(torch.float8_e8m0fnu), quant_format="mxfp8")
    monkeypatch.setattr(sm120_dense_lowp, "_quantize_mxfp8_fwd_weight_cuda", lambda _t: fake_pack)
    with patch.object(muse_glimmer, "_get_or_alloc_mxfp8_fwd_chunk_scratch", return_value=None):
        assert (
            muse_glimmer._resolve_mxfp8_fwd_plan(h, w, 8, 128, out_dtype=torch.bfloat16, need_weight_grad=False)[0]
            is False
        )
        assert id(w) not in sm120_dense_lowp._mxfp8_fwd_only_weight_cache

    monkeypatch.setattr(muse_glimmer, "supports_muse_fused_triton_ce", lambda *_a, **_kw: True)
    mx_calls: list[dict[str, object]] = []
    quant_stub, mm_stub = _make_mxfp8_fwd_cpu_stubs(mx_calls)
    h_req = h.clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_make_ce_bf16_stub([])),
        patch.object(muse_glimmer, "quantize_2d_mxfp8_cuda", side_effect=quant_stub),
        patch.object(muse_glimmer, "quack_mxfp8_mm", side_effect=mm_stub),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
    ):
        with env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "mxfp8"):
            loss_mx, _, _ = muse_glimmer._ChunkedMuseLoss.apply(h_req, w, targets, denom, _MUSE_TRANSFORM, 8)
        assert len(mx_calls) == 2
        with env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "off"):
            loss_mx.backward()
        assert len(mx_calls) == 4

        mx_calls.clear()
        h_req2 = h.clone().requires_grad_(True)
        with env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "off"):
            loss_b, _, _ = muse_glimmer._ChunkedMuseLoss.apply(h_req2, w, targets, denom, _MUSE_TRANSFORM, 8)
        assert len(mx_calls) == 0
        with env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "mxfp8"):
            loss_b.backward()
        assert len(mx_calls) == 0
    clear_sm120_dense_weight_cache()
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()


def test_non_contiguous_stripped_mxfp8_weight_quant_matches_contiguous(monkeypatch):
    """Non-contiguous weight fallback quantizes in bounded row strips with bit-identical output to contiguous."""
    w_base = torch.randn((128, 320), dtype=torch.bfloat16)
    w_nc = w_base.t()  # (320, 128), non-contiguous!
    assert not w_nc.is_contiguous()

    def _quant_ref_stub(x_2d, *, q_out=None, sf_out=None):
        q, sf = quantize_mxfp8_blocked_ref(x_2d)
        if q_out is not None:
            q_out.copy_(q)
            q = q_out
        if sf_out is not None:
            dst = sf_out.view(torch.uint8) if sf_out.dtype != torch.uint8 else sf_out
            dst.copy_(sf)
            sf = dst
        return q, sf.view(torch.float8_e8m0fnu)

    monkeypatch.setattr(sm120_dense_lowp, "quantize_2d_mxfp8_cuda", _quant_ref_stub)
    monkeypatch.setattr(sm120_dense_lowp, "_MXFP8_FWD_WEIGHT_STRIP_ROWS", 128)

    pack_nc = sm120_dense_lowp._quantize_mxfp8_fwd_weight_cuda(w_nc)
    pack_c = sm120_dense_lowp._quantize_mxfp8_fwd_weight_cuda(w_nc.contiguous())
    assert torch.equal(pack_nc.qdata, pack_c.qdata)
    assert torch.equal(pack_nc.scale.view(torch.uint8), pack_c.scale.view(torch.uint8))


def test_install_muse_chunked_loss_marks_tied_trainable_lm_head_alias():
    """If a frozen lm_head shares storage with a trainable embed_tokens, install_muse_chunked_loss registers
    a mutable storage alias so MXFP8 forward (and NVFP4 backward) never caches stale weights."""

    class _DummyConfig:
        return_dict = True
        final_logit_softcapping = 20.0

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _DummyConfig()
            self.embed = nn.Embedding(192, 128, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(128, 192, bias=False, dtype=torch.bfloat16)
            # Share storage with trainable embed_tokens while lm_head.weight itself has requires_grad=False.
            self.lm_head.weight = nn.Parameter(self.embed.weight.detach(), requires_grad=False)
            assert self.embed.weight.requires_grad is True
            assert self.lm_head.weight.requires_grad is False

        def forward(self, *args, **kwargs):
            return None

    model = _DummyModel()
    try:
        assert sm120_dense_lowp.is_sm120_weight_mutable_alias(model.lm_head.weight) is False
        muse_glimmer.install_muse_chunked_loss(model)  # type: ignore[arg-type]
        assert sm120_dense_lowp.is_sm120_weight_mutable_alias(model.lm_head.weight) is True
    finally:
        sm120_dense_lowp.clear_sm120_mutable_storage_alias(model.lm_head.weight)


def test_mxfp8_quantizer_kernel_source_uses_int64_and_avoids_debug_trap():
    """Static safety contract: _quantize_2d_mxfp8_blocked_kernel uses 64-bit pointer arithmetic (safe past 2^31
    bytes at V=202,048 x H=6,656) and avoids debug=True or device_assert register bloat."""
    src = getattr(_quantize_2d_mxfp8_blocked_kernel, "src", None) or inspect.getsource(
        getattr(_quantize_2d_mxfp8_blocked_kernel, "fn", _quantize_2d_mxfp8_blocked_kernel)
    )
    assert "tl.int64" in src
    assert "debug=True" not in src
    assert "tl.device_assert" not in src


@pytest.mark.skipif(not torch.cuda.is_available() or not is_sm120_cuda_device(), reason="SM120 CUDA GPU required")
def test_cuda_sm120_mxfp8_lmhead_fwd_two_replay_cuda_graph_bitwise_determinism():
    """Verify SM120 unpadded MXFP8 LM-head forward parity, 2-replay CUDA Graph bitwise determinism (torch.equal on
    loss and dH), and post-capture eager opt-out pin survival."""
    device = torch.device("cuda")
    batch, seq, hidden_dim, vocab = 1, 129, 256, 192  # N=192 (%128 == 64, unpadded like 202,048), num_rows=128
    gen = torch.Generator(device="cpu").manual_seed(3404)
    hidden_init = (torch.randn((batch, seq, hidden_dim), generator=gen, dtype=torch.float32) * 0.6).to(
        device=device, dtype=torch.bfloat16
    )
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.12).to(
        device=device, dtype=torch.bfloat16
    )
    labels = torch.randint(0, vocab, (batch, seq), generator=gen, dtype=torch.int64).to(device=device)
    labels[:, 1::5] = LABEL_IGNORE_INDEX
    denom = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum().to(torch.float32)

    clear_sm120_dense_weight_cache()
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()
    assert warm_muse_lm_head_mxfp8_fwd(weight, chunk_rows=64) is True

    static_h = hidden_init.detach().clone().requires_grad_(True)
    static_y = labels.clone()
    static_d = denom.clone()
    static_s = torch.tensor(1.0, device=device, dtype=torch.float32)

    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    stream.wait_stream(torch.cuda.current_stream(device))
    with (
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
        env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "mxfp8"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "64"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(static_s, guaranteed=True),
        torch.cuda.stream(stream),
    ):
        for _ in range(2):
            static_h.grad = None
            wl, _ = muse_glimmer._chunked_causal_loss(static_h, weight, static_y, _MUSE_TRANSFORM, static_d)
            (wl * static_s).backward()
        static_h.grad = torch.zeros_like(static_h)

        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd_graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
            cap_loss, _ = muse_glimmer._chunked_causal_loss(static_h, weight, static_y, _MUSE_TRANSFORM, static_d)
            cap_scaled = cap_loss * static_s
        with torch.cuda.graph(bwd_graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
            cap_scaled.backward()

    torch.cuda.current_stream(device).wait_stream(stream)

    # Replay 1 & Replay 2: exact bitwise determinism.
    static_h.grad.zero_()
    fwd_graph.replay()
    bwd_graph.replay()
    torch.cuda.synchronize(device)
    loss_r1 = cap_loss.detach().clone()
    dh_r1 = static_h.grad.detach().clone()

    static_h.grad.zero_()
    fwd_graph.replay()
    bwd_graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(cap_loss.detach(), loss_r1)
    assert torch.equal(static_h.grad.detach(), dh_r1)

    # Eager opt-out after capture runs BF16 without freeing the pinned pack; subsequent replay stays bitwise identical.
    h_bf16 = hidden_init.detach().clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
        env_pinned("HALO_MUSE_LM_HEAD_FWD_LOWP", "off"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "64"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(1.0, guaranteed=True),
    ):
        loss_bf16, _ = muse_glimmer._chunked_causal_loss(h_bf16, weight, labels, _MUSE_TRANSFORM, denom)
        loss_bf16.backward()

    static_h.grad.zero_()
    fwd_graph.replay()
    bwd_graph.replay()
    torch.cuda.synchronize(device)
    assert torch.equal(cap_loss.detach(), loss_r1)
    assert torch.equal(static_h.grad.detach(), dh_r1)

    loss_rel = abs(loss_r1.item() - loss_bf16.item()) / max(abs(loss_bf16.item()), 1e-8)
    dh_rel = ((dh_r1.float() - h_bf16.grad.float()).norm() / h_bf16.grad.float().norm()).item()
    assert loss_rel < 0.01
    assert dh_rel < 0.03

    clear_sm120_dense_weight_cache()
    muse_glimmer._clear_mxfp8_fwd_chunk_scratch()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
