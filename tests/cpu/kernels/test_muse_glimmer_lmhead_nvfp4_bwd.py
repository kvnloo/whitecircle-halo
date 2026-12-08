"""CPU and CUDA tests for exact-target-split NVFP4-SR LM-head backward on Muse Glimmer."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.env import env_pinned, muse_lm_head_nvfp4_bwd_enabled
from halo.kernels import sm120_dense_lowp
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_ce import (
    _muse_ce_check_target_bounds_kernel,
    _muse_ce_finalize_nvfp4_pts_kernel,
    _muse_lm_head_add_target_rows_kernel,
    _muse_softcap_ce_split_pass1_kernel,
    _muse_softcap_d_smooth_to_nvfp4_sr_kernel,
    muse_fused_softcap_ce_split_nvfp4_sr,
    muse_lm_head_add_target_rows,
    muse_lm_head_add_target_rows_reference,
    muse_softcap_ce_reference,
    muse_softcap_ce_split_reference,
    resolve_muse_ce_grad_scale,
    warm_muse_split_nvfp4_ce_kernels,
)
from halo.kernels.sm120_dense_lowp import (
    _NVFP4_K_ALIGN,
    _OUT_ALIGN,
    clear_sm120_dense_weight_cache,
    dequantize_nvfp4_blocked_ref,
    estimate_sm120_nvfp4_matrix_bytes,
    get_or_build_sm120_nvfp4_bwd_weight,
    is_sm120_cuda_device,
    quantize_nvfp4_blocked_ref,
    supports_sm120_nvfp4_bwd_only_weight,
)
from halo.kernels.sm120_wt_stream import QuantizedMatrix
from halo.models.head_transform import HeadTransform
from halo.models.upstream import muse_glimmer
from halo.models.upstream.muse_glimmer import muse_single_pass_lm_head_scale, static_muse_chunked_loss

_MUSE_OUTPUT_MULT = 0.19611613513818404
_MUSE_SOFTCAP = 20.0
_MUSE_TRANSFORM = HeadTransform(logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP)


def _fp64_full_dh(
    raw: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    grad_scale: float,
    *,
    logit_scale: float | None,
    softcap: float | None,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> torch.Tensor:
    """Direct FP64 autograd oracle for ``dH = d(loss)/d(raw) @ W``."""
    raw_req = raw.detach().to(torch.float64).requires_grad_(True)
    x_s = raw_req * float(logit_scale) if (logit_scale is not None and float(logit_scale) != 1.0) else raw_req
    if softcap is not None and float(softcap) > 0.0:
        cap = float(softcap)
        logits = torch.tanh(x_s / cap) * cap
    else:
        logits = x_s
    loss_sum = F.cross_entropy(logits, targets.to(torch.int64), ignore_index=ignore_index, reduction="sum")
    (d_raw,) = torch.autograd.grad(loss_sum, raw_req, torch.tensor(float(grad_scale), dtype=torch.float64))
    return d_raw @ weight.to(torch.float64)


def _make_split_nvfp4_cpu_stubs(
    calls: list[dict[str, object]],
    *,
    seed_state: list[int],
    use_sr: bool = True,
):
    """CPU stand-ins exercising the full wired split-CE + NVFP4-SR + target-row gather pipeline."""

    def _split_stub(
        raw,
        targets,
        *,
        grad_scale,
        logit_scale=None,
        softcap=None,
        ignore_index=LABEL_IGNORE_INDEX,
        use_sr=use_sr,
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
        argmax_idx_out=None,
        argmax_coeff_out=None,
    ):
        calls.append({"shape": tuple(raw.shape), "raw_ptr": raw.data_ptr()})
        loss, hits, ent, d_smooth, coeff, _row_amax, arg_idx, arg_coeff = muse_softcap_ce_split_reference(
            raw,
            targets,
            grad_scale=grad_scale,
            logit_scale=logit_scale,
            softcap=softcap,
            ignore_index=ignore_index,
            return_entropy=return_entropy,
            return_hits=return_hits,
            return_argmax_split=True,
        )
        seed_state[0] += 1
        q_u8, sf_fp8, pts = quantize_nvfp4_blocked_ref(
            d_smooth,
            use_sr=bool(use_sr),
            use_four_six=False,
            sr_seed=seed_state[0],
        )
        if loss_out is not None:
            loss_out.copy_(loss)
            loss = loss_out
        if return_entropy and ent is not None and entropy_out is not None:
            entropy_out.copy_(ent)
            ent = entropy_out
        if return_hits and hits is not None and hits_out is not None:
            hits_out.copy_(hits)
            hits = hits_out
        if q_out is not None:
            q_out.copy_(q_u8)
            q_u8 = q_out
        if sf_out is not None:
            sf_out.copy_(sf_fp8)
            sf_fp8 = sf_out
        if pts_out is not None:
            pts_out.copy_(pts)
            pts = pts_out
        if target_coeff_out is not None:
            target_coeff_out.copy_(coeff)
            coeff = target_coeff_out
        if argmax_idx_out is not None:
            argmax_idx_out.copy_(arg_idx)
            arg_idx = argmax_idx_out
        if argmax_coeff_out is not None:
            argmax_coeff_out.copy_(arg_coeff)
            arg_coeff = argmax_coeff_out
        return (
            loss,
            hits if return_hits else None,
            ent if return_entropy else None,
            q_u8,
            sf_fp8,
            pts,
            coeff,
            arg_idx,
            arg_coeff,
        )

    def _mm_stub(qdata, scale, per_tensor_scale, b_q, *, out_dtype=torch.bfloat16, out=None):
        a_f32 = dequantize_nvfp4_blocked_ref(qdata, scale, per_tensor_scale)
        b_f32 = dequantize_nvfp4_blocked_ref(b_q.qdata, b_q.scale, b_q.per_tensor_scale)
        res = torch.mm(a_f32, b_f32.t()).to(out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _add_stub(
        dh_smooth,
        weight,
        targets,
        target_coeff,
        *,
        argmax_idx=None,
        argmax_coeff=None,
        out=None,
        ignore_index=LABEL_IGNORE_INDEX,
    ):
        res = muse_lm_head_add_target_rows_reference(
            dh_smooth,
            weight,
            targets,
            target_coeff,
            argmax_idx=argmax_idx,
            argmax_coeff=argmax_coeff,
            ignore_index=ignore_index,
            out_dtype=out.dtype if out is not None else dh_smooth.dtype,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    return _split_stub, _mm_stub, _add_stub


def test_env_flag_and_muse_vocab_alignment_and_cache_footprint():
    with env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", ""):
        assert muse_lm_head_nvfp4_bwd_enabled() is False
    with env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"):
        assert muse_lm_head_nvfp4_bwd_enabled() is False
    with env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "1"):
        assert muse_lm_head_nvfp4_bwd_enabled() is True

    # Muse Glimmer vocabulary V=202,048 aligns exactly to NVFP4's 64-col SF atom width (zero vocab padding),
    # while hidden width H=6,656 aligns to SM120's 128-col output tile.
    vocab, hidden = 202_048, 6_656
    assert vocab % _NVFP4_K_ALIGN == 0
    assert vocab % 128 == 64
    assert hidden % _OUT_ALIGN == 0
    expected_bytes = hidden * (vocab // 2) + (hidden // 128) * (vocab // 64) * 512 + 4
    assert estimate_sm120_nvfp4_matrix_bytes(hidden, vocab) == expected_bytes == 756_467_716

    # CPU tensors must be rejected cleanly by predicates and warmup.
    w_cpu = torch.zeros((64, 128), dtype=torch.bfloat16)
    assert supports_sm120_nvfp4_bwd_only_weight(w_cpu) is False
    assert get_or_build_sm120_nvfp4_bwd_weight(w_cpu) is None
    assert warm_muse_split_nvfp4_ce_kernels(torch.device("cpu")) is False


@pytest.mark.parametrize("vocab", [64, 192, 257, 512], ids=["v64", "v192", "v257", "v512"])
@pytest.mark.parametrize(
    ("logit_scale", "softcap"),
    [
        (_MUSE_OUTPUT_MULT, _MUSE_SOFTCAP),
        (1.0, _MUSE_SOFTCAP),
        (_MUSE_OUTPUT_MULT, None),
        (None, None),
    ],
    ids=["muse", "cap-only", "scale-only", "plain"],
)
@pytest.mark.parametrize("upstream", [1.0, 0.3, -0.75, -2.5, 0.0], ids=["pos1", "pos03", "neg075", "neg25", "zero"])
@pytest.mark.parametrize(
    "target_case",
    ["mixed", "all_ignored", "repeated", "vocab_edges"],
)
def test_exact_fp64_target_split_algebraic_equivalence(vocab, logit_scale, softcap, upstream, target_case):
    """Exact FP64 algebraic equivalence (< 1e-15) across signed/non-unit scales, all-ignored chunks,
    repeated target IDs, and vocabulary edge indices 0 and V - 1."""
    gen = torch.Generator().manual_seed(2026)
    n_rows, hidden_dim = 12, 32
    raw = torch.randn((n_rows, vocab), generator=gen, dtype=torch.float64) * 14.0
    weight = torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float64) * 0.25

    if target_case == "mixed":
        targets = torch.randint(0, vocab, (n_rows,), generator=gen, dtype=torch.int64)
        targets[::4] = LABEL_IGNORE_INDEX
    elif target_case == "all_ignored":
        targets = torch.full((n_rows,), LABEL_IGNORE_INDEX, dtype=torch.int64)
    elif target_case == "repeated":
        targets = torch.tensor(
            [7, 7, 7, 7, LABEL_IGNORE_INDEX, 7, 0, 0, vocab - 1, vocab - 1, 7, 0], dtype=torch.int64
        )
    else:
        targets = torch.tensor(
            [
                0,
                vocab - 1,
                0,
                vocab - 1,
                LABEL_IGNORE_INDEX,
                1,
                vocab - 2,
                0,
                vocab - 1,
                LABEL_IGNORE_INDEX,
                0,
                vocab - 1,
            ],
            dtype=torch.int64,
        )

    denom = 19.0
    grad_scale = upstream / denom
    loss, hits, ent, d_smooth, coeff, row_amax, arg_idx, arg_coeff = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        ignore_index=LABEL_IGNORE_INDEX,
        return_argmax_split=True,
    )
    dh_split = muse_lm_head_add_target_rows_reference(
        d_smooth @ weight,
        weight,
        targets,
        coeff,
        argmax_idx=arg_idx,
        argmax_coeff=arg_coeff,
        ignore_index=LABEL_IGNORE_INDEX,
        out_dtype=torch.float64,
    )
    dh_oracle = _fp64_full_dh(
        raw,
        weight,
        targets,
        grad_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        ignore_index=LABEL_IGNORE_INDEX,
    )

    assert torch.isfinite(loss).all() and torch.isfinite(dh_split).all()
    assert hits is not None and ent is not None
    assert (row_amax >= d_smooth.abs().amax(dim=-1) - 1e-15).all()
    max_err = (dh_split - dh_oracle).abs().max().item()
    assert max_err < 1e-14, f"FP64 split mismatch {max_err:.3e} for case={target_case}, upstream={upstream}"
    if target_case == "all_ignored" or upstream == 0.0:
        assert dh_split.abs().max().item() == 0.0
        assert not dh_split.isnan().any()
    if target_case == "all_ignored":
        assert loss.abs().max().item() == 0.0
        assert hits.sum().item() == 0
        assert ent.abs().max().item() == 0.0
        assert row_amax.abs().max().item() == 0.0


def test_online_pass1_row_amax_recurrence_matches_exact_across_tiles_and_neginf_prefix():
    """Verify the online Pass-1 ``u_max = max(u_max * alpha, block_max)`` recurrence reproduces
    ``abs(dRaw_smooth).amax(dim=-1)`` accurately across arbitrary block splits and all-``-inf`` leading tiles."""
    gen = torch.Generator().manual_seed(99)
    n_rows, vocab = 8, 512
    raw = (torch.randn((n_rows, vocab), generator=gen, dtype=torch.float32) * 18.0).to(torch.bfloat16)
    raw[0, :128] = float("-inf")
    targets = torch.tensor([150, 0, vocab - 1, LABEL_IGNORE_INDEX, 300, 300, 12, 499], dtype=torch.int64)
    grad_scale = torch.tensor(-0.37, dtype=torch.float32)

    _, _, _, d_smooth, _, exact_row_amax = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
    )

    # Emulate tiled Pass-1 recurrence with BLOCK_SIZE=128.
    block_size = 128
    online_amax = torch.zeros((n_rows,), dtype=torch.float32)
    eff_scale = abs(float(grad_scale.item()) * _MUSE_OUTPUT_MULT)
    for r in range(n_rows):
        y_r = int(targets[r].item())
        if y_r == LABEL_IGNORE_INDEX:
            continue
        m = float("-inf")
        d = 0.0
        u_max = 0.0
        for c0 in range(0, vocab, block_size):
            offs = torch.arange(c0, min(c0 + block_size, vocab), dtype=torch.int64)
            x_raw = raw[r, c0 : c0 + block_size].float()
            x_s = (x_raw * _MUSE_OUTPUT_MULT).to(torch.bfloat16).float()
            u_cap = (x_s / _MUSE_SOFTCAP).to(torch.bfloat16).float()
            t = torch.tanh(u_cap).to(torch.bfloat16).float()
            z = (t * _MUSE_SOFTCAP).to(torch.bfloat16).float()
            block_max = float(z.max().item())
            m_new = max(m, block_max)
            has_finite = m_new > float("-inf")
            delta = (m_new - m) if d > 0.0 else 0.0
            alpha = float(torch.exp(torch.tensor(-delta)).item())
            probs_unnorm = torch.exp(z - m_new) if has_finite else torch.zeros_like(z)
            smooth_unnorm = torch.where(offs != y_r, probs_unnorm * (1.0 - t * t).clamp(min=0.0), 0.0)
            u_max = max(u_max * alpha, float(smooth_unnorm.max().item()))
            d = d * alpha + float(probs_unnorm.sum().item())
            m = m_new
        online_amax[r] = (u_max / d) * eff_scale

    torch.testing.assert_close(online_amax, exact_row_amax, atol=1e-6, rtol=1e-5)
    assert online_amax[3].item() == 0.0
    assert d_smooth[3].abs().max().item() == 0.0
    for r in range(n_rows):
        y_r = int(targets[r].item())
        if y_r != LABEL_IGNORE_INDEX:
            assert d_smooth[r, y_r].item() == 0.0


def test_off_target_split_eliminates_confident_token_cancellation_and_step2_drift():
    """On sharp low-loss logits (``p_y > 0.9``), including the target column in the NVFP4 contraction suffers
    catastrophic ``+p_y * W_nvfp4[y] - 1.0 * W_bf16[y]`` cancellation; excluding ``v == y`` and folding exact
    ``(p_y - 1.0)`` into the BF16 target-row term keeps confident-row ``relL2(dH) <= 2.5%``."""
    gen = torch.Generator().manual_seed(42)
    n_rows, vocab, hidden_dim = 64, 2048, 256
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.03).to(torch.bfloat16)
    raw = (torch.randn((n_rows, vocab), generator=gen, dtype=torch.float32) * 8.0).to(torch.bfloat16)
    targets = torch.randint(0, vocab, (n_rows,), generator=gen, dtype=torch.int64)
    for r in range(n_rows):
        if r % 5 != 0:
            raw[r, targets[r]] = torch.tensor(75.0 + (r % 5) * 5.0, dtype=torch.bfloat16)
        else:
            raw[r, targets[r]] = torch.tensor(35.0, dtype=torch.bfloat16)
            raw[r, (targets[r] + 1) % vocab] = torch.tensor(48.0, dtype=torch.bfloat16)
    grad_scale = torch.tensor(1.0 / n_rows, dtype=torch.float32)

    _, _, _, draw_bf16 = muse_softcap_ce_reference(
        raw, targets, grad_scale=grad_scale, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP
    )
    assert draw_bf16 is not None
    dh_exact = torch.mm(draw_bf16.float(), weight.float())

    _, _, _, d_offtarget, coeff, _, arg_idx, arg_coeff = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
        return_argmax_split=True,
    )
    # Every valid row has exact 0.0 at both its target and argmax columns in the NVFP4 operand.
    assert d_offtarget[torch.arange(n_rows), targets].abs().max().item() == 0.0
    assert d_offtarget[torch.arange(n_rows), arg_idx].abs().max().item() == 0.0

    qw, sfw, ptsw = quantize_nvfp4_blocked_ref(weight.t().contiguous(), use_sr=False, use_four_six=True)
    wt_deq = dequantize_nvfp4_blocked_ref(qw, sfw, ptsw)
    qs, sfs, ptss = quantize_nvfp4_blocked_ref(d_offtarget, use_sr=True, use_four_six=False, sr_seed=7)
    dh_off = muse_lm_head_add_target_rows_reference(
        torch.mm(dequantize_nvfp4_blocked_ref(qs, sfs, ptss), wt_deq.t()),
        weight,
        targets,
        coeff,
        argmax_idx=arg_idx,
        argmax_coeff=arg_coeff,
        out_dtype=torch.float32,
    )

    conf = torch.tensor([r % 5 != 0 for r in range(n_rows)], dtype=torch.bool)
    rel_all = ((dh_off - dh_exact).norm() / dh_exact.norm()).item()
    rel_conf = ((dh_off[conf] - dh_exact[conf]).norm() / dh_exact[conf].norm()).item()
    cos_all = F.cosine_similarity(dh_off.flatten(), dh_exact.flatten(), dim=0).item()
    assert rel_all <= 0.015, f"Expected sharp-softmax overall relL2 <= 1.5%, got {rel_all:.5f}"
    assert rel_conf <= 0.025, f"Expected confident-row relL2 <= 2.5%, got {rel_conf:.5f}"
    assert cos_all > 0.9999, f"Expected sharp-softmax cos > 0.9999, got {cos_all:.6f}"


def test_simulated_nvfp4_sr_target_split_beats_naive_and_hits_accuracy_bar():
    """Target-split NVFP4-SR compresses the target spike, clears ``relL2(dH) <= 4.0%``, preserves exact
    ``0.0000%`` forward loss, and averages unbiasedly across independent Philox SR seeds."""
    gen = torch.Generator().manual_seed(31415)
    n_rows, vocab, hidden_dim = 32, 2048, 128
    hidden = (torch.randn((n_rows, hidden_dim), generator=gen, dtype=torch.float32) * 0.6).to(torch.bfloat16)
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.12).to(torch.bfloat16)
    targets = torch.randint(0, vocab, (n_rows,), generator=gen, dtype=torch.int64)
    targets[::8] = LABEL_IGNORE_INDEX
    targets[1] = 0
    targets[2] = vocab - 1
    targets[3] = 42
    targets[4] = 42
    denom = (targets != LABEL_IGNORE_INDEX).sum().to(torch.float32)
    grad_scale = resolve_muse_ce_grad_scale(torch.tensor(1.0, dtype=torch.float32), denom, hidden.device)

    raw = torch.mm(hidden, weight.t())
    loss_bf16, hits_bf16, ent_bf16, draw_bf16 = muse_softcap_ce_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
    )
    assert draw_bf16 is not None
    dh_ref = torch.mm(draw_bf16.float(), weight.float())

    loss_sp, hits_sp, ent_sp, d_smooth, coeff, _ = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
    )
    # Forward loss, hits, and entropy are bit-exact (0.0000% drift).
    assert torch.equal(loss_sp, loss_bf16)
    assert hits_sp is not None and hits_bf16 is not None and torch.equal(hits_sp, hits_bf16)
    assert ent_sp is not None and ent_bf16 is not None and torch.equal(ent_sp, ent_bf16)

    # Spike compression: smooth amax is far smaller than full dRaw amax.
    assert draw_bf16.float().abs().amax().item() > 5.0 * d_smooth.abs().amax().item()

    wt = weight.t().contiguous()
    qw, sfw, ptsw = quantize_nvfp4_blocked_ref(wt, use_sr=False, use_four_six=True)
    wt_deq = dequantize_nvfp4_blocked_ref(qw, sfw, ptsw)

    # Compare naive unsplit NVFP4-SR vs exact-target-split NVFP4-SR across 8 SR seeds.
    split_draws = []
    naive_rel_l2s = []
    split_rel_l2s = []
    for seed in range(1, 9):
        qn, sfn, ptsn = quantize_nvfp4_blocked_ref(draw_bf16, use_sr=True, use_four_six=False, sr_seed=seed)
        dh_naive = torch.mm(dequantize_nvfp4_blocked_ref(qn, sfn, ptsn), wt_deq.t())
        naive_rel_l2s.append(((dh_naive - dh_ref).norm() / dh_ref.norm()).item())

        qs, sfs, ptss = quantize_nvfp4_blocked_ref(d_smooth, use_sr=True, use_four_six=False, sr_seed=seed)
        dh_smooth = torch.mm(dequantize_nvfp4_blocked_ref(qs, sfs, ptss), wt_deq.t())
        dh_split = muse_lm_head_add_target_rows_reference(
            dh_smooth, weight, targets, coeff, ignore_index=LABEL_IGNORE_INDEX, out_dtype=torch.float32
        )
        split_draws.append(dh_split)
        split_rel_l2s.append(((dh_split - dh_ref).norm() / dh_ref.norm()).item())

    assert max(split_rel_l2s) <= 0.04, f"Expected split NVFP4-SR relL2 <= 4%, got {split_rel_l2s}"
    assert sum(split_rel_l2s) < sum(naive_rel_l2s)
    mean_dh = torch.stack(split_draws, dim=0).mean(dim=0)
    mean_rel_l2 = ((mean_dh - dh_ref).norm() / dh_ref.norm()).item()
    assert mean_rel_l2 < max(split_rel_l2s)
    # Ignored rows remain exact 0.0.
    ignored_rows = targets == LABEL_IGNORE_INDEX
    assert mean_dh[ignored_rows].abs().max().item() == 0.0


@pytest.mark.parametrize("upstream", [1.0, -0.75, 0.3, 0.0])
@pytest.mark.parametrize("label_mode", ["sparse", "all_ignored", "repeated"])
def test_wired_chunked_loss_nvfp4_bwd_and_env_off_fallback_on_cpu(monkeypatch, upstream, label_mode):
    """Exercise full ``_SinglePassChunkedMuseLoss`` + ``_run_fused_triton_ce_chunks`` wiring on CPU with
    NVFP4-SR stubs, verifying 0.0000% forward loss diff, <= 4% relL2(dH), and clean env-off / trainable-weight
    fallbacks."""
    gen = torch.Generator().manual_seed(515)
    batch, seq, hidden_dim, vocab = 2, 17, 128, 192
    hidden = (torch.randn((batch, seq, hidden_dim), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.15).to(torch.bfloat16)
    if label_mode == "sparse":
        labels = torch.randint(0, vocab, (batch, seq), generator=gen, dtype=torch.int64)
        labels[:, 1::3] = LABEL_IGNORE_INDEX
        labels[0, 1] = 0
        labels[1, 1] = vocab - 1
    elif label_mode == "all_ignored":
        labels = torch.full((batch, seq), LABEL_IGNORE_INDEX, dtype=torch.int64)
    else:
        labels = torch.full((batch, seq), 73, dtype=torch.int64)
        labels[:, 0::5] = LABEL_IGNORE_INDEX
    denom = torch.tensor(
        float(max(1, int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum().item()) + 3)), dtype=torch.float32
    )

    qw, sfw, ptsw = quantize_nvfp4_blocked_ref(weight.t().contiguous(), use_sr=False, use_four_six=True)
    fake_w_pack = QuantizedMatrix(qdata=qw, scale=sfw, quant_format="nvfp4", per_tensor_scale=ptsw)

    # 1) BF16 fused reference (HALO_MUSE_LM_HEAD_NVFP4_BWD=0)
    monkeypatch.setattr(muse_glimmer, "supports_muse_fused_triton_ce", lambda *_a, **_kw: True)
    monkeypatch.setattr(muse_glimmer, "supports_sm120_nvfp4_bwd_only_weight", lambda *_a, **_kw: True)
    monkeypatch.setattr(muse_glimmer, "get_or_build_sm120_nvfp4_bwd_weight", lambda *_a, **_kw: fake_w_pack)

    bf16_calls: list[dict[str, object]] = []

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
        bf16_calls.append({"shape": tuple(raw.shape)})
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

    nvfp4_calls: list[dict[str, object]] = []
    seed_state = [0]
    split_stub, mm_stub, add_stub = _make_split_nvfp4_cpu_stubs(nvfp4_calls, seed_state=seed_state)

    h_bf16 = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_bf16_stub),
        patch.object(muse_glimmer, "muse_fused_softcap_ce_split_nvfp4_sr", side_effect=split_stub),
        patch.object(muse_glimmer, "quack_nvfp4_mm", side_effect=mm_stub),
        patch.object(muse_glimmer, "muse_lm_head_add_target_rows", side_effect=add_stub),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "8"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(upstream, guaranteed=True),
    ):
        loss_bf16, (hits_bf16, ent_bf16, tok_bf16) = muse_glimmer._chunked_causal_loss(
            h_bf16, weight, labels, _MUSE_TRANSFORM, denom
        )
        (loss_bf16 * upstream).backward()

    assert len(nvfp4_calls) == 0 and len(bf16_calls) > 0

    # 2) NVFP4-SR target-split path (HALO_MUSE_LM_HEAD_NVFP4_BWD=1)
    bf16_calls.clear()
    h_fp4 = hidden.detach().clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_bf16_stub),
        patch.object(muse_glimmer, "muse_fused_softcap_ce_split_nvfp4_sr", side_effect=split_stub),
        patch.object(muse_glimmer, "quack_nvfp4_mm", side_effect=mm_stub),
        patch.object(muse_glimmer, "muse_lm_head_add_target_rows", side_effect=add_stub),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "8"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(upstream, guaranteed=True),
    ):
        loss_fp4, (hits_fp4, ent_fp4, tok_fp4) = muse_glimmer._chunked_causal_loss(
            h_fp4, weight, labels, _MUSE_TRANSFORM, denom
        )
        (loss_fp4 * upstream).backward()

    assert len(nvfp4_calls) > 0 and len(bf16_calls) == 0
    # Single reusable raw buffer across all chunks.
    assert len({c["raw_ptr"] for c in nvfp4_calls}) == 1
    # Exact 0.0000% forward loss/hits/entropy match.
    assert torch.equal(loss_fp4.detach(), loss_bf16.detach())
    assert torch.equal(hits_fp4, hits_bf16)
    assert torch.equal(ent_fp4, ent_bf16)
    assert torch.equal(tok_fp4, tok_bf16)
    assert h_fp4.grad is not None and h_bf16.grad is not None
    if label_mode == "all_ignored" or upstream == 0.0:
        assert h_fp4.grad.abs().max().item() == 0.0
        assert not h_fp4.grad.isnan().any()
    else:
        rel_l2 = ((h_fp4.grad.float() - h_bf16.grad.float()).norm() / h_bf16.grad.float().norm()).item()
        assert rel_l2 <= 0.04, f"Expected wired NVFP4-SR relL2 <= 4%, got {rel_l2:.5f}"

    # 3) Trainable lm_head (need_weight_grad=True) cleanly falls back to BF16 in-place path.
    nvfp4_calls.clear()
    bf16_calls.clear()
    h_tr = hidden.detach().clone().requires_grad_(True)
    w_tr = weight.detach().clone().requires_grad_(True)
    with (
        patch.object(muse_glimmer, "muse_fused_softcap_ce_inplace", side_effect=_bf16_stub),
        patch.object(muse_glimmer, "muse_fused_softcap_ce_split_nvfp4_sr", side_effect=split_stub),
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "8"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(upstream, guaranteed=True),
    ):
        loss_tr, _ = muse_glimmer._chunked_causal_loss(h_tr, w_tr, labels, _MUSE_TRANSFORM, denom)
        (loss_tr * upstream).backward()
    assert len(nvfp4_calls) == 0 and len(bf16_calls) > 0
    assert w_tr.grad is not None


def test_triton_kernel_sources_use_int64_offsets_and_avoid_debug_trap():
    """Static safety contract: all four split-NVFP4 Triton kernels use 64-bit pointer arithmetic (safe past 2^31
    bytes at V=202,048 x H=6,656) and avoid ``debug=True`` register bloat."""
    for kernel in (
        _muse_softcap_ce_split_pass1_kernel,
        _muse_ce_finalize_nvfp4_pts_kernel,
        _muse_softcap_d_smooth_to_nvfp4_sr_kernel,
        _muse_lm_head_add_target_rows_kernel,
    ):
        src = getattr(kernel, "src", None) or inspect.getsource(getattr(kernel, "fn", kernel))
        assert "tl.int64" in src
        assert "debug=True" not in src
        assert "tl.device_assert" not in src
    bounds_src = getattr(_muse_ce_check_target_bounds_kernel, "src", None) or inspect.getsource(
        getattr(_muse_ce_check_target_bounds_kernel, "fn", _muse_ce_check_target_bounds_kernel)
    )
    assert "tl.device_assert(" in bounds_src


def test_bwd_only_weight_cache_headroom_guard_and_capture_miss_behavior(monkeypatch):
    """Verify real-free headroom admission, OOM fallback, opt-out eviction, and capture-safe scratch reuse."""
    clear_sm120_dense_weight_cache()
    muse_glimmer._clear_nvfp4_chunk_scratch()
    w = torch.zeros((192, 128), dtype=torch.bfloat16)

    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_nvfp4_bwd_only_weight", lambda _t: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert get_or_build_sm120_nvfp4_bwd_weight(w) is None
    assert muse_glimmer._get_or_alloc_nvfp4_chunk_scratch(torch.device("cpu"), 8, 192, 128, torch.bfloat16) is not None

    # Low driver_free must reject even if reserved > allocated (fragmented reserved bytes are not counted).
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
        "_quantize_transposed_nvfp4_stripped_cuda",
        lambda *_a, **_kw: quant_calls.__setitem__(0, quant_calls[0] + 1),
    )
    with env_pinned("HALO_SM120_DENSE_LOWP_MIN_FREE_GB", "4.0"):
        assert get_or_build_sm120_nvfp4_bwd_weight(w) is None
        assert get_or_build_sm120_nvfp4_bwd_weight(w) is None
    assert mem_calls[0] == 1 and quant_calls[0] == 0
    clear_sm120_dense_weight_cache(w)

    # OOM during stripped quantization falls back cleanly to None and memoizes the miss.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (40_000_000_000, 80_000_000_000))

    def _raise_oom(*_a, **_kw):
        raise torch.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(sm120_dense_lowp, "_quantize_transposed_nvfp4_stripped_cuda", _raise_oom)
    assert get_or_build_sm120_nvfp4_bwd_weight(w) is None
    clear_sm120_dense_weight_cache(w)

    # Persistent scratch reuses allocations, keeps smaller captured buckets alive on resize, and opt-out evicts all.
    s1 = muse_glimmer._get_or_alloc_nvfp4_chunk_scratch(torch.device("cpu"), 8, 192, 128, torch.bfloat16)
    s2 = muse_glimmer._get_or_alloc_nvfp4_chunk_scratch(torch.device("cpu"), 8, 192, 128, torch.bfloat16)
    assert s1 is not None and s2 is s1
    s1_ptr = s1.q_buf.data_ptr()
    s_large = muse_glimmer._get_or_alloc_nvfp4_chunk_scratch(torch.device("cpu"), 16, 192, 128, torch.bfloat16)
    assert s_large is not None and s_large is not s1
    s1_again = muse_glimmer._get_or_alloc_nvfp4_chunk_scratch(torch.device("cpu"), 8, 192, 128, torch.bfloat16)
    assert s1_again is s1 and s1_again.q_buf.data_ptr() == s1_ptr
    assert (8, 192, 128, torch.bfloat16) in muse_glimmer._nvfp4_chunk_scratch_cache[torch.device("cpu")]
    assert (16, 192, 128, torch.bfloat16) in muse_glimmer._nvfp4_chunk_scratch_cache[torch.device("cpu")]
    qw, sfw, ptsw = quantize_nvfp4_blocked_ref(w.t().contiguous(), use_sr=False, use_four_six=True)
    sm120_dense_lowp._nvfp4_bwd_only_weight_cache[id(w)] = (
        sm120_dense_lowp._nvfp4_bwd_only_weight_fingerprint(w, True),
        QuantizedMatrix(qdata=qw, scale=sfw, quant_format="nvfp4", per_tensor_scale=ptsw),
    )
    assert sm120_dense_lowp.evict_sm120_nvfp4_bwd_weight(w) is True
    assert id(w) not in sm120_dense_lowp._nvfp4_bwd_only_weight_cache
    muse_glimmer._clear_nvfp4_chunk_scratch(torch.device("cpu"))
    assert torch.device("cpu") not in muse_glimmer._nvfp4_chunk_scratch_cache


@pytest.mark.skipif(not torch.cuda.is_available() or not is_sm120_cuda_device(), reason="SM120 CUDA GPU required")
@pytest.mark.parametrize("vocab", [64, 192, 256, 202_048], ids=["v64", "v192", "v256", "v202048"])
@pytest.mark.parametrize("upstream", [1.0, -0.75, 0.0], ids=["pos1", "neg075", "zero"])
def test_cuda_split_nvfp4_ce_kernels_match_reference(vocab, upstream):
    """Verify Pass-1 online amax, pts finalizer, fused Pass-2 NVFP4-SR emission, and target-row gather-add
    on CUDA across V=64/192/256/202,048, signed scales, all-ignored rows, repeated targets, and vocab edges."""
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(707)
    n_rows = 16 if vocab < 100_000 else 8
    hidden_dim = 128
    raw = (torch.randn((n_rows, vocab), generator=gen, dtype=torch.float32) * 14.0).to(
        device=device, dtype=torch.bfloat16
    )
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    targets = torch.randint(0, vocab, (n_rows,), generator=gen, dtype=torch.int64)
    targets[0] = 0
    targets[1] = vocab - 1
    targets[2] = 17
    targets[3] = 17
    targets[4] = LABEL_IGNORE_INDEX
    targets = targets.to(device=device)
    denom = (targets != LABEL_IGNORE_INDEX).sum().to(torch.float32)
    grad_scale = resolve_muse_ce_grad_scale(torch.tensor(upstream, device=device, dtype=torch.float32), denom, device)

    loss_k, hits_k, ent_k, q_k, sf_k, pts_k, coeff_k, arg_idx_k, arg_coeff_k = muse_fused_softcap_ce_split_nvfp4_sr(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
        use_sr=False,
    )
    loss_r, hits_r, ent_r, d_smooth_r, coeff_r, _, arg_idx_r, arg_coeff_r = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
        return_argmax_split=True,
    )
    torch.testing.assert_close(loss_k, loss_r, atol=1e-4, rtol=1e-4)
    assert hits_k is not None and hits_r is not None and torch.equal(hits_k, hits_r)
    assert ent_k is not None and ent_r is not None
    torch.testing.assert_close(ent_k, ent_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(coeff_k, coeff_r, atol=1e-5, rtol=1e-4)
    assert torch.equal(arg_idx_k, arg_idx_r)
    torch.testing.assert_close(arg_coeff_k, arg_coeff_r, atol=1e-5, rtol=1e-4)

    deq_k = dequantize_nvfp4_blocked_ref(q_k, sf_k, pts_k, cols=vocab)
    if upstream == 0.0:
        assert deq_k.abs().max().item() == 0.0
    else:
        assert deq_k[4].abs().max().item() == 0.0
        rel_err = ((deq_k - d_smooth_r).norm() / d_smooth_r.norm().clamp(min=1e-12)).item()
        assert rel_err < 0.15

    # Target (+ argmax) row gather-add kernel matches reference bit-for-bit.
    dh_in = torch.randn((n_rows, hidden_dim), device=device, dtype=torch.bfloat16)
    dh_out = muse_lm_head_add_target_rows(
        dh_in,
        weight,
        targets,
        coeff_k,
        argmax_idx=arg_idx_k,
        argmax_coeff=arg_coeff_k,
        ignore_index=LABEL_IGNORE_INDEX,
    )
    dh_ref = muse_lm_head_add_target_rows_reference(
        dh_in,
        weight,
        targets,
        coeff_k,
        argmax_idx=arg_idx_k,
        argmax_coeff=arg_coeff_k,
        ignore_index=LABEL_IGNORE_INDEX,
        out_dtype=torch.bfloat16,
    )
    assert torch.equal(dh_out, dh_ref)
    assert dh_out[4].abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available() or not is_sm120_cuda_device(), reason="SM120 CUDA GPU required")
def test_cuda_sm120_two_replay_cuda_graph_parity_and_end_to_end_accuracy():
    """Verify end-to-end SM120 QuACK NVFP4-SR LM-head backward + 2-replay CUDA Graph parity across dense,
    sparse, negative-scale, and all-ignored replays."""
    device = torch.device("cuda")
    batch, seq, hidden_dim, vocab = 2, 65, 128, 192
    gen = torch.Generator(device="cpu").manual_seed(909)
    hidden_init = (torch.randn((batch, seq, hidden_dim), generator=gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.15).to(
        device=device, dtype=torch.bfloat16
    )
    labels_dense = torch.randint(0, vocab, (batch, seq), generator=gen, dtype=torch.int64).to(device=device)
    labels_sparse = labels_dense.clone()
    labels_sparse[:, 1::3] = LABEL_IGNORE_INDEX
    labels_ignored = torch.full((batch, seq), LABEL_IGNORE_INDEX, dtype=torch.int64, device=device)

    clear_sm120_dense_weight_cache(weight)
    assert warm_muse_split_nvfp4_ce_kernels(
        device, dtype=torch.bfloat16, vocab_size=vocab, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP
    )

    static_hidden = hidden_init.detach().clone().requires_grad_(True)
    static_labels = labels_dense.clone()
    static_denom = torch.tensor(float(batch * (seq - 1)), device=device, dtype=torch.float32)
    static_scale = torch.tensor(1.0, device=device, dtype=torch.float32)

    capture_stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with (
        env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
        env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
        env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "1"),
        env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "64"),
        static_muse_chunked_loss(True),
        muse_single_pass_lm_head_scale(static_scale, guaranteed=True),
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

    for replay_labels, denom_val, scale_val in (
        (labels_dense, float(batch * (seq - 1)), 1.0),
        (labels_sparse, float((labels_sparse[:, 1:] != LABEL_IGNORE_INDEX).sum().item() + 7), -0.75),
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
            env_pinned("HALO_MUSE_FUSED_TRITON_CE", "1"),
            env_pinned("HALO_MUSE_SINGLE_PASS_LM_HEAD", "1"),
            env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", "0"),
            env_pinned("HALO_MUSE_LOSS_CHUNK_ROWS", "64"),
            static_muse_chunked_loss(True),
            muse_single_pass_lm_head_scale(scale_val, guaranteed=True),
        ):
            loss_ref, (hits_ref, _ent_ref, tok_ref) = muse_glimmer._chunked_causal_loss(
                h_ref, weight, replay_labels, _MUSE_TRANSFORM, torch.tensor(denom_val, device=device)
            )
            (loss_ref * scale_val).backward()

        assert torch.equal(cap_hits.detach(), hits_ref)
        assert torch.equal(cap_tok.detach(), tok_ref)
        if denom_val > 0 and (replay_labels[:, 1:] != LABEL_IGNORE_INDEX).any():
            rel_loss = (cap_loss.detach() - loss_ref.detach()).abs() / loss_ref.detach().abs().clamp_min(1e-8)
            assert rel_loss.item() < 1e-4
            rel_dh = (
                (static_hidden.grad.float() - h_ref.grad.float()).norm() / h_ref.grad.float().norm().clamp_min(1e-8)
            ).item()
            assert rel_dh <= 0.04, f"Expected SM120 graph replay relL2(dH) <= 4%, got {rel_dh:.5f}"
        else:
            assert cap_loss.detach().item() == 0.0
            assert cap_ent.detach().item() == 0.0
            assert static_hidden.grad.abs().max().item() == 0.0
    clear_sm120_dense_weight_cache(weight)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
