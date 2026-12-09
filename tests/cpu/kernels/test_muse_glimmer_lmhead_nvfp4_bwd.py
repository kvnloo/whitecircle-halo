"""CPU and CUDA tests for exact-target-split NVFP4-SR LM-head backward on Muse Glimmer."""

from __future__ import annotations

import gc
import inspect
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.env import env_pinned, muse_lm_head_nvfp4_bwd_enabled
from halo.kernels import sm120_dense_lowp
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_ce import (
    MUSE_CE_SPLIT_TOP_K,
    _can_use_inv_softcap,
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
        topk_idx_out=None,
        topk_coeff_out=None,
    ):
        calls.append({"shape": tuple(raw.shape), "raw_ptr": raw.data_ptr()})
        loss, hits, ent, d_smooth, coeff, _row_amax, topk_idx, topk_coeff = muse_softcap_ce_split_reference(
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
        if topk_idx_out is not None:
            topk_idx_out.copy_(topk_idx)
            topk_idx = topk_idx_out
        if topk_coeff_out is not None:
            topk_coeff_out.copy_(topk_coeff)
            topk_coeff = topk_coeff_out
        return (
            loss,
            hits if return_hits else None,
            ent if return_entropy else None,
            q_u8,
            sf_fp8,
            pts,
            coeff,
            topk_idx,
            topk_coeff,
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
        topk_idx=None,
        topk_coeff=None,
        out=None,
        ignore_index=LABEL_IGNORE_INDEX,
    ):
        res = muse_lm_head_add_target_rows_reference(
            dh_smooth,
            weight,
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

    return _split_stub, _mm_stub, _add_stub


def test_env_flag_and_muse_vocab_alignment_and_cache_footprint():
    with env_pinned("HALO_MUSE_LM_HEAD_NVFP4_BWD", ""):
        assert muse_lm_head_nvfp4_bwd_enabled() is True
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


@pytest.mark.parametrize("vocab", [4, 64, 192, 257, 512], ids=["v4", "v64", "v192", "v257", "v512"])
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
    """Exact FP64 algebraic equivalence (< 1e-14) across top-8 off-target split, tiny/aligned/unaligned vocab,
    signed/non-unit scales, all-ignored chunks, repeated target IDs, and vocabulary edge indices 0 and V - 1."""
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
        rep = min(7, vocab - 1)
        targets = torch.tensor(
            [rep, rep, rep, rep, LABEL_IGNORE_INDEX, rep, 0, 0, vocab - 1, vocab - 1, rep, 0], dtype=torch.int64
        )
    else:
        targets = torch.tensor(
            [
                0,
                vocab - 1,
                0,
                vocab - 1,
                LABEL_IGNORE_INDEX,
                min(1, vocab - 1),
                max(0, vocab - 2),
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
    loss, hits, ent, d_smooth, coeff, row_amax, topk_idx, topk_coeff = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=logit_scale,
        softcap=softcap,
        ignore_index=LABEL_IGNORE_INDEX,
        top_k=MUSE_CE_SPLIT_TOP_K,
    )
    dh_split = muse_lm_head_add_target_rows_reference(
        d_smooth @ weight,
        weight,
        targets,
        coeff,
        topk_idx=topk_idx,
        topk_coeff=topk_coeff,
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
    assert topk_idx.shape == (n_rows, MUSE_CE_SPLIT_TOP_K)
    assert topk_coeff.shape == (n_rows, MUSE_CE_SPLIT_TOP_K)
    torch.testing.assert_close(row_amax, d_smooth.abs().amax(dim=-1), atol=1e-15, rtol=1e-14)
    for r in range(n_rows):
        y_r = int(targets[r].item())
        valid_slots = [int(v) for v in topk_idx[r].tolist() if int(v) >= 0]
        if y_r == LABEL_IGNORE_INDEX:
            assert valid_slots == []
        else:
            assert y_r not in valid_slots
            assert len(valid_slots) == len(set(valid_slots))
            assert d_smooth[r, y_r].item() == 0.0
            for idx_k in valid_slots:
                assert 0 <= idx_k < vocab
                assert d_smooth[r, idx_k].item() == 0.0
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


def test_online_pass1_topk8_and_clean_u_max_recurrence_matches_exact():
    """Verify the tiled Pass-1 top-8 register merge and evicted ``u_max`` recurrence reproduces exact
    ``row_amax(abs(dRaw_smooth))`` (strictly excluding target and all top-8 indices), ``topk_idx``, and
    ``topk_coeff`` across arbitrary tile splits, leading ``-inf`` tiles, ties, and negative upstream scales."""
    gen = torch.Generator().manual_seed(99)
    n_rows, vocab = 8, 512
    raw = (torch.randn((n_rows, vocab), generator=gen, dtype=torch.float32) * 18.0).to(torch.bfloat16)
    raw[0, :128] = float("-inf")
    # Force an exact 10-way tie across tile boundaries on row 6 to verify deterministic extraction & u_max capture.
    raw[6, [5, 17, 130, 140, 260, 270, 390, 400, 410, 420]] = torch.tensor(60.0, dtype=torch.bfloat16)
    targets = torch.tensor([150, 0, vocab - 1, LABEL_IGNORE_INDEX, 300, 300, 130, 499], dtype=torch.int64)
    grad_scale = torch.tensor(-0.37, dtype=torch.float32)

    _, _, _, d_smooth, _, exact_row_amax, exact_topk_idx, exact_topk_coeff = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
        top_k=MUSE_CE_SPLIT_TOP_K,
    )

    # Emulate exact tiled Pass-1 top-8 online merge with BLOCK_SIZE=128.
    block_size = 128
    online_amax = torch.zeros((n_rows,), dtype=torch.float32)
    online_idx = torch.full((n_rows, MUSE_CE_SPLIT_TOP_K), -1, dtype=torch.int32)
    online_coeff = torch.zeros((n_rows, MUSE_CE_SPLIT_TOP_K), dtype=torch.float32)
    eff_scale = float(grad_scale.item()) * _MUSE_OUTPUT_MULT
    for r in range(n_rows):
        y_r = int(targets[r].item())
        if y_r == LABEL_IGNORE_INDEX:
            continue
        m = float("-inf")
        d = 0.0
        u_max = 0.0
        vs = [0.0] * MUSE_CE_SPLIT_TOP_K
        idxs = [-1] * MUSE_CE_SPLIT_TOP_K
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
            d = d * alpha + float(probs_unnorm.sum().item())
            m = m_new
            smooth_unnorm = torch.where(offs != y_r, probs_unnorm * (1.0 - t * t).clamp(min=0.0), 0.0)
            vs = [v * alpha for v in vs]
            u_max *= alpha
            blk_max = float(smooth_unnorm.max().item())
            if blk_max > vs[-1]:
                rem = smooth_unnorm.clone()
                rem_max = blk_max
                it = 0
                while rem_max > vs[-1] and it < MUSE_CE_SPLIT_TOP_K:
                    first_loc = int(torch.nonzero(rem == rem_max, as_tuple=False)[0].item())
                    cand_idx = c0 + first_loc
                    u_max = max(u_max, vs[-1])
                    c_v, c_i = rem_max, cand_idx
                    for j in range(MUSE_CE_SPLIT_TOP_K - 1):
                        if c_v > vs[j]:
                            vs[j], c_v = c_v, vs[j]
                            idxs[j], c_i = c_i, idxs[j]
                    vs[-1], idxs[-1] = c_v, c_i
                    rem[first_loc] = 0.0
                    rem_max = float(rem.max().item())
                    it += 1
                u_max = max(u_max, rem_max)
            else:
                u_max = max(u_max, blk_max)
        online_amax[r] = (u_max / d) * abs(eff_scale)
        inv_d_eff = eff_scale / d
        for j in range(MUSE_CE_SPLIT_TOP_K):
            online_idx[r, j] = idxs[j]
            online_coeff[r, j] = (vs[j] * inv_d_eff) if idxs[j] >= 0 else 0.0

    torch.testing.assert_close(online_amax, exact_row_amax, atol=1e-6, rtol=1e-5)
    # BF16 softcap can produce exact ties across tiles; verify sorted magnitudes, exact per-index values,
    # pairwise distinctness, target exclusion, and exact residual reconstruction.
    torch.testing.assert_close(
        online_coeff.abs().sort(dim=-1, descending=True).values,
        exact_topk_coeff.abs().sort(dim=-1, descending=True).values,
        atol=1e-6,
        rtol=1e-5,
    )
    assert online_amax[3].item() == 0.0
    assert d_smooth[3].abs().max().item() == 0.0
    _, _, _, d_raw_full = muse_softcap_ce_reference(
        raw, targets, grad_scale=grad_scale, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP
    )
    assert d_raw_full is not None
    for r in range(n_rows):
        y_r = int(targets[r].item())
        if y_r == LABEL_IGNORE_INDEX:
            assert all(int(v) == -1 for v in online_idx[r].tolist())
            assert online_coeff[r].abs().max().item() == 0.0
        else:
            slots = [int(v) for v in online_idx[r].tolist() if int(v) >= 0]
            assert len(slots) == MUSE_CE_SPLIT_TOP_K
            assert y_r not in slots
            assert len(set(slots)) == MUSE_CE_SPLIT_TOP_K
            for j, idx_j in enumerate(slots):
                assert 0 <= idx_j < vocab
                torch.testing.assert_close(
                    online_coeff[r, j],
                    d_raw_full[r, idx_j].float(),
                    atol=1e-4,
                    rtol=2e-2,
                )
            # Recompute exact max of all non-{y U online_idx} entries and confirm online_amax matches.
            rem_mask = torch.ones((vocab,), dtype=torch.bool)
            rem_mask[y_r] = False
            rem_mask[slots] = False
            x_s = (raw[r].float() * _MUSE_OUTPUT_MULT).to(torch.bfloat16).float()
            t_r = torch.tanh((x_s / _MUSE_SOFTCAP).to(torch.bfloat16).float()).to(torch.bfloat16).float()
            z_r = (t_r * _MUSE_SOFTCAP).to(torch.bfloat16).float()
            prob_r = torch.softmax(z_r, dim=-1)
            smooth_r = (prob_r * (1.0 - t_r * t_r).clamp(min=0.0) * abs(eff_scale))[rem_mask]
            torch.testing.assert_close(online_amax[r], smooth_r.max(), atol=1e-6, rtol=1e-5)


def test_topk8_split_deduplicates_target_inside_vs_outside_topk_and_cleans_u_max():
    """Verify target ``y`` is never double-counted whether ``y`` sits inside or outside the raw top-8 logits,
    that ``row_amax`` strictly excludes target + all 8 top-K entries (eliminating scale pollution), and that
    the gather-add reference defensively ignores any injected duplicate target index."""
    gen = torch.Generator().manual_seed(2027)
    n_rows, vocab, hidden_dim = 16, 2048, 64
    raw = torch.randn((n_rows, vocab), generator=gen, dtype=torch.float64) * 4.0 - 25.0
    weight = torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float64) * 0.1
    targets = torch.empty((n_rows,), dtype=torch.int64)

    # Construct sharp multi-peak rows with target y at rank 0 (argmax), rank 3 (inside top-8), rank 7 (edge),
    # rank 12 (outside top-8), and ignored.
    peak_vals = [72.0, 64.0, 61.0, 58.0, 55.0, 52.0, 49.0, 46.0, 43.0, 32.0, 28.0, 24.0, 20.0]
    target_ranks = [0, 0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 0, 3, 12, -1]
    for r, tr in enumerate(target_ranks):
        cols = torch.randperm(vocab, generator=gen)[: len(peak_vals)]
        for j, val in enumerate(peak_vals):
            raw[r, cols[j]] = val
        targets[r] = LABEL_IGNORE_INDEX if tr < 0 else int(cols[tr].item())

    grad_scale = 1.0 / n_rows
    _, _, _, d_smooth_k1, _, amax_k1 = muse_softcap_ce_split_reference(
        raw, targets, grad_scale=grad_scale, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP, top_k=0
    )
    _, _, _, d_smooth_k8, coeff_k8, amax_k8, topk_idx, topk_coeff = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
        top_k=MUSE_CE_SPLIT_TOP_K,
    )

    # Clean u_max strictly equals max(|d_smooth_k8|) and removes massive scale pollution from excluded top peaks.
    torch.testing.assert_close(amax_k8, d_smooth_k8.abs().amax(dim=-1), atol=1e-15, rtol=1e-14)
    assert amax_k1.max().item() > 5.0 * amax_k8.max().item()

    # Exact FP64 equivalence and strict target deduplication for both inside-top8 and outside-top8 targets.
    dh_oracle = _fp64_full_dh(raw, weight, targets, grad_scale, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP)
    dh_k8 = muse_lm_head_add_target_rows_reference(
        d_smooth_k8 @ weight,
        weight,
        targets,
        coeff_k8,
        topk_idx=topk_idx,
        topk_coeff=topk_coeff,
        out_dtype=torch.float64,
    )
    assert (dh_k8 - dh_oracle).abs().max().item() < 1e-14
    for r in range(n_rows):
        y_r = int(targets[r].item())
        slots = [int(v) for v in topk_idx[r].tolist() if int(v) >= 0]
        if y_r == LABEL_IGNORE_INDEX:
            assert slots == []
        else:
            assert len(slots) == MUSE_CE_SPLIT_TOP_K
            assert y_r not in slots
            assert len(set(slots)) == MUSE_CE_SPLIT_TOP_K

    # Defensive deduplication in gather-add: injecting y into topk_idx must never double-count W[y].
    injected_idx = topk_idx.clone()
    injected_coeff = topk_coeff.clone()
    injected_idx[0, 0] = int(targets[0].item())
    injected_coeff[0, 0] = 999.0
    dh_defensive = muse_lm_head_add_target_rows_reference(
        d_smooth_k8 @ weight,
        weight,
        targets,
        coeff_k8,
        topk_idx=injected_idx,
        topk_coeff=injected_coeff,
        out_dtype=torch.float64,
    )
    # Row 0 loses slot 0 (replaced by ignored y), so its diff equals exactly -topk_coeff[0,0] * W[topk_idx[0,0]].
    expected_row0 = dh_k8[0] - topk_coeff[0, 0] * weight[int(topk_idx[0, 0].item())]
    torch.testing.assert_close(dh_defensive[0], expected_row0, atol=1e-14, rtol=1e-13)


def test_off_target_topk8_split_slashes_sharp_softmax_nvfp4_sr_error_below_0p4_pct():
    """On realistic sharp multi-candidate SFT logits (target inside and outside top-8), exact target + top-8
    split with clean ``u_max`` slashes simulated NVFP4-SR ``relL2(dH)`` by > 5x vs top-2 (clearing <= 0.4%)."""
    gen = torch.Generator().manual_seed(42)
    n_rows, vocab, hidden_dim = 64, 4096, 256
    weight = (torch.randn((vocab, hidden_dim), generator=gen, dtype=torch.float32) * 0.03).to(torch.bfloat16)
    raw_f32 = torch.randn((n_rows, vocab), generator=gen, dtype=torch.float32) * 7.5 - 32.0
    targets = torch.empty((n_rows,), dtype=torch.int64)
    for r in range(n_rows):
        cands = torch.randperm(vocab, generator=gen)[:24]
        base_top = 56.0 + float((r % 5) * 4.0)
        gaps = torch.tensor(
            [0.0, 2.5, 4.8, 7.0, 9.2, 11.4, 13.6, 15.8, 18.0, 24.0, 28.0, 32.0] + [36.0 + 2.0 * j for j in range(12)],
            dtype=torch.float32,
        )
        raw_f32[r, cands] = base_top - gaps
        if r % 4 != 0:
            targets[r] = cands[0]
        elif r % 8 == 0:
            targets[r] = cands[2]
        else:
            targets[r] = cands[9]
    raw = raw_f32.to(torch.bfloat16)
    grad_scale = torch.tensor(1.0 / n_rows, dtype=torch.float32)

    _, _, _, draw_bf16 = muse_softcap_ce_reference(
        raw, targets, grad_scale=grad_scale, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP
    )
    assert draw_bf16 is not None
    dh_exact = torch.mm(draw_bf16.float(), weight.float())

    qw, sfw, ptsw = quantize_nvfp4_blocked_ref(weight.t().contiguous(), use_sr=False, use_four_six=True)
    wt_deq = dequantize_nvfp4_blocked_ref(qw, sfw, ptsw)

    # Top-2 baseline (target + 1 off-target peak).
    _, _, _, d_k2, coeff_k2, _, idx_k2, c_k2 = muse_softcap_ce_split_reference(
        raw, targets, grad_scale=grad_scale, logit_scale=_MUSE_OUTPUT_MULT, softcap=_MUSE_SOFTCAP, top_k=1
    )
    q2, sf2, pts2 = quantize_nvfp4_blocked_ref(d_k2, use_sr=True, use_four_six=False, sr_seed=7)
    dh_k2 = muse_lm_head_add_target_rows_reference(
        torch.mm(dequantize_nvfp4_blocked_ref(q2, sf2, pts2), wt_deq.t()),
        weight,
        targets,
        coeff_k2,
        topk_idx=idx_k2,
        topk_coeff=c_k2,
        out_dtype=torch.float32,
    )

    # Top-8 exact split (target + 8 distinct off-target peaks + clean u_max).
    _, _, _, d_k8, coeff_k8, amax_k8, idx_k8, c_k8 = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
        top_k=MUSE_CE_SPLIT_TOP_K,
    )
    assert d_k8[torch.arange(n_rows), targets].abs().max().item() == 0.0
    for k in range(MUSE_CE_SPLIT_TOP_K):
        assert d_k8[torch.arange(n_rows), idx_k8[:, k].to(torch.int64)].abs().max().item() == 0.0
    torch.testing.assert_close(amax_k8, d_k8.abs().amax(dim=-1), atol=1e-7, rtol=1e-6)

    q8, sf8, pts8 = quantize_nvfp4_blocked_ref(d_k8, use_sr=True, use_four_six=False, sr_seed=7)
    dh_k8 = muse_lm_head_add_target_rows_reference(
        torch.mm(dequantize_nvfp4_blocked_ref(q8, sf8, pts8), wt_deq.t()),
        weight,
        targets,
        coeff_k8,
        topk_idx=idx_k8,
        topk_coeff=c_k8,
        out_dtype=torch.float32,
    )

    rel_k2 = ((dh_k2 - dh_exact).norm() / dh_exact.norm()).item()
    rel_k8 = ((dh_k8 - dh_exact).norm() / dh_exact.norm()).item()
    cos_k8 = F.cosine_similarity(dh_k8.flatten(), dh_exact.flatten(), dim=0).item()
    assert rel_k8 <= 0.004, (
        f"Expected Top-8 NVFP4-SR relL2 <= 0.4%, got {rel_k8 * 100:.4f}% (Top-2={rel_k2 * 100:.4f}%)"
    )
    assert rel_k2 / max(rel_k8, 1e-12) >= 5.0, (
        f"Expected Top-8 to beat Top-2 by >= 5x, got Top-2={rel_k2 * 100:.4f}% vs Top-8={rel_k8 * 100:.4f}%"
    )
    assert cos_k8 > 0.99999, f"Expected Top-8 sharp-softmax cos > 0.99999, got {cos_k8:.7f}"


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
    # Arbitrary non-power-of-two softcaps fall back to exact tl.math.div_rn; fast inv_cap is strictly gated.
    for kernel in (_muse_softcap_ce_split_pass1_kernel, _muse_softcap_d_smooth_to_nvfp4_sr_kernel):
        src = getattr(kernel, "src", None) or inspect.getsource(getattr(kernel, "fn", kernel))
        assert "tl.math.div_rn" in src
    assert _can_use_inv_softcap(torch.bfloat16, 20.0) is True
    assert _can_use_inv_softcap(torch.bfloat16, 16.0) is True
    assert _can_use_inv_softcap(torch.float16, 32.0) is True
    assert _can_use_inv_softcap(torch.float32, 16.0) is True
    assert _can_use_inv_softcap(torch.bfloat16, 30.0) is False
    assert _can_use_inv_softcap(torch.float16, 20.0) is False
    assert _can_use_inv_softcap(torch.float32, 20.0) is False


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
    w_pack = QuantizedMatrix(qdata=qw, scale=sfw, quant_format="nvfp4", per_tensor_scale=ptsw)
    sm120_dense_lowp._nvfp4_bwd_only_weight_cache[id(w)] = (
        sm120_dense_lowp._nvfp4_bwd_only_weight_fingerprint(w, True),
        w_pack,
    )
    # Pinning captured graph buffers keeps strong refs alive across opt-out and frees cleanly on release or weight GC.
    sm120_dense_lowp.pin_sm120_nvfp4_bwd_weight(w, w_pack)
    muse_glimmer._pin_nvfp4_captured_buffers(w, w_pack, s1)
    assert sm120_dense_lowp.evict_sm120_nvfp4_bwd_weight(w) is False
    assert id(w) in sm120_dense_lowp._nvfp4_bwd_only_weight_cache
    muse_glimmer._clear_nvfp4_chunk_scratch(torch.device("cpu"))
    assert torch.device("cpu") not in muse_glimmer._nvfp4_chunk_scratch_cache
    pinned = muse_glimmer._nvfp4_captured_graph_pins.get(id(w), [])
    assert w_pack in pinned and s1 in pinned
    muse_glimmer.release_muse_nvfp4_bwd_captured_pins(w)
    assert id(w) not in muse_glimmer._nvfp4_captured_graph_pins
    assert sm120_dense_lowp.evict_sm120_nvfp4_bwd_weight(w) is True
    # Weight GC automatically drops weakref-finalized NVFP4 capture pins without leaking ~0.89 GB packs.
    w_tmp = torch.randn((192, 128), dtype=torch.bfloat16)
    wid_tmp = id(w_tmp)
    sm120_dense_lowp.pin_sm120_nvfp4_bwd_weight(w_tmp, w_pack)
    muse_glimmer._pin_nvfp4_captured_buffers(w_tmp, w_pack, s1)
    assert wid_tmp in muse_glimmer._nvfp4_captured_graph_pins
    assert wid_tmp in sm120_dense_lowp._nvfp4_bwd_only_captured_pins
    del w_tmp
    gc.collect()
    assert wid_tmp not in muse_glimmer._nvfp4_captured_graph_pins
    assert wid_tmp not in sm120_dense_lowp._nvfp4_bwd_only_captured_pins
    muse_glimmer._clear_nvfp4_chunk_scratch()
    assert not muse_glimmer._nvfp4_captured_graph_pins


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

    loss_k, hits_k, ent_k, q_k, sf_k, pts_k, coeff_k, topk_idx_k, topk_coeff_k = muse_fused_softcap_ce_split_nvfp4_sr(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
        use_sr=False,
    )
    loss_r, hits_r, ent_r, d_smooth_r, coeff_r, row_amax_r, topk_idx_r, topk_coeff_r = muse_softcap_ce_split_reference(
        raw,
        targets,
        grad_scale=grad_scale,
        logit_scale=_MUSE_OUTPUT_MULT,
        softcap=_MUSE_SOFTCAP,
        top_k=MUSE_CE_SPLIT_TOP_K,
    )
    torch.testing.assert_close(loss_k, loss_r, atol=1e-4, rtol=1e-4)
    assert hits_k is not None and hits_r is not None and torch.equal(hits_k, hits_r)
    assert ent_k is not None and ent_r is not None
    torch.testing.assert_close(ent_k, ent_r, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(coeff_k, coeff_r, atol=1e-5, rtol=1e-4)
    # BF16 softcap can tie across vocab entries; verify sorted top-K magnitudes, distinctness, target exclusion,
    # clean per-tensor scale, and zeroing of every kernel-selected top-K index in the NVFP4 residual.
    torch.testing.assert_close(
        topk_coeff_k.abs().sort(dim=-1, descending=True).values,
        topk_coeff_r.abs().sort(dim=-1, descending=True).values,
        atol=1e-5,
        rtol=1e-4,
    )
    expected_pts = max(float(row_amax_r.max().item()) / (448.0 * 6.0), 1e-12)
    torch.testing.assert_close(
        pts_k, torch.tensor([expected_pts], device=device, dtype=torch.float32), atol=1e-7, rtol=1e-4
    )

    deq_k = dequantize_nvfp4_blocked_ref(q_k, sf_k, pts_k, cols=vocab)
    for r in range(n_rows):
        y_r = int(targets[r].item())
        slots = [int(v) for v in topk_idx_k[r].tolist() if int(v) >= 0]
        if y_r == LABEL_IGNORE_INDEX:
            assert slots == []
            assert topk_coeff_k[r].abs().max().item() == 0.0
        else:
            assert y_r not in slots
            assert len(slots) == len(set(slots))
            assert deq_k[r, y_r].item() == 0.0
            for idx_k in slots:
                assert 0 <= idx_k < vocab
                assert deq_k[r, idx_k].item() == 0.0
    if upstream == 0.0:
        assert deq_k.abs().max().item() == 0.0
    else:
        assert deq_k[4].abs().max().item() == 0.0
        # Compare dequantized smooth residual against exact reference zeroed at kernel's selected top-K indices.
        _, _, _, d_smooth_target_only, _, _ = muse_softcap_ce_split_reference(
            raw,
            targets,
            grad_scale=grad_scale,
            logit_scale=_MUSE_OUTPUT_MULT,
            softcap=_MUSE_SOFTCAP,
            top_k=0,
        )
        d_smooth_expected = d_smooth_target_only.clone()
        for r in range(n_rows):
            for idx_k in topk_idx_k[r].tolist():
                if int(idx_k) >= 0:
                    d_smooth_expected[r, int(idx_k)] = 0.0
        rel_err = ((deq_k - d_smooth_expected).norm() / d_smooth_expected.norm().clamp(min=1e-12)).item()
        assert rel_err < 0.15

    # Target + top-8 row gather-add kernel matches reference bit-for-bit.
    dh_in = torch.randn((n_rows, hidden_dim), device=device, dtype=torch.bfloat16)
    dh_out = muse_lm_head_add_target_rows(
        dh_in,
        weight,
        targets,
        coeff_k,
        topk_idx=topk_idx_k,
        topk_coeff=topk_coeff_k,
        ignore_index=LABEL_IGNORE_INDEX,
    )
    dh_ref = muse_lm_head_add_target_rows_reference(
        dh_in,
        weight,
        targets,
        coeff_k,
        topk_idx=topk_idx_k,
        topk_coeff=topk_coeff_k,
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
