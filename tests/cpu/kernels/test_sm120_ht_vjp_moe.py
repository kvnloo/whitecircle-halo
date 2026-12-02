#!/usr/bin/env python
"""CPU & ``TRITON_INTERPRET=1`` verification for WOR Head-Tail HT-VJP (``halo/kernels/sm120_ht_vjp_moe.py``):
env config, structural compaction invariants, exact subset unbiasedness, Philox Monte-Carlo unbiasedness,
zero-copy indirect Reverse SonicMoE bit-parity, Inkling2 frozen-MoE autograd parity, and ``sm_120`` compilation."""

from __future__ import annotations

import itertools
import math
import subprocess
import tempfile

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import sm120_ht_vjp_moe
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_sonicmoe_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.sm120_ht_vjp_moe import (
    ht_vjp_select_and_pack_cpu,
    resolve_ht_vjp_config,
)
from tests.common.repo import probe_findings

_NVFP4_DENOMINATOR = 448.0 * 6.0
_MARKER = "HT_VJP_PROBE:"


def _random_nvfp4_bank(experts: int, n: int, k: int, seed: int) -> FrozenExpertBank:
    gen = torch.Generator().manual_seed(seed)
    data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, generator=gen)
    scales = (torch.rand((experts, n, k // 16), generator=gen) * 2.0 + 0.25).to(torch.float8_e4m3fn)
    amax = torch.rand((experts,), generator=gen) * 1.5 + 0.5
    return FrozenExpertBank("nvfp4", data, scales, amax / _NVFP4_DENOMINATOR)


def _make_routing(n_tokens: int, num_experts: int, top_k: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    scores = torch.sigmoid(torch.randn((n_tokens, num_experts), generator=gen) * 1.4 - 1.5)
    vals, experts = torch.topk(scores, top_k, dim=-1, sorted=False)
    weights = 8.0 * vals / (vals.sum(dim=-1, keepdim=True) + 1e-12)
    return experts, weights


def _check_compaction_invariants(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_experts: int,
    k_bwd: int,
    k_head: int,
    bwd_token_idx: torch.Tensor,
    bwd_offs: torch.Tensor,
    bwd_ht_weights: torch.Tensor,
    bwd_inv_map: torch.Tensor,
    bwd_fwd_row_idx: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_weights: torch.Tensor,
    offs: torch.Tensor,
    inv_map: torch.Tensor,
) -> None:
    n_tokens, top_k = experts.shape
    m_bwd = n_tokens * k_bwd
    m_fwd = n_tokens * top_k
    k_tail = k_bwd - k_head
    tail_mult = float(top_k - k_head) / float(k_tail)

    assert bwd_token_idx.shape == (m_bwd,)
    assert bwd_offs.shape == (num_experts,)
    assert bwd_ht_weights.shape == (m_bwd,)
    assert bwd_inv_map.shape == (n_tokens, k_bwd)
    assert bwd_fwd_row_idx.shape == (m_bwd,)

    # Strictly increasing forward row indices preserve exact forward expert sorting.
    assert (bwd_fwd_row_idx[1:] > bwd_fwd_row_idx[:-1]).all()
    assert (bwd_fwd_row_idx >= 0).all() and (bwd_fwd_row_idx < m_fwd).all()
    torch.testing.assert_close(bwd_token_idx, sorted_token_idx[bwd_fwd_row_idx], rtol=0, atol=0)

    # bwd_offs is non-decreasing, ends at m_bwd, and every expert slice maps strictly inside its forward slice.
    assert int(bwd_offs[-1].item()) == m_bwd
    assert (bwd_offs[1:] >= bwd_offs[:-1]).all()
    fwd_starts = torch.cat([torch.zeros(1, dtype=torch.int32), offs[:-1]])
    bwd_starts = torch.cat([torch.zeros(1, dtype=torch.int32), bwd_offs[:-1]])
    for e in range(num_experts):
        bs, be = int(bwd_starts[e].item()), int(bwd_offs[e].item())
        fs, fe = int(fwd_starts[e].item()), int(offs[e].item())
        if be > bs:
            r_slice = bwd_fwd_row_idx[bs:be]
            assert (r_slice >= fs).all() and (r_slice < fe).all()

    # Every token has exactly k_bwd entries in bwd_inv_map (strictly ascending), head kept at 1.0x, tail at mult.
    for t in range(n_tokens):
        pos = bwd_inv_map[t]
        assert (pos[1:] > pos[:-1]).all()
        assert (bwd_token_idx[pos] == t).all()
        chosen_r = bwd_fwd_row_idx[pos]
        chosen_w = bwd_ht_weights[pos]

        fwd_r = inv_map[t]
        fwd_w = sorted_weights[fwd_r].float()
        order = torch.argsort(fwd_w, descending=True, stable=True)
        head_r = set(fwd_r[order[:k_head]].tolist())
        tail_r = set(fwd_r[order[k_head:]].tolist())
        chosen_set = set(chosen_r.tolist())
        assert head_r.issubset(chosen_set)
        assert len(chosen_set & tail_r) == k_tail

        for r_val, hw_val in zip(chosen_r.tolist(), chosen_w.tolist(), strict=True):
            orig_w = float(sorted_weights[r_val].item())
            expected_hw = orig_w if r_val in head_r else orig_w * tail_mult
            assert math.isclose(hw_val, expected_hw, rel_tol=1e-5, abs_tol=1e-6)


def test_env_config_resolution(monkeypatch):
    for key in (
        "HALO_MOE_HT_VJP_K_BWD",
        "HALO_MOE_HT_VJP_K_HEAD",
        "HALO_MOE_HT_VJP_MIN_TOKENS",
        "HALO_MOE_HT_VJP_SAMPLER",
    ):
        monkeypatch.delenv(key, raising=False)
    # Default ("auto" + "pps"): exact below 2048, K_bwd=5 (h_min=0 water-fill) for 2048..10239, K_bwd=4 for >=10240.
    assert sm120_ht_vjp_moe.ht_vjp_sampler() == "pps"
    assert resolve_ht_vjp_config(64, 8) is None
    assert resolve_ht_vjp_config(1024, 8) is None
    assert resolve_ht_vjp_config(2048, 8) == (5, 0)
    assert resolve_ht_vjp_config(4096, 8) == (5, 0)
    assert resolve_ht_vjp_config(8192, 8) == (5, 0)
    assert resolve_ht_vjp_config(10240, 8) == (4, 0)
    assert resolve_ht_vjp_config(16384, 8) == (4, 0)
    assert resolve_ht_vjp_config(32768, 8) == (4, 0)
    assert resolve_ht_vjp_config(2048, 4) is None
    assert resolve_ht_vjp_config(16384, 4) is None

    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "pps_h2")
    assert resolve_ht_vjp_config(10240, 8) == (4, 2)
    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "pps_h3")
    assert resolve_ht_vjp_config(10240, 8) == (4, 3)
    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "uniform")
    assert resolve_ht_vjp_config(1024, 8) is None
    assert resolve_ht_vjp_config(2048, 8) == (5, 3)
    assert resolve_ht_vjp_config(10240, 8) == (4, 2)
    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "bogus_mode")
    assert sm120_ht_vjp_moe.ht_vjp_sampler() == "pps"

    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "uniform")
    for off_val in ("0", "off", "false", "none"):
        monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", off_val)
        assert resolve_ht_vjp_config(4096, 8) is None
        assert resolve_ht_vjp_config(16384, 8) is None

    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "auto")
    monkeypatch.setenv("HALO_MOE_HT_VJP_MIN_TOKENS", "4096")
    assert resolve_ht_vjp_config(2048, 8) is None
    assert resolve_ht_vjp_config(4096, 8) == (5, 3)
    assert resolve_ht_vjp_config(10240, 8) == (4, 2)
    monkeypatch.delenv("HALO_MOE_HT_VJP_MIN_TOKENS", raising=False)

    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "4")
    assert resolve_ht_vjp_config(24, 8) == (4, 2)
    assert resolve_ht_vjp_config(1024, 8) == (4, 2)
    assert resolve_ht_vjp_config(4096, 8) == (4, 2)
    assert resolve_ht_vjp_config(4096, 4) is None
    assert resolve_ht_vjp_config(0, 8) is None

    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "6")
    assert resolve_ht_vjp_config(1024, 8) == (6, 4)
    assert resolve_ht_vjp_config(16384, 8) == (6, 4)

    monkeypatch.setenv("HALO_MOE_HT_VJP_MIN_TOKENS", "4096")
    assert resolve_ht_vjp_config(1024, 8) is None
    assert resolve_ht_vjp_config(2048, 8) is None
    assert resolve_ht_vjp_config(4096, 8) == (6, 4)

    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "4")
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_HEAD", "1")
    assert resolve_ht_vjp_config(4096, 8) == (4, 1)
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_HEAD", "3")
    assert resolve_ht_vjp_config(4096, 8) == (4, 3)
    # Invalid k_head >= k_bwd warns and falls back to auto (h=2 for uniform).
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_HEAD", "4")
    assert resolve_ht_vjp_config(4096, 8) == (4, 2)


@pytest.mark.parametrize(
    ("n_tokens", "num_experts", "top_k", "k_bwd", "k_head"),
    [
        (1, 16, 8, 4, 2),
        (67, 32, 8, 4, 2),
        (67, 32, 8, 6, 4),
        (35, 16, 8, 4, 3),
        (35, 16, 8, 4, 1),
        (25, 16, 6, 3, 1),
    ],
)
def test_cpu_select_and_pack_invariants(n_tokens, num_experts, top_k, k_bwd, k_head):
    experts, weights = _make_routing(n_tokens, num_experts, top_k, seed=11)
    sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_experts, None)
    bwd_token_idx, bwd_offs, bwd_ht_weights, bwd_inv_map, bwd_fwd_row_idx = ht_vjp_select_and_pack_cpu(
        inv_map,
        sorted_weights,
        sorted_token_idx,
        offs,
        k_bwd=k_bwd,
        k_head=k_head,
        seed_counter=torch.tensor([7], dtype=torch.int32),
        sampler="uniform",
    )
    _check_compaction_invariants(
        experts,
        weights,
        num_experts,
        k_bwd,
        k_head,
        bwd_token_idx,
        bwd_offs,
        bwd_ht_weights,
        bwd_inv_map,
        bwd_fwd_row_idx,
        sorted_token_idx,
        sorted_weights,
        offs,
        inv_map,
    )


@pytest.mark.parametrize(("k_bwd", "k_head"), [(4, 2), (6, 4)])
def test_exact_analytical_zero_bias_all_subsets(k_bwd, k_head):
    """Exact analytical expectation over all C(6,2)=15 (K_bwd=4) and C(4,2)=6 (K_bwd=6) tail subsets has 0.0 bias."""
    torch.manual_seed(42)
    n_tokens, hidden, top_k = 32, 48, 8
    k_tail = k_bwd - k_head
    n_tail = top_k - k_head
    tail_mult = float(n_tail) / float(k_tail)

    scores = torch.sigmoid(torch.randn(n_tokens, top_k, dtype=torch.float64) * 1.3 - 1.0)
    w, _ = torch.sort(8.0 * scores / scores.sum(dim=-1, keepdim=True), dim=-1, descending=True)
    g_slots = torch.randn(n_tokens, top_k, hidden, dtype=torch.float64)

    g_exact = (w.unsqueeze(-1) * g_slots).sum(dim=1)
    g_head = (w[:, :k_head].unsqueeze(-1) * g_slots[:, :k_head, :]).sum(dim=1)

    subsets = list(itertools.combinations(range(k_head, top_k), k_tail))
    assert len(subsets) == (15 if (k_bwd, k_head) == (4, 2) else 6)

    g_expected = torch.zeros_like(g_exact)
    for sub in subsets:
        sub_t = torch.tensor(sub, dtype=torch.long)
        g_sub = g_head + tail_mult * (w[:, sub_t].unsqueeze(-1) * g_slots[:, sub_t, :]).sum(dim=1)
        g_expected += g_sub / len(subsets)

    rel_bias = (g_expected - g_exact).abs().max().item() / g_exact.abs().max().item()
    assert rel_bias < 1e-14


@pytest.mark.parametrize(("k_bwd", "h_min"), [(4, 0), (4, 2), (4, 3), (5, 0), (6, 0)])
def test_exact_analytical_zero_bias_pps_systematic(k_bwd, h_min):
    """Exact Lebesgue integration over U in [0, 1) proves 0.0 analytical bias (<1e-14), exact token routing-mass
    conservation on every draw, and strictly lower variance than uniform WOR for water-filling systematic PPS."""
    torch.manual_seed(53)
    n_tokens, hidden, top_k = 16, 24, 8
    logits = torch.randn(n_tokens, 128, dtype=torch.float64) * 1.8 - 2.0
    vals, _ = torch.topk(torch.sigmoid(logits), top_k, dim=-1, sorted=True)
    w = 8.0 * vals / vals.sum(dim=-1, keepdim=True)
    # Include an extreme-spike token that triggers head water-filling promotion even from h_min=0.
    w[0] = torch.tensor([4.8, 1.5, 0.7, 0.4, 0.25, 0.18, 0.10, 0.07], dtype=torch.float64)
    trunk = torch.randn(n_tokens, 1, hidden, dtype=torch.float64)
    g_slots = math.sqrt(0.4) * trunk + math.sqrt(0.6) * torch.randn(n_tokens, top_k, hidden, dtype=torch.float64)
    g_exact = (w.unsqueeze(-1) * g_slots).sum(dim=1)

    g_expected = torch.zeros_like(g_exact)
    var_pps = 0.0
    for t in range(n_tokens):
        wt = w[t]
        h = h_min
        while h < k_bwd:
            rem_k = k_bwd - h
            rem_sum = wt[h:].sum().item()
            if rem_k * wt[h].item() >= rem_sum:
                h += 1
            else:
                break
        t_star = k_bwd - h
        rem_sum = wt[h:].sum().item()
        c_hi = torch.zeros(top_k, dtype=torch.float64)
        if t_star > 0:
            c_hi[h:] = (wt[h:].cumsum(0) / rem_sum) * t_star
            c_hi[-1] = float(t_star)

        # Exact piecewise-constant breakpoints of systematic PPS in [0, 1).
        pts = sorted({0.0, 1.0, *((float(c_hi[r].item()) % 1.0) for r in range(h, top_k - 1))})
        for lo, hi in zip(pts[:-1], pts[1:], strict=True):
            width = hi - lo
            if width <= 1e-15:
                continue
            u_mid = 0.5 * (lo + hi)
            chosen = list(range(h))
            for k in range(t_star):
                target = k + u_mid
                for r in range(h, top_k):
                    if c_hi[r].item() > target:
                        chosen.append(r)
                        break
            assert len(chosen) == k_bwd and len(set(chosen)) == k_bwd
            ht_vec = torch.zeros(top_k, dtype=torch.float64)
            for r in chosen:
                ht_vec[r] = wt[r] if r < h else rem_sum / t_star
            # Exact total routing mass conserved on every draw!
            assert abs(ht_vec.sum().item() - wt.sum().item()) < 1e-12
            g_draw = (ht_vec.unsqueeze(-1) * g_slots[t]).sum(dim=0)
            g_expected[t] += width * g_draw
            var_pps += width * (g_draw - g_exact[t]).pow(2).sum().item()

    rel_bias = (g_expected - g_exact).abs().max().item() / g_exact.abs().max().item()
    assert rel_bias < 1e-14

    if (k_bwd, h_min) == (4, 0):
        # Verify strictly lower exact variance than uniform WOR h2+t2.
        subsets = list(itertools.combinations(range(2, top_k), 2))
        var_unif = 0.0
        for t in range(n_tokens):
            wt = w[t]
            g_head = (wt[:2].unsqueeze(-1) * g_slots[t, :2]).sum(dim=0)
            for sub in subsets:
                sub_t = torch.tensor(sub, dtype=torch.long)
                g_sub = g_head + 3.0 * (wt[sub_t].unsqueeze(-1) * g_slots[t, sub_t]).sum(dim=0)
                var_unif += (g_sub - g_exact[t]).pow(2).sum().item() / len(subsets)
        assert var_pps < var_unif * 0.85, f"Expected >=15% variance reduction: pps={var_pps:.4f} vs unif={var_unif:.4f}"


def test_triton_interpret_select_pack_invariants_and_unbiasedness():
    """Run all 5 Triton selection/compaction kernels under TRITON_INTERPRET=1: exact invariants + Philox unbiasedness."""
    probe = """
import os, math
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
from halo.kernels import sm120_ht_vjp_moe as ht
from halo.kernels.moe_route_sort import sort_routing_by_expert

# Use small compaction block size so multi-block scan & compaction are thoroughly exercised.
ht._SELECT_BLOCK_N = 16
ht._COMPACT_BLOCK_M = 64
ht._SCAN_CHUNK = 4
ht._OFFS_BLOCK_E = 16

findings = []
torch.manual_seed(17)

# 1. Structural invariants across K_TAIL = 1, 2 (h=2 & h=4), 3, including non-power-of-2 top_k=6 & empty experts.
for n_tokens, num_experts, top_k, k_bwd, k_head in [
    (37, 24, 8, 4, 2),
    (37, 24, 8, 6, 4),
    (21, 20, 8, 4, 3),
    (21, 20, 8, 4, 1),
    (19, 16, 6, 3, 1),
]:
    scores = torch.sigmoid(torch.randn(n_tokens, num_experts) * 1.4 - 1.5)
    vals, experts = torch.topk(scores, top_k, dim=-1, sorted=False)
    weights = (8.0 * vals / vals.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    st_idx, sw, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_experts, None)
    seed = torch.tensor([101], dtype=torch.int32)
    bt_idx, boffs, bhw, binv, bfwd = ht.ht_vjp_select_and_pack_triton(
        inv_map, sw, st_idx, offs, k_bwd=k_bwd, k_head=k_head, seed_counter=seed, sampler="uniform"
    )
    m_bwd = n_tokens * k_bwd
    tail_mult = float(top_k - k_head) / float(k_bwd - k_head)
    if bt_idx.shape != (m_bwd,) or int(boffs[-1].item()) != m_bwd:
        findings.append(f"shape mismatch {(n_tokens, k_bwd, k_head)}")
    if not (bfwd[1:] > bfwd[:-1]).all() or not torch.equal(bt_idx, st_idx[bfwd]):
        findings.append(f"order mismatch {(n_tokens, k_bwd, k_head)}")
    fwd_starts = torch.cat([torch.zeros(1, dtype=torch.int32), offs[:-1]])
    bwd_starts = torch.cat([torch.zeros(1, dtype=torch.int32), boffs[:-1]])
    for e in range(num_experts):
        bs, be = int(bwd_starts[e]), int(boffs[e])
        fs, fe = int(fwd_starts[e]), int(offs[e])
        if be > bs and not ((bfwd[bs:be] >= fs).all() and (bfwd[bs:be] < fe).all()):
            findings.append(f"expert bounds mismatch e={e}")
    for t in range(n_tokens):
        pos = binv[t]
        if not ((pos[1:] > pos[:-1]).all() and (bt_idx[pos] == t).all()):
            findings.append(f"inv_map mismatch t={t}")
        fwd_r = inv_map[t]
        order = torch.argsort(sw[fwd_r].float(), descending=True, stable=True)
        head_r = set(fwd_r[order[:k_head]].tolist())
        chosen_r = bfwd[pos].tolist()
        if not head_r.issubset(set(chosen_r)):
            findings.append(f"head missing t={t}")
        for r_val, hw_val in zip(chosen_r, bhw[pos].tolist()):
            exp_w = float(sw[r_val].float().item()) * (1.0 if r_val in head_r else tail_mult)
            if not math.isclose(hw_val, exp_w, rel_tol=1e-5, abs_tol=1e-6):
                findings.append(f"weight mismatch t={t} r={r_val}")

# 2. Philox WOR uniformity & unbiasedness directly on _ht_vjp_select_kernel for K_bwd=4 (h2+t2) and K_bwd=6 (h4+t2).
# 512 tokens x 30 seeds = 15,360 independent Philox draws per config (fast under TRITON_INTERPRET=1).
n_tok = 512
top_k = 8
num_experts = 16
scores = torch.sigmoid(torch.randn(n_tok, num_experts) * 1.4 - 1.5)
vals, experts = torch.topk(scores, top_k, dim=-1, sorted=False)
weights = 8.0 * vals / vals.sum(dim=-1, keepdim=True)
st_idx, sw, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_experts, None)
w_tok = sw[inv_map].float()
desc_order = torch.argsort(w_tok, dim=1, descending=True, stable=True)
# Correlated expert VJP + noise (mirrors real dB = dH^T @ X where signal scales with N).
x_proj = torch.randn(n_tok, 4)
w_shared = torch.randn(4, 8)
g_rows = x_proj[st_idx] @ w_shared + 0.5 * torch.randn(n_tok * top_k, 8)
exact_vjp = (sw[inv_map].unsqueeze(-1) * g_rows[inv_map]).sum(dim=1)  # [N, 8]
exact_grad = exact_vjp.T @ x_proj  # [8, 4]

ht._SELECT_BLOCK_N = 64
n_trials = 30
for k_bwd, k_head in [(4, 2), (6, 4)]:
    k_tail = k_bwd - k_head
    n_tail = top_k - k_head
    expected_p_tail = float(k_tail) / float(n_tail)
    rank_hits = torch.zeros(top_k, dtype=torch.float64)
    pair_hits = {}
    grad_acc = torch.zeros_like(exact_grad, dtype=torch.float64)
    weight_sum = 0.0
    keep_slot = torch.empty(n_tok * top_k, dtype=torch.int8)
    ht_w = torch.empty(n_tok * top_k, dtype=torch.float32)
    seed = torch.zeros(1, dtype=torch.int32)
    for trial in range(1, n_trials + 1):
        seed.fill_(trial * 9973 + k_bwd)
        ht._ht_vjp_select_kernel[(triton.cdiv(n_tok, ht._SELECT_BLOCK_N),)](
            inv_map, sw, seed, keep_slot, ht_w, n_tok,
            TOP_K=top_k, K_PAD=8, K_HEAD=k_head, K_TAIL=k_tail, BLOCK_N=ht._SELECT_BLOCK_N,
        )
        kept_tok = (keep_slot[inv_map] >= 0)  # [n_tok, top_k]
        kept_by_rank = kept_tok.gather(1, desc_order)
        rank_hits += kept_by_rank.sum(dim=0).double()
        tail_cols = kept_by_rank[:, k_head:].nonzero(as_tuple=False)[:, 1].view(n_tok, k_tail)
        for p0, p1 in zip(tail_cols[:, 0].tolist(), tail_cols[:, 1].tolist(), strict=True):
            key = (p0, p1)
            pair_hits[key] = pair_hits.get(key, 0) + 1
        eff_w = torch.where(keep_slot >= 0, ht_w, torch.zeros_like(ht_w))
        weight_sum += eff_w.double().sum().item()
        vjp_trial = (eff_w[inv_map].unsqueeze(-1) * g_rows[inv_map]).sum(dim=1)
        grad_acc += (vjp_trial.T @ x_proj).double()

    total_draws = n_tok * n_trials
    p_hat = (rank_hits / total_draws).tolist()
    for r in range(k_head):
        if p_hat[r] != 1.0:
            findings.append(f"head rank {r} not 1.0: {p_hat[r]}")
    for r in range(k_head, top_k):
        if abs(p_hat[r] - expected_p_tail) > 0.02:
            findings.append(f"tail rank {r} prob drift k_bwd={k_bwd}: got {p_hat[r]:.4f}, exp {expected_p_tail:.4f}")
    n_pairs = (n_tail * (n_tail - 1)) // 2
    if len(pair_hits) != n_pairs:
        findings.append(f"missing tail pairs k_bwd={k_bwd}: saw {len(pair_hits)}/{n_pairs}")
    expected_pair_p = 1.0 / n_pairs
    for pair, cnt in pair_hits.items():
        if abs(cnt / total_draws - expected_pair_p) > 0.015:
            findings.append(f"pair {pair} drift k_bwd={k_bwd}: got {cnt/total_draws:.4f}, exp {expected_pair_p:.4f}")
    mean_w_err = abs((weight_sum / (n_trials * n_tok * top_k)) - sw.double().mean().item()) / sw.double().mean().item()
    grad_mean = (grad_acc / n_trials).float()
    grad_rel_err = (grad_mean - exact_grad).norm().item() / exact_grad.norm().item()
    if mean_w_err > 5e-3 or grad_rel_err > 0.025:
        findings.append(f"mc bias k_bwd={k_bwd}: mean_w_err={mean_w_err:.4e}, grad_rel_err={grad_rel_err:.4e}")

print("HT_VJP_PROBE:" + "|".join(findings))
"""
    assert probe_findings(probe, _MARKER) == []


def test_triton_interpret_pps_select_pack_invariants_and_unbiasedness():
    """Run ``_ht_vjp_select_pps_kernel`` + compaction under TRITON_INTERPRET=1: exact invariants, routing-mass
    conservation on edge cases, per-rank exact water-fill inclusion probs, and Philox Monte-Carlo unbiasedness."""
    probe = """
import os, math
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
from halo.kernels import sm120_ht_vjp_moe as ht
from halo.kernels.moe_route_sort import sort_routing_by_expert

ht._SELECT_BLOCK_N = 16
ht._COMPACT_BLOCK_M = 64
ht._SCAN_CHUNK = 4
ht._OFFS_BLOCK_E = 16

findings = []
torch.manual_seed(31)

# 1. Structural invariants + exact mass conservation across K_bwd=4 (h_min=0,2,3), 5 (0), 6 (0), and top_k=6.
for n_tokens, num_experts, top_k, k_bwd, h_min in [
    (37, 24, 8, 4, 0),
    (37, 24, 8, 4, 2),
    (37, 24, 8, 4, 3),
    (29, 20, 8, 5, 0),
    (37, 24, 8, 6, 0),
    (19, 16, 6, 3, 0),
]:
    scores = torch.sigmoid(torch.randn(n_tokens, num_experts) * 1.8 - 2.0)
    vals, experts = torch.topk(scores, top_k, dim=-1, sorted=False)
    weights = 8.0 * vals / vals.sum(dim=-1, keepdim=True)
    # Inject spike, equal, and zero edge-case rows.
    if top_k == 8 and n_tokens >= 4:
        weights[0] = torch.tensor([6.5, 0.8, 0.3, 0.15, 0.1, 0.08, 0.05, 0.02])
        weights[1] = torch.ones(8)
        weights[2] = torch.zeros(8)
        weights[3] = torch.tensor([2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.25, 0.25])
    weights = weights.to(torch.bfloat16)
    st_idx, sw, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_experts, None)
    seed = torch.tensor([202], dtype=torch.int32)
    bt_idx, boffs, bhw, binv, bfwd = ht.ht_vjp_select_and_pack_triton(
        inv_map, sw, st_idx, offs, k_bwd=k_bwd, k_head=h_min, seed_counter=seed, sampler="pps"
    )
    m_bwd = n_tokens * k_bwd
    if bt_idx.shape != (m_bwd,) or int(boffs[-1].item()) != m_bwd:
        findings.append(f"pps shape mismatch {(n_tokens, k_bwd, h_min)}")
    if not (bfwd[1:] > bfwd[:-1]).all() or not torch.equal(bt_idx, st_idx[bfwd]):
        findings.append(f"pps order mismatch {(n_tokens, k_bwd, h_min)}")
    for t in range(n_tokens):
        pos = binv[t]
        if not ((pos[1:] > pos[:-1]).all() and (bt_idx[pos] == t).all()):
            findings.append(f"pps inv_map mismatch t={t}")
        orig_mass = sw[inv_map[t]].float().sum().item()
        ht_mass = bhw[pos].float().sum().item()
        if not math.isclose(ht_mass, orig_mass, rel_tol=1e-4, abs_tol=1e-4):
            findings.append(f"pps mass mismatch t={t} got={ht_mass} exp={orig_mass}")

# 2. Philox per-rank exact water-filling inclusion probs & MC unbiasedness directly on _ht_vjp_select_pps_kernel.
n_tok = 512
top_k = 8
num_experts = 16
scores = torch.sigmoid(torch.randn(n_tok, num_experts) * 1.8 - 2.0)
vals, experts = torch.topk(scores, top_k, dim=-1, sorted=False)
weights = 8.0 * vals / vals.sum(dim=-1, keepdim=True)
st_idx, sw, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_experts, None)
w_tok = sw[inv_map].float()
desc_order = torch.argsort(w_tok, dim=1, descending=True, stable=True)
w_sorted = w_tok.gather(1, desc_order).double()

x_proj = torch.randn(n_tok, 4)
w_shared = torch.randn(4, 8)
g_rows = x_proj[st_idx] @ w_shared + 0.5 * torch.randn(n_tok * top_k, 8)
exact_vjp = (sw[inv_map].unsqueeze(-1) * g_rows[inv_map]).sum(dim=1)
exact_grad = exact_vjp.T @ x_proj

ht._SELECT_BLOCK_N = 64
n_trials = 30
for k_bwd, h_min in [(4, 0), (4, 3), (6, 0)]:
    # Compute exact theoretical mean inclusion prob per descending rank.
    pi_expected = torch.zeros(n_tok, top_k, dtype=torch.float64)
    for t in range(n_tok):
        wt = w_sorted[t]
        h = h_min
        while h < k_bwd:
            rem_k = k_bwd - h
            rem_sum = wt[h:].sum().item()
            if rem_k * wt[h].item() >= rem_sum:
                h += 1
            else:
                break
        if h > 0:
            pi_expected[t, :h] = 1.0
        if k_bwd > h:
            pi_expected[t, h:] = (k_bwd - h) * wt[h:] / wt[h:].sum()
    exp_rank_p = pi_expected.mean(dim=0).tolist()

    rank_hits = torch.zeros(top_k, dtype=torch.float64)
    grad_acc = torch.zeros_like(exact_grad, dtype=torch.float64)
    keep_slot = torch.empty(n_tok * top_k, dtype=torch.int8)
    ht_w = torch.empty(n_tok * top_k, dtype=torch.float32)
    seed = torch.zeros(1, dtype=torch.int32)
    for trial in range(1, n_trials + 1):
        seed.fill_(trial * 9973 + k_bwd * 13 + h_min)
        ht._ht_vjp_select_pps_kernel[(triton.cdiv(n_tok, ht._SELECT_BLOCK_N),)](
            inv_map, sw, seed, keep_slot, ht_w, n_tok,
            TOP_K=top_k, K_PAD=8, K_BWD=k_bwd, H_MIN=h_min, BLOCK_N=ht._SELECT_BLOCK_N,
        )
        kept_by_rank = (keep_slot[inv_map] >= 0).gather(1, desc_order)
        rank_hits += kept_by_rank.sum(dim=0).double()
        eff_w = torch.where(keep_slot >= 0, ht_w, torch.zeros_like(ht_w))
        vjp_trial = (eff_w[inv_map].unsqueeze(-1) * g_rows[inv_map]).sum(dim=1)
        grad_acc += (vjp_trial.T @ x_proj).double()

    p_hat = (rank_hits / (n_tok * n_trials)).tolist()
    for r in range(top_k):
        if abs(p_hat[r] - exp_rank_p[r]) > 0.02:
            findings.append(f"pps rank {r} prob drift ({k_bwd},{h_min}): got {p_hat[r]:.4f}, exp {exp_rank_p[r]:.4f}")
    grad_mean = (grad_acc / n_trials).float()
    grad_rel_err = (grad_mean - exact_grad).norm().item() / exact_grad.norm().item()
    if grad_rel_err > 0.02:
        findings.append(f"pps mc bias ({k_bwd},{h_min}): grad_rel_err={grad_rel_err:.4e}")

print("HT_VJP_PROBE:" + "|".join(findings))
"""
    assert probe_findings(probe, _MARKER) == []


def test_triton_interpret_indirect_glu_bwd_bit_exact():
    """Zero-copy indirect ``_fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel`` matches gathered Reverse SonicMoE
    bit-for-bit on both BF16 and block-64 FP8 saved ``gate_up``."""
    probe = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.sm120_ht_vjp_moe import _fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _fused_softcapped_glu_bwd_varlen_nvfp4_kernel,
    _softcapped_glu_grad_bound,
)

findings = []
torch.manual_seed(29)
num_experts = 4
m_fwd = 48
m_bwd = 24
k_mid = 64  # TWO_K = 128
gate_cap, up_cap = 4.0, 25.0
grad_bound = _softcapped_glu_grad_bound(gate_cap, up_cap)

# Strictly increasing selected forward rows across 4 experts.
fwd_row_idx = torch.tensor(sorted(torch.randperm(m_fwd)[:m_bwd].tolist()), dtype=torch.long)
bwd_offs = torch.tensor([5, 11, 18, 24], dtype=torch.int32)
gu_bf16 = torch.randn(m_fwd, 2 * k_mid, dtype=torch.bfloat16) * 2.0
d_mid = torch.randn(m_bwd, k_mid, dtype=torch.bfloat16) * 0.5
row_weights = torch.rand(m_bwd, dtype=torch.float32) * 3.0 + 0.1
g_ratio = torch.rand(num_experts, dtype=torch.float32) * 0.5 + 0.5
amax_val = (d_mid.float().abs() * row_weights[:, None]).max().to(torch.float32)
amax_i32 = amax_val.view(torch.int32).reshape(1)
seed = torch.tensor([42], dtype=torch.int32)
total_padded_rm = (m_bwd + num_experts * 128) // 128

# Block-64 FP8 saved gate_up (same format as _fused_softcapped_glu_varlen_nvfp4_kernel).
gu_f32 = gu_bf16.float().view(m_fwd, 2 * (k_mid // 64), 64)
gu_sc = (gu_f32.abs().amax(dim=-1) / 448.0).clamp(min=6.103515625e-5).to(torch.float16)
gu_f8 = (gu_f32 / gu_sc.float().unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(m_fwd, 2 * k_mid)

for saved_fp8 in (False, True):
    gu_full = gu_f8 if saved_fp8 else gu_bf16
    gu_sc_full = gu_sc if saved_fp8 else bwd_offs
    gu_gath = gu_full.index_select(0, fwd_row_idx).contiguous()
    gu_sc_gath = gu_sc.index_select(0, fwd_row_idx).contiguous() if saved_fp8 else bwd_offs

    pts_ref = torch.zeros(1, dtype=torch.float32)
    qa_ref = torch.zeros(m_bwd, k_mid, dtype=torch.uint8)
    sfa_ref = torch.zeros((1, total_padded_rm, (2 * k_mid) // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
    _fused_softcapped_glu_bwd_varlen_nvfp4_kernel[(4,)](
        gu_gath, gu_sc_gath, d_mid, row_weights, g_ratio, amax_i32,
        pts_ref, qa_ref, sfa_ref, bwd_offs, seed, gate_cap, up_cap, grad_bound,
        K=k_mid, NUM_EXPERTS=num_experts, NUM_PROGS=4,
        SAVED_FP8_GU=saved_fp8, HAS_ROW_WEIGHT=True, USE_G_RATIO=True, USE_MS_EDEN=False, USE_PTX=False,
    )

    pts_ht = torch.zeros(1, dtype=torch.float32)
    qa_ht = torch.zeros(m_bwd, k_mid, dtype=torch.uint8)
    sfa_ht = torch.zeros_like(sfa_ref)
    _fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel[(4,)](
        gu_full, gu_sc_full, fwd_row_idx, d_mid, row_weights, g_ratio, amax_i32,
        pts_ht, qa_ht, sfa_ht, bwd_offs, seed, gate_cap, up_cap, grad_bound,
        K=k_mid, NUM_EXPERTS=num_experts, NUM_PROGS=4,
        SAVED_FP8_GU=saved_fp8, HAS_ROW_WEIGHT=True, USE_G_RATIO=True, USE_MS_EDEN=False, USE_PTX=False,
    )

    if not torch.equal(pts_ht, pts_ref):
        findings.append(f"pts mismatch saved_fp8={saved_fp8}")
    if not torch.equal(qa_ht, qa_ref):
        findings.append(f"qa mismatch saved_fp8={saved_fp8}")
    if not torch.equal(sfa_ht.view(torch.uint8), sfa_ref.view(torch.uint8)):
        findings.append(f"sfa mismatch saved_fp8={saved_fp8}")

print("HT_VJP_PROBE:" + "|".join(findings))
"""
    assert probe_findings(probe, _MARKER) == []


def test_inkling2_frozen_moe_autograd_parity_and_unbiasedness(monkeypatch):
    """End-to-end ``frozen_bank_sonicmoe_ffn`` parity on real NVFP4 frozen banks:
    - Forward output is bit-identical across K_bwd = 0 (exact), 4, and 6 (0.000% step1_loss drift).
    - Router weight gradient ``d_weights`` is bit-identical (zero variance on router).
    - Monte-Carlo mean of ``d_tokens`` matches exact ``K_bwd = 0`` gradient with zero bias."""
    torch.manual_seed(77)
    n_tokens, hidden, mid, num_experts, top_k = 24, 64, 32, 16, 8
    gate_cap, up_cap = 4.0, 25.0

    gate_up_bank = _random_nvfp4_bank(num_experts, 2 * mid, hidden, seed=101)
    down_bank = _random_nvfp4_bank(num_experts, hidden, mid, seed=202)
    experts, weights = _make_routing(n_tokens, num_experts, top_k, seed=303)
    sorted_token_idx, sorted_weights_base, _, offs, inv_map = sort_routing_by_expert(
        experts, weights, num_experts, None
    )

    tokens_base = torch.randn(n_tokens, hidden, dtype=torch.float32) * 0.5
    grad_out = torch.randn(n_tokens, hidden, dtype=torch.float32) * 0.5

    # Exact baseline (HALO_MOE_HT_VJP_K_BWD=0).
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "0")
    monkeypatch.setenv("HALO_MOE_HT_VJP_MIN_TOKENS", "0")
    monkeypatch.delenv("HALO_MOE_HT_VJP_K_HEAD", raising=False)
    x_exact = tokens_base.clone().requires_grad_(True)
    w_exact = sorted_weights_base.clone().requires_grad_(True)
    y_exact = frozen_bank_sonicmoe_ffn(
        x_exact, w_exact, sorted_token_idx, inv_map, offs, gate_up_bank, down_bank, gate_cap=gate_cap, up_cap=up_cap
    )
    y_exact.backward(grad_out)
    dx_exact = x_exact.grad.detach()
    dw_exact = w_exact.grad.detach()

    # Check K_bwd = 4, 5, 6 across both PPS (default) and uniform samplers using retain_graph=True.
    n_trials = 1000
    for sampler in ("pps", "uniform"):
        monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", sampler)
        for k_bwd in (4, 5, 6):
            monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", str(k_bwd))
            x = tokens_base.clone().requires_grad_(True)
            w = sorted_weights_base.clone().requires_grad_(True)
            y = frozen_bank_sonicmoe_ffn(
                x, w, sorted_token_idx, inv_map, offs, gate_up_bank, down_bank, gate_cap=gate_cap, up_cap=up_cap
            )
            # Forward output is 100% bit-identical -> 0.000% step1_loss drift.
            torch.testing.assert_close(y, y_exact, rtol=0, atol=0)

            dx_acc = torch.zeros_like(dx_exact, dtype=torch.float64)
            for trial in range(n_trials):
                x.grad = None
                w.grad = None
                y.backward(grad_out, retain_graph=(trial + 1 < n_trials))
                if trial == 0:
                    # Router gradient d_weights is exact across all 8 experts -> zero variance!
                    torch.testing.assert_close(w.grad, dw_exact, rtol=0, atol=0)
                dx_acc += x.grad.double()

            dx_mean = (dx_acc / n_trials).float()
            rel_l2 = (dx_mean - dx_exact).norm().item() / dx_exact.norm().item()
            proj_err = abs((dx_mean * dx_exact).sum().item() - (dx_exact * dx_exact).sum().item()) / (
                (dx_exact * dx_exact).sum().item()
            )
            tol = 0.045 if k_bwd == 4 else (0.035 if k_bwd == 5 else 0.025)
            assert rel_l2 < tol, f"{sampler} k_bwd={k_bwd}: rel_l2={rel_l2:.4f}"
            assert proj_err < 5e-3, f"{sampler} k_bwd={k_bwd}: proj_err={proj_err:.4e}"


@pytest.mark.parametrize("arch", (100, 120), ids=lambda a: f"sm_{a}")
@pytest.mark.parametrize(("k_bwd", "k_head"), [(4, 2), (6, 4), (4, 3), (4, 1)])
def test_ht_vjp_kernels_compile_zero_stack_zero_local(arch, k_bwd, k_head):
    """Offline Blackwell compilation check: all HT-VJP Triton kernels compile with zero stack/local spill."""
    target = GPUTarget("cuda", arch, 32)
    k_tail = k_bwd - k_head
    specs = [
        (
            sm120_ht_vjp_moe._ht_vjp_select_kernel,
            {
                "inv_map_ptr": "*i64",
                "sorted_weights_ptr": "*bf16",
                "seed_ptr": "*i32",
                "keep_slot_ptr": "*i8",
                "ht_weight_ptr": "*fp32",
                "n_tokens": "i32",
                "TOP_K": "constexpr",
                "K_PAD": "constexpr",
                "K_HEAD": "constexpr",
                "K_TAIL": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"TOP_K": 8, "K_PAD": 8, "K_HEAD": k_head, "K_TAIL": k_tail, "BLOCK_N": 64},
            4,
        ),
        (
            sm120_ht_vjp_moe._ht_vjp_block_count_kernel,
            {"keep_slot_ptr": "*i8", "block_counts_ptr": "*i32", "m_fwd": "i32", "BLOCK_M": "constexpr"},
            {"BLOCK_M": 1024},
            4,
        ),
        (
            sm120_ht_vjp_moe._ht_vjp_scan_blocks_kernel,
            {"block_counts_ptr": "*i32", "block_offsets_ptr": "*i32", "n_blocks": "i32", "CHUNK": "constexpr"},
            {"CHUNK": 1024},
            4,
        ),
        (
            sm120_ht_vjp_moe._ht_vjp_compact_kernel,
            {
                "keep_slot_ptr": "*i8",
                "block_offsets_ptr": "*i32",
                "sorted_token_idx_ptr": "*i64",
                "ht_weight_ptr": "*fp32",
                "bwd_fwd_row_ptr": "*i64",
                "bwd_token_idx_ptr": "*i64",
                "bwd_ht_weight_ptr": "*fp32",
                "bwd_inv_map_ptr": "*i64",
                "row_prefix_ptr": "*i32",
                "m_fwd": "i32",
                "K_BWD": "constexpr",
                "BLOCK_M": "constexpr",
            },
            {"K_BWD": k_bwd, "BLOCK_M": 1024},
            4,
        ),
        (
            sm120_ht_vjp_moe._ht_vjp_gather_offs_kernel,
            {
                "offs_ptr": "*i32",
                "row_prefix_ptr": "*i32",
                "bwd_offs_ptr": "*i32",
                "num_experts": "i32",
                "BLOCK_E": "constexpr",
            },
            {"BLOCK_E": 256},
            4,
        ),
    ]
    if (k_bwd, k_head) == (4, 2):
        for pps_kb, pps_hm in ((4, 0), (4, 2), (4, 3), (5, 0), (6, 0)):
            specs.append(
                (
                    sm120_ht_vjp_moe._ht_vjp_select_pps_kernel,
                    {
                        "inv_map_ptr": "*i64",
                        "sorted_weights_ptr": "*bf16",
                        "seed_ptr": "*i32",
                        "keep_slot_ptr": "*i8",
                        "ht_weight_ptr": "*fp32",
                        "n_tokens": "i32",
                        "TOP_K": "constexpr",
                        "K_PAD": "constexpr",
                        "K_BWD": "constexpr",
                        "H_MIN": "constexpr",
                        "BLOCK_N": "constexpr",
                    },
                    {"TOP_K": 8, "K_PAD": 8, "K_BWD": pps_kb, "H_MIN": pps_hm, "BLOCK_N": 64},
                    4,
                )
            )
        specs.append(
            (
                sm120_ht_vjp_moe._fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel,
                {
                    "gu_ptr": "*bf16",
                    "gu_sc_ptr": "*i32",
                    "fwd_row_idx_ptr": "*i64",
                    "dmid_ptr": "*bf16",
                    "row_weights_ptr": "*fp32",
                    "g_ratio_ptr": "*fp32",
                    "amax_dmid_i32_ptr": "*i32",
                    "pts_a_out_ptr": "*fp32",
                    "qa_ptr": "*u8",
                    "sfa_ptr": "*fp8e4nv",
                    "offs_ptr": "*i32",
                    "sr_seed_ptr": "*i32",
                    "gate_cap": "fp32",
                    "up_cap": "fp32",
                    "grad_bound": "fp32",
                    "K": "constexpr",
                    "NUM_EXPERTS": "constexpr",
                    "NUM_PROGS": "constexpr",
                    "SAVED_FP8_GU": "constexpr",
                    "HAS_ROW_WEIGHT": "constexpr",
                    "USE_G_RATIO": "constexpr",
                    "USE_MS_EDEN": "constexpr",
                    "USE_PTX": "constexpr",
                },
                {
                    "K": 1152,
                    "NUM_EXPERTS": 128,
                    "NUM_PROGS": 752,
                    "SAVED_FP8_GU": False,
                    "HAS_ROW_WEIGHT": True,
                    "USE_G_RATIO": True,
                    "USE_MS_EDEN": False,
                    "USE_PTX": True,
                },
                8,
            )
        )

    for kernel, sig, constexprs, num_warps in specs:
        compiled = triton.compile(
            ASTSource(fn=kernel, signature=sig, constexprs=constexprs),
            target=target,
            options={"num_warps": num_warps, "num_stages": 2},
        )
        ptx = compiled.asm["ptx"]
        assert ".local" not in ptx, f"{kernel.__name__} sm_{arch} emitted .local memory!"
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            res_out = subprocess.check_output(["cuobjdump", "-res-usage", f.name], text=True)
        assert "STACK:0" in res_out and "LOCAL:0" in res_out, (
            f"{kernel.__name__} sm_{arch} non-zero stack/local:\n{res_out}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
