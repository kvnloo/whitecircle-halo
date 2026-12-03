#!/usr/bin/env python
"""CPU & ``TRITON_INTERPRET=1`` verification for WOR Head-Tail HT-VJP (``halo/kernels/sm120_ht_vjp_moe.py``):
env config, structural compaction invariants, exact subset unbiasedness, Philox Monte-Carlo unbiasedness,
zero-copy indirect Reverse SonicMoE bit-parity, Inkling2 frozen-MoE autograd parity, and ``sm_120`` compilation."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import tempfile

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import sm120_ht_vjp_moe, sm120_nvfp4_grouped_mm
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm_forward
from halo.kernels.lowp import frozen_bank as fb_mod
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_sonicmoe_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.sm120_ht_vjp_moe import (
    ht_vjp_prepack_enabled,
    ht_vjp_select_and_pack_cpu,
    moe_expert_replay_min_tokens,
    reset_ht_vjp_seed_state,
    resolve_ht_vjp_config,
    set_moe_memory_probe_active,
    should_use_moe_expert_replay,
)
from halo.models.activation_compression import (
    ActivationCompressionConfig,
    activation_compression_context_from_config,
)
from halo.models.gradient_checkpointing import scoped_checkpoint_func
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
        "HALO_MOE_HT_VJP_PREPACK",
        "HALO_MOE_HT_VJP_SAMPLER",
    ):
        monkeypatch.delenv(key, raising=False)
    assert ht_vjp_prepack_enabled() is True
    monkeypatch.setenv("HALO_MOE_HT_VJP_PREPACK", "0")
    assert ht_vjp_prepack_enabled() is False
    monkeypatch.delenv("HALO_MOE_HT_VJP_PREPACK", raising=False)
    # Default ("0"): exact full top_k backward (zero backward skipping!) across ALL sequence lengths.
    assert sm120_ht_vjp_moe.ht_vjp_sampler() == "pps"
    for n_tok in (64, 1024, 2048, 4096, 8192, 10240, 16384, 32768):
        assert resolve_ht_vjp_config(n_tok, 8) is None
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "bogus_value")
    assert resolve_ht_vjp_config(8192, 8) is None

    # Explicit opt-in ("auto" + "pps"): exact below 2048, K_bwd=5 (h_min=0 water-fill) for 2048..10239, K_bwd=4 for >=10240.
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "auto")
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
            inv_map, sw, seed, keep_slot, ht_w, n_tok, 0,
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
            inv_map, sw, seed, keep_slot, ht_w, n_tok, 0,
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

    # Check K_bwd = 4, 5, 6 across both PPS (default) and uniform samplers, with PREPACK=1 (default) and PREPACK=0.
    n_trials = 300
    for sampler in ("pps", "uniform"):
        monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", sampler)
        for k_bwd in (4, 5, 6):
            monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", str(k_bwd))
            monkeypatch.setenv("HALO_MOE_HT_VJP_PREPACK", "1")
            reset_ht_vjp_seed_state(torch.device("cpu"), step=0)

            dx_acc = torch.zeros_like(dx_exact, dtype=torch.float64)
            for trial in range(n_trials):
                x = tokens_base.clone().requires_grad_(True)
                w = sorted_weights_base.clone().requires_grad_(True)
                y = frozen_bank_sonicmoe_ffn(
                    x, w, sorted_token_idx, inv_map, offs, gate_up_bank, down_bank, gate_cap=gate_cap, up_cap=up_cap
                )
                if trial == 0:
                    # Forward output is 100% bit-identical -> 0.000% step1_loss drift.
                    torch.testing.assert_close(y, y_exact, rtol=0, atol=0)
                y.backward(grad_out)
                if trial == 0:
                    # Router gradient d_weights is exact across all 8 experts -> zero variance!
                    torch.testing.assert_close(w.grad, dw_exact, rtol=0, atol=0)
                dx_acc += x.grad.double()

            dx_mean = (dx_acc / n_trials).float()
            rel_l2 = (dx_mean - dx_exact).norm().item() / dx_exact.norm().item()
            proj_err = abs((dx_mean * dx_exact).sum().item() - (dx_exact * dx_exact).sum().item()) / (
                (dx_exact * dx_exact).sum().item()
            )
            tol = 0.075 if k_bwd == 4 else (0.060 if k_bwd == 5 else 0.045)
            assert rel_l2 < tol, f"{sampler} k_bwd={k_bwd}: rel_l2={rel_l2:.4f}"
            assert proj_err < 1.2e-2, f"{sampler} k_bwd={k_bwd}: proj_err={proj_err:.4e}"


@pytest.mark.parametrize("k_bwd", (4, 5, 6))
def test_triton_direct_fp8_prepack_bit_exact_and_bwd_parity(k_bwd):
    """TRITON_INTERPRET=1: direct selected-row FP8 pre-pack matches post-pack+gather bit-for-bit in fwd & bwd."""
    script = f"""
import os, json, torch
os.environ["TRITON_INTERPRET"] = "1"
import triton
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.sm120_ht_vjp_moe import (
    _fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel,
    ht_vjp_select_and_pack_triton,
)
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _fused_softcapped_glu_bwd_varlen_nvfp4_kernel,
    _fused_softcapped_glu_varlen_nvfp4_kernel,
    _softcapped_glu_grad_bound,
)

k_bwd = {k_bwd}
n_tokens, num_experts, top_k, k_mid = 32, 8, 8, 128
gate_cap, up_cap = 3.0, 2.0

gen = torch.Generator().manual_seed(900 + k_bwd)
scores = torch.sigmoid(torch.randn((n_tokens, num_experts), generator=gen) * 1.4 - 1.5)
vals, experts = torch.topk(scores, top_k, dim=-1, sorted=False)
weights = 8.0 * vals / (vals.sum(dim=-1, keepdim=True) + 1e-12)
sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(experts, weights, num_experts, None)

seed_counter = torch.tensor([17], dtype=torch.int32)
seed_salt = 0x13579BDF
bwd_tok, bwd_offs, bwd_w, bwd_inv, bwd_fwd_row, fwd_to_bwd = ht_vjp_select_and_pack_triton(
    inv_map,
    sorted_weights,
    sorted_token_idx,
    offs,
    k_bwd=k_bwd,
    k_head=0,
    seed_counter=seed_counter,
    seed_salt=seed_salt,
    sampler="pps",
    return_fwd_to_bwd=True,
)
m_fwd = n_tokens * top_k
m_bwd = n_tokens * k_bwd

# Verify exact bijection fwd_to_bwd[bwd_fwd_row[dst]] == dst and -1 elsewhere.
assert fwd_to_bwd.shape == (m_fwd,) and fwd_to_bwd.dtype == torch.int32
assert int((fwd_to_bwd >= 0).sum().item()) == m_bwd
assert torch.equal(fwd_to_bwd[bwd_fwd_row], torch.arange(m_bwd, dtype=torch.int32))

# Also verify matched-draw determinism: same (seed_counter, seed_salt) -> bit-identical draw.
bwd_tok2, bwd_offs2, bwd_w2, bwd_inv2, bwd_fwd_row2 = ht_vjp_select_and_pack_triton(
    inv_map,
    sorted_weights,
    sorted_token_idx,
    offs,
    k_bwd=k_bwd,
    k_head=0,
    seed_counter=seed_counter,
    seed_salt=seed_salt,
    sampler="pps",
    return_fwd_to_bwd=False,
)
assert torch.equal(bwd_fwd_row, bwd_fwd_row2)
assert torch.equal(bwd_w, bwd_w2)
assert torch.equal(bwd_offs, bwd_offs2)

gu = (torch.randn((m_fwd, 2 * k_mid), generator=gen) * 1.5).to(torch.bfloat16)
g_ratio = torch.linspace(0.5, 1.5, num_experts, dtype=torch.float32)
total_padded_rm_fwd = (m_fwd + num_experts * 128) // 128
num_progs = 16

# 1. Post-pack forward (PREPACK_BWD_MAP=False): packs all M_fwd rows.
pts_full = torch.empty((1,), dtype=torch.float32)
qa_full = torch.empty((m_fwd, k_mid // 2), dtype=torch.uint8)
sfa_full = torch.zeros((1, total_padded_rm_fwd, k_mid // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
gu_f8_full = torch.empty((m_fwd, 2 * k_mid), dtype=torch.float8_e4m3fn)
gu_sc_full = torch.empty((m_fwd, 2 * (k_mid // 64)), dtype=torch.float16)
_fused_softcapped_glu_varlen_nvfp4_kernel[(num_progs,)](
    gu, g_ratio, pts_full, qa_full, sfa_full, gu_f8_full, gu_sc_full, offs, offs,
    gate_cap, up_cap,
    K=k_mid, NUM_EXPERTS=num_experts, NUM_PROGS=num_progs,
    USE_G_RATIO=True, USE_46=True, USE_RHT=False, SCALE_MODE=1,
    SAVE_FP8_GU=True, PREPACK_BWD_MAP=False, USE_PTX=False,
)

# 2. Direct pre-pack forward (PREPACK_BWD_MAP=True): writes ONLY K_bwd*N selected rows in backward order!
pts_pre = torch.empty((1,), dtype=torch.float32)
qa_pre = torch.empty((m_fwd, k_mid // 2), dtype=torch.uint8)
sfa_pre = torch.zeros((1, total_padded_rm_fwd, k_mid // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
gu_f8_pre = torch.full((m_bwd, 2 * k_mid), 0.0, dtype=torch.float8_e4m3fn)
gu_sc_pre = torch.full((m_bwd, 2 * (k_mid // 64)), 0.0, dtype=torch.float16)
_fused_softcapped_glu_varlen_nvfp4_kernel[(num_progs,)](
    gu, g_ratio, pts_pre, qa_pre, sfa_pre, gu_f8_pre, gu_sc_pre, offs, fwd_to_bwd,
    gate_cap, up_cap,
    K=k_mid, NUM_EXPERTS=num_experts, NUM_PROGS=num_progs,
    USE_G_RATIO=True, USE_46=True, USE_RHT=False, SCALE_MODE=1,
    SAVE_FP8_GU=True, PREPACK_BWD_MAP=True, USE_PTX=False,
)

# Forward NVFP4 outputs for ALL 8 experts must be 100% bit-identical!
assert torch.equal(pts_pre, pts_full)
assert torch.equal(qa_pre, qa_full)
assert torch.equal(sfa_pre.view(torch.uint8), sfa_full.view(torch.uint8))

# Pre-packed FP8 bytes & FP16 scales must be 100% bit-identical to post-pack[bwd_fwd_row]!
assert torch.equal(gu_f8_pre.view(torch.uint8), gu_f8_full[bwd_fwd_row].view(torch.uint8))
assert torch.equal(gu_sc_pre.view(torch.uint16), gu_sc_full[bwd_fwd_row].view(torch.uint16))

# 3. Backward parity: direct _fused_softcapped_glu_bwd_varlen_nvfp4_kernel on pre-packed tape vs
#    indirect _fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel on full tape!
d_mid = (torch.randn((m_bwd, k_mid), generator=gen) * 0.7).to(torch.bfloat16)
amax = (d_mid.float().abs() * bwd_w[:, None]).max().to(torch.float32)
amax_i32 = amax.view(torch.int32).reshape(1)
sr_seed = torch.tensor([12345], dtype=torch.int32)
grad_bound = _softcapped_glu_grad_bound(gate_cap, up_cap)
total_padded_rm_bwd = (m_bwd + num_experts * 128) // 128

pts_b_ind = torch.empty((1,), dtype=torch.float32)
qa_b_ind = torch.empty((m_bwd, k_mid), dtype=torch.uint8)
sfa_b_ind = torch.zeros((1, total_padded_rm_bwd, (2 * k_mid) // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
_fused_ht_vjp_softcapped_glu_bwd_varlen_nvfp4_kernel[(num_progs,)](
    gu_f8_full, gu_sc_full, bwd_fwd_row, d_mid, bwd_w, g_ratio,
    amax_i32, pts_b_ind, qa_b_ind, sfa_b_ind, bwd_offs, sr_seed,
    gate_cap, up_cap, grad_bound,
    K=k_mid, NUM_EXPERTS=num_experts, NUM_PROGS=num_progs,
    SAVED_FP8_GU=True, HAS_ROW_WEIGHT=True, USE_G_RATIO=True, USE_MS_EDEN=False, USE_PTX=False,
)

pts_b_dir = torch.empty((1,), dtype=torch.float32)
qa_b_dir = torch.empty((m_bwd, k_mid), dtype=torch.uint8)
sfa_b_dir = torch.zeros((1, total_padded_rm_bwd, (2 * k_mid) // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
_fused_softcapped_glu_bwd_varlen_nvfp4_kernel[(num_progs,)](
    gu_f8_pre, gu_sc_pre, d_mid, bwd_w, g_ratio,
    amax_i32, pts_b_dir, qa_b_dir, sfa_b_dir, bwd_offs, sr_seed,
    gate_cap, up_cap, grad_bound,
    K=k_mid, NUM_EXPERTS=num_experts, NUM_PROGS=num_progs,
    SAVED_FP8_GU=True, HAS_ROW_WEIGHT=True, USE_G_RATIO=True, USE_MS_EDEN=False, USE_PTX=False,
)

assert torch.equal(pts_b_dir, pts_b_ind)
assert torch.equal(qa_b_dir, qa_b_ind)
assert torch.equal(sfa_b_dir.view(torch.uint8), sfa_b_ind.view(torch.uint8))
print("{_MARKER}" + json.dumps({{"ok": True, "m_fwd": m_fwd, "m_bwd": m_bwd}}))
"""
    res = probe_findings(script, _MARKER)
    assert len(res) == 1
    assert json.loads(res[0]) == {"ok": True, "m_fwd": 32 * 8, "m_bwd": 32 * k_bwd}


@pytest.mark.parametrize("k_bwd", (4, 5, 6))
@pytest.mark.parametrize("batch_shape", [(1, 16), (2, 12)], ids=["B1", "B2"])
def test_prepack_matched_draw_and_checkpoint_replay_bit_exact(monkeypatch, k_bwd, batch_shape):
    """Bit-exact grads across PREPACK=1/0, multi-layer + looped passes, and checkpoint replay (reentrant & non-reentrant).

    Also verifies that checkpoint Pass 1 (under ``no_grad()`` for reentrant or ``RecomputeScope`` Pass 1 for
    non-reentrant) skips HT-VJP selection completely and replays the exact same draw on Pass 2 recompute.
    """
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", str(k_bwd))
    monkeypatch.setenv("HALO_MOE_HT_VJP_MIN_TOKENS", "0")
    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "pps")
    monkeypatch.delenv("HALO_MOE_HT_VJP_K_HEAD", raising=False)

    bsz, seq = batch_shape
    n_tokens, num_experts, top_k, hidden, inter = bsz * seq, 8, 8, 64, 128
    gate_cap, up_cap = 3.0, 2.0

    # Two physical layers where layer 1 is looped twice (3 effective calls per step, matching Inkling2Loop!).
    gu0 = _random_nvfp4_bank(num_experts, 2 * inter, hidden, seed=101)
    dn0 = _random_nvfp4_bank(num_experts, hidden, inter, seed=102)
    gu1 = _random_nvfp4_bank(num_experts, 2 * inter, hidden, seed=103)
    dn1 = _random_nvfp4_bank(num_experts, hidden, inter, seed=104)
    sm120_nvfp4_grouped_mm.register_frozen_banks_order([gu0, gu1])

    gen = torch.Generator().manual_seed(420 + k_bwd + bsz)
    x0 = (torch.randn((n_tokens, hidden), generator=gen) * 0.5).to(torch.bfloat16)
    routings = []
    for s in range(3):
        exp_i, w_i = _make_routing(n_tokens, num_experts, top_k, seed=500 + s)
        sti, sw, _, offs, imap = sort_routing_by_expert(exp_i, w_i, num_experts, None)
        routings.append((sti, sw.to(torch.bfloat16), offs, imap))
    grad_out = torch.randn((n_tokens, hidden), generator=gen).to(torch.bfloat16)

    def _run_model(prepack: str, mode: str):
        monkeypatch.setenv("HALO_MOE_HT_VJP_PREPACK", prepack)
        reset_ht_vjp_seed_state(torch.device("cpu"), step=7)
        x = x0.clone().requires_grad_(True)
        ws = [r[1].clone().requires_grad_(True) for r in routings]

        def _call_layer(idx, h_in, w_in):
            gu_raw, dn_raw = (gu0, dn0) if idx == 0 else (gu1, dn1)
            # Re-wrap fresh FrozenExpertBank dataclasses every call (matching build_frozen_bank in compute.py)
            # so RecomputeScope slot keying on persistent bank.data is verified across Pass 1 -> Pass 2 recompute!
            gu_b = FrozenExpertBank(gu_raw.quant_format, gu_raw.data, gu_raw.scales, gu_raw.global_scale)
            dn_b = FrozenExpertBank(dn_raw.quant_format, dn_raw.data, dn_raw.scales, dn_raw.global_scale)
            sti, _, offs, imap = routings[idx]
            return frozen_bank_sonicmoe_ffn(
                h_in, w_in, sti, imap, offs, gu_b, dn_b, gate_cap=gate_cap, up_cap=up_cap
            )

        if mode == "eager":
            h = _call_layer(0, x, ws[0])
            h = _call_layer(1, h, ws[1])
            h = _call_layer(2, h, ws[2])
        elif mode == "ckpt_reentrant":
            h = torch.utils.checkpoint.checkpoint(lambda a, b: _call_layer(0, a, b), x, ws[0], use_reentrant=True)
            h = torch.utils.checkpoint.checkpoint(lambda a, b: _call_layer(1, a, b), h, ws[1], use_reentrant=True)
            h = torch.utils.checkpoint.checkpoint(lambda a, b: _call_layer(2, a, b), h, ws[2], use_reentrant=True)
        elif mode == "ckpt_scoped_reentrant":
            ck = scoped_checkpoint_func(lambda fn, *a: torch.utils.checkpoint.checkpoint(fn, *a, use_reentrant=True))
            h = ck(lambda a, b: _call_layer(0, a, b), x, ws[0])
            h = ck(lambda a, b: _call_layer(1, a, b), h, ws[1])
            h = ck(lambda a, b: _call_layer(2, a, b), h, ws[2])
        elif mode == "ckpt_non_reentrant":
            h = torch.utils.checkpoint.checkpoint(
                lambda a, b: _call_layer(0, a, b), x, ws[0], use_reentrant=False, preserve_rng_state=False
            )
            h = torch.utils.checkpoint.checkpoint(
                lambda a, b: _call_layer(1, a, b), h, ws[1], use_reentrant=False, preserve_rng_state=False
            )
            h = torch.utils.checkpoint.checkpoint(
                lambda a, b: _call_layer(2, a, b), h, ws[2], use_reentrant=False, preserve_rng_state=False
            )
        elif mode == "ckpt_scoped_non_reentrant":
            ck = scoped_checkpoint_func(
                lambda fn, *a: torch.utils.checkpoint.checkpoint(
                    fn, *a, use_reentrant=False, preserve_rng_state=False, determinism_check="default"
                )
            )
            h = ck(lambda a, b: _call_layer(0, a, b), x, ws[0])
            h = ck(lambda a, b: _call_layer(1, a, b), h, ws[1])
            h = ck(lambda a, b: _call_layer(2, a, b), h, ws[2])
        else:
            raise AssertionError(mode)

        h.backward(grad_out)
        return h.detach(), x.grad.detach(), [w.grad.detach() for w in ws]

    # Spy on ht_vjp_select_and_pack call counts during forward vs backward.
    orig_select = fb_mod.ht_vjp_select_and_pack
    select_calls: list[bool] = []

    def _spy_select(*args, **kwargs):
        select_calls.append(torch.is_grad_enabled())
        return orig_select(*args, **kwargs)

    monkeypatch.setattr(fb_mod, "ht_vjp_select_and_pack", _spy_select)

    y_ref, dx_ref, dws_ref = _run_model("0", "eager")
    assert len(select_calls) == 3

    for mode in ("eager", "ckpt_reentrant", "ckpt_scoped_reentrant", "ckpt_non_reentrant", "ckpt_scoped_non_reentrant"):
        select_calls.clear()
        y_m, dx_m, dws_m = _run_model("1", mode)
        torch.testing.assert_close(y_m, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx_m, dx_ref, rtol=0, atol=0)
        for dw_m, dw_r in zip(dws_m, dws_ref, strict=True):
            torch.testing.assert_close(dw_m, dw_r, rtol=0, atol=0)
        if mode in ("eager", "ckpt_reentrant", "ckpt_scoped_reentrant", "ckpt_scoped_non_reentrant"):
            # Pass 1 under no_grad() / RecomputeScope Pass 1 MUST NOT run HT-VJP selection -> exactly 3 calls total!
            assert len(select_calls) == 3, f"{mode}: expected 3 selection calls (Pass 1 skipped), got {len(select_calls)}"

    # Verify consecutive steps advance the on-device step counter once per step (producing fresh draws on step 2).
    reset_ht_vjp_seed_state(torch.device("cpu"), step=7)
    _, dx_s1, _ = _run_model("1", "eager")
    # Do NOT reset -> run a second step right after!
    x2 = x0.clone().requires_grad_(True)
    ws2 = [r[1].clone().requires_grad_(True) for r in routings]
    h2 = frozen_bank_sonicmoe_ffn(
        x2, ws2[0], routings[0][0], routings[0][3], routings[0][2], gu0, dn0, gate_cap=gate_cap, up_cap=up_cap
    )
    h2 = frozen_bank_sonicmoe_ffn(
        h2, ws2[1], routings[1][0], routings[1][3], routings[1][2], gu1, dn1, gate_cap=gate_cap, up_cap=up_cap
    )
    h2 = frozen_bank_sonicmoe_ffn(
        h2, ws2[2], routings[2][0], routings[2][3], routings[2][2], gu1, dn1, gate_cap=gate_cap, up_cap=up_cap
    )
    h2.backward(grad_out)
    assert not torch.equal(x2.grad, dx_s1), "Consecutive training steps must draw fresh HT-VJP subsets"


@pytest.mark.parametrize("k_bwd", (4, 5, 6))
def test_frozen_bank_sonicmoe_ffn_fp8_prepack_and_ckpt_pass1_skip(monkeypatch, k_bwd):
    """End-to-end ``_FrozenBankSonicMoEFFN`` FP8 pre-pack plumbing: verifies direct ``K_bwd*N`` FP8 tape,
    0-ULP parity vs ``PREPACK=0``, and zero FP8 packing on checkpoint Pass 1 (both reentrant and non-reentrant)."""
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", str(k_bwd))
    monkeypatch.setenv("HALO_MOE_HT_VJP_MIN_TOKENS", "0")
    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "pps")
    monkeypatch.setenv("HALO_SONICMOE_FP8_GU_MIN_M", "1")
    monkeypatch.delenv("HALO_MOE_HT_VJP_K_HEAD", raising=False)

    n_tokens, num_experts, top_k, hidden, inter = 16, 8, 8, 64, 128
    gate_cap, up_cap = 3.0, 2.0
    gu_bank = _random_nvfp4_bank(num_experts, 2 * inter, hidden, seed=311)
    dn_bank = _random_nvfp4_bank(num_experts, hidden, inter, seed=312)
    sm120_nvfp4_grouped_mm.register_frozen_banks_order([gu_bank])

    gen = torch.Generator().manual_seed(777 + k_bwd)
    x0 = (torch.randn((n_tokens, hidden), generator=gen) * 0.5).to(torch.bfloat16)
    experts, weights = _make_routing(n_tokens, num_experts, top_k, seed=778 + k_bwd)
    sti, sw0, _, offs, imap = sort_routing_by_expert(experts, weights, num_experts, None)
    sw0 = sw0.to(torch.bfloat16)
    grad_out = torch.randn((n_tokens, hidden), generator=gen).to(torch.bfloat16)

    pack_events: list[tuple[bool, int | None]] = []

    def _pack_fp8_ref(gate_up: torch.Tensor, fwd_to_bwd_row: torch.Tensor | None, m_bwd: int | None):
        m_fwd, two_k = gate_up.shape
        k_half = two_k // 2
        rk = k_half // 64
        gu_f32 = gate_up.float()
        if fwd_to_bwd_row is not None and m_bwd is not None:
            gu_f8 = torch.empty((int(m_bwd), two_k), dtype=torch.float8_e4m3fn)
            gu_sc = torch.empty((int(m_bwd), 2 * rk), dtype=torch.float16)
            sel = torch.nonzero(fwd_to_bwd_row >= 0, as_tuple=False).squeeze(-1)
            dst = fwd_to_bwd_row[sel].long()
            src_rows = gu_f32[sel]
        else:
            gu_f8 = torch.empty((m_fwd, two_k), dtype=torch.float8_e4m3fn)
            gu_sc = torch.empty((m_fwd, 2 * rk), dtype=torch.float16)
            dst = torch.arange(m_fwd, dtype=torch.long)
            src_rows = gu_f32
        blocks = src_rows.view(dst.shape[0], 2 * rk, 64)
        sc = (blocks.abs().amax(dim=-1) * (1.0 / 448.0)).clamp(min=6.103515625e-5).to(torch.float16)
        f8 = (blocks * (1.0 / sc.float().unsqueeze(-1))).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        gu_f8[dst] = f8.view(dst.shape[0], two_k)
        gu_sc[dst] = sc
        return gu_f8, gu_sc

    def _fake_glu_down_fwd(
        gate_up, w_data, w_scales, w_global, offs_in, g_cap, u_cap, *, bank=None, save_fp8_gu=False,
        fwd_to_bwd_row=None, m_bwd=None,
    ):
        pack_events.append((bool(save_fp8_gu), int(m_bwd) if m_bwd is not None else None))
        combine = GluCombine.softcapped_silu(g_cap, u_cap)
        mid = combine.packed(gate_up)
        out = grouped_mm_forward(mid, bank.dequantize_linear().to(mid.dtype).transpose(1, 2), offs=offs_in)
        if not save_fp8_gu:
            return out, None, None
        gu_f8, gu_sc = _pack_fp8_ref(gate_up, fwd_to_bwd_row, m_bwd)
        return out, gu_f8, gu_sc

    def _fake_glu_bwd_fp8(gu_f8, gu_sc, d_mid, g_cap, u_cap, *, row_weights=None):
        gu_deq = (gu_f8.float() * gu_sc.float().repeat_interleave(64, dim=-1)).to(d_mid.dtype)
        return fb_mod.softcapped_glu_bwd_packed(gu_deq, d_mid, g_cap, u_cap, row_weights=row_weights)

    monkeypatch.setattr(fb_mod, "supports_sm120_sonicmoe_glu_down_fwd", lambda *a, **kw: True)
    monkeypatch.setattr(fb_mod, "sm120_sonicmoe_glu_down_fwd", _fake_glu_down_fwd)
    monkeypatch.setattr(fb_mod, "softcapped_glu_bwd_fp8", _fake_glu_bwd_fp8)

    def _run(prepack: str, mode: str):
        pack_events.clear()
        monkeypatch.setenv("HALO_MOE_HT_VJP_PREPACK", prepack)
        reset_ht_vjp_seed_state(torch.device("cpu"), step=11)
        x = x0.clone().requires_grad_(True)
        w = sw0.clone().requires_grad_(True)

        def _fn(a, b):
            return frozen_bank_sonicmoe_ffn(a, b, sti, imap, offs, gu_bank, dn_bank, gate_cap=gate_cap, up_cap=up_cap)

        if mode == "eager":
            y = _fn(x, w)
        elif mode == "ckpt_reentrant":
            y = torch.utils.checkpoint.checkpoint(_fn, x, w, use_reentrant=True)
        elif mode == "ckpt_scoped_non_reentrant":
            ck = scoped_checkpoint_func(
                lambda f, *args: torch.utils.checkpoint.checkpoint(
                    f, *args, use_reentrant=False, preserve_rng_state=False, determinism_check="default"
                )
            )
            y = ck(_fn, x, w)
        else:
            raise AssertionError(mode)
        y.backward(grad_out)
        return y.detach(), x.grad.detach(), w.grad.detach(), list(pack_events)

    y_ref, dx_ref, dw_ref, ev_ref = _run("0", "eager")
    assert ev_ref == [(True, None)]

    y_pre, dx_pre, dw_pre, ev_pre = _run("1", "eager")
    assert ev_pre == [(True, n_tokens * k_bwd)]
    torch.testing.assert_close(y_pre, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(dx_pre, dx_ref, rtol=0, atol=0)
    torch.testing.assert_close(dw_pre, dw_ref, rtol=0, atol=0)

    for ckpt_mode in ("ckpt_reentrant", "ckpt_scoped_non_reentrant"):
        y_c, dx_c, dw_c, ev_c = _run("1", ckpt_mode)
        # Pass 1 MUST skip FP8 packing (False, None); Pass 2 packs ONLY K_bwd*N selected rows!
        assert ev_c == [(False, None), (True, n_tokens * k_bwd)], f"{ckpt_mode}: {ev_c}"
        torch.testing.assert_close(y_c, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx_c, dx_ref, rtol=0, atol=0)
        torch.testing.assert_close(dw_c, dw_ref, rtol=0, atol=0)


def test_moe_expert_replay_policy_and_env(monkeypatch):
    """Strict cost-benefit policy: OFF on all 0/48-ckpt scored points (<= 10240), ON for >= 16384 by default."""
    monkeypatch.delenv("HALO_MOE_EXPERT_REPLAY", raising=False)
    assert moe_expert_replay_min_tokens() == 16384
    for n_scored in (1024, 2048, 4096, 8192, 10240):
        assert should_use_moe_expert_replay(n_scored) is False
    for n_long in (16384, 32768):
        assert should_use_moe_expert_replay(n_long) is True

    monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", "0")
    assert moe_expert_replay_min_tokens() == 0
    assert should_use_moe_expert_replay(32768) is False

    monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", "on")
    assert moe_expert_replay_min_tokens() == 1
    assert should_use_moe_expert_replay(16) is True

    monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", "32768")
    assert should_use_moe_expert_replay(16384) is False
    assert should_use_moe_expert_replay(32768) is True

    monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", "bogus_val")
    assert moe_expert_replay_min_tokens() == 16384


@pytest.mark.parametrize("k_bwd", (0, 4, 5, 6))
@pytest.mark.parametrize("weights_req_grad", (True, False), ids=["with_dw", "tokens_only"])
def test_moe_expert_only_replay_bit_exact_parity_and_coat_immunity(monkeypatch, k_bwd, weights_req_grad):
    """Phase 1B sub-layer MoE expert-only replay: 0-ULP bit-exact fwd, all-8 ``d_weights``, and sampled ``d_tokens``
    vs full retain (even under active COAT FP8 compression!), with minimal saved payload and zero ``down_proj`` replay
    when ``needs_weights=False``."""
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", str(k_bwd))
    monkeypatch.setenv("HALO_MOE_HT_VJP_MIN_TOKENS", "0")
    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "pps")
    monkeypatch.setenv("HALO_MOE_HT_VJP_PREPACK", "1")
    monkeypatch.delenv("HALO_MOE_HT_VJP_K_HEAD", raising=False)

    n_tokens, num_experts, top_k, hidden, inter = 20, 8, 8, 64, 128
    gate_cap, up_cap = 3.0, 2.0
    gu0 = _random_nvfp4_bank(num_experts, 2 * inter, hidden, seed=601)
    dn0 = _random_nvfp4_bank(num_experts, hidden, inter, seed=602)
    gu1 = _random_nvfp4_bank(num_experts, 2 * inter, hidden, seed=603)
    dn1 = _random_nvfp4_bank(num_experts, hidden, inter, seed=604)
    sm120_nvfp4_grouped_mm.register_frozen_banks_order([gu0, gu1])

    gen = torch.Generator().manual_seed(810 + k_bwd)
    x0 = (torch.randn((n_tokens, hidden), generator=gen) * 0.5).to(torch.bfloat16)
    routings = []
    for s in range(3):
        exp_i, w_i = _make_routing(n_tokens, num_experts, top_k, seed=820 + s)
        sti, sw, _, offs, imap = sort_routing_by_expert(exp_i, w_i, num_experts, None)
        routings.append((sti, sw.to(torch.bfloat16), offs, imap))
    grad_out = torch.randn((n_tokens, hidden), generator=gen).to(torch.bfloat16)

    def _run(replay_env: str, *, with_coat: bool = False):
        monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", replay_env)
        reset_ht_vjp_seed_state(torch.device("cpu"), step=19)
        x = x0.clone().requires_grad_(True)
        ws = [r[1].clone().requires_grad_(weights_req_grad) for r in routings]
        coat_cfg = (
            ActivationCompressionConfig(
                mode="fp8",
                fp8_group_size=64,
                min_bytes_bf16=1,
                min_bytes_fp32=1,
                compress_fp32=True,
                skip_ptrs=frozenset(),
                allow_cpu=True,
                compress_bf16=True,
            )
            if with_coat
            else None
        )
        with activation_compression_context_from_config(coat_cfg):
            h = frozen_bank_sonicmoe_ffn(
                x, ws[0], routings[0][0], routings[0][3], routings[0][2], gu0, dn0, gate_cap=gate_cap, up_cap=up_cap
            )
            h = frozen_bank_sonicmoe_ffn(
                h, ws[1], routings[1][0], routings[1][3], routings[1][2], gu1, dn1, gate_cap=gate_cap, up_cap=up_cap
            )
            h = frozen_bank_sonicmoe_ffn(
                h, ws[2], routings[2][0], routings[2][3], routings[2][2], gu1, dn1, gate_cap=gate_cap, up_cap=up_cap
            )
            h.backward(grad_out)
        return h.detach(), x.grad.detach(), [w.grad.detach() if w.grad is not None else None for w in ws]

    y_ref, dx_ref, dws_ref = _run("0", with_coat=False)

    # Spy on _run_gate_up_fwd & _run_glu_down_fwd_fallback row counts during expert-only replay.
    gu_row_counts: list[int] = []
    dn_calls: list[int] = []
    orig_gu = fb_mod._run_gate_up_fwd
    orig_dn = fb_mod._run_glu_down_fwd_fallback

    def _spy_gu(tokens, a_idx, offs_i32, bank):
        gu_row_counts.append(int(a_idx.shape[0]))
        return orig_gu(tokens, a_idx, offs_i32, bank)

    def _spy_dn(gate_up, offs_i32, bank, g_cap, u_cap):
        dn_calls.append(int(gate_up.shape[0]))
        return orig_dn(gate_up, offs_i32, bank, g_cap, u_cap)

    monkeypatch.setattr(fb_mod, "_run_gate_up_fwd", _spy_gu)
    monkeypatch.setattr(fb_mod, "_run_glu_down_fwd_fallback", _spy_dn)

    # Test BOTH uncompressed AND active COAT FP8 compression (tokens_raw int16 view MUST stay COAT-immune!).
    for with_coat in (False, True):
        gu_row_counts.clear()
        dn_calls.clear()
        y_rep, dx_rep, dws_rep = _run("1", with_coat=with_coat)
        torch.testing.assert_close(y_rep, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx_rep, dx_ref, rtol=0, atol=0)
        for dw_rep, dw_r in zip(dws_rep, dws_ref, strict=True):
            if weights_req_grad:
                torch.testing.assert_close(dw_rep, dw_r, rtol=0, atol=0)
            else:
                assert dw_rep is None and dw_r is None
        if weights_req_grad:
            assert gu_row_counts == [n_tokens * top_k] * 6
            assert dn_calls == [n_tokens * top_k] * 6
        else:
            # Backward replays ONLY K_bwd*N rows for gate_up and 0 down_proj calls!
            expected_bwd_m = n_tokens * (k_bwd if k_bwd > 0 else top_k)
            assert gu_row_counts == [n_tokens * top_k] * 3 + [expected_bwd_m] * 3
            assert dn_calls == [n_tokens * top_k] * 3


def test_moe_expert_only_replay_step2_probe_and_no_triple_moe(monkeypatch):
    """Under whole-layer ``scoped_checkpoint_func``: steady-state skips expert replay (never 3x MoE!), while Step-2
    ``StepMemoryProbe`` activates it so the checkpoint planner measures the reduced saved footprint."""
    monkeypatch.setenv("HALO_MOE_HT_VJP_K_BWD", "4")
    monkeypatch.setenv("HALO_MOE_HT_VJP_MIN_TOKENS", "0")
    monkeypatch.setenv("HALO_MOE_HT_VJP_SAMPLER", "pps")
    monkeypatch.setenv("HALO_MOE_HT_VJP_PREPACK", "1")
    monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", "1")
    monkeypatch.delenv("HALO_MOE_HT_VJP_K_HEAD", raising=False)

    n_tokens, num_experts, top_k, hidden, inter = 16, 8, 8, 64, 128
    gate_cap, up_cap = 3.0, 2.0
    gu_b = _random_nvfp4_bank(num_experts, 2 * inter, hidden, seed=911)
    dn_b = _random_nvfp4_bank(num_experts, hidden, inter, seed=912)
    sm120_nvfp4_grouped_mm.register_frozen_banks_order([gu_b])

    gen = torch.Generator().manual_seed(913)
    x0 = (torch.randn((n_tokens, hidden), generator=gen) * 0.5).to(torch.bfloat16)
    experts, weights = _make_routing(n_tokens, num_experts, top_k, seed=914)
    sti, sw0, _, offs, imap = sort_routing_by_expert(experts, weights, num_experts, None)
    sw0 = sw0.to(torch.bfloat16)
    grad_out = torch.randn((n_tokens, hidden), generator=gen).to(torch.bfloat16)

    gu_calls = 0
    orig_gu = fb_mod._run_gate_up_fwd

    def _spy_gu(*args, **kwargs):
        nonlocal gu_calls
        gu_calls += 1
        return orig_gu(*args, **kwargs)

    monkeypatch.setattr(fb_mod, "_run_gate_up_fwd", _spy_gu)

    ck = scoped_checkpoint_func(
        lambda fn, *args: torch.utils.checkpoint.checkpoint(
            fn, *args, use_reentrant=False, preserve_rng_state=False, determinism_check="default"
        )
    )

    def _run_ckpt(probe_active: bool):
        nonlocal gu_calls
        gu_calls = 0
        reset_ht_vjp_seed_state(torch.device("cpu"), step=23)
        x = x0.clone().requires_grad_(True)
        w = sw0.clone().requires_grad_(True)
        set_moe_memory_probe_active(probe_active)
        try:
            y = ck(
                lambda a, b: frozen_bank_sonicmoe_ffn(
                    a, b, sti, imap, offs, gu_b, dn_b, gate_cap=gate_cap, up_cap=up_cap
                ),
                x,
                w,
            )
            y.backward(grad_out)
        finally:
            set_moe_memory_probe_active(False)
        return y.detach(), x.grad.detach(), w.grad.detach(), gu_calls

    # Steady-state whole-layer ckpt: 2 calls (Pass 1 fwd + Pass 2 whole-layer recompute; NEVER 3x MoE!).
    y_steady, dx_steady, dw_steady, calls_steady = _run_ckpt(probe_active=False)
    assert calls_steady == 2

    # Step-2 StepMemoryProbe: 3 calls (measures true uncheckpointed expert-replay footprint) & 0-ULP bit-exact!
    y_probe, dx_probe, dw_probe, calls_probe = _run_ckpt(probe_active=True)
    assert calls_probe == 3
    torch.testing.assert_close(y_probe, y_steady, rtol=0, atol=0)
    torch.testing.assert_close(dx_probe, dx_steady, rtol=0, atol=0)
    torch.testing.assert_close(dw_probe, dw_steady, rtol=0, atol=0)


@pytest.mark.parametrize("arch", (100, 120), ids=lambda a: f"sm_{a}")
@pytest.mark.parametrize(("k_bwd", "k_head"), [(4, 2), (6, 4), (4, 3), (4, 1)])
def test_ht_vjp_kernels_compile_zero_stack_zero_local(arch, k_bwd, k_head):
    """Offline Blackwell compilation check: all HT-VJP & pre-pack Triton kernels compile with zero stack/local spill."""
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
                "seed_salt": "i32",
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
                "fwd_to_bwd_row_ptr": "*i32",
                "m_fwd": "i32",
                "K_BWD": "constexpr",
                "BLOCK_M": "constexpr",
                "WRITE_FWD_TO_BWD": "constexpr",
            },
            {"K_BWD": k_bwd, "BLOCK_M": 1024, "WRITE_FWD_TO_BWD": True},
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
                        "seed_salt": "i32",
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
        for prepack_map in (False, True):
            specs.append(
                (
                    sm120_nvfp4_grouped_mm._fused_softcapped_glu_varlen_nvfp4_kernel,
                    {
                        "gu_ptr": "*bf16",
                        "g_ratio_ptr": "*fp32",
                        "pts_a_out_ptr": "*fp32",
                        "qa_ptr": "*u8",
                        "sfa_ptr": "*fp8e4nv",
                        "gu_f8_ptr": "*fp8e4nv",
                        "gu_sc_ptr": "*fp16",
                        "offs_ptr": "*i32",
                        "fwd_to_bwd_row_ptr": "*i32",
                        "gate_cap": "fp32",
                        "up_cap": "fp32",
                        "K": "constexpr",
                        "NUM_EXPERTS": "constexpr",
                        "NUM_PROGS": "constexpr",
                        "USE_G_RATIO": "constexpr",
                        "USE_46": "constexpr",
                        "USE_RHT": "constexpr",
                        "SCALE_MODE": "constexpr",
                        "SAVE_FP8_GU": "constexpr",
                        "PREPACK_BWD_MAP": "constexpr",
                        "USE_PTX": "constexpr",
                    },
                    {
                        "K": 1152,
                        "NUM_EXPERTS": 128,
                        "NUM_PROGS": 752,
                        "USE_G_RATIO": True,
                        "USE_46": True,
                        "USE_RHT": False,
                        "SCALE_MODE": 1,
                        "SAVE_FP8_GU": True,
                        "PREPACK_BWD_MAP": prepack_map,
                        "USE_PTX": True,
                    },
                    8,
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
