#!/usr/bin/env python3
"""CPU verification for MoE expert-only replay (``halo/kernels/moe_expert_replay.py``): the token-count policy, and
that replaying the experts in backward is 0-ULP identical to retaining them, with and without router-weight
gradients, under activation compression and under whole-layer checkpointing.
"""

from __future__ import annotations

import pytest
import torch

from halo.kernels import sm120_nvfp4_grouped_mm
from halo.kernels.lowp import frozen_bank as fb_mod
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_sonicmoe_ffn
from halo.kernels.moe_expert_replay import (
    moe_expert_replay_min_tokens,
    set_moe_memory_probe_active,
    should_use_moe_expert_replay,
)
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.activation_compression import (
    ActivationCompressionConfig,
    activation_compression_context_from_config,
)
from halo.models.gradient_checkpointing import scoped_checkpoint_func

_NVFP4_DENOMINATOR = 448.0 * 6.0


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


@pytest.mark.parametrize("weights_req_grad", (True, False), ids=["with_dw", "tokens_only"])
def test_moe_expert_only_replay_bit_exact_parity_and_coat_immunity(monkeypatch, weights_req_grad):
    """Phase 1B sub-layer MoE expert-only replay: 0-ULP bit-exact fwd, all-8 ``d_weights`` and ``d_tokens`` vs full
    retain (even under active COAT FP8 compression!), with minimal saved payload and zero ``down_proj`` replay when
    ``needs_weights=False``."""
    monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", "0")

    n_tokens, num_experts, top_k, hidden, inter = 20, 8, 8, 64, 128
    gate_cap, up_cap = 3.0, 2.0
    gu0 = _random_nvfp4_bank(num_experts, 2 * inter, hidden, seed=601)
    dn0 = _random_nvfp4_bank(num_experts, hidden, inter, seed=602)
    gu1 = _random_nvfp4_bank(num_experts, 2 * inter, hidden, seed=603)
    dn1 = _random_nvfp4_bank(num_experts, hidden, inter, seed=604)
    sm120_nvfp4_grouped_mm.register_frozen_banks_order([gu0, gu1])

    gen = torch.Generator().manual_seed(810)
    x0 = (torch.randn((n_tokens, hidden), generator=gen) * 0.5).to(torch.bfloat16)
    routings = []
    for s in range(3):
        exp_i, w_i = _make_routing(n_tokens, num_experts, top_k, seed=820 + s)
        sti, sw, _, offs, imap = sort_routing_by_expert(exp_i, w_i, num_experts, None)
        routings.append((sti, sw.to(torch.bfloat16), offs, imap))
    grad_out = torch.randn((n_tokens, hidden), generator=gen).to(torch.bfloat16)

    def _run(replay_env: str, *, with_coat: bool = False):
        monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", replay_env)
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
            # Backward replays all top_k*N rows for gate_up and 0 down_proj calls.
            assert gu_row_counts == [n_tokens * top_k] * 6
            assert dn_calls == [n_tokens * top_k] * 3


def test_moe_expert_only_replay_step2_probe_and_no_triple_moe(monkeypatch):
    """Under whole-layer ``scoped_checkpoint_func``: steady-state skips expert replay (never 3x MoE!), while Step-2
    ``StepMemoryProbe`` activates it so the checkpoint planner measures the reduced saved footprint."""
    monkeypatch.setenv("HALO_MOE_EXPERT_REPLAY", "1")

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
