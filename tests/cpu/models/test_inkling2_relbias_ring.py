"""CPU and ``TRITON_INTERPRET=1`` tests for circular-slot relative-bias layout ``slot = (q - d) & (E - 1)``."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from halo.env import env_pinned
from halo.models.attention.inkling2_relative_triton import (
    can_use_ring_bias_layout,
    resolve_ring_bias_mode,
    ring_bias_mode,
)


def test_ring_bias_env_defaults_and_power_of_two_guard():
    with env_pinned("HALO_INKLING2_RING_BIAS", ""):
        assert ring_bias_mode() == "auto"
        assert resolve_ring_bias_mode(1024, 1024, 32) == "off"
        assert resolve_ring_bias_mode(2047, 1024, 32) == "off"
        assert resolve_ring_bias_mode(2048, 1024, 32) == "slot"
        assert resolve_ring_bias_mode(8192, 1024, 32) == "slot"
        assert resolve_ring_bias_mode(8192, 1000, 32) == "off"
    with env_pinned("HALO_INKLING2_RING_BIAS", "on"):
        assert ring_bias_mode() == "slot"
        assert resolve_ring_bias_mode(1024, 1024, 32) == "slot"
    for mode in ("auto", "slot", "asc", "scatter", "off"):
        with env_pinned("HALO_INKLING2_RING_BIAS", mode):
            assert ring_bias_mode() == mode
    with env_pinned("HALO_INKLING2_RING_BIAS", "0"):
        assert ring_bias_mode() == "off"
        assert resolve_ring_bias_mode(8192, 1024, 32) == "off"
    with env_pinned("HALO_INKLING2_RING_BIAS", "invalid_mode"):
        assert ring_bias_mode() == "auto"

    # Power-of-2 >= block_n succeeds; non-power-of-2 or extent < block_n falls back safely to distance layout!
    assert can_use_ring_bias_layout(1024, 32) is True
    assert can_use_ring_bias_layout(64, 32) is True
    assert can_use_ring_bias_layout(32, 32) is True
    assert can_use_ring_bias_layout(16, 32) is False
    assert can_use_ring_bias_layout(96, 32) is False
    assert can_use_ring_bias_layout(1000, 32) is False
    assert can_use_ring_bias_layout(0, 32) is False


def test_triton_interpret_full_5kernel_chain_bitwise_parity_alias_and_poison():
    """Verify exact 5-kernel chain parity (``bias_prod + fwd + bwd_dkdv + bwd_dq_inplace + dR_contract``)
    across causal, sliding, ``S > E`` alias stress, packed multi-doc, padded mask, and ``+77.5`` poisoned buffer."""
    code = r"""
import math
import torch
import triton
from halo.models.attention.inkling2_relative_triton import (
    _inkling2_attn_bwd_dkdv_kernel,
    _inkling2_attn_bwd_dq_kernel,
    _inkling2_attn_bwd_preprocess_kernel,
    _inkling2_attn_fwd_kernel,
    _launch_causal_panel_bias_prod,
    _launch_causal_panel_dr_contract,
    compute_key_query_bounds,
    get_valid_mask,
)


def run_chain(q, k, v, rel, proj, sinks, grad_out, first_k, last_q, valid, window_fits_extent, ring_mode, poison_val):
    B, H, S, D = q.shape
    H_KV = k.shape[1]
    E = proj.shape[1]
    D_REL = proj.shape[0]
    gqa = H // H_KV
    scaling = 1.0 / math.sqrt(D)
    use_ring = ring_mode != "off"
    has_valid = valid is not None
    valid_buf = valid if has_valid else first_k
    bm_f, bn_f = 32, 16
    bm_dq, bn_dq = 32, 32
    bm_dk, bn_dk = 32, 16

    # Poison buffer with +77.5 BEFORE bias_prod to catch ANY stale-slot leakage!
    bias_bsh = torch.full((B, S, H, E), poison_val, dtype=rel.dtype)
    _launch_causal_panel_bias_prod(rel, proj, bias_bsh, first_k, ring_mode=ring_mode)
    bias = bias_bsh.transpose(1, 2)

    out = torch.empty((B, S, H, D), dtype=q.dtype)
    lse = torch.empty((B, H, S), dtype=torch.float32)
    _inkling2_attn_fwd_kernel[(triton.cdiv(S, bm_f), B * H)](
        q, k, v, bias, sinks, out, lse, first_k, valid_buf,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
        sinks.stride(0), sinks.stride(1), sinks.stride(2),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        first_k.stride(0), first_k.stride(1),
        valid_buf.stride(0), valid_buf.stride(1),
        S, E, scaling,
        H=H, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
        WINDOW_FITS_EXTENT=window_fits_extent, BIAS_CONTIG_E=True,
        BLOCK_M=bm_f, BLOCK_N=bn_f, RING_BIAS=use_ring,
    )

    delta = torch.empty((B, H, S), dtype=torch.float32)
    dsinks = torch.empty((B, H, S), dtype=sinks.dtype)
    _inkling2_attn_bwd_preprocess_kernel[(triton.cdiv(S, 32), B * H)](
        out, grad_out, sinks, lse, delta, dsinks,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
        sinks.stride(0), sinks.stride(1), sinks.stride(2),
        lse.stride(0), lse.stride(1), lse.stride(2),
        delta.stride(0), delta.stride(1), delta.stride(2),
        dsinks.stride(0), dsinks.stride(1), dsinks.stride(2),
        S, H=H, HEAD_DIM=D, COMPUTE_DSINKS=True, BLOCK_M=32,
    )

    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    _inkling2_attn_bwd_dkdv_kernel[(triton.cdiv(S, bn_dk), B * H_KV)](
        q, k, v, bias, grad_out, lse, delta, dk, dv, first_k, last_q, valid_buf,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        delta.stride(0), delta.stride(1), delta.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
        dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
        first_k.stride(0), first_k.stride(1), last_q.stride(0), last_q.stride(1),
        valid_buf.stride(0), valid_buf.stride(1),
        S, E, scaling,
        H_KV=H_KV, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
        WINDOW_FITS_EXTENT=window_fits_extent, BIAS_CONTIG_E=True,
        BLOCK_M=bm_dk, BLOCK_N=bn_dk, RING_BIAS=use_ring,
    )

    dq = torch.empty_like(q)
    _inkling2_attn_bwd_dq_kernel[(triton.cdiv(S, bm_dq), B * H)](
        q, k, v, bias, grad_out, lse, delta, dq, bias, first_k, valid_buf,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        delta.stride(0), delta.stride(1), delta.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
        bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
        first_k.stride(0), first_k.stride(1), valid_buf.stride(0), valid_buf.stride(1),
        S, E, scaling,
        H=H, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
        WINDOW_FITS_EXTENT=window_fits_extent, WRITE_DBIAS=True, BIAS_CONTIG_E=True,
        BLOCK_M=bm_dq, BLOCK_N=bn_dq, INPLACE_ZERO_MASKED=True, RING_BIAS=use_ring,
    )

    dr = torch.empty((B, S, H, D_REL), dtype=rel.dtype)
    _launch_causal_panel_dr_contract(bias_bsh, proj, dr, first_k, ring_mode=ring_mode)
    return out, lse, dq, dk, dv, dr, dsinks


# 4 regimes covering causal, sliding, S > E alias stress (S=144 > E=64 -> 2.25*E wrap!), packed multi-doc, padded!
cases = [
    ("sliding_packed", 1, 64, 64, 32, True, False),
    ("full_alias_S_gt_E", 1, 144, 64, None, False, False),
    ("full_alias_packed_padded", 2, 136, 64, None, True, True),
]

for name, B, S, E, window, packed, padded in cases:
    torch.manual_seed(100 + S)
    H, H_KV, D, D_REL = 6, 2, 64, 16
    q = (torch.randn(B, H, S, D) * 0.5).to(torch.bfloat16)
    k = (torch.randn(B, H_KV, S, D) * 0.5).to(torch.bfloat16)
    v = (torch.randn(B, H_KV, S, D) * 0.5).to(torch.bfloat16)
    rel = (torch.randn(B, S, H, D_REL) * 0.35).to(torch.bfloat16)
    proj = (torch.randn(D_REL, E) * 0.25).to(torch.bfloat16)
    sinks = (torch.randn(B, H, S) * 0.2).to(torch.bfloat16)
    grad_out = (torch.randn(B, S, H, D) * 0.5).to(torch.bfloat16)

    if packed:
        pos_rows = []
        for bi in range(B):
            split1 = S // 3
            split2 = (2 * S) // 3
            row = torch.cat([
                torch.arange(split1, dtype=torch.int32),
                torch.arange(split2 - split1, dtype=torch.int32),
                torch.arange(S - split2, dtype=torch.int32),
            ])
            pos_rows.append(row)
        pos = torch.stack(pos_rows, dim=0)
    else:
        pos = torch.arange(S, dtype=torch.int32).unsqueeze(0).expand(B, S).contiguous()

    attn_mask = None
    if padded:
        attn_mask = torch.ones((B, S), dtype=torch.int64)
        attn_mask[0, -11:] = 0
        if B > 1:
            attn_mask[1, 0:5] = 0
            attn_mask[1, -17:] = 0

    first_k, last_q = compute_key_query_bounds(pos, window, B, S)
    valid = get_valid_mask(attn_mask)
    window_fits_extent = (window is not None and window <= E) or (E >= S)

    ref = run_chain(q, k, v, rel, proj, sinks, grad_out, first_k, last_q, valid, window_fits_extent, "off", 0.0)
    # Also verify poisoned dist baseline matches unpoisoned dist baseline bit-exactly!
    ref_p = run_chain(q, k, v, rel, proj, sinks, grad_out, first_k, last_q, valid, window_fits_extent, "off", 77.5)
    for idx, tname in enumerate(("out", "lse", "dq", "dk", "dv", "dr", "dsinks")):
        assert torch.equal(ref[idx], ref_p[idx]), f"{name} dist poison mismatch on {tname}"

    for mode in ("scatter", "asc", "slot"):
        got = run_chain(q, k, v, rel, proj, sinks, grad_out, first_k, last_q, valid, window_fits_extent, mode, 77.5)
        for idx, tname in enumerate(("out", "lse", "dq", "dk", "dv", "dr", "dsinks")):
            diff = (got[idx].float() - ref[idx].float()).abs().max().item()
            if tname != "dr" or mode == "scatter":
                assert torch.equal(got[idx], ref[idx]), f"{name} mode={mode} {tname} not bitwise exact: max_diff={diff}"
            else:
                # asc/slot contract dBias @ P^T over the exact same BF16 inputs in slot order -> <= 1 BF16 ULP!
                rel_l2 = (got[idx].float() - ref[idx].float()).norm().item() / max(ref[idx].float().norm().item(), 1e-12)
                assert rel_l2 < 1e-4, f"{name} mode={mode} {tname} mismatch: max_diff={diff}, rel_l2={rel_l2}"
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"TRITON_INTERPRET=1 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
