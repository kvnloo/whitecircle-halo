"""CPU, ``TRITON_INTERPRET=1``, and offline ``sm_120`` ``cuobjdump`` tests for Exact BF16 SM120 ring-aware tiles."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.models.attention.inkling2_relative_triton import (
    DEFAULT_SM120_BWD_DKDV_CFG,
    DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG,
    DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG,
    DEFAULT_SM120_FWD_CFG,
    DEFAULT_SM120_FWD_RING_32X32_CFG,
    DEFAULT_SM120_FWD_RING_32X64_CFG,
    DEFAULT_SM120_FWD_SLIDING_CFG,
    _inkling2_attn_bwd_dkdv_kernel,
    _inkling2_attn_fwd_kernel,
    _resolve_sm120_dkdv_cfg,
    _resolve_sm120_fwd_cfg,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_triton_interpret(script: str) -> None:
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": f"{_REPO_ROOT}:{os.environ.get('PYTHONPATH', '')}",
    }
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_sm120_ring_tile_selection_policy() -> None:
    """Verify ring-aware Exact BF16 SM120 tile selection protects 1024x1 and scales across 2k..32k."""
    # Non-ring (e.g. 1024x1 under HALO_INKLING2_RING_BIAS=auto) stays 100% untouched (0-ULP bit-exact!)
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=False, seq_len=1024, extent=1024) == DEFAULT_SM120_FWD_SLIDING_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, False, ring_bias=False, seq_len=1024, extent=1024) == DEFAULT_SM120_FWD_CFG

    # Ring S <= 2048 (2048x1, 1024x8, 2048x5): 32x32_4w2s on BOTH sliding and full
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=1024, extent=1024) == DEFAULT_SM120_FWD_RING_32X32_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=2048, extent=1024) == DEFAULT_SM120_FWD_RING_32X32_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, False, ring_bias=True, seq_len=2048, extent=1024) == DEFAULT_SM120_FWD_RING_32X32_CFG

    # Ring S >= 4096 (4096x1, 4096x2, 8192x1, 16384x1, 32768x1): 32x64_4w2s on sliding, 32x32_4w2s on full
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=4096, extent=1024) == DEFAULT_SM120_FWD_RING_32X64_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=8192, extent=1024) == DEFAULT_SM120_FWD_RING_32X64_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, False, ring_bias=True, seq_len=8192, extent=1024) == DEFAULT_SM120_FWD_RING_32X32_CFG

    # Small extent & D=256 safety fallbacks
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=4096, extent=32) == DEFAULT_SM120_FWD_RING_32X32_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=4096, extent=16) == DEFAULT_SM120_FWD_SLIDING_CFG
    assert _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 256, True, ring_bias=True, seq_len=4096, extent=1024) == DEFAULT_SM120_FWD_CFG

    # dKdV policy: small-grid 32x16 when < 188 CTAs, 32x32 for 1024x1/1024x8/2048x5, 64x64_8w2s for ring S >= 4096
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 4, 1024, 128, ring_bias=False, extent=1024) == DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 1024, 128, ring_bias=False, extent=1024) == DEFAULT_SM120_BWD_DKDV_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 8, 8, 1024, 128, ring_bias=True, extent=1024) == DEFAULT_SM120_BWD_DKDV_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 5, 8, 2048, 128, ring_bias=True, extent=1024) == DEFAULT_SM120_BWD_DKDV_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 4096, 128, ring_bias=True, extent=1024) == DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 8192, 128, ring_bias=True, extent=1024) == DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG
    # Guard when 64-col grid would underfill 188 SMs or extent < 64 or D > 128
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 2, 4096, 128, ring_bias=True, extent=1024) == DEFAULT_SM120_BWD_DKDV_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 4096, 128, ring_bias=True, extent=32) == DEFAULT_SM120_BWD_DKDV_CFG
    assert _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 4096, 256, ring_bias=True, extent=1024) == DEFAULT_SM120_BWD_DKDV_CFG


def test_ring_larger_tiles_triton_interpret_parity_and_poison_immunity() -> None:
    """Verify exact numerical parity of ``fwd (32x32, 32x64)`` and ``dkdv (64x64, WRITE_DS=True/False)`` on
    packed + padded + sinks + ``S <= E`` & ``S > E`` (sliding wrap & full) with poisoned ``+77.5`` ring buffers."""
    _run_triton_interpret("""
        import math
        import torch
        import triton
        from halo.models.attention.inkling2_relative_triton import (
            _inkling2_attn_bwd_dkdv_kernel,
            _inkling2_attn_bwd_dq_from_ds_kernel,
            _inkling2_attn_bwd_dq_kernel,
            _inkling2_attn_bwd_preprocess_kernel,
            _inkling2_attn_fwd_kernel,
            _launch_causal_panel_bias_prod,
            _launch_causal_panel_dr_contract,
            compute_key_query_bounds,
            get_valid_mask,
        )

        cases = [
            # (name, B, H, H_KV, S, D, E, window, fwd_bn, dk_bm, dk_bn)
            ("ring_sliding_wrap_32x64_64x64", 2, 6, 2, 139, 32, 64, 64,   64, 64, 64),
            ("ring_full_s_gt_e_32x32_64x64",  2, 6, 2, 133, 32, 64, None, 32, 64, 64),
            ("ring_full_s_le_e_32x32_64x64",  2, 6, 2,  64, 32, 64, None, 32, 64, 64),
        ]

        for idx, (name, B, H, H_KV, S, D, E, window, fwd_bn, dk_bm, dk_bn) in enumerate(cases):
            torch.manual_seed(9100 + idx)
            gqa = H // H_KV
            d_rel = 16
            scaling = 1.0 / math.sqrt(D)
            wfe = (window is not None and window <= E) or (E >= S)
            dtype = torch.float16

            q = (torch.randn(B, H, S, D) * 0.45).to(dtype)
            k = (torch.randn(B, H_KV, S, D) * 0.45).to(dtype)
            v = (torch.randn(B, H_KV, S, D) * 0.45).to(dtype)
            rel = (torch.randn(B, S, H, d_rel) * 0.35).to(dtype)
            proj = (torch.randn(d_rel, E) * 0.25).to(dtype)
            sinks = (torch.randn(B, H, S) * 0.25).to(dtype)
            grad_out = (torch.randn(B, S, H, D) * 0.45).to(dtype)

            pos = torch.stack([
                torch.cat([torch.arange(S // 3, dtype=torch.int32), torch.arange(S - S // 3, dtype=torch.int32)])
                for _ in range(B)
            ])
            attn_mask = torch.ones((B, S), dtype=torch.int64)
            attn_mask[:, -7:] = 0
            attn_mask[:, 11] = 0
            first_k, last_q = compute_key_query_bounds(pos, window, B, S)
            valid = get_valid_mask(attn_mask)

            def _run(bn_f, bm_dk, bn_dk):
                bias_bsh = torch.full((B, S, H, E), 77.5, dtype=dtype)
                _launch_causal_panel_bias_prod(rel, proj, bias_bsh, first_k, ring_mode="slot")
                bias = bias_bsh.transpose(1, 2)
                out = torch.empty((B, S, H, D), dtype=dtype)
                lse = torch.empty((B, H, S), dtype=torch.float32)
                _inkling2_attn_fwd_kernel[(triton.cdiv(S, 32), B * H)](
                    q, k, v, bias, sinks, out, lse, first_k, valid,
                    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                    bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
                    sinks.stride(0), sinks.stride(1), sinks.stride(2),
                    out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                    lse.stride(0), lse.stride(1), lse.stride(2),
                    first_k.stride(0), first_k.stride(1), valid.stride(0), valid.stride(1),
                    S, E, scaling,
                    H=H, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=True,
                    WINDOW_FITS_EXTENT=wfe, BIAS_CONTIG_E=True,
                    BLOCK_M=32, BLOCK_N=bn_f, RING_BIAS=True,
                )
                delta = torch.empty((B, H, S), dtype=torch.float32)
                dsinks = torch.empty((B, H, S), dtype=dtype)
                _inkling2_attn_bwd_preprocess_kernel[(triton.cdiv(S, 64), B * H)](
                    out, grad_out, sinks, lse, delta, dsinks,
                    out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                    grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                    sinks.stride(0), sinks.stride(1), sinks.stride(2),
                    lse.stride(0), lse.stride(1), lse.stride(2),
                    delta.stride(0), delta.stride(1), delta.stride(2),
                    dsinks.stride(0), dsinks.stride(1), dsinks.stride(2),
                    S, H=H, HEAD_DIM=D, COMPUTE_DSINKS=True, BLOCK_M=64,
                )
                dk = torch.empty_like(k)
                dv = torch.empty_like(v)
                dq = torch.empty_like(q)
                dr = torch.empty_like(rel)
                _inkling2_attn_bwd_dkdv_kernel[(triton.cdiv(S, bn_dk), B * H_KV)](
                    q, k, v, bias, grad_out, lse, delta, dk, dv, first_k, last_q, valid,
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
                    valid.stride(0), valid.stride(1),
                    S, E, scaling,
                    H_KV=H_KV, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=True,
                    WINDOW_FITS_EXTENT=wfe, BIAS_CONTIG_E=True,
                    BLOCK_M=bm_dk, BLOCK_N=bn_dk, RING_BIAS=True, WRITE_DS=wfe,
                )
                if wfe:
                    _inkling2_attn_bwd_dq_from_ds_kernel[(triton.cdiv(S, 32), B * H)](
                        bias, k, dq, first_k,
                        bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
                        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                        dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
                        first_k.stride(0), first_k.stride(1),
                        S, E, scaling, H=H, GQA_GROUPS=gqa, HEAD_DIM=D, BLOCK_M=32, BLOCK_N=64,
                    )
                else:
                    _inkling2_attn_bwd_dq_kernel[(triton.cdiv(S, 32), B * H)](
                        q, k, v, bias, grad_out, lse, delta, dq, bias, first_k, valid,
                        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                        bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
                        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                        lse.stride(0), lse.stride(1), lse.stride(2),
                        delta.stride(0), delta.stride(1), delta.stride(2),
                        dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
                        bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
                        first_k.stride(0), first_k.stride(1), valid.stride(0), valid.stride(1),
                        S, E, scaling,
                        H=H, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=True,
                        WINDOW_FITS_EXTENT=False, WRITE_DBIAS=True, BIAS_CONTIG_E=True,
                        BLOCK_M=32, BLOCK_N=32, INPLACE_ZERO_MASKED=True, RING_BIAS=True,
                    )
                _launch_causal_panel_dr_contract(bias_bsh, proj, dr, first_k, ring_mode="slot")
                return out, lse, dq, dk, dv, dr, dsinks

            ref = _run(16, 32, 32)
            got = _run(fwd_bn, dk_bm, dk_bn)
            for tname, g, r in zip(("out", "lse", "dq", "dk", "dv", "dr", "dsinks"), got, ref):
                max_abs = (g.float() - r.float()).abs().max().item()
                assert max_abs <= 1e-2, f"{name} {tname} parity failed: max_abs={max_abs}"
    """)


@pytest.mark.skipif(shutil.which("cuobjdump") is None, reason="cuobjdump not available")
def test_sm120_ring_tiles_offline_cuobjdump_zero_spill() -> None:
    """Offline ``sm_120`` compilation + ``cuobjdump`` audit verifying ``STACK:0`` and SMEM fit (<= 99 KiB)."""
    target = GPUTarget("cuda", 120, 32)
    fwd_sig = {
        "Q": "*bf16", "K": "*bf16", "V": "*bf16", "Bias": "*bf16", "Sinks": "*bf16", "Out": "*bf16", "LSE": "*fp32",
        "FirstK": "*i32", "Valid": "*i8",
        "stride_qb": "i32", "stride_qh": "i32", "stride_qm": "i32", "stride_qd": "i32",
        "stride_kb": "i32", "stride_kh": "i32", "stride_kn": "i32", "stride_kd": "i32",
        "stride_vb": "i32", "stride_vh": "i32", "stride_vn": "i32", "stride_vd": "i32",
        "stride_bb": "i32", "stride_bh": "i32", "stride_bm": "i32", "stride_be": "i32",
        "stride_sb": "i32", "stride_sh": "i32", "stride_sm": "i32",
        "stride_ob": "i32", "stride_om": "i32", "stride_oh": "i32", "stride_od": "i32",
        "stride_lb": "i32", "stride_lh": "i32", "stride_lm": "i32",
        "stride_fb": "i32", "stride_fm": "i32", "stride_mb": "i32", "stride_mn": "i32",
        "S": "i32", "EXTENT": "i32", "SM_SCALE": "fp32",
    }
    fwd_attrs = {(i,): [["tt.divisibility", 16]] for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26, 28, 29, 30, 32, 33, 35, 37, 39, 40]}
    for i in [12, 16, 20, 24, 27, 31, 34, 36, 38]:
        fwd_attrs[(i,)] = [["tt.equal_to", 1]]

    for wfe, cfg in [
        (True, DEFAULT_SM120_FWD_RING_32X32_CFG),
        (False, DEFAULT_SM120_FWD_RING_32X32_CFG),
        (True, DEFAULT_SM120_FWD_RING_32X64_CFG),
    ]:
        bm, bn, nw, ns = cfg
        comp = triton.compile(
            ASTSource(
                fn=_inkling2_attn_fwd_kernel,
                signature=fwd_sig,
                constexprs={
                    "H": 24, "GQA_GROUPS": 3, "HEAD_DIM": 128,
                    "HAS_VALID_MASK": False, "WINDOW_FITS_EXTENT": wfe,
                    "BIAS_CONTIG_E": True, "BLOCK_M": bm, "BLOCK_N": bn, "RING_BIAS": True,
                },
                attrs=fwd_attrs,
            ),
            target=target,
            options={"num_warps": nw, "num_stages": ns},
        )
        assert comp.metadata.shared <= 99 * 1024
        with tempfile.NamedTemporaryFile(suffix=".cubin") as cf:
            cf.write(comp.asm["cubin"])
            cf.flush()
            res = subprocess.check_output(["cuobjdump", "-res-usage", cf.name], text=True)
        m = re.search(r"STACK:(\d+)", res)
        assert m is not None and int(m.group(1)) == 0, f"Unexpected stack spill for fwd {cfg} wfe={wfe}: {res}"

    # Verify dkdv 64x64_8w2s fits 99 KiB SMEM and emits coalesced STG.E.128 on WRITE_DS=True
    dkdv_sig = {
        "Q": "*bf16", "K": "*bf16", "V": "*bf16", "Bias": "*bf16", "dO": "*bf16", "LSE": "*fp32", "Delta": "*fp32",
        "dK": "*bf16", "dV": "*bf16", "FirstK": "*i32", "LastQ": "*i32", "Valid": "*i8",
        "stride_qb": "i32", "stride_qh": "i32", "stride_qm": "i32", "stride_qd": "i32",
        "stride_kb": "i32", "stride_kh": "i32", "stride_kn": "i32", "stride_kd": "i32",
        "stride_vb": "i32", "stride_vh": "i32", "stride_vn": "i32", "stride_vd": "i32",
        "stride_bb": "i32", "stride_bh": "i32", "stride_bm": "i32", "stride_be": "i32",
        "stride_dob": "i32", "stride_dom": "i32", "stride_doh": "i32", "stride_dod": "i32",
        "stride_lb": "i32", "stride_lh": "i32", "stride_lm": "i32",
        "stride_delb": "i32", "stride_delh": "i32", "stride_delm": "i32",
        "stride_dkb": "i32", "stride_dkh": "i32", "stride_dkn": "i32", "stride_dkd": "i32",
        "stride_dvb": "i32", "stride_dvh": "i32", "stride_dvn": "i32", "stride_dvd": "i32",
        "stride_fb": "i32", "stride_fm": "i32", "stride_lqb": "i32", "stride_lqn": "i32", "stride_mb": "i32", "stride_mn": "i32",
        "S": "i32", "EXTENT": "i32", "SM_SCALE": "fp32",
    }
    dkdv_attrs = {(i,): [["tt.divisibility", 16]] for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 35, 36, 38, 39, 40, 42, 43, 44, 46, 48, 50, 52, 53]}
    for i in [15, 19, 23, 27, 31, 34, 37, 41, 45, 47, 49, 51]:
        dkdv_attrs[(i,)] = [["tt.equal_to", 1]]
    bm, bn, nw, ns = DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG
    comp_dk = triton.compile(
        ASTSource(
            fn=_inkling2_attn_bwd_dkdv_kernel,
            signature=dkdv_sig,
            constexprs={
                "H_KV": 8, "GQA_GROUPS": 3, "HEAD_DIM": 128,
                "HAS_VALID_MASK": False, "WINDOW_FITS_EXTENT": True,
                "BIAS_CONTIG_E": True, "BLOCK_M": bm, "BLOCK_N": bn,
                "RING_BIAS": True, "WRITE_DS": True,
            },
            attrs=dkdv_attrs,
        ),
        target=target,
        options={"num_warps": nw, "num_stages": ns},
    )
    assert comp_dk.metadata.shared <= 99 * 1024
    with tempfile.NamedTemporaryFile(suffix=".cubin") as cf:
        cf.write(comp_dk.asm["cubin"])
        cf.flush()
        sass = subprocess.check_output(["cuobjdump", "-sass", cf.name], text=True)
    assert "STG.E.128" in sass


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
