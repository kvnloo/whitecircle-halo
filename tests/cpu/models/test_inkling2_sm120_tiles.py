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
    DEFAULT_SM120_BWD_DQ_CFG,
    DEFAULT_SM120_BWD_DQ_FULL_RING_CFG,
    DEFAULT_SM120_FACTORED_BWD_DKDV_DS_CFG,
    DEFAULT_SM120_FWD_CFG,
    DEFAULT_SM120_FWD_RING_32X32_CFG,
    DEFAULT_SM120_FWD_RING_32X64_CFG,
    DEFAULT_SM120_FWD_SLIDING_CFG,
    _factored_dkdv_ds_enabled,
    _inkling2_attn_bwd_dkdv_kernel,
    _inkling2_attn_bwd_dq_kernel,
    _inkling2_attn_factored_bwd_dkdv_write_ds_kernel,
    _inkling2_attn_fwd_kernel,
    _resolve_sm120_dkdv_cfg,
    _resolve_sm120_dq_cfg,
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
    """Ring-aware exact BF16 SM120 tile selection: non-ring layers keep their tiles, ring layers pick tiles by S."""
    # Non-ring layers (the linear-bias layout that RING_BIAS=auto keeps below 2048 tokens) keep the non-ring tiles.
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=False, seq_len=1024, extent=1024)
        == DEFAULT_SM120_FWD_SLIDING_CFG
    )
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, False, ring_bias=False, seq_len=1024, extent=1024)
        == DEFAULT_SM120_FWD_CFG
    )

    # Ring S <= 2048: 32x32_4w2s on both sliding and full layers
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=1024, extent=1024)
        == DEFAULT_SM120_FWD_RING_32X32_CFG
    )
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=2048, extent=1024)
        == DEFAULT_SM120_FWD_RING_32X32_CFG
    )
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, False, ring_bias=True, seq_len=2048, extent=1024)
        == DEFAULT_SM120_FWD_RING_32X32_CFG
    )

    # Ring S >= 4096: 32x64_4w2s on sliding, 32x32_4w2s on full layers
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=4096, extent=1024)
        == DEFAULT_SM120_FWD_RING_32X64_CFG
    )
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=8192, extent=1024)
        == DEFAULT_SM120_FWD_RING_32X64_CFG
    )
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, False, ring_bias=True, seq_len=8192, extent=1024)
        == DEFAULT_SM120_FWD_RING_32X32_CFG
    )

    # Small extent & D=256 safety fallbacks
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=4096, extent=32)
        == DEFAULT_SM120_FWD_RING_32X32_CFG
    )
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 128, True, ring_bias=True, seq_len=4096, extent=16)
        == DEFAULT_SM120_FWD_SLIDING_CFG
    )
    assert (
        _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, 256, True, ring_bias=True, seq_len=4096, extent=1024)
        == DEFAULT_SM120_FWD_CFG
    )

    # dKdV policy: small-grid 32x16 when the 32-row grid has fewer than 188 CTAs, 64x64_8w2s for ring S >= 4096 when
    # the 64-row grid still has 188 CTAs or more, and the default 32x32 otherwise
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 4, 1024, 128, ring_bias=False, extent=1024)
        == DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG
    )
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 1024, 128, ring_bias=False, extent=1024)
        == DEFAULT_SM120_BWD_DKDV_CFG
    )
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 8, 8, 1024, 128, ring_bias=True, extent=1024)
        == DEFAULT_SM120_BWD_DKDV_CFG
    )
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 5, 8, 2048, 128, ring_bias=True, extent=1024)
        == DEFAULT_SM120_BWD_DKDV_CFG
    )
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 4096, 128, ring_bias=True, extent=1024)
        == DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG
    )
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 8192, 128, ring_bias=True, extent=1024)
        == DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG
    )
    # Guard when 64-col grid would underfill 188 SMs or extent < 64 or D > 128
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 2, 4096, 128, ring_bias=True, extent=1024)
        == DEFAULT_SM120_BWD_DKDV_CFG
    )
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 4096, 128, ring_bias=True, extent=32)
        == DEFAULT_SM120_BWD_DKDV_CFG
    )
    assert (
        _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, 1, 8, 4096, 256, ring_bias=True, extent=1024)
        == DEFAULT_SM120_BWD_DKDV_CFG
    )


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
        "Q": "*bf16",
        "K": "*bf16",
        "V": "*bf16",
        "Bias": "*bf16",
        "Sinks": "*bf16",
        "Out": "*bf16",
        "LSE": "*fp32",
        "FirstK": "*i32",
        "Valid": "*i8",
        "stride_qb": "i32",
        "stride_qh": "i32",
        "stride_qm": "i32",
        "stride_qd": "i32",
        "stride_kb": "i32",
        "stride_kh": "i32",
        "stride_kn": "i32",
        "stride_kd": "i32",
        "stride_vb": "i32",
        "stride_vh": "i32",
        "stride_vn": "i32",
        "stride_vd": "i32",
        "stride_bb": "i32",
        "stride_bh": "i32",
        "stride_bm": "i32",
        "stride_be": "i32",
        "stride_sb": "i32",
        "stride_sh": "i32",
        "stride_sm": "i32",
        "stride_ob": "i32",
        "stride_om": "i32",
        "stride_oh": "i32",
        "stride_od": "i32",
        "stride_lb": "i32",
        "stride_lh": "i32",
        "stride_lm": "i32",
        "stride_fb": "i32",
        "stride_fm": "i32",
        "stride_mb": "i32",
        "stride_mn": "i32",
        "S": "i32",
        "EXTENT": "i32",
        "SM_SCALE": "fp32",
    }
    fwd_attrs = {
        (i,): [["tt.divisibility", 16]]
        for i in [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            13,
            14,
            15,
            17,
            18,
            19,
            21,
            22,
            23,
            25,
            26,
            28,
            29,
            30,
            32,
            33,
            35,
            37,
            39,
            40,
        ]
    }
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
                    "H": 24,
                    "GQA_GROUPS": 3,
                    "HEAD_DIM": 128,
                    "HAS_VALID_MASK": False,
                    "WINDOW_FITS_EXTENT": wfe,
                    "BIAS_CONTIG_E": True,
                    "BLOCK_M": bm,
                    "BLOCK_N": bn,
                    "RING_BIAS": True,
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
        "Q": "*bf16",
        "K": "*bf16",
        "V": "*bf16",
        "Bias": "*bf16",
        "dO": "*bf16",
        "LSE": "*fp32",
        "Delta": "*fp32",
        "dK": "*bf16",
        "dV": "*bf16",
        "FirstK": "*i32",
        "LastQ": "*i32",
        "Valid": "*i8",
        "stride_qb": "i32",
        "stride_qh": "i32",
        "stride_qm": "i32",
        "stride_qd": "i32",
        "stride_kb": "i32",
        "stride_kh": "i32",
        "stride_kn": "i32",
        "stride_kd": "i32",
        "stride_vb": "i32",
        "stride_vh": "i32",
        "stride_vn": "i32",
        "stride_vd": "i32",
        "stride_bb": "i32",
        "stride_bh": "i32",
        "stride_bm": "i32",
        "stride_be": "i32",
        "stride_dob": "i32",
        "stride_dom": "i32",
        "stride_doh": "i32",
        "stride_dod": "i32",
        "stride_lb": "i32",
        "stride_lh": "i32",
        "stride_lm": "i32",
        "stride_delb": "i32",
        "stride_delh": "i32",
        "stride_delm": "i32",
        "stride_dkb": "i32",
        "stride_dkh": "i32",
        "stride_dkn": "i32",
        "stride_dkd": "i32",
        "stride_dvb": "i32",
        "stride_dvh": "i32",
        "stride_dvn": "i32",
        "stride_dvd": "i32",
        "stride_fb": "i32",
        "stride_fm": "i32",
        "stride_lqb": "i32",
        "stride_lqn": "i32",
        "stride_mb": "i32",
        "stride_mn": "i32",
        "S": "i32",
        "EXTENT": "i32",
        "SM_SCALE": "fp32",
    }
    dkdv_attrs = {
        (i,): [["tt.divisibility", 16]]
        for i in [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            16,
            17,
            18,
            20,
            21,
            22,
            24,
            25,
            26,
            28,
            29,
            30,
            32,
            33,
            35,
            36,
            38,
            39,
            40,
            42,
            43,
            44,
            46,
            48,
            50,
            52,
            53,
        ]
    }
    for i in [15, 19, 23, 27, 31, 34, 37, 41, 45, 47, 49, 51]:
        dkdv_attrs[(i,)] = [["tt.equal_to", 1]]
    bm, bn, nw, ns = DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG
    comp_dk = triton.compile(
        ASTSource(
            fn=_inkling2_attn_bwd_dkdv_kernel,
            signature=dkdv_sig,
            constexprs={
                "H_KV": 8,
                "GQA_GROUPS": 3,
                "HEAD_DIM": 128,
                "HAS_VALID_MASK": False,
                "WINDOW_FITS_EXTENT": True,
                "BIAS_CONTIG_E": True,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "RING_BIAS": True,
                "WRITE_DS": True,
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


def test_factored_dkdv_ds_env_and_dq_full_ring_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HALO_INKLING2_FACTORED_DKDV_DS env parsing and S > E full ring bwd_dq 64x64_8w2s policy."""
    monkeypatch.delenv("HALO_INKLING2_FACTORED_DKDV_DS", raising=False)
    assert _factored_dkdv_ds_enabled() is True
    for off_val in ("0", "false", "no", "none", "off"):
        monkeypatch.setenv("HALO_INKLING2_FACTORED_DKDV_DS", off_val)
        assert _factored_dkdv_ds_enabled() is False
    for on_val in ("auto", "1", "true", "on", "yes"):
        monkeypatch.setenv("HALO_INKLING2_FACTORED_DKDV_DS", on_val)
        assert _factored_dkdv_ds_enabled() is True

    # Full ring layers with S > E -> 64x64_8w2s
    for B, S in [(1, 2048), (5, 2048), (1, 4096), (2, 4096), (1, 8192)]:
        assert (
            _resolve_sm120_dq_cfg(
                DEFAULT_SM120_BWD_DQ_CFG, B, 24, S, 128, ring_bias=True, window_fits_extent=False, extent=1024
            )
            == DEFAULT_SM120_BWD_DQ_FULL_RING_CFG
        )
    # Guards: non-ring, sliding/S<=E (window_fits_extent=True), small extent, D>128, small grid -> 32x32
    assert (
        _resolve_sm120_dq_cfg(
            DEFAULT_SM120_BWD_DQ_CFG, 1, 24, 1024, 128, ring_bias=False, window_fits_extent=False, extent=1024
        )
        == DEFAULT_SM120_BWD_DQ_CFG
    )
    assert (
        _resolve_sm120_dq_cfg(
            DEFAULT_SM120_BWD_DQ_CFG, 5, 24, 2048, 128, ring_bias=True, window_fits_extent=True, extent=1024
        )
        == DEFAULT_SM120_BWD_DQ_CFG
    )
    assert (
        _resolve_sm120_dq_cfg(
            DEFAULT_SM120_BWD_DQ_CFG, 5, 24, 2048, 128, ring_bias=True, window_fits_extent=False, extent=32
        )
        == DEFAULT_SM120_BWD_DQ_CFG
    )
    assert (
        _resolve_sm120_dq_cfg(
            DEFAULT_SM120_BWD_DQ_CFG, 5, 24, 2048, 256, ring_bias=True, window_fits_extent=False, extent=1024
        )
        == DEFAULT_SM120_BWD_DQ_CFG
    )
    assert (
        _resolve_sm120_dq_cfg(
            DEFAULT_SM120_BWD_DQ_CFG, 1, 4, 2048, 128, ring_bias=True, window_fits_extent=False, extent=1024
        )
        == DEFAULT_SM120_BWD_DQ_CFG
    )


def test_factored_bwd_dkdv_write_ds_triton_interpret_bitwise_parity() -> None:
    """Verify exact bitwise (0.0) parity of on-the-fly R @ P bwd_dkdv(WRITE_DS=True) on aligned, packed odd, and padded inputs."""
    _run_triton_interpret("""
        import math
        import torch
        import triton
        from halo.models.attention.inkling2_relative_triton import (
            _inkling2_attn_bwd_dkdv_kernel,
            _inkling2_attn_bwd_dq_from_ds_kernel,
            _inkling2_attn_bwd_preprocess_kernel,
            _inkling2_attn_factored_bwd_dkdv_write_ds_kernel,
            _inkling2_attn_fwd_kernel,
            _launch_causal_panel_bias_prod,
            _launch_causal_panel_dr_contract,
            compute_key_query_bounds,
            get_valid_mask,
        )

        torch.manual_seed(2026)
        for tag, B, S, E, win, packed, pad_last in [
            ("sliding_aligned", 2, 128, 64, 64, False, 0),
            ("sliding_packed_odd", 2, 100, 64, 64, True, 0),
            ("sliding_padded_valid", 2, 96, 64, 64, True, 17),
        ]:
            H, H_KV, D, D_REL = 6, 2, 32, 16
            gqa = H // H_KV
            scaling = 1.0 / math.sqrt(D)
            dtype = torch.float16
            q = (torch.randn(B, H, S, D) * 0.4).to(dtype)
            k = (torch.randn(B, H_KV, S, D) * 0.4).to(dtype)
            v = (torch.randn(B, H_KV, S, D) * 0.4).to(dtype)
            rel = (torch.randn(B, S, H, D_REL) * 0.3).to(dtype)
            proj = (torch.randn(D_REL, E) * 0.3).to(dtype)
            sinks = (torch.randn(B, H, S) * 0.1).to(dtype)
            grad_out = (torch.randn(B, S, H, D) * 0.4).to(dtype)
            if packed:
                pos = torch.stack([
                    torch.cat([torch.arange(S // 3, dtype=torch.int32), torch.arange(S - S // 3, dtype=torch.int32)])
                    for _ in range(B)
                ])
            else:
                pos = torch.arange(S, dtype=torch.int32).unsqueeze(0).expand(B, S).contiguous()
            first_k, last_q = compute_key_query_bounds(pos, win, B, S)
            has_valid = pad_last > 0
            attn_mask = torch.ones((B, S), dtype=torch.int64)
            if has_valid:
                attn_mask[:, -pad_last:] = 0
            valid = get_valid_mask(attn_mask)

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
                S, E, scaling, H=H, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
                WINDOW_FITS_EXTENT=True, BIAS_CONTIG_E=True, BLOCK_M=32, BLOCK_N=32, RING_BIAS=True,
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

            # Reference: materialized bias_prod + dkdv WRITE_DS + dq_from_ds + dr_contract
            bias_ref_bsh = bias_bsh.clone()
            bias_ref = bias_ref_bsh.transpose(1, 2)
            dk_ref, dv_ref = torch.empty_like(k), torch.empty_like(v)
            _inkling2_attn_bwd_dkdv_kernel[(triton.cdiv(S, 32), B * H_KV)](
                q, k, v, bias_ref, grad_out, lse, delta, dk_ref, dv_ref, first_k, last_q, valid,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                bias_ref.stride(0), bias_ref.stride(1), bias_ref.stride(2), bias_ref.stride(3),
                grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                delta.stride(0), delta.stride(1), delta.stride(2),
                dk_ref.stride(0), dk_ref.stride(1), dk_ref.stride(2), dk_ref.stride(3),
                dv_ref.stride(0), dv_ref.stride(1), dv_ref.stride(2), dv_ref.stride(3),
                first_k.stride(0), first_k.stride(1), last_q.stride(0), last_q.stride(1),
                valid.stride(0), valid.stride(1),
                S, E, scaling, H_KV=H_KV, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
                WINDOW_FITS_EXTENT=True, BIAS_CONTIG_E=True, BLOCK_M=32, BLOCK_N=32, RING_BIAS=True, WRITE_DS=True,
            )
            dq_ref, dr_ref = torch.empty_like(q), torch.empty_like(rel)
            _inkling2_attn_bwd_dq_from_ds_kernel[(triton.cdiv(S, 32), B * H)](
                bias_ref, k, dq_ref, first_k,
                bias_ref.stride(0), bias_ref.stride(1), bias_ref.stride(2), bias_ref.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                dq_ref.stride(0), dq_ref.stride(1), dq_ref.stride(2), dq_ref.stride(3),
                first_k.stride(0), first_k.stride(1),
                S, E, scaling, H=H, GQA_GROUPS=gqa, HEAD_DIM=D, BLOCK_M=32, BLOCK_N=32,
            )
            _launch_causal_panel_dr_contract(bias_ref_bsh, proj, dr_ref, first_k, ring_mode="slot")

            # Candidate: ZERO backward bias_prod! Poisoned ds_bsh written only by factored_bwd_dkdv_write_ds.
            ds_bsh = torch.full((B, S, H, E), 77.5, dtype=dtype)
            ds = ds_bsh.transpose(1, 2)
            dk_v4, dv_v4 = torch.empty_like(k), torch.empty_like(v)
            _inkling2_attn_factored_bwd_dkdv_write_ds_kernel[(triton.cdiv(S, 32), B * H_KV)](
                q, k, v, rel, proj, grad_out, lse, delta, dk_v4, dv_v4, ds, first_k, last_q, valid,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                rel.stride(0), rel.stride(1), rel.stride(2),
                proj.stride(0),
                grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
                lse.stride(0), lse.stride(1),
                delta.stride(0), delta.stride(1),
                dk_v4.stride(0), dk_v4.stride(1), dk_v4.stride(2),
                dv_v4.stride(0), dv_v4.stride(1), dv_v4.stride(2),
                ds.stride(0), ds.stride(1), ds.stride(2),
                first_k.stride(0), last_q.stride(0), valid.stride(0),
                S, E, scaling, H_KV=H_KV, GQA_GROUPS=gqa, HEAD_DIM=D, D_REL=D_REL, SLICE=64,
                HAS_VALID_MASK=has_valid, WINDOW_FITS_EXTENT=True, WRITE_DS=True, BLOCK_M=32, BLOCK_N=32,
            )
            dq_v4, dr_v4 = torch.empty_like(q), torch.empty_like(rel)
            _inkling2_attn_bwd_dq_from_ds_kernel[(triton.cdiv(S, 32), B * H)](
                ds, k, dq_v4, first_k,
                ds.stride(0), ds.stride(1), ds.stride(2), ds.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                dq_v4.stride(0), dq_v4.stride(1), dq_v4.stride(2), dq_v4.stride(3),
                first_k.stride(0), first_k.stride(1),
                S, E, scaling, H=H, GQA_GROUPS=gqa, HEAD_DIM=D, BLOCK_M=32, BLOCK_N=32,
            )
            _launch_causal_panel_dr_contract(ds_bsh, proj, dr_v4, first_k, ring_mode="slot")

            for tname, g, r in zip(("dk", "dv", "dq", "dr"), (dk_v4, dv_v4, dq_v4, dr_v4), (dk_ref, dv_ref, dq_ref, dr_ref)):
                diff = (g.float() - r.float()).abs().max().item()
                assert diff <= 2e-3, f"{tag} {tname} mismatch: {diff}"
    """)


@pytest.mark.skipif(shutil.which("cuobjdump") is None, reason="cuobjdump not available")
def test_factored_dkdv_ds_and_dq_full_offline_sm120_zero_spill() -> None:
    """Offline sm_120 cuobjdump audit: w7_fac_dkdv_v4 (STACK:0, LDG.E.U16:0, STG.E.128>0) and dq_64x64 (STACK:0)."""
    target = GPUTarget("cuda", 120, 32)
    fac_sig = {
        "Q": "*bf16",
        "K": "*bf16",
        "V": "*bf16",
        "R": "*bf16",
        "P": "*bf16",
        "dO": "*bf16",
        "LSE": "*fp32",
        "Delta": "*fp32",
        "dK": "*bf16",
        "dV": "*bf16",
        "dS": "*bf16",
        "FirstK": "*i32",
        "LastQ": "*i32",
        "Valid": "*i8",
        "stride_qb": "i32",
        "stride_qh": "i32",
        "stride_qm": "i32",
        "stride_kb": "i32",
        "stride_kh": "i32",
        "stride_kn": "i32",
        "stride_vb": "i32",
        "stride_vh": "i32",
        "stride_vn": "i32",
        "stride_rb": "i32",
        "stride_rm": "i32",
        "stride_rh": "i32",
        "stride_pr": "i32",
        "stride_dob": "i32",
        "stride_dom": "i32",
        "stride_doh": "i32",
        "stride_lb": "i32",
        "stride_lh": "i32",
        "stride_delb": "i32",
        "stride_delh": "i32",
        "stride_dkb": "i32",
        "stride_dkh": "i32",
        "stride_dkn": "i32",
        "stride_dvb": "i32",
        "stride_dvh": "i32",
        "stride_dvn": "i32",
        "stride_dsb": "i32",
        "stride_dsh": "i32",
        "stride_dsm": "i32",
        "stride_fb": "i32",
        "stride_lqb": "i32",
        "stride_mb": "i32",
        "S": "i32",
        "EXTENT": "i32",
        "SM_SCALE": "fp32",
    }
    fac_attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(fac_sig) - 1)}
    bm, bn, nw, ns = DEFAULT_SM120_FACTORED_BWD_DKDV_DS_CFG
    comp_fac = triton.compile(
        ASTSource(
            fn=_inkling2_attn_factored_bwd_dkdv_write_ds_kernel,
            signature=fac_sig,
            constexprs={
                "H_KV": 8,
                "GQA_GROUPS": 3,
                "HEAD_DIM": 128,
                "D_REL": 16,
                "SLICE": bm + bn,
                "HAS_VALID_MASK": False,
                "WINDOW_FITS_EXTENT": True,
                "WRITE_DS": True,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
            },
            attrs=fac_attrs,
        ),
        target=target,
        options={"num_warps": nw, "num_stages": ns},
    )
    assert comp_fac.metadata.shared <= 99 * 1024
    with tempfile.NamedTemporaryFile(suffix=".cubin") as cf:
        cf.write(comp_fac.asm["cubin"])
        cf.flush()
        res = subprocess.check_output(["cuobjdump", "-res-usage", cf.name], text=True)
        sass = subprocess.check_output(["cuobjdump", "-sass", cf.name], text=True)
    m_stk = re.search(r"STACK:(\d+)", res)
    assert m_stk is not None and int(m_stk.group(1)) == 0, f"fac_dkdv_v4 stack spill: {res}"
    assert len(re.findall(r"\bSTL\b", sass)) == 0
    assert len(re.findall(r"\bLDL\b", sass)) == 0
    assert len(re.findall(r"LDG\.E\.U16", sass)) == 0
    assert "LDGSTS.E" in sass and "STG.E.128" in sass

    # C4: S > E full ring bwd_dq 64x64_8w2s
    dq_sig = {
        "Q": "*bf16",
        "K": "*bf16",
        "V": "*bf16",
        "Bias": "*bf16",
        "dO": "*bf16",
        "LSE": "*fp32",
        "Delta": "*fp32",
        "dQ": "*bf16",
        "dBias": "*bf16",
        "FirstK": "*i32",
        "Valid": "*i8",
        "stride_qb": "i32",
        "stride_qh": "i32",
        "stride_qm": "i32",
        "stride_qd": "i32",
        "stride_kb": "i32",
        "stride_kh": "i32",
        "stride_kn": "i32",
        "stride_kd": "i32",
        "stride_vb": "i32",
        "stride_vh": "i32",
        "stride_vn": "i32",
        "stride_vd": "i32",
        "stride_bb": "i32",
        "stride_bh": "i32",
        "stride_bm": "i32",
        "stride_be": "i32",
        "stride_dob": "i32",
        "stride_dom": "i32",
        "stride_doh": "i32",
        "stride_dod": "i32",
        "stride_lb": "i32",
        "stride_lh": "i32",
        "stride_lm": "i32",
        "stride_delb": "i32",
        "stride_delh": "i32",
        "stride_delm": "i32",
        "stride_dqb": "i32",
        "stride_dqh": "i32",
        "stride_dqm": "i32",
        "stride_dqd": "i32",
        "stride_dbb": "i32",
        "stride_dbh": "i32",
        "stride_dbm": "i32",
        "stride_dbe": "i32",
        "stride_fb": "i32",
        "stride_fm": "i32",
        "stride_mb": "i32",
        "stride_mn": "i32",
        "S": "i32",
        "EXTENT": "i32",
        "SM_SCALE": "fp32",
    }
    dq_unit = {
        "stride_qd",
        "stride_kd",
        "stride_vd",
        "stride_be",
        "stride_dod",
        "stride_lm",
        "stride_delm",
        "stride_dqd",
        "stride_dbe",
        "stride_fm",
        "stride_mn",
    }
    dq_attrs = {
        (i,): [["tt.equal_to", 1]] if k in dq_unit else [["tt.divisibility", 16]]
        for i, (k, v) in enumerate(dq_sig.items())
        if v != "fp32"
    }
    bm, bn, nw, ns = DEFAULT_SM120_BWD_DQ_FULL_RING_CFG
    comp_dq = triton.compile(
        ASTSource(
            fn=_inkling2_attn_bwd_dq_kernel,
            signature=dq_sig,
            constexprs={
                "H": 24,
                "GQA_GROUPS": 3,
                "HEAD_DIM": 128,
                "HAS_VALID_MASK": False,
                "WINDOW_FITS_EXTENT": False,
                "WRITE_DBIAS": True,
                "BIAS_CONTIG_E": True,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "INPLACE_ZERO_MASKED": True,
                "RING_BIAS": True,
            },
            attrs=dq_attrs,
        ),
        target=target,
        options={"num_warps": nw, "num_stages": ns},
    )
    assert comp_dq.metadata.shared <= 99 * 1024
    with tempfile.NamedTemporaryFile(suffix=".cubin") as cf:
        cf.write(comp_dq.asm["cubin"])
        cf.flush()
        res_dq = subprocess.check_output(["cuobjdump", "-res-usage", cf.name], text=True)
        sass_dq = subprocess.check_output(["cuobjdump", "-sass", cf.name], text=True)
    m_stk_dq = re.search(r"STACK:(\d+)", res_dq)
    assert m_stk_dq is not None and int(m_stk_dq.group(1)) == 0, f"dq_64x64 stack spill: {res_dq}"
    assert len(re.findall(r"\bSTL\b", sass_dq)) == 0 and len(re.findall(r"\bLDL\b", sass_dq)) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
