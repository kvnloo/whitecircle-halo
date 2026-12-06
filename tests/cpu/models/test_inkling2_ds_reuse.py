"""CPU verification for opt-in ring-composed Inkling-2 attention ``dS``-reuse (``HALO_INKLING2_REUSE_DS``).

Runs fresh-process ``TRITON_INTERPRET=1`` exact bitwise (``0.0``) parity checks across GQA, sinks, document resets,
invalid/padded interior+tail keys, partial tiles, ``S <= E`` full + ``S > E`` sliding (wrap-around alias safety),
poisoned ``+77.5`` reused ring bias buffers, partial ``requires_grad`` combos, scope/default guards, and offline
``sm_120`` ``cuobjdump`` vectorization & zero-spill audits (``STG.E.128``, ``LDGSTS.E.BYPASS.128``, ``STACK:0``).
"""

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
    DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG,
    _inkling2_attn_bwd_dkdv_kernel,
    _inkling2_attn_bwd_dq_from_ds_kernel,
    _resolve_sm120_dq_from_ds_cfg,
    _reuse_ds_enabled,
    resolve_ring_bias_mode,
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


def test_ds_reuse_auto_default_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """``HALO_INKLING2_REUSE_DS`` defaults to ``auto`` (active whenever ring layout + ``WINDOW_FITS_EXTENT``
    are active, automatically off below ``2048`` tokens under default ``HALO_INKLING2_RING_BIAS="auto"``)."""
    monkeypatch.delenv("HALO_INKLING2_REUSE_DS", raising=False)
    monkeypatch.delenv("HALO_INKLING2_RING_BIAS", raising=False)
    assert _reuse_ds_enabled() is True
    # Under the default RING_BIAS="auto", fewer than 2048 tokens keep the linear-bias path; from 2048 it uses ring + dS reuse.
    assert resolve_ring_bias_mode(1024, 1024, 64) == "off"
    assert resolve_ring_bias_mode(2048, 1024, 64) == "slot"
    assert resolve_ring_bias_mode(8192, 1024, 64) == "slot"

    for off_val in ("0", "false", "off", "no", "none"):
        monkeypatch.setenv("HALO_INKLING2_REUSE_DS", off_val)
        assert _reuse_ds_enabled() is False

    for on_val in ("auto", "1", "true", "on", "yes"):
        monkeypatch.setenv("HALO_INKLING2_REUSE_DS", on_val)
        assert _reuse_ds_enabled() is True


def test_ring_ds_reuse_triton_interpret_bitwise_parity_and_poison_immunity() -> None:
    """Fresh-process ``TRITON_INTERPRET=1`` parity on ring layout across GQA, sinks, doc resets, padded keys,
    partial tiles, ``S <= E`` full + ``S > E`` sliding wrap-around, and poisoned ``+77.5`` reused ring buffers."""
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
            # (name, B, H, H_KV, S, D, E, window, packed, padded, dkdv_bn, dq_ds_bm, dq_ds_bn)
            ("ring_full_s_le_e_partial_pad",  2, 6, 2, 37, 32, 64, None, True, True, 32, 32, 32),
            ("ring_full_s_eq_e_gqa4_64bn",    2, 4, 1, 64, 32, 64, None, True, True, 32, 32, 64),
            ("ring_sliding_s_gt_e_wrap_pad",  2, 6, 2, 75, 32, 32, 32,   True, True, 32, 32, 32),
            ("ring_sliding_s_gt_e_64bn",      2, 6, 2, 96, 32, 64, 64,   True, True, 32, 32, 64),
            ("ring_sliding_s_le_e_nopad",     2, 6, 2, 48, 32, 64, 24,   True, False, 32, 64, 32),
            ("ring_small_grid_bn16_full_pad", 1, 6, 2, 53, 32, 64, None, True, True, 16, 32, 64),
        ]

        for mode in ("dyadic_exact", "continuous"):
            for idx, (name, B, H, H_KV, S, D, E, window, packed, padded, dkdv_bn, dq_ds_bm, dq_ds_bn) in enumerate(cases):
                torch.manual_seed(7100 + idx)
                gqa = H // H_KV
                d_rel = 16
                scaling = 1.0 / math.sqrt(D)
                window_fits_extent = (window is not None and window <= E) or (E >= S)
                assert window_fits_extent, f"{name} must satisfy WINDOW_FITS_EXTENT"

                dtype = torch.float16
                def _make(shape, scale):
                    t = torch.randn(shape) * scale
                    if mode == "dyadic_exact":
                        t = torch.round(t * 4.0) / 4.0
                    return t.to(dtype)

                q = _make((B, H, S, D), 0.45)
                k = _make((B, H_KV, S, D), 0.45)
                v = _make((B, H_KV, S, D), 0.45)
                rel = _make((B, S, H, d_rel), 0.35)
                proj = _make((d_rel, E), 0.25)
                sinks = _make((B, H, S), 0.25)
                grad_out = _make((B, S, H, D), 0.45)

                if packed:
                    rows = []
                    for bi in range(B):
                        c1 = S // 3 + (bi * 5) % max(1, S // 6)
                        c2 = (2 * S) // 3 - (bi * 3) % max(1, S // 6)
                        rows.append(torch.cat([
                            torch.arange(c1, dtype=torch.int32),
                            torch.arange(c2 - c1, dtype=torch.int32),
                            torch.arange(S - c2, dtype=torch.int32),
                        ]))
                    pos = torch.stack(rows, dim=0)
                else:
                    pos = torch.arange(S, dtype=torch.int32).unsqueeze(0).expand(B, S).contiguous()

                attn_mask = None
                if padded:
                    attn_mask = torch.ones((B, S), dtype=torch.int64)
                    for bi in range(B):
                        attn_mask[bi, -7 - bi:] = 0
                        attn_mask[bi, 5 + bi * 3] = 0
                        attn_mask[bi, S // 2] = 0

                first_k, last_q = compute_key_query_bounds(pos, window, B, S)
                valid = get_valid_mask(attn_mask)
                has_valid = valid is not None
                valid_buf = valid if has_valid else first_k

                # Forward pass with poisoned +77.5 ring bias buffer
                bias_fwd_bsh = torch.full((B, S, H, E), 77.5, dtype=dtype)
                _launch_causal_panel_bias_prod(rel, proj, bias_fwd_bsh, first_k, ring_mode="slot")
                bias_fwd = bias_fwd_bsh.transpose(1, 2)

                out = torch.empty((B, S, H, D), dtype=dtype)
                lse = torch.empty((B, H, S), dtype=torch.float32)
                _inkling2_attn_fwd_kernel[(triton.cdiv(S, 32), B * H)](
                    q, k, v, bias_fwd, sinks, out, lse, first_k, valid_buf,
                    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                    bias_fwd.stride(0), bias_fwd.stride(1), bias_fwd.stride(2), bias_fwd.stride(3),
                    sinks.stride(0), sinks.stride(1), sinks.stride(2),
                    out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                    lse.stride(0), lse.stride(1), lse.stride(2),
                    first_k.stride(0), first_k.stride(1), valid_buf.stride(0), valid_buf.stride(1),
                    S, E, scaling,
                    H=H, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
                    WINDOW_FITS_EXTENT=window_fits_extent, BIAS_CONTIG_E=True,
                    BLOCK_M=32, BLOCK_N=32, RING_BIAS=True,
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

                # ---- Ring baseline backward (poisoned +77.5 ring bias buffer) ----
                bias_ref_bsh = bias_fwd_bsh.clone()
                bias_ref = bias_ref_bsh.transpose(1, 2)
                dk_ref = torch.empty_like(k)
                dv_ref = torch.empty_like(v)
                dq_ref = torch.empty_like(q)
                dr_ref = torch.empty_like(rel)

                _inkling2_attn_bwd_dkdv_kernel[(triton.cdiv(S, dkdv_bn), B * H_KV)](
                    q, k, v, bias_ref, grad_out, lse, delta, dk_ref, dv_ref, first_k, last_q, valid_buf,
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
                    valid_buf.stride(0), valid_buf.stride(1),
                    S, E, scaling,
                    H_KV=H_KV, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
                    WINDOW_FITS_EXTENT=window_fits_extent, BIAS_CONTIG_E=True,
                    BLOCK_M=32, BLOCK_N=dkdv_bn, RING_BIAS=True, WRITE_DS=False,
                )
                _inkling2_attn_bwd_dq_kernel[(triton.cdiv(S, 32), B * H)](
                    q, k, v, bias_ref, grad_out, lse, delta, dq_ref, bias_ref, first_k, valid_buf,
                    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                    bias_ref.stride(0), bias_ref.stride(1), bias_ref.stride(2), bias_ref.stride(3),
                    grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                    lse.stride(0), lse.stride(1), lse.stride(2),
                    delta.stride(0), delta.stride(1), delta.stride(2),
                    dq_ref.stride(0), dq_ref.stride(1), dq_ref.stride(2), dq_ref.stride(3),
                    bias_ref.stride(0), bias_ref.stride(1), bias_ref.stride(2), bias_ref.stride(3),
                    first_k.stride(0), first_k.stride(1), valid_buf.stride(0), valid_buf.stride(1),
                    S, E, scaling,
                    H=H, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
                    WINDOW_FITS_EXTENT=window_fits_extent, WRITE_DBIAS=True, BIAS_CONTIG_E=True,
                    BLOCK_M=32, BLOCK_N=32, INPLACE_ZERO_MASKED=True, RING_BIAS=True,
                )
                _launch_causal_panel_dr_contract(bias_ref_bsh, proj, dr_ref, first_k, ring_mode="slot")

                # ---- Ring + dS-reuse backward (poisoned +77.5 ring bias buffer) ----
                bias_new_bsh = bias_fwd_bsh.clone()
                bias_new = bias_new_bsh.transpose(1, 2)
                dk_new = torch.empty_like(k)
                dv_new = torch.empty_like(v)
                dq_new = torch.empty_like(q)
                dr_new = torch.empty_like(rel)

                _inkling2_attn_bwd_dkdv_kernel[(triton.cdiv(S, dkdv_bn), B * H_KV)](
                    q, k, v, bias_new, grad_out, lse, delta, dk_new, dv_new, first_k, last_q, valid_buf,
                    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                    bias_new.stride(0), bias_new.stride(1), bias_new.stride(2), bias_new.stride(3),
                    grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                    lse.stride(0), lse.stride(1), lse.stride(2),
                    delta.stride(0), delta.stride(1), delta.stride(2),
                    dk_new.stride(0), dk_new.stride(1), dk_new.stride(2), dk_new.stride(3),
                    dv_new.stride(0), dv_new.stride(1), dv_new.stride(2), dv_new.stride(3),
                    first_k.stride(0), first_k.stride(1), last_q.stride(0), last_q.stride(1),
                    valid_buf.stride(0), valid_buf.stride(1),
                    S, E, scaling,
                    H_KV=H_KV, GQA_GROUPS=gqa, HEAD_DIM=D, HAS_VALID_MASK=has_valid,
                    WINDOW_FITS_EXTENT=window_fits_extent, BIAS_CONTIG_E=True,
                    BLOCK_M=32, BLOCK_N=dkdv_bn, RING_BIAS=True, WRITE_DS=True,
                )
                _inkling2_attn_bwd_dq_from_ds_kernel[(triton.cdiv(S, dq_ds_bm), B * H)](
                    bias_new, k, dq_new, first_k,
                    bias_new.stride(0), bias_new.stride(1), bias_new.stride(2), bias_new.stride(3),
                    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                    dq_new.stride(0), dq_new.stride(1), dq_new.stride(2), dq_new.stride(3),
                    first_k.stride(0), first_k.stride(1),
                    S, E, scaling,
                    H=H, GQA_GROUPS=gqa, HEAD_DIM=D,
                    BLOCK_M=dq_ds_bm, BLOCK_N=dq_ds_bn,
                )
                _launch_causal_panel_dr_contract(bias_new_bsh, proj, dr_new, first_k, ring_mode="slot")

                # 1) Check EVERY dR-readable ring slot (slot = k & (E - 1) for first_k[b, q] <= k <= q)!
                q_idx = torch.arange(S, dtype=torch.int32).view(1, S, 1)
                slot_idx = torch.arange(E, dtype=torch.int32).view(1, 1, E)
                d_slot = (q_idx - slot_idx) & (E - 1)
                max_d = (q_idx - first_k.unsqueeze(-1)).clamp(max=E - 1)
                dr_readable = (d_slot <= max_d).unsqueeze(2).expand(B, S, H, E)

                ds_ref_read = bias_ref_bsh[dr_readable]
                ds_new_read = bias_new_bsh[dr_readable]
                ds_diff = (ds_new_read.float() - ds_ref_read.float()).abs().max().item()
                if mode == "dyadic_exact":
                    assert torch.equal(ds_new_read, ds_ref_read), f"{mode}/{name}: dS mismatch max_abs={ds_diff}"
                else:
                    assert ds_diff <= 1e-4, f"{mode}/{name}: dS max_abs={ds_diff}"

                # Explicitly verify invalid/padded keys inside [first_k[b, q], q] are exact 0.0 (zero stale poison!)
                if has_valid:
                    for bi in range(B):
                        for qi in range(S):
                            fk_i = int(first_k[bi, qi].item())
                            for ki in range(fk_i, qi + 1):
                                if int(valid[bi, ki].item()) == 0:
                                    si = ki & (E - 1)
                                    vals = bias_new_bsh[bi, qi, :, si]
                                    assert torch.all(vals == 0.0), (
                                        f"{mode}/{name}: stale value at b={bi},q={qi},k={ki},slot={si}: {vals}"
                                    )

                # 2) Strict bitwise 0.0 parity on dK, dV always; 0.0 on dQ/dR for dyadic_exact and <=1e-4 for continuous!
                assert torch.equal(dk_new, dk_ref), f"{mode}/{name}: dK not bitwise equal!"
                assert torch.equal(dv_new, dv_ref), f"{mode}/{name}: dV not bitwise equal!"
                for tname, got, ref in (("dQ", dq_new, dq_ref), ("dR", dr_new, dr_ref)):
                    max_abs = (got.float() - ref.float()).abs().max().item()
                    if mode == "dyadic_exact":
                        assert torch.equal(got, ref), f"{mode}/{name}: {tname} not bitwise equal! max_abs={max_abs}"
                    else:
                        assert max_abs <= 1e-4, f"{mode}/{name}: {tname} max_abs={max_abs}"
    """)


def test_ring_ds_reuse_autograd_dispatch_scope_and_partial_grads() -> None:
    """Verify ``_Inkling2RelativeTritonFactoredFn`` autograd parity with ``HALO_INKLING2_REUSE_DS=on`` vs ``off``
    under ``HALO_INKLING2_RING_BIAS=slot``, partial ``requires_grad`` combos, ``RING_BIAS=off`` fallback,
    and ``S > E`` full-attention fallback."""
    _run_triton_interpret("""
        import math
        import os
        import torch
        from halo.models.attention.inkling2_relative_triton import inkling2_relative_triton_factored_attention

        def _run_autograd(ring_flag: str, reuse_flag: str, *, S: int, E: int, window, req_q: bool, req_k: bool, req_v: bool, req_r: bool, dyadic: bool):
            os.environ["HALO_INKLING2_RING_BIAS"] = ring_flag
            os.environ["HALO_INKLING2_REUSE_DS"] = reuse_flag
            os.environ["HALO_INKLING2_FACTORED_RECOMPUTE_BWD"] = "1"
            torch.manual_seed(9101 + S + E)
            B, H, H_KV, D, D_REL = 2, 6, 2, 32, 16
            dtype = torch.float16
            def _mk(shape, scale):
                t = torch.randn(shape) * scale
                if dyadic:
                    t = torch.round(t * 4.0) / 4.0
                return t.to(dtype)

            q = _mk((B, H, S, D), 0.4).detach().requires_grad_(req_q)
            k = _mk((B, H_KV, S, D), 0.4).detach().requires_grad_(req_k)
            v = _mk((B, H_KV, S, D), 0.4).detach().requires_grad_(req_v)
            r = _mk((B, S, H, D_REL), 0.3).detach().requires_grad_(req_r)
            p = _mk((D_REL, E), 0.2)
            sinks = _mk((B, H, S, 1), 0.2).detach().requires_grad_(True)
            pos = torch.stack([
                torch.cat([torch.arange(S // 2, dtype=torch.int32), torch.arange(S - S // 2, dtype=torch.int32)]),
                torch.arange(S, dtype=torch.int32),
            ], dim=0)
            mask = torch.ones((B, S), dtype=torch.int64)
            mask[0, -4:] = 0
            mask[1, 3] = 0
            go = _mk((B, S, H, D), 0.4)

            out = inkling2_relative_triton_factored_attention(
                q, k, v, r, p, sinks, 1.0 / math.sqrt(D),
                sliding_window=window, attention_mask=mask, position_ids=pos,
            )
            out.backward(go)
            return out.detach(), q.grad, k.grad, v.grad, r.grad, sinks.grad

        combos = [
            # Ring full S <= E, all grads
            ("slot", 37, 64, None, True, True, True, True),
            # Ring sliding S > E (wrap-around), all grads
            ("slot", 75, 32, 32, True, True, True, True),
            # Partial: needs_dq=False, needs_dr=True (bwd_dkdv writes ring dS, skips dq_from_ds, runs dR!)
            ("slot", 37, 64, None, False, True, True, True),
            # Partial: needs_dq=True, needs_dr=False
            ("slot", 37, 64, None, True, True, True, False),
            # Partial: needs_dk=False, needs_dv=False (must NOT run bwd_dkdv; falls back to ring bwd_dq!)
            ("slot", 37, 64, None, True, False, False, True),
            # Ring full S > E (WINDOW_FITS_EXTENT=False): must fall back cleanly to ring bwd_dq!
            ("slot", 48, 32, None, True, True, True, True),
            # Baseline RING_BIAS=off: REUSE_DS must NOT activate on diagonal layout (falls back cleanly)!
            ("off",  37, 64, None, True, True, True, True),
        ]
        for dyadic in (True, False):
            for ring_flag, S, E, window, rq, rk, rv, rr in combos:
                ref = _run_autograd(ring_flag, "off", S=S, E=E, window=window, req_q=rq, req_k=rk, req_v=rv, req_r=rr, dyadic=dyadic)
                got = _run_autograd(ring_flag, "on",  S=S, E=E, window=window, req_q=rq, req_k=rk, req_v=rv, req_r=rr, dyadic=dyadic)
                for name, g, r in zip(("out", "dq", "dk", "dv", "dr", "dsinks"), got, ref, strict=True):
                    if r is None:
                        assert g is None, f"combo {(ring_flag, S, E, window, rq, rk, rv, rr)} {name} expected None"
                    else:
                        assert g is not None
                        max_abs = (g.float() - r.float()).abs().max().item()
                        exact_case = (
                            dyadic
                            or ring_flag == "off"
                            or name in ("out", "dk", "dv", "dsinks")
                            or (window is None and S > E)
                            or (not rk and not rv)
                        )
                        if exact_case:
                            assert torch.equal(g, r), (
                                f"dyadic={dyadic} combo {(ring_flag, S, E, window, rq, rk, rv, rr)} {name} mismatch: max_abs={max_abs}"
                            )
                        else:
                            assert max_abs <= 1e-4, (
                                f"dyadic={dyadic} combo {(ring_flag, S, E, window, rq, rk, rv, rr)} {name} max_abs={max_abs}"
                            )
    """)


def test_ring_ds_reuse_sm120_cuobjdump_vectorized_zero_spill() -> None:
    """Offline ``sm_120`` ``cuobjdump`` audit: ``STACK:0 LOCAL:0 STL:0 LDL:0``, coalesced ``STG.E.128``/``LDG.E.128``
    (zero ``LDG.E.U16``) on ring ``bwd_dkdv (WRITE_DS=True)``, and 100% ``LDGSTS.E.BYPASS.128`` + ``STG.E.128``
    (``LDG.E.U16=0, STG.E.U16=0``) on ``_inkling2_attn_bwd_dq_from_ds_kernel``."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not available")

    target = GPUTarget("cuda", 120, 64)

    def _audit(fn, sig, consts, attrs, nw, ns, mr=None):
        src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
        opts = {"num_warps": nw, "num_stages": ns}
        if mr is not None:
            opts["maxnreg"] = mr
        compiled = triton.compile(src, target=target, options=opts)
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(compiled.asm["cubin"])
            path = f.name
        try:
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", path], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", path], text=True)
        finally:
            os.unlink(path)
        stk = int(re.search(r"STACK:(\d+)", res).group(1))
        loc = int(re.search(r"LOCAL:(\d+)", res).group(1))
        stl = len(re.findall(r"\bSTL\b", sass))
        ldl = len(re.findall(r"\bLDL\b", sass))
        assert stk == 0 and loc == 0 and stl == 0 and ldl == 0, (
            f"Spill detected in {fn.__name__} ({consts}): STACK={stk} LOCAL={loc} STL={stl} LDL={ldl}"
        )
        return {
            "ldgsts": len(re.findall(r"\bLDGSTS\b", sass)),
            "stg128": len(re.findall(r"STG\.E\.128", sass)),
            "stg16": len(re.findall(r"STG\.E\.U16", sass)),
            "ldg128": len(re.findall(r"LDG\.E\.128", sass)),
            "ldg16": len(re.findall(r"LDG\.E\.U16", sass)),
        }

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
        "stride_qd": "constexpr",
        "stride_kb": "i32",
        "stride_kh": "i32",
        "stride_kn": "i32",
        "stride_kd": "constexpr",
        "stride_vb": "i32",
        "stride_vh": "i32",
        "stride_vn": "i32",
        "stride_vd": "constexpr",
        "stride_bb": "i32",
        "stride_bh": "i32",
        "stride_bm": "i32",
        "stride_be": "constexpr",
        "stride_dob": "i32",
        "stride_dom": "i32",
        "stride_doh": "i32",
        "stride_dod": "constexpr",
        "stride_lb": "i32",
        "stride_lh": "i32",
        "stride_lm": "constexpr",
        "stride_delb": "i32",
        "stride_delh": "i32",
        "stride_delm": "constexpr",
        "stride_dkb": "i32",
        "stride_dkh": "i32",
        "stride_dkn": "i32",
        "stride_dkd": "constexpr",
        "stride_dvb": "i32",
        "stride_dvh": "i32",
        "stride_dvn": "i32",
        "stride_dvd": "constexpr",
        "stride_fb": "i32",
        "stride_fm": "constexpr",
        "stride_lqb": "i32",
        "stride_lqn": "constexpr",
        "stride_mb": "i32",
        "stride_mn": "constexpr",
        "S": "i32",
        "EXTENT": "i32",
        "SM_SCALE": "fp32",
    }
    dkdv_base = {
        "stride_qd": 1,
        "stride_kd": 1,
        "stride_vd": 1,
        "stride_be": 1,
        "stride_dod": 1,
        "stride_lm": 1,
        "stride_delm": 1,
        "stride_dkd": 1,
        "stride_dvd": 1,
        "stride_fm": 1,
        "stride_lqn": 1,
        "stride_mn": 1,
        "H_KV": 8,
        "GQA_GROUPS": 3,
        "HEAD_DIM": 128,
        "WINDOW_FITS_EXTENT": True,
        "BIAS_CONTIG_E": True,
        "RING_BIAS": True,
        "WRITE_DS": True,
    }
    dkdv_div = list(range(12)) + [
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
    dkdv_attrs = {(i,): [["tt.divisibility", 16]] for i in dkdv_div}

    for cfg, mr in ((DEFAULT_SM120_BWD_DKDV_CFG, None), (DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG, 168)):
        bm, bn, nw, ns = cfg
        for has_valid in (False, True):
            stats = _audit(
                _inkling2_attn_bwd_dkdv_kernel,
                dkdv_sig,
                {**dkdv_base, "BLOCK_M": bm, "BLOCK_N": bn, "HAS_VALID_MASK": has_valid},
                dkdv_attrs,
                nw,
                ns,
                mr,
            )
            assert stats["ldg128"] > 0 and stats["ldg16"] == 0, f"Expected pure LDG.E.128 on ring Bias: {stats}"
            if bn == 32:
                assert stats["stg128"] >= 9, f"Expected interior STG.E.128 for dS in 32x32 dkdv: {stats}"

    dq_sig = {
        "dS": "*bf16",
        "K": "*bf16",
        "dQ": "*bf16",
        "FirstK": "*i32",
        "stride_dsb": "i32",
        "stride_dsh": "i32",
        "stride_dsm": "i32",
        "stride_dse": "constexpr",
        "stride_kb": "i32",
        "stride_kh": "i32",
        "stride_kn": "i32",
        "stride_kd": "constexpr",
        "stride_dqb": "i32",
        "stride_dqh": "i32",
        "stride_dqm": "i32",
        "stride_dqd": "constexpr",
        "stride_fb": "i32",
        "stride_fm": "constexpr",
        "S": "i32",
        "EXTENT": "i32",
        "SM_SCALE": "fp32",
    }
    dq_base = {
        "stride_dse": 1,
        "stride_kd": 1,
        "stride_dqd": 1,
        "stride_fm": 1,
        "H": 24,
        "GQA_GROUPS": 3,
    }
    dq_attrs = {(i,): [["tt.divisibility", 16]] for i in [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 18, 19]}

    for d in (64, 128, 256):
        bm, bn, nw, ns = _resolve_sm120_dq_from_ds_cfg(d, 1024)
        stats = _audit(
            _inkling2_attn_bwd_dq_from_ds_kernel,
            dq_sig,
            {**dq_base, "HEAD_DIM": d, "BLOCK_M": bm, "BLOCK_N": bn},
            dq_attrs,
            nw,
            ns,
        )
        assert stats["ldgsts"] > 0 and stats["stg128"] > 0 and stats["stg16"] == 0 and stats["ldg16"] == 0, (
            f"Expected 100% vectorized LDGSTS/STG128 (zero scalar 16-bit) on D={d} ring dq_from_ds: {stats}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
