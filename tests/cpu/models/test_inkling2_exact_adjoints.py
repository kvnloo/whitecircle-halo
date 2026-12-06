"""Exact reverse-dataflow & adjoint-graph CPU verification for Inkling-2 (Theorems 1, 2, 3).

Runs every Triton kernel under ``TRITON_INTERPRET=1`` in a clean subprocess against exact PyTorch autograd
in FP64 (``< 1e-12``) and BF16, verifies saved-tensor memory collapse, and checks ``sm_120`` register spills."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.models.families import inkling2_exact_adjoints as ea


def _run_triton_interpret(script: str) -> None:
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_theorem_2a_zero_save_short_conv_fp64_and_bf16():
    """Frozen ShortConvolution VJP matches exact PyTorch autograd (with seq_idx & conv_mask) and saves 0 bytes of x."""
    _run_triton_interpret("""
        import math
        import torch
        from halo.models.families.inkling2_exact_adjoints import apply_frozen_short_conv

        torch.manual_seed(101)
        B, S, H, K = 2, 37, 48, 4
        seq_idx = torch.tensor(
            [
                [0] * 10 + [1] * 15 + [2] * 12,
                [0] * 18 + [1] * 19,
            ],
            dtype=torch.int32,
        )
        conv_mask = torch.ones((B, S), dtype=torch.int64)
        conv_mask[0, [0, 9, 10, 24, 36]] = 0
        conv_mask[1, [3, 17, 18, 30]] = 0

        for use_seq in (False, True):
            for use_mask in (False, True):
                for dtype, tol, l2_tol in ((torch.float64, 1e-12, 1e-12), (torch.bfloat16, 1e-2, 6e-3)):
                    x_ref = torch.randn(B, S, H, dtype=dtype, requires_grad=True)
                    w = (torch.randn(H, 1, K, dtype=dtype) * 0.3).detach()
                    dy = torch.randn(B, S, H, dtype=dtype)

                    # Reference exact PyTorch forward
                    x_f = x_ref.float() if dtype != torch.float64 else x_ref
                    w_f = w.squeeze(1).float() if dtype != torch.float64 else w.squeeze(1)
                    xm = x_f * (conv_mask != 0).unsqueeze(-1).to(x_f.dtype) if use_mask else x_f
                    y_ref = x_f.clone()
                    for lag in range(K):
                        for b in range(B):
                            for t in range(S):
                                src = t - lag
                                if src >= 0 and (not use_seq or seq_idx[b, src] == seq_idx[b, t]):
                                    y_ref[b, t] = y_ref[b, t] + w_f[:, K - 1 - lag] * xm[b, src]
                    y_ref = (y_ref / math.sqrt(K + 1)).to(dtype)
                    (y_ref.float() * dy.float()).sum().backward()
                    dx_ref = x_ref.grad.detach()

                    # Theorem 2A zero-save kernel + saved-tensor check
                    x_fast = x_ref.detach().clone().requires_grad_(True)
                    saved_ptrs = []
                    def pack_hook(t):
                        saved_ptrs.append((t.data_ptr(), t.numel()))
                        return t
                    with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
                        y_fast = apply_frozen_short_conv(
                            x_fast,
                            w,
                            seq_idx=seq_idx if use_seq else None,
                            conv_mask=conv_mask if use_mask else None,
                        )
                    assert x_fast.data_ptr() not in [p for p, _ in saved_ptrs], "x must NEVER be saved!"
                    (y_fast.float() * dy.float()).sum().backward()

                    fwd_err = (y_fast.float() - y_ref.float()).abs().max().item() / max(y_ref.float().abs().max().item(), 1e-12)
                    bwd_err = (x_fast.grad.float() - dx_ref.float()).abs().max().item() / max(dx_ref.float().abs().max().item(), 1e-12)
                    fwd_l2 = (y_fast.float() - y_ref.float()).norm().item() / max(y_ref.float().norm().item(), 1e-12)
                    bwd_l2 = (x_fast.grad.float() - dx_ref.float()).norm().item() / max(dx_ref.float().norm().item(), 1e-12)
                    assert fwd_err < tol and fwd_l2 < l2_tol, f"fwd_err={fwd_err}, l2={fwd_l2} (seq={use_seq}, mask={use_mask}, dt={dtype})"
                    assert bwd_err < tol and bwd_l2 < l2_tol, f"bwd_err={bwd_err}, l2={bwd_l2} (seq={use_seq}, mask={use_mask}, dt={dtype})"
    """)


def test_theorem_2b_output_reused_l2_clip_and_rms_norm():
    """Output-reused L2Clip, ScaledL2Clip, LogScaledL2Clip, and UnweightedRMSNorm match autograd and never save x."""
    _run_triton_interpret("""
        import torch
        from halo.models.families.inkling2_exact_adjoints import (
            apply_output_reused_l2_clip,
            apply_output_reused_unweighted_rms_norm,
        )

        torch.manual_seed(102)
        B, S, H_heads, D = 2, 16, 4, 32
        tau = 8.0
        eps = 1e-6
        pos_ids = torch.cat([
            torch.linspace(0, 32768, S).long().unsqueeze(0),
            torch.linspace(4096, 16384, S).long().unsqueeze(0),
        ], dim=0)
        log_alpha = 0.1
        log_n_floor = 8192.0

        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5), (torch.bfloat16, 1e-2)):
            # 1) LogScaledL2Clip (both clipped & unclipped rows)
            x_ref = (torch.randn(B, S, H_heads, D, dtype=torch.float64) * 2.5).to(dtype).detach().requires_grad_(True)
            scale = (torch.ones(H_heads, D, dtype=torch.float64) + 0.2 * torch.randn(H_heads, D)).to(dtype)
            dout = torch.randn(B, S, H_heads, D, dtype=dtype)

            acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
            y_f = x_ref.to(acc_dt) * scale.to(acc_dt)
            norm = torch.linalg.vector_norm(y_f, dim=-1, keepdim=True)
            gamma = (tau / (norm + eps)).clamp(max=1.0)
            lm = 1.0 + log_alpha * torch.log(((pos_ids + 1).to(acc_dt) / log_n_floor).clamp(min=1.0))
            z_ref = (y_f * gamma * lm[..., None, None]).to(dtype)
            (z_ref.to(acc_dt) * dout.to(acc_dt)).sum().backward()
            dx_ref = x_ref.grad.detach()

            x_fast = x_ref.detach().clone().requires_grad_(True)
            saved_ptrs = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_ptrs.append(t.data_ptr()), t)[1], lambda t: t):
                z_fast = apply_output_reused_l2_clip(x_fast, scale, tau, pos_ids, log_alpha, log_n_floor)
            assert x_fast.data_ptr() not in saved_ptrs, "pre-clip x must NOT be saved"
            assert z_fast.data_ptr() in saved_ptrs, "must reuse output z storage"
            (z_fast.to(acc_dt) * dout.to(acc_dt)).sum().backward()

            fwd_err = (z_fast.float() - z_ref.float()).abs().max().item() / max(z_ref.float().abs().max().item(), 1e-12)
            bwd_err = (x_fast.grad.float() - dx_ref.float()).abs().max().item() / max(dx_ref.float().abs().max().item(), 1e-12)
            assert fwd_err < tol, f"LogScaledL2Clip fwd_err={fwd_err} dt={dtype}"
            assert bwd_err < tol, f"LogScaledL2Clip bwd_err={bwd_err} dt={dtype}"

            # 2) ScaledL2Clip (no log_scale) and bare L2Clip (no scale)
            for use_scale in (True, False):
                x2_ref = (torch.randn(B, S, H_heads, D, dtype=torch.float64) * 2.5).to(dtype).detach().requires_grad_(True)
                y2_f = x2_ref.to(acc_dt) * scale.to(acc_dt) if use_scale else x2_ref.to(acc_dt)
                n2 = torch.linalg.vector_norm(y2_f, dim=-1, keepdim=True)
                z2_ref = (y2_f * (tau / (n2 + eps)).clamp(max=1.0)).to(dtype)
                (z2_ref.to(acc_dt) * dout.to(acc_dt)).sum().backward()
                x2_fast = x2_ref.detach().clone().requires_grad_(True)
                z2_fast = apply_output_reused_l2_clip(x2_fast, scale if use_scale else None, tau)
                (z2_fast.to(acc_dt) * dout.to(acc_dt)).sum().backward()
                e2 = (x2_fast.grad.float() - x2_ref.grad.float()).abs().max().item() / max(x2_ref.grad.float().abs().max().item(), 1e-12)
                assert e2 < tol, f"L2Clip(scale={use_scale}) bwd_err={e2} dt={dtype}"

            # 3) UnweightedRMSNorm (both single-tile D=32 and multi-tile D=1280)
            for d_rms in (32, 1280):
                xr_ref = torch.randn(4, d_rms, dtype=dtype, requires_grad=True)
                dr = torch.randn(4, d_rms, dtype=dtype)
                xf = xr_ref.to(acc_dt)
                zr_ref = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(dtype)
                (zr_ref.to(acc_dt) * dr.to(acc_dt)).sum().backward()
                xr_fast = xr_ref.detach().clone().requires_grad_(True)
                saved_rms = []
                with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_rms.append(t.data_ptr()), t)[1], lambda t: t):
                    zr_fast = apply_output_reused_unweighted_rms_norm(xr_fast, eps)
                assert xr_fast.data_ptr() not in saved_rms, "pre-norm x must NOT be saved"
                assert zr_fast.data_ptr() in saved_rms, "must reuse output z storage"
                (zr_fast.to(acc_dt) * dr.to(acc_dt)).sum().backward()
                er = (xr_fast.grad.float() - xr_ref.grad.float()).abs().max().item() / max(xr_ref.grad.float().abs().max().item(), 1e-12)
                assert er < tol, f"UnweightedRMSNorm(D={d_rms}) bwd_err={er} dt={dtype}"
    """)


def test_theorem_2c_compact_dynamic_short_conv():
    """Rank-compact DynamicShortConvolution matches autograd (with seq_idx & conv_mask) and saves only (x, dyn_w)."""
    _run_triton_interpret("""
        import math
        import torch
        import torch.nn.functional as F
        from halo.models.families.inkling2_exact_adjoints import apply_compact_dynamic_short_conv

        torch.manual_seed(103)
        B, S, n_kv, D, K = 2, 24, 4, 16, 4
        H_kv = n_kv * D
        seq_idx = torch.tensor(
            [
                [0] * 8 + [1] * 9 + [2] * 7,
                [0] * 12 + [1] * 12,
            ],
            dtype=torch.int32,
        )
        conv_mask = torch.ones((B, S), dtype=torch.int64)
        conv_mask[0, [0, 7, 8, 23]] = 0
        conv_mask[1, [5, 11, 12]] = 0

        for use_seq in (False, True):
            for use_mask in (False, True):
                for dtype, tol, l2_tol in ((torch.float64, 1e-12, 1e-12), (torch.bfloat16, 1e-2, 6e-3)):
                    acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
                    x_ref = torch.randn(B, S, H_kv, dtype=dtype, requires_grad=True)
                    dw_ref = torch.randn(B, S, n_kv, K, dtype=acc_dt, requires_grad=True)
                    sw = (torch.randn(K, H_kv, dtype=dtype) * 0.25).detach()
                    dy = torch.randn(B, S, H_kv, dtype=dtype)

                    # Reference unfold
                    weights = sw.to(acc_dt).T.view(n_kv, D, K) + dw_ref.unsqueeze(-2)
                    res = x_ref.to(acc_dt)
                    masked = res * (conv_mask != 0).unsqueeze(-1).to(acc_dt) if use_mask else res
                    ctx = F.pad(masked.transpose(1, 2), (K - 1, 0))
                    win = ctx.unfold(-1, K, 1).flip(-1).transpose(1, 2).reshape(B, S, n_kv, D, K)
                    if use_seq:
                        ctx_seq = torch.cat([seq_idx[:, :1].expand(-1, K - 1), seq_idx], dim=1)
                        w_seq = ctx_seq.unfold(-1, K, 1).flip(-1)
                        win = win * (w_seq == seq_idx[..., None])[:, :, None, None, :]
                    y_ref = (((win * weights).sum(-1).reshape(B, S, H_kv) + res) / math.sqrt(2 * K + 1)).to(dtype)
                    (y_ref.to(acc_dt) * dy.to(acc_dt)).sum().backward()

                    x_fast = x_ref.detach().clone().requires_grad_(True)
                    dw_fast = dw_ref.detach().clone().requires_grad_(True)
                    saved_elems = []
                    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_elems.append(t.numel()), t)[1], lambda t: t):
                        y_fast = apply_compact_dynamic_short_conv(
                            x_fast,
                            dw_fast,
                            sw,
                            seq_idx=seq_idx if use_seq else None,
                            conv_mask=conv_mask if use_mask else None,
                        )
                    # Must never save the K-expanded unfolded window tensor (B*S*H_kv*K).
                    assert max(saved_elems) <= B * S * H_kv, f"Unexpected large saved tensor: {saved_elems}"
                    (y_fast.to(acc_dt) * dy.to(acc_dt)).sum().backward()

                    e_fwd = (y_fast.float() - y_ref.float()).abs().max().item() / max(y_ref.float().abs().max().item(), 1e-12)
                    e_dx = (x_fast.grad.float() - x_ref.grad.float()).abs().max().item() / max(x_ref.grad.float().abs().max().item(), 1e-12)
                    e_ddw = (dw_fast.grad.float() - dw_ref.grad.float()).abs().max().item() / max(dw_ref.grad.float().abs().max().item(), 1e-12)
                    assert e_fwd < tol, f"dyn fwd err={e_fwd}"
                    assert e_dx < tol, f"dyn dx err={e_dx}"
                    assert e_ddw < tol, f"dyn ddw err={e_ddw}"
                    e_fwd_l2 = (y_fast.float() - y_ref.float()).norm().item() / max(y_ref.float().norm().item(), 1e-12)
                    assert e_fwd_l2 < l2_tol, f"dyn fwd l2={e_fwd_l2}"
    """)


def test_theorem_3_single_pass_block_attn_res_bwd():
    """Single-pass _FusedBlockAttnRes matches exact autograd across Q in (1, 3), skip_slot0, and frozen/trainable Q."""
    _run_triton_interpret("""
        import torch
        from halo.models.families.inkling2 import _FusedBlockAttnRes

        torch.manual_seed(104)
        N, K, H = 8, 4, 64
        eps = 1e-6

        for Q in (1, 3):
            for train_q in (False, True):
                for skip_slot0 in (False, True):
                    bs0 = torch.randn(1, N, 1, H, dtype=torch.float32, requires_grad=not skip_slot0)
                    bs_rest = torch.randn(1, N, K - 1, H, dtype=torch.float32, requires_grad=True)
                    ps = torch.randn(1, N, H, dtype=torch.float32, requires_grad=True)
                    q = torch.randn(Q, H, dtype=torch.float32, requires_grad=train_q)
                    dout = torch.randn(1, N, Q, H, dtype=torch.float32)

                    # Reference
                    bs_ref = torch.cat([bs0, bs_rest], dim=-2)
                    stk = torch.cat([bs_ref, ps.unsqueeze(-2)], dim=-2).float()
                    inv_r = torch.rsqrt(stk.square().mean(dim=-1, keepdim=True) + eps)
                    nrm = stk * inv_r
                    w = (nrm @ q.float().T * (H ** -0.5)).softmax(dim=-2)
                    out_ref = w.transpose(-1, -2) @ nrm
                    (out_ref * dout).sum().backward()
                    g_bs0_ref = bs0.grad.detach().clone() if not skip_slot0 else None
                    g_bsr_ref = bs_rest.grad.detach().clone()
                    g_ps_ref = ps.grad.detach().clone()
                    g_q_ref = q.grad.detach().clone() if train_q else None

                    # Theorem 3 single-pass kernel
                    bs0_f = bs0.detach().clone().requires_grad_(not skip_slot0)
                    bsr_f = bs_rest.detach().clone().requires_grad_(True)
                    ps_f = ps.detach().clone().requires_grad_(True)
                    q_f = q.detach().clone().requires_grad_(train_q)
                    bs_f = torch.cat([bs0_f, bsr_f], dim=-2)
                    bs_f.retain_grad()
                    out_f = _FusedBlockAttnRes.apply(bs_f, ps_f, q_f, eps, skip_slot0)
                    (out_f * dout).sum().backward()

                    torch.testing.assert_close(out_f, out_ref, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(bsr_f.grad, g_bsr_ref, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(ps_f.grad, g_ps_ref, rtol=1e-5, atol=1e-5)
                    if skip_slot0:
                        assert torch.all(bs_f.grad[:, :, 0, :] == 0.0), "dead slot 0 grad must be cleanly zeroed"
                    else:
                        torch.testing.assert_close(bs0_f.grad, g_bs0_ref, rtol=1e-5, atol=1e-5)
                    if train_q:
                        torch.testing.assert_close(q_f.grad, g_q_ref, rtol=1e-5, atol=1e-5)
    """)


def test_theorem_1_simplex_message_pass_fp64_and_bf16():
    """Theorem 1 2-point simplex prep + rank-64 QKV/MLP gates match exact upstream autograd (FP64 <1e-12, BF16 <1e-2)."""
    _run_triton_interpret("""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from types import SimpleNamespace
        from halo.models.families.inkling2_simplex_msg import (
            apply_simplex_mlp_gate,
            apply_simplex_qkv_gates,
            get_simplex_pass_weights,
            prepare_simplex_messages_all,
            unpack_simplex_layer_messages,
        )

        torch.manual_seed(105)
        B, S, H, R, L_loop = 2, 10, 64, 8, 3
        eps = 1e-6

        def _make_gate(dtype):
            g = nn.Module()
            g.norm = SimpleNamespace(eps=eps)
            g.down_proj = nn.Linear(2 * H, R, bias=False, dtype=dtype)
            g.forget_gate_proj = nn.Linear(R, H, bias=False, dtype=dtype)
            g.message_gate_proj = nn.Linear(R, H, bias=False, dtype=dtype)
            for p in g.parameters():
                p.requires_grad_(False)
            return g

        for dtype, tol in ((torch.float64, 1e-12), (torch.bfloat16, 1e-2)):
            acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
            msg_res = nn.Module()
            msg_res.query = nn.Parameter(torch.randn(L_loop, 4, H, dtype=acc_dt) * 0.2, requires_grad=False)
            msg_res.norm = SimpleNamespace(eps=eps)

            loop_layers = []
            for li in range(L_loop):
                layer = nn.Module()
                layer.q_message_gate = _make_gate(dtype)
                layer.k_message_gate = _make_gate(dtype)
                layer.v_message_gate = _make_gate(dtype)
                layer.mlp_message_gate = _make_gate(dtype)
                loop_layers.append(layer)

            pack = get_simplex_pass_weights(msg_res, loop_layers)
            assert pack is not None

            for reentrant in (False, True):
                h12_ref = torch.randn(B, S, 1, H, dtype=dtype, requires_grad=True)
                h18_ref = torch.randn(B, S, H, dtype=dtype, requires_grad=True)
                # Layer 0 & 2: sliding (h_shared=True); Layer 1: full (h_shared=False)
                h_qkv_refs = [
                    torch.randn(B, S, H, dtype=acc_dt, requires_grad=True),
                    torch.randn(3, B, S, H, dtype=acc_dt, requires_grad=True),
                    torch.randn(B, S, H, dtype=acc_dt, requires_grad=True),
                ]
                h_mlp_refs = [torch.randn(B, S, H, dtype=acc_dt, requires_grad=True) for _ in range(L_loop)]
                d_qkv = [torch.randn(3, B, S, H, dtype=acc_dt) for _ in range(L_loop)]
                d_mlp = [torch.randn(B, S, H, dtype=acc_dt) for _ in range(L_loop)]

                # Reference upstream MessageAttentionResidual + MessageGate
                stk = torch.cat([h12_ref, h18_ref.unsqueeze(-2)], dim=-2).to(acc_dt)
                stk_n = stk * torch.rsqrt(stk.square().mean(dim=-1, keepdim=True) + eps)
                q_all = msg_res.query.to(acc_dt).reshape(L_loop * 4, H)
                w_all = (stk_n @ q_all.T * (H ** -0.5)).softmax(dim=-2)
                msgs_ref = (w_all.transpose(-1, -2) @ stk_n).view(B, S, L_loop, 4, H)

                def _ref_gate(g, h_in, m_in):
                    hf, mf = h_in.to(acc_dt), m_in.to(acc_dt)
                    hn = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + eps)
                    mn = mf * torch.rsqrt(mf.square().mean(dim=-1, keepdim=True) + eps)
                    gh = F.linear(torch.cat([hn, mn], dim=-1).to(dtype), g.down_proj.weight).to(dtype)
                    fg = torch.tanh(F.linear(gh, g.forget_gate_proj.weight).to(acc_dt))
                    mg = torch.tanh(F.linear(gh, g.message_gate_proj.weight).to(acc_dt))
                    return (1.0 - fg) * hf + mg * mf

                qkv_refs, mlp_refs = [], []
                loss_ref = torch.zeros((), dtype=acc_dt)
                for li in range(L_loop):
                    layer = loop_layers[li]
                    m_l = msgs_ref[:, :, li]
                    h_shared = (li != 1)
                    hq = h_qkv_refs[li]
                    oq = _ref_gate(layer.q_message_gate, hq if h_shared else hq[0], m_l[:, :, 0])
                    ok = _ref_gate(layer.k_message_gate, hq if h_shared else hq[1], m_l[:, :, 1])
                    ov = _ref_gate(layer.v_message_gate, hq if h_shared else hq[2], m_l[:, :, 2])
                    om = _ref_gate(layer.mlp_message_gate, h_mlp_refs[li], m_l[:, :, 3])
                    qkv_st = torch.stack([oq, ok, ov], dim=0)
                    qkv_refs.append(qkv_st.detach())
                    mlp_refs.append(om.detach())
                    loss_ref = loss_ref + (qkv_st * d_qkv[li]).sum() + (om * d_mlp[li]).sum()
                loss_ref.backward()

                # Theorem 1 fast path + verify NO full [B, S, L, 4, H] or [3, N, 2H] tensor is saved!
                h12_f = h12_ref.detach().clone().requires_grad_(True)
                h18_f = h18_ref.detach().clone().requires_grad_(True)
                h_qkv_f = [t.detach().clone().requires_grad_(True) for t in h_qkv_refs]
                h_mlp_f = [t.detach().clone().requires_grad_(True) for t in h_mlp_refs]

                saved_shapes = []
                def _hook(t):
                    saved_shapes.append(tuple(t.shape))
                    return t

                qkv_fasts, mlp_fasts = [], []
                with torch.autograd.graph.saved_tensors_hooks(_hook, lambda t: t):
                    slots = prepare_simplex_messages_all(h12_f, h18_f, pack, reentrant_ckpt=reentrant)
                    loss_f = torch.zeros((), dtype=acc_dt)
                    for li in range(L_loop):
                        u0, u1, alpha_l, ghm_l = unpack_simplex_layer_messages(slots[li], pack)
                        h_shared = (li != 1)
                        qkv_out = apply_simplex_qkv_gates(
                            h_qkv_f[li], u0, u1, alpha_l, ghm_l, pack.layers[li], pack.gate_eps, h_shared=h_shared
                        )
                        mlp_out = apply_simplex_mlp_gate(
                            h_mlp_f[li], u0, u1, alpha_l, ghm_l, pack.layers[li], pack.gate_eps
                        )
                        qkv_fasts.append(qkv_out.detach())
                        mlp_fasts.append(mlp_out.detach())
                        loss_f = loss_f + (qkv_out * d_qkv[li]).sum() + (mlp_out * d_mlp[li]).sum()
                loss_f.backward()

                # Verify neither all_messages [B, S, L, 4, H] nor fg_mg [3, B*S, 2H] was saved!
                for sh in saved_shapes:
                    assert sh != (3, B * S, 2 * H), f"fg_mg must NEVER be saved: {sh}"
                    assert sh != (B, S, L_loop, 4, H), f"all_messages must NEVER be saved: {sh}"

                def _rel(a, b):
                    return (a.float() - b.float()).abs().max().item() / max(b.float().abs().max().item(), 1e-12)

                assert _rel(h12_f.grad, h12_ref.grad) < tol, f"dh12 err={_rel(h12_f.grad, h12_ref.grad)} (dt={dtype}, r={reentrant})"
                assert _rel(h18_f.grad, h18_ref.grad) < tol, f"dh18 err={_rel(h18_f.grad, h18_ref.grad)} (dt={dtype}, r={reentrant})"
                for li in range(L_loop):
                    assert _rel(qkv_fasts[li], qkv_refs[li]) < tol, f"qkv_out[{li}] err={_rel(qkv_fasts[li], qkv_refs[li])}"
                    assert _rel(mlp_fasts[li], mlp_refs[li]) < tol, f"mlp_out[{li}] err={_rel(mlp_fasts[li], mlp_refs[li])}"
                    assert _rel(h_qkv_f[li].grad, h_qkv_refs[li].grad) < tol, f"dh_qkv[{li}] err"
                    assert _rel(h_mlp_f[li].grad, h_mlp_refs[li].grad) < tol, f"dh_mlp[{li}] err"
    """)


def test_theorem_1_end_to_end_tiny_inkling2_loop_lora_and_checkpointing():
    """Full 3-pass Inkling2Loop LoRA model matches upstream across uncheckpointed, non-reentrant, and reentrant ckpt."""
    _run_triton_interpret("""
        import copy
        import torch
        from peft import LoraConfig, get_peft_model
        from halo.models.families import inkling2 as ink2
        from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
        from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

        ink2.apply_inkling2_patches()
        torch.manual_seed(7)
        # TINY_INKLING2_LOOP_TEXT has 8 layers, block=2, loop=[2..6), passes=3 -> M_msg == 2!
        base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
        excite_messages(base)
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=r".*layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|o_proj)\\.linear",
        )
        model_ref = get_peft_model(base, lora_cfg).float().train()
        # Non-zero lora_B so LoRA gradients flow into both A and B from step 1
        with torch.no_grad():
            for n, p in model_ref.named_parameters():
                if "lora_B" in n:
                    p.normal_(std=0.05)

        input_ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 12), generator=torch.Generator().manual_seed(9))
        labels = input_ids.clone()

        # Reference (simplex disabled)
        ink2._simplex_allow_cpu = False
        loss_ref = model_ref(input_ids=input_ids, labels=labels, use_cache=False).loss
        loss_ref.backward()
        ref_grads = {n: p.grad.detach().clone() for n, p in model_ref.named_parameters() if p.requires_grad}

        # Theorem 1 enabled across all 3 checkpointing modes!
        ink2._simplex_allow_cpu = True
        for mode in ("unckpt", "ckpt_non_reentrant", "ckpt_reentrant"):
            m = copy.deepcopy(model_ref)
            m.zero_grad(set_to_none=True)
            if mode == "ckpt_non_reentrant":
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            elif mode == "ckpt_reentrant":
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})

            loss = m(input_ids=input_ids, labels=labels, use_cache=False).loss
            loss.backward()
            torch.testing.assert_close(loss, loss_ref, rtol=1e-4, atol=1e-5)
            for n, p in m.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, f"{mode}: missing grad for {n}"
                    torch.testing.assert_close(p.grad, ref_grads[n], rtol=1e-4, atol=1e-4)

        # Verify use_cache=True with cache=None (e.g., generate() prefill) cleanly bypasses simplex without crashing.
        m_eval = copy.deepcopy(model_ref).eval()
        with torch.no_grad():
            out_cached = m_eval(input_ids=input_ids, use_cache=True)
            assert out_cached.logits is not None and torch.isfinite(out_cached.logits).all()

        # Verify in-place weight reload invalidates _simplex_weights_cache.
        from halo.models.families.inkling2_simplex_msg import get_simplex_pass_weights
        text_m = model_ref.base_model.model.model
        loop_layers = text_m.layers[2:6]
        pack1 = get_simplex_pass_weights(text_m.message_input, loop_layers)
        assert pack1 is not None
        q1_snap = pack1.q_msg.clone()
        w1_snap = pack1.w_dm_flat.clone()
        with torch.no_grad():
            text_m.message_input.query.add_(0.25)
            loop_layers[0].q_message_gate.down_proj.weight.add_(0.1)
        pack2 = get_simplex_pass_weights(text_m.message_input, loop_layers)
        assert pack2 is not None and pack2 is not pack1
        assert not torch.equal(q1_snap, pack2.q_msg)
        assert not torch.equal(w1_snap, pack2.w_dm_flat)

        # Verify in-place position_ids mutation invalidates _document_seq_idx and _document_conv_window_mask caches.
        pos = torch.tensor([[0, 1, 2, 0, 1, 2]])
        s1 = ink2._document_seq_idx(pos, 1)
        m1 = ink2._document_conv_window_mask(pos, 4, 1)
        pos.copy_(torch.tensor([[0, 1, 2, 3, 4, 5]]))
        s2 = ink2._document_seq_idx(pos, 1)
        m2 = ink2._document_conv_window_mask(pos, 4, 1)
        assert not torch.equal(s1, s2)
        assert not torch.equal(m1, m2)
        assert (s2 == 0).all()

        ink2._simplex_allow_cpu = False
    """)


def test_strided_l2_clip_and_rms_norm_zero_copy():
    """Strided 4D packed Q/R views and transposed backward grad_out match contiguous autograd with zero copy."""
    _run_triton_interpret("""
        import torch
        from halo.models.families.inkling2_exact_adjoints import (
            _canonicalize_4d_strides,
            apply_output_reused_l2_clip,
            apply_output_reused_unweighted_rms_norm,
        )

        torch.manual_seed(201)
        B, S, H, D_q, D_r = 2, 12, 4, 32, 16
        packed_dim = H * D_q + H * D_r + 64
        tau = 6.0

        # Verify _canonicalize_4d_strides returns zero-copy view on packed slice & transposed tensor
        packed_probe = torch.randn(B, S, packed_dim)
        q_view = packed_probe[:, :, : H * D_q].view(B, S, H, D_q)
        assert not q_view.is_contiguous()
        t_q, n_q, s_q, h_q, sb_q, ss_q, sh_q = _canonicalize_4d_strides(q_view, h_heads=H, has_log=True)
        assert t_q.data_ptr() == q_view.data_ptr(), "packed q_view must NOT be copied!"
        assert (n_q, s_q, h_q, ss_q, sh_q) == (B * S * H, S, H, packed_dim, D_q)

        transposed_do = torch.randn(B, H, S, D_q).transpose(1, 2)
        assert not transposed_do.is_contiguous()
        t_do, _, _, _, _, ss_do, sh_do = _canonicalize_4d_strides(transposed_do, h_heads=H, has_log=True)
        assert t_do.data_ptr() == transposed_do.data_ptr(), "transposed grad_out must NOT be copied!"
        assert (ss_do, sh_do) == (D_q, S * D_q)

        # Test both pos <= log_n_floor (exact identity branch) and pos > log_n_floor (active log scale)
        pos_below = torch.arange(S, dtype=torch.long).unsqueeze(0).expand(B, -1).contiguous()
        pos_mixed = torch.cat([
            torch.linspace(0, 16384, S).long().unsqueeze(0),
            torch.linspace(0, 4096, S).long().unsqueeze(0),
        ], dim=0)

        for pos_ids in (pos_below, pos_mixed):
            for dtype, tol in ((torch.float64, 1e-12), (torch.bfloat16, 1e-2)):
                acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
                packed_ref = (torch.randn(B, S, packed_dim, dtype=torch.float64) * 2.0).to(dtype).detach().requires_grad_(True)
                scale_q = (torch.ones(H, D_q, dtype=torch.float64) + 0.15 * torch.randn(H, D_q)).to(dtype)
                # Transposed grad_out matching query_states = norm(q_raw).transpose(1, 2)
                dout_bhsd = torch.randn(B, H, S, D_q, dtype=dtype)

                q_ref = packed_ref[:, :, : H * D_q].view(B, S, H, D_q)
                y_f = q_ref.to(acc_dt) * scale_q.to(acc_dt)
                norm = torch.linalg.vector_norm(y_f, dim=-1, keepdim=True)
                gamma = (tau / (norm + 1e-6)).clamp(max=1.0)
                lm = 1.0 + 0.1 * torch.log(((pos_ids + 1).to(acc_dt) / 8192.0).clamp(min=1.0))
                z_ref = (y_f * gamma * lm[..., None, None]).to(dtype).transpose(1, 2)
                (z_ref.to(acc_dt) * dout_bhsd.to(acc_dt)).sum().backward()
                g_ref = packed_ref.grad.detach()

                packed_fast = packed_ref.detach().clone().requires_grad_(True)
                q_fast = packed_fast[:, :, : H * D_q].view(B, S, H, D_q)
                z_fast = apply_output_reused_l2_clip(q_fast, scale_q, tau, pos_ids, 0.1, 8192.0).transpose(1, 2)
                (z_fast.to(acc_dt) * dout_bhsd.to(acc_dt)).sum().backward()

                fwd_err = (z_fast.float() - z_ref.float()).abs().max().item() / max(z_ref.float().abs().max().item(), 1e-12)
                bwd_err = (packed_fast.grad.float() - g_ref.float()).abs().max().item() / max(g_ref.float().abs().max().item(), 1e-12)
                assert fwd_err < tol, f"strided L2Clip fwd_err={fwd_err}"
                assert bwd_err < tol, f"strided L2Clip bwd_err={bwd_err}"

                # Strided UnweightedRMSNorm (e.g. k/v transposed backward)
                u_ref = torch.randn(B, S, H, D_r, dtype=dtype, requires_grad=True)
                du_bhsd = torch.randn(B, H, S, D_r, dtype=dtype)
                uf = u_ref.to(acc_dt)
                zu_ref = (uf * torch.rsqrt(uf.square().mean(dim=-1, keepdim=True) + 1e-6)).to(dtype).transpose(1, 2)
                (zu_ref.to(acc_dt) * du_bhsd.to(acc_dt)).sum().backward()
                u_fast = u_ref.detach().clone().requires_grad_(True)
                zu_fast = apply_output_reused_unweighted_rms_norm(u_fast, 1e-6).transpose(1, 2)
                (zu_fast.to(acc_dt) * du_bhsd.to(acc_dt)).sum().backward()
                u_bwd_err = (u_fast.grad.float() - u_ref.grad.float()).abs().max().item() / max(u_ref.grad.float().abs().max().item(), 1e-12)
                assert u_bwd_err < tol, f"strided UnweightedRMSNorm bwd_err={u_bwd_err}"
    """)


def test_mixed_dtype_rms_norm_exact_parity():
    """Exact mixed-dtype RMSNorm(x_fp32, w_bf16) -> y_bf16 matches upstream across FP64, FP32, and BF16."""
    _run_triton_interpret("""
        import torch
        from halo.models.families.inkling2_exact_adjoints import apply_mixed_dtype_rms_norm

        torch.manual_seed(202)
        eps = 1e-6

        # Frozen weight guard fails loud
        w_train = torch.ones(32, dtype=torch.bfloat16, requires_grad=True)
        try:
            apply_mixed_dtype_rms_norm(torch.randn(2, 32), w_train, eps, out_dtype=torch.bfloat16)
            raise AssertionError("expected ValueError for trainable weight")
        except ValueError:
            pass

        for shape in ((3, 2, 5, 32), (2, 7, 128), (2, 3, 2304)):
            d = shape[-1]
            # 1) FP64 exactness (< 1e-12)
            x64 = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
            w64 = (torch.ones(d, dtype=torch.float64) + 0.1 * torch.randn(d, dtype=torch.float64))
            dy64 = torch.randn(*shape, dtype=torch.float64)
            y64_ref = x64 * torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + eps) * w64
            (y64_ref * dy64).sum().backward()
            x64_f = x64.detach().clone().requires_grad_(True)
            y64_f = apply_mixed_dtype_rms_norm(x64_f, w64, eps, out_dtype=torch.float64)
            (y64_f * dy64).sum().backward()
            assert (y64_f - y64_ref).abs().max().item() < 1e-12
            assert (x64_f.grad - x64.grad).abs().max().item() < 1e-12

            # 2) Mixed FP32 input + BF16 frozen weight -> BF16 output (and BF16 dY -> FP32 dX)
            x32 = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
            w16 = (torch.ones(d, dtype=torch.float32) + 0.1 * torch.randn(d)).bfloat16()
            dy16 = torch.randn(*shape, dtype=torch.bfloat16)

            y_ref = (x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + eps) * w16.float()).to(torch.bfloat16)
            (y_ref.float() * dy16.float()).sum().backward()

            x32_f = x32.detach().clone().requires_grad_(True)
            y_fast = apply_mixed_dtype_rms_norm(x32_f, w16, eps, out_dtype=torch.bfloat16)
            assert y_fast.dtype == torch.bfloat16
            (y_fast.float() * dy16.float()).sum().backward()
            assert x32_f.grad.dtype == torch.float32

            fwd_err = (y_fast.float() - y_ref.float()).abs().max().item() / max(y_ref.float().abs().max().item(), 1e-12)
            bwd_err = (x32_f.grad - x32.grad).abs().max().item() / max(x32.grad.abs().max().item(), 1e-12)
            assert fwd_err < 1e-2, f"mixed rms fwd_err={fwd_err} shape={shape}"
            assert bwd_err < 1e-4, f"mixed rms bwd_err={bwd_err} shape={shape}"
    """)


def test_frozen_short_conv_fused_residual_add_parity():
    """Fused residual-add ShortConv matches exact upstream for both post_attn (fp32) and post_mlp (bf16) with 0 saved bytes."""
    _run_triton_interpret("""
        import math
        import torch
        from halo.models.families.inkling2_exact_adjoints import apply_frozen_short_conv

        torch.manual_seed(203)
        B, S, H, K = 2, 20, 48, 4
        seq_idx = torch.tensor([[0] * 8 + [1] * 12, [0] * 20], dtype=torch.int32)

        # 1) FP64 exactness (< 1e-12)
        x64 = torch.randn(B, S, H, dtype=torch.float64, requires_grad=True)
        r64 = torch.randn(B, S, H, dtype=torch.float64, requires_grad=True)
        w64 = (torch.randn(H, 1, K, dtype=torch.float64) * 0.3).detach()
        dy64 = torch.randn(B, S, H, dtype=torch.float64)
        conv64_ref = apply_frozen_short_conv(x64, w64, seq_idx=seq_idx)
        y64_ref = r64 + conv64_ref
        (y64_ref * dy64).sum().backward()

        x64_f = x64.detach().clone().requires_grad_(True)
        r64_f = r64.detach().clone().requires_grad_(True)
        saved_ptrs = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_ptrs.append(t.data_ptr()), t)[1], lambda t: t):
            y64_f = apply_frozen_short_conv(x64_f, w64, seq_idx=seq_idx, residual=r64_f, out_dtype=torch.float64)
        assert x64_f.data_ptr() not in saved_ptrs and r64_f.data_ptr() not in saved_ptrs
        (y64_f * dy64).sum().backward()
        assert (y64_f - y64_ref).abs().max().item() < 1e-12
        assert (x64_f.grad - x64.grad).abs().max().item() < 1e-12
        assert (r64_f.grad - r64.grad).abs().max().item() < 1e-12

        # 2) Post-attn (x=bf16, res=bf16 -> fp32) & Post-mlp (x=bf16, res=fp32 -> bf16)
        w16 = (torch.randn(H, 1, K, dtype=torch.bfloat16) * 0.3).detach()
        for res_dt, out_dt in ((torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)):
            x_ref = torch.randn(B, S, H, dtype=torch.bfloat16, requires_grad=True)
            r_ref = torch.randn(B, S, H, dtype=res_dt, requires_grad=True)
            dy = torch.randn(B, S, H, dtype=out_dt)

            conv_ref = apply_frozen_short_conv(x_ref, w16, seq_idx=seq_idx)
            y_ref = (r_ref.float() + conv_ref.float()).to(out_dt)
            (y_ref.float() * dy.float()).sum().backward()

            x_f = x_ref.detach().clone().requires_grad_(True)
            r_f = r_ref.detach().clone().requires_grad_(True)
            saved_ptrs = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_ptrs.append(t.data_ptr()), t)[1], lambda t: t):
                y_f = apply_frozen_short_conv(x_f, w16, seq_idx=seq_idx, residual=r_f, out_dtype=out_dt)
            assert x_f.data_ptr() not in saved_ptrs and r_f.data_ptr() not in saved_ptrs
            assert y_f.dtype == out_dt
            if out_dt == torch.float32:
                assert torch.equal(y_f, y_ref), f"fwd not bit-exact for res={res_dt} out={out_dt}"
            else:
                fwd_err = (y_f.float() - y_ref.float()).abs().max().item() / max(y_ref.float().abs().max().item(), 1e-12)
                assert fwd_err < 1e-2, f"fwd err={fwd_err} for res={res_dt} out={out_dt}"
            (y_f.float() * dy.float()).sum().backward()
            assert r_f.grad.dtype == res_dt
            if res_dt == torch.float32:
                assert torch.equal(r_f.grad, r_ref.grad), f"d_residual not bit-exact for res={res_dt} out={out_dt}"
            else:
                dres_err = (r_f.grad.float() - r_ref.grad.float()).abs().max().item() / max(r_ref.grad.float().abs().max().item(), 1e-12)
                assert dres_err < 1e-2, f"d_residual err={dres_err} for res={res_dt} out={out_dt}"
            dx_err = (x_f.grad.float() - x_ref.grad.float()).abs().max().item() / max(x_ref.grad.float().abs().max().item(), 1e-12)
            assert dx_err < 1e-2, f"dx_err={dx_err} for res={res_dt} out={out_dt}"
    """)


def test_short_conv_v2_runs_from_1024_tokens_by_default(monkeypatch):
    """The sliding-window short convolution runs from 1024 tokens (1k..32k); `HALO_INKLING_SHORT_CONV_V2_MIN_TOKENS`
    raises the floor, and another kernel size or an empty input never takes it."""
    monkeypatch.delenv("HALO_INKLING_SHORT_CONV_V2_MIN_TOKENS", raising=False)
    assert not ea._use_short_conv_v2(4, 1, 1023, 64)
    assert ea._use_short_conv_v2(4, 1, 1024, 64)
    assert ea._use_short_conv_v2(4, 1, 2047, 64)
    assert ea._use_short_conv_v2(4, 1, 2048, 64)
    assert ea._use_short_conv_v2(4, 2, 512, 64)
    assert not ea._use_short_conv_v2(3, 1, 4096, 64)
    assert not ea._use_short_conv_v2(4, 1, 1024, 0)
    monkeypatch.setenv("HALO_INKLING_SHORT_CONV_V2_MIN_TOKENS", "2048")
    assert not ea._use_short_conv_v2(4, 1, 1024, 64)
    assert ea._use_short_conv_v2(4, 1, 2048, 64)


def test_mixed_dtype_rms_norm_coat_noncontig_does_not_pin_base():
    """Non-contiguous unbind(-2) slices (e.g. attention_input) must save contiguous copies so COAT never pins 3x base."""
    _run_triton_interpret("""
        import torch
        from halo.models.activation_compression import (
            ActivationCompressionConfig,
            activation_compression_context_from_config,
        )
        from halo.models.families.inkling2_exact_adjoints import apply_mixed_dtype_rms_norm

        torch.manual_seed(204)
        B, S, H = 1, 16, 128
        eps = 1e-6
        parent = torch.randn(B, S, 3, H, dtype=torch.float32, requires_grad=True)
        ws = [(torch.ones(H) + 0.1 * torch.randn(H)).bfloat16() for _ in range(3)]
        dys = [torch.randn(B, S, H, dtype=torch.bfloat16) for _ in range(3)]

        # Reference without COAT
        parent_ref = parent.detach().clone().requires_grad_(True)
        q_r, k_r, v_r = parent_ref.unbind(-2)
        ys_ref = [
            (t * torch.rsqrt(t.square().mean(dim=-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)
            for t, w in zip((q_r, k_r, v_r), ws, strict=True)
        ]
        sum((y.float() * dy.float()).sum() for y, dy in zip(ys_ref, dys, strict=True)).backward()

        # Under COAT fp8 (threshold matching [B, S, H] activations, not scalar rstd):
        # verify every saved [B, S, H] input is contiguous (never 3x _LAYOUT_BASE_VIEW)
        cfg = ActivationCompressionConfig(
            mode="fp8",
            fp8_group_size=128,
            min_bytes_bf16=B * S * H * 2,
            min_bytes_fp32=B * S * H * 4,
            compress_fp32=True,
            skip_ptrs=frozenset(),
            allow_cpu=True,
        )
        q_f, k_f, v_f = parent.unbind(-2)
        assert not q_f.is_contiguous()
        saved_contigs = []
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (saved_contigs.append((tuple(t.shape), t.is_contiguous())), t)[1],
            lambda t: t,
        ):
            _ = [
                apply_mixed_dtype_rms_norm(t, w, eps, out_dtype=torch.bfloat16)
                for t, w in zip((q_f, k_f, v_f), ws, strict=True)
            ]
        # All 3 saved [B, S, H] inputs must be contiguous (so COAT uses _LAYOUT_CONTIG with use_count=1)
        x_saves = [c for sh, c in saved_contigs if sh == (B, S, H)]
        assert len(x_saves) == 3 and all(x_saves), f"expected 3 contiguous saved inputs, got {saved_contigs}"

        # Also run end-to-end with COAT hooks directly active and check exact parity vs COAT-compressed F.rms_norm
        parent_coat_ref = parent.detach().clone().requires_grad_(True)
        with activation_compression_context_from_config(cfg):
            ys_coat_ref = [
                torch.nn.functional.rms_norm(t.contiguous(), (H,), w.float(), eps).to(torch.bfloat16)
                for t, w in zip(parent_coat_ref.unbind(-2), ws, strict=True)
            ]
        sum((y.float() * dy.float()).sum() for y, dy in zip(ys_coat_ref, dys, strict=True)).backward()

        parent2 = parent.detach().clone().requires_grad_(True)
        with activation_compression_context_from_config(cfg):
            ys2 = [
                apply_mixed_dtype_rms_norm(t, w, eps, out_dtype=torch.bfloat16)
                for t, w in zip(parent2.unbind(-2), ws, strict=True)
            ]
        sum((y.float() * dy.float()).sum() for y, dy in zip(ys2, dys, strict=True)).backward()
        bwd_err = (parent2.grad - parent_coat_ref.grad).abs().max().item() / max(
            parent_coat_ref.grad.abs().max().item(), 1e-12
        )
        assert bwd_err < 1e-3, f"COAT fp8 mixed-dtype RMSNorm bwd_err vs F.rms_norm={bwd_err}"
        cos = torch.nn.functional.cosine_similarity(parent2.grad.reshape(-1), parent_ref.grad.reshape(-1), dim=0).item()
        assert cos > 0.999, f"COAT fp8 mixed-dtype RMSNorm cos vs fp32 ref={cos}"
    """)


def test_packed_attn_projs_cache_mode_isolated_and_sliding_loop_no_thrash():
    """_get_packed_attn_projs caches include_kv=True/False independently and SlidingLoop keeps 4-way across Pass 0..2."""
    _run_triton_interpret("""
        import torch
        from peft import LoraConfig, get_peft_model

        from halo.models.families import inkling2 as ink2
        from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
        from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

        ink2.apply_inkling2_patches()
        torch.manual_seed(205)
        base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
        excite_messages(base)
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=r".*layers\\.\\d+\\.self_attn\\.(q_proj|k_proj|v_proj|o_proj|relative_position_bias)\\.linear",
        )
        model = get_peft_model(base, lora_cfg).float().train()
        text_m = model.base_model.model.model

        # 1) Alternating include_kv=True and False on the same attention module must NEVER evict each other.
        attn0 = text_m.layers[0].self_attn
        p_true_1 = ink2._get_packed_attn_projs(attn0, include_kv=True)
        p_false_1 = ink2._get_packed_attn_projs(attn0, include_kv=False)
        p_true_2 = ink2._get_packed_attn_projs(attn0, include_kv=True)
        p_false_2 = ink2._get_packed_attn_projs(attn0, include_kv=False)
        assert p_true_1 is not None and p_false_1 is not None
        assert p_true_1[0] is p_true_2[0], "include_kv=True cache entry was evicted by include_kv=False!"
        assert p_false_1[0] is p_false_2[0], "include_kv=False cache entry was evicted by include_kv=True!"
        assert isinstance(attn0._packed_attn_projs_cache, dict)
        assert set(attn0._packed_attn_projs_cache.keys()) == {True, False}

        # 2) Clear caches and run a full 3-pass forward+backward: every SlidingLoopDecoderLayer must stay separate-KV.
        for layer in text_m.layers:
            if hasattr(layer.self_attn, "_packed_attn_projs_cache"):
                delattr(layer.self_attn, "_packed_attn_projs_cache")

        input_ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 12))
        out = model(input_ids=input_ids, labels=input_ids.clone(), use_cache=False)
        out.loss.backward()

        sliding_loop_layers = [
            layer for layer in text_m.layers if type(layer).__name__ == "Inkling2LoopSlidingLoopDecoderLayer"
        ]
        assert sliding_loop_layers, "expected at least one SlidingLoopDecoderLayer"
        for layer in sliding_loop_layers:
            assert getattr(layer.self_attn, "_halo_prefer_separate_kv", False) is True
            cache_map = getattr(layer.self_attn, "_packed_attn_projs_cache", {})
            assert True not in cache_map, f"SlidingLoop layer must not duplicate 6-way cache: {list(cache_map.keys())}"
    """)


def test_w8_conv_and_l2clip_v2_sm120_sass_and_interpret_parity():
    """Verify sm_120 128-bit SASS (zero spills, zero scalar U16) & TRITON_INTERPRET exactness for v2 conv & L2Clip."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if os.path.exists(cuobjdump):
        target = GPUTarget("cuda", 120, 64)

        def _ptr_attrs(sig):
            return {(i,): [["tt.divisibility", 16]] for i, v in enumerate(sig.values()) if str(v).startswith("*")}

        def _check(name, fn, sig, consts, nw):
            src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=_ptr_attrs(sig))
            comp = triton.compile(src, target=target, options={"num_warps": nw, "num_stages": 2})
            ptx = comp.asm["ptx"]
            assert not re.findall(r"rsqrt\.approx|rcp\.approx|sqrt\.approx", ptx), f"approx PTX in {name}"
            with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
                f.write(comp.asm["cubin"])
                f.flush()
                res = subprocess.check_output([cuobjdump, "--dump-resource-usage", f.name], text=True)
                sass = subprocess.check_output([cuobjdump, "--dump-sass", f.name], text=True)
            stk = int(re.search(r"STACK:(\d+)", res).group(1))
            loc = int(re.search(r"LOCAL:(\d+)", res).group(1))
            assert stk == 0 and loc == 0, f"Spill in {name}: {res}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"STL in {name}"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"LDL in {name}"
            assert len(re.findall(r"LDG\.E(?:\.\w+)*\.128\b", sass)) > 0, f"No LDG.E.128 in {name}"
            assert len(re.findall(r"STG\.E(?:\.\w+)*\.128\b", sass)) > 0, f"No STG.E.128 in {name}"
            assert len(re.findall(r"LDG\.E(?:\.\w+)*\.U16\b", sass)) == 0, f"Scalar LDG.E.U16 in {name}"
            assert len(re.findall(r"STG\.E(?:\.\w+)*\.U16\b", sass)) == 0, f"Scalar STG.E.U16 in {name}"

        sc_fwd_sig = {
            "x_ptr": "*bf16",
            "w_ptr": "*fp32",
            "seq_ptr": "*i32",
            "cm_ptr": "*i8",
            "res_ptr": "*bf16",
            "out_ptr": "*bf16",
            "B": "i32",
            "S": "i32",
            "H_u": "i32",
            "stride_xb_u": "i32",
            "stride_xs_u": "i32",
            "stride_rb_u": "i32",
            "stride_rs_u": "i32",
            "stride_ob_u": "i32",
            "stride_os_u": "i32",
            "stride_seq_b": "i32",
            "stride_cm_b": "i32",
            "denom": "fp32",
        }
        sc_bwd_sig = {
            "dy_ptr": "*bf16",
            "w_ptr": "*fp32",
            "seq_ptr": "*i32",
            "cm_ptr": "*i8",
            "dx_ptr": "*bf16",
            "dres_ptr": "*bf16",
            "B": "i32",
            "S": "i32",
            "H_u": "i32",
            "stride_dyb_u": "i32",
            "stride_dys_u": "i32",
            "stride_dxb_u": "i32",
            "stride_dxs_u": "i32",
            "stride_dresb_u": "i32",
            "stride_dress_u": "i32",
            "stride_seq_b": "i32",
            "stride_cm_b": "i32",
            "denom": "fp32",
        }
        _check(
            "frozen_sc_fwd_v1_vec8",
            ea._frozen_short_conv_fwd_kernel,
            sc_fwd_sig,
            {
                "K": 4,
                "BLOCK_S": 16,
                "BLOCK_H": 128,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "HAS_RESIDUAL": False,
                "ROUND_CONV_TO_X": False,
                "ACC_FP64": False,
                "VEC8": True,
                "H_DIVISIBLE": True,
            },
            nw=4,
        )
        _check(
            "frozen_sc_bwd_v1_vec8",
            ea._frozen_short_conv_bwd_kernel,
            sc_bwd_sig,
            {
                "K": 4,
                "BLOCK_S": 16,
                "BLOCK_H": 128,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "HAS_DRES": False,
                "ROUND_DY_TO_X": False,
                "ACC_FP64": False,
                "VEC8": True,
                "H_DIVISIBLE": True,
            },
            nw=4,
        )
        _check(
            "frozen_sc_fwd_v2",
            ea._frozen_short_conv_fwd_v2_kernel,
            sc_fwd_sig,
            {
                "CHUNK_S": 64,
                "BLOCK_H": 256,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "HAS_RESIDUAL": True,
                "ROUND_CONV_TO_X": False,
                "VEC8": True,
                "ACC_FP64": False,
                "H_DIVISIBLE": True,
            },
            nw=1,
        )
        sc_fwd_res_fp32_sig = dict(sc_fwd_sig, res_ptr="*fp32", out_ptr="*fp32")
        _check(
            "frozen_sc_fwd_v2_res_fp32_nw2",
            ea._frozen_short_conv_fwd_v2_kernel,
            sc_fwd_res_fp32_sig,
            {
                "CHUNK_S": 64,
                "BLOCK_H": 256,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "HAS_RESIDUAL": True,
                "ROUND_CONV_TO_X": True,
                "VEC8": True,
                "ACC_FP64": False,
                "H_DIVISIBLE": True,
            },
            nw=2,
        )
        _check(
            "frozen_sc_bwd_v2",
            ea._frozen_short_conv_bwd_v2_kernel,
            sc_bwd_sig,
            {
                "CHUNK_S": 64,
                "BLOCK_H": 256,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "HAS_DRES": False,
                "ROUND_DY_TO_X": False,
                "VEC8": True,
                "ACC_FP64": False,
                "H_DIVISIBLE": True,
            },
            nw=1,
        )
        l2_fwd_sig = {
            "x_ptr": "*bf16",
            "s_ptr": "*bf16",
            "pos_ptr": "*i64",
            "out_ptr": "*bf16",
            "norm_ptr": "*fp32",
            "N": "i32",
            "H_HEADS": "i32",
            "S_LEN": "i32",
            "stride_x_b_u": "i32",
            "stride_x_s_u": "i32",
            "stride_x_h_u": "i32",
            "stride_s_h_u": "i32",
            "stride_pos_b": "i32",
            "stride_pos_s": "i32",
            "threshold": "fp32",
            "log_alpha": "fp32",
            "log_n_floor": "fp32",
        }
        l2_bwd_sig = {
            "out_ptr": "*bf16",
            "s_ptr": "*bf16",
            "pos_ptr": "*i64",
            "dout_ptr": "*bf16",
            "norm_ptr": "*fp32",
            "dx_ptr": "*bf16",
            "N": "i32",
            "H_HEADS": "i32",
            "S_LEN": "i32",
            "stride_s_h_u": "i32",
            "stride_dout_b_u": "i32",
            "stride_dout_s_u": "i32",
            "stride_dout_h_u": "i32",
            "stride_pos_b": "i32",
            "stride_pos_s": "i32",
            "threshold": "fp32",
            "log_alpha": "fp32",
            "log_n_floor": "fp32",
        }
        for d_dim, br, nw in ((128, 8, 2), (16, 16, 1)):
            _check(
                f"l2_clip_fwd_v2_d{d_dim}",
                ea._output_reused_l2_clip_fwd_v2_kernel,
                l2_fwd_sig,
                {
                    "D": d_dim,
                    "BLOCK_R": br,
                    "HAS_SCALE": True,
                    "HAS_LOG_SCALE": True,
                    "VEC8": True,
                    "ACC_FP64": False,
                    "S_DIVISIBLE": True,
                },
                nw=nw,
            )
            _check(
                f"l2_clip_bwd_v2_d{d_dim}",
                ea._output_reused_l2_clip_bwd_v2_kernel,
                l2_bwd_sig,
                {
                    "D": d_dim,
                    "BLOCK_R": br,
                    "HAS_SCALE": True,
                    "HAS_LOG_SCALE": True,
                    "VEC8": True,
                    "ACC_FP64": False,
                    "S_DIVISIBLE": True,
                },
                nw=nw,
            )
        rms_fwd_sig = {
            "x_ptr": "*bf16",
            "out_ptr": "*bf16",
            "inv_r_ptr": "*fp32",
            "N": "i32",
            "H_DIM": "i32",
            "S_LEN": "i32",
            "stride_x_b_u": "i32",
            "stride_x_s_u": "i32",
            "stride_x_h_u": "i32",
            "eps": "fp32",
        }
        rms_bwd_sig = {
            "out_ptr": "*bf16",
            "dout_ptr": "*bf16",
            "inv_r_ptr": "*fp32",
            "dx_ptr": "*bf16",
            "N": "i32",
            "H_DIM": "i32",
            "S_LEN": "i32",
            "stride_dout_b_u": "i32",
            "stride_dout_s_u": "i32",
            "stride_dout_h_u": "i32",
        }
        _check(
            "rms_norm_fwd_v2_d128",
            ea._output_reused_rms_norm_fwd_v2_kernel,
            rms_fwd_sig,
            {"D": 128, "BLOCK_R": 8, "VEC8": True, "ACC_FP64": False, "S_DIVISIBLE": True},
            nw=2,
        )
        _check(
            "rms_norm_bwd_v2_d128",
            ea._output_reused_rms_norm_bwd_v2_kernel,
            rms_bwd_sig,
            {"D": 128, "BLOCK_R": 8, "VEC8": True, "ACC_FP64": False, "S_DIVISIBLE": True},
            nw=2,
        )

    _run_triton_interpret("""
        import math
        import torch
        import triton
        from halo.models.families import inkling2_exact_adjoints as ea

        torch.manual_seed(307)
        # 1) Direct v2 vs legacy parity for _frozen_short_conv_{fwd,bwd}_v2_kernel (with seq_idx, conv_mask, residual)
        B, S, H, K = 2, 37, 32, 4
        denom = math.sqrt(K + 1)
        x = torch.randn(B, S, H, dtype=torch.bfloat16)
        res = torch.randn(B, S, H, dtype=torch.float32)
        dy = torch.randn(B, S, H, dtype=torch.float32)
        w = torch.randn(H, 1, K, dtype=torch.bfloat16) * 0.3
        w_nomask, w_raw = ea._get_frozen_short_conv_weights(w)
        seq_idx = torch.tensor([[0] * 11 + [1] * 14 + [2] * 12, [0] * 19 + [1] * 18], dtype=torch.int32)
        conv_mask = torch.ones((B, S), dtype=torch.int8)
        conv_mask[0, [0, 10, 11, 36]] = 0
        conv_mask[1, [4, 18, 19]] = 0

        for use_cm in (False, True):
            w_use = w_raw if use_cm else w_nomask
            out_ref = torch.empty((B, S, H), dtype=torch.float32)
            out_v2 = torch.empty((B, S, H), dtype=torch.float32)
            ea._frozen_short_conv_fwd_kernel[(B, triton.cdiv(S, 16), triton.cdiv(H, 32))](
                x, w_use, seq_idx, conv_mask, res, out_ref,
                B, S, H, x.stride(0), x.stride(1), res.stride(0), res.stride(1),
                out_ref.stride(0), out_ref.stride(1), seq_idx.stride(0), conv_mask.stride(0), denom,
                K=K, BLOCK_S=16, BLOCK_H=32, HAS_SEQ_IDX=True, HAS_CONV_MASK=use_cm,
                HAS_RESIDUAL=True, ROUND_CONV_TO_X=True, ACC_FP64=False, num_warps=4,
            )
            ea._frozen_short_conv_fwd_v2_kernel[(B, triton.cdiv(S, 16), triton.cdiv(H, 32))](
                x, w_use, seq_idx, conv_mask, res, out_v2,
                B, S, H // 8, x.stride(0) // 8, x.stride(1) // 8, res.stride(0) // 8, res.stride(1) // 8,
                out_v2.stride(0) // 8, out_v2.stride(1) // 8, seq_idx.stride(0), conv_mask.stride(0), denom,
                CHUNK_S=16, BLOCK_H=32, HAS_SEQ_IDX=True, HAS_CONV_MASK=use_cm,
                HAS_RESIDUAL=True, ROUND_CONV_TO_X=True, VEC8=True, ACC_FP64=False, H_DIVISIBLE=True, num_warps=1,
            )
            assert torch.equal(out_ref, out_v2), f"frozen_sc fwd v2 mismatch (cm={use_cm})"

            dx_ref = torch.empty((B, S, H), dtype=torch.bfloat16)
            dx_v2 = torch.empty((B, S, H), dtype=torch.bfloat16)
            dres_ref = torch.empty((B, S, H), dtype=torch.float32)
            dres_v2 = torch.empty((B, S, H), dtype=torch.float32)
            ea._frozen_short_conv_bwd_kernel[(B, triton.cdiv(S, 16), triton.cdiv(H, 32))](
                dy, w_use, seq_idx, conv_mask, dx_ref, dres_ref,
                B, S, H, dy.stride(0), dy.stride(1), dx_ref.stride(0), dx_ref.stride(1),
                dres_ref.stride(0), dres_ref.stride(1), seq_idx.stride(0), conv_mask.stride(0), denom,
                K=K, BLOCK_S=16, BLOCK_H=32, HAS_SEQ_IDX=True, HAS_CONV_MASK=use_cm,
                HAS_DRES=True, ROUND_DY_TO_X=True, ACC_FP64=False, num_warps=4,
            )
            ea._frozen_short_conv_bwd_v2_kernel[(B, triton.cdiv(S, 16), triton.cdiv(H, 32))](
                dy, w_use, seq_idx, conv_mask, dx_v2, dres_v2,
                B, S, H // 8, dy.stride(0) // 8, dy.stride(1) // 8, dx_v2.stride(0) // 8, dx_v2.stride(1) // 8,
                dres_v2.stride(0) // 8, dres_v2.stride(1) // 8, seq_idx.stride(0), conv_mask.stride(0), denom,
                CHUNK_S=16, BLOCK_H=32, HAS_SEQ_IDX=True, HAS_CONV_MASK=use_cm,
                HAS_DRES=True, ROUND_DY_TO_X=True, VEC8=True, ACC_FP64=False, H_DIVISIBLE=True, num_warps=1,
            )
            assert torch.equal(dx_ref, dx_v2), f"frozen_sc bwd dx v2 mismatch (cm={use_cm})"
            assert torch.equal(dres_ref, dres_v2), f"frozen_sc bwd dres v2 mismatch (cm={use_cm})"

        # 2) Direct L2Clip v2 kernel parity for D=128 (BLOCK_R=8) & D=16 (BLOCK_R=16) with scale + log_scale
        for d_dim in (16, 128):
            x_l = (torch.randn(2, 11, 4, d_dim, dtype=torch.bfloat16) * 2.5).requires_grad_(True)
            scale = (torch.ones(4, d_dim, dtype=torch.bfloat16) + 0.15 * torch.randn(4, d_dim, dtype=torch.bfloat16))
            pos = torch.linspace(0, 24000, 11).long().unsqueeze(0).expand(2, 11).contiguous()
            dout = torch.randn_like(x_l)
            x_t, n_rows, s_len, h_heads, sxb, sxs, sxh = ea._canonicalize_4d_strides(x_l.detach(), h_heads=4, has_log=True)
            s2d = scale.contiguous()
            out_v2 = torch.empty((n_rows, d_dim), dtype=torch.bfloat16)
            nrm_v2 = torch.empty((n_rows,), dtype=torch.float32)
            br, nw = (8, 2) if d_dim >= 128 else (16, 1)
            b_v2 = n_rows // (s_len * h_heads)
            ea._output_reused_l2_clip_fwd_v2_kernel[(h_heads, triton.cdiv(s_len, br), b_v2)](
                x_t, s2d, pos, out_v2, nrm_v2, n_rows, h_heads, s_len,
                sxb // 8, sxs // 8, sxh // 8, s2d.stride(0) // 8, pos.stride(0), pos.stride(1),
                8.0, 0.1, 8192.0, D=d_dim, BLOCK_R=br, HAS_SCALE=True, HAS_LOG_SCALE=True, VEC8=True, ACC_FP64=False,
                num_warps=nw,
            )
            dt, _, _, _, sdob, sdos, sdoh = ea._canonicalize_4d_strides(dout, h_heads=4, has_log=True)
            dx_v2 = torch.empty((n_rows, d_dim), dtype=torch.bfloat16)
            ea._output_reused_l2_clip_bwd_v2_kernel[(h_heads, triton.cdiv(s_len, br), b_v2)](
                out_v2, s2d, pos, dt, nrm_v2, dx_v2, n_rows, h_heads, s_len,
                s2d.stride(0) // 8, sdob // 8, sdos // 8, sdoh // 8, pos.stride(0), pos.stride(1),
                8.0, 0.1, 8192.0, D=d_dim, BLOCK_R=br, HAS_SCALE=True, HAS_LOG_SCALE=True, VEC8=True, ACC_FP64=False,
                num_warps=nw,
            )
            x_ref = x_l.detach().clone().requires_grad_(True)
            yf = x_ref.float() * scale.float()
            nrm = torch.linalg.vector_norm(yf, dim=-1, keepdim=True)
            lm = 1.0 + 0.1 * torch.log(((pos + 1).float() / 8192.0).clamp(min=1.0))
            y_ref = (yf * (8.0 / (nrm + 1e-6)).clamp(max=1.0) * lm[..., None, None]).to(torch.bfloat16)
            (y_ref.float() * dout.float()).sum().backward()
            assert (out_v2.view_as(y_ref).float() - y_ref.float()).abs().max().item() <= 1e-1, f"l2clip fwd D={d_dim}"
            cos_dx = torch.nn.functional.cosine_similarity(dx_v2.float().reshape(-1), x_ref.grad.float().reshape(-1), dim=0).item()
            assert cos_dx > 0.9999, f"l2clip bwd D={d_dim} cos={cos_dx}"
    """)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
