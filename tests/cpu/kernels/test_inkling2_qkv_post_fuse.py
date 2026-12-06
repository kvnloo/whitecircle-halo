"""CPU tests for exact-IEEE fused post-QKV kernels and direct-write dQKV backward."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import halo.kernels.inkling2_qkv_post_fuse as qpf
import halo.models.families.inkling2 as ink2


def test_qkv_post_fuse_triton_interpret_exact_parity() -> None:
    """Subprocess TRITON_INTERPRET=1 exact parity for all 4 fused post-QKV ops + direct-write packed dy_all."""
    script = r"""
import math
import torch
import torch.nn.functional as F
import halo.kernels.inkling2_qkv_post_fuse as qpf
from halo.models.families.inkling2_exact_adjoints import (
    apply_compact_dynamic_short_conv,
    apply_frozen_short_conv,
    apply_output_reused_l2_clip,
    apply_output_reused_unweighted_rms_norm,
)

torch.manual_seed(2026)

def _check(name, got, ref, atol=1e-5, rtol=1e-5):
    diff = (got.float() - ref.float()).abs().max().item()
    cos = F.cosine_similarity(got.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
    assert diff <= atol or (cos >= 0.99999 and diff <= 2e-3), f"{name}: max_diff={diff}, cos={cos}"

# 1. Fused Q + R + Sink (both sliding log_scale=False and full log_scale=True with pos <= 8192 AND pos > 8192!)
B, S, H, D, D_REL = 2, 13, 4, 32, 16
H_KV = 2
W_q, W_r, W_s, W_g, W_k, W_v = H * D, H * D_REL, H, H * D, H_KV * D, H_KV * D
W_tot = W_q + W_r + W_s + W_g + W_k + W_v
off_q = 0
off_r = off_q + W_q
off_s = off_r + W_r
off_g = off_s + W_s
off_k = off_g + W_g
off_v = off_k + W_k

for dtype, atol in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
    for case_name, use_log, pos_offset in (
        ("sliding", False, 0),
        ("full_below_floor", True, 0),
        ("full_above_floor", True, 8188),
    ):
        packed = torch.randn(B, S, W_tot, dtype=dtype) * 1.5
        q_raw = packed[:, :, off_q:off_r]
        r_raw = packed[:, :, off_r:off_s]
        sink_raw = packed[:, :, off_s:off_g]
        ogate_raw = packed[:, :, off_g:off_k]
        k_raw = packed[:, :, off_k:off_v]
        v_raw = packed[:, :, off_v:W_tot]

        qs = torch.randn(H, D, dtype=dtype) * 0.8 + 1.0
        rs = torch.randn(H, D_REL, dtype=dtype) * 0.8 + 1.0
        pos = (torch.arange(S, dtype=torch.int32) + pos_offset).unsqueeze(0).expand(B, S).contiguous()
        q_thr, r_thr, log_alpha, log_floor = 4.0, 2.5, 0.1, 8192.0

        # Reference via exact_adjoints (unfused)
        q_in = q_raw.detach().clone().requires_grad_(True)
        r_in = r_raw.detach().clone().requires_grad_(True)
        s_in = sink_raw.detach().clone().requires_grad_(True)
        q_ref = apply_output_reused_l2_clip(
            q_in.view(B, S, H, D), qs, q_thr,
            pos if use_log else None, log_alpha if use_log else 0.0, log_floor if use_log else 1.0,
        ).transpose(1, 2)
        r_ref = apply_output_reused_l2_clip(
            r_in.view(B, S, H, D_REL), rs, r_thr,
            pos if use_log else None, log_alpha if use_log else 0.0, log_floor if use_log else 1.0,
        )
        s_ref = s_in.transpose(1, 2).unsqueeze(-1).contiguous()

        dq_attn = torch.randn(B, H, S, D, dtype=dtype) * 0.7
        dr_attn = torch.randn(B, S, H, D_REL, dtype=dtype) * 0.7
        ds_attn = torch.randn(B, H, S, 1, dtype=dtype) * 0.7
        (q_ref * dq_attn).sum().backward()
        (r_ref * dr_attn).sum().backward()
        (s_ref * ds_attn).sum().backward()

        # Fused forward
        q_got, r_got, s_got, qn, rn = qpf.fused_qrs_post_fwd(
            q_raw, r_raw, sink_raw, qs, rs,
            q_threshold=q_thr, r_threshold=r_thr,
            position_ids=pos if use_log else None,
            log_alpha=log_alpha, log_n_floor=log_floor,
            block_t=4, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_q_fwd", q_got, q_ref, atol=atol)
        _check(f"{case_name}_{dtype}_r_fwd", r_got, r_ref, atol=atol)
        _check(f"{case_name}_{dtype}_s_fwd", s_got, s_ref, atol=atol)

        # Fused backward writing DIRECTLY into poisoned packed dy_all!
        dy_all = torch.full((B, S, W_tot), -77.5, dtype=dtype)
        qpf.fused_qrs_post_bwd(
            q_got, dq_attn, qn, r_got, dr_attn, rn, ds_attn, qs, rs,
            q_threshold=q_thr, r_threshold=r_thr,
            position_ids=pos if use_log else None,
            log_alpha=log_alpha, log_n_floor=log_floor,
            dq_out=dy_all[:, :, off_q:off_r],
            dr_out=dy_all[:, :, off_r:off_s],
            dsink_out=dy_all[:, :, off_s:off_g],
            block_t=4, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_dq_bwd", dy_all[:, :, off_q:off_r], q_in.grad, atol=atol)
        _check(f"{case_name}_{dtype}_dr_bwd", dy_all[:, :, off_r:off_s], r_in.grad, atol=atol)
        _check(f"{case_name}_{dtype}_ds_bwd", dy_all[:, :, off_s:off_g], s_in.grad, atol=atol)

        # 2. Direct-write SigmoidGate backward into dy_all[:, :, off_g:off_k]
        attn_out = torch.randn(B, S, W_g, dtype=dtype) * 0.8
        g_in = ogate_raw.detach().contiguous().requires_grad_(True)
        x_in = attn_out.detach().contiguous().requires_grad_(True)
        y_gate = (x_in.float() * torch.sigmoid(g_in.float())).to(dtype)
        dy_gate = torch.randn_like(y_gate) * 0.6
        y_gate.backward(dy_gate)
        dx_gate = qpf.fused_sigmoid_gate_bwd_direct(
            x_in.detach(), g_in.detach(), dy_gate, dy_all[:, :, off_g:off_k], block_d=64, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_gate_dx", dx_gate, x_in.grad, atol=atol)
        _check(f"{case_name}_{dtype}_gate_dg", dy_all[:, :, off_g:off_k], g_in.grad, atol=atol)

        # 3. Fused frozen ShortConv + L2Clip(K) & UnweightedRMSNorm(V) (packed seq_idx + conv_mask!)
        seq_idx = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
                                [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.int32)
        conv_mask = torch.ones((B, S), dtype=torch.int8)
        conv_mask[0, -2:] = 0
        conv_mask[1, 0] = 0
        K_conv = 4
        w_k = torch.randn(W_k, 1, K_conv, dtype=torch.float32) * 0.5
        w_v = torch.randn(W_v, 1, K_conv, dtype=torch.float32) * 0.5
        eps = 1e-6

        k_in = k_raw.detach().clone().requires_grad_(True)
        k_conv_ref = apply_frozen_short_conv(k_in, w_k, seq_idx, conv_mask)
        k_ref = apply_output_reused_l2_clip(k_conv_ref.view(B, S, H_KV, D), None, q_thr).transpose(1, 2)
        dk_attn = torch.randn(B, H_KV, S, D, dtype=dtype) * 0.7
        (k_ref * dk_attn).sum().backward()

        k_got, k_stat, wk_use = qpf.fused_short_conv_norm_fwd(
            k_raw, w_k, is_l2_clip=True, num_kv_heads=H_KV, norm_param=q_thr,
            seq_idx=seq_idx, conv_mask=conv_mask, block_s=8, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_sc_k_fwd", k_got, k_ref, atol=atol)
        qpf.fused_short_conv_norm_bwd(
            k_got, dk_attn, k_stat, wk_use, is_l2_clip=True, k_size=K_conv, threshold=q_thr,
            seq_idx=seq_idx, conv_mask=conv_mask, dx_out=dy_all[:, :, off_k:off_v], block_s=8, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_sc_k_bwd", dy_all[:, :, off_k:off_v], k_in.grad, atol=atol)

        v_in = v_raw.detach().clone().requires_grad_(True)
        v_conv_ref = apply_frozen_short_conv(v_in, w_v, seq_idx, conv_mask)
        v_ref = apply_output_reused_unweighted_rms_norm(v_conv_ref.view(B, S, H_KV, D), eps).transpose(1, 2)
        dv_attn = torch.randn(B, H_KV, S, D, dtype=dtype) * 0.7
        (v_ref * dv_attn).sum().backward()

        v_got, v_stat, wv_use = qpf.fused_short_conv_norm_fwd(
            v_raw, w_v, is_l2_clip=False, num_kv_heads=H_KV, norm_param=eps,
            seq_idx=seq_idx, conv_mask=conv_mask, block_s=8, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_sc_v_fwd", v_got, v_ref, atol=atol)
        qpf.fused_short_conv_norm_bwd(
            v_got, dv_attn, v_stat, wv_use, is_l2_clip=False, k_size=K_conv,
            seq_idx=seq_idx, conv_mask=conv_mask, dx_out=dy_all[:, :, off_v:W_tot], block_s=8, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_sc_v_bwd", dy_all[:, :, off_v:W_tot], v_in.grad, atol=atol)

        # Verify ENTIRE packed dy_all matches torch.cat(unfused_grads, dim=-1) with ZERO poisoned leftovers!
        dy_ref_cat = torch.cat([q_in.grad, r_in.grad, s_in.grad, g_in.grad, k_in.grad, v_in.grad], dim=-1)
        _check(f"{case_name}_{dtype}_full_dy_all", dy_all, dy_ref_cat, atol=atol)

        # 4. Fused DynamicShortConv + L2Clip(K) & UnweightedRMSNorm(V)
        dw_k = torch.randn(B, S, H_KV, K_conv, dtype=dtype) * 0.3
        sw_k = torch.randn(K_conv, W_k, dtype=dtype) * 0.3
        k_in2 = k_raw.detach().clone().requires_grad_(True)
        dw_k_in = dw_k.detach().clone().requires_grad_(True)
        kc_ref2 = apply_compact_dynamic_short_conv(k_in2, dw_k_in, sw_k, seq_idx, conv_mask)
        k_ref2 = apply_output_reused_l2_clip(kc_ref2.view(B, S, H_KV, D), None, q_thr).transpose(1, 2)
        (k_ref2 * dk_attn).sum().backward()

        k_got2, k_stat2 = qpf.fused_dyn_short_conv_norm_fwd(
            k_raw, dw_k, sw_k, is_l2_clip=True, norm_param=q_thr,
            seq_idx=seq_idx, conv_mask=conv_mask, block_s=8, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_dsc_k_fwd", k_got2, k_ref2, atol=atol)
        dy_k2 = torch.full((B, S, W_tot), -55.0, dtype=dtype)
        _, ddw_k_got = qpf.fused_dyn_short_conv_norm_bwd(
            k_raw, dw_k, sw_k, k_got2, dk_attn, k_stat2,
            is_l2_clip=True, threshold=q_thr, seq_idx=seq_idx, conv_mask=conv_mask,
            dx_out=dy_k2[:, :, off_k:off_v], block_s=8, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_dsc_k_dx", dy_k2[:, :, off_k:off_v], k_in2.grad, atol=atol)
        _check(f"{case_name}_{dtype}_dsc_k_ddw", ddw_k_got, dw_k_in.grad, atol=atol)

        dw_v = torch.randn(B, S, H_KV, K_conv, dtype=dtype) * 0.3
        sw_v = torch.randn(K_conv, W_v, dtype=dtype) * 0.3
        v_in2 = v_raw.detach().clone().requires_grad_(True)
        dw_v_in = dw_v.detach().clone().requires_grad_(True)
        vc_ref2 = apply_compact_dynamic_short_conv(v_in2, dw_v_in, sw_v, seq_idx, conv_mask)
        v_ref2 = apply_output_reused_unweighted_rms_norm(vc_ref2.view(B, S, H_KV, D), eps).transpose(1, 2)
        (v_ref2 * dv_attn).sum().backward()

        v_got2, v_stat2 = qpf.fused_dyn_short_conv_norm_fwd(
            v_raw, dw_v, sw_v, is_l2_clip=False, norm_param=eps,
            seq_idx=seq_idx, conv_mask=conv_mask, block_s=8, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_dsc_v_fwd", v_got2, v_ref2, atol=atol)
        _, ddw_v_got = qpf.fused_dyn_short_conv_norm_bwd(
            v_raw, dw_v, sw_v, v_got2, dv_attn, v_stat2,
            is_l2_clip=False, seq_idx=seq_idx, conv_mask=conv_mask,
            dx_out=dy_k2[:, :, off_v:W_tot], block_s=8, num_warps=2,
        )
        _check(f"{case_name}_{dtype}_dsc_v_dx", dy_k2[:, :, off_v:W_tot], v_in2.grad, atol=atol)
        _check(f"{case_name}_{dtype}_dsc_v_ddw", ddw_v_got, dw_v_in.grad, atol=atol)

print("ALL_PARITY_OK")
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ALL_PARITY_OK" in res.stdout


def test_qkv_post_fuse_sm120_cuobjdump_zero_spill_and_zero_approx() -> None:
    """Offline sm_120 compilation + cuobjdump audit: STACK:0 LOCAL:0 approx:0 across all fused post-QKV kernels."""
    target = GPUTarget("cuda", 120, 64)

    def _check_kernel(name, fn, sig, consts, nw=4, ns=2, attrs=None, require_vec128=False, max_u16=0):
        src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs or {})
        comp = triton.compile(src, target=target, options={"num_warps": nw, "num_stages": ns})
        ptx = comp.asm["ptx"]
        assert not re.findall(r"rsqrt\.approx|rcp\.approx|sqrt\.approx", ptx), f"approx PTX in {name}"
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(comp.asm["cubin"])
            f.flush()
            out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True) if require_vec128 else ""
        stk = int(re.search(r"STACK:(\d+)", out).group(1))
        loc = int(re.search(r"LOCAL:(\d+)", out).group(1))
        assert stk == 0 and loc == 0, f"Spill in {name}: STACK={stk} LOCAL={loc}"
        if require_vec128:
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"STL spill in {name}"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"LDL spill in {name}"
            assert len(re.findall(r"LDG\.E(?:\.\w+)*\.(?:64|128)\b", sass)) > 0, (
                f"Expected vectorized LDG.E.64/128 in {name}"
            )
            assert len(re.findall(r"STG\.E(?:\.\w+)*\.(?:64|128)\b", sass)) > 0, (
                f"Expected vectorized STG.E.64/128 in {name}"
            )
            assert len(re.findall(r"LDG\.E(?:\.\w+)*\.U16\b", sass)) <= max_u16, (
                f"Unexpected scalar LDG.E.U16 in {name}"
            )
            assert len(re.findall(r"STG\.E(?:\.\w+)*\.U16\b", sass)) <= max_u16, (
                f"Unexpected scalar STG.E.U16 in {name}"
            )

    def _ptr_attrs(sig):
        return {(i,): [["tt.divisibility", 16]] for i, v in enumerate(sig.values()) if str(v).startswith("*")}

    qrs_fwd_sig = {
        "q_ptr": "*bf16",
        "r_ptr": "*bf16",
        "sink_ptr": "*bf16",
        "qs_ptr": "*bf16",
        "rs_ptr": "*bf16",
        "pos_ptr": "*i64",
        "q_out_ptr": "*bf16",
        "r_out_ptr": "*bf16",
        "sink_out_ptr": "*bf16",
        "q_norm_ptr": "*fp32",
        "r_norm_ptr": "*fp32",
        "B": "i32",
        "S": "i32",
        "stride_qb": "i32",
        "stride_qs": "i32",
        "stride_rb": "i32",
        "stride_rs": "i32",
        "stride_sb": "i32",
        "stride_ss": "i32",
        "stride_pos_b": "i32",
        "stride_pos_s": "i32",
        "q_threshold": "fp32",
        "r_threshold": "fp32",
        "log_alpha": "fp32",
        "log_n_floor": "fp32",
    }
    for bt, vec8, nw in ((1, False, 4), (4, False, 4), (4, True, 1), (16, True, 4)):
        _check_kernel(
            f"qrs_fwd_log_bt{bt}_v{int(vec8)}_nw{nw}",
            qpf._fused_qrs_post_fwd_kernel,
            qrs_fwd_sig,
            {
                "H": 24,
                "D": 128,
                "D_REL": 16,
                "BLOCK_T": bt,
                "HAS_Q_SCALE": True,
                "HAS_R_SCALE": True,
                "HAS_LOG_SCALE": True,
                "ACC_FP64": False,
                "VEC8_Q": vec8,
                "VEC8_R": vec8,
                "S_DIVISIBLE": vec8,
            },
            nw=nw,
            attrs=_ptr_attrs(qrs_fwd_sig) if vec8 else None,
            require_vec128=vec8,
            max_u16=2,  # scalar 1-element-per-head sink_raw load/store
        )
    sc_fwd_sig = {
        "x_ptr": "*bf16",
        "w_ptr": "*fp32",
        "seq_ptr": "*i32",
        "cm_ptr": "*i8",
        "out_ptr": "*bf16",
        "stat_ptr": "*fp32",
        "B": "i32",
        "S": "i32",
        "stride_xb": "i32",
        "stride_xs": "i32",
        "stride_seq_b": "i32",
        "stride_cm_b": "i32",
        "denom": "fp32",
        "norm_param": "fp32",
    }
    sc_fwd_v2_sig = {
        "x_ptr": "*bf16",
        "w_ptr": "*fp32",
        "seq_ptr": "*i32",
        "cm_ptr": "*i8",
        "out_ptr": "*bf16",
        "stat_ptr": "*fp32",
        "B": "i32",
        "S": "i32",
        "stride_xb_u": "i32",
        "stride_xs_u": "i32",
        "stride_seq_b": "i32",
        "stride_cm_b": "i32",
        "denom": "fp32",
        "norm_param": "fp32",
    }
    dsc_fwd_sig = {
        "x_ptr": "*bf16",
        "dw_ptr": "*fp32",
        "sw_ptr": "*bf16",
        "seq_ptr": "*i32",
        "cm_ptr": "*i8",
        "out_ptr": "*bf16",
        "stat_ptr": "*fp32",
        "B": "i32",
        "S": "i32",
        "stride_xb": "i32",
        "stride_xs": "i32",
        "stride_dwb": "i32",
        "stride_dws": "i32",
        "stride_dwh": "i32",
        "stride_sw_k": "i32",
        "stride_seq_b": "i32",
        "stride_cm_b": "i32",
        "denom": "fp32",
        "norm_param": "fp32",
    }
    dsc_fwd_v2_sig = {
        "x_ptr": "*bf16",
        "dw_ptr": "*fp32",
        "sw_ptr": "*bf16",
        "seq_ptr": "*i32",
        "cm_ptr": "*i8",
        "out_ptr": "*bf16",
        "stat_ptr": "*fp32",
        "x_copy_ptr": "*bf16",
        "B": "i32",
        "S": "i32",
        "stride_xb_u": "i32",
        "stride_xs_u": "i32",
        "stride_dwb": "i32",
        "stride_dws": "i32",
        "stride_dwh": "i32",
        "stride_sw_k": "i32",
        "stride_seq_b": "i32",
        "stride_cm_b": "i32",
        "denom": "fp32",
        "norm_param": "fp32",
    }
    dsc_bwd_v2_sig = {
        "x_ptr": "*bf16",
        "dw_ptr": "*fp32",
        "sw_ptr": "*bf16",
        "y_ptr": "*bf16",
        "dy_ptr": "*bf16",
        "stat_ptr": "*fp32",
        "seq_ptr": "*i32",
        "cm_ptr": "*i8",
        "dx_ptr": "*bf16",
        "ddw_ptr": "*fp32",
        "B": "i32",
        "S": "i32",
        "stride_xb_u": "i32",
        "stride_xs_u": "i32",
        "stride_dxb_u": "i32",
        "stride_dxs_u": "i32",
        "stride_dwb": "i32",
        "stride_dws": "i32",
        "stride_dwh": "i32",
        "stride_sw_k": "i32",
        "stride_seq_b": "i32",
        "stride_cm_b": "i32",
        "denom": "fp32",
        "threshold": "fp32",
    }
    for is_l2 in (True, False):
        _check_kernel(
            f"sc_fwd_bs1_{int(is_l2)}",
            qpf._fused_short_conv_norm_fwd_kernel,
            sc_fwd_sig,
            {
                "H_KV": 8,
                "D": 128,
                "K": 4,
                "BLOCK_S": 1,
                "IS_L2_CLIP": is_l2,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "ACC_FP64": False,
            },
        )
        _check_kernel(
            f"sc_fwd_v2_{int(is_l2)}",
            qpf._fused_short_conv_norm_fwd_v2_kernel,
            sc_fwd_v2_sig,
            {
                "H_KV": 8,
                "D": 128,
                "CHUNK_S": 16,
                "IS_L2_CLIP": is_l2,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "VEC8": True,
                "ACC_FP64": False,
            },
            nw=1,
            attrs=_ptr_attrs(sc_fwd_v2_sig),
            require_vec128=True,
        )
        _check_kernel(
            f"dsc_fwd_bs1_{int(is_l2)}",
            qpf._fused_dyn_short_conv_norm_fwd_kernel,
            dsc_fwd_sig,
            {
                "H_KV": 8,
                "D": 128,
                "K": 4,
                "BLOCK_S": 1,
                "IS_L2_CLIP": is_l2,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "ACC_FP64": False,
            },
        )
        _check_kernel(
            f"dsc_fwd_v2_{int(is_l2)}",
            qpf._fused_dyn_short_conv_norm_fwd_v2_kernel,
            dsc_fwd_v2_sig,
            {
                "H_KV": 8,
                "D": 128,
                "CHUNK_S": 16,
                "IS_L2_CLIP": is_l2,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "COPY_X_CONTIG": False,
                "VEC8": True,
                "ACC_FP64": False,
            },
            nw=1,
            attrs=_ptr_attrs(dsc_fwd_v2_sig),
            require_vec128=True,
        )
        _check_kernel(
            f"dsc_bwd_v2_{int(is_l2)}",
            qpf._fused_dyn_short_conv_norm_bwd_v2_kernel,
            dsc_bwd_v2_sig,
            {
                "H_KV": 8,
                "D": 128,
                "CHUNK_S": 16,
                "IS_L2_CLIP": is_l2,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "COMPUTE_DX": True,
                "COMPUTE_DDW": True,
                "VEC8": True,
                "ACC_FP64": False,
            },
            nw=1,
            attrs=_ptr_attrs(dsc_bwd_v2_sig),
            require_vec128=True,
        )

    # Verify default 1-row forward kernels emit the exact same 4-warp butterfly shfl reduction tree as exact_adjoints (0 ULP!).
    def _shfl_offsets(fn, sig, consts):
        ptx = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts), target=target, options={"num_warps": 4}
        ).asm["ptx"]
        return [int(m) for m in re.findall(r"shfl\.sync\.bfly\.b32\s+%r\d+,\s+%r\d+,\s+(\d+),", ptx)]

    expected_d128_tree = [16, 8, 4, 2, 1, 2, 1]
    assert (
        _shfl_offsets(
            qpf._fused_short_conv_norm_fwd_kernel,
            sc_fwd_sig,
            {
                "H_KV": 8,
                "D": 128,
                "K": 4,
                "BLOCK_S": 1,
                "IS_L2_CLIP": False,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "ACC_FP64": False,
            },
        )
        == expected_d128_tree
    )
    assert (
        _shfl_offsets(
            qpf._fused_dyn_short_conv_norm_fwd_kernel,
            dsc_fwd_sig,
            {
                "H_KV": 8,
                "D": 128,
                "K": 4,
                "BLOCK_S": 1,
                "IS_L2_CLIP": False,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "ACC_FP64": False,
            },
        )
        == expected_d128_tree
    )
    assert _shfl_offsets(
        qpf._fused_qrs_post_fwd_kernel,
        qrs_fwd_sig,
        {
            "H": 24,
            "D": 128,
            "D_REL": 16,
            "BLOCK_T": 1,
            "HAS_Q_SCALE": True,
            "HAS_R_SCALE": True,
            "HAS_LOG_SCALE": False,
            "ACC_FP64": False,
            "VEC8_Q": False,
            "VEC8_R": False,
            "S_DIVISIBLE": False,
        },
    ) == expected_d128_tree + [8, 4, 2, 1]
    qrs_bwd_sig = {
        "q_out_ptr": "*bf16",
        "dq_attn_ptr": "*bf16",
        "q_norm_ptr": "*fp32",
        "r_out_ptr": "*bf16",
        "dr_attn_ptr": "*bf16",
        "r_norm_ptr": "*fp32",
        "dsink_attn_ptr": "*bf16",
        "dogate_in_ptr": "*bf16",
        "qs_ptr": "*bf16",
        "rs_ptr": "*bf16",
        "pos_ptr": "*i32",
        "dq_out_ptr": "*bf16",
        "dr_out_ptr": "*bf16",
        "dsink_out_ptr": "*bf16",
        "dogate_out_ptr": "*bf16",
        "B": "i32",
        "S": "i32",
        "stride_dqb": "i32",
        "stride_dqs": "i32",
        "stride_drb": "i32",
        "stride_drs": "i32",
        "stride_dsb": "i32",
        "stride_dss": "i32",
        "stride_dgb": "i32",
        "stride_dgs": "i32",
        "stride_pos_b": "i32",
        "stride_pos_s": "i32",
        "q_threshold": "fp32",
        "r_threshold": "fp32",
        "log_alpha": "fp32",
        "log_n_floor": "fp32",
    }
    for copy_dg in (False, True):
        _check_kernel(
            f"qrs_bwd_log_dg{int(copy_dg)}_bt8_v1",
            qpf._fused_qrs_post_bwd_kernel,
            qrs_bwd_sig,
            {
                "H": 24,
                "D": 128,
                "D_REL": 16,
                "BLOCK_T": 8,
                "HAS_Q_SCALE": True,
                "HAS_R_SCALE": True,
                "HAS_LOG_SCALE": True,
                "WRITE_DSINK": True,
                "COPY_DOGATE": copy_dg,
                "ACC_FP64": False,
                "VEC8_Q": True,
                "VEC8_R": True,
                "VEC8_G": copy_dg,
                "S_DIVISIBLE": True,
            },
            attrs=_ptr_attrs(qrs_bwd_sig),
            require_vec128=True,
            max_u16=5,  # 1 elem/thr for qs(128/128), r(8*16/128), and scalar dsink; all Q/dOGate are LDG/STG.E.128
        )
    sc_bwd_sig = {
        "y_ptr": "*bf16",
        "dy_ptr": "*bf16",
        "stat_ptr": "*fp32",
        "w_ptr": "*fp32",
        "seq_ptr": "*i32",
        "cm_ptr": "*i8",
        "dx_ptr": "*bf16",
        "B": "i32",
        "S": "i32",
        "stride_dxb": "i32",
        "stride_dxs": "i32",
        "stride_seq_b": "i32",
        "stride_cm_b": "i32",
        "denom": "fp32",
        "threshold": "fp32",
    }
    sc_bwd_v2_sig = {
        "y_ptr": "*bf16",
        "dy_ptr": "*bf16",
        "stat_ptr": "*fp32",
        "w_ptr": "*fp32",
        "seq_ptr": "*i32",
        "cm_ptr": "*i8",
        "dx_ptr": "*bf16",
        "B": "i32",
        "S": "i32",
        "stride_dxb_u": "i32",
        "stride_dxs_u": "i32",
        "stride_seq_b": "i32",
        "stride_cm_b": "i32",
        "denom": "fp32",
        "threshold": "fp32",
    }
    for is_l2 in (True, False):
        _check_kernel(
            f"sc_bwd_{int(is_l2)}",
            qpf._fused_short_conv_norm_bwd_kernel,
            sc_bwd_sig,
            {
                "H_KV": 8,
                "D": 128,
                "K": 4,
                "BLOCK_S": 8,
                "IS_L2_CLIP": is_l2,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": True,
                "ACC_FP64": False,
            },
        )
        _check_kernel(
            f"sc_bwd_v2_{int(is_l2)}",
            qpf._fused_short_conv_norm_bwd_v2_kernel,
            sc_bwd_v2_sig,
            {
                "H_KV": 8,
                "D": 128,
                "CHUNK_S": 16,
                "IS_L2_CLIP": is_l2,
                "HAS_SEQ_IDX": True,
                "HAS_CONV_MASK": False,
                "VEC8": True,
                "ACC_FP64": False,
            },
            nw=1,
            attrs=_ptr_attrs(sc_bwd_v2_sig),
            require_vec128=True,
        )
    sig_bwd_sig = {
        "x_ptr": "*bf16",
        "g_ptr": "*bf16",
        "dout_ptr": "*bf16",
        "dx_ptr": "*bf16",
        "dg_ptr": "*bf16",
        "N": "i32",
        "D": "i32",
        "stride_dg_row": "i32",
    }
    _check_kernel(
        "sigmoid_bwd_direct_vec",
        qpf._sigmoid_gate_bwd_direct_kernel,
        sig_bwd_sig,
        {"BLOCK_D": 1024, "VEC8": True},
        attrs=_ptr_attrs(sig_bwd_sig),
        require_vec128=True,
    )


def test_fused_packed_qkv_post_autograd_and_cache_keying_triton_interpret() -> None:
    """Verify _FusedPackedQKVPostFn (4-way/6-way, sliding/full, LoRA, COPY_DOGATE, None grads) + include_kv cache."""
    script = r"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import halo.models.families.inkling2 as ink2
from halo.models.families.inkling2_exact_adjoints import (
    _get_frozen_short_conv_weights,
    apply_compact_dynamic_short_conv,
    apply_frozen_short_conv,
    apply_output_reused_l2_clip,
    apply_output_reused_unweighted_rms_norm,
)

torch.manual_seed(1337)
B, S, HID, H, H_KV, D, D_REL, R, K = 2, 12, 64, 4, 2, 32, 16, 8, 4
W_q, W_r, W_s, W_g, W_k, W_v = H * D, H * D_REL, H, H * D, H_KV * D, H_KV * D

def _check(tag, got, ref):
    cos = F.cosine_similarity(got.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
    diff = (got.float() - ref.float()).abs().max().item()
    assert cos >= 0.99999 and diff <= 1e-4, f"{tag}: cos={cos} max_diff={diff}"

for mode, same_qkv, is_dyn in (
    ("sliding_6way", True, False),
    ("sliding_4way", False, False),
    ("full_6way", True, True),
):
    splits = (W_q, W_r, W_s, W_g, W_k, W_v) if same_qkv else (W_q, W_r, W_s, W_g)
    lora_idx = (0, 4, 5) if same_qkv else (0,)
    w_tot = sum(splits)
    scaling = 2.0

    x = torch.randn(B, S, HID, dtype=torch.float32)
    w_cat = torch.randn(w_tot, HID, dtype=torch.float32) * 0.1
    a_ws = [torch.randn(R, HID, dtype=torch.float32) * 0.1 for _ in lora_idx]
    b_ws = [torch.randn(splits[i], R, dtype=torch.float32) * 0.1 for i in lora_idx]
    qs = torch.randn(H, D) * 0.3 + 1.0
    rs = torch.randn(H, D_REL) * 0.3 + 1.0
    pos = torch.arange(S, dtype=torch.int32).unsqueeze(0).expand(B, S).contiguous()
    seq_idx = torch.tensor([[0]*5 + [1]*7, [0]*8 + [1]*4], dtype=torch.int32)
    q_thr, r_thr, la, lf, eps = 4.0, 2.5, 0.1, 8192.0, 1e-6

    wk = torch.randn(W_k, 1, K) * 0.2
    wv = torch.randn(W_v, 1, K) * 0.2
    wk_u, _ = _get_frozen_short_conv_weights(wk)
    wv_u, _ = _get_frozen_short_conv_weights(wv)
    sw_k = torch.randn(K, W_k) * 0.2
    sw_v = torch.randn(K, W_v) * 0.2
    dw_k = torch.randn(B, S, H_KV, K) * 0.2
    dw_v = torch.randn(B, S, H_KV, K) * 0.2

    dq = torch.randn(B, H, S, D)
    dr = torch.randn(B, S, H, D_REL)
    ds = torch.randn(B, H, S, 1)
    dg = torch.randn(B, S, W_g)
    dk = torch.randn(B, H_KV, S, D)
    dv = torch.randn(B, H_KV, S, D)

    # Reference unfused path
    x_r = x.clone().requires_grad_(True)
    ab_r = []
    for a, b in zip(a_ws, b_ws, strict=True):
        ab_r.extend([a.clone().requires_grad_(True), b.clone().requires_grad_(True)])
    outs_r = ink2._FusedPackedBaseAndLoraFn.apply(x_r, w_cat, splits, lora_idx, scaling, *ab_r)
    q_r = apply_output_reused_l2_clip(outs_r[0].view(B, S, H, D), qs, q_thr, pos if is_dyn else None, la if is_dyn else 0.0, lf if is_dyn else 1.0).transpose(1, 2)
    r_r = apply_output_reused_l2_clip(outs_r[1].view(B, S, H, D_REL), rs, r_thr, pos if is_dyn else None, la if is_dyn else 0.0, lf if is_dyn else 1.0)
    s_r = outs_r[2].transpose(1, 2).unsqueeze(-1).contiguous()
    g_r = outs_r[3].contiguous()
    loss_r = (q_r * dq).sum() + (r_r * dr).sum() + (s_r * ds).sum() + (g_r * dg).sum()
    dw_k_r = dw_v_r = None
    if same_qkv:
        if is_dyn:
            dw_k_r = dw_k.clone().requires_grad_(True)
            dw_v_r = dw_v.clone().requires_grad_(True)
            kc_r = apply_compact_dynamic_short_conv(outs_r[4], dw_k_r, sw_k, seq_idx, None)
            vc_r = apply_compact_dynamic_short_conv(outs_r[5], dw_v_r, sw_v, seq_idx, None)
        else:
            kc_r = apply_frozen_short_conv(outs_r[4], wk, seq_idx, None)
            vc_r = apply_frozen_short_conv(outs_r[5], wv, seq_idx, None)
        k_r = apply_output_reused_l2_clip(kc_r.view(B, S, H_KV, D), None, q_thr).transpose(1, 2)
        v_r = apply_output_reused_unweighted_rms_norm(vc_r.view(B, S, H_KV, D), eps).transpose(1, 2)
        loss_r = loss_r + (k_r * dk).sum() + (v_r * dv).sum()
    loss_r.backward()

    # Fused path
    x_f = x.clone().requires_grad_(True)
    ab_f = []
    for a, b in zip(a_ws, b_ws, strict=True):
        ab_f.extend([a.clone().requires_grad_(True), b.clone().requires_grad_(True)])
    dw_k_f = dw_k.clone().requires_grad_(True) if (same_qkv and is_dyn) else None
    dw_v_f = dw_v.clone().requires_grad_(True) if (same_qkv and is_dyn) else None
    conv_spec = (
        (is_dyn, H_KV, K, q_thr, eps, sw_k if is_dyn else wk, sw_v if is_dyn else wv,
         None if is_dyn else wk_u, None if is_dyn else wv_u, seq_idx, seq_idx, None)
        if same_qkv else None
    )
    q_f, r_f, s_f, g_f, k_f, v_f = ink2._FusedPackedQKVPostFn.apply(
        x_f, w_cat, splits, lora_idx, scaling, qs, rs, pos if is_dyn else None,
        conv_spec, dw_k_f, dw_v_f, (q_thr, r_thr, la if is_dyn else 0.0, lf), *ab_f,
    )
    loss_f = (q_f * dq).sum() + (r_f * dr).sum() + (s_f * ds).sum() + (g_f * dg).sum()
    if same_qkv:
        loss_f = loss_f + (k_f * dk).sum() + (v_f * dv).sum()
    loss_f.backward()

    _check(f"{mode}_q", q_f, q_r)
    _check(f"{mode}_r", r_f, r_r)
    _check(f"{mode}_s", s_f, s_r)
    _check(f"{mode}_g", g_f, g_r)
    _check(f"{mode}_dx", x_f.grad, x_r.grad)
    for idx_ab, (gf, gr) in enumerate(zip(ab_f, ab_r, strict=True)):
        _check(f"{mode}_ab_{idx_ab}", gf.grad, gr.grad)
    if same_qkv:
        _check(f"{mode}_k", k_f, k_r)
        _check(f"{mode}_v", v_f, v_r)
        if is_dyn:
            _check(f"{mode}_ddw_k", dw_k_f.grad, dw_k_r.grad)
            _check(f"{mode}_ddw_v", dw_v_f.grad, dw_v_r.grad)

# Verify partial None grads (e.g. only q_f receives gradient, ogate/sinks/r are None) don't crash!
x_p = x.clone().requires_grad_(True)
ab_p = [a_ws[0].clone().requires_grad_(True), b_ws[0].clone().requires_grad_(True)]
q_p, _, _, _, _, _ = ink2._FusedPackedQKVPostFn.apply(
    x_p, w_cat[:W_q+W_r+W_s+W_g], (W_q, W_r, W_s, W_g), (0,), scaling, qs, rs, None,
    None, None, None, (q_thr, r_thr, 0.0, lf), *ab_p,
)
q_p.sum().backward()
assert x_p.grad is not None and ab_p[0].grad is not None and ab_p[1].grad is not None

# Verify _get_packed_attn_projs caches include_kv=False and include_kv=True independently without thrashing!
class _DummyAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Module(); self.q_proj.linear = nn.Linear(16, 16, bias=False)
        self.k_proj = nn.Module(); self.k_proj.linear = nn.Linear(16, 8, bias=False)
        self.v_proj = nn.Module(); self.v_proj.linear = nn.Linear(16, 8, bias=False)
        self.relative_position_bias = nn.Module(); self.relative_position_bias.linear = nn.Linear(16, 8, bias=False)
        self.sink_proj = nn.Linear(16, 4, bias=False)
        self.o_proj = nn.Module(); self.o_proj.gate_proj = nn.Linear(16, 16, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

da = _DummyAttn()
p4 = ink2._get_packed_attn_projs(da, include_kv=False)
p6 = ink2._get_packed_attn_projs(da, include_kv=True)
assert p4 is not None and p6 is not None
assert ink2._get_packed_attn_projs(da, include_kv=False)[0] is p4[0]
assert ink2._get_packed_attn_projs(da, include_kv=True)[0] is p6[0]
print("AUTOGRAD_AND_CACHE_OK")
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"TRITON_INTERPRET autograd test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "AUTOGRAD_AND_CACHE_OK" in res.stdout


def test_qkv_post_fuse_default_1row_and_loop_lora_parity() -> None:
    """Verify default 1-row (0-ULP reduction tree) kernels on full Inkling2Loop+LoRA (incl. r_proj LoRA) across 3 loop passes."""
    script = r"""
import torch
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
import halo.models.families.inkling2 as ink2

torch.manual_seed(7)
cfg = Inkling2LoopTextConfig(
    vocab_size=128, unpadded_vocab_size=128, hidden_size=64, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    d_rel=8, rel_extent=16, sliding_window_size=16, local_layer_ids=[0, 1, 2, 4],
    sconv_kernel_size=4, n_layers_per_attn_res_block=2,
    n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=0,
    moe_intermediate_size=32, intermediate_size=32,
    qk_l2_clip_threshold=1.5, rel_l2_clip_threshold=1.0,
    log_scaling_alpha=0.1, log_scaling_n_floor=8,
    loop_config={"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
)
cfg._attn_implementation = "eager"
ink2.apply_inkling2_patches()
model = Inkling2LoopForCausalLM(cfg).float()
with torch.no_grad():
    for name, p in model.named_parameters():
        if any(k in name for k in ("scale", "static_weight", "conv1d", "weight_proj", "proj")):
            p.normal_(0.0, 0.5)
lora_cfg = LoraConfig(
    r=4, lora_alpha=8,
    target_modules=["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "relative_position_bias.linear"],
    bias="none",
)
model = get_peft_model(model, lora_cfg)
with torch.no_grad():
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.normal_(0.0, 0.2)

checked = [0]
def wrap_attn(attn):
    orig = attn.forward
    def hooked(hidden_states, attention_mask=None, relative_distance=None, conv_mask=None, cache=None, key_hidden_states=None, value_hidden_states=None, cache_offset=0, **kwargs):
        khs = hidden_states if key_hidden_states is None else key_hidden_states
        vhs = hidden_states if value_hidden_states is None else value_hidden_states
        same_qkv = (khs is hidden_states) and (vhs is hidden_states)
        w_cat, splits, loras = ink2._get_packed_attn_projs(attn, include_kv=same_qkv)
        b_size, s_len = hidden_states.shape[:2]
        pos = kwargs["position_ids"]
        rpb = attn.relative_position_bias

        outs = ink2._apply_packed_base_and_lora(hidden_states, w_cat, splits, loras)
        q_u = attn.q_proj.norm(outs[0].view(b_size, s_len, -1, attn.q_proj.head_dim), pos).transpose(1, 2)
        r_u = rpb.norm(outs[1].view(b_size, s_len, rpb.num_heads, -1), pos)
        s_u = outs[2].transpose(1, 2).unsqueeze(-1).contiguous()
        g_u = outs[3]
        if same_qkv:
            k_u = attn.k_proj.norm(attn.k_proj.sconv(outs[4], khs, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs).view(b_size, s_len, -1, attn.k_proj.head_dim)).transpose(1, 2)
            v_u = attn.v_proj.norm(attn.v_proj.sconv(outs[5], vhs, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs).view(b_size, s_len, -1, attn.v_proj.head_dim)).transpose(1, 2)
        else:
            k_u = attn.k_proj(khs, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
            v_u = attn.v_proj(vhs, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

        active_indices = tuple(i for i, spec in enumerate(loras) if spec is not None)
        q_scale, r_scale, pos_arg, qrs_meta = ink2._extract_qrs_post_spec(attn, b_size, s_len, pos)
        conv_spec = dw_k = dw_v = None
        if same_qkv:
            k_sp = ink2._extract_kv_conv_norm_spec(attn.k_proj, is_key=True, b_size=b_size, s_len=s_len, conv_mask=conv_mask)
            v_sp = ink2._extract_kv_conv_norm_spec(attn.v_proj, is_key=False, b_size=b_size, s_len=s_len, conv_mask=conv_mask)
            is_dyn_kv, h_kv, k_size, k_thr, k_w, k_w_use, k_seq = k_sp
            _, _, _, v_eps, v_w, v_w_use, v_seq = v_sp
            if is_dyn_kv:
                dw_k = attn.k_proj.sconv.weight_proj(khs).float().view(b_size, s_len, h_kv, k_size)
                dw_v = attn.v_proj.sconv.weight_proj(vhs).float().view(b_size, s_len, h_kv, k_size)
            conv_spec = (is_dyn_kv, h_kv, k_size, k_thr, v_eps, k_w, v_w, k_w_use, v_w_use, k_seq, v_seq, conv_mask)
        ab_weights = [w for i in active_indices for w in (loras[i][0].weight, loras[i][1].weight)]
        q_f, r_f, s_f, g_f, k_f, v_f = ink2._FusedPackedQKVPostFn.apply(
            hidden_states, w_cat, splits, active_indices, loras[active_indices[0]][2],
            q_scale, r_scale, pos_arg, conv_spec, dw_k, dw_v, qrs_meta, *ab_weights,
        )
        if not same_qkv:
            k_sp = ink2._extract_kv_conv_norm_spec(attn.k_proj, is_key=True, b_size=b_size, s_len=s_len, conv_mask=conv_mask)
            is_dyn_k, h_kv, k_size, k_thr, k_w, k_w_use, k_seq = k_sp
            k_raw_s = attn.k_proj.linear(khs)
            k_f = (
                ink2._FusedDynShortConvNormFn.apply(k_raw_s, attn.k_proj.sconv.weight_proj(khs).float().view(b_size, s_len, h_kv, k_size), k_w, k_seq, conv_mask, True, k_thr)
                if is_dyn_k
                else ink2._FusedShortConvNormFn.apply(k_raw_s, k_w_use, k_w, k_seq, conv_mask, True, h_kv, k_thr)
            )
            v_sp = ink2._extract_kv_conv_norm_spec(attn.v_proj, is_key=False, b_size=b_size, s_len=s_len, conv_mask=conv_mask)
            is_dyn_v, h_kv, k_size, v_eps, v_w, v_w_use, v_seq = v_sp
            v_raw_s = attn.v_proj.linear(vhs)
            v_f = (
                ink2._FusedDynShortConvNormFn.apply(v_raw_s, attn.v_proj.sconv.weight_proj(vhs).float().view(b_size, s_len, h_kv, k_size), v_w, v_seq, conv_mask, False, v_eps)
                if is_dyn_v
                else ink2._FusedShortConvNormFn.apply(v_raw_s, v_w_use, v_w, v_seq, conv_mask, False, h_kv, v_eps)
            )
        for tag, a, b in (("q", q_f, q_u), ("r", r_f, r_u), ("s", s_f, s_u), ("g", g_f, g_u), ("k", k_f, k_u), ("v", v_f, v_u)):
            diff = (a - b).abs().max().item()
            assert diff <= 1e-5, f"{tag} mismatch {diff}"
        checked[0] += 1
        return orig(hidden_states, attention_mask=attention_mask, relative_distance=relative_distance, conv_mask=conv_mask, cache=cache, key_hidden_states=key_hidden_states, value_hidden_states=value_hidden_states, cache_offset=cache_offset, **kwargs)
    attn.forward = hooked

for layer in model.base_model.model.model.layers:
    wrap_attn(layer.self_attn)

with torch.no_grad():
    # Case 1: B=1 packed multi-doc (pos crosses floor=8)
    model(
        input_ids=torch.randint(0, 128, (1, 14)),
        attention_mask=torch.ones((1, 14), dtype=torch.long),
        position_ids=torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long),
    )
    # Case 2: B=2 broadcast position_ids [1, S] + padded conv_mask
    am = torch.ones((2, 12), dtype=torch.long)
    am[0, -2:] = 0
    model(
        input_ids=torch.randint(0, 128, (2, 12)),
        attention_mask=am,
        position_ids=torch.arange(12, dtype=torch.long).unsqueeze(0),
    )
assert checked[0] == 20, f"Expected 20 layer calls across 2 forwards, got {checked[0]}"
print("LOOP_LORA_PARITY_OK")
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Loop LoRA parity test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "LOOP_LORA_PARITY_OK" in res.stdout


def test_fused_qkv_post_token_threshold_gate(monkeypatch) -> None:
    """Fused post-QKV runs from 1024 tokens (1k..32k); `HALO_FUSED_QKV_POST_MIN_TOKENS` raises the floor to 2048."""
    monkeypatch.delenv("HALO_FUSED_QKV_POST_MIN_TOKENS", raising=False)
    assert not ink2._should_use_fused_qkv_post(1023)
    assert ink2._should_use_fused_qkv_post(1024)
    assert ink2._should_use_fused_qkv_post(2047)
    assert ink2._should_use_fused_qkv_post(2048)
    assert ink2._should_use_fused_qkv_post(4096)
    assert ink2._should_use_fused_qkv_post(1024 * 8)
    assert ink2._should_use_fused_qkv_post(2048 * 5)
    monkeypatch.setenv("HALO_FUSED_QKV_POST_MIN_TOKENS", "2048")
    assert not ink2._should_use_fused_qkv_post(1024)
    assert ink2._should_use_fused_qkv_post(2048)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
