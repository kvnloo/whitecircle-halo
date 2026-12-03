"""CPU tests for Wave 5 exact MoE fixes: high-occupancy absmax, MXFP8 down_proj W8A8, and exact router linear."""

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

import halo.kernels.sm120_nvfp4_grouped_mm as gmm
import halo.kernels.sm120_router_linear as rl


def test_mxfp8_w8a8_fwd_allows_default_full_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default HALO_MXFP8_W8A8_FWD='auto' keeps gate_up in W8A8 at all sizes and gates down_proj to total_m >= 16384."""
    monkeypatch.delenv("HALO_MXFP8_W8A8_FWD", raising=False)
    # gate_up: out=2304, in=2304, has_a_idx=True; down_proj: out=2304, in=1152, has_a_idx=False
    assert gmm._mxfp8_w8a8_fwd_allows(2304, 2304, True)
    assert gmm._mxfp8_w8a8_fwd_allows(2304, 1152, False)
    assert gmm._mxfp8_w8a8_fwd_allows(2304, 2304, True, total_m=8192)
    assert not gmm._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=8192)
    assert not gmm._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=16383)
    assert gmm._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=16384)
    assert gmm._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=32768)

    monkeypatch.setenv("HALO_MXFP8_W8A8_FWD", "full")
    assert gmm._mxfp8_w8a8_fwd_allows(2304, 2304, True, total_m=8192)
    assert gmm._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=8192)

    monkeypatch.setenv("HALO_MXFP8_W8A8_FWD", "gate_up")
    assert gmm._mxfp8_w8a8_fwd_allows(2304, 2304, True, total_m=32768)
    assert not gmm._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=32768)

    monkeypatch.setenv("HALO_MXFP8_W8A8_FWD", "off")
    assert not gmm._mxfp8_w8a8_fwd_allows(2304, 2304, True, total_m=32768)
    assert not gmm._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=32768)
    assert rl._SM120_EXACT_ROUTER_MIN_TOKENS == 2048


def test_weighted_absmax_and_router_sm120_cuobjdump_zero_spill() -> None:
    """Offline sm_120 CUBIN audit: STACK:0, LOCAL:0, approx:0 across absmax and exact router kernels."""
    target = GPUTarget("cuda", 120, 64)

    def _audit(
        tag: str,
        fn,
        sig: dict[str, str],
        consts: dict,
        *,
        num_warps: int,
        num_stages: int,
        max_reg: int,
        require_ptx: str | None = None,
        check_no_approx: bool = True,
    ) -> None:
        compiled = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": num_warps, "num_stages": num_stages},
        )
        ptx = compiled.asm["ptx"]
        if check_no_approx:
            assert not re.findall(r"rsqrt\.approx|sqrt\.approx|div\.approx", ptx), f"{tag}: unexpected approx instruction"
        if require_ptx is not None:
            assert require_ptx in ptx, f"{tag}: missing expected Tensor Core PTX '{require_ptx}'"
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
        m_reg = re.search(r"REG:(\d+)", out)
        m_stk = re.search(r"STACK:(\d+)", out)
        m_loc = re.search(r"LOCAL:(\d+)", out)
        assert m_stk and int(m_stk.group(1)) == 0, f"{tag}: STACK spill:\n{out}"
        assert m_loc and int(m_loc.group(1)) == 0, f"{tag}: LOCAL spill:\n{out}"
        assert m_reg and int(m_reg.group(1)) <= max_reg, f"{tag}: REG={m_reg.group(1) if m_reg else '?'} > {max_reg}"

    for k, br, bk in ((768, 8, 1024), (1152, 8, 1024), (1152, 1, 1024), (512, 8, 512)):
        _audit(
            f"absmax_K{k}_R{br}",
            gmm._weighted_absmax_i32_kernel,
            {"x_ptr": "*bf16", "row_weights_ptr": "*fp32", "out_i32_ptr": "*i32", "n_rows": "i32"},
            {"K": k, "BLOCK_ROWS": br, "BLOCK_K": bk, "HAS_ROW_WEIGHT": True},
            num_warps=4,
            num_stages=2,
            max_reg=48,
        )

    for x_bf16, w_bf16, bm, bn, nw, max_reg in (
        (True, True, 16, 32, 4, 96),
        (True, True, 32, 32, 4, 128),
        (True, True, 64, 64, 8, 176),
        (True, False, 32, 32, 4, 168),
        (False, True, 32, 32, 4, 168),
    ):
        _audit(
            f"router_fwd_{int(x_bf16)}_{int(w_bf16)}_{bm}x{bn}",
            rl._router_exact_fwd_kernel,
            {
                "x_ptr": "*bf16" if x_bf16 else "*fp32",
                "w_ptr": "*bf16" if w_bf16 else "*fp32",
                "out_ptr": "*fp32",
                "N": "i32",
                "E": "i32",
                "K": "i32",
                "stride_xm": "i32",
                "stride_xk": "i32",
                "stride_we": "i32",
                "stride_wk": "i32",
            },
            {
                "X_IS_BF16": x_bf16,
                "W_IS_BF16": w_bf16,
                "EVEN_K": True,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "BLOCK_K": 64,
                "INTERPRET_MODE": False,
            },
            num_warps=nw,
            num_stages=3,
            max_reg=max_reg,
            require_ptx="f32.bf16.bf16.f32",
        )

    _audit(
        "router_bwd_dx_32x64",
        rl._router_tf32_bwd_dx_kernel,
        {
            "dl_ptr": "*fp32",
            "w_ptr": "*bf16",
            "dx_ptr": "*bf16",
            "N": "i32",
            "E": "i32",
            "K": "i32",
            "stride_we": "i32",
            "stride_wk": "i32",
        },
        {"EVEN_E": True, "BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32},
        num_warps=4,
        num_stages=3,
        max_reg=144,
        require_ptx="f32.tf32.tf32.f32",
    )

    _audit(
        "softcapped_glu_bwd_nvfp4_hw_tanh",
        gmm._fused_softcapped_glu_bwd_varlen_nvfp4_kernel,
        {
            "gu_ptr": "*fp8e4nv",
            "gu_sc_ptr": "*fp16",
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
        },
        {
            "K": 1152,
            "NUM_EXPERTS": 128,
            "NUM_PROGS": 752,
            "SAVED_FP8_GU": True,
            "HAS_ROW_WEIGHT": True,
            "USE_G_RATIO": True,
            "USE_MS_EDEN": False,
            "USE_PTX": True,
        },
        num_warps=8,
        num_stages=2,
        max_reg=96,
        require_ptx="tanh.approx.f32",
    )

    for use_hw_tanh in (False, True):
        _audit(
            f"softcapped_glu_fwd_nvfp4_hw{int(use_hw_tanh)}",
            gmm._fused_softcapped_glu_varlen_nvfp4_kernel,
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
                "PREPACK_BWD_MAP": False,
                "USE_PTX": True,
                "USE_HW_TANH": use_hw_tanh,
            },
            num_warps=8,
            num_stages=2,
            max_reg=128,
            require_ptx="tanh.approx.f32" if use_hw_tanh else None,
            check_no_approx=False,
        )


def test_weighted_absmax_and_exact_router_triton_interpret_parity() -> None:
    """Subprocess TRITON_INTERPRET=1 exact 0-ULP absmax & exact-FP32 router forward/backward parity."""
    script = r"""
import os
import torch
import torch.nn.functional as F
import halo.kernels.sm120_nvfp4_grouped_mm as gmm
import halo.kernels.sm120_router_linear as rl

torch.manual_seed(2026)

# 1. Exact 0-ULP bit-identical _weighted_absmax_i32_kernel across non-aligned row counts & K values.
for k in (256, 512, 768, 1152):
    for n_rows in (1, 7, 13, 37):
        x = (torch.randn(n_rows, k, dtype=torch.bfloat16) * 1.7)
        rw = (torch.randn(n_rows, dtype=torch.float32) * 0.8)
        for use_rw in (True, False):
            got_i32 = gmm._launch_weighted_absmax_i32(x, rw if use_rw else None, num_sms=4)
            got_f32 = got_i32.view(torch.float32).item()
            row_max = x.float().abs().amax(dim=1)
            if use_rw:
                row_max = row_max * rw.float().abs()
            ref_f32 = row_max.amax().item()
            assert got_f32 == ref_f32, f"absmax mismatch K={k} rows={n_rows} rw={use_rw}: {got_f32} != {ref_f32}"

# 2. Exact router linear forward & backward across all 4 dtype pairs + frozen/trainable weight.
for x_dtype, w_dtype in (
    (torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.bfloat16),
    (torch.float32, torch.float32),
):
    for w_req_grad in (False, True):
        n_rows, k_dim, e_dim = 37, 128, 32
        x0 = (torch.randn(n_rows, k_dim, dtype=x_dtype) * 0.5)
        w0 = (torch.randn(e_dim, k_dim, dtype=w_dtype) * 0.2)
        dl = torch.randn(n_rows, e_dim, dtype=torch.float32) * 0.3

        assert rl.can_use_sm120_exact_router_linear(x0, w0)

        x_ref = x0.clone().requires_grad_(True)
        w_ref = w0.clone().requires_grad_(w_req_grad)
        y_ref = F.linear(x_ref.float(), w_ref.float())
        targets_ref = [x_ref, w_ref] if w_req_grad else [x_ref]
        grads_ref = torch.autograd.grad(y_ref, targets_ref, grad_outputs=dl)

        x_got = x0.clone().requires_grad_(True)
        w_got = w0.clone().requires_grad_(w_req_grad)
        y_got = rl.sm120_exact_router_linear(x_got, w_got)
        targets_got = [x_got, w_got] if w_req_grad else [x_got]
        grads_got = torch.autograd.grad(y_got, targets_got, grad_outputs=dl)

        assert y_got.dtype == torch.float32
        max_fwd = (y_got - y_ref).abs().max().item()
        tol_fwd = 1e-5 if (x_dtype == torch.bfloat16 and w_dtype == torch.bfloat16) else 5e-4
        assert max_fwd <= tol_fwd, f"fwd diff {max_fwd} > {tol_fwd} for ({x_dtype}, {w_dtype})"
        # Verify 0 top-8 routing flips!
        top_ref = torch.topk(torch.sigmoid(y_ref), 8, dim=-1).indices.sort(dim=-1).values
        top_got = torch.topk(torch.sigmoid(y_got), 8, dim=-1).indices.sort(dim=-1).values
        assert torch.equal(top_ref, top_got), f"top-8 routing flip for ({x_dtype}, {w_dtype})"

        assert grads_got[0].dtype == x_dtype
        cos_dx = F.cosine_similarity(grads_got[0].float().reshape(1, -1), grads_ref[0].float().reshape(1, -1)).item()
        assert cos_dx >= 0.9999, f"dx cos={cos_dx} for ({x_dtype}, {w_dtype})"
        if w_req_grad:
            assert grads_got[1].dtype == w_dtype
            cos_dw = F.cosine_similarity(grads_got[1].float().reshape(1, -1), grads_ref[1].float().reshape(1, -1)).item()
            assert cos_dw >= 0.99999, f"dw cos={cos_dw} for ({x_dtype}, {w_dtype})"

# 3. Exact 0-ULP bit-for-bit parity of power-of-2 inv_step _sr_e2m1_f32 vs division formula!
import triton
import triton.language as tl

@triton.jit
def _test_sr_kernel(x_ptr, u_ptr, out_ptr):
    offs = tl.arange(0, 1024)
    x = tl.load(x_ptr + offs)
    u = tl.load(u_ptr + offs)
    tl.store(out_ptr + offs, gmm._sr_e2m1_f32(x, u))

x_sr = torch.cat([
    torch.tensor([-7.0, -6.0, -4.0, -2.5, -2.0, -1.5, -0.5, -0.0, 0.0, 0.25, 0.5, 1.5, 2.0, 3.0, 4.0, 5.99, 6.0, 8.0]),
    torch.randn(1024 - 18) * 3.0,
])
u_sr = torch.rand(1024)
u_sr[:6] = 0.0
u_sr[6:12] = 0.999999
out_sr = torch.empty_like(x_sr)
_test_sr_kernel[(1,)](x_sr, u_sr, out_sr)
ax = x_sr.abs()
step = torch.where(ax < 2.0, 0.5, torch.where(ax < 4.0, 1.0, 2.0))
lo = torch.floor(ax / step) * step
prob = (ax - lo) / step
q_mag = torch.where(ax >= 6.0, 6.0, torch.where(u_sr < prob, lo + step, lo))
ref_sr = torch.where(x_sr < 0.0, -q_mag, q_mag)
assert torch.equal(out_sr, ref_sr), f"SR E2M1 mismatch max={(out_sr - ref_sr).abs().max().item()}"

os.environ["HALO_SM120_EXACT_ROUTER"] = "0"
assert not rl.can_use_sm120_exact_router_linear(torch.randn(16, 64, dtype=torch.bfloat16), torch.randn(16, 64, dtype=torch.bfloat16))
print("W5_MOE_EXACT_PARITY_OK")
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
        tf.write(script)
        script_path = tf.name
    try:
        res = subprocess.run([sys.executable, script_path], env=env, capture_output=True, text=True, check=False)
    finally:
        os.unlink(script_path)
    assert res.returncode == 0, f"W5 MoE exact parity test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "W5_MOE_EXACT_PARITY_OK" in res.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
