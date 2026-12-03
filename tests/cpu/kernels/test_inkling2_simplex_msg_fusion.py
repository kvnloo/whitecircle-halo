"""CPU exact-math, guard, and offline ``sm_120`` SASS tests for fused Simplex MessageGate + RMSNorm."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.nn as nn
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile

from halo.models.families import inkling2 as ink
from halo.models.families import inkling2_simplex_msg as sm


def _audit_cubin(
    fn,
    sig: dict[str, str],
    consts: dict,
    ptr_count: int,
    num_warps: int,
    num_stages: int = 2,
) -> dict[str, int]:
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(ptr_count)}
    src = ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
    compiled = triton_compile(
        src,
        target=GPUTarget("cuda", 120, 64),
        options={"num_warps": num_warps, "num_stages": num_stages},
    )
    ptx = compiled.asm["ptx"]
    ptx_approx = len(re.findall(r"(?:rsqrt|rcp|sqrt)\.approx", ptx))
    cuobj = "/usr/local/cuda/bin/cuobjdump"
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(compiled.asm["cubin"])
        cubin_path = pathlib.Path(f.name)
    try:
        res_out = subprocess.check_output([cuobj, "-res-usage", str(cubin_path)], text=True)
        sass = subprocess.check_output([cuobj, "-sass", str(cubin_path)], text=True)
    finally:
        cubin_path.unlink(missing_ok=True)
    reg = int(re.search(r"REG:(\d+)", res_out).group(1))
    stack = int(re.search(r"STACK:(\d+)", res_out).group(1))
    local = int(re.search(r"LOCAL:(\d+)", res_out).group(1))
    stl = len(re.findall(r"\bSTL\b", sass))
    ldl = len(re.findall(r"\bLDL\b", sass))
    ldg128 = len(re.findall(r"\bLDG\.E\.128\b", sass))
    stg128 = len(re.findall(r"\bSTG\.E\.128\b", sass))
    lu16 = len(re.findall(r"\bLDG\.E\.U16\b", sass))
    return {
        "reg": reg,
        "stack": stack,
        "local": local,
        "stl": stl,
        "ldl": ldl,
        "ptx_approx": ptx_approx,
        "ldg128": ldg128,
        "stg128": stg128,
        "lu16": lu16,
    }


def test_sm120_sass_zero_spill_zero_approx_vectorized() -> None:
    """All production ``sm_120`` CUBINs must compile with STACK:0 LOCAL:0 STL:0 LDL:0 approx:0 and 128-bit vector IO."""
    if not pathlib.Path("/usr/local/cuda/bin/cuobjdump").exists():
        pytest.skip("cuobjdump unavailable")

    sig_unw = {
        "h_ptr": "*fp32",
        "out_ptr": "*bf16",
        "inv_r_ptr": "*fp32",
        "M_ROWS": "i32",
        "eps": "fp32",
    }
    st = _audit_cubin(
        sm._unweighted_rms_norm_cast_kernel,
        sig_unw,
        {"H": 2304, "BLOCK_H": 4096, "SINGLE_TILE": True, "ACC_FP64": False},
        ptr_count=3,
        num_warps=8,
    )
    assert st["stack"] == 0 and st["local"] == 0 and st["stl"] == 0 and st["ldl"] == 0
    assert st["ptx_approx"] == 0 and st["ldg128"] > 0 and st["stg128"] > 0 and st["lu16"] == 0

    sig_fwd = {
        "fg_mg_ptr": "*bf16",
        "h_ptr": "*fp32",
        "u0_ptr": "*fp32",
        "u1_ptr": "*fp32",
        "alpha_ptr": "*fp32",
        "rms_w_ptr": "*bf16",
        "y0_ptr": "*bf16",
        "y1_ptr": "*bf16",
        "y2_ptr": "*bf16",
        "inv_r_ptr": "*fp32",
        "N": "i32",
        "stride_a_n": "i64",
        "stride_a_g": "i64",
        "rms_eps": "fp32",
    }
    sig_bwd = {
        "fg_mg_ptr": "*bf16",
        "h_ptr": "*fp32",
        "u0_ptr": "*fp32",
        "u1_ptr": "*fp32",
        "alpha_ptr": "*fp32",
        "rms_w_ptr": "*bf16",
        "inv_r_ptr": "*fp32",
        "dy0_ptr": "*bf16",
        "dy1_ptr": "*bf16",
        "dy2_ptr": "*bf16",
        "dfg_mg_ptr": "*bf16",
        "dh_epi_ptr": "*fp32",
        "du0_ptr": "*fp32",
        "du1_ptr": "*fp32",
        "g_alpha_ptr": "*fp32",
        "N": "i32",
        "stride_a_n": "i64",
        "stride_a_g": "i64",
    }

    for g, hs, rws in ((3, True, True), (3, False, False), (1, True, True)):
        st_f = _audit_cubin(
            sm._simplex_msg_gate_rmsnorm_fwd_kernel,
            sig_fwd,
            {"H": 2304, "G": g, "H_SHARED": hs, "RW_SHARED": rws, "BLOCK_H": 4096, "SINGLE_TILE": True, "ACC_FP64": False},
            ptr_count=10,
            num_warps=8,
        )
        assert st_f["stack"] == 0 and st_f["local"] == 0 and st_f["stl"] == 0 and st_f["ldl"] == 0
        assert st_f["ptx_approx"] == 0 and st_f["ldg128"] > 0 and st_f["stg128"] > 0 and st_f["lu16"] == 0

        st_b1 = _audit_cubin(
            sm._simplex_msg_gate_rmsnorm_bwd_kernel,
            sig_bwd,
            {
                "H": 2304,
                "G": g,
                "H_SHARED": hs,
                "RW_SHARED": rws,
                "BLOCK_H": 4096,
                "HAS_DY0": True,
                "HAS_DY1": g == 3,
                "HAS_DY2": g == 3,
                "ACC_FP64": False,
            },
            ptr_count=15,
            num_warps=8,
        )
        assert st_b1["stack"] == 0 and st_b1["local"] == 0 and st_b1["stl"] == 0 and st_b1["ldl"] == 0
        assert st_b1["ptx_approx"] == 0 and st_b1["ldg128"] > 0 and st_b1["stg128"] > 0 and st_b1["lu16"] == 0

        for bh in (512, 1024):
            st_b2 = _audit_cubin(
                sm._simplex_msg_gate_rmsnorm_bwd_2pass_kernel,
                sig_bwd,
                {
                    "H": 2304,
                    "G": g,
                    "H_SHARED": hs,
                    "RW_SHARED": rws,
                    "BLOCK_H": bh,
                    "HAS_DY0": True,
                    "HAS_DY1": g == 3,
                    "HAS_DY2": g == 3,
                    "ACC_FP64": False,
                },
                ptr_count=15,
                num_warps=4,
            )
            assert st_b2["stack"] == 0 and st_b2["local"] == 0 and st_b2["stl"] == 0 and st_b2["ldl"] == 0
            assert st_b2["ptx_approx"] == 0 and st_b2["ldg128"] > 0 and st_b2["stg128"] > 0 and st_b2["lu16"] == 0


def test_fused_rmsnorm_exact_parity_subprocess_interpret() -> None:
    """Verify exact FP64 (<1e-12), FP32 (<1e-5, cos>=0.999999), BF16, partial-None, and zero-out-save parity."""
    script = r"""
import torch
from halo.models.families import inkling2_simplex_msg as sm

def _cos(a, b):
    af, bf = a.double().reshape(-1), b.double().reshape(-1)
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0 if (af - bf).abs().max().item() == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom.item())

def _rel(a, b):
    af, bf = a.double(), b.double()
    return float((af - bf).abs().max().item() / max(bf.abs().max().item(), 1e-12))

def _ref_forward(h_cur, u0, u1, alpha_g, ghm_g, w_down_h, w_down_h_flat, w_fg, rms_w, gate_eps, rms_eps, out_dt, g_count, h_shared):
    n_tok, h_dim = u0.shape
    rank = ghm_g.shape[-1]
    acc_dt = torch.float64 if u0.dtype == torch.float64 else torch.float32
    if h_shared:
        h_c = h_cur.reshape(n_tok, h_dim).to(acc_dt)
        h_inv = torch.rsqrt(h_c.square().mean(dim=-1, keepdim=True) + gate_eps)
        h_norm = (h_c * h_inv).to(w_down_h.dtype)
        gh = torch.mm(h_norm, w_down_h).unsqueeze(0) if g_count == 1 else torch.mm(h_norm, w_down_h_flat).view(n_tok, g_count, rank).transpose(0, 1)
    else:
        h_c = h_cur.reshape(g_count, n_tok, h_dim).to(acc_dt)
        h_inv = torch.rsqrt(h_c.square().mean(dim=-1, keepdim=True) + gate_eps)
        h_norm = (h_c * h_inv).to(w_down_h.dtype)
        gh = torch.bmm(h_norm, w_down_h)
    gate_h = (gh + ghm_g.transpose(0, 1).to(gh.dtype)).to(w_fg.dtype)
    fg_mg = torch.mm(gate_h[0], w_fg).unsqueeze(0) if g_count == 1 else torch.bmm(gate_h, w_fg)
    fg = torch.tanh(fg_mg[..., :h_dim].to(acc_dt))
    mg = torch.tanh(fg_mg[..., h_dim:].to(acc_dt))
    ys = []
    for g in range(g_count):
        a = alpha_g[:, g:g+1].to(acc_dt)
        m = (1.0 - a) * u0.to(acc_dt) + a * u1.to(acc_dt)
        hg = h_c if h_shared else h_c[g]
        x = (1.0 - fg[g]) * hg + mg[g] * m
        ir = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + rms_eps)
        rw = rms_w.to(acc_dt) if rms_w.ndim == 1 else rms_w[g].to(acc_dt)
        ys.append(((x * ir) * rw).to(out_dt))
    return tuple(ys)

torch.manual_seed(42)
for acc_dt, w_dt, out_dt, tol_fwd, tol_bwd, min_cos in (
    (torch.float64, torch.float64, torch.float64, 1e-12, 1e-12, 0.999999999),
    (torch.float32, torch.float32, torch.float32, 1e-5, 1e-5, 0.999999),
    (torch.float32, torch.bfloat16, torch.bfloat16, 2e-2, 2e-2, 0.99995),
):
    for g_count, h_shared, h_dim in ((3, True, 72), (3, False, 64), (1, True, 72)):
        n_tok, rank = 11, 16
        h_shape = (n_tok, h_dim) if h_shared else (g_count, n_tok, h_dim)
        h_base = torch.randn(h_shape, dtype=acc_dt) * 0.8
        u0_base = torch.randn((n_tok, h_dim), dtype=acc_dt) * 0.7
        u1_base = torch.randn((n_tok, h_dim), dtype=acc_dt) * 0.7
        a_base = torch.sigmoid(torch.randn((n_tok, g_count), dtype=acc_dt))
        ghm_base = torch.randn((n_tok, g_count, rank), dtype=w_dt) * 0.4
        w_dh = torch.randn((h_dim, rank) if g_count == 1 else (g_count, h_dim, rank), dtype=w_dt) * 0.1
        w_dh_flat = w_dh if g_count == 1 else w_dh.permute(1, 0, 2).reshape(h_dim, g_count * rank).contiguous()
        w_fg = torch.randn((rank, 2 * h_dim) if g_count == 1 else (g_count, rank, 2 * h_dim), dtype=w_dt) * 0.1
        rms_w = torch.randn((h_dim,) if h_shared else (g_count, h_dim), dtype=w_dt) * 0.2 + 1.0
        dys = tuple(torch.randn((n_tok, h_dim), dtype=out_dt) * 0.6 for _ in range(g_count))

        # Reference
        h0 = h_base.clone().requires_grad_(True)
        u00 = u0_base.clone().requires_grad_(True)
        u10 = u1_base.clone().requires_grad_(True)
        a0 = a_base.clone().requires_grad_(True)
        g0 = ghm_base.clone().requires_grad_(True)
        ys_ref = _ref_forward(h0, u00, u10, a0, g0, w_dh, w_dh_flat, w_fg, rms_w, 1e-6, 1e-6, out_dt, g_count, h_shared)
        torch.autograd.backward(ys_ref, dys)
        ref_grads = (h0.grad, u00.grad, u10.grad, a0.grad, g0.grad)

        for bwd_bh in (None, 32):
            h1 = h_base.clone().requires_grad_(True)
            u01 = u0_base.clone().requires_grad_(True)
            u11 = u1_base.clone().requires_grad_(True)
            a1 = a_base.clone().requires_grad_(True)
            g1 = ghm_base.clone().requires_grad_(True)
            saved_shapes = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved_shapes.append(tuple(t.shape)), t)[1], lambda t: t):
                ys = sm._SimplexMessageGateRMSNormFn.apply(
                    h1, u01, u11, a1, g1, w_dh, w_dh_flat, w_fg, rms_w, 1e-6, 1e-6, out_dt, g_count, h_shared, bwd_bh
                )
            # Ensure neither fg_mg [G, N, 2H] nor FP32 out [G, N, H] is saved!
            assert (g_count, n_tok, 2 * h_dim) not in saved_shapes, f"fg_mg leaked into saved_tensors: {saved_shapes}"
            if h_shared:
                assert (g_count, n_tok, h_dim) not in saved_shapes, f"FP32 out leaked into saved_tensors: {saved_shapes}"
            torch.autograd.backward(ys, dys)
            for yi, yr in zip(ys, ys_ref, strict=True):
                assert _cos(yi, yr) >= min_cos, f"fwd cos fail {acc_dt}/{w_dt}/G={g_count}/bh={bwd_bh}: {_cos(yi, yr)}"
                assert _rel(yi, yr) <= tol_fwd, f"fwd rel fail {acc_dt}/{w_dt}/G={g_count}/bh={bwd_bh}: {_rel(yi, yr)}"
            for gi, gr in zip((h1.grad, u01.grad, u11.grad, a1.grad, g1.grad), ref_grads, strict=True):
                assert _cos(gi, gr) >= min_cos, f"bwd cos fail {acc_dt}/{w_dt}/G={g_count}/bh={bwd_bh}: {_cos(gi, gr)}"
                assert _rel(gi, gr) <= tol_bwd, f"bwd rel fail {acc_dt}/{w_dt}/G={g_count}/bh={bwd_bh}: {_rel(gi, gr)}"

# Partial-None grad_ys test (only K receives grad, Q and V are None) for both 1-pass and 2-pass
n_tok, h_dim, rank = 9, 64, 16
h_b = torch.randn((n_tok, h_dim), dtype=torch.float64)
u0_b = torch.randn((n_tok, h_dim), dtype=torch.float64)
u1_b = torch.randn((n_tok, h_dim), dtype=torch.float64)
a_b = torch.sigmoid(torch.randn((n_tok, 3), dtype=torch.float64))
ghm_b = torch.randn((n_tok, 3, rank), dtype=torch.float64)
w_dh = torch.randn((3, h_dim, rank), dtype=torch.float64) * 0.1
w_dh_flat = w_dh.permute(1, 0, 2).reshape(h_dim, 3 * rank).contiguous()
w_fg = torch.randn((3, rank, 2 * h_dim), dtype=torch.float64) * 0.1
rms_w = torch.randn((h_dim,), dtype=torch.float64) * 0.2 + 1.0
dy1 = torch.randn((n_tok, h_dim), dtype=torch.float64)

h0, u00, u10, a0, g0 = (t.clone().requires_grad_(True) for t in (h_b, u0_b, u1_b, a_b, ghm_b))
ys_ref = _ref_forward(h0, u00, u10, a0, g0, w_dh, w_dh_flat, w_fg, rms_w, 1e-6, 1e-6, torch.float64, 3, True)
torch.autograd.backward((ys_ref[1],), (dy1,))
for bwd_bh in (None, 32):
    h1, u01, u11, a1, g1 = (t.clone().requires_grad_(True) for t in (h_b, u0_b, u1_b, a_b, ghm_b))
    ys = sm._SimplexMessageGateRMSNormFn.apply(
        h1, u01, u11, a1, g1, w_dh, w_dh_flat, w_fg, rms_w, 1e-6, 1e-6, torch.float64, 3, True, bwd_bh
    )
    torch.autograd.backward((ys[1],), (dy1,))
    for gi, gr in zip((h1.grad, u01.grad, u11.grad, a1.grad, g1.grad), (h0.grad, u00.grad, u10.grad, a0.grad, g0.grad), strict=True):
        assert _rel(gi, gr) < 1e-12, f"partial-None rel fail bh={bwd_bh}: {_rel(gi, gr)}"

# Loud ValueError on trainable rms_w
rms_w_train = rms_w.clone().requires_grad_(True)
try:
    sm._SimplexMessageGateRMSNormFn.apply(
        h_b, u0_b, u1_b, a_b, ghm_b, w_dh, w_dh_flat, w_fg, rms_w_train, 1e-6, 1e-6, torch.float64, 3, True, None
    )
    raise AssertionError("Expected ValueError on trainable rms_w")
except ValueError:
    pass
print("INTERPRET_PARITY_OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = str(pathlib.Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "INTERPRET_PARITY_OK" in proc.stdout


def test_frozen_rms_weight_guards_and_token_threshold() -> None:
    """Guard duck-typed Liger/stock RMSNorm extraction (incl. hooks & _backward_pre_hooks) and >=2048 token gate."""
    h_dim = 64
    dev = torch.device("cpu")

    class _PlainRMS(nn.Module):
        def __init__(self, *, requires_grad: bool = False, with_scale: bool = True, offset: float = 0.0) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(h_dim), requires_grad=requires_grad)
            self.variance_epsilon = 1e-6
            self.with_scale = with_scale
            self.offset = offset

    class _LigerSubRMS(_PlainRMS):
        pass

    plain = _PlainRMS()
    liger = _LigerSubRMS()
    assert sm._extract_frozen_rms_weight(plain, h_dim, dev) is not None
    assert sm._extract_frozen_rms_weight(liger, h_dim, dev) is not None
    assert sm._extract_frozen_rms_weight(_PlainRMS(requires_grad=True), h_dim, dev) is None
    assert sm._extract_frozen_rms_weight(_PlainRMS(with_scale=False), h_dim, dev) is None
    assert sm._extract_frozen_rms_weight(_PlainRMS(offset=1.0), h_dim, dev) is None
    assert sm._extract_frozen_rms_weight(None, h_dim, dev) is None

    for hook_attr in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"):
        m = _PlainRMS()
        setattr(m, hook_attr, {0: lambda *a, **kw: None})
        assert sm._extract_frozen_rms_weight(m, h_dim, dev) is None, f"Failed to reject {hook_attr}"

    m_hf = _PlainRMS()
    m_hf._hf_hook = object()
    assert sm._extract_frozen_rms_weight(m_hf, h_dim, dev) is None

    m_dt = _PlainRMS()
    m_dt.weight._local_tensor = m_dt.weight.data
    assert sm._extract_frozen_rms_weight(m_dt, h_dim, dev) is None

    # Token threshold gate (>= 2048 tokens on CUDA preserves 1024x1 s1 margin)
    w_rms = torch.ones(h_dim)
    assert not ink._should_fuse_simplex_rmsnorm(1024, True, w_rms)
    assert ink._should_fuse_simplex_rmsnorm(2048, True, w_rms)
    assert ink._should_fuse_simplex_rmsnorm(8192, True, w_rms)
    assert not ink._should_fuse_simplex_rmsnorm(8192, True, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

