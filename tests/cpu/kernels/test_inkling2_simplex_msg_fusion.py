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


def test_sm120_sass_simplex_prep_zero_copy() -> None:
    """All 4 fused _SimplexMessagePrepFn kernels compile to sm_120 with STACK:0 LOCAL:0 STL:0 LDL:0 approx:0."""
    if not pathlib.Path("/usr/local/cuda/bin/cuobjdump").exists():
        pytest.skip("cuobjdump unavailable")

    sig_norm = {
        "h0_ptr": "*bf16",
        "h1_ptr": "*bf16",
        "u0_ptr": "*fp32",
        "u1_ptr": "*fp32",
        "u01_ptr": "*bf16",
        "du_ptr": "*fp32",
        "inv_r0_ptr": "*fp32",
        "inv_r1_ptr": "*fp32",
        "r0_ptr": "*fp32",
        "r1_ptr": "*fp32",
        "c_ptr": "*fp32",
        "N": "i32",
        "stride_h0_n": "i32",
        "stride_h1_n": "i32",
        "eps": "fp32",
    }
    st_n = _audit_cubin(
        sm._simplex_prep_norm_kernel,
        sig_norm,
        {"H": 2304, "BLOCK_H": 512, "ACC_FP64": False, "WRITE_U01": True, "ALIGNED_H8": True},
        ptr_count=11,
        num_warps=2,
    )
    assert st_n["stack"] == 0 and st_n["local"] == 0 and st_n["stl"] == 0 and st_n["ldl"] == 0
    assert st_n["ptx_approx"] == 0 and st_n["ldg128"] > 0 and st_n["stg128"] > 0 and st_n["lu16"] == 0

    sig_epi = {
        "logits_ptr": "*fp32",
        "r0_ptr": "*fp32",
        "r1_ptr": "*fp32",
        "c_ptr": "*fp32",
        "z01_ptr": "*bf16",
        "alpha_layers_ptr": "*fp32",
        "rho_ptr": "*fp32",
        "ghm_layers_ptr": "*bf16",
        "N": "i32",
        "gate_eps": "fp32",
        "inv_sqrt_h": "fp32",
    }
    st_e = _audit_cubin(
        sm._simplex_prep_epilogue_fwd_kernel,
        sig_epi,
        {"L": 12, "R": 64, "BLOCK_R": 64},
        ptr_count=8,
        num_warps=1,
    )
    assert st_e["stack"] == 0 and st_e["local"] == 0 and st_e["stl"] == 0 and st_e["ldl"] == 0
    assert st_e["ptx_approx"] == 0 and st_e["ldg128"] > 0 and st_e["stg128"] > 0 and st_e["lu16"] == 0

    sig_s1: dict[str, str] = {f"ga{i}": "*fp32" for i in range(12)}
    sig_s1.update({f"gg{i}": "*bf16" for i in range(12)})
    sig_s1.update(
        {
            "z01_ptr": "*bf16",
            "alpha_layers_ptr": "*fp32",
            "rho_ptr": "*fp32",
            "r0_ptr": "*fp32",
            "r1_ptr": "*fp32",
            "c_ptr": "*fp32",
            "dz01_ptr": "*bf16",
            "gr0_part_ptr": "*fp32",
            "gr1_part_ptr": "*fp32",
            "gc_part_ptr": "*fp32",
            "da_tilde_ptr": "*fp32",
            "N": "i32",
            "ga_mask": "i32",
            "gg_mask": "i32",
            "inv_sqrt_h": "fp32",
        }
    )
    for use_direct in (True, False):
        st_s1 = _audit_cubin(
            sm._simplex_prep_bwd_stage1_kernel,
            sig_s1,
            {"L": 12, "R": 64, "BLOCK_R": 64, "USE_DIRECT_PTRS": use_direct},
            ptr_count=35,
            num_warps=1,
        )
        assert st_s1["stack"] == 0 and st_s1["local"] == 0 and st_s1["stl"] == 0 and st_s1["ldl"] == 0
        assert st_s1["ptx_approx"] == 0 and st_s1["ldg128"] > 0 and st_s1["stg128"] > 0 and st_s1["lu16"] == 0

    sig_s2 = {
        "gu0_ptr": "*fp32",
        "gu1_ptr": "*fp32",
        "dz01_dx_ptr": "*bf16",
        "du_attn_ptr": "*fp32",
        "u0_ptr": "*fp32",
        "u1_ptr": "*fp32",
        "inv_r0_ptr": "*fp32",
        "inv_r1_ptr": "*fp32",
        "gr0_part_ptr": "*fp32",
        "gr1_part_ptr": "*fp32",
        "gc_part_ptr": "*fp32",
        "dh12_ptr": "*bf16",
        "dh18_ptr": "*bf16",
        "N": "i32",
    }
    st_s2 = _audit_cubin(
        sm._simplex_prep_bwd_stage2_kernel,
        sig_s2,
        {
            "L": 12,
            "L_PAD": 16,
            "H": 2304,
            "BLOCK_H": 1024,
            "HAS_GU0": True,
            "HAS_GU1": True,
            "COMPUTE_DH0": True,
            "COMPUTE_DH1": True,
        },
        ptr_count=13,
        num_warps=4,
    )
    assert st_s2["stack"] == 0 and st_s2["local"] == 0 and st_s2["stl"] == 0 and st_s2["ldl"] == 0
    assert st_s2["ptx_approx"] == 0 and st_s2["ldg128"] > 0 and st_s2["stg128"] > 0 and st_s2["lu16"] == 0


def test_simplex_prep_zero_copy_autograd_parity() -> None:
    """Verify fused zero-copy _SimplexMessagePrepFn exact autograd parity under TRITON_INTERPRET=1."""
    script = r"""
import torch
from halo.models.families import inkling2_simplex_msg as sm

torch.manual_seed(7)
H, R = 128, 32
msg_eps, gate_eps = 1e-6, 1e-6

for L, drop_some, drop_u0, req_h12 in [
    (12, False, False, True),
    (4, True, True, False),
    (14, False, False, True),
]:
    N = 10
    s_slots = L * 4
    h12_raw = (torch.randn(2, 5, H) * 0.5).to(torch.bfloat16)
    h18_raw = (torch.randn(2, 5, H) * 0.5).to(torch.bfloat16)
    q_msg = (torch.randn(s_slots, H) * 0.1).to(torch.float32)
    w_dm = (torch.randn(H, s_slots * R) * 0.05).to(torch.bfloat16)

    # Fused zero-copy path (BF16/FP32)
    h12_f = h12_raw.clone().requires_grad_(req_h12)
    h18_f = h18_raw.clone().requires_grad_(True)
    outs_f = sm._SimplexMessagePrepFn.apply(h12_f, h18_f, q_msg, w_dm, msg_eps, gate_eps, L)
    u0_f, u1_f = outs_f[0], outs_f[1]
    a_f = outs_f[2 : 2 + L]
    g_f = outs_f[2 + L :]

    # Reference FP64 path (hits fallback inside _SimplexMessagePrepFn because q_msg.dtype == float64)
    h12_r = h12_raw.double().clone().requires_grad_(req_h12)
    h18_r = h18_raw.double().clone().requires_grad_(True)
    outs_r = sm._SimplexMessagePrepFn.apply(h12_r, h18_r, q_msg.double(), w_dm.double(), msg_eps, gate_eps, L)
    u0_r, u1_r = outs_r[0], outs_r[1]
    a_r = outs_r[2 : 2 + L]
    g_r = outs_r[2 + L :]

    assert (u0_f.double() - u0_r).abs().max().item() < 1e-5
    assert (u1_f.double() - u1_r).abs().max().item() < 1e-5
    for idx in range(L):
        assert (a_f[idx].double() - a_r[idx]).abs().max().item() < 1e-5
        cos_g = torch.nn.functional.cosine_similarity(
            g_f[idx].double().reshape(1, -1), g_r[idx].reshape(1, -1)
        ).item()
        assert cos_g > 0.9999, f"L={L} idx={idx} ghm cos={cos_g}"

    # Backward with random upstream gradients (including optional None drops)
    gu0 = None if drop_u0 else torch.randn_like(u0_f)
    gu1 = torch.randn_like(u1_f)
    ga_list = [None if (drop_some and idx % 2 == 0) else torch.randn_like(a_f[idx]) for idx in range(L)]
    gg_list = [None if (drop_some and idx % 2 == 1) else torch.randn_like(g_f[idx]) for idx in range(L)]

    loss_f = (u1_f * gu1).sum()
    loss_r = (u1_r * gu1.double()).sum()
    if gu0 is not None:
        loss_f = loss_f + (u0_f * gu0).sum()
        loss_r = loss_r + (u0_r * gu0.double()).sum()
    for idx in range(L):
        if ga_list[idx] is not None:
            loss_f = loss_f + (a_f[idx] * ga_list[idx]).sum()
            loss_r = loss_r + (a_r[idx] * ga_list[idx].double()).sum()
        if gg_list[idx] is not None:
            loss_f = loss_f + (g_f[idx].float() * gg_list[idx].float()).sum()
            loss_r = loss_r + (g_r[idx] * gg_list[idx].double()).sum()

    loss_f.backward()
    loss_r.backward()

    cos18 = torch.nn.functional.cosine_similarity(
        h18_f.grad.double().reshape(1, -1), h18_r.grad.reshape(1, -1)
    ).item()
    assert cos18 > 0.9998, f"L={L} dh18 cos={cos18}"
    if req_h12:
        cos12 = torch.nn.functional.cosine_similarity(
            h12_f.grad.double().reshape(1, -1), h12_r.grad.reshape(1, -1)
        ).item()
        assert cos12 > 0.9998, f"L={L} dh12 cos={cos12}"
    else:
        assert h12_f.grad is None

print("SIMPLEX_PREP_PARITY_OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = str(pathlib.Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SIMPLEX_PREP_PARITY_OK" in proc.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

