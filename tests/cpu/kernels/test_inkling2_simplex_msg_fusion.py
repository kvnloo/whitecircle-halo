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
    extra_div16: tuple[int, ...] = (),
) -> dict[str, int]:
    attrs = {(i,): [["tt.divisibility", 16]] for i in (*range(ptr_count), *extra_div16)}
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
    ldg128 = len(re.findall(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.128\b", sass))
    stg128 = len(re.findall(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.128\b", sass))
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
        "N_CUR": "i32",
        "stride_h_g": "i64",
        "stride_ir_g": "i64",
        "eps": "fp32",
    }
    st = _audit_cubin(
        sm._unweighted_rms_norm_cast_kernel,
        sig_unw,
        {"H": 2304, "BLOCK_H": 4096, "SINGLE_TILE": True, "ACC_FP64": False, "STRIDED_G": False},
        ptr_count=3,
        num_warps=8,
    )
    assert st["stack"] == 0 and st["local"] == 0 and st["stl"] == 0 and st["ldl"] == 0
    assert st["ptx_approx"] == 0 and st["ldg128"] > 0 and st["stg128"] > 0 and st["lu16"] == 0
    st_strided = _audit_cubin(
        sm._unweighted_rms_norm_cast_kernel,
        sig_unw,
        {"H": 2304, "BLOCK_H": 4096, "SINGLE_TILE": True, "ACC_FP64": False, "STRIDED_G": True},
        ptr_count=3,
        num_warps=8,
        extra_div16=(5,),
    )
    assert st_strided["stack"] == 0 and st_strided["local"] == 0 and st_strided["stl"] == 0 and st_strided["ldl"] == 0
    assert (
        st_strided["ptx_approx"] == 0
        and st_strided["ldg128"] > 0
        and st_strided["stg128"] > 0
        and st_strided["lu16"] == 0
    )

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
        "stride_h_g": "i64",
        "stride_a_n": "i64",
        "stride_a_g": "i64",
        "stride_ir_g": "i64",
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

    sig_bmm = {
        "a_ptr": "*bf16",
        "b_ptr": "*bf16",
        "c_ptr": "*bf16",
        "M": "i32",
        "N_A": "i32",
        "N_C": "i32",
    }
    st_bmm = _audit_cubin(
        sm._simplex_bmm_k64_kernel,
        sig_bmm,
        {"N": 4608, "K": 64, "BM": 64, "BN": 128, "BK": 64},
        ptr_count=3,
        num_warps=4,
    )
    assert st_bmm["stack"] == 0 and st_bmm["local"] == 0 and st_bmm["stl"] == 0 and st_bmm["ldl"] == 0
    assert st_bmm["ptx_approx"] == 0 and st_bmm["ldg128"] > 0 and st_bmm["stg128"] > 0 and st_bmm["lu16"] == 0

    for g, hs, rws in ((3, True, True), (3, False, False), (1, True, True)):
        st_f = _audit_cubin(
            sm._simplex_msg_gate_rmsnorm_fwd_kernel,
            sig_fwd,
            {
                "H": 2304,
                "G": g,
                "H_SHARED": hs,
                "RW_SHARED": rws,
                "BLOCK_H": 4096,
                "SINGLE_TILE": True,
                "ACC_FP64": False,
            },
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
                "ACCUM_DU": False,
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
                    "ACCUM_DU": False,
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


def test_frozen_rms_weight_guards_and_token_threshold(monkeypatch) -> None:
    """Guard duck-typed Liger/stock RMSNorm extraction (incl. hooks & _backward_pre_hooks) and the token floor gate."""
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

    # Token floor gate: on CUDA the fused gate waits for `HALO_FUSED_MSG_GATE_MIN_TOKENS` (1024) tokens.
    w_rms = torch.ones(h_dim)
    monkeypatch.delenv("HALO_FUSED_MSG_GATE_MIN_TOKENS", raising=False)
    assert not ink._should_fuse_simplex_rmsnorm(1023, True, w_rms)
    assert ink._should_fuse_simplex_rmsnorm(1024, True, w_rms)
    assert ink._should_fuse_simplex_rmsnorm(8192, True, w_rms)
    assert not ink._should_fuse_simplex_rmsnorm(8192, True, None)
    monkeypatch.setenv("HALO_FUSED_MSG_GATE_MIN_TOKENS", "2048")
    assert not ink._should_fuse_simplex_rmsnorm(1024, True, w_rms)
    assert ink._should_fuse_simplex_rmsnorm(2048, True, w_rms)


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


def test_sm120_sass_simplex_accum_du() -> None:
    """Verify sm_120 ACCUM_DU bwd kernel compiles with STACK:0 LOCAL:0 STL:0 LDL:0 approx:0 U16:0."""
    if not pathlib.Path("/usr/local/cuda/bin/cuobjdump").exists():
        pytest.skip("cuobjdump unavailable")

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
        "stride_a_n": "i32",
        "stride_a_g": "i32",
    }
    for g_cnt, hs, rws in ((1, True, True), (3, True, True), (3, False, False)):
        st = _audit_cubin(
            sm._simplex_msg_gate_rmsnorm_bwd_kernel,
            sig_bwd,
            {
                "H": 2304,
                "G": g_cnt,
                "H_SHARED": hs,
                "RW_SHARED": rws,
                "BLOCK_H": 4096,
                "HAS_DY0": True,
                "HAS_DY1": g_cnt == 3,
                "HAS_DY2": g_cnt == 3,
                "ACC_FP64": False,
                "ACCUM_DU": True,
            },
            ptr_count=15,
            num_warps=8,
        )
        assert st["stack"] == 0 and st["local"] == 0 and st["stl"] == 0 and st["ldl"] == 0
        assert st["ptx_approx"] == 0 and st["ldg128"] > 0 and st["stg128"] > 0 and st["lu16"] == 0


def test_simplex_chain_u_accum_du_parity() -> None:
    """Verify chain_u ACCUM_DU (rmsnorm + group, unckpt + mixed ckpt) under TRITON_INTERPRET=1."""
    script = r"""
import torch
from torch.utils.checkpoint import checkpoint
from halo.models.families import inkling2_simplex_msg as sm

torch.manual_seed(19)
N, H, R = 6, 64, 16
u0_base = torch.randn(N, H, dtype=torch.float32) * 0.4
u1_base = torch.randn(N, H, dtype=torch.float32) * 0.4
h_base = torch.randn(2, 3, H, dtype=torch.float32) * 0.4
alpha_l = torch.rand(N, 4, dtype=torch.float32)
ghm_l = torch.randn(N, 4, R, dtype=torch.bfloat16) * 0.2
w_dh_qkv = torch.randn(3, H, R, dtype=torch.bfloat16) * 0.1
w_dh_flat = w_dh_qkv.permute(1, 0, 2).reshape(H, 3 * R).contiguous()
w_fg_qkv = torch.randn(3, R, 2 * H, dtype=torch.bfloat16) * 0.1
w_dh_mlp = torch.randn(H, R, dtype=torch.bfloat16) * 0.1
w_fg_mlp = torch.randn(R, 2 * H, dtype=torch.bfloat16) * 0.1
w_rms = (torch.randn(H, dtype=torch.bfloat16) * 0.1 + 1.0).contiguous()
lw = sm.SimplexLayerGateWeights(
    w_down_h_qkv=w_dh_qkv,
    w_down_h_qkv_flat=w_dh_flat,
    w_fg_qkv=w_fg_qkv,
    w_down_h_mlp=w_dh_mlp,
    w_fg_mlp=w_fg_mlp,
    w_rms_qkv=w_rms,
    rms_eps_qkv=1e-6,
    w_rms_mlp=w_rms,
    rms_eps_mlp=1e-6,
)
g_m = torch.randn(2, 3, H, dtype=torch.float32)

# 1) Fused RMSNorm path: 2 layers (4 sites) unchained reference vs chained (none / non_reentrant / reentrant)
u0_r = u0_base.clone().requires_grad_(True)
u1_r = u1_base.clone().requires_grad_(True)
h_r = h_base.clone().requires_grad_(True)
q0, k0, v0 = sm.apply_simplex_qkv_gates_rmsnorm(
    h_r, u0_r, u1_r, alpha_l, ghm_l, lw, 1e-6, w_rms, 1e-6, out_dtype=torch.bfloat16, h_shared=True
)
m0 = sm.apply_simplex_mlp_gate_rmsnorm(
    q0.float() + k0.float(), u0_r, u1_r, alpha_l, ghm_l, lw, 1e-6, w_rms, 1e-6, out_dtype=torch.bfloat16
)
q1, k1, v1 = sm.apply_simplex_qkv_gates_rmsnorm(
    m0.float() + v0.float(), u0_r, u1_r, alpha_l, ghm_l, lw, 1e-6, w_rms, 1e-6, out_dtype=torch.bfloat16, h_shared=True
)
m1 = sm.apply_simplex_mlp_gate_rmsnorm(
    q1.float() + k1.float() + v1.float(), u0_r, u1_r, alpha_l, ghm_l, lw, 1e-6, w_rms, 1e-6, out_dtype=torch.bfloat16
)
(m1.float() * g_m).sum().backward()

for mode in ("none", "non_reentrant", "reentrant"):
    u0_c = u0_base.clone().requires_grad_(True)
    u1_c = u1_base.clone().requires_grad_(True)
    h_c = h_base.clone().requires_grad_(True)

    def _blk0(hi, u0i, u1i):
        qa, ka, va, u0a, u1a = sm.apply_simplex_qkv_gates_rmsnorm(
            hi, u0i, u1i, alpha_l, ghm_l, lw, 1e-6, w_rms, 1e-6, out_dtype=torch.bfloat16, h_shared=True, chain_u=True
        )
        ma, u0b, u1b = sm.apply_simplex_mlp_gate_rmsnorm(
            qa.float() + ka.float(), u0a, u1a, alpha_l, ghm_l, lw, 1e-6, w_rms, 1e-6, out_dtype=torch.bfloat16, chain_u=True
        )
        return ma.float() + va.float(), u0b, u1b

    if mode == "none":
        h_mid, u0_mid, u1_mid = _blk0(h_c, u0_c, u1_c)
    else:
        h_mid = checkpoint(lambda hi, a0, a1: _blk0(hi, a0, a1)[0], h_c, u0_c, u1_c, use_reentrant=(mode == "reentrant"))
        u0_mid, u1_mid = u0_c, u1_c

    qb, kb, vb, u0_d, u1_d = sm.apply_simplex_qkv_gates_rmsnorm(
        h_mid, u0_mid, u1_mid, alpha_l, ghm_l, lw, 1e-6, w_rms, 1e-6, out_dtype=torch.bfloat16, h_shared=True, chain_u=True
    )
    mb, _u0_drop, _u1_drop = sm.apply_simplex_mlp_gate_rmsnorm(
        qb.float() + kb.float() + vb.float(), u0_d, u1_d, alpha_l, ghm_l, lw, 1e-6, w_rms, 1e-6,
        out_dtype=torch.bfloat16, chain_u=True,
    )
    (mb.float() * g_m).sum().backward()
    assert torch.equal(mb, m1)
    assert torch.allclose(u0_c.grad, u0_r.grad, atol=1e-5, rtol=1e-5), f"mode={mode} u0 diff"
    assert torch.allclose(u1_c.grad, u1_r.grad, atol=1e-5, rtol=1e-5), f"mode={mode} u1 diff"
    assert torch.allclose(h_c.grad, h_r.grad, atol=1e-5, rtol=1e-5), f"mode={mode} h diff"

# 2) Non-RMSNorm group path (1024x1): chain_u exact parity
u0_gr = u0_base.clone().requires_grad_(True)
u1_gr = u1_base.clone().requires_grad_(True)
h_gr = h_base.clone().requires_grad_(True)
qg_r = sm.apply_simplex_qkv_gates(h_gr, u0_gr, u1_gr, alpha_l, ghm_l, lw, 1e-6, h_shared=True)
mg_r = sm.apply_simplex_mlp_gate(qg_r.sum(dim=0), u0_gr, u1_gr, alpha_l, ghm_l, lw, 1e-6)
(mg_r * g_m).sum().backward()

u0_gc = u0_base.clone().requires_grad_(True)
u1_gc = u1_base.clone().requires_grad_(True)
h_gc = h_base.clone().requires_grad_(True)
qg_c, u0_g1, u1_g1 = sm.apply_simplex_qkv_gates(h_gc, u0_gc, u1_gc, alpha_l, ghm_l, lw, 1e-6, h_shared=True, chain_u=True)
mg_c, _u0_g2, _u1_g2 = sm.apply_simplex_mlp_gate(qg_c.sum(dim=0), u0_g1, u1_g1, alpha_l, ghm_l, lw, 1e-6, chain_u=True)
(mg_c * g_m).sum().backward()
assert torch.equal(mg_c, mg_r)
assert torch.allclose(u0_gc.grad, u0_gr.grad, atol=1e-5, rtol=1e-5)
assert torch.allclose(u1_gc.grad, u1_gr.grad, atol=1e-5, rtol=1e-5)

# 3) H=2304 split1p fwd parity vs single-tile reference
H2, R2 = 2304, 16
u0_2 = torch.randn(2, H2, dtype=torch.float32) * 0.3
u1_2 = torch.randn(2, H2, dtype=torch.float32) * 0.3
h_2 = torch.randn(1, 2, H2, dtype=torch.float32) * 0.3
a_2 = torch.rand(2, 4, dtype=torch.float32)
ghm_2 = torch.randn(2, 4, R2, dtype=torch.bfloat16) * 0.1
w_dh2 = torch.randn(3, H2, R2, dtype=torch.bfloat16) * 0.05
w_fg2 = torch.randn(3, R2, 2 * H2, dtype=torch.bfloat16) * 0.05
w_rms2 = (torch.randn(H2, dtype=torch.bfloat16) * 0.1 + 1.0).contiguous()
lw2 = sm.SimplexLayerGateWeights(
    w_down_h_qkv=w_dh2,
    w_down_h_qkv_flat=w_dh2.permute(1, 0, 2).reshape(H2, 3 * R2).contiguous(),
    w_fg_qkv=w_fg2,
    w_down_h_mlp=w_dh2[0].contiguous(),
    w_fg_mlp=w_fg2[0].contiguous(),
    w_rms_qkv=w_rms2,
    rms_eps_qkv=1e-6,
    w_rms_mlp=w_rms2,
    rms_eps_mlp=1e-6,
)
q2_f, k2_f, v2_f = sm.apply_simplex_qkv_gates_rmsnorm(
    h_2, u0_2, u1_2, a_2, ghm_2, lw2, 1e-6, w_rms2, 1e-6, out_dtype=torch.bfloat16, h_shared=True
)
qkv_ref_raw = sm.apply_simplex_qkv_gates(h_2, u0_2, u1_2, a_2, ghm_2, lw2, 1e-6, h_shared=True)
for idx, y_f in enumerate((q2_f, k2_f, v2_f)):
    y_r = torch.nn.functional.rms_norm(qkv_ref_raw[idx], (H2,), w_rms2.float(), 1e-6).to(torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(y_f.float().reshape(1, -1), y_r.float().reshape(1, -1)).item()
    assert cos > 0.99995, f"H=2304 split1p fwd qkv[{idx}] cos={cos}"

print("SIMPLEX_CHAIN_AND_SPLIT1P_OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = str(pathlib.Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SIMPLEX_CHAIN_AND_SPLIT1P_OK" in proc.stdout


def test_sm120_sass_add_rms_bwd_split1p() -> None:
    """Verify _add_rms_norm_bwd_split1p_kernel (2048+256, nw=4) compiles to sm_120 with STACK:0 approx:0 U16:0."""
    if not pathlib.Path("/usr/local/cuda/bin/cuobjdump").exists():
        pytest.skip("cuobjdump unavailable")

    sig_split1p = {
        "h_ptr": "*fp32",
        "dh_norm_ptr": "*bf16",
        "dh_epi_ptr": "*fp32",
        "inv_r_ptr": "*fp32",
        "dh_out_ptr": "*fp32",
        "M_ROWS": "i32",
        "stride_h_m": "i32",
        "stride_dn_m": "i32",
        "stride_de_m": "i32",
    }
    for h_ty in ("*fp32", "*bf16"):
        sig = {**sig_split1p, "h_ptr": h_ty, "dh_out_ptr": h_ty}
        st = _audit_cubin(
            sm._add_rms_norm_bwd_split1p_kernel,
            sig,
            {"H": 2304, "H_LO": 2048, "H_HI": 256, "ACC_FP64": False, "ALIGNED_H8": True},
            ptr_count=5,
            num_warps=4,
        )
        assert st["stack"] == 0 and st["local"] == 0 and st["stl"] == 0 and st["ldl"] == 0
        assert st["ptx_approx"] == 0 and st["ldg128"] > 0 and st["stg128"] > 0 and st["lu16"] == 0


def test_add_rms_bwd_split1p_interpret_parity() -> None:
    """Verify _add_rms_norm_bwd_split1p_kernel matches multi-tile baseline at H=2304 under TRITON_INTERPRET=1."""
    script = r"""
import torch
from halo.models.families import inkling2_simplex_msg as sm

torch.manual_seed(31)
N, H = 3, 2304

# Compare _add_rms_norm_bwd_split1p_kernel against _add_rms_norm_bwd_kernel
h_fp32 = torch.randn(N, H, dtype=torch.float32) * 0.5
dn_bf16 = torch.randn(N, H, dtype=torch.bfloat16) * 0.5
de_fp32 = torch.randn(N, H, dtype=torch.float32) * 0.5
inv_r = torch.rand(N, dtype=torch.float32) + 0.5

ref_out = torch.empty_like(h_fp32)
sm._add_rms_norm_bwd_kernel[(N,)](
    h_fp32, dn_bf16, de_fp32, inv_r, ref_out, N,
    h_fp32.stride(0), dn_bf16.stride(0), de_fp32.stride(0),
    H=H, BLOCK_H=512, ACC_FP64=False, num_warps=4,
)
split_out = sm._launch_add_rms_norm_bwd(h_fp32, dn_bf16, de_fp32, inv_r, N, H, 512, False)
assert torch.allclose(split_out, ref_out, atol=1e-5, rtol=1e-5), (
    f"add_rms_bwd_split1p diff={(split_out - ref_out).abs().max().item()}"
)

print("ADD_RMS_BWD_SPLIT1P_OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = str(pathlib.Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ADD_RMS_BWD_SPLIT1P_OK" in proc.stdout


def test_sm120_sass_msg_gate_bwd_split1p() -> None:
    """Verify _simplex_msg_gate_bwd_split1p_kernel compiles with STACK:0 U16:0 across G/H_SHARED/HAS_GU."""
    if not pathlib.Path("/usr/local/cuda/bin/cuobjdump").exists():
        pytest.skip("cuobjdump unavailable")

    sig_msg_split1p = {
        "fg_mg_ptr": "*bf16",
        "h_ptr": "*fp32",
        "u0_ptr": "*fp32",
        "u1_ptr": "*fp32",
        "alpha_ptr": "*fp32",
        "dout_ptr": "*fp32",
        "gu0_ptr": "*fp32",
        "gu1_ptr": "*fp32",
        "dfg_mg_ptr": "*bf16",
        "dh_epi_ptr": "*fp32",
        "du0_ptr": "*fp32",
        "du1_ptr": "*fp32",
        "g_alpha_ptr": "*fp32",
        "N": "i32",
        "stride_fg_g": "i32",
        "stride_fg_n": "i32",
        "stride_h_g": "i32",
        "stride_h_n": "i32",
        "stride_a_n": "i32",
        "stride_a_g": "i32",
        "stride_do_g": "i32",
        "stride_do_n": "i32",
        "stride_dfg_g": "i32",
        "stride_dfg_n": "i32",
        "stride_dh_g": "i32",
        "stride_dh_n": "i32",
        "stride_gu0_n": "i32",
        "stride_gu1_n": "i32",
    }
    for g_val, h_shared, accum_du, has_gu in (
        (3, True, False, False),
        (3, True, True, False),
        (3, True, False, True),
        (3, False, False, True),
        (1, True, False, True),
    ):
        st = _audit_cubin(
            sm._simplex_msg_gate_bwd_split1p_kernel,
            sig_msg_split1p,
            {
                "H": 2304,
                "H_LO": 2048,
                "H_HI": 256,
                "G": g_val,
                "H_SHARED": h_shared,
                "ACC_FP64": False,
                "ALIGNED_H8": True,
                "ACCUM_DU": accum_du,
                "HAS_GU0": has_gu,
                "HAS_GU1": has_gu,
            },
            ptr_count=13,
            num_warps=4,
            num_stages=1,
        )
        assert st["stack"] == 0 and st["local"] == 0 and st["stl"] == 0 and st["ldl"] == 0
        assert st["ptx_approx"] == 0 and st["ldg128"] > 0 and st["stg128"] > 0 and st["lu16"] == 0


def test_msg_gate_bwd_split1p_interpret_parity() -> None:
    """Verify _simplex_msg_gate_bwd_split1p_kernel matches the multi-tile baseline with ACCUM_DU and HAS_GU."""
    script = r"""
import torch
from halo.models.families import inkling2_simplex_msg as sm

torch.manual_seed(51)
N, H, H_LO, H_HI = 3, 2304, 2048, 256
for G, h_shared in ((3, True), (3, False), (1, True)):
    for mode in ("fresh", "accum_du", "ro_gu"):
        fg_mg = torch.randn(G, N, 2 * H, dtype=torch.bfloat16) * 0.5
        h = (torch.randn(N, H, dtype=torch.float32) if h_shared else torch.randn(G, N, H, dtype=torch.float32)) * 0.6
        u0 = torch.randn(N, H, dtype=torch.float32) * 0.5
        u1 = torch.randn(N, H, dtype=torch.float32) * 0.5
        alpha = torch.rand(N, G, dtype=torch.float32)
        dout = torch.randn(G, N, H, dtype=torch.float32) * 0.4
        du0_init = torch.randn(N, H, dtype=torch.float32) * 0.3
        du1_init = torch.randn(N, H, dtype=torch.float32) * 0.3

        ref_accum = mode in ("accum_du", "ro_gu")
        dfg_r = torch.empty_like(fg_mg)
        dh_r = torch.empty_like(h)
        du0_r = du0_init.clone() if ref_accum else torch.empty_like(u0)
        du1_r = du1_init.clone() if ref_accum else torch.empty_like(u1)
        ga_r = torch.empty(N, G, dtype=torch.float32)
        sm._simplex_msg_gate_bwd_kernel[(N,)](
            fg_mg, h, u0, u1, alpha, dout, dfg_r, dh_r, du0_r, du1_r, ga_r, N,
            fg_mg.stride(0), fg_mg.stride(1),
            0 if h_shared else h.stride(0), h.stride(0) if h_shared else h.stride(1),
            alpha.stride(0), alpha.stride(1),
            dout.stride(0), dout.stride(1),
            dfg_r.stride(0), dfg_r.stride(1),
            0 if h_shared else dh_r.stride(0), dh_r.stride(0) if h_shared else dh_r.stride(1),
            H=H, G=G, H_SHARED=h_shared, ACC_FP64=False, ACCUM_DU=ref_accum, BLOCK_H=512, num_warps=4,
        )
        ref = (dfg_r, dh_r, du0_r, du1_r, ga_r)

        dfg_g = torch.empty_like(fg_mg)
        dh_g = torch.empty_like(h)
        du0_g = du0_init.clone() if mode == "accum_du" else torch.empty_like(u0)
        du1_g = du1_init.clone() if mode == "accum_du" else torch.empty_like(u1)
        ga_g = torch.empty(N, G, dtype=torch.float32)
        has_gu = mode == "ro_gu"
        gu0_arg = du0_init if has_gu else u0
        gu1_arg = du1_init if has_gu else u1
        sm._simplex_msg_gate_bwd_split1p_kernel[(N,)](
            fg_mg, h, u0, u1, alpha, dout, gu0_arg, gu1_arg, dfg_g, dh_g, du0_g, du1_g, ga_g, N,
            fg_mg.stride(0), fg_mg.stride(1),
            0 if h_shared else h.stride(0), h.stride(0) if h_shared else h.stride(1),
            alpha.stride(0), alpha.stride(1),
            dout.stride(0), dout.stride(1),
            dfg_g.stride(0), dfg_g.stride(1),
            0 if h_shared else dh_g.stride(0), dh_g.stride(0) if h_shared else dh_g.stride(1),
            gu0_arg.stride(0), gu1_arg.stride(0),
            H=H, H_LO=H_LO, H_HI=H_HI, G=G, H_SHARED=h_shared, ACC_FP64=False,
            ALIGNED_H8=True, ACCUM_DU=(mode == "accum_du"), HAS_GU0=has_gu, HAS_GU1=has_gu,
            num_warps=4, num_stages=1,
        )
        got = (dfg_g, dh_g, du0_g, du1_g, ga_g)
        for nm, r_t, g_t in zip(("dfg", "dh", "du0", "du1", "ga"), ref, got, strict=True):
            if r_t.dtype == torch.bfloat16:
                assert (g_t.view(torch.int16) - r_t.view(torch.int16)).abs().max().item() <= 1, (
                    f"msg_gate_bwd_split1p {nm} ULP>1"
                )
            else:
                assert torch.allclose(g_t, r_t, atol=1e-5, rtol=1e-5), (
                    f"msg_gate_bwd_split1p {nm} diff={(g_t - r_t).abs().max().item()}"
                )

print("MSG_GATE_BWD_SPLIT1P_OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = str(pathlib.Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "MSG_GATE_BWD_SPLIT1P_OK" in proc.stdout


def test_simplex_accum_du_storage_alias_safety() -> None:
    """Verify ACCUM_DU rejects in-place reuse when incoming grads alias each other or saved inputs."""
    n_tok, h_dim = 4, 64
    u0_s = torch.randn(n_tok, h_dim, dtype=torch.float32)
    u1_s = torch.randn(n_tok, h_dim, dtype=torch.float32)

    # Distinct owning buffers -> reused in-place (zero-overhead hot path).
    g0_fresh = torch.randn(n_tok, h_dim, dtype=torch.float32)
    g1_fresh = torch.randn(n_tok, h_dim, dtype=torch.float32)
    du0_ok, du1_ok, acc_ok = sm._prepare_accum_du_buffers(
        g0_fresh, g1_fresh, n_tok, h_dim, u0_s.device, torch.float32, read_tensors=(u0_s, u1_s)
    )
    assert acc_ok is True and du0_ok is g0_fresh and du1_ok is g1_fresh

    # Same owning tensor (_base is None) passed for both incoming grads -> must not alias.
    g_same = torch.randn(n_tok, h_dim, dtype=torch.float32)
    assert g_same._base is None
    du0_same, du1_same, acc_same = sm._prepare_accum_du_buffers(
        g_same, g_same, n_tok, h_dim, u0_s.device, torch.float32, read_tensors=(u0_s, u1_s)
    )
    assert acc_same is True
    assert du0_same.untyped_storage().data_ptr() != du1_same.untyped_storage().data_ptr()
    assert du0_same.untyped_storage().data_ptr() != g_same.untyped_storage().data_ptr()
    assert du1_same.untyped_storage().data_ptr() != g_same.untyped_storage().data_ptr()

    # Detached alias of g0 -> still shares storage despite _base is None.
    g_det = g_same.detach()
    assert g_det._base is None
    du0_det, du1_det, _ = sm._prepare_accum_du_buffers(
        g_same, g_det, n_tok, h_dim, u0_s.device, torch.float32, read_tensors=(u0_s, u1_s)
    )
    assert du0_det.untyped_storage().data_ptr() != du1_det.untyped_storage().data_ptr()

    # Incoming grads aliasing saved u0 / u1 via .detach() (_base is None) -> must clone away from saved inputs.
    u0_det, u1_det = u0_s.detach(), u1_s.detach()
    assert u0_det._base is None and u1_det._base is None
    du0_saved, du1_saved, acc_saved = sm._prepare_accum_du_buffers(
        u0_det, u1_det, n_tok, h_dim, u0_s.device, torch.float32, read_tensors=(u0_s, u1_s)
    )
    assert acc_saved is True
    assert du0_saved.untyped_storage().data_ptr() != u0_s.untyped_storage().data_ptr()
    assert du1_saved.untyped_storage().data_ptr() != u1_s.untyped_storage().data_ptr()

    # End-to-end TRITON_INTERPRET=1 autograd backward parity for both GroupFn and RMSNormFn.
    script = r"""
import torch
from halo.models.families import inkling2_simplex_msg as sm

torch.manual_seed(91)
B, S, H, R = 1, 4, 64, 16
N = B * S
eps = 1e-6
w_dh_qkv = torch.randn(3, H, R, dtype=torch.bfloat16) * 0.1
layer_w = sm.SimplexLayerGateWeights(
    w_down_h_qkv=w_dh_qkv,
    w_down_h_qkv_flat=w_dh_qkv.permute(1, 0, 2).reshape(H, 3 * R).contiguous(),
    w_fg_qkv=torch.randn(3, R, 2 * H, dtype=torch.bfloat16) * 0.1,
    w_down_h_mlp=torch.randn(H, R, dtype=torch.bfloat16) * 0.1,
    w_fg_mlp=torch.randn(R, 2 * H, dtype=torch.bfloat16) * 0.1,
    w_rms_qkv=torch.ones(H, dtype=torch.bfloat16),
    w_rms_mlp=torch.ones(H, dtype=torch.bfloat16),
    rms_eps_qkv=eps,
    rms_eps_mlp=eps,
)

h0 = torch.randn(B, S, H, dtype=torch.float32) * 0.5
u0_base = torch.randn(N, H, dtype=torch.float32) * 0.5
u1_base = torch.randn(N, H, dtype=torch.float32) * 0.5
alpha0 = torch.rand(N, 4, dtype=torch.float32)
ghm0 = torch.randn(N, 4, R, dtype=torch.bfloat16) * 0.2
g_shared_init = torch.randn(N, H, dtype=torch.float32) * 0.4
g_out_qkv = torch.randn(3, B, S, H, dtype=torch.float32) * 0.3
g_y0 = torch.randn(B, S, H, dtype=torch.bfloat16) * 0.3
g_y1 = torch.randn(B, S, H, dtype=torch.bfloat16) * 0.3
g_y2 = torch.randn(B, S, H, dtype=torch.bfloat16) * 0.3

for fn_kind in ("group", "rmsnorm"):
    for alias_case in ("same_grad_tensor", "alias_saved_u"):
        def _run_case(aliased: bool):
            h = h0.clone().requires_grad_(True)
            u0 = u0_base.clone().requires_grad_(True)
            u1 = u1_base.clone().requires_grad_(True)
            alpha = alpha0.clone().requires_grad_(True)
            ghm = ghm0.clone().requires_grad_(True)
            if fn_kind == "group":
                out, u0_n, u1_n = sm.apply_simplex_qkv_gates(
                    h, u0, u1, alpha, ghm, layer_w, eps, h_shared=True, chain_u=True
                )
                outs = (out, u0_n, u1_n)
                g_main = (g_out_qkv,)
            else:
                q, k, v, u0_n, u1_n = sm.apply_simplex_qkv_gates_rmsnorm(
                    h, u0, u1, alpha, ghm, layer_w, eps, layer_w.w_rms_qkv, eps,
                    out_dtype=torch.bfloat16, h_shared=True, chain_u=True,
                )
                outs = (q, k, v, u0_n, u1_n)
                g_main = (g_y0, g_y1, g_y2)

            if alias_case == "same_grad_tensor":
                g_keep = g_shared_init.clone()
                assert g_keep._base is None
                g_pair = (g_keep, g_keep) if aliased else (g_shared_init.clone(), g_shared_init.clone())
                watch = g_keep
                watch_ref = g_shared_init
            else:
                g_pair = (u0.detach(), u1.detach()) if aliased else (u0_base.clone(), u1_base.clone())
                assert g_pair[0]._base is None and g_pair[1]._base is None
                watch = (u0, u1)
                watch_ref = (u0_base, u1_base)

            grads = torch.autograd.grad(outs, (h, u0, u1, alpha, ghm), grad_outputs=(*g_main, *g_pair))
            if aliased:
                if alias_case == "same_grad_tensor":
                    assert torch.equal(watch, watch_ref), f"{fn_kind} mutated shared incoming grad!"
                else:
                    assert torch.equal(watch[0].detach(), watch_ref[0]), f"{fn_kind} mutated saved u0!"
                    assert torch.equal(watch[1].detach(), watch_ref[1]), f"{fn_kind} mutated saved u1!"
            return grads

        ref_grads = _run_case(aliased=False)
        got_grads = _run_case(aliased=True)
        for nm, r_g, g_g in zip(("dh", "du0", "du1", "dalpha", "dghm"), ref_grads, got_grads, strict=True):
            assert torch.equal(g_g, r_g), (
                f"{fn_kind}/{alias_case}/{nm} mismatch: max_diff={(g_g - r_g).abs().max().item()}"
            )

print("SIMPLEX_ACCUM_DU_ALIAS_SAFETY_OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = str(pathlib.Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SIMPLEX_ACCUM_DU_ALIAS_SAFETY_OK" in proc.stdout


def test_sm120_sass_simplex_msg_gate_rmsnorm_bwd_rogu() -> None:
    """Verify _simplex_msg_gate_rmsnorm_bwd_rogu_kernel compiles to sm_120 with STACK:0 approx:0."""
    if not pathlib.Path("/usr/local/cuda/bin/cuobjdump").exists():
        pytest.skip("cuobjdump unavailable")

    sig_rogu = {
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
        "gu0_ptr": "*fp32",
        "gu1_ptr": "*fp32",
        "dfg_mg_ptr": "*bf16",
        "dh_epi_ptr": "*fp32",
        "du0_ptr": "*fp32",
        "du1_ptr": "*fp32",
        "g_alpha_ptr": "*fp32",
        "N": "i32",
        "stride_h_g": "i32",
        "stride_a_n": "i32",
        "stride_a_g": "i32",
        "stride_ir_g": "i32",
        "stride_gu0_n": "i32",
        "stride_gu1_n": "i32",
        "stride_dh_g": "i32",
    }
    for g_val, h_shared, rw_shared in ((3, True, True), (3, False, False), (1, True, True)):
        st = _audit_cubin(
            sm._simplex_msg_gate_rmsnorm_bwd_rogu_kernel,
            sig_rogu,
            {
                "H": 2304,
                "G": g_val,
                "H_SHARED": h_shared,
                "RW_SHARED": rw_shared,
                "BLOCK_H": 4096,
                "HAS_DY0": True,
                "HAS_DY1": g_val == 3,
                "HAS_DY2": g_val == 3,
                "ACC_FP64": False,
                "ACCUM_DU": True,
                "HAS_GU0": True,
                "HAS_GU1": True,
            },
            ptr_count=17,
            num_warps=8,
        )
        assert st["stack"] == 0 and st["local"] == 0 and st["stl"] == 0 and st["ldl"] == 0
        assert st["ptx_approx"] == 0 and st["ldg128"] > 0 and st["stg128"] > 0


def test_simplex_msg_gate_rmsnorm_rogu_interpret_parity() -> None:
    """Verify _simplex_msg_gate_rmsnorm_bwd_rogu_kernel matches baseline bwd incl. read-only gu0/gu1 under TRITON_INTERPRET=1."""
    script = r"""
import torch
from halo.models.families import inkling2_simplex_msg as sm

torch.manual_seed(61)
N, H, BLOCK_H = 3, 2304, 4096
for G, h_shared, rw_shared in ((3, True, True), (3, False, False), (1, True, True)):
    fg_mg = torch.randn(G, N, 2 * H, dtype=torch.bfloat16) * 0.5
    h = (torch.randn(N, H, dtype=torch.float32) if h_shared else torch.randn(G, N, H, dtype=torch.float32)) * 0.5
    u0 = torch.randn(N, H, dtype=torch.float32) * 0.5
    u1 = torch.randn(N, H, dtype=torch.float32) * 0.5
    alpha = torch.rand(N, G, dtype=torch.float32)
    rms_w = (torch.randn(H, dtype=torch.bfloat16) if rw_shared else torch.randn(G, H, dtype=torch.bfloat16)) * 0.2 + 1.0
    inv_r = torch.rand(G, N, dtype=torch.float32) + 0.5
    dy0 = torch.randn(N, H, dtype=torch.bfloat16) * 0.4
    dy1 = torch.randn(N, H, dtype=torch.bfloat16) * 0.4
    dy2 = torch.randn(N, H, dtype=torch.bfloat16) * 0.4
    gu0 = torch.randn(N, H, dtype=torch.float32) * 0.3
    gu1 = torch.randn(N, H, dtype=torch.float32) * 0.3

    dfg_ref = torch.empty_like(fg_mg)
    dh_ref = torch.empty_like(h)
    du0_ref = gu0.clone()
    du1_ref = gu1.clone()
    ga_ref = torch.empty(N, G, dtype=torch.float32)
    sm._simplex_msg_gate_rmsnorm_bwd_kernel[(N,)](
        fg_mg, h, u0, u1, alpha, rms_w, inv_r, dy0, dy1, dy2, dfg_ref, dh_ref, du0_ref, du1_ref, ga_ref,
        N, alpha.stride(0), alpha.stride(1),
        H=H, G=G, H_SHARED=h_shared, RW_SHARED=rw_shared, BLOCK_H=BLOCK_H,
        HAS_DY0=True, HAS_DY1=G == 3, HAS_DY2=G == 3, ACC_FP64=False, ACCUM_DU=True, num_warps=8,
    )

    dfg_got = torch.empty_like(fg_mg)
    dh_got = torch.empty_like(h)
    du0_got = torch.empty_like(u0)
    du1_got = torch.empty_like(u1)
    ga_got = torch.empty(N, G, dtype=torch.float32)
    sm._simplex_msg_gate_rmsnorm_bwd_rogu_kernel[(N,)](
        fg_mg, h, u0, u1, alpha, rms_w, inv_r, dy0, dy1, dy2, gu0, gu1,
        dfg_got, dh_got, du0_got, du1_got, ga_got,
        N, 0 if h_shared else h.stride(0), alpha.stride(0), alpha.stride(1),
        inv_r.stride(0), gu0.stride(0), gu1.stride(0), 0 if h_shared else dh_got.stride(0),
        H=H, G=G, H_SHARED=h_shared, RW_SHARED=rw_shared, BLOCK_H=BLOCK_H,
        HAS_DY0=True, HAS_DY1=G == 3, HAS_DY2=G == 3, ACC_FP64=False,
        ACCUM_DU=True, HAS_GU0=True, HAS_GU1=True, num_warps=8,
    )
    for nm, r_t, g_t in zip(("dfg", "dh", "du0", "du1", "ga"), (dfg_ref, dh_ref, du0_ref, du1_ref, ga_ref), (dfg_got, dh_got, du0_got, du1_got, ga_got), strict=True):
        assert torch.allclose(g_t.float(), r_t.float(), atol=1e-5, rtol=1e-5), f"ROGU {nm} diff={(g_t.float() - r_t.float()).abs().max().item()}"

print("SIMPLEX_RMSNORM_BWD_ROGU_OK")
"""
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    repo_root = str(pathlib.Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SIMPLEX_RMSNORM_BWD_ROGU_OK" in proc.stdout


def test_sm120_cute_simplex_superkernels_zero_spill_vectorized(tmp_path: pathlib.Path) -> None:
    """Offline sm_120a SASS audit for CuTe-DSL Simplex BMM, MsgGate Fwd, and MsgGate Bwd RoGu superkernels."""
    import shutil  # noqa: PLC0415

    if not sm._HAS_CUTE_SIMPLEX_BMM or shutil.which("cuobjdump") is None:
        pytest.skip("cutlass.cute or cuobjdump unavailable")
    import cutlass  # noqa: PLC0415
    import cutlass.cute as cute  # noqa: PLC0415
    from quack.compile_utils import make_fake_stream  # noqa: PLC0415

    def _audit_cute(op, args) -> dict[str, int]:
        compiled = cute.compile(
            op,
            *args,
            make_fake_stream(),
            options=f"--enable-tvm-ffi --gpu-arch sm_120a --keep-cubin --dump-dir {tmp_path}",
        )
        cubin = compiled.artifacts.CUBIN
        data = pathlib.Path(cubin).read_bytes() if isinstance(cubin, str) else cubin
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(data)
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        m_reg = re.search(r"REG:(\d+)", res)
        m_stack = re.search(r"STACK:(\d+)", res)
        m_local = re.search(r"LOCAL:(\d+)", res)
        assert m_reg and m_stack and m_local, res
        return {
            "reg": int(m_reg.group(1)),
            "stack": int(m_stack.group(1)),
            "local": int(m_local.group(1)),
            "ldg128": sass.count("LDG.E.128"),
            "stg128": sass.count("STG.E.128"),
            "lu16": sass.count("LDG.E.U16"),
            "bar": sass.count("BAR.SYNC"),
        }

    n_sym, g_sym, m_sym = cute.sym_int(), cute.sym_int(), cute.sym_int()
    f32, bf16 = cutlass.Float32, cutlass.BFloat16

    def _ft(dt, shape, stride, align=16):
        return cute.runtime.make_fake_tensor(dt, shape, stride=stride, assumed_align=align)

    st_bmm = _audit_cute(
        sm._SimplexBmmK64AliasedSm120(),
        [
            _ft(bf16, (g_sym, m_sym, 64), (cute.sym_int(divisibility=8), 64, 1)),
            _ft(bf16, (g_sym, 64, 4608), (64 * 4608, 4608, 1)),
            _ft(bf16, (g_sym, m_sym, 4608), (cute.sym_int(divisibility=8), 4608, 1)),
        ],
    )
    assert st_bmm["stack"] == 0 and st_bmm["local"] == 0 and st_bmm["reg"] <= 96 and st_bmm["bar"] <= 4

    st_fwd = _audit_cute(
        sm._SimplexMsgGateRmsnormFwdSm120(3, True, True),
        [
            _ft(bf16, (3, n_sym, 4608), (cute.sym_int(divisibility=8), 4608, 1)),
            _ft(bf16, (1, n_sym, 2304), (cute.sym_int(divisibility=8), 2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 3), (cute.sym_int(), cute.sym_int()), 4),
            _ft(bf16, (1, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(f32, (3, n_sym), (cute.sym_int(), 1), 4),
            f32(1e-6),
        ],
    )
    assert (
        st_fwd["stack"] == 0
        and st_fwd["local"] == 0
        and st_fwd["reg"] <= 96
        and st_fwd["lu16"] == 0
        and st_fwd["ldg128"] >= 10
        and st_fwd["stg128"] >= 3
        and st_fwd["bar"] <= 2
    )

    st_bwd = _audit_cute(
        sm._SimplexMsgGateRmsnormBwdRoguSm120(3, True, True, True, True),
        [
            _ft(bf16, (3, n_sym, 4608), (cute.sym_int(divisibility=8), 4608, 1)),
            _ft(bf16, (1, n_sym, 2304), (cute.sym_int(divisibility=8), 2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 3), (cute.sym_int(), cute.sym_int()), 4),
            _ft(bf16, (1, 2304), (2304, 1)),
            _ft(f32, (3, n_sym), (cute.sym_int(), 1), 4),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (cute.sym_int(divisibility=8), 1)),
            _ft(f32, (n_sym, 2304), (cute.sym_int(divisibility=8), 1)),
            _ft(bf16, (3, n_sym, 4608), (cute.sym_int(divisibility=8), 4608, 1)),
            _ft(f32, (1, n_sym, 2304), (cute.sym_int(divisibility=8), 2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 3), (3, 1), 4),
        ],
    )
    assert (
        st_bwd["stack"] == 0
        and st_bwd["local"] == 0
        and st_bwd["reg"] <= 128
        and st_bwd["lu16"] == 0
        and st_bwd["ldg128"] >= 16
        and st_bwd["stg128"] >= 8
        and st_bwd["bar"] <= 8
    )

    # FP32 h_in variants (live training BAR output is FP32) + zero-SMEM G=1.
    st_bwd_f32_g1 = _audit_cute(
        sm._SimplexMsgGateRmsnormBwdRoguSm120(1, True, True, True, True),
        [
            _ft(bf16, (1, n_sym, 4608), (cute.sym_int(divisibility=8), 4608, 1)),
            _ft(f32, (1, n_sym, 2304), (cute.sym_int(divisibility=8), 2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 1), (cute.sym_int(), cute.sym_int()), 4),
            _ft(bf16, (1, 2304), (2304, 1)),
            _ft(f32, (1, n_sym), (cute.sym_int(), 1), 4),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (cute.sym_int(divisibility=8), 1)),
            _ft(f32, (n_sym, 2304), (cute.sym_int(divisibility=8), 1)),
            _ft(bf16, (1, n_sym, 4608), (cute.sym_int(divisibility=8), 4608, 1)),
            _ft(f32, (1, n_sym, 2304), (cute.sym_int(divisibility=8), 2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 1), (1, 1), 4),
        ],
    )
    assert (
        st_bwd_f32_g1["stack"] == 0
        and st_bwd_f32_g1["local"] == 0
        and st_bwd_f32_g1["reg"] <= 96
        and st_bwd_f32_g1["lu16"] == 0
        and st_bwd_f32_g1["bar"] <= 3
    )

    # Verify FP32 h_in G=3 CuTe-DSL backward compiles zero-spill and CPU tensors cleanly skip CuTe guards.
    st_bwd_f32_g3 = _audit_cute(
        sm._SimplexMsgGateRmsnormBwdRoguSm120(3, True, True, True, True),
        [
            _ft(bf16, (3, n_sym, 4608), (cute.sym_int(divisibility=8), 4608, 1)),
            _ft(f32, (1, n_sym, 2304), (cute.sym_int(divisibility=8), 2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 3), (cute.sym_int(), cute.sym_int()), 4),
            _ft(bf16, (1, 2304), (2304, 1)),
            _ft(f32, (3, n_sym), (cute.sym_int(), 1), 4),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(bf16, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (cute.sym_int(divisibility=8), 1)),
            _ft(f32, (n_sym, 2304), (cute.sym_int(divisibility=8), 1)),
            _ft(bf16, (3, n_sym, 4608), (cute.sym_int(divisibility=8), 4608, 1)),
            _ft(f32, (1, n_sym, 2304), (cute.sym_int(divisibility=8), 2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 2304), (2304, 1)),
            _ft(f32, (n_sym, 3), (3, 1), 4),
        ],
    )
    assert (
        st_bwd_f32_g3["stack"] == 0
        and st_bwd_f32_g3["local"] == 0
        and st_bwd_f32_g3["reg"] <= 128
        and st_bwd_f32_g3["lu16"] == 0
        and st_bwd_f32_g3["bar"] <= 8
    )

    z_bf = torch.zeros((3, 4, 4608), dtype=torch.bfloat16)
    z_h = torch.zeros((4, 2304), dtype=torch.float32)
    z_a = torch.zeros((4, 3), dtype=torch.float32)
    z_w = torch.zeros((2304,), dtype=torch.bfloat16)
    z_ir = torch.zeros((3, 4), dtype=torch.float32)
    z_dy = torch.zeros((4, 2304), dtype=torch.bfloat16)
    assert not sm._try_launch_simplex_msg_bwd_cute(
        z_bf,
        z_h,
        z_h,
        z_h,
        z_a,
        z_w,
        z_ir,
        z_dy,
        z_dy,
        z_dy,
        z_h,
        z_h,
        z_bf,
        z_h,
        z_h,
        z_h,
        z_a,
        h_dim=2304,
        g_count=3,
        h_shared=True,
        rw_shared=True,
        has_dy0=True,
        has_dy1=True,
        has_dy2=True,
        has_gu0=True,
        has_gu1=True,
        acc_fp64=False,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
