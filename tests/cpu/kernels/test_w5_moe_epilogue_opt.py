"""CPU, TRITON_INTERPRET bit-exactness, and offline SM120 SASS checks for Wave 5 MoE algebraic dw and fused wabs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget

from halo.kernels.sm120_nvfp4_grouped_mm import (
    _SONICMOE_FFN_MIN_M,
    _SONICMOE_SERIALIZE_ONCE_MIN_M,
    _fused_softcapped_glu_bwd_dw_rkloop_kernel,
    _reduce_f32_amax_to_i32_kernel,
    can_use_sm120_algebraic_dw,
    moe_algebraic_dw_enabled,
    moe_fused_wabs_enabled,
    supports_sm120_sonicmoe_ffn,
)


def test_env_gating_algebraic_dw_and_fused_wabs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_MOE_ALGEBRAIC_DW", raising=False)
    assert not moe_algebraic_dw_enabled(4096)
    assert moe_algebraic_dw_enabled(8192)
    assert moe_algebraic_dw_enabled(16384)
    assert moe_algebraic_dw_enabled(65536)

    # Reverse SonicMoE FFN unlocks at M >= 8192 while keeping forward gate_up Serialize-Once at M >= 32768.
    assert _SONICMOE_FFN_MIN_M == 8192
    assert _SONICMOE_SERIALIZE_ONCE_MIN_M == 32768

    monkeypatch.setenv("HALO_MOE_ALGEBRAIC_DW", "off")
    assert not moe_algebraic_dw_enabled(65536)

    monkeypatch.setenv("HALO_MOE_ALGEBRAIC_DW", "on")
    assert moe_algebraic_dw_enabled(128)
    assert not moe_algebraic_dw_enabled(0)

    monkeypatch.setenv("HALO_MOE_ALGEBRAIC_DW", "32768")
    assert not moe_algebraic_dw_enabled(16384)
    assert moe_algebraic_dw_enabled(32768)

    monkeypatch.setenv("HALO_MOE_FUSED_WABS", "off")
    assert not moe_fused_wabs_enabled(torch.device("cpu"))

    # can_use_sm120_algebraic_dw & supports_sm120_sonicmoe_ffn reject non-NVFP4, misaligned, and below-threshold total_m.
    monkeypatch.delenv("HALO_MOE_ALGEBRAIC_DW", raising=False)
    toks = torch.empty((16, 2304), dtype=torch.bfloat16)
    offs = torch.tensor([8, 16], dtype=torch.int32)
    gu_nv = SimpleNamespace(quant_format="nvfp4", out_features=2304, in_features=2304, global_scale=torch.ones(2))
    dn_nv = SimpleNamespace(quant_format="nvfp4", out_features=2304, in_features=1152, global_scale=torch.ones(2))
    dn_fp8 = SimpleNamespace(quant_format="mxfp8", out_features=2304, in_features=1152, global_scale=None)
    assert not can_use_sm120_algebraic_dw(toks, offs, gu_nv, dn_nv, 4096)
    assert not can_use_sm120_algebraic_dw(toks, offs, gu_nv, dn_fp8, 65536)
    assert not can_use_sm120_algebraic_dw(toks, None, gu_nv, dn_nv, 65536)
    assert not supports_sm120_sonicmoe_ffn(toks, offs, gu_nv, dn_nv, total_m=4096)


def test_glu_bwd_dw_rkloop_and_reduce_triton_interpret_parity() -> None:
    """Subprocess TRITON_INTERPRET=1 bit-exact qa/sfa/pts parity + exact algebraic dw and amax reducer."""
    script = r"""
import torch
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _fused_softcapped_glu_bwd_dw_rkloop_kernel,
    _fused_softcapped_glu_bwd_varlen_nvfp4_kernel,
    _reduce_f32_amax_to_i32_kernel,
    _softcapped_glu_grad_bound,
)

for saved_fp8_gu in (True, False):
    torch.manual_seed(77 + int(saved_fp8_gu))
    num_experts, k_mid = 4, 128
    counts = [37, 0, 65, 29]
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    total_m = int(offs[-1].item())
    gate_cap, up_cap = 4.0, 25.0
    grad_bound = _softcapped_glu_grad_bound(gate_cap, up_cap)

    gu_bf16 = torch.randn(total_m, 2 * k_mid, dtype=torch.bfloat16) * 2.0
    rk = k_mid // 64
    if saved_fp8_gu:
        gu_src = torch.empty((total_m, 2 * k_mid), dtype=torch.float8_e4m3fn)
        gu_sc = torch.empty((total_m, 2 * rk), dtype=torch.float16)
        gu_deq = torch.empty((total_m, 2 * k_mid), dtype=torch.float32)
        for half in range(2):
            for c_blk in range(rk):
                sl = gu_bf16[:, half * k_mid + c_blk * 64 : half * k_mid + (c_blk + 1) * 64].float()
                sc = (sl.abs().amax(dim=1) / 448.0).clamp(min=6.103515625e-5).to(torch.float16)
                gu_sc[:, half * rk + c_blk] = sc
                q8 = (sl / sc.float()[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                gu_src[:, half * k_mid + c_blk * 64 : half * k_mid + (c_blk + 1) * 64] = q8
                gu_deq[:, half * k_mid + c_blk * 64 : half * k_mid + (c_blk + 1) * 64] = q8.float() * sc.float()[:, None]
    else:
        gu_src = gu_bf16
        gu_sc = offs
        gu_deq = gu_bf16.float()

    d_mid = torch.randn(total_m, k_mid, dtype=torch.bfloat16) * 0.5
    rw = torch.rand(total_m, dtype=torch.float32) * 0.3 + 0.05
    g_ratio = torch.rand(num_experts, dtype=torch.float32) * 0.5 + 0.5
    amax_val = (d_mid.float().abs() * rw[:, None].abs()).amax().to(torch.float32)
    amax_i32 = amax_val.view(torch.int32).reshape(1)
    sr_seed = torch.tensor([12345], dtype=torch.int32)
    total_padded_rm = (total_m + num_experts * 128) // 128

    pts_ref = torch.empty((1,), dtype=torch.float32)
    qa_ref = torch.empty((total_m, k_mid), dtype=torch.uint8)
    sfa_ref = torch.zeros((1, total_padded_rm, (2 * k_mid) // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
    _fused_softcapped_glu_bwd_varlen_nvfp4_kernel[(4,)](
        gu_src,
        gu_sc,
        d_mid,
        rw,
        g_ratio,
        amax_i32,
        pts_ref,
        qa_ref,
        sfa_ref,
        offs,
        sr_seed,
        gate_cap,
        up_cap,
        grad_bound,
        K=k_mid,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=4,
        SAVED_FP8_GU=saved_fp8_gu,
        HAS_ROW_WEIGHT=True,
        USE_G_RATIO=True,
        USE_MS_EDEN=False,
        USE_PTX=False,
    )

    pts_dw = torch.empty((1,), dtype=torch.float32)
    qa_dw = torch.empty((total_m, k_mid), dtype=torch.uint8)
    sfa_dw = torch.zeros((1, total_padded_rm, (2 * k_mid) // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
    dw_out = torch.empty((total_m,), dtype=torch.float32)
    _fused_softcapped_glu_bwd_dw_rkloop_kernel[(4,)](
        gu_src,
        gu_sc,
        d_mid,
        rw,
        g_ratio,
        amax_i32,
        pts_dw,
        qa_dw,
        sfa_dw,
        dw_out,
        offs,
        sr_seed,
        gate_cap,
        up_cap,
        grad_bound,
        K=k_mid,
        NUM_EXPERTS=num_experts,
        NUM_PROGS=4,
        SAVED_FP8_GU=saved_fp8_gu,
        HAS_ROW_WEIGHT=True,
        USE_G_RATIO=True,
        USE_MS_EDEN=False,
        USE_PTX=False,
    )

    assert torch.equal(qa_dw, qa_ref), f"qa mismatch (saved_fp8={saved_fp8_gu})"
    assert torch.equal(sfa_dw.view(torch.uint8), sfa_ref.view(torch.uint8)), f"sfa mismatch (saved_fp8={saved_fp8_gu})"
    assert torch.equal(pts_dw, pts_ref), f"pts mismatch (saved_fp8={saved_fp8_gu})"

    gate_f, up_f = gu_deq[:, :k_mid], gu_deq[:, k_mid:]
    a_ref = (gate_cap * torch.tanh(gate_f / gate_cap)) * torch.sigmoid(gate_f) * (up_cap * torch.tanh(up_f / up_cap))
    dw_ref = (d_mid.float() * a_ref).sum(dim=1)
    assert torch.nn.functional.cosine_similarity(dw_out, dw_ref, dim=0).item() > 0.999999
    assert (dw_out - dw_ref).abs().max().item() < 5e-5

torch.manual_seed(9)
x = torch.rand((9, 513), dtype=torch.float32) * 3.5
out_i32 = torch.zeros((1,), dtype=torch.int32)
_reduce_f32_amax_to_i32_kernel[(2,)](x, out_i32, x.numel(), BLOCK_SIZE=256)
expected = x.amax().to(torch.float32).view(torch.int32).reshape(1)
assert torch.equal(out_i32, expected)
print("W5_MOE_EPILOGUE_OPT_PARITY_OK")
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
    assert res.returncode == 0, f"TRITON_INTERPRET parity failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "W5_MOE_EPILOGUE_OPT_PARITY_OK" in res.stdout


def test_sm120_cubin_zero_stack_spills() -> None:
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump unavailable")

    sig_dw = {
        "gu_ptr": "*fp8e4nv",
        "gu_sc_ptr": "*fp16",
        "dmid_ptr": "*bf16",
        "row_weights_ptr": "*fp32",
        "g_ratio_ptr": "*fp32",
        "amax_dmid_i32_ptr": "*i32",
        "pts_a_out_ptr": "*fp32",
        "qa_ptr": "*u8",
        "sfa_ptr": "*fp8e4nv",
        "dw_ptr": "*fp32",
        "offs_ptr": "*i32",
        "sr_seed_ptr": "*i32",
        "gate_cap": "fp32",
        "up_cap": "fp32",
        "grad_bound": "fp32",
    }
    for saved_fp8 in (True, False):
        sig = dict(sig_dw)
        if not saved_fp8:
            sig["gu_ptr"] = "*bf16"
            sig["gu_sc_ptr"] = "*i32"
        ce = {
            "K": 1152,
            "NUM_EXPERTS": 128,
            "NUM_PROGS": 752,
            "SAVED_FP8_GU": saved_fp8,
            "HAS_ROW_WEIGHT": True,
            "USE_G_RATIO": True,
            "USE_MS_EDEN": False,
            "USE_PTX": True,
        }
        src = triton.compiler.ASTSource(fn=_fused_softcapped_glu_bwd_dw_rkloop_kernel, signature=sig, constexprs=ce)
        res = triton.compile(src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 8, "num_stages": 2})
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(res.asm["cubin"])
            cubin = f.name
        try:
            out_res = subprocess.run([cuobjdump, "-res-usage", cubin], capture_output=True, text=True, check=True).stdout
            out_sass = subprocess.run([cuobjdump, "-sass", cubin], capture_output=True, text=True, check=True).stdout
            assert "STACK:0" in out_res and "LOCAL:0" in out_res, out_res
            assert "STL" not in out_sass and "LDL" not in out_sass
        finally:
            os.unlink(cubin)

    src_red = triton.compiler.ASTSource(
        fn=_reduce_f32_amax_to_i32_kernel,
        signature={"x_ptr": "*fp32", "out_i32_ptr": "*i32", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": 2048},
    )
    res_red = triton.compile(src_red, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4, "num_stages": 2})
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(res_red.asm["cubin"])
        cubin = f.name
    try:
        out_res = subprocess.run([cuobjdump, "-res-usage", cubin], capture_output=True, text=True, check=True).stdout
        assert "STACK:0" in out_res and "LOCAL:0" in out_res, out_res
    finally:
        os.unlink(cubin)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
