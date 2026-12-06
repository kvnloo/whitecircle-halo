"""CPU, TRITON_INTERPRET bit-exactness, and offline SM120 SASS checks for Wave 5 MoE algebraic dw and fused wabs."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget

import halo.kernels.sm120_nvfp4_grouped_mm as gmm
from halo.kernels.moe_permute import _gather_reduce_kernel
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _SONICMOE_FFN_MIN_M,
    _SONICMOE_SERIALIZE_ONCE_MIN_M,
    _fused_softcapped_glu_bwd_dw_rkloop_1tile_kernel,
    _fused_softcapped_glu_bwd_dw_rkloop_kernel,
    _fused_softcapped_glu_varlen_nvfp4_kernel,
    _gather_nvfp4_varlen_blocked_kernel,
    _reduce_f32_amax_to_i32_kernel,
    _resolve_glu_bwd_dw_rkloop_schedule,
    can_use_sm120_algebraic_dw,
    moe_algebraic_dw_enabled,
    moe_fused_wabs_enabled,
    moe_mxfp8_bwd_nvfp4_enabled,
    moe_mxfp8_bwd_nvfp4_mode,
    register_frozen_banks_order,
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
    assert not gmm._can_use_sm120_moe_aux_cute(torch.device("cpu"))
    assert gmm._get_or_compile_glu_bwd_nvfp4_sm120(4480, 128, True, True, True, True, False) is None
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert not gmm._can_use_sm120_moe_aux_cute(torch.device("cpu"))
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)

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


def test_mxfp8_bwd_nvfp4_16384_exclude_last(monkeypatch: pytest.MonkeyPatch) -> None:
    banks = [
        SimpleNamespace(
            quant_format="mxfp8",
            out_features=2304,
            in_features=1152,
            data=torch.empty((2, 2304, 1152), dtype=torch.float8_e4m3fn),
        )
        for _ in range(4)
    ]
    register_frozen_banks_order(banks)

    monkeypatch.delenv("HALO_MOE_MXFP8_BWD_NVFP4", raising=False)
    assert moe_mxfp8_bwd_nvfp4_mode() == "16384_exclude_last"
    assert [moe_mxfp8_bwd_nvfp4_enabled(8192, b.data) for b in banks] == [False, False, False, False]
    assert [moe_mxfp8_bwd_nvfp4_enabled(65536, b.data) for b in banks] == [True, True, True, False]

    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "16384")
    assert moe_mxfp8_bwd_nvfp4_mode() == "16384"
    assert [moe_mxfp8_bwd_nvfp4_enabled(65536, b.data) for b in banks] == [True, True, True, True]

    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "16384_exclude_last")
    assert moe_mxfp8_bwd_nvfp4_mode() == "16384_exclude_last"
    assert [moe_mxfp8_bwd_nvfp4_enabled(8192, b.data) for b in banks] == [False, False, False, False]
    assert [moe_mxfp8_bwd_nvfp4_enabled(16384, b.data) for b in banks] == [True, True, True, False]
    assert [moe_mxfp8_bwd_nvfp4_enabled(65536, b.data) for b in banks] == [True, True, True, False]
    assert moe_mxfp8_bwd_nvfp4_enabled(None, banks[0].data) is True
    assert moe_mxfp8_bwd_nvfp4_enabled(None, banks[3].data) is False

    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "0_exclude_last")
    assert moe_mxfp8_bwd_nvfp4_mode() == "off"
    assert not moe_mxfp8_bwd_nvfp4_enabled(65536, banks[0].data)


def test_glu_bwd_dw_rkloop_schedule_selection() -> None:
    assert _resolve_glu_bwd_dw_rkloop_schedule(8192, 128, 188) == ("1tile", 256 + 128, 3)
    assert _resolve_glu_bwd_dw_rkloop_schedule(16384, 128, 188) == ("1tile", 512 + 128, 3)
    assert _resolve_glu_bwd_dw_rkloop_schedule(32768, 128, 188) == ("1tile", 1024 + 128, 2)
    assert _resolve_glu_bwd_dw_rkloop_schedule(49151, 128, 188) == ("1tile", 1536 + 128, 2)
    assert _resolve_glu_bwd_dw_rkloop_schedule(49152, 128, 188) == ("persistent", 564, 1)
    assert _resolve_glu_bwd_dw_rkloop_schedule(65536, 128, 188) == ("persistent", 564, 1)
    assert _resolve_glu_bwd_dw_rkloop_schedule(81920, 128, 80) == ("persistent", 240, 1)
    assert _resolve_glu_bwd_dw_rkloop_schedule(81920, 128, 256) == ("persistent", 564, 1)


def test_glu_bwd_dw_rkloop_and_reduce_triton_interpret_parity() -> None:
    """Subprocess TRITON_INTERPRET=1 bit-exact pts/sfa/dw parity, 1-tile==persistent qa, and unbiased rand4x SR."""
    script = r"""
import torch
import triton
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _fused_softcapped_glu_bwd_dw_rkloop_1tile_kernel,
    _fused_softcapped_glu_bwd_dw_rkloop_kernel,
    _fused_softcapped_glu_bwd_varlen_nvfp4_kernel,
    _reduce_f32_amax_to_i32_kernel,
    _softcapped_glu_grad_bound,
)

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_varlen_nvfp4(qa_u8, sfa_blocked, offs, pts_val, g_ratio, cols):
    total_m = qa_u8.shape[0]
    lo = E2M1_LUT[(qa_u8 & 0x0F).long()]
    hi = E2M1_LUT[((qa_u8 >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(total_m, cols)
    out = torch.empty((total_m, cols), dtype=torch.float32)
    m_start = 0
    for e, m_end in enumerate(offs.tolist()):
        m_len = m_end - m_start
        if m_len > 0:
            base_rm = (m_start // 128) + e
            rm_e = (m_len + 127) // 128
            sf_blk = sfa_blocked[0, base_rm : base_rm + rm_e].permute(0, 3, 2, 1, 4).reshape(rm_e * 128, cols // 16)
            sf_e = sf_blk[:m_len].float()
            v_e = vals[m_start:m_end].reshape(m_len, cols // 16, 16) * sf_e[:, :, None]
            out[m_start:m_end] = v_e.reshape(m_len, cols) * (pts_val / float(g_ratio[e].item()))
        m_start = m_end
    return out


for saved_fp8_gu in (True, False):
    for use_ms_eden in (False, True):
        torch.manual_seed(77 + int(saved_fp8_gu) * 10 + int(use_ms_eden))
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
            gu_src, gu_sc, d_mid, rw, g_ratio, amax_i32, pts_ref, qa_ref, sfa_ref, offs, sr_seed,
            gate_cap, up_cap, grad_bound,
            K=k_mid, NUM_EXPERTS=num_experts, NUM_PROGS=4, SAVED_FP8_GU=saved_fp8_gu,
            HAS_ROW_WEIGHT=True, USE_G_RATIO=True, USE_MS_EDEN=use_ms_eden, USE_PTX=False,
        )

        pts_dw = torch.empty((1,), dtype=torch.float32)
        qa_dw = torch.empty((total_m, k_mid), dtype=torch.uint8)
        sfa_dw = torch.zeros((1, total_padded_rm, (2 * k_mid) // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
        dw_out = torch.empty((total_m,), dtype=torch.float32)
        _fused_softcapped_glu_bwd_dw_rkloop_kernel[(4,)](
            gu_src, gu_sc, d_mid, rw, g_ratio, amax_i32, pts_dw, qa_dw, sfa_dw, dw_out, offs, sr_seed,
            gate_cap, up_cap, grad_bound,
            K=k_mid, NUM_EXPERTS=num_experts, NUM_PROGS=4, SAVED_FP8_GU=saved_fp8_gu,
            HAS_ROW_WEIGHT=True, USE_G_RATIO=True, USE_MS_EDEN=use_ms_eden, USE_PTX=False, RK_NUM_STAGES=1,
        )

        pts_1t = torch.empty((1,), dtype=torch.float32)
        qa_1t = torch.empty((total_m, k_mid), dtype=torch.uint8)
        sfa_1t = torch.zeros((1, total_padded_rm, (2 * k_mid) // 64, 32, 4, 4), dtype=torch.float8_e4m3fn)
        dw_1t = torch.empty((total_m,), dtype=torch.float32)
        grid_1t = triton.cdiv(total_m, 32) + num_experts
        _fused_softcapped_glu_bwd_dw_rkloop_1tile_kernel[(grid_1t,)](
            gu_src, gu_sc, d_mid, rw, g_ratio, amax_i32, pts_1t, qa_1t, sfa_1t, dw_1t, offs, sr_seed,
            gate_cap, up_cap, grad_bound,
            K=k_mid, NUM_EXPERTS=num_experts, SAVED_FP8_GU=saved_fp8_gu,
            HAS_ROW_WEIGHT=True, USE_G_RATIO=True, USE_MS_EDEN=use_ms_eden, USE_PTX=False, RK_NUM_STAGES=1,
        )

        # Persistent and 1-tile must be 0-ULP bit-identical on ALL outputs (qa, sfa, pts, dw).
        assert torch.equal(qa_1t, qa_dw), f"1tile vs pers qa mismatch (fp8={saved_fp8_gu}, eden={use_ms_eden})"
        assert torch.equal(sfa_1t.view(torch.uint8), sfa_dw.view(torch.uint8))
        assert torch.equal(pts_1t, pts_dw)
        assert torch.equal(dw_1t, dw_out)

        # Scale factors and global pts must remain 0-ULP bit-exact vs varlen reference.
        assert torch.equal(sfa_dw.view(torch.uint8), sfa_ref.view(torch.uint8))
        assert torch.equal(pts_dw, pts_ref)
        if use_ms_eden:
            assert torch.equal(qa_dw, qa_ref), f"ms_eden qa mismatch (fp8={saved_fp8_gu})"

        gate_f, up_f = gu_deq[:, :k_mid], gu_deq[:, k_mid:]
        tg = torch.tanh(gate_f / gate_cap)
        tu = torch.tanh(up_f / up_cap)
        sg = torch.sigmoid(gate_f)
        act = (gate_cap * tg) * sg
        a_ref = act * (up_cap * tu)
        dw_ref = (d_mid.float() * a_ref).sum(dim=1)
        assert torch.nn.functional.cosine_similarity(dw_out, dw_ref, dim=0).item() > 0.999999
        assert (dw_out - dw_ref).abs().max().item() < 5e-5

        if not use_ms_eden and saved_fp8_gu:
            # Verify 32-draw unbiasedness of tl.rand4x (Philox4_32_7) SR against FP32 d_gate_up.
            dout = d_mid.float() * rw[:, None]
            dgu_ref = torch.cat(
                [dout * (up_cap * tu) * ((1.0 - tg * tg) * sg + act * (1.0 - sg)), dout * act * (1.0 - tu * tu)],
                dim=1,
            )
            acc = torch.zeros_like(dgu_ref)
            n_draws = 32
            for s in range(n_draws):
                seed_t = torch.tensor([1000 + s], dtype=torch.int32)
                _fused_softcapped_glu_bwd_dw_rkloop_1tile_kernel[(grid_1t,)](
                    gu_src, gu_sc, d_mid, rw, g_ratio, amax_i32, pts_1t, qa_1t, sfa_1t, dw_1t, offs, seed_t,
                    gate_cap, up_cap, grad_bound,
                    K=k_mid, NUM_EXPERTS=num_experts, SAVED_FP8_GU=True,
                    HAS_ROW_WEIGHT=True, USE_G_RATIO=True, USE_MS_EDEN=False, USE_PTX=False, RK_NUM_STAGES=1,
                )
                acc += dequant_varlen_nvfp4(qa_1t, sfa_1t, offs, float(pts_1t.item()), g_ratio, 2 * k_mid)
            mean_dq = acc / n_draws
            cos_mc = torch.nn.functional.cosine_similarity(mean_dq.reshape(-1), dgu_ref.reshape(-1), dim=0).item()
            rel_bias = abs((mean_dq - dgu_ref).mean().item()) / (dgu_ref.abs().mean().item() + 1e-12)
            assert cos_mc > 0.998, f"rand4x SR MC cosine too low: {cos_mc}"
            assert rel_bias < 2e-3, f"rand4x SR MC bias too high: {rel_bias}"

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
    attrs_div16 = {(i,): [["tt.divisibility", 16]] for i in range(12)}

    compile_cases = [
        ("pers_fp8", _fused_softcapped_glu_bwd_dw_rkloop_kernel, True, {"NUM_PROGS": 564, "RK_NUM_STAGES": 2}, 72),
        ("pers_bf16", _fused_softcapped_glu_bwd_dw_rkloop_kernel, False, {"NUM_PROGS": 564, "RK_NUM_STAGES": 2}, 96),
        ("1tile_fp8_ns2", _fused_softcapped_glu_bwd_dw_rkloop_1tile_kernel, True, {"RK_NUM_STAGES": 2}, 64),
        ("1tile_bf16_ns3", _fused_softcapped_glu_bwd_dw_rkloop_1tile_kernel, False, {"RK_NUM_STAGES": 3}, 64),
    ]
    for name, fn, saved_fp8, extra_ce, max_regs in compile_cases:
        sig = dict(sig_dw)
        if not saved_fp8:
            sig["gu_ptr"] = "*bf16"
            sig["gu_sc_ptr"] = "*i32"
        ce = {
            "K": 1152,
            "NUM_EXPERTS": 128,
            "SAVED_FP8_GU": saved_fp8,
            "HAS_ROW_WEIGHT": True,
            "USE_G_RATIO": True,
            "USE_MS_EDEN": False,
            "USE_PTX": True,
            **extra_ce,
        }
        src = triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=ce, attrs=attrs_div16)
        res = triton.compile(src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 8, "num_stages": 2})
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(res.asm["cubin"])
            cubin = f.name
        try:
            out_res = subprocess.run(
                [cuobjdump, "-res-usage", cubin], capture_output=True, text=True, check=True
            ).stdout
            out_sass = subprocess.run([cuobjdump, "-sass", cubin], capture_output=True, text=True, check=True).stdout
            assert "STACK:0" in out_res and "LOCAL:0" in out_res, f"{name}:\n{out_res}"
            assert "STL" not in out_sass and "LDL" not in out_sass, f"{name} emitted local spill"
            assert "STG.E.U8" not in out_sass, f"{name} emitted uncoalesced STG.E.U8"
            m_reg = re.search(r"REG:(\d+)", out_res)
            assert m_reg is not None and int(m_reg.group(1)) <= max_regs, f"{name} REG too high:\n{out_res}"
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


def test_sm120_moe_glu_gather_zero_scalar_sass() -> None:
    """Offline SM120 SASS check: vectorized GLU fwd/bwd, gather_nvfp4_blocked, and gather_reduce emit 0 scalar U8/U16."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump unavailable")

    cases = [
        (
            "glu_bwd_rkloop",
            _fused_softcapped_glu_bwd_dw_rkloop_kernel,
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
                "dw_ptr": "*fp32",
                "offs_ptr": "*i32",
                "sr_seed_ptr": "*i32",
                "gate_cap": "fp32",
                "up_cap": "fp32",
                "grad_bound": "fp32",
            },
            {
                "K": 1152,
                "NUM_EXPERTS": 128,
                "NUM_PROGS": 564,
                "SAVED_FP8_GU": True,
                "HAS_ROW_WEIGHT": True,
                "USE_G_RATIO": True,
                "USE_MS_EDEN": False,
                "USE_PTX": True,
                "RK_NUM_STAGES": 1,
            },
            8,
            2,
            ("LDG.E.U8", "STG.E.U8"),
        ),
        (
            "glu_varlen_nvfp4",
            _fused_softcapped_glu_varlen_nvfp4_kernel,
            {
                "gu_ptr": "*bf16",
                "g_ratio_ptr": "*fp32",
                "pts_a_out_ptr": "*fp32",
                "qa_ptr": "*u8",
                "sfa_ptr": "*fp8e4nv",
                "gu_f8_ptr": "*fp8e4nv",
                "gu_sc_ptr": "*fp16",
                "offs_ptr": "*i32",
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
                "SCALE_MODE": 2,
                "SAVE_FP8_GU": True,
                "USE_PTX": True,
                "USE_HW_TANH": True,
            },
            4,
            2,
            ("LDG.E.U16", "STG.E.U8"),
        ),
        (
            "gather_nvfp4_blocked",
            _gather_nvfp4_varlen_blocked_kernel,
            {
                "q_tok_ptr": "*u8",
                "sc_tok_ptr": "*fp32",
                "a_idx_ptr": "*i32",
                "g_ratio_ptr": "*fp32",
                "qa_ptr": "*u8",
                "sfa_ptr": "*fp8e4nv",
                "offs_ptr": "*i32",
                "sr_seed_ptr": "*i32",
            },
            {
                "K": 2304,
                "NUM_EXPERTS": 128,
                "NUM_PROGS": 564,
                "RK_PER_TILE": 2,
                "USE_G_RATIO": True,
                "USE_SF_SR": False,
            },
            4,
            2,
            ("LDG.E.U8", "STG.E.U8"),
        ),
        (
            "gather_reduce_256",
            _gather_reduce_kernel,
            {
                "src_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "inv_map_ptr": "*i64",
                "out_ptr": "*bf16",
                "n_src": "i32",
                "hidden": "i32",
            },
            {"TOP_K": 8, "HAS_WEIGHT": True, "BLOCK_H": 256, "EVEN_H": True},
            2,
            3,
            ("LDG.E.U16",),
        ),
    ]
    for name, fn, sig, ce, nw, stg, forbidden in cases:
        res = triton.compile(
            triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=ce),
            target=GPUTarget("cuda", 120, 32),
            options={"num_warps": nw, "num_stages": stg},
        )
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
            f.write(res.asm["cubin"])
            cubin = f.name
        try:
            out_res = subprocess.run(
                [cuobjdump, "-res-usage", cubin], capture_output=True, text=True, check=True
            ).stdout
            out_sass = subprocess.run([cuobjdump, "-sass", cubin], capture_output=True, text=True, check=True).stdout
            assert "STACK:0" in out_res and "LOCAL:0" in out_res, f"{name}:\n{out_res}"
            assert "STL" not in out_sass and "LDL" not in out_sass, f"{name} spilled"
            for op in forbidden:
                assert op not in out_sass, f"{name} emitted {op}"
        finally:
            os.unlink(cubin)


def test_scatter_bf16_hoisted_rtok_zero_barrier_sass() -> None:
    """Offline sm_120a SASS check: 8-row hoisted rTok (8 LDG.E.64) + barrier-free scatter epilogue (<=4 BAR.SYNC)."""
    if not gmm._HAS_QUACK_SM120_EPI:
        pytest.skip("quack SM120 epilogue unavailable")
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump unavailable")

    script = r"""
import glob, os, subprocess, sys
import halo.kernels.sm120_nvfp4_grouped_mm as gmm

dump_dir = os.environ["CUTE_DSL_DUMP_DIR"]
cuobjdump = os.environ["CUOBJDUMP_BIN"]
compiled = gmm._get_or_compile_scatter_bf16_nvfp4_sm120(False, True)
assert compiled is not None
cubins = glob.glob(os.path.join(dump_dir, "*.cubin"))
assert cubins, f"no cubin dumped in {dump_dir}"
res = subprocess.check_output([cuobjdump, "-res-usage", cubins[0]], text=True)
sass = subprocess.check_output([cuobjdump, "-sass", cubins[0]], text=True).splitlines()
assert "LOCAL:0" in res and "STACK:0" in res and "REG:168" in res, res
ldg64 = sum(1 for line in sass if "LDG.E.64" in line)
bars = sum(1 for line in sass if "BAR.SYNC" in line)
redg = sum(1 for line in sass if "REDG.E.ADD.BF16x2" in line)
stl = sum(1 for line in sass if "STL" in line)
ldl = sum(1 for line in sass if "LDL" in line)
assert ldg64 == 8, f"expected 8 hoisted LDG.E.64, got {ldg64}"
assert bars <= 4, f"expected <=4 BAR.SYNC in barrier-free scatter epilogue, got {bars}"
assert redg == 64 and stl == 0 and ldl == 0, (redg, stl, ldl)
print(f"SCATTER_SASS_OK ldg64={ldg64} bars={bars} redg={redg}")
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
        tf.write(script)
        script_path = tf.name
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["CUTE_DSL_ARCH"] = "sm_120a"
            env["QUACK_ARCH"] = "sm_120a"
            env["CUTE_DSL_KEEP_CUBIN"] = "1"
            env["CUTE_DSL_DUMP_DIR"] = tmpdir
            env["CUOBJDUMP_BIN"] = cuobjdump
            res = subprocess.run(
                [sys.executable, script_path],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        assert res.returncode == 0, f"Scatter SASS failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "SCATTER_SASS_OK" in res.stdout
    finally:
        os.unlink(script_path)


def test_w14a_moe_aux_cute_and_triton_bwd_varlen_zero_spill_sass() -> None:
    """Offline sm_120a SASS check: W14-A CuTe-DSL gather/glu_fwd/glu_bwd + Triton glu_bwd_varlen zero-spill & vectorized."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump unavailable")

    sig_varlen = {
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
    }
    res_vl = triton.compile(
        triton.compiler.ASTSource(
            fn=gmm._fused_softcapped_glu_bwd_varlen_nvfp4_kernel,
            signature=sig_varlen,
            constexprs={
                "K": 1152,
                "NUM_EXPERTS": 128,
                "NUM_PROGS": 752,
                "SAVED_FP8_GU": True,
                "HAS_ROW_WEIGHT": True,
                "USE_G_RATIO": True,
                "USE_MS_EDEN": False,
                "USE_PTX": True,
            },
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 8, "num_stages": 2},
    )
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(res_vl.asm["cubin"])
        cubin = f.name
    try:
        out_res = subprocess.check_output([cuobjdump, "-res-usage", cubin], text=True)
        out_sass = subprocess.check_output([cuobjdump, "-sass", cubin], text=True)
        assert "STACK:0" in out_res and "LOCAL:0" in out_res, out_res
        assert "STL" not in out_sass and "LDL" not in out_sass
        assert "STG.E.U8" not in out_sass
    finally:
        os.unlink(cubin)

    if not gmm._HAS_QUACK_SM120_EPI:
        pytest.skip("quack SM120 CuTe-DSL unavailable")

    script = r"""
import glob, os, re, subprocess
import halo.kernels.sm120_nvfp4_grouped_mm as gmm

dump_dir = os.environ["CUTE_DSL_DUMP_DIR"]
cuobjdump = os.environ["CUOBJDUMP_BIN"]

cases = [
    ("gather_sr0", lambda: gmm._get_or_compile_gather_nvfp4_sm120(2304, 128, True, False, True), 48, 0, True),
    ("gather_sr1", lambda: gmm._get_or_compile_gather_nvfp4_sm120(2304, 128, True, True, True), 48, 0, True),
    ("glu_fwd_bf16", lambda: gmm._get_or_compile_glu_fwd_nvfp4_sm120(1152, 128, True, True, 1, False, True), 48, 0, True),
    ("glu_fwd_bf16_hwt0", lambda: gmm._get_or_compile_glu_fwd_nvfp4_sm120(1152, 128, True, True, 1, False, False), 56, 0, True),
    ("glu_fwd_fp8", lambda: gmm._get_or_compile_glu_fwd_nvfp4_sm120(1152, 128, True, True, 1, True, True), 64, 0, True),
    ("glu_bwd_fp8_dw1", lambda: gmm._get_or_compile_glu_bwd_nvfp4_sm120(1152, 128, True, True, True, True, False), 72, 1, True),
    ("glu_bwd_fp8_dw0", lambda: gmm._get_or_compile_glu_bwd_nvfp4_sm120(1152, 128, True, True, True, False, False), 64, 0, True),
]
for name, fn, max_reg, max_bar, forbid_u16 in cases:
    for old in glob.glob(os.path.join(dump_dir, "*")):
        os.unlink(old)
    compiled = fn()
    assert compiled is not None, name
    cubins = glob.glob(os.path.join(dump_dir, "*.cubin"))
    assert cubins, f"no cubin for {name}"
    res = subprocess.check_output([cuobjdump, "-res-usage", cubins[-1]], text=True)
    sass = subprocess.check_output([cuobjdump, "-sass", cubins[-1]], text=True)
    assert "LOCAL:0" in res and "STACK:0" in res, f"{name}: {res}"
    m_reg = re.search(r"REG:(\d+)", res)
    assert m_reg is not None and int(m_reg.group(1)) <= max_reg, f"{name}: {res}"
    bars = sass.count("BAR.SYNC")
    assert bars <= max_bar, f"{name}: bars={bars} > {max_bar}"
    assert "STL" not in sass and "LDL" not in sass, f"{name} spilled"
    assert "STG.E.U8" not in sass and "STG.E.U16" not in sass, f"{name} scalar store"
    if forbid_u16:
        assert "LDG.E.U16" not in sass, f"{name} scalar LDG.E.U16"
print("W14A_MOE_AUX_CUTE_SASS_OK")
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
        tf.write(script)
        script_path = tf.name
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["CUTE_DSL_ARCH"] = "sm_120a"
            env["QUACK_ARCH"] = "sm_120a"
            env["CUTE_DSL_KEEP_CUBIN"] = "1"
            env["CUTE_DSL_DUMP_DIR"] = tmpdir
            env["CUOBJDUMP_BIN"] = cuobjdump
            res = subprocess.run(
                [sys.executable, script_path],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        assert res.returncode == 0, f"W14-A CuTe SASS failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "W14A_MOE_AUX_CUTE_SASS_OK" in res.stdout
    finally:
        os.unlink(script_path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
