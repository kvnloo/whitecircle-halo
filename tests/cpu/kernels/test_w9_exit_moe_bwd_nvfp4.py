"""CPU, TRITON_INTERPRET, and offline sm_120 SASS tests for HALO_MOE_MXFP8_BWD_NVFP4."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import sm120_nvfp4_grouped_mm as gmm


def _dummy_bank(quant_format: str, num_experts: int, out_features: int, in_features: int):
    if quant_format == "mxfp8":
        data = torch.zeros((num_experts, out_features, in_features), dtype=torch.float8_e4m3fn)
        scales = torch.full((num_experts, out_features, in_features // 32), 127, dtype=torch.uint8)
        global_scale = None
    else:
        data = torch.zeros((num_experts, out_features, in_features // 2), dtype=torch.uint8)
        scales = torch.ones((num_experts, out_features, in_features // 16), dtype=torch.float8_e4m3fn)
        global_scale = torch.ones((num_experts,), dtype=torch.float32)
    return SimpleNamespace(
        quant_format=quant_format,
        data=data,
        scales=scales,
        global_scale=global_scale,
        num_experts=num_experts,
        out_features=out_features,
        in_features=in_features,
    )


def test_env_var_mode_parsing_and_layer_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_MOE_MXFP8_BWD_NVFP4", raising=False)
    assert gmm.moe_mxfp8_bwd_nvfp4_mode() == "16384_exclude_last"
    assert not gmm.moe_mxfp8_bwd_nvfp4_enabled(8192)
    assert gmm.moe_mxfp8_bwd_nvfp4_enabled(16384)
    assert gmm.moe_mxfp8_bwd_nvfp4_enabled(65536)

    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "16384")
    assert gmm.moe_mxfp8_bwd_nvfp4_mode() == "16384"
    assert not gmm.moe_mxfp8_bwd_nvfp4_enabled(8192)
    assert gmm.moe_mxfp8_bwd_nvfp4_enabled(16384)
    assert gmm.moe_mxfp8_bwd_nvfp4_enabled(65536)

    for raw in ("0", "false", "no", "none", "off", "invalid", "-1"):
        monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", raw)
        assert gmm.moe_mxfp8_bwd_nvfp4_mode() == "off"
        assert not gmm.moe_mxfp8_bwd_nvfp4_enabled(65536)

    for raw in ("1", "true", "yes", "on", "all"):
        monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", raw)
        assert gmm.moe_mxfp8_bwd_nvfp4_mode() == "on"
        assert gmm.moe_mxfp8_bwd_nvfp4_enabled(8192)
        assert gmm.moe_mxfp8_bwd_nvfp4_enabled(None)
        assert not gmm.moe_mxfp8_bwd_nvfp4_enabled(0)

    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "32768")
    assert gmm.moe_mxfp8_bwd_nvfp4_mode() == "32768"
    assert not gmm.moe_mxfp8_bwd_nvfp4_enabled(8192)
    assert not gmm.moe_mxfp8_bwd_nvfp4_enabled(16384)
    assert gmm.moe_mxfp8_bwd_nvfp4_enabled(32768)
    assert gmm.moe_mxfp8_bwd_nvfp4_enabled(81920)
    assert gmm.moe_mxfp8_bwd_nvfp4_enabled(None)

    banks = [_dummy_bank("mxfp8", 2, 2304, 1152) for _ in range(4)]
    gmm.register_frozen_banks_order(banks)
    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "exclude_last")
    assert gmm.moe_mxfp8_bwd_nvfp4_mode() == "exclude_last"
    assert [gmm.moe_mxfp8_bwd_nvfp4_enabled(65536, b.data) for b in banks] == [True, True, True, False]


def test_dispatch_gating_keeps_mxfp8_fwd_exact_and_enables_nvfp4_bwd(monkeypatch: pytest.MonkeyPatch) -> None:
    gu_banks = [_dummy_bank("mxfp8", 4, 2304, 2304) for _ in range(4)]
    dn_banks = [_dummy_bank("mxfp8", 4, 2304, 1152) for _ in range(4)]
    gmm.register_frozen_banks_order(gu_banks + dn_banks)

    tokens = torch.zeros((1024, 2304), dtype=torch.bfloat16)
    offs = torch.tensor([2048, 4096, 6144, 8192], dtype=torch.int32)

    monkeypatch.setattr(gmm, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(gmm, "supports_sm120_frozen_grouped_mm", lambda *_a, **_k: True)
    monkeypatch.setattr(gmm, "get_or_build_w4a4_bwd_cache", lambda _b: ("wt", "sf", "gm", "gr"))

    # Explicit "off": MXFP8 SonicMoE / W4A4 bwd completely disabled.
    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "off")
    assert not gmm.supports_sm120_w4a4_bwd(tokens, offs, "mxfp8", 2304, 1152, total_m=65536, w_data=dn_banks[0].data)
    assert not gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[0], dn_banks[0], total_m=65536)
    assert not gmm.can_use_sm120_algebraic_dw(tokens, offs, gu_banks[0], dn_banks[0], 65536)

    # Default (unset -> "16384_exclude_last"): M < 16384 and the final MXFP8 layer keep the exact MXFP8 backward, while
    # M >= 16384 enables NVFP4 bwd + Reverse SonicMoE + algebraic_dw on the non-final MXFP8 layers.
    monkeypatch.delenv("HALO_MOE_MXFP8_BWD_NVFP4", raising=False)
    assert not gmm.supports_sm120_w4a4_fwd(tokens, offs, "mxfp8", 2304, 2304, has_a_idx=True)
    assert not gmm.supports_sm120_sonicmoe_glu_down_fwd(
        torch.zeros((8192, 2304), dtype=torch.bfloat16), offs, "mxfp8", dn_banks[0].data, dn_banks[0].global_scale
    )
    assert not gmm.supports_sm120_w4a4_bwd(tokens, offs, "mxfp8", 2304, 1152, total_m=8192, w_data=dn_banks[0].data)
    assert not gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[0], dn_banks[0], total_m=8192)
    assert not gmm.can_use_sm120_algebraic_dw(tokens, offs, gu_banks[0], dn_banks[0], 8192)
    assert gmm.supports_sm120_w4a4_bwd(tokens, offs, "mxfp8", 2304, 1152, total_m=16384, w_data=dn_banks[0].data)
    assert gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[0], dn_banks[0], total_m=16384)
    assert gmm.can_use_sm120_algebraic_dw(tokens, offs, gu_banks[0], dn_banks[0], 16384)
    assert not gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[3], dn_banks[3], total_m=65536)
    assert not gmm.can_use_sm120_algebraic_dw(tokens, offs, gu_banks[3], dn_banks[3], 65536)

    # Mode "exclude_last": L20..L22 enabled, final L23 excluded.
    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "exclude_last")
    assert gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[2], dn_banks[2], total_m=65536)
    assert not gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[3], dn_banks[3], total_m=65536)
    assert not gmm.can_use_sm120_algebraic_dw(tokens, offs, gu_banks[3], dn_banks[3], 65536)

    # Numeric threshold "32768": off at M=8192 and M=16384, on from M=32768.
    monkeypatch.setenv("HALO_MOE_MXFP8_BWD_NVFP4", "32768")
    assert not gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[0], dn_banks[0], total_m=8192)
    assert not gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[0], dn_banks[0], total_m=16384)
    assert gmm.supports_sm120_sonicmoe_ffn(tokens, offs, gu_banks[0], dn_banks[0], total_m=32768)
    assert gmm.can_use_sm120_algebraic_dw(tokens, offs, gu_banks[0], dn_banks[0], 32768)


def test_w4a4_bwd_cache_evicts_stale_w8a8_bwd_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    bank = _dummy_bank("mxfp8", 2, 128, 128)
    key = id(bank.data)
    gmm._w8a8_bwd_cache[key] = (torch.empty(1), torch.empty(1))
    gmm._w4a4_bwd_cache.pop(key, None)

    fake_entry = (torch.empty(1), torch.empty(1), torch.empty(1), torch.empty(1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (40 * 1024**3, 96 * 1024**3))
    monkeypatch.setattr(gmm, "build_mxfp8_to_nvfp4_bwd_tensors", lambda *_a, **_k: fake_entry)

    try:
        out = gmm.get_or_build_w4a4_bwd_cache(bank)
        assert out is fake_entry
        assert key not in gmm._w8a8_bwd_cache
        assert gmm._w4a4_bwd_cache[key] is fake_entry
    finally:
        gmm._w4a4_bwd_cache.pop(key, None)
        gmm._w8a8_bwd_cache.pop(key, None)


def test_build_mxfp8_to_nvfp4_bwd_tensors_interpret_parity() -> None:
    """Run Triton kernels under TRITON_INTERPRET=1 in a clean CPU subprocess and verify transpose + dgrad parity."""
    code = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.sm120_nvfp4_grouped_mm import build_mxfp8_to_nvfp4_bwd_tensors

lut = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

for (e_cnt, n_out, k_in) in ((2, 256, 128), (2, 128, 256)):
    gen = torch.Generator().manual_seed(17 + n_out)
    w_ref = torch.randn((e_cnt, n_out, k_in), generator=gen, dtype=torch.float32)
    for e in range(e_cnt):
        w_ref[e] *= 0.1 * (e + 1)
    blocks = w_ref.view(e_cnt, n_out, k_in // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
    code_u8 = (torch.ceil(torch.log2(amax / 448.0)).to(torch.int32) + 127).clamp(1, 253).to(torch.uint8)
    sc_f32 = (code_u8.to(torch.int32) << 23).view(torch.float32)
    w_f8 = (blocks / sc_f32.unsqueeze(-1)).to(torch.float8_e4m3fn).view(e_cnt, n_out, k_in).contiguous()
    w_deq = (w_f8.float().view(e_cnt, n_out, k_in // 32, 32) * sc_f32.unsqueeze(-1)).view(e_cnt, n_out, k_in)

    wt_data, sfb_t, wt_g_max, wt_g_ratio = build_mxfp8_to_nvfp4_bwd_tensors(w_f8, code_u8, use_ptx=False)
    assert wt_data.shape == (e_cnt, k_in, n_out // 2) and wt_data.dtype == torch.uint8
    assert sfb_t.shape == (e_cnt, k_in // 128, n_out // 64, 32, 4, 4) and sfb_t.dtype == torch.float8_e4m3fn
    assert wt_g_max.shape == (1,) and wt_g_ratio.shape == (e_cnt,)

    g_expected = (w_deq.abs().amax(dim=(1, 2)) / (448.0 * 4.0)).clamp(min=1e-12)
    g_got = wt_g_max * wt_g_ratio
    assert torch.allclose(g_got, g_expected, rtol=1e-5, atol=1e-6), (g_got, g_expected)

    lo = (wt_data & 0x0F).to(torch.long)
    hi = ((wt_data >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).view(e_cnt, k_in, n_out)
    sf = sfb_t.float().permute(0, 1, 4, 3, 2, 5).reshape(e_cnt, k_in, n_out // 16)
    wt_deq = (vals.view(e_cnt, k_in, n_out // 16, 16) * sf.unsqueeze(-1) * g_got.view(e_cnt, 1, 1, 1)).view(
        e_cnt, k_in, n_out
    )

    wt_ref = w_deq.transpose(1, 2).contiguous()
    cos = torch.nn.functional.cosine_similarity(wt_deq.flatten(), wt_ref.flatten(), dim=0).item()
    norm_r = wt_deq.norm().item() / wt_ref.norm().item()
    assert cos > 0.995, f"wt cos too low: {cos}"
    assert 0.99 < norm_r < 1.01, f"wt norm_r out of range: {norm_r}"

    # Verify dgrad matmul dY @ W parity (dY: [16, N] @ W_mxfp8 [N, K] -> [16, K]).
    dy = torch.randn((e_cnt, 16, n_out), generator=gen, dtype=torch.float32)
    dx_ref = torch.bmm(dy, w_deq)
    dx_nvfp4 = torch.bmm(dy, wt_deq.transpose(1, 2))
    dx_cos = torch.nn.functional.cosine_similarity(dx_nvfp4.flatten(), dx_ref.flatten(), dim=0).item()
    assert dx_cos > 0.995, f"dgrad cos too low: {dx_cos}"
print("INTERPRET_PARITY_OK")
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run(["python3", "-c", code], capture_output=True, text=True, env=env, check=False)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "INTERPRET_PARITY_OK" in res.stdout


def test_mxfp8_to_nvfp4_bwd_sm120_sass_zero_spill() -> None:
    """Offline sm_120 cubin compile + cuobjdump resource audit (STACK:0, LOCAL:0, STL=0, LDL=0)."""
    target = GPUTarget("cuda", 120, 32)
    specs = [
        (
            "amax_gu",
            gmm._mxfp8_expert_amax_kernel,
            {"w_ptr": "*fp8e4nv", "sc_ptr": "*u8", "amax_i32_ptr": "*i32"},
            {"N": 2304, "K": 2304, "BLOCK_N": 32},
        ),
        (
            "bwd_transpose_gu",
            gmm._mxfp8_to_nvfp4_46_bwd_transpose_kernel,
            {
                "w_ptr": "*fp8e4nv",
                "sc_ptr": "*u8",
                "g_ptr": "*fp32",
                "wt_q_ptr": "*u8",
                "sfb_t_blocked_ptr": "*fp8e4nv",
            },
            {"N": 2304, "K": 2304, "SCALE_MODE": 0, "USE_PTX": True},
        ),
        (
            "bwd_transpose_dn",
            gmm._mxfp8_to_nvfp4_46_bwd_transpose_kernel,
            {
                "w_ptr": "*fp8e4nv",
                "sc_ptr": "*u8",
                "g_ptr": "*fp32",
                "wt_q_ptr": "*u8",
                "sfb_t_blocked_ptr": "*fp8e4nv",
            },
            {"N": 2304, "K": 1152, "SCALE_MODE": 0, "USE_PTX": True},
        ),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, kernel, sig, consts in specs:
            src = ASTSource(fn=kernel, signature=sig, constexprs=consts)
            compiled = triton.compile(src, target=target, options={"num_warps": 4, "num_stages": 2})
            cubin = compiled.asm["cubin"]
            path = os.path.join(tmpdir, f"{name}.cubin")
            with open(path, "wb") as f:
                f.write(cubin)
            res_u = subprocess.run(["cuobjdump", "-res-usage", path], capture_output=True, text=True, check=True)
            m_reg = re.search(r"REG:(\d+)", res_u.stdout)
            m_stk = re.search(r"STACK:(\d+)", res_u.stdout)
            m_loc = re.search(r"LOCAL:(\d+)", res_u.stdout)
            assert m_reg is not None and int(m_reg.group(1)) <= 96, f"{name}: {res_u.stdout}"
            assert m_stk is not None and int(m_stk.group(1)) == 0, f"{name} stack spill: {res_u.stdout}"
            assert m_loc is not None and int(m_loc.group(1)) == 0, f"{name} local spill: {res_u.stdout}"
            res_s = subprocess.run(["cuobjdump", "-sass", path], capture_output=True, text=True, check=True)
            assert not re.search(r"\b(?:STL|LDL)\b", res_s.stdout), f"{name} emitted STL/LDL"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
