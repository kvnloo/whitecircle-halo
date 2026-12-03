"""CPU, TRITON_INTERPRET, and offline sm_120 SASS tests for Wave 9 Target #5C1/_absmax_i32 and #5C2/quantize_tokens_bwd_sr."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import sm120_nvfp4_grouped_mm as gmm


def test_t5c1_absmax_i32_interpret_bit_exact() -> None:
    """Verify _launch_absmax_i32 and _absmax_i32_kernel are bit-exact across aligned, unaligned, and zero inputs."""
    code = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.sm120_nvfp4_grouped_mm import _absmax_i32_kernel, _launch_absmax_i32

gen = torch.Generator().manual_seed(123)
for shape in ((16, 2304), (1, 4096), (7, 13), (1, 1), (3, 4097)):
    x = (torch.randn(shape, generator=gen, dtype=torch.float32) * 3.5).to(torch.bfloat16)
    got_i32 = _launch_absmax_i32(x, num_sms=4)
    got = got_i32.view(torch.float32).item()
    ref = x.float().abs().amax().item()
    assert got == ref, f"shape={shape}: got={got} != ref={ref}"

# Verify all-zero tensor returns exact 0.0 and explicit ALIGNED_N8=False/True parity.
z = torch.zeros((4, 64), dtype=torch.bfloat16)
assert _launch_absmax_i32(z, num_sms=4).view(torch.float32).item() == 0.0

x_al = (torch.randn((2, 4096), generator=gen, dtype=torch.float32) * 7.25).to(torch.bfloat16)
a0 = torch.zeros((1,), dtype=torch.int32)
a1 = torch.zeros((1,), dtype=torch.int32)
_absmax_i32_kernel[(2,)](x_al, a0, x_al.numel(), BLOCK_SIZE=4096, ALIGNED_N8=False, num_warps=8)
_absmax_i32_kernel[(2,)](x_al, a1, x_al.numel(), BLOCK_SIZE=4096, ALIGNED_N8=True, num_warps=8)
assert torch.equal(a0, a1)
print("T5C1_INTERPRET_OK")
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run(["python3", "-c", code], capture_output=True, text=True, env=env, check=False)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "T5C1_INTERPRET_OK" in res.stdout


def test_t5c2_quantize_tokens_nvfp4_bwd_sr_interpret_unbiased_and_eden() -> None:
    """Verify Philox4_32_7 SR unbiasedness, exact pts/sc, tail masking, and USE_MS_EDEN=True parity."""
    code = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
from halo.kernels.sm120_nvfp4_grouped_mm import _launch_absmax_i32, _quantize_tokens_nvfp4_bwd_sr_kernel

lut = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

gen = torch.Generator().manual_seed(77)
n_tokens, k_dim = 19, 128  # intentionally non-multiple-of-32 rows to test m_mask!
dy = (torch.randn((n_tokens, k_dim), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16)
amax_i32 = _launch_absmax_i32(dy, num_sms=4)
dy_f32 = dy.float()
amax_val = amax_i32.view(torch.float32).item()

# 1. Exact pts_dy, sc_f32, and 32-draw Monte Carlo unbiasedness (USE_MS_EDEN=False)
expected_pts = max(amax_val * (1.00001 / (448.0 * 6.0)), 1e-12)
expected_sc = (dy_f32.view(n_tokens, k_dim // 16, 16) / expected_pts).abs().amax(dim=-1) / 6.0
expected_sc = expected_sc.clamp(max=448.0)

acc_deq = torch.zeros_like(dy_f32)
n_draws = 32
for draw in range(n_draws):
    seed = torch.tensor([1000 + draw * 17], dtype=torch.int32)
    pts = torch.empty((1,), dtype=torch.float32)
    q_tok = torch.empty((n_tokens, k_dim // 2), dtype=torch.uint8)
    sc_tok = torch.empty((n_tokens, k_dim // 16), dtype=torch.float32)
    _quantize_tokens_nvfp4_bwd_sr_kernel[(triton.cdiv(n_tokens, 32), k_dim // 64)](
        dy, amax_i32, pts, q_tok, sc_tok, seed, n_tokens, K=k_dim, USE_MS_EDEN=False, USE_PTX=False, num_warps=4
    )
    assert abs(pts.item() - expected_pts) <= 1e-7
    assert torch.allclose(sc_tok, expected_sc, rtol=1e-6, atol=1e-7)
    lo = (q_tok & 0x0F).to(torch.long)
    hi = ((q_tok >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).view(n_tokens, k_dim // 16, 16)
    deq = (vals * sc_tok.unsqueeze(-1) * pts.item()).view(n_tokens, k_dim)
    acc_deq += deq

mean_deq = acc_deq / n_draws
cos_mc = torch.nn.functional.cosine_similarity(mean_deq.flatten(), dy_f32.flatten(), dim=0).item()
mean_err = (mean_deq - dy_f32).mean().abs().item()
assert cos_mc > 0.998, f"SR MC cosine too low: {cos_mc}"
assert mean_err < 1e-2, f"SR MC bias too high: {mean_err}"

# 2. USE_MS_EDEN=True path preserved
seed = torch.tensor([42], dtype=torch.int32)
pts_e = torch.empty((1,), dtype=torch.float32)
q_e = torch.empty((n_tokens, k_dim // 2), dtype=torch.uint8)
sc_e = torch.empty((n_tokens, k_dim // 16), dtype=torch.float32)
_quantize_tokens_nvfp4_bwd_sr_kernel[(triton.cdiv(n_tokens, 32), k_dim // 64)](
    dy, amax_i32, pts_e, q_e, sc_e, seed, n_tokens, K=k_dim, USE_MS_EDEN=True, USE_PTX=False, num_warps=4
)
lo = (q_e & 0x0F).to(torch.long)
hi = ((q_e >> 4) & 0x0F).to(torch.long)
vals = torch.stack((lut[lo], lut[hi]), dim=-1).view(n_tokens, k_dim // 16, 16)
deq_e = (vals * sc_e.unsqueeze(-1) * pts_e.item()).view(n_tokens, k_dim)
cos_e = torch.nn.functional.cosine_similarity(deq_e.flatten(), dy_f32.flatten(), dim=0).item()
assert cos_e > 0.99, f"MS-EDEN cosine too low: {cos_e}"
print("T5C2_INTERPRET_OK")
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run(["python3", "-c", code], capture_output=True, text=True, env=env, check=False)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "T5C2_INTERPRET_OK" in res.stdout


def test_t5c1_t5c2_sm120_sass_vec128_and_zero_spill() -> None:
    """Offline sm_120 cubin compile + cuobjdump audit: STACK:0, LOCAL:0, STL=0, LDL=0, U16=0, LDG128>0."""
    target = GPUTarget("cuda", 120, 32)
    specs = [
        (
            "t5c1_absmax_aligned",
            gmm._absmax_i32_kernel,
            {"x_ptr": "*bf16", "out_i32_ptr": "*i32", "n_elements": "i32"},
            {"BLOCK_SIZE": 4096, "ALIGNED_N8": True},
            8,
            32,
        ),
        (
            "t5c2_quant_tok_sr",
            gmm._quantize_tokens_nvfp4_bwd_sr_kernel,
            {
                "dy_ptr": "*bf16",
                "amax_i32_ptr": "*i32",
                "pts_dy_out_ptr": "*fp32",
                "q_tok_ptr": "*u8",
                "sc_tok_ptr": "*fp32",
                "sr_seed_ptr": "*i32",
                "n_tokens": "i32",
            },
            {"K": 2304, "USE_MS_EDEN": False, "USE_PTX": True},
            4,
            56,
        ),
        (
            "t5c2_quant_tok_eden",
            gmm._quantize_tokens_nvfp4_bwd_sr_kernel,
            {
                "dy_ptr": "*bf16",
                "amax_i32_ptr": "*i32",
                "pts_dy_out_ptr": "*fp32",
                "q_tok_ptr": "*u8",
                "sc_tok_ptr": "*fp32",
                "sr_seed_ptr": "*i32",
                "n_tokens": "i32",
            },
            {"K": 2304, "USE_MS_EDEN": True, "USE_PTX": True},
            4,
            64,
        ),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, kernel, sig, consts, num_warps, max_reg in specs:
            attrs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
            src = ASTSource(fn=kernel, signature=sig, constexprs=consts, attrs=attrs)
            compiled = triton.compile(src, target=target, options={"num_warps": num_warps, "num_stages": 2})
            path = os.path.join(tmpdir, f"{name}.cubin")
            with open(path, "wb") as f:
                f.write(compiled.asm["cubin"])
            res_u = subprocess.run(["cuobjdump", "-res-usage", path], capture_output=True, text=True, check=True)
            m_reg = re.search(r"REG:(\d+)", res_u.stdout)
            m_stk = re.search(r"STACK:(\d+)", res_u.stdout)
            m_loc = re.search(r"LOCAL:(\d+)", res_u.stdout)
            assert m_reg is not None and int(m_reg.group(1)) <= max_reg, f"{name}: {res_u.stdout}"
            assert m_stk is not None and int(m_stk.group(1)) == 0, f"{name} stack spill: {res_u.stdout}"
            assert m_loc is not None and int(m_loc.group(1)) == 0, f"{name} local spill: {res_u.stdout}"

            res_s = subprocess.run(["cuobjdump", "-sass", path], capture_output=True, text=True, check=True)
            sass = res_s.stdout
            assert not re.search(r"\b(?:STL|LDL)\b", sass), f"{name} emitted STL/LDL"
            assert not re.search(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.U16\b", sass), f"{name} emitted scalar LDG.E.U16"
            assert not re.search(r"\bSTG\.E(?:\.[A-Z0-9]+)*\.U16\b", sass), f"{name} emitted scalar STG.E.U16"
            assert re.search(r"\bLDG\.E(?:\.[A-Z0-9]+)*\.128\b", sass), f"{name} missing vectorized LDG.E.128"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
