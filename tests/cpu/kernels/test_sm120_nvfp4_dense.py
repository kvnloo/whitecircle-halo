"""CPU tests for SM120 dense NVFP4/MXFP8 blocked quantizers and frozen linear helpers."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import sm120_nvfp4_dense as m

_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _unblock_sf_2d(sf_blocked: torch.Tensor, m_rows: int, k_blocks: int) -> torch.Tensor:
    """Invert ``(RM, RK, 32, 4, 4)`` blocked SM120 scale layout to dense ``[M, k_blocks]``."""
    rm, rk = sf_blocked.shape[0], sf_blocked.shape[1]
    dense = sf_blocked.permute(0, 3, 2, 1, 4).reshape(rm * 128, rk * 4)
    return dense[:m_rows, :k_blocks]


def _dequant_nvfp4_op(op, k_orig: int) -> torch.Tensor:
    q_u8 = op.qdata.view(torch.uint8)
    m_rows = q_u8.shape[0]
    lo = _E2M1_LUT[(q_u8 & 0x0F).to(torch.int64)]
    hi = _E2M1_LUT[((q_u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(m_rows, -1)
    k_pad = vals.shape[1]
    sf_dense = _unblock_sf_2d(op.scale, m_rows, k_pad // 16).to(torch.float32)
    pts = op.per_tensor_scale.to(torch.float32)
    dq = (vals.reshape(m_rows, k_pad // 16, 16) * sf_dense[:, :, None] * pts).reshape(m_rows, k_pad)
    return dq[:, :k_orig]


def _dequant_mxfp8_op(op, k_orig: int) -> torch.Tensor:
    q_f32 = op.qdata.to(torch.float32)
    m_rows, k_pad = q_f32.shape
    sf_u8 = _unblock_sf_2d(op.scale.view(torch.uint8), m_rows, k_pad // 32).to(torch.int32)
    scale_f32 = torch.where(
        sf_u8 == 0,
        torch.zeros_like(sf_u8, dtype=torch.float32),
        torch.ldexp(torch.ones_like(sf_u8, dtype=torch.float32), sf_u8 - 127),
    )
    dq = (q_f32.reshape(m_rows, k_pad // 32, 32) * scale_f32[:, :, None]).reshape(m_rows, k_pad)
    return dq[:, :k_orig]


def _make_realistic_bf16(m_rows: int, k_cols: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((m_rows, k_cols), generator=gen, dtype=torch.float32)
    ch = torch.exp(torch.randn((1, k_cols), generator=gen) * 0.35)
    outliers = (torch.rand((m_rows, k_cols), generator=gen) > 0.985).float()
    x = x * ch * (1.0 + 3.0 * outliers)
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return x.to(torch.bfloat16).contiguous()


def _run_in_triton_interpret(fn_name: str, *args: object) -> None:
    """Run ``fn_name`` directly if ``TRITON_INTERPRET=1``, else in a clean CPU interpreter subprocess."""
    if os.environ.get("TRITON_INTERPRET") == "1":
        globals()[fn_name](*args)
        return
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = f"import tests.cpu.kernels.test_sm120_nvfp4_dense as t; t.{fn_name}(*{args!r})"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _check_mxfp8_blocked(m_rows: int, k_cols: int) -> None:
    x = _make_realistic_bf16(m_rows, k_cols, seed=11)
    op = m.quantize_2d_mxfp8_blocked(x)
    assert op.qdata.shape == (m_rows, ((k_cols + 127) // 128) * 128)
    assert op.scale.shape == ((m_rows + 127) // 128, (k_cols + 127) // 128, 32, 4, 4)

    dq = _dequant_mxfp8_op(op, k_cols)
    cos = float(F.cosine_similarity(dq.flatten(), x.float().flatten(), dim=0).item())
    # Triton's CPU interpreter has a known fp32->float8e4nv odd-binade carry bug (~0.001 cos loss vs sm_120 hardware).
    assert cos > 0.997, f"MXFP8 cosine too low for {(m_rows, k_cols)}: {cos}"

    if op.qdata.shape[1] > k_cols:
        assert torch.all(op.qdata[:, k_cols:].float() == 0.0)
    sf_full = op.scale.view(torch.uint8).permute(0, 3, 2, 1, 4).reshape(-1, op.scale.shape[1] * 4)
    if sf_full.shape[0] > m_rows:
        assert torch.all(sf_full[m_rows:] == 0)


def _check_nvfp4_fwd_blocked(m_rows: int, k_cols: int) -> None:
    x = _make_realistic_bf16(m_rows, k_cols, seed=23)
    op = m.quantize_2d_nvfp4_fwd_blocked(x)
    k_pad = ((k_cols + 63) // 64) * 64
    assert op.qdata.shape == (m_rows, k_pad // 2)
    assert op.scale.shape == ((m_rows + 127) // 128, k_pad // 64, 32, 4, 4)

    dq = _dequant_nvfp4_op(op, k_cols)
    cos = float(F.cosine_similarity(dq.flatten(), x.float().flatten(), dim=0).item())
    norm_ratio = float(dq.norm().item() / x.float().norm().item())
    assert cos > 0.985, f"NVFP4 4/6 cosine too low for {(m_rows, k_cols)}: {cos}"
    assert 0.985 < norm_ratio < 1.015, f"NVFP4 4/6 norm drift for {(m_rows, k_cols)}: {norm_ratio}"

    sf_full = op.scale.permute(0, 3, 2, 1, 4).reshape(-1, op.scale.shape[1] * 4)
    if sf_full.shape[0] > m_rows:
        assert torch.all(sf_full[m_rows:].float() == 0.0)


def _check_nvfp4_bwd_sr_unbiased() -> None:
    gen = torch.Generator().manual_seed(41)
    x = torch.randn((32, 128), generator=gen, dtype=torch.bfloat16)
    acc = torch.zeros((32, 128), dtype=torch.float64)
    n_draws = 64
    for _ in range(n_draws):
        op = m.quantize_2d_nvfp4_bwd_sr_blocked(x)
        acc += _dequant_nvfp4_op(op, 128).to(torch.float64)
    mean_dq = (acc / n_draws).to(torch.float32)
    cos = float(F.cosine_similarity(mean_dq.flatten(), x.float().flatten(), dim=0).item())
    norm_ratio = float(mean_dq.norm().item() / x.float().norm().item())
    rel_l2 = float((mean_dq - x.float()).norm().item() / x.float().norm().item())
    assert cos > 0.9995, f"Philox-SR NVFP4 mean cosine too low: {cos}"
    assert 0.995 < norm_ratio < 1.005, f"Philox-SR NVFP4 norm bias: {norm_ratio}"
    assert rel_l2 < 0.03, f"Philox-SR NVFP4 relative L2 too high: {rel_l2}"


@pytest.mark.parametrize("shape", [(32, 128), (70, 192), (130, 152)])
def test_quantize_2d_mxfp8_blocked_parity_and_padding(shape):
    _run_in_triton_interpret("_check_mxfp8_blocked", shape[0], shape[1])


@pytest.mark.parametrize("shape", [(32, 128), (70, 192), (130, 152)])
def test_quantize_2d_nvfp4_fwd_blocked_46_parity_and_padding(shape):
    _run_in_triton_interpret("_check_nvfp4_fwd_blocked", shape[0], shape[1])


def test_quantize_2d_nvfp4_bwd_sr_blocked_unbiased():
    _run_in_triton_interpret("_check_nvfp4_bwd_sr_unbiased")


def test_env_knobs_and_cpu_fallback(monkeypatch):
    monkeypatch.setenv("HALO_DENSE_LOWP_MODE", "mxfp8_fwd_nvfp4_bwd")
    monkeypatch.setenv("HALO_DENSE_LOWP_MIN_TOKENS", "4096")
    monkeypatch.setenv("HALO_LM_HEAD_LOWP_MODE", "mxfp8")
    monkeypatch.setenv("HALO_LM_HEAD_LOWP_MIN_TOKENS", "2048")
    assert m.dense_lowp_mode() == "mxfp8_fwd_nvfp4_bwd"
    assert m.dense_lowp_min_tokens() == 4096
    assert m.lm_head_lowp_mode() == "mxfp8"
    assert m.lm_head_lowp_min_tokens() == 2048

    x = torch.randn(16, 128, dtype=torch.bfloat16)
    w = torch.randn(128, 128, dtype=torch.bfloat16)
    out = m.dense_lowp_linear(x, w, mode="nvfp4", min_tokens=1)
    assert torch.equal(out, F.linear(x, w))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
