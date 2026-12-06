"""CPU tests for SM120 dense NVFP4/MXFP8 blocked quantizers and frozen linear helpers."""

from __future__ import annotations

import contextlib
import gc
import os
import subprocess
import sys
import weakref
from types import SimpleNamespace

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


def _check_nvfp4_bwd_sr_unbiased(use_e4m3_ceil: bool = True) -> None:
    gen = torch.Generator().manual_seed(41)
    x = torch.randn((32, 128), generator=gen, dtype=torch.bfloat16)
    acc = torch.zeros((32, 128), dtype=torch.float64)
    n_draws = 64
    for _ in range(n_draws):
        op = m.quantize_2d_nvfp4_bwd_sr_blocked(x, use_e4m3_ceil=use_e4m3_ceil)
        acc += _dequant_nvfp4_op(op, 128).to(torch.float64)
    mean_dq = (acc / n_draws).to(torch.float32)
    cos = float(F.cosine_similarity(mean_dq.flatten(), x.float().flatten(), dim=0).item())
    norm_ratio = float(mean_dq.norm().item() / x.float().norm().item())
    rel_l2 = float((mean_dq - x.float()).norm().item() / x.float().norm().item())
    assert cos > 0.9994, f"Philox-SR NVFP4 (ceil={use_e4m3_ceil}) mean cosine too low: {cos}"
    assert 0.994 < norm_ratio < 1.006, f"Philox-SR NVFP4 (ceil={use_e4m3_ceil}) norm bias: {norm_ratio}"
    assert rel_l2 < 0.035, f"Philox-SR NVFP4 (ceil={use_e4m3_ceil}) relative L2 too high: {rel_l2}"


@pytest.mark.parametrize("shape", [(32, 128), (70, 192), (130, 152)])
def test_quantize_2d_mxfp8_blocked_parity_and_padding(shape):
    _run_in_triton_interpret("_check_mxfp8_blocked", shape[0], shape[1])


@pytest.mark.parametrize("shape", [(32, 128), (70, 192), (130, 152)])
def test_quantize_2d_nvfp4_fwd_blocked_46_parity_and_padding(shape):
    _run_in_triton_interpret("_check_nvfp4_fwd_blocked", shape[0], shape[1])


@pytest.mark.parametrize("use_e4m3_ceil", [True, False])
def test_quantize_2d_nvfp4_bwd_sr_blocked_unbiased(use_e4m3_ceil):
    _run_in_triton_interpret("_check_nvfp4_bwd_sr_unbiased", use_e4m3_ceil)


def _check_unaligned_vocab_lmhead_roundtrip() -> None:
    """Verify unaligned ``n_out`` (e.g., Inkling-2-Mini ``200058 % 8 == 2``) zero-pad fwd + strided MXFP8 bwd."""
    n_out, k_in, m_rows = 134, 128, 40
    n_pad = m._padded_out_features(n_out, m._LM_HEAD_PAD_OUT_MULTIPLE)
    assert n_pad == 192

    h = _make_realistic_bf16(m_rows, k_in, seed=71)
    w = _make_realistic_bf16(n_out, k_in, seed=73)
    w_pad = F.pad(w, (0, 0, 0, n_pad - n_out))

    # Forward NVFP4 4/6 on padded [n_pad, k_in] -> zero-copy strided slice [m_rows, n_out].
    op_h = m.quantize_2d_nvfp4_fwd_blocked(h)
    op_w_fwd = m.quantize_2d_nvfp4_fwd_blocked(w_pad)
    dq_h = _dequant_nvfp4_op(op_h, k_in)
    dq_w_pad = _dequant_nvfp4_op(op_w_fwd, k_in)
    assert torch.all(dq_w_pad[n_out:] == 0.0)
    raw_pad = (dq_h @ dq_w_pad.T).to(torch.bfloat16)
    raw = raw_pad[:, :n_out]
    assert raw.shape == (m_rows, n_out) and raw.stride() == (n_pad, 1) and raw.stride(-1) == 1

    # Backward MXFP8 reads strided raw[:, :n_out] directly (zero copy) and matches wt_det k_pad.
    raw_pad[:, n_out:] = 123.0  # Poison padded tail to prove k_mask ignores columns >= n_out.
    op_dy = m.quantize_2d_mxfp8_blocked(raw)
    op_wt = m.quantize_2d_mxfp8_blocked(w.t().contiguous())
    assert op_dy.qdata.shape == (m_rows, 256)
    assert op_wt.qdata.shape == (k_in, 256)
    assert op_dy.scale.shape[1] == op_wt.scale.shape[1] == 2
    assert torch.all(op_dy.qdata[:, n_out:].float() == 0.0)
    assert torch.all(op_wt.qdata[:, n_out:].float() == 0.0)

    dh_q = _dequant_mxfp8_op(op_dy, n_out) @ _dequant_mxfp8_op(op_wt, n_out).T
    dh_ref = raw.float() @ w.float()
    cos_dh = float(F.cosine_similarity(dh_q.flatten(), dh_ref.flatten(), dim=0).item())
    assert cos_dh > 0.996, f"Unaligned vocab MXFP8 bwd cosine too low: {cos_dh}"


def test_unaligned_vocab_lmhead_roundtrip():
    _run_in_triton_interpret("_check_unaligned_vocab_lmhead_roundtrip")


def test_padded_out_features_and_lmhead_defaults(monkeypatch):
    monkeypatch.delenv("HALO_DENSE_LOWP_MODE", raising=False)
    monkeypatch.delenv("HALO_LM_HEAD_LOWP_MODE", raising=False)
    monkeypatch.delenv("HALO_LM_HEAD_LOWP_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_LM_HEAD_NVFP4_BWD_MIN_TOKENS", raising=False)
    assert m.dense_lowp_mode() == "off"
    assert m.lm_head_lowp_mode() == "mxfp8_fwd_nvfp4_bwd"
    assert m.lm_head_lowp_min_tokens() == 1024
    assert m.lm_head_nvfp4_bwd_min_tokens() == 2048

    assert m._padded_out_features(200058, 64) == 200064
    assert m._padded_out_features(200058, 1) is None
    assert m._padded_out_features(201024, 64) == 201024
    assert m._padded_out_features(8600, 64) == 8600

    w_cpu = torch.randn(134, 128, dtype=torch.bfloat16)
    pair, eff_chunk = m.get_lm_head_lowp_weight_pair(w_cpu, n_active=1024, base_chunk_rows=512)
    assert pair is None and eff_chunk == 512

    # Verify bwd-only MXFP8 dispatch band: [max(512, min//2), min) selects bf16_fwd_mxfp8_bwd, >= min selects mxfp8.
    seen_modes: list[str] = []

    def fake_pair(_w, *, mode, **_kwargs):
        seen_modes.append(mode)
        return None

    monkeypatch.setattr(m, "get_dense_lowp_weight_pair", fake_pair)
    m.get_lm_head_lowp_weight_pair(w_cpu, n_active=511, base_chunk_rows=512)
    assert seen_modes == []
    m.get_lm_head_lowp_weight_pair(w_cpu, n_active=858, base_chunk_rows=512)
    assert seen_modes == ["bf16_fwd_mxfp8_bwd"]
    m.get_lm_head_lowp_weight_pair(w_cpu, n_active=1024, base_chunk_rows=512)
    assert seen_modes == ["bf16_fwd_mxfp8_bwd", "mxfp8"]
    monkeypatch.setenv("HALO_LM_HEAD_LOWP_MIN_TOKENS", "2048")
    seen_modes.clear()
    m.get_lm_head_lowp_weight_pair(w_cpu, n_active=858, base_chunk_rows=512)
    assert seen_modes == []


@pytest.mark.parametrize(
    ("n_active", "expected_mode"),
    [
        (1023, "bf16_fwd_mxfp8_bwd"),
        (1024, "mxfp8"),
        (2047, "mxfp8"),
        (2048, "mxfp8_fwd_nvfp4_bwd"),
        (8192, "mxfp8_fwd_nvfp4_bwd"),
        (10240, "mxfp8_fwd_nvfp4_bwd"),
    ],
)
def test_lm_head_nvfp4_backward_threshold(monkeypatch, n_active, expected_mode):
    monkeypatch.delenv("HALO_LM_HEAD_LOWP_MODE", raising=False)
    monkeypatch.delenv("HALO_LM_HEAD_LOWP_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_LM_HEAD_NVFP4_BWD_MIN_TOKENS", raising=False)
    seen_modes = []
    monkeypatch.setattr(
        m, "get_dense_lowp_weight_pair", lambda _w, *, mode, **_kwargs: seen_modes.append(mode) or None
    )
    m.get_lm_head_lowp_weight_pair(torch.empty((128, 128)), n_active)
    assert seen_modes == [expected_mode]


def test_lm_head_nvfp4_backward_threshold_override(monkeypatch):
    monkeypatch.delenv("HALO_LM_HEAD_LOWP_MODE", raising=False)
    monkeypatch.delenv("HALO_LM_HEAD_LOWP_MIN_TOKENS", raising=False)
    monkeypatch.setenv("HALO_LM_HEAD_NVFP4_BWD_MIN_TOKENS", "4096")
    assert m.lm_head_nvfp4_bwd_min_tokens() == 4096
    seen_modes = []
    monkeypatch.setattr(
        m, "get_dense_lowp_weight_pair", lambda _w, *, mode, **_kwargs: seen_modes.append(mode) or None
    )
    weight = torch.empty((128, 128))
    for n_active in (2048, 4096):
        m.get_lm_head_lowp_weight_pair(weight, n_active)
    assert seen_modes == ["mxfp8", "mxfp8_fwd_nvfp4_bwd"]


def test_lm_head_explicit_nvfp4_preserves_forward_below_backward_threshold(monkeypatch):
    monkeypatch.setenv("HALO_LM_HEAD_LOWP_MODE", "nvfp4")
    monkeypatch.delenv("HALO_LM_HEAD_NVFP4_BWD_MIN_TOKENS", raising=False)
    seen_modes = []
    monkeypatch.setattr(
        m, "get_dense_lowp_weight_pair", lambda _w, *, mode, **_kwargs: seen_modes.append(mode) or None
    )
    m.get_lm_head_lowp_weight_pair(torch.empty((128, 128)), 1024)
    assert seen_modes == ["nvfp4_fwd_mxfp8_bwd"]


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


def _check_mxfp8_vectorized_zero_ulp() -> None:
    """Verify vectorized CONTIG_K/ALIGNED_XM/ALIGNED_K8 path matches scalar fallback bit-for-bit (0-ULP)."""
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    for kernel in (m._quantize_2d_mxfp8_blocked_kernel, cgd._quantize_2d_mxfp8_blocked_kernel):
        for m_rows, k_cols, transpose in ((64, 256, False), (70, 152, False), (40, 134, False), (48, 136, True)):
            x = (
                _make_realistic_bf16(k_cols, m_rows, seed=91).t()
                if transpose
                else _make_realistic_bf16(m_rows, k_cols, seed=91)
            )
            rm = (m_rows + 127) // 128
            rk = (k_cols + 127) // 128
            k_pad = rk * 128
            q_ref = torch.empty((m_rows, k_pad), dtype=torch.float8_e4m3fn)
            sf_ref = torch.empty((rm, rk, 32, 4, 4), dtype=torch.uint8)
            kernel[(rm * 4, rk)](x, q_ref, sf_ref, m_rows, k_cols, k_pad, rm, rk, x.stride(0), x.stride(1))

            contig_k = x.stride(1) == 1
            aligned_xm = contig_k and (x.data_ptr() % 16 == 0) and (x.stride(0) % 8 == 0)
            aligned_k8 = (k_cols % 8) == 0
            q_vec = torch.empty_like(q_ref)
            sf_vec = torch.empty_like(sf_ref)
            kernel[(rm * 4, rk)](
                x,
                q_vec,
                sf_vec,
                m_rows,
                k_cols,
                k_pad,
                rm,
                rk,
                x.stride(0),
                x.stride(1),
                CONTIG_K=contig_k,
                ALIGNED_XM=aligned_xm,
                ALIGNED_K8=aligned_k8,
            )
            assert torch.equal(q_vec.view(torch.uint8), q_ref.view(torch.uint8))
            assert torch.equal(sf_vec, sf_ref)


def test_mxfp8_blocked_vectorized_matches_scalar_zero_ulp():
    _run_in_triton_interpret("_check_mxfp8_vectorized_zero_ulp")


def test_mxfp8_blocked_sm120_cuobjdump_vectorized_ldg128_stg128():
    """Compile both MXFP8 quant kernels offline to sm_120 and assert LDG.E.128, STG.E.128, LDG.E.U16==0, STACK:0."""
    import re  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import triton  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    if shutil.which("cuobjdump") is None or os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("cuobjdump unavailable or TRITON_INTERPRET active")

    target = GPUTarget("cuda", 120, 32)
    sig = {
        "x_ptr": "*bf16",
        "q_ptr": "*fp8e4nv",
        "sf_ptr": "*u8",
        "M": "i32",
        "K": "i32",
        "K_PAD": "i32",
        "RM": "i32",
        "RK": "i32",
        "stride_xm": "i32",
        "stride_xk": "i32",
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
    for name, fn in (
        ("sm120_nvfp4_dense", m._quantize_2d_mxfp8_blocked_kernel),
        ("cuda_graph_decoder", cgd._quantize_2d_mxfp8_blocked_kernel),
    ):
        comp = triton.compile(
            ASTSource(fn, sig, {"CONTIG_K": True, "ALIGNED_XM": True, "ALIGNED_K8": True}, attrs),
            target=target,
            options={"num_warps": 4},
        )
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(comp.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) >= 4, f"{name} missing LDG.E.128"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.U16", sass)) == 0, f"{name} emitted scalar LDG.E.U16"
        assert len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.128", sass)) >= 2, f"{name} missing STG.E.128"


def _check_nvfp4_vectorized_zero_ulp() -> None:
    """Verify vectorized NVFP4 fwd (4/6 L2) and bwd (E4M3-ceil & E4M3-SR) match scalar fallback bit-for-bit."""
    for m_rows, k_cols in ((64, 256), (70, 152), (40, 134)):
        x = _make_realistic_bf16(m_rows, k_cols, seed=97)
        rm = (m_rows + 127) // 128
        rk = (k_cols + 63) // 64
        k_half_pad = rk * 32
        amax_i32 = torch.tensor([float(x.abs().max().item())], dtype=torch.float32).view(torch.int32)
        contig_k = x.stride(1) == 1
        aligned_xm = contig_k and (x.data_ptr() % 16 == 0) and (x.stride(0) % 8 == 0)
        aligned_k8 = (k_cols % 8) == 0

        pts_ref = torch.empty((1,), dtype=torch.float32)
        q_ref = torch.empty((m_rows, k_half_pad), dtype=torch.uint8)
        sf_ref = torch.empty((rm, rk, 32, 4, 4), dtype=torch.float8_e4m3fn)
        m._quantize_2d_nvfp4_fwd_blocked_kernel[(rm * 4, rk)](
            x,
            x,
            amax_i32,
            pts_ref,
            q_ref,
            sf_ref,
            m_rows,
            k_cols,
            k_half_pad,
            rm,
            rk,
            x.stride(0),
            x.stride(1),
            x.stride(0),
            SCALE_MODE=1,
            USE_PTX=False,
        )
        pts_vec = torch.empty_like(pts_ref)
        q_vec = torch.empty_like(q_ref)
        sf_vec = torch.empty_like(sf_ref)
        m._quantize_2d_nvfp4_fwd_blocked_kernel[(rm * 4, rk)](
            x,
            x,
            amax_i32,
            pts_vec,
            q_vec,
            sf_vec,
            m_rows,
            k_cols,
            k_half_pad,
            rm,
            rk,
            x.stride(0),
            x.stride(1),
            x.stride(0),
            SCALE_MODE=1,
            USE_PTX=False,
            CONTIG_K=contig_k,
            ALIGNED_XM=aligned_xm,
            ALIGNED_K8=aligned_k8,
        )
        assert torch.equal(pts_vec, pts_ref)
        assert torch.equal(q_vec, q_ref)
        assert torch.equal(sf_vec.view(torch.uint8), sf_ref.view(torch.uint8))

        seed_t = torch.tensor([17], dtype=torch.int32)
        for use_ceil in (True, False):
            m._quantize_2d_nvfp4_bwd_sr_blocked_kernel[(rm * 4, rk)](
                x,
                amax_i32,
                pts_ref,
                seed_t,
                q_ref,
                sf_ref,
                m_rows,
                k_cols,
                k_half_pad,
                rm,
                rk,
                x.stride(0),
                x.stride(1),
                USE_E4M3_CEIL=use_ceil,
                USE_PTX=False,
            )
            m._quantize_2d_nvfp4_bwd_sr_blocked_kernel[(rm * 4, rk)](
                x,
                amax_i32,
                pts_vec,
                seed_t,
                q_vec,
                sf_vec,
                m_rows,
                k_cols,
                k_half_pad,
                rm,
                rk,
                x.stride(0),
                x.stride(1),
                USE_E4M3_CEIL=use_ceil,
                USE_PTX=False,
                CONTIG_K=contig_k,
                ALIGNED_XM=aligned_xm,
                ALIGNED_K8=aligned_k8,
            )
            assert torch.equal(pts_vec, pts_ref)
            assert torch.equal(q_vec, q_ref)
            assert torch.equal(sf_vec.view(torch.uint8), sf_ref.view(torch.uint8))


def test_nvfp4_blocked_vectorized_matches_scalar_zero_ulp():
    _run_in_triton_interpret("_check_nvfp4_vectorized_zero_ulp")


def _check_nvfp4_strided_absmax_matches_contiguous() -> None:
    """Verify strided 2D absmax matches contiguous absmax and ignores poisoned trailing columns."""
    x_full = _make_realistic_bf16(40, 192, seed=107)
    x_full[:, 136:] = 999.0
    x_slice = x_full[:, :136]
    assert not x_slice.is_contiguous() and x_slice.stride(1) == 1
    amax_strided = m._launch_dense_absmax_i32(x_slice, num_sms=1)
    amax_contig = m._launch_dense_absmax_i32(x_slice.contiguous(), num_sms=1)
    assert torch.equal(amax_strided, amax_contig)


def test_nvfp4_strided_absmax_matches_contiguous():
    _run_in_triton_interpret("_check_nvfp4_strided_absmax_matches_contiguous")


def test_nvfp4_blocked_sm120_cuobjdump_vectorized_ldg128_stg64():
    """Compile NVFP4 fwd & bwd quantizers offline to sm_120 and assert LDG.E.128, STG.E.64, LDG.U16==0, STACK:0."""
    import re  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import triton  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    if shutil.which("cuobjdump") is None or os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("cuobjdump unavailable or TRITON_INTERPRET active")

    target = GPUTarget("cuda", 120, 32)
    sig_fwd = {
        "x_ptr": "*bf16",
        "g_ptr": "*bf16",
        "amax_i32_ptr": "*i32",
        "pts_out_ptr": "*fp32",
        "q_ptr": "*u8",
        "sf_ptr": "*fp8e4nv",
        "M": "i32",
        "K": "i32",
        "K_HALF_PAD": "i32",
        "RM": "i32",
        "RK": "i32",
        "stride_xm": "i32",
        "stride_xk": "i32",
        "stride_gm": "i32",
    }
    sig_bwd = {
        "x_ptr": "*bf16",
        "amax_i32_ptr": "*i32",
        "pts_out_ptr": "*fp32",
        "sr_seed_ptr": "*i32",
        "q_ptr": "*u8",
        "sf_ptr": "*fp8e4nv",
        "M": "i32",
        "K": "i32",
        "K_HALF_PAD": "i32",
        "RM": "i32",
        "RK": "i32",
        "stride_xm": "i32",
        "stride_xk": "i32",
    }
    cases = (
        (
            "nvfp4_fwd_46_l2",
            m._quantize_2d_nvfp4_fwd_blocked_kernel,
            sig_fwd,
            {
                "SCALE_MODE": 1,
                "USE_PTX": True,
                "CONTIG_K": True,
                "GATED": False,
                "USE_RHT": False,
                "ALIGNED_XM": True,
                "ALIGNED_K8": True,
                "RK_PER_CTA": 1,
            },
        ),
        (
            "nvfp4_bwd_ceil",
            m._quantize_2d_nvfp4_bwd_sr_blocked_kernel,
            sig_bwd,
            {
                "USE_E4M3_CEIL": True,
                "USE_PTX": True,
                "CONTIG_K": True,
                "ALIGNED_XM": True,
                "ALIGNED_K8": True,
                "RK_PER_CTA": 1,
            },
        ),
        (
            "nvfp4_bwd_sr",
            m._quantize_2d_nvfp4_bwd_sr_blocked_kernel,
            sig_bwd,
            {
                "USE_E4M3_CEIL": False,
                "USE_PTX": True,
                "CONTIG_K": True,
                "ALIGNED_XM": True,
                "ALIGNED_K8": True,
                "RK_PER_CTA": 1,
            },
        ),
    )
    for name, fn, sig, consts in cases:
        # Triton types each parameter from the signature or the constants, and fails on one that is in neither.
        assert set(sig) | set(consts) == set(fn.arg_names), f"{name} leaves a parameter untyped"
        attrs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
        comp = triton.compile(
            ASTSource(fn, sig, consts, attrs), target=target, options={"num_warps": 4, "num_stages": 2}
        )
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(comp.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) >= 2, f"{name} missing LDG.E.128"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.U16", sass)) == 0, f"{name} emitted scalar LDG.E.U16"
        assert len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.(?:64|128)", sass)) >= 1, f"{name} missing STG.E.64/128"
        assert len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.U8", sass)) <= 1, f"{name} emitted extra scalar STG.E.U8"

    # Also verify vectorized LDG.E.128 dense absmax (+ fused seed bump) has zero scalar LDG.E.U16 and STACK:0.
    sig_abs = {"x_ptr": "*bf16", "out_i32_ptr": "*i32", "sr_seed_ptr": "*i32", "n_elements": "i32"}
    attrs_abs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig_abs.items()) if v.startswith("*")}
    comp_abs = triton.compile(
        ASTSource(
            m._dense_absmax_i32_kernel, sig_abs, {"BLOCK_SIZE": 4096, "ALIGNED_N8": True, "BUMP_SEED": True}, attrs_abs
        ),
        target=target,
        options={"num_warps": 8, "num_stages": 2},
    )
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(comp_abs.asm["cubin"])
        f.flush()
        res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
    assert "STACK:0" in res and "LOCAL:0" in res, f"dense_absmax spilled:\n{res}"
    assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) >= 2, "dense_absmax missing LDG.E.128"
    assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.U16", sass)) == 0, "dense_absmax emitted scalar LDG.E.U16"
    assert "ATOMG.E.ADD" in sass, "dense_absmax missing fused ATOMG.E.ADD seed bump"


def test_dense_nvfp4_proj_env_and_role_resolution(monkeypatch):
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    monkeypatch.delenv("HALO_DENSE_NVFP4_PROJ", raising=False)
    monkeypatch.delenv("HALO_DENSE_NVFP4_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_DENSE_NVFP4_BWD_MIN_TOKENS", raising=False)
    assert m.dense_nvfp4_proj_mode() == "bwd"
    assert m.dense_nvfp4_min_tokens() == 4096
    assert m.dense_nvfp4_bwd_min_tokens() == 1024
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "mxfp8_fwd_nvfp4_bwd"
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 4096, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        == "mxfp8_fwd_nvfp4_bwd"
    )
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 2048, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "bf16_fwd_mxfp8_bwd"
    )
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 2048, mxfp8_enabled=False, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        is None
    )
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 1024, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        is None
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 1024, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        == "bf16_fwd_nvfp4_bwd"
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 512, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        is None
    )
    monkeypatch.setenv("HALO_DENSE_NVFP4_BWD_MIN_TOKENS", "4096")
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 2048, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        is None
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 1024, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        is None
    )
    monkeypatch.delenv("HALO_DENSE_NVFP4_BWD_MIN_TOKENS", raising=False)

    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "off")
    assert m.dense_nvfp4_proj_mode() == "off"
    assert m.resolve_dense_proj_pair_mode("o_proj", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096) is None

    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "o_proj")
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 4096, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4"
    )
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 2048, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        is None
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        is None
    )

    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "qkv")
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        == "nvfp4"
    )
    # Narrow kv_1024 (n_out=1024 < 2048) is automatically excluded to prevent quant-overhead regression.
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=1024, k_in=2304)
        is None
    )
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        is None
    )

    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "all")
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=8600, k_in=2304)
        == "nvfp4"
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=1024, k_in=2304)
        is None
    )
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4"
    )
    assert (
        m.resolve_dense_proj_pair_mode("other", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=2304)
        is None
    )

    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "bwd")
    monkeypatch.setenv("HALO_DENSE_NVFP4_MIN_TOKENS", "1024")
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 1024, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        == "bf16_fwd_nvfp4_bwd"
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        == "mxfp8_fwd_nvfp4_bwd"
    )

    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "o_proj_qkv_bwd")
    assert (
        m.resolve_dense_proj_pair_mode(
            "o_proj", 1024, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4"
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 1024, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        == "bf16_fwd_nvfp4_bwd"
    )
    assert (
        m.resolve_dense_proj_pair_mode("qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304)
        == "mxfp8_fwd_nvfp4_bwd"
    )

    assert cgd._classify_dense_proj_role("model.layers.0.self_attn.o_proj.linear") == "o_proj"
    assert cgd._classify_dense_proj_role("model.layers.0.self_attn.k_proj.linear") == "qkv"
    assert cgd._classify_dense_proj_role("model.layers.0.self_attn.v_proj.linear") == "qkv"
    assert cgd._classify_dense_proj_role("model.layers.0.self_attn.q_proj.linear") == "qkv"
    assert cgd._classify_dense_proj_role("model.layers.0.self_attn.relative_position_bias.linear") == "qkv"
    assert cgd._classify_dense_proj_role("model.layers.0.mlp.gate_proj") == "other"


def test_inkling_dense_fwd_nvfp4_policy_resolution(monkeypatch):
    for var in (
        "HALO_DENSE_NVFP4_PROJ",
        "HALO_DENSE_NVFP4_MIN_TOKENS",
        "HALO_DENSE_NVFP4_BWD_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4",
        "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE",
        "HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4_AMAX",
    ):
        monkeypatch.delenv(var, raising=False)

    base = "mxfp8_fwd_nvfp4_bwd"
    qkv_wide = {"mxfp8_enabled": True, "mxfp8_min_tokens": 4096, "n_out": 6552, "k_in": 2304}
    o_wide = {"mxfp8_enabled": True, "mxfp8_min_tokens": 4096, "n_out": 2304, "k_in": 3072}
    outer = m.DenseFwdCallSite(is_interior=False)

    # Default on: a looped layer's wide qkv takes the plain NVFP4 forward from 4096 rows. o_proj, a layer outside
    # the loop, a narrow projection and rows below the threshold keep the baseline pair, and off restores it.
    assert [m.resolve_inkling_dense_proj_pair_mode("qkv", rows, **qkv_wide) for rows in (1024, 2048, 4095)] == [
        "bf16_fwd_nvfp4_bwd",
        "bf16_fwd_nvfp4_bwd",
        "bf16_fwd_nvfp4_bwd",
    ]
    assert m.resolve_inkling_dense_proj_pair_mode("qkv", 4096, **qkv_wide) == "nvfp4"
    assert m.resolve_inkling_dense_proj_pair_mode("qkv", 8192, **qkv_wide) == "nvfp4"
    assert m.resolve_inkling_dense_proj_pair_mode("qkv", 8192, **qkv_wide, site=outer) == base
    assert m.resolve_inkling_dense_proj_pair_mode("qkv", 8192, **{**qkv_wide, "n_out": 1024}) is None
    assert m.resolve_inkling_dense_proj_pair_mode("o_proj", 8192, **o_wide) == base
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "off")
    assert m.resolve_inkling_dense_proj_pair_mode("qkv", 8192, **qkv_wide) == base

    # rht16 with scope=all and min_tokens=2048: 1k stays on the baseline, >=2k uses the rht16 forward, and the narrow
    # kv_1024 projection stays out.
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "rht16")
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "all")
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS", "2048")
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 1024, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304
        )
        == "bf16_fwd_nvfp4_bwd"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 2048, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304
        )
        == "nvfp4_rht16"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "o_proj", 2048, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4_rht16_fwd_mxfp8_bwd"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "o_proj", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4_rht16"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=1024, k_in=2304
        )
        is None
    )

    # Scope gating: qkv / o / interior
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "qkv")
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=8600, k_in=2304
        )
        == "nvfp4_rht16"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "o_proj", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "mxfp8_fwd_nvfp4_bwd"
    )

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "o")
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=8600, k_in=2304
        )
        == "mxfp8_fwd_nvfp4_bwd"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "o_proj", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4_rht16"
    )

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "interior")
    looped = m.DenseFwdCallSite()
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304, site=looped
        )
        == "nvfp4_rht16"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=8600, k_in=2304, site=outer
        )
        == "mxfp8_fwd_nvfp4_bwd"
    )

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "plain")
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "all")
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "o_proj", 8192, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4"
    )


def test_inkling_dense_fwd_nvfp4_preserves_exact_baseline_bwd_policy(monkeypatch):
    """The dense NVFP4 forward never synthesizes an NVFP4 backward where the baseline backward is BF16 or MXFP8."""
    for var in (
        "HALO_DENSE_NVFP4_PROJ",
        "HALO_DENSE_NVFP4_MIN_TOKENS",
        "HALO_DENSE_NVFP4_BWD_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4",
        "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE",
        "HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "rht16")
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "all")
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS", "2048")

    # Legacy HALO_DENSE_NVFP4_PROJ=all at M=2048 (< fwd_min=4096, < mxfp8_min=4096): baseline bwd is BF16.
    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "all")
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 2048, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304
        )
        == "nvfp4_rht16_fwd_bf16_bwd"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "o_proj", 2048, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4_rht16_fwd_bf16_bwd"
    )

    # Legacy o_proj mode does not enable NVFP4 backward on qkv.
    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "o_proj")
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 2048, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304
        )
        == "nvfp4_rht16_fwd_bf16_bwd"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 4096, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=6552, k_in=2304
        )
        == "nvfp4_rht16_fwd_mxfp8_bwd"
    )
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "qkv", 4096, mxfp8_enabled=False, mxfp8_min_tokens=4096, n_out=6552, k_in=2304
        )
        == "nvfp4_rht16_fwd_bf16_bwd"
    )

    # Default bwd mode with MXFP8 disabled at M=2048 on o_proj: baseline bwd is BF16.
    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "bwd")
    assert (
        m.resolve_inkling_dense_proj_pair_mode(
            "o_proj", 2048, mxfp8_enabled=False, mxfp8_min_tokens=4096, n_out=2304, k_in=3072
        )
        == "nvfp4_rht16_fwd_bf16_bwd"
    )

    # Exhaustive invariant: effective backward precision matches baseline cuda_graph_decoder fallback everywhere.
    def _effective_bwd(mode: str | None, *, m_rows: int, mxfp8_enabled: bool, mxfp8_min_tokens: int) -> str:
        if mode is not None:
            return m._split_mode(mode)[1]
        return "mxfp8" if (mxfp8_enabled and m_rows >= mxfp8_min_tokens) else "bf16"

    for proj_mode in ("off", "o_proj", "qkv", "all", "bwd", "o_proj_qkv_bwd"):
        monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", proj_mode)
        for fwd_mode in ("plain", "rht16"):
            monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", fwd_mode)
            for min_tok in (1024, 2048, 4096):
                monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS", str(min_tok))
                for role, n_out, k_in in (("qkv", 6552, 2304), ("o_proj", 2304, 3072)):
                    for m_rows in (512, 1024, 2048, 4096, 8192):
                        for mxfp8_enabled in (False, True):
                            base = m.resolve_dense_proj_pair_mode(
                                role,
                                m_rows,
                                mxfp8_enabled=mxfp8_enabled,
                                mxfp8_min_tokens=4096,
                                n_out=n_out,
                                k_in=k_in,
                            )
                            opt = m.resolve_inkling_dense_proj_pair_mode(
                                role,
                                m_rows,
                                mxfp8_enabled=mxfp8_enabled,
                                mxfp8_min_tokens=4096,
                                n_out=n_out,
                                k_in=k_in,
                            )
                            assert _effective_bwd(
                                opt, m_rows=m_rows, mxfp8_enabled=mxfp8_enabled, mxfp8_min_tokens=4096
                            ) == (
                                _effective_bwd(base, m_rows=m_rows, mxfp8_enabled=mxfp8_enabled, mxfp8_min_tokens=4096)
                            ), (proj_mode, fwd_mode, min_tok, role, m_rows, mxfp8_enabled, base, opt)


def test_dense_base_fwd_and_lora_a_dispatch_no_fallthrough(monkeypatch):
    """Verify NVFP4/RHT16, MXFP8, and BF16 branches in ``_dense_base_fwd_and_lora_a`` are mutually exclusive."""
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    calls: list[str] = []
    x_2d = torch.randn(4, 16, dtype=torch.bfloat16)
    base_w = torch.randn(8, 16, dtype=torch.bfloat16)
    lora_a = torch.randn(2, 16, dtype=torch.bfloat16)
    lora_a_pair = (torch.randn(2, 16, dtype=torch.bfloat16), torch.randn(2, 16, dtype=torch.bfloat16))

    nvfp4_out = torch.full((4, 8), 1.25, dtype=torch.bfloat16)
    mxfp8_out = torch.full((4, 8), 2.5, dtype=torch.bfloat16)
    nvfp4_h = torch.full((4, 2), 3.0, dtype=torch.bfloat16)
    nvfp4_h_ptrs = torch.full((4, 4), 3.5, dtype=torch.bfloat16)
    mxfp8_h = torch.full((4, 2), 4.0, dtype=torch.bfloat16)
    mxfp8_h_ptrs = torch.full((4, 4), 4.5, dtype=torch.bfloat16)

    def _fake_fused_nvfp4(x, a, **kwargs):
        calls.append(f"nvfp4_fused:rht={kwargs.get('use_rht')}")
        return "nvfp4_op_x", nvfp4_h

    def _fake_fused_nvfp4_ptrs(x, a_ws, **kwargs):
        calls.append(f"nvfp4_fused_ptrs:rht={kwargs.get('use_rht')}")
        return "nvfp4_op_x_ptrs", nvfp4_h_ptrs

    def _fake_nvfp4_mm_from_op(op_x, pair, *, out_dtype=None):
        calls.append(f"nvfp4_mm_from_op:{op_x}:{pair.fwd_fmt}")
        return nvfp4_out

    def _fake_nvfp4_mm(x, pair):
        calls.append(f"nvfp4_mm:{pair.fwd_fmt}")
        return nvfp4_out

    def _fake_fused_mxfp8(x, a, *, return_operand=False):
        calls.append("mxfp8_fused")
        return "mxfp8_op_x", mxfp8_h

    def _fake_fused_mxfp8_ptrs(x, a_ws, *, return_operand=False):
        calls.append("mxfp8_fused_ptrs")
        return "mxfp8_op_x_ptrs", mxfp8_h_ptrs

    def _fake_mxfp8_mm_from_op(op_x, op_w_fwd):
        calls.append(f"mxfp8_mm_from_op:{op_x}:{op_w_fwd}")
        return mxfp8_out

    def _fake_mxfp8_mm(x, op_w_fwd):
        calls.append(f"mxfp8_mm:{op_w_fwd}")
        return mxfp8_out

    monkeypatch.setattr(cgd, "fused_dense_nvfp4_quant_and_lora_a", _fake_fused_nvfp4)
    monkeypatch.setattr(cgd, "fused_dense_nvfp4_quant_and_lora_a_ptrs", _fake_fused_nvfp4_ptrs)
    monkeypatch.setattr(cgd, "dense_lowp_mm_fwd_from_operand", _fake_nvfp4_mm_from_op)
    monkeypatch.setattr(cgd, "dense_lowp_mm_fwd", _fake_nvfp4_mm)
    monkeypatch.setattr(cgd, "fused_mxfp8_quant_and_lora_a", _fake_fused_mxfp8)
    monkeypatch.setattr(cgd, "fused_mxfp8_quant_and_lora_a_ptrs", _fake_fused_mxfp8_ptrs)
    monkeypatch.setattr(cgd, "_dense_mxfp8_mm_from_operand", _fake_mxfp8_mm_from_op)
    monkeypatch.setattr(cgd, "_dense_mxfp8_mm", _fake_mxfp8_mm)
    mxfp8_weight_lookups: list[int] = []
    monkeypatch.setattr(cgd, "_get_dense_mxfp8_weight_ops", lambda _w: mxfp8_weight_lookups.append(1) or None)
    monkeypatch.setattr(cgd, "inkling_router_lora_opt_enabled", lambda: True)
    monkeypatch.setattr(cgd, "_FUSED_MXFP8_LORA_A_MIN_TOKENS", 4)

    def _run_case(pair: m.DenseLowpWeightPair, *, a=None, a_ws=None):
        calls.clear()
        mxfp8_weight_lookups.clear()
        monkeypatch.setattr(cgd, "resolve_inkling_dense_proj_pair_mode", lambda *_args, **_kwargs: pair.mode)
        monkeypatch.setattr(cgd, "get_dense_lowp_weight_pair", lambda *_args, **_kwargs: pair)
        out, h, bwd = cgd._dense_base_fwd_and_lora_a(x_2d, base_w, a, proj_role="qkv", lora_a_weights=a_ws)
        assert mxfp8_weight_lookups == [], "a built pair left the MXFP8 weight cache untouched"
        return out, h, bwd

    # 1. NVFP4/RHT16 single LoRA-A: must NOT fall through into MXFP8.
    p_rht16 = m.DenseLowpWeightPair("nvfp4_rht16", "nvfp4_rht16", "nvfp4", 8, 16, "w_nvfp4_rht16", "wt_nvfp4")
    out, h, bwd = _run_case(p_rht16, a=lora_a)
    assert out is nvfp4_out and h is nvfp4_h and bwd is p_rht16
    assert calls == ["nvfp4_fused:rht=True", "nvfp4_mm_from_op:nvfp4_op_x:nvfp4_rht16"]

    # 2. NVFP4/RHT16 multi-pointer LoRA-A + BF16 backward: no MXFP8 fallthrough and bwd_spec is None.
    p_rht16_bf16 = m.DenseLowpWeightPair(
        "nvfp4_rht16_fwd_bf16_bwd", "nvfp4_rht16", "bf16", 8, 16, "w_nvfp4_rht16", None
    )
    out, h, bwd = _run_case(p_rht16_bf16, a_ws=lora_a_pair)
    assert out is nvfp4_out and h is nvfp4_h_ptrs and bwd is None
    assert calls == ["nvfp4_fused_ptrs:rht=True", "nvfp4_mm_from_op:nvfp4_op_x_ptrs:nvfp4_rht16"]

    # 3. Plain NVFP4 with no LoRA: must NOT fall through into MXFP8.
    p_nvfp4 = m.DenseLowpWeightPair("nvfp4", "nvfp4", "nvfp4", 8, 16, "w_nvfp4", "wt_nvfp4")
    out, h, bwd = _run_case(p_nvfp4)
    assert out is nvfp4_out and h is None and bwd is p_nvfp4
    assert calls == ["nvfp4_mm:nvfp4"]

    # 4. Baseline MXFP8 forward + NVFP4 backward: every projection the forward scope leaves out (fused single &
    # multi-pointer + unfused below threshold).
    p_mxfp8 = m.DenseLowpWeightPair("mxfp8_fwd_nvfp4_bwd", "mxfp8", "nvfp4", 8, 16, "w_mxfp8", "wt_nvfp4")
    out, h, bwd = _run_case(p_mxfp8, a=lora_a)
    assert out is mxfp8_out and h is mxfp8_h and bwd is p_mxfp8
    assert calls == ["mxfp8_fused", "mxfp8_mm_from_op:mxfp8_op_x:w_mxfp8"]

    out, h, bwd = _run_case(p_mxfp8, a_ws=lora_a_pair)
    assert out is mxfp8_out and h is mxfp8_h_ptrs and bwd is p_mxfp8
    assert calls == ["mxfp8_fused_ptrs", "mxfp8_mm_from_op:mxfp8_op_x_ptrs:w_mxfp8"]

    monkeypatch.setattr(cgd, "_FUSED_MXFP8_LORA_A_MIN_TOKENS", 9999)
    out, h, bwd = _run_case(p_mxfp8, a=lora_a)
    assert out is mxfp8_out and bwd is p_mxfp8
    assert torch.equal(h, torch.mm(x_2d, lora_a.t()))
    assert calls == ["mxfp8_mm:w_mxfp8"]

    # 5. BF16 forward + NVFP4 backward: calls neither NVFP4 nor MXFP8 forward.
    p_bf16 = m.DenseLowpWeightPair("bf16_fwd_nvfp4_bwd", "bf16", "nvfp4", 8, 16, None, "wt_nvfp4")
    out, h, bwd = _run_case(p_bf16, a=lora_a)
    assert bwd is p_bf16
    assert torch.equal(out, torch.mm(x_2d, base_w.t()))
    assert torch.equal(h, torch.mm(x_2d, lora_a.t()))
    assert calls == []


def test_dense_base_fwd_and_lora_a_dispatch_under_the_default_forward_mode(monkeypatch):
    """With no ``HALO_INKLING_DENSE_FWD_NVFP4`` variable set, a looped layer's wide qkv projection at 4096 rows takes
    the plain NVFP4 forward with the exact absmax. o_proj, a layer outside the loop and one row fewer take MXFP8, and
    so does qkv with ``HALO_INKLING_DENSE_FWD_NVFP4=off``."""
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    for var in (
        "HALO_DENSE_NVFP4_PROJ",
        "HALO_DENSE_NVFP4_MIN_TOKENS",
        "HALO_DENSE_NVFP4_BWD_MIN_TOKENS",
        "HALO_DENSE_MXFP8",
        "HALO_DENSE_MXFP8_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4",
        "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE",
        "HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4_AMAX",
    ):
        monkeypatch.delenv(var, raising=False)

    calls: list[str] = []

    def _fake_fused_nvfp4(x, a, **kwargs):
        calls.append(f"nvfp4_fused:rht={kwargs.get('use_rht')}:amax={kwargs.get('amax_mode')}")
        return "nvfp4_op_x", torch.zeros((x.shape[0], a.shape[0]), dtype=x.dtype)

    def _fake_nvfp4_mm_from_op(op_x, pair, *, out_dtype=None):
        return torch.zeros((4096, 2048), dtype=out_dtype)

    def _fake_mxfp8_mm(x, op_w_fwd):
        calls.append("mxfp8_mm")
        return torch.zeros((x.shape[0], 2048), dtype=torch.bfloat16)

    def _fake_get_pair(w, *, mode, min_free_vram_bytes):
        calls.append(f"get_pair:{mode}")
        fwd_fmt, bwd_fmt = m._split_mode(mode)
        return m.DenseLowpWeightPair(mode, fwd_fmt, bwd_fmt, w.shape[0], w.shape[1], object(), object())

    monkeypatch.setattr(cgd, "get_dense_lowp_weight_pair", _fake_get_pair)
    monkeypatch.setattr(cgd, "fused_dense_nvfp4_quant_and_lora_a", _fake_fused_nvfp4)
    monkeypatch.setattr(cgd, "dense_lowp_mm_fwd_from_operand", _fake_nvfp4_mm_from_op)
    monkeypatch.setattr(cgd, "_dense_mxfp8_mm", _fake_mxfp8_mm)

    base_w = torch.zeros((2048, 2048), dtype=torch.bfloat16)
    lora_a = torch.zeros((16, 2048), dtype=torch.bfloat16)
    rows = {n_rows: torch.zeros((n_rows, 2048), dtype=torch.bfloat16) for n_rows in (4095, 4096)}

    def _dispatch(x: torch.Tensor, role: str, is_interior: bool = True) -> list[str]:
        calls.clear()
        cgd._dense_base_fwd_and_lora_a(x, base_w, lora_a, proj_role=role, is_interior=is_interior)
        return list(calls)

    mxfp8 = ["get_pair:mxfp8_fwd_nvfp4_bwd", "mxfp8_mm"]
    assert _dispatch(rows[4096], "qkv") == ["get_pair:nvfp4", "nvfp4_fused:rht=False:amax=exact"]
    assert _dispatch(rows[4096], "o_proj") == mxfp8
    assert _dispatch(rows[4096], "qkv", is_interior=False) == mxfp8
    assert _dispatch(rows[4095], "qkv") == ["get_pair:bf16_fwd_nvfp4_bwd"]

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "off")
    assert _dispatch(rows[4096], "qkv") == mxfp8


def test_dense_base_fwd_consults_mxfp8_weight_ops_from_2048_rows(monkeypatch):
    """With no ``HALO_DENSE_MXFP8_MIN_TOKENS`` variable set, a projection without a pair asks for MXFP8 weight ops
    from 2048 rows, and the variable moves that floor."""
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    monkeypatch.delenv("HALO_DENSE_MXFP8_MIN_TOKENS", raising=False)
    monkeypatch.setattr(cgd, "get_dense_lowp_weight_pair", lambda w, *, mode, min_free_vram_bytes: None)

    lookups: list[int] = []

    def _no_ops(w):
        lookups.append(w.shape[0])
        return None

    monkeypatch.setattr(cgd, "_get_dense_mxfp8_weight_ops", _no_ops)
    base_w = torch.zeros((2048, 2048), dtype=torch.bfloat16)
    rows = {n_rows: torch.zeros((n_rows, 2048), dtype=torch.bfloat16) for n_rows in (2047, 2048)}

    def _consulted(x: torch.Tensor) -> bool:
        lookups.clear()
        out, h, bwd_spec = cgd._dense_base_fwd_and_lora_a(x, base_w, None, proj_role="other")
        assert out.shape == (x.shape[0], base_w.shape[0]) and h is None and bwd_spec is None
        return bool(lookups)

    assert _consulted(rows[2048]) is True
    assert _consulted(rows[2047]) is False
    monkeypatch.setenv("HALO_DENSE_MXFP8_MIN_TOKENS", "4096")
    assert _consulted(rows[2048]) is False


def _wide_pair_mode(role: str, site: m.DenseFwdCallSite | None = None, m_rows: int = 8192) -> str | None:
    """The pair mode of a wide projection on the baseline policy: MXFP8 forward and NVFP4 backward at 8192 rows."""
    n_out, k_in = (6552, 2304) if role == "qkv" else (2304, 3072)
    return m.resolve_inkling_dense_proj_pair_mode(
        role, m_rows, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=n_out, k_in=k_in, site=site
    )


def _upgrades_forward(mode: str | None) -> bool:
    return mode is not None and m._split_mode(mode)[0] in ("nvfp4", "nvfp4_rht16")


def test_inkling_dense_fwd_nvfp4_fine_scopes(monkeypatch):
    """``qkv_interior``, ``core_qkv``, ``core_all`` and ``qkv_skip4`` on Inkling-2-Mini's call sites: a looped layer's
    three passes at ordinals 6, 18 and 30 of 48, a stem layer before the loop and the last tail layer after it."""
    for var in (
        "HALO_DENSE_NVFP4_PROJ",
        "HALO_DENSE_NVFP4_MIN_TOKENS",
        "HALO_DENSE_NVFP4_BWD_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4",
        "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE",
        "HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "rht16")
    base = "mxfp8_fwd_nvfp4_bwd"
    stem = m.DenseFwdCallSite(is_interior=False, visit=1, visits=48)
    first = m.DenseFwdCallSite(loop_pass=0, loop_passes=3, visit=6, visits=48)
    middle = m.DenseFwdCallSite(loop_pass=1, loop_passes=3, visit=18, visits=48)
    last = m.DenseFwdCallSite(loop_pass=2, loop_passes=3, visit=30, visits=48)
    tail = m.DenseFwdCallSite(is_interior=False, visit=47, visits=48)

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "qkv_interior")
    assert [_wide_pair_mode("qkv", site) for site in (stem, first, middle, last, tail)] == [
        base,
        "nvfp4_rht16",
        "nvfp4_rht16",
        "nvfp4_rht16",
        base,
    ]
    assert _wide_pair_mode("o_proj", middle) == base

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "core_qkv")
    assert [_wide_pair_mode("qkv", site) for site in (stem, first, middle, last, tail)] == [
        base,
        base,
        "nvfp4_rht16",
        base,
        base,
    ]
    assert _wide_pair_mode("o_proj", middle) == base

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "core_all")
    assert [_wide_pair_mode("qkv", site) for site in (first, middle, last)] == [base, "nvfp4_rht16", base]
    assert [_wide_pair_mode("o_proj", site) for site in (first, middle, last)] == [base, "nvfp4_rht16", base]

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "qkv_skip4")
    upgraded = [
        visit
        for visit in range(48)
        if _upgrades_forward(_wide_pair_mode("qkv", m.DenseFwdCallSite(visit=visit, visits=48)))
    ]
    assert upgraded == list(range(4, 44))
    assert _wide_pair_mode("o_proj", m.DenseFwdCallSite(visit=20, visits=48)) == base

    # A fine scope keeps the baseline backward: with HALO_DENSE_NVFP4_PROJ=o_proj the qkv backward is MXFP8.
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "core_qkv")
    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "o_proj")
    assert _wide_pair_mode("qkv", middle) == "nvfp4_rht16_fwd_mxfp8_bwd"


def test_inkling_dense_fwd_nvfp4_scopes_refuse_a_call_they_cannot_place(monkeypatch):
    """``core_qkv``, ``core_all`` and ``qkv_skip4`` raise on a call site without the pass or ordinal they sort by,
    take a layer outside the loop as out of scope, and resolve to the baseline pair when the mode is off."""
    for var in (
        "HALO_DENSE_NVFP4_PROJ",
        "HALO_DENSE_NVFP4_MIN_TOKENS",
        "HALO_DENSE_NVFP4_BWD_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4",
        "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE",
        "HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)
    base = "mxfp8_fwd_nvfp4_bwd"
    unplaced = m.DenseFwdCallSite()
    stem = m.DenseFwdCallSite(is_interior=False)
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "rht16")

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "core_qkv")
    with pytest.raises(ValueError, match="HALO_INKLING_DENSE_FWD_NVFP4_SCOPE=core_qkv needs the call's loop pass"):
        _wide_pair_mode("qkv", unplaced)
    assert _wide_pair_mode("qkv", stem) == base
    with pytest.raises(ValueError, match="needs at least 3; this model loops 2 times"):
        _wide_pair_mode("qkv", m.DenseFwdCallSite(loop_pass=0, loop_passes=2))
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "core_all")
    with pytest.raises(ValueError, match="HALO_INKLING_DENSE_FWD_NVFP4_SCOPE=core_all needs the call's loop pass"):
        _wide_pair_mode("o_proj", unplaced)

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "qkv_skip4")
    with pytest.raises(ValueError, match="qkv_skip4 needs the call's ordinal"):
        _wide_pair_mode("qkv", unplaced)
    with pytest.raises(ValueError, match=r"skips 4 layer calls at each end and needs more than 8 per forward"):
        _wide_pair_mode("qkv", m.DenseFwdCallSite(visit=0, visits=8))

    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "off")
    for scope in ("core_qkv", "core_all", "qkv_skip4"):
        monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", scope)
        assert _wide_pair_mode("qkv", unplaced) == base
        assert _wide_pair_mode("o_proj", unplaced) == base


def test_scope_all_leaves_no_wide_weight_on_an_mxfp8_forward_pair(monkeypatch):
    """With ``all`` on, a wide ``qkv`` or ``o_proj`` projection at or above the token threshold resolves to an NVFP4
    forward pair under every baseline policy, so the MXFP8 forward weight cache never receives a weight it covers."""
    for var in (
        "HALO_DENSE_NVFP4_PROJ",
        "HALO_DENSE_NVFP4_MIN_TOKENS",
        "HALO_DENSE_NVFP4_BWD_MIN_TOKENS",
        "HALO_INKLING_DENSE_FWD_NVFP4",
        "HALO_INKLING_DENSE_FWD_NVFP4_SCOPE",
        "HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4", "rht16")
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_SCOPE", "all")
    monkeypatch.setenv("HALO_INKLING_DENSE_FWD_NVFP4_MIN_TOKENS", "2048")
    for proj_mode in ("off", "o_proj", "qkv", "all", "bwd", "o_proj_qkv_bwd"):
        monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", proj_mode)
        for m_rows in (2048, 4095, 4096, 16384):
            for mxfp8_min_tokens in (4096, 8192):
                for mxfp8_enabled in (False, True):
                    for role, n_out, k_in in (("qkv", 6552, 2304), ("o_proj", 2304, 3072)):
                        mode = m.resolve_inkling_dense_proj_pair_mode(
                            role,
                            m_rows,
                            mxfp8_enabled=mxfp8_enabled,
                            mxfp8_min_tokens=mxfp8_min_tokens,
                            n_out=n_out,
                            k_in=k_in,
                        )
                        assert _upgrades_forward(mode), (proj_mode, m_rows, mxfp8_min_tokens, mxfp8_enabled, role)
    monkeypatch.setenv("HALO_DENSE_NVFP4_PROJ", "off")
    narrow = m.resolve_inkling_dense_proj_pair_mode(
        "qkv", 16384, mxfp8_enabled=True, mxfp8_min_tokens=4096, n_out=1024, k_in=2304
    )
    assert narrow is None


class _RecordingLaunch:
    """A Triton kernel's ``kernel[grid](*args)`` launch that records its grid and keywords and launches nothing."""

    def __init__(self):
        self.grids: list[tuple] = []
        self.calls: list[dict] = []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return lambda *_args, **kwargs: self.calls.append(kwargs)


class _Operand:
    """The fields of quack's block-scaled operand that the forward quantization fills."""

    def __init__(self, qdata, scale, format, per_tensor_scale=None, orig_dtype=None, quant_dim=-1):
        self.qdata, self.scale, self.per_tensor_scale = qdata, scale, per_tensor_scale


@contextlib.contextmanager
def _traced_allocations(monkeypatch):
    """Every buffer ``torch.empty`` and ``torch.zeros`` hand out inside the block, as a weak reference to its storage
    with its bytes and dtype, so what is still alive after the call is measured and not guessed."""
    allocated: list[tuple[weakref.ReferenceType, int, torch.dtype]] = []
    for name in ("empty", "zeros"):
        allocate = getattr(torch, name)

        def traced(*args, _allocate=allocate, **kwargs):
            out = _allocate(*args, **kwargs)
            allocated.append((weakref.ref(out.untyped_storage()), out.untyped_storage().nbytes(), out.dtype))
            return out

        monkeypatch.setattr(torch, name, traced)
    yield allocated


def test_fused_nvfp4_quant_keeps_no_scratch_past_its_return(monkeypatch):
    """At 16384 rows the fused forward quantization allocates no fp32 split-K buffer and frees every buffer but the
    operand and ``h`` on return; at 128 rows it allocates the fp32 split-K buffer and frees it too. The kernel
    launches are recorded and not run."""
    kernel_names = (
        "_fused_dense_nvfp4_amax_lora_kernel",
        "_quantize_2d_nvfp4_fwd_blocked_kernel",
        "_reduce_dense_lora_splits_kernel",
    )
    launches = {name: _RecordingLaunch() for name in kernel_names}
    monkeypatch.setattr(m, "_HAS_QUACK_BLOCKSCALED", True)
    monkeypatch.setattr(m, "_QuackBlockScaledOperand", _Operand)
    monkeypatch.setattr(m, "_QUACK_NVFP4", SimpleNamespace(qdata_dtype=torch.uint8))
    for name, launch in launches.items():
        monkeypatch.setattr(m, name, launch)
    generator = torch.Generator().manual_seed(3)
    weight = torch.randn((128, 2304), generator=generator).to(torch.bfloat16)
    adapter = torch.randn((16, 2304), generator=generator).to(torch.bfloat16)

    with _traced_allocations(monkeypatch) as allocated:
        for m_rows in (16384, 128):
            x = torch.randn((m_rows, 2304), generator=generator).to(torch.bfloat16)
            first = len(allocated)
            operand, h = m.fused_dense_nvfp4_quant_and_lora_a_ptrs(x, (adapter,), cache_weight=weight, use_rht=True)
            gc.collect()
            kept = sum(size for reference, size, _dtype in allocated[first:] if reference() is not None)
            assert kept == sum(t.nbytes for t in (operand.qdata, operand.scale, operand.per_tensor_scale, h))
            fp32 = [size for _reference, size, dtype in allocated[first:] if dtype == torch.float32]
            splits = launches["_reduce_dense_lora_splits_kernel"].grids
            if m_rows == 16384:
                assert fp32 == [4], "the 4-byte per-tensor scale is the only fp32 buffer"
                assert splits == []
            else:
                partials = 4 * 4 * m_rows * adapter.shape[0]
                assert sorted(fp32) == [4, partials], "the per-tensor scale, then the fp32 split-K partials"
                assert len(splits) == 1
    # Four 32-row programs fill one 128-row scale tile, so 4128 rows launch padded programs that keep the mask.
    for m_rows, full_tiles in ((4096, True), (4128, False), (4131, False)):
        x = torch.zeros((m_rows, 2304), dtype=torch.bfloat16)
        m.fused_dense_nvfp4_quant_and_lora_a_ptrs(x, (adapter,), cache_weight=weight, use_rht=True)
        assert launches["_fused_dense_nvfp4_amax_lora_kernel"].calls[-1]["M_DIV_32"] is full_tiles


def _gated_input(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``x * sigmoid(gate)`` as the model's gate kernel rounds it to BF16, the input the fused path has to quantize."""
    from halo.models.families import inkling2 as ink2  # noqa: PLC0415

    out = torch.empty_like(x)
    ink2._launch_sigmoid_gate_fwd(x, gate, out)
    return out


def _quantize_under_amax(x: torch.Tensor, gate: torch.Tensor | None, amax_i32: torch.Tensor, *, use_rht: bool):
    """``quantize_2d_nvfp4_fwd_blocked`` on a gated input, under a caller's global amax in place of the tensor's own."""
    m_rows, k_cols = x.shape
    rm = (m_rows + 127) // 128
    rk = (k_cols + 63) // 64
    q = torch.empty((m_rows, rk * 32), dtype=torch.uint8)
    sf = torch.empty((rm, rk, 32, 4, 4), dtype=torch.float8_e4m3fn)
    pts = torch.empty((1,), dtype=torch.float32)
    g = gate if gate is not None else x
    m._quantize_2d_nvfp4_fwd_blocked_kernel[(rm * 4, rk)](
        x,
        g,
        amax_i32,
        pts,
        q,
        sf,
        m_rows,
        k_cols,
        rk * 32,
        rm,
        rk,
        x.stride(0),
        x.stride(1),
        g.stride(0),
        SCALE_MODE=1,
        USE_PTX=False,
        CONTIG_K=True,
        GATED=gate is not None,
        USE_RHT=use_rht,
        ALIGNED_XM=(x.data_ptr() % 16 == 0 and x.stride(0) % 8 == 0),
        ALIGNED_K8=(k_cols % 8) == 0,
        RK_PER_CTA=1,
        num_warps=4,
        num_stages=2,
    )
    return SimpleNamespace(qdata=q.view(m._QUACK_NVFP4.qdata_dtype), scale=sf, per_tensor_scale=pts)


def _check_rht16_nvfp4_fwd_and_fused_lora(gated: bool, use_rht: bool, amax_mode: str, n_lora: int) -> None:
    from tests.cpu.kernels.test_lorafusion_attn import _patch_interpreter_bf16_dot  # noqa: PLC0415

    _patch_interpreter_bf16_dot()
    x = _make_realistic_bf16(35, 192, seed=179)
    w = _make_realistic_bf16(128, 192, seed=180)
    gate = _make_realistic_bf16(35, 192, seed=181) if gated else None
    a_list = [_make_realistic_bf16(16, 192, seed=182 + i) for i in range(n_lora)]
    a_cat = torch.cat(a_list, dim=0)
    x_eff = _gated_input(x, gate) if gate is not None else x

    if use_rht:
        # The kernels rotate in fp32 and scale before any rounding, so the reference rotates fp32 operands too.
        x_f32, w_f32 = x_eff.float(), w.float()
        assert torch.allclose(m.apply_rht16(x_f32) @ m.apply_rht16(w_f32).t(), x_f32 @ w_f32.t(), atol=1e-3, rtol=1e-3)

    def fused() -> tuple[object, torch.Tensor]:
        if n_lora > 1 and not gated:
            return m.fused_dense_nvfp4_quant_and_lora_a_ptrs(
                x, a_list, cache_weight=w, amax_mode=amax_mode, use_rht=use_rht
            )
        return m.fused_dense_nvfp4_quant_and_lora_a(
            x, a_cat, gate=gate, cache_weight=w, amax_mode=amax_mode, use_rht=use_rht
        )

    op_fused, h_fused = fused()
    if amax_mode == "exact":
        op_ref = m.quantize_2d_nvfp4_fwd_blocked(x_eff, use_rht=use_rht)
    else:
        # The delayed second call quantizes under the first call's amax with 1.25x headroom.
        launch_amax = m._launch_dense_rht16_absmax_i32 if use_rht else m._launch_dense_absmax_i32
        snapshot = (launch_amax(x_eff, num_sms=1).view(torch.float32) * 1.25).view(torch.int32)
        op_fused, h_fused = fused()
        op_ref = _quantize_under_amax(x, gate, snapshot, use_rht=use_rht)
    assert torch.equal(op_fused.qdata.view(torch.uint8), op_ref.qdata.view(torch.uint8))
    assert torch.equal(op_fused.scale.view(torch.uint8), op_ref.scale.view(torch.uint8))
    assert torch.equal(op_fused.per_tensor_scale, op_ref.per_tensor_scale)

    h_ref = x_eff.float() @ a_cat.float().t()
    assert torch.allclose(h_fused.float(), h_ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize(
    ("gated", "use_rht", "amax_mode", "n_lora"),
    [
        (False, True, "exact", 1),
        (False, True, "exact", 2),
        (False, True, "delayed", 2),
        (True, True, "exact", 1),
        (True, True, "delayed", 1),
        (False, False, "exact", 1),
    ],
)
def test_rht16_nvfp4_fwd_and_fused_lora(gated, use_rht, amax_mode, n_lora):
    """The fused RHT16 NVFP4 quantization is bit-exact to the plain quantizer, under the exact amax and under the
    delayed snapshot, and its LoRA-A matches a matmul."""
    _run_in_triton_interpret("_check_rht16_nvfp4_fwd_and_fused_lora", gated, use_rht, amax_mode, n_lora)


def _check_softcap_ce_to_nvfp4_sr_parity() -> None:
    """Verify 2-pass fused Softcap CE -> Philox-SR NVFP4 matches exact FP32 CE loss, hits, and unbiased grad."""
    import triton  # noqa: PLC0415

    from halo.models.families.inkling2 import (  # noqa: PLC0415
        _softcap_ce_inplace_kernel,
        _softcap_ce_lse_amax_kernel,
        _softcap_ce_to_nvfp4_sr_kernel,
    )

    m_rows, vocab_size, k_in = 40, 134, 128
    vocab_pad = ((vocab_size + 63) // 64) * 64
    rk = vocab_pad // 64
    rm = (m_rows + 127) // 128
    block_size = min(4096, max(128, triton.next_power_of_2(vocab_size)))
    block_size_fp4 = min(2048, max(128, triton.next_power_of_2(vocab_size)))

    h = _make_realistic_bf16(m_rows, k_in, seed=131)
    w = _make_realistic_bf16(vocab_size, k_in, seed=137) * 0.25
    w_pad8 = F.pad(w, (0, 0, 0, ((vocab_size + 7) // 8) * 8 - vocab_size))
    gen = torch.Generator().manual_seed(139)
    y = torch.randint(0, vocab_size, (m_rows,), generator=gen, dtype=torch.int64)
    inv_denom = 1.0 / float(m_rows)

    for has_softcap, softcap in ((True, 30.0), (False, 0.0)):
        raw_buf = torch.empty((m_rows, vocab_pad), dtype=torch.bfloat16)
        torch.mm(h, w_pad8.t(), out=raw_buf[:, : w_pad8.shape[0]])
        if w_pad8.shape[0] < vocab_pad:
            raw_buf[:, w_pad8.shape[0] :].zero_()
        raw = raw_buf[:, :vocab_size]
        assert raw.stride(0) == vocab_pad and vocab_pad % 16 == 0

        raw_ref = raw.clone().contiguous()
        loss_ref = torch.empty((m_rows,), dtype=torch.float32)
        hit_ref = torch.empty((m_rows,), dtype=torch.float32)
        _softcap_ce_inplace_kernel[(m_rows,)](
            raw_ref,
            y,
            loss_ref,
            hit_ref,
            raw_ref.stride(0),
            m_rows,
            vocab_size,
            inv_denom,
            softcap,
            HAS_SOFTCAP=has_softcap,
            COMPUTE_GRAD=True,
            RETURN_HITS=True,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )

        seed_t = torch.tensor([7], dtype=torch.int32)
        dq_acc = torch.zeros((m_rows, vocab_size), dtype=torch.float64)
        n_draws = 32
        for _ in range(n_draws):
            loss_nv = torch.empty((m_rows,), dtype=torch.float32)
            hit_nv = torch.empty((m_rows,), dtype=torch.float32)
            lse_nv = torch.empty((m_rows,), dtype=torch.float32)
            amax_i32 = torch.zeros((1,), dtype=torch.int32)
            _softcap_ce_lse_amax_kernel[(m_rows,)](
                raw,
                y,
                loss_nv,
                hit_nv,
                lse_nv,
                amax_i32,
                seed_t,
                raw.stride(0),
                m_rows,
                vocab_size,
                w_pad8.shape[0],
                inv_denom,
                softcap,
                HAS_SOFTCAP=has_softcap,
                RETURN_HITS=True,
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
            assert torch.allclose(loss_nv, loss_ref, atol=1e-5, rtol=1e-5)
            assert torch.equal(hit_nv, hit_ref)

            pts = torch.empty((1,), dtype=torch.float32)
            q_u8 = torch.empty((m_rows, rk * 32), dtype=torch.uint8)
            sf_fp8 = torch.empty((rm, rk, 32, 4, 4), dtype=torch.float8_e4m3fn)
            _softcap_ce_to_nvfp4_sr_kernel[(rm * 128,)](
                raw,
                y,
                lse_nv,
                amax_i32,
                pts,
                seed_t,
                q_u8,
                sf_fp8,
                raw.stride(0),
                m_rows,
                vocab_size,
                w_pad8.shape[0],
                vocab_pad,
                rk,
                inv_denom,
                softcap,
                HAS_SOFTCAP=has_softcap,
                USE_PTX=False,
                BLOCK_SIZE=block_size_fp4,
                num_warps=4,
            )
            sf_full = sf_fp8.permute(0, 3, 2, 1, 4).reshape(-1, rk * 4)
            assert torch.all(sf_full[m_rows:].float() == 0.0)
            op = type("Op", (), {"qdata": q_u8, "scale": sf_fp8, "per_tensor_scale": pts})()
            dq_acc += _dequant_nvfp4_op(op, vocab_size).to(torch.float64)

        dq_mean = (dq_acc / n_draws).to(torch.float32)
        cos = float(F.cosine_similarity(dq_mean.flatten(), raw_ref.float().flatten(), dim=0).item())
        assert cos > 0.996, f"Softcap CE->NVFP4 SR unbiased cos too low (softcap={has_softcap}): {cos}"


def test_softcap_ce_to_nvfp4_sr_parity():
    _run_in_triton_interpret("_check_softcap_ce_to_nvfp4_sr_parity")


def _check_softcap_ce_lse_amax_folded_bitwise() -> None:
    """Verify the folded, prefetching first pass returns the unfolded kernel's bits of lse, loss, hit and amax."""
    import triton.runtime.interpreter as interpreter  # noqa: PLC0415
    from triton.language import standard  # noqa: PLC0415

    # The interpreter sums tl.sum in numpy's pairwise order and a custom combine in index order; both take index order.
    unfolded_apply = interpreter.ReduceOps.apply_impl

    def apply_impl(self, inputs):
        if self.combine_fn == standard._sum_combine:
            return self.generic_reduce(inputs)
        return unfolded_apply(self, inputs)

    interpreter.ReduceOps.apply_impl = apply_impl

    from halo.models.families.inkling2 import _softcap_ce_lse_amax_kernel  # noqa: PLC0415

    torch.manual_seed(131)
    # (rows, vocab, row stride, softcap or None, hits, block): a tail chunk, two exact chunks and one short row.
    cases = [
        (5, 5000, 5056, 30.0, True, 4096),
        (5, 5000, 5056, None, True, 4096),
        (4, 8192, 8192, 30.0, False, 4096),
        (6, 300, 320, 30.0, True, 256),
        (3, 8292, 8304, None, False, 4096),
    ]
    for m_rows, vocab_size, stride, softcap, return_hits, block_size in cases:
        for ties in (False, True):
            logits = torch.randn((m_rows, stride), dtype=torch.float32) * 6.0
            if ties:
                logits.zero_()
                logits[0, 5] = 3.25
                logits[0, min(4000, vocab_size - 2)] = 3.25  # the row maximum repeats inside one chunk
                logits[1, :vocab_size] = 1.5  # every column ties
                logits[2, 1] = 2.0
                logits[2, min(block_size + 3, vocab_size - 2)] = 2.0  # the maximum repeats across two chunks
                logits[m_rows - 1, 2] = -0.0
                logits[m_rows - 1, vocab_size - 1] = 0.0  # the maximum is zero with both signs present
            logits[:, vocab_size:] = 77.0  # past the vocabulary, where the kernel masks
            raw = logits.to(torch.bfloat16)
            labels = torch.randint(0, vocab_size, (m_rows,), dtype=torch.long)
            labels[0] = 5  # the first of the tied maxima, so hit is 1 only on a first-index tie-break
            outputs = {}
            for name, fold, prefetch in (
                ("unfolded", False, False),
                ("folded", True, False),
                ("prefetch", True, True),
            ):
                loss = torch.empty((m_rows,), dtype=torch.float32)
                hit = torch.zeros((m_rows,), dtype=torch.float32)
                lse = torch.empty((m_rows,), dtype=torch.float32)
                amax = torch.zeros((1,), dtype=torch.int32)
                seed = torch.tensor([1], dtype=torch.int32)
                _softcap_ce_lse_amax_kernel[(m_rows,)](
                    raw,
                    labels,
                    loss,
                    hit,
                    lse,
                    amax,
                    seed,
                    stride,
                    m_rows,
                    vocab_size,
                    stride,
                    1.0 / m_rows,
                    softcap or 0.0,
                    HAS_SOFTCAP=softcap is not None,
                    RETURN_HITS=return_hits,
                    BLOCK_SIZE=block_size,
                    FOLD_REDUCES=fold,
                    PREFETCH_CHUNK=prefetch,
                    num_warps=4,
                    num_stages=1,
                )
                outputs[name] = (loss, hit, lse, amax, seed)
            case = (m_rows, vocab_size, softcap, return_hits, "ties" if ties else "random")
            for name in ("folded", "prefetch"):
                for got, want in zip(outputs[name], outputs["unfolded"], strict=True):
                    assert torch.equal(got, want), f"{case}: {name} changed a bit"
            # The unfolded kernel holds a float64 softmax, so the bits compared above are the right ones.
            capped = raw[:, :vocab_size].double()
            capped = softcap * torch.tanh(capped / softcap) if softcap else capped
            reference = outputs["unfolded"]
            lse = torch.logsumexp(capped, dim=1)
            assert torch.allclose(reference[2].double(), lse, rtol=1e-5, atol=1e-5), (
                f"{case}: lse left the float64 ref"
            )
            assert torch.allclose(
                reference[0].double(), lse - capped[torch.arange(m_rows), labels], rtol=1e-5, atol=1e-5
            )
            if return_hits:
                assert torch.equal(reference[1], (capped.argmax(dim=1) == labels).float()), f"{case}: hit"


def test_softcap_ce_lse_amax_folded_bitwise():
    _run_in_triton_interpret("_check_softcap_ce_lse_amax_folded_bitwise")


def test_softcap_ce_nvfp4_sm120_cuobjdump_zero_spill():
    """Offline sm_120: both first-pass kernels and the folded lse/amax keep STACK:0, and the folded one syncs less."""
    import re  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import triton  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    from halo.models.families.inkling2 import (  # noqa: PLC0415
        _softcap_ce_lse_amax_kernel,
        _softcap_ce_to_nvfp4_sr_kernel,
    )

    if shutil.which("cuobjdump") is None or os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("cuobjdump unavailable or TRITON_INTERPRET active")

    target = GPUTarget("cuda", 120, 32)
    sig1 = {
        "x_ptr": "*bf16",
        "y_ptr": "*i64",
        "loss_ptr": "*fp32",
        "hit_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "amax_i32_ptr": "*i32",
        "sr_seed_ptr": "*i32",
        "stride_x_row": "i32",
        "n_rows": "i32",
        "n_cols": "i32",
        "n_cols_load": "i32",
        "inv_denom": "fp32",
        "softcap": "fp32",
    }
    sig2 = {
        "x_ptr": "*bf16",
        "y_ptr": "*i64",
        "lse_ptr": "*fp32",
        "amax_i32_ptr": "*i32",
        "pts_out_ptr": "*fp32",
        "sr_seed_ptr": "*i32",
        "q_ptr": "*u8",
        "sf_ptr": "*fp8e4nv",
        "stride_x_row": "i32",
        "n_rows": "i32",
        "n_cols": "i32",
        "n_cols_load": "i32",
        "n_cols_pad": "i32",
        "rk_total": "i32",
        "inv_denom": "fp32",
        "softcap": "fp32",
    }
    lse_amax = {"HAS_SOFTCAP": True, "RETURN_HITS": True, "BLOCK_SIZE": 4096}
    bars = {}
    for name, fn, sig, consts in (
        (
            "ce_lse_amax",
            _softcap_ce_lse_amax_kernel,
            sig1,
            {**lse_amax, "FOLD_REDUCES": False, "PREFETCH_CHUNK": False},
        ),
        (
            "ce_lse_amax_folded",
            _softcap_ce_lse_amax_kernel,
            sig1,
            {**lse_amax, "FOLD_REDUCES": True, "PREFETCH_CHUNK": True},
        ),
        (
            "ce_to_nvfp4_sr",
            _softcap_ce_to_nvfp4_sr_kernel,
            sig2,
            {"HAS_SOFTCAP": True, "USE_PTX": True, "BLOCK_SIZE": 2048},
        ),
    ):
        attrs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
        comp = triton.compile(
            ASTSource(fn, sig, consts, attrs), target=target, options={"num_warps": 8, "num_stages": 1}
        )
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(comp.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) >= 1, f"{name} missing LDG.E.128"
        bars[name] = len(re.findall(r"\bBAR\.SYNC\b", sass))
    # Two chunk reductions instead of four: each cross-warp reduction costs a barrier.
    assert bars["ce_lse_amax_folded"] < bars["ce_lse_amax"], bars


def test_unaligned_k_interior_tiles_emit_ldg128_zero_spill():
    """Verify ALIGNED_K8=False (e.g., vocab=200058) still emits LDG.E.128 on interior full tiles with STACK:0."""
    import re  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import triton  # noqa: PLC0415
    from triton.backends.compiler import GPUTarget  # noqa: PLC0415
    from triton.compiler import ASTSource  # noqa: PLC0415

    if shutil.which("cuobjdump") is None or os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("cuobjdump unavailable or TRITON_INTERPRET active")

    target = GPUTarget("cuda", 120, 32)
    sig_mx = {
        "x_ptr": "*bf16",
        "q_ptr": "*fp8e4nv",
        "sf_ptr": "*u8",
        "M": "i32",
        "K": "i32",
        "K_PAD": "i32",
        "RM": "i32",
        "RK": "i32",
        "stride_xm": "i32",
        "stride_xk": "i32",
    }
    sig_fp4 = {
        "x_ptr": "*bf16",
        "amax_i32_ptr": "*i32",
        "pts_out_ptr": "*fp32",
        "sr_seed_ptr": "*i32",
        "q_ptr": "*u8",
        "sf_ptr": "*fp8e4nv",
        "M": "i32",
        "K": "i32",
        "K_HALF_PAD": "i32",
        "RM": "i32",
        "RK": "i32",
        "stride_xm": "i32",
        "stride_xk": "i32",
    }
    for name, fn, sig, consts in (
        (
            "mxfp8_unaligned_k",
            m._quantize_2d_mxfp8_blocked_kernel,
            sig_mx,
            {"CONTIG_K": True, "ALIGNED_XM": True, "ALIGNED_K8": False},
        ),
        (
            "nvfp4_bwd_sr_unaligned_k",
            m._quantize_2d_nvfp4_bwd_sr_blocked_kernel,
            sig_fp4,
            {
                "USE_E4M3_CEIL": True,
                "USE_PTX": True,
                "CONTIG_K": True,
                "ALIGNED_XM": True,
                "ALIGNED_K8": False,
                "RK_PER_CTA": 2,
            },
        ),
    ):
        attrs = {(i,): [["tt.divisibility", 16]] for i, (_, v) in enumerate(sig.items()) if v.startswith("*")}
        comp = triton.compile(
            ASTSource(fn, sig, consts, attrs), target=target, options={"num_warps": 4, "num_stages": 2}
        )
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(comp.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) >= 4, f"{name} missing interior LDG.E.128"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
