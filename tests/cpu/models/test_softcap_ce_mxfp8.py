"""CPU unit tests for fused ``_softcap_ce_to_mxfp8_kernel`` and ``_CompactedChunkedSoftcapCE`` MXFP8 dispatch."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.models.families import inkling2 as ink2_mod

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_triton_interpret(snippet: str) -> None:
    env = dict(os.environ)
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{_REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    subprocess.run([sys.executable, "-c", snippet], check=True, env=env)


def test_softcap_ce_to_mxfp8_kernel_interpret_exact_parity():
    """Verify exact FP32 loss/hits, blocked MXFP8 (q_f8, sf_u8) parity, and padded SF zeroing via TRITON_INTERPRET=1."""
    snippet = """
import torch
import torch.nn.functional as F
from halo.models.families.inkling2 import _softcap_ce_to_mxfp8_kernel

torch.manual_seed(17)
cases = [
    # (M, V, stride_load, V_PAD, has_softcap, return_hits, block_size)
    (13, 370, 384, 384, True, True, 128),
    (13, 300, 320, 384, True, True, 128),
    (7, 250, 256, 256, False, True, 256),
    (5, 190, 256, 256, True, False, 512),
]
for M, V, v_load, v_pad, has_sc, ret_hits, bs in cases:
    rk = v_pad // 128
    rm = (M + 127) // 128
    # Fill beyond V up to v_load with extreme garbage to ensure valid_col masks it out cleanly.
    x_buf = torch.full((M, v_load), 99.0, dtype=torch.bfloat16)
    x_buf[:, :V] = torch.randn((M, V), dtype=torch.bfloat16) * 2.0
    x = x_buf[:, :V]
    y = torch.randint(0, V, (M,), dtype=torch.long)
    inv_denom = 1.0 / M
    softcap = 30.0 if has_sc else 0.0

    xf = x.float()
    if has_sc:
        t = torch.tanh(xf / softcap)
        logits = softcap * t
    else:
        t = None
        logits = xf
    lse_ref = torch.logsumexp(logits, dim=-1)
    loss_ref = lse_ref - logits.gather(1, y[:, None]).squeeze(1)
    hits_ref = (logits.argmax(dim=-1) == y).float()
    probs = torch.exp(logits - lse_ref[:, None])
    dx_ref = probs.clone()
    dx_ref.scatter_add_(1, y[:, None], torch.full((M, 1), -1.0))
    dx_ref = dx_ref * inv_denom
    if has_sc:
        dx_ref = dx_ref * (1.0 - t * t)

    loss_out = torch.empty((M,), dtype=torch.float32)
    hit_out = torch.empty((M,), dtype=torch.float32) if ret_hits else loss_out
    q_out = torch.full((M, v_pad), 1.0, dtype=torch.float8_e4m3fn)
    sf_out = torch.full((rm, rk, 32, 4, 4), 77, dtype=torch.uint8)
    _softcap_ce_to_mxfp8_kernel[(rm * 128,)](
        x, y, loss_out, hit_out, q_out, sf_out,
        x.stride(0), M, V, v_load, v_pad, rk, inv_denom, softcap,
        HAS_SOFTCAP=has_sc, RETURN_HITS=ret_hits, BLOCK_SIZE=bs,
    )
    assert (loss_out - loss_ref).abs().max().item() < 1e-4, (M, V, (loss_out - loss_ref).abs().max().item())
    if ret_hits:
        assert torch.equal(hit_out, hits_ref)
    # Trailing padded columns [V, v_pad) must quantize to exact 0.0
    assert (q_out[:, V:].float() == 0.0).all()
    # Trailing padded rows [M, 128) must have zeroed blocked SF entries
    assert (sf_out[0, :, M:32, 0, :] == 0).all()
    assert (sf_out[0, :, :, 1:, :] == 0).all()

    # Dequantize blocked (q_out, sf_out) and verify cosine parity against exact FP32 dx_ref
    sf_flat = torch.empty((M, v_pad // 32), dtype=torch.float32)
    for r in range(M):
        rm_i, r4_i, r32_i = r // 128, (r % 128) // 32, r % 32
        for rk_i in range(rk):
            for k4_i in range(4):
                code = int(sf_out[rm_i, rk_i, r32_i, r4_i, k4_i].item())
                sf_flat[r, rk_i * 4 + k4_i] = 0.0 if code == 0 else float(2.0 ** (code - 127))
    dq = (q_out.float().view(M, v_pad // 32, 32) * sf_flat[:, :, None]).view(M, v_pad)[:, :V]
    cos = F.cosine_similarity(dq.reshape(1, -1), dx_ref.reshape(1, -1)).item()
    assert cos > 0.999, f"case={(M, V, v_load, has_sc)} cos={cos}"
"""
    _run_triton_interpret(snippet)


def test_softcap_ce_to_mxfp8_kernel_sm120_sass_zero_spill_vec128():
    """Verify offline SM120 cubin has STACK:0 LOCAL:0 STL:0 LDL:0 and vectorized LDG.E.128 / STG.E.128."""
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        pytest.skip("cuobjdump not available")

    src = ASTSource(
        fn=ink2_mod._softcap_ce_to_mxfp8_kernel,
        signature={
            "x_ptr": "*bf16",
            "y_ptr": "*i64",
            "loss_ptr": "*fp32",
            "hit_ptr": "*fp32",
            "q_ptr": "*fp8e4nv",
            "sf_ptr": "*u8",
            "stride_x_row": "i32",
            "n_rows": "i32",
            "n_cols": "i32",
            "n_cols_load": "i32",
            "n_cols_pad": "i32",
            "rk_total": "i32",
            "inv_denom": "fp32",
            "softcap": "fp32",
        },
        attrs={
            (0,): [["tt.divisibility", 16]],
            (1,): [["tt.divisibility", 16]],
            (2,): [["tt.divisibility", 16]],
            (3,): [["tt.divisibility", 16]],
            (4,): [["tt.divisibility", 16]],
            (5,): [["tt.divisibility", 16]],
            (6,): [["tt.divisibility", 16]],
            (9,): [["tt.divisibility", 16]],
            (10,): [["tt.divisibility", 16]],
        },
        constexprs={"HAS_SOFTCAP": True, "RETURN_HITS": True, "BLOCK_SIZE": 4096},
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", 120, 64), options={"num_warps": 8, "num_stages": 1})
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(compiled.asm["cubin"])
        cubin_path = f.name
    try:
        res_out = subprocess.check_output([cuobjdump, "--dump-resource-usage", cubin_path], text=True)
        sass_out = subprocess.check_output([cuobjdump, "--dump-sass", cubin_path], text=True)
    finally:
        os.unlink(cubin_path)

    stack = int(m.group(1)) if (m := re.search(r"STACK:(\d+)", res_out)) else -1
    local = int(m.group(1)) if (m := re.search(r"LOCAL:(\d+)", res_out)) else -1
    assert stack == 0 and local == 0, res_out
    assert len(re.findall(r"\bSTL\b", sass_out)) == 0
    assert len(re.findall(r"\bLDL\b", sass_out)) == 0
    assert len(re.findall(r"LDG\.E\.128", sass_out)) >= 2
    assert len(re.findall(r"STG\.E\.128", sass_out)) >= 1
    assert len(re.findall(r"LDG\.E\.U16", sass_out)) <= 1


def test_compacted_chunked_softcap_ce_fused_mxfp8_dispatch(monkeypatch):
    """Verify _CompactedChunkedSoftcapCE routes aligned MXFP8 frozen lm_head to fused prequant bwd and falls back cleanly."""
    calls = {"fused_kernel": 0, "prequant_bwd": 0, "inplace_kernel": 0, "legacy_bwd": 0}

    def fake_fused_grid(_grid):
        def _launch(raw, y_c, loss_1d, hit_1d, q_f8, sf_u8, *_args, **kwargs):
            calls["fused_kernel"] += 1
            loss_1d.fill_(1.25)
            if kwargs.get("RETURN_HITS"):
                hit_1d.fill_(1.0)
            q_f8.zero_()
            sf_u8.zero_()

        return _launch

    def fake_inplace_grid(_grid):
        def _launch(raw, y_c, loss_1d, hit_1d, *_args, **kwargs):
            calls["inplace_kernel"] += 1
            loss_1d.fill_(1.25)
            if kwargs.get("RETURN_HITS"):
                hit_1d.fill_(1.0)

        return _launch

    def fake_prequant_bwd(q_f8, sf_u8, pair, *, out_dtype=torch.bfloat16, colfax_cfg=None):
        calls["prequant_bwd"] += 1
        assert q_f8.dtype == torch.float8_e4m3fn
        assert sf_u8.dtype == torch.uint8 and sf_u8.ndim == 5
        return torch.ones((q_f8.shape[0], pair.k_in), dtype=out_dtype)

    def fake_legacy_bwd(raw, pair, *, colfax_cfg=None):
        calls["legacy_bwd"] += 1
        return torch.ones((raw.shape[0], pair.k_in), dtype=raw.dtype)

    def fake_fwd(h_c, pair, *, colfax_cfg=None):
        buf = torch.zeros((h_c.shape[0], pair.n_pad), dtype=h_c.dtype)
        return buf[:, : pair.n_out]

    class _FakeKernel:
        def __init__(self, grid_fn):
            self._grid_fn = grid_fn

        def __getitem__(self, grid):
            return self._grid_fn(grid)

    monkeypatch.setattr(ink2_mod, "_softcap_ce_to_mxfp8_kernel", _FakeKernel(fake_fused_grid))
    monkeypatch.setattr(ink2_mod, "_softcap_ce_inplace_kernel", _FakeKernel(fake_inplace_grid))
    monkeypatch.setattr(ink2_mod, "dense_lowp_mm_fwd", fake_fwd)
    monkeypatch.setattr(ink2_mod, "dense_lowp_mm_bwd_mxfp8_prequant", fake_prequant_bwd)
    monkeypatch.setattr(ink2_mod, "dense_lowp_mm_bwd", fake_legacy_bwd)

    # Case 1: frozen MXFP8 lm_head with stride % 16 == 0 -> takes fused path
    pair_mxfp8 = SimpleNamespace(bwd_fmt="mxfp8", n_out=370, n_pad=384, k_in=64)
    monkeypatch.setattr(ink2_mod, "get_lm_head_lowp_weight_pair", lambda w, n, base_chunk_rows=512: (pair_mxfp8, 512))
    h = torch.randn((16, 64), dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((370, 64), dtype=torch.bfloat16)
    y = torch.randint(0, 370, (16,), dtype=torch.long)
    loss, acc = ink2_mod._CompactedChunkedSoftcapCE.apply(h, w, None, y, 1.0 / 16, 30.0, True, 512, True)
    loss.backward()
    assert calls["fused_kernel"] == 1 and calls["prequant_bwd"] == 1
    assert calls["inplace_kernel"] == 0 and calls["legacy_bwd"] == 0
    assert h.grad is not None and torch.allclose(h.grad, torch.ones_like(h))
    assert float(acc.item()) == pytest.approx(1.0)

    # Case 2: NVFP4 bwd -> falls back to inplace CE + legacy bwd cleanly
    pair_nvfp4 = SimpleNamespace(bwd_fmt="nvfp4", n_out=370, n_pad=384, k_in=64)
    monkeypatch.setattr(ink2_mod, "get_lm_head_lowp_weight_pair", lambda w, n, base_chunk_rows=512: (pair_nvfp4, 512))
    h2 = torch.randn((16, 64), dtype=torch.bfloat16, requires_grad=True)
    loss2, _ = ink2_mod._CompactedChunkedSoftcapCE.apply(h2, w, None, y, 1.0 / 16, 30.0, True, 512, True)
    loss2.backward()
    assert calls["inplace_kernel"] == 1 and calls["legacy_bwd"] == 1

    # Case 3: exact BF16 forward (bf16_fwd_mxfp8_bwd) -> skips dense_lowp_mm_fwd, pads ldC to 384, hits fused CE->MXFP8 bwd
    fwd_calls = {"lowp_fwd": 0}
    seen_raw: list[torch.Tensor] = []

    def fail_if_lowp_fwd(h_c, pair, *, colfax_cfg=None):
        fwd_calls["lowp_fwd"] += 1
        return fake_fwd(h_c, pair, colfax_cfg=colfax_cfg)

    def capture_fused_grid(_grid):
        def _launch(raw, y_c, loss_1d, hit_1d, q_f8, sf_u8, raw_stride0, *_args, **kwargs):
            seen_raw.append(raw.detach().clone())
            assert raw_stride0 == 384 and raw.stride(0) == 384
            calls["fused_kernel"] += 1
            loss_1d.fill_(1.25)
            if kwargs.get("RETURN_HITS"):
                hit_1d.fill_(1.0)

        return _launch

    monkeypatch.setattr(ink2_mod, "dense_lowp_mm_fwd", fail_if_lowp_fwd)
    monkeypatch.setattr(ink2_mod, "_softcap_ce_to_mxfp8_kernel", _FakeKernel(capture_fused_grid))
    pair_bf16_mxfp8 = SimpleNamespace(fwd_fmt="bf16", bwd_fmt="mxfp8", n_out=370, n_pad=384, k_in=64)
    monkeypatch.setattr(
        ink2_mod, "get_lm_head_lowp_weight_pair", lambda w, n, base_chunk_rows=512: (pair_bf16_mxfp8, 512)
    )
    h3 = torch.randn((16, 64), dtype=torch.bfloat16, requires_grad=True)
    loss3, _ = ink2_mod._CompactedChunkedSoftcapCE.apply(h3, w, None, y, 1.0 / 16, 30.0, True, 512, True)
    loss3.backward()
    assert fwd_calls["lowp_fwd"] == 0
    assert calls["fused_kernel"] == 2 and calls["prequant_bwd"] == 2
    assert torch.equal(seen_raw[0], torch.mm(h3.detach(), w.t()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
