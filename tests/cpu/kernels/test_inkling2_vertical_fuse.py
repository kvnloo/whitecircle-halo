#!/usr/bin/env python
"""CPU TRITON_INTERPRET=1 exact autograd parity, end-to-end Inkling-2 decoder-layer V1 parity, and sm_120
zero-spill / exact-IEEE tests for ``halo/kernels/inkling2_vertical_fuse.py``."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

_INTERP_ENV = os.environ.get("TRITON_INTERPRET") == "1"


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    if af.numel() == 0 and bf.numel() == 0:
        return 1.0
    if af.norm() == 0.0 and bf.norm() == 0.0:
        return 1.0
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _realistic_bf16(shape: tuple[int, ...], *, seed: int, std: float = 0.7) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(shape, generator=gen, dtype=torch.float32) * std
    ch_scale = torch.exp(
        torch.randn((1,) * (len(shape) - 1) + (shape[-1],), generator=gen, dtype=torch.float32) * 0.35
    )
    t = base * ch_scale + 0.0137 * torch.sin(torch.arange(shape[-1], dtype=torch.float32) * 0.37)
    return t.to(torch.bfloat16)


def _eager_bar_rmsnorm(
    block_states: torch.Tensor,
    partial_a: torch.Tensor,
    partial_b: torch.Tensor | None,
    queries: torch.Tensor,
    rms_weights: torch.Tensor | None,
    bar_eps: float,
    rms_eps: float,
    out_dtype: torch.dtype,
):
    """Exact eager PyTorch reference matching Inkling2LoopBlockAttentionResidual + Inkling2LoopRMSNorm."""
    ps = partial_a.float() + partial_b.float() if partial_b is not None else partial_a.float()
    stacked = torch.cat([block_states.float(), ps.unsqueeze(-2)], dim=-2)
    normed = F.rms_norm(stacked, (stacked.shape[-1],), None, bar_eps)
    scale = stacked.shape[-1] ** -0.5
    logits = torch.einsum("...mh,qh->...mq", normed, queries.float()) * scale
    w = torch.softmax(logits, dim=-2)
    y = torch.einsum("...mq,...mh->...qh", w, normed)
    if rms_weights is not None:
        w_rms = rms_weights.view(queries.shape[0], -1)
        outs = [
            F.rms_norm(y[..., q, :], (y.shape[-1],), w_rms[q].float(), rms_eps).to(out_dtype)
            for q in range(queries.shape[0])
        ]
        out = torch.stack(outs, dim=-2)
    else:
        out = y.to(out_dtype)
    if partial_b is not None:
        return out, ps
    return out


def _run_in_interpreter(func_name: str) -> None:
    if _INTERP_ENV:
        globals()[func_name]()
        return
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = f"from tests.cpu.kernels.test_inkling2_vertical_fuse import {func_name}; {func_name}()"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"{func_name} failed under TRITON_INTERPRET=1:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# Interpreter test bodies
# ---------------------------------------------------------------------------


def _body_bar_rmsnorm_q1_add_and_no_add() -> None:
    from halo.kernels.inkling2_vertical_fuse import fused_block_attn_res_rmsnorm  # noqa: PLC0415

    # Case 1: Q=1, HAS_ADD=True, HAS_RMSNORM=True, LoRA mode (frozen query/w_rms) + Full-FT mode.
    for train_params, skip_slot0 in ((False, True), (True, False)):
        for dtype, min_cos in ((torch.float32, 0.999999), (torch.bfloat16, 0.99998)):
            bs_init = _realistic_bf16((2, 8, 3, 288), seed=10).to(dtype)
            pa_init = _realistic_bf16((2, 8, 288), seed=11).to(dtype)
            pb_init = _realistic_bf16((2, 8, 288), seed=12).to(dtype)
            q_init = _realistic_bf16((1, 288), seed=13, std=0.2).float()
            w_init = (1.0 + _realistic_bf16((288,), seed=14, std=0.1).float()).to(dtype)
            dout = _realistic_bf16((2, 8, 1, 288), seed=15).to(dtype)
            dres = _realistic_bf16((2, 8, 288), seed=16).float()

            bs_r = bs_init.clone().requires_grad_(True)
            pa_r = pa_init.clone().requires_grad_(True)
            pb_r = pb_init.clone().requires_grad_(True)
            q_r = q_init.clone().requires_grad_(train_params)
            w_r = w_init.clone().requires_grad_(train_params)
            out_r, res_r = _eager_bar_rmsnorm(bs_r, pa_r, pb_r, q_r, w_r, 1e-6, 1e-6, dtype)
            torch.autograd.backward((out_r, res_r), (dout, dres))

            bs_f = bs_init.clone().requires_grad_(True)
            pa_f = pa_init.clone().requires_grad_(True)
            pb_f = pb_init.clone().requires_grad_(True)
            q_f = q_init.clone().requires_grad_(train_params)
            w_f = w_init.clone().requires_grad_(train_params)
            out_f, res_f = fused_block_attn_res_rmsnorm(
                bs_f,
                pa_f,
                q_f,
                partial_b=pb_f,
                rms_weights=w_f,
                bar_eps=1e-6,
                rms_eps=1e-6,
                out_dtype=dtype,
                skip_slot0=skip_slot0,
            )
            torch.autograd.backward((out_f, res_f), (dout, dres))

            assert _cosine_sim(out_f, out_r) >= min_cos
            assert _cosine_sim(res_f, res_r) >= 0.999999
            assert _cosine_sim(pa_f.grad, pa_r.grad) >= min_cos
            assert _cosine_sim(pb_f.grad, pb_r.grad) >= min_cos
            if skip_slot0:
                assert bs_f.grad[..., 0, :].abs().max().item() == 0.0
                assert _cosine_sim(bs_f.grad[..., 1:, :], bs_r.grad[..., 1:, :]) >= min_cos
            else:
                assert _cosine_sim(bs_f.grad, bs_r.grad) >= min_cos
            if train_params:
                assert _cosine_sim(q_f.grad, q_r.grad) >= 0.99999
                assert _cosine_sim(w_f.grad, w_r.grad) >= min_cos

    # Case 2: Q=1, K=0 (layer 0), HAS_ADD=False, HAS_RMSNORM=True.
    bs0 = torch.empty((1, 6, 0, 192), dtype=torch.bfloat16)
    pa0 = _realistic_bf16((1, 6, 192), seed=21)
    q0 = _realistic_bf16((1, 192), seed=22, std=0.2).float()
    w0 = (1.0 + _realistic_bf16((192,), seed=23, std=0.1).float()).to(torch.bfloat16)
    dout0 = _realistic_bf16((1, 6, 1, 192), seed=24)

    pa0_r = pa0.clone().requires_grad_(True)
    out0_r = _eager_bar_rmsnorm(bs0, pa0_r, None, q0, w0, 1e-6, 1e-6, torch.bfloat16)
    out0_r.backward(dout0)

    pa0_f = pa0.clone().requires_grad_(True)
    out0_f = fused_block_attn_res_rmsnorm(bs0, pa0_f, q0, rms_weights=w0, out_dtype=torch.bfloat16)
    out0_f.backward(dout0)
    assert _cosine_sim(out0_f, out0_r) >= 0.99998
    assert _cosine_sim(pa0_f.grad, pa0_r.grad) >= 0.99998

    # Case 3: Q=1, HAS_ADD=True, HAS_RMSNORM=False + mixed pa(FP32) + pb(BF16).
    bs3 = _realistic_bf16((1, 6, 2, 192), seed=30)
    pa3 = _realistic_bf16((1, 6, 192), seed=31).float()
    pb3 = _realistic_bf16((1, 6, 192), seed=32)
    q3 = _realistic_bf16((1, 192), seed=33, std=0.2).float()
    dout3 = _realistic_bf16((1, 6, 1, 192), seed=34).float()
    dres3 = _realistic_bf16((1, 6, 192), seed=35).float()

    bs3_r, pa3_r, pb3_r = (
        bs3.clone().requires_grad_(True),
        pa3.clone().requires_grad_(True),
        pb3.clone().requires_grad_(True),
    )
    out3_r, res3_r = _eager_bar_rmsnorm(bs3_r, pa3_r, pb3_r, q3, None, 1e-6, 1e-6, torch.float32)
    torch.autograd.backward((out3_r, res3_r), (dout3, dres3))

    bs3_f, pa3_f, pb3_f = (
        bs3.clone().requires_grad_(True),
        pa3.clone().requires_grad_(True),
        pb3.clone().requires_grad_(True),
    )
    out3_f, res3_f = fused_block_attn_res_rmsnorm(
        bs3_f, pa3_f, q3, partial_b=pb3_f, rms_weights=None, out_dtype=torch.float32
    )
    torch.autograd.backward((out3_f, res3_f), (dout3, dres3))
    assert _cosine_sim(out3_f, out3_r) >= 0.999999
    assert _cosine_sim(res3_f, res3_r) >= 0.999999
    assert _cosine_sim(bs3_f.grad, bs3_r.grad) >= 0.99998
    assert _cosine_sim(pa3_f.grad, pa3_r.grad) >= 0.999999
    assert _cosine_sim(pb3_f.grad, pb3_r.grad) >= 0.99998

    # Case 4: Guard checks (grad_out=None fast path & invalid Q).
    pa_g = _realistic_bf16((1, 4, 192), seed=89).requires_grad_(True)
    pb_g = _realistic_bf16((1, 4, 192), seed=90).requires_grad_(True)
    bs_g = _realistic_bf16((1, 4, 2, 192), seed=91).requires_grad_(True)
    dres_g = _realistic_bf16((1, 4, 192), seed=92).float()
    _, res_only = fused_block_attn_res_rmsnorm(
        bs_g, pa_g, q0, partial_b=pb_g, rms_weights=w0, out_dtype=torch.bfloat16
    )
    res_only.backward(dres_g)
    assert torch.equal(pa_g.grad, dres_g.to(torch.bfloat16))
    assert torch.equal(pb_g.grad, dres_g.to(torch.bfloat16))
    assert bs_g.grad is None

    with pytest.raises(ValueError, match="Q in"):
        fused_block_attn_res_rmsnorm(bs_g.detach(), pa_g.detach(), torch.zeros(2, 192))


def _body_bar_rmsnorm_q3() -> None:
    from halo.kernels.inkling2_vertical_fuse import fused_block_attn_res_rmsnorm  # noqa: PLC0415

    for k_blocks in (0, 3):
        for dtype, min_cos in ((torch.float32, 0.999999), (torch.bfloat16, 0.99998)):
            bs = (
                torch.empty((2, 6, 0, 256), dtype=dtype)
                if k_blocks == 0
                else _realistic_bf16((2, 6, k_blocks, 256), seed=40).to(dtype)
            )
            pa = _realistic_bf16((2, 6, 256), seed=41).to(dtype)
            q = _realistic_bf16((3, 256), seed=42, std=0.2).float()
            w_rms = (1.0 + _realistic_bf16((3, 256), seed=43, std=0.1).float()).to(dtype)
            dout = _realistic_bf16((2, 6, 3, 256), seed=44).to(dtype)

            bs_r = bs.clone().requires_grad_(k_blocks > 0)
            pa_r = pa.clone().requires_grad_(True)
            q_r = q.clone().requires_grad_(True)
            w_r = w_rms.clone().requires_grad_(True)
            out_r = _eager_bar_rmsnorm(bs_r, pa_r, None, q_r, w_r, 1e-6, 1e-6, dtype)
            out_r.backward(dout)

            bs_f = bs.clone().requires_grad_(k_blocks > 0)
            pa_f = pa.clone().requires_grad_(True)
            q_f = q.clone().requires_grad_(True)
            w_f = w_rms.clone().requires_grad_(True)
            out_f = fused_block_attn_res_rmsnorm(bs_f, pa_f, q_f, rms_weights=w_f, out_dtype=dtype)
            out_f.backward(dout)

            assert _cosine_sim(out_f, out_r) >= min_cos
            if k_blocks > 0:
                assert _cosine_sim(bs_f.grad, bs_r.grad) >= min_cos
            assert _cosine_sim(pa_f.grad, pa_r.grad) >= min_cos
            assert _cosine_sim(q_f.grad, q_r.grad) >= 0.99999
            assert _cosine_sim(w_f.grad, w_r.grad) >= min_cos

            # Also verify q_first=True produces contiguous [B, S, H] unbind(0) slices with identical autograd parity.
            bs_q = bs.clone().requires_grad_(k_blocks > 0)
            pa_q = pa.clone().requires_grad_(True)
            q_q = q.clone().requires_grad_(True)
            w_q = w_rms.clone().requires_grad_(True)
            out_q = fused_block_attn_res_rmsnorm(bs_q, pa_q, q_q, rms_weights=w_q, out_dtype=dtype, q_first=True)
            q_slices = out_q.unbind(0)
            assert all(s.is_contiguous() for s in q_slices)
            out_q.backward(dout.permute(2, 0, 1, 3).contiguous())
            assert _cosine_sim(out_q.permute(1, 2, 0, 3), out_r) >= min_cos
            if k_blocks > 0:
                assert _cosine_sim(bs_q.grad, bs_r.grad) >= min_cos
            assert _cosine_sim(pa_q.grad, pa_r.grad) >= min_cos
            assert _cosine_sim(q_q.grad, q_r.grad) >= 0.99999
            assert _cosine_sim(w_q.grad, w_r.grad) >= min_cos


def _body_decoder_layer_v1_e2e_parity() -> None:
    """Verify patched Inkling2LoopForCausalLM with V1 fused BlockAttnRes+RMSNorm matches eager upstream end-to-end."""
    from halo.models.families import inkling2  # noqa: PLC0415
    from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: PLC0415

    inkling2.apply_inkling2_patches()
    torch.manual_seed(0)
    # Use FP32 end-to-end (Triton 3.6 CPU interpreter uses RTZ for BF16 casts, whereas sm_120 uses hardware RTNE).
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(torch.float32).train()
    excite_messages(model)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(3, vocab, (1, 16), generator=torch.Generator().manual_seed(7))

    # Reference (V1 disabled on CPU).
    inkling2._bar_v1_allow_cpu = False
    model.zero_grad(set_to_none=True)
    logits_r = model(input_ids=input_ids, use_cache=False).logits
    loss_r = logits_r.square().mean()
    loss_r.backward()
    grads_r = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    # V1 enabled via TRITON_INTERPRET=1 + _bar_v1_allow_cpu=True (exercises ALL 4 layer types, Pass 0 & Pass 1!).
    inkling2._bar_v1_allow_cpu = True
    try:
        model.zero_grad(set_to_none=True)
        logits_f = model(input_ids=input_ids, use_cache=False).logits
        loss_f = logits_f.square().mean()
        loss_f.backward()
        grads_f = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    finally:
        inkling2._bar_v1_allow_cpu = False

    assert _cosine_sim(logits_f, logits_r) >= 0.999999
    assert (logits_f - logits_r).abs().max().item() < 1e-5
    assert grads_f.keys() == grads_r.keys()
    for name in grads_r:
        if grads_r[name].abs().max().item() > 1e-6:
            assert _cosine_sim(grads_f[name], grads_r[name]) >= 0.999999, f"grad mismatch on {name}"


# ---------------------------------------------------------------------------
# Pytest entrypoints
# ---------------------------------------------------------------------------


def test_fused_bar_rmsnorm_q1_parity():
    _run_in_interpreter("_body_bar_rmsnorm_q1_add_and_no_add")


def test_fused_bar_rmsnorm_q3_parity():
    _run_in_interpreter("_body_bar_rmsnorm_q3")


def test_decoder_layer_v1_e2e_parity():
    _run_in_interpreter("_body_decoder_layer_v1_e2e_parity")


def _body_packed_attn_projs_cache_and_loop_pass0() -> None:
    from halo.models.families import inkling2  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: PLC0415

    inkling2.apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    attn = model.model.layers[0].self_attn
    w4, s4, _ = inkling2._get_packed_attn_projs(attn, include_kv=False)
    w6, s6, _ = inkling2._get_packed_attn_projs(attn, include_kv=True)
    assert len(s4) == 4 and len(s6) == 6
    assert inkling2._get_packed_attn_projs(attn, include_kv=False)[0] is w4
    assert inkling2._get_packed_attn_projs(attn, include_kv=True)[0] is w6
    assert set(attn._packed_attn_projs_cache.keys()) == {False, True}

    loop_start = model.config.loop_layer_index_start
    loop_layer = model.model.layers[loop_start]
    inkling2._bar_v1_allow_cpu = True
    try:
        input_ids = torch.randint(3, model.config.vocab_size, (1, 8))
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
    finally:
        inkling2._bar_v1_allow_cpu = False
    assert getattr(loop_layer.self_attn, "_halo_prefer_separate_kv", False) is True


def test_packed_attn_projs_cache_keyed_by_include_kv_and_loop_pass0():
    """Verify _get_packed_attn_projs separates include_kv slots and SlidingLoop Pass 0 pins separate KV."""
    _run_in_interpreter("_body_packed_attn_projs_cache_and_loop_pass0")


def test_sm120_offline_zero_spill_exact_ieee_and_128bit():
    """Compile all V1 Triton kernels offline to sm_120 and assert STACK:0, LOCAL:0, approx=0, LDG128>0."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not available")
    if _INTERP_ENV:
        pytest.skip("skip offline cubin check when TRITON_INTERPRET=1 is set")

    from halo.kernels.inkling2_vertical_fuse import (  # noqa: PLC0415
        _fused_bar_rmsnorm_bwd_kernel,
        _fused_bar_rmsnorm_bwd_split1p_kernel,
        _fused_bar_rmsnorm_fwd_kernel,
    )

    target = GPUTarget("cuda", 120, 32)
    fwd_sig = {
        "bs_ptr": "*bf16",
        "pa_ptr": "*bf16",
        "pb_ptr": "*bf16",
        "eb_ptr": "*bf16",
        "res_out_ptr": "*fp32",
        "q_ptr": "*fp32",
        "w_rms_ptr": "*bf16",
        "out_ptr": "*bf16",
        "inv_rms_m_ptr": "*fp32",
        "weights_ptr": "*fp32",
        "logits_ptr": "*fp32",
        "inv_rms_out_ptr": "*fp32",
        "N": "i32",
        "K": "i32",
        "stride_bs_n": "i32",
        "stride_bs_k": "i32",
        "stride_pa_n": "i32",
        "stride_pb_n": "i32",
        "stride_eb_n": "i32",
        "stride_res_n": "i32",
        "stride_q_row": "i32",
        "stride_wrms_q": "i32",
        "stride_out_n": "i32",
        "stride_out_q": "i32",
        "stride_ir_n": "i32",
        "stride_w_n": "i32",
        "stride_w_m": "i32",
        "stride_iro_n": "i32",
        "bar_eps": "fp32",
        "rms_eps": "fp32",
        "scale": "fp32",
    }
    bwd_sig = {
        "bs_ptr": "*bf16",
        "ps_ptr": "*fp32",
        "eb_ptr": "*bf16",
        "q_ptr": "*fp32",
        "w_rms_ptr": "*bf16",
        "dout_ptr": "*bf16",
        "dout1_ptr": "*bf16",
        "dout2_ptr": "*bf16",
        "dres_ptr": "*fp32",
        "inv_rms_m_ptr": "*fp32",
        "weights_ptr": "*fp32",
        "logits_ptr": "*fp32",
        "inv_rms_out_ptr": "*fp32",
        "da_ptr": "*fp32",
        "dbs_ptr": "*bf16",
        "deb_ptr": "*bf16",
        "dps_ptr": "*fp32",
        "dpb_ptr": "*bf16",
        "dw_rms_part_ptr": "*fp32",
        "gbs_ptr": "*bf16",
        "cw_buf_ptr": "*fp32",
        "cq_buf_ptr": "*fp32",
        "beta_acc_ptr": "*fp32",
        "dy_out0_ptr": "*fp32",
        "dy_out1_ptr": "*fp32",
        "dy_out2_ptr": "*fp32",
        "N": "i32",
        "K": "i32",
        "Q_OFF": "i32",
        "stride_bs_n": "i32",
        "stride_bs_k": "i32",
        "stride_ps_n": "i32",
        "stride_eb_n": "i32",
        "stride_q_row": "i32",
        "stride_wrms_q": "i32",
        "stride_dout_n": "i32",
        "stride_dout1_n": "i32",
        "stride_dout2_n": "i32",
        "stride_dout_q": "i32",
        "stride_dres_n": "i32",
        "stride_ir_n": "i32",
        "stride_w_n": "i32",
        "stride_w_m": "i32",
        "stride_iro_n": "i32",
        "stride_dbs_n": "i32",
        "stride_dbs_k": "i32",
        "stride_deb_n": "i32",
        "stride_dps_n": "i32",
        "stride_dpb_n": "i32",
        "stride_dwp_s": "i32",
        "stride_dwp_q": "i32",
        "stride_gbs_n": "i32",
        "stride_gbs_k": "i32",
        "stride_cw_n": "i32",
        "stride_cw_k": "i32",
        "stride_ba_n": "i32",
        "stride_dyo_n": "i32",
        "scale": "fp32",
    }
    div16_keys = {
        "stride_bs_n",
        "stride_bs_k",
        "stride_pa_n",
        "stride_pb_n",
        "stride_eb_n",
        "stride_res_n",
        "stride_q_row",
        "stride_wrms_q",
        "stride_out_n",
        "stride_out_q",
        "stride_ps_n",
        "stride_dout_n",
        "stride_dout1_n",
        "stride_dout2_n",
        "stride_dout_q",
        "stride_dres_n",
        "stride_dbs_n",
        "stride_dbs_k",
        "stride_deb_n",
        "stride_dps_n",
        "stride_dpb_n",
        "stride_gbs_n",
        "stride_gbs_k",
        "stride_dyo_n",
    }
    specs = [
        (
            "bar_rms_fwd_Q1_add",
            _fused_bar_rmsnorm_fwd_kernel,
            fwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 1,
                "M_PAD": 8,
                "HAS_ADD": True,
                "HAS_RMSNORM": True,
                "HAS_EXTRA_BLOCK": False,
            },
            {"num_warps": 8},
        ),
        (
            "bar_rms_fwd_Q1_extra",
            _fused_bar_rmsnorm_fwd_kernel,
            fwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 1,
                "M_PAD": 8,
                "HAS_ADD": False,
                "HAS_RMSNORM": True,
                "HAS_EXTRA_BLOCK": True,
            },
            {"num_warps": 8},
        ),
        (
            "bar_rms_fwd_Q3",
            _fused_bar_rmsnorm_fwd_kernel,
            fwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 3,
                "M_PAD": 8,
                "HAS_ADD": False,
                "HAS_RMSNORM": True,
                "HAS_EXTRA_BLOCK": False,
            },
            {"num_warps": 8},
        ),
        (
            "bar_rms_bwd_Q1_dres_dual_dps",
            _fused_bar_rmsnorm_bwd_kernel,
            bwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 1,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": True,
                "STORE_DA": False,
                "COMPUTE_DBS": True,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": True,
                "HAS_EXTRA_BLOCK": False,
                "COMPUTE_DEB": False,
                "HAS_SPLIT_DOUT": False,
                "DUAL_DPS": True,
                "ACCUM_DBS": False,
                "DEFER_DBS": False,
                "STORE_DY": False,
            },
            {"num_warps": 8},
        ),
        (
            "bar_rms_bwd_Q1_extra",
            _fused_bar_rmsnorm_bwd_kernel,
            bwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 1,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": False,
                "STORE_DA": False,
                "COMPUTE_DBS": True,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": True,
                "HAS_EXTRA_BLOCK": True,
                "COMPUTE_DEB": True,
                "HAS_SPLIT_DOUT": False,
                "DUAL_DPS": False,
                "ACCUM_DBS": False,
                "DEFER_DBS": False,
                "STORE_DY": False,
            },
            {"num_warps": 8},
        ),
        (
            "bar_rms_bwd_Q3_split_dout",
            _fused_bar_rmsnorm_bwd_kernel,
            bwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 3,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": False,
                "STORE_DA": False,
                "COMPUTE_DBS": True,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": True,
                "HAS_EXTRA_BLOCK": False,
                "COMPUTE_DEB": False,
                "HAS_SPLIT_DOUT": True,
                "DUAL_DPS": False,
                "ACCUM_DBS": False,
                "DEFER_DBS": False,
                "STORE_DY": False,
            },
            {"num_warps": 8},
        ),
        (
            "bar_rms_bwd_split1p_Q1_accum",
            _fused_bar_rmsnorm_bwd_split1p_kernel,
            bwd_sig,
            {
                "H": 2304,
                "H_LO": 2048,
                "H_HI": 256,
                "Q_VAL": 1,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": True,
                "STORE_DA": False,
                "COMPUTE_DBS": True,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": True,
                "HAS_EXTRA_BLOCK": False,
                "COMPUTE_DEB": False,
                "HAS_SPLIT_DOUT": False,
                "DUAL_DPS": True,
                "ACCUM_DBS": True,
                "ALIGNED_H8": True,
                "DEFER_DBS": False,
                "STORE_DY": False,
            },
            {"num_warps": 4},
        ),
        (
            "bar_rms_bwd_split1p_Q3",
            _fused_bar_rmsnorm_bwd_split1p_kernel,
            bwd_sig,
            {
                "H": 2304,
                "H_LO": 2048,
                "H_HI": 256,
                "Q_VAL": 3,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": False,
                "STORE_DA": False,
                "COMPUTE_DBS": True,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": True,
                "HAS_EXTRA_BLOCK": False,
                "COMPUTE_DEB": False,
                "HAS_SPLIT_DOUT": True,
                "DUAL_DPS": False,
                "ACCUM_DBS": True,
                "ALIGNED_H8": True,
                "DEFER_DBS": False,
                "STORE_DY": False,
            },
            {"num_warps": 4},
        ),
    ]
    for name, fn, sig, consts, opts in specs:
        attrs = {
            (idx,): [["tt.divisibility", 16]]
            for idx, (k, v) in enumerate(sig.items())
            if v.startswith("*") or k in div16_keys
        }
        compiled = triton.compile(ASTSource(fn, sig, consts, attrs), target=target, options=opts)
        ptx = compiled.asm["ptx"]
        assert not re.findall(r"(?:rsqrt|sqrt)\.approx", ptx), f"{name} emitted approximate rsqrt/sqrt in PTX"
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        ldg128 = len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass))
        assert ldg128 > 0, f"{name} emitted zero 128-bit loads"


def test_is_plain_rms_norm_accepts_liger_native_subclass_and_gates_tokens():
    """Verify _is_plain_rms_norm accepts Liger's rebranded _NativeRMSNorm subclass (fixing the silent V1 bypass)
    while rejecting non-standard norms/hooks and gating CUDA RMSNorm fusion on >= 2048 tokens."""
    import transformers.models.inkling2_loop.modeling_inkling2_loop as ink_loop  # noqa: PLC0415

    from halo.model_loading.liger.fused_modules import _native_rms_norm_class  # noqa: PLC0415
    from halo.models.families import inkling2 as ink2  # noqa: PLC0415

    raw = ink_loop.Inkling2LoopRMSNorm(64)
    native_cls = _native_rms_norm_class(ink_loop.Inkling2LoopRMSNorm, casting_mode="gemma")
    native = native_cls(64)
    assert type(native) is not ink_loop.Inkling2LoopRMSNorm
    assert ink2._is_plain_rms_norm(raw)
    assert ink2._is_plain_rms_norm(native)

    # Non-zero offset, with_scale=False, or forward hooks MUST be rejected.
    native_offset = native_cls(64)
    native_offset.offset = 1.0
    assert not ink2._is_plain_rms_norm(native_offset)

    native_noscale = native_cls(64)
    native_noscale.with_scale = False
    assert not ink2._is_plain_rms_norm(native_noscale)

    native_hook = native_cls(64)
    handle = native_hook.register_forward_hook(lambda _m, _i, o: o)
    try:
        assert not ink2._is_plain_rms_norm(native_hook)
    finally:
        handle.remove()

    # CUDA token floor: below 2048 tokens BAR+RMSNorm stay separate kernels, from 2048 they fuse.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    bar = ink_loop.Inkling2LoopBlockAttentionResidual(
        ink_loop.Inkling2LoopTextConfig(hidden_size=64, num_hidden_layers=2)
    )
    bs_1k = torch.zeros((1, 1024, 1, 64))
    pa_1k = torch.zeros((1, 1024, 64)).as_subclass(_FakeCudaTensor)
    bs_2k = torch.zeros((1, 2048, 1, 64))
    pa_2k = torch.zeros((1, 2048, 64)).as_subclass(_FakeCudaTensor)
    assert not ink2._can_fuse_bar_v1(bar, bs_1k, pa_1k, (native,))
    assert ink2._can_fuse_bar_v1(bar, bs_2k, pa_2k, (native,))
    # Without rms_norms (HAS_RMSNORM=False), BAR fusion still works at 1024 tokens.
    assert ink2._can_fuse_bar_v1(bar, bs_1k, pa_1k, None)


def _body_bar_zero_copy_modes() -> None:
    from halo.kernels.inkling2_vertical_fuse import fused_block_attn_res_rmsnorm  # noqa: PLC0415

    torch.manual_seed(42)
    B, S, H = 2, 5, 64

    # 1. Q=3 return_tuple=True (HAS_SPLIT_DOUT=True) + partial None grad parity vs reference.
    bs = (torch.randn(B, S, 3, H) * 0.5).to(torch.float32)
    pa = (torch.randn(B, S, H) * 0.5).to(torch.bfloat16)
    q = (torch.randn(3, H) * 0.25).to(torch.float32)
    w_rms = (torch.randn(3, H) * 0.2 + 1.0).to(torch.bfloat16)

    for mask_g1 in (False, True):
        bs_f = bs.clone().requires_grad_(True)
        pa_f = pa.clone().requires_grad_(True)
        q_f = q.clone().requires_grad_(True)
        w_f = w_rms.clone().requires_grad_(True)
        o0, o1, o2 = fused_block_attn_res_rmsnorm(
            bs_f, pa_f, q_f, rms_weights=w_f, out_dtype=torch.bfloat16, q_first=True, return_tuple=True
        )
        g0 = torch.randn_like(o0)
        g1 = None if mask_g1 else torch.randn_like(o1)
        g2 = torch.randn_like(o2)
        loss_f = (o0.float() * g0.float()).sum() + (o2.float() * g2.float()).sum()
        if g1 is not None:
            loss_f = loss_f + (o1.float() * g1.float()).sum()
        loss_f.backward()

        bs_r = bs.clone().requires_grad_(True)
        pa_r = pa.clone().requires_grad_(True)
        q_r = q.clone().requires_grad_(True)
        w_r = w_rms.clone().requires_grad_(True)
        out_r = fused_block_attn_res_rmsnorm(
            bs_r, pa_r, q_r, rms_weights=w_r, out_dtype=torch.bfloat16, q_first=True, return_tuple=False
        )
        assert torch.equal(o0, out_r[0]) and torch.equal(o1, out_r[1]) and torch.equal(o2, out_r[2])
        loss_r = (out_r[0].float() * g0.float()).sum() + (out_r[2].float() * g2.float()).sum()
        if g1 is not None:
            loss_r = loss_r + (out_r[1].float() * g1.float()).sum()
        loss_r.backward()
        assert torch.allclose(bs_f.grad, bs_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(pa_f.grad.float(), pa_r.grad.float(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(q_f.grad, q_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(w_f.grad.float(), w_r.grad.float(), atol=1e-3, rtol=1e-3)

    # 2. DUAL_DPS=True: mixed partial_a (FP32) + partial_b (BF16) produces exact FP32 dpa & BF16 dpb.
    pa_32 = (torch.randn(B, S, H) * 0.5).to(torch.float32).requires_grad_(True)
    pb_16 = (torch.randn(B, S, H) * 0.5).to(torch.bfloat16).requires_grad_(True)
    bs_d = bs.clone().requires_grad_(True)
    q1 = (torch.randn(1, H) * 0.25).to(torch.float32)
    out_d, res_d = fused_block_attn_res_rmsnorm(bs_d, pa_32, q1, partial_b=pb_16, out_dtype=torch.float32)
    g_out = torch.randn_like(out_d)
    g_res = torch.randn_like(res_d)
    ((out_d * g_out).sum() + (res_d * g_res).sum()).backward()
    assert pa_32.grad is not None and pb_16.grad is not None
    assert pa_32.grad.dtype == torch.float32 and pb_16.grad.dtype == torch.bfloat16
    # Triton 3.6 CPU interpreter casts FP32 -> BF16 via truncation (RTZ, <= 1 ULP vs PyTorch RNE).
    ulp_diff = (pb_16.grad.view(torch.int16) - pa_32.grad.to(torch.bfloat16).view(torch.int16)).abs().max().item()
    assert ulp_diff <= 1, f"DUAL_DPS BF16 diff exceeded 1 ULP: {ulp_diff}"

    # 3. HAS_EXTRA_BLOCK=True (K=0 dead slot 0 AND K=3 live boundary) bit-exact vs torch.cat.
    for k_slots, eb_req in ((0, False), (3, True)):
        bs_e = (torch.randn(B, S, k_slots, H) * 0.5).to(torch.float32)
        eb = (torch.randn(B, S, H) * 0.5).to(torch.bfloat16)
        pa_e = (torch.randn(B, S, H) * 0.5).to(torch.bfloat16)
        w1 = (torch.randn(1, H) * 0.2 + 1.0).to(torch.bfloat16)

        bs_f = bs_e.clone().requires_grad_(k_slots > 0)
        eb_f = eb.clone().requires_grad_(eb_req)
        pa_f = pa_e.clone().requires_grad_(True)
        q_f = q1.clone().requires_grad_(True)
        w_f = w1.clone().requires_grad_(True)
        out_f = fused_block_attn_res_rmsnorm(
            bs_f, pa_f, q_f, extra_block=eb_f, rms_weights=w_f, out_dtype=torch.bfloat16
        )
        g_e = torch.randn_like(out_f)
        (out_f.float() * g_e.float()).sum().backward()

        bs_r = bs_e.clone().requires_grad_(k_slots > 0)
        eb_r = eb.clone().requires_grad_(eb_req)
        pa_r = pa_e.clone().requires_grad_(True)
        q_r = q1.clone().requires_grad_(True)
        w_r = w1.clone().requires_grad_(True)
        cat_bs = torch.cat([bs_r, eb_r.unsqueeze(-2).to(bs_r.dtype)], dim=-2)
        out_r = fused_block_attn_res_rmsnorm(cat_bs, pa_r, q_r, rms_weights=w_r, out_dtype=torch.bfloat16)
        (out_r.float() * g_e.float()).sum().backward()

        assert torch.equal(out_f, out_r)
        assert torch.allclose(pa_f.grad.float(), pa_r.grad.float(), atol=1e-3, rtol=1e-3)
        assert torch.allclose(q_f.grad, q_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(w_f.grad.float(), w_r.grad.float(), atol=1e-3, rtol=1e-3)
        if k_slots > 0:
            assert torch.allclose(bs_f.grad, bs_r.grad, atol=1e-5, rtol=1e-5)
        if eb_req:
            assert eb_f.grad is not None and eb_r.grad is not None
            eb_ulp = (eb_f.grad.view(torch.int16) - eb_r.grad.view(torch.int16)).abs().max().item()
            assert eb_ulp <= 1, f"extra_block grad diff exceeded 1 BF16 ULP: {eb_ulp}"
        else:
            assert eb_f.grad is None


def test_bar_zero_copy_split_dout_dual_dps_and_extra_block_parity():
    """Verify TRITON_INTERPRET=1 exact parity for split (dq,dk,dv), DUAL_DPS, and extra_block zero-cat modes."""
    _run_in_interpreter("_body_bar_zero_copy_modes")


def test_sm120_sass_bar_accum_dbs():
    """Verify sm_120 BAR bwd kernel with ACCUM_DBS=True compiles with STACK:0, approx:0, 128-bit, U16:0."""
    if not shutil.which("cuobjdump"):
        pytest.skip("cuobjdump not available")
    from halo.kernels.inkling2_vertical_fuse import _fused_bar_rmsnorm_bwd_kernel  # noqa: PLC0415

    target = GPUTarget("cuda", 120, 64)
    div16_keys = {
        "stride_bs_n",
        "stride_bs_k",
        "stride_ps_n",
        "stride_eb_n",
        "stride_q_row",
        "stride_wrms_q",
        "stride_dout_n",
        "stride_dout1_n",
        "stride_dout2_n",
        "stride_dout_q",
        "stride_dres_n",
        "stride_dbs_n",
        "stride_dbs_k",
        "stride_deb_n",
        "stride_dps_n",
        "stride_dpb_n",
        "stride_dwp_s",
        "stride_dwp_q",
        "stride_gbs_n",
        "stride_gbs_k",
        "stride_dyo_n",
    }
    bwd_sig = {
        "bs_ptr": "*bf16",
        "ps_ptr": "*fp32",
        "eb_ptr": "*bf16",
        "q_ptr": "*fp32",
        "w_rms_ptr": "*bf16",
        "dout_ptr": "*bf16",
        "dout1_ptr": "*bf16",
        "dout2_ptr": "*bf16",
        "dres_ptr": "*fp32",
        "inv_rms_m_ptr": "*fp32",
        "weights_ptr": "*fp32",
        "logits_ptr": "*fp32",
        "inv_rms_out_ptr": "*fp32",
        "da_ptr": "*fp32",
        "dbs_ptr": "*bf16",
        "deb_ptr": "*bf16",
        "dps_ptr": "*fp32",
        "dpb_ptr": "*bf16",
        "dw_rms_part_ptr": "*fp32",
        "gbs_ptr": "*bf16",
        "cw_buf_ptr": "*fp32",
        "cq_buf_ptr": "*fp32",
        "beta_acc_ptr": "*fp32",
        "dy_out0_ptr": "*fp32",
        "dy_out1_ptr": "*fp32",
        "dy_out2_ptr": "*fp32",
        "N": "i32",
        "K": "i32",
        "Q_OFF": "i32",
        "stride_bs_n": "i32",
        "stride_bs_k": "i32",
        "stride_ps_n": "i32",
        "stride_eb_n": "i32",
        "stride_q_row": "i32",
        "stride_wrms_q": "i32",
        "stride_dout_n": "i32",
        "stride_dout1_n": "i32",
        "stride_dout2_n": "i32",
        "stride_dout_q": "i32",
        "stride_dres_n": "i32",
        "stride_ir_n": "i32",
        "stride_w_n": "i32",
        "stride_w_m": "i32",
        "stride_iro_n": "i32",
        "stride_dbs_n": "i32",
        "stride_dbs_k": "i32",
        "stride_deb_n": "i32",
        "stride_dps_n": "i32",
        "stride_dpb_n": "i32",
        "stride_dwp_s": "i32",
        "stride_dwp_q": "i32",
        "stride_gbs_n": "i32",
        "stride_gbs_k": "i32",
        "stride_cw_n": "i32",
        "stride_cw_k": "i32",
        "stride_ba_n": "i32",
        "stride_dyo_n": "i32",
        "scale": "fp32",
    }
    specs = [
        (
            "bar_bwd_Q1_dres_dual_accum",
            _fused_bar_rmsnorm_bwd_kernel,
            bwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 1,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": True,
                "STORE_DA": False,
                "COMPUTE_DBS": True,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": True,
                "HAS_EXTRA_BLOCK": False,
                "COMPUTE_DEB": False,
                "HAS_SPLIT_DOUT": False,
                "DUAL_DPS": True,
                "ACCUM_DBS": True,
                "DEFER_DBS": False,
                "STORE_DY": False,
            },
            {"num_warps": 8},
        ),
        (
            "bar_bwd_Q1_extra_accum",
            _fused_bar_rmsnorm_bwd_kernel,
            bwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 1,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": False,
                "STORE_DA": False,
                "COMPUTE_DBS": True,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": True,
                "HAS_EXTRA_BLOCK": True,
                "COMPUTE_DEB": True,
                "HAS_SPLIT_DOUT": False,
                "DUAL_DPS": False,
                "ACCUM_DBS": True,
                "DEFER_DBS": False,
                "STORE_DY": False,
            },
            {"num_warps": 8},
        ),
        (
            "bar_bwd_Q3_split_dres_accum",
            _fused_bar_rmsnorm_bwd_kernel,
            bwd_sig,
            {
                "H": 2304,
                "H_PAD": 4096,
                "Q_VAL": 3,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": True,
                "STORE_DA": False,
                "COMPUTE_DBS": True,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": True,
                "HAS_EXTRA_BLOCK": False,
                "COMPUTE_DEB": False,
                "HAS_SPLIT_DOUT": True,
                "DUAL_DPS": False,
                "ACCUM_DBS": True,
                "DEFER_DBS": False,
                "STORE_DY": False,
            },
            {"num_warps": 8},
        ),
    ]
    for name, fn, sig, consts, opts in specs:
        attrs = {
            (idx,): [["tt.divisibility", 16]]
            for idx, (k, v) in enumerate(sig.items())
            if v.startswith("*") or k in div16_keys
        }
        compiled = triton.compile(ASTSource(fn, sig, consts, attrs), target=target, options=opts)
        ptx = compiled.asm["ptx"]
        assert not re.findall(r"(?:rsqrt|sqrt)\.approx", ptx), f"{name} emitted approx rsqrt/sqrt"
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        assert len(re.findall(r"\b(?:STL|LDL)(?:\.\w+)?\b", sass)) == 0, f"{name} emitted STL/LDL"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) > 0, f"{name} zero LDG.E.128"
        assert len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.128", sass)) > 0, f"{name} zero STG.E.128"
        assert len(re.findall(r"\bLDG\.E\.U16\b", sass)) == 0, f"{name} emitted scalar LDG.E.U16"


def _body_bar_serial_chain_and_split1p() -> None:
    from torch.utils.checkpoint import checkpoint  # noqa: PLC0415

    from halo.kernels.inkling2_vertical_fuse import fused_block_attn_res_rmsnorm  # noqa: PLC0415

    torch.manual_seed(11)
    B, S, K, H = 2, 4, 3, 64
    bs0 = (torch.randn(B, S, K, H) * 0.4).to(torch.bfloat16)
    x0 = (torch.randn(B, S, H) * 0.4).to(torch.bfloat16)
    q1s = [(torch.randn(1, H) * 0.2).to(torch.float32) for _ in range(4)]
    w1s = [(torch.randn(1, H) * 0.1 + 1.0).to(torch.bfloat16) for _ in range(4)]
    pb_add = [(torch.randn(B, S, H) * 0.2).to(torch.bfloat16) for _ in range(2)]

    # Reference: standard fan-out (no chaining) across 2 layers (4 BAR calls: attn->mlp, attn->boundary mlp)
    bs_r = bs0.clone().requires_grad_(True)
    x_r = x0.clone().requires_grad_(True)
    a0 = fused_block_attn_res_rmsnorm(bs_r, x_r, q1s[0], rms_weights=w1s[0], skip_slot0=True)
    m0, res0 = fused_block_attn_res_rmsnorm(
        bs_r, x_r, q1s[1], partial_b=a0[..., 0, :] + pb_add[0], rms_weights=w1s[1], skip_slot0=True
    )
    x1_r = (m0[..., 0, :].float() + res0).to(torch.bfloat16)
    a1 = fused_block_attn_res_rmsnorm(bs_r, x1_r, q1s[2], rms_weights=w1s[2], skip_slot0=True)
    m1 = fused_block_attn_res_rmsnorm(
        bs_r, a1[..., 0, :] + pb_add[1], q1s[3], extra_block=x1_r, rms_weights=w1s[3], skip_slot0=True
    )
    g_out = torch.randn_like(m1[..., 0, :])
    (m1[..., 0, :].float() * g_out.float()).sum().backward()

    # Chained (chain_blocks + chain_partial) — uncheckpointed + mixed use_reentrant={False, True}!
    for ckpt_mode in ("none", "non_reentrant", "reentrant"):
        bs_c = bs0.clone().requires_grad_(True)
        x_c = x0.clone().requires_grad_(True)

        def _layer0(xi, bsi):
            a0_c, bsi_1, pa0_1 = fused_block_attn_res_rmsnorm(
                bsi, xi, q1s[0], rms_weights=w1s[0], skip_slot0=True, chain_blocks=True, chain_partial=True
            )
            m0_c, res0_c, bsi_2 = fused_block_attn_res_rmsnorm(
                bsi_1,
                pa0_1,
                q1s[1],
                partial_b=a0_c[..., 0, :] + pb_add[0],
                rms_weights=w1s[1],
                skip_slot0=True,
                chain_blocks=True,
            )
            return (m0_c[..., 0, :].float() + res0_c).to(torch.bfloat16), bsi_2

        if ckpt_mode == "none":
            x1_c, bs_mid = _layer0(x_c, bs_c)
        else:
            use_reent = ckpt_mode == "reentrant"
            x1_c = checkpoint(lambda xi, bsi: _layer0(xi, bsi)[0], x_c, bs_c, use_reentrant=use_reent)
            bs_mid = bs_c

        a1_c, bs_3, pa1_1 = fused_block_attn_res_rmsnorm(
            bs_mid, x1_c, q1s[2], rms_weights=w1s[2], skip_slot0=True, chain_blocks=True, chain_partial=True
        )
        m1_c, _bs_drop = fused_block_attn_res_rmsnorm(
            bs_3,
            a1_c[..., 0, :] + pb_add[1],
            q1s[3],
            extra_block=pa1_1,
            rms_weights=w1s[3],
            skip_slot0=True,
            chain_blocks=True,
        )
        (m1_c[..., 0, :].float() * g_out.float()).sum().backward()

        assert torch.equal(m1_c, m1)
        assert bs_c.grad[:, :, 0, :].abs().max().item() == 0.0
        cos_bs = _cosine_sim(bs_c.grad, bs_r.grad)
        cos_x = _cosine_sim(x_c.grad, x_r.grad)
        assert cos_bs > 0.9999, f"mode={ckpt_mode} bs grad cos={cos_bs}"
        assert cos_x > 0.9999, f"mode={ckpt_mode} x grad cos={cos_x}"

    # Verify H=2304 forward + backward + ACCUM_DBS exact parity vs PyTorch reference!
    H2 = 2304
    bs2 = (torch.randn(1, 2, 2, H2) * 0.3).to(torch.bfloat16)
    pa2 = (torch.randn(1, 2, H2) * 0.3).to(torch.bfloat16)
    q3 = (torch.randn(3, H2) * 0.1).to(torch.float32)
    w3 = (torch.randn(3, H2) * 0.1 + 1.0).to(torch.bfloat16)
    bs2_f = bs2.clone().requires_grad_(True)
    pa2_f = pa2.clone().requires_grad_(True)
    o0, o1, o2, bs2_next, pa2_next = fused_block_attn_res_rmsnorm(
        bs2_f,
        pa2_f,
        q3,
        rms_weights=w3,
        out_dtype=torch.bfloat16,
        q_first=True,
        return_tuple=True,
        chain_blocks=True,
        chain_partial=True,
    )
    o_extra, _ = fused_block_attn_res_rmsnorm(
        bs2_next, o0, q3[:1], extra_block=pa2_next, rms_weights=w3[:1], out_dtype=torch.bfloat16, chain_blocks=True
    )
    g_s = torch.randn_like(o_extra[..., 0, :])
    g1_s = torch.randn_like(o1)
    ((o_extra[..., 0, :].float() * g_s.float()).sum() + (o1.float() * g1_s.float()).sum()).backward()

    # Pure PyTorch reference at H=2304
    bs2_r = bs2.clone().requires_grad_(True)
    pa2_r = pa2.clone().requires_grad_(True)
    stk1 = torch.cat([bs2_r, pa2_r.unsqueeze(-2)], dim=-2).float()
    stk1_n = F.rms_norm(stk1, (H2,), None, 1e-6)
    w_att = (stk1_n @ q3.t() * (H2**-0.5)).softmax(dim=-2)
    y_att = w_att.transpose(-1, -2) @ stk1_n
    o0_r = F.rms_norm(y_att[..., 0, :], (H2,), w3[0].float(), 1e-6).to(torch.bfloat16)
    o1_r = F.rms_norm(y_att[..., 1, :], (H2,), w3[1].float(), 1e-6).to(torch.bfloat16)
    stk2 = torch.cat([bs2_r, pa2_r.unsqueeze(-2), o0_r.unsqueeze(-2)], dim=-2).float()
    stk2_n = F.rms_norm(stk2, (H2,), None, 1e-6)
    w_m = (stk2_n @ q3[:1].t() * (H2**-0.5)).softmax(dim=-2)
    y_m = (w_m.transpose(-1, -2) @ stk2_n)[..., 0, :]
    o_extra_r = F.rms_norm(y_m, (H2,), w3[0].float(), 1e-6).to(torch.bfloat16)
    ((o_extra_r.float() * g_s.float()).sum() + (o1_r.float() * g1_s.float()).sum()).backward()

    assert _cosine_sim(o_extra[..., 0, :], o_extra_r) > 0.9999
    assert _cosine_sim(bs2_f.grad, bs2_r.grad) > 0.9995
    assert _cosine_sim(pa2_f.grad, pa2_r.grad) > 0.9995


def test_bar_serial_chain_accum_dbs_and_dres_parity():
    """Verify TRITON_INTERPRET=1 parity for BAR serial-chain ACCUM_DBS, HAS_DRES, mixed ckpt, and H=2304."""
    _run_in_interpreter("_body_bar_serial_chain_and_split1p")


def _body_bar_accum_dbs_storage_alias_safety():
    """Verify ACCUM_DBS reads grad_bs_next strictly read-only without mutating saved block_states or incoming grads."""
    from halo.kernels.inkling2_vertical_fuse import fused_block_attn_res_rmsnorm  # noqa: PLC0415

    torch.manual_seed(97)
    B, S, K, H = 1, 4, 3, 64
    bs0 = (torch.randn(B, S, K, H) * 0.4).to(torch.bfloat16)
    pa0 = (torch.randn(B, S, H) * 0.4).to(torch.bfloat16)
    q0 = (torch.randn(1, H) * 0.25).to(torch.float32)
    w0 = (torch.randn(1, H) * 0.1 + 1.0).to(torch.bfloat16)
    g_out = (torch.randn(B, S, 1, H) * 0.3).to(torch.bfloat16)

    def _run(alias_saved_bs: bool):
        bs = bs0.clone().requires_grad_(True)
        pa = pa0.clone().requires_grad_(True)
        q = q0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        out, bs_next = fused_block_attn_res_rmsnorm(
            bs, pa, q, rms_weights=w, out_dtype=torch.bfloat16, chain_blocks=True
        )
        grad_bs_next = bs.detach() if alias_saved_bs else bs0.clone()
        assert grad_bs_next._base is None
        dbs, dpa, dq, dw = torch.autograd.grad((out, bs_next), (bs, pa, q, w), grad_outputs=(g_out, grad_bs_next))
        # Read-only gbs_ptr path must never mutate saved block_states or incoming grad_bs_next in-place.
        assert torch.equal(bs.detach(), bs0), "ACCUM_DBS mutated saved block_states in-place!"
        assert torch.equal(grad_bs_next, bs0), "ACCUM_DBS mutated incoming grad_bs_next in-place!"
        assert dbs.untyped_storage().data_ptr() != grad_bs_next.untyped_storage().data_ptr()
        return dbs, dpa, dq, dw

    ref_grads = _run(alias_saved_bs=False)
    got_grads = _run(alias_saved_bs=True)
    for nm, r_g, g_g in zip(("dbs", "dpa", "dq", "dw"), ref_grads, got_grads, strict=True):
        assert torch.equal(g_g, r_g), f"BAR alias {nm} mismatch: max_diff={(g_g - r_g).abs().max().item()}"


def test_bar_accum_dbs_detached_block_states_alias_safety():
    """Verify TRITON_INTERPRET=1 parity when grad_bs_next is a detached alias of saved block_states."""
    _run_in_interpreter("_body_bar_accum_dbs_storage_alias_safety")


def test_sm120_sass_bar_deferred_db():
    """Verify sm_120 split1p DEFER_DBS and flush kernels compile with REG<=160, STACK:0, approx:0, 128-bit, U16:0."""
    if not shutil.which("cuobjdump"):
        pytest.skip("cuobjdump not available")
    from halo.kernels.inkling2_vertical_fuse import (  # noqa: PLC0415
        _bar_deferred_db_flush_kernel,
        _fused_bar_rmsnorm_bwd_split1p_kernel,
    )

    target = GPUTarget("cuda", 120, 64)
    split1p_sig = {
        "bs_ptr": "*bf16",
        "ps_ptr": "*fp32",
        "eb_ptr": "*bf16",
        "q_ptr": "*fp32",
        "w_rms_ptr": "*bf16",
        "dout_ptr": "*fp32",
        "dout1_ptr": "*fp32",
        "dout2_ptr": "*fp32",
        "dres_ptr": "*fp32",
        "inv_rms_m_ptr": "*fp32",
        "weights_ptr": "*fp32",
        "logits_ptr": "*fp32",
        "inv_rms_out_ptr": "*fp32",
        "da_ptr": "*fp32",
        "dbs_ptr": "*bf16",
        "deb_ptr": "*bf16",
        "dps_ptr": "*fp32",
        "dpb_ptr": "*bf16",
        "dw_rms_part_ptr": "*fp32",
        "gbs_ptr": "*bf16",
        "cw_buf_ptr": "*fp32",
        "cq_buf_ptr": "*fp32",
        "beta_acc_ptr": "*fp32",
        "dy_out0_ptr": "*fp32",
        "dy_out1_ptr": "*fp32",
        "dy_out2_ptr": "*fp32",
        "N": "i32",
        "K": "i32",
        "Q_OFF": "i32",
        "stride_bs_n": "i32",
        "stride_bs_k": "i32",
        "stride_ps_n": "i32",
        "stride_eb_n": "i32",
        "stride_q_row": "i32",
        "stride_wrms_q": "i32",
        "stride_dout_n": "i32",
        "stride_dout1_n": "i32",
        "stride_dout2_n": "i32",
        "stride_dout_q": "i32",
        "stride_dres_n": "i32",
        "stride_ir_n": "i32",
        "stride_w_n": "i32",
        "stride_w_m": "i32",
        "stride_iro_n": "i32",
        "stride_dbs_n": "i32",
        "stride_dbs_k": "i32",
        "stride_deb_n": "i32",
        "stride_dps_n": "i32",
        "stride_dpb_n": "i32",
        "stride_dwp_s": "i32",
        "stride_dwp_q": "i32",
        "stride_gbs_n": "i32",
        "stride_gbs_k": "i32",
        "stride_cw_n": "i32",
        "stride_cw_k": "i32",
        "stride_ba_n": "i32",
        "stride_dyo_n": "i32",
        "scale": "fp32",
    }
    flush_sig = {
        **{f"dy{i}_ptr": "*fp32" for i in range(16)},
        "q_all_ptr": "*fp32",
        "bs_ptr": "*bf16",
        "gbs_ptr": "*bf16",
        "dbs_ptr": "*bf16",
        "cw_buf_ptr": "*fp32",
        "cq_buf_ptr": "*fp32",
        "beta_acc_ptr": "*fp32",
        "N": "i32",
        "K": "i32",
        "stride_dy_n": "i32",
        "stride_q_row": "i32",
        "stride_bs_n": "i32",
        "stride_bs_k": "i32",
        "stride_gbs_n": "i32",
        "stride_gbs_k": "i32",
        "stride_dbs_n": "i32",
        "stride_dbs_k": "i32",
        "stride_cw_n": "i32",
        "stride_cw_k": "i32",
        "stride_ba_n": "i32",
    }
    specs = [
        (
            "split1p_defer_Q3_simplex",
            _fused_bar_rmsnorm_bwd_split1p_kernel,
            split1p_sig,
            {
                "H": 2304,
                "H_LO": 2048,
                "H_HI": 256,
                "Q_VAL": 3,
                "M_PAD": 8,
                "HAS_RMSNORM": False,
                "HAS_DRES": True,
                "STORE_DA": False,
                "COMPUTE_DBS": False,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": False,
                "HAS_EXTRA_BLOCK": False,
                "COMPUTE_DEB": False,
                "HAS_SPLIT_DOUT": True,
                "DUAL_DPS": False,
                "ACCUM_DBS": False,
                "ALIGNED_H8": True,
                "DEFER_DBS": True,
                "STORE_DY": False,
            },
            {"num_warps": 4},
        ),
        (
            "split1p_defer_Q1_rmsnorm_store_dy",
            _fused_bar_rmsnorm_bwd_split1p_kernel,
            split1p_sig,
            {
                "H": 2304,
                "H_LO": 2048,
                "H_HI": 256,
                "Q_VAL": 1,
                "M_PAD": 8,
                "HAS_RMSNORM": True,
                "HAS_DRES": True,
                "STORE_DA": False,
                "COMPUTE_DBS": False,
                "COMPUTE_DPS": True,
                "COMPUTE_DW_RMS": False,
                "SKIP_SLOT0": False,
                "HAS_EXTRA_BLOCK": True,
                "COMPUTE_DEB": True,
                "HAS_SPLIT_DOUT": False,
                "DUAL_DPS": True,
                "ACCUM_DBS": False,
                "ALIGNED_H8": True,
                "DEFER_DBS": True,
                "STORE_DY": True,
            },
            {"num_warps": 4},
        ),
        (
            "flush_K3_Q14",
            _bar_deferred_db_flush_kernel,
            flush_sig,
            {
                "HAS_GBS": True,
                "SKIP_SLOT0": True,
                "EVEN_H": True,
                "ALIGNED_H8": True,
                "H": 2304,
                "BLOCK_H": 256,
                "K_STATIC": 3,
                "Q_TOT": 14,
            },
            {"num_warps": 2},
        ),
    ]
    div16_keys = {
        "stride_bs_n",
        "stride_bs_k",
        "stride_ps_n",
        "stride_eb_n",
        "stride_q_row",
        "stride_wrms_q",
        "stride_dout_n",
        "stride_dout1_n",
        "stride_dout2_n",
        "stride_dout_q",
        "stride_dres_n",
        "stride_dbs_n",
        "stride_dbs_k",
        "stride_deb_n",
        "stride_dps_n",
        "stride_dpb_n",
        "stride_dwp_s",
        "stride_dwp_q",
        "stride_gbs_n",
        "stride_gbs_k",
        "stride_dyo_n",
        "stride_dy_n",
    }
    for name, fn, sig, consts, opts in specs:
        attrs = {
            (idx,): [["tt.divisibility", 16]]
            for idx, (k, v) in enumerate(sig.items())
            if v.startswith("*") or k in div16_keys
        }
        compiled = triton.compile(ASTSource(fn, sig, consts, attrs), target=target, options=opts)
        ptx = compiled.asm["ptx"]
        assert not re.findall(r"(?:rsqrt|sqrt)\.approx", ptx), f"{name} emitted approx rsqrt/sqrt"
        with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
            f.write(compiled.asm["cubin"])
            f.flush()
            res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", f.name], text=True)
            sass = subprocess.check_output(["cuobjdump", "--dump-sass", f.name], text=True)
        assert "STACK:0" in res and "LOCAL:0" in res, f"{name} spilled:\n{res}"
        reg_m = re.search(r"REG:(\d+)", res)
        assert reg_m is not None and int(reg_m.group(1)) <= 160, f"{name} REG>160:\n{res}"
        assert len(re.findall(r"\b(?:STL|LDL)(?:\.\w+)?\b", sass)) == 0, f"{name} emitted STL/LDL"
        assert len(re.findall(r"LDG\.E(?:\.[A-Z0-9]+)*\.128", sass)) > 0, f"{name} zero LDG.E.128"
        if name.startswith("flush_"):
            assert len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.(?:128|64)", sass)) > 0, f"{name} zero STG.E.64/128"
        else:
            assert len(re.findall(r"STG\.E(?:\.[A-Z0-9]+)*\.128", sass)) > 0, f"{name} zero STG.E.128"
        assert len(re.findall(r"\bLDG\.E\.U16\b", sass)) == 0, f"{name} emitted scalar LDG.E.U16"


def _body_bar_deferred_db_parity() -> None:
    import halo.kernels.inkling2_vertical_fuse as vf  # noqa: PLC0415

    prev_small = vf._bar_defer_allow_small
    vf._bar_defer_allow_small = True
    flush_calls = 0
    orig_flush = vf._BarDeferGroup.flush

    def _spy_flush(self, bs):
        nonlocal flush_calls
        flush_calls += 1
        assert torch.all(self.dummy_bs == 0)
        return orig_flush(self, bs)

    vf._BarDeferGroup.flush = _spy_flush
    try:
        torch.manual_seed(17)
        for K, H, has_rms, skip0 in ((2, 64, False, False), (3, 64, True, True), (2, 2304, False, False)):
            B, S = 1, (4 if H == 2304 else 4)
            bs0 = (torch.randn(B, S, K, H) * 0.4).to(torch.bfloat16)
            x0 = (torch.randn(B, S, H) * 0.4).to(torch.bfloat16)
            q1s = [(torch.randn(1, H) * 0.2).to(torch.float32) for _ in range(3)]
            q3 = (torch.randn(3, H) * 0.2).to(torch.float32)
            w_rms = [(torch.randn(1, H) * 0.1 + 1.0).to(torch.bfloat16) if has_rms else None for _ in range(4)]
            w3_rms = (torch.randn(3, H) * 0.1 + 1.0).to(torch.bfloat16) if has_rms else None
            pb = (torch.randn(B, S, H) * 0.2).to(torch.bfloat16)
            g0 = torch.randn(B, S, H)
            g1 = torch.randn(B, S, H)
            g2 = torch.randn(B, S, H)
            gm = torch.randn(B, S, H)

            # Baseline (non-deferred: chain_blocks=False)
            bs_r = bs0.clone().requires_grad_(True)
            x_r = x0.clone().requires_grad_(True)
            q_r, k_r, v_r, pa_r = vf.fused_block_attn_res_rmsnorm(
                bs_r,
                x_r,
                q3,
                rms_weights=w3_rms,
                out_dtype=torch.bfloat16 if has_rms else torch.float32,
                skip_slot0=skip0,
                q_first=True,
                return_tuple=True,
                chain_blocks=False,
                chain_partial=True,
            )
            m_r, res_r = vf.fused_block_attn_res_rmsnorm(
                bs_r,
                pa_r,
                q1s[0],
                partial_b=q_r + pb,
                rms_weights=w_rms[0],
                out_dtype=torch.bfloat16 if has_rms else torch.float32,
                skip_slot0=skip0,
                chain_blocks=False,
                squeeze_q1=True,
            )
            loss_r = (
                (k_r.float() * g1).sum()
                + (v_r.float() * g2).sum()
                + (m_r.float() * gm).sum()
                + (res_r.float() * g0).sum()
            )
            loss_r.backward()

            # Deferred (chain_blocks=True -> 2-call deferred group + extra boundary call in chained group)
            before_flushes = flush_calls
            bs_f = bs0.clone().requires_grad_(True)
            x_f = x0.clone().requires_grad_(True)
            q_f, k_f, v_f, bs1, pa_f = vf.fused_block_attn_res_rmsnorm(
                bs_f,
                x_f,
                q3,
                rms_weights=w3_rms,
                out_dtype=torch.bfloat16 if has_rms else torch.float32,
                skip_slot0=skip0,
                q_first=True,
                return_tuple=True,
                chain_blocks=True,
                chain_partial=True,
            )
            m_f, res_f, _ = vf.fused_block_attn_res_rmsnorm(
                bs1,
                pa_f,
                q1s[0],
                partial_b=q_f + pb,
                rms_weights=w_rms[0],
                out_dtype=torch.bfloat16 if has_rms else torch.float32,
                skip_slot0=skip0,
                chain_blocks=True,
                squeeze_q1=True,
            )
            loss_f = (
                (k_f.float() * g1).sum()
                + (v_f.float() * g2).sum()
                + (m_f.float() * gm).sum()
                + (res_f.float() * g0).sum()
            )
            loss_f.backward()
            assert flush_calls == before_flushes + 1, (
                f"Expected deferred flush to fire once for K={K}, H={H}, got {flush_calls - before_flushes}"
            )

            assert torch.equal(m_f, m_r)
            if skip0:
                assert bs_f.grad[..., 0, :].abs().max().item() == 0.0
            assert _cosine_sim(bs_f.grad, bs_r.grad) > 0.9999, f"bs grad cos={_cosine_sim(bs_f.grad, bs_r.grad)}"
            assert _cosine_sim(x_f.grad, x_r.grad) > 0.99999, f"x grad cos={_cosine_sim(x_f.grad, x_r.grad)}"
    finally:
        vf._BarDeferGroup.flush = orig_flush
        vf._bar_defer_allow_small = prev_small
        vf.clear_bar_defer_pending()


def test_bar_deferred_db_parity():
    """Verify TRITON_INTERPRET=1 exact parity for deferred BAR dB accumulation across K, Q, RMSNorm, and H=2304."""
    _run_in_interpreter("_body_bar_deferred_db_parity")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
