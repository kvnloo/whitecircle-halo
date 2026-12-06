"""CPU unit tests for COAT-style FP8/NVFP4 saved-activation compression and StepMemoryProbe integration."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
import weakref

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextModel

from halo.callbacks.gradient_checkpointing_plan import MemoryReader, StepMemoryProbe
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.sm120_nvfp4_grouped_mm import _is_boundary_exact_bank, register_frozen_banks_order
from halo.models import activation_compression as ac
from halo.models.activation_compression import (
    ActivationCompressionConfig,
    activation_compression_context_from_config,
    collect_static_storage_ptrs,
    pack_flat_tensor,
    register_static_tensor,
    resolve_compression_mode,
    unpack_flat_tensor,
)
from halo.models.families.inkling2 import (
    _compacted_chunked_softcap_ce,
    _CompactedChunkedSoftcapCE,
    _prepare_compacted_targets,
    apply_inkling2_patches,
)
from halo.models.gradient_checkpointing import apply_op_sac_to_layers, enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    apply_checkpointing_mask,
    plan_layers,
    predict_peak_for_mask,
    resolve_layer_mask,
)
from halo.models.introspection.loops import layer_passes
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _try_fast_single_rank_flush


class _LiveBytes(TorchDispatchMode):
    """Exact live bytes ledger (CPU stand-in for torch.cuda.memory_allocated)."""

    def __init__(self):
        super().__init__()
        self.live: dict[int, int] = {}
        self.cur = 0
        self.peak = 0

    def _add(self, t):
        if isinstance(t, torch.Tensor):
            storage = t.untyped_storage()
            key = storage.data_ptr()
            if key not in self.live and storage.nbytes():
                self.live[key] = storage.nbytes()
                self.cur += storage.nbytes()
                self.peak = max(self.peak, self.cur)
                weakref.finalize(storage, self._free, key)

    def _free(self, key: int):
        self.cur -= self.live.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        tree_map(self._add, out)
        return out

    def reset_peak(self):
        self.peak = self.cur


def _reader(tracker: _LiveBytes) -> MemoryReader:
    return MemoryReader(lambda: tracker.cur, lambda: tracker.peak, lambda: tracker.peak, tracker.reset_peak, lambda: 0)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def test_mode_gating_zero_overhead_on_short_sequences(monkeypatch):
    monkeypatch.delenv("HALO_ACT_COMPRESS", raising=False)
    monkeypatch.delenv("HALO_ACT_COMPRESS_MODE", raising=False)
    monkeypatch.delenv("HALO_ACT_COMPRESS_MIN_TOKENS", raising=False)
    monkeypatch.delenv("HALO_ACT_COMPRESS_NVFP4_MIN_TOKENS", raising=False)

    assert resolve_compression_mode(1024) is None
    assert resolve_compression_mode(2048) is None
    assert resolve_compression_mode(4096) is None
    assert resolve_compression_mode(6144) == "fp8"
    assert resolve_compression_mode(8192) == "fp8"

    monkeypatch.setenv("HALO_ACT_COMPRESS_MODE", "auto")
    assert resolve_compression_mode(2048) is None
    assert resolve_compression_mode(4096) is None
    assert resolve_compression_mode(6144) == "fp8"
    assert resolve_compression_mode(8192) == "fp8"
    assert resolve_compression_mode(10240) == "nvfp4"
    assert resolve_compression_mode(16384) == "nvfp4"

    monkeypatch.setenv("HALO_ACT_COMPRESS", "0")
    assert resolve_compression_mode(8192) is None


@pytest.mark.parametrize("mode", ["fp8", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("numel", [131, 4096, 4103])
def test_pack_unpack_roundtrip_edge_cases(mode: str, dtype: torch.dtype, numel: int):
    torch.manual_seed(0)
    x = torch.randn(numel, dtype=dtype)
    # Inject a heavy-tail outlier and an all-zero block
    x[0] = 50.0
    if numel > 256:
        x[128:256] = 0.0
    q, scales = pack_flat_tensor(x, mode=mode, fp8_group_size=128)
    y = unpack_flat_tensor(q, scales, numel, dtype, mode=mode, fp8_group_size=128)

    assert y.shape == x.shape and y.dtype == dtype
    assert torch.isfinite(y).all()
    if numel > 256:
        assert torch.all(y[128:256] == 0.0)
    cos = _cosine(x, y)
    assert cos > (0.999 if mode == "fp8" else 0.99), (mode, dtype, numel, cos)

    raw_bytes = numel * x.element_size()
    comp_bytes = q.numel() * q.element_size() + scales.numel() * scales.element_size()
    if numel >= 4096:
        ratio = raw_bytes / comp_bytes
        if mode == "fp8":
            assert ratio >= (1.85 if dtype == torch.bfloat16 else 3.7)
        else:
            assert ratio >= (3.1 if dtype == torch.bfloat16 else 6.2)

    # All-zero and tiny subnormal tensors produce exact zeros / finite values without NaN.
    for special in (torch.zeros(256, dtype=dtype), torch.full((256,), 1e-20, dtype=dtype)):
        qs, ss = pack_flat_tensor(special, mode=mode, fp8_group_size=128)
        ys = unpack_flat_tensor(qs, ss, 256, dtype, mode=mode, fp8_group_size=128)
        assert torch.isfinite(ys).all()


@pytest.mark.parametrize("mode", ["fp8", "nvfp4"])
def test_triton_interpret_matches_cpu_reference(mode: str):
    """Run the actual Triton kernels under TRITON_INTERPRET=1 (set before importing triton) and verify parity."""
    code = f"""
import sys
sys.path.insert(0, {os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))!r})
import torch
from halo.models.activation_compression import (
    _pack_fp8_cpu, _unpack_fp8_cpu, _pack_nvfp4_cpu, _unpack_nvfp4_cpu,
    pack_flat_tensor, unpack_flat_tensor,
)
torch.manual_seed(42)
mode = {mode!r}
for numel, dtype in ((531, torch.bfloat16), (4096, torch.bfloat16), (4096, torch.float32)):
    x = torch.randn(numel, dtype=dtype)
    x[17] = -33.5
    x[128:256] = 0.0
    q_tri, s_tri = pack_flat_tensor(x, mode=mode, fp8_group_size=128)
    y_tri = unpack_flat_tensor(q_tri, s_tri, x.numel(), x.dtype, mode=mode, fp8_group_size=128)
    if mode == "fp8":
        q_ref, s_ref = _pack_fp8_cpu(x, 128)
        y_ref = _unpack_fp8_cpu(q_ref, s_ref, x.numel(), 128, x.dtype)
        assert torch.allclose(s_tri.float(), s_ref.float(), rtol=1e-5, atol=1e-7)
    else:
        q_ref, s_ref = _pack_nvfp4_cpu(x)
        y_ref = _unpack_nvfp4_cpu(q_ref, s_ref, x.numel(), x.dtype)
        assert torch.allclose(s_tri.float(), s_ref.float(), rtol=2e-2, atol=1e-5)
    assert y_tri.dtype == dtype
    assert torch.all(y_tri[128:256] == 0.0)
    cos = torch.nn.functional.cosine_similarity(y_tri.float(), y_ref.float(), dim=0).item()
    assert cos > 0.998, (numel, dtype, cos)
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_stride_preservation_dedup_versioning_and_skips():
    torch.manual_seed(1)
    lin = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
    buf = torch.randn(128, 128, dtype=torch.bfloat16)
    lin.register_buffer("frozen_buf", buf)
    lazy_w = torch.randn(128, 128, dtype=torch.bfloat16)
    register_static_tensor(lazy_w)

    cfg = ActivationCompressionConfig(
        mode="fp8",
        fp8_group_size=128,
        min_bytes_bf16=1024,
        min_bytes_fp32=2048,
        compress_fp32=True,
        skip_ptrs=collect_static_storage_ptrs(lin),
        allow_cpu=True,
    )

    # Check channel-last stride preservation (causal_conv1d contract: stride(1) == 1) and view dedup.
    observed_strides = []

    class _CheckStrideFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, y_view, w, b, lw):
            ctx.save_for_backward(x, y_view, w, b, lw)
            return x.sum() + y_view.sum()

        @staticmethod
        def backward(ctx, grad_out):
            x_u, y_u, w_u, b_u, lw_u = ctx.saved_tensors
            observed_strides.append(
                (
                    tuple(x_u.stride()),
                    tuple(y_u.stride()),
                    w_u.data_ptr() == lin.weight.data_ptr(),
                    b_u.data_ptr() == buf.data_ptr(),
                    lw_u.data_ptr() == lazy_w.data_ptr(),
                )
            )
            return torch.ones_like(x_u), torch.ones_like(y_u), None, None, None

    x = torch.randn(2, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    y_cl = x.transpose(1, 2)  # [2, 128, 64] with stride(1) == 1!
    assert y_cl.stride(1) == 1 and not y_cl.is_contiguous()

    with activation_compression_context_from_config(cfg):
        out = _CheckStrideFn.apply(x, y_cl, lin.weight, lin.frozen_buf, lazy_w)
    out.backward()

    x_st, y_st, w_same, b_same, lw_same = observed_strides[0]
    assert x_st == tuple(x.stride())
    assert y_st == tuple(y_cl.stride())  # Exact channel-last stride preserved!
    assert w_same and b_same and lw_same  # Parameters, buffers, and registered lazy weights skipped!

    # Verify in-place mutation invalidates dedup cache via _version.
    seen_vals = []

    class _SaveTwiceFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            ctx.save_for_backward(t)
            return t * 1.0

        @staticmethod
        def backward(ctx, g):
            (t_u,) = ctx.saved_tensors
            seen_vals.append(t_u.mean().item())
            return g

    t = torch.ones(32, 128, dtype=torch.bfloat16)
    with activation_compression_context_from_config(cfg):
        t_in = t.detach().clone().requires_grad_(True)
        a = _SaveTwiceFn.apply(t_in)
        with torch.no_grad():
            t_in.mul_(3.0)
        b = _SaveTwiceFn.apply(t_in)
    (a.sum() + b.sum()).backward()
    # Backward runs in reverse order: b (3.0) then a (1.0).
    assert abs(seen_vals[0] - 3.0) < 0.05 and abs(seen_vals[1] - 1.0) < 0.05, seen_vals


def _tiny_inkling2_loop():
    apply_inkling2_patches()
    cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        d_rel=8,
        rel_extent=64,
        swa_head_dim=32,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        sliding_window_size=32,
        local_layer_ids=[0, 1, 2, 4],
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=2,
        attn_res_normalize_values=True,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=0,
        intermediate_size=64,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=2.0,
        use_gate_bias=True,
        loop_config={"core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 16, "is_varloop": False},
        _attn_implementation="eager",
    )
    torch.manual_seed(7)
    model = Inkling2LoopTextModel(cfg).to(torch.bfloat16).train()
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.layers:
        layer.self_attn.q_proj.linear.weight.requires_grad_(True)
        layer.self_attn.o_proj.linear.weight.requires_grad_(True)
    return model


@pytest.mark.parametrize("mode", ["fp8", "nvfp4"])
def test_inkling2_loop_step_memory_probe_and_gradient_parity(mode: str):
    model = _tiny_inkling2_loop()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()

    torch.manual_seed(123)
    input_ids = torch.randint(0, 256, (1, 64))
    pos = torch.arange(64).unsqueeze(0)
    lm_head = torch.randn(256, 128, dtype=torch.bfloat16) * 0.02
    targets = torch.randint(0, 256, (64,))

    def _ce_loss(out: torch.Tensor) -> torch.Tensor:
        logits = torch.nn.functional.linear(out.to(torch.bfloat16).reshape(-1, 128), lm_head).float()
        return torch.nn.functional.cross_entropy(logits, targets)

    def _run_probe(cfg: ActivationCompressionConfig | None):
        tracker = _LiveBytes()
        probe = StepMemoryProbe(model, _reader(tracker))
        model.zero_grad(set_to_none=True)
        with tracker:
            with activation_compression_context_from_config(cfg):
                out = model(input_ids=input_ids, position_ids=pos, use_cache=False).last_hidden_state
            loss = _ce_loss(out)
            loss.backward()
            probe.mark_backward_end()
        reading = probe.close()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return reading, loss.item(), grads

    raw_reading, raw_loss, raw_grads = _run_probe(None)
    comp_cfg = ActivationCompressionConfig(
        mode=mode,
        fp8_group_size=128,
        min_bytes_bf16=4096,
        min_bytes_fp32=4096,
        compress_fp32=True,
        skip_ptrs=collect_static_storage_ptrs(model),
        allow_cpu=True,
    )
    comp_reading, comp_loss, comp_grads = _run_probe(comp_cfg)

    # 1. The first forward's loss is bit-exact (zero drift).
    assert comp_loss == raw_loss

    # 2. StepMemoryProbe MUST measure substantially reduced compressed activation bytes!
    raw_total = sum(raw_reading.per_layer_recompute_bytes)
    comp_total = sum(comp_reading.per_layer_recompute_bytes)
    reduction = raw_total / max(comp_total, 1)
    assert reduction >= (2.0 if mode == "fp8" else 3.0), (mode, raw_total, comp_total, reduction)

    # 3. For a budget between compressed and uncompressed 0-ckpt peaks, resolve_layer_mask drops to 0/N ckpt!
    passes = layer_passes(model.config)
    n_layers = len(plan_layers(model))
    all_off = (False,) * n_layers
    raw_0ckpt = predict_peak_for_mask(raw_reading, all_off, passes_per_layer=passes)
    comp_0ckpt = predict_peak_for_mask(comp_reading, all_off, passes_per_layer=passes)
    assert comp_0ckpt < raw_0ckpt

    mid_budget = (raw_0ckpt + comp_0ckpt) // 2
    raw_mask, _ = resolve_layer_mask(raw_reading, n_layers, mid_budget, passes_per_layer=passes)
    comp_mask, _ = resolve_layer_mask(comp_reading, n_layers, mid_budget, passes_per_layer=passes)
    assert any(raw_mask), "Uncompressed should require partial checkpointing at mid_budget"
    assert not any(comp_mask), "Compressed should drop straight to 0/N checkpointing at mid_budget!"

    # 4. Verify uncheckpointed backward with compression matches uncompressed gradients tightly.
    apply_checkpointing_mask(model, all_off)
    model.zero_grad(set_to_none=True)
    with activation_compression_context_from_config(comp_cfg):
        out_unckpt = model(input_ids=input_ids, position_ids=pos, use_cache=False).last_hidden_state
    loss_unckpt = _ce_loss(out_unckpt)
    loss_unckpt.backward()
    assert loss_unckpt.item() == raw_loss

    coses_recomp = [_cosine(ref_g, comp_grads[name]) for name, ref_g in raw_grads.items()]
    coses_unckpt = [_cosine(ref_g, dict(model.named_parameters())[name].grad) for name, ref_g in raw_grads.items()]
    min_thresh = 0.99 if mode == "fp8" else 0.85
    mean_thresh = 0.997 if mode == "fp8" else 0.95
    assert min(coses_recomp) > min_thresh and sum(coses_recomp) / len(coses_recomp) > mean_thresh, (mode, coses_recomp)
    assert min(coses_unckpt) > min_thresh and sum(coses_unckpt) / len(coses_unckpt) > mean_thresh, (mode, coses_unckpt)


def test_inkling2_loop_multistep_loss_close_to_uncompressed():
    """Multi-step AdamW loss under COAT FP8 compression stays within 0.05% of the uncompressed run."""
    model_ref = _tiny_inkling2_loop()
    model_fp8 = copy.deepcopy(model_ref)
    torch.manual_seed(99)
    lm_head = torch.randn(256, 128, dtype=torch.bfloat16) * 0.02
    batches = [(torch.randint(0, 256, (1, 64)), torch.randint(0, 256, (64,))) for _ in range(5)]
    pos = torch.arange(64).unsqueeze(0)

    def _train(model, use_fp8: bool):
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        cfg = (
            ActivationCompressionConfig(
                mode="fp8",
                fp8_group_size=128,
                min_bytes_bf16=4096,
                min_bytes_fp32=4096,
                compress_fp32=True,
                skip_ptrs=collect_static_storage_ptrs(model),
                allow_cpu=True,
            )
            if use_fp8
            else None
        )
        losses = []
        for ids, tgt in batches:
            opt.zero_grad(set_to_none=True)
            with activation_compression_context_from_config(cfg):
                out = model(input_ids=ids, position_ids=pos, use_cache=False).last_hidden_state
            loss = torch.nn.functional.cross_entropy(
                torch.nn.functional.linear(out.to(torch.bfloat16).reshape(-1, 128), lm_head).float(), tgt
            )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return losses

    l_ref = _train(model_ref, False)
    l_fp8 = _train(model_fp8, True)
    assert l_fp8[0] == l_ref[0]  # first-step loss is bit-exact
    rel_mean_diff = abs(sum(l_fp8) - sum(l_ref)) / sum(l_ref)
    assert rel_mean_diff < 5e-4, (rel_mean_diff, l_ref, l_fp8)


def test_non_reentrant_op_sac_with_activation_compression():
    model = _tiny_inkling2_loop()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    assert apply_op_sac_to_layers(plan_layers(model)) == len(plan_layers(model))

    cfg = ActivationCompressionConfig(
        mode="fp8",
        fp8_group_size=64,
        min_bytes_bf16=4096,
        min_bytes_fp32=4096,
        compress_fp32=True,
        skip_ptrs=collect_static_storage_ptrs(model),
        allow_cpu=True,
    )
    input_ids = torch.randint(0, 256, (1, 32))
    pos = torch.arange(32).unsqueeze(0)
    with activation_compression_context_from_config(cfg):
        out = model(input_ids=input_ids, position_ids=pos, use_cache=False).last_hidden_state
    out.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_precomputed_compacted_ce_parity_and_fallbacks():
    """Verify pre-model target compaction is bit-exact vs inline compaction across standard, shift, empty, and VLM shapes."""
    torch.manual_seed(11)
    lm_head = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    hidden = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, 64, (2, 16))
    labels[:, :5] = -100  # masked prompt prefix

    pre = _prepare_compacted_targets(labels, None, device=hidden.device, ignore_index=-100, num_items_in_batch=None)
    assert pre is not None and pre[2] == int((labels[:, 1:] != -100).sum().item())

    h_ref = hidden.detach().clone().requires_grad_(True)
    loss_ref, acc_ref = _compacted_chunked_softcap_ce(h_ref, lm_head, labels, softcap=30.0, return_token_accuracy=True)
    loss_ref.backward()

    h_pre = hidden.detach().clone().requires_grad_(True)
    loss_pre, acc_pre = _compacted_chunked_softcap_ce(
        h_pre, lm_head, labels, softcap=30.0, return_token_accuracy=True, precomputed_targets=pre
    )
    loss_pre.backward()

    assert torch.equal(loss_pre, loss_ref)
    assert torch.equal(acc_pre, acc_ref)
    assert torch.equal(h_pre.grad, h_ref.grad)

    # All-ignored labels edge case
    all_ign = torch.full_like(labels, -100)
    pre_empty = _prepare_compacted_targets(
        all_ign, None, device=hidden.device, ignore_index=-100, num_items_in_batch=None
    )
    loss_e, acc_e = _compacted_chunked_softcap_ce(
        hidden.detach().clone().requires_grad_(True),
        lm_head,
        all_ign,
        softcap=30.0,
        return_token_accuracy=True,
        precomputed_targets=pre_empty,
    )
    assert loss_e.item() == 0.0 and acc_e.item() == 0.0

    # Multimodal shape-mismatch fallback (hidden_states longer than labels -> falls back cleanly!)
    vlm_hidden = torch.randn(2, 20, 32, dtype=torch.bfloat16, requires_grad=True)
    loss_vlm, _ = _compacted_chunked_softcap_ce(
        vlm_hidden, lm_head, labels, softcap=30.0, return_token_accuracy=False, precomputed_targets=pre
    )
    assert torch.isfinite(loss_vlm)


def test_fast_single_rank_flush_parity():
    """Verify _try_fast_single_rank_flush matches WorldMetrics.flush() bit-for-bit on depth-1 single-rank metrics."""
    m_fast, m_ref = WorldMetrics(), WorldMetrics()
    for m in (m_fast, m_ref):
        m.fraction("mean_token_accuracy", torch.tensor(0.75) * 400, 400)
        m.sum("attended_tokens", torch.tensor(1024))
        m.fraction("aux_loss", torch.tensor(0.125), 1)
    fast_out = _try_fast_single_rank_flush(m_fast)
    ref_out = m_ref.flush()
    assert fast_out == ref_out
    assert not m_fast  # cleared after flush

    # Multi-microbatch (depth > 1) falls back cleanly to None (so WorldMetrics.flush handles Neumaier folding).
    m_multi = WorldMetrics()
    m_multi.sum("attended_tokens", 1024)
    m_multi.sum("attended_tokens", 1024)
    assert _try_fast_single_rank_flush(m_multi) is None


def test_torch_compile_inductor_sliced_view_stride_preserved():
    """Regression test for #150: regional torch.compile Inductor assert_size_stride on sliced views like
    ``messages[..., 3, :]`` (shape (B, S, H), stride (S*4H, 4H, 1)) must pass with exact stride preservation."""
    torch.manual_seed(5)

    def _mlp_gate_like(h: torch.Tensor, msg_slice: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        mf = msg_slice.float()
        gate = torch.tanh(torch.nn.functional.linear(hf, w.float()))
        return (1.0 - gate) * hf + gate * mf

    compiled_fn = torch.compile(_mlp_gate_like, backend="inductor", fullgraph=True, dynamic=False)

    B, S, H = 2, 32, 64
    h = torch.randn(B, S, H, dtype=torch.bfloat16, requires_grad=True)
    messages = torch.randn(B, S, 4, H, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(H, H, dtype=torch.bfloat16)

    # Exact non-contiguous slice matching Inkling2Loop's `messages[..., 3, :]` (stride = (S*4H, 4H, 1))!
    msg_slice = messages[..., 3, :]
    assert not msg_slice.is_contiguous()
    assert tuple(msg_slice.stride()) == (S * 4 * H, 4 * H, 1)

    cfg = ActivationCompressionConfig(
        mode="fp8",
        fp8_group_size=64,
        min_bytes_bf16=1024,
        min_bytes_fp32=1024,
        compress_fp32=True,
        skip_ptrs=frozenset({w.untyped_storage().data_ptr()}),
        allow_cpu=True,
    )

    with activation_compression_context_from_config(cfg):
        out = compiled_fn(h, msg_slice, w)
    out.square().mean().backward()

    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert messages.grad is not None and torch.isfinite(messages.grad).all()
    # Slices 0..2 had zero gradient, slice 3 received non-zero gradient.
    assert torch.all(messages.grad[..., :3, :] == 0)
    assert messages.grad[..., 3, :].abs().sum().item() > 0


def test_compacted_ce_grad_enabled_flag_and_causal_lm_grad_norm():
    """Regression test for #164: grad_enabled passed outside autograd.Function.forward gives non-zero grad_norm in
    training while avoiding grad allocations under torch.no_grad()."""
    # Direct check on _CompactedChunkedSoftcapCE forward signature & grad_enabled behavior
    assert _CompactedChunkedSoftcapCE.forward.__code__.co_argcount == 10  # ctx + 9 args

    apply_inkling2_patches()
    cfg = _tiny_inkling2_loop().config
    torch.manual_seed(17)
    lm = Inkling2LoopForCausalLM(cfg).to(torch.bfloat16).train()
    for p in lm.parameters():
        p.requires_grad_(False)
    for layer in lm.model.layers:
        layer.self_attn.q_proj.linear.weight.requires_grad_(True)

    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    labels = ids.clone()
    labels[:, :4] = -100
    out = lm(input_ids=ids, labels=labels, skip_logits=True, return_token_accuracy=True, use_cache=False)
    assert out.logits is None and torch.isfinite(out.loss)
    out.loss.backward()
    grad_norm_sq = sum(p.grad.float().square().sum().item() for p in lm.parameters() if p.grad is not None)
    assert grad_norm_sq > 0.0

    # Under no_grad(), eval runs cleanly with skip_logits=True and produces no gradients.
    lm.zero_grad(set_to_none=True)
    lm.eval()
    with torch.no_grad():
        out_eval = lm(input_ids=ids, labels=labels, skip_logits=True, return_token_accuracy=True, use_cache=False)
    assert torch.isfinite(out_eval.loss) and all(p.grad is None for p in lm.parameters())


def test_same_layer_base_view_unpack_dedup_and_distant_no_hold(monkeypatch):
    """Adjacent views of one shared base unpack ONCE (eliminating redundant full-base unpacks), release their cache
    after the last view, stay safe under retain_graph=True, and never hold buffers across distant layers."""
    pack_calls = 0
    unpack_calls = 0
    orig_pack = ac.pack_flat_tensor
    orig_unpack = ac.unpack_flat_tensor

    def _counting_pack(*args, **kwargs):
        nonlocal pack_calls
        pack_calls += 1
        return orig_pack(*args, **kwargs)

    def _counting_unpack(*args, **kwargs):
        nonlocal unpack_calls
        unpack_calls += 1
        return orig_unpack(*args, **kwargs)

    monkeypatch.setattr(ac, "pack_flat_tensor", _counting_pack)
    monkeypatch.setattr(ac, "unpack_flat_tensor", _counting_unpack)

    class _SaveFourViews(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            v0, v1, v2, v3 = x[:, :, 0, :], x[:, :, 1, :], x[:, :, 2, :], x[:, :, 3, :]
            ctx.save_for_backward(v0, v1, v2, v3)
            return (v0 + v1 + v2 + v3).sum()

        @staticmethod
        def backward(ctx, grad_out):
            v0, v1, v2, v3 = ctx.saved_tensors
            # Exact non-contiguous strides preserved on all 4 views.
            for v in (v0, v1, v2, v3):
                assert v.stride() == (64 * 4 * 32, 4 * 32, 1)
            return torch.stack((v0, v1, v2, v3), dim=2) * grad_out

    cfg = ActivationCompressionConfig(
        mode="fp8",
        fp8_group_size=128,
        min_bytes_bf16=1024,
        min_bytes_fp32=1024,
        compress_fp32=True,
        skip_ptrs=frozenset(),
        allow_cpu=True,
    )
    torch.manual_seed(9)
    x = torch.randn(1, 64, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    with activation_compression_context_from_config(cfg):
        loss = _SaveFourViews.apply(x)
    assert pack_calls == 1
    loss.backward(retain_graph=True)
    assert unpack_calls == 1
    # Second backward under retain_graph=True still succeeds cleanly.
    loss.backward()
    assert unpack_calls == 2
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Distant reuse (> _MAX_UNPACK_REUSE_SPAN saves apart) must NOT hold cached_flat across layers.
    class _SaveOne(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            ctx.save_for_backward(t)
            return t.sum()

        @staticmethod
        def backward(ctx, g):
            (t,) = ctx.saved_tensors
            return t * g

    pack_calls = 0
    unpack_calls = 0
    shared = torch.randn(1, 64, 32, dtype=torch.bfloat16, requires_grad=True)
    fillers = [torch.randn(1, 64, 32, dtype=torch.bfloat16, requires_grad=True) for _ in range(40)]
    with activation_compression_context_from_config(cfg):
        acc = _SaveOne.apply(shared)
        for f in fillers:
            acc = acc + _SaveOne.apply(f)
        acc = acc + _SaveOne.apply(shared)
    assert pack_calls == 41  # 1 shared + 40 fillers
    acc.backward()
    assert unpack_calls == 42  # shared unpacked twice (never held across 40 saves!)


def test_frozen_bank_boundary_registration(monkeypatch):
    """Default HALO_NVFP4_EXACT_BOUNDARY_LAYERS=0 disables boundary W4A16; =1 protects only L0 and L(N-1)."""
    monkeypatch.delenv("HALO_NVFP4_EXACT_BOUNDARY_LAYERS", raising=False)
    banks = [
        FrozenExpertBank(
            "nvfp4",
            torch.zeros((4, 64, 32), dtype=torch.uint8),
            torch.ones((4, 64, 4), dtype=torch.uint8),
            torch.ones((4,), dtype=torch.float32),
        )
        for _ in range(20)
    ]
    register_frozen_banks_order(banks)
    assert not any(_is_boundary_exact_bank(b.data) for b in banks)

    monkeypatch.setenv("HALO_NVFP4_EXACT_BOUNDARY_LAYERS", "1")
    flags = [_is_boundary_exact_bank(b.data) for b in banks]
    assert flags[0] is True
    assert flags[19] is True
    assert not any(flags[1:19])


def test_chunk_aligned_all_messages_dedup_and_fp32_only_mode(monkeypatch):
    """Layer-major [L, B, S, 4, H] hoisted messages pack ONCE per layer (releasing the 12x base) and unpack ONCE,
    while HALO_ACT_COMPRESS_BF16=0 leaves BF16 tensors bit-exact and compresses only FP32."""
    pack_calls = 0
    unpack_calls = 0
    orig_pack = ac.pack_flat_tensor
    orig_unpack = ac.unpack_flat_tensor

    def _counting_pack(*args, **kwargs):
        nonlocal pack_calls
        pack_calls += 1
        return orig_pack(*args, **kwargs)

    def _counting_unpack(*args, **kwargs):
        nonlocal unpack_calls
        unpack_calls += 1
        return orig_unpack(*args, **kwargs)

    monkeypatch.setattr(ac, "pack_flat_tensor", _counting_pack)
    monkeypatch.setattr(ac, "unpack_flat_tensor", _counting_unpack)

    class _UseLayerMsgs(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qkv_m, mlp_m):
            ctx.save_for_backward(qkv_m, mlp_m)
            return (qkv_m.sum(dim=-2) + mlp_m).sum()

        @staticmethod
        def backward(ctx, g):
            qkv_m, mlp_m = ctx.saved_tensors
            assert qkv_m.stride() == (64 * 4 * 32, 4 * 32, 32, 1)
            assert mlp_m.stride() == (64 * 4 * 32, 4 * 32, 1)
            return qkv_m * g, mlp_m * g

    cfg = ActivationCompressionConfig(
        mode="fp8",
        fp8_group_size=128,
        min_bytes_bf16=1024,
        min_bytes_fp32=1024,
        compress_fp32=True,
        skip_ptrs=frozenset(),
        allow_cpu=True,
        compress_bf16=False,
    )
    torch.manual_seed(3)
    # 12 layers x [1, 64, 4, 32] FP32 (12x larger base than each layer's chunk -> old >4x rule skipped it!)
    all_msgs = torch.randn(12, 1, 64, 4, 32, dtype=torch.float32, requires_grad=True)
    bf16_act = torch.randn(1, 64, 32, dtype=torch.bfloat16, requires_grad=True)
    slots = list(all_msgs.unbind(0))
    with activation_compression_context_from_config(cfg):
        loss = torch.zeros((), dtype=torch.float32)
        for slot in slots:
            loss = loss + _UseLayerMsgs.apply(slot[..., :3, :], slot[..., 3, :])
        # BF16 op must stay uncompressed because compress_bf16=False
        loss = loss + (bf16_act * bf16_act).float().sum()
    assert pack_calls == 12  # 1 packed chunk per layer (deduped across qkv_m & mlp_m), 0 for bf16_act!
    loss.backward()
    assert unpack_calls == 12  # 1 unpack per layer (reused across qkv_m & mlp_m)!
    assert all_msgs.grad is not None and torch.isfinite(all_msgs.grad).all()
    assert bf16_act.grad is not None and torch.allclose(bf16_act.grad, 2.0 * bf16_act)


def test_small_k_batch_mix_layer_major_triton_interpret():
    """Verify _FusedSmallKBatchMixFn(weights, x, group_q=4) matches exact FP32 matmul in fwd+bwd under TRITON_INTERPRET."""
    code = f"""
import sys
sys.path.insert(0, {os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))!r})
import torch
from halo.trainers.cuda_graph_decoder import _FusedSmallKBatchMixFn
torch.manual_seed(7)
N, M, L, G, H = 4, 3, 4, 4, 64
Q = L * G
w = torch.randn(N, M, Q, dtype=torch.float32, requires_grad=True)
x = torch.randn(N, M, H, dtype=torch.float32, requires_grad=True)
w_ref = w.detach().clone().requires_grad_(True)
x_ref = x.detach().clone().requires_grad_(True)
out = _FusedSmallKBatchMixFn.apply(w, x, G)
assert out.shape == (L, N, G, H)
ref = (w_ref.transpose(-1, -2) @ x_ref).view(N, L, G, H).permute(1, 0, 2, 3).contiguous()
assert torch.allclose(out, ref, rtol=1e-4, atol=1e-4), (out - ref).abs().max()
grad = torch.randn_like(out)
out.backward(grad)
ref.backward(grad)
assert torch.allclose(w.grad, w_ref.grad, rtol=1e-4, atol=1e-4), (w.grad - w_ref.grad).abs().max()
assert torch.allclose(x.grad, x_ref.grad, rtol=1e-4, atol=1e-4), (x.grad - x_ref.grad).abs().max()
"""
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
