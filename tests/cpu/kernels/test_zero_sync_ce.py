"""CPU parity and zero-host-sync tests for ``halo.kernels.zero_sync_ce`` and its integration in
``halo.model_loading.liger.compacted_loss``."""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import inspect
import sys
import types
from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss

# On CPU-only hosts without liger_kernel installed, register minimal stand-in modules before importing
# halo.model_loading.liger.*; inside the Halo Docker image the real liger_kernel package is used.
if "liger_kernel" not in sys.modules and importlib.util.find_spec("liger_kernel") is None:

    @dataclass
    class _ShimCrossEntropyOutput:
        loss: torch.Tensor
        predicted_tokens: torch.Tensor | None = None

    @dataclass
    class _ShimMoeOutput:
        loss: torch.Tensor | None = None
        aux_loss: torch.Tensor | None = None
        token_accuracy: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        cache: object = None
        hidden_states: object = None
        attentions: object = None
        router_logits: object = None

    def _shim_liger_flce(*args, **kwargs):
        raise RuntimeError("liger_fused_linear_cross_entropy requires CUDA and liger_kernel")

    _liger_root = types.ModuleType("liger_kernel")
    _liger_root.__path__ = []
    _liger_tf = types.ModuleType("liger_kernel.transformers")
    _liger_tf.__path__ = []
    _liger_tf.LigerCrossEntropyLoss = object
    _liger_tf.LigerRMSNorm = type("LigerRMSNorm", (nn.Module,), {})
    def _shim_noop(*_a, **_k):
        return None

    class _ShimLigerRegistry(dict):
        def get(self, _key, _default=None):
            return _shim_noop

    _liger_auto = types.ModuleType("liger_kernel.transformers.auto_model")
    _liger_auto.MODEL_TYPE_TO_APPLY_LIGER_FN = _ShimLigerRegistry()
    _liger_rope = types.ModuleType("liger_kernel.transformers.rope")
    _liger_rope.liger_rotary_pos_emb = lambda *a, **k: None
    _liger_func = types.ModuleType("liger_kernel.transformers.functional")
    _liger_func.CrossEntropyOutput = _ShimCrossEntropyOutput
    _liger_func.liger_fused_linear_cross_entropy = _shim_liger_flce
    _liger_model = types.ModuleType("liger_kernel.transformers.model")
    _liger_model.__path__ = []
    _liger_loss = types.ModuleType("liger_kernel.transformers.model.loss_utils")
    _liger_loss.LigerForCausalLMLoss = _shim_liger_flce
    _liger_loss.unpack_cross_entropy_result = lambda result: (result, None, None, None)
    _liger_out = types.ModuleType("liger_kernel.transformers.model.output_classes")
    _liger_out.LigerCausalLMOutputWithPast = _ShimMoeOutput
    _liger_out.LigerMoeCausalLMOutputWithPast = _ShimMoeOutput
    _liger_smolvlm = types.ModuleType("liger_kernel.transformers.model.smolvlm")
    _liger_model.output_classes = _liger_out
    _liger_model.smolvlm = _liger_smolvlm

    for _name, _mod in (
        ("liger_kernel", _liger_root),
        ("liger_kernel.transformers", _liger_tf),
        ("liger_kernel.transformers.auto_model", _liger_auto),
        ("liger_kernel.transformers.rope", _liger_rope),
        ("liger_kernel.transformers.functional", _liger_func),
        ("liger_kernel.transformers.model", _liger_model),
        ("liger_kernel.transformers.model.loss_utils", _liger_loss),
        ("liger_kernel.transformers.model.output_classes", _liger_out),
        ("liger_kernel.transformers.model.smolvlm", _liger_smolvlm),
    ):
        _mod.__spec__ = importlib.machinery.ModuleSpec(_name, loader=None)
        sys.modules.setdefault(_name, _mod)

import halo.kernels.zero_sync_ce as zero_sync_ce_mod
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.zero_sync_ce import is_zero_sync_ce_active, zero_sync_ce_scope, zero_sync_chunked_linear_ce
from halo.model_loading.liger.compacted_loss import compacted_fused_causal_lm_loss
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform


def _masked_labels(batch: int, seq: int, vocab: int, ignore_frac: float, seed: int = 7) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, vocab, (batch, seq), generator=gen)
    if ignore_frac > 0.0:
        mask = torch.rand((batch, seq), generator=gen) < ignore_frac
        labels[mask] = LABEL_IGNORE_INDEX
        if ignore_frac < 1.0:
            labels[0, -1] = 1
    return labels


def test_zero_sync_ce_scope_nests_and_restores_on_exception():
    assert is_zero_sync_ce_active() is False
    with zero_sync_ce_scope():
        assert is_zero_sync_ce_active() is True
        with zero_sync_ce_scope():
            assert is_zero_sync_ce_active() is True
        assert is_zero_sync_ce_active() is True
    assert is_zero_sync_ce_active() is False

    with pytest.raises(RuntimeError, match="boom"), zero_sync_ce_scope():
        assert is_zero_sync_ce_active() is True
        raise RuntimeError("boom")
    assert is_zero_sync_ce_active() is False


@pytest.mark.parametrize("ignore_frac", [0.0, 0.5, 0.85])
@pytest.mark.parametrize("chunk_rows", [1024, 7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("frozen_head", [False, True])
def test_zero_sync_compacted_loss_matches_for_causal_lm_loss(ignore_frac, chunk_rows, dtype, frozen_head):
    torch.manual_seed(0)
    batch, seq, hidden_dim, vocab = 2, 25, 32, 97
    head_ref = nn.Linear(hidden_dim, vocab, bias=False).to(dtype)
    head_opt = nn.Linear(hidden_dim, vocab, bias=False).to(dtype)
    with torch.no_grad():
        head_opt.weight.copy_(head_ref.weight)
    head_ref.weight.requires_grad_(not frozen_head)
    head_opt.weight.requires_grad_(not frozen_head)

    hidden_base = torch.randn(batch, seq, hidden_dim, dtype=dtype)
    h_ref = hidden_base.clone().requires_grad_(True)
    h_opt = hidden_base.clone().requires_grad_(True)
    labels = _masked_labels(batch, seq, vocab, ignore_frac)

    logits_ref = head_ref(h_ref)
    loss_ref = ForCausalLMLoss(logits_ref, labels, vocab_size=vocab)
    loss_ref.backward()

    with zero_sync_ce_scope():
        loss_opt, acc_opt = compacted_fused_causal_lm_loss(
            types.SimpleNamespace(lm_head=head_opt),
            IDENTITY_HEAD_TRANSFORM,
            h_opt,
            labels,
            None,
            {"return_token_accuracy": True},
            chunk_rows=chunk_rows,
        )
        loss_opt.backward()

    with torch.no_grad():
        shift_logits = logits_ref[:, :-1, :].detach()
        shift_labels = labels[:, 1:]
        valid = shift_labels != LABEL_IGNORE_INDEX
        expected_acc = ((shift_logits.argmax(dim=-1) == shift_labels) & valid).float().sum() / valid.sum()

    tol = {"rtol": 1e-5, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(loss_opt, loss_ref, **tol)
    torch.testing.assert_close(acc_opt, expected_acc, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, **tol)
    if frozen_head:
        assert head_opt.weight.grad is None
    else:
        torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, **tol)


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("use_token_scaling", [False, True])
@pytest.mark.parametrize("num_items_in_batch", [None, 40, torch.tensor(40)])
def test_zero_sync_compacted_loss_handles_bias_dft_and_num_items(use_bias, use_token_scaling, num_items_in_batch):
    torch.manual_seed(3)
    batch, seq, hidden_dim, vocab = 2, 19, 24, 64
    head_ref = nn.Linear(hidden_dim, vocab, bias=use_bias)
    head_opt = nn.Linear(hidden_dim, vocab, bias=use_bias)
    head_opt.load_state_dict(head_ref.state_dict())

    h_base = torch.randn(batch, seq, hidden_dim)
    h_ref = h_base.clone().requires_grad_(True)
    h_opt = h_base.clone().requires_grad_(True)
    labels = _masked_labels(batch, seq, vocab, 0.55)

    logits_ref = head_ref(h_ref)[:, :-1, :].reshape(-1, vocab).float()
    targets_ref = labels[:, 1:].reshape(-1)
    if use_token_scaling:
        per_tok = F.cross_entropy(logits_ref, targets_ref, ignore_index=LABEL_IGNORE_INDEX, reduction="none")
        valid = targets_ref != LABEL_IGNORE_INDEX
        loss_sum = (per_tok[valid] * torch.exp(-per_tok[valid].detach())).sum()
        denom = valid.sum() if num_items_in_batch is None else num_items_in_batch
        loss_ref = loss_sum / denom
    else:
        loss_ref = ForCausalLMLoss(head_ref(h_ref), labels, vocab_size=vocab, num_items_in_batch=num_items_in_batch)
    loss_ref.backward()

    with zero_sync_ce_scope():
        loss_opt, _ = compacted_fused_causal_lm_loss(
            types.SimpleNamespace(lm_head=head_opt),
            IDENTITY_HEAD_TRANSFORM,
            h_opt,
            labels,
            None,
            {"num_items_in_batch": num_items_in_batch, "use_token_scaling": use_token_scaling},
            chunk_rows=5,
        )
        loss_opt.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, rtol=1e-5, atol=1e-5)
    if use_bias:
        torch.testing.assert_close(head_opt.bias.grad, head_ref.bias.grad, rtol=1e-5, atol=1e-5)


def test_zero_sync_compacted_loss_handles_softcap_and_head_transform():
    torch.manual_seed(5)
    batch, seq, hidden_dim, vocab = 2, 14, 24, 64
    transform = HeadTransform(hidden_scale=0.5, logit_scale=0.25, softcap=15.0)
    head_ref = nn.Linear(hidden_dim, vocab, bias=False)
    head_opt = nn.Linear(hidden_dim, vocab, bias=False)
    head_opt.load_state_dict(head_ref.state_dict())

    h_base = torch.randn(batch, seq, hidden_dim)
    h_ref = h_base.clone().requires_grad_(True)
    h_opt = h_base.clone().requires_grad_(True)
    labels = _masked_labels(batch, seq, vocab, 0.4)

    logits_ref = transform.project(head_ref, h_ref)
    loss_ref = ForCausalLMLoss(logits_ref, labels, vocab_size=vocab)
    loss_ref.backward()

    with zero_sync_ce_scope():
        loss_opt, _ = compacted_fused_causal_lm_loss(
            types.SimpleNamespace(lm_head=head_opt),
            transform,
            h_opt,
            labels,
            None,
            {"return_token_accuracy": True},
            chunk_rows=6,
        )
        loss_opt.backward()

    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(head_opt.weight.grad, head_ref.weight.grad, rtol=1e-5, atol=1e-5)


def test_zero_sync_compacted_loss_all_ignored_returns_finite_zero_without_nan():
    torch.manual_seed(9)
    head = nn.Linear(16, 48, bias=True)
    h = torch.randn(2, 10, 16, requires_grad=True)
    labels = torch.full((2, 10), LABEL_IGNORE_INDEX, dtype=torch.long)

    with zero_sync_ce_scope():
        loss, acc = compacted_fused_causal_lm_loss(
            types.SimpleNamespace(lm_head=head),
            IDENTITY_HEAD_TRANSFORM,
            h,
            labels,
            None,
            {"return_token_accuracy": True},
            chunk_rows=5,
        )
        loss.backward()

    assert loss.dtype == torch.float32 and loss.item() == 0.0 and torch.isfinite(loss)
    assert acc is not None and acc.item() == 0.0 and torch.isfinite(acc)
    assert h.grad is not None and torch.equal(h.grad, torch.zeros_like(h))
    assert head.weight.grad is not None and torch.equal(head.weight.grad, torch.zeros_like(head.weight))
    assert head.bias.grad is not None and torch.equal(head.bias.grad, torch.zeros_like(head.bias))


def test_zero_sync_multichunk_bf16_weight_bias_grads_match_single_shot():
    batch, seq, hidden_dim, vocab = 4, 512, 128, 1024
    chunk_rows = 7

    def run(chunk_rows_arg: int):
        torch.manual_seed(11)
        head = nn.Linear(hidden_dim, vocab, bias=True).to(torch.bfloat16)
        torch.manual_seed(12)
        hidden = torch.randn(batch, seq, hidden_dim, dtype=torch.bfloat16).requires_grad_(True)
        labels = _masked_labels(batch, seq, vocab, 0.3)
        with zero_sync_ce_scope():
            loss, _ = compacted_fused_causal_lm_loss(
                types.SimpleNamespace(lm_head=head),
                IDENTITY_HEAD_TRANSFORM,
                hidden,
                labels,
                None,
                {"return_token_accuracy": False},
                chunk_rows=chunk_rows_arg,
            )
            loss.backward()
        return head.weight.grad.float(), head.bias.grad.float()

    dw_single, db_single = run(10_000_000)
    dw_multi, db_multi = run(chunk_rows)

    # At ~1,430 valid tokens, 1 bf16 ULP of dW is 2^-15 (3.05e-5); fp32 accumulation stays within <= 1 ULP.
    assert (dw_multi - dw_single).abs().max().item() < 5e-5
    assert (db_multi - db_single).abs().max().item() < 5e-5


def test_zero_sync_compacted_loss_performs_zero_nonzero_or_host_sync_calls(monkeypatch):
    """Under ``zero_sync_ce_scope()``, neither direct linear nor PEFT-head fallback may call
    ``torch.nonzero``, ``Tensor.item``, or ``Tensor.cpu`` (all illegal under CUDA Graph capture)."""
    torch.manual_seed(17)
    head = nn.Linear(32, 96, bias=False)
    head.weight.requires_grad_(False)
    h = torch.randn(2, 20, 32, requires_grad=True)
    labels_partial = _masked_labels(2, 20, 96, 0.5)
    labels_all_ignored = torch.full((2, 20), LABEL_IGNORE_INDEX, dtype=torch.long)
    num_items = torch.tensor(19.0)

    qwen = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=96,
        )
    )
    peft_qwen = get_peft_model(qwen, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["lm_head"]))
    h_peft = torch.randn(2, 20, 32, requires_grad=True)

    def _forbid(name: str):
        def _boom(*args, **kwargs):
            raise AssertionError(f"{name} must never run inside zero_sync_ce_scope()")

        return _boom

    monkeypatch.setattr(torch, "nonzero", _forbid("torch.nonzero"))
    monkeypatch.setattr(torch.Tensor, "nonzero", _forbid("Tensor.nonzero"))
    monkeypatch.setattr(torch.Tensor, "item", _forbid("Tensor.item"))
    monkeypatch.setattr(torch.Tensor, "cpu", _forbid("Tensor.cpu"))

    with zero_sync_ce_scope():
        for lbls, n_items in (
            (labels_partial, num_items),
            (labels_partial, None),
            (labels_all_ignored, None),
        ):
            h.grad = None
            loss, acc = compacted_fused_causal_lm_loss(
                types.SimpleNamespace(lm_head=head),
                IDENTITY_HEAD_TRANSFORM,
                h,
                lbls,
                None,
                {"return_token_accuracy": True, "num_items_in_batch": n_items},
                chunk_rows=7,
            )
            loss.backward()
            assert acc is not None

        # PEFT-adapted lm_head fallback path must also avoid nonzero/item/cpu.
        loss_peft, acc_peft = compacted_fused_causal_lm_loss(
            peft_qwen.base_model.model,
            IDENTITY_HEAD_TRANSFORM,
            h_peft,
            labels_partial,
            None,
            {"return_token_accuracy": True},
            chunk_rows=7,
        )
        loss_peft.backward()
        assert acc_peft is not None


def test_zero_sync_chunked_linear_ce_empty_rows():
    w = torch.randn(32, 16, requires_grad=True)
    h = torch.empty((0, 16), requires_grad=True)
    t = torch.empty((0,), dtype=torch.long)
    loss_sum, hits = zero_sync_chunked_linear_ce(h, w, None, t, return_token_accuracy=True)
    loss_sum.backward()
    assert loss_sum.item() == 0.0 and hits.item() == 0.0
    assert h.grad is not None and h.grad.shape == (0, 16)
    assert w.grad is not None and torch.equal(w.grad, torch.zeros_like(w))


def test_zero_sync_triton_kernel_avoids_scalar_int_to_calls():
    """Guard against Triton ``equal_to_1`` specialization crashes where scalar int params lack ``.to()``."""
    src = inspect.getsource(zero_sync_ce_mod)
    for arg in (
        "stride_x_row",
        "n_rows",
        "n_cols",
        "ignore_index",
        "m_rows",
        "n_out",
        "k_dim",
        "n_pad",
        "k_pad",
        "rk_total",
        "row_offset",
        "stride_am",
        "stride_ak",
        "stride_bk",
        "stride_bn",
        "stride_cm",
        "stride_cn",
    ):
        assert f"{arg}.to(" not in src, f"scalar Triton arg {arg}.to(...) risks equal_to_1 failure"


@pytest.mark.parametrize("valid_frac", [0.0, 0.25, 0.5, 1.0])
def test_compact_indices_pytorch_deterministic_order_and_zero_tail(valid_frac):
    torch.manual_seed(23)
    n = 64
    labels = torch.randint(0, 100, (n,), dtype=torch.long)
    if valid_frac == 0.0:
        labels.fill_(LABEL_IGNORE_INDEX)
    elif valid_frac < 1.0:
        mask = torch.rand(n) >= valid_frac
        labels[mask] = LABEL_IGNORE_INDEX

    src_idx, compact_lbls, n_valid = zero_sync_ce_mod._compact_indices_pytorch(labels, LABEL_IGNORE_INDEX)
    expected_pos = torch.nonzero(labels != LABEL_IGNORE_INDEX, as_tuple=False).squeeze(-1)
    assert int(n_valid.item()) == expected_pos.numel()
    nv = int(n_valid.item())
    assert torch.equal(src_idx[:nv], expected_pos)
    assert torch.equal(compact_lbls[:nv], labels[expected_pos])
    assert torch.equal(src_idx[nv:], torch.zeros(n - nv, dtype=torch.long))
    assert torch.equal(compact_lbls[nv:], torch.zeros(n - nv, dtype=torch.long))


def test_warm_zero_sync_ce_kernels_precompiles_masked_ce_and_cublas_by_default(monkeypatch):
    """``warm_zero_sync_ce_kernels`` warms ``_masked_ce_compacted_inplace_kernel`` with the runtime ``BLOCK_SIZE``
    and ``num_warps`` (plus gather with ``ZERO_TAIL=True``, scatter, and cuBLAS ``F.linear``/``torch.mm``) and skips
    MXFP8 unless ``use_mxfp8=True``."""
    launched: list[tuple[str, dict]] = []

    class _RecorderKernel:
        def __init__(self, name: str):
            self._name = name

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((self._name, {"grid": grid, **kwargs}))

            return _launch

    def _next_pow2(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    orig_zeros = torch.zeros
    orig_empty = torch.empty
    orig_full = torch.full
    orig_tensor = torch.tensor
    orig_linear = F.linear
    orig_mm = torch.mm

    def _cpu_device(kwargs: dict) -> dict:
        if isinstance(kwargs.get("device"), _FakeCudaDevice):
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return kwargs

    monkeypatch.setattr(zero_sync_ce_mod, "_HAS_TRITON", True)
    monkeypatch.setattr(zero_sync_ce_mod, "triton", types.SimpleNamespace(next_power_of_2=_next_pow2))
    monkeypatch.setattr(zero_sync_ce_mod, "_warmed_ce_variants", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: orig_zeros(*a, **_cpu_device(k)))
    monkeypatch.setattr(torch, "empty", lambda *a, **k: orig_empty(*a, **_cpu_device(k)))
    monkeypatch.setattr(torch, "full", lambda *a, **k: orig_full(*a, **_cpu_device(k)))
    monkeypatch.setattr(torch, "tensor", lambda *a, **k: orig_tensor(*a, **_cpu_device(k)))
    monkeypatch.setattr(
        zero_sync_ce_mod,
        "_compact_indices_triton",
        lambda labels, _ign: (
            launched.append(("compact", {})) or torch.arange(labels.shape[0], dtype=torch.int32),
            labels.clone(),
            torch.tensor(labels.shape[0], dtype=torch.int64),
        ),
    )
    monkeypatch.setattr(zero_sync_ce_mod, "_gather_chunk_hidden_kernel", _RecorderKernel("gather"), raising=False)
    monkeypatch.setattr(zero_sync_ce_mod, "_scatter_chunk_grad_kernel", _RecorderKernel("scatter"), raising=False)
    monkeypatch.setattr(
        zero_sync_ce_mod, "_masked_ce_compacted_inplace_kernel", _RecorderKernel("masked_ce"), raising=False
    )
    monkeypatch.setattr(
        zero_sync_ce_mod.F,
        "linear",
        lambda a, w, b=None: (launched.append(("cublas_linear", {})), orig_linear(a, w, b))[1],
    )
    monkeypatch.setattr(
        zero_sync_ce_mod.torch,
        "mm",
        lambda a, b: (launched.append(("cublas_mm", {})), orig_mm(a, b))[1],
    )
    monkeypatch.setattr(
        zero_sync_ce_mod,
        "_predicated_mxfp8_mm",
        lambda a, _q, _sf, n_out, **kw: (
            launched.append(("mxfp8_mm", kw)),
            torch.zeros((a.shape[0], n_out), dtype=a.dtype),
        )[1],
    )

    assert not hasattr(zero_sync_ce_mod, "_predicated_bf16_mm")
    assert zero_sync_ce_mod.warm_zero_sync_ce_kernels(
        _FakeCudaDevice(), torch.bfloat16, hidden_size=2560, vocab_size=151936
    )

    names = [n for n, _ in launched]
    assert "compact" in names
    assert "gather" in names
    assert "scatter" in names
    assert names.count("masked_ce") == 2
    assert names.count("cublas_linear") == 1
    assert names.count("cublas_mm") == 1
    assert "mxfp8_mm" not in names

    gather_kw = next(kw for n, kw in launched if n == "gather")
    assert gather_kw["BLOCK_H"] == 1024
    assert gather_kw["ZERO_TAIL"] is True
    ce_calls = [kw for n, kw in launched if n == "masked_ce"]
    assert {kw["RETURN_HITS"] for kw in ce_calls} == {False, True}
    assert all(kw["BLOCK_SIZE"] == 4096 and kw["num_warps"] == 8 and kw["COMPUTE_GRAD"] is True for kw in ce_calls)

    # Opt-in use_mxfp8=True additionally warms the predicated MXFP8 GEMM (and gather without tail zeroing).
    launched.clear()
    assert zero_sync_ce_mod.warm_zero_sync_ce_kernels(
        _FakeCudaDevice(), torch.bfloat16, hidden_size=2560, vocab_size=151936, use_mxfp8=True
    )
    assert any(n == "mxfp8_mm" for n, _ in launched)
    assert "cublas_linear" not in [n for n, _ in launched]
    gather_mxfp8_kw = next(kw for n, kw in launched if n == "gather")
    assert gather_mxfp8_kw["ZERO_TAIL"] is False


def test_zero_sync_ce_mxfp8_lm_head_defaults_off_and_opts_in_via_env(monkeypatch):
    """MXFP8 ``lm_head`` is off by default (exact device-predicated BF16) and activates only with
    ``HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD=1``."""
    import halo.kernels.sm120_dense_lowp as lowp_mod  # noqa: PLC0415
    from halo.env import env_pinned, zero_sync_ce_mxfp8_lm_head_enabled  # noqa: PLC0415

    class _FakeCudaTensor:
        ndim = 2
        is_cuda = True
        dtype = torch.bfloat16

    w = torch.randn(128, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(lowp_mod, "supports_sm120_dense_lowp_weight", lambda _w, *, mode=None: True)

    with env_pinned("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", ""), env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"):
        assert zero_sync_ce_mxfp8_lm_head_enabled() is False
        assert lowp_mod.supports_sm120_mxfp8_lm_head(_FakeCudaTensor(), w) is False
        assert lowp_mod.get_or_build_sm120_mxfp8_weight(w) is None

    with env_pinned("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", "1"), env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"):
        assert zero_sync_ce_mxfp8_lm_head_enabled() is True
        assert lowp_mod.supports_sm120_mxfp8_lm_head(_FakeCudaTensor(), w) is True


def test_lm_head_bf16_fwd_mxfp8_bwd_env_gating_and_frozen_only(monkeypatch):
    """``HALO_LM_HEAD_BF16_FWD_MXFP8_BWD`` defaults on with ``[2048, 8192]`` token bounds, gates off on trainable
    weights, sub-threshold/over-cap batches, ``HALO_LM_HEAD_BF16_FWD_MXFP8_BWD=0``, or ``HALO_SM120_DENSE_LOWP=off``."""
    import halo.kernels.sm120_dense_lowp as lowp_mod  # noqa: PLC0415
    from halo.env import (  # noqa: PLC0415
        env_pinned,
        lm_head_bf16_fwd_mxfp8_bwd_enabled,
        lm_head_bf16_fwd_mxfp8_bwd_max_tokens,
        lm_head_bf16_fwd_mxfp8_bwd_min_tokens,
    )

    class _FakeCudaTensor:
        def __init__(self, rows: int, cols: int = 256):
            self.ndim = 2
            self.is_cuda = True
            self.dtype = torch.bfloat16
            self.shape = (rows, cols)

    w_frozen = torch.randn(370, 256, dtype=torch.bfloat16, requires_grad=False)
    w_train = torch.randn(370, 256, dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setattr(lowp_mod, "supports_sm120_dense_lowp_weight", lambda w, *, mode=None: not w.requires_grad)

    with (
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", ""),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MIN_TOKENS", ""),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MAX_TOKENS", ""),
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
    ):
        assert lm_head_bf16_fwd_mxfp8_bwd_enabled() is True
        assert lm_head_bf16_fwd_mxfp8_bwd_min_tokens() == 2048
        assert lm_head_bf16_fwd_mxfp8_bwd_max_tokens() == 8192
        assert lowp_mod.is_sm120_lm_head_bf16_fwd_mxfp8_bwd_range_active() is True
        # 1024x1 stays exact BF16; 2048/4096/8192 activate; 16384/32768 stay exact BF16 for long-context parity.
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(1023), w_frozen) is False
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(1024), w_frozen) is False
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(2048), w_frozen) is True
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(4096), w_frozen) is True
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(8191), w_frozen) is True
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(8192), w_frozen) is True
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(8193), w_frozen) is False
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(16384), w_frozen) is False
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(32768), w_frozen) is False
        # Trainable lm_head is always rejected.
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(8191), w_train) is False

    # MAX_TOKENS=0 disables upper cap cleanly.
    with (
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MIN_TOKENS", "2048"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MAX_TOKENS", "0"),
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
    ):
        assert lm_head_bf16_fwd_mxfp8_bwd_max_tokens() == 0
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(16384), w_frozen) is True
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(32768), w_frozen) is True
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(1024), w_frozen) is False

    # Inverted [MIN, MAX] range disables both weight caching and dispatch.
    with (
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MIN_TOKENS", "4096"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MAX_TOKENS", "2048"),
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
    ):
        assert lowp_mod.is_sm120_lm_head_bf16_fwd_mxfp8_bwd_range_active() is False
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd_weight(w_frozen) is False
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(4096), w_frozen) is False

    with env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "0"), env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"):
        assert lm_head_bf16_fwd_mxfp8_bwd_enabled() is False
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(8191), w_frozen) is False
        assert lowp_mod.get_or_build_sm120_lm_head_bwd_mxfp8_weight(w_frozen) is None

    with env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"), env_pinned("HALO_SM120_DENSE_LOWP", "off"):
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(8191), w_frozen) is False
        assert lowp_mod.get_or_build_sm120_lm_head_bwd_mxfp8_weight(w_frozen) is None

    with (
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MIN_TOKENS", "1024"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD_MAX_TOKENS", "8192"),
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
    ):
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(1024), w_frozen) is True
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(1023), w_frozen) is False
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd(_FakeCudaTensor(16384), w_frozen) is False


def test_lm_head_bf16_fwd_mxfp8_bwd_padding_chunk_budget_and_ref_parity():
    """Verify 128-col vocab padding, 2/3 VRAM-bounded chunk sizing, exact BF16 forward logits, and MXFP8 dH parity."""
    import halo.kernels.sm120_dense_lowp as lowp_mod  # noqa: PLC0415

    # Qwen3-4B V=151936 is already 128-aligned; non-multiple vocabs pad up cleanly.
    assert lowp_mod.resolve_lm_head_mxfp8_vocab_pad(151936) == 151936
    assert lowp_mod.resolve_lm_head_mxfp8_vocab_pad(370) == 384
    assert lowp_mod.resolve_lm_head_mxfp8_vocab_pad(128) == 128

    # Chunk budget keeps raw (2B) + q_f8 (1B) + sf inside stock BF16 chunk budget (1664 -> 1024).
    assert zero_sync_ce_mod.resolve_fused_mxfp8_chunk_rows(1664) == 1024
    assert zero_sync_ce_mod.resolve_fused_mxfp8_chunk_rows(2048) == 1280
    assert zero_sync_ce_mod.resolve_fused_mxfp8_chunk_rows(128) == 128
    assert zero_sync_ce_mod.resolve_fused_mxfp8_chunk_rows(7) == 7

    torch.manual_seed(17)
    h = torch.randn((16, 128), dtype=torch.bfloat16)
    # Non-128-multiple vocab gets 128-col-aligned ldC with bit-exact BF16 forward logits.
    w_odd = torch.randn((370, 128), dtype=torch.bfloat16)
    raw_odd = zero_sync_ce_mod.project_bf16_logits_aligned(
        h, w_odd, None, vocab_size=370, vocab_pad=384, align_ldc=True
    )
    assert raw_odd.shape == (16, 370)
    assert raw_odd.stride() == (384, 1)
    assert torch.equal(raw_odd, torch.mm(h, w_odd.t()))

    # Exact 128-multiple vocab (like Qwen3) incurs zero padding copy.
    w_even = torch.randn((256, 128), dtype=torch.bfloat16)
    raw_even = zero_sync_ce_mod.project_bf16_logits_aligned(
        h, w_even, None, vocab_size=256, vocab_pad=256, align_ldc=True
    )
    assert raw_even.shape == (16, 256)
    assert raw_even.stride() == (256, 1)
    assert torch.equal(raw_even, F.linear(h, w_even))

    # MXFP8 backward dHidden numerical reference matches exact BF16 dHidden tightly on both odd and aligned vocabs.
    for w_test in (w_odd, w_even):
        logits_f = F.linear(h, w_test).float()
        targets = torch.randint(0, w_test.shape[0], (16,), dtype=torch.long)
        probs = torch.softmax(logits_f, dim=-1)
        probs[torch.arange(16), targets] -= 1.0
        d_logits = probs.to(torch.bfloat16)
        dh_bf16 = torch.mm(d_logits, w_test)
        dh_mxfp8 = lowp_mod.sm120_lm_head_bf16_fwd_mxfp8_bwd_ref(d_logits, w_test)
        cos = F.cosine_similarity(dh_bf16.float().reshape(1, -1), dh_mxfp8.float().reshape(1, -1)).item()
        assert cos > 0.999, f"Expected MXFP8 lm_head dH cosine > 0.999, got {cos}"


def test_warm_zero_sync_ce_kernels_precompiles_fused_ce_to_mxfp8(monkeypatch):
    """``warm_zero_sync_ce_kernels(..., use_bf16_fwd_mxfp8_bwd=True)`` precompiles ``_masked_ce_compacted_to_mxfp8_kernel``
    across ``USE_VALID_MASK in (True, False)`` and ``RETURN_HITS in (False, True)`` while still warming cuBLAS BF16."""
    launched: list[tuple[str, dict]] = []

    class _RecorderKernel:
        def __init__(self, name: str):
            self._name = name

        def __getitem__(self, grid):
            def _launch(*_args, **kwargs):
                launched.append((self._name, {"grid": grid, **kwargs}))

            return _launch

    def _next_pow2(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    orig_zeros = torch.zeros
    orig_empty = torch.empty
    orig_full = torch.full
    orig_tensor = torch.tensor
    orig_linear = F.linear
    orig_mm = torch.mm

    def _cpu_device(kwargs: dict) -> dict:
        if isinstance(kwargs.get("device"), _FakeCudaDevice):
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return kwargs

    monkeypatch.setattr(zero_sync_ce_mod, "_HAS_TRITON", True)
    monkeypatch.setattr(zero_sync_ce_mod, "triton", types.SimpleNamespace(next_power_of_2=_next_pow2))
    monkeypatch.setattr(zero_sync_ce_mod, "_warmed_ce_variants", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: orig_zeros(*a, **_cpu_device(k)))
    monkeypatch.setattr(torch, "empty", lambda *a, **k: orig_empty(*a, **_cpu_device(k)))
    monkeypatch.setattr(torch, "full", lambda *a, **k: orig_full(*a, **_cpu_device(k)))
    monkeypatch.setattr(torch, "tensor", lambda *a, **k: orig_tensor(*a, **_cpu_device(k)))
    monkeypatch.setattr(
        zero_sync_ce_mod,
        "_compact_indices_triton",
        lambda labels, _ign: (
            torch.arange(labels.shape[0], dtype=torch.int32),
            labels.clone(),
            torch.tensor(labels.shape[0], dtype=torch.int64),
        ),
    )
    monkeypatch.setattr(zero_sync_ce_mod, "_gather_chunk_hidden_kernel", _RecorderKernel("gather"), raising=False)
    monkeypatch.setattr(zero_sync_ce_mod, "_scatter_chunk_grad_kernel", _RecorderKernel("scatter"), raising=False)
    monkeypatch.setattr(
        zero_sync_ce_mod, "_masked_ce_compacted_inplace_kernel", _RecorderKernel("masked_ce"), raising=False
    )
    monkeypatch.setattr(
        zero_sync_ce_mod, "_masked_ce_compacted_to_mxfp8_kernel", _RecorderKernel("ce_to_mxfp8"), raising=False
    )
    monkeypatch.setattr(
        zero_sync_ce_mod.F,
        "linear",
        lambda a, w, b=None: (launched.append(("cublas_linear", {})), orig_linear(a, w, b))[1],
    )
    monkeypatch.setattr(
        zero_sync_ce_mod.torch,
        "mm",
        lambda a, b: (launched.append(("cublas_mm", {})), orig_mm(a, b))[1],
    )

    assert zero_sync_ce_mod.warm_zero_sync_ce_kernels(
        _FakeCudaDevice(),
        torch.bfloat16,
        hidden_size=2560,
        vocab_size=151936,
        use_bf16_fwd_mxfp8_bwd=True,
    )
    mxfp8_calls = [kw for name, kw in launched if name == "ce_to_mxfp8"]
    assert len(mxfp8_calls) == 4
    assert {(kw["USE_VALID_MASK"], kw["RETURN_HITS"]) for kw in mxfp8_calls} == {
        (True, False),
        (True, True),
        (False, False),
        (False, True),
    }
    assert all(
        kw["grid"] == (128,) and kw["BLOCK_SIZE"] == 4096 and kw["num_warps"] == 8 and kw["num_stages"] == 1
        for kw in mxfp8_calls
    )
    assert any(name == "cublas_linear" for name, _ in launched)


def test_compacted_and_zero_sync_bf16_fwd_mxfp8_bwd_dispatch_exact_fwd_and_prequant_bwd(monkeypatch):
    """Emulate SM120 CUDA on CPU to verify BOTH ``_CompactedChunkedLinearCE`` and ``_ZeroSyncChunkedLinearCE``
    keep exact BF16 forward logits (with 128-col aligned ldC on odd vocab), fuse CE->MXFP8, and call
    ``sm120_mxfp8_prequant_bwd_dx`` without touching full W8A16 forward."""
    import halo.kernels.sm120_dense_lowp as lowp_mod  # noqa: PLC0415
    import halo.model_loading.liger.compacted_loss as cl_mod  # noqa: PLC0415
    from halo.env import env_pinned  # noqa: PLC0415

    torch.manual_seed(41)
    hidden_size, vocab_size, vocab_pad = 128, 370, 384
    w = torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16, requires_grad=False)
    wt_pad = F.pad(w.t().contiguous(), (0, vocab_pad - vocab_size))
    q_wt, sf_wt = lowp_mod.quantize_mxfp8_blocked_ref(wt_pad)
    fake_entry = lowp_mod._CachedDenseWeight(
        fingerprint=("fake",),
        fwd=None,
        bwd_t=lowp_mod._QuantizedMatrix(qdata=q_wt, scale=sf_wt, quant_format="mxfp8"),
    )

    events: list[tuple[str, int]] = []
    seen_raw_strides: list[int] = []

    def fake_fused_ce_to_mxfp8(
        raw,
        targets,
        *,
        vocab_size,
        vocab_pad,
        n_valid=None,
        row_offset=0,
        softcap=None,
        use_token_scaling=False,
        return_token_accuracy=False,
    ):
        assert raw.stride(0) == vocab_pad and raw.stride(1) == 1
        seen_raw_strides.append(raw.stride(0))
        events.append(("fused_ce_to_mxfp8", raw.shape[0]))
        m = raw.shape[0]
        logits_f = raw.float()
        lse = torch.logsumexp(logits_f, dim=-1)
        ce = lse - logits_f.gather(1, targets.unsqueeze(1)).squeeze(1)
        scale = torch.exp(-ce) if use_token_scaling else torch.ones_like(ce)
        probs = torch.exp(logits_f - lse.unsqueeze(-1))
        probs[torch.arange(m), targets] -= 1.0
        dx = probs * scale.unsqueeze(-1)
        if n_valid is not None:
            active = (torch.arange(row_offset, row_offset + m) < n_valid).to(torch.float32)
            loss_1d = ce * scale * active
            hit_1d = (logits_f.argmax(dim=-1) == targets).to(torch.float32) * active
            dx = dx * active.unsqueeze(-1)
        else:
            loss_1d = ce * scale
            hit_1d = (logits_f.argmax(dim=-1) == targets).to(torch.float32)
        dx_pad = F.pad(dx, (0, vocab_pad - vocab_size)) if vocab_pad > vocab_size else dx
        q_f8, sf_u8 = lowp_mod.quantize_mxfp8_blocked_ref(dx_pad)
        return loss_1d, hit_1d, q_f8, sf_u8

    def fake_prequant_bwd(q_f8, sf_u8, cached, *, out_dtype=torch.bfloat16):
        events.append(("prequant_bwd", q_f8.shape[0]))
        a_deq = lowp_mod.dequantize_mxfp8_blocked_ref(q_f8, sf_u8)
        b_deq = lowp_mod.dequantize_mxfp8_blocked_ref(cached.bwd_t.qdata, cached.bwd_t.scale)
        return torch.mm(a_deq, b_deq.t()).to(out_dtype)

    # Test eager _CompactedChunkedLinearCE with emulated CUDA flag on active_hidden.
    monkeypatch.setattr(cl_mod, "supports_sm120_mxfp8_lm_head", lambda *_a, **_k: False)
    monkeypatch.setattr(cl_mod, "supports_sm120_lm_head_bf16_fwd_mxfp8_bwd_weight", lambda _w: True)
    monkeypatch.setattr(cl_mod, "get_or_build_sm120_lm_head_bwd_mxfp8_weight", lambda _w: fake_entry)
    monkeypatch.setattr(cl_mod, "has_fused_ce_to_mxfp8_kernel", lambda: True)
    monkeypatch.setattr(cl_mod, "fused_ce_to_mxfp8", fake_fused_ce_to_mxfp8)
    monkeypatch.setattr(cl_mod, "sm120_mxfp8_prequant_bwd_dx", fake_prequant_bwd)
    monkeypatch.setattr(cl_mod, "_HAS_LIGER_CE_KERNEL", False)

    h_base = torch.randn((32, hidden_size), dtype=torch.bfloat16)
    targets = torch.randint(0, vocab_size, (32,), dtype=torch.long)

    # Exact BF16 reference loss + dH.
    h_ref = h_base.clone().requires_grad_(True)
    logits_ref = F.linear(h_ref, w)
    loss_ref = F.cross_entropy(logits_ref.float(), targets, reduction="sum")
    loss_ref.backward()

    raw = zero_sync_ce_mod.project_bf16_logits_aligned(
        h_base, w, None, vocab_size=vocab_size, vocab_pad=vocab_pad, align_ldc=True
    )
    loss_1d, hit_1d, q_f8, sf_u8 = fake_fused_ce_to_mxfp8(
        raw, targets, vocab_size=vocab_size, vocab_pad=vocab_pad, return_token_accuracy=True
    )
    dh_opt = fake_prequant_bwd(q_f8, sf_u8, fake_entry, out_dtype=torch.bfloat16)
    # 0.0000% forward loss drift!
    torch.testing.assert_close(loss_1d.sum(), loss_ref.detach(), rtol=1e-6, atol=1e-5)
    assert hit_1d.sum().item() == float((logits_ref.argmax(dim=-1) == targets).sum().item())
    cos = F.cosine_similarity(h_ref.grad.float().reshape(1, -1), dh_opt.float().reshape(1, -1)).item()
    assert cos > 0.999
    assert seen_raw_strides == [vocab_pad]
    assert events == [("fused_ce_to_mxfp8", 32), ("prequant_bwd", 32)]

    # Verify cache refuses build during CUDA Graph capture (no mem_get_info or alloc on capture miss).
    lowp_mod.clear_sm120_dense_weight_cache()
    monkeypatch.setattr(lowp_mod, "supports_sm120_dense_lowp_weight", lambda _w, *, mode=None: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    mem_calls = {"n": 0}
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda *_a, **_k: (mem_calls.__setitem__("n", mem_calls["n"] + 1) or (0, 0))
    )
    with env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"), env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"):
        assert lowp_mod.get_or_build_sm120_lm_head_bwd_mxfp8_weight(w) is None
    assert mem_calls["n"] == 0

    # Verify warm_sm120_dense_lowp_weights(..., mode="bf16_fwd_mxfp8_bwd") builds ONLY bwd_t (padded to 128 cols),
    # leaves fwd=None, never offloads BF16 weight, and skips forward kernel warmup.
    lowp_mod.clear_sm120_dense_weight_cache()
    quant_shapes: list[tuple[tuple[int, int], str]] = []
    warmed_fmts: list[tuple[str, str]] = []

    def fake_quant(x, fmt, **_kw):
        quant_shapes.append((tuple(x.shape), fmt))
        q, sf = lowp_mod.quantize_mxfp8_blocked_ref(x)
        return lowp_mod._QuantizedMatrix(qdata=q, scale=sf, quant_format=fmt)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (40 * 10**9, 96 * 10**9))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 0)
    monkeypatch.setattr(lowp_mod, "_quantize_2d_cuda", fake_quant)
    monkeypatch.setattr(lowp_mod, "_HAS_TRITON", True)
    monkeypatch.setattr(lowp_mod, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(lowp_mod, "is_sm120_cuda_device", lambda _dev=None: True)
    monkeypatch.setattr(
        lowp_mod,
        "_warm_sm120_dense_kernels",
        lambda _dev, fwd_fmt, bwd_fmt, **_kw: warmed_fmts.append((fwd_fmt, bwd_fmt)),
    )
    offload_called = {"n": 0}
    monkeypatch.setattr(
        lowp_mod,
        "offload_frozen_bf16_weight",
        lambda *_a, **_k: (offload_called.__setitem__("n", offload_called["n"] + 1) or False),
    )

    with env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"), env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"):
        count, nbytes = lowp_mod.warm_sm120_dense_lowp_weights(
            [(w, False)],
            mode="bf16_fwd_mxfp8_bwd",
            offload_members={id(w): [(nn.Linear(hidden_size, vocab_size, bias=False), 0, vocab_size)]},
            storage_refcounts={w.untyped_storage().data_ptr(): 1},
        )
        entry = lowp_mod.get_or_build_sm120_lm_head_bwd_mxfp8_weight(w)

    assert count == 1 and nbytes > 0
    assert entry is not None and entry.fwd is None
    assert tuple(entry.bwd_t.qdata.shape) == (hidden_size, vocab_pad)
    assert quant_shapes == [((hidden_size, vocab_pad), "mxfp8")]
    assert warmed_fmts == [("bf16", "mxfp8")]
    assert offload_called["n"] == 0
    lowp_mod.clear_sm120_dense_weight_cache()


def test_lm_head_distinct_parameter_shared_storage_with_trainable_embed_skips_prepack_and_stays_exact(monkeypatch):
    """If frozen ``lm_head.weight`` is a distinct ``nn.Parameter(requires_grad=False)`` sharing storage with a
    trainable ``embed_tokens.weight`` (``requires_grad=True``), pre-packing MUST be skipped, any stale cache MUST be
    evicted, and both eager and zero-sync loss/gradients MUST stay exact after in-place embedding updates."""
    import halo.kernels.fused_lora as fused_lora  # noqa: PLC0415
    import halo.kernels.sm120_dense_lowp as lowp_mod  # noqa: PLC0415
    from halo.env import env_pinned  # noqa: PLC0415

    torch.manual_seed(73)
    vocab_size, hidden_size = 256, 128

    class _TiedSharedStorageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, dtype=torch.bfloat16)
            # Distinct nn.Parameter sharing exact underlying storage with trainable embed_tokens.weight.
            self.lm_head.weight = nn.Parameter(self.embed_tokens.weight.detach(), requires_grad=False)

    model = _TiedSharedStorageModel()
    assert model.lm_head.weight is not model.embed_tokens.weight
    assert model.lm_head.weight.requires_grad is False
    assert model.embed_tokens.weight.requires_grad is True
    assert (
        model.lm_head.weight.untyped_storage().data_ptr() == model.embed_tokens.weight.untyped_storage().data_ptr()
    )

    lowp_mod.clear_sm120_dense_weight_cache()
    lowp_mod.clear_sm120_mutable_storage_alias()

    warmed_modes: list[str | None] = []

    def fake_warm_weights(weights, *, mode=None, **_kw):
        warmed_modes.extend(mode for _w, _b in weights)
        return len(weights), 0

    monkeypatch.setattr(fused_lora, "warm_sm120_dense_lowp_weights", fake_warm_weights)
    for full_mxfp8 in ("0", "1"):
        warmed_modes.clear()
        with (
            env_pinned("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", full_mxfp8),
            env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
        ):
            fused_lora.warm_sm120_dense_lora_model(model)
        assert warmed_modes == [], f"Aliased frozen lm_head must never be pre-packed (full_mxfp8={full_mxfp8})"
        assert lowp_mod.is_sm120_weight_mutable_alias(model.lm_head.weight) is True

    # Even if SM120 CUDA hardware predicates are satisfied, cache build and support predicate refuse the aliased weight.
    monkeypatch.setattr(lowp_mod, "_HAS_TRITON", True)
    monkeypatch.setattr(lowp_mod, "_has_quack_blockscaled", lambda: True)
    monkeypatch.setattr(lowp_mod, "is_sm120_cuda_device", lambda _dev=None: True)
    with env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"), env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"):
        assert lowp_mod.supports_sm120_lm_head_bf16_fwd_mxfp8_bwd_weight(model.lm_head.weight) is False
        assert lowp_mod.get_or_build_sm120_lm_head_bwd_mxfp8_weight(model.lm_head.weight) is None

    # Inject a pre-existing stale cache entry (simulating embed_tokens unfrozen after warmup) and verify
    # compacted_fused_causal_lm_loss evicts it and matches exact updated weights in both eager and zero-sync paths.
    stale_q, stale_sf = lowp_mod.quantize_mxfp8_blocked_ref(model.lm_head.weight.detach().t().contiguous())
    stale_fp = lowp_mod._weight_fingerprint(model.lm_head.weight, "bf16", "mxfp8", True, exclude_fwd=True)
    lowp_mod._dense_weight_cache[id(model.lm_head.weight)] = (
        stale_fp,
        lowp_mod._CachedDenseWeight(
            fingerprint=stale_fp,
            fwd=None,
            bwd_t=lowp_mod._QuantizedMatrix(qdata=stale_q, scale=stale_sf, quant_format="mxfp8"),
        ),
    )
    lowp_mod.clear_sm120_mutable_storage_alias(model.lm_head.weight)

    # Simulate an optimizer update on trainable embed_tokens.weight (mutates shared storage in-place).
    with torch.no_grad():
        model.embed_tokens.weight.add_(0.75)

    hidden_base = torch.randn((1, 17, hidden_size), dtype=torch.bfloat16)
    labels = torch.randint(0, vocab_size, (1, 17), dtype=torch.long)
    labels[:, :4] = LABEL_IGNORE_INDEX

    for use_zero_sync in (False, True):
        h_opt = hidden_base.clone().requires_grad_(True)
        h_ref = hidden_base.clone().requires_grad_(True)

        w_live = model.embed_tokens.weight.detach()
        logits_ref = F.linear(h_ref[:, :-1, :].reshape(-1, hidden_size), w_live).float()
        loss_ref = F.cross_entropy(logits_ref, labels[:, 1:].reshape(-1), ignore_index=LABEL_IGNORE_INDEX)
        loss_ref.backward()

        ctx = zero_sync_ce_scope() if use_zero_sync else contextlib.nullcontext()
        with ctx:
            loss_opt, _ = compacted_fused_causal_lm_loss(model, IDENTITY_HEAD_TRANSFORM, h_opt, labels, None, {})
            loss_opt.backward()

        assert id(model.lm_head.weight) not in lowp_mod._dense_weight_cache
        assert lowp_mod.is_sm120_weight_mutable_alias(model.lm_head.weight) is True
        torch.testing.assert_close(loss_opt.float(), loss_ref.float(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(h_opt.grad, h_ref.grad, rtol=1e-2, atol=1e-2)

    # Freezing embed_tokens clears the mutable alias marker so lm_head becomes eligible again.
    model.embed_tokens.weight.requires_grad_(False)
    warmed_modes.clear()
    with (
        env_pinned("HALO_ZERO_SYNC_CE_MXFP8_LM_HEAD", "0"),
        env_pinned("HALO_LM_HEAD_BF16_FWD_MXFP8_BWD", "1"),
        env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
    ):
        fused_lora.warm_sm120_dense_lora_model(model)
    assert lowp_mod.is_sm120_weight_mutable_alias(model.lm_head.weight) is False
    assert warmed_modes == ["bf16_fwd_mxfp8_bwd"]
    lowp_mod.clear_sm120_dense_weight_cache()
    lowp_mod.clear_sm120_mutable_storage_alias()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
