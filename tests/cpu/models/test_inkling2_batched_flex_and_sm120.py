"""Batched ``inkling2_relative_flex`` forward/backward parity and ``sm_120`` Blackwell capability dispatch tests
covering ``hardware.py``, ``selection.py``, ``adamw_bf16.py``, and ``block_sparse_attention.py``, plus a CUDA
GPU parity and launch-count test."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import sys
import time
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_mask, flex_attention
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM

from halo import hardware
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention import selection
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.flex_sliding import no_device_check


def _import_triton_backed_module(module_name: str):
    """Import a Halo module that imports ``triton`` at module level; on CPU hosts without Triton installed,
    install a minimal stub for the import so Python-level capability dispatch can still be unit-tested."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    if importlib.util.find_spec("triton") is not None:
        return importlib.import_module(module_name)

    triton_mod = types.ModuleType("triton")
    tl_mod = types.ModuleType("triton.language")

    class _Constexpr:
        def __init__(self, value=None):
            self.value = value

        def __index__(self):
            return int(self.value)

        def __int__(self):
            return int(self.value)

    def _identity_decorator(fn=None, **_kwargs):
        if fn is not None:
            return fn
        return lambda inner: inner

    triton_mod.jit = _identity_decorator
    triton_mod.constexpr_function = _identity_decorator
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    triton_mod.language = tl_mod
    tl_mod.constexpr = _Constexpr

    saved = {name: sys.modules.get(name) for name in ("triton", "triton.language")}
    sys.modules["triton"] = triton_mod
    sys.modules["triton.language"] = tl_mod
    try:
        return importlib.import_module(module_name)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


@contextlib.contextmanager
def _kernel_on_cpu(calls: list[tuple[int, int, int]] | None = None, *, compiled_backend: bool = False):
    """Run ``inkling2_relative_flex`` on CPU and record ``(B, Q, KV)`` per launch.

    ``compiled_backend=False`` uses uncompiled math FlexAttention so gradients flow into captured ``score_mod``
    tensors (``position_bias``) on CPU; ``compiled_backend=True`` runs Dynamo's ``aot_eager`` backend to test
    guard reuse and zero recompiles across batch sizes."""
    impl = torch.compile(flex_attention, dynamic=True, backend="aot_eager") if compiled_backend else flex_attention

    def traced(query, key, value, **kwargs):
        if calls is not None:
            calls.append((query.shape[0], query.shape[2], key.shape[2]))
        return impl(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
    ):
        yield


def _tiny_inkling2_model(dtype: torch.dtype = torch.bfloat16) -> Inkling2ForCausalLM:
    torch.manual_seed(0)
    config = Inkling2TextConfig(
        vocab_size=256,
        unpadded_vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window=16,
        rel_extent=16,
        swa_rel_extent=16,
        moe_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=1,
        use_cache=False,
    )
    return Inkling2ForCausalLM(config).to(dtype)


def _build_mask_and_positions(batch: int, length: int, mask_kind: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    if mask_kind == "none":
        return torch.arange(length).unsqueeze(0), None
    if mask_kind == "left":
        mask = torch.ones(batch, length, dtype=torch.long)
        if batch > 1:
            mask[-1, : min(13, length // 2)] = 0
        else:
            mask[0, :7] = 0
        return torch.arange(length).unsqueeze(0), mask
    if mask_kind == "right":
        mask = torch.ones(batch, length, dtype=torch.long)
        mask[0, -min(19, length // 2) :] = 0
        return torch.arange(length).unsqueeze(0), mask
    if mask_kind == "all_masked_row":
        mask = torch.ones(batch, length, dtype=torch.long)
        mask[0, :] = 0
        return torch.arange(length).unsqueeze(0), mask
    if mask_kind == "packed":
        rows = []
        for r in range(batch):
            split = max(1, (length // 3) + (r * 7) % max(1, length // 4))
            split = min(split, length - 1)
            rows.append(torch.cat([torch.arange(split), torch.arange(length - split)]))
        return torch.stack(rows, dim=0), None
    raise ValueError(f"unknown mask_kind: {mask_kind}")


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize(
    ("length", "window", "mask_kind"),
    [
        (48, None, "none"),
        (128, None, "none"),
        (160, 64, "none"),
        (128, 64, "left"),
        (128, None, "right"),
        (128, 64, "all_masked_row"),
        (128, 64, "packed"),
    ],
)
def test_batched_block_mask_matches_per_row_masks_and_isolates_rows(batch, length, window, mask_kind):
    position_ids, padding_mask = _build_mask_and_positions(batch, length, mask_kind)
    row_masks = kernel._row_block_masks(position_ids, padding_mask, window, batch, length)
    batched_mask = kernel._batched_block_mask(position_ids, padding_mask, window, batch, length)

    # Caching on position_ids must reuse the same BlockMask instance for identical inputs.
    assert kernel._batched_block_mask(position_ids, padding_mask, window, batch, length) is batched_mask

    total = max(batch * length, kernel._MIN_ROW_LENGTH)
    row_total = max(length, kernel._MIN_ROW_LENGTH)
    batched_dense = create_mask(batched_mask.mask_mod, 1, 1, total, total, device="cpu")[0, 0]

    for row, row_mask in enumerate(row_masks):
        row_dense = create_mask(row_mask.mask_mod, 1, 1, row_total, row_total, device="cpu")[0, 0][:length, :length]
        start, stop = row * length, (row + 1) * length
        assert torch.equal(batched_dense[start:stop, start:stop], row_dense)
        if start > 0:
            assert not batched_dense[start:stop, :start].any(), "query attended to an earlier batch row"
        if stop < batch * length:
            assert not batched_dense[start:stop, stop : batch * length].any(), "query attended to a later batch row"

    # Tail padding past batch * length attends only to itself and is unreachable from real tokens.
    real_len = batch * length
    if total > real_len:
        assert not batched_dense[:real_len, real_len:].any()
        assert not batched_dense[real_len:, :real_len].any()
        assert torch.equal(batched_dense[real_len:, real_len:], torch.eye(total - real_len, dtype=torch.bool))


def _run_attention_fwd_bwd(
    inputs: dict[str, torch.Tensor],
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    upstream: torch.Tensor,
    *,
    force_per_row: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[tuple[int, int, int]]]:
    leaves = {name: tensor.detach().clone().requires_grad_() for name, tensor in inputs.items()}
    # Match the transposed [B, L, H, E].transpose(1, 2) layout emitted by Inkling2RelativePositionBias.
    pos_bias = leaves["position_bias"].transpose(1, 2).contiguous().transpose(1, 2)
    calls: list[tuple[int, int, int]] = []
    batch_patch = (
        mock.patch.object(kernel, "_can_batch_rows", return_value=False) if force_per_row else contextlib.nullcontext()
    )
    with _kernel_on_cpu(calls), batch_patch:
        out, _ = inkling2_relative_flex_attention(
            None,
            leaves["query"],
            leaves["key"],
            leaves["value"],
            attention_mask,
            scaling=leaves["query"].shape[-1] ** -0.5,
            sliding_window=window,
            position_bias=pos_bias,
            sinks=leaves["sinks"],
            position_ids=position_ids,
        )
        out.float().mul(upstream.float()).sum().backward()
    grads = {name: tensor.grad.detach().clone() for name, tensor in leaves.items()}
    return out.detach(), grads, calls


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(
    ("length", "window", "mask_kind"),
    [
        (48, None, "none"),
        (128, None, "none"),
        (160, 32, "none"),
        (128, 32, "left"),
        (128, None, "right"),
        (128, 32, "all_masked_row"),
        (128, 32, "packed"),
    ],
)
def test_batched_flex_matches_per_row_forward_and_backward(batch, dtype, length, window, mask_kind):
    heads, kv_heads, head_dim, extent = 4, 2, 16, 32
    gen = torch.Generator().manual_seed(17 + batch * 100 + length)
    inputs = {
        "query": torch.randn(batch, heads, length, head_dim, generator=gen, dtype=dtype),
        "key": torch.randn(batch, kv_heads, length, head_dim, generator=gen, dtype=dtype),
        "value": torch.randn(batch, kv_heads, length, head_dim, generator=gen, dtype=dtype),
        "position_bias": torch.randn(batch, heads, length, extent, generator=gen, dtype=dtype) * 0.25,
        "sinks": torch.randn(batch, heads, length, 1, generator=gen, dtype=dtype) * 0.25,
    }
    upstream = torch.randn(batch, length, heads, head_dim, generator=gen, dtype=dtype)
    position_ids, attention_mask = _build_mask_and_positions(batch, length, mask_kind)

    batched_out, batched_grads, batched_calls = _run_attention_fwd_bwd(
        inputs, position_ids, attention_mask, window, upstream, force_per_row=False
    )
    per_row_out, per_row_grads, per_row_calls = _run_attention_fwd_bwd(
        inputs, position_ids, attention_mask, window, upstream, force_per_row=True
    )

    assert len(batched_calls) == 1, f"expected 1 batched FlexAttention call, got {len(batched_calls)}"
    assert batched_calls[0][0] == 1, f"flattened call must keep B=1 for Dynamo graph reuse, got {batched_calls[0]}"
    assert len(per_row_calls) == batch

    atol = 1e-5 if dtype == torch.float32 else 1e-3
    rtol = 1e-5 if dtype == torch.float32 else 1e-3
    torch.testing.assert_close(batched_out, per_row_out, atol=atol, rtol=rtol)
    for name in inputs:
        assert torch.isfinite(batched_grads[name]).all(), f"non-finite gradient for {name}"
        torch.testing.assert_close(batched_grads[name], per_row_grads[name], atol=atol, rtol=rtol)


def test_batched_flex_rejects_mismatched_attention_mask_shape():
    q = torch.randn(2, 4, 32, 16)
    k = torch.randn(2, 2, 32, 16)
    v = torch.randn(2, 2, 32, 16)
    pb = torch.randn(2, 4, 32, 16)
    sinks = torch.randn(2, 4, 32, 1)
    bad_mask = torch.ones(3, 32, dtype=torch.long)
    with pytest.raises(ValueError, match=r"2D padding mask of shape \(2, 32\)"):
        inkling2_relative_flex_attention(None, q, k, v, bad_mask, scaling=0.25, position_bias=pb, sinks=sinks)


def test_warmed_model_has_zero_recompiles_across_batch_sizes_1_2_and_4():
    torch._dynamo.reset()
    try:
        apply_inkling2_patches()
        register_inkling2_relative_flex()
        model = _tiny_inkling2_model(torch.bfloat16).train()
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX

        gen = torch.Generator().manual_seed(42)
        vocab = model.config.vocab_size
        mask_b4 = torch.ones(4, 140, dtype=torch.long)
        mask_b4[2, :11] = 0
        batches = (
            {"input_ids": torch.randint(3, vocab, (1, 160), generator=gen)},
            {"input_ids": torch.randint(3, vocab, (2, 48), generator=gen)},
            {"input_ids": torch.randint(3, vocab, (4, 140), generator=gen), "attention_mask": mask_b4},
        )
        calls: list[tuple[int, int, int]] = []
        with _kernel_on_cpu(calls, compiled_backend=True):
            warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
            assert len(calls) == 2
            with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
                for batch_kwargs in batches:
                    for train in (True, False):
                        calls.clear()
                        with torch.set_grad_enabled(train):
                            logits = model(**batch_kwargs, use_cache=False).logits
                        if train:
                            logits.float().square().mean().backward()
                        assert len(calls) == model.config.num_hidden_layers, (
                            f"expected 1 launch per layer for B={batch_kwargs['input_ids'].shape[0]}, got {len(calls)}"
                        )
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize(
    ("capability", "datacenter_blackwell", "workstation_blackwell", "hopper", "flash", "grouped_mm"),
    [
        ((8, 0), False, False, False, True, False),
        ((8, 9), False, False, False, True, False),
        ((9, 0), False, False, True, True, True),
        ((10, 0), True, False, False, True, True),
        ((10, 3), True, False, False, True, True),
        ((11, 0), True, False, False, True, True),
        ((12, 0), False, True, False, True, True),
        ((12, 1), False, True, False, True, True),
    ],
    ids=lambda c: f"sm{c[0]}{c[1]}" if isinstance(c, tuple) else str(c),
)
def test_hardware_predicates_distinguish_datacenter_and_workstation_blackwell(
    monkeypatch, capability, datacenter_blackwell, workstation_blackwell, hopper, flash, grouped_mm
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    assert hardware.is_blackwell_gpu() is datacenter_blackwell
    assert hardware.is_workstation_blackwell_gpu() is workstation_blackwell
    assert hardware.is_hopper_gpu() is hopper
    assert hardware.supports_flash_attention() is flash
    assert hardware.supports_grouped_mm() is grouped_mm


@pytest.mark.parametrize(
    ("capability", "expected_enabled"),
    [
        ((8, 0), False),
        ((9, 0), False),
        ((10, 0), True),
        ((10, 3), True),
        ((11, 0), True),
        ((12, 0), True),
        ((12, 1), True),
    ],
    ids=lambda c: f"sm{c[0]}{c[1]}" if isinstance(c, tuple) else str(c),
)
def test_dsa_matmul_enabled_on_all_blackwell_including_sm120(monkeypatch, capability, expected_enabled):
    """GLM-5 Next's DSA masked-matmul default is architecture-independent across Blackwell: stock SDPA takes the
    DSA head to its mem-efficient kernel on sm_120 just as on sm_100, so the override stays on there."""
    masked_matmul = _import_triton_backed_module("halo.models.attention.masked_matmul")
    monkeypatch.delenv("HALO_DSA_MATMUL", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    assert masked_matmul.dsa_matmul_enabled() is expected_enabled
    monkeypatch.setenv("HALO_DSA_MATMUL", "0")
    assert masked_matmul.dsa_matmul_enabled() is False
    monkeypatch.setenv("HALO_DSA_MATMUL", "1")
    assert masked_matmul.dsa_matmul_enabled() is True


@pytest.mark.parametrize(
    ("capability", "expected_flash"),
    [
        ((8, 0), "flash_attention_2"),
        ((9, 0), "flash_attention_3"),
        ((10, 0), "flash_attention_4"),
        ((10, 3), "flash_attention_4"),
        ((11, 0), "flash_attention_4"),
        ((12, 0), "flash_attention_2"),
        ((12, 1), "flash_attention_2"),
    ],
    ids=lambda c: f"sm{c[0]}{c[1]}" if isinstance(c, tuple) else str(c),
)
def test_preferred_flash_impl_avoids_fa4_on_sm120(monkeypatch, capability, expected_flash):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    assert selection.preferred_flash_impl() == expected_flash


class _FakeCudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


@pytest.mark.parametrize(
    ("capability", "expected_width"),
    [
        ((9, 0), 1),
        ((10, 0), 256),
        ((10, 3), 256),
        ((11, 0), 1),
        ((12, 0), 256),
    ],
    ids=["sm90", "sm100", "sm103", "sm110", "sm120"],
)
def test_adamw_bf16_tensors_per_launch_by_capability(monkeypatch, capability, expected_width):
    adamw_bf16 = _import_triton_backed_module("halo.optimizers.adamw_bf16")
    adamw_bf16._tensors_per_launch.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
        assert adamw_bf16._tensors_per_launch(torch.device("cuda", 0)) == expected_width
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()


@pytest.mark.parametrize(
    ("capability", "expected_launches", "expected_table_size"),
    [
        ((12, 0), 1, 256),
        ((10, 0), 1, 256),
        ((10, 3), 1, 256),
        ((9, 0), 240, 1),
    ],
    ids=["sm120", "sm100", "sm103", "sm90"],
)
def test_adamw_bf16_batches_240_lora_tensors_into_one_launch_on_sm120(
    monkeypatch, capability, expected_launches, expected_table_size
):
    adamw_bf16 = _import_triton_backed_module("halo.optimizers.adamw_bf16")
    adamw_bf16._tensors_per_launch.cache_clear()
    launches: list[tuple[int, int]] = []
    try:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
        monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
        monkeypatch.setattr(
            adamw_bf16,
            "_launch_fused",
            lambda updates, _idx, _hp, _progs, _scale, _skip, table_size: launches.append((len(updates), table_size)),
        )
        params = [_FakeCudaParameter(torch.zeros(64, dtype=torch.bfloat16)) for _ in range(240)]
        for p in params:
            p.grad = torch.ones_like(p)
        opt = adamw_bf16.AdamWBF16([(f"lora_{i}", p) for i, p in enumerate(params)], lr=1e-4)
        opt.step()
        assert len(launches) == expected_launches
        assert sum(count for count, _ in launches) == 240
        assert {table_size for _, table_size in launches} == {expected_table_size}
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()


@pytest.mark.parametrize(
    ("capability", "smem_optin", "expect_sm100_config"),
    [
        ((9, 0), 232_448, False),
        ((10, 0), 232_448, True),
        ((10, 3), 232_448, True),
        ((12, 0), 101_376, False),
    ],
    ids=["sm90", "sm100", "sm103", "sm120"],
)
def test_block_sparse_attention_selects_safe_config_for_sm120(
    monkeypatch, capability, smem_optin, expect_sm100_config
):
    bsa = _import_triton_backed_module("halo.kernels.block_sparse_attention")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: types.SimpleNamespace(shared_memory_per_block_optin=smem_optin),
    )
    cfg = bsa.launch_configs(torch.device("cuda", 0))
    expected_cfg = bsa.LAUNCH_CONFIGS[10] if expect_sm100_config else bsa.DEFAULT_LAUNCH_CONFIG
    assert cfg == expected_cfg
    assert bsa.block_sparse_unsupported(torch.bfloat16, torch.device("cuda", 0), 128, 16, 2, 4) is None

    # Negative control: SM100's keys=64, stages=2 config exceeds SM120's 99 KiB opt-in SMEM at head_dim=128.
    if capability == (12, 0):
        monkeypatch.setattr(bsa, "launch_configs", lambda device: bsa.LAUNCH_CONFIGS[10])
        reason = bsa.block_sparse_unsupported(torch.bfloat16, torch.device("cuda", 0), 128, 16, 2, 4)
        assert reason is not None and "shared memory" in reason


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_gpu_batched_relative_flex_parity_and_launch_count():
    """Verify batched FlexAttention forward/backward parity, 1-vs-B launch count, and timing on CUDA GPU 0."""
    device = torch.device("cuda", 0)
    batch, heads, kv_heads, length, head_dim, extent = 4, 24, 4, 1024, 128, 1024
    gen = torch.Generator(device=device).manual_seed(123)
    base_inputs = {
        "query": torch.randn(batch, heads, length, head_dim, device=device, dtype=torch.bfloat16, generator=gen),
        "key": torch.randn(batch, kv_heads, length, head_dim, device=device, dtype=torch.bfloat16, generator=gen),
        "value": torch.randn(batch, kv_heads, length, head_dim, device=device, dtype=torch.bfloat16, generator=gen),
        "position_bias": (
            torch.randn(batch, length, heads, extent, device=device, dtype=torch.bfloat16, generator=gen) * 0.1
        ).transpose(1, 2),
        "sinks": torch.randn(batch, heads, length, 1, device=device, dtype=torch.bfloat16, generator=gen) * 0.1,
    }
    upstream = torch.randn(batch, length, heads, head_dim, device=device, dtype=torch.bfloat16, generator=gen)
    position_ids = torch.arange(length, device=device).unsqueeze(0)

    def _run(force_per_row: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor], int, float]:
        leaves = {k: v.detach().clone().requires_grad_() for k, v in base_inputs.items()}
        real_flex = kernel._compiled_flex
        launch_count = 0

        def counting_flex(*args, **kwargs):
            nonlocal launch_count
            launch_count += 1
            return real_flex(*args, **kwargs)

        batch_patch = (
            mock.patch.object(kernel, "_can_batch_rows", return_value=False)
            if force_per_row
            else contextlib.nullcontext()
        )
        with mock.patch.object(kernel, "_compiled_flex", counting_flex), batch_patch:
            out, _ = inkling2_relative_flex_attention(
                None,
                leaves["query"],
                leaves["key"],
                leaves["value"],
                None,
                scaling=head_dim**-0.5,
                position_bias=leaves["position_bias"],
                sinks=leaves["sinks"],
                position_ids=position_ids,
            )
            out.float().mul(upstream.float()).sum().backward()
            torch.cuda.synchronize(device)

            for tensor in leaves.values():
                tensor.grad = None
            launch_count = 0
            start = time.perf_counter()
            out, _ = inkling2_relative_flex_attention(
                None,
                leaves["query"],
                leaves["key"],
                leaves["value"],
                None,
                scaling=head_dim**-0.5,
                position_bias=leaves["position_bias"],
                sinks=leaves["sinks"],
                position_ids=position_ids,
            )
            out.float().mul(upstream.float()).sum().backward()
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - start) * 1e3
        grads = {k: v.grad.detach().clone() for k, v in leaves.items()}
        return out.detach(), grads, launch_count, elapsed_ms

    batched_out, batched_grads, batched_launches, batched_ms = _run(force_per_row=False)
    per_row_out, per_row_grads, per_row_launches, per_row_ms = _run(force_per_row=True)

    assert batched_launches == 1, f"expected 1 batched launch, got {batched_launches}"
    assert per_row_launches == batch, f"expected {batch} per-row launches, got {per_row_launches}"
    torch.testing.assert_close(batched_out, per_row_out, atol=1e-2, rtol=1e-2)
    for name in base_inputs:
        rel_err = (
            (batched_grads[name] - per_row_grads[name]).float().norm() / per_row_grads[name].float().norm()
        ).item()
        assert rel_err < 1e-2, f"{name} grad relative error {rel_err:.2e} exceeded 1e-2"
    print(
        f"[GPU FlexAttention B={batch} L={length}] batched={batched_ms:.2f}ms (1 launch) "
        f"vs per_row={per_row_ms:.2f}ms ({batch} launches)"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_gpu_adamw_bf16_multitensor_parity_and_launch_count():
    """Verify AdamWBF16 multi-tensor launch matches single-tensor launch bit-for-bit on CUDA GPU 0."""
    adamw_bf16 = _import_triton_backed_module("halo.optimizers.adamw_bf16")
    device = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(device)
    gen = torch.Generator(device=device).manual_seed(99)
    # 240 LoRA-sized bf16 tensors (~7.7M params total, matching Inkling-2-Mini attention LoRA).
    shapes = [(16, 2304) if i % 2 == 0 else (2304, 16) for i in range(240)]
    base_params = [torch.randn(s, device=device, dtype=torch.bfloat16, generator=gen) * 0.02 for s in shapes]
    grads = [torch.randn(s, device=device, dtype=torch.bfloat16, generator=gen) * 0.01 for s in shapes]

    fused_params = [nn.Parameter(t.clone()) for t in base_params]
    single_params = [nn.Parameter(t.clone()) for t in base_params]
    for fp, sp, g in zip(fused_params, single_params, grads, strict=True):
        fp.grad = g.clone()
        sp.grad = g.clone()

    fused_opt = adamw_bf16.AdamWBF16([(f"lora_{i}", p) for i, p in enumerate(fused_params)], lr=1e-4)
    single_opt = adamw_bf16.AdamWBF16([(f"lora_{i}", p) for i, p in enumerate(single_params)], lr=1e-4)

    real_launch = adamw_bf16._launch_fused
    fused_launches = 0

    def counting_launch(*args, **kwargs):
        nonlocal fused_launches
        fused_launches += 1
        return real_launch(*args, **kwargs)

    with mock.patch.object(adamw_bf16, "_launch_fused", counting_launch):
        fused_opt.step()
    torch.cuda.synchronize(device)

    adamw_bf16._tensors_per_launch.cache_clear()
    try:
        with mock.patch.object(adamw_bf16, "_tensors_per_launch", return_value=1):
            single_opt.step()
        torch.cuda.synchronize(device)
    finally:
        adamw_bf16._tensors_per_launch.cache_clear()

    if cap in {(10, 0), (10, 3), (12, 0)}:
        assert fused_launches == 1, f"expected 1 multi-tensor launch on sm_{cap[0]}{cap[1]}, got {fused_launches}"
    for i, (fp, sp) in enumerate(zip(fused_params, single_params, strict=True)):
        assert torch.equal(fp.detach(), sp.detach()), (
            f"param {i} diverged between multi-tensor and single-tensor launch"
        )
        assert torch.equal(fused_opt.state[fp]["exp_avg"], single_opt.state[sp]["exp_avg"]), f"exp_avg {i} diverged"
        assert torch.equal(fused_opt.state[fp]["exp_avg_sq"], single_opt.state[sp]["exp_avg_sq"]), (
            f"exp_avg_sq {i} diverged"
        )
    print(f"[GPU AdamWBF16 sm_{cap[0]}{cap[1]}] 240 LoRA tensors stepped in {fused_launches} launch(es), bit-exact")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
