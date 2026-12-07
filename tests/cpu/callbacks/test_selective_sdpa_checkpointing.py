"""Selective SDPA checkpointing preserves exact replay at the checkpoint input's original precision."""

import copy
import functools
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks import gradient_checkpointing_plan as callback_module
from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback, MemoryReader
from halo.kernels.coat_actcomp import CoatActCompStats, coat_actcomp_context, collect_protected_storage_ptrs
from halo.models import gradient_checkpointing_plan as plan_module
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import (
    SELECTIVE_SDPA_RESERVE_BYTES,
    PlanContext,
    StepMemory,
    apply_selective_sdpa_checkpointing,
    resolve_selective_sdpa_layer_limit,
    selective_sdpa_layer_bytes,
)

GIB = 2**30


class _AttentionCalls(TorchDispatchMode):
    calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default:
            self.calls += 1
        return func(*args, **(kwargs or {}))


class _DecoderLayer(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(128)
        self.qkv = nn.Linear(128, 384, bias=False)
        self.o = nn.Linear(128, 128, bias=False)
        self.up = nn.Linear(128, 256, bias=False)
        self.down = nn.Linear(256, 128, bias=False)
        self.gradient_checkpointing = True
        self._gradient_checkpointing_func = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=False))

    def forward(self, x):
        q, k, v = (t.unflatten(-1, (4, 32)).transpose(1, 2) for t in self.qkv(self.norm(x)).chunk(3, -1))
        y = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(-2))
        return y + self.down(F.silu(self.up(y)))


def _value_and_grads(layer, inputs, *, control=False):
    x = inputs.clone().requires_grad_()
    other = inputs.clone().requires_grad_()
    calls, stats = _AttentionCalls(), CoatActCompStats()
    protected = collect_protected_storage_ptrs(layer)
    if control:
        protected = protected | {x.untyped_storage().data_ptr()}
    with (
        sdpa_kernel(SDPBackend.FLASH_ATTENTION),
        calls,
        coat_actcomp_context(layer, min_numel=1, stats=stats, protected_storage_ptrs=protected),
    ):
        out = layer(x)
        loss = out.float().square().mean() + other.square().float().mean()
        loss.backward()
    return loss.detach(), [p.grad for p in layer.parameters()], calls.calls, stats.packed_count


def test_selective_sdpa_runs_once_and_matches_loss_and_all_gradients_under_coat(monkeypatch):
    monkeypatch.setattr(plan_module, "SELECTIVE_SDPA_MIN_SEQUENCE_LENGTH", 32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        model = _DecoderLayer().to(torch.bfloat16)
        inputs = torch.randn(1, 32, 128, dtype=torch.bfloat16)
    selected = copy.deepcopy(model)
    apply_selective_sdpa_checkpointing([selected], max_batch_size=1, max_length=32)
    rounded = _value_and_grads(copy.deepcopy(model), inputs)
    ref = _value_and_grads(model, inputs, control=True)
    got = _value_and_grads(selected, inputs)
    assert (rounded[2], ref[2], got[2]) == (2, 2, 1)
    assert (rounded[3], ref[3], got[3]) == (2, 1, 1)
    assert torch.equal(rounded[0], ref[0]) and torch.equal(ref[0], got[0])
    assert not all(torch.equal(a, b) for a, b in zip(rounded[1], got[1], strict=True))
    assert all(torch.equal(a, b) for a, b in zip(ref[1], got[1], strict=True))


@pytest.mark.parametrize(("batch", "seq", "forwards"), [(1, 4095, 2), (1, 4096, 1), (1, 4097, 2), (2, 4096, 2)])
def test_selective_sdpa_respects_runtime_sequence_and_batch_bounds(batch, seq, forwards):
    layer = _DecoderLayer().to(torch.bfloat16)
    apply_selective_sdpa_checkpointing([layer], max_batch_size=1, max_length=4096)
    layer.gradient_checkpointing = False
    # Keep attention small while exercising the checkpoint wrapper with real sequence bounds.
    x = torch.zeros(batch, seq, 128, dtype=torch.bfloat16, requires_grad=True)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), _AttentionCalls() as calls:
        out = layer._gradient_checkpointing_func(lambda hidden: layer.forward(hidden[:, :4]), x)
        out.float().square().mean().backward()
    assert calls.calls == forwards


def test_selective_sdpa_prices_lse_padding_and_uncompressed_input():
    shape = {"batch_size": 2, "seq_len": 4097, "heads": 3, "head_dim": 9, "hidden_size": 128}
    sdpa_bytes = 2 * 3 * (4097 * 16 * 2 + 4128 * 4)
    assert selective_sdpa_layer_bytes(**shape, coat=False) == sdpa_bytes
    assert selective_sdpa_layer_bytes(**shape, coat=True) == sdpa_bytes + 2 * 4097 * (128 - 4 * 4)


def test_selective_sdpa_never_spends_the_reserve_or_reserved_memory():
    step = StepMemory(8 * GIB, 8 * GIB, 8 * GIB, 0, 0, 10 * GIB, GIB)
    reserve = SELECTIVE_SDPA_RESERVE_BYTES
    args = {
        "layers": 3,
        "per_layer_bytes": GIB,
        "budget_bytes": step.peak + reserve + 2 * GIB,
        "total_device_bytes": 20 * GIB,
    }
    assert resolve_selective_sdpa_layer_limit(step, **args) == 2
    assert resolve_selective_sdpa_layer_limit(step, **(args | {"layers": 1})) == 1
    assert resolve_selective_sdpa_layer_limit(step, **(args | {"budget_bytes": step.peak + reserve + GIB - 1})) == 0
    assert resolve_selective_sdpa_layer_limit(replace(step, reserved_peak=16 * GIB), **args) == 0


@pytest.mark.parametrize(
    ("mode", "step3_peak", "expected"), [(None, 8 * GIB, 2), ("auto", 16 * GIB, 4), ("off", 8 * GIB, 4)]
)
def test_callback_uses_step_three_peak_under_the_applied_policy(monkeypatch, tmp_path, mode, step3_peak, expected):
    monkeypatch.setattr(plan_module, "SELECTIVE_SDPA_MIN_SEQUENCE_LENGTH", 32)
    monkeypatch.setattr(callback_module, "SELECTIVE_SDPA_MIN_SEQUENCE_LENGTH", 32)
    if mode is None:
        monkeypatch.delenv("HALO_SKIP_CKPT_ATTN_RECOMPUTE", raising=False)
    else:
        monkeypatch.setenv("HALO_SKIP_CKPT_ATTN_RECOMPUTE", mode)
    model = nn.Module()
    model.layers = nn.ModuleList(_DecoderLayer().to(torch.bfloat16) for _ in range(2))
    model.config = SimpleNamespace(attention_dropout=0, head_dim=32, hidden_size=128, num_attention_heads=4)
    reader = MemoryReader(lambda: 0, lambda: peak, lambda: peak, lambda: None, lambda: 0)
    context = PlanContext(
        num_layers=2,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=True,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=False,
        fingerprint={"model_type": "qwen3", "max_length": 32, "per_device_train_batch_size": 1},
        attn_implementation="sdpa",
        world_size=1,
    )
    callback = GradientCheckpointingPlanCallback(context, total_device_bytes=20 * GIB, reader=reader)
    args = SimpleNamespace(output_dir=tmp_path)
    state = SimpleNamespace(global_step=0)
    x = torch.zeros(1, 32, 128, dtype=torch.bfloat16, requires_grad=True)
    counts = []
    for peak in (19 * GIB, 19 * GIB, step3_peak, step3_peak):
        model.zero_grad(set_to_none=True)
        callback.on_step_begin(args, state, None, model=model)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), _AttentionCalls() as calls:
            model.layers[1](model.layers[0](x)).float().mean().backward()
        counts.append(calls.calls)
        state.global_step += 1
        callback.on_step_end(args, state, None, model=model)
    assert counts == [4, 4, 4, expected]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
