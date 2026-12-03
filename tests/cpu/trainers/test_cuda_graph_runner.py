"""CPU unit tests and CUDA parity/speedup tests for ``halo.trainers.cuda_graph_runner``."""

from __future__ import annotations

import contextlib
import copy
import functools
import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.masking_utils as masking_utils

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.kernels.zero_sync_ce import is_zero_sync_ce_active
from halo.models.gradient_checkpointing import _declares_non_reentrant, scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, apply_checkpointing_policy
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.trainers.cuda_graph_runner import (
    CudaGraphSftRunner,
    GraphShapeKey,
    _CapturedGraph,
    _checkpointing_signature,
    _compute_static_loss_metrics,
    _copy_static_inputs,
    _dropout_checkpointing_conflict,
    _graph_capture_context,
    _prepare_grad_buffers_for_replay,
    _preserve_moe_router_counters,
    _record_replayed_loss_metrics,
    _StaticLossMetrics,
    apply_regional_compile,
    build_cuda_graph_runner,
    cuda_graph_sft_enabled,
    regional_compile_enabled,
    resolve_batch_graph_key,
    resolve_cuda_graph_eligibility,
    supports_cuda_graph_for_trainer,
)
from halo.trainers.metrics.world_metrics import WorldMetrics


def _make_args(**overrides) -> SimpleNamespace:
    base = {
        "n_gpu": 1,
        "torch_compile": False,
        "packing": False,
        "padding_free": False,
        "activation_offloading": False,
        "fp16": False,
        "bf16": True,
        "optim": "adamw_torch_fused",
        "use_liger_kernel": False,
        "loss_type": "nll",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _make_parallelism(**overrides) -> SimpleNamespace:
    base = {
        "world_size": 1,
        "stage_world_size": 1,
        "has_ep_group": False,
        "is_cp_mode": False,
        "is_tp_mode": False,
        "is_pp_mode": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class _TinyRMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class LigerRMSNorm(nn.Module):
    """Stub mimicking a Liger module that regional compile must leave unwrapped."""

    def __init__(self, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class _TinyMessageGate(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.norm = _TinyRMSNorm(hidden)
        self.proj = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, hidden: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.norm(hidden), self.norm(message)], dim=-1)
        gate = torch.tanh(self.proj(cat))
        return (1.0 - gate) * hidden + gate * message


class _TinyLoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 4):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        for param in self.base.parameters():
            param.requires_grad = False
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)


class _TinyDenseBlock(nn.Module):
    def __init__(self, hidden: int, rank: int = 4):
        super().__init__()
        self.norm1 = _TinyRMSNorm(hidden)
        self.q_proj = _TinyLoRALinear(hidden, hidden, rank=rank)
        self.k_proj = _TinyLoRALinear(hidden, hidden, rank=rank)
        self.v_proj = _TinyLoRALinear(hidden, hidden, rank=rank)
        self.o_proj = _TinyLoRALinear(hidden, hidden, rank=rank)
        self.norm2 = _TinyRMSNorm(hidden)
        self.gate_proj = _TinyLoRALinear(hidden, hidden * 2, rank=rank)
        self.up_proj = _TinyLoRALinear(hidden, hidden * 2, rank=rank)
        self.down_proj = _TinyLoRALinear(hidden * 2, hidden, rank=rank)
        # LoRA-style dropout, inactive by default; tests set ``p`` to exercise the dropout eligibility paths. It is
        # applied inside ``_body`` so a non-zero rate really enters the captured forward.
        self.dropout = nn.Dropout(0.0)
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = None

    def _body(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True)
        x = x + self.o_proj(attn.squeeze(1))
        h2 = self.norm2(x)
        x = x + self.down_proj(self.dropout(F.silu(self.gate_proj(h2)) * self.up_proj(h2)))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and self._gradient_checkpointing_func is not None:
            return self._gradient_checkpointing_func(self._body, x)
        return self._body(x)


class _TinyDenseLoRALM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, layers: int = 4, rank: int = 4):
        super().__init__()
        self.config = SimpleNamespace(attention_dropout=0.0, hidden_dropout=0.0)
        self.embed = nn.Embedding(vocab, hidden)
        self.embed.weight.requires_grad = False
        self.layers = nn.ModuleList([_TinyDenseBlock(hidden, rank=rank) for _ in range(layers)])
        self.norm = _TinyRMSNorm(hidden)
        self.norm.weight.requires_grad = False
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight.requires_grad = False

    def set_gradient_checkpointing(self, enabled: bool, *, use_reentrant: bool = False) -> None:
        fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant)
        for layer in self.layers:
            layer.gradient_checkpointing = enabled
            layer._gradient_checkpointing_func = fn if enabled else None

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        num_items_in_batch: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs,
    ):
        del attention_mask, position_ids, use_cache, kwargs
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        logits = self.lm_head(self.norm(h))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            if num_items_in_batch is not None:
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                ) / num_items_in_batch.to(dtype=torch.float32)
            else:
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="mean",
                )
        return SimpleNamespace(loss=loss, logits=logits)


class _TinyAuxLoRALM(_TinyDenseLoRALM):
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs):
        outputs = super().forward(input_ids, labels=labels, **kwargs)
        if labels is not None:
            outputs.aux_loss = self.layers[0].q_proj.lora_A.square().mean()
        return outputs


class _TinyLoopedMoELM(nn.Module):
    """Looped MoE stack mirroring Inkling-2-Mini (shared looped blocks, message gate, static top-k MoE, LoRA)."""

    def __init__(self, vocab: int = 64, hidden: int = 32, num_experts: int = 4, num_loops: int = 3):
        super().__init__()
        self.config = SimpleNamespace(attention_dropout=0.0, hidden_dropout=0.0)
        self.num_loops = num_loops
        self.embed = nn.Embedding(vocab, hidden)
        self.embed.weight.requires_grad = False
        self.attn_blocks = nn.ModuleList([_TinyDenseBlock(hidden, rank=4) for _ in range(2)])
        self.message_gate = _TinyMessageGate(hidden)
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.router.weight.requires_grad = False
        self.experts_w1 = nn.Parameter(torch.randn(num_experts, hidden, hidden) * 0.05, requires_grad=False)
        self.experts_w2 = nn.Parameter(torch.randn(num_experts, hidden, hidden) * 0.05, requires_grad=False)
        self.norm = _TinyRMSNorm(hidden)
        self.norm.weight.requires_grad = False
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight.requires_grad = False

    def set_gradient_checkpointing(self, enabled: bool, *, use_reentrant: bool = True) -> None:
        fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant)
        for layer in self.attn_blocks:
            layer.gradient_checkpointing = enabled
            layer._gradient_checkpointing_func = fn if enabled else None

    def _static_moe(self, h: torch.Tensor) -> torch.Tensor:
        # Router input stays at the run dtype to match the cast weight; the softmax upcasts after the matmul.
        probs = torch.softmax(self.router(h).float(), dim=-1).to(h.dtype)
        # Static-shape expert combination (no torch.nonzero / dynamic shapes).
        projected = torch.einsum("bsh,ehk->bsek", h, self.experts_w1)
        activated = F.silu(projected)
        expert_out = torch.einsum("bsek,ekh->bseh", activated, self.experts_w2)
        return (expert_out * probs.unsqueeze(-1)).sum(dim=-2)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        num_items_in_batch: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs,
    ):
        del attention_mask, position_ids, use_cache, kwargs
        h = self.embed(input_ids)
        if self.training:
            # Matches reentrant checkpoint requirement when embedding is frozen.
            h = h.detach().requires_grad_()
        prev = h
        for loop_idx in range(self.num_loops):
            if loop_idx > 0:
                h = self.message_gate(h, prev)
            prev = h
            for blk in self.attn_blocks:
                h = blk(h)
                h = h + self._static_moe(h)
        logits = self.lm_head(self.norm(h))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum" if num_items_in_batch is not None else "mean",
            )
            if num_items_in_batch is not None:
                loss = loss / num_items_in_batch.to(dtype=torch.float32)
        return SimpleNamespace(loss=loss, logits=logits)


class _StubEPLayer(nn.Module):
    """Minimal structural EP-layer double for testing EP1 vs EP>1 eligibility gates on CPU."""

    def __init__(
        self, *, ep_size: int = 1, expert_tp_size: int = 1, grouped_mm: bool = True, bias_active: bool = False
    ):
        super().__init__()
        self.ep_config = SimpleNamespace(ep_size=ep_size, expert_tp_size=expert_tp_size)
        self.ep_size = ep_size
        self.expert_tp_size = expert_tp_size
        self._use_grouped_mm = grouped_mm
        self._capture_routing = False
        self._forced_topk_indices = None
        self.weight = nn.Parameter(torch.randn(4, 4))
        if bias_active:
            setattr(self, BALANCING_BIASES_ATTR, torch.zeros(4))

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        return hidden_states


class _FakeTrainer:
    """Minimal trainer double implementing the seam CudaGraphSftRunner calls."""

    RECORDS_LOSS_METRICS = True

    def __init__(self, model: nn.Module, *, ga_steps: int = 1, model_accepts_loss_kwargs: bool = True):
        self.model = model
        self.args = _make_args()
        self.optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
        self.current_gradient_accumulation_steps = ga_steps
        self.loss_is_scaled_for_ga = None
        self.model_accepts_loss_kwargs = model_accepts_loss_kwargs
        self.compute_loss_func = None
        self.aux_loss_enabled = False
        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

    def _prepare_inputs(self, inputs: dict) -> dict:
        device = next(self.model.parameters()).device
        return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

    def _add_trl_forward_inputs(self, inputs: dict, prediction_loss_only) -> None:
        del inputs, prediction_loss_only

    def compute_loss_context_manager(self):
        return contextlib.nullcontext()

    def _forward_sft_loss(
        self,
        model,
        inputs,
        *,
        num_items_in_batch=None,
        record_metrics: bool = False,
        accumulation_divisor: torch.Tensor | None = None,
    ):
        del record_metrics
        call_inputs = dict(inputs)
        if self.model_accepts_loss_kwargs and num_items_in_batch is not None:
            call_inputs["num_items_in_batch"] = num_items_in_batch
        outputs = model(**call_inputs)
        loss = outputs.loss
        aux_loss = getattr(outputs, "aux_loss", None)
        if self.aux_loss_enabled and aux_loss is not None and num_items_in_batch is not None:
            divisor = (
                self.current_gradient_accumulation_steps if accumulation_divisor is None else accumulation_divisor
            )
            loss = loss + aux_loss / divisor
        return loss, outputs

    def eager_step(self, model, inputs, num_items_in_batch=None) -> torch.Tensor:
        prepared = self._prepare_inputs(inputs)
        loss, outputs = self._forward_sft_loss(model, prepared, num_items_in_batch=num_items_in_batch)
        if not (self.model_accepts_loss_kwargs and num_items_in_batch is not None):
            loss = loss / self.current_gradient_accumulation_steps
        loss.backward()
        metrics = _compute_static_loss_metrics(outputs, prepared.get("labels"))
        _record_replayed_loss_metrics(
            self._loss_metrics["train"], metrics, attended_tokens=prepared["input_ids"].numel()
        )
        return loss.detach()


class _FakeReplayGraph:
    def __init__(self, fn):
        self._fn = fn

    def replay(self):
        self._fn()


def _install_cpu_fake_capture(
    target_runner: CudaGraphSftRunner, trainer: _FakeTrainer, *, fail_batch_size: int | None = None
):
    """Install a CPU closure double for capture: replay re-runs forward/backward through the same static buffers."""

    def _fake_try_capture(key, model, inputs, *, trainable, num_items_in_batch, drop_mask):
        if fail_batch_size is not None and key.batch_size == fail_batch_size:
            target_runner.capture_failures += 1
            target_runner._failed_keys.add(key)
            return None
        static_inputs = target_runner._build_static_inputs(
            model, inputs, key, drop_mask=drop_mask, device=torch.device("cpu")
        )
        if isinstance(num_items_in_batch, torch.Tensor):
            static_num_items = num_items_in_batch.detach().clone()
        elif num_items_in_batch is not None:
            static_num_items = torch.tensor(num_items_in_batch, dtype=torch.float32)
        else:
            static_num_items = None
        ga_steps = trainer.current_gradient_accumulation_steps
        static_loss_scale = torch.tensor(1.0 if key.loss_is_scaled_for_ga else 1.0 / ga_steps)
        static_ga_divisor = torch.tensor(float(ga_steps))
        grad_params = list(trainable)
        grad_buffers = [torch.zeros_like(p) for p in grad_params]
        state: dict = {"loss": torch.zeros(())}

        def _fwd():
            loss, metrics = target_runner._forward_and_scale(
                model,
                static_inputs,
                static_num_items=static_num_items,
                static_loss_scale=static_loss_scale,
                static_ga_divisor=static_ga_divisor,
                loss_is_scaled_for_ga=key.loss_is_scaled_for_ga,
            )
            state["raw_loss"] = loss
            state["loss"].copy_(loss.detach())
            entry.static_metrics = metrics

        def _bwd():
            state["raw_loss"].backward()

        entry = _CapturedGraph(
            key=key,
            pool=None,
            fwd_graph=_FakeReplayGraph(_fwd),
            bwd_graph=_FakeReplayGraph(_bwd),
            static_inputs=static_inputs,
            static_num_items=static_num_items,
            static_loss_scale=static_loss_scale,
            static_ga_divisor=static_ga_divisor,
            cached_ga_steps=ga_steps,
            checkpoint_signature=_checkpointing_signature(model),
            static_loss=state["loss"],
            static_metrics=_StaticLossMetrics(),
            grad_params=grad_params,
            grad_buffers=grad_buffers,
        )
        return entry

    return _fake_try_capture


def test_env_flag_toggles(monkeypatch):
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)
    monkeypatch.delenv("HALO_CUDA_GRAPH_REGIONAL_COMPILE", raising=False)
    assert cuda_graph_sft_enabled() is True
    assert regional_compile_enabled() is False

    monkeypatch.setenv("HALO_CUDA_GRAPH_SFT", "0")
    monkeypatch.setenv("HALO_CUDA_GRAPH_REGIONAL_COMPILE", "1")
    assert cuda_graph_sft_enabled() is False
    assert regional_compile_enabled() is True

    model = _TinyDenseLoRALM()
    verdict = resolve_cuda_graph_eligibility(model, _make_args(), _make_parallelism(), require_cuda=False)
    assert not verdict.eligible
    assert "HALO_CUDA_GRAPH_SFT=0" in verdict.reason


def test_eligibility_gates_accept_dense_lora_and_ep1_grouped_mm(monkeypatch):
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)
    dense = _TinyDenseLoRALM()
    verdict = resolve_cuda_graph_eligibility(dense, _make_args(), _make_parallelism(), require_cuda=False)
    assert verdict.eligible, verdict.reason

    ep1 = _StubEPLayer(ep_size=1, expert_tp_size=1, grouped_mm=True, bias_active=False)
    verdict_ep1 = resolve_cuda_graph_eligibility(ep1, _make_args(), _make_parallelism(), require_cuda=False)
    assert verdict_ep1.eligible, verdict_ep1.reason


@pytest.mark.parametrize(
    ("args_kw", "par_kw", "extra_kw", "expected_substr"),
    [
        ({}, {"world_size": 2}, {}, "world_size"),
        ({}, {"has_ep_group": True}, {}, "Expert Parallelism"),
        ({}, {"is_cp_mode": True}, {}, "Context Parallelism"),
        ({}, {"is_tp_mode": True}, {}, "Tensor Parallelism"),
        ({}, {"is_pp_mode": True}, {}, "Pipeline Parallelism"),
        ({}, {}, {"fsdp_wrapped": True}, "FSDP2"),
        ({}, {}, {"qlora_grad_sync": True}, "QLoRA"),
        ({"n_gpu": 2}, {}, {}, "DataParallel"),
        ({"torch_compile": True}, {}, {}, "torch_compile"),
        ({"packing": True}, {}, {}, "packing"),
        ({"padding_free": True}, {}, {}, "padding_free"),
        ({"activation_offloading": True}, {}, {}, "activation_offloading"),
        ({"fp16": True}, {}, {}, "fp16"),
        ({"optim": "lomo"}, {}, {}, "lomo"),
        ({}, {}, {"label_smoother": object()}, "label_smoother"),
    ],
)
def test_eligibility_gates_reject_unsafe_configs(monkeypatch, args_kw, par_kw, extra_kw, expected_substr):
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)
    model = _TinyDenseLoRALM()
    verdict = resolve_cuda_graph_eligibility(
        model, _make_args(**args_kw), _make_parallelism(**par_kw), require_cuda=False, **extra_kw
    )
    assert not verdict.eligible
    assert expected_substr in verdict.reason


def test_eligibility_gates_reject_dropout_ep_loop_and_dynamic_moe(monkeypatch):
    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)

    # Dropout outside any gradient-checkpointed module is capture-safe: CUDA graphs track the Philox RNG, and
    # autograd saves the mask the backward graph reads back, so no recompute can desynchronize it.
    drop_model = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.1))
    v_drop = resolve_cuda_graph_eligibility(drop_model, _make_args(), _make_parallelism(), require_cuda=False)
    assert v_drop.eligible, v_drop.reason

    # Config-level dropout with no checkpointed layers arms cleanly (Qwen3 LoRA recipes carry lora_dropout=0.05
    # while the checkpointing plan skips every layer).
    cfg_free = _TinyDenseLoRALM()
    cfg_free.config.attention_dropout = 0.05
    v_free = resolve_cuda_graph_eligibility(cfg_free, _make_args(), _make_parallelism(), require_cuda=False)
    assert v_free.eligible, v_free.reason

    # The same dropout inside gradient-checkpointed layers is rejected: the backward recompute's redrawn mask can
    # never match the forward replay's draw.
    cfg_drop = _TinyDenseLoRALM()
    cfg_drop.config.attention_dropout = 0.05
    cfg_drop.set_gradient_checkpointing(True)
    v_cfg = resolve_cuda_graph_eligibility(cfg_drop, _make_args(), _make_parallelism(), require_cuda=False)
    assert not v_cfg.eligible and "attention_dropout" in v_cfg.reason

    # A dropout module inside a checkpointed layer is rejected even with a dropout-free config.
    inner_drop = _TinyDenseLoRALM()
    inner_drop.layers[0].dropout.p = 0.05
    inner_drop.set_gradient_checkpointing(True)
    v_inner = resolve_cuda_graph_eligibility(inner_drop, _make_args(), _make_parallelism(), require_cuda=False)
    assert not v_inner.eligible and "dropout" in v_inner.reason

    # The same module placement is capture-safe once checkpointing is off.
    inner_drop.set_gradient_checkpointing(False)
    v_inner_off = resolve_cuda_graph_eligibility(inner_drop, _make_args(), _make_parallelism(), require_cuda=False)
    assert v_inner_off.eligible, v_inner_off.reason

    ep_loop = _StubEPLayer(ep_size=1, grouped_mm=False)
    v_loop = resolve_cuda_graph_eligibility(ep_loop, _make_args(), _make_parallelism(), require_cuda=False)
    assert not v_loop.eligible and "grouped_mm=False" in v_loop.reason

    ep_bias = _StubEPLayer(ep_size=1, grouped_mm=True, bias_active=True)
    v_bias = resolve_cuda_graph_eligibility(ep_bias, _make_args(), _make_parallelism(), require_cuda=False)
    assert not v_bias.eligible and "bias-update" in v_bias.reason

    ep_multi = _StubEPLayer(ep_size=2, grouped_mm=True)
    v_multi = resolve_cuda_graph_eligibility(ep_multi, _make_args(), _make_parallelism(), require_cuda=False)
    assert not v_multi.eligible and "ep_size=2" in v_multi.reason

    # Unpatched HF Inkling2LoopExperts triggers dynamic torch.nonzero gate.
    Inkling2LoopExperts = type("Inkling2LoopExperts", (nn.Module,), {})
    dynamic_moe = nn.Sequential(nn.Linear(4, 4), Inkling2LoopExperts())
    v_dyn = resolve_cuda_graph_eligibility(dynamic_moe, _make_args(), _make_parallelism(), require_cuda=False)
    assert not v_dyn.eligible and "Inkling2LoopExperts" in v_dyn.reason


def test_batch_graph_key_and_mask_handling():
    ids = torch.randint(0, 64, (2, 16))
    labels = ids.clone()
    full_mask = torch.ones_like(ids)
    padded_mask = full_mask.clone()
    padded_mask[0, -1] = 0

    key_none, drop_none = resolve_batch_graph_key(
        {"input_ids": ids, "labels": labels}, num_items_in_batch=torch.tensor(30.0), loss_is_scaled_for_ga=True
    )
    key_full, drop_full = resolve_batch_graph_key(
        {"input_ids": ids, "labels": labels, "attention_mask": full_mask},
        num_items_in_batch=torch.tensor(30.0),
        loss_is_scaled_for_ga=True,
    )
    assert isinstance(key_none, GraphShapeKey)
    assert drop_none is False
    assert key_full == key_none
    assert drop_full is True

    # Padded mask must fall back to eager.
    assert resolve_batch_graph_key(
        {"input_ids": ids, "labels": labels, "attention_mask": padded_mask},
        num_items_in_batch=torch.tensor(29.0),
        loss_is_scaled_for_ga=True,
    ) == (None, False)

    # Contiguous position_ids are accepted; restarted (packed) position_ids fall back to eager.
    good_pos = torch.arange(16).unsqueeze(0).expand(2, -1)
    restarted_pos = good_pos.clone()
    restarted_pos[0, 8:] = torch.arange(8)
    assert (
        resolve_batch_graph_key(
            {"input_ids": ids, "labels": labels, "position_ids": good_pos},
            num_items_in_batch=None,
            loss_is_scaled_for_ga=False,
        )[0]
        is not None
    )
    assert resolve_batch_graph_key(
        {"input_ids": ids, "labels": labels, "position_ids": restarted_pos},
        num_items_in_batch=None,
        loss_is_scaled_for_ga=False,
    ) == (None, False)

    # Extra multimodal / varlen keys fall back to eager.
    assert resolve_batch_graph_key(
        {"input_ids": ids, "labels": labels, "pixel_values": torch.randn(1, 3, 4, 4)},
        num_items_in_batch=None,
        loss_is_scaled_for_ga=False,
    ) == (None, False)

    # Distinct shapes produce distinct keys.
    ids_small = torch.randint(0, 64, (1, 16))
    key_small, _ = resolve_batch_graph_key(
        {"input_ids": ids_small, "labels": ids_small},
        num_items_in_batch=torch.tensor(15.0),
        loss_is_scaled_for_ga=True,
    )
    assert key_small != key_none


def test_static_input_copy_preserves_addresses():
    static_inputs = {
        "input_ids": torch.zeros((2, 8), dtype=torch.long),
        "labels": torch.zeros((2, 8), dtype=torch.long),
    }
    static_num_items = torch.zeros((), dtype=torch.float32)
    ptrs = (static_inputs["input_ids"].data_ptr(), static_inputs["labels"].data_ptr(), static_num_items.data_ptr())

    new_ids = torch.arange(16).view(2, 8)
    new_labels = new_ids.clone()
    new_labels[:, :2] = -100
    _copy_static_inputs(
        static_inputs,
        {"input_ids": new_ids, "labels": new_labels},
        static_num_items=static_num_items,
        num_items_in_batch=torch.tensor(12.0),
    )

    assert (
        static_inputs["input_ids"].data_ptr(),
        static_inputs["labels"].data_ptr(),
        static_num_items.data_ptr(),
    ) == ptrs
    assert torch.equal(static_inputs["input_ids"], new_ids)
    assert torch.equal(static_inputs["labels"], new_labels)
    assert static_num_items.item() == 12.0


def test_grad_buffer_binding_and_accumulation_safety():
    p1 = nn.Parameter(torch.randn(4, 4))
    p2 = nn.Parameter(torch.randn(4))
    buf1 = torch.ones_like(p1) * 99.0
    buf2 = torch.ones_like(p2) * 99.0

    # Microbatch 0: p.grad is None -> buffers zeroed and bound.
    _prepare_grad_buffers_for_replay([p1, p2], [buf1, buf2])
    assert p1.grad is buf1 and p2.grad is buf2
    assert torch.equal(buf1, torch.zeros_like(p1))
    assert torch.equal(buf2, torch.zeros_like(p2))

    # Simulate microbatch 0 backward writing into buffers.
    g0_1, g0_2 = torch.randn_like(p1), torch.randn_like(p2)
    buf1.add_(g0_1)
    buf2.add_(g0_2)

    # Microbatch 1 (grad accumulation): p.grad is already buf -> MUST NOT zero!
    _prepare_grad_buffers_for_replay([p1, p2], [buf1, buf2])
    assert p1.grad is buf1 and p2.grad is buf2
    assert torch.equal(buf1, g0_1)
    assert torch.equal(buf2, g0_2)

    # Mixed eager->graph accumulation: foreign p.grad tensor gets copied into buf and bound.
    foreign1 = torch.randn_like(p1)
    p1.grad = foreign1
    p2.grad = None
    _prepare_grad_buffers_for_replay([p1, p2], [buf1, buf2])
    assert p1.grad is buf1 and p2.grad is buf2
    assert torch.equal(buf1, foreign1)
    assert torch.equal(buf2, torch.zeros_like(p2))


def test_graph_capture_context_suppresses_and_restores_guards():
    model = _TinyDenseLoRALM()
    model.set_gradient_checkpointing(True, use_reentrant=False)
    model.layers[0]._gradient_checkpointing_func = scoped_checkpoint_func(model.layers[0]._gradient_checkpointing_func)
    orig_ckpt = model.layers[0]._gradient_checkpointing_func
    orig_find_packed = masking_utils.find_packed_sequence_indices

    seen_preserve: list[bool] = []

    def _spy_ckpt(fn, *args, **kwargs):
        seen_preserve.append(kwargs.get("preserve_rng_state"))
        return fn(*args)

    model.layers[1]._gradient_checkpointing_func = _spy_ckpt

    with pytest.raises(RuntimeError, match="boom"):
        with _graph_capture_context(model):
            assert masking_utils.find_packed_sequence_indices(torch.tensor([[0, 1, 0, 1]])) is None
            # _declares_non_reentrant still unwraps __wrapped__ cleanly through our capture wrapper.
            assert _declares_non_reentrant(model.layers[0]._gradient_checkpointing_func) is True
            model.layers[1]._gradient_checkpointing_func(lambda x: x, torch.zeros(1))
            raise RuntimeError("boom")

    assert seen_preserve == [False]
    assert masking_utils.find_packed_sequence_indices is orig_find_packed
    assert model.layers[0]._gradient_checkpointing_func is orig_ckpt
    assert model.layers[1]._gradient_checkpointing_func is _spy_ckpt


def test_runner_warmup_capture_replay_fallback_and_shape_cap_cpu(monkeypatch):
    """End-to-end CPU test of CudaGraphSftRunner warmup, capture, multi-shape cache, failure pinning and replay."""
    torch.manual_seed(0)
    model_graph = _TinyDenseLoRALM(vocab=32, hidden=16, layers=2, rank=4)
    model_eager = copy.deepcopy(model_graph)
    trainer_graph = _FakeTrainer(model_graph, ga_steps=2, model_accepts_loss_kwargs=False)
    trainer_eager = _FakeTrainer(model_eager, ga_steps=2, model_accepts_loss_kwargs=False)

    runner = CudaGraphSftRunner(trainer_graph, warmup_steps=2, max_cached_shapes=1)
    monkeypatch.setattr(runner, "_try_capture", _install_cpu_fake_capture(runner, trainer_graph, fail_batch_size=3))

    # 3 optimizer steps x 2 microbatches = 6 microbatches for shape (2, 8):
    # - microbatches 1, 2: warmup eager (step 1)
    # - microbatch 3: capture + replay (step 2 mb 0)
    # - microbatch 4: replay accumulating onto mb 0 grads (step 2 mb 1)
    # - microbatches 5, 6: replay (step 3)
    for opt_step in range(3):
        for mb in range(2):
            ids = torch.randint(0, 32, (2, 8))
            batch = {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}
            loss_g = runner.step(
                model_graph,
                batch,
                num_items_in_batch=None,
                eager_step=lambda b=batch: trainer_graph.eager_step(model_graph, b),
            )
            loss_e = trainer_eager.eager_step(model_eager, batch)
            assert torch.allclose(loss_g, loss_e, atol=1e-6), f"step={opt_step} mb={mb}: {loss_g} vs {loss_e}"

        for p_g, p_e in zip(model_graph.parameters(), model_eager.parameters(), strict=True):
            if p_g.requires_grad:
                assert p_g.grad is not None and p_e.grad is not None
                assert torch.allclose(p_g.grad, p_e.grad, atol=1e-6)
        trainer_graph.optimizer.step()
        trainer_eager.optimizer.step()
        model_graph.zero_grad()
        model_eager.zero_grad()

    assert runner.capture_count == 1
    assert runner.eager_steps == 2
    assert runner.replay_steps == 4

    # WorldMetrics must match bit-for-bit across all 6 microbatches (no static buffer aliasing!).
    assert trainer_graph._loss_metrics["train"].flush() == pytest.approx(trainer_eager._loss_metrics["train"].flush())

    # Second shape exceeds max_cached_shapes=1 -> cleanly falls back to eager.
    other = {"input_ids": torch.randint(0, 32, (4, 8)), "labels": torch.randint(0, 32, (4, 8))}
    eager_before = runner.eager_steps
    runner.step(
        model_graph, other, num_items_in_batch=None, eager_step=lambda: trainer_graph.eager_step(model_graph, other)
    )
    assert runner.eager_steps == eager_before + 1
    assert runner.capture_count == 1

    # Capture failure pins shape into _failed_keys and never retries on subsequent steps.
    runner_fail = CudaGraphSftRunner(trainer_graph, warmup_steps=0, max_cached_shapes=4)
    monkeypatch.setattr(
        runner_fail, "_try_capture", _install_cpu_fake_capture(runner_fail, trainer_graph, fail_batch_size=3)
    )
    model_graph.zero_grad()
    fail_batch = {"input_ids": torch.randint(0, 32, (3, 8)), "labels": torch.randint(0, 32, (3, 8))}
    for _ in range(3):
        runner_fail.step(
            model_graph,
            fail_batch,
            num_items_in_batch=None,
            eager_step=lambda: trainer_graph.eager_step(model_graph, fail_batch),
        )
        model_graph.zero_grad()
    assert runner_fail.capture_failures == 1
    assert len(runner_fail._failed_keys) == 1
    assert runner_fail.eager_steps == 3
    assert runner_fail.replay_steps == 0

    # Mid-accumulation guard: capture is deferred while pre-existing gradients are present.
    runner_mid = CudaGraphSftRunner(trainer_graph, warmup_steps=0, max_cached_shapes=4)
    monkeypatch.setattr(runner_mid, "_try_capture", _install_cpu_fake_capture(runner_mid, trainer_graph))
    mid_batch = {"input_ids": torch.randint(0, 32, (2, 8)), "labels": torch.randint(0, 32, (2, 8))}
    trainer_graph.eager_step(model_graph, mid_batch)  # leaves non-None grads on model_graph
    runner_mid.step(
        model_graph,
        mid_batch,
        num_items_in_batch=None,
        eager_step=lambda: trainer_graph.eager_step(model_graph, mid_batch),
    )
    assert runner_mid.capture_count == 0
    assert runner_mid.eager_steps == 1
    model_graph.zero_grad()
    runner_mid.step(
        model_graph,
        mid_batch,
        num_items_in_batch=None,
        eager_step=lambda: trainer_graph.eager_step(model_graph, mid_batch),
    )
    assert runner_mid.capture_count == 1
    assert runner_mid.replay_steps == 1


def _install_noop_capture(runner: CudaGraphSftRunner):
    def _fake_try_capture(key, model, inputs, *, trainable, num_items_in_batch, drop_mask):
        del trainable, num_items_in_batch
        static_inputs = runner._build_static_inputs(
            model, inputs, key, drop_mask=drop_mask, device=torch.device("cpu")
        )
        ga_steps = runner._trainer.current_gradient_accumulation_steps
        return _CapturedGraph(
            key=key,
            pool=None,
            fwd_graph=SimpleNamespace(replay=lambda: None),
            bwd_graph=SimpleNamespace(replay=lambda: None),
            static_inputs=static_inputs,
            static_num_items=None,
            static_loss_scale=torch.tensor(1.0 / ga_steps),
            static_ga_divisor=torch.tensor(float(ga_steps)),
            cached_ga_steps=ga_steps,
            checkpoint_signature=_checkpointing_signature(model),
            static_loss=torch.zeros(()),
            static_metrics=_StaticLossMetrics(),
            grad_params=[],
            grad_buffers=[],
        )

    return _fake_try_capture


def test_checkpoint_plan_gates_capture_and_flag_mutation_invalidates_graph(monkeypatch):
    torch.manual_seed(0)
    model = _TinyDenseLoRALM(vocab=32, hidden=16, layers=2, rank=4)
    trainer = _FakeTrainer(model, ga_steps=2, model_accepts_loss_kwargs=False)
    callback = object.__new__(GradientCheckpointingPlanCallback)
    callback.plan = None
    trainer.callback_handler = SimpleNamespace(callbacks=[callback])
    runner = CudaGraphSftRunner(trainer, warmup_steps=0)
    monkeypatch.setattr(runner, "_try_capture", _install_noop_capture(runner))
    batch = {"input_ids": torch.randint(0, 32, (2, 8)), "labels": torch.randint(0, 32, (2, 8))}

    def eager_step():
        return torch.zeros(())

    runner.step(model, batch, num_items_in_batch=None, eager_step=eager_step)
    assert runner.capture_count == 0
    assert runner.eager_steps == 1

    callback.plan = object()
    runner.step(model, batch, num_items_in_batch=None, eager_step=eager_step)
    assert runner.capture_count == 1
    key = next(iter(runner._graphs))
    first_entry = runner._graphs[key]

    model.layers[0].gradient_checkpointing = True
    runner.step(model, batch, num_items_in_batch=None, eager_step=eager_step)
    assert runner.capture_count == 2
    assert runner._graphs[key] is not first_entry
    assert runner._graphs[key].checkpoint_signature == _checkpointing_signature(model)

    second_entry = runner._graphs[key]
    model.layers[0]._gradient_checkpointing_func = functools.partial(
        torch.utils.checkpoint.checkpoint, use_reentrant=False
    )
    runner.step(model, batch, num_items_in_batch=None, eager_step=eager_step)
    assert runner.capture_count == 3
    assert runner._graphs[key] is not second_entry


def test_live_aux_loss_accumulation_divisor_matches_eager_windows(monkeypatch):
    torch.manual_seed(0)
    model_graph = _TinyAuxLoRALM(vocab=32, hidden=16, layers=2, rank=4)
    model_eager = copy.deepcopy(model_graph)
    trainer_graph = _FakeTrainer(model_graph, ga_steps=4)
    trainer_eager = _FakeTrainer(model_eager, ga_steps=4)
    trainer_graph.aux_loss_enabled = True
    trainer_eager.aux_loss_enabled = True
    runner = CudaGraphSftRunner(trainer_graph, warmup_steps=0)

    monkeypatch.setattr(runner, "_try_capture", _install_cpu_fake_capture(runner, trainer_graph))

    ids = torch.randint(0, 32, (2, 8))
    batch = {"input_ids": ids, "labels": ids.clone(), "attention_mask": torch.ones_like(ids)}
    num_items = torch.tensor(float((ids[:, 1:] != -100).sum()))

    def _run_pair():
        loss_graph = runner.step(
            model_graph,
            batch,
            num_items_in_batch=num_items,
            eager_step=lambda: trainer_graph.eager_step(model_graph, batch, num_items),
        )
        loss_eager = trainer_eager.eager_step(model_eager, batch, num_items)
        assert torch.allclose(loss_graph, loss_eager, atol=1e-6)
        for p_graph, p_eager in zip(model_graph.parameters(), model_eager.parameters(), strict=True):
            if p_graph.requires_grad:
                assert p_graph.grad is not None and p_eager.grad is not None
                assert torch.allclose(p_graph.grad, p_eager.grad, atol=1e-6)

    _run_pair()
    assert runner.capture_count == 1

    model_graph.zero_grad()
    model_eager.zero_grad()
    trainer_graph.current_gradient_accumulation_steps = 2
    trainer_eager.current_gradient_accumulation_steps = 2
    _run_pair()
    entry = next(iter(runner._graphs.values()))
    assert entry.static_ga_divisor.item() == 2.0
    assert runner.capture_count == 1


def test_capture_warmup_restores_moe_router_counters_without_changing_addresses():
    model = _TinyDenseLoRALM(vocab=32, hidden=16, layers=2, rank=4)
    trainer = _FakeTrainer(model)
    callback = MoEMetricsCallback()
    counter = torch.tensor([3.0, 1.0])
    callback._counters = [counter, None]
    trainer.callback_handler = SimpleNamespace(callbacks=[callback])
    before = counter.clone()

    with _preserve_moe_router_counters(trainer):
        counter.add_(torch.tensor([5.0, 7.0]))
        callback._counters[1] = torch.tensor([9.0, 9.0])

    assert callback._counters[0] is counter
    assert torch.equal(counter, before)
    assert callback._counters[1] is None

    counter.add_(torch.tensor([1.0, 0.0]))
    assert torch.equal(counter, before + torch.tensor([1.0, 0.0]))


def test_apply_regional_compile_targets_stateless_submodules_and_skips_liger(monkeypatch):
    calls: list[tuple[str, str, bool]] = []

    def _fake_compile(mod, *, mode="default", dynamic=False):
        calls.append((type(mod).__name__, mode, dynamic))
        return mod

    monkeypatch.setattr(torch, "compile", _fake_compile)

    class _Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = _TinyRMSNorm(8)
            self.liger_norm = LigerRMSNorm(8)
            self.gate = _TinyMessageGate(8)
            self.lora = _TinyLoRALinear(8, 8)
            self.drop_gate = nn.Sequential(nn.Dropout(0.1), _TinyMessageGate(8))

    root = _Root()
    count = apply_regional_compile(root, mode="default", dynamic=False)
    # Compiles root.norm, root.gate (not inner norm since gate was compiled top-down), and drop_gate[1].
    assert count == 3
    assert all(mode == "default" and dynamic is False for _, mode, dynamic in calls)
    assert "LigerRMSNorm" not in [name for name, _, _ in calls]

    # Idempotent: second pass compiles 0 modules.
    calls.clear()
    assert apply_regional_compile(root, mode="default", dynamic=False) == 0
    assert calls == []


def test_subclass_overriding_compute_loss_does_not_arm_cuda_graph():
    class _BaseSFT:
        SUPPORTS_CUDA_GRAPH_SFT = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            return None

    class _CustomSFT(_BaseSFT):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            return None

    class _PlainSubclass(_BaseSFT):
        pass

    assert supports_cuda_graph_for_trainer(_BaseSFT(), base_trainer_cls=_BaseSFT) is True
    assert supports_cuda_graph_for_trainer(_CustomSFT(), base_trainer_cls=_BaseSFT) is False
    assert supports_cuda_graph_for_trainer(_PlainSubclass(), base_trainer_cls=_BaseSFT) is False


def _run_gpu_parity_and_speedup(model_factory, *, use_gc: bool, use_reentrant: bool):
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    model_eager = model_factory().to(device=device, dtype=torch.bfloat16)
    model_graph = copy.deepcopy(model_eager)
    model_eager.set_gradient_checkpointing(use_gc, use_reentrant=use_reentrant)
    model_graph.set_gradient_checkpointing(use_gc, use_reentrant=use_reentrant)

    trainer_eager = _FakeTrainer(model_eager, ga_steps=1, model_accepts_loss_kwargs=True)
    trainer_graph = _FakeTrainer(model_graph, ga_steps=1, model_accepts_loss_kwargs=True)
    trainer_eager.optimizer = torch.optim.AdamW(
        [p for p in model_eager.parameters() if p.requires_grad], lr=1e-3, fused=True
    )
    trainer_graph.optimizer = torch.optim.AdamW(
        [p for p in model_graph.parameters() if p.requires_grad], lr=1e-3, fused=True
    )
    runner = CudaGraphSftRunner(trainer_graph, warmup_steps=2, side_stream_warmup_steps=2)

    batches = []
    for step in range(10):
        ids = torch.randint(0, 64, (1, 128), device=device)
        labels = ids.clone()
        labels[:, : (step % 16) + 1] = -100
        num_items = (labels[:, 1:] != -100).sum().to(torch.float32)
        batches.append(({"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}, num_items))

    for step, (batch, num_items) in enumerate(batches):
        loss_e = trainer_eager.eager_step(model_eager, batch, num_items_in_batch=num_items)
        loss_g = runner.step(
            model_graph,
            batch,
            num_items_in_batch=num_items,
            eager_step=lambda b=batch, n=num_items: trainer_graph.eager_step(model_graph, b, num_items_in_batch=n),
        )
        assert torch.allclose(loss_g, loss_e, atol=1e-3, rtol=1e-3), f"step {step}: {loss_g} vs {loss_e}"

        norm_e = torch.nn.utils.clip_grad_norm_([p for p in model_eager.parameters() if p.requires_grad], 1.0)
        norm_g = torch.nn.utils.clip_grad_norm_([p for p in model_graph.parameters() if p.requires_grad], 1.0)
        assert torch.allclose(norm_g, norm_e, atol=1e-2, rtol=1e-2), f"step {step} norm: {norm_g} vs {norm_e}"

        trainer_eager.optimizer.step()
        trainer_graph.optimizer.step()
        model_eager.zero_grad()
        model_graph.zero_grad()

    assert runner.capture_count == 1
    assert runner.replay_steps == 8
    for p_e, p_g in zip(model_eager.parameters(), model_graph.parameters(), strict=True):
        if p_e.requires_grad:
            assert torch.allclose(p_g, p_e, atol=2e-3, rtol=2e-3)

    # Verify host-side CUDA kernel launch count drops sharply under graph replay.
    bench_batch, bench_items = batches[-1]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof_eager:
        trainer_eager.eager_step(model_eager, bench_batch, num_items_in_batch=bench_items)
        model_eager.zero_grad()
    eager_launches = sum(
        evt.count for evt in prof_eager.key_averages() if "cudaLaunchKernel" in evt.key or "cudaGraphLaunch" in evt.key
    )

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof_graph:
        runner.step(
            model_graph,
            bench_batch,
            num_items_in_batch=bench_items,
            eager_step=lambda: trainer_graph.eager_step(model_graph, bench_batch, num_items_in_batch=bench_items),
        )
        model_graph.zero_grad()
    graph_launches = sum(
        evt.count for evt in prof_graph.key_averages() if "cudaLaunchKernel" in evt.key or "cudaGraphLaunch" in evt.key
    )
    assert graph_launches < eager_launches, (
        f"Expected launch count drop: graph={graph_launches}, eager={eager_launches}"
    )

    # Measure latency speedup on steady-state steps.
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        trainer_eager.eager_step(model_eager, bench_batch, num_items_in_batch=bench_items)
        model_eager.zero_grad()
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(20):
        runner.step(
            model_graph,
            bench_batch,
            num_items_in_batch=bench_items,
            eager_step=lambda: trainer_graph.eager_step(model_graph, bench_batch, num_items_in_batch=bench_items),
        )
        model_graph.zero_grad()
    torch.cuda.synchronize()
    graph_ms = (time.perf_counter() - t1) * 1000.0 / 20.0

    assert graph_ms < eager_ms, f"Expected CUDA graph replay ({graph_ms:.3f} ms) faster than eager ({eager_ms:.3f} ms)"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_gc", [False, True], ids=["gc_off", "gc_on_non_reentrant"])
def test_gpu_dense_lora_qwen3_like_parity_and_speedup(use_gc: bool):
    _run_gpu_parity_and_speedup(
        lambda: _TinyDenseLoRALM(vocab=64, hidden=64, layers=8, rank=8),
        use_gc=use_gc,
        use_reentrant=False,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_gc", [False, True], ids=["gc_off", "gc_on_reentrant"])
def test_gpu_looped_moe_inkling_like_parity_and_speedup(use_gc: bool):
    _run_gpu_parity_and_speedup(
        lambda: _TinyLoopedMoELM(vocab=64, hidden=64, num_experts=4, num_loops=4),
        use_gc=use_gc,
        use_reentrant=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_dropout_rng_advances_across_replays():
    """``F.dropout`` captured in a CUDA graph replays correctly: PyTorch tracks the CUDA Philox RNG inside capture,
    advancing the offset per replay, so each replay draws a fresh mask rather than freezing the capture-time one."""
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    dropout = nn.Dropout(0.5).to(device)
    dropout.train()
    static_x = torch.randn(64, 64, device=device)

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            dropout(static_x)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = dropout(static_x)

    outs = []
    for _ in range(4):
        graph.replay()
        outs.append(static_out.clone())

    # The masks differ across replays: the RNG offset advances rather than freezing at capture time.
    assert any(not torch.equal(outs[0], later) for later in outs[1:])
    # Every replayed entry is still a valid dropout scaling of the input: zeroed or scaled by 1 / (1 - p).
    for out in outs:
        nonzero = out != 0
        assert nonzero.any()
        assert torch.allclose(out[nonzero], static_x[nonzero] / (1 - 0.5), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_runner_captures_uncheckpointed_dropout_model():
    """A model carrying active dropout arms and captures when no dropout sits inside a checkpointed layer."""
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    model = _TinyDenseLoRALM(vocab=64, hidden=64, layers=4, rank=8)
    for layer in model.layers:
        layer.dropout.p = 0.05
    model = model.to(device=device, dtype=torch.bfloat16)
    model.set_gradient_checkpointing(False)

    trainer = _FakeTrainer(model, ga_steps=1, model_accepts_loss_kwargs=True)
    trainer.optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, fused=True)
    runner = CudaGraphSftRunner(trainer, warmup_steps=2, side_stream_warmup_steps=2)

    ids = torch.randint(0, 64, (1, 128), device=device)
    labels = ids.clone()
    num_items = (labels[:, 1:] != -100).sum().to(torch.float32)
    batch = {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}
    for _ in range(4):
        runner.step(
            model,
            batch,
            num_items_in_batch=num_items,
            eager_step=lambda: trainer.eager_step(model, batch, num_items_in_batch=num_items),
        )
        trainer.optimizer.step()
        model.zero_grad()
    assert runner.capture_count == 1
    assert runner.capture_failures == 0
    assert runner.replay_steps >= 1


def test_qwen3_peft_lora_dropout_arms_with_pending_plan_and_ignores_container_gc_flag(monkeypatch):
    """Real HF ``Qwen3ForCausalLM`` + PEFT LoRA (``lora_dropout=0.05``) + ``gradient_checkpointing_enable()``:
    1. Build-time eligibility must defer the dropout-checkpointing check while ``GradientCheckpointingPlanCallback``
       is pending (step 1) instead of permanently rejecting before step 2 disables layer checkpointing.
    2. Once ``apply_checkpointing_policy(model, CHECKPOINTING_OFF)`` disables all ``Qwen3DecoderLayer`` flags,
       container ``Qwen3Model.gradient_checkpointing`` remains ``True`` on HF transformers — ``_dropout_checkpointing_conflict``
       must ignore the delegating container and allow capture, while still rejecting partial checkpointing (``every_n=2``)."""
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: PLC0415

    monkeypatch.delenv("HALO_CUDA_GRAPH_SFT", raising=False)
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    base = Qwen3ForCausalLM(cfg)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    # Step 1 (all decoder layers checkpointed): rejected without a pending plan, accepted when a plan is pending.
    v_no_plan = resolve_cuda_graph_eligibility(
        peft_model, _make_args(), _make_parallelism(), require_cuda=False, checkpointing_plan_pending=False
    )
    assert not v_no_plan.eligible and "dropout" in v_no_plan.reason

    v_pending = resolve_cuda_graph_eligibility(
        peft_model, _make_args(), _make_parallelism(), require_cuda=False, checkpointing_plan_pending=True
    )
    assert v_pending.eligible, v_pending.reason

    # Verify build_cuda_graph_runner arms cleanly when GradientCheckpointingPlanCallback is pending.
    trainer = _FakeTrainer(peft_model, ga_steps=1)
    plan_cb = GradientCheckpointingPlanCallback.__new__(GradientCheckpointingPlanCallback)
    plan_cb.plan = None
    trainer.callback_handler = SimpleNamespace(callbacks=[plan_cb])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # Bypass CUDA parameter device check for CPU unit test via resolve_cuda_graph_eligibility directly + runner step.
    monkeypatch.setattr(
        "halo.trainers.cuda_graph_runner.resolve_cuda_graph_eligibility",
        lambda *a, **kw: resolve_cuda_graph_eligibility(*a, **{**kw, "require_cuda": False}),
    )
    runner = build_cuda_graph_runner(trainer, warmup_steps=2)
    assert runner is not None

    # End of step 2: checkpointing plan sets every_n_layers=0 (all decoder layers off, container Qwen3Model still True).
    checkpointed_count = apply_checkpointing_policy(peft_model, CHECKPOINTING_OFF)
    assert checkpointed_count == 0
    assert peft_model.base_model.model.model.gradient_checkpointing is True
    assert _dropout_checkpointing_conflict(peft_model) is None
    v_after_off = resolve_cuda_graph_eligibility(
        peft_model, _make_args(), _make_parallelism(), require_cuda=False, checkpointing_plan_pending=False
    )
    assert v_after_off.eligible, v_after_off.reason

    # End-to-end runner step transition: steps 1-2 stay eager while plan is pending, step 3 captures & replays.
    apply_checkpointing_policy(peft_model, 1)  # restore full checkpointing for steps 1-2
    runner._try_capture = _install_cpu_fake_capture(runner, trainer)
    ids = torch.randint(0, 64, (1, 12))
    batch = {"input_ids": ids, "labels": ids.clone()}
    for _ in range(2):
        runner.step(
            peft_model,
            batch,
            num_items_in_batch=torch.tensor(11.0),
            eager_step=lambda: trainer.eager_step(peft_model, batch, num_items_in_batch=torch.tensor(11.0)),
        )
        peft_model.zero_grad()
    assert runner.capture_count == 0 and runner.eager_steps == 2

    # Plan resolves at end of step 2 -> all layers uncheckpointed, container Qwen3Model.gradient_checkpointing still True.
    apply_checkpointing_policy(peft_model, CHECKPOINTING_OFF)
    plan_cb.plan = object()
    runner.step(
        peft_model,
        batch,
        num_items_in_batch=torch.tensor(11.0),
        eager_step=lambda: trainer.eager_step(peft_model, batch, num_items_in_batch=torch.tensor(11.0)),
    )
    peft_model.zero_grad()
    assert runner.capture_count == 1
    assert runner.replay_steps == 1

    # Partial checkpointing (every_n_layers=2) STILL flags dropout conflict safely.
    assert apply_checkpointing_policy(peft_model, 2) == 1
    conflict = _dropout_checkpointing_conflict(peft_model)
    assert conflict is not None and "dropout" in conflict


def test_graph_capture_context_activates_zero_sync_ce_scope():
    model = _TinyDenseLoRALM()
    assert is_zero_sync_ce_active() is False
    with _graph_capture_context(model):
        assert is_zero_sync_ce_active() is True
    assert is_zero_sync_ce_active() is False

    with pytest.raises(RuntimeError, match="capture_err"), _graph_capture_context(model):
        assert is_zero_sync_ce_active() is True
        raise RuntimeError("capture_err")
    assert is_zero_sync_ce_active() is False


def test_cuda_graph_runner_preserves_fp32_static_loss_buffer():
    """Verify ``CudaGraphSftRunner._forward_and_scale`` and static ``static_loss`` buffers preserve strict fp32:
    1. When the model returns an fp32 loss (compacted/zero-sync CE), ``_forward_and_scale`` keeps that exact fp32
       tensor with zero extra cast ops and full fp32 precision across ``loss_sum ~ 1655.38 / 782``.
    2. Even if a custom model returns a bf16 scalar loss, ``_forward_and_scale`` promotes it to fp32 so
       ``static_loss`` never stores a bf16 scalar."""
    torch.manual_seed(7)
    num_valid = 782
    true_loss_sum = 1655.38
    expected_fp32_loss = true_loss_sum / num_valid

    class _Fp32LossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones((), dtype=torch.bfloat16))
            self.last_loss: torch.Tensor | None = None

        def forward(self, input_ids, labels=None, **_kwargs):
            loss = (torch.tensor(expected_fp32_loss, dtype=torch.float32) * self.scale.float()).reshape(())
            self.last_loss = loss
            return SimpleNamespace(loss=loss, logits=None, token_accuracy=torch.tensor(0.5, dtype=torch.float32))

    class _Bf16LossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones((), dtype=torch.bfloat16))

        def forward(self, input_ids, labels=None, **_kwargs):
            loss = (torch.tensor(expected_fp32_loss, dtype=torch.bfloat16) * self.scale).reshape(())
            return SimpleNamespace(loss=loss, logits=None, token_accuracy=None)

    def _run_case(model: nn.Module, *, loss_is_scaled_for_ga: bool):
        trainer = _FakeTrainer(model, ga_steps=1)
        trainer.compute_loss_context_manager = lambda: torch.amp.autocast("cpu", dtype=torch.bfloat16)
        runner = CudaGraphSftRunner(trainer, warmup_steps=0)
        static_inputs = {
            "input_ids": torch.zeros((1, 1024), dtype=torch.long),
            "labels": torch.full((1, 1024), -100, dtype=torch.long),
        }
        static_inputs["labels"][0, 1 : 1 + num_valid] = 1
        captured_loss, _ = runner._forward_and_scale(
            model,
            static_inputs,
            static_num_items=torch.tensor(num_valid, dtype=torch.long),
            static_loss_scale=torch.tensor(1.0, dtype=torch.float32),
            static_ga_divisor=torch.tensor(1.0, dtype=torch.float32),
            loss_is_scaled_for_ga=loss_is_scaled_for_ga,
        )
        return captured_loss

    # Case 1: fp32 loss stays the exact same tensor object when loss_is_scaled_for_ga=True (0 extra ops/casts).
    fp32_model = _Fp32LossModel()
    cap_fp32 = _run_case(fp32_model, loss_is_scaled_for_ga=True)
    assert cap_fp32 is fp32_model.last_loss
    assert cap_fp32.dtype == torch.float32
    static_loss_fp32 = cap_fp32.detach()
    assert static_loss_fp32.dtype == torch.float32
    assert abs(static_loss_fp32.item() * num_valid - true_loss_sum) < 1e-3

    # Case 2: fp32 loss with GA scaling stays fp32.
    cap_fp32_ga = _run_case(fp32_model, loss_is_scaled_for_ga=False)
    assert cap_fp32_ga.dtype == torch.float32
    assert abs(cap_fp32_ga.item() * num_valid - true_loss_sum) < 1e-3

    # Case 3: bf16 scalar loss is promoted to fp32 before static buffer capture.
    bf16_model = _Bf16LossModel()
    cap_bf16 = _run_case(bf16_model, loss_is_scaled_for_ga=True)
    assert cap_bf16.dtype == torch.float32
    cap_bf16.backward()
    assert bf16_model.scale.grad is not None and torch.isfinite(bf16_model.scale.grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
