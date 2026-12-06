"""CPU unit tests for Qwen3 single full-step CUDA mega-graph capture parity, on-device AdamWBF16GraphPlan
skipped-step rollback, and multi-step deferred metric window accumulation."""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_pinned
from halo.trainers.cuda_graph_runner import (
    CudaGraphSftRunner,
    DeferredScalarLogger,
    FullStepResult,
    _CapturedGraph,
    _checkpointing_signature,
    _compute_static_loss_metrics,
    _StaticLossMetrics,
    is_coat_actcomp_active,
)
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.parallelism.grad_norm import clip_coefficient, is_clipping_enabled, local_grad_norm_sq


@contextmanager
def _temp_triton_stub_if_missing():
    """Temporarily stub ``triton`` on CPU-only hosts while importing Triton-decorated optimizer/trainer modules."""
    if importlib.util.find_spec("triton") is not None or "triton" in sys.modules:
        yield
        return
    triton_mod = types.ModuleType("triton")
    tl_mod = types.ModuleType("triton.language")
    extra_mod = types.ModuleType("triton.language.extra")
    extra_mod.libdevice = types.ModuleType("triton.language.extra.libdevice")
    extra_mod.libdevice.tanh = lambda x: x
    runtime_mod = types.ModuleType("triton.runtime")
    jit_mod = types.ModuleType("triton.runtime.jit")
    jit_mod.JITFunction = type("JITFunction", (), {})
    autotuner_mod = types.ModuleType("triton.runtime.autotuner")
    autotuner_mod.Autotuner = type("Autotuner", (), {})
    errors_mod = types.ModuleType("triton.errors")
    errors_mod.TritonError = type("TritonError", (Exception,), {})
    runtime_mod.jit = jit_mod
    runtime_mod.autotuner = autotuner_mod

    class _ConstExpr:
        def __init__(self, value):
            self.value = value

    def _identity_decorator(fn=None, **_kwargs):
        return fn if fn is not None else (lambda f: f)

    tl_mod.constexpr = _ConstExpr
    tl_mod.dtype = type("dtype", (), {})
    tl_mod.extra = extra_mod
    triton_mod.__version__ = "3.0.0"
    triton_mod.language = tl_mod
    triton_mod.runtime = runtime_mod
    triton_mod.jit = _identity_decorator
    triton_mod.autotune = _identity_decorator
    triton_mod.heuristics = _identity_decorator
    triton_mod.Config = lambda *a, **kw: (a, kw)
    triton_mod.constexpr_function = _identity_decorator
    triton_mod.next_power_of_2 = lambda n: 1 << (max(int(n) - 1, 0)).bit_length()
    triton_mod.cdiv = lambda a, b: (a + b - 1) // b
    stub_mods: dict[str, types.ModuleType] = {
        "triton": triton_mod,
        "triton.language": tl_mod,
        "triton.language.extra": extra_mod,
        "triton.language.extra.libdevice": extra_mod.libdevice,
        "triton.runtime": runtime_mod,
        "triton.runtime.jit": jit_mod,
        "triton.runtime.autotuner": autotuner_mod,
        "triton.errors": errors_mod,
    }
    if importlib.util.find_spec("gram_newton_schulz") is None and "gram_newton_schulz" not in sys.modules:
        gns_mod = types.ModuleType("gram_newton_schulz")
        gns_mod.Muon = type("Muon", (torch.optim.Optimizer,), {})
        gns_muon = types.ModuleType("gram_newton_schulz.muon")
        gns_utils = types.ModuleType("gram_newton_schulz.muon.muon_utils")
        gns_split = types.ModuleType("gram_newton_schulz.muon.muon_utils.muon_matrix_split_utils")
        gns_split.get_newton_schulz_inputs_from_gradients = lambda *a, **kw: ()
        gns_opt = types.ModuleType("gram_newton_schulz.muon.muon_utils.muon_opt_utils")
        gns_opt.adjust_lr_rms_norm = lambda *a, **kw: 1.0
        stub_mods.update(
            {
                "gram_newton_schulz": gns_mod,
                "gram_newton_schulz.muon": gns_muon,
                "gram_newton_schulz.muon.muon_utils": gns_utils,
                "gram_newton_schulz.muon.muon_utils.muon_matrix_split_utils": gns_split,
                "gram_newton_schulz.muon.muon_utils.muon_opt_utils": gns_opt,
            }
        )
    if importlib.util.find_spec("liger_kernel") is None and "liger_kernel" not in sys.modules:
        lk = types.ModuleType("liger_kernel")
        lk_tr = types.ModuleType("liger_kernel.transformers")
        lk_tr.LigerCrossEntropyLoss = type("LigerCrossEntropyLoss", (nn.Module,), {})
        lk_tr.LigerRMSNorm = type("LigerRMSNorm", (nn.Module,), {})
        lk_auto = types.ModuleType("liger_kernel.transformers.auto_model")

        def _noop_liger(*_a, **_kw):
            return None

        class _AnyLigerMap(dict):
            def __contains__(self, _key):
                return True

            def __getitem__(self, _key):
                return _noop_liger

            def get(self, _key, _default=None):
                return _noop_liger

        lk_auto.MODEL_TYPE_TO_APPLY_LIGER_FN = _AnyLigerMap()
        lk_fn = types.ModuleType("liger_kernel.transformers.functional")
        lk_fn.liger_fused_linear_cross_entropy = lambda *a, **kw: None
        lk_rope = types.ModuleType("liger_kernel.transformers.rope")
        lk_rope.liger_rotary_pos_emb = lambda *a, **kw: None
        lk_model = types.ModuleType("liger_kernel.transformers.model")
        lk_loss = types.ModuleType("liger_kernel.transformers.model.loss_utils")
        lk_loss.LigerForCausalLMLoss = lambda *a, **kw: None
        lk_loss.unpack_cross_entropy_result = lambda x: (x, None)
        lk_out = types.ModuleType("liger_kernel.transformers.model.output_classes")
        lk_out.LigerCausalLMOutputWithPast = type("LigerCausalLMOutputWithPast", (), {})
        lk_out.LigerMoeCausalLMOutputWithPast = type("LigerMoeCausalLMOutputWithPast", (), {})
        lk_smol = types.ModuleType("liger_kernel.transformers.model.smolvlm")
        lk_model.output_classes = lk_out
        lk_model.smolvlm = lk_smol
        stub_mods.update(
            {
                "liger_kernel": lk,
                "liger_kernel.transformers": lk_tr,
                "liger_kernel.transformers.auto_model": lk_auto,
                "liger_kernel.transformers.functional": lk_fn,
                "liger_kernel.transformers.rope": lk_rope,
                "liger_kernel.transformers.model": lk_model,
                "liger_kernel.transformers.model.loss_utils": lk_loss,
                "liger_kernel.transformers.model.output_classes": lk_out,
                "liger_kernel.transformers.model.smolvlm": lk_smol,
            }
        )
    if importlib.util.find_spec("fla") is None and "fla" not in sys.modules:
        fla = types.ModuleType("fla")
        fla_mods = types.ModuleType("fla.modules")
        fla_mods.FusedRMSNormGated = type("FusedRMSNormGated", (nn.Module,), {})
        fla_mods.l2norm = types.ModuleType("fla.modules.l2norm")
        stub_mods.update({"fla": fla, "fla.modules": fla_mods, "fla.modules.l2norm": fla_mods.l2norm})
    sys.modules.update(stub_mods)
    try:
        yield
    finally:
        for name in stub_mods:
            sys.modules.pop(name, None)


import torch._inductor.codecache  # noqa: E402, F401

with _temp_triton_stub_if_missing():
    from halo.optimizers.adamw_bf16 import (
        _ROW_BC2_SQRT,
        _ROW_STEP_SIZE,
        _SR_KEY,
        AdamWBF16,
        _step_hparams,
        _u64_to_i64,
    )
    from halo.optimizers.param_groups import decay_groups
    from halo.optimizers.stochastic_rounding import sr_param_index, sr_seed_pair
    from halo.trainers.distributed_trainer import DistributedTrainerMixin


class _TinyQwen3LoRALM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, rank: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.embed.weight.requires_grad_(False)
        self.base = nn.Linear(hidden, hidden, bias=False)
        self.base.weight.requires_grad_(False)
        self.lora_a = nn.Linear(hidden, rank, bias=False)
        self.lora_b = nn.Linear(rank, hidden, bias=False)
        nn.init.normal_(self.lora_b.weight, std=0.05)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_kwargs):
        h = self.embed(input_ids)
        h = h + self.base(h) + self.lora_b(self.lora_a(h))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return SimpleNamespace(loss=loss, logits=logits)


class _DummyGraph:
    def __init__(self, fn):
        self._fn = fn
        self.replay_calls = 0

    def replay(self):
        self.replay_calls += 1
        self._fn()


def _make_adamw_bf16(model: nn.Module, lr: float = 1e-2, weight_decay: float = 0.01) -> AdamWBF16:
    grouped = decay_groups(
        model.named_parameters(), decay_parameters=["lora_a.weight"], weight_decay=weight_decay, keep_empty=True
    )
    return AdamWBF16(grouped, lr=lr, weight_decay=weight_decay, use_triton=False)


def test_adamw_bf16_graph_plan_seeds_hparams_and_skipped_step_parity():
    torch.manual_seed(0)
    model_graph = _TinyQwen3LoRALM()
    model_eager = copy.deepcopy(model_graph)
    opt_graph = _make_adamw_bf16(model_graph, lr=1e-2, weight_decay=0.01)
    opt_eager = _make_adamw_bf16(model_eager, lr=1e-2, weight_decay=0.01)

    active = [p for p in model_graph.parameters() if p.requires_grad]
    static_grads = [torch.zeros_like(p) for p in active]
    for p, g in zip(active, static_grads, strict=True):
        p.grad = g

    s_grad_scale = torch.ones((), dtype=torch.float32)
    s_skip = torch.ones((), dtype=torch.bool)
    plan = opt_graph.build_cuda_graph_plan(grad_scale_buf=s_grad_scale, skip_buf=s_skip)
    assert plan is not None
    assert plan.num_active_params == len(active)

    # 1. On-device SplitMix64 SR seed matches host sr_seed_pair bit-for-bit across 50 steps.
    names = ["model.layers.0.self_attn.q_proj.lora_A.weight", "model.layers.35.mlp.down_proj.lora_B.weight"]
    param_idx = torch.tensor([_u64_to_i64(sr_param_index(n)) for n in names], dtype=torch.int64)
    for step in (1, 2, 7, 19, 50):
        dev_seeds = plan._compute_seeds_device(torch.full((len(names),), step, dtype=torch.int64), param_idx).tolist()
        host_seeds = [sr_seed_pair(_SR_KEY, step, sr_param_index(n))[0] for n in names]
        assert dev_seeds == host_seeds

    # 2. On-device FP64->FP32 bias corrections match host _step_hparams across LR changes.
    for step, lr in ((1, 1e-3), (4, 5e-4), (25, 1e-5)):
        for group in opt_graph.param_groups:
            group["lr"] = lr
        plan.prepare_next_step()
        eff = torch.full((len(plan.fp32_params),), step, dtype=torch.int64)
        plan._compute_hparams_device(plan.fp32_base_hparams_dev, eff, plan.fp32_hparams_dev)
        for idx, fp in enumerate(plan.fp32_params):
            _, _, ss, bc2, _, _ = _step_hparams(fp.group, step)
            assert plan.fp32_hparams_dev[_ROW_STEP_SIZE.value, idx].item() == pytest.approx(ss, rel=1e-6)
            assert plan.fp32_hparams_dev[_ROW_BC2_SQRT.value, idx].item() == pytest.approx(bc2, rel=1e-6)

    # Restore lr=1e-2 and verify warmup skip_override=True leaves weights, moments, and opt_step_dev untouched.
    for group in opt_graph.param_groups:
        group["lr"] = 1e-2
    plan.prepare_next_step()
    w_before = [p.detach().clone() for p in active]
    for g in static_grads:
        g.fill_(3.0)
    plan.record_step(skip_override=torch.tensor(True))
    assert int(plan.opt_step_dev.item()) == 0
    for p, wb in zip(active, w_before, strict=True):
        assert torch.equal(p.detach(), wb)

    # 3. Sequence: step 1 (applied), step 2 (skipped via NaN grad), step 3 (applied with changed LR).
    for step_idx, (lr, inject_nan) in enumerate(((1e-2, False), (1e-2, True), (5e-3, False)), start=1):
        for g in opt_graph.param_groups:
            g["lr"] = lr
        for g in opt_eager.param_groups:
            g["lr"] = lr
        torch.manual_seed(100 + step_idx)
        grad_vals = [torch.randn_like(p) for p in active]
        if inject_nan:
            grad_vals[0][0, 0] = float("nan")

        for dst, val in zip(static_grads, grad_vals, strict=True):
            dst.copy_(val)
        total_norm = local_grad_norm_sq(static_grads, device=torch.device("cpu")).sqrt()
        s_skip.copy_(torch.isfinite(total_norm).logical_not())
        s_grad_scale.copy_(clip_coefficient(1.0, total_norm))
        plan.prepare_next_step()
        plan.record_step()
        plan.commit_host_step(record_skip_rollback=True)
        opt_graph.settle_step(skipped=inject_nan)

        eager_active = [p for p in model_eager.parameters() if p.requires_grad]
        for p, val in zip(eager_active, grad_vals, strict=True):
            p.grad = val.clone()
        e_norm = local_grad_norm_sq([p.grad for p in eager_active], device=torch.device("cpu")).sqrt()
        opt_eager.defer_grad_scale(clip_coefficient(1.0, e_norm))
        opt_eager.skip_next_step_if(torch.isfinite(e_norm).logical_not())
        opt_eager.step()
        opt_eager.settle_step(skipped=inject_nan)

        expected_applied = 1 if step_idx in (1, 2) else 2
        assert int(plan.opt_step_dev.item()) == expected_applied
        for pg, pe in zip(active, eager_active, strict=True):
            assert opt_graph.state[pg]["step"] == expected_applied
            assert torch.allclose(pg.detach(), pe.detach(), atol=1e-6, rtol=1e-5)


def test_fullstep_single_update_capture_parity_on_cuda_graph_sft_runner(monkeypatch):
    """Capture + first replay executes exactly ONE optimizer update (no double-step during warmup/capture),
    matching eager AdamWBF16 weights and losses across 5 steps with LR decay."""
    torch.manual_seed(42)
    model_graph = _TinyQwen3LoRALM()
    model_eager = copy.deepcopy(model_graph)
    opt_graph = _make_adamw_bf16(model_graph, lr=1e-2, weight_decay=0.0)
    opt_eager = _make_adamw_bf16(model_eager, lr=1e-2, weight_decay=0.0)

    def _make_trainer(model, opt):
        return SimpleNamespace(
            model=model,
            optimizer=opt,
            args=SimpleNamespace(gradient_accumulation_steps=1, max_grad_norm=1.0, use_liger_kernel=False),
            current_gradient_accumulation_steps=1,
            accelerator=SimpleNamespace(sync_gradients=True),
            model_accepts_loss_kwargs=False,
            compute_loss_func=None,
            RECORDS_LOSS_METRICS=True,
            _loss_metrics={"train": WorldMetrics()},
            _prepare_inputs=lambda d: d,
            _add_trl_forward_inputs=lambda _i, _p: None,
            compute_loss_context_manager=lambda: contextlib.nullcontext(),
            _forward_sft_loss=lambda m, inp, **_kw: (
                (out := m(inp["input_ids"], labels=inp["labels"])).loss,
                out,
            ),
            callback_handler=SimpleNamespace(callbacks=[]),
        )

    trainer_graph = _make_trainer(model_graph, opt_graph)
    runner = CudaGraphSftRunner(trainer_graph, warmup_steps=1, max_cached_shapes=2)

    def _cpu_fullstep_capture(key, model, inputs, *, trainable, num_items_in_batch, drop_mask):
        static_inputs = {
            "input_ids": inputs["input_ids"].detach().clone(),
            "labels": inputs["labels"].detach().clone(),
        }
        static_loss = torch.zeros((), dtype=torch.float32)
        static_grad_norm = torch.zeros((), dtype=torch.float32)
        static_skip = torch.ones((), dtype=torch.bool)
        max_gn = float(trainer_graph.args.max_grad_norm)
        static_grad_scale = torch.ones((), dtype=torch.float32) if is_clipping_enabled(max_gn) else None
        grad_buffers = [torch.zeros_like(p) for p in trainable]
        for p, b in zip(trainable, grad_buffers, strict=True):
            p.grad = b
        opt_plan = opt_graph.build_cuda_graph_plan(grad_scale_buf=static_grad_scale, skip_buf=static_skip)
        assert opt_plan is not None
        # Side-stream warmup with skip_override=True must not mutate weights or opt_step_dev.
        opt_plan.record_step(skip_override=torch.tensor(True))
        for p in trainable:
            p.grad = None

        static_metrics = _StaticLossMetrics(
            acc_num=torch.zeros((), dtype=torch.float32),
            acc_den=torch.zeros((), dtype=torch.float32),
        )

        def _mega_replay():
            torch._foreach_zero_(grad_buffers)
            out = model(static_inputs["input_ids"], labels=static_inputs["labels"])
            out.loss.backward()
            total_norm = local_grad_norm_sq(grad_buffers, device=torch.device("cpu")).sqrt()
            static_grad_norm.copy_(total_norm)
            static_skip.copy_(torch.isfinite(total_norm).logical_not())
            if static_grad_scale is not None:
                static_grad_scale.copy_(clip_coefficient(max_gn, total_norm))
            opt_plan.record_step()
            static_loss.copy_(out.loss.detach())
            m = _compute_static_loss_metrics(out, static_inputs["labels"])
            static_metrics.acc_num.copy_(m.acc_num.float())
            static_metrics.acc_den.copy_(m.acc_den.float())

        return _CapturedGraph(
            key=key,
            pool=None,
            fwd_graph=None,
            bwd_graph=None,
            static_inputs=static_inputs,
            static_num_items=None,
            static_loss_scale=torch.ones(()),
            static_ga_divisor=torch.ones(()),
            cached_ga_steps=1,
            checkpoint_signature=_checkpointing_signature(model),
            static_loss=static_loss,
            static_metrics=static_metrics,
            grad_params=list(trainable),
            grad_buffers=grad_buffers,
            coat_actcomp_active=is_coat_actcomp_active(trainer_graph),
            mega_graph=_DummyGraph(_mega_replay),
            opt_plan=opt_plan,
            static_grad_norm=static_grad_norm,
            static_skip=static_skip,
            static_grad_scale=static_grad_scale,
            max_grad_norm=max_gn,
        )

    monkeypatch.setattr(runner, "_try_capture", _cpu_fullstep_capture)

    for step in range(5):
        lr = 1e-2 * (0.9**step)
        for g in opt_graph.param_groups:
            g["lr"] = lr
        for g in opt_eager.param_groups:
            g["lr"] = lr

        torch.manual_seed(900 + step)
        ids = torch.randint(0, 32, (2, 10))
        batch = {"input_ids": ids, "labels": ids.clone()}

        def _eager_graph_side():
            opt_graph.zero_grad()
            out = model_graph(batch["input_ids"], labels=batch["labels"])
            out.loss.backward()
            return out.loss.detach()

        loss_g = runner.step(model_graph, batch, num_items_in_batch=None, eager_step=_eager_graph_side)
        if runner.last_fullstep_result is None:
            # Warmup step (step 0): step optimizer eagerly.
            g_params = [p for p in model_graph.parameters() if p.requires_grad]
            gn = local_grad_norm_sq([p.grad for p in g_params], device=torch.device("cpu")).sqrt()
            opt_graph.defer_grad_scale(clip_coefficient(1.0, gn))
            opt_graph.step()
            opt_graph.zero_grad()
        else:
            opt_graph.settle_step(skipped=False)
            model_graph.zero_grad()

        # Exact eager reference step.
        opt_eager.zero_grad()
        out_e = model_eager(batch["input_ids"], labels=batch["labels"])
        out_e.loss.backward()
        e_params = [p for p in model_eager.parameters() if p.requires_grad]
        en = local_grad_norm_sq([p.grad for p in e_params], device=torch.device("cpu")).sqrt()
        opt_eager.defer_grad_scale(clip_coefficient(1.0, en))
        opt_eager.step()
        opt_eager.zero_grad()

        assert loss_g.item() == pytest.approx(out_e.loss.item(), rel=1e-5, abs=1e-6)
        for pg, pe in zip(model_graph.parameters(), model_eager.parameters(), strict=True):
            assert torch.allclose(pg.detach(), pe.detach(), atol=1e-6, rtol=1e-5)

    assert runner.capture_count == 1
    assert runner.fullstep_replay_steps == 4
    assert runner.eager_steps == 1

    # Disabling HALO_FULLSTEP_CUDA_GRAPH turns off full-step eligibility cleanly.
    with env_pinned("HALO_FULLSTEP_CUDA_GRAPH", "0"):
        assert runner._can_use_fullstep() is False


class _BaseMockTrainer:
    def __init__(self, model: nn.Module, opt: AdamWBF16):
        self.model = model
        self.optimizer = opt
        self.parallelism_config = SimpleNamespace(
            world_size=1,
            data_parallel_size=1,
            non_dp_replication_factor=1,
            has_ep_group=False,
            is_tp_mode=False,
            is_cp_mode=False,
            is_pp_mode=False,
            is_expert_tp_mode=False,
            use_grouped_gemm=False,
        )
        self._ep_config = None
        self._pp_runner = None
        self.state = SimpleNamespace(global_step=0, epoch=0.0, num_input_tokens_seen=0, total_flos=0.0)
        self.control = SimpleNamespace(
            should_log=False, should_evaluate=False, should_save=False, should_training_stop=False
        )
        self._globalstep_last_logged = 0
        self._total_loss_scalar = 0.0
        self._tr_loss = torch.zeros((), dtype=torch.float32)
        self._tr_loss_before_step = torch.zeros((), dtype=torch.float32)
        self._unsummed_input_tokens = 0
        self._local_unmasked_token_accum = 0
        self._cumulative_unmasked_output_tokens = 0
        self.current_flos = 0.0
        self._total_train_tokens = 0
        self._metrics = {"train": {"mean_token_accuracy": []}}
        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
        self._device_skip = None
        self._unread_verdict = None
        self._verdict_norm = None
        self._verdict_copied = None
        self._nonfinite_streak = 0
        self._nonfinite_steps_skipped = 0
        self._run_steps_skipped = 0
        self._window_steps_skipped = 0
        self._window_loss_scale = 1.0
        self._max_consecutive_nonfinite_steps = 5
        self._initial_global_step = 0
        self.emitted_logs: list[tuple[int, dict[str, float]]] = []

    def _ep_layers(self):
        return []

    def _drain_token_counts(self):
        pass

    def _get_learning_rate(self):
        return float(self.optimizer.param_groups[0]["lr"])

    def log(self, logs: dict[str, float], start_time: float | None = None):
        self.emitted_logs.append((self.state.global_step, dict(logs)))

    def _maybe_log_save_evaluate(
        self, tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time, learning_rate=None
    ):
        self.emitted_logs.append((self.state.global_step, {"sync_fallback": True}))

    def _finalize_training(self, *args, **kwargs):
        return "finalized"


class _HarnessTrainer(DistributedTrainerMixin, _BaseMockTrainer):
    pass


def test_three_step_metric_window_accumulation_and_deferred_flush():
    """Accumulates uneven per-step token accuracy numerators/denominators, attended tokens, and loss across a
    3-step logging window, emits the exact weighted ratio, and flushes cleanly on stop/finalize."""
    model = _TinyQwen3LoRALM()
    opt = _make_adamw_bf16(model, lr=1e-3)
    trainer = _HarnessTrainer(model, opt)

    # 3 steps with different valid-token denominators (10, 30, 60 -> total 100, hits 5 + 15 + 50 = 70 -> 0.70).
    # Unweighted average of per-step accuracies would be (0.5 + 0.5 + 0.8333)/3 = 0.6111 != 0.70!
    steps_data = [
        (2.4, 1.0, 5.0, 10.0, 128),
        (1.8, 0.8, 15.0, 30.0, 128),
        (1.2, 0.6, 50.0, 60.0, 128),
    ]
    for idx, (loss_v, gn_v, acc_n, acc_d, att) in enumerate(steps_data, start=1):
        trainer.state.global_step = idx
        trainer.state.epoch = idx * 0.1
        trainer._tr_loss.add_(loss_v)
        trainer._unsummed_input_tokens += att
        trainer._local_unmasked_token_accum += int(acc_d)
        trainer.current_flos += 1000.0
        fs = FullStepResult(
            loss=torch.tensor(loss_v),
            grad_norm=torch.tensor(gn_v),
            skip=torch.tensor(False),
            acc_num=torch.tensor(acc_n),
            acc_den=torch.tensor(acc_d),
            entropy_num=None,
            aux_loss=None,
            attended_tokens=att,
        )
        trainer._accumulate_fullstep_window_metrics(fs)

    # Enqueue directly into DeferredScalarLogger (simulating CUDA deferred log at step 3) and flush.
    wm = trainer._fullstep_window_metrics
    trainer._fullstep_window_metrics = None
    in_d, out_d, flos_d = trainer._snapshot_token_deltas_no_sync()
    deferred = trainer._get_deferred_scalar_logger()
    deferred.enqueue(
        tr_loss=trainer._tr_loss,
        grad_norm=torch.tensor(0.6),
        token_acc_num=wm.acc_num,
        token_acc_den=wm.acc_den,
        step=3,
        epoch=0.3,
        window_steps=3,
        learning_rate=1e-3,
        start_time=0.0,
        attended_tokens=wm.attended_tokens,
        input_tokens_delta=in_d,
        output_tokens_delta=out_d,
        flos_delta=flos_d,
    )
    assert trainer._tr_loss.item() == 0.0
    assert deferred.pending_count == 1

    # Finalize flushes all pending entries in FIFO order.
    assert trainer._finalize_training() == "finalized"
    assert deferred.pending_count == 0
    assert len(trainer.emitted_logs) == 1
    logged_step, payload = trainer.emitted_logs[0]
    assert logged_step == 3
    assert payload["loss"] == pytest.approx((2.4 + 1.8 + 1.2) / 3.0, rel=1e-6)
    assert payload["grad_norm"] == pytest.approx(0.6, rel=1e-6)
    assert trainer._metrics["train"]["mean_token_accuracy"] == [pytest.approx(0.70, rel=1e-6)]
    assert trainer._total_train_tokens == 384
    assert trainer.state.num_input_tokens_seen == 384
    assert trainer._cumulative_unmasked_output_tokens == 100
    assert trainer.state.total_flos == pytest.approx(3000.0)


def test_inflight_skipped_step_verdict_rollback_preserves_next_step_snapshot():
    """When step 1 had a non-finite grad_norm and step 2 has already called commit_host_step(), settling step 1's
    verdict decrements host step counters and step 2's snapshot without clobbering step 2's rollback state."""
    model = _TinyQwen3LoRALM()
    opt = _make_adamw_bf16(model, lr=1e-2)
    trainer = _HarnessTrainer(model, opt)

    active = [p for p in model.parameters() if p.requires_grad]
    for p in active:
        p.grad = torch.ones_like(p)
    plan = opt.build_cuda_graph_plan(grad_scale_buf=torch.ones(()), skip_buf=torch.tensor(False))
    assert plan is not None

    # Step 1: non-finite norm -> commit_host_step sets host step=1, _hand_over_verdict restores _tr_loss.
    trainer.state.global_step = 0
    trainer._tr_loss_before_step = torch.tensor(5.0)
    trainer._tr_loss = torch.tensor(9.0)
    plan.commit_host_step(record_skip_rollback=True)
    trainer._fullstep_result = FullStepResult(
        loss=torch.tensor(4.0),
        grad_norm=torch.tensor(float("inf")),
        skip=torch.tensor(True),
        acc_num=torch.tensor(0.0),
        acc_den=torch.tensor(10.0),
        entropy_num=None,
        aux_loss=None,
        attended_tokens=16,
    )
    trainer._get_grad_norm(model)
    assert trainer._hand_over_verdict(opt) is True
    assert trainer._tr_loss.item() == pytest.approx(5.0)
    assert trainer._unread_verdict == (1, opt)

    # Step 2 starts and runs commit_host_step (host step becomes 2, _state_before_step holds step=1 snapshots).
    trainer.state.global_step = 1
    plan.commit_host_step(record_skip_rollback=True)
    trainer._fullstep_result = FullStepResult(
        loss=torch.tensor(2.0),
        grad_norm=torch.tensor(0.5),
        skip=torch.tensor(False),
        acc_num=torch.tensor(5.0),
        acc_den=torch.tensor(10.0),
        entropy_num=None,
        aux_loss=None,
        attended_tokens=16,
    )

    # Step 2 calls _get_grad_norm, which settles step 1's inf verdict while step 2 is in-flight!
    trainer._get_grad_norm(model)
    assert trainer._nonfinite_steps_skipped == 1
    # Host step counter must now be 1 (only step 2 applied!), and step 2's rollback handle remains intact.
    for p in active:
        assert opt.state[p]["step"] == 1
    assert opt._fast_step_rollback is not None
    # Verify step 2's rollback handle still rolls back to 0 if step 2 were also skipped.
    opt.settle_step(skipped=True)
    for p in active:
        assert opt.state[p]["step"] == 0

    # Drain mid-window metrics into _loss_metrics cleanly on eager fallback.
    trainer._accumulate_fullstep_window_metrics(trainer._fullstep_result)
    trainer._drain_fullstep_window_into_loss_metrics()
    flushed = trainer._loss_metrics["train"].flush()
    assert flushed["mean_token_accuracy"] == pytest.approx(0.5)
    assert flushed["attended_tokens"] == 16

    # DeferredScalarLogger respects HALO_DEFERRED_METRIC_LOGGING=0.
    with env_pinned("HALO_DEFERRED_METRIC_LOGGING", "0"):
        assert DeferredScalarLogger().can_defer(trainer, torch.zeros(())) is False


def test_coat_actcomp_flip_invalidates_captured_graph_and_ga_gt1_disables_fullstep(monkeypatch):
    """Flipping ``HALO_COAT_ACTCOMP`` (or callback ``coat_actcomp_active``) invalidates a cached graph so it
    recaptures with the live hook state, and ``gradient_accumulation_steps > 1`` cleanly disables full-step mode."""
    torch.manual_seed(7)
    model = _TinyQwen3LoRALM()
    opt = _make_adamw_bf16(model, lr=1e-2)
    trainer = SimpleNamespace(
        model=model,
        optimizer=opt,
        args=SimpleNamespace(gradient_accumulation_steps=1, max_grad_norm=1.0, use_liger_kernel=False),
        current_gradient_accumulation_steps=1,
        accelerator=SimpleNamespace(sync_gradients=True),
        model_accepts_loss_kwargs=False,
        compute_loss_func=None,
        RECORDS_LOSS_METRICS=False,
        _loss_metrics={"train": WorldMetrics()},
        _prepare_inputs=lambda d: d,
        callback_handler=SimpleNamespace(callbacks=[]),
    )
    runner = CudaGraphSftRunner(trainer, warmup_steps=0, max_cached_shapes=2)
    seen_coat_states: list[bool] = []

    def _capture(key, m, inp, *, trainable, num_items_in_batch, drop_mask):
        coat = is_coat_actcomp_active(trainer)
        seen_coat_states.append(coat)
        return _CapturedGraph(
            key=key,
            pool=None,
            fwd_graph=_DummyGraph(lambda: None),
            bwd_graph=_DummyGraph(lambda: None),
            static_inputs={"input_ids": inp["input_ids"].clone(), "labels": inp["labels"].clone()},
            static_num_items=None,
            static_loss_scale=torch.ones(()),
            static_ga_divisor=torch.ones(()),
            cached_ga_steps=1,
            checkpoint_signature=_checkpointing_signature(m),
            static_loss=torch.tensor(1.0),
            static_metrics=_StaticLossMetrics(),
            grad_params=[],
            grad_buffers=[],
            coat_actcomp_active=coat,
        )

    monkeypatch.setattr(runner, "_try_capture", _capture)
    ids = torch.randint(0, 32, (2, 8))
    batch = {"input_ids": ids, "labels": ids.clone()}

    with env_pinned("HALO_COAT_ACTCOMP", "off"):
        runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(0.0))
        runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(0.0))
    assert seen_coat_states == [False]
    assert runner.capture_count == 1

    with env_pinned("HALO_COAT_ACTCOMP", "on"):
        runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(0.0))
    assert seen_coat_states == [False, True]
    assert runner.capture_count == 2

    assert runner._can_use_fullstep() is True
    trainer.args.gradient_accumulation_steps = 2
    assert runner._can_use_fullstep() is False


def test_capture_body_refuses_eager_execution_and_capture_step_performs_single_update():
    """``_record_fullstep_capture_body(require_capturing=True)`` raises outside an active CUDA stream capture so
    capture can never double-update live weights/moments/``opt_step_dev``, and one replay applies exactly one step."""
    torch.manual_seed(17)
    model_graph = _TinyQwen3LoRALM()
    model_one = copy.deepcopy(model_graph)
    model_two = copy.deepcopy(model_graph)
    opt_graph = _make_adamw_bf16(model_graph, lr=1e-2, weight_decay=0.01)
    opt_one = _make_adamw_bf16(model_one, lr=1e-2, weight_decay=0.01)
    opt_two = _make_adamw_bf16(model_two, lr=1e-2, weight_decay=0.01)

    trainer_graph = SimpleNamespace(
        model=model_graph,
        optimizer=opt_graph,
        args=SimpleNamespace(gradient_accumulation_steps=1, max_grad_norm=1.0, use_liger_kernel=False),
        current_gradient_accumulation_steps=1,
        accelerator=SimpleNamespace(sync_gradients=True),
        model_accepts_loss_kwargs=False,
        compute_loss_func=None,
        RECORDS_LOSS_METRICS=False,
        _loss_metrics={"train": WorldMetrics()},
        _prepare_inputs=lambda d: d,
        _add_trl_forward_inputs=lambda _i, _p: None,
        compute_loss_context_manager=lambda: contextlib.nullcontext(),
        _forward_sft_loss=lambda m, inp, **_kw: ((out := m(inp["input_ids"], labels=inp["labels"])).loss, out),
        callback_handler=SimpleNamespace(callbacks=[]),
    )
    runner = CudaGraphSftRunner(trainer_graph, warmup_steps=0, max_cached_shapes=2)
    trainable = [p for p in model_graph.parameters() if p.requires_grad]
    grad_buffers = [torch.zeros_like(p) for p in trainable]
    for p, buf in zip(trainable, grad_buffers, strict=True):
        p.grad = buf
    s_grad_norm = torch.zeros((), dtype=torch.float32)
    s_skip = torch.ones((), dtype=torch.bool)
    s_grad_scale = torch.ones((), dtype=torch.float32)
    plan = opt_graph.build_cuda_graph_plan(grad_scale_buf=s_grad_scale, skip_buf=s_skip)
    assert plan is not None

    ids = torch.randint(0, 32, (2, 10))
    static_inputs = {"input_ids": ids, "labels": ids.clone()}
    w_before = [p.detach().clone() for p in trainable]
    ea_before = [opt_graph.state[p]["exp_avg"].clone() for p in trainable]
    easq_before = [opt_graph.state[p]["exp_avg_sq"].clone() for p in trainable]

    # Guard: invoking the capture body without an active CUDA stream capture must fail loud without mutating state.
    with pytest.raises(RuntimeError, match="active CUDA stream capture"):
        runner._record_fullstep_capture_body(
            model=model_graph,
            static_inputs=static_inputs,
            static_num_items=None,
            static_loss_scale=torch.ones(()),
            static_ga_divisor=torch.ones(()),
            loss_is_scaled_for_ga=True,
            grad_buffers=grad_buffers,
            opt_plan=plan,
            static_grad_norm=s_grad_norm,
            static_skip=s_skip,
            static_grad_scale=s_grad_scale,
            max_grad_norm=1.0,
            device=torch.device("cpu"),
            coat_active=False,
            protected_ptrs=None,
            protected_cast_shapes=None,
            require_capturing=True,
        )
    assert int(plan.opt_step_dev.item()) == 0
    for p, wb, eab, easqb in zip(trainable, w_before, ea_before, easq_before, strict=True):
        assert torch.equal(p.detach(), wb)
        assert torch.equal(opt_graph.state[p]["exp_avg"], eab)
        assert torch.equal(opt_graph.state[p]["exp_avg_sq"], easqb)

    # Single replay executes the body ONCE (require_capturing=False simulates replay on CPU).
    plan.prepare_next_step()
    runner._record_fullstep_capture_body(
        model=model_graph,
        static_inputs=static_inputs,
        static_num_items=None,
        static_loss_scale=torch.ones(()),
        static_ga_divisor=torch.ones(()),
        loss_is_scaled_for_ga=True,
        grad_buffers=grad_buffers,
        opt_plan=plan,
        static_grad_norm=s_grad_norm,
        static_skip=s_skip,
        static_grad_scale=s_grad_scale,
        max_grad_norm=1.0,
        device=torch.device("cpu"),
        coat_active=False,
        protected_ptrs=None,
        protected_cast_shapes=None,
        require_capturing=False,
    )
    plan.commit_host_step(record_skip_rollback=True)

    # Reference 1-step and 2-step eager updates on the exact same batch.
    def _eager_steps(m: nn.Module, opt: AdamWBF16, n_steps: int) -> None:
        params = [p for p in m.parameters() if p.requires_grad]
        for _ in range(n_steps):
            opt.zero_grad()
            out = m(ids, labels=ids)
            out.loss.backward()
            gn = local_grad_norm_sq([p.grad for p in params], device=torch.device("cpu")).sqrt()
            opt.defer_grad_scale(clip_coefficient(1.0, gn))
            opt.step()

    _eager_steps(model_one, opt_one, 1)
    _eager_steps(model_two, opt_two, 2)

    assert int(plan.opt_step_dev.item()) == 1
    for pg, p1, p2 in zip(
        trainable,
        [p for p in model_one.parameters() if p.requires_grad],
        [p for p in model_two.parameters() if p.requires_grad],
        strict=True,
    ):
        assert opt_graph.state[pg]["step"] == 1
        assert torch.allclose(pg.detach(), p1.detach(), atol=1e-6, rtol=1e-5)
        assert torch.allclose(opt_graph.state[pg]["exp_avg"], opt_one.state[p1]["exp_avg"], atol=1e-6, rtol=1e-5)
        assert torch.allclose(opt_graph.state[pg]["exp_avg_sq"], opt_one.state[p1]["exp_avg_sq"], atol=1e-6, rtol=1e-5)
        assert not torch.allclose(pg.detach(), p2.detach(), atol=1e-5, rtol=1e-4)


def test_alternating_cached_shapes_share_monotonic_opt_step_and_match_eager():
    """Alternating between two cached shape plans (shape A -> shape B -> shape A -> eager -> shape B) shares one
    optimizer-owned ``opt_step_dev`` counter (1 -> 2 -> 3 -> 4 -> 5) with exact bias-correction and SR seed parity."""
    torch.manual_seed(99)
    model_graph = _TinyQwen3LoRALM()
    model_eager = copy.deepcopy(model_graph)
    opt_graph = _make_adamw_bf16(model_graph, lr=1e-2, weight_decay=0.01)
    opt_eager = _make_adamw_bf16(model_eager, lr=1e-2, weight_decay=0.01)

    trainable_g = [p for p in model_graph.parameters() if p.requires_grad]
    trainable_e = [p for p in model_eager.parameters() if p.requires_grad]
    shared_grads = [torch.zeros_like(p) for p in trainable_g]
    for p, buf in zip(trainable_g, shared_grads, strict=True):
        p.grad = buf

    # Build two separate per-shape graph plans on the same optimizer (shape A: seq=8, shape B: seq=12).
    s_scale_a, s_skip_a = torch.ones(()), torch.zeros((), dtype=torch.bool)
    s_scale_b, s_skip_b = torch.ones(()), torch.zeros((), dtype=torch.bool)
    plan_a = opt_graph.build_cuda_graph_plan(grad_scale_buf=s_scale_a, skip_buf=s_skip_a)
    plan_b = opt_graph.build_cuda_graph_plan(grad_scale_buf=s_scale_b, skip_buf=s_skip_b)
    assert plan_a is not None and plan_b is not None
    assert plan_a.opt_step_dev is plan_b.opt_step_dev
    assert plan_a.opt_step_dev.data_ptr() == plan_b.opt_step_dev.data_ptr()

    # Alternate: A (step 1) -> B (step 2) -> A (step 3) -> Eager fallback (step 4) -> B (step 5).
    schedule = [
        ("A", 8, 1e-2),
        ("B", 12, 8e-3),
        ("A", 8, 6e-3),
        ("EAGER", 6, 5e-3),
        ("B", 12, 4e-3),
    ]
    param_idx = torch.tensor([_u64_to_i64(sr_param_index(fp.name)) for fp in plan_a.fp32_params], dtype=torch.int64)

    for expected_step, (kind, seq_len, lr) in enumerate(schedule, start=1):
        for g in opt_graph.param_groups:
            g["lr"] = lr
        for g in opt_eager.param_groups:
            g["lr"] = lr

        torch.manual_seed(300 + expected_step)
        ids = torch.randint(0, 32, (2, seq_len))

        if kind == "EAGER":
            opt_graph.zero_grad()
            out_g = model_graph(ids, labels=ids)
            out_g.loss.backward()
            gn_g = local_grad_norm_sq([p.grad for p in trainable_g], device=torch.device("cpu")).sqrt()
            opt_graph.defer_grad_scale(clip_coefficient(1.0, gn_g))
            opt_graph.step()
            opt_graph.zero_grad()
        else:
            plan = plan_a if kind == "A" else plan_b
            s_scale = s_scale_a if kind == "A" else s_scale_b
            s_skip = s_skip_a if kind == "A" else s_skip_b
            for p, buf in zip(trainable_g, shared_grads, strict=True):
                p.grad = buf
            torch._foreach_zero_(shared_grads)
            out_g = model_graph(ids, labels=ids)
            out_g.loss.backward()
            gn_g = local_grad_norm_sq(shared_grads, device=torch.device("cpu")).sqrt()
            s_skip.copy_(torch.isfinite(gn_g).logical_not())
            s_scale.copy_(clip_coefficient(1.0, gn_g))
            plan.prepare_next_step()
            plan.record_step()
            plan.commit_host_step(record_skip_rollback=True)
            opt_graph.settle_step(skipped=False)

            # Verify exact on-device bias corrections and SplitMix64 SR seeds for this monotonic step!
            for idx, fp in enumerate(plan.fp32_params):
                _, _, ss, bc2, _, _ = _step_hparams(fp.group, expected_step)
                assert plan.fp32_hparams_dev[_ROW_STEP_SIZE.value, idx].item() == pytest.approx(ss, rel=1e-6)
                assert plan.fp32_hparams_dev[_ROW_BC2_SQRT.value, idx].item() == pytest.approx(bc2, rel=1e-6)
            dev_seeds = plan._compute_seeds_device(plan.opt_step_dev, param_idx).tolist()
            host_seeds = [sr_seed_pair(_SR_KEY, expected_step, sr_param_index(fp.name))[0] for fp in plan.fp32_params]
            assert dev_seeds == host_seeds

        # Matching eager reference step.
        opt_eager.zero_grad()
        out_e = model_eager(ids, labels=ids)
        out_e.loss.backward()
        gn_e = local_grad_norm_sq([p.grad for p in trainable_e], device=torch.device("cpu")).sqrt()
        opt_eager.defer_grad_scale(clip_coefficient(1.0, gn_e))
        opt_eager.step()
        opt_eager.zero_grad()

        # Both plans see the exact same monotonic device counter.
        assert int(plan_a.opt_step_dev.item()) == expected_step
        assert int(plan_b.opt_step_dev.item()) == expected_step
        for pg, pe in zip(trainable_g, trainable_e, strict=True):
            assert opt_graph.state[pg]["step"] == expected_step
            assert torch.allclose(pg.detach(), pe.detach(), atol=1e-6, rtol=1e-5)
            assert torch.allclose(opt_graph.state[pg]["exp_avg"], opt_eager.state[pe]["exp_avg"], atol=1e-6, rtol=1e-5)
            assert torch.allclose(
                opt_graph.state[pg]["exp_avg_sq"], opt_eager.state[pe]["exp_avg_sq"], atol=1e-6, rtol=1e-5
            )


def test_deferred_scalar_logger_accepts_tensor_token_deltas_without_item_sync(monkeypatch):
    """6-scalar DeferredScalarLogger packs tensor input/output token deltas without calling ``.item()`` on enqueue."""
    logger = DeferredScalarLogger(max_depth=2)
    emitted: list[dict] = []

    def _forbid_item(self):
        raise AssertionError("enqueue must never call Tensor.item()")

    tr_loss = torch.tensor(2.5, dtype=torch.float32)
    grad_norm = torch.tensor(0.75, dtype=torch.float32)
    acc_num = torch.tensor(30.0, dtype=torch.float32)
    acc_den = torch.tensor(40.0, dtype=torch.float32)
    in_tok = torch.tensor(1024, dtype=torch.int64)
    out_tok = torch.tensor(412, dtype=torch.int64)

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", _forbid_item)
        logger.enqueue(
            tr_loss=tr_loss,
            grad_norm=grad_norm,
            token_acc_num=acc_num,
            token_acc_den=acc_den,
            step=3,
            epoch=0.25,
            window_steps=1,
            learning_rate=1e-4,
            start_time=0.0,
            attended_tokens=1024,
            input_tokens_delta=in_tok,
            output_tokens_delta=out_tok,
            flos_delta=1234.0,
        )

    assert tr_loss.item() == 0.0
    assert logger.flush_all(emitted.append) == 1
    assert emitted[0]["input_tokens_delta"] == 1024
    assert emitted[0]["output_tokens_delta"] == 412
    assert emitted[0]["tr_loss_scalar"] == pytest.approx(2.5)
    assert emitted[0]["grad_norm"] == pytest.approx(0.75)
    assert emitted[0]["mean_token_accuracy"] == pytest.approx(0.75)


def test_adamw_bf16_graph_plan_skips_redundant_copy_when_lr_constant(monkeypatch):
    """``prepare_next_step()`` skips host tensor building and copy when schedule hparams are unchanged, and copies
    immediately when ``group['lr']`` changes."""
    import halo.optimizers.adamw_bf16 as adamw_mod  # noqa: PLC0415

    torch.manual_seed(19)
    model = _TinyQwen3LoRALM()
    opt = _make_adamw_bf16(model, lr=1e-3, weight_decay=0.01)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    plan = opt.build_cuda_graph_plan(grad_scale_buf=torch.ones(()), skip_buf=torch.zeros((), dtype=torch.bool))
    assert plan is not None

    copy_calls = {"count": 0}
    orig_copy = adamw_mod._copy_into_device_pinned

    def _spy_copy(host_tensor, dst_dev):
        copy_calls["count"] += 1
        return orig_copy(host_tensor, dst_dev)

    monkeypatch.setattr(adamw_mod, "_copy_into_device_pinned", _spy_copy)

    # Constant LR: repeated prepare_next_step() performs ZERO copies.
    plan.prepare_next_step()
    plan.prepare_next_step()
    assert copy_calls["count"] == 0

    # Changing LR immediately triggers one copy and updates base_hparams_dev.
    opt.param_groups[0]["lr"] = 5e-4
    plan.prepare_next_step()
    assert copy_calls["count"] == 1
    assert plan.fp32_base_hparams_dev[0, 0].item() == pytest.approx(5e-4)

    # Subsequent calls at the new constant LR skip again.
    plan.prepare_next_step()
    assert copy_calls["count"] == 1


def test_cuda_graph_runner_caches_checkpoint_modules_skips_redundant_train_and_defers_zero_grad(monkeypatch):
    """Steady-state full-step mega-graph replay avoids walking the full module tree for checkpoint signatures,
    skips redundant ``model.train()``, and defers ``model.zero_grad()`` until eager/eval/reset."""
    torch.manual_seed(77)
    model = _TinyQwen3LoRALM()
    opt = _make_adamw_bf16(model, lr=1e-2, weight_decay=0.0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_buffers = [torch.zeros_like(p) for p in trainable]
    for p, b in zip(trainable, grad_buffers, strict=True):
        p.grad = b
    plan = opt.build_cuda_graph_plan(grad_scale_buf=torch.ones(()), skip_buf=torch.zeros((), dtype=torch.bool))
    assert plan is not None

    trainer = SimpleNamespace(
        model=model,
        optimizer=opt,
        args=SimpleNamespace(gradient_accumulation_steps=1, max_grad_norm=1.0, use_liger_kernel=False),
        current_gradient_accumulation_steps=1,
        accelerator=SimpleNamespace(sync_gradients=True),
        model_accepts_loss_kwargs=False,
        compute_loss_func=None,
        RECORDS_LOSS_METRICS=False,
        callback_handler=SimpleNamespace(callbacks=[]),
    )
    runner = CudaGraphSftRunner(trainer, warmup_steps=0, max_cached_shapes=2)
    batch = {"input_ids": torch.randint(0, 32, (1, 8)), "labels": torch.randint(0, 32, (1, 8))}
    key = runner.step.__globals__["resolve_batch_graph_key"](
        batch, num_items_in_batch=None, loss_is_scaled_for_ga=False
    )[0]

    entry = _CapturedGraph(
        key=key,
        pool=None,
        fwd_graph=None,
        bwd_graph=None,
        static_inputs={"input_ids": batch["input_ids"].clone(), "labels": batch["labels"].clone()},
        static_num_items=None,
        static_loss_scale=torch.ones(()),
        static_ga_divisor=torch.ones(()),
        cached_ga_steps=1,
        checkpoint_signature=_checkpointing_signature(model),
        static_loss=torch.tensor(1.0),
        static_metrics=_StaticLossMetrics(),
        grad_params=list(trainable),
        grad_buffers=grad_buffers,
        coat_actcomp_active=False,
        mega_graph=_DummyGraph(lambda: None),
        opt_plan=plan,
        static_grad_norm=torch.tensor(0.5),
        static_skip=torch.tensor(False),
        static_grad_scale=torch.ones(()),
        max_grad_norm=1.0,
    )
    runner._graphs[key] = entry

    train_calls = {"count": 0}
    orig_train = model.train
    modules_calls = {"count": 0}
    orig_modules = model.modules

    def _spy_train(mode=True):
        if mode:
            train_calls["count"] += 1
        return orig_train(mode)

    def _spy_modules():
        modules_calls["count"] += 1
        return orig_modules()

    monkeypatch.setattr(model, "train", _spy_train)
    monkeypatch.setattr(model, "modules", _spy_modules)

    for _ in range(4):
        runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(0.0))
        assert runner.mark_fullstep_grads_deferred() is True
        # Deferred zero_grad keeps static grad buffers bound across consecutive steady-state replays.
        assert all(p.grad is b for p, b in zip(trainable, grad_buffers, strict=True))

    # Full module tree walked once (cached thereafter) and model.train() called once across 4 steady-state steps.
    assert modules_calls["count"] == 1
    assert train_calls["count"] == 1
    assert runner.fullstep_replay_steps == 4
    # commit_host_step used zero-allocation fast rollback handle (never built 504-dict _state_before_step).
    assert opt._state_before_step is None
    assert opt._fast_step_rollback is not None

    # Flushing deferred zero_grad (e.g. before eval/eager/reset) immediately clears every param.grad to None.
    runner.flush_deferred_zero_grad()
    assert all(p.grad is None for p in trainable)

    # After eval (model.training=False), next replay restores train mode cleanly.
    model.eval()
    runner.step(model, batch, num_items_in_batch=None, eager_step=lambda: torch.tensor(0.0))
    assert model.training is True
    assert train_calls["count"] == 2


def test_world_sums_single_rank_cpu_avoids_collective_device(monkeypatch):
    """Single-rank ``world_sums`` over CPU tensors or Python scalars must never touch CUDA."""
    import halo.trainers.metrics.world_metrics as wm_mod  # noqa: PLC0415

    monkeypatch.setattr(wm_mod, "is_multi_rank_run", lambda: False)
    monkeypatch.setattr(wm_mod, "collective_device", lambda: (_ for _ in ()).throw(AssertionError("touched CUDA")))

    out = wm_mod.world_sums([torch.tensor(1024, dtype=torch.int64), 0.125])
    assert out == [1024.0, 0.125]
    assert wm_mod.world_sums([0, 0.0]) == [0.0, 0.0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
