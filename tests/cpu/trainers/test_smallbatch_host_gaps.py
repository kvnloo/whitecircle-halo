#!/usr/bin/env python
"""Unit tests for Wave 6 small-batch host-gap eliminations (0-ULP bit-exact):
1. ``_fast_idempotent_train`` skips redundant recursive ``model.train(True)`` walks inside ``_run_epoch``.
2. ``DistributedTrainerMixin.training_step`` defers token/attention-FLOP metric kernels until after
   ``super().training_step`` on non-CP/PP runs while preserving exact metric values and mutation safety.
3. ``world_sums`` avoids pinned staging + ``CatArrayBatchedCopy`` on single-rank calls with <= 1 device scalar.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.dataloaders import _fast_idempotent_train
from halo.trainers.metrics import world_metrics


class _TrainCountingModel(nn.Module):
    def __init__(self, n_blocks: int = 8):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(n_blocks)])
        self.orig_train_calls: list[bool] = []

    def train(self, mode: bool = True):
        self.orig_train_calls.append(mode)
        return super().train(mode)


class _WrappedCountingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.module = _TrainCountingModel(4)
        self.orig_train_calls: list[bool] = []

    def train(self, mode: bool = True):
        self.orig_train_calls.append(mode)
        return super().train(mode)


def test_fast_idempotent_train_skips_redundant_walks_and_invalidates():
    model = _TrainCountingModel(n_blocks=8)
    model.eval()
    model.orig_train_calls.clear()

    with _fast_idempotent_train(model):
        # First train(True) performs full recursive walk.
        assert model.train() is model
        assert model.orig_train_calls == [True]
        assert model.training and all(b.training for b in model.blocks)

        # Repeated train(True) calls are O(1) no-ops while training remains True.
        assert model.train() is model
        assert model.train(True) is model
        assert model.orig_train_calls == [True]

        # eval() / train(False) invalidates cache and runs full walk.
        assert model.eval() is model
        assert model.orig_train_calls == [True, False]
        assert not model.training and all(not b.training for b in model.blocks)

        # Subsequent train(True) re-walks the full tree.
        assert model.train() is model
        assert model.orig_train_calls == [True, False, True]
        assert model.training and all(b.training for b in model.blocks)

        # Direct attribute mutation model.training = False invalidates cache too.
        model.training = False
        assert model.train() is model
        assert model.orig_train_calls == [True, False, True, True]

        # Non-bool argument delegates to PyTorch's ValueError validation.
        with pytest.raises(ValueError, match="boolean"):
            model.train("yes")  # type: ignore[arg-type]

    # Context exit restores original model.train cleanly.
    assert "train" not in model.__dict__
    model.train()
    assert model.orig_train_calls[-1] is True
    assert len(model.orig_train_calls) == 6  # includes the failed non-bool delegation + restored call


def test_fast_idempotent_train_detects_inner_module_eval():
    wrapped = _WrappedCountingModel()
    with _fast_idempotent_train(wrapped):
        wrapped.train()
        assert wrapped.orig_train_calls == [True]
        # Flipping wrapped.module.eval() directly invalidates the fast path.
        wrapped.module.eval()
        wrapped.train()
        assert wrapped.orig_train_calls == [True, True]
        assert wrapped.module.training


def test_training_step_defers_token_metrics_non_cp_and_keeps_exact_counts():
    events: list[str] = []

    class _BaseTrainer:
        def training_step(self, model, inputs, num_items_in_batch=None):
            events.append("super_training_step")
            # Simulate compute_loss mutating the caller's inputs dict.
            inputs.pop("labels", None)
            return torch.tensor(1.25)

    class _Harness(DistributedTrainerMixin, _BaseTrainer):
        def __init__(self, *, is_cp: bool = False):
            self._pp_runner = None
            self.parallelism_config = SimpleNamespace(is_cp_mode=is_cp)
            self.accelerator = SimpleNamespace(sync_gradients=False)
            self._memory_margin_checked = True
            self._window_modules = ()
            self._window_end_armed = None
            self._local_unmasked_token_accum = None
            self._local_attention_work_accum = None
            self._attention_work_bound = True
            self._attention_layout = None

        def _extract_output_token_count(self, inputs):
            events.append("extract_output_tokens")
            return super()._extract_output_token_count(inputs)

        def _accumulate_attention_flops(self, inputs):
            events.append("accumulate_attn_flops")
            return super()._accumulate_attention_flops(inputs)

        def _finish_fsdp2_backward(self, model):
            pass

    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "labels": torch.tensor([[-100, 2, 3, -100]]),
    }
    harness = _Harness(is_cp=False)
    loss = harness.training_step(nn.Linear(2, 2), dict(batch))
    assert float(loss) == pytest.approx(1.25)
    assert events == ["super_training_step", "extract_output_tokens", "accumulate_attn_flops"]
    assert int(harness._local_unmasked_token_accum) == 2

    # CP mode preserves eager pre-step ordering.
    events.clear()
    cp_harness = _Harness(is_cp=True)
    cp_harness.training_step(nn.Linear(2, 2), dict(batch))
    assert events == ["extract_output_tokens", "accumulate_attn_flops", "super_training_step"]
    assert int(cp_harness._local_unmasked_token_accum) == 2


def test_world_sums_single_rank_fast_path_matches_column():
    assert world_metrics.world_sums([]) == []
    assert world_metrics.world_sums([0, 3.5, torch.tensor(7, dtype=torch.int64)]) == [0.0, 3.5, 7.0]
    nan_vals = world_metrics.world_sums([torch.tensor(float("nan")), float("inf"), -2])
    assert math.isnan(nan_vals[0]) and math.isinf(nan_vals[1]) and nan_vals[2] == -2.0


def test_cuda_graph_embed_and_dual_stream_guards(monkeypatch):
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    monkeypatch.delenv("HALO_IN_GRAPH_DUAL_STREAM", raising=False)
    monkeypatch.delenv("HALO_IN_GRAPH_DUAL_STREAM_MIN_TOKENS", raising=False)
    assert cgd.in_graph_dual_stream_enabled() is False
    assert cgd.in_graph_dual_stream_min_tokens() == 4096
    monkeypatch.setenv("HALO_IN_GRAPH_DUAL_STREAM", "1")
    assert cgd.in_graph_dual_stream_enabled() is True

    with cgd._in_graph_dual_stream_scope(True):
        assert cgd._in_graph_dual_stream_state[0] is True
    assert cgd._in_graph_dual_stream_state[0] is False

    embed = nn.Embedding(16, 8)
    embed.weight.requires_grad_(False)
    embed.embed_norm = nn.LayerNorm(8, elementwise_affine=True)
    embed.embed_norm.weight.requires_grad_(False)
    embed.embed_norm.bias.requires_grad_(False)
    backbone = SimpleNamespace(embed_tokens=embed)
    assert cgd._can_run_embed_in_graph(backbone) is True

    embed.embed_norm.bias.requires_grad_(True)
    assert cgd._can_run_embed_in_graph(backbone) is False
    embed.embed_norm.bias.requires_grad_(False)
    embed.embed_norm.weight.requires_grad_(True)
    assert cgd._can_run_embed_in_graph(backbone) is False
    embed.embed_norm.weight.requires_grad_(False)
    handle = embed.register_forward_hook(lambda *_a: None)
    assert cgd._can_run_embed_in_graph(backbone) is False
    handle.remove()
    assert cgd._can_run_embed_in_graph(backbone) is True


def test_inkling2_mm_embed_bypass_guards():
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    calls: list[str] = []

    class _FakeBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(16, 8)
            self.embed_tokens.weight.requires_grad_(False)
            self._halo_cuda_graph_installed = True

        def forward(self, input_ids=None, inputs_embeds=None, **_kw):
            calls.append(f"backbone:{input_ids is not None}:{inputs_embeds is not None}")
            return SimpleNamespace(
                last_hidden_state=torch.zeros(1, 4, 8),
                cache=None,
                hidden_states=None,
                attentions=None,
                router_logits=None,
            )

    class Inkling2LoopModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _FakeBackbone()

        def get_input_embeddings(self):
            return self.language_model.embed_tokens

        def forward(self, input_ids=None, pixel_values=None, inputs_embeds=None, **_kw):
            calls.append(f"orig_mm:{pixel_values is not None}")
            return "orig"

    class _FakeMuseGlimmerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _FakeBackbone()

        def get_input_embeddings(self):
            return self.language_model.embed_tokens

        def forward(self, input_ids=None, pixel_values=None, inputs_embeds=None, **_kw):
            return "glimmer"

    class _FakeTop(nn.Module):
        def __init__(self, mm):
            super().__init__()
            self.model = mm

    non_ink = _FakeTop(_FakeMuseGlimmerModel())
    cgd._install_inkling2_mm_embed_bypass(non_ink, non_ink.model.language_model)
    assert getattr(non_ink.model, "_halo_embed_bypass_installed", False) is False
    assert non_ink.model(input_ids=torch.zeros(1, 4, dtype=torch.long)) == "glimmer"

    top = _FakeTop(Inkling2LoopModel())
    top.model.language_model.train()
    cgd._install_inkling2_mm_embed_bypass(top, top.model.language_model)
    assert getattr(top.model, "_halo_embed_bypass_installed", False) is True
    # CPU tensor -> does not bypass (input_ids.is_cuda is False); verify multimodal fallback too.
    assert top.model(input_ids=torch.zeros(1, 4, dtype=torch.long)) == "orig"
    assert top.model(input_ids=torch.zeros(1, 4, dtype=torch.long), pixel_values=torch.zeros(1)) == "orig"
    assert calls == ["orig_mm:False", "orig_mm:True"]


def test_captured_entry_pins_lora_tile_meta_across_cache_evictions():
    import gc  # noqa: PLC0415
    import threading  # noqa: PLC0415
    import weakref  # noqa: PLC0415

    from halo.kernels import lorafusion_attn as lfa  # noqa: PLC0415
    from halo.trainers import cuda_graph_decoder as cgd  # noqa: PLC0415

    lfa._packed_tile_meta_cache.clear()
    lfa._packed_tile_ptrs_meta_cache.clear()
    lfa._fwd_tile_meta_cache.clear()
    dev = torch.device("cpu")

    # Simulate forward + autograd-worker-thread backward metadata lookups during CUDA Graph capture.
    with lfa.record_lora_tile_meta_refs() as captured_meta_refs:
        fwd_meta, _ = lfa._get_fwd_packed_tile_meta((0, 64), (64, 64), 32, dev)

        bwd_results: list[tuple[torch.Tensor, ...]] = []

        def _autograd_worker():
            g1, s1, _ = lfa._get_packed_tile_meta((0, 64), (64, 64), 64, dev)
            ptrs = lfa._get_packed_tile_meta_ptrs((0, 64), (64, 64), 64, dev)
            assert ptrs is not None
            g2, s2, _ = ptrs
            bwd_results.append((g1, s1, g2, s2))

        worker = threading.Thread(target=_autograd_worker)
        worker.start()
        worker.join()
        assert len(bwd_results) == 1
        g1, s1, g2, s2 = bwd_results[0]

    pinned = tuple({id(t): t for t in captured_meta_refs}.values())
    assert len(pinned) == 5
    entry = cgd._CapturedEntry(
        fwd_graph=None,
        bwd_graph=None,
        static_user_inputs=(),
        static_out=torch.empty(0),
        static_grad_out=torch.empty(0),
        static_grads=(),
        trainable_params=(),
        clone_grads=False,
        pinned_meta_tensors=pinned,
    )

    tracked = [
        (weakref.ref(t), t.data_ptr(), t.clone())
        for t in (fwd_meta, g1, s1, g2, s2)
    ]
    bwd_results.clear()
    del fwd_meta, g1, s1, g2, s2, _autograd_worker, worker, captured_meta_refs, pinned

    # Evict all three 32-entry global metadata caches via >32 distinct keys.
    for i in range(40):
        w = 64 + 8 * (i + 1)
        lfa._get_fwd_packed_tile_meta((0, w), (w, w), 32, dev)
        lfa._get_packed_tile_meta((0, w), (w, w), 64, dev)
        lfa._get_packed_tile_meta_ptrs((0, w), (w, w), 64, dev)
    gc.collect()

    # Every metadata tensor referenced by the live _CapturedEntry must survive eviction with identical ptr/data.
    for ref, orig_ptr, orig_vals in tracked:
        alive = ref()
        assert alive is not None, "Captured CUDA Graph LoRA metadata tensor was freed after cache eviction!"
        assert alive.data_ptr() == orig_ptr
        assert torch.equal(alive, orig_vals)
        del alive

    # Releasing _CapturedEntry releases the pinned metadata tensors cleanly (no global leak).
    del entry
    gc.collect()
    for ref, _, _ in tracked:
        assert ref() is None


def test_record_lora_tile_meta_refs_overlapping_non_lifo_multi_element_tensors():
    from halo.kernels import lorafusion_attn as lfa  # noqa: PLC0415

    cm1 = lfa.record_lora_tile_meta_refs()
    cm2 = lfa.record_lora_tile_meta_refs()
    refs1 = cm1.__enter__()
    refs2 = cm2.__enter__()
    try:
        t_a = torch.arange(8, dtype=torch.int32)
        t_b = torch.arange(8, dtype=torch.int32)
        lfa._pin_tile_meta_tensors(t_a)
        # Exit cm1 first (non-LIFO) while both sinks hold multi-element tensors; must remove by identity, not `==`.
        cm1.__exit__(None, None, None)
        lfa._pin_tile_meta_tensors(t_b)
        assert len(refs1) == 1 and refs1[0] is t_a
        assert len(refs2) == 2 and refs2[0] is t_a and refs2[1] is t_b
    finally:
        cm2.__exit__(None, None, None)
    assert not lfa._active_meta_pin_sinks


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
