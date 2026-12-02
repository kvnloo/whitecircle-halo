#!/usr/bin/env python
"""Cached trainable-parameter clipping and scoped fast ``zero_grad`` stay exact across freezes, model swaps, and
optimizer param-group changes."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.trainers.loop.dataloaders import _fast_trainable_zero_grad
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


class _CountingModel(nn.Module):
    def __init__(self, n_frozen: int = 20, n_train: int = 4):
        super().__init__()
        self.frozen = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(n_frozen)])
        self.trainable = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(n_train)])
        for p in self.frozen.parameters():
            p.requires_grad_(False)
        self.param_walks = 0
        self.orig_zero_grad_calls = 0

    def parameters(self, recurse: bool = True):
        self.param_walks += 1
        return super().parameters(recurse=recurse)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.orig_zero_grad_calls += 1
        super().zero_grad(set_to_none=set_to_none)


class _ClipHarness(GradientClippingMixin):
    def __init__(self, model: nn.Module):
        self.model = model
        self.args = SimpleNamespace(fp16=False, max_grad_norm=1.0)
        self.optimizer = torch.optim.SGD(list(model.trainable.parameters()), lr=1e-2)
        self.clip_inputs: list[list[nn.Parameter]] = []
        self.accelerator = SimpleNamespace(clip_grad_norm_=self._fake_clip)

    def _fake_clip(self, parameters, max_norm, norm_type=2):
        params = list(parameters)
        self.clip_inputs.append(params)
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return torch.tensor(0.0)
        return torch.linalg.vector_norm(torch.stack([g.float().norm() for g in grads]))


def test_clip_grad_norm_caches_trainable_params_and_invalidates():
    model = _CountingModel()
    for p in model.trainable.parameters():
        p.grad = torch.ones_like(p) * 2.0
    trainer = _ClipHarness(model)

    norm1 = trainer._clip_grad_norm(model)
    assert model.param_walks == 1
    norm2 = trainer._clip_grad_norm(model)
    assert model.param_walks == 1, "step 2 must reuse cached trainable params without walking frozen modules"
    assert torch.equal(norm1, norm2)

    # Freezing a param mid-run drops it from clipped params immediately.
    first_trainable = next(model.trainable.parameters())
    first_trainable.requires_grad_(False)
    trainer._clip_grad_norm(model)
    assert id(first_trainable) not in {id(p) for p in trainer.clip_inputs[-1]}
    assert model.param_walks == 1

    # Adding a param group invalidates the cache and re-walks model.parameters().
    first_trainable.requires_grad_(True)
    extra = next(model.frozen.parameters())
    extra.requires_grad_(True)
    trainer.optimizer.add_param_group({"params": [extra]})
    trainer._clip_grad_norm(model)
    assert model.param_walks == 2
    assert id(extra) in {id(p) for p in trainer.clip_inputs[-1]}

    # Explicit cache clear (as _configure_wrapped_model does) re-walks cleanly.
    trainer._trainable_params_cache = None
    trainer._clip_grad_norm(model)
    assert model.param_walks == 3


def test_fast_trainable_zero_grad_skips_frozen_walk_and_restores():
    model = _CountingModel(n_frozen=20, n_train=4)
    trainer = _ClipHarness(model)
    frozen_p = next(model.frozen.parameters())
    frozen_p.grad = torch.ones_like(frozen_p)

    with _fast_trainable_zero_grad(model, trainer):
        # First call runs full orig zero_grad to clear any pre-existing stray grads.
        for p in model.trainable.parameters():
            p.grad = torch.ones_like(p)
        model.zero_grad()
        assert frozen_p.grad is None
        assert all(p.grad is None for p in model.trainable.parameters())
        assert model.orig_zero_grad_calls == 1

        # Subsequent calls clear trainable grads directly without walking frozen modules.
        for p in model.trainable.parameters():
            p.grad = torch.ones_like(p)
        model.zero_grad()
        assert all(p.grad is None for p in model.trainable.parameters())
        assert model.orig_zero_grad_calls == 1

        # set_to_none=False falls back to orig zero_grad.
        for p in model.trainable.parameters():
            p.grad = torch.ones_like(p)
        model.zero_grad(set_to_none=False)
        assert all(p.grad is not None and (p.grad == 0).all() for p in model.trainable.parameters())
        assert model.orig_zero_grad_calls == 2

        # Adding an optimizer param group triggers fallback to orig zero_grad.
        extra = next(model.frozen.parameters())
        extra.requires_grad_(True)
        extra.grad = torch.ones_like(extra)
        trainer.optimizer.add_param_group({"params": [extra]})
        model.zero_grad()
        assert extra.grad is None
        assert model.orig_zero_grad_calls == 3

    # After context exit, model.zero_grad is fully restored.
    assert "zero_grad" not in model.__dict__
    model.zero_grad()
    assert model.orig_zero_grad_calls == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
