#!/usr/bin/env python
"""The chunked GRPO lifecycle loads identical Qwen3 norm implementations before and after training."""

import pytest

from tests.common.repo import probe_findings


def test_qk_norms_match_after_late_trainer_patch_and_reload():
    script = """
import tempfile

from accelerate import PartialState
from liger_kernel.transformers import _apply_liger_kernel_to_instance
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.model_loading.liger.dispatch import LIGER_APPLIED_CONFIG_ATTR, trl_reapplication_config
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.offline_grpo import load_liger_class_patched_model

PartialState()

def qk_forwards(model):
    targets = {
        name: module.forward.__func__
        for name, module in model.named_modules()
        if name.endswith((".self_attn.q_norm", ".self_attn.k_norm"))
    }
    assert targets, "the fixture must exercise Qwen3 attention q/k norms"
    return targets

with tempfile.TemporaryDirectory() as checkpoint:
    Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).save_pretrained(checkpoint)
    original = load_liger_class_patched_model(checkpoint, attn_implementation="eager")
    before = qk_forwards(original)
    applied = getattr(original.config, LIGER_APPLIED_CONFIG_ATTR)
    _apply_liger_kernel_to_instance(original, **trl_reapplication_config(original.config, applied))
    restored = load_liger_class_patched_model(checkpoint, attn_implementation="eager")
    findings = []
    for phase, model in (("after trainer patch", original), ("after reload", restored)):
        after = qk_forwards(model)
        if before.keys() != after.keys():
            findings.append(f"{phase}: target sets differ")
        findings.extend(f"{phase}: {name}" for name in before.keys() & after.keys() if before[name] is not after[name])
    print("MISMATCHES:" + "|".join(findings))
"""
    assert not probe_findings(script, "MISMATCHES:")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
