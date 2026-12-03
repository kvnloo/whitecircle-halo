#!/usr/bin/env python
"""The undistributed load path, and what decides whether it wraps MoE experts. Wrapping a dense model patches zero MoE
layers after the whole load; skipping leaves the stock loop while the run pays the Liger force-off."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from transformers import CONFIG_MAPPING

import halo.model_loading.parallel.loader as model_loading
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.model_source import ModelSource
from halo.models.moe.config_fields import has_routed_experts
from tests.common.parallelism import make_parallelism_config

_PC_MOD = "halo.distributed.parallelism_config"


def _pc(**kwargs) -> ParallelismConfig:
    with patch(f"{_PC_MOD}.validate_nvlink_domain_against_fabric"):
        return make_parallelism_config(world_size=8, gpus_per_node=8, **kwargs)


def _dispatch(pc: ParallelismConfig, model_type: str) -> list:
    """The weight load is stubbed; returns the EP configs the EP layers got."""
    wrapped: list = []
    loaded = nn.Linear(2, 2)

    config = CONFIG_MAPPING[model_type]()
    with (
        patch.object(model_loading, "get_local_rank", return_value=0),
        patch.object(model_loading, "load_whole_model", return_value=loaded),
        patch.object(model_loading, "apply_ep_layers", side_effect=lambda m, cfg: wrapped.append(cfg) or m),
    ):
        model = model_loading._dispatch_model_loading(
            ModelSource("stub/checkpoint", None, "stub/checkpoint"),
            pc,
            SimpleNamespace(),
            config,
            torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
            quantization_config=None,
            preserve_checkpoint_precision=False,
            wraps_experts=pc.needs_ep_layers and has_routed_experts(config),
            model_kwargs={},
        )

    assert model is loaded, "the undistributed path must return the loaded model itself"
    return wrapped


def test_a_moe_gets_the_expert_wrappers_without_any_expert_distribution():
    """This puts experts under grouped GEMM and, with ``fsdp_shard_ep1_experts``, FSDP's reduce-scatter."""
    pc = _pc(use_grouped_gemm=True)
    assert pc.ep_size == 1 and pc.needs_ep_layers and pc.fsdp_shard_ep1_experts, "premise"

    wrapped = _dispatch(pc, "qwen3_moe")

    assert len(wrapped) == 1
    assert wrapped[0].ep_size == 1, "an ep1 wrapper distributes nothing"


def test_preloaded_tokenizer_gets_right_padding_side():
    """Reusing a VLM processor tokenizer must still enforce right padding before check_tokenizer runs."""
    pc = _pc()
    preloaded = SimpleNamespace(padding_side="left")
    seen_sides: list[str] = []
    loaded = nn.Linear(2, 2)
    config = CONFIG_MAPPING["qwen2"]()

    with (
        patch.object(model_loading, "configure_float32_matmul_precision"),
        patch.object(model_loading, "agree_rank_uniform_env"),
        patch.object(model_loading, "resolve_model_source", return_value=ModelSource("stub/vlm", None, "stub/vlm")),
        patch.object(model_loading, "resolve_build_config", return_value=config),
        patch.object(model_loading, "resolve_auto_model_class", return_value=SimpleNamespace()),
        patch.object(model_loading, "reject_unsupported_model"),
        patch.object(model_loading, "reject_remote_composite"),
        patch.object(model_loading, "reject_unsupported_load"),
        patch.object(model_loading, "reject_ep_without_family"),
        patch.object(model_loading, "apply_family_patches", return_value="sdpa"),
        patch.object(model_loading, "_dispatch_model_loading", return_value=loaded),
        patch.object(model_loading, "apply_run_model_policies"),
        patch.object(model_loading.AutoTokenizer, "from_pretrained") as tok_from_pretrained,
    ):
        _model, tok = model_loading.load_distributed_model(
            model_name_or_path="stub/vlm",
            parallelism_config=pc,
            dtype=torch.bfloat16,
            trust_remote_code=False,
            use_liger_kernel=False,
            preloaded_tokenizer=preloaded,
            check_tokenizer=lambda t: seen_sides.append(t.padding_side),
        )

    assert tok is preloaded
    assert preloaded.padding_side == "right"
    assert seen_sides == ["right"]
    tok_from_pretrained.assert_not_called()


def test_a_dense_model_is_never_wrapped_even_with_grouped_gemm_requested():
    """``use_grouped_gemm`` is a default; a dense model reaching ``apply_ep_layers`` patches zero layers and raises."""
    assert _dispatch(_pc(use_grouped_gemm=True), "llama") == []


def test_the_wrappers_are_off_when_the_run_turns_grouped_gemm_off():
    """The knob is the whole gate at ``ep_size == 1``."""
    pc = _pc(use_grouped_gemm=False)
    assert not pc.needs_ep_layers, "premise"

    assert _dispatch(pc, "qwen3_moe") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
