#!/usr/bin/env python
"""SM120 default FlashAttention-2 selection, kill switch, sink-model preservation, Muse Glimmer FA2 kwargs contract,
and CUDA-gated FA2-vs-FA4 parity, 2-replay CUDA Graph, and cold-L2 microbench checks."""

from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import (
    Gemma4Config,
    GptOssConfig,
    GraniteSWAConfig,
    MuseGlimmerConfig,
    MuseGlimmerTextConfig,
    Qwen3Config,
)
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextAttention

from halo import hardware
from halo.distributed.context_parallel import ulysses_attention as cp_ulysses
from halo.entrypoints import model_setup
from halo.env import env_pinned, sm120_prefer_fa2_enabled
from halo.model_loading.parallel import loader as model_loading
from halo.models.attention import selection as attention_mod
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)
from tests.common.parallelism import make_parallelism_config


def _muse_config() -> MuseGlimmerConfig:
    return MuseGlimmerConfig(
        text_config=dict(TINY_MUSE_GLIMMER_TEXT_CONFIG),
        vision_config=dict(TINY_MUSE_GLIMMER_VISION_CONFIG),
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )


def _qwen3_config() -> Qwen3Config:
    return Qwen3Config(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
    )


def _gpt_oss_config() -> GptOssConfig:
    return GptOssConfig(
        num_hidden_layers=1,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        num_local_experts=2,
        num_experts_per_tok=1,
        vocab_size=128,
    )


@contextlib.contextmanager
def _fake_gpu(
    capability: tuple[int, int],
    *,
    fa2_available: bool = True,
    fa2_imports: bool = True,
    fa4_imports: bool = True,
):
    """Patch CUDA capability and flash-kernel probes without requiring a physical GPU."""

    def _fake_flash_kernel(attn_impl: str, *, varlen: bool = True):
        del varlen
        if attn_impl == "flash_attention_2":
            if not fa2_imports:
                raise ImportError("flash_attn absent")

            def _fa2(q, k, v, **kwargs):
                return q

            _fa2._tag = "fa2"
            return _fa2
        if attn_impl == "flash_attention_3":

            def _fa3(q, k, v, **kwargs):
                return q

            _fa3._tag = "fa3"
            return _fa3
        if attn_impl == "flash_attention_4":
            if not fa4_imports:
                raise ImportError("flash_attn.cute absent")

            def _fa4(q, k, v, *, learnable_sink=None, **kwargs):
                return q

            _fa4._tag = "fa4"
            return _fa4
        raise ImportError(f"{attn_impl} absent")

    with (
        patch.object(hardware.torch.cuda, "is_available", lambda: True),
        patch.object(hardware.torch.cuda, "get_device_capability", lambda *a, **k: capability),
        patch.object(attention_mod, "is_flash_attn_2_available", lambda: fa2_available),
        patch.object(model_setup, "is_flash_attn_2_available", lambda: fa2_available),
        patch.object(attention_mod, "flash_kernel", side_effect=_fake_flash_kernel),
        patch.object(cp_ulysses, "flash_kernel", side_effect=_fake_flash_kernel),
    ):
        yield


@pytest.mark.parametrize(
    ("capability", "expected_sm120", "expected_blackwell"),
    [
        ((7, 5), False, False),
        ((8, 0), False, False),
        ((8, 9), False, False),
        ((9, 0), False, False),
        ((10, 0), False, True),
        ((10, 3), False, True),
        ((11, 0), False, True),
        ((12, 0), True, True),
        ((12, 1), True, True),
    ],
)
def test_is_sm120_gpu_classifies_only_major_12(capability, expected_sm120, expected_blackwell):
    with (
        patch.object(hardware.torch.cuda, "is_available", lambda: True),
        patch.object(hardware.torch.cuda, "get_device_capability", lambda *a, **k: capability),
    ):
        assert hardware.is_sm120_gpu() is expected_sm120
        assert hardware.is_blackwell_gpu() is expected_blackwell


def test_is_sm120_gpu_is_false_without_cuda():
    with patch.object(hardware.torch.cuda, "is_available", lambda: False):
        assert hardware.is_sm120_gpu() is False


def test_sm120_prefer_fa2_env_default_and_override(monkeypatch):
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    assert sm120_prefer_fa2_enabled() is True
    with env_pinned("HALO_SM120_PREFER_FA2", "0"):
        assert sm120_prefer_fa2_enabled() is False
    with env_pinned("HALO_SM120_PREFER_FA2", "false"):
        assert sm120_prefer_fa2_enabled() is False
    with env_pinned("HALO_SM120_PREFER_FA2", "1"):
        assert sm120_prefer_fa2_enabled() is True


@pytest.mark.parametrize(
    ("capability", "env_val", "fa2_available", "fa2_imports", "expected"),
    [
        ((12, 0), None, True, True, "flash_attention_2"),
        ((12, 0), "1", True, True, "flash_attention_2"),
        ((12, 0), "0", True, True, "flash_attention_4"),
        ((12, 0), "1", False, True, "flash_attention_4"),
        ((12, 0), "1", True, False, "flash_attention_4"),
        ((10, 0), None, True, True, "flash_attention_4"),
        ((10, 3), None, True, True, "flash_attention_4"),
        ((11, 0), None, True, True, "flash_attention_4"),
        ((9, 0), None, True, True, "flash_attention_3"),
        ((8, 0), None, True, True, "flash_attention_2"),
    ],
    ids=[
        "sm120_default_fa2",
        "sm120_explicit_1_fa2",
        "sm120_kill_switch_0_fa4",
        "sm120_fa2_dist_missing_fa4",
        "sm120_fa2_import_broken_fa4",
        "sm100_keeps_fa4",
        "sm103_keeps_fa4",
        "sm110_keeps_fa4",
        "sm90_keeps_fa3",
        "sm80_keeps_fa2",
    ],
)
def test_detect_attention_impl_sm120_matrix(monkeypatch, capability, env_val, fa2_available, fa2_imports, expected):
    if env_val is None:
        monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    else:
        monkeypatch.setenv("HALO_SM120_PREFER_FA2", env_val)
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    with _fake_gpu(capability, fa2_available=fa2_available, fa2_imports=fa2_imports):
        assert attention_mod._detect_attention_impl() == expected
        if capability[0] >= 10:
            assert attention_mod.preferred_flash_impl() == "flash_attention_4"


def test_detect_attention_impl_logs_sm120_fa2_default(caplog, monkeypatch):
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    with (
        _fake_gpu((12, 0), fa2_available=True, fa2_imports=True),
        caplog.at_level("INFO", logger=attention_mod.logger.name),
    ):
        detected = attention_mod._detect_attention_impl()
    assert detected == "flash_attention_2"
    messages = [r.getMessage() for r in caplog.records if r.name == attention_mod.logger.name]
    assert len(messages) == 1
    assert "flash_attention_2 is this GPU's flash backend (flash_attn installed on SM120);" in messages[0]


def test_resolve_attn_muse_and_qwen3_select_fa2_on_sm120_and_fa4_on_sm100(monkeypatch):
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    for config_factory in (_muse_config, _qwen3_config):
        with _fake_gpu((12, 0)):
            assert (
                attention_mod.resolve_attn_implementation(
                    config_factory(), None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
                )
                == "flash_attention_2"
            )
        with _fake_gpu((10, 0)):
            assert (
                attention_mod.resolve_attn_implementation(
                    config_factory(), None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
                )
                == "flash_attention_4"
            )
        with _fake_gpu((10, 3)):
            assert (
                attention_mod.resolve_attn_implementation(
                    config_factory(), None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
                )
                == "flash_attention_4"
            )


def test_resolve_attn_kill_switch_and_explicit_fa4_pin_on_sm120(monkeypatch):
    with env_pinned("HALO_SM120_PREFER_FA2", "0"), _fake_gpu((12, 0)):
        assert (
            attention_mod.resolve_attn_implementation(
                _muse_config(), None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "flash_attention_4"
        )
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    with _fake_gpu((12, 0)):
        assert (
            attention_mod.resolve_attn_implementation(
                _muse_config(), "flash_attention_4", torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "flash_attention_4"
        )


@pytest.mark.parametrize(
    "sinks_policy",
    [SinksPolicy.LIVE, SinksPolicy.TRAINABLE, SinksPolicy.NEUTRALIZED],
    ids=["live", "trainable", "neutralized"],
)
def test_gpt_oss_keeps_fa4_on_sm120_across_all_sink_policies(monkeypatch, sinks_policy):
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    with _fake_gpu((12, 0), fa2_available=True, fa2_imports=True, fa4_imports=True):
        resolved = attention_mod.resolve_attn_implementation(
            _gpt_oss_config(), None, torch.bfloat16, sinks_policy=sinks_policy
        )
    assert resolved == "flash_attention_4"


def test_granite_swa_with_declared_sinks_keeps_fa4_on_sm120(monkeypatch):
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    config = GraniteSWAConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    with _fake_gpu((12, 0), fa2_available=True, fa2_imports=True, fa4_imports=True):
        resolved = attention_mod.resolve_attn_implementation(
            config, None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "flash_attention_4"


def test_wide_head_dim_model_still_redirects_to_sdpa_on_sm120(monkeypatch):
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    config = Gemma4Config(
        text_config={
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "global_head_dim": 512,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 128,
        }
    )
    with _fake_gpu((12, 0), fa2_available=True, fa2_imports=True, fa4_imports=True):
        resolved = attention_mod.resolve_attn_implementation(
            config, None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
        )
    assert resolved == "sdpa"


def test_cp_mode_on_sm120_auto_uses_fa2_and_explicit_fa4_stays_fa4(monkeypatch):
    pc = make_parallelism_config(world_size=2, gpus_per_node=2, cp_size=2)
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    cp_ulysses._flash_attn_func.cache_clear()
    try:
        with _fake_gpu((12, 0)), patch.object(model_loading, "logger"):
            auto_cfg = _muse_config()
            resolved = model_loading._resolve_run_attention(
                auto_cfg,
                pc,
                None,
                torch.bfloat16,
                sinks_policy=SinksPolicy.NEUTRALIZED,
                sinks_drawn=False,
            )
            assert resolved == "flash_attention_2"
            assert attention_mod.supports_fa4_backward(auto_cfg) is False
            assert cp_ulysses._flash_attn_func(allow_fa4=False)._tag == "fa2"

            pinned_cfg = _muse_config()
            resolved_pinned = model_loading._resolve_run_attention(
                pinned_cfg,
                pc,
                "flash_attention_4",
                torch.bfloat16,
                sinks_policy=SinksPolicy.NEUTRALIZED,
                sinks_drawn=False,
            )
            assert resolved_pinned == "flash_attention_4"
            assert attention_mod.supports_fa4_backward(pinned_cfg) is True
            assert cp_ulysses._flash_attn_func(allow_fa4=True)._tag == "fa4"

        with env_pinned("HALO_SM120_PREFER_FA2", "0"), _fake_gpu((12, 0)), patch.object(model_loading, "logger"):
            kill_cfg = _muse_config()
            resolved_off = model_loading._resolve_run_attention(
                kill_cfg,
                pc,
                None,
                torch.bfloat16,
                sinks_policy=SinksPolicy.NEUTRALIZED,
                sinks_drawn=False,
            )
            assert resolved_off == "flash_attention_4"
            assert attention_mod.supports_fa4_backward(kill_cfg) is True
    finally:
        cp_ulysses._flash_attn_func.cache_clear()


def test_padded_and_packed_muse_and_granite_swa_on_sm120(monkeypatch):
    """Padded and packed Muse resolve to FA2 on SM120; Granite SWA keeps FA4 and never regresses to sdpa/eager."""
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    model_args = SimpleNamespace(attn_implementation=None)
    muse_cfg = _muse_config()
    granite_cfg = GraniteSWAConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    with _fake_gpu((12, 0)):
        padded_muse_req = model_setup.default_padded_attn_implementation(
            model_args, sinks_reset=True, checkpoint_config=muse_cfg
        )
        assert padded_muse_req is None
        assert (
            attention_mod.resolve_attn_implementation(
                muse_cfg, padded_muse_req, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "flash_attention_2"
        )

        packed_muse_req = model_setup.default_training_rows_attn_implementation(
            model_args,
            packing=True,
            padding_free=False,
            per_device_train_batch_size=1,
            dtype=torch.bfloat16,
            checkpoint_config=muse_cfg,
        )
        assert packed_muse_req is None
        assert (
            attention_mod.resolve_attn_implementation(
                _muse_config(), packed_muse_req, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "flash_attention_2"
        )

        padded_granite_req = model_setup.default_padded_attn_implementation(
            model_args, sinks_reset=True, checkpoint_config=granite_cfg
        )
        assert padded_granite_req is None
        assert (
            attention_mod.resolve_attn_implementation(
                granite_cfg, padded_granite_req, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "flash_attention_4"
        )


def test_sm120_absent_fa2_under_full_determinism_avoids_fa4(monkeypatch):
    """When FA2 is absent on SM120 and FLASH_ATTENTION_DETERMINISTIC=1, avoid FA4 and fall back safely."""
    monkeypatch.delenv("HALO_SM120_PREFER_FA2", raising=False)
    with env_pinned("FLASH_ATTENTION_DETERMINISTIC", "1"), _fake_gpu((12, 0), fa2_available=False, fa2_imports=False):
        assert attention_mod._detect_attention_impl() == "sdpa"
        assert (
            attention_mod.resolve_attn_implementation(
                _muse_config(), None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "sdpa"
        )
        assert (
            attention_mod.resolve_attn_implementation(
                _muse_config(), "flash_attention_4", torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "sdpa"
        )
        assert (
            attention_mod.resolve_attn_implementation(
                _gpt_oss_config(), None, torch.bfloat16, sinks_policy=SinksPolicy.LIVE
            )
            == "flex_attention"
        )

    # Without determinism, absent FA2 on SM120 still falls back to FA4; SM100 keeps FA4 under determinism at hd=128.
    with env_pinned("FLASH_ATTENTION_DETERMINISTIC", "0"), _fake_gpu((12, 0), fa2_available=False, fa2_imports=False):
        assert attention_mod._detect_attention_impl() == "flash_attention_4"
    with env_pinned("FLASH_ATTENTION_DETERMINISTIC", "1"), _fake_gpu((10, 0), fa2_available=False, fa2_imports=False):
        assert (
            attention_mod.resolve_attn_implementation(
                _muse_config(), None, torch.bfloat16, sinks_policy=SinksPolicy.NEUTRALIZED
            )
            == "flash_attention_4"
        )


def test_muse_glimmer_attention_passes_swa_nope_causal_and_scale_into_fa2():
    """Verify sliding-window, Full-NoPE, causal, softmax_scale, and qk_scale_factor flow cleanly into FA2."""
    text_cfg = MuseGlimmerTextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=8,
        qk_scale_factor=3.87,
        attention_dropout=0.0,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0.0],
    )
    text_cfg._attn_implementation = "flash_attention_2"

    swa_attn = MuseGlimmerTextAttention(text_cfg, layer_idx=0)
    full_attn = MuseGlimmerTextAttention(text_cfg, layer_idx=1)

    wrapper = torch.nn.Module()
    wrapper.config = text_cfg
    wrapper.swa = swa_attn
    wrapper.full = full_attn
    apply_muse_glimmer_pointwise(wrapper)

    recorded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]] = []

    def _fake_fa2_dense(q, k, v, **kwargs):
        recorded.append((q.detach().clone(), k.detach().clone(), v.detach().clone(), dict(kwargs)))
        return torch.zeros_like(q)

    supports = {
        "dropout_p": True,
        "window_size": True,
        "deterministic": True,
        "softcap": True,
        "s_aux": False,
        "learnable_sink": False,
        "block_table": False,
        "page_table": False,
        "cache_seqlens": False,
        "max_seqlen_q": False,
        "max_seqlen_k": False,
    }

    def _fake_process_kwargs(*args, **kwargs):
        return flash_utils._process_flash_attention_kwargs(*args, supports_mapping=supports, **kwargs)

    fake_bundle = (
        (_fake_fa2_dense, _fake_fa2_dense, None, None, None),
        (_fake_process_kwargs, _fake_process_kwargs),
    )

    torch.manual_seed(0)
    hidden = torch.randn(1, 16, 64, dtype=torch.float32)
    cos = torch.ones(1, 16, 32, dtype=torch.float32)
    sin = torch.zeros(1, 16, 32, dtype=torch.float32)

    with patch.object(flash_utils, "lazy_import_flash_attention", return_value=fake_bundle):
        swa_out, _ = swa_attn(hidden, position_embeddings=(cos, sin))
        full_out, _ = full_attn(hidden, position_embeddings=None)

    assert swa_out.shape == hidden.shape
    assert full_out.shape == hidden.shape
    assert len(recorded) == 2

    q_swa, k_swa, v_swa, kw_swa = recorded[0]
    assert q_swa.shape == (1, 16, 4, 32)
    assert k_swa.shape == (1, 16, 2, 32)
    assert v_swa.shape == (1, 16, 2, 32)
    assert kw_swa["causal"] is True
    assert kw_swa["dropout_p"] == 0.0
    assert kw_swa["softmax_scale"] == pytest.approx(32**-0.5)
    # transformers passes (sliding_window - 1, sliding_window - 1); FA2 C++ clamps right=0 under causal=True.
    assert kw_swa["window_size"] == (7, 7)
    # qk_norm + qk_scale_factor ran before FA2: each query head has RMS == qk_scale_factor (3.87), key RMS == 1.0.
    assert q_swa.pow(2).mean(dim=-1).sqrt().mean().item() == pytest.approx(3.87, rel=1e-3)
    assert k_swa.pow(2).mean(dim=-1).sqrt().mean().item() == pytest.approx(1.0, rel=1e-3)

    q_full, k_full, _, kw_full = recorded[1]
    assert kw_full["causal"] is True
    assert kw_full["dropout_p"] == 0.0
    assert kw_full["softmax_scale"] == pytest.approx(32**-0.5)
    assert "window_size" not in kw_full  # FA2 defaults to (-1, -1) for Full-NoPE
    assert q_full.pow(2).mean(dim=-1).sqrt().mean().item() == pytest.approx(3.87, rel=1e-3)
    assert k_full.pow(2).mean(dim=-1).sqrt().mean().item() == pytest.approx(1.0, rel=1e-3)

    # Also verify exact release window size (2048 -> window_size=(2047, 2047), clamped to (2047, 0) under causal=True).
    release_kw = _fake_process_kwargs(
        query_length=4096,
        key_length=4096,
        is_causal=True,
        dropout=0.0,
        softmax_scale=128**-0.5,
        sliding_window=2048,
    )
    assert release_kw["causal"] is True
    assert release_kw["window_size"] == (2047, 2047)
    assert release_kw["softmax_scale"] == pytest.approx(128**-0.5)


def _reference_attention_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float,
    window_left: int,
) -> torch.Tensor:
    """Exact FP64 causal (optional sliding-window) GQA reference over BSHD inputs."""
    q64 = q.to(torch.float64).transpose(1, 2)  # [B, Hq, S, D]
    k64 = k.to(torch.float64).transpose(1, 2)  # [B, Hkv, S, D]
    v64 = v.to(torch.float64).transpose(1, 2)
    repeats = q64.shape[1] // k64.shape[1]
    k64 = k64.repeat_interleave(repeats, dim=1)
    v64 = v64.repeat_interleave(repeats, dim=1)
    seq = q64.shape[2]
    scores = torch.matmul(q64, k64.transpose(-2, -1)) * softmax_scale
    idx = torch.arange(seq, device=q.device)
    diff = idx[:, None] - idx[None, :]
    mask = diff < 0
    if window_left >= 0:
        mask = mask | (diff > window_left)
    scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v64).transpose(1, 2)


def _import_cuda_flash_backends():
    try:
        from flash_attn import flash_attn_func as fa2_func  # noqa: PLC0415
    except ImportError:
        fa2_func = None
    try:
        from flash_attn.cute import flash_attn_func as fa4_func  # noqa: PLC0415
    except ImportError:
        fa4_func = None
    return fa2_func, fa4_func


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("window_size", [(127, 0), (-1, -1)], ids=["swa", "full_nope"])
def test_cuda_fa2_vs_fa4_and_fp64_parity(window_size):
    """CUDA parity gate: FA2 matches FP64 reference as closely as FA4 across SWA and Full-NoPE."""
    fa2_func, fa4_func = _import_cuda_flash_backends()
    if fa2_func is None:
        pytest.skip("flash_attn (FA2) not installed")

    device = torch.device("cuda")
    torch.manual_seed(42)
    batch, seq, hq, hkv, head_dim = 1, 512, 32, 2, 128
    scale = head_dim**-0.5
    q0 = (torch.randn(batch, seq, hq, head_dim, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    k0 = (torch.randn(batch, seq, hkv, head_dim, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    v0 = (torch.randn(batch, seq, hkv, head_dim, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    dout = torch.randn(batch, seq, hq, head_dim, device=device, dtype=torch.bfloat16).contiguous()

    q_ref = q0.detach().to(torch.float64).requires_grad_(True)
    k_ref = k0.detach().to(torch.float64).requires_grad_(True)
    v_ref = v0.detach().to(torch.float64).requires_grad_(True)
    out_ref = _reference_attention_fp64(q_ref, k_ref, v_ref, softmax_scale=scale, window_left=window_size[0])
    out_ref.backward(dout.to(torch.float64))

    q_fa2 = q0.detach().clone().requires_grad_(True)
    k_fa2 = k0.detach().clone().requires_grad_(True)
    v_fa2 = v0.detach().clone().requires_grad_(True)
    out_fa2 = fa2_func(q_fa2, k_fa2, v_fa2, dropout_p=0.0, softmax_scale=scale, causal=True, window_size=window_size)
    out_fa2.backward(dout)

    fa2_out_err = (out_fa2.to(torch.float64) - out_ref).abs().max().item()
    fa2_dq_err = (q_fa2.grad.to(torch.float64) - q_ref.grad).abs().max().item()
    fa2_dk_err = (k_fa2.grad.to(torch.float64) - k_ref.grad).abs().max().item()
    fa2_dv_err = (v_fa2.grad.to(torch.float64) - v_ref.grad).abs().max().item()
    assert fa2_out_err < 2e-2
    assert max(fa2_dq_err, fa2_dk_err, fa2_dv_err) < 8e-2

    if fa4_func is not None:
        q_fa4 = q0.detach().clone().requires_grad_(True)
        k_fa4 = k0.detach().clone().requires_grad_(True)
        v_fa4 = v0.detach().clone().requires_grad_(True)
        out_fa4 = fa4_func(q_fa4, k_fa4, v_fa4, softmax_scale=scale, causal=True, window_size=window_size)
        if isinstance(out_fa4, tuple):
            out_fa4 = out_fa4[0]
        out_fa4.backward(dout)
        fa4_out_err = (out_fa4.to(torch.float64) - out_ref).abs().max().item()
        assert fa2_out_err <= max(fa4_out_err * 2.5, 1e-2)
        assert (out_fa2.float() - out_fa4.float()).abs().max().item() < 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("window_size", [(2047, 0), (-1, -1)], ids=["swa_2048", "full_nope"])
@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "deterministic"])
def test_cuda_fa2_two_replay_cuda_graph_zero_drift(window_size, deterministic):
    """CUDA Graph capture + 2-replay determinism check for FA2 fwd+bwd on Muse Glimmer head geometry."""
    fa2_func, _ = _import_cuda_flash_backends()
    if fa2_func is None:
        pytest.skip("flash_attn (FA2) not installed")

    device = torch.device("cuda")
    torch.manual_seed(7)
    batch, seq, hq, hkv, head_dim = 1, 2560, 32, 2, 128
    scale = head_dim**-0.5

    q_src = torch.randn(batch, seq, hq, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    k_src = torch.randn(batch, seq, hkv, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    v_src = torch.randn(batch, seq, hkv, head_dim, device=device, dtype=torch.bfloat16) * 0.25
    dout_src = torch.randn(batch, seq, hq, head_dim, device=device, dtype=torch.bfloat16) * 0.25

    q = q_src.clone().requires_grad_(True)
    k = k_src.clone().requires_grad_(True)
    v = v_src.clone().requires_grad_(True)
    dout = dout_src.clone()

    # Warm up on a non-default stream before graph capture.
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(capture_stream):
        for _ in range(2):
            q.grad = k.grad = v.grad = None
            out = fa2_func(
                q,
                k,
                v,
                dropout_p=0.0,
                softmax_scale=scale,
                causal=True,
                window_size=window_size,
                deterministic=deterministic,
            )
            out.backward(dout)
    torch.cuda.current_stream(device=device).wait_stream(capture_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        q.grad = k.grad = v.grad = None
        out_g = fa2_func(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=True,
            window_size=window_size,
            deterministic=deterministic,
        )
        out_g.backward(dout)

    replays = []
    for _ in range(2):
        with torch.no_grad():
            q.copy_(q_src)
            k.copy_(k_src)
            v.copy_(v_src)
            dout.copy_(dout_src)
        graph.replay()
        torch.cuda.synchronize(device)
        replays.append(
            (out_g.detach().clone(), q.grad.detach().clone(), k.grad.detach().clone(), v.grad.detach().clone())
        )

    names = ("out", "dQ", "dK", "dV")
    for name, t1, t2 in zip(names, replays[0], replays[1], strict=True):
        assert torch.isfinite(t1).all(), f"non-finite tensor {name}"
        assert torch.isfinite(t2).all(), f"non-finite tensor {name}"
        if deterministic or name != "dQ":
            assert torch.equal(t1, t2), f"CUDA Graph replay drift on {name} (deterministic={deterministic})"
        else:
            # Default FA2 backward accumulates dQ with atomicAdd; allow 1-ULP BF16 rounding variance.
            max_abs = (t1.float() - t2.float()).abs().max().item()
            assert max_abs <= 1e-4, f"CUDA Graph replay drift on dQ: max_abs={max_abs}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_cold_l2_fa2_vs_fa4_microbench():
    """Cold-L2 fwd+bwd microbench comparing FA2 and FA4 on Muse Glimmer GQA geometry (SWA and Full)."""
    fa2_func, fa4_func = _import_cuda_flash_backends()
    if fa2_func is None or fa4_func is None:
        pytest.skip("requires both flash_attn (FA2) and flash_attn.cute (FA4)")

    device = torch.device("cuda")
    hq, hkv, head_dim = 32, 2, 128
    scale = head_dim**-0.5
    # 256 MB int32 flush buffer exceeds SM120's 128 MB L2 cache.
    l2_flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=device)

    def _time_fwd_bwd(fn, q, k, v, dout, window_size, *, is_fa4: bool, iters: int = 5) -> float:
        def _step():
            q.grad = k.grad = v.grad = None
            if is_fa4:
                out = fn(q, k, v, softmax_scale=scale, causal=True, window_size=window_size)
                if isinstance(out, tuple):
                    out = out[0]
            else:
                out = fn(q, k, v, dropout_p=0.0, softmax_scale=scale, causal=True, window_size=window_size)
            out.backward(dout)

        for _ in range(2):
            _step()
        torch.cuda.synchronize(device)

        times_ms = []
        for _ in range(iters):
            l2_flush.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _step()
            end.record()
            torch.cuda.synchronize(device)
            times_ms.append(start.elapsed_time(end))
        times_ms.sort()
        return times_ms[len(times_ms) // 2]

    results: dict[tuple[int, str], tuple[float, float]] = {}
    for seq in (1024, 2048, 4096, 8192):
        q = torch.randn(1, seq, hq, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, seq, hkv, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, seq, hkv, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
        dout = torch.randn(1, seq, hq, head_dim, device=device, dtype=torch.bfloat16)
        for label, window in (("swa", (2047, 0)), ("full", (-1, -1))):
            fa2_ms = _time_fwd_bwd(fa2_func, q, k, v, dout, window, is_fa4=False)
            fa4_ms = _time_fwd_bwd(fa4_func, q, k, v, dout, window, is_fa4=True)
            assert math.isfinite(fa2_ms) and fa2_ms > 0.0
            assert math.isfinite(fa4_ms) and fa4_ms > 0.0
            results[(seq, label)] = (fa2_ms, fa4_ms)

    if hardware.is_sm120_gpu():
        fa2_8k, fa4_8k = results[(8192, "swa")]
        assert fa4_8k / fa2_8k >= 1.15, f"expected FA2 >= 1.15x FA4 on SM120 8k SWA, got {fa4_8k / fa2_8k:.2f}x"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
