"""CPU unit tests for the ``total_m >= 16384`` native MXFP8 ``down_proj`` forward parity gate."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from typing import Any
from unittest import mock

import pytest
import torch


def _install_minimal_triton_stub() -> dict[str, Any]:
    """Install a minimal Triton module stub when running on hosts without Triton (e.g. macOS CPU)."""
    if "triton" in sys.modules:
        return {}
    stub_names = (
        "triton",
        "triton.language",
        "triton.language.extra",
        "triton.language.extra.libdevice",
        "triton.runtime",
        "triton.runtime.jit",
        "triton.backends",
        "triton.backends.compiler",
        "triton.compiler",
        "triton.compiler.compiler",
    )
    saved = {k: sys.modules.get(k) for k in stub_names}
    triton_mod = types.ModuleType("triton")
    tl_mod = types.ModuleType("triton.language")
    extra_mod = types.ModuleType("triton.language.extra")
    libdev_mod = types.ModuleType("triton.language.extra.libdevice")
    runtime_mod = types.ModuleType("triton.runtime")
    jit_mod = types.ModuleType("triton.runtime.jit")
    backends_mod = types.ModuleType("triton.backends")
    backends_compiler_mod = types.ModuleType("triton.backends.compiler")
    compiler_mod = types.ModuleType("triton.compiler")
    compiler_compiler_mod = types.ModuleType("triton.compiler.compiler")

    class _JITFunction:
        pass

    class _TritonDtype:
        pass

    class _Constexpr:
        def __init__(self, value: Any = None) -> None:
            self.value = value

    tl_mod.constexpr = _Constexpr
    tl_mod.dtype = _TritonDtype
    libdev_mod.tanh = lambda x: x
    extra_mod.libdevice = libdev_mod
    tl_mod.extra = extra_mod
    jit_mod.JITFunction = _JITFunction
    runtime_mod.jit = jit_mod
    backends_mod.compiler = backends_compiler_mod
    compiler_mod.compiler = compiler_compiler_mod
    triton_mod.language = tl_mod
    triton_mod.runtime = runtime_mod
    triton_mod.backends = backends_mod
    triton_mod.compiler = compiler_mod
    triton_mod.jit = lambda fn=None, **_kw: fn if fn is not None else (lambda f: f)
    triton_mod.cdiv = lambda x, y: (x + y - 1) // y
    triton_mod.next_power_of_2 = lambda n: 1 << (n - 1).bit_length() if n > 1 else 1

    sys.modules["triton"] = triton_mod
    sys.modules["triton.language"] = tl_mod
    sys.modules["triton.language.extra"] = extra_mod
    sys.modules["triton.language.extra.libdevice"] = libdev_mod
    sys.modules["triton.runtime"] = runtime_mod
    sys.modules["triton.runtime.jit"] = jit_mod
    sys.modules["triton.backends"] = backends_mod
    sys.modules["triton.backends.compiler"] = backends_compiler_mod
    sys.modules["triton.compiler"] = compiler_mod
    sys.modules["triton.compiler.compiler"] = compiler_compiler_mod
    return saved


@pytest.fixture
def gmm_module():
    """Import ``halo.kernels.sm120_nvfp4_grouped_mm`` (stubbing Triton on non-CUDA CPU hosts)."""
    if importlib.util.find_spec("triton") is not None:
        yield importlib.import_module("halo.kernels.sm120_nvfp4_grouped_mm")
        return

    saved_triton = _install_minimal_triton_stub()
    saved_gmm = sys.modules.pop("halo.kernels.sm120_nvfp4_grouped_mm", None)
    try:
        yield importlib.import_module("halo.kernels.sm120_nvfp4_grouped_mm")
    finally:
        sys.modules.pop("halo.kernels.sm120_nvfp4_grouped_mm", None)
        if saved_gmm is not None:
            sys.modules["halo.kernels.sm120_nvfp4_grouped_mm"] = saved_gmm
        for name, mod in saved_triton.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


def test_mxfp8_w8a8_fwd_auto_gate_thresholds(gmm_module, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default ``auto`` keeps ``gate_up`` in W8A8 at all sizes and gates ``down_proj`` to ``total_m >= 16384``."""
    monkeypatch.delenv("HALO_MXFP8_W8A8_FWD", raising=False)

    # Inkling-2-Mini shapes: gate_up (out=2304, in=2304, has_a_idx=True), down_proj (out=2304, in=1152, has_a_idx=False).
    assert gmm_module._MXFP8_W8A8_DOWN_AUTO_MIN_M == 16384

    # 1024x1 (total_m=8192) and below threshold: gate_up uses W8A8, down_proj stays on exact W8A16.
    for small_m in (0, 1024, 8192, 16383):
        assert gmm_module._mxfp8_w8a8_fwd_allows(2304, 2304, True, total_m=small_m)
        assert not gmm_module._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=small_m)

    # 2048x1 (16384), 4096x1 (32768), 1024x8 / 8192x1 (65536), 2048x5 (81920), 16k (131072), 32k (262144).
    for large_m in (16384, 32768, 65536, 81920, 131072, 262144):
        assert gmm_module._mxfp8_w8a8_fwd_allows(2304, 2304, True, total_m=large_m)
        assert gmm_module._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=large_m)

    # Explicit overrides still take full effect.
    monkeypatch.setenv("HALO_MXFP8_W8A8_FWD", "full")
    assert gmm_module._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=8192)

    monkeypatch.setenv("HALO_MXFP8_W8A8_FWD", "gate_up")
    assert gmm_module._mxfp8_w8a8_fwd_allows(2304, 2304, True, total_m=65536)
    assert not gmm_module._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=65536)

    monkeypatch.setenv("HALO_MXFP8_W8A8_FWD", "off")
    assert not gmm_module._mxfp8_w8a8_fwd_allows(2304, 2304, True, total_m=65536)
    assert not gmm_module._mxfp8_w8a8_fwd_allows(2304, 1152, False, total_m=65536)


def test_sm120_frozen_grouped_mm_fwd_routes_down_proj_by_total_m(
    gmm_module, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``sm120_frozen_grouped_mm_fwd`` routes MXFP8 ``down_proj`` to W8A16 at ``total_m=8192`` and W8A8 at ``>=16384``."""
    monkeypatch.delenv("HALO_MXFP8_W8A8_FWD", raising=False)
    monkeypatch.delenv("HALO_MXFP8_W8A8", raising=False)

    calls: list[str] = []
    fake_sfb = torch.empty(1, dtype=torch.uint8)
    offs = torch.tensor([8192], dtype=torch.int32)

    def _fake_w8a8(*_args, **_kwargs):
        calls.append("w8a8")
        return torch.zeros(1)

    def _fake_w8a16(*_args, **_kwargs):
        calls.append("w8a16")
        return torch.zeros(1)

    with (
        mock.patch.object(gmm_module, "supports_sm120_mxfp8_w8a8", return_value=True),
        mock.patch.object(gmm_module, "get_or_build_w8a8_fwd_cache", return_value=fake_sfb),
        mock.patch.object(torch.ops.halo, "sm120_w8a8_mxfp8_grouped_mm", side_effect=_fake_w8a8),
        mock.patch.object(torch.ops.halo, "sm120_frozen_grouped_mm_fwd", side_effect=_fake_w8a16),
    ):
        w_down = torch.empty((1, 2304, 1152), dtype=torch.uint8)
        w_gu = torch.empty((1, 2304, 2304), dtype=torch.uint8)
        scales = torch.empty((1, 2304, 1), dtype=torch.uint8)

        # 1024x1: total_m = 8192 -> gate_up uses W8A8, down_proj falls back to exact W8A16.
        a_idx_8k = torch.zeros(8192, dtype=torch.int32)
        gmm_module.sm120_frozen_grouped_mm_fwd(
            torch.empty((1024, 2304), dtype=torch.bfloat16), w_gu, scales, None, offs, "mxfp8", a_idx=a_idx_8k
        )
        gmm_module.sm120_frozen_grouped_mm_fwd(
            torch.empty((8192, 1152), dtype=torch.bfloat16), w_down, scales, None, offs, "mxfp8"
        )
        assert calls == ["w8a8", "w8a16"]

        # 2048x1: total_m = 16384 -> both gate_up and down_proj use W8A8.
        calls.clear()
        a_idx_16k = torch.zeros(16384, dtype=torch.int32)
        gmm_module.sm120_frozen_grouped_mm_fwd(
            torch.empty((2048, 2304), dtype=torch.bfloat16), w_gu, scales, None, offs, "mxfp8", a_idx=a_idx_16k
        )
        gmm_module.sm120_frozen_grouped_mm_fwd(
            torch.empty((16384, 1152), dtype=torch.bfloat16), w_down, scales, None, offs, "mxfp8"
        )
        assert calls == ["w8a8", "w8a8"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
