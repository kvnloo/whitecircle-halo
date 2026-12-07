"""Shared Blackwell capability dispatch and AdamWBF16 parity."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from unittest import mock

import pytest
import torch
import torch.nn as nn

from halo import hardware
from halo.models.attention import selection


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
def test_gpu_adamw_bf16_multitensor_parity_and_launch_count():
    """Verify AdamWBF16 multi-tensor launch matches single-tensor launch bit-for-bit on CUDA GPU 0."""
    adamw_bf16 = _import_triton_backed_module("halo.optimizers.adamw_bf16")
    device = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(device)
    gen = torch.Generator(device=device).manual_seed(99)
    # Use alternating LoRA A/B layouts and cross the Hopper single-launch width.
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
