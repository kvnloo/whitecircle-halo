"""CPU tests for Wave 5 budget-capped partial COAT (`bf16_skip:<bytes>`) and `lm_head` chunk_rows=2048."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import halo.kernels.sm120_nvfp4_dense as dense_mod
import halo.models.activation_compression as ac
from halo.callbacks.gradient_checkpointing_plan import DynamicCheckpointingControllerCallback, MemoryReader
from halo.models.gradient_checkpointing_plan import StepMemory, resolve_runtime_compression_override
from tests.cpu.models.test_pass_aware_checkpointing import _TinyLoopedBackbone

_GIB = 2**30


def test_parse_and_build_bf16_skip_override(monkeypatch):
    monkeypatch.delenv("HALO_ACT_COMPRESS", raising=False)
    monkeypatch.delenv("HALO_ACT_COMPRESS_MODE", raising=False)
    monkeypatch.delenv("HALO_ACT_COMPRESS_BF16", raising=False)

    assert ac.parse_bf16_skip_override("bf16_skip:123456") == 123456
    assert ac.parse_bf16_skip_override("bf16_skip:0") is None
    assert ac.parse_bf16_skip_override("bf16_skip:-10") is None
    assert ac.parse_bf16_skip_override("bf16_skip:abc") is None
    assert ac.parse_bf16_skip_override("fp32_only") is None
    assert ac.parse_bf16_skip_override(None) is None

    model = nn.Sequential(nn.Linear(8, 8))
    with pytest.raises(ValueError):
        ac.set_runtime_compression_override(model, "bf16_skip:0")
    with pytest.raises(ValueError):
        ac.set_runtime_compression_override(model, "bf16_skip:nope")

    ac.set_runtime_compression_override(model, "bf16_skip:4096")
    cfg = ac.build_compression_config(model, 8192)
    assert cfg is not None
    assert cfg.compress_bf16 is True
    assert cfg.compress_fp32 is True
    assert cfg.bf16_skip_budget_bytes == 4096

    # Explicit mode bypasses runtime override.
    cfg_explicit = ac.build_compression_config(model, 8192, mode="fp8")
    assert cfg_explicit is not None and cfg_explicit.bf16_skip_budget_bytes == 0

    # Clearing override resets budget back to 0.
    ac.set_runtime_compression_override(model, None)
    cfg_full = ac.build_compression_config(model, 8192)
    assert cfg_full is not None and cfg_full.bf16_skip_budget_bytes == 0


def test_resolve_runtime_compression_override_bf16_skip_across_gpu_sizes():
    # On a 95.59 GiB GPU with this activation budget, full fp32_only overflows and partial bf16_skip:<bytes> fits.
    step_2048x5 = StepMemory(
        peak=int(42.77 * _GIB),
        head_phase_peak=int(42.77 * _GIB),
        backward_peak=int(42.77 * _GIB),
        layer_recompute_bytes=int(0.85 * _GIB),
        layer_input_bytes=int(0.05 * _GIB),
        reserved_peak=int(44.22 * _GIB),
        non_torch_bytes=int(1.8 * _GIB),
        coat_bf16_saved_bytes=int(23.70 * _GIB),
        coat_fp32_saved_bytes=int(23.64 * _GIB),
    )
    ov = resolve_runtime_compression_override(
        step_2048x5,
        int(84.69 * _GIB),
        int(82.03 * _GIB),
        any_ckpt=False,
        compress_mode="fp8",
        total_device_bytes=int(95.59 * _GIB),
    )
    skip_bytes = ac.parse_bf16_skip_override(ov)
    assert skip_bytes is not None
    # Ceiling = 0.97*(95.59-1.8) = 90.98 GiB; avail = 90.98 - 82.03 - 2.0 = 6.95 GiB -> ~8.17 GiB skip budget!
    assert 7.5 * _GIB <= skip_bytes <= 8.8 * _GIB

    # General 48 GiB GPU with 6 GiB headroom above predicted peak -> selects partial bf16_skip:<bytes>.
    step_48g = StepMemory(
        peak=22 * _GIB,
        head_phase_peak=22 * _GIB,
        backward_peak=22 * _GIB,
        layer_recompute_bytes=int(0.4 * _GIB),
        layer_input_bytes=int(0.03 * _GIB),
        reserved_peak=23 * _GIB,
        non_torch_bytes=1 * _GIB,
        coat_bf16_saved_bytes=12 * _GIB,
        coat_fp32_saved_bytes=10 * _GIB,
    )
    ov_48g = resolve_runtime_compression_override(
        step_48g,
        int(40 * _GIB),
        int(39 * _GIB),
        any_ckpt=False,
        compress_mode="fp8",
        total_device_bytes=48 * _GIB,
    )
    skip_48g = ac.parse_bf16_skip_override(ov_48g)
    assert skip_48g is not None and 4 * _GIB <= skip_48g < 12 * _GIB

    # High Step-2 allocator fragmentation (reserved_peak - peak = 7 GiB) automatically scales headroom -> None!
    step_frag = StepMemory(
        peak=int(42.77 * _GIB),
        head_phase_peak=int(42.77 * _GIB),
        backward_peak=int(42.77 * _GIB),
        layer_recompute_bytes=int(0.85 * _GIB),
        layer_input_bytes=int(0.05 * _GIB),
        reserved_peak=int(51.0 * _GIB),
        non_torch_bytes=int(1.8 * _GIB),
        coat_bf16_saved_bytes=int(23.70 * _GIB),
        coat_fp32_saved_bytes=int(23.64 * _GIB),
    )
    assert (
        resolve_runtime_compression_override(
            step_frag,
            int(84.69 * _GIB),
            int(82.03 * _GIB),
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=int(95.59 * _GIB),
        )
        is None
    )


def test_bf16_skip_budget_partial_packing_dedup_large_base_and_exact_grads(monkeypatch):
    """Verify exact byte-budget partial BF16 skipping, sibling-view dedup, large-base guard, and FP32 retention."""
    packed_records: list[tuple[torch.dtype, int]] = []
    orig_pack = ac.pack_flat_tensor

    def _counting_pack(flat: torch.Tensor, mode: str, fp8_group_size: int = 128):
        packed_records.append((flat.dtype, flat.numel()))
        return orig_pack(flat, mode, fp8_group_size)

    monkeypatch.setattr(ac, "pack_flat_tensor", _counting_pack)

    # Each (16, 128) BF16 tensor is 4096 B raw; FP8 g=128 compressed = 2048 + 16*4 = 2112 B -> est_saved = 1984 B.
    # Budget = 2 * 1984 + 100 = 4068 B -> skips EXACTLY 2 distinct BF16 storages, compresses the 3rd + ALL FP32!
    est_one = ac._est_saved_bytes_for_storage(
        16 * 128 * 2,
        2,
        ac.ActivationCompressionConfig(
            mode="fp8",
            fp8_group_size=128,
            min_bytes_bf16=512,
            min_bytes_fp32=512,
            compress_fp32=True,
            skip_ptrs=frozenset(),
            allow_cpu=True,
            compress_bf16=True,
        ),
    )
    assert est_one == 1984

    cfg = ac.ActivationCompressionConfig(
        mode="fp8",
        fp8_group_size=128,
        min_bytes_bf16=512,
        min_bytes_fp32=512,
        compress_fp32=True,
        skip_ptrs=frozenset(),
        allow_cpu=True,
        compress_bf16=True,
        bf16_skip_budget_bytes=2 * est_one + 100,
    )

    class _SaveFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor):
            ctx.save_for_backward(x)
            return x * 2.0

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            (saved,) = ctx.saved_tensors
            return grad_out * (2.0 + 0.0 * saved)

    torch.manual_seed(0)
    a1 = torch.randn(16, 128, dtype=torch.bfloat16, requires_grad=True)
    a2 = torch.randn(16, 128, dtype=torch.bfloat16, requires_grad=True)
    a3 = torch.randn(16, 128, dtype=torch.bfloat16, requires_grad=True)
    f1 = torch.randn(16, 128, dtype=torch.float32, requires_grad=True)
    # Large multi-layer hoisted buffer (8x larger than saved slice): MUST NOT be skipped!
    hoisted = torch.randn(8, 16, 128, dtype=torch.bfloat16, requires_grad=True)

    with ac.activation_compression_context_from_config(cfg):
        # 1) a1 saved twice (contiguous + transposed sibling view) -> counts ONCE (1984 B), 0 packs!
        y1 = _SaveFn.apply(a1).sum() + _SaveFn.apply(a1.t()).sum()
        # 2) a2 saved -> counts ONCE (total 3968 B <= 4068 B), 0 packs!
        y2 = _SaveFn.apply(a2).sum()
        # 3) a3 saved -> 3968 + 1984 = 5952 > 4068 -> MUST BE PACKED!
        y3 = _SaveFn.apply(a3).sum()
        # 4) f1 (FP32) saved -> FP32 is NEVER skipped by bf16_skip -> MUST BE PACKED!
        yf = _SaveFn.apply(f1).sum()
        # 5) hoisted[0] (storage is 8x > 4x slice) -> MUST BE PACKED so multi-layer buffer releases!
        yh = _SaveFn.apply(hoisted[0]).sum()
        loss = y1.float() + y2.float() + y3.float() + yf + yh.float()

    loss.backward()

    # Exactly 3 tensors packed: a3 (bf16), f1 (fp32), hoisted[0] (bf16)!
    bf16_packs = [n for dt, n in packed_records if dt == torch.bfloat16]
    fp32_packs = [n for dt, n in packed_records if dt == torch.float32]
    assert len(bf16_packs) == 2 and all(n == 16 * 128 for n in bf16_packs)
    assert len(fp32_packs) == 1 and fp32_packs[0] == 16 * 128
    # Exact gradients on skipped BF16 tensors (2.0 from direct + 2.0 from transposed view on a1).
    assert torch.allclose(a1.grad, torch.full_like(a1, 4.0))
    assert torch.allclose(a2.grad, torch.full_like(a2, 2.0))
    assert torch.allclose(a3.grad, torch.full_like(a3, 2.0))
    assert torch.allclose(f1.grad, torch.full_like(f1, 2.0))


def test_two_stage_tightening_for_bf16_skip_and_batch_growth():
    """Stage 1 reverts bf16_skip:<bytes> -> full COAT keeping 0/N ckpt; Stage 2 tightens ckpt only if still over."""
    model = _TinyLoopedBackbone(dim=16)
    for layer in model.layers:
        layer.gradient_checkpointing = False

    reserved_now = [int(93 * _GIB)]
    reader = MemoryReader(
        allocated=lambda: 84 * _GIB,
        peak=lambda: 84 * _GIB,
        reserved_peak=lambda: reserved_now[0],
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    cb = DynamicCheckpointingControllerCallback(
        num_layers=4,
        layer_passes_tuple=(1, 3, 3, 1),
        total_device_bytes=96 * _GIB,
        reader=reader,
    )
    cb._reading = StepMemory(
        peak=46 * _GIB,
        head_phase_peak=46 * _GIB,
        backward_peak=46 * _GIB,
        layer_recompute_bytes=int(0.3 * _GIB),
        layer_input_bytes=int(0.04 * _GIB),
        reserved_peak=47 * _GIB,
        non_torch_bytes=1 * _GIB,
        coat_bf16_saved_bytes=8 * _GIB,
        coat_fp32_saved_bytes=1 * _GIB,
    )
    cb._budget_bytes = 85 * _GIB
    cb._pass_mask = ((False,), (False, False, False), (False, False, False), (False,))
    cb._mask = (False, False, False, False)
    ac.set_runtime_compression_override(model, f"bf16_skip:{8 * _GIB}")

    # Step 3 over 95.5% ceiling -> Stage 1 reverts bf16_skip -> None ONLY; 0/8 ckpt stays intact!
    cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=3), SimpleNamespace(), model=model)
    assert getattr(model, "_halo_act_compress_override", None) is None
    assert not any(any(row) for row in cb._pass_mask)

    # Step 4 drops under ceiling (84 GiB < 91.68 GiB) -> stays 0/8 ckpt permanently!
    reserved_now[0] = int(84 * _GIB)
    cb.on_step_end(SimpleNamespace(), SimpleNamespace(global_step=4), SimpleNamespace(), model=model)
    assert not any(any(row) for row in cb._pass_mask)

    # Variable-length batch growth reverts bf16_skip:<bytes> -> None immediately.
    ac.set_runtime_compression_override(model, f"bf16_skip:{8 * _GIB}")
    cb._measured_tokens = 1024
    cb._tightened_for_tokens = 1024
    cb.on_batch_tokens(2048, model)
    assert getattr(model, "_halo_act_compress_override", None) is None


def test_resolve_lm_head_chunk_rows_2048_selection():
    """lm_head selects chunk_rows=2048 when n_active >= 2048 and free_bytes >= 6 GiB, else falls back cleanly."""
    resolve = dense_mod._resolve_lm_head_chunk_rows
    # n_active < 2048 (773, 1024 and 2047 rows): the chunk stays at 1024 when >= 4 GiB free.
    assert resolve(773, 512, 80 * _GIB) == 1024
    assert resolve(1024, 512, 80 * _GIB) == 1024
    assert resolve(2047, 512, 80 * _GIB) == 1024
    # n_active >= 2048 and >= 6 GiB free: the chunk grows to 2048 (288 CTAs on 188 SMs).
    assert resolve(2048, 512, 6 * _GIB) == 2048
    assert resolve(8192, 512, 10 * _GIB) == 2048
    assert resolve(10240, 512, 9 * _GIB) == 2048
    # Tight VRAM (4..6 GiB free): falls back to 1024 safely.
    assert resolve(8192, 512, 5 * _GIB) == 1024
    assert resolve(8192, 512, 4 * _GIB) == 1024
    # Very tight VRAM (< 4 GiB free) or None (CPU / CUDA graph capture): stays at base_chunk_rows.
    assert resolve(8192, 512, 3 * _GIB) == 512
    assert resolve(8192, 512, None) == 512
    # Respects small n_active <= base_chunk_rows and larger caller-supplied base_chunk_rows.
    assert resolve(512, 512, 80 * _GIB) == 512
    assert resolve(8192, 4096, 80 * _GIB) == 4096


def test_resolve_runtime_compression_override_auto_off_general_across_gpus():
    """Device-aware auto-COAT 'off' fits cleanly across 24/48/80/96 GiB GPUs while guarding tight shapes & fragmentation."""
    # Measured budgets on a 95.59 GiB GPU, three plans that fit without compression:
    # pred=63.91, B=12.78, F=10.56 -> raw=83.75 GiB <= off_ceiling (0.93*93.79 - 1.01 = 86.21 GiB) -> "off".
    step_8k = StepMemory(
        peak=int(42.17 * _GIB),
        head_phase_peak=int(42.17 * _GIB),
        backward_peak=int(42.17 * _GIB),
        layer_recompute_bytes=int(0.50 * _GIB),
        layer_input_bytes=int(0.04 * _GIB),
        reserved_peak=int(43.18 * _GIB),
        non_torch_bytes=int(1.80 * _GIB),
        coat_bf16_saved_bytes=int(12.78 * _GIB),
        coat_fp32_saved_bytes=int(10.56 * _GIB),
    )
    assert (
        resolve_runtime_compression_override(
            step_8k,
            int(85.52 * _GIB),
            int(63.91 * _GIB),
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=int(95.59 * _GIB),
        )
        == "off"
    )

    # Measured plan on a 95.59 GiB GPU: raw=70.61 + 13.58 + 11.22 = 95.41 > 85.97 -> stays "fp32_only".
    step_10k = StepMemory(
        peak=int(43.44 * _GIB),
        head_phase_peak=int(43.44 * _GIB),
        backward_peak=int(43.44 * _GIB),
        layer_recompute_bytes=int(0.62 * _GIB),
        layer_input_bytes=int(0.05 * _GIB),
        reserved_peak=int(44.69 * _GIB),
        non_torch_bytes=int(1.80 * _GIB),
        coat_bf16_saved_bytes=int(15.98 * _GIB),
        coat_fp32_saved_bytes=int(13.20 * _GIB),
    )
    assert (
        resolve_runtime_compression_override(
            step_10k,
            int(85.11 * _GIB),
            int(70.61 * _GIB),
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=int(95.59 * _GIB),
        )
        == "fp32_only"
    )

    # High Step-2 allocator fragmentation (reserved - peak = 7 GiB) automatically scales off_ceiling down -> "fp32_only".
    step_8k_frag = StepMemory(
        peak=int(42.17 * _GIB),
        head_phase_peak=int(42.17 * _GIB),
        backward_peak=int(42.17 * _GIB),
        layer_recompute_bytes=int(0.50 * _GIB),
        layer_input_bytes=int(0.04 * _GIB),
        reserved_peak=int(49.17 * _GIB),
        non_torch_bytes=int(1.80 * _GIB),
        coat_bf16_saved_bytes=int(12.78 * _GIB),
        coat_fp32_saved_bytes=int(10.56 * _GIB),
    )
    assert (
        resolve_runtime_compression_override(
            step_8k_frag,
            int(75.0 * _GIB),
            int(63.91 * _GIB),
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=int(95.59 * _GIB),
        )
        == "fp32_only"
    )

    # High non_torch_bytes (another process using 11 GiB) automatically refuses "off" -> "fp32_only".
    step_8k_shared = StepMemory(
        peak=int(42.17 * _GIB),
        head_phase_peak=int(42.17 * _GIB),
        backward_peak=int(42.17 * _GIB),
        layer_recompute_bytes=int(0.50 * _GIB),
        layer_input_bytes=int(0.04 * _GIB),
        reserved_peak=int(43.18 * _GIB),
        non_torch_bytes=int(11.0 * _GIB),
        coat_bf16_saved_bytes=int(12.78 * _GIB),
        coat_fp32_saved_bytes=int(10.56 * _GIB),
    )
    assert (
        resolve_runtime_compression_override(
            step_8k_shared,
            int(75.63 * _GIB),
            int(63.91 * _GIB),
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=int(95.59 * _GIB),
        )
        == "fp32_only"
    )

    # 24 GiB GPU: fits comfortably -> "off"; tighter -> "fp32_only".
    step_24g_fit = StepMemory(
        peak=11 * _GIB,
        head_phase_peak=11 * _GIB,
        backward_peak=11 * _GIB,
        layer_recompute_bytes=int(0.2 * _GIB),
        layer_input_bytes=int(0.02 * _GIB),
        reserved_peak=int(11.5 * _GIB),
        non_torch_bytes=1 * _GIB,
        coat_bf16_saved_bytes=3 * _GIB,
        coat_fp32_saved_bytes=2 * _GIB,
    )
    assert (
        resolve_runtime_compression_override(
            step_24g_fit,
            int(16.2 * _GIB),
            14 * _GIB,
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=24 * _GIB,
        )
        == "off"
    )
    assert (
        resolve_runtime_compression_override(
            step_24g_fit,
            int(16.2 * _GIB),
            17 * _GIB,
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=24 * _GIB,
        )
        == "fp32_only"
    )

    # 48 GiB GPU: raw = 30 + 5.1 + 4.25 = 39.35 <= 42.71 -> "off"; 80 GiB GPU: raw = 54 + 8.5 + 6.8 = 69.3 <= 71.73 -> "off".
    step_48g_fit = StepMemory(
        peak=20 * _GIB,
        head_phase_peak=20 * _GIB,
        backward_peak=20 * _GIB,
        layer_recompute_bytes=int(0.3 * _GIB),
        layer_input_bytes=int(0.03 * _GIB),
        reserved_peak=21 * _GIB,
        non_torch_bytes=1 * _GIB,
        coat_bf16_saved_bytes=6 * _GIB,
        coat_fp32_saved_bytes=5 * _GIB,
    )
    assert (
        resolve_runtime_compression_override(
            step_48g_fit,
            40 * _GIB,
            30 * _GIB,
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=48 * _GIB,
        )
        == "off"
    )
    step_80g_fit = StepMemory(
        peak=36 * _GIB,
        head_phase_peak=36 * _GIB,
        backward_peak=36 * _GIB,
        layer_recompute_bytes=int(0.45 * _GIB),
        layer_input_bytes=int(0.04 * _GIB),
        reserved_peak=37 * _GIB,
        non_torch_bytes=int(1.8 * _GIB),
        coat_bf16_saved_bytes=10 * _GIB,
        coat_fp32_saved_bytes=8 * _GIB,
    )
    assert (
        resolve_runtime_compression_override(
            step_80g_fit,
            70 * _GIB,
            54 * _GIB,
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=80 * _GIB,
        )
        == "off"
    )
    # Multi-GPU EP (total_device_bytes=None passed by callback): respects conservative budget_bytes (never "off"/"fp32_only")!
    ov_ep = resolve_runtime_compression_override(
        step_8k,
        int(70.0 * _GIB),
        int(63.91 * _GIB),
        any_ckpt=False,
        compress_mode="fp8",
        total_device_bytes=None,
    )
    assert ov_ep not in ("off", "fp32_only")
    assert (
        resolve_runtime_compression_override(
            step_8k,
            int(66.5 * _GIB),
            int(63.91 * _GIB),
            any_ckpt=False,
            compress_mode="fp8",
            total_device_bytes=None,
        )
        is None
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
