#!/usr/bin/env python
"""CPU and CUDA-conditional tests for Muse Glimmer LoRAFusion backward:
1. Spill-free LoRAFusion B2 single-read ``dH + dB`` with register-fused ``* scaling``.
2. Grouped backward Philox ``dX`` + base fan-in accumulation across sibling Muse projections."""

from __future__ import annotations

import ast
import copy
import inspect
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig, MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextModel,
)

import halo.kernels.fused_lora as fused_lora_mod
import halo.kernels.lora_bwd_fusion as bwd_fusion_mod
import halo.kernels.muse_glimmer as muse_kernels_mod
from halo.env import (
    env_pinned,
    muse_grouped_philox_fanin_enabled,
    muse_lorafusion_bwd_enabled,
    muse_lorafusion_bwd_min_dy_bytes,
)
from halo.kernels.fused_lora import (
    GroupedProjectionSpec,
    _FusedGroupedLoraLinearFunction,
    extract_grouped_projection_specs,
    fused_grouped_lora_linear,
    fused_lora_linear,
    muse_lorafusion_bwd_scope,
    warm_sm120_dense_lora_model,
)
from halo.kernels.lora_bwd_fusion import (
    _FANIN_1D_GROUPS_PER_CTA,
    _LORAFUSION_MAX_DH_PART_BYTES,
    _choose_split_m,
    _resolve_dy_block_m,
    _resolve_dy_group_n,
    _resolve_dy_num_stages,
    fused_lora_bwd_dy_dh_db,
    grouped_philox_lora_bwd_dx_fanin,
    supports_muse_lorafusion_bwd_dy_dh_db,
    warm_muse_lora_bwd_kernels,
)
from halo.kernels.lora_dropout import (
    _get_lora_dropout_seed_counter,
    cpu_philox_mask,
    reset_lora_dropout_seed_counter,
)
from halo.kernels.muse_glimmer import fused_swiglu_down_proj
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.peft_adapters import patch_peft_lora_linear
from halo.trainers.cuda_graph_runner import _graph_capture_context
from tests.common.models import (
    TINY_MUSE_GLIMMER_TEXT_CONFIG,
    TINY_MUSE_GLIMMER_VISION_CONFIG,
    TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
)

try:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile
except ImportError:
    GPUTarget = None
    ASTSource = None
    triton_compile = None

_LORA_TEXT_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
_CUOBJDUMP_STACK_RE = re.compile(r"\bSTACK:(\d+)\b")
_CUOBJDUMP_LOCAL_RE = re.compile(r"\bLOCAL:(\d+)\b")
_CUOBJDUMP_SASS_LOCAL_MEM_RE = re.compile(r"(?:^|\s)(LDL|STL)(?:\.|\s|;|$)")


def _tiny_muse(*, num_layers: int = 2, dtype: torch.dtype = torch.bfloat16) -> MuseGlimmerForConditionalGeneration:
    cfg = MuseGlimmerConfig(
        text_config={**TINY_MUSE_GLIMMER_TEXT_CONFIG, "num_hidden_layers": num_layers},
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        **TINY_MUSE_GLIMMER_WRAPPER_CONFIG,
    )
    cfg._attn_implementation = cfg.text_config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return MuseGlimmerForConditionalGeneration(cfg).to(dtype)


def _init_nonzero_lora_b(model: nn.Module, *, seed: int = 23) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32).to(param.dtype) * 0.05)


def _find_cuobjdump() -> str | None:
    found = shutil.which("cuobjdump")
    if found:
        return found
    default_cuda = Path("/usr/local/cuda/bin/cuobjdump")
    if default_cuda.is_file():
        return str(default_cuda)
    return None


def _assert_cuobjdump_zero_spills(resource_output: str, sass_output: str, label: str) -> None:
    """Assert assembled SM120 cubin has ``STACK:0``, ``LOCAL:0``, and zero SASS ``LDL``/``STL`` instructions."""
    stacks = [int(m) for m in _CUOBJDUMP_STACK_RE.findall(resource_output)]
    locals_ = [int(m) for m in _CUOBJDUMP_LOCAL_RE.findall(resource_output)]
    assert stacks, f"{label}: cuobjdump --dump-resource-usage missing STACK field:\n{resource_output}"
    assert locals_, f"{label}: cuobjdump --dump-resource-usage missing LOCAL field:\n{resource_output}"
    assert all(s == 0 for s in stacks), f"{label}: non-zero assembled STACK={stacks}\n{resource_output}"
    assert all(loc == 0 for loc in locals_), f"{label}: non-zero assembled LOCAL={locals_}\n{resource_output}"
    local_ops = [line.strip() for line in sass_output.splitlines() if _CUOBJDUMP_SASS_LOCAL_MEM_RE.search(line)]
    assert not local_ops, f"{label}: assembled SASS contains {len(local_ops)} LDL/STL spills: {local_ops[:5]}"


def _inspect_cubin_zero_spills(cubin: bytes, cuobjdump: str, tmp_path: Path, label: str) -> None:
    cubin_path = tmp_path / f"{label}.cubin"
    cubin_path.write_bytes(cubin)
    res = subprocess.run(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    sass = subprocess.run(
        [cuobjdump, "--dump-sass", str(cubin_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    _assert_cuobjdump_zero_spills(res.stdout, sass.stdout, label)


# --- 1. Env Switches, Heuristic Guards & Tile Geometry -------------------------------------------------------------


def test_lorafusion_bwd_env_toggles_default_on_and_kill_switches():
    with env_pinned("HALO_MUSE_LORAFUSION_BWD", ""):
        assert muse_lorafusion_bwd_enabled() is True
    with env_pinned("HALO_MUSE_GROUPED_PHILOX_FANIN", ""):
        assert muse_grouped_philox_fanin_enabled() is True

    for falsy in ("0", "false", "no", "off"):
        with env_pinned("HALO_MUSE_LORAFUSION_BWD", falsy):
            assert muse_lorafusion_bwd_enabled() is False
        with env_pinned("HALO_MUSE_GROUPED_PHILOX_FANIN", falsy):
            assert muse_grouped_philox_fanin_enabled() is False

    for truthy in ("1", "true", "yes", "on"):
        with env_pinned("HALO_MUSE_LORAFUSION_BWD", truthy):
            assert muse_lorafusion_bwd_enabled() is True
        with env_pinned("HALO_MUSE_GROUPED_PHILOX_FANIN", truthy):
            assert muse_grouped_philox_fanin_enabled() is True

    with env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", ""):
        assert muse_lorafusion_bwd_min_dy_bytes() == 64_000_000
    with env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", "0"):
        assert muse_lorafusion_bwd_min_dy_bytes() == 0
    with env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", "32000000"):
        assert muse_lorafusion_bwd_min_dy_bytes() == 32_000_000
    with env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", "-1"):
        assert muse_lorafusion_bwd_min_dy_bytes() == 64_000_000


def test_b2_tile_geometry_and_supports_guard_matrix(monkeypatch):
    # Spill-free wide-rank tile policy: R_PAD=64 pins G_N=1, BLOCK_M=32; R_PAD<=32 uses G_N=2, BLOCK_M=64.
    assert _resolve_dy_group_n(64, 6144, torch.bfloat16) == (1, 128)
    assert _resolve_dy_block_m(64, 1, torch.bfloat16) == 32
    assert _resolve_dy_num_stages(64, 1, direct_dh=True, lora_dtype=torch.bfloat16) == 2
    assert _resolve_dy_num_stages(64, 1, direct_dh=False, lora_dtype=torch.bfloat16) == 2
    assert _resolve_dy_group_n(32, 6144, torch.bfloat16) == (2, 256)
    assert _resolve_dy_block_m(32, 2, torch.bfloat16) == 64
    assert _resolve_dy_group_n(64, 6144, torch.float32) == (1, 128)
    assert _resolve_dy_block_m(64, 1, torch.float32) == 32
    assert _resolve_dy_num_stages(64, 1, direct_dh=False, lora_dtype=torch.float32) == 1

    split_m, m_chunk = _choose_split_m(128, 32, 24)
    assert split_m >= 1 and split_m * m_chunk >= 128

    # CPU tensors are rejected cleanly.
    dy_cpu = torch.zeros((16, 256), dtype=torch.bfloat16)
    h_cpu = torch.zeros((16, 64), dtype=torch.bfloat16)
    wb_cpu = torch.zeros((256, 64), dtype=torch.bfloat16)
    assert not supports_muse_lorafusion_bwd_dy_dh_db(
        dy_cpu, h_cpu, wb_cpu, lora_dtype=torch.bfloat16, lora_b_dtype=torch.bfloat16
    )

    # Synthetic CUDA metadata tests the full eligibility matrix (L2 gate, occupancy floor, kill switch, rank, cap).
    monkeypatch.setattr(bwd_fusion_mod, "_HAS_TRITON", True)

    def _fake(shape):
        return SimpleNamespace(is_cuda=True, ndim=len(shape), shape=shape)

    # Default L2 residency gate (64 MB): reject small L2-resident dY shapes and narrow low-occupancy projections.
    with env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", ""):
        for n_rows, n_out in (
            (512, 512),
            (1024, 4096),
            (1024, 6656),
            (1024, 19968),
            (4096, 4096),
            (4096, 6656),
            (200_000, 256),  # >= 64 MB dY, but narrow split_n=2 caps CTAs below occupancy target
        ):
            assert not supports_muse_lorafusion_bwd_dy_dh_db(
                _fake((n_rows, n_out)),
                _fake((n_rows, 64)),
                _fake((n_out, 64)),
                lora_dtype=torch.bfloat16,
                lora_b_dtype=torch.bfloat16,
            ), f"expected L2/occupancy gate rejection for {(n_rows, n_out)}"

        # Accept HBM-bound wide shapes above 64 MB dY and within the 96 MB partial-buffer cap.
        for n_rows, n_out, dtype in (
            (2048, 19968, torch.bfloat16),
            (8192, 4096, torch.bfloat16),
            (4096, 4096, torch.float32),
        ):
            assert supports_muse_lorafusion_bwd_dy_dh_db(
                _fake((n_rows, n_out)),
                _fake((n_rows, 64)),
                _fake((n_out, 64)),
                lora_dtype=dtype,
                lora_b_dtype=dtype,
            ), f"expected HBM-bound acceptance for {(n_rows, n_out, dtype)}"

        # Reject shapes whose FP32 dH partial buffer exceeds _LORAFUSION_MAX_DH_PART_BYTES.
        assert not supports_muse_lorafusion_bwd_dy_dh_db(
            _fake((4096, 19968)),
            _fake((4096, 64)),
            _fake((19968, 64)),
            lora_dtype=torch.bfloat16,
            lora_b_dtype=torch.bfloat16,
        )

        # Warmup bypasses the L2 gate via enforce_l2_gate=False without mutating process env.
        assert supports_muse_lorafusion_bwd_dy_dh_db(
            _fake((64, 256)),
            _fake((64, 64)),
            _fake((256, 64)),
            lora_dtype=torch.bfloat16,
            lora_b_dtype=torch.bfloat16,
            enforce_l2_gate=False,
        )
        warm_eligible: list[bool] = []
        with monkeypatch.context() as mp:
            mp.setattr(bwd_fusion_mod, "_warmed_b2_sigs", set())
            mp.setattr(torch.cuda, "is_available", lambda: True)
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
            mp.setattr(torch, "zeros", lambda shape, device=None, dtype=None: _fake(shape))
            mp.setattr(
                bwd_fusion_mod,
                "fused_lora_bwd_dy_dh_db",
                lambda dy, h, wb, _s, **kw: (
                    warm_eligible.append(
                        supports_muse_lorafusion_bwd_dy_dh_db(
                            dy,
                            h,
                            wb,
                            lora_dtype=kw["lora_dtype"],
                            lora_b_dtype=kw["lora_b_dtype"],
                            enforce_l2_gate=kw.get("enforce_l2_gate", True),
                        )
                    ),
                    None,
                ),
            )
            warm_muse_lora_bwd_kernels(
                torch.device("cuda", 0),
                lora_dtype=torch.bfloat16,
                weight_dtype=torch.bfloat16,
                ranks=[64],
                out_widths=[256],
                in_features_set=[],
                grouped_layouts=[],
            )
        assert warm_eligible and all(warm_eligible)

    # Disabling the L2 residency gate via env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", "0") admits small shapes.
    with env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", "0"):
        assert supports_muse_lorafusion_bwd_dy_dh_db(
            _fake((512, 512)),
            _fake((512, 64)),
            _fake((512, 64)),
            lora_dtype=torch.bfloat16,
            lora_b_dtype=torch.bfloat16,
        )
        with env_pinned("HALO_MUSE_LORAFUSION_BWD", "0"):
            assert not supports_muse_lorafusion_bwd_dy_dh_db(
                _fake((512, 512)),
                _fake((512, 64)),
                _fake((512, 64)),
                lora_dtype=torch.bfloat16,
                lora_b_dtype=torch.bfloat16,
            )
        # Single-side requests fall back to single-read cuBLAS.
        assert not supports_muse_lorafusion_bwd_dy_dh_db(
            _fake((512, 512)),
            _fake((512, 64)),
            _fake((512, 64)),
            lora_dtype=torch.bfloat16,
            lora_b_dtype=torch.bfloat16,
            compute_dh=True,
            compute_db=False,
        )
        assert not supports_muse_lorafusion_bwd_dy_dh_db(
            _fake((512, 512)),
            _fake((512, 64)),
            _fake((512, 64)),
            lora_dtype=torch.bfloat16,
            lora_b_dtype=torch.bfloat16,
            compute_dh=False,
            compute_db=True,
        )
        # Rank > 64 falls back to cuBLAS.
        assert not supports_muse_lorafusion_bwd_dy_dh_db(
            _fake((128, 512)),
            _fake((128, 96)),
            _fake((512, 96)),
            lora_dtype=torch.bfloat16,
            lora_b_dtype=torch.bfloat16,
        )
        # Wide split-N whose dh_part exceeds L2 budget falls back to cuBLAS, while split_n == 1 stays direct-dH.
        over_budget_rows = (_LORAFUSION_MAX_DH_PART_BYTES // (64 * 4 * 80)) + 256
        assert not supports_muse_lorafusion_bwd_dy_dh_db(
            _fake((over_budget_rows, 80 * 256)),
            _fake((over_budget_rows, 64)),
            _fake((80 * 256, 64)),
            lora_dtype=torch.bfloat16,
            lora_b_dtype=torch.bfloat16,
        )
        assert supports_muse_lorafusion_bwd_dy_dh_db(
            _fake((over_budget_rows * 4, 128)),
            _fake((over_budget_rows * 4, 64)),
            _fake((128, 64)),
            lora_dtype=torch.bfloat16,
            lora_b_dtype=torch.bfloat16,
        )


# --- 2. Part 1 B2 Math Parity & Call-Site Integration --------------------------------------------------------------


@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lora_b_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scaling", [1.0, 2.0, 0.5])
def test_b2_fused_lora_bwd_dy_dh_db_exact_math_parity(lora_dtype, lora_b_dtype, scaling):
    torch.manual_seed(11)
    dy = torch.randn((37, 300), dtype=lora_dtype)
    h = torch.randn((37, 24), dtype=lora_dtype)
    w_b = torch.randn((300, 24), dtype=lora_b_dtype)

    dh, db = fused_lora_bwd_dy_dh_db(
        dy, h, w_b, scaling, lora_dtype=lora_dtype, lora_b_dtype=lora_b_dtype, compute_dh=True, compute_db=True
    )
    w_b_cast = w_b.to(lora_dtype)
    dh_ref = torch.mm(dy, w_b_cast)
    if scaling != 1.0:
        dh_ref.mul_(scaling)
    db_ref = torch.mm(dy.t(), h if scaling == 1.0 else h * scaling).to(lora_b_dtype)

    assert dh is not None and db is not None
    assert torch.equal(dh, dh_ref)
    assert torch.equal(db, db_ref)

    # Single-output modes and empty-compute mode.
    dh_only, db_none = fused_lora_bwd_dy_dh_db(
        dy, h, w_b, scaling, lora_dtype=lora_dtype, lora_b_dtype=lora_b_dtype, compute_dh=True, compute_db=False
    )
    assert db_none is None and dh_only is not None and torch.equal(dh_only, dh_ref)
    dh_none, db_only = fused_lora_bwd_dy_dh_db(
        dy, h, w_b, scaling, lora_dtype=lora_dtype, lora_b_dtype=lora_b_dtype, compute_dh=False, compute_db=True
    )
    assert dh_none is None and db_only is not None and torch.equal(db_only, db_ref)
    assert fused_lora_bwd_dy_dh_db(
        dy, h, w_b, scaling, lora_dtype=lora_dtype, lora_b_dtype=lora_b_dtype, compute_dh=False, compute_db=False
    ) == (None, None)


def test_single_lora_and_swiglu_down_proj_route_through_b2(monkeypatch):
    calls: list[tuple[bool, bool]] = []
    orig = fused_lora_bwd_dy_dh_db

    def _spy(*args, **kwargs):
        calls.append((kwargs.get("compute_dh", True), kwargs.get("compute_db", True)))
        return orig(*args, **kwargs)

    monkeypatch.setattr(fused_lora_mod, "fused_lora_bwd_dy_dh_db", _spy)
    monkeypatch.setattr(muse_kernels_mod, "fused_lora_bwd_dy_dh_db", _spy)

    torch.manual_seed(17)
    x = torch.randn((2, 8, 64), dtype=torch.bfloat16, requires_grad=True)
    w_base = torch.randn((48, 64), dtype=torch.bfloat16)
    w_a = torch.randn((8, 64), dtype=torch.bfloat16, requires_grad=True)
    w_b = torch.randn((48, 8), dtype=torch.bfloat16, requires_grad=True)
    # Non-Muse fused_lora_linear outside muse_lorafusion_bwd_scope stays isolated from Muse Triton B2.
    fused_lora_linear(x, w_base, None, w_a, w_b, None, 2.0, 0.0).sum().backward()
    assert calls == []

    # Inside muse_lorafusion_bwd_scope (and fused_swiglu_down_proj), Muse B2 is dispatched.
    with muse_lorafusion_bwd_scope():
        fused_lora_linear(x, w_base, None, w_a, w_b, None, 2.0, 0.0).sum().backward()

    gate = torch.randn((2, 8, 64), dtype=torch.bfloat16, requires_grad=True)
    up = torch.randn((2, 8, 64), dtype=torch.bfloat16, requires_grad=True)
    w_down = torch.randn((48, 64), dtype=torch.bfloat16)
    w_a2 = torch.randn((8, 64), dtype=torch.bfloat16, requires_grad=True)
    w_b2 = torch.randn((48, 8), dtype=torch.bfloat16, requires_grad=True)
    fused_swiglu_down_proj(gate, up, w_down, None, w_a2, w_b2, None, 2.0, 0.0).sum().backward()

    assert calls == [(True, True), (True, True)]


def test_post_peft_warmup_wires_muse_only_and_skips_non_muse(monkeypatch):
    """warm_sm120_dense_lora_model warms LoRAFusion backward kernels post-PEFT on patched Muse models and skips non-Muse models."""
    warm_calls: list[dict] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        fused_lora_mod,
        "warm_muse_lora_bwd_kernels",
        lambda device, **kw: warm_calls.append({"device": device, **kw}),
    )
    monkeypatch.setattr(fused_lora_mod, "discover_sm120_dense_lora_modules", lambda _m: [])
    monkeypatch.setattr(fused_lora_mod, "discover_sm120_dense_plain_linear_modules", lambda _m, **_kw: [])

    base = _tiny_muse(num_layers=1, dtype=torch.bfloat16)
    apply_muse_glimmer_pointwise(base)
    peft_muse = get_peft_model(
        base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=_LORA_TEXT_REGEX)
    )

    def _cpu_as_cuda_meta(mod):
        if mod is None:
            return None
        active = getattr(mod, "active_adapters", None)
        lora_a_map = getattr(mod, "lora_A", None)
        lora_b_map = getattr(mod, "lora_B", None)
        if not active or not isinstance(lora_a_map, nn.ModuleDict) or not isinstance(lora_b_map, nn.ModuleDict):
            return None
        adapter = active[0]
        if adapter not in lora_a_map or adapter not in lora_b_map:
            return None
        w_a = lora_a_map[adapter].weight
        w_b = lora_b_map[adapter].weight
        drop_mod = mod.lora_dropout[adapter]
        return (
            torch.device("cuda:0"),
            mod.base_layer.weight.dtype,
            w_b.dtype,
            int(w_a.shape[0]),
            int(w_b.shape[0]),
            int(w_a.shape[1]),
            float(getattr(drop_mod, "p", 0.0) or 0.0) > 0.0,
        )

    monkeypatch.setattr(fused_lora_mod, "_muse_lora_module_meta", _cpu_as_cuda_meta)
    warm_sm120_dense_lora_model(peft_muse)
    assert len(warm_calls) == 1
    assert warm_calls[0]["ranks"] == [8]
    assert (4, 3, True) in warm_calls[0]["grouped_layouts"]
    assert (3, 3, True) in warm_calls[0]["grouped_layouts"]
    assert (2, 2, True) in warm_calls[0]["grouped_layouts"]

    warm_calls.clear()
    warm_sm120_dense_lora_model(nn.Sequential(nn.Linear(64, 64)))
    assert warm_calls == []


# --- 3. Part 2 Grouped Backward Philox dX + Fan-In Fusion ----------------------------------------------------------


@pytest.mark.parametrize("n_base", [1, 2, 3, 4])
@pytest.mark.parametrize("n_lora", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("dropout_mode", ["zero", "active", "mixed"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_philox_bwd_dx_fanin_cpu_oracle_all_branch_combos(n_base, n_lora, dropout_mode, dtype):
    torch.manual_seed(31 + n_base * 7 + n_lora)
    m_rows, k_dim = 15, 256
    dx_bases_init = [torch.randn((m_rows, k_dim), dtype=dtype) for _ in range(n_base)]
    ranks = [8 + 4 * (i % 3) for i in range(n_lora)]
    dh_list = [torch.randn((m_rows, ranks[i]), dtype=dtype) for i in range(n_lora)]
    wa_list = [torch.randn((ranks[i], k_dim), dtype=dtype) * 0.05 for i in range(n_lora)]

    if dropout_mode == "zero":
        ps = [0.0] * n_lora
        seeds: list[torch.Tensor | None] = [None] * n_lora
    elif dropout_mode == "active":
        ps = [0.15 + 0.05 * i for i in range(n_lora)]
        seeds = [torch.tensor([101 + i], dtype=torch.int32) for i in range(n_lora)]
    else:
        ps = [0.2 if i % 2 == 0 else 0.0 for i in range(n_lora)]
        seeds = [torch.tensor([211 + i], dtype=torch.int32) if ps[i] > 0.0 else None for i in range(n_lora)]

    dx_bases = [t.clone() for t in dx_bases_init]
    out = grouped_philox_lora_bwd_dx_fanin(dx_bases, dh_list, wa_list, ps, seeds, lora_dtype=dtype)
    assert out is dx_bases[0]

    ref = sum(t.float() for t in dx_bases_init)
    for i in range(n_lora):
        part = torch.mm(dh_list[i], wa_list[i]).float()
        if ps[i] > 0.0:
            snap = seeds[i]
            assert snap is not None
            part = part * cpu_philox_mask(int(snap.item()), m_rows, k_dim, ps[i], torch.device("cpu"))
        ref = ref + part
    expected = ref.to(dtype)
    assert torch.equal(out, expected)


def test_grouped_philox_bwd_dx_fanin_error_guards_and_empty():
    empty = torch.empty((0, 256), dtype=torch.bfloat16)
    assert grouped_philox_lora_bwd_dx_fanin([empty], [], [], [], [], lora_dtype=torch.bfloat16) is empty

    dx = torch.zeros((4, 64), dtype=torch.bfloat16)
    dh = torch.zeros((4, 8), dtype=torch.bfloat16)
    wa = torch.zeros((8, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="seed_snap"):
        grouped_philox_lora_bwd_dx_fanin([dx], [dh], [wa], [0.1], [None], lora_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="1..4"):
        grouped_philox_lora_bwd_dx_fanin([], [], [], [], [], lora_dtype=torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dropout_p", [0.0, 0.2])
@pytest.mark.parametrize("include_plain_gate", [True, False])
@pytest.mark.parametrize("x_requires_grad", [True, False])
def test_fused_grouped_lora_linear_matches_individual_projections(
    dtype, dropout_p, include_plain_gate, x_requires_grad
):
    torch.manual_seed(43)
    m_shape = (2, 7)
    k_dim = 64
    out_dims = (64, 32, 32, 64) if include_plain_gate else (96, 96)
    rank = 8
    scaling = 2.0

    x_init = torch.randn((*m_shape, k_dim), dtype=dtype)
    base_ws = [torch.randn((d, k_dim), dtype=dtype) * 0.05 for d in out_dims]
    base_bs = [torch.randn((d,), dtype=dtype) * 0.05 if i == 0 else None for i, d in enumerate(out_dims)]
    lora_flags = [not (include_plain_gate and i == 3) for i in range(len(out_dims))]
    wa_init = [torch.randn((rank, k_dim), dtype=dtype) * 0.05 if f else None for f in lora_flags]
    wb_init = [torch.randn((out_dims[i], rank), dtype=dtype) * 0.05 if f else None for i, f in enumerate(lora_flags)]
    bb_init = [
        torch.randn((out_dims[i],), dtype=dtype) * 0.05 if (f and i == 1) else None for i, f in enumerate(lora_flags)
    ]
    grad_outs = [torch.randn((*m_shape, d), dtype=dtype) for d in out_dims]

    # Grouped path inside deterministic RecomputeScope.
    reset_lora_dropout_seed_counter(torch.device("cpu"), 55)
    x_g = x_init.clone().requires_grad_(x_requires_grad)
    wa_g = [t.clone().requires_grad_(True) if t is not None else None for t in wa_init]
    wb_g = [t.clone().requires_grad_(True) if t is not None else None for t in wb_init]
    bb_g = [t.clone().requires_grad_(True) if t is not None else None for t in bb_init]
    specs = tuple(
        GroupedProjectionSpec(
            base_ws[i],
            base_bs[i],
            wa_g[i],
            wb_g[i],
            bb_g[i],
            scaling if lora_flags[i] else 1.0,
            dropout_p if lora_flags[i] else 0.0,
            False,
        )
        for i in range(len(out_dims))
    )
    scoped_once = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))
    outs_g = scoped_once(lambda x: fused_grouped_lora_linear(x, specs), x_g)
    if not x_requires_grad and include_plain_gate:
        assert outs_g[3].requires_grad is False
    diff_outs_g = [o for o in outs_g if o.requires_grad]
    diff_grads_g = [grad_outs[i] for i, o in enumerate(outs_g) if o.requires_grad]
    torch.autograd.backward(diff_outs_g, diff_grads_g)
    n_lora = sum(lora_flags)
    expected_counter = 55 + (n_lora if dropout_p > 0.0 else 0)
    assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == expected_counter

    # Reference individual path from identical starting seed=55.
    reset_lora_dropout_seed_counter(torch.device("cpu"), 55)
    x_r = x_init.clone().requires_grad_(x_requires_grad)
    wa_r = [t.clone().requires_grad_(True) if t is not None else None for t in wa_init]
    wb_r = [t.clone().requires_grad_(True) if t is not None else None for t in wb_init]
    bb_r = [t.clone().requires_grad_(True) if t is not None else None for t in bb_init]

    def _run_ref(x):
        res = []
        for i in range(len(out_dims)):
            if lora_flags[i]:
                assert wa_r[i] is not None and wb_r[i] is not None
                if dropout_p > 0.0:
                    res.append(
                        fused_lora_linear(x, base_ws[i], base_bs[i], wa_r[i], wb_r[i], bb_r[i], scaling, dropout_p)
                    )
                else:
                    # When dropout is off and SM120 lowp is unavailable, grouped forward preserves stock PEFT math.
                    base_out = F.linear(x, base_ws[i], base_bs[i])
                    lora_out = F.linear(F.linear(x, wa_r[i]), wb_r[i], bb_r[i]) * scaling
                    res.append(base_out + lora_out)
            else:
                res.append(F.linear(x, base_ws[i], base_bs[i]))
        return tuple(res)

    outs_r = scoped_once(_run_ref, x_r)
    diff_outs_r = [o for o in outs_r if o.requires_grad]
    diff_grads_r = [grad_outs[i] for i, o in enumerate(outs_r) if o.requires_grad]
    torch.autograd.backward(diff_outs_r, diff_grads_r)
    assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == expected_counter

    tol = {"rtol": 1e-5, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    for i in range(len(out_dims)):
        assert torch.equal(outs_g[i], outs_r[i]), f"forward output mismatch on branch {i}"
        if lora_flags[i]:
            assert wa_g[i] is not None and wa_r[i] is not None
            assert wb_g[i] is not None and wb_r[i] is not None
            assert torch.equal(wa_g[i].grad, wa_r[i].grad)
            assert torch.equal(wb_g[i].grad, wb_r[i].grad)
            if bb_g[i] is not None and bb_r[i] is not None:
                assert torch.equal(bb_g[i].grad, bb_r[i].grad)
    if x_requires_grad:
        torch.testing.assert_close(x_g.grad, x_r.grad, **tol)
    else:
        assert x_g.grad is None and x_r.grad is None


def test_fused_grouped_lora_linear_unused_branch_grad_none():
    torch.manual_seed(59)
    x = torch.randn((2, 6, 64), dtype=torch.float32, requires_grad=True)
    w0 = torch.randn((32, 64)) * 0.05
    w1 = torch.randn((32, 64)) * 0.05
    wa0 = (torch.randn((4, 64)) * 0.05).requires_grad_(True)
    wb0 = (torch.randn((32, 4)) * 0.05).requires_grad_(True)
    wa1 = (torch.randn((4, 64)) * 0.05).requires_grad_(True)
    wb1 = (torch.randn((32, 4)) * 0.05).requires_grad_(True)
    specs = (
        GroupedProjectionSpec(w0, None, wa0, wb0, None, 2.0, 0.0, False),
        GroupedProjectionSpec(w1, None, wa1, wb1, None, 2.0, 0.0, False),
    )
    y0, _y1 = fused_grouped_lora_linear(x, specs)
    y0.sum().backward()
    assert x.grad is not None and wa0.grad is not None and wb0.grad is not None
    assert wa1.grad is None and wb1.grad is None


# --- 4. Full Muse Model End-to-End Parity, RecomputeScope Determinism & Hook Fallbacks -----------------------------


@pytest.mark.parametrize("lora_dropout", [0.2, 0.0])
def test_muse_model_lorafusion_bwd_parity_checkpoint_replay_and_kill_switches(lora_dropout, monkeypatch):
    """End-to-end 2-layer Muse Glimmer LoRA verification:
    - Grouped fan-in active matches kill-switch-off with bit-exact forward loss and matched gradients.
    - Checkpointed RecomputeScope (preserve_rng_state=False) matches uncheckpointed bit-for-bit on loss & all grads.
    - HALO_MUSE_GROUPED_PHILOX_FANIN=0 bypasses _FusedGroupedLoraLinearFunction completely."""
    patch_peft_lora_linear()
    base = _tiny_muse(num_layers=2, dtype=torch.bfloat16)
    apply_muse_glimmer_pointwise(base)
    model_on = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, lora_dropout=lora_dropout, target_modules=_LORA_TEXT_REGEX)
    ).train()
    _init_nonzero_lora_b(model_on, seed=71)

    model_off = copy.deepcopy(model_on).train()
    model_ckpt = copy.deepcopy(model_on).train()
    model_ckpt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ids = torch.randint(0, 1024, (2, 16), generator=torch.Generator().manual_seed(5))
    labels = ids.clone()
    labels[:, :4] = -100

    grouped_calls = 0
    orig_grouped_fwd = _FusedGroupedLoraLinearFunction.forward

    def _counting_grouped_fwd(*args, **kwargs):
        nonlocal grouped_calls
        grouped_calls += 1
        return orig_grouped_fwd(*args, **kwargs)

    monkeypatch.setattr(_FusedGroupedLoraLinearFunction, "forward", staticmethod(_counting_grouped_fwd))

    # 1. Grouped ON (eager inside RecomputeScope).
    reset_lora_dropout_seed_counter(torch.device("cpu"), 200)
    scoped_once = scoped_checkpoint_func(lambda fn, *a, **kw: fn(*a))
    with env_pinned("HALO_MUSE_GROUPED_PHILOX_FANIN", "1"), env_pinned("HALO_MUSE_LORAFUSION_BWD", "1"):
        out_on = scoped_once(lambda: model_on(input_ids=ids, labels=labels, use_cache=False))
        out_on.loss.backward()
    calls_on = grouped_calls
    if lora_dropout > 0.0:
        # 2 layers * (attn 4-way + mlp 2-way) = 4 grouped calls.
        assert calls_on == 4
        assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == 200 + 2 * 7

    # 2. Checkpointed ON inside _graph_capture_context -> bit-exact match with uncheckpointed ON.
    reset_lora_dropout_seed_counter(torch.device("cpu"), 200)
    with (
        env_pinned("HALO_MUSE_GROUPED_PHILOX_FANIN", "1"),
        env_pinned("HALO_MUSE_LORAFUSION_BWD", "1"),
        _graph_capture_context(model_ckpt),
    ):
        out_ckpt = model_ckpt(input_ids=ids, labels=labels, use_cache=False)
        out_ckpt.loss.backward()
    if lora_dropout > 0.0:
        assert int(_get_lora_dropout_seed_counter(torch.device("cpu")).item()) == 200 + 2 * 7
    assert torch.equal(out_ckpt.loss, out_on.loss)
    for (name, p_on), (_, p_ckpt) in zip(model_on.named_parameters(), model_ckpt.named_parameters(), strict=True):
        if p_on.requires_grad:
            assert torch.equal(p_ckpt.grad, p_on.grad), f"RecomputeScope grad mismatch on {name}"

    # 3. Kill switches OFF -> zero grouped calls, identical forward loss, tight BF16 grad parity.
    calls_before_off = grouped_calls
    reset_lora_dropout_seed_counter(torch.device("cpu"), 200)
    with env_pinned("HALO_MUSE_GROUPED_PHILOX_FANIN", "0"), env_pinned("HALO_MUSE_LORAFUSION_BWD", "0"):
        out_off = scoped_once(lambda: model_off(input_ids=ids, labels=labels, use_cache=False))
        out_off.loss.backward()
    assert grouped_calls == calls_before_off
    assert torch.equal(out_on.loss, out_off.loss)
    for (name, p_on), (_, p_off) in zip(model_on.named_parameters(), model_off.named_parameters(), strict=True):
        if p_on.requires_grad:
            torch.testing.assert_close(p_on.grad, p_off.grad, rtol=2e-2, atol=2e-2, msg=f"grad drift on {name}")


def test_muse_grouped_hook_fallbacks_preserve_hooks_and_degrade_cleanly(monkeypatch):
    """Hook on attn.gate_proj degrades 4-way cleanly to 3-way (q, k, v); hook on q_proj or mlp.gate_proj falls back
    to individual projections while invoking every user hook exactly once."""
    patch_peft_lora_linear()
    base = _tiny_muse(num_layers=1, dtype=torch.bfloat16)
    apply_muse_glimmer_pointwise(base)
    model = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.2, target_modules=_LORA_TEXT_REGEX)
    ).train()
    _init_nonzero_lora_b(model, seed=83)

    ids = torch.randint(0, 1024, (1, 12), generator=torch.Generator().manual_seed(9))
    labels = ids.clone()
    labels[:, :3] = -100

    layer0 = base.model.language_model.layers[0]
    branch_counts: list[int] = []
    orig_apply = _FusedGroupedLoraLinearFunction.forward

    def _spy(ctx, x, n_branches, *rest):
        branch_counts.append(n_branches)
        return orig_apply(ctx, x, n_branches, *rest)

    monkeypatch.setattr(_FusedGroupedLoraLinearFunction, "forward", staticmethod(_spy))

    # Case A: hook on attn.gate_proj -> attention degrades 4-way -> 3-way, MLP stays 2-way.
    hook_hits = 0

    def _hit(_m, _inp, _out):
        nonlocal hook_hits
        hook_hits += 1

    h_gate = layer0.self_attn.gate_proj.register_forward_hook(_hit)
    try:
        model(input_ids=ids, labels=labels, use_cache=False).loss.backward()
    finally:
        h_gate.remove()
    assert hook_hits == 1
    assert branch_counts == [3, 2]

    # Case B: hook on q_proj AND mlp.gate_proj -> both fall back completely (0 grouped calls), hooks fire once each.
    branch_counts.clear()
    hook_hits = 0
    model.zero_grad(set_to_none=True)
    h_q = layer0.self_attn.q_proj.register_forward_hook(_hit)
    h_mlp = layer0.mlp.gate_proj.register_forward_hook(_hit)
    try:
        model(input_ids=ids, labels=labels, use_cache=False).loss.backward()
    finally:
        h_q.remove()
        h_mlp.remove()
    assert hook_hits == 2
    assert branch_counts == []

    # Case C: extract_grouped_projection_specs rejects hooked dropout module.
    drop_mod = layer0.self_attn.q_proj.lora_dropout["default"]
    h_drop = drop_mod.register_forward_hook(_hit)
    try:
        probe_x = torch.zeros((2, 4, base.config.text_config.hidden_size), dtype=torch.bfloat16)
        assert (
            extract_grouped_projection_specs(
                (layer0.self_attn.q_proj, layer0.self_attn.k_proj, layer0.self_attn.v_proj), probe_x
            )
            is None
        )
    finally:
        h_drop.remove()


# --- 5. Static AST Guardrails & cuobjdump Parser Test --------------------------------------------------------------


def test_lorafusion_bwd_triton_kernels_static_guardrails():
    """Verify every entry @triton.jit kernel in lora_bwd_fusion declares do_not_specialize, avoids scalar
    ``.to(tl.int64)`` calls, and contains zero capture-unsafe host syncs in CUDA dispatchers."""
    expected_entry_kernels = {
        "_muse_lora_bwd_dy_dh_db_kernel",
        "_muse_reduce_dh_db_kernel",
        "_muse_grouped_philox_bwd_dx_fanin_kernel",
        "_muse_grouped_philox_bwd_dx_fanin_1d_kernel",
    }
    tree = ast.parse(inspect.getsource(bwd_fusion_mod))
    found_jit: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        is_jit = any(
            (isinstance(d, ast.Attribute) and d.attr == "jit")
            or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
            for d in node.decorator_list
        )
        if not is_jit:
            continue
        found_jit.add(node.name)
        if node.name in expected_entry_kernels:
            has_dns = any(
                isinstance(d, ast.Call) and any(kw.arg == "do_not_specialize" for kw in d.keywords)
                for d in node.decorator_list
            )
            assert has_dns, f"{node.name} must declare do_not_specialize for shape-invariant CUDA Graph capture"

        # Ban scalar .to(tl.int64) calls inside Triton kernels (only tl.arange(...).to(tl.int64) is permitted).
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr == "to"
                and len(child.args) == 1
                and isinstance(child.args[0], ast.Attribute)
                and child.args[0].attr == "int64"
            ):
                recv = child.func.value
                is_arange = (
                    isinstance(recv, ast.Call) and isinstance(recv.func, ast.Attribute) and recv.func.attr == "arange"
                )
                is_arange_slice = (
                    isinstance(recv, ast.Subscript)
                    and isinstance(recv.value, ast.Call)
                    and isinstance(recv.value.func, ast.Attribute)
                    and recv.value.func.attr == "arange"
                )
                assert is_arange or is_arange_slice, (
                    f"{node.name}:{child.lineno} uses .to(tl.int64) on a non-arange expression; use tl.cast(..., tl.int64)"
                )

    assert expected_entry_kernels <= found_jit, sorted(expected_entry_kernels - found_jit)

    # Verify fused_lora_bwd_dy_dh_db launcher has zero host syncs.
    b2_src = ast.parse(inspect.getsource(fused_lora_bwd_dy_dh_db))
    for child in ast.walk(b2_src):
        if isinstance(child, ast.Attribute) and child.attr in ("item", "cpu", "synchronize", "tolist"):
            raise AssertionError(f"fused_lora_bwd_dy_dh_db calls capture-unsafe .{child.attr}()")


def test_lorafusion_bwd_cuobjdump_zero_spill_parser_catches_stack_local_and_sass_spills():
    clean_res = "Function _k:\n  REG:96 STACK:0 SHARED:32768 LOCAL:0 CONSTANT[0]:512\n"
    clean_sass = "/*0010*/ LDG.E.128 R4, [R2.64] ;\n/*0020*/ STG.E [R6.64], R4 ;\n/*0030*/ EXIT ;\n"
    _assert_cuobjdump_zero_spills(clean_res, clean_sass, "clean")

    with pytest.raises(AssertionError, match="STACK="):
        _assert_cuobjdump_zero_spills("Function _k:\n  REG:128 STACK:8 SHARED:1024 LOCAL:0\n", clean_sass, "stack_8")
    with pytest.raises(AssertionError, match="LOCAL="):
        _assert_cuobjdump_zero_spills("Function _k:\n  REG:64 STACK:0 SHARED:1024 LOCAL:16\n", clean_sass, "local_16")
    with pytest.raises(AssertionError, match="LDL/STL"):
        _assert_cuobjdump_zero_spills(clean_res, "/*0010*/ LDL.LU R8, [R1+0x8] ;\n", "sass_ldl")
    with pytest.raises(AssertionError, match="LDL/STL"):
        _assert_cuobjdump_zero_spills(clean_res, "/*0020*/ STL [R1], R8 ;\n", "sass_stl")


# --- 6. CUDA-Gated SM120 Zero-Spill SASS, Numerical Parity & 2-Replay CUDA Graph Parity ---------------------------


@pytest.mark.skipif(
    GPUTarget is None
    or ASTSource is None
    or triton_compile is None
    or not hasattr(bwd_fusion_mod, "_muse_lora_bwd_dy_dh_db_kernel")
    or not hasattr(bwd_fusion_mod._muse_lora_bwd_dy_dh_db_kernel, "arg_names"),
    reason="Real Triton compiler required",
)
def test_lorafusion_bwd_triton_kernels_sm120_zero_stack_spills(tmp_path: Path):
    """Compile every LoRAFusion backward Triton kernel to SM120 cubin and verify assembled cuobjdump STACK:0 / LOCAL:0 / 0 LDL/STL."""
    cuobjdump = _find_cuobjdump()
    assert cuobjdump is not None, "cuobjdump is required to verify assembled SM120 STACK:0 / LOCAL:0 / 0 LDL/STL"
    target = GPUTarget("cuda", 120, 32)

    # 1. B2 single-read dH+dB kernel across R_PAD in (32, 64) and all 4 DIRECT_DH/DIRECT_DB combinations.
    b2_fn = bwd_fusion_mod._muse_lora_bwd_dy_dh_db_kernel
    for r_pad in (32, 64):
        g_n, _ = _resolve_dy_group_n(r_pad, 6144, torch.bfloat16)
        block_m = _resolve_dy_block_m(r_pad, g_n, torch.bfloat16)
        for direct_dh, direct_db in ((False, False), (False, True), (True, False), (True, True)):
            dh_ty = "*bf16" if direct_dh else "*fp32"
            db_ty = "*fp32"
            sig = {
                "dy_ptr": "*bf16",
                "h_ptr": "*bf16",
                "b_ptr": "*bf16",
                "dh_out_ptr": dh_ty,
                "db_out_ptr": db_ty,
                "scaling": "fp32",
                "N": "i32",
                "N_out": "i32",
                "R": "i32",
                "M_CHUNK": "i32",
                "stride_dym": "i32",
                "stride_hm": "i32",
                "stride_bn": "i32",
                "stride_dh_s": "i32",
                "stride_dh_m": "i32",
                "stride_db_s": "i32",
                "stride_db_n": "i32",
            }
            consts = {
                "BLOCK_M": block_m,
                "BLOCK_N": 128,
                "G_N": g_n,
                "R_PAD": r_pad,
                "DIRECT_DH": direct_dh,
                "DIRECT_DB": direct_db,
                "ALIGNED_DYM": True,
                "ALIGNED_BN": True,
                "ALIGNED_N8": True,
                "ALIGNED_R8": True,
            }
            stages = _resolve_dy_num_stages(r_pad, g_n, direct_dh=direct_dh, lora_dtype=torch.bfloat16)
            compiled = triton_compile(
                ASTSource(fn=b2_fn, signature=sig, constexprs=consts),
                target=target,
                options={"num_warps": 8, "num_stages": stages},
            )
            _inspect_cubin_zero_spills(
                compiled.asm["cubin"], cuobjdump, tmp_path, f"b2_r{r_pad}_dh{int(direct_dh)}_db{int(direct_db)}"
            )

    # 2. B2 split-N/split-M reduction kernel.
    red_fn = bwd_fusion_mod._muse_reduce_dh_db_kernel
    red_sig = {
        "dh_part_ptr": "*fp32",
        "dh_out_ptr": "*bf16",
        "db_part_ptr": "*fp32",
        "db_out_ptr": "*fp32",
        "scaling": "fp32",
        "N": "i32",
        "N_OUT": "i32",
        "R": "i32",
        "N_DH_BLOCKS": "i32",
        "SPLIT_N": "i32",
        "SPLIT_M": "i32",
        "stride_dhp_g": "i32",
        "stride_dhp_m": "i32",
        "stride_dho_m": "i32",
        "stride_dbp_s": "i32",
        "stride_dbp_n": "i32",
        "stride_dbo_n": "i32",
    }
    compiled_red = triton_compile(
        ASTSource(
            fn=red_fn,
            signature=red_sig,
            constexprs={"BLOCK_ROW": 64, "R_PAD": 64, "REDUCE_DH": True, "REDUCE_DB": True},
        ),
        target=target,
        options={"num_warps": 4, "num_stages": 2},
    )
    _inspect_cubin_zero_spills(compiled_red.asm["cubin"], cuobjdump, tmp_path, "b2_reduce")

    # 3. Grouped Philox backward dX + fan-in Tensor Core kernel (4-base/3-lora, 4-base/4-lora, 2-base/2-lora; drop on/off).
    fanin_fn = bwd_fusion_mod._muse_grouped_philox_bwd_dx_fanin_kernel
    fanin_sig = {
        "dx_out_ptr": "*bf16",
        "dxb0_ptr": "*bf16",
        "dxb1_ptr": "*bf16",
        "dxb2_ptr": "*bf16",
        "dxb3_ptr": "*bf16",
        "dh0_ptr": "*bf16",
        "wa0_ptr": "*bf16",
        "seed0_ptr": "*i32",
        "r0": "i32",
        "p0": "fp32",
        "ik0": "fp32",
        "dh1_ptr": "*bf16",
        "wa1_ptr": "*bf16",
        "seed1_ptr": "*i32",
        "r1": "i32",
        "p1": "fp32",
        "ik1": "fp32",
        "dh2_ptr": "*bf16",
        "wa2_ptr": "*bf16",
        "seed2_ptr": "*i32",
        "r2": "i32",
        "p2": "fp32",
        "ik2": "fp32",
        "dh3_ptr": "*bf16",
        "wa3_ptr": "*bf16",
        "seed3_ptr": "*i32",
        "r3": "i32",
        "p3": "fp32",
        "ik3": "fp32",
        "m_rows": "i32",
        "k_dim": "i32",
    }
    for n_base, n_lora, use_drop in ((4, 3, True), (4, 3, False), (4, 4, True), (2, 2, True), (2, 2, False)):
        compiled_fi = triton_compile(
            ASTSource(
                fn=fanin_fn,
                signature=fanin_sig,
                constexprs={
                    "N_BASE": n_base,
                    "N_LORA": n_lora,
                    "USE_DROPOUT": use_drop,
                    "BLOCK_M": 32,
                    "CHUNK": 64,
                    "BLOCK_R": 32,
                    "ALIGNED_K8": True,
                    "ALIGNED_R8": True,
                },
            ),
            target=target,
            options={"num_warps": 8, "num_stages": 2},
        )
        _inspect_cubin_zero_spills(
            compiled_fi.asm["cubin"], cuobjdump, tmp_path, f"fanin_b{n_base}_l{n_lora}_d{int(use_drop)}"
        )

    # 4. 1D fallback kernel.
    fanin_1d_fn = bwd_fusion_mod._muse_grouped_philox_bwd_dx_fanin_1d_kernel
    fanin_1d_sig = {
        "dx_out_ptr": "*bf16",
        "dxb0_ptr": "*bf16",
        "dxb1_ptr": "*bf16",
        "dxb2_ptr": "*bf16",
        "dxb3_ptr": "*bf16",
        "ddrop0_ptr": "*bf16",
        "seed0_ptr": "*i32",
        "p0": "fp32",
        "ik0": "fp32",
        "ddrop1_ptr": "*bf16",
        "seed1_ptr": "*i32",
        "p1": "fp32",
        "ik1": "fp32",
        "ddrop2_ptr": "*bf16",
        "seed2_ptr": "*i32",
        "p2": "fp32",
        "ik2": "fp32",
        "ddrop3_ptr": "*bf16",
        "seed3_ptr": "*i32",
        "p3": "fp32",
        "ik3": "fp32",
        "numel": "i32",
    }
    for n_base, n_lora, use_drop in ((4, 3, True), (4, 4, True), (2, 2, True), (4, 3, False)):
        compiled_1d = triton_compile(
            ASTSource(
                fn=fanin_1d_fn,
                signature=fanin_1d_sig,
                constexprs={
                    "N_BASE": n_base,
                    "N_LORA": n_lora,
                    "USE_DROPOUT": use_drop,
                    "GROUPS_PER_CTA": _FANIN_1D_GROUPS_PER_CTA,
                    "CHUNK": 64,
                    "ALIGNED_N8": True,
                },
            ),
            target=target,
            options={"num_warps": 4, "num_stages": 2},
        )
        _inspect_cubin_zero_spills(
            compiled_1d.asm["cubin"], cuobjdump, tmp_path, f"fanin_1d_b{n_base}_l{n_lora}_d{int(use_drop)}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n_out", [256, 6144, 6656, 19968])
@pytest.mark.parametrize("lora_b_dtype", [torch.bfloat16, torch.float32])
def test_cuda_b2_single_read_dh_db_parity(n_out, lora_b_dtype):
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(97 + n_out)
    m_rows, rank = 256, 64
    scaling = 2.0
    dy = torch.randn((m_rows, n_out), device=device, dtype=torch.bfloat16) * 0.1
    h = torch.randn((m_rows, rank), device=device, dtype=torch.bfloat16) * 0.1
    w_b = torch.randn((n_out, rank), device=device, dtype=lora_b_dtype) * 0.1

    with env_pinned("HALO_MUSE_LORAFUSION_BWD", "1"), env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", "0"):
        dh_opt, db_opt = fused_lora_bwd_dy_dh_db(
            dy, h, w_b, scaling, lora_dtype=torch.bfloat16, lora_b_dtype=lora_b_dtype
        )
    with env_pinned("HALO_MUSE_LORAFUSION_BWD", "0"):
        dh_ref, db_ref = fused_lora_bwd_dy_dh_db(
            dy, h, w_b, scaling, lora_dtype=torch.bfloat16, lora_b_dtype=lora_b_dtype
        )
    assert dh_opt is not None and db_opt is not None and dh_ref is not None and db_ref is not None
    torch.testing.assert_close(dh_opt, dh_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(db_opt, db_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dropout_p", [0.05, 0.0])
def test_cuda_lorafusion_bwd_two_replay_cuda_graph_parity(dropout_p, monkeypatch):
    """Capture a 2-layer Muse Glimmer LoRA text stack (hidden=256, r=64 so both R_PAD=64 B2 single-read dH+dB and
    2D Tensor Core grouped Philox dX fan-in run; eager attention avoids CUDA SDPA dQ atomicAdd non-determinism)
    into a CUDA Graph, replay 2 distinct inputs, and verify strict bitwise parity against eager execution."""
    device = torch.device("cuda", torch.cuda.current_device())
    patch_peft_lora_linear()
    cfg = MuseGlimmerTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["full_attention", "full_attention"],
        layer_rope_theta=[10000.0, 10000.0],
        sliding_window=128,
        max_position_embeddings=256,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    base = MuseGlimmerTextModel(cfg)
    apply_muse_glimmer_pointwise(base)
    graph_model = (
        get_peft_model(
            base,
            LoraConfig(
                r=64,
                lora_alpha=128,
                lora_dropout=dropout_p,
                target_modules=r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
            ),
        )
        .to(device=device, dtype=torch.bfloat16)
        .train()
    )
    _init_nonzero_lora_b(graph_model, seed=107)
    eager_model = copy.deepcopy(graph_model).train()

    b2_launches = 0
    orig_b2_kernel = bwd_fusion_mod._muse_lora_bwd_dy_dh_db_kernel

    class _CountingKernel:
        def __getitem__(self, grid):
            launcher = orig_b2_kernel[grid]

            def _launch(*args, **kwargs):
                nonlocal b2_launches
                b2_launches += 1
                return launcher(*args, **kwargs)

            return _launch

    monkeypatch.setattr(bwd_fusion_mod, "_warmed_b2_sigs", set())
    monkeypatch.setattr(bwd_fusion_mod, "_muse_lora_bwd_dy_dh_db_kernel", _CountingKernel())

    with env_pinned("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", ""):
        warm_muse_lora_bwd_kernels(
            device,
            lora_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            ranks=[64],
            out_widths=[cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, cfg.intermediate_size],
            in_features_set=[cfg.hidden_size],
            grouped_layouts=[(4, 3, dropout_p > 0.0), (2, 2, dropout_p > 0.0)],
        )
    assert b2_launches > 0, "warm_muse_lora_bwd_kernels must launch Triton B2 under default 64 MB L2 gate"

    static_embeds = torch.randn(
        (2, 16, cfg.hidden_size),
        device=device,
        dtype=torch.bfloat16,
        generator=torch.Generator(device=device).manual_seed(1),
        requires_grad=True,
    )
    static_grad = torch.randn(
        (2, 16, cfg.hidden_size),
        device=device,
        dtype=torch.bfloat16,
        generator=torch.Generator(device=device).manual_seed(2),
    )

    monkeypatch.setenv("HALO_MUSE_LORAFUSION_BWD_MIN_DY_BYTES", "0")
    stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graph_pool_handle()
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        reset_lora_dropout_seed_counter(device, 300)
        for _ in range(2):
            graph_model.zero_grad(set_to_none=False)
            if static_embeds.grad is not None:
                static_embeds.grad.zero_()
            out_w = graph_model(inputs_embeds=static_embeds, use_cache=False).last_hidden_state
            out_w.backward(static_grad)
        del out_w
        stream.synchronize()

        b2_launches = 0
        reset_lora_dropout_seed_counter(device, 500)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
            graph_model.zero_grad(set_to_none=False)
            if static_embeds.grad is not None:
                static_embeds.grad.zero_()
            static_out = graph_model(inputs_embeds=static_embeds, use_cache=False).last_hidden_state
            static_out.backward(static_grad)
    torch.cuda.current_stream(device).wait_stream(stream)
    assert b2_launches > 0, "CUDA Graph capture must include fused Triton B2 launches"

    for step in range(2):
        step_embeds = torch.randn(
            (2, 16, cfg.hidden_size),
            device=device,
            dtype=torch.bfloat16,
            generator=torch.Generator(device=device).manual_seed(40 + step),
        )
        step_grad = torch.randn(
            (2, 16, cfg.hidden_size),
            device=device,
            dtype=torch.bfloat16,
            generator=torch.Generator(device=device).manual_seed(80 + step),
        )

        start_seed = 700 + step * 14
        reset_lora_dropout_seed_counter(device, start_seed)
        with torch.no_grad():
            static_embeds.copy_(step_embeds)
            static_grad.copy_(step_grad)
        graph.replay()
        torch.cuda.synchronize(device)
        if dropout_p > 0.0:
            assert int(_get_lora_dropout_seed_counter(device).item()) == start_seed + 14
        graph_out = static_out.detach().clone()
        graph_dx = static_embeds.grad.detach().clone()
        graph_grads = {n: p.grad.detach().clone() for n, p in graph_model.named_parameters() if p.requires_grad}

        eager_model.zero_grad(set_to_none=True)
        eager_embeds = step_embeds.clone().requires_grad_(True)
        reset_lora_dropout_seed_counter(device, start_seed)
        eager_out = eager_model(inputs_embeds=eager_embeds, use_cache=False).last_hidden_state
        eager_out.backward(step_grad)
        torch.cuda.synchronize(device)
        eager_grads = {n: p.grad.detach().clone() for n, p in eager_model.named_parameters() if p.requires_grad}

        assert torch.equal(graph_out, eager_out.detach()), f"CUDA graph replay {step} out mismatch"
        assert torch.equal(graph_dx, eager_embeds.grad.detach()), f"CUDA graph replay {step} dx mismatch"
        for name in eager_grads:
            assert torch.equal(graph_grads[name], eager_grads[name]), f"CUDA graph replay {step} grad mismatch: {name}"

    if dropout_p > 0.0:
        # Replaying the exact same input without resetting the counter advances the GPU seed and changes output.
        out_before = static_out.detach().clone()
        graph.replay()
        torch.cuda.synchronize(device)
        assert not torch.equal(static_out.detach(), out_before), "CUDA graph replay froze dropout masks"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
