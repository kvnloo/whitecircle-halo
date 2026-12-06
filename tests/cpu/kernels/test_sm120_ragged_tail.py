"""CPU tile math and TRITON_INTERPRET parity for opt-in SM120 ragged MoE tails."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from halo.env import moe_ragged_tail_tile_enabled


def _rows_128(count: int) -> int:
    return (count + 127) // 128 * 128


def _rows_with_64_tail(count: int) -> int:
    full_rows = count // 128 * 128
    remainder = count % 128
    if remainder == 0:
        return full_rows
    return full_rows + (64 if remainder <= 64 else 128)


def test_ragged_tail_tile_math_covers_every_valid_row() -> None:
    counts = list(range(256))
    for count in counts:
        ragged_rows = _rows_with_64_tail(count)
        assert count <= ragged_rows <= _rows_128(count)
        assert ragged_rows == (count + 63) // 64 * 64
        if 1 <= count % 128 <= 64:
            assert ragged_rows == _rows_128(count) - 64
        else:
            assert ragged_rows == _rows_128(count)

    assert [_rows_with_64_tail(c) for c in (1, 64, 65, 127, 128, 129, 191, 192, 255)] == [
        64,
        64,
        128,
        128,
        128,
        192,
        192,
        192,
        256,
    ]


def test_inkling_ragged_tail_threshold_and_off_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_MOE_RAGGED_TAIL_TILE", raising=False)
    monkeypatch.delenv("HALO_MOE_RAGGED_TAIL_MIN_TOKENS", raising=False)
    for seq, batch, enabled in (
        (1024, 1, False),
        (1024, 8, True),
        (2048, 1, True),
        (2048, 5, True),
        (4096, 1, True),
        (4096, 2, True),
        (8192, 1, True),
        (16384, 1, True),
    ):
        assert moe_ragged_tail_tile_enabled(seq * batch * 8) is enabled
    monkeypatch.setenv("HALO_MOE_RAGGED_TAIL_MIN_TOKENS", "4096")
    assert moe_ragged_tail_tile_enabled(2048 * 8) is False
    assert moe_ragged_tail_tile_enabled(4096 * 8) is True
    for disabled in ("0", "off"):
        monkeypatch.setenv("HALO_MOE_RAGGED_TAIL_MIN_TOKENS", disabled)
        assert moe_ragged_tail_tile_enabled(16384 * 8) is False
    monkeypatch.setenv("HALO_MOE_RAGGED_TAIL_MIN_TOKENS", "2048")
    monkeypatch.setenv("HALO_MOE_RAGGED_TAIL_TILE", "off")
    assert moe_ragged_tail_tile_enabled(16384 * 8) is False


def test_ragged_epilogue_argument_fields_match_call_sites() -> None:
    source = Path(__file__).parents[3] / "halo/kernels/sm120_nvfp4_grouped_mm.py"
    tree = ast.parse(source.read_text())
    classes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}

    def epilogue_fields(class_name: str) -> tuple[str, ...] | None:
        node = classes[class_name]
        for child in node.body:
            if isinstance(child, ast.ClassDef) and child.name == "EpilogueArguments":
                return tuple(
                    field.target.id
                    for field in child.body
                    if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
                )
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id in classes:
                fields = epilogue_fields(base.id)
                if fields is not None:
                    return fields
        return None

    baselines = {
        "_GemmRaggedTailSm120": "_GemmNvfp4Sm120",
        "_GemmScatterAddBf16RaggedTailSm120": "_GemmScatterAddBf16Sm120",
        "_GemmWeightedAmaxRaggedTailSm120": "_GemmWeightedAmaxSm120",
    }
    for ragged, baseline in baselines.items():
        assert epilogue_fields(ragged) == epilogue_fields(baseline)
    scatter = classes["_GemmScatterAddBf16RaggedTailSm120"]
    assert [base.id for base in scatter.bases] == ["_RaggedTailMmaMixin", "_GemmScatterAddBf16Sm120"]
    assert len(scatter.body) == 1 and isinstance(scatter.body[0], ast.Pass), (
        "scatter must inherit the baseline epilogue"
    )

    call_classes = {
        "_GemmRaggedTailSm120": ("pointer", "none"),
        "_GemmScatterAddBf16Sm120": ("pointer", "optional_tensor", "tensor", "tensor", "none"),
        "_GemmWeightedAmaxSm120": ("pointer", "tensor", "tensor", "none"),
    }
    calls = {class_name: [] for class_name in call_classes}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "EpilogueArguments" or not isinstance(node.func.value, ast.Name):
            continue
        if node.func.value.id in calls:
            calls[node.func.value.id].append(node)

    def argument_kind(value: ast.expr, class_name: str) -> str:
        if isinstance(value, ast.Constant) and value.value is None:
            return "none"
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            if value.func.id in ("make_ptr", "_quack_scalar_arg"):
                return "pointer"
            if value.func.id == "_quack_fake_tensor":
                return "tensor"
        if isinstance(value, ast.Name):
            if value.id in ("mRW", "rw_f32") and class_name == "_GemmScatterAddBf16Sm120":
                return "optional_tensor"
            if value.id in ("mTokIdx", "mOut", "tok_idx_i64", "out_bf16", "rw_f32", "row_amax"):
                return "tensor"
        raise AssertionError(f"{class_name}: unsupported epilogue argument expression {ast.unparse(value)}")

    for class_name, expected_kinds in call_classes.items():
        compile_call, runtime_call = sorted(calls[class_name], key=lambda node: node.lineno)
        fields = epilogue_fields(class_name)
        for call in (compile_call, runtime_call):
            assert tuple(keyword.arg for keyword in call.keywords) == fields
            assert tuple(argument_kind(keyword.value, class_name) for keyword in call.keywords) == expected_kinds


def test_ragged_mma_preserves_rank_and_uses_only_finite_scales() -> None:
    source = Path(__file__).parents[3] / "halo/kernels/sm120_nvfp4_grouped_mm.py"
    tree = ast.parse(source.read_text())
    mixin = next(
        node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "_RaggedTailMmaMixin"
    )
    methods = {node.name: node for node in mixin.body if isinstance(node, ast.FunctionDef)}
    helper = methods["_ragged_gemm_kblock"]
    tensors = {"acc", "tCrA", "tCrSFA", "tCrB", "tCrSFB"}
    subscripts = [
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in tensors
    ]
    assert {node.value.id for node in subscripts} == tensors
    expected_indices = {
        "acc": ("m", "n"),
        "tCrA": ("m", "k"),
        "tCrSFA": ("m", "k"),
        "tCrB": ("n", "k"),
        "tCrSFB": ("n", "k"),
    }
    assert {
        node.value.id: tuple(index.id for index in node.slice.elts[1:])
        for node in subscripts
        if isinstance(node.slice, ast.Tuple)
        and len(node.slice.elts) == 3
        and isinstance(node.slice.elts[0], ast.Constant)
        and node.slice.elts[0].value is None
        and all(isinstance(index, ast.Name) for index in node.slice.elts[1:])
    } == expected_indices, "each operand must use the same M/N atom as its accumulator"
    assert len(subscripts) == 6
    assert not any(isinstance(node, ast.Slice) for node in ast.walk(helper)), "CuTe forbids partial slices"

    calls = [
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "cute"
        and node.func.attr == "gemm"
    ]
    assert len(calls) == 1
    gemm = calls[0]
    assert len(gemm.args) == 5
    assert isinstance(gemm.args[1], ast.Name) and gemm.args[1].id == "acc_mn"
    assert isinstance(gemm.args[4], ast.Name) and gemm.args[4].id == "acc_mn"
    for operand, name, scale in ((gemm.args[2], "tCrA", "tCrSFA"), (gemm.args[3], "tCrB", "tCrSFB")):
        assert isinstance(operand, ast.List) and len(operand.elts) == 2
        assert [node.value.id for node in operand.elts] == [name, scale]
    assert any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "vote_all_sync"
        for node in ast.walk(helper)
    )
    assert any(
        isinstance(node, ast.Compare)
        and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value == 0
        for node in ast.walk(helper)
    )

    zero_acc = methods["mma"].body[1]
    assert isinstance(zero_acc, ast.Expr) and isinstance(zero_acc.value, ast.Call)
    assert isinstance(zero_acc.value.func, ast.Attribute) and zero_acc.value.func.attr == "fill"
    assert isinstance(zero_acc.value.func.value, ast.Name) and zero_acc.value.func.value.id == "acc"
    assert isinstance(zero_acc.value.args[0], ast.Constant) and zero_acc.value.args[0].value == 0.0
    assert not any(
        isinstance(node, ast.Constant) and node.value in (255, 4294967295, -1) for node in ast.walk(mixin)
    ), "MMA must never consume a NaN scale marker"

    pad_calls = [node for node in ast.walk(tree) if isinstance(node, ast.keyword) and node.arg == "SF_PAD"]
    assert pad_calls and all(isinstance(node.value, ast.Constant) and node.value.value == 0 for node in pad_calls)
    sfa_allocations = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "sfa_blocked" for target in node.targets)
    ]
    assert len(sfa_allocations) == 10
    assert all(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "torch"
        and call.func.attr == "zeros"
        for call in sfa_allocations
    ), "activation-scale padding must be initialized to finite zero"
    assert not any(
        isinstance(node, ast.FunctionDef) and node.name in ("_allocate_sfa_blocked", "_sfa_pad_byte", "_sfa_pad_u32")
        for node in ast.walk(tree)
    )


def test_quantizer_writes_finite_scale_padding_and_valid_rows() -> None:
    script = r"""
import torch
from halo.kernels.sm120_nvfp4_grouped_mm import _quantize_varlen_nvfp4_kernel

counts = [37, 65]
offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
total_m = int(offs[-1])
k = 64
num_experts = len(counts)
torch.manual_seed(68)
a = torch.randn((total_m, k), dtype=torch.bfloat16)
g_ratio = torch.ones((num_experts,), dtype=torch.float32)
amax_i32 = a.float().abs().amax().reshape(1).view(torch.int32)
shape = (1, (total_m + num_experts * 128) // 128, k // 64, 32, 4, 4)
qa = torch.empty((total_m, k // 2), dtype=torch.uint8)
sfa = torch.zeros(shape, dtype=torch.uint8)
pts = torch.empty((1,), dtype=torch.float32)
_quantize_varlen_nvfp4_kernel[(8,)](
    a, offs, g_ratio, amax_i32, pts, qa, sfa, offs, offs,
    K=k, NUM_EXPERTS=num_experts, NUM_PROGS=8,
    USE_A_IDX=False, USE_G_RATIO=True, USE_SR=False, USE_46=False,
    USE_RHT=False, USE_MS_EDEN=False, USE_PTX=False, SF_PAD=0,
    num_warps=4, num_stages=2,
)
assert torch.isfinite(pts).all()
assert torch.any(qa != 0)
m_start = 0
for e, m_end in enumerate(offs.tolist()):
    m_len = m_end - m_start
    base_rm = (m_start // 128) + e
    rm_e = (m_len + 127) // 128
    blocks = sfa[0, base_rm : base_rm + rm_e].permute(0, 3, 2, 1, 4).reshape(rm_e * 128, k // 16)
    assert torch.any(blocks[:m_len] != 0)
    assert torch.all(blocks[m_len:] == 0)
    assert torch.isfinite(blocks.view(torch.float8_e4m3fn).float()).all()
    m_start = m_end
print("WS68_FINITE_PADDING_OK")
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WS68_FINITE_PADDING_OK" in result.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
