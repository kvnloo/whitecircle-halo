"""CPU index math, AST mirrors and switches of the opt-in SM120 MoE gate/up GEMM GLU-forward epilogue."""

from __future__ import annotations

import ast
from itertools import product
from pathlib import Path

import pytest
import torch

import halo.kernels.sm120_nvfp4_grouped_mm as gmm
from halo.env import moe_fused_glu_fwd_epilogue_enabled
from halo.kernels.lowp.frozen_bank import FrozenExpertBank

SOURCE = Path(__file__).parents[3] / "halo/kernels/sm120_nvfp4_grouped_mm.py"

STAGE_ROWS = 64
STAGE_COLS = 128
TILE_ROWS = 128


def _glu_interleave_rows(out_features: int) -> list[int]:
    return [gmm._glu_interleave_source_row(out_features, row) for row in range(out_features)]


def test_glu_interleave_pairs_gate_and_up_units_inside_128_wide_tiles() -> None:
    for out_features in (256, 1152, 2304, 4608):
        rows = _glu_interleave_rows(out_features)
        assert sorted(rows) == list(range(out_features))
        for tile in range(out_features // 128):
            gate = rows[128 * tile : 128 * tile + 64]
            up = rows[128 * tile + 64 : 128 * tile + 128]
            assert gate == list(range(64 * tile, 64 * tile + 64))
            assert up == [out_features // 2 + unit for unit in gate]


def _reference_pack(scale_2d: torch.Tensor) -> torch.Tensor:
    """The blocked ``(l, rm, rk, 32, 4, 4)`` layout written out from its definition."""
    experts, rows, k_blocks = scale_2d.shape
    tiles_m = (rows + 127) // 128
    tiles_k = (k_blocks + 3) // 4
    blocked = torch.zeros((experts, tiles_m, tiles_k, 32, 4, 4), dtype=torch.uint8)
    for expert, row, block in product(range(experts), range(tiles_m * 128), range(tiles_k * 4)):
        value = scale_2d[expert, row, block].view(torch.uint8) if row < rows and block < k_blocks else 0
        blocked[expert, row // 128, block // 4, row % 32, (row // 32) % 4, block % 4] = value
    return blocked.view(torch.float8_e4m3fn)


def test_glu_interleaved_scale_factors_follow_the_permuted_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experts, out_features, in_features = 2, 384, 128
    generator = torch.Generator().manual_seed(0)
    scales = torch.randint(1, 200, (experts, out_features, in_features // 16), generator=generator).to(
        torch.float8_e4m3fn
    )
    bank = FrozenExpertBank(
        "nvfp4",
        torch.zeros((experts, out_features, in_features // 2), dtype=torch.uint8),
        scales,
        torch.rand((experts,), generator=generator) + 0.5,
    )
    monkeypatch.setattr(gmm, "_quack_pack_scale_2d_to_blocked_contig", _reference_pack)
    monkeypatch.setattr(gmm, "_w4a4_glu_interleaved_fwd_cache", {})
    interleaved, g_max, g_ratio = gmm.get_or_build_w4a4_glu_interleaved_fwd_cache(bank)

    baseline = _reference_pack(scales)
    source_rows = _glu_interleave_rows(out_features)
    for row, block in product(range(out_features), range(in_features // 16)):
        source = source_rows[row]
        assert torch.equal(
            interleaved[:, row // 128, block // 4, row % 32, (row // 32) % 4, block % 4].view(torch.uint8),
            baseline[:, source // 128, block // 4, source % 32, (source // 32) % 4, block % 4].view(torch.uint8),
        )
    global_scale = bank.global_scale
    assert torch.equal(g_max, global_scale.max().clamp(min=1e-12).reshape(1))
    assert torch.equal(g_ratio, global_scale / g_max)


def _mma_fragment_stores(epi_m: int, epi_n: int) -> list[list[int]]:
    """Word indexes one warp's 32 lanes write per store step under the m16n8 C-fragment layout."""
    indexes = []
    for warp_m, warp_n, row_half, col_half, row_off in product(range(2), range(2), range(2), range(2), (0, 8)):
        lanes = []
        for lane in range(32):
            row = 64 * epi_m + 32 * row_half + 16 * warp_m + lane // 4 + row_off
            col = 32 * epi_n + 16 * warp_n + 2 * (lane % 4) + 8 * col_half
            lanes.append(gmm._glu_stage_word(row - 64 * epi_m, col >> 1))
        assert len(lanes) == 32
        indexes.append(lanes)
    return indexes


@pytest.mark.parametrize(("epi_m", "epi_n"), list(product(range(2), range(4))))
def test_glu_stage_tile_keeps_mma_fragment_stores_and_row_reads_on_distinct_banks(epi_m: int, epi_n: int) -> None:
    for lanes in _mma_fragment_stores(epi_m, epi_n):
        assert len({index % 32 for index in lanes}) == 32
    for unit, word in product(range(8), range(8)):
        for warp in range(2):
            lanes = [gmm._glu_stage_word(32 * warp + lane, 8 * unit + word) for lane in range(32)]
            assert len({index % 32 for index in lanes}) == 32


def test_glu_stage_word_covers_the_tile_once() -> None:
    seen = [gmm._glu_stage_word(row, word) for row in range(STAGE_ROWS) for word in range(STAGE_COLS // 2)]
    assert sorted(seen) == list(range(gmm._GLU_EPI_STAGE_WORDS))


def test_glu_stage_reads_return_each_rows_gate_and_up_words() -> None:
    for stage_half in range(2):
        stage = [None] * (gmm._GLU_EPI_STAGE_WORDS)
        for row, col in product(range(TILE_ROWS), range(0, STAGE_COLS, 2)):
            if row >> 6 == stage_half:
                stage[gmm._glu_stage_word(row - 64 * stage_half, col >> 1)] = (row, col)
        for thread in range(STAGE_ROWS):
            row = 64 * stage_half + thread
            for block in range(4):
                for word in range(8):
                    assert stage[gmm._glu_stage_word(thread, 8 * block + word)] == (row, 16 * block + 2 * word)
                    assert stage[gmm._glu_stage_word(thread, 32 + 8 * block + word)] == (
                        row,
                        64 + 16 * block + 2 * word,
                    )


class _SelfAttributesAsNames(ast.NodeTransformer):
    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            return ast.copy_location(ast.Name(id=node.attr, ctx=ast.Load()), node)
        return node


def _dump(node: ast.AST) -> str:
    return ast.dump(_SelfAttributesAsNames().visit(node))


def _statement(node: ast.AST) -> ast.stmt | None:
    return node if isinstance(node, ast.Assign | ast.For) else None


def _stores_only(node: ast.AST, names: set[str]) -> bool:
    if isinstance(node, ast.Assign):
        return all(isinstance(target, ast.Name) and target.id in names for target in node.targets) or any(
            isinstance(target, ast.Subscript) for target in node.targets
        )
    if isinstance(node, ast.For):
        return all(_stores_only(stmt, names) for stmt in node.body)
    return False


def _is_word_load(node: ast.AST) -> bool:
    """The four statements that bring eight packed words in, from global memory or from registers."""
    if not isinstance(node, ast.Assign):
        return False
    value = node.value
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
        return value.func.id.endswith("_ld_v4_u32_ef")
    return (
        isinstance(value, ast.Tuple) and bool(value.elts) and all(isinstance(elt, ast.Subscript) for elt in value.elts)
    )


def _math_statements(body: list[ast.stmt], stop: str, names: set[str]) -> list[str]:
    """Dumps of the assignments and loops between ``g_vals = ...`` and the store to ``stop``.

    An ``if`` contributes its branches in place; the word loads, their address arithmetic, the block-64 FP8 scale
    derivation and every store drop out.
    """
    flat: list[ast.stmt] = []

    def walk(statements: list[ast.stmt]) -> None:
        for stmt in statements:
            if isinstance(stmt, ast.If):
                walk(stmt.body)
                walk(stmt.orelse)
            else:
                flat.append(stmt)

    walk(body)
    start = next(
        i
        for i, stmt in enumerate(flat)
        if isinstance(stmt, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "g_vals" for target in stmt.targets)
    )
    dumps = []
    for stmt in flat[start + 1 :]:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == stop for target in stmt.targets
        ):
            break
        if isinstance(stmt, ast.Return):
            break
        if _statement(stmt) is not None and not _stores_only(stmt, names) and not _is_word_load(stmt):
            dumps.append(_dump(stmt))
    return dumps


def _scale_derivation(node: ast.AST) -> dict[str, list[str]]:
    """Every assignment to a block-64 FP8 scale name below ``node``, keyed by target."""
    wanted = {"g_sc_f16", "inv_g_sc", "u_sc_f16", "inv_u_sc"}
    found: dict[str, list[str]] = {}
    for stmt in ast.walk(node):
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    found.setdefault(target.id, []).append(_dump(stmt))
    return found


def test_glu_epilogue_block_math_mirrors_the_unfused_kernel() -> None:
    tree = ast.parse(SOURCE.read_text())
    unfused = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "_FusedSoftcappedGluFwdSm120"
    )
    fused = next(
        node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "_GemmGluFwdRaggedTailSm120"
    )
    unfused_kernel = next(node for node in unfused.body if isinstance(node, ast.FunctionDef) and node.name == "kernel")
    fused_block = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_cute_glu_fwd_block"
    )
    fused_absmax = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_cute_glu_fwd_block_absmax"
    )
    fused_epilogue = next(node for node in fused.body if isinstance(node, ast.FunctionDef) and node.name == "epilogue")

    scale_names = {
        "gmax",
        "umax",
        "g_sc_f16",
        "u_sc_f16",
        "inv_g_sc",
        "inv_u_sc",
        "g_sc_u16",
        "u_sc_u16",
        "g_sc_hi",
        "u_sc_hi",
        "f8_row_u32",
        "gu_row_u32",
        "g_blk_u32",
        "u_blk_u32",
    }
    expected = _math_statements(unfused_kernel.body, "rQOut", scale_names)
    assert len(expected) > 60
    assert _math_statements(fused_block.body, "return", scale_names) == expected

    absmax_init, absmax_loop = [
        stmt for stmt in fused_absmax.body if isinstance(stmt, ast.Assign | ast.For) and "gmax" in ast.dump(stmt)
    ]
    unfused_init = next(
        stmt
        for stmt in ast.walk(unfused_kernel)
        if isinstance(stmt, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "gmax" for target in stmt.targets)
        and isinstance(stmt.value, ast.Call)
    )
    unfused_loop = next(
        stmt
        for stmt in ast.walk(unfused_kernel)
        if isinstance(stmt, ast.For)
        and any(isinstance(stmt, ast.Assign) and stmt.targets[0] is not None for stmt in stmt.body)
        and "gmax" in ast.dump(stmt)
    )
    assert _dump(absmax_init) == _dump(unfused_init)
    assert _dump(absmax_loop) == _dump(unfused_loop)

    fused_scales = _scale_derivation(fused_epilogue)
    for name, dumps in _scale_derivation(unfused_kernel).items():
        assert dumps == [dump for dump in fused_scales[name] if dump in dumps]


def test_glu_epilogue_argument_fields_match_call_sites() -> None:
    tree = ast.parse(SOURCE.read_text())
    gemm = next(
        node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "_GemmGluFwdRaggedTailSm120"
    )
    arguments = next(node for node in gemm.body if isinstance(node, ast.ClassDef) and node.name == "EpilogueArguments")
    fields = {stmt.target.id for stmt in arguments.body if isinstance(stmt, ast.AnnAssign)}
    assert fields == {
        "gate_cap",
        "up_cap",
        "alpha",
        "mGRatio",
        "mPtsOut",
        "mQOut",
        "mSFOut",
        "mGuF8",
        "mGuScF16",
        "mFwdToBwd",
        "mGuBf16",
    }
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "EpilogueArguments"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_GemmGluFwdRaggedTailSm120"
    ]
    assert len(calls) == 2
    for call in calls:
        assert {keyword.arg for keyword in call.keywords} == fields


def test_moe_fused_glu_fwd_epilogue_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", raising=False)
    assert moe_fused_glu_fwd_epilogue_enabled() is False
    monkeypatch.setenv("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", "1")
    assert moe_fused_glu_fwd_epilogue_enabled() is True
    monkeypatch.setenv("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", "0")
    assert moe_fused_glu_fwd_epilogue_enabled() is False


def test_moe_gemm_glu_fwd_stays_ineligible_without_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    experts, out_features, in_features = 2, 256, 128
    bank = FrozenExpertBank(
        "nvfp4",
        torch.zeros((experts, out_features, in_features // 2), dtype=torch.uint8),
        torch.ones((experts, out_features, in_features // 16), dtype=torch.float8_e4m3fn),
        torch.ones((experts,)),
    )
    down = FrozenExpertBank(
        "nvfp4",
        torch.zeros((experts, out_features // 2, in_features // 2), dtype=torch.uint8),
        torch.ones((experts, out_features // 2, in_features // 16), dtype=torch.float8_e4m3fn),
        torch.ones((experts,)),
    )
    tokens = torch.zeros((2048, in_features), dtype=torch.bfloat16)
    a_idx = torch.zeros((16384,), dtype=torch.long)
    offs = torch.zeros((experts,), dtype=torch.int32)
    monkeypatch.delenv("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", raising=False)
    assert gmm.supports_sm120_moe_gemm_glu_fwd(tokens, a_idx, offs, bank, down) is False
    monkeypatch.setenv("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", "1")
    assert gmm.supports_sm120_moe_gemm_glu_fwd(tokens, a_idx, offs, bank, down) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
