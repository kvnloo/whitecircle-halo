"""CPU index math, AST mirrors and switches of the opt-in SM120 MoE gate/up GEMM GLU-forward epilogue."""

from __future__ import annotations
import __future__

import ast
import logging
from itertools import product
from pathlib import Path
from types import SimpleNamespace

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


def _op_return_names(tree: ast.Module) -> list[str]:
    op = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_sm120_w4a4_gemm_glu_fwd_op"
    )
    orders = {tuple(elt.id for elt in stmt.value.elts) for stmt in ast.walk(op) if isinstance(stmt, ast.Return)}
    assert len(orders) == 1
    return list(orders.pop())


def test_gemm_glu_op_outputs_are_consumed_in_the_order_the_op_returns_them() -> None:
    tree = ast.parse(SOURCE.read_text())
    returned = _op_return_names(tree)
    unpacks = [
        tuple(elt.id for elt in node.targets[0].elts)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Tuple)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "torch.ops.halo.sm120_w4a4_gemm_glu_fwd"
    ]
    assert unpacks == [tuple(returned)]
    meta = torch.empty
    shapes_by_name = {
        "qa_u8": (16, 64),
        "sfa_blocked": (1, 2, 2, 32, 4, 4),
        "pts_a": (1,),
        "gate_up": (16, 256),
        "gu_f8": (0, 256),
        "gu_sc": (0, 4),
    }
    out = gmm._sm120_w4a4_gemm_glu_fwd_fake(
        meta((16, 128), dtype=torch.bfloat16, device="meta"),
        meta((16,), dtype=torch.int64, device="meta"),
        meta((2, 256, 64), device="meta"),
        meta((2, 256, 128), dtype=torch.float8_e4m3fn, device="meta"),
        meta((2,), dtype=torch.float32, device="meta"),
        meta((2,), dtype=torch.float32, device="meta"),
        meta((2,), dtype=torch.float32, device="meta"),
        meta((2,), dtype=torch.int32, device="meta"),
        4.0,
        25.0,
        gmm._GLU_SAVE_BF16,
        None,
        0,
    )
    assert {name: tuple(tensor.shape) for name, tensor in zip(returned, out, strict=True)} == shapes_by_name


def test_gemm_glu_runner_feeds_the_down_gemm_with_the_quantized_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    returned = _op_return_names(ast.parse(SOURCE.read_text()))
    dtypes = {
        "qa_u8": torch.uint8,
        "sfa_blocked": torch.float8_e4m3fn,
        "pts_a": torch.float32,
        "gate_up": torch.bfloat16,
        "gu_f8": torch.float8_e4m3fn,
        "gu_sc": torch.float16,
    }
    # Each sentinel holds its own position in the op's return tuple; ``pts_a`` is the op's one-element scalar.
    sentinels = {
        name: torch.tensor([float(pos + 1)] * (1 if name == "pts_a" else 2)).to(dtypes[name])
        for pos, name in enumerate(returned)
    }
    op_calls: list[tuple] = []
    down_calls: list[dict] = []
    compile_keys: list[tuple] = []
    expert_out = torch.zeros((16, 128), dtype=torch.bfloat16)
    g_max_down = torch.tensor([[2.0]])
    g_ratio_gu, g_ratio_down = (torch.tensor([1.0, 2.0]) for _ in range(2))

    def same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))  # no CPU `equal` for FP8

    def fake_op(*args: object) -> tuple[torch.Tensor, ...]:
        op_calls.append(args)
        return tuple(sentinels[name] for name in returned)

    def fake_down_gemm(a, b, sfa, sfb, cu, **kwargs):
        down_calls.append({"a": a, "sfa": sfa, "cu": cu, "alpha": kwargs["alpha"]})
        return expert_out

    monkeypatch.setattr(gmm, "_HAS_QUACK_SM120_EPI", True)
    monkeypatch.setattr(gmm, "_HAS_QUACK_SM120_GLU_EPI", True)
    monkeypatch.setattr(gmm, "_QUACK_NVFP4", SimpleNamespace(name="nvfp4", qdata_dtype=torch.uint8))
    monkeypatch.setattr(gmm, "get_or_build_w4a4_glu_interleaved_fwd_cache", lambda bank: (None, None, g_ratio_gu))
    monkeypatch.setattr(gmm, "get_or_build_w4a4_fwd_cache", lambda *args: (None, g_max_down, g_ratio_down))
    monkeypatch.setattr(
        gmm, "_get_or_compile_glu_fwd_ragged_tail_nvfp4_sm120", lambda *key: compile_keys.append(key) or object()
    )
    monkeypatch.setattr(gmm, "_quack_sm120_varlen_blockscaled_gemm", fake_down_gemm)
    monkeypatch.setattr(torch.ops.halo, "sm120_w4a4_gemm_glu_fwd", fake_op)

    experts, out_features, in_features = 2, 256, 128

    def frozen_bank(rows: int) -> FrozenExpertBank:
        return FrozenExpertBank(
            "nvfp4",
            torch.zeros((experts, rows, in_features // 2), dtype=torch.uint8),
            torch.ones((experts, rows, in_features // 16), dtype=torch.float8_e4m3fn),
            torch.ones((experts,)),
        )

    bank, down = frozen_bank(out_features), frozen_bank(in_features)
    tokens = torch.zeros((16, in_features), dtype=torch.bfloat16)
    a_idx = torch.zeros((16,), dtype=torch.long)
    offs = torch.tensor([7, 16], dtype=torch.int32)

    gate_up, out, returned_expert_out, gu_f8, gu_sc = gmm.sm120_sonicmoe_gemm_glu_down_fwd(
        tokens, a_idx, offs, bank, down, 4.0, 25.0, save_fp8_gu=False, save_bf16_gu=True
    )
    assert op_calls[0][6] is g_ratio_down
    assert compile_keys[0][:5] == (in_features, gmm._four_over_six_enabled(), gmm._fwd_scale_mode(), False, False)
    assert compile_keys[0][6] is True
    assert len(down_calls) == 1
    same_bits(down_calls[0]["a"], sentinels["qa_u8"])
    same_bits(down_calls[0]["sfa"], sentinels["sfa_blocked"])
    assert torch.equal(down_calls[0]["cu"], torch.tensor([0, 7, 16], dtype=torch.int32))
    assert down_calls[0]["alpha"].item() == pytest.approx(6.0)  # pts_a * g_max_down
    assert gate_up is sentinels["gate_up"]
    assert out is None and returned_expert_out is expert_out and gu_f8 is None and gu_sc is None

    fwd_to_bwd_row = torch.zeros((10,), dtype=torch.int32)
    gate_up, out, returned_expert_out, gu_f8, gu_sc = gmm.sm120_sonicmoe_gemm_glu_down_fwd(
        tokens,
        a_idx,
        offs,
        bank,
        down,
        4.0,
        25.0,
        save_fp8_gu=True,
        save_bf16_gu=False,
        m_bwd=10,
        fwd_to_bwd_row=fwd_to_bwd_row,
    )
    assert compile_keys[1][3:5] == (True, True)
    assert compile_keys[1][6] is False
    assert op_calls[1][11] is fwd_to_bwd_row and op_calls[1][12] == 10
    assert gate_up is None and out is None and returned_expert_out is expert_out
    assert gu_f8 is sentinels["gu_f8"] and gu_sc is sentinels["gu_sc"]
    same_bits(down_calls[1]["a"], sentinels["qa_u8"])
    same_bits(down_calls[1]["sfa"], sentinels["sfa_blocked"])

    # The scatter `down_proj` takes the same quantized activation and scale buffers.
    scatter_calls: list[dict] = []

    def fake_scatter(qa, w_data, sfa, sfb, alpha, cu, token_idx, n_tokens, out_features, **kwargs):
        scatter_calls.append({"a": qa, "sfa": sfa, "token_idx": token_idx, "n_tokens": n_tokens})
        return expert_out

    monkeypatch.setattr(gmm, "_get_or_compile_scatter_bf16_nvfp4_sm120", lambda *key: object())
    monkeypatch.setattr(gmm, "_run_quack_sm120_nvfp4_scatter_bf16", fake_scatter)
    scatter_tok_idx = torch.arange(16, dtype=torch.int32)
    gate_up, out, returned_expert_out, gu_f8, gu_sc = gmm.sm120_sonicmoe_gemm_glu_down_fwd(
        tokens,
        a_idx,
        offs,
        bank,
        down,
        4.0,
        25.0,
        save_fp8_gu=False,
        save_bf16_gu=True,
        scatter_tok_idx=scatter_tok_idx,
        scatter_n_tokens=16,
    )
    assert len(down_calls) == 2  # the scatter path runs no expert `down_proj`
    assert gate_up is sentinels["gate_up"] and out is expert_out and returned_expert_out is None
    same_bits(scatter_calls[0]["a"], sentinels["qa_u8"])
    same_bits(scatter_calls[0]["sfa"], sentinels["sfa_blocked"])
    assert scatter_calls[0]["token_idx"] is scatter_tok_idx and scatter_calls[0]["n_tokens"] == 16


def _bf16_gate_up_store(tree: ast.Module) -> tuple[list[ast.For], list[ast.expr], ast.Assign, ast.FunctionDef]:
    """The loops and `if` tests on the path from the epilogue body to the BF16 ``gate_up`` store."""
    kernel = next(
        node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "_GemmGluFwdRaggedTailSm120"
    )
    epilogue = next(node for node in kernel.body if isinstance(node, ast.FunctionDef) and node.name == "epilogue")
    found: list[tuple[list[ast.For], list[ast.expr], ast.Assign]] = []
    loops: list[ast.For] = []
    guards: list[ast.expr] = []

    def visit(node: ast.AST) -> None:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Subscript)
            and ast.unparse(node.targets[0].value) == "params.mGuBf16"
        ):
            found.append((list(loops), list(guards), node))
        if isinstance(node, ast.If):
            guards.append(node.test)
            for stmt in node.body:
                visit(stmt)
            guards.pop()
            for stmt in node.orelse:
                visit(stmt)
        elif isinstance(node, ast.For):
            loops.append(node)
            for stmt in node.body:
                visit(stmt)
            loops.pop()
        else:
            for child in ast.iter_child_nodes(node):
                visit(child)

    visit(ast.Module(body=epilogue.body, type_ignores=[]))
    assert len(found) == 1
    loops, guards, store = found[0]
    return loops, guards, store, epilogue


def test_glu_epilogue_saves_every_valid_gate_up_row_of_both_tile_halves_exactly_once() -> None:
    tree = ast.parse(SOURCE.read_text())
    loops, guards, store, epilogue = _bf16_gate_up_store(tree)
    # The store sits under the two half passes and the full subtile nest, so each pass visits every row.
    assert [loop.target.id for loop in loops] == ["stage_half", "epi_m", "epi_n", "p"]
    assert ast.unparse(loops[0].iter) == "cutlass.range_constexpr(2)"
    kernel = SimpleNamespace(save_bf16_gu=True, k_dim=1152)

    def evaluate(expression: ast.expr, **names: object) -> object:
        namespace = {"Int32": int, "const_expr": lambda value: value, "self": kernel, **names}
        return eval(compile(ast.Expression(expression), "<guard>", "eval"), namespace)

    def rows_written(stage_half: int, limit_m: int) -> set[int]:
        return {
            row
            for row in range(TILE_ROWS)
            if all(evaluate(guard, row=row, stage_half=stage_half, limit_m=limit_m) for guard in guards)
        }

    for limit_m in (1, 63, 64, 65, 127, 128):
        first, second = rows_written(0, limit_m), rows_written(1, limit_m)
        assert first | second == set(range(limit_m))
        assert not first & second
    # The stored row is the tile row itself: a half offset on top would write rows 64..127 past the expert.
    stored_row = store.targets[0].slice.elts[0]
    for row, stage_half in product(range(TILE_ROWS), range(2)):
        assert evaluate(stored_row, m_start=1000, coord_m=3, tile_m=128, row=row, stage_half=stage_half) == 1384 + row
    # Its column follows the shared gate/up interleaving: unit i sits at gate column 64*t + i%64 or up column 64*t + 64 + i%64.
    units = [
        node.value
        for node in ast.walk(epilogue)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "unit"
    ]
    assert len(units) == 1
    for tile in (0, 3, 17):
        assert [evaluate(units[0], coord_n=tile, col=col) for col in range(STAGE_COLS)] == [
            gmm._glu_interleave_source_row(2304, 128 * tile + col) for col in range(STAGE_COLS)
        ]


def _kernel_class(tree: ast.Module, name: str) -> ast.ClassDef:
    return next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == name)


def _own_names(node: ast.ClassDef) -> set[str]:
    names = {item.name for item in node.body if isinstance(item, (ast.FunctionDef, ast.ClassDef))}
    for item in node.body:
        if isinstance(item, ast.Assign):
            names.update(target.id for target in item.targets if isinstance(target, ast.Name))
    return names


# QuACK's `GemmSm90.__call__` and `GemmSm120.kernel` call these on the kernel object. Its defaults allocate no epilogue
# SMEM and carry no arguments, and `GemmSm120._setup_attributes` reads `_epi_ops` with no default at all.
QUACK_EPILOGUE_HOOKS = frozenset(
    {
        "_epi_ops",
        "EpilogueArguments",
        "epi_to_underlying_arguments",
        "epi_smem_bytes",
        "epi_get_smem_struct",
        "epi_get_smem_tensors",
        "make_tma_load_atoms_and_tensors",
        "epilogue",
    }
)


def test_glu_epilogue_kernel_declares_every_hook_quack_calls_on_it() -> None:
    kernel = _kernel_class(ast.parse(SOURCE.read_text()), "_GemmGluFwdRaggedTailSm120")
    assert _own_names(kernel) >= QUACK_EPILOGUE_HOOKS
    epi_ops = next(
        node.value for node in kernel.body if isinstance(node, ast.Assign) and node.targets[0].id == "_epi_ops"
    )
    assert (
        isinstance(epi_ops, ast.Tuple) and not epi_ops.elts
    )  # no composable op: the epilogue carries its own tensors
    if gmm._HAS_QUACK_SM120_EPI and gmm._HAS_QUACK_SM120_GLU_EPI:  # the live class, where QuACK imports
        kernel_class = gmm._GemmGluFwdRaggedTailSm120
        assert kernel_class._epi_ops == ()
        assert all(hasattr(kernel_class, hook) for hook in QUACK_EPILOGUE_HOOKS)


def test_glu_epilogue_compile_failure_is_logged_once_with_its_traceback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(gmm, "_HAS_QUACK_SM120_EPI", True)
    monkeypatch.setattr(gmm, "_HAS_QUACK_SM120_GLU_EPI", True)
    monkeypatch.setattr(gmm, "_w4a4_glu_fwd_ragged_cache", {})
    monkeypatch.setattr(gmm, "_glu_epi_compile_failures", set())

    def fail_to_compile(name, key, paths, compile_fn):
        raise AttributeError("type object '_GemmGluFwdRaggedTailSm120' has no attribute '_epi_ops'")

    monkeypatch.setattr(gmm, "load_or_compile_cute_dsl", fail_to_compile)
    key = (1152, False, 1, True, False, False, False, True)
    logger = "halo.kernels.sm120_nvfp4_grouped_mm"
    with caplog.at_level(logging.WARNING, logger=logger):
        assert gmm._get_or_compile_glu_fwd_ragged_tail_nvfp4_sm120(*key) is None
        assert gmm._get_or_compile_glu_fwd_ragged_tail_nvfp4_sm120(*key) is None
    assert gmm._w4a4_glu_fwd_ragged_cache[key] is False
    records = [record for record in caplog.records if "fused GLU epilogue GEMM did not compile" in record.getMessage()]
    assert len(records) == 1
    assert "AttributeError" in records[0].getMessage() and "_epi_ops" in records[0].getMessage()
    assert records[0].exc_info and isinstance(records[0].exc_info[1], AttributeError)  # the compile error itself
    assert "_epi_ops" in logging.Formatter().format(records[0])  # the traceback follows the one-line reason


class _StructStub:
    """Stands in for `cute.struct`: it reads the field types off `__annotations__` as is, without evaluating them."""

    def __init__(self, cls):
        self.fields = dict(cls.__annotations__)

    class MemRange:
        def __class_getitem__(cls, params):
            return ("MemRange", *params)

    class Align:
        def __class_getitem__(cls, params):
            return ("Align", *params)


def test_glu_epilogue_struct_hands_cute_a_field_type_and_not_a_string() -> None:
    """The module's `from __future__ import annotations` leaves an annotated field a string, so the method is run here
    under that same future import."""
    kernel = _kernel_class(ast.parse(SOURCE.read_text()), "_GemmGluFwdRaggedTailSm120")
    method = next(
        node for node in kernel.body if isinstance(node, ast.FunctionDef) and node.name == "epi_get_smem_struct"
    )
    uint32 = type("Uint32", (), {})
    namespace = {
        "cute": SimpleNamespace(struct=_StructStub),
        "Uint32": uint32,
        "_GLU_EPI_STAGE_WORDS": gmm._GLU_EPI_STAGE_WORDS,
    }
    module = ast.Module(body=[method], type_ignores=[])
    code = compile(
        module, "<epi_get_smem_struct>", "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True
    )
    exec(code, namespace)
    stage = namespace["epi_get_smem_struct"](None, None)
    assert isinstance(stage, _StructStub)
    words = gmm._GLU_EPI_STAGE_WORDS
    assert stage.fields == {"sGlu": ("Align", ("MemRange", uint32, words), 1024)}


def _decorated(node: ast.FunctionDef | ast.ClassDef, decorator: str) -> bool:
    return any(ast.unparse(item).split("(")[0] == decorator for item in node.decorator_list)


def _plain_structs(node: ast.AST, traced: bool = False) -> list[ast.ClassDef]:
    """Every `@cute.struct` class outside a `@cute.jit` or `@cute.kernel` body, which the DSL compiles on its own."""
    traced = traced or (
        isinstance(node, ast.FunctionDef) and (_decorated(node, "cute.jit") or _decorated(node, "cute.kernel"))
    )
    found = [node] if isinstance(node, ast.ClassDef) and _decorated(node, "cute.struct") and not traced else []
    return found + [item for child in ast.iter_child_nodes(node) for item in _plain_structs(child, traced)]


def test_cute_structs_outside_traced_bodies_do_not_annotate_their_fields() -> None:
    for struct_class in _plain_structs(ast.parse(SOURCE.read_text())):
        annotated = [node.target.id for node in struct_class.body if isinstance(node, ast.AnnAssign)]
        declared = [
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__annotations__"
            for node in struct_class.body
        ]
        assert not annotated, f"{struct_class.name}: an annotated field stays a string under the future import"
        assert any(declared), f"{struct_class.name}: set __annotations__ instead"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
