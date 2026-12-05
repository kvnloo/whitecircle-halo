"""CPU index math, AST mirrors and switches of the default-on SM120 MoE gate/up GEMM GLU-forward epilogue."""

from __future__ import annotations
import __future__

import ast
import functools
import logging
from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import halo.kernels.sm120_nvfp4_grouped_mm as gmm
from halo.kernels.lowp import frozen_bank as fb
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_sonicmoe_ffn
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_route_sort import sort_routing_by_expert

SOURCE = Path(__file__).parents[3] / "halo/kernels/sm120_nvfp4_grouped_mm.py"

STAGE_ROWS = 64
STAGE_COLS = 128
TILE_ROWS = 128

# QuACK 0.6.4's `GemmSm120` runs a tile's epilogue on one 4-warp warp group under pingpong and on both without it.
EPI_WARP_COUNTS = (4, 8)


def _kernel_class(tree: ast.Module, name: str) -> ast.ClassDef:
    return next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == name)


def _method(node: ast.AST, name: str) -> ast.FunctionDef:
    """The method ``name`` in the body of a class or kernel object."""
    return next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == name)


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    """The module's one function called ``name``."""
    found = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name]
    assert len(found) == 1, name
    return found[0]


def _assigned(node: ast.AST, name: str) -> ast.expr:
    """The value of the one assignment to ``name`` below ``node``."""
    found = [
        stmt.value
        for stmt in ast.walk(node)
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets)
    ]
    assert len(found) == 1, name
    return found[0]


def _evaluate(expression: ast.expr, **names: object) -> object:
    """Evaluate an expression of the kernel's source, with ``Int32`` as ``int`` and the module's own index math."""
    namespace = {"Int32": int, "_glu_stage_word": gmm._glu_stage_word, **names}
    return eval(compile(ast.Expression(expression), "<epilogue>", "eval"), namespace)


@functools.cache
def _glu_epilogue() -> ast.FunctionDef:
    return _method(_kernel_class(ast.parse(SOURCE.read_text()), "_GemmGluFwdRaggedTailSm120"), "epilogue")


@functools.cache
def _epilogue_threads(num_epi_warps: int) -> SimpleNamespace:
    """The epilogue's thread-to-block mapping for ``num_epi_warps`` epilogue warps, evaluated from its source."""
    epilogue = _glu_epilogue()
    lanes_per_row = _evaluate(
        _assigned(epilogue, "lanes_per_row"), self=SimpleNamespace(num_epi_warps=num_epi_warps), tile_m=TILE_ROWS
    )
    blocks_per_lane = _evaluate(_assigned(epilogue, "blocks_per_lane"), lanes_per_row=lanes_per_row, tile_n=STAGE_COLS)
    row_of, lane_of, block_of = (_assigned(epilogue, name) for name in ("row", "lane", "blk"))
    threads = []
    for tidx in range(STAGE_ROWS * lanes_per_row):
        row = _evaluate(row_of, tidx=tidx, lanes_per_row=lanes_per_row)
        lane = _evaluate(lane_of, tidx=tidx, lanes_per_row=lanes_per_row)
        blocks = [
            _evaluate(block_of, coord_n=0, lane=lane, blocks_per_lane=blocks_per_lane, i=i)
            for i in range(blocks_per_lane)
        ]
        threads.append(SimpleNamespace(tidx=tidx, row=row, lane=lane, blocks=blocks))
    return SimpleNamespace(lanes_per_row=lanes_per_row, blocks_per_lane=blocks_per_lane, threads=threads)


@functools.cache
def _stage_access() -> SimpleNamespace:
    """The row-staging method's staging-store index, and the call argument and load indexes of the block-read helper."""
    epilogue = _glu_epilogue()
    loads = {
        stmt.targets[0].value.id: stmt.value.slice
        for stmt in ast.walk(_function(ast.parse(SOURCE.read_text()), "_cute_glu_stage_block"))
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Subscript)
    }
    calls = [
        node
        for node in ast.walk(epilogue)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "_cute_glu_stage_block"
    ]
    store = next(
        stmt
        for stmt in ast.walk(
            _method(_kernel_class(ast.parse(SOURCE.read_text()), "_GemmGluFwdRaggedTailSm120"), "_stage_rows")
        )
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Subscript)
        and ast.unparse(stmt.targets[0].value) == "sStage"
    )
    assert len({ast.dump(call.args[4]) for call in calls}) == 1
    return SimpleNamespace(
        store_index=store.targets[0].slice,
        lane_base=_assigned(epilogue, "word_base"),
        block_base=calls[0].args[4],
        gate_index=loads["rG"],
        up_index=loads["rU"],
    )


def _thread_word_base(thread: SimpleNamespace, blocks_per_lane: int, i: int) -> int:
    """The ``word_base`` the epilogue passes to read block ``i`` of ``thread``'s blocks, evaluated from its source."""
    access = _stage_access()
    lane_base = _evaluate(access.lane_base, lane=thread.lane, blocks_per_lane=blocks_per_lane)
    return _evaluate(access.block_base, word_base=lane_base, i=i)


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
def test_glu_stage_tile_keeps_mma_fragment_stores_on_distinct_banks(epi_m: int, epi_n: int) -> None:
    for lanes in _mma_fragment_stores(epi_m, epi_n):
        assert len({index % 32 for index in lanes}) == 32


def _stage_reads(num_epi_warps: int) -> list[list[int]]:
    """Word indexes one warp's 32 lanes read per load when ``lanes_per_row`` threads share each of its rows."""
    mapping = _epilogue_threads(num_epi_warps)
    access = _stage_access()
    reads = []
    for warp in range(len(mapping.threads) // 32):
        threads = mapping.threads[32 * warp : 32 * warp + 32]
        for i in range(mapping.blocks_per_lane):
            bases = [_thread_word_base(thread, mapping.blocks_per_lane, i) for thread in threads]
            for word in range(8):
                for index_of in (access.gate_index, access.up_index):
                    reads.append(
                        [
                            _evaluate(index_of, row=thread.row, word_base=base, j=word)
                            for thread, base in zip(threads, bases, strict=True)
                        ]
                    )
    return reads


@pytest.mark.parametrize("num_epi_warps", EPI_WARP_COUNTS)
def test_glu_stage_tile_keeps_the_lane_reads_of_a_row_on_distinct_banks(num_epi_warps: int) -> None:
    """A warp's load stays on 32 banks whether two threads share each of its rows or four do."""
    for lanes in _stage_reads(num_epi_warps):
        assert len({index % 32 for index in lanes}) == 32


def test_glu_stage_word_covers_the_tile_once() -> None:
    seen = [gmm._glu_stage_word(row, word) for row in range(STAGE_ROWS) for word in range(STAGE_COLS // 2)]
    assert sorted(seen) == list(range(gmm._GLU_EPI_STAGE_WORDS))


@pytest.mark.parametrize("num_epi_warps", EPI_WARP_COUNTS)
def test_glu_stage_reads_return_each_blocks_gate_and_up_words(num_epi_warps: int) -> None:
    mapping = _epilogue_threads(num_epi_warps)
    access = _stage_access()
    for stage_half in range(2):
        stage = [None] * gmm._GLU_EPI_STAGE_WORDS
        for row, col in product(range(TILE_ROWS), range(0, STAGE_COLS, 2)):
            if row >> 6 == stage_half:
                stage[_evaluate(access.store_index, row=row, stage_half=stage_half, col=col)] = (row, col)
        for thread in mapping.threads:
            for i, blk in enumerate(thread.blocks):
                base = _thread_word_base(thread, mapping.blocks_per_lane, i)
                for word in range(8):
                    tile_row = 64 * stage_half + thread.row
                    assert stage[_evaluate(access.gate_index, row=thread.row, word_base=base, j=word)] == (
                        tile_row,
                        16 * blk + 2 * word,
                    )
                    assert stage[_evaluate(access.up_index, row=thread.row, word_base=base, j=word)] == (
                        tile_row,
                        64 + 16 * blk + 2 * word,
                    )


@pytest.mark.parametrize(("num_epi_warps", "lanes_per_row"), [(4, 2), (8, 4)])
def test_glu_epilogue_gives_every_thread_of_the_warp_group_whole_blocks(
    num_epi_warps: int, lanes_per_row: int
) -> None:
    """QuACK runs the epilogue on four warps under pingpong, so two threads share a row there and four without it."""
    mapping = _epilogue_threads(num_epi_warps)
    assert mapping.lanes_per_row == lanes_per_row
    owners = sorted((thread.row, blk) for thread in mapping.threads for blk in thread.blocks)
    assert owners == [(row, blk) for row in range(STAGE_ROWS) for blk in range(4)]
    # A row's threads are consecutive lanes of one warp, which is where its butterflies exchange.
    for row in range(STAGE_ROWS):
        tidx = [thread.tidx for thread in mapping.threads if thread.row == row]
        assert tidx == list(range(row * lanes_per_row, (row + 1) * lanes_per_row))
        assert len({thread // 32 for thread in tidx}) == 1


class _Lanes:
    """One value per thread of a simulated warp, which the DSL's ``|``, ``<<`` and ``fmax`` act on thread by thread."""

    def __init__(self, values) -> None:
        self.values = list(values)

    def __or__(self, other: _Lanes | int) -> _Lanes:
        # The word starts as a plain zero, so the right operand may be a scalar.
        values = other.values if isinstance(other, _Lanes) else [other] * len(self.values)
        return _Lanes(a | b for a, b in zip(self.values, values, strict=True))

    __ror__ = __or__

    def __lshift__(self, bits: int) -> _Lanes:
        return _Lanes(a << bits for a in self.values)


def _lane_namespace() -> dict:
    """The names a CuTe kernel body needs to run on the 32 threads of a simulated warp at once."""

    def shuffle_sync_bfly(value: _Lanes, offset: int) -> _Lanes:
        return _Lanes(value.values[thread ^ offset] for thread in range(32))

    def fmax(a: _Lanes, b: _Lanes) -> _Lanes:
        return _Lanes(max(x, y) for x, y in zip(a.values, b.values, strict=True))

    return {
        "cute": SimpleNamespace(arch=SimpleNamespace(fmax=fmax, shuffle_sync_bfly=shuffle_sync_bfly)),
        "cutlass": SimpleNamespace(range_constexpr=range),
        "Uint32": lambda value: value,
    }


def _run(statements: list[ast.stmt], namespace: dict) -> None:
    """Evaluate a CuTe kernel body's assignments, ``range_constexpr`` loops, ``const_expr`` branches and return."""
    for stmt in statements:
        if isinstance(stmt, ast.Assign):
            value = eval(compile(ast.Expression(stmt.value), "<kernel>", "eval"), namespace)
            for target in stmt.targets:
                assert isinstance(target, ast.Name)
                namespace[target.id] = value
        elif isinstance(stmt, ast.For):
            for item in eval(compile(ast.Expression(stmt.iter), "<kernel>", "eval"), namespace):
                namespace[stmt.target.id] = item
                _run(stmt.body, namespace)
        elif isinstance(stmt, ast.Return):
            namespace["return"] = eval(compile(ast.Expression(stmt.value), "<kernel>", "eval"), namespace)
        elif isinstance(stmt, ast.If):
            assert ast.unparse(stmt.test.func) == "const_expr", ast.unparse(stmt)
            taken = eval(compile(ast.Expression(stmt.test.args[0]), "<kernel>", "eval"), namespace)
            _run(stmt.body if taken else stmt.orelse, namespace)
        else:  # the body's docstring
            assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant), ast.unparse(stmt)


def _preorder(node: ast.AST) -> Iterator[ast.AST]:
    """The node and its descendants in source order."""
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _preorder(child)


def _scale_word_of(scale_bytes: torch.Tensor, row: int) -> int:
    return sum(int(scale_bytes[row, blk]) << (8 * blk) for blk in range(4))


@pytest.mark.parametrize("num_epi_warps", EPI_WARP_COUNTS)
def test_glu_epilogue_lane_butterflies_return_the_unfused_kernels_row_max_and_scale_word(num_epi_warps: int) -> None:
    """The epilogue's butterflies and the unfused kernel's own run on simulated warps and give a row the same values."""
    mapping = _epilogue_threads(num_epi_warps)
    generator = torch.Generator().manual_seed(num_epi_warps)
    gate_max = torch.rand((STAGE_ROWS, 4), generator=generator) * 100
    up_max = torch.rand((STAGE_ROWS, 4), generator=generator) * 100
    scale_bytes = torch.randint(1, 255, (STAGE_ROWS, 4), generator=generator)
    unfused = _method(_kernel_class(ast.parse(SOURCE.read_text()), "_FusedSoftcappedGluFwdSm120"), "kernel")
    exchanged = {"gmax", "umax", "s_x1", "pair_u16", "p_x2", "sf_u32"}
    butterflies = [
        stmt
        for stmt in _preorder(unfused)
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id in exchanged
        and ("shuffle_sync_bfly" in ast.dump(stmt) or any(name in ast.dump(stmt) for name in ("s_x1", "p_x2")))
    ]
    assert [stmt.targets[0].id for stmt in butterflies] == [
        "gmax",
        "gmax",
        "umax",
        "umax",
        "s_x1",
        "pair_u16",
        "p_x2",
        "sf_u32",
    ]
    row_max = _function(ast.parse(SOURCE.read_text()), "_cute_glu_row_max")
    scale_word = _function(ast.parse(SOURCE.read_text()), "_cute_glu_row_scale_word")

    def epilogue_values(threads: list[SimpleNamespace]) -> tuple[_Lanes, _Lanes, _Lanes]:
        """The gate and up maxima and the scale word the epilogue's helpers give one warp of its own layout."""
        namespace = {**_lane_namespace(), "four_lanes": mapping.lanes_per_row == 4}
        namespace["value"] = _Lanes(
            max(float(gate_max[thread.row, blk]) for blk in thread.blocks) for thread in threads
        )
        _run(row_max.body, namespace)
        gate = namespace["return"]
        namespace["value"] = _Lanes(max(float(up_max[thread.row, blk]) for blk in thread.blocks) for thread in threads)
        _run(row_max.body, namespace)
        up = namespace["return"]
        namespace["rSc"] = [
            _Lanes(int(scale_bytes[thread.row, thread.blocks[i]]) for thread in threads)
            for i in range(mapping.blocks_per_lane)
        ]
        namespace["blocks_per_lane"] = mapping.blocks_per_lane
        _run(scale_word.body, namespace)
        return gate, up, namespace["return"]

    for warp in range(STAGE_ROWS * 4 // 32):
        # The unfused kernel: four threads per row, one block each.
        layout = [(thread // 4, thread % 4) for thread in range(32 * warp, 32 * warp + 32)]
        reference = _lane_namespace()
        reference["gmax"] = _Lanes(float(gate_max[row, blk]) for row, blk in layout)
        reference["umax"] = _Lanes(float(up_max[row, blk]) for row, blk in layout)
        reference["sc_out_u8"] = _Lanes(int(scale_bytes[row, blk]) for row, blk in layout)
        _run(butterflies, reference)
        for lane, (row, blk) in enumerate(layout):
            assert reference["gmax"].values[lane] == float(gate_max[row].max())
            assert reference["umax"].values[lane] == float(up_max[row].max())
            if blk == 0:
                assert reference["sf_u32"].values[lane] == _scale_word_of(scale_bytes, row)
        if mapping.lanes_per_row == 4:  # the same threads and blocks: every lane's values are the unfused kernel's
            gate, up, word = epilogue_values(mapping.threads[32 * warp : 32 * warp + 32])
            assert gate.values == reference["gmax"].values
            assert up.values == reference["umax"].values
            assert word.values == reference["sf_u32"].values

    for start in range(0, len(mapping.threads), 32):
        threads = mapping.threads[start : start + 32]
        gate, up, word = epilogue_values(threads)
        for lane, thread in enumerate(threads):
            assert gate.values[lane] == float(gate_max[thread.row].max())
            assert up.values[lane] == float(up_max[thread.row].max())
            if thread.lane == 0:
                assert word.values[lane] == _scale_word_of(scale_bytes, thread.row)


def _guarded(node: ast.AST, guards: tuple[ast.expr, ...] = ()) -> Iterator[tuple[ast.AST, tuple[ast.expr, ...]]]:
    """Every node below ``node`` with the dynamic ``if`` tests that enclose it."""
    yield node, guards
    if isinstance(node, ast.If) and not (
        isinstance(node.test, ast.Call) and ast.unparse(node.test.func) == "const_expr"
    ):
        guards = (*guards, node.test)
    for child in ast.iter_child_nodes(node):
        yield from _guarded(child, guards)


def test_glu_epilogue_keeps_its_butterflies_and_barriers_out_of_the_row_guards() -> None:
    """``shfl.sync`` and the warp group's barrier need every lane of a warp, whatever its row's validity."""
    collectives = {"_cute_glu_row_max", "_cute_glu_row_scale_word", "epilogue_barrier.arrive_and_wait"}

    def is_collective(node: ast.AST) -> bool:
        return isinstance(node, ast.Call) and ast.unparse(node.func) in collectives

    epilogue = [(node, guards) for node, guards in _guarded(_glu_epilogue()) if is_collective(node)]
    assert {ast.unparse(node.func) for node, _ in epilogue} == collectives
    assert not any(guards for _, guards in epilogue)
    helpers = [
        guards
        for name in ("_cute_glu_row_max", "_cute_glu_row_scale_word")
        for _, guards in _guarded(_function(ast.parse(SOURCE.read_text()), name))
    ]
    assert not any(helpers)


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


def test_moe_gemm_glu_fwd_takes_an_eligible_bank_unless_the_switch_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The epilogue is on by default: a bank every other gate accepts is taken unless the variable says off."""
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
    # QuACK and the kernel gates this host cannot run, so every other condition of the epilogue holds.
    monkeypatch.setattr(gmm, "_HAS_QUACK_SM120_EPI", True)
    monkeypatch.setattr(gmm, "_HAS_QUACK_SM120_GLU_EPI", True)
    monkeypatch.setattr(gmm, "supports_sm120_nvfp4_to_w8a8_fwd", lambda *args, **kwargs: False)
    monkeypatch.setattr(gmm, "supports_sm120_w4a4_fwd", lambda *args, **kwargs: True)
    monkeypatch.setattr(gmm, "supports_sm120_sonicmoe_glu_down_fwd", lambda *args, **kwargs: True)

    def eligible() -> bool:
        return gmm.supports_sm120_moe_gemm_glu_fwd(tokens, a_idx, offs, bank, down)

    monkeypatch.delenv("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", raising=False)
    assert eligible() is True
    for raw in ("1", "on"):
        monkeypatch.setenv("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", raw)
        assert eligible() is True
    for raw in ("0", "off", "false"):
        monkeypatch.setenv("HALO_MOE_FUSED_GLU_FWD_EPILOGUE", raw)
        assert eligible() is False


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

    def shapes(save_mode: int, out_features: int = 256) -> dict[str, tuple[int, ...]]:
        out = gmm._sm120_w4a4_gemm_glu_fwd_fake(
            meta((16, 128), dtype=torch.bfloat16, device="meta"),
            meta((16,), dtype=torch.int64, device="meta"),
            meta((2, out_features, 64), device="meta"),
            meta((2, 256, 128), dtype=torch.float8_e4m3fn, device="meta"),
            meta((2,), dtype=torch.float32, device="meta"),
            meta((2,), dtype=torch.float32, device="meta"),
            meta((2,), dtype=torch.float32, device="meta"),
            meta((2,), dtype=torch.int32, device="meta"),
            4.0,
            25.0,
            save_mode,
        )
        return {name: tuple(tensor.shape) for name, tensor in zip(returned, out, strict=True)}

    assert shapes(gmm._GLU_SAVE_BF16) == {
        "qa_u8": (16, 64),
        "sfa_blocked": (1, 2, 2, 32, 4, 4),
        "pts_a": (1,),
        "gate_up": (16, 256),
        "gu_f8": (0, 256),
        "gu_sc": (0, 4),
    }
    # The FP8 tape holds one row per sorted row, which is the shape backward reads it in.
    assert shapes(gmm._GLU_SAVE_FP8) == {
        "qa_u8": (16, 64),
        "sfa_blocked": (1, 2, 2, 32, 4, 4),
        "pts_a": (1,),
        "gate_up": (0, 256),
        "gu_f8": (16, 256),
        "gu_sc": (16, 4),
    }

    # The packed activation is half the GLU width, not half the bank's input width.
    assert shapes(gmm._GLU_SAVE_FP8, out_features=512)["qa_u8"] == (16, 128)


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
    assert compile_keys[0][:4] == (in_features, gmm._four_over_six_enabled(), gmm._fwd_scale_mode(), False)
    assert compile_keys[0][5] is True
    assert len(down_calls) == 1
    same_bits(down_calls[0]["a"], sentinels["qa_u8"])
    same_bits(down_calls[0]["sfa"], sentinels["sfa_blocked"])
    assert torch.equal(down_calls[0]["cu"], torch.tensor([0, 7, 16], dtype=torch.int32))
    assert down_calls[0]["alpha"].item() == pytest.approx(6.0)  # pts_a * g_max_down
    assert gate_up is sentinels["gate_up"]
    assert out is None and returned_expert_out is expert_out and gu_f8 is None and gu_sc is None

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
    )
    assert compile_keys[1][3:6] == (True, False, False)
    assert compile_keys[1][6] is True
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


def _store_paths(epilogue: ast.FunctionDef, tensor: str) -> list[tuple[list[ast.For], list[ast.expr], ast.stmt]]:
    """The loops and `if` tests on the path from the epilogue body to each store into ``params.<tensor>``."""
    found: list[tuple[list[ast.For], list[ast.expr], ast.stmt]] = []
    loops: list[ast.For] = []
    guards: list[ast.expr] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Assign | ast.Expr) and any(
            isinstance(part, ast.Subscript) and ast.unparse(part.value) == f"params.{tensor}"
            for part in ast.walk(node)
        ):
            found.append((list(loops), list(guards), node))
        elif isinstance(node, ast.If):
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
    return found


def test_glu_epilogue_rounds_both_halves_first_and_saves_each_valid_row_once() -> None:
    """Each staged half comes from its own 64-row accumulator subtile, both are read before any GLU work, and the
    BF16 ``gate_up`` save takes each valid tile row once."""
    kernel = _kernel_class(ast.parse(SOURCE.read_text()), "_GemmGluFwdRaggedTailSm120")
    epilogue = _glu_epilogue()
    stage_rows = _method(kernel, "_stage_rows")
    ((loops, guards, store),) = _store_paths(stage_rows, "mGuBf16")
    assert [loop.target.id for loop in loops] == ["p"]

    def is_load(node: ast.AST) -> bool:
        return isinstance(node, ast.Call) and ast.unparse(node.func) == "load_acc_subtile"

    def evaluate(expression: ast.expr, **names: object) -> object:
        namespace = {"Int32": int, "self": SimpleNamespace(k_dim=1152), **names}
        return eval(compile(ast.Expression(expression), "<staging>", "eval"), namespace)

    # A subtile holds tile rows ``64 * stage_half .. +63``, and the valid ones are saved once, in that pass.
    assert [ast.unparse(guard) for guard in guards] == ["const_expr(self.save_bf16_gu)", "row < limit_m"]
    guard = guards[-1]
    for limit_m in (1, 63, 64, 65, 127, 128):
        saved = [
            row
            for stage_half in range(2)
            for row in range(STAGE_ROWS * stage_half, STAGE_ROWS * (stage_half + 1))
            if evaluate(guard, row=row, limit_m=limit_m)
        ]
        assert saved == list(range(limit_m))
    # The stored row is the tile row itself: a half offset on top would write rows 64..127 past the expert.
    stored_row = store.targets[0].slice.elts[0]
    assert evaluate(_assigned(epilogue, "tile_row0"), m_start=1000, coord_m=3, tile_m=TILE_ROWS) == 1384
    for row in range(TILE_ROWS):
        assert evaluate(stored_row, tile_row0=1384, row=row) == 1384 + row
    # Its column follows the shared gate/up interleaving: unit i sits at gate column 64*t + i%64 or up column 64*t + 64 + i%64.
    unit = _assigned(stage_rows, "unit")
    for tile in (0, 3, 17):
        assert [evaluate(unit, coord_n=tile, col=col) for col in range(STAGE_COLS)] == [
            gmm._glu_interleave_source_row(2304, 128 * tile + col) for col in range(STAGE_COLS)
        ]

    # Pass 0 stages the lower subtile from the rounded accumulator; pass 1 stages the upper one from the pairs that
    # waited in registers.
    calls = [
        node
        for node in ast.walk(epilogue)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self._stage_rows"
    ]
    assert [ast.unparse(call.args[2]) for call in calls] == [
        "tDcD[None, None, None, 0, epi_n]",
        "tDcD[None, None, None, 1, epi_n]",
    ]
    assert [ast.unparse(call.args[9]) for call in calls] == ["0", "1"]
    assert ast.unparse(calls[0].args[3]) == "cute.recast_tensor(tRS_rD.to(BFloat16), Uint32)"
    assert ast.unparse(calls[0].args[4]) == "0"
    (late_store,) = [
        node
        for node in ast.walk(epilogue)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "rLate[epi_n * pair_count + p]"
    ]
    assert ast.unparse(late_store.value) == "rLatePairs[p]"
    assert ast.unparse(calls[1].args[3]) == "rLate" and ast.unparse(calls[1].args[4]) == "epi_n * pair_count"
    # Both accumulator subtiles are read in pass 0 and never again, so none is live behind the GLU work.
    loads = [node for node in ast.walk(epilogue) if is_load(node)]
    pass_zero_bodies = [
        stmt
        for node in ast.walk(epilogue)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "const_expr(stage_half == 0)"
        for stmt in node.body
    ]
    assert [ast.unparse(node.args[1]) for node in loads] == ["(0, epi_n)", "(1, epi_n)"]
    assert all(any(isinstance(stmt, ast.Expr) and stmt.value is node for stmt in pass_zero_bodies) for node in loads)
    # The epilogue refuses an accumulator layout whose subtile is not one 64-row half.
    assert "cute.size(tDcD, mode=[3]) == 2" in [
        ast.unparse(node.test) for node in epilogue.body if isinstance(node, ast.Assert)
    ]


@pytest.mark.parametrize("num_epi_warps", EPI_WARP_COUNTS)
def test_glu_epilogue_writes_every_valid_row_and_block_of_both_tile_halves_once(num_epi_warps: int) -> None:
    """A tile row past the expert's length is skipped, and no valid row or block is written twice."""
    mapping = _epilogue_threads(num_epi_warps)
    (quantized,) = _store_paths(_glu_epilogue(), "mQOut")
    (scale_word,) = _store_paths(_glu_epilogue(), "mSFOut")
    assert [loop.target.id for loop in quantized[0]] == ["stage_half", "i"]
    assert [loop.target.id for loop in scale_word[0]] == ["stage_half"]
    m_loc_of, valid_of, row_of, block_of = (
        _assigned(_glu_epilogue(), name) for name in ("m_loc", "row_valid", "out_row", "blk")
    )
    for limit_m in (1, 63, 64, 65, 127, 128):
        quantized_rows, scale_rows = [], []
        for stage_half in range(2):
            for thread in mapping.threads:
                names = {
                    "tidx": thread.tidx,
                    "row": thread.row,
                    "lane": thread.lane,
                    "stage_half": stage_half,
                    "limit_m": limit_m,
                    "m_start": 1000,
                    "coord_m": 3,
                    "coord_n": 0,
                    "tile_m": TILE_ROWS,
                    "blocks_per_lane": mapping.blocks_per_lane,
                }
                names["m_loc"] = _evaluate(m_loc_of, **names)
                names["row_valid"] = _evaluate(valid_of, **names)
                names["out_row"] = _evaluate(row_of, **names)
                for i in range(mapping.blocks_per_lane):
                    names["i"] = i
                    if all(_evaluate(guard, **names) for guard in quantized[1]):
                        quantized_rows.append((names["out_row"], _evaluate(block_of, **names)))
                if all(_evaluate(guard, **names) for guard in scale_word[1]):
                    scale_rows.append(names["out_row"])
        assert sorted(quantized_rows) == [(1384 + row, blk) for row in range(limit_m) for blk in range(4)]
        assert sorted(scale_rows) == [1384 + row for row in range(limit_m)]


def test_glu_epilogue_one_thread_writes_the_per_tensor_scale_whatever_the_expert_rows() -> None:
    """The tile that holds output row 0 writes ``mPtsOut`` from its first thread only, and that tile exists even when
    expert 0 has no rows."""
    ((_, guards, _),) = _store_paths(_glu_epilogue(), "mPtsOut")
    assert [ast.unparse(guard) for guard in guards] == [
        "tile_row0 == Int32(0) and coord_n == Int32(0)",
        "tidx == Int32(0)",
    ]
    rows = (0, 0, 96, 300)
    writers = [
        (expert, coord_m, coord_n)
        for expert, n_rows in enumerate(rows)
        for coord_m in range(-(-n_rows // 128))
        for coord_n in range(3)
        if _evaluate(guards[0], Int32=int, coord_n=coord_n, tile_row0=sum(rows[:expert]) + 128 * coord_m)
    ]
    assert writers == [(2, 0, 0)]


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
    key = (1152, False, 1, True, False, False, True)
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


def _rows(value: float, rows: int, cols: int) -> torch.Tensor:
    """BF16 ``[rows, cols]`` whose row ``r`` holds ``value + r``, so a result's origin shows."""
    return (
        (value + torch.arange(rows, dtype=torch.float32)[:, None]).to(torch.bfloat16).expand(rows, cols).contiguous()
    )


def _fp8_tape(value: float, rows: int, in_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.full((rows, 2 * in_features), value).to(torch.float8_e4m3fn),
        torch.full((rows, 2 * (in_features // 64)), value, dtype=torch.float16),
    )


def _frozen_bank_forward(
    monkeypatch: pytest.MonkeyPatch,
    fused: Callable[[int, int, int], tuple | None],
    *,
    fp8_min_m: int = 1,
    allow_unsaved: bool = False,
    recompute_scope: SimpleNamespace | None = None,
) -> SimpleNamespace:
    """One training forward of ``frozen_bank_sonicmoe_ffn`` with every SM120 kernel replaced by a recorder.

    ``fused(total_m, hidden, intermediate)`` stands in for ``sm120_sonicmoe_gemm_glu_down_fwd``. Each other kernel
    records its call and returns a sentinel, so the output shows which kernel produced it.
    """
    tokens_n, top_k, experts, hidden, inter = 16, 2, 4, 32, 64
    total_m = tokens_n * top_k
    monkeypatch.setenv("HALO_SONICMOE_FP8_GU_MIN_M", str(fp8_min_m))
    if allow_unsaved:
        monkeypatch.setenv("HALO_MOE_FUSED_GLU_FWD_ALLOW_BF16", "1")
    else:
        monkeypatch.delenv("HALO_MOE_FUSED_GLU_FWD_ALLOW_BF16", raising=False)
    gate_up_bank = FrozenExpertBank(
        "nvfp4",
        torch.zeros((experts, 2 * inter, hidden // 2), dtype=torch.uint8),
        torch.ones((experts, 2 * inter, hidden // 16), dtype=torch.float8_e4m3fn),
        torch.ones((experts,)),
    )
    down_bank = FrozenExpertBank(
        "nvfp4",
        torch.zeros((experts, hidden, inter // 2), dtype=torch.uint8),
        torch.ones((experts, hidden, inter // 16), dtype=torch.float8_e4m3fn),
        torch.ones((experts,)),
    )
    generator = torch.Generator().manual_seed(7)
    routed = torch.stack([torch.randperm(experts, generator=generator)[:top_k] for _ in range(tokens_n)])
    weights = torch.rand((tokens_n, top_k), generator=generator)
    sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(routed, weights, experts, None)
    tokens = torch.randn((tokens_n, hidden), generator=generator).to(torch.bfloat16).requires_grad_(True)
    sorted_weights = sorted_weights.to(torch.bfloat16).requires_grad_(True)

    results = {
        "gate_up": torch.full((total_m, 2 * inter), 0.5, dtype=torch.bfloat16),
        "unfused": (_rows(11.0, total_m, hidden), *_fp8_tape(1.0, total_m, inter)),
    }
    calls: dict[str, list[tuple[tuple, dict]]] = {}

    def recorder(name: str, result):
        def record(*args, **kwargs):
            calls.setdefault(name, []).append((args, kwargs))
            return result(*args, **kwargs) if callable(result) else result

        return record

    def unfused_glu_down(gate_up, *args, **kwargs):
        assert gate_up is not None, "the unfused GLU kernel was launched with gate_up=None"
        return results["unfused"]

    for name, value in {
        "supports_sm120_sonicmoe_glu_down_fwd": True,
        "can_use_sm120_algebraic_dw": False,
        "moe_scatter_epilogue_fwd_enabled": False,
        "active_moe_recompute_scope": recompute_scope,
    }.items():
        monkeypatch.setattr(fb, name, lambda *args, value=value, **kwargs: value)
    consulted: list[int] = []

    def supports_gemm_glu(*args, **kwargs) -> bool:
        consulted.append(1)
        return True

    monkeypatch.setattr(fb, "supports_sm120_moe_gemm_glu_fwd", supports_gemm_glu)
    for name, result in {
        "sm120_sonicmoe_gemm_glu_down_fwd": lambda *args, **kwargs: fused(total_m, hidden, inter),
        "sm120_sonicmoe_glu_down_scatter_fwd": None,
        "sm120_sonicmoe_glu_down_fwd": unfused_glu_down,
        "_run_gate_up_fwd": results["gate_up"],
        "_run_glu_down_fwd_fallback": _rows(23.0, total_m, hidden),
    }.items():
        monkeypatch.setattr(fb, name, recorder(name, result))
    out = frozen_bank_sonicmoe_ffn(
        tokens,
        sorted_weights,
        sorted_token_idx,
        inv_map,
        offs,
        gate_up_bank,
        down_bank,
        gate_cap=4.0,
        up_cap=25.0,
    )
    return SimpleNamespace(
        out=out.detach(),
        consulted=len(consulted),
        calls=calls,
        results=results,
        saved=list(out.grad_fn.saved_tensors),
        expected=lambda expert_out: gather_reduce_rows(
            expert_out.to(torch.bfloat16).contiguous(), inv_map, sorted_weights.detach()
        ),
    )


def test_frozen_bank_keeps_the_fused_down_proj_when_gate_up_is_not_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    """An FP8-save fused result carries no ``gate_up`` and holds its ``down_proj`` in ``expert_out``."""
    expert_out, tape = _rows(3.0, 32, 32), _fp8_tape(5.0, 32, 64)

    def fused(total_m: int, hidden: int, inter: int) -> tuple:
        return None, None, expert_out, *tape

    run = _frozen_bank_forward(monkeypatch, fused)
    assert list(run.calls) == ["sm120_sonicmoe_gemm_glu_down_fwd"]
    ((args, kwargs),) = run.calls["sm120_sonicmoe_gemm_glu_down_fwd"]
    assert kwargs["save_fp8_gu"] is True and kwargs["save_bf16_gu"] is False
    assert torch.equal(run.out, run.expected(expert_out))
    assert run.saved[0] is tape[0] and run.saved[1] is tape[1]  # backward reads the fused FP8 tape


def test_every_moe_layer_keeps_its_own_fused_down_proj(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inkling-2-Mini has 44 MoE layers: each forward uses its fused ``down_proj`` and no unfused kernel."""
    for layer in range(44):
        expert_out, tape = _rows(layer + 0.5, 32, 32), _fp8_tape(layer + 0.25, 32, 64)
        run = _frozen_bank_forward(monkeypatch, lambda total_m, hidden, inter: (None, None, expert_out, *tape))
        assert list(run.calls) == ["sm120_sonicmoe_gemm_glu_down_fwd"], layer
        assert torch.equal(run.out, run.expected(expert_out)), layer


def test_frozen_bank_recovers_gate_up_when_the_fused_kernel_cannot_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cold cache under stream capture makes the fused helper return ``None``: the forward then runs the unfused
    gate/up GEMM and GLU kernel on a real ``gate_up``."""
    run = _frozen_bank_forward(monkeypatch, lambda total_m, hidden, inter: None)
    assert list(run.calls) == ["sm120_sonicmoe_gemm_glu_down_fwd", "_run_gate_up_fwd", "sm120_sonicmoe_glu_down_fwd"]
    ((args, kwargs),) = run.calls["sm120_sonicmoe_glu_down_fwd"]
    assert args[0] is run.results["gate_up"]
    unfused_out, gu_f8, gu_sc = run.results["unfused"]
    assert run.saved[0] is gu_f8 and run.saved[1] is gu_sc
    assert torch.equal(run.out, run.expected(unfused_out))


def test_fused_epilogue_waits_for_the_fp8_save_rows_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Below the FP8 rows, and on a checkpoint pass that saves nothing, the unfused GEMM and GLU kernel run. The
    fused epilogue takes those forwards only with ``HALO_MOE_FUSED_GLU_FWD_ALLOW_BF16``."""
    unfused = {"_run_gate_up_fwd", "sm120_sonicmoe_glu_down_fwd"}
    run = _frozen_bank_forward(monkeypatch, lambda total_m, hidden, inter: None, fp8_min_m=64)
    assert set(run.calls) == unfused
    assert run.consulted == 0
    assert run.saved[0] is run.results["gate_up"]

    gate_up = torch.full((32, 128), 0.25, dtype=torch.bfloat16)
    run = _frozen_bank_forward(
        monkeypatch,
        lambda total_m, hidden, inter: (gate_up, None, _rows(3.0, total_m, hidden), None, None),
        fp8_min_m=64,
        allow_unsaved=True,
    )
    ((args, kwargs),) = run.calls["sm120_sonicmoe_gemm_glu_down_fwd"]
    assert list(run.calls) == ["sm120_sonicmoe_gemm_glu_down_fwd"]
    assert run.consulted == 1
    assert kwargs["save_fp8_gu"] is False and kwargs["save_bf16_gu"] is True
    assert run.saved[0] is gate_up

    run = _frozen_bank_forward(
        monkeypatch, lambda total_m, hidden, inter: None, recompute_scope=SimpleNamespace(is_recompute=False)
    )
    assert set(run.calls) == unfused
    assert run.consulted == 0
    assert run.saved[0].shape == (32, 128) and run.saved[0].stride() == (0, 0)  # the 1-byte expanded stubs
    run = _frozen_bank_forward(
        monkeypatch,
        lambda total_m, hidden, inter: (None, None, _rows(3.0, total_m, hidden), *_fp8_tape(5.0, total_m, inter)),
        recompute_scope=SimpleNamespace(is_recompute=True),
    )
    assert list(run.calls) == ["sm120_sonicmoe_gemm_glu_down_fwd"]
    assert run.consulted == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
