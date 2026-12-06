"""Prove that the forward and dQ fast paths never bypass a boundary mask."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3] / "halo/models/attention"
KERNELS = (
    ("sm120_warpspec_fwd.py", "Sm120WarpSpecAttnFwd", 128, 64),
    ("sm120_warpspec_fwd.py", "Sm120WarpSpecFactoredAttnFwd", 128, 64),
    ("sm120_warpspec_factored_bwd_dq.py", "Sm120WarpSpecFactoredBwdDq", 64, 64),
    ("sm120_cute_dq_dr.py", "Sm120WarpSpecFactoredBwdDqDr", 64, 64),
    ("inkling2_relative_triton.py", "_inkling2_attn_fwd_kernel", 64, 64),
    ("inkling2_relative_triton.py", "_inkling2_attn_bwd_dq_kernel", 64, 64),
)


def _predicate(filename: str, kernel: str):
    tree = ast.parse((ROOT / filename).read_text())
    owner = next(
        node for node in ast.walk(tree) if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == kernel
    )
    method = next(
        (node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "kernel"),
        owner,
    )
    expr = next(
        node.value
        for node in ast.walk(method)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "interior" for target in node.targets)
        and isinstance(node.value, (ast.IfExp, ast.BoolOp, ast.BinOp))
    )
    return compile(ast.Expression(expr), filename, "eval")


PREDICATES = {(name, kernel): _predicate(name, kernel) for name, kernel, _, _ in KERNELS}


def _bounds(length: int, window: int | None, documents: bool):
    starts = (0, length // 3, 2 * length // 3) if documents else (0,)
    first = []
    doc = 0
    for q in range(length):
        if documents and q in starts:
            doc = q
        first.append(max(doc, q - window + 1) if window is not None else doc)
    return first


class _FirstK:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, indices):
        return self.values[indices[1]]


def _fast(filename, kernel, length, tile_m, tile_n, first, q_start, k_start, masked):
    if filename == "inkling2_relative_triton.py":
        if masked:
            return False
        return eval(
            PREDICATES[filename, kernel],
            {},
            {
                "q_start": q_start,
                "BLOCK_M": tile_m,
                "S": length,
                "start_n": k_start,
                "BLOCK_N": tile_n,
                "hi_first_k": max(first[q_start : q_start + tile_m]),
            },
        )
    config = type(
        "Kernel", (), {"tile_n": tile_n, "tile_m": tile_m, "interior_fast": True, "has_valid_mask": masked}
    )()
    return eval(
        PREDICATES[filename, kernel],
        {"const_expr": bool, "Int32": int, "cutlass": SimpleNamespace(min=min)},
        {
            "k_start": k_start,
            "q_start": q_start,
            "seq_len": length,
            "batch_idx": 0,
            "mFirstK": _FirstK(first),
            "self": config,
        },
    )


@pytest.mark.cpu
@pytest.mark.parametrize("filename,kernel,tile_m,tile_n", KERNELS)
@pytest.mark.parametrize("length", (97, 1024, 2048, 4096, 8192, 16384))
@pytest.mark.parametrize("window", (None, 1024))
@pytest.mark.parametrize("documents,masked", ((False, False), (True, False), (False, True), (True, True)))
def test_interior_tiles_cover_exact_attention(filename, kernel, tile_m, tile_n, length, window, documents, masked):
    first = _bounds(length, window, documents)
    m_blocks = (length + tile_m - 1) // tile_m
    n_blocks = (length + tile_n - 1) // tile_n
    # Every CTA maps one query tile; reversed launch order is still a bijection.
    launch_order = tuple(reversed(range(m_blocks)))
    assert set(launch_order) == set(range(m_blocks))
    visited = set()
    for m in launch_order:
        q_start = m * tile_m
        q_end = min(q_start + tile_m, length)
        for n in range(first[q_start] // tile_n, (q_end + tile_n - 1) // tile_n):
            k_start = n * tile_n
            k_end = min(k_start + tile_n, length)
            assert (m, n) not in visited
            visited.add((m, n))
            interior = _fast(filename, kernel, length, tile_m, tile_n, first, q_start, k_start, masked)
            # first_k is nondecreasing across packed documents and sliding windows.
            assert first[q_start] <= first[q_end - 1]
            fully_in_band = (
                not masked
                and q_end - q_start == tile_m
                and k_end - k_start == tile_n
                and k_end - 1 <= q_start
                and first[q_end - 1] <= k_start
            )
            assert interior == fully_in_band, (filename, kernel, length, window, m, n)
            if interior:
                for q in (q_start, q_end - 1):
                    for k in (k_start, k_end - 1):
                        assert first[q] <= k <= q
    for m in range(m_blocks):
        q_start = m * tile_m
        q_end = min(q_start + tile_m, length)
        for n in range(n_blocks):
            k_start = n * tile_n
            k_end = min(k_start + tile_n, length)
            if any(first[q] < k_end and q >= k_start for q in (q_start, q_end - 1)):
                assert (m, n) in visited, (filename, kernel, length, window, m, n)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
