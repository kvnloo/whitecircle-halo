"""Offline index proofs for the SM120 dK/dV key-first grid and mask-free interior."""

import ast
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[3] / "halo/models/attention/sm120_warpspec_factored_dkdv.py"
_TREE = ast.parse(_SOURCE.read_text())
_KERNEL = next(
    method
    for node in ast.walk(_TREE)
    if isinstance(node, ast.ClassDef) and node.name == "Sm120WarpSpecFactoredBwdDkDv"
    for method in node.body
    if isinstance(method, ast.FunctionDef) and method.name == "kernel"
)
_CALL = next(
    method
    for node in ast.walk(_TREE)
    if isinstance(node, ast.ClassDef) and node.name == "Sm120WarpSpecFactoredBwdDkDv"
    for method in node.body
    if isinstance(method, ast.FunctionDef) and method.name == "__call__"
)


def _expr(name: str, *, scope=None):
    matches = [
        node.value
        for node in ast.walk(_KERNEL if scope is None else scope)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    return compile(ast.Expression(matches[0]), str(_SOURCE), "eval")


_INTERIOR = _expr("interior")
_EDGE_OK = _expr("ok")
_BIAS_ALL = _expr("bias_all")
_GRID_DIM = _expr("grid_dim", scope=_CALL)
_BH_KV = _expr("bh_kv")
_N_BLOCK = _expr("n_block")


def _bounds(length: int, window: int | None, documents: bool):
    starts = [0, length // 3, 2 * length // 3] if documents else [0]
    first = []
    last = []
    for q in range(length):
        doc = max(start for start in starts if start <= q)
        end = next((start - 1 for start in starts if start > q), length - 1)
        first.append(max(doc, q - window + 1) if window is not None else doc)
        last.append(min(end, q + window - 1) if window is not None else end)
    return first, last


@pytest.mark.cpu
@pytest.mark.parametrize("length", [97, 1024, 2048, 4096, 8192, 16384])
@pytest.mark.parametrize("window", [None, 1024])
@pytest.mark.parametrize("documents", [False, True])
@pytest.mark.parametrize("valid_mask", [False, True])
@pytest.mark.parametrize("tile_n", [32, 64])
def test_tile_partition_exact(length: int, window: int | None, documents: bool, valid_mask: bool, tile_n: int):
    first, last = _bounds(length, window, documents)
    tile_m = 64
    num_blocks = (length + tile_n - 1) // tile_n
    num_q_blocks = (length + tile_m - 1) // tile_m
    # An interior tile is permitted only with no key validity mask. For masked
    # rows even a single padded or missing key must take the elementwise path.
    valid = [not valid_mask or (k < length - 7 and k % 97 != 11) for k in range(length)]
    visited = set()
    interior_count = 0
    for n in range(num_blocks):
        ks = n * tile_n
        k_end = min(ks + tile_n, length)
        m_min = ks // tile_m
        m_max = min((last[k_end - 1] + tile_m) // tile_m, num_q_blocks)
        for m in range(m_min, m_max):
            qs = m * tile_m
            q_end = min(qs + tile_m, length)
            assert (n, m) not in visited
            visited.add((n, m))
            interior = eval(
                _INTERIOR,
                {"const_expr": lambda x: x},
                {
                    "k_start": ks,
                    "q_start": qs,
                    "seq_len": length,
                    "sFirstK_wg": first[qs : qs + tile_m],
                    "self": type(
                        "Config",
                        (),
                        {"tile_n": tile_n, "tile_m": tile_m, "interior_fast": True, "has_valid_mask": valid_mask},
                    )(),
                },
            )
            if interior:
                interior_count += 1
                assert k_end == ks + tile_n and q_end == qs + tile_m
                assert all(valid[k] for k in range(ks, k_end))
                assert qs >= k_end - 1 and ks >= first[q_end - 1]
                # Monotone first_k establishes the whole rectangle from its
                # lower-left and upper-left corners, not a few sampled pairs.
                assert all(first[q] <= first[q_end - 1] for q in range(qs, q_end))
                extent = window if window is not None else 1024
                bias_all = eval(
                    _BIAS_ALL,
                    {},
                    {"q_start": qs, "k_start": ks, "extent": extent, "self": type("Config", (), {"tile_m": tile_m})()},
                )
                if bias_all:
                    assert q_end - 1 - ks < extent
            else:
                # Every boundary tile stays on the original per-element mask.
                for q in {qs, q_end - 1}:
                    for k in {ks, k_end - 1}:
                        want = valid[k] and first[q] <= k <= q
                        edge = eval(
                            _EDGE_OK, {}, {"k_valid": [int(valid[k])], "rk": 0, "kr": k, "qc": q, "fk": first[q]}
                        )
                        assert edge == want
    for n in range(num_blocks):
        ks = n * tile_n
        for m in range(num_q_blocks):
            qs = m * tile_m
            if any(
                valid[k] and max(qs, k) <= min(last[k], min(qs + tile_m, length) - 1)
                for k in range(ks, min(ks + tile_n, length))
            ):
                assert (n, m) in visited, (length, window, documents, n, m)
    if length >= 2048 and not valid_mask:
        assert interior_count > 0


@pytest.mark.cpu
@pytest.mark.parametrize("length", [97, 1024, 2048, 4096, 8192, 16384])
@pytest.mark.parametrize("tile_n", [32, 64])
@pytest.mark.parametrize("window_fits_extent", [False, True])
def test_key_first_grid_is_bijective_and_nonpersistent(length: int, window_fits_extent: bool, tile_n: int):
    n_blocks = (length + tile_n - 1) // tile_n
    for batch_size in (1, 2):
        num_heads = 8
        grid = eval(
            _GRID_DIM,
            {"const_expr": lambda x: x},
            {
                "num_kv_heads": num_heads,
                "batch_size": batch_size,
                "num_n_blocks": n_blocks,
                "self": type("Config", (), {"lpt": True})(),
            },
        )
        assert grid == (num_heads * batch_size, n_blocks, 1)
        jobs = []
        for block_y in range(grid[1]):
            for block_x in range(grid[0]):  # CUDA dispatches x before y.
                bh_kv = eval(_BH_KV, {}, {"block_x": block_x})
                n_block = eval(_N_BLOCK, {}, {"block_y": block_y})
                jobs.append((bh_kv // num_heads, bh_kv % num_heads, n_block))
        assert len(jobs) == batch_size * num_heads * n_blocks
        assert len(set(jobs)) == len(jobs)
        assert set(jobs) == {
            (batch, head, n) for batch in range(batch_size) for head in range(num_heads) for n in range(n_blocks)
        }
        expected = [
            (batch, head, n) for n in range(n_blocks) for batch in range(batch_size) for head in range(num_heads)
        ]
        assert jobs == expected  # The first wave of 188 CTAs starts with the earliest key columns.
    # Full-causal work decreases with key index; sliding-window work is flat until the tail.
    costs = []
    for n in range(n_blocks):
        ks = n * tile_n
        last_q = min(length - 1, min(length, ks + tile_n) - 1 + (1023 if window_fits_extent else length - 1))
        costs.append((last_q + 64) // 64 - ks // 64)
    assert costs == sorted(costs, reverse=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
