"""Offline index proofs for the SM120 dK/dV persistent schedule and mask-free interior."""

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


def _expr(name: str, *, occurrence: int = 0):
    matches = [
        node.value
        for node in ast.walk(_KERNEL)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    return compile(ast.Expression(matches[occurrence]), str(_SOURCE), "eval")


_INTERIOR = _expr("interior")
_EDGE_OK = _expr("ok")
_BIAS_ALL = _expr("bias_all")
_WORK_ID = _expr("work_id")
_N_BLOCK = _expr("n_block", occurrence=0)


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
def test_tile_partition_exact(
    length: int, window: int | None, documents: bool, valid_mask: bool, tile_n: int
):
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
            interior = (
                eval(
                    _INTERIOR,
                    {"const_expr": lambda x: x},
                    {
                        "k_start": ks,
                        "q_start": qs,
                        "seq_len": length,
                        "sFirstK_wg": first[qs : qs + tile_m],
                        "self": type("Config", (), {"tile_n": tile_n, "tile_m": tile_m, "interior_fast": True, "has_valid_mask": valid_mask})(),
                    },
                )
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
                bias_all = eval(_BIAS_ALL, {}, {"q_start": qs, "k_start": ks, "extent": extent, "self": type("Config", (), {"tile_m": tile_m})()})
                if bias_all:
                    assert q_end - 1 - ks < extent
            else:
                # Every boundary tile stays on the original per-element mask.
                for q in {qs, q_end - 1}:
                    for k in {ks, k_end - 1}:
                        want = valid[k] and first[q] <= k <= q
                        edge = eval(_EDGE_OK, {}, {"k_valid": [int(valid[k])], "rk": 0, "kr": k, "qc": q, "fk": first[q]})
                        assert edge == want
    for n in range(num_blocks):
        ks = n * tile_n
        for m in range(num_q_blocks):
            qs = m * tile_m
            if any(valid[k] and max(qs, k) <= min(last[k], min(qs + tile_m, length) - 1) for k in range(ks, min(ks + tile_n, length))):
                assert (n, m) in visited, (length, window, documents, n, m)
    if length >= 2048 and not valid_mask:
        assert interior_count > 0


@pytest.mark.cpu
@pytest.mark.parametrize("length", [97, 1024, 2048, 4096, 8192, 16384])
@pytest.mark.parametrize("tile_n", [32, 64])
@pytest.mark.parametrize("window_fits_extent", [False, True])
def test_persistent_188_ctas_visit_each_job_once(length: int, window_fits_extent: bool, tile_n: int):
    n_blocks = (length + tile_n - 1) // tile_n
    num_jobs = n_blocks * 8
    jobs = set()
    for pid in range(188):
        for wave in range((num_jobs + 187) // 188):
            work = eval(_WORK_ID, {}, {"n_local": pid, "wave": wave})
            if work < num_jobs:
                n_block = eval(
                    _N_BLOCK,
                    {"const_expr": lambda x: x},
                    {"num_n_blocks": n_blocks, "n_index": work % n_blocks, "self": type("Config", (), {"window_fits_extent": window_fits_extent})()},
                )
                job = (work // n_blocks, n_block)
                assert job not in jobs
                jobs.add(job)
    assert jobs == {(head, n) for head in range(8) for n in range(n_blocks)}
    ordered = [eval(_N_BLOCK, {"const_expr": lambda x: x}, {"num_n_blocks": n_blocks, "n_index": i, "self": type("Config", (), {"window_fits_extent": window_fits_extent})()}) for i in range(n_blocks)]
    assert ordered == list(range(n_blocks))
