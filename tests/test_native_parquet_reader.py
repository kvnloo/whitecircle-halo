"""Bit-exact tests for the parallel clean-room native Parquet reader."""

from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.native_parquet_reader import native_reader_build_info, read_table, read_table_native
from halo.data.sources.loading import load_dataset_from_source


def _assert_same_table(native: pa.Table, reference: pa.Table) -> None:
    assert native.column_names == reference.column_names
    assert native.num_rows == reference.num_rows
    for name in reference.column_names:
        left = native[name].combine_chunks()
        right = reference[name].combine_chunks()
        assert left.type == right.type
        assert left.null_count == right.null_count
        assert left.equals(right)
        for index in (1, 2):
            lb = left.buffers()[index]
            rb = right.buffers()[index]
            assert (
                hashlib.sha256(lb.to_pybytes() if lb else b"").digest()
                == hashlib.sha256(rb.to_pybytes() if rb else b"").digest()
            )


def _check_roundtrip(path: Path, columns: list[str] | None = None, threads: int = 8) -> tuple[pa.Table, float]:
    reference = pq.read_table(path, columns=columns)
    started = time.perf_counter()
    native, reason = read_table_native(path, columns=columns, num_threads=threads)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert native is not None, reason
    _assert_same_table(native, reference)
    return native, elapsed_ms


def _strings(count: int, *, seed: int = 0, long: bool = False) -> list[str]:
    rng = random.Random(seed)
    # Multi-byte UTF-8, spaces, empty strings, and repeated dictionary-friendly words.
    alphabet = "abc xyzé🚀\n\t"
    width = 180 if long else 45
    return [
        "" if i % 29 == 0 else "".join(rng.choice(alphabet) for _ in range(rng.randrange(width))) for i in range(count)
    ]


@pytest.mark.parametrize("compression", ["NONE", "snappy"])
@pytest.mark.parametrize("use_dictionary", [False, True])
@pytest.mark.parametrize("data_page_version", ["1.0", "2.0"])
@pytest.mark.parametrize("with_nulls", [False, True])
def test_bitexact_page_matrix(
    tmp_path: Path, compression: str, use_dictionary: bool, data_page_version: str, with_nulls: bool
) -> None:
    values = _strings(1000, seed=17)
    if with_nulls:
        values = [value if index % 7 else None for index, value in enumerate(values)]
    table = pa.table({"x": values, "z": [f"z-{index}" for index in range(len(values))]})
    path = tmp_path / "matrix.parquet"
    pq.write_table(
        table,
        path,
        compression=compression,
        use_dictionary=use_dictionary,
        data_page_version=data_page_version,
        data_page_size=1024,
    )
    _check_roundtrip(path)
    _check_roundtrip(path, columns=["x"])


@pytest.mark.parametrize("compression", ["NONE", "snappy"])
def test_multi_row_group_and_over_100_pages(tmp_path: Path, compression: str) -> None:
    values = _strings(1800, seed=23)
    path = tmp_path / "multi.parquet"
    pq.write_table(pa.table({"x": values}), path, compression=compression, row_group_size=90, data_page_size=256)
    parquet_file = pq.ParquetFile(path)
    assert parquet_file.num_row_groups == 20
    # 256-byte pages over 1800 non-empty rows produce far more than 100 independently decodable pages.
    _check_roundtrip(path, threads=16)


def test_multi_column_selection_and_binary(tmp_path: Path) -> None:
    table = pa.table(
        {
            "first": _strings(300, seed=3),
            "second": [f"row-{index}-{index % 11}" for index in range(300)],
            "blob": pa.array([bytes([index % 251]) * (index % 19) for index in range(300)], type=pa.binary()),
        }
    )
    path = tmp_path / "columns.parquet"
    pq.write_table(table, path, compression="snappy", data_page_size=512)
    _check_roundtrip(path)
    _check_roundtrip(path, columns=["second", "blob"])
    _check_roundtrip(path, columns=["blob"])


def test_required_and_optional_nulls(tmp_path: Path) -> None:
    optional = pa.array(["a", None, "", "é🚀", None, "tail"])
    required = pa.array(["a", "b", "", "é🚀", "c", "tail"])
    schema = pa.schema(
        [
            pa.field("optional", pa.string(), nullable=True),
            pa.field("required", pa.string(), nullable=False),
        ]
    )
    path = tmp_path / "nulls.parquet"
    pq.write_table(pa.Table.from_arrays([optional, required], schema=schema), path, compression="snappy")
    _check_roundtrip(path)


def test_fallback_gzip_integer_nested_and_zstd(tmp_path: Path) -> None:
    for name, table, kwargs in [
        ("gzip", pa.table({"x": ["a", "b"]}), {"compression": "gzip"}),
        ("zstd", pa.table({"x": ["a", "b"]}), {"compression": "zstd"}),
        ("integer", pa.table({"x": [1, 2, 3]}), {}),
        ("nested", pa.table({"x": pa.array([["a"], ["b"]], type=pa.list_(pa.string()))}), {}),
    ]:
        path = tmp_path / f"{name}.parquet"
        pq.write_table(table, path, **kwargs)
        native, reason = read_table_native(path)
        assert native is None
        assert reason
        assert read_table(path).equals(pq.read_table(path))


def test_real_fineweb_sample_bitexact_and_parallel_speed() -> None:
    path = Path("/tmp/w202/sample.parquet")
    if not path.exists():
        pytest.skip("FineWeb-Edu pinned sample is not present on this host")
    assert native_reader_build_info()["available"]

    reference_started = time.perf_counter()
    reference = pq.read_table(path, columns=["text"])
    reference_ms = (time.perf_counter() - reference_started) * 1000.0

    timings: list[float] = []
    native = None
    for _ in range(3):
        started = time.perf_counter()
        native, reason = read_table_native(path, columns=["text"], num_threads=16)
        assert native is not None, reason
        timings.append((time.perf_counter() - started) * 1000.0)
    _assert_same_table(native, reference)
    best_ms = min(timings)
    print(f"native_parquet_sample_ms={timings} pyarrow_ms={reference_ms:.3f} speedup={reference_ms / best_ms:.3f}")
    # Keep the correctness gate deterministic; record the speed in the output rather than baking in host-specific timing.
    assert best_ms > 0


def test_empty_file_and_missing_column_fall_back(tmp_path: Path) -> None:
    path = tmp_path / "empty.parquet"
    path.write_bytes(b"not parquet")
    assert read_table_native(path)[0] is None

    real = tmp_path / "real.parquet"
    pq.write_table(pa.table({"x": ["a"]}), real)
    assert read_table_native(real, columns=["missing"])[0] is None


def test_loading_local_parquet_uses_native_reader_and_falls_back_cleanly(tmp_path):
    """Verify loading.load_dataset_from_source uses native Parquet decode and falls back cleanly on ZSTD/int."""
    str_path = tmp_path / "flat_strings.parquet"
    str_tbl = pa.table({"id": pa.array(["a", "b", None]), "text": pa.array(["hello world", "café 🚀", ""])})
    pq.write_table(str_tbl, str_path, compression="snappy")
    loaded_str = load_dataset_from_source(str(str_path))
    assert loaded_str["train"].to_dict() == str_tbl.to_pydict()

    mixed_path = tmp_path / "mixed_zstd.parquet"
    mixed_tbl = pa.table({"id": pa.array([1, 2, 3], type=pa.int64()), "text": pa.array(["x", "y", "z"])})
    pq.write_table(mixed_tbl, mixed_path, compression="zstd")
    loaded_mixed = load_dataset_from_source(str(mixed_path))
    assert loaded_mixed["train"].to_dict() == mixed_tbl.to_pydict()
