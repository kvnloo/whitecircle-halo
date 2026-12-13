"""Bit-exact tests for the parallel clean-room native Parquet reader."""

from __future__ import annotations

import hashlib
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data import native_parquet_reader as npr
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


def test_multipage_snappy_parallel_bitexact(tmp_path: Path) -> None:
    rows = [f"document {i}: " + ("alpha beta gamma delta " * (1 + (i % 7))) for i in range(4000)]
    table = pa.table({"id": pa.array([f"doc-{i:06d}" for i in range(len(rows))]), "text": pa.array(rows)})
    path = tmp_path / "multipage_snappy.parquet"
    pq.write_table(table, path, compression="snappy", use_dictionary=False, data_page_size=4096)
    assert native_reader_build_info()["available"]

    reference = pq.read_table(path, columns=["text"])
    native, reason = read_table_native(path, columns=["text"], num_threads=16)
    assert native is not None, reason
    _assert_same_table(native, reference)


def test_multipage_non_byte_aligned_nulls_parallel_race_free(tmp_path: Path) -> None:
    """Verify parallel page fill + validity assembly has zero race at non-byte-aligned page boundaries."""
    rng = random.Random(2026)
    # Prime row count and tiny page size force dozens of non-byte-aligned page boundaries with dense nulls.
    n_rows = 4099
    for use_dict in (False, True):
        vals = [None if rng.random() < 0.37 else f"v{i % 23}_{rng.randint(0, 999)}" for i in range(n_rows)]
        table = pa.table({"text": pa.array(vals, type=pa.string())})
        path = tmp_path / f"unaligned_nulls_dict_{int(use_dict)}.parquet"
        pq.write_table(table, path, compression="snappy", use_dictionary=use_dict, data_page_size=256)
        reference = pq.read_table(path)
        for _ in range(8):
            native, reason = read_table_native(path, num_threads=16)
            assert native is not None, reason
            _assert_same_table(native, reference)


def test_page_row_count_mismatch_falls_back_cleanly(tmp_path: Path) -> None:
    """Verify mismatched page/row-group row counts decline cleanly before allocating output buffers."""
    path = tmp_path / "mismatch.parquet"
    # Long strings ensure compressed/uncompressed byte sizes are >> 31, so zigzag(31)=0x3E in footer is uniquely num_rows.
    table = pa.table({"x": pa.array([f"row-{i:04d}-" + ("a" * 40) for i in range(31)], type=pa.string())})
    pq.write_table(table, path, compression="none", use_dictionary=False, data_page_size=256)
    raw = bytearray(path.read_bytes())
    footer_len = int.from_bytes(raw[-8:-4], "little")
    footer_start = len(raw) - 8 - footer_len
    footer = bytearray(raw[footer_start : footer_start + footer_len])
    patched = 0
    for idx in range(1, len(footer)):
        if footer[idx] == 0x3E and footer[idx - 1] in (0x16, 0x26, 0x36):
            footer[idx] = 0x3C  # zigzag(30) while pages actually decode 31 rows (buffer-overrun guard!)
            patched += 1
    assert patched >= 2
    raw[footer_start : footer_start + footer_len] = footer
    bad_path = tmp_path / "mismatch_corrupt.parquet"
    bad_path.write_bytes(raw)
    native, reason = read_table_native(bad_path)
    assert native is None
    assert reason is not None and "mismatch" in reason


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


def test_native_parquet_cache_strictly_launch_local_and_reaps_abandoned(tmp_path, monkeypatch):
    """Build artifacts stay strictly in TMPDIR (ignoring HALO_DATA_ROOT) and abandoned compilers are reaped."""
    fake_data_root = tmp_path / "shared_data_root"
    fake_tmp = tmp_path / "isolated_tmp"
    fake_data_root.mkdir()
    fake_tmp.mkdir()
    monkeypatch.setenv("HALO_DATA_ROOT", str(fake_data_root))
    monkeypatch.setenv("TMPDIR", str(fake_tmp))
    monkeypatch.setattr("tempfile.tempdir", str(fake_tmp))

    cache = npr._cache_dir()
    assert str(cache).startswith(str(fake_tmp))
    assert not str(cache).startswith(str(fake_data_root))

    # Simulate an abandoned background compiler subprocess and verify cancel_compile_async kills, reaps, and unlinks.
    dummy_so = fake_tmp / ".abandoned.so"
    dummy_so.write_bytes(b"partial")
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    monkeypatch.setattr(npr, "_pending_proc", proc)
    monkeypatch.setattr(npr, "_pending_tmp_so", dummy_so)
    monkeypatch.setattr(npr, "_pending_so_path", fake_tmp / "final.so")
    npr.cancel_compile_async()
    assert proc.poll() is not None
    assert not dummy_so.exists()


def test_native_parquet_rejects_negative_and_oob_page_lengths(tmp_path):
    """Corrupted Thrift page headers with negative or out-of-bounds sizes fail cleanly without crashing."""
    pq_path = tmp_path / "valid.parquet"
    tbl = pa.table({"text": pa.array(["alpha", "beta", "gamma"], type=pa.string())})
    pq.write_table(tbl, pq_path, compression="snappy")
    raw = bytearray(pq_path.read_bytes())

    # Locate data page offset from Parquet footer metadata and corrupt the Thrift PageHeader compressed_page_size
    # (field 3 zigzag varint) to a negative/huge value; native reader must reject cleanly without crashing.
    pf = pq.ParquetFile(pq_path)
    data_off = pf.metadata.row_group(0).column(0).data_page_offset
    # Write a minimal Thrift Compact PageHeader with type=0 (field 1), uncompressed_size=-1 (field 2 = zigzag 1),
    # compressed_size=0x7FFFFFFF (field 3) at data_off in a copy.
    bad_path = tmp_path / "corrupt_page_hdr.parquet"
    corrupt = bytearray(raw)
    # Compact Thrift: field 1 i32=0 -> 0x15 0x00; field 2 i32=-1 -> 0x15 0x01; field 3 i32=-1 -> 0x15 0x01; stop -> 0x00
    hdr = bytes([0x15, 0x00, 0x15, 0x01, 0x15, 0x01, 0x00])
    corrupt[data_off : data_off + len(hdr)] = hdr
    bad_path.write_bytes(bytes(corrupt))

    out, reason = read_table_native(bad_path, columns=["text"])
    assert out is None
    assert reason is not None

    # Also test huge OOB positive compressed_page_size exceeding file size.
    oob_path = tmp_path / "oob_page_hdr.parquet"
    oob = bytearray(raw)
    # field 1 i32=0 (0x15, 0x00), field 2 i32=16 (zigzag 32 = 0x20), field 3 i32=0x3fffffff (zigzag 0x7ffffffe)
    oob_hdr = bytes([0x15, 0x00, 0x15, 0x20, 0x15, 0xFE, 0xFF, 0xFF, 0xFF, 0x07, 0x00])
    oob[data_off : data_off + len(oob_hdr)] = oob_hdr
    oob_path.write_bytes(bytes(oob))

    out2, reason2 = read_table_native(oob_path, columns=["text"])
    assert out2 is None
    assert reason2 is not None
    assert struct.unpack("<I", raw[-8:-4])[0] > 0


def test_native_parquet_rejects_rle_bitpacked_overflow_and_excess_groups(tmp_path):
    """Corrupted RLE bit-packed headers (zero, excess, or overflowing group counts) fail cleanly."""
    pq_path = tmp_path / "rle_valid.parquet"
    tbl = pa.table({"text": pa.array(["a", None, "b", "c"], type=pa.string())})
    pq.write_table(tbl, pq_path, compression="none", use_dictionary=False, data_page_version="1.0")
    raw = bytearray(pq_path.read_bytes())

    # Locate the PLAIN string data payload ("a", "b", "c" length-prefixed) to find the preceding RLE def-level block.
    plain_marker = struct.pack("<I", 1) + b"a" + struct.pack("<I", 1) + b"b" + struct.pack("<I", 1) + b"c"
    plain_pos = raw.find(plain_marker)
    assert plain_pos > 16
    # In Parquet v1 DataPage, definition levels are stored as [u32 byte_len][rle_bytes...] right before PLAIN values.
    rle_len_pos = next(
        pos
        for pos in range(plain_pos - 12, plain_pos - 4)
        if struct.unpack_from("<I", raw, pos)[0] == (plain_pos - pos - 4)
    )
    rle_start = rle_len_pos + 4
    rle_len = plain_pos - rle_start
    assert rle_len >= 2

    # 1. Excess bit-packed groups (2 groups = 16 values for 4 rows -> max_groups=1) and zero groups (header=0x01).
    for name, bad_hdr in (("zero_groups", b"\x01\x00"), ("excess_groups", b"\x05\xff")):
        corrupt = bytearray(raw)
        corrupt[rle_start : rle_start + len(bad_hdr)] = bad_hdr
        bad_file = tmp_path / f"{name}.parquet"
        bad_file.write_bytes(bytes(corrupt))
        out, reason = read_table_native(bad_file, columns=["text"])
        assert out is None, f"{name} should fail cleanly"
        assert reason is not None

    # 2. 64-bit overflow varint bit-packed group count (groups = 1 << 61 -> groups * 8 wraps to 0 on 64-bit).
    overflow_varint = bytes([0x81, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x04])
    if len(overflow_varint) <= rle_len:
        ovf_bytes = bytearray(raw)
        ovf_bytes[rle_start : rle_start + len(overflow_varint)] = overflow_varint
    else:
        # Build a slightly larger nullable table so the RLE block has room for a 10-byte varint header.
        big_path = tmp_path / "rle_big.parquet"
        big_tbl = pa.table({"text": pa.array(["x" if i % 2 == 0 else None for i in range(96)], type=pa.string())})
        pq.write_table(big_tbl, big_path, compression="none", use_dictionary=False, data_page_version="1.0")
        ovf_bytes = bytearray(big_path.read_bytes())
        marker = (struct.pack("<I", 1) + b"x") * 48
        mpos = ovf_bytes.find(marker)
        assert mpos > 20
        lpos = next(
            pos
            for pos in range(mpos - 40, mpos - 4)
            if struct.unpack_from("<I", ovf_bytes, pos)[0] == (mpos - pos - 4)
        )
        assert mpos - (lpos + 4) >= len(overflow_varint)
        ovf_bytes[lpos + 4 : lpos + 4 + len(overflow_varint)] = overflow_varint
    ovf_file = tmp_path / "overflow_groups.parquet"
    ovf_file.write_bytes(bytes(ovf_bytes))
    out_ovf, reason_ovf = read_table_native(ovf_file, columns=["text"])
    assert out_ovf is None
    assert reason_ovf is not None


def test_native_parquet_zero_copy_chunks_parity(tmp_path):
    """zero_copy_chunks=True matches PyArrow across PLAIN, RLE_DICTIONARY, nulls, empty strings, and 0-row files."""
    # 1. Non-empty tables with nulls, empty strings, UTF-8, repeated dict values, and >1 KB strings.
    values = [
        None if i % 17 == 0 else ("" if i % 13 == 0 else (f"row-{i % 19}-café-🚀" * ((i % 5) + 1))) for i in range(513)
    ]
    tbl = pa.table({"text": pa.array(values, type=pa.string())})

    for compression in ("none", "snappy"):
        for use_dictionary in (False, True):
            pq_path = tmp_path / f"zc_{compression}_{'dict' if use_dictionary else 'plain'}.parquet"
            pq.write_table(
                tbl,
                pq_path,
                compression=compression,
                use_dictionary=use_dictionary,
                data_page_version="1.0",
                row_group_size=200,
            )
            expected = pq.read_table(pq_path, columns=["text"])
            out, reason = read_table_native(pq_path, columns=["text"], num_threads=4, zero_copy_chunks=True)
            assert reason is None, f"unexpected fallback reason: {reason}"
            assert out is not None
            assert out.schema == expected.schema
            assert out.column("text").to_pylist() == expected.column("text").to_pylist()

    # 2. 0-row Parquet table.
    empty_path = tmp_path / "zc_empty.parquet"
    empty_tbl = pa.table({"text": pa.array([], type=pa.string())})
    pq.write_table(empty_tbl, empty_path, compression="snappy", use_dictionary=True)
    out_empty, reason_empty = read_table_native(empty_path, columns=["text"], num_threads=2, zero_copy_chunks=True)
    assert reason_empty is None
    assert out_empty is not None
    assert out_empty.num_rows == 0
    assert out_empty.column("text").to_pylist() == []


def test_parallel_decode_failure_joins_workers_before_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a failing dictionary decode must not free the read context or re-enter the reader while the
    executor's plain/dict-page C workers are still in flight (use-after-free); the failure must surface cleanly."""
    rows = _strings(3000, seed=7)
    table = pa.table({"text": pa.array(rows)})
    path = tmp_path / "dict_parallel.parquet"
    pq.write_table(table, path, compression="snappy", use_dictionary=True, data_page_size=4096)
    assert native_reader_build_info()["available"]
    lib = npr._compile_native()
    assert lib is not None

    def failing_dict_range(ptr, a, b):  # noqa: ANN001, ANN202 - mimics the ctypes signature
        return 1

    monkeypatch.setattr(lib, "halo_np_run_dict_range", failing_dict_range)
    for zero_copy in (False, True):
        native, reason = read_table_native(path, num_threads=16, zero_copy_chunks=zero_copy)
        assert native is None
        assert reason is not None and "dictionary decode failed" in reason
    monkeypatch.undo()
    # The module stays usable after the failure path: a clean read of the same file still succeeds.
    native, reason = read_table_native(path, num_threads=16)
    assert native is not None, reason
    _assert_same_table(native, pq.read_table(path))
