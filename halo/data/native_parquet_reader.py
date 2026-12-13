"""Parallel header-free C11 Parquet string-column reader with transparent PyArrow fallback."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from halo.data.native_data_lib import (
    is_native_data_lib_loaded,
    load_native_data_lib,
    load_native_parquet_lib,
    native_data_lib_enabled,
    native_parquet_lib_info,
)
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent
_C_SOURCE_PATHS: tuple[Path, ...] = (
    _DATA_DIR / "native_parquet_thrift.c",
    _DATA_DIR / "native_parquet_snappy.c",
    _DATA_DIR / "native_parquet_decode.c",
)
_C_HEADER_PATH = _DATA_DIR / "native_parquet_internal.h"
_C_SOURCE_PATH = _C_SOURCE_PATHS[2]
_compile_lock = threading.Lock()
_compile_attempted = False
_native_lib: ctypes.CDLL | None = None
_compile_error: str | None = None
_compile_seconds = 0.0
_compile_path: str | None = None
_pending_proc: subprocess.Popen[str] | None = None
_pending_tmp_so: Path | None = None
_pending_so_path: Path | None = None
_pending_started = 0.0


class _NativeResultOwner:
    """Owns the C11 result allocation until every zero-copy Arrow buffer is released."""

    __slots__ = ("_ptr", "_free_fn")

    def __init__(self, ptr: int, free_fn: Any) -> None:
        self._ptr = ptr
        self._free_fn = free_fn

    def __del__(self, _c_void_p: Any = ctypes.c_void_p, _suppress: Any = contextlib.suppress) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            with _suppress(Exception):
                self._free_fn(_c_void_p(ptr))


_atexit_registered = False


def _reap_proc(proc: subprocess.Popen[str] | None, tmp_so: Path | None) -> None:
    """Terminate, reap, and clean up a timed-out or abandoned compiler subprocess."""
    if proc is not None:
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()
    if tmp_so is not None:
        tmp_so.unlink(missing_ok=True)


def cancel_compile_async() -> None:
    """Terminate and reap any pending background compiler subprocess and unlink its temp output."""
    global _pending_proc, _pending_tmp_so, _pending_so_path
    with _compile_lock:
        proc = _pending_proc
        tmp_so = _pending_tmp_so
        _pending_proc = None
        _pending_tmp_so = None
        _pending_so_path = None
    _reap_proc(proc, tmp_so)


def _cache_dir() -> Path:
    directory = Path(tempfile.gettempdir()) / "halo_native_parquet_cache"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    except OSError:
        return Path(tempfile.gettempdir())


def _detect_compiler() -> str | None:
    candidates = ("clang", "gcc", "cc") if platform.system() == "Darwin" else ("gcc", "cc", "clang")
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


def _standalone_digest(compiler: str) -> str | None:
    paths = (_C_HEADER_PATH, *_C_SOURCE_PATHS)
    if not all(p.is_file() for p in paths):
        return None
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
    arch = platform.machine().lower()
    sys_name = platform.system().lower()
    h.update(f"|c11-v3|{compiler}|{sys_name}|{arch}".encode())
    return h.hexdigest()[:20]


def _compile_c11(compiler: str, arch_flags: list[str], cache: Path, _digest: str, so_path: Path) -> str | None:
    build_tag = f"{_digest}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_so = cache / f".native_parquet_reader_{build_tag}.so"
    try:
        cmd = [
            compiler,
            "-O1",
            "-pipe",
            "-std=c11",
            "-shared",
            "-fPIC",
            "-I",
            str(_DATA_DIR),
            *arch_flags,
            *(str(p) for p in _C_SOURCE_PATHS),
            "-o",
            str(tmp_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0 or not tmp_so.is_file():
            return (proc.stderr or proc.stdout or "compiler failed")[-2000:]
        os.replace(tmp_so, so_path)
        return None
    except Exception as exc:
        return str(exc)
    finally:
        tmp_so.unlink(missing_ok=True)


def start_compile_async() -> None:
    """Spawn the C11 compiler subprocess immediately (outside Python's GIL) before tokenizer loading."""
    global _pending_proc, _pending_tmp_so, _pending_so_path, _pending_started, _atexit_registered
    if _native_lib is not None:
        return
    with _compile_lock:
        if _compile_attempted or _pending_proc is not None:
            return
        compiler = _detect_compiler()
        if compiler is None:
            return
        digest = _standalone_digest(compiler)
        if digest is None:
            return
        try:
            cache = _cache_dir()
            so_path = cache / f"native_parquet_reader_{digest}.so"
            if so_path.exists():
                return
            build_tag = f"{digest}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            tmp_so = cache / f".native_parquet_reader_{build_tag}.so"
            cmd = [
                compiler,
                "-O1",
                "-pipe",
                "-std=c11",
                "-shared",
                "-fPIC",
                "-I",
                str(_DATA_DIR),
                *(str(p) for p in _C_SOURCE_PATHS),
                "-o",
                str(tmp_so),
            ]
            _pending_started = time.perf_counter()
            _pending_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            _pending_tmp_so = tmp_so
            _pending_so_path = so_path
            if not _atexit_registered:
                atexit.register(cancel_compile_async)
                _atexit_registered = True
        except OSError:
            pass


def _compile_native() -> ctypes.CDLL | None:
    global _compile_attempted, _native_lib, _compile_error, _compile_seconds, _compile_path
    global _pending_proc, _pending_tmp_so, _pending_so_path
    with _compile_lock:
        if _compile_attempted:
            return _native_lib
        if native_data_lib_enabled():
            unified = load_native_parquet_lib()
            if unified is not None:
                _compile_attempted = True
                _native_lib = unified
                info = native_parquet_lib_info()
                _compile_seconds = float(info["compile_seconds"])
                _compile_path = info["cache_path"]
                return unified
        _compile_attempted = True
        proc: subprocess.Popen[str] | None = None
        tmp_so: Path | None = None
        try:
            if _pending_proc is not None:
                proc = _pending_proc
                tmp_so = _pending_tmp_so
                so_path = _pending_so_path
                _pending_proc = None
                _pending_tmp_so = None
                _pending_so_path = None
                try:
                    _, stderr = proc.communicate(timeout=30)
                except subprocess.TimeoutExpired as exc:
                    _reap_proc(proc, tmp_so)
                    _compile_error = f"compiler timed out: {exc}"
                    return None
                _compile_seconds = time.perf_counter() - _pending_started
                if proc.returncode != 0 or tmp_so is None or so_path is None or not tmp_so.is_file():
                    _compile_error = (stderr or "compiler failed")[-2000:]
                    _reap_proc(proc, tmp_so)
                    return None
                os.replace(tmp_so, so_path)
                tmp_so = None
                proc = None
            else:
                compiler = _detect_compiler()
                digest = _standalone_digest(compiler) if compiler is not None else None
                if compiler is None or digest is None:
                    _compile_error = "no C compiler or native_parquet_decode.c missing"
                    return None
                cache = _cache_dir()
                so_path = cache / f"native_parquet_reader_{digest}.so"
                if not so_path.exists():
                    started = time.perf_counter()
                    err = _compile_c11(compiler, [], cache, digest, so_path)
                    _compile_seconds = time.perf_counter() - started
                    if err is not None or not so_path.exists():
                        _compile_error = err or "compiler failed"
                        return None
            lib = ctypes.CDLL(str(so_path))
            _configure_signatures(lib)
            _native_lib = lib
            _compile_path = str(so_path)
            return lib
        except Exception as exc:
            _reap_proc(proc, tmp_so)
            _compile_error = str(exc)
            return None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_i64p = ctypes.POINTER(c_i64)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    lib.halo_np_open_plan.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.halo_np_open_plan.restype = c_vp
    lib.halo_np_free.argtypes = [c_vp]
    lib.halo_np_free.restype = None
    lib.halo_np_num_dict_tasks.argtypes = [c_vp]
    lib.halo_np_num_dict_tasks.restype = c_i64
    lib.halo_np_num_page_tasks.argtypes = [c_vp]
    lib.halo_np_num_page_tasks.restype = c_i64
    lib.halo_np_num_plain_tasks.argtypes = [c_vp]
    lib.halo_np_num_plain_tasks.restype = c_i64
    lib.halo_np_num_dict_page_tasks.argtypes = [c_vp]
    lib.halo_np_num_dict_page_tasks.restype = c_i64
    lib.halo_np_page_needs_dict.argtypes = [c_vp, c_i64]
    lib.halo_np_page_needs_dict.restype = c_i32
    lib.halo_np_alloc_page_slab.argtypes = [c_vp]
    lib.halo_np_alloc_page_slab.restype = c_i32
    lib.halo_np_run_dict_range.argtypes = [c_vp, c_i64, c_i64]
    lib.halo_np_run_dict_range.restype = c_i32
    lib.halo_np_run_page_range.argtypes = [c_vp, c_i64, c_i64]
    lib.halo_np_run_page_range.restype = c_i32
    lib.halo_np_run_plain_range.argtypes = [c_vp, c_i64, c_i64, c_i32]
    lib.halo_np_run_plain_range.restype = c_i32
    lib.halo_np_run_dict_page_range.argtypes = [c_vp, c_i64, c_i64, c_i32]
    lib.halo_np_run_dict_page_range.restype = c_i32
    lib.halo_np_alloc_output.argtypes = [c_vp]
    lib.halo_np_alloc_output.restype = c_i32
    lib.halo_np_run_fill_range.argtypes = [c_vp, c_i64, c_i64]
    lib.halo_np_run_fill_range.restype = None
    lib.halo_np_finalize.argtypes = [c_vp]
    lib.halo_np_finalize.restype = None
    lib.halo_np_finalize_chunks.argtypes = [c_vp]
    lib.halo_np_finalize_chunks.restype = c_i32
    lib.halo_np_status.argtypes = [c_vp]
    lib.halo_np_status.restype = c_i32
    lib.halo_np_error.argtypes = [c_vp]
    lib.halo_np_error.restype = ctypes.c_char_p
    lib.halo_np_num_rows.argtypes = [c_vp]
    lib.halo_np_num_rows.restype = c_i64
    lib.halo_np_num_columns.argtypes = [c_vp]
    lib.halo_np_num_columns.restype = c_i64
    lib.halo_np_column_name.argtypes = [c_vp, c_i64]
    lib.halo_np_column_name.restype = ctypes.c_char_p
    for name in ("column_utf8", "column_has_validity", "column_large_offsets"):
        fn = getattr(lib, f"halo_np_{name}")
        fn.argtypes = [c_vp, c_i64]
        fn.restype = c_i32
    for name in (
        "column_null_count",
        "column_values_size",
        "column_offsets_size",
        "column_validity_size",
        "column_num_chunks",
    ):
        fn = getattr(lib, f"halo_np_{name}")
        fn.argtypes = [c_vp, c_i64]
        fn.restype = c_i64
    for name in ("column_values_ptr", "column_offsets_ptr", "column_validity_ptr"):
        fn = getattr(lib, f"halo_np_{name}")
        fn.argtypes = [c_vp, c_i64]
        fn.restype = ctypes.c_uint64
    lib.halo_np_column_chunk_info.argtypes = [
        c_vp,
        c_i64,
        c_i64,
        c_i64p,
        c_i64p,
        c_u64p,
        c_i64p,
        c_u64p,
        c_i64p,
        c_u64p,
        c_i64p,
    ]
    lib.halo_np_column_chunk_info.restype = c_i32


def native_reader_build_info() -> dict[str, Any]:
    """Return compiler/cache metadata for diagnostics."""
    _compile_native()
    return {
        "available": _native_lib is not None,
        "error": _compile_error,
        "compile_seconds": _compile_seconds,
        "cache_path": _compile_path,
    }


def _buffer(ptr: int, size: int, owner: _NativeResultOwner) -> pa.Buffer:
    if size == 0 or ptr == 0:
        return pa.py_buffer(b"")
    return pa.foreign_buffer(ptr, size, owner)


def _split_ranges(total: int, workers: int) -> list[tuple[int, int]]:
    if total <= 0:
        return []
    w = max(1, min(workers, total))
    return [(total * t // w, total * (t + 1) // w) for t in range(w) if (total * t // w) < (total * (t + 1) // w)]


def read_table_native(
    path: str | os.PathLike[str],
    columns: list[str] | tuple[str, ...] | None = None,
    num_threads: int | None = None,
    *,
    zero_copy_chunks: bool = False,
) -> tuple[pa.Table | None, str | None]:
    """Read flat BYTE_ARRAY columns into Arrow arrays, or return ``(None, reason)``.

    The native fast path supports flat optional/required BYTE_ARRAY columns encoded as
    PLAIN or RLE/PLAIN dictionary pages, uncompressed or Snappy-compressed, in data-page
    format v1 or v2. Every other layout deliberately declines so callers can use PyArrow.
    """
    lib = _compile_native()
    if lib is None:
        return None, _compile_error or "native reader unavailable"
    csv = "" if columns is None else ",".join(columns)
    threads = max(1, int(num_threads or min(16, available_cpu_count())))
    ptr = lib.halo_np_open_plan(os.fspath(path).encode(), csv.encode())
    if not ptr:
        return None, "native reader allocation failed"
    if lib.halo_np_status(ptr) != 0:
        raw_error = lib.halo_np_error(ptr)
        reason = raw_error.decode(errors="replace") if raw_error else "unsupported parquet layout"
        lib.halo_np_free(ptr)
        return None, reason

    zc_flag = 1 if zero_copy_chunks else 0
    try:
        if lib.halo_np_alloc_page_slab(ptr) != 0:
            raw_error = lib.halo_np_error(ptr)
            reason = raw_error.decode(errors="replace") if raw_error else "page slab allocation failed"
            lib.halo_np_free(ptr)
            return None, reason

        n_dict = int(lib.halo_np_num_dict_tasks(ptr))
        n_plain = int(lib.halo_np_num_plain_tasks(ptr))
        n_dict_page = int(lib.halo_np_num_dict_page_tasks(ptr))
        n_pages = int(lib.halo_np_num_page_tasks(ptr))
        decode_threads = (
            min(threads, max(4, threads - 6))
            if (
                not zero_copy_chunks and threads >= 8 and native_data_lib_enabled() and not is_native_data_lib_loaded()
            )
            else threads
        )
        pool_size = min(decode_threads, max(1, max(n_dict, n_pages)))

        if pool_size <= 1:
            if n_dict > 0 and lib.halo_np_run_dict_range(ptr, 0, n_dict) != 0:
                lib.halo_np_free(ptr)
                return None, "dictionary decode failed"
            if n_plain > 0 and lib.halo_np_run_plain_range(ptr, 0, n_plain, zc_flag) != 0:
                lib.halo_np_free(ptr)
                if zero_copy_chunks:
                    return read_table_native(path, columns=columns, num_threads=num_threads, zero_copy_chunks=False)
                return None, "page decode failed"
            if n_dict_page > 0 and lib.halo_np_run_dict_page_range(ptr, 0, n_dict_page, zc_flag) != 0:
                lib.halo_np_free(ptr)
                if zero_copy_chunks:
                    return read_table_native(path, columns=columns, num_threads=num_threads, zero_copy_chunks=False)
                return None, "page decode failed"
        else:
            with ThreadPoolExecutor(max_workers=pool_size) as pool:
                d_futs = [
                    pool.submit(lib.halo_np_run_dict_range, ptr, a, b) for a, b in _split_ranges(n_dict, pool_size)
                ]
                plain_futs = [
                    pool.submit(lib.halo_np_run_plain_range, ptr, a, b, zc_flag)
                    for a, b in _split_ranges(n_plain, min(n_plain, pool_size * 4))
                ]
                if any(f.result() != 0 for f in d_futs):
                    lib.halo_np_free(ptr)
                    return None, "dictionary decode failed"
                dp_futs = [
                    pool.submit(lib.halo_np_run_dict_page_range, ptr, a, b, zc_flag)
                    for a, b in _split_ranges(n_dict_page, min(n_dict_page, pool_size * 4))
                ]
                if any(f.result() != 0 for f in plain_futs) or any(f.result() != 0 for f in dp_futs):
                    lib.halo_np_free(ptr)
                    if zero_copy_chunks:
                        return read_table_native(
                            path, columns=columns, num_threads=num_threads, zero_copy_chunks=False
                        )
                    return None, "page decode failed"

        if zero_copy_chunks:
            if lib.halo_np_finalize_chunks(ptr) != 0:
                lib.halo_np_free(ptr)
                return read_table_native(path, columns=columns, num_threads=num_threads, zero_copy_chunks=False)
        else:
            if lib.halo_np_alloc_output(ptr) != 0:
                raw_error = lib.halo_np_error(ptr)
                reason = raw_error.decode(errors="replace") if raw_error else "output allocation failed"
                lib.halo_np_free(ptr)
                return None, reason
            if n_pages > 0:
                if pool_size <= 1:
                    lib.halo_np_run_fill_range(ptr, 0, n_pages)
                else:
                    f_ranges = _split_ranges(n_pages, min(n_pages, pool_size * 2))
                    with ThreadPoolExecutor(max_workers=pool_size) as pool:
                        list(pool.map(lambda r: lib.halo_np_run_fill_range(ptr, r[0], r[1]), f_ranges))
            lib.halo_np_finalize(ptr)
    except Exception as exc:
        lib.halo_np_free(ptr)
        return None, f"native parquet decode failed: {exc}"

    owner = _NativeResultOwner(ptr, lib.halo_np_free)
    rows = int(lib.halo_np_num_rows(ptr))
    names: list[str] = []
    try:
        if zero_copy_chunks:
            columns_out: list[pa.ChunkedArray] = []
            c_rows = ctypes.c_int64(0)
            c_nulls = ctypes.c_int64(0)
            c_vp = ctypes.c_uint64(0)
            c_vsz = ctypes.c_int64(0)
            c_op = ctypes.c_uint64(0)
            c_osz = ctypes.c_int64(0)
            c_bp = ctypes.c_uint64(0)
            c_bsz = ctypes.c_int64(0)
            by_rows = ctypes.byref(c_rows)
            by_nulls = ctypes.byref(c_nulls)
            by_vp = ctypes.byref(c_vp)
            by_vsz = ctypes.byref(c_vsz)
            by_op = ctypes.byref(c_op)
            by_osz = ctypes.byref(c_osz)
            by_bp = ctypes.byref(c_bp)
            by_bsz = ctypes.byref(c_bsz)
            for index in range(int(lib.halo_np_num_columns(ptr))):
                raw_name = lib.halo_np_column_name(ptr, index)
                name = raw_name.decode() if raw_name else ""
                utf8 = bool(lib.halo_np_column_utf8(ptr, index))
                dtype = pa.string() if utf8 else pa.binary()
                n_chunks = int(lib.halo_np_column_num_chunks(ptr, index))
                chunks: list[pa.Array] = []
                for ci in range(n_chunks):
                    rc = int(
                        lib.halo_np_column_chunk_info(
                            ptr, index, ci, by_rows, by_nulls, by_vp, by_vsz, by_op, by_osz, by_bp, by_bsz
                        )
                    )
                    if rc != 0:
                        raise RuntimeError("column_chunk_info failed")
                    cr = int(c_rows.value)
                    if cr <= 0:
                        continue
                    cnulls = int(c_nulls.value)
                    values = _buffer(int(c_vp.value), int(c_vsz.value), owner)
                    offsets = _buffer(int(c_op.value), int(c_osz.value), owner)
                    validity = _buffer(int(c_bp.value), int(c_bsz.value), owner) if int(c_bp.value) else None
                    chunks.append(pa.Array.from_buffers(dtype, cr, [validity, offsets, values], null_count=cnulls))
                columns_out.append(pa.chunked_array(chunks, type=dtype))
                names.append(name)
            return pa.table(dict(zip(names, columns_out, strict=True))), None

        arrays: list[pa.Array] = []
        for index in range(int(lib.halo_np_num_columns(ptr))):
            raw_name = lib.halo_np_column_name(ptr, index)
            name = raw_name.decode() if raw_name else ""
            utf8 = bool(lib.halo_np_column_utf8(ptr, index))
            large = bool(lib.halo_np_column_large_offsets(ptr, index))
            null_count = int(lib.halo_np_column_null_count(ptr, index))
            values_size = int(lib.halo_np_column_values_size(ptr, index))
            offsets_size = int(lib.halo_np_column_offsets_size(ptr, index))
            validity_size = int(lib.halo_np_column_validity_size(ptr, index))
            values = _buffer(int(lib.halo_np_column_values_ptr(ptr, index)), values_size, owner)
            offsets = _buffer(int(lib.halo_np_column_offsets_ptr(ptr, index)), offsets_size, owner)
            validity = None
            if lib.halo_np_column_has_validity(ptr, index):
                validity = _buffer(int(lib.halo_np_column_validity_ptr(ptr, index)), validity_size, owner)
            if utf8:
                dtype = pa.large_string() if large else pa.string()
            else:
                dtype = pa.large_binary() if large else pa.binary()
            arrays.append(pa.Array.from_buffers(dtype, rows, [validity, offsets, values], null_count=null_count))
            names.append(name)
        if native_data_lib_enabled() and not is_native_data_lib_loaded():
            load_native_data_lib(init_unicode=True)
        return pa.Table.from_arrays(arrays, names=names), None
    except Exception as exc:
        return None, f"arrow assembly failed: {exc}"


def read_table(
    path: str | os.PathLike[str],
    columns: list[str] | tuple[str, ...] | None = None,
    num_threads: int | None = None,
    **kwargs: Any,
) -> pa.Table:
    """Read a Parquet table through the parallel native fast path, falling back to PyArrow."""
    table, reason = read_table_native(path, columns=columns, num_threads=num_threads)
    if table is not None:
        return table
    logger.debug("native parquet reader fallback for %s: %s", path, reason)
    return pq.read_table(path, columns=columns, **kwargs)
