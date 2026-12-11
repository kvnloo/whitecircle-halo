"""Parallel clean-room Parquet string-column reader with transparent PyArrow fallback."""

from __future__ import annotations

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
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from halo.env import HALO_DATA_ROOT
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_CPP_SOURCE_PATH = Path(__file__).with_suffix(".cpp")
_compile_lock = threading.Lock()
_compile_attempted = False
_native_lib: ctypes.CDLL | None = None
_compile_error: str | None = None
_compile_seconds = 0.0
_compile_path: str | None = None


class _NativeResultOwner:
    """Owns the C++ result allocation until every zero-copy Arrow buffer is released."""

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


def _cache_dir() -> Path:
    for directory in (
        Path(HALO_DATA_ROOT) / "native_parquet_cache",
        Path(tempfile.gettempdir()) / "halo_native_parquet_cache",
    ):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            return directory
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def _detect_compiler() -> str | None:
    candidates = ("clang++", "g++", "c++") if platform.system() == "Darwin" else ("g++", "clang++", "c++")
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


_READER_TU_SPECS: tuple[tuple[int, str], ...] = (
    (1, "-O1"),
    (2, "-O2"),
)


def _compile_parquet_parallel(
    compiler: str,
    arch_flags: list[str],
    cache: Path,
    digest: str,
    so_path: Path,
) -> str | None:
    """Compile the 2 balanced Parquet reader translation units concurrently and link once."""
    build_tag = f"{digest}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    obj_paths: list[Path] = []
    procs: list[tuple[Path, subprocess.Popen[str]]] = []
    tmp_so = cache / f".native_parquet_reader_{build_tag}.so"
    try:
        base = ["-pipe", "-std=c++20", "-c", "-fPIC", "-pthread", "-fno-exceptions", "-fno-rtti", *arch_flags]
        for tu_id, opt_flag in _READER_TU_SPECS:
            obj = cache / f".native_parquet_tu{tu_id}_{build_tag}.o"
            obj_paths.append(obj)
            cmd = [compiler, opt_flag, *base, f"-DHALO_NP_TU={tu_id}", str(_CPP_SOURCE_PATH), "-o", str(obj)]
            procs.append((obj, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))

        first_err: str | None = None
        for obj, proc in procs:
            _, stderr = proc.communicate(timeout=45)
            if (proc.returncode != 0 or not obj.is_file()) and first_err is None:
                first_err = (stderr or "compiler failed")[-2000:]
        if first_err is not None:
            return first_err

        link_cmd = [compiler, "-shared", "-pthread", *(str(p) for p in obj_paths), "-o", str(tmp_so)]
        link_proc = subprocess.run(link_cmd, capture_output=True, text=True, timeout=30, check=False)
        if link_proc.returncode != 0 or not tmp_so.is_file():
            return (link_proc.stderr or link_proc.stdout or "linker failed")[-2000:]
        os.replace(tmp_so, so_path)
        return None
    except Exception as exc:
        for _, proc in procs:
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5)
        return str(exc)
    finally:
        for obj in obj_paths:
            obj.unlink(missing_ok=True)
        tmp_so.unlink(missing_ok=True)


def _compile_native() -> ctypes.CDLL | None:
    global _compile_attempted, _native_lib, _compile_error, _compile_seconds, _compile_path
    with _compile_lock:
        if _compile_attempted:
            return _native_lib
        _compile_attempted = True
        compiler = _detect_compiler()
        if compiler is None:
            _compile_error = "no C++ compiler found"
            return None
        try:
            source = _CPP_SOURCE_PATH.read_bytes()
            arch = platform.machine().lower()
            sys_name = platform.system().lower()
            arch_flag = "-mcpu=native" if (sys_name == "darwin" and "arm" in arch) else "-march=native"
            digest = hashlib.sha256(source + f"|v2|{compiler}|{sys_name}|{arch}|{arch_flag}".encode()).hexdigest()[:20]
            cache = _cache_dir()
            so_path = cache / f"native_parquet_reader_{digest}.so"
            if not so_path.exists():
                started = time.perf_counter()
                err = _compile_parquet_parallel(compiler, [arch_flag], cache, digest, so_path)
                if err is not None:
                    err = _compile_parquet_parallel(compiler, [], cache, digest, so_path)
                _compile_seconds = time.perf_counter() - started
                if err is not None or not so_path.exists():
                    _compile_error = err or "compiler failed"
                    return None
            lib = ctypes.CDLL(str(so_path))
            _configure_signatures(lib)
            _native_lib = lib
            _compile_path = str(so_path)
            return lib
        except Exception as exc:  # compile/load failure must fall back, never break data loading
            _compile_error = str(exc)
            return None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    lib.halo_np_read_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
    lib.halo_np_read_file.restype = c_vp
    lib.halo_np_free.argtypes = [c_vp]
    lib.halo_np_free.restype = None
    lib.halo_np_status.argtypes = [c_vp]
    lib.halo_np_status.restype = ctypes.c_int32
    lib.halo_np_error.argtypes = [c_vp]
    lib.halo_np_error.restype = ctypes.c_char_p
    lib.halo_np_num_rows.argtypes = [c_vp]
    lib.halo_np_num_rows.restype = ctypes.c_int64
    lib.halo_np_num_columns.argtypes = [c_vp]
    lib.halo_np_num_columns.restype = ctypes.c_int64
    for name in ("column_name",):
        fn = getattr(lib, f"halo_np_{name}")
        fn.argtypes = [c_vp, ctypes.c_int64]
        fn.restype = ctypes.c_char_p
    for name in (
        "column_utf8",
        "column_has_validity",
        "column_large_offsets",
    ):
        fn = getattr(lib, f"halo_np_{name}")
        fn.argtypes = [c_vp, ctypes.c_int64]
        fn.restype = ctypes.c_int32
    for name in (
        "column_null_count",
        "column_values_size",
        "column_offsets_size",
        "column_validity_size",
    ):
        fn = getattr(lib, f"halo_np_{name}")
        fn.argtypes = [c_vp, ctypes.c_int64]
        fn.restype = ctypes.c_int64
    for name in ("column_values_ptr", "column_offsets_ptr", "column_validity_ptr"):
        fn = getattr(lib, f"halo_np_{name}")
        fn.argtypes = [c_vp, ctypes.c_int64]
        fn.restype = ctypes.c_uint64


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


def read_table_native(
    path: str | os.PathLike[str],
    columns: list[str] | tuple[str, ...] | None = None,
    num_threads: int | None = None,
) -> tuple[pa.Table | None, str | None]:
    """Read flat BYTE_ARRAY columns into contiguous Arrow arrays, or return ``(None, reason)``.

    The native fast path supports flat optional/required BYTE_ARRAY columns encoded as
    PLAIN or RLE/PLAIN dictionary pages, uncompressed or Snappy-compressed, in data-page
    format v1 or v2. Every other layout deliberately declines so callers can use PyArrow.
    """
    lib = _compile_native()
    if lib is None:
        return None, _compile_error or "native reader unavailable"
    csv = "" if columns is None else ",".join(columns)
    threads = num_threads or min(16, available_cpu_count())
    ptr = lib.halo_np_read_file(os.fspath(path).encode(), csv.encode(), int(threads))
    if not ptr:
        return None, "native reader allocation failed"
    status = lib.halo_np_status(ptr)
    if status != 0:
        raw_error = lib.halo_np_error(ptr)
        reason = raw_error.decode(errors="replace") if raw_error else "unsupported parquet layout"
        lib.halo_np_free(ptr)
        return None, reason

    owner = _NativeResultOwner(ptr, lib.halo_np_free)
    rows = int(lib.halo_np_num_rows(ptr))
    arrays: list[pa.Array] = []
    names: list[str] = []
    try:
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
        return pa.Table.from_arrays(arrays, names=names), None
    except Exception as exc:
        # ``owner`` is the only owner at this point; dropping it releases the C++ result.
        return None, f"arrow assembly failed: {exc}"


def read_table(
    path: str | os.PathLike[str],
    columns: list[str] | tuple[str, ...] | None = None,
    num_threads: int | None = None,
    **kwargs: Any,
) -> pa.Table:
    """Read a Parquet table through the parallel native fast path, falling back to PyArrow.

    Fallback is intentional and loud in logs: unsupported nesting, codecs, encryptions,
    malformed headers, and non-BYTE_ARRAY selections never change results or fail silently.
    """
    table, reason = read_table_native(path, columns=columns, num_threads=num_threads)
    if table is not None:
        return table
    logger.debug("native parquet reader fallback for %s: %s", path, reason)
    return pq.read_table(path, columns=columns, **kwargs)
