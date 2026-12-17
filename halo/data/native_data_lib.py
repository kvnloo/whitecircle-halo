"""Launch-local 2-stage parallel compiler and loader for Halo's C11 data-pipeline library.

Compiles the 3 Parquet C11 units first and links a minimal ``halo_native_parquet_*.so`` as soon as they
complete (~140–190 ms) while continuing the remaining BPE/packer units in the same worker pool to link the
unified ``halo_native_data_*.so`` (~200–240 ms), reusing every compiled object file.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import logging
import os
import platform
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from halo.data._ucd_tables import load_prebaked_unicode_tables
from halo.env import env_flag
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)

_NATIVE_DATA_ENV = "HALO_NATIVE_DATA_LIB"
_DATA_DIR = Path(__file__).resolve().parent

_PARQUET_UNITS: tuple[tuple[str, str, bool], ...] = (
    ("native_parquet_snappy.c", "-O1", False),
    ("native_parquet_decode.c", "-O0", False),
    ("native_parquet_thrift.c", "-O0", False),
)
_PARQUET_HEADERS: tuple[str, ...] = ("native_parquet_internal.h",)

# Longest BPE units first; tiny fast units last so they backfill slots freed early.
_BPE_UNITS: tuple[tuple[str, str, bool], ...] = (
    ("native_bpe_merge_spiece.c", "-O2", True),
    ("native_bpe_json.c", "-Og", False),
    ("native_bpe_json_workers.c", "-Og", False),
    ("native_bpe_merge.c", "-O2", True),
    ("native_bpe_bytelevel.c", "-O2", True),
    ("native_bpe_bytelevel_scalar.c", "-O2", True),
    ("native_bpe_spiece.c", "-O2", True),
    ("native_bpe_spiece_scalar.c", "-O2", True),
    ("native_bpe_driver.c", "-Og", False),
    ("native_bpe_memo.c", "-O2", True),
    ("native_bpe_pairs.c", "-O2", True),
    ("native_bpe_tables_build.c", "-O1", False),
    ("native_bpe_tables.c", "-O1", False),
    ("native_bpe_unicode.c", "-Og", False),
    ("native_bpe_pack.c", "-O0", False),
    ("native_bpe_spiece_slow.c", "-O0", False),
    ("fast_c_ops.c", "-O0", False),
    ("native_bpe_pool.c", "-O1", False),
    ("native_bpe_bytelevel_legacy.c", "-O0", False),
)
_C11_UNITS: tuple[tuple[str, str, bool], ...] = (*_PARQUET_UNITS, *_BPE_UNITS)
_HEADERS: tuple[str, ...] = (
    "native_bpe_internal.h",
    "native_bpe_json_internal.h",
    "native_parquet_internal.h",
)
type _UnicodeTables = tuple[bytes, np.ndarray, np.ndarray, np.ndarray]

# Unicode category codes matching HALO_UC_* in native_bpe_internal.h.
_UC_OTHER = 0
_UC_LL = 1
_UC_UU = 2
_UC_LM_LO = 3
_UC_MARK = 4
_UC_NUM = 5
_UC_WS = 6
_UC_FALLBACK = 7
_UC_NFC_MAYBE = 0x10

_lock = threading.Lock()
_proc_lock = threading.Lock()
_parquet_lib: ctypes.CDLL | None = None
_parquet_done = threading.Event()
_parquet_error: str | None = None
_parquet_compile_seconds = 0.0
_parquet_compile_path: str | None = None

_lib: ctypes.CDLL | None = None
_lib_done = threading.Event()
_compile_started = False
_compile_thread: threading.Thread | None = None
_compile_error: str | None = None
_compile_seconds = 0.0
_compile_path: str | None = None
_active_procs: list[subprocess.Popen[str]] = []
_active_tmp_dir: Path | None = None
_atexit_registered = False
_unicode_inited = False


class ArrowStringChunkStruct(ctypes.Structure):
    """Matches ``HaloArrowStringChunk`` in ``native_bpe_internal.h``."""

    _fields_ = [
        ("data_ptr", ctypes.c_void_p),
        ("offsets_ptr", ctypes.c_void_p),
        ("null_bitmap_ptr", ctypes.c_void_p),
        ("array_offset", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("is_large", ctypes.c_int32),
    ]


def native_data_lib_enabled() -> bool:
    """Whether Halo's unified C11 data-pipeline library is enabled."""
    return env_flag(_NATIVE_DATA_ENV, default=True)


def _terminate_proc_group(proc: subprocess.Popen[str]) -> None:
    """Kill a subprocess's entire process group before reaping it."""
    if proc.poll() is None:
        if hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=5)
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            with contextlib.suppress(OSError):
                pipe.close()


def _reap_active() -> None:
    """Terminate and reap any active compiler subprocesses and clean their temp directory."""
    global _active_tmp_dir
    with _proc_lock:
        procs = list(_active_procs)
        _active_procs.clear()
        tmp_dir = _active_tmp_dir
        _active_tmp_dir = None
    for proc in procs:
        _terminate_proc_group(proc)
    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cancel_native_data_compile() -> None:
    """Cancel any in-flight native data library compilation and clean temporary build artifacts."""
    global _compile_started, _compile_thread
    _reap_active()
    with _lock:
        thr = _compile_thread
    if thr is not None and thr is not threading.current_thread() and thr.is_alive():
        thr.join(timeout=2.0)
    with _lock:
        if _lib is None:
            _compile_started = False
            _compile_thread = None


def _detect_cc() -> str | None:
    candidates = ("clang", "gcc", "cc") if platform.system() == "Darwin" else ("gcc", "cc", "clang")
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    return None


_MEMO_PROFILES = {"datacenter": 21, "compact": 16}


@cache
def _memo_word_bits() -> int:
    """Word-memo size exponent: HALO_WORD_BITS wins, else HALO_MEMO_PROFILE (datacenter=21, compact=16)."""
    raw = os.environ.get("HALO_WORD_BITS", "").strip()
    if raw:
        try:
            bits = int(raw)
        except ValueError:
            bits = -1
        if 10 <= bits <= 24:
            return bits
        logger.warning("Ignoring HALO_WORD_BITS=%r: expected an integer in [10, 24]", raw)
    profile = os.environ.get("HALO_MEMO_PROFILE", "datacenter").strip().lower() or "datacenter"
    if profile not in _MEMO_PROFILES:
        logger.warning("Ignoring HALO_MEMO_PROFILE=%r: expected one of %s", profile, sorted(_MEMO_PROFILES))
        profile = "datacenter"
    return _MEMO_PROFILES[profile]


@cache
def _host_is_arm64() -> bool:
    return platform.machine().lower() in ("arm64", "aarch64")


@cache
def _host_supports_avx2() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    if platform.system() == "Linux":
        try:
            text = Path("/proc/cpuinfo").read_text(errors="ignore")
            return " avx2" in text or "\tavx2" in text
        except OSError:
            return False
    return False


def _cache_dir() -> Path:
    directory = Path(tempfile.gettempdir()) / "halo_native_data_cache"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    except OSError:
        return Path(tempfile.gettempdir())


def _digest_for(headers: tuple[str, ...], units: tuple[tuple[str, str, bool], ...]) -> str | None:
    h = hashlib.sha256(repr(units).encode())
    for name in (*headers, *(u for u, _, _ in units)):
        path = _DATA_DIR / name
        if not path.is_file():
            return None
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
    h.update(platform.machine().encode("utf-8"))
    h.update(b"|avx2=" + (b"1" if _host_supports_avx2() else b"0"))
    if _memo_word_bits() != _MEMO_PROFILES["datacenter"]:
        h.update(b"|word_bits=%d" % _memo_word_bits())
    return h.hexdigest()[:20]


def _build_unicode_tables() -> _UnicodeTables:
    """Return the 64 KB BMP table and compact supplementary-plane range table for Python's UCD version."""
    ucd_ver = unicodedata.unidata_version
    prebaked = load_prebaked_unicode_tables(ucd_ver)
    if prebaked is not None:
        return prebaked

    cache = _cache_dir()
    bmp_path = cache / f"halo_ucd_bmp_v2_{ucd_ver}.bin"
    supp_path = cache / f"halo_ucd_supp_v2_{ucd_ver}.npz"
    if bmp_path.is_file() and supp_path.is_file():
        try:
            bmp_raw = bmp_path.read_bytes()
            if len(bmp_raw) == 65536:
                npz = np.load(supp_path)
                return (
                    bmp_raw,
                    np.ascontiguousarray(npz["starts"], dtype=np.uint32),
                    np.ascontiguousarray(npz["ends"], dtype=np.uint32),
                    np.ascontiguousarray(npz["vals"], dtype=np.uint8),
                )
        except Exception:
            pass

    cat_fn = unicodedata.category
    comb_fn = unicodedata.combining
    norm_fn = unicodedata.normalize

    def _classify(cp: int, check_nfc: bool) -> int:
        if 0xD800 <= cp <= 0xDFFF:
            return _UC_FALLBACK
        ch = chr(cp)
        cat = cat_fn(ch)
        if cat == "Cn":
            return _UC_FALLBACK
        if cat == "Ll":
            val = _UC_LL
        elif cat in ("Lu", "Lt"):
            val = _UC_UU
        elif cat in ("Lm", "Lo"):
            val = _UC_LM_LO
        elif cat in ("Mn", "Mc", "Me"):
            val = _UC_MARK
        elif cat in ("Nd", "Nl", "No"):
            val = _UC_NUM
        elif cat in ("Zs", "Zl", "Zp") or cp in (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85):
            val = _UC_WS
        else:
            val = _UC_OTHER
        if check_nfc and (
            val == _UC_MARK
            or (0x1100 <= cp <= 0x11FF)
            or (0xAC00 <= cp <= 0xD7A3)
            or comb_fn(ch) != 0
            or (cp >= 0x80 and norm_fn("NFC", ch) != ch)
        ):
            val |= _UC_NFC_MAYBE
        return val

    bmp = bytearray(65536)
    for cp in range(65536):
        bmp[cp] = _classify(cp, True)

    starts_list: list[int] = []
    ends_list: list[int] = []
    vals_list: list[int] = []

    def _emit_range(lo: int, hi: int, val: int) -> None:
        if val == _UC_OTHER or lo >= hi:
            return
        if vals_list and vals_list[-1] == val and ends_list[-1] == lo:
            ends_list[-1] = hi
        else:
            starts_list.append(lo)
            ends_list.append(hi)
            vals_list.append(val)

    def _scan_span(lo: int, hi: int) -> None:
        run_start = lo
        prev_val = _classify(lo, True)
        for cp in range(lo + 1, hi):
            v = _classify(cp, True)
            if v != prev_val:
                _emit_range(run_start, cp, prev_val)
                run_start = cp
                prev_val = v
        _emit_range(run_start, hi, prev_val)

    if ucd_ver.startswith(("15.", "16.")):
        _scan_span(0x10000, 0x33480)
        _emit_range(0x33480, 0xE0000, _UC_FALLBACK)
        _scan_span(0xE0000, 0xE0200)
        _emit_range(0xE0200, 0xF0000, _UC_FALLBACK)
        _emit_range(0xFFFFE, 0x100000, _UC_FALLBACK)
        _emit_range(0x10FFFE, 0x110000, _UC_FALLBACK)
    else:
        _scan_span(0x10000, 0x110000)

    bmp_raw = bytes(bmp)
    starts_arr = np.asarray(starts_list, dtype=np.uint32)
    ends_arr = np.asarray(ends_list, dtype=np.uint32)
    vals_arr = np.asarray(vals_list, dtype=np.uint8)

    with contextlib.suppress(OSError):
        tmp_bmp = cache / f".ucd_bmp_{os.getpid()}_{uuid.uuid4().hex[:6]}.bin"
        tmp_bmp.write_bytes(bmp_raw)
        os.replace(tmp_bmp, bmp_path)
        tmp_supp = cache / f".ucd_supp_{os.getpid()}_{uuid.uuid4().hex[:6]}.npz"
        np.savez(tmp_supp, starts=starts_arr, ends=ends_arr, vals=vals_arr)
        os.replace(tmp_supp, supp_path)

    return bmp_raw, starts_arr, ends_arr, vals_arr


def _bind_parquet_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_cp = ctypes.c_char_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_i64p = ctypes.POINTER(c_i64)
    c_u64 = ctypes.c_uint64
    c_u64p = ctypes.POINTER(c_u64)

    lib.halo_np_open_plan.argtypes = [c_cp, c_cp]
    lib.halo_np_open_plan.restype = c_vp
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
    lib.halo_np_free.argtypes = [c_vp]
    lib.halo_np_free.restype = None
    lib.halo_np_status.argtypes = [c_vp]
    lib.halo_np_status.restype = c_i32
    lib.halo_np_error.argtypes = [c_vp]
    lib.halo_np_error.restype = c_cp
    lib.halo_np_num_rows.argtypes = [c_vp]
    lib.halo_np_num_rows.restype = c_i64
    lib.halo_np_num_columns.argtypes = [c_vp]
    lib.halo_np_num_columns.restype = c_i64
    lib.halo_np_column_name.argtypes = [c_vp, c_i64]
    lib.halo_np_column_name.restype = c_cp
    lib.halo_np_column_utf8.argtypes = [c_vp, c_i64]
    lib.halo_np_column_utf8.restype = c_i32
    lib.halo_np_column_has_validity.argtypes = [c_vp, c_i64]
    lib.halo_np_column_has_validity.restype = c_i32
    lib.halo_np_column_large_offsets.argtypes = [c_vp, c_i64]
    lib.halo_np_column_large_offsets.restype = c_i32
    lib.halo_np_column_null_count.argtypes = [c_vp, c_i64]
    lib.halo_np_column_null_count.restype = c_i64
    lib.halo_np_column_values_ptr.argtypes = [c_vp, c_i64]
    lib.halo_np_column_values_ptr.restype = c_u64
    lib.halo_np_column_offsets_ptr.argtypes = [c_vp, c_i64]
    lib.halo_np_column_offsets_ptr.restype = c_u64
    lib.halo_np_column_validity_ptr.argtypes = [c_vp, c_i64]
    lib.halo_np_column_validity_ptr.restype = c_u64
    lib.halo_np_column_values_size.argtypes = [c_vp, c_i64]
    lib.halo_np_column_values_size.restype = c_i64
    lib.halo_np_column_offsets_size.argtypes = [c_vp, c_i64]
    lib.halo_np_column_offsets_size.restype = c_i64
    lib.halo_np_column_validity_size.argtypes = [c_vp, c_i64]
    lib.halo_np_column_validity_size.restype = c_i64
    lib.halo_np_column_num_chunks.argtypes = [c_vp, c_i64]
    lib.halo_np_column_num_chunks.restype = c_i64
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
    return lib


def _bind_all_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_vp = ctypes.c_void_p
    c_vpp = ctypes.POINTER(ctypes.c_void_p)
    c_cp = ctypes.c_char_p
    c_sz = ctypes.c_size_t
    c_i32 = ctypes.c_int32
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u32 = ctypes.c_uint32
    c_u32p = ctypes.POINTER(ctypes.c_uint32)
    c_i64 = ctypes.c_int64
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_int = ctypes.c_int

    _bind_parquet_symbols(lib)

    # --- Native BPE symbols ---
    lib.halo_bpe_init_unicode_tables.argtypes = [c_vp, c_u32p, c_u32p, c_vp, c_u32]
    lib.halo_bpe_init_unicode_tables.restype = None
    lib.halo_bpe_load_json.argtypes = [c_vp, c_sz, c_int]
    lib.halo_bpe_load_json.restype = c_vp
    lib.halo_bpe_load_file.argtypes = [c_cp, c_int]
    lib.halo_bpe_load_file.restype = c_vp
    lib.halo_bpe_free.argtypes = [c_vp]
    lib.halo_bpe_free.restype = None
    lib.halo_bpe_get_mode.argtypes = [c_vp]
    lib.halo_bpe_get_mode.restype = c_i32
    lib.halo_bpe_get_vocab_size.argtypes = [c_vp]
    lib.halo_bpe_get_vocab_size.restype = c_i32
    lib.halo_bpe_has_complex_added.argtypes = [c_vp]
    lib.halo_bpe_has_complex_added.restype = c_i32
    lib.halo_bpe_lookup_token.argtypes = [c_vp, c_vp, c_sz]
    lib.halo_bpe_lookup_token.restype = c_i32
    lib.halo_bpe_encode_one.argtypes = [c_vp, c_vp, c_sz, c_i32, c_i32p, c_i64]
    lib.halo_bpe_encode_one.restype = c_i64
    lib.halo_bpe_verify_batch.argtypes = [c_vp, c_vp, c_vp, c_i32, c_vp, c_cp, c_i32, c_vp, c_vp, c_i32]
    lib.halo_bpe_verify_batch.restype = c_i32
    lib.halo_bpe_tokenize_arrow_chunked.argtypes = [
        c_vp,
        ctypes.POINTER(ArrowStringChunkStruct),
        c_i32,
        c_i64p,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
    ]
    lib.halo_bpe_tokenize_arrow_chunked.restype = c_vp
    lib.halo_bpe_chunked_info.argtypes = [c_vp, c_i64p, c_i64p, c_i64p]
    lib.halo_bpe_chunked_info.restype = c_i32
    lib.halo_bpe_chunked_get_chunk.argtypes = [c_vp, c_i64, c_i64p, c_i64p, c_vpp, c_vpp, c_vpp]
    lib.halo_bpe_chunked_get_chunk.restype = None
    lib.halo_bpe_chunked_free.argtypes = [c_vp]
    lib.halo_bpe_chunked_free.restype = None
    lib.halo_bpe_tokenize_and_pack_bfd.argtypes = [
        c_vp,
        ctypes.POINTER(ArrowStringChunkStruct),
        c_i32,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
        c_i64,
        c_i32,
    ]
    lib.halo_bpe_tokenize_and_pack_bfd.restype = c_vp
    lib.halo_bpe_fused_pack_info.argtypes = [c_vp, c_i64p, c_i64p, c_i64p, c_i64p]
    lib.halo_bpe_fused_pack_info.restype = c_i32
    lib.halo_bpe_fused_pack_get_batch.argtypes = [c_vp, c_i64, c_i64p, c_i64p, c_i64p, c_vpp, c_vpp, c_vpp, c_vpp]
    lib.halo_bpe_fused_pack_get_batch.restype = None
    lib.halo_bpe_fused_pack_free.argtypes = [c_vp]
    lib.halo_bpe_fused_pack_free.restype = None

    # --- Fast C Ops symbols ---
    lib.halo_alloc_buf.argtypes = [c_sz, c_i32p]
    lib.halo_alloc_buf.restype = c_vp
    lib.halo_free_buf.argtypes = [c_vp, c_sz, c_i32]
    lib.halo_free_buf.restype = None
    lib.halo_count_eos_range.argtypes = [c_vp, c_i64, c_i64, c_i32, c_i32, c_i64p, c_i64p]
    lib.halo_count_eos_range.restype = None
    lib.halo_copy_eos_range.argtypes = [
        c_vp,
        c_vp,
        c_i64,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
        c_i64,
        c_i64,
        c_vp,
        c_i32,
        c_vp,
        c_vp,
    ]
    lib.halo_copy_eos_range.restype = None
    lib.halo_pack_create.argtypes = [
        c_i32,
        c_vpp,
        c_vpp,
        c_i32p,
        c_i64p,
        c_i32p,
        c_i64,
        c_i32,
        c_i32,
        c_i64,
        c_i32,
        c_i32,
    ]
    lib.halo_pack_create.restype = c_vp
    lib.halo_pack_num_batches.argtypes = [c_vp]
    lib.halo_pack_num_batches.restype = c_i64
    lib.halo_pack_plan_range.argtypes = [c_vp, c_i64, c_i64]
    lib.halo_pack_plan_range.restype = c_i32
    lib.halo_pack_finalize_plans.argtypes = [c_vp, c_i64p, c_i64p, c_i64p]
    lib.halo_pack_finalize_plans.restype = c_i32
    lib.halo_pack_write_offsets.argtypes = [c_vp, c_vp, c_i32, c_vp]
    lib.halo_pack_write_offsets.restype = None
    lib.halo_pack_gather_range.argtypes = [c_vp, c_i64, c_i64, c_vpp, c_vp, c_i32]
    lib.halo_pack_gather_range.restype = None
    lib.halo_pack_free.argtypes = [c_vp]
    lib.halo_pack_free.restype = None
    return lib


def _ensure_unicode_initialized(lib: ctypes.CDLL, tables: _UnicodeTables | None = None) -> None:
    global _unicode_inited
    if _unicode_inited:
        return
    bmp_raw, starts_arr, ends_arr, vals_arr = tables if tables is not None else _build_unicode_tables()
    bmp_np = np.frombuffer(bmp_raw, dtype=np.uint8)
    lib.halo_bpe_init_unicode_tables(
        bmp_np.ctypes.data,
        starts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(starts_arr) else None,
        ends_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(ends_arr) else None,
        vals_arr.ctypes.data if len(vals_arr) else None,
        len(starts_arr),
    )
    _unicode_inited = True


def _run_tool(cmd: list[str], label: str) -> tuple[int, str]:
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        with _proc_lock:
            _active_procs.append(proc)
        _, stderr = proc.communicate(timeout=30)
        return int(proc.returncode or 0), (stderr or "").strip()
    except subprocess.TimeoutExpired:
        if proc is not None:
            _terminate_proc_group(proc)
        return -1, f"{label}: subprocess timed out"
    except OSError as exc:
        return -1, f"{label}: {exc}"
    finally:
        if proc is not None:
            with _proc_lock:
                if proc in _active_procs:
                    _active_procs.remove(proc)


def _link_shared_so(
    cc: str, is_linux: bool, ld_bin: str | None, tmp_so: Path, objs: list[Path], so_path: Path
) -> str | None:
    linked = False
    if ld_bin:
        rc, _ = _run_tool([ld_bin, "-shared", "-o", str(tmp_so), *(str(o) for o in objs)], "ld")
        linked = rc == 0 and tmp_so.is_file()
    if not linked:
        link_cmd = [cc, "-shared", "-o", str(tmp_so), *(str(o) for o in objs)]
        if is_linux:
            link_cmd.append("-pthread")
        rc, stderr = _run_tool(link_cmd, "link")
        if rc != 0 or not tmp_so.is_file():
            return stderr or f"link rc={rc}"
    os.replace(tmp_so, so_path)
    return None


def _coordinate_compile() -> None:
    global _active_tmp_dir, _parquet_lib, _parquet_error, _parquet_compile_seconds, _parquet_compile_path
    global _lib, _compile_error, _compile_seconds, _compile_path

    t0 = time.perf_counter()
    build_dir: Path | None = None
    try:
        cc = _detect_cc()
        pq_digest = _digest_for(_PARQUET_HEADERS, _PARQUET_UNITS)
        digest = _digest_for(_HEADERS, _C11_UNITS)
        if cc is None or pq_digest is None or digest is None:
            msg = "no C11 compiler or source files missing"
            with _lock:
                _parquet_error = msg
                _compile_error = msg
            return

        cache = _cache_dir()
        so_path = cache / f"halo_native_data_{digest}.so"
        pq_so_path = cache / f"halo_native_parquet_{pq_digest}.so"

        if so_path.is_file():
            try:
                loaded = _bind_all_symbols(ctypes.CDLL(str(so_path)))
                with _lock:
                    _ensure_unicode_initialized(loaded)
                    _parquet_lib = loaded
                    _parquet_compile_path = str(so_path)
                    _lib = loaded
                    _compile_seconds = time.perf_counter() - t0
                    _compile_path = str(so_path)
                _parquet_done.set()
                _lib_done.set()
                return
            except OSError:
                pass

        build_dir = cache / f".build_{digest}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        build_dir.mkdir(parents=True, exist_ok=True)
        with _proc_lock:
            _active_tmp_dir = build_dir

        # x86-64 AVX2 hosts get -mavx2 on the vectorized units. ARM64 hosts (Linux aarch64, macOS Apple
        # Silicon) need no flag: NEON is baseline there and the same units select their NEON paths.
        use_avx2 = _host_supports_avx2()
        word_bits = _memo_word_bits()
        is_linux = platform.system() == "Linux"
        ld_bin = shutil.which("ld") if is_linux else None

        def _make_spec(unit: tuple[str, str, bool]) -> tuple[Path, Path, list[str]]:
            fname, optimization, vectorized = unit
            src = _DATA_DIR / fname
            obj = build_dir / f"{Path(fname).stem}.o"
            flags = [
                optimization,
                "-pipe",
                "-std=c11",
                "-fPIC",
                "-fno-asynchronous-unwind-tables",
                "-fno-ident",
                "-I",
                str(_DATA_DIR),
            ]
            if vectorized and use_avx2:
                flags.append("-mavx2")
            if word_bits != _MEMO_PROFILES["datacenter"] and fname.startswith(("native_bpe", "fast_c_ops")):
                # Every unit sharing native_bpe_internal.h must agree on the HaloMemo layout.
                flags.append(f"-DHALO_WORD_BITS={word_bits}")
            return src, obj, flags

        pq_specs = [_make_spec(u) for u in _PARQUET_UNITS]
        bpe_specs = [_make_spec(u) for u in _BPE_UNITS]
        pq_objs = [s[1] for s in pq_specs]
        all_objs = [s[1] for s in (*pq_specs, *bpe_specs)]

        def _compile_tu(spec: tuple[Path, Path, list[str]]) -> str | None:
            src, obj, flags = spec
            rc, stderr = _run_tool([cc, *flags, "-c", str(src), "-o", str(obj)], src.name)
            if rc != 0:
                return f"{src.name}: {stderr or f'rc={rc}'}"
            return None

        workers = max(1, min(len(pq_specs) + len(bpe_specs), available_cpu_count()))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            hot_bpe_futs = [pool.submit(_compile_tu, s) for s in bpe_specs[:8]]
            pq_futs = [pool.submit(_compile_tu, s) for s in pq_specs]
            rest_bpe_futs = [pool.submit(_compile_tu, s) for s in bpe_specs[8:]]
            bpe_futs = [*hot_bpe_futs, *rest_bpe_futs]

            pq_errs = [e for f in pq_futs if (e := f.result()) is not None]
            if pq_errs:
                with _lock:
                    _parquet_error = "; ".join(pq_errs)
                _parquet_done.set()
            else:
                if not pq_so_path.is_file():
                    tmp_pq_so = build_dir / f"halo_native_parquet_{pq_digest}.so"
                    link_err = _link_shared_so(cc, is_linux, ld_bin, tmp_pq_so, pq_objs, pq_so_path)
                    if link_err is not None:
                        with _lock:
                            _parquet_error = link_err
                        _parquet_done.set()
                        return
                try:
                    pq_loaded = _bind_parquet_symbols(ctypes.CDLL(str(pq_so_path)))
                    with _lock:
                        _parquet_lib = pq_loaded
                        _parquet_compile_seconds = time.perf_counter() - t0
                        _parquet_compile_path = str(pq_so_path)
                except OSError as exc:
                    with _lock:
                        _parquet_error = f"dlopen failed: {exc}"
                _parquet_done.set()

            bpe_errs = [e for f in bpe_futs if (e := f.result()) is not None]
            all_errs = [*pq_errs, *bpe_errs]
            if all_errs:
                with _lock:
                    _compile_error = "; ".join(all_errs)
                return

        if not so_path.is_file():
            tmp_so = build_dir / f"halo_native_data_{digest}.so"
            link_err = _link_shared_so(cc, is_linux, ld_bin, tmp_so, all_objs, so_path)
            if link_err is not None:
                with _lock:
                    _compile_error = link_err
                return

        loaded = _bind_all_symbols(ctypes.CDLL(str(so_path)))
        with _lock:
            _ensure_unicode_initialized(loaded)
            _lib = loaded
            if _parquet_lib is None:
                _parquet_lib = loaded
            _compile_seconds = time.perf_counter() - t0
            _compile_path = str(so_path)
    except Exception as exc:
        with _lock:
            if _parquet_error is None:
                _parquet_error = str(exc)
            if _compile_error is None:
                _compile_error = str(exc)
    finally:
        _parquet_done.set()
        _lib_done.set()
        if build_dir is not None:
            with _proc_lock:
                if _active_tmp_dir == build_dir:
                    _active_tmp_dir = None
            shutil.rmtree(build_dir, ignore_errors=True)


def start_native_data_compile() -> None:
    """Start the 2-stage background C11 compilation immediately (idempotent and non-blocking)."""
    global _compile_started, _compile_thread, _atexit_registered
    if not native_data_lib_enabled() or _lib is not None:
        return
    with _lock:
        if _compile_started or _lib is not None:
            return
        _compile_started = True
        _parquet_done.clear()
        _lib_done.clear()
        if not _atexit_registered:
            atexit.register(_reap_active)
            _atexit_registered = True
        thr = threading.Thread(target=_coordinate_compile, name="halo-c11-build", daemon=True)
        _compile_thread = thr
    thr.start()


def load_native_parquet_lib() -> ctypes.CDLL | None:
    """Return the C11 library with Parquet symbols as soon as Stage 1 links (~140–190 ms)."""
    if not native_data_lib_enabled():
        return None
    if _lib is not None:
        return _lib
    if _parquet_lib is not None:
        return _parquet_lib
    start_native_data_compile()
    _parquet_done.wait()
    return _lib if _lib is not None else _parquet_lib


def load_native_data_lib(*, init_unicode: bool = False) -> ctypes.CDLL | None:
    """Compile (once per launch-local ``TMPDIR``) and load Halo's unified C11 data-pipeline library."""
    if not native_data_lib_enabled():
        return None
    if _lib is None:
        start_native_data_compile()
        _lib_done.wait()
    if _lib is not None and init_unicode and not _unicode_inited:
        with _lock:
            _ensure_unicode_initialized(_lib)
    return _lib


def is_native_data_lib_loaded() -> bool:
    """True if the unified C11 library is already loaded in this process."""
    return _lib is not None


def native_parquet_lib_info() -> dict[str, Any]:
    """Build diagnostics for the Stage 1 C11 Parquet reader library."""
    lib = load_native_parquet_lib()
    return {
        "available": lib is not None,
        "compile_seconds": _parquet_compile_seconds or _compile_seconds,
        "cache_path": _parquet_compile_path or _compile_path,
        "error": _parquet_error or _compile_error,
    }


def native_data_lib_info() -> dict[str, Any]:
    """Build diagnostics for the unified C11 data-pipeline library."""
    lib = load_native_data_lib(init_unicode=True)
    return {
        "available": lib is not None,
        "avx2": _host_supports_avx2(),
        "neon": _host_is_arm64(),
        "word_bits": _memo_word_bits(),
        "compile_seconds": _compile_seconds,
        "cache_path": _compile_path,
        "error": _compile_error,
    }
