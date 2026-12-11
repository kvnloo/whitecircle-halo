"""JIT-compiled C++17 multi-threaded engine for raw-text BPE tokenization and sequence packing."""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import tokenizers

from halo.env import HALO_DATA_ROOT, env_flag

logger = logging.getLogger(__name__)

_NATIVE_ENGINE_ENV = "HALO_NATIVE_TEXT_ENGINE"
_KERNEL_SOURCE = Path(__file__).with_name("native_text_kernel.cpp")
_MAX_BATCH_TOKENS = 1_500_000_000

PRETOK_O200K = 1
PRETOK_TEKKEN = 2
PRETOK_QWEN2 = 3
PRETOK_CL100K = 4
PRETOK_SPACE_NL = 5
PRETOK_SPACE_NL_ASCII = 6

PACK_STRATEGY_CODES = {"bfd": 0, "bfd_split": 1, "wrapped": 2}

# Low 4 bits match UniCat enum in native_text_kernel.cpp; bit 4 flags NFC-mutable codepoints.
_UC_OTHER = 0
_UC_LL = 1
_UC_UU = 2
_UC_LM_LO = 3
_UC_MARK = 4
_UC_NUM = 5
_UC_WS = 6
_UC_FALLBACK = 7
_UC_NFC_MAYBE = 0x10

_PRETOK_MODE_BY_PATTERN: dict[str, int] = {
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ): PRETOK_O200K,
    (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ): PRETOK_TEKKEN,
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ): PRETOK_QWEN2,
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ): PRETOK_CL100K,
}

_SPIECE_SPACE = "\u2581"

_VERIFICATION_PROBES = (
    'Hello, world! It\'s 12345 — "quoted" text\n\n  indented   spaces  \t\r\n',
    "aAb Aab AaB aNb !A !!a 's 'RE 've 'LL foo///\nbar 9876543210",
    "cafe\u0301 na\u00efve \u65e5\u672c\u8a9e \u306eA \u306eAa A\u306eA \U0001f680 and plain ASCII words around it",
    "  leading\tand\ttrailing   \u201csmart\u201d \u2014 dash \u2019s",
)

_lib_lock = threading.Lock()
_cached_lib: ctypes.CDLL | None = None
_lib_load_attempted = False
_tokenizer_cache: dict[tuple[Any, ...], NativeBpeTokenizer | None] = {}
_tokenizer_cache_lock = threading.Lock()


class _ArrowStringChunk(ctypes.Structure):
    _fields_ = [
        ("validity", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("data", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("is_large", ctypes.c_int8),
    ]


class _ArrowListColumnView(ctypes.Structure):
    _fields_ = [
        ("offsets", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("offset", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("is_large", ctypes.c_int8),
        ("elem_size", ctypes.c_int8),
    ]


class _SessionOwner:
    """Keeps a native C++ session alive while zero-copy PyArrow foreign buffers reference its memory."""

    def __init__(self, destroy_fn: Any, handle: int) -> None:
        self._destroy = destroy_fn
        self._handle = handle
        self._c_void_p = ctypes.c_void_p

    def __del__(self) -> None:
        handle = self._handle
        if handle:
            self._handle = 0
            self._destroy(self._c_void_p(handle))


def native_text_engine_enabled() -> bool:
    """Whether the C++17 native tokenization and sequence-packing engine is enabled."""
    return env_flag(_NATIVE_ENGINE_ENV, default=True)


def _find_cxx_compiler() -> str | None:
    for candidate in ("g++", "c++", "clang++"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def _resolve_cache_dir() -> Path:
    candidates = [Path(HALO_DATA_ROOT) / "native_cache", Path(tempfile.gettempdir()) / "halo_native_cache"]
    for directory in candidates:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            return directory
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def _build_bmp_unicode_table(cache_dir: Path) -> bytes:
    """Build or read the 64 KB BMP Unicode general-category + NFC-quick-check table for Python's UCD version."""
    table_path = cache_dir / f"bmp_ucd_{unicodedata.unidata_version}.bin"
    if table_path.is_file():
        raw = table_path.read_bytes()
        if len(raw) == 65536:
            return raw

    cat_fn = unicodedata.category
    comb_fn = unicodedata.combining
    norm_fn = unicodedata.normalize
    table = bytearray(65536)

    for cp in range(65536):
        if 0xD800 <= cp <= 0xDFFF:
            table[cp] = _UC_FALLBACK
            continue
        ch = chr(cp)
        cat = cat_fn(ch)
        if cat == "Cn":
            table[cp] = _UC_FALLBACK
            continue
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

        # Conservative NFC quick-check flag: any combining mark, Hangul Jamo, or non-idempotent char.
        if (
            val == _UC_MARK
            or (0x1100 <= cp <= 0x11FF)
            or (0xAC00 <= cp <= 0xD7A3)
            or comb_fn(ch) != 0
            or (cp >= 0x80 and norm_fn("NFC", ch) != ch)
        ):
            val |= _UC_NFC_MAYBE
        table[cp] = val

    raw = bytes(table)
    tmp = cache_dir / f"bmp_ucd_{unicodedata.unidata_version}.{os.getpid()}.tmp"
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, table_path)
    except OSError:
        tmp.unlink(missing_ok=True)
    return raw


def _bind_abi(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_char_pp = ctypes.POINTER(ctypes.c_char_p)

    lib.halo_init_unicode_table.argtypes = [ctypes.c_void_p]
    lib.halo_init_unicode_table.restype = None

    lib.halo_tok_create_from_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_char_pp,
        c_u32_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
    ]
    lib.halo_tok_create_from_bytes.restype = ctypes.c_void_p

    lib.halo_tok_create_from_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_char_pp,
        c_u32_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p,
    ]
    lib.halo_tok_create_from_file.restype = ctypes.c_void_p

    lib.halo_tok_destroy.argtypes = [ctypes.c_void_p]
    lib.halo_tok_destroy.restype = None

    lib.halo_tok_scan_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ArrowStringChunk),
        ctypes.c_int32,
        c_i64_p,
        ctypes.c_int64,
        ctypes.c_int32,
        c_u64_p,
        ctypes.POINTER(c_u8_p),
        c_u64_p,
        ctypes.POINTER(c_u64_p),
    ]
    lib.halo_tok_scan_arrow.restype = ctypes.c_void_p

    lib.halo_tok_materialize.argtypes = [
        ctypes.c_void_p,
        c_i32_p,
        c_u64_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        c_i32_p,
    ]
    lib.halo_tok_materialize.restype = ctypes.c_int32

    lib.halo_tok_get_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(c_i32_p),
        c_u64_p,
        ctypes.POINTER(c_i32_p),
        c_u64_p,
    ]
    lib.halo_tok_get_batch.restype = None

    lib.halo_tok_session_destroy.argtypes = [ctypes.c_void_p]
    lib.halo_tok_session_destroy.restype = None

    lib.halo_pack_arrow.argtypes = [
        ctypes.POINTER(_ArrowListColumnView),
        c_i32_p,
        ctypes.c_int32,
        c_i64_p,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        c_i32_p,
    ]
    lib.halo_pack_arrow.restype = ctypes.c_void_p

    lib.halo_pack_get_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(c_u8_p),
        c_u64_p,
        ctypes.POINTER(c_i32_p),
        c_u64_p,
        ctypes.POINTER(c_i32_p),
        c_u64_p,
        ctypes.POINTER(c_i32_p),
    ]
    lib.halo_pack_get_batch.restype = None

    lib.halo_pack_session_destroy.argtypes = [ctypes.c_void_p]
    lib.halo_pack_session_destroy.restype = None
    return lib


def load_native_library() -> ctypes.CDLL | None:
    """Compile (once per source digest) and load the C++17 native engine, or ``None`` if unavailable."""
    global _cached_lib, _lib_load_attempted
    if not native_text_engine_enabled():
        return None
    if _lib_load_attempted:
        return _cached_lib
    with _lib_lock:
        if _lib_load_attempted:
            return _cached_lib
        _lib_load_attempted = True
        if not _KERNEL_SOURCE.is_file():
            return None
        compiler = _find_cxx_compiler()
        if compiler is None:
            logger.debug("No C++17 compiler found; using Python fallback for text tokenization and packing.")
            return None
        src_bytes = _KERNEL_SOURCE.read_bytes()
        try:
            st = os.stat(os.path.realpath(compiler))
            compiler_sig = f"{os.path.realpath(compiler)}:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            compiler_sig = compiler
        abi_key = hashlib.sha256(
            src_bytes + f"|{platform.machine()}|{platform.system()}|{compiler_sig}".encode()
        ).hexdigest()[:20]
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        cache_dir = _resolve_cache_dir()
        so_path = cache_dir / f"halo_native_text_{abi_key}{ext}"
        if not so_path.is_file():
            tmp_path = cache_dir / f"halo_native_text_{abi_key}.{os.getpid()}.tmp{ext}"
            cmd = [
                compiler,
                "-O3",
                "-std=c++17",
                "-pthread",
                "-shared",
                "-fPIC",
                str(_KERNEL_SOURCE),
                "-o",
                str(tmp_path),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
                if proc.returncode != 0:
                    logger.warning("Native text engine compilation failed (%s); falling back.", proc.stderr.strip())
                    tmp_path.unlink(missing_ok=True)
                    return None
                os.replace(tmp_path, so_path)
            except Exception as exc:
                logger.warning("Native text engine build error (%s); falling back.", exc)
                tmp_path.unlink(missing_ok=True)
                return None
        try:
            lib = _bind_abi(ctypes.CDLL(str(so_path)))
            bmp_table = _build_bmp_unicode_table(cache_dir)
            bmp_buf = ctypes.create_string_buffer(bmp_table, len(bmp_table))
            lib.halo_init_unicode_table(ctypes.cast(bmp_buf, ctypes.c_void_p))
            _cached_lib = lib
        except OSError as exc:
            logger.warning("Failed to load native text engine %s (%s); falling back.", so_path, exc)
            _cached_lib = None
        return _cached_lib


def _extract_byte_level_pattern(pre_cfg: Any) -> str | None:
    if not isinstance(pre_cfg, dict) or pre_cfg.get("type") != "Sequence":
        return None
    parts = pre_cfg.get("pretokenizers")
    if not isinstance(parts, list) or len(parts) != 2:
        return None
    split_cfg, byte_cfg = parts
    if (
        not isinstance(split_cfg, dict)
        or split_cfg.get("type") != "Split"
        or split_cfg.get("behavior") != "Isolated"
        or split_cfg.get("invert", False)
    ):
        return None
    pattern = split_cfg.get("pattern")
    if not isinstance(pattern, dict) or not isinstance(pattern.get("Regex"), str):
        return None
    if (
        not isinstance(byte_cfg, dict)
        or byte_cfg.get("type") != "ByteLevel"
        or byte_cfg.get("add_prefix_space", False)
        or byte_cfg.get("use_regex", False)
    ):
        return None
    return pattern["Regex"]


def _inspect_backend_metadata(backend: tokenizers.Tokenizer) -> dict[str, Any] | None:
    """Fast O(1) metadata check on ``backend`` without serializing the full vocab/merges JSON."""
    model = backend.model
    if type(model).__name__ != "BPE":
        return None
    if getattr(model, "dropout", None) is not None:
        return None
    if getattr(model, "continuing_subword_prefix", None) or getattr(model, "end_of_word_suffix", None):
        return None

    norm_obj = backend.normalizer
    pre_obj = backend.pre_tokenizer
    norm_cfg = json.loads(norm_obj.__getstate__()) if norm_obj is not None else None
    pre_cfg = json.loads(pre_obj.__getstate__()) if pre_obj is not None else None

    added_decoder = backend.get_added_tokens_decoder()
    added_words: list[str] = []
    has_non_ascii_norm_added = False
    norm_sp_guards: list[str] = []
    for tok_obj in added_decoder.values():
        content = tok_obj.content
        if not content:
            continue
        added_words.append(content)
        if tok_obj.normalized:
            if not content.isascii():
                has_non_ascii_norm_added = True
            if _SPIECE_SPACE in content:
                norm_sp_guards.append(content.replace(_SPIECE_SPACE, " "))

    ignore_merges = bool(getattr(model, "ignore_merges", False))
    byte_fallback = bool(getattr(model, "byte_fallback", False))
    fuse_unk = bool(getattr(model, "fuse_unk", False))

    if norm_cfg is None or norm_cfg == {"type": "NFC"}:
        regex_pattern = _extract_byte_level_pattern(pre_cfg)
        if regex_pattern is None or regex_pattern not in _PRETOK_MODE_BY_PATTERN:
            return None
        has_nfc = norm_cfg is not None
        return {
            "is_byte_level": True,
            "pretok_mode": _PRETOK_MODE_BY_PATTERN[regex_pattern],
            "ignore_merges": ignore_merges,
            "byte_fallback": byte_fallback,
            "has_nfc": has_nfc,
            "fallback_non_ascii": has_nfc and has_non_ascii_norm_added,
            "guards": added_words,
            "auto_space_nl": False,
        }

    if norm_cfg == {"type": "Replace", "pattern": {"String": " "}, "content": _SPIECE_SPACE}:
        if pre_cfg is not None:
            if not isinstance(pre_cfg, dict) or pre_cfg.get("type") != "Split" or pre_cfg.get("invert", False):
                return None
            if pre_cfg.get("pattern") != {"String": " "}:
                return None
        if not byte_fallback:
            return None
        if fuse_unk and not byte_fallback:
            return None
        return {
            "is_byte_level": False,
            "pretok_mode": PRETOK_SPACE_NL,
            "ignore_merges": ignore_merges,
            "byte_fallback": byte_fallback,
            "has_nfc": False,
            "fallback_non_ascii": False,
            "guards": added_words + norm_sp_guards,
            "auto_space_nl": True,
        }
    return None


def _can_read_local_tokenizer_file(tokenizer: Any, backend: tokenizers.Tokenizer) -> str | None:
    """Return local ``tokenizer.json`` path when it matches the live ``backend`` without runtime mutations."""
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if not isinstance(name_or_path, str) or not name_or_path:
        return None
    json_path = os.path.join(name_or_path, "tokenizer.json")
    if not os.path.isfile(json_path):
        return None
    try:
        init_added = getattr(tokenizer, "_added_tokens_decoder", None)
        if init_added is not None and len(init_added) != len(backend.get_added_tokens_decoder()):
            return None
    except OSError:
        return None
    return json_path


def _prepare_arrow_string_chunks(
    column: pa.ChunkedArray,
) -> tuple[ctypes.Array[_ArrowStringChunk], list[Any]]:
    """Build C descriptors over Arrow StringArray / LargeStringArray chunks without copying payload bytes."""
    keepalive: list[Any] = []
    valid_chunks: list[_ArrowStringChunk] = []
    for chunk in column.chunks:
        if len(chunk) == 0:
            continue
        is_large = pa.types.is_large_string(chunk.type)
        bufs = chunk.buffers()
        val_buf, off_buf, data_buf = bufs[0], bufs[1], bufs[2]
        keepalive.extend((chunk, val_buf, off_buf, data_buf))
        valid_chunks.append(
            _ArrowStringChunk(
                validity=val_buf.address if (val_buf is not None and chunk.null_count > 0) else 0,
                offsets=off_buf.address if off_buf is not None else 0,
                data=data_buf.address if data_buf is not None else 0,
                offset=chunk.offset,
                length=len(chunk),
                is_large=1 if is_large else 0,
            )
        )
    arr_type = _ArrowStringChunk * max(1, len(valid_chunks))
    c_chunks = arr_type(*valid_chunks) if valid_chunks else arr_type()
    return c_chunks, keepalive


class NativeBpeTokenizer:
    """Verified C++17 BPE tokenizer handle bound to a live HF ``tokenizers.Tokenizer`` backend."""

    def __init__(self, lib: ctypes.CDLL, handle: int, resolved_mode: int) -> None:
        self._lib = lib
        self._destroy = lib.halo_tok_destroy
        self._c_void_p = ctypes.c_void_p
        self._handle = handle
        self.resolved_mode = resolved_mode

    def __del__(self) -> None:
        handle = getattr(self, "_handle", 0)
        if handle:
            self._handle = 0
            self._destroy(self._c_void_p(handle))

    def encode_column(
        self,
        column: pa.ChunkedArray,
        indices: pa.ChunkedArray | None,
        backend: tokenizers.Tokenizer,
        *,
        cap_tokens: int | None,
        append_eos: bool,
        eos_id: int | None,
        emit_mask: bool,
        num_threads: int,
    ) -> list[pa.RecordBatch]:
        """Tokenize an Arrow string column into compact int32 RecordBatches using zero-copy C++ buffers."""
        logical_rows = len(indices) if indices is not None else len(column)
        if logical_rows == 0:
            return []

        c_chunks, keepalive = _prepare_arrow_string_chunks(column)
        n_chunks = sum(1 for ch in column.chunks if len(ch) > 0)
        if n_chunks == 0:
            return []

        idx_ptr: Any = None
        if indices is not None:
            idx_np = np.ascontiguousarray(indices.to_numpy(zero_copy_only=False), dtype=np.int64)
            keepalive.append(idx_np)
            idx_ptr = idx_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

        out_n_uniq = ctypes.c_uint64(0)
        out_fb_bytes = ctypes.POINTER(ctypes.c_uint8)()
        out_fb_bytes_len = ctypes.c_uint64(0)
        out_fb_offsets = ctypes.POINTER(ctypes.c_uint64)()

        sess_handle = self._lib.halo_tok_scan_arrow(
            ctypes.c_void_p(self._handle),
            c_chunks,
            ctypes.c_int32(n_chunks),
            idx_ptr,
            ctypes.c_int64(logical_rows),
            ctypes.c_int32(max(1, num_threads)),
            ctypes.byref(out_n_uniq),
            ctypes.byref(out_fb_bytes),
            ctypes.byref(out_fb_bytes_len),
            ctypes.byref(out_fb_offsets),
        )
        if not sess_handle:
            raise RuntimeError("Native tokenizer scan failed.")

        owner = _SessionOwner(self._lib.halo_tok_session_destroy, int(sess_handle))

        fb_ids_np: np.ndarray | None = None
        fb_offs_np: np.ndarray | None = None
        fb_ids_ptr: Any = None
        fb_offs_ptr: Any = None

        n_uniq = int(out_n_uniq.value)
        if n_uniq > 0:
            total_fb_bytes = int(out_fb_bytes_len.value)
            raw_fb = ctypes.string_at(out_fb_bytes, total_fb_bytes) if total_fb_bytes > 0 else b""
            offs_view = np.ctypeslib.as_array(out_fb_offsets, shape=(n_uniq + 1,))
            fb_strs = [raw_fb[int(offs_view[i]) : int(offs_view[i + 1])].decode("utf-8") for i in range(n_uniq)]
            encs = backend.encode_batch_fast(fb_strs, add_special_tokens=False)
            fb_offs_np = np.empty(n_uniq + 1, dtype=np.uint64)
            fb_offs_np[0] = 0
            total_fb_ids = 0
            id_lists: list[list[int]] = []
            for i, enc in enumerate(encs):
                ids = enc.ids
                id_lists.append(ids)
                total_fb_ids += len(ids)
                fb_offs_np[i + 1] = total_fb_ids
            if total_fb_ids > 0:
                fb_ids_np = np.fromiter(
                    (tok_id for ids in id_lists for tok_id in ids), dtype=np.int32, count=total_fb_ids
                )
            else:
                fb_ids_np = np.empty(0, dtype=np.int32)
            fb_ids_ptr = fb_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            fb_offs_ptr = fb_offs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))

        out_n_batches = ctypes.c_int32(0)
        rc = self._lib.halo_tok_materialize(
            ctypes.c_void_p(sess_handle),
            fb_ids_ptr,
            fb_offs_ptr,
            ctypes.c_int32(-1 if cap_tokens is None else cap_tokens),
            ctypes.c_int32(1 if (append_eos and eos_id is not None) else 0),
            ctypes.c_int32(0 if eos_id is None else eos_id),
            ctypes.c_int64(_MAX_BATCH_TOKENS),
            ctypes.byref(out_n_batches),
        )
        if rc != 0:
            raise RuntimeError("Native tokenizer materialization failed.")

        n_batches = int(out_n_batches.value)
        batches: list[pa.RecordBatch] = []
        for bi in range(n_batches):
            val_ptr = ctypes.POINTER(ctypes.c_int32)()
            n_vals = ctypes.c_uint64(0)
            off_ptr = ctypes.POINTER(ctypes.c_int32)()
            n_rows = ctypes.c_uint64(0)
            self._lib.halo_tok_get_batch(
                ctypes.c_void_p(sess_handle),
                ctypes.c_int32(bi),
                ctypes.byref(val_ptr),
                ctypes.byref(n_vals),
                ctypes.byref(off_ptr),
                ctypes.byref(n_rows),
            )
            nv = int(n_vals.value)
            nr = int(n_rows.value)
            val_addr = ctypes.cast(val_ptr, ctypes.c_void_p).value or 0
            off_addr = ctypes.cast(off_ptr, ctypes.c_void_p).value or 0
            val_buf = pa.foreign_buffer(val_addr, nv * 4, base=owner) if nv > 0 else pa.py_buffer(b"")
            off_buf = pa.foreign_buffer(off_addr, (nr + 1) * 4, base=owner)
            off_arr = pa.Array.from_buffers(pa.int32(), nr + 1, [None, off_buf])
            id_vals = pa.Array.from_buffers(pa.int32(), nv, [None, val_buf])
            arrays: list[pa.Array] = [pa.ListArray.from_arrays(off_arr, id_vals)]
            names = ["input_ids"]
            if emit_mask:
                mask_buf = np.ones(nv, dtype=np.int8)
                mask_vals = pa.Array.from_buffers(pa.int8(), nv, [None, pa.py_buffer(mask_buf)])
                arrays.append(pa.ListArray.from_arrays(off_arr, mask_vals))
                names.append("attention_mask")
            batches.append(pa.record_batch(arrays, names=names))
        return batches


def _verify_native_tokenizer(native: NativeBpeTokenizer, backend: tokenizers.Tokenizer, guards: list[str]) -> bool:
    """Verify exact token-ID equality against ``backend`` on diverse ASCII, Unicode, and added-token probes."""
    probes = list(_VERIFICATION_PROBES)
    if guards:
        probes.append(f"prefix {guards[0]} middle {guards[-1]} suffix")
    col = pa.chunked_array([pa.array(probes, type=pa.string())])
    batches = native.encode_column(
        col, None, backend, cap_tokens=None, append_eos=False, eos_id=None, emit_mask=False, num_threads=1
    )
    actual: list[list[int]] = []
    for batch in batches:
        actual.extend(batch.column("input_ids").to_pylist())
    expected = [backend.encode(p, add_special_tokens=False).ids for p in probes]
    return actual == expected


def resolve_native_tokenizer(
    tokenizer: Any, backend: tokenizers.Tokenizer, *, num_threads: int = 1
) -> NativeBpeTokenizer | None:
    """Build or retrieve a probe-verified C++17 BPE engine for ``backend``, or ``None`` if unsupported."""
    lib = load_native_library()
    if lib is None:
        return None
    meta = _inspect_backend_metadata(backend)
    if meta is None:
        return None

    added_decoder = backend.get_added_tokens_decoder()
    cache_key = (
        id(backend),
        backend.get_vocab_size(with_added_tokens=True),
        len(added_decoder),
        meta["pretok_mode"],
        meta["ignore_merges"],
        meta["byte_fallback"],
        meta["has_nfc"],
        meta["fallback_non_ascii"],
        bool(backend.encode_special_tokens),
        tuple(sorted((k, v.content, v.normalized, v.special) for k, v in added_decoder.items()))
        if len(added_decoder) <= 64
        else (len(added_decoder), hash(tuple((k, v.content) for k, v in added_decoder.items()))),
    )
    with _tokenizer_cache_lock:
        if cache_key in _tokenizer_cache:
            return _tokenizer_cache[cache_key]

    guard_bytes = [g.encode("utf-8") for g in meta["guards"] if g]
    n_guards = len(guard_bytes)
    if n_guards > 0:
        c_guard_strs = (ctypes.c_char_p * n_guards)(*guard_bytes)
        c_guard_lens = (ctypes.c_uint32 * n_guards)(*(len(b) for b in guard_bytes))
    else:
        c_guard_strs = None
        c_guard_lens = None

    resolved_mode = ctypes.c_int32(meta["pretok_mode"])
    handle = None
    local_json = _can_read_local_tokenizer_file(tokenizer, backend)
    if local_json is not None:
        handle = lib.halo_tok_create_from_file(
            local_json.encode("utf-8"),
            ctypes.c_int32(1 if meta["is_byte_level"] else 0),
            ctypes.c_int32(1 if meta["ignore_merges"] else 0),
            ctypes.c_int32(1 if meta["byte_fallback"] else 0),
            ctypes.c_int32(meta["pretok_mode"]),
            ctypes.c_int32(1 if meta["has_nfc"] else 0),
            ctypes.c_int32(1 if meta["fallback_non_ascii"] else 0),
            c_guard_strs,
            c_guard_lens,
            ctypes.c_uint32(n_guards),
            ctypes.c_int32(1 if meta["auto_space_nl"] else 0),
            ctypes.c_int32(max(1, num_threads)),
            ctypes.byref(resolved_mode),
        )
        if handle:
            candidate = NativeBpeTokenizer(lib, int(handle), int(resolved_mode.value))
            if _verify_native_tokenizer(candidate, backend, meta["guards"]):
                with _tokenizer_cache_lock:
                    _tokenizer_cache[cache_key] = candidate
                return candidate
            handle = None

    raw_json = backend.to_str().encode("utf-8")
    raw_buf = ctypes.create_string_buffer(raw_json, len(raw_json))
    handle = lib.halo_tok_create_from_bytes(
        ctypes.cast(raw_buf, ctypes.c_void_p),
        ctypes.c_uint64(len(raw_json)),
        ctypes.c_int32(1 if meta["is_byte_level"] else 0),
        ctypes.c_int32(1 if meta["ignore_merges"] else 0),
        ctypes.c_int32(1 if meta["byte_fallback"] else 0),
        ctypes.c_int32(meta["pretok_mode"]),
        ctypes.c_int32(1 if meta["has_nfc"] else 0),
        ctypes.c_int32(1 if meta["fallback_non_ascii"] else 0),
        c_guard_strs,
        c_guard_lens,
        ctypes.c_uint32(n_guards),
        ctypes.c_int32(1 if meta["auto_space_nl"] else 0),
        ctypes.c_int32(max(1, num_threads)),
        ctypes.byref(resolved_mode),
    )
    if not handle:
        with _tokenizer_cache_lock:
            _tokenizer_cache[cache_key] = None
        return None

    candidate = NativeBpeTokenizer(lib, int(handle), int(resolved_mode.value))
    if not _verify_native_tokenizer(candidate, backend, meta["guards"]):
        logger.warning("Native C++17 BPE tokenizer diverged on probe; falling back.")
        with _tokenizer_cache_lock:
            _tokenizer_cache[cache_key] = None
        return None

    with _tokenizer_cache_lock:
        _tokenizer_cache[cache_key] = candidate
    return candidate


def _fixed_width_elem_size(dtype: pa.DataType) -> int | None:
    if pa.types.is_int8(dtype) or pa.types.is_uint8(dtype):
        return 1
    if pa.types.is_int16(dtype) or pa.types.is_uint16(dtype) or pa.types.is_float16(dtype):
        return 2
    if pa.types.is_int32(dtype) or pa.types.is_uint32(dtype) or pa.types.is_float32(dtype):
        return 4
    if pa.types.is_int64(dtype) or pa.types.is_uint64(dtype) or pa.types.is_float64(dtype):
        return 8
    return None


def can_pack_arrow_table_native(table: pa.Table, strategy: str) -> bool:
    """Fast schema/availability precheck for :func:`pack_arrow_table_native`."""
    if strategy not in PACK_STRATEGY_CODES or table.num_columns == 0:
        return False
    if load_native_library() is None:
        return False
    first_is_large: bool | None = None
    for col in table.columns:
        ctype = col.type
        if not (pa.types.is_list(ctype) or pa.types.is_large_list(ctype)):
            return False
        is_large = pa.types.is_large_list(ctype)
        if first_is_large is None:
            first_is_large = is_large
        elif is_large != first_is_large:
            return False
        if _fixed_width_elem_size(ctype.value_type) is None:
            return False
        for chunk in col.chunks:
            if len(chunk) > 0 and (chunk.null_count > 0 or chunk.values.null_count > 0):
                return False
    return True


def pack_arrow_table_native(
    table: pa.Table,
    indices: pa.ChunkedArray | None,
    *,
    seq_length: int,
    batch_rows: int,
    strategy: str,
    num_threads: int,
) -> pa.Table | None:
    """Pack a list-column Arrow table via C++17 ``std::thread`` BFD/wrapped engine, or ``None`` if unsupported."""
    lib = load_native_library()
    if lib is None or strategy not in PACK_STRATEGY_CODES:
        return None
    if table.num_columns == 0 or seq_length <= 0:
        return None

    logical_rows = len(indices) if indices is not None else table.num_rows
    if logical_rows == 0:
        return None

    col_names = list(table.column_names)
    col_val_types: list[pa.DataType] = []
    col_is_large: list[bool] = []
    flat_views: list[_ArrowListColumnView] = []
    chunks_per_col: list[int] = []
    keepalive: list[Any] = [table]

    for col in table.columns:
        ctype = col.type
        if not (pa.types.is_list(ctype) or pa.types.is_large_list(ctype)):
            return None
        vtype = ctype.value_type
        esz = _fixed_width_elem_size(vtype)
        if esz is None:
            return None
        is_large = pa.types.is_large_list(ctype)
        col_val_types.append(vtype)
        col_is_large.append(is_large)
        n_valid_chunks = 0
        for chunk in col.chunks:
            if len(chunk) == 0:
                continue
            if chunk.null_count > 0 or chunk.values.null_count > 0:
                return None
            off_buf = chunk.buffers()[1]
            val_child = chunk.values
            val_buf = val_child.buffers()[1]
            if off_buf is None or val_buf is None:
                return None
            val_addr = val_buf.address + val_child.offset * esz
            keepalive.extend((chunk, off_buf, val_child, val_buf))
            flat_views.append(
                _ArrowListColumnView(
                    offsets=off_buf.address,
                    values=val_addr,
                    offset=chunk.offset,
                    length=len(chunk),
                    is_large=1 if is_large else 0,
                    elem_size=esz,
                )
            )
            n_valid_chunks += 1
        if n_valid_chunks == 0:
            return None
        chunks_per_col.append(n_valid_chunks)

    n_cols = len(col_names)
    c_views = (_ArrowListColumnView * len(flat_views))(*flat_views)
    c_counts = (ctypes.c_int32 * n_cols)(*chunks_per_col)

    idx_ptr: Any = None
    if indices is not None:
        idx_np = np.ascontiguousarray(indices.to_numpy(zero_copy_only=False), dtype=np.int64)
        keepalive.append(idx_np)
        idx_ptr = idx_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

    out_n_batches = ctypes.c_int32(0)
    sess_handle = lib.halo_pack_arrow(
        c_views,
        c_counts,
        ctypes.c_int32(n_cols),
        idx_ptr,
        ctypes.c_int64(logical_rows),
        ctypes.c_int32(seq_length),
        ctypes.c_int32(batch_rows),
        ctypes.c_int32(PACK_STRATEGY_CODES[strategy]),
        ctypes.c_int32(max(1, num_threads)),
        ctypes.c_int64(_MAX_BATCH_TOKENS),
        ctypes.byref(out_n_batches),
    )
    if not sess_handle:
        return None

    owner = _SessionOwner(lib.halo_pack_session_destroy, int(sess_handle))
    n_batches = int(out_n_batches.value)
    if n_batches == 0:
        empty_arrays = [
            pa.array([], type=pa.large_list(vt) if is_l else pa.list_(vt))
            for vt, is_l in zip(col_val_types, col_is_large, strict=True)
        ]
        empty_arrays.append(pa.array([], type=pa.list_(pa.int32())))
        return pa.Table.from_arrays(empty_arrays, names=[*col_names, "seq_lengths"])

    out_batches: list[pa.RecordBatch] = []
    for bi in range(n_batches):
        batch_arrays: list[pa.Array] = []
        sl_arr: pa.Array | None = None
        for ci in range(n_cols):
            col_bytes_p = ctypes.POINTER(ctypes.c_uint8)()
            col_nbytes = ctypes.c_uint64(0)
            roff_p = ctypes.POINTER(ctypes.c_int32)()
            n_rows = ctypes.c_uint64(0)
            sl_p = ctypes.POINTER(ctypes.c_int32)()
            n_sl = ctypes.c_uint64(0)
            sl_off_p = ctypes.POINTER(ctypes.c_int32)()
            lib.halo_pack_get_batch(
                ctypes.c_void_p(sess_handle),
                ctypes.c_int32(bi),
                ctypes.c_int32(ci),
                ctypes.byref(col_bytes_p),
                ctypes.byref(col_nbytes),
                ctypes.byref(roff_p),
                ctypes.byref(n_rows),
                ctypes.byref(sl_p),
                ctypes.byref(n_sl),
                ctypes.byref(sl_off_p),
            )
            nb = int(col_nbytes.value)
            nr = int(n_rows.value)
            vtype = col_val_types[ci]
            esz = _fixed_width_elem_size(vtype)
            assert esz is not None
            n_elems = nb // esz
            c_addr = ctypes.cast(col_bytes_p, ctypes.c_void_p).value or 0
            r_addr = ctypes.cast(roff_p, ctypes.c_void_p).value or 0
            val_buf = pa.foreign_buffer(c_addr, nb, base=owner) if nb > 0 else pa.py_buffer(b"")
            off_buf = pa.foreign_buffer(r_addr, (nr + 1) * 4, base=owner)
            off_arr = pa.Array.from_buffers(pa.int32(), nr + 1, [None, off_buf])
            if col_is_large[ci]:
                off_arr = off_arr.cast(pa.int64())
                val_arr = pa.Array.from_buffers(vtype, n_elems, [None, val_buf])
                batch_arrays.append(pa.LargeListArray.from_arrays(off_arr, val_arr))
            else:
                val_arr = pa.Array.from_buffers(vtype, n_elems, [None, val_buf])
                batch_arrays.append(pa.ListArray.from_arrays(off_arr, val_arr))
            if ci == 0:
                nsl = int(n_sl.value)
                s_addr = ctypes.cast(sl_p, ctypes.c_void_p).value or 0
                so_addr = ctypes.cast(sl_off_p, ctypes.c_void_p).value or 0
                sl_val_buf = pa.foreign_buffer(s_addr, nsl * 4, base=owner) if nsl > 0 else pa.py_buffer(b"")
                sl_off_buf = pa.foreign_buffer(so_addr, (nr + 1) * 4, base=owner)
                sl_off_arr = pa.Array.from_buffers(pa.int32(), nr + 1, [None, sl_off_buf])
                sl_val_arr = pa.Array.from_buffers(pa.int32(), nsl, [None, sl_val_buf])
                sl_arr = pa.ListArray.from_arrays(sl_off_arr, sl_val_arr)
        assert sl_arr is not None
        batch_arrays.append(sl_arr)
        out_batches.append(pa.record_batch(batch_arrays, names=[*col_names, "seq_lengths"]))

    return pa.Table.from_batches(out_batches)
