"""Pure-C11 parallel BPE tokenization and fused L3-hot BFD/wrapped local-Parquet bake.

Parses ``tokenizer.json`` in parallel across CPU cores (~10-20 ms), verifies exact parity/config constraints,
runs branchless SIMD BPE directly into zero-copy chunked hugepage Arrow buffers (0 intermediate merge copy),
and fuses 1000-row-batch tokenization with O(1) hierarchical-bitset BFD packing for local Parquet bakes.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, Features, Sequence, Value
from transformers import PreTrainedTokenizer

from halo.data.native_data_lib import (
    ArrowStringChunkStruct,
    is_native_data_lib_loaded,
    load_native_data_lib,
    start_native_data_compile,
)
from halo.data.native_parquet_reader import read_table_native
from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.sources.paths import parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.env import env_flag

try:
    import orjson
except ImportError:
    orjson = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_NATIVE_BPE_ENV = "HALO_NATIVE_BPE_ENGINE"

_PARITY_PROBES: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog. 12345",
    'Hello, world! It\'s 12345 — "quoted" text\n\n  indented   spaces  \t\r\n',
    "aAb Aab AaB aNb !A !!a 's 'RE 've 'LL 'd 'M 't foo///\nbar",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥 日本語",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "a\u2581b literal spiece space",
)
_MAX_SPECIAL_PROBES = 4

# Reuse only a small fraction of a recent sample, debiting each admission.
# Larger jobs and bursts beyond this allowance always recheck live pressure.
_RAM_SAMPLE_TTL = 0.25
_RAM_MAX_CREDIT = 8 << 30
_ram_sample = threading.local()

_ONES_LOCK = threading.Lock()
_ONES_ARR: np.ndarray | None = None
_ONES_BUF: pa.Buffer | None = None


def _shared_ones_buffer(length: int) -> pa.Buffer:
    """Return an immutable int8 buffer of at least `length` ones for attention_mask chunks."""
    global _ONES_ARR, _ONES_BUF
    buf = _ONES_BUF
    if buf is not None and buf.size >= length:
        return buf
    with _ONES_LOCK:
        if _ONES_BUF is not None and _ONES_BUF.size >= length:
            return _ONES_BUF
        cap = max(1 << 20, _ONES_BUF.size * 2 if _ONES_BUF is not None else 0)
        while cap < length:
            cap *= 2
        arr = np.ones(cap, dtype=np.int8)
        arr.setflags(write=False)
        _ONES_ARR = arr
        _ONES_BUF = pa.py_buffer(arr)
        return _ONES_BUF


def native_bpe_enabled() -> bool:
    """Whether the pure-C11 native BPE engine is enabled."""
    return env_flag(_NATIVE_BPE_ENV, default=True)


def _loads_json_fast(raw: bytes) -> Any:
    if orjson is not None:
        return orjson.loads(raw)
    return json.loads(raw)


def _available_memory_bytes() -> int | None:
    limits: list[int] = []
    try:
        cg2_max = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if cg2_max.isdigit():
            cg2_cur = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
            limits.append(max(0, int(cg2_max) - cg2_cur))
    except OSError:
        pass
    try:
        cg1_max = int(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text().strip())
        if 0 < cg1_max < (1 << 60):
            cg1_cur = int(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes").read_text().strip())
            limits.append(max(0, cg1_max - cg1_cur))
    except (OSError, ValueError):
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    if limits:
        return min(limits)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return int(pages * psize)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _fits_ram_budget(estimated_bytes: int, *, multiplier: int) -> bool:
    if estimated_bytes <= 0:
        return True
    required = estimated_bytes * multiplier
    now = time.monotonic()
    if now < getattr(_ram_sample, "expires", 0.0) and required <= _ram_sample.credit:
        _ram_sample.credit -= required
        return True
    avail = _available_memory_bytes()
    _ram_sample.expires = now + _RAM_SAMPLE_TTL
    _ram_sample.credit = max(0, min(_RAM_MAX_CREDIT, avail // 8) - required) if avail is not None else 0
    return avail is None or required <= avail // 2


class _NativeHandleOwner:
    """Keeps a C11 result allocation alive while zero-copy Arrow buffers reference it."""

    __slots__ = ("_ptr", "_free_fn")

    def __init__(self, ptr: int, free_fn: Any) -> None:
        self._ptr = ptr
        self._free_fn = free_fn

    def __del__(self, _c_vp: Any = ctypes.c_void_p, _sup: Any = contextlib.suppress) -> None:
        ptr = self._ptr
        if ptr:
            self._ptr = 0
            with _sup(Exception):
                self._free_fn(_c_vp(ptr))


class NativeBpeModel:
    """Owns a compiled C11 ``HaloBpeModel`` instance parsed from ``tokenizer.json``."""

    def __init__(self, lib: ctypes.CDLL, ptr: int) -> None:
        self._lib = lib
        self._ptr = ptr
        self.mode = int(lib.halo_bpe_get_mode(ptr))
        self.vocab_size = int(lib.halo_bpe_get_vocab_size(ptr))
        self.has_complex_added = bool(lib.halo_bpe_has_complex_added(ptr))

    def __del__(self, _c_vp: Any = ctypes.c_void_p, _sup: Any = contextlib.suppress) -> None:
        ptr = getattr(self, "_ptr", 0)
        if ptr:
            self._ptr = 0
            with _sup(Exception):
                self._lib.halo_bpe_free(_c_vp(ptr))

    def lookup_token(self, token: str) -> int | None:
        raw = token.encode("utf-8")
        tid = int(self._lib.halo_bpe_lookup_token(self._ptr, raw, len(raw)))
        return tid if tid >= 0 else None

    def encode_one(self, text: str, *, split_special_tokens: bool = False) -> list[int] | None:
        raw = text.encode("utf-8")
        if not raw:
            return []
        cap = max(64, len(raw) + 16)
        buf = np.empty(cap, dtype=np.int32)
        n = int(
            self._lib.halo_bpe_encode_one(
                self._ptr,
                raw,
                len(raw),
                1 if split_special_tokens else 0,
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                cap,
            )
        )
        if n < -2:
            cap = -n
            buf = np.empty(cap, dtype=np.int32)
            n = int(
                self._lib.halo_bpe_encode_one(
                    self._ptr,
                    raw,
                    len(raw),
                    1 if split_special_tokens else 0,
                    buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    cap,
                )
            )
        if n < 0:
            return None
        return buf[:n].tolist()


def load_native_bpe_from_bytes(raw_json: bytes, *, num_threads: int = 16) -> NativeBpeModel | None:
    """Parse ``tokenizer.json`` bytes in parallel across ``num_threads`` C11 threads."""
    lib = load_native_data_lib(init_unicode=True)
    if lib is None or not raw_json:
        return None
    buf = np.frombuffer(raw_json, dtype=np.uint8)
    ptr = int(lib.halo_bpe_load_json(buf.ctypes.data, len(raw_json), max(1, num_threads)) or 0)
    if not ptr:
        return None
    return NativeBpeModel(lib, ptr)


def load_native_bpe_from_file(path: Path, *, num_threads: int = 16) -> NativeBpeModel | None:
    """Memory-map and parse a local ``tokenizer.json`` file in parallel across ``num_threads`` C11 threads."""
    lib = load_native_data_lib(init_unicode=True)
    if lib is None or not path.is_file():
        return None
    ptr = int(lib.halo_bpe_load_file(os.fsencode(path), max(1, num_threads)) or 0)
    if not ptr:
        return None
    return NativeBpeModel(lib, ptr)


def _has_unsupported_added_token_flags(added_decoder: dict[Any, Any]) -> bool:
    for entry in added_decoder.values():
        if isinstance(entry, dict):
            if any(entry.get(flag) is True for flag in ("single_word", "lstrip", "rstrip", "normalized")):
                return True
        elif not isinstance(entry, (str, bytes, list, tuple)) and any(
            getattr(entry, flag, False) is True for flag in ("single_word", "lstrip", "rstrip", "normalized")
        ):
            return True
    return False


def _verify_native_matches_backend(backend: Any, model: NativeBpeModel, *, split_special: bool) -> bool:
    if backend is None or model.has_complex_added:
        return False
    try:
        # get_vocab_size(True) materializes the entire vocabulary. Count |V ∪ A| as
        # |V| + |A − V| instead: a special token can already belong to the BPE model.
        added_decoder = backend.get_added_tokens_decoder()
        texts: list[str] = []
        special = bytearray()
        sample_added: list[str] = []
        base_token_id = backend.model.token_to_id
        vocab_size = backend.get_vocab_size(with_added_tokens=False)
        for token in added_decoder.values():
            if token.single_word or token.lstrip or token.rstrip or token.normalized:
                return False
            content = token.content
            texts.append(content)
            special.append(token.special)
            if base_token_id(content) is None:
                vocab_size += 1
            if content and len(sample_added) < _MAX_SPECIAL_PROBES:
                sample_added.append(content)
        if model.vocab_size != vocab_size:
            return False
    except Exception:
        return False

    saved_padding = backend.padding
    saved_truncation = backend.truncation
    saved_encode_special = backend.encode_special_tokens
    try:
        if saved_padding is not None:
            backend.no_padding()
        if saved_truncation is not None:
            backend.no_truncation()
        if bool(backend.encode_special_tokens) != split_special:
            backend.encode_special_tokens = split_special
        probes = list(_PARITY_PROBES)
        if sample_added:
            probes.append(" mid ".join(sample_added))
            probes.extend(f"foo{tok}bar" for tok in sample_added)
        encoded = backend.encode_batch_fast(probes, add_special_tokens=False)
        if len(encoded) != len(probes):
            return False
        texts.extend(probes)
        strings = pa.array(texts, type=pa.string())
        added_ids = pa.array(added_decoder.keys(), type=pa.int32())
        expected = pa.array([row.ids for row in encoded], type=pa.list_(pa.int32()))
        _, offsets, data = strings.buffers()
        added_buf = added_ids.buffers()[1]
        _, id_offsets, _, ids = expected.buffers()
        return bool(
            model._lib.halo_bpe_verify_batch(
                model._ptr,
                data.address if data is not None else 0,
                offsets.address if offsets is not None else 0,
                len(added_decoder),
                added_buf.address if added_buf is not None else 0,
                bytes(special),
                len(probes),
                id_offsets.address if id_offsets is not None else 0,
                ids.address if ids is not None else 0,
                int(split_special),
            )
        )
    except Exception:
        return False
    finally:
        if saved_padding is not None:
            backend.enable_padding(**saved_padding)
        if saved_truncation is not None:
            backend.enable_truncation(**saved_truncation)
        if backend.encode_special_tokens != saved_encode_special:
            backend.encode_special_tokens = saved_encode_special


def _load_native_bpe_for_hf(tokenizer: PreTrainedTokenizer, *, num_threads: int) -> NativeBpeModel | None:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    split_special = bool(getattr(tokenizer, "split_special_tokens", False))
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, (str, os.PathLike)):
        mdir = Path(name_or_path)
        tjson = mdir / "tokenizer.json" if mdir.is_dir() else mdir
        if tjson.is_file() and tjson.name == "tokenizer.json":
            cand = load_native_bpe_from_file(tjson, num_threads=num_threads)
            if cand is not None and _verify_native_matches_backend(backend, cand, split_special=split_special):
                return cand
            del cand  # Release the rejected model and its worker pool before rebuilding.
    try:
        raw = backend.to_str().encode("utf-8")
    except Exception:
        return None
    cand = load_native_bpe_from_bytes(raw, num_threads=num_threads)
    if cand is not None and _verify_native_matches_backend(backend, cand, split_special=split_special):
        return cand
    return None


def _build_arrow_string_chunks(
    column: pa.ChunkedArray | pa.Array,
) -> tuple[ctypes.Array[ArrowStringChunkStruct], list[Any]]:
    chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
    arr_t = ArrowStringChunkStruct * len(chunks)
    c_chunks = arr_t()
    keepalive: list[Any] = []
    for i, ch in enumerate(chunks):
        bufs = ch.buffers()
        null_buf, off_buf, data_buf = bufs[0], bufs[1], bufs[2]
        keepalive.extend((ch, null_buf, off_buf, data_buf))
        c_chunks[i].data_ptr = data_buf.address if data_buf is not None else 0
        c_chunks[i].offsets_ptr = off_buf.address if off_buf is not None else 0
        c_chunks[i].null_bitmap_ptr = null_buf.address if null_buf is not None else 0
        c_chunks[i].array_offset = ch.offset
        c_chunks[i].length = len(ch)
        c_chunks[i].is_large = 1 if pa.types.is_large_string(ch.type) else 0
    return c_chunks, keepalive


def tokenize_arrow_native_bpe(
    column: pa.ChunkedArray,
    tokenizer: PreTrainedTokenizer,
    *,
    max_length: int,
    append_eos: bool,
    truncate: bool,
    emit_mask: bool,
    indices: pa.ChunkedArray | None,
    num_proc: int,
) -> pa.Table | None:
    """Tokenize an Arrow string column via pure-C11 SIMD BPE into zero-copy chunked Arrow arrays."""
    if not native_bpe_enabled():
        return None
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return None
    est_bytes = column.nbytes
    if not _fits_ram_budget(est_bytes, multiplier=4):
        logger.debug("Skipping native C11 BPE fast path: %d bytes exceeds RAM budget", est_bytes)
        return None

    threads = max(1, num_proc)
    model = _load_native_bpe_for_hf(tokenizer, num_threads=threads)
    if model is None:
        return None

    eos_id = tokenizer.eos_token_id if (append_eos and tokenizer.eos_token_id is not None) else -1
    c_max_len = int(max_length) if truncate else 0
    split_special = 1 if bool(getattr(tokenizer, "split_special_tokens", False)) else 0

    c_chunks, keepalive = _build_arrow_string_chunks(column)

    idx_np: np.ndarray | None = None
    idx_ptr = None
    if indices is not None:
        idx_np = np.ascontiguousarray(indices.combine_chunks().to_numpy(zero_copy_only=False), dtype=np.int64)
        idx_ptr = idx_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        num_rows = len(idx_np)
    else:
        num_rows = len(column)

    lib = model._lib
    res_ptr = int(
        lib.halo_bpe_tokenize_arrow_chunked(
            model._ptr,
            c_chunks,
            len(c_chunks),
            idx_ptr,
            num_rows,
            int(eos_id),
            c_max_len,
            0,
            split_special,
            threads,
        )
        or 0
    )
    keepalive.clear()
    if not res_ptr:
        return None

    owner = _NativeHandleOwner(res_ptr, lib.halo_bpe_chunked_free)
    c_nchunks = ctypes.c_int64(0)
    c_rows = ctypes.c_int64(0)
    c_toks = ctypes.c_int64(0)
    status = int(
        lib.halo_bpe_chunked_info(res_ptr, ctypes.byref(c_nchunks), ctypes.byref(c_rows), ctypes.byref(c_toks))
    )
    if status != 0:
        return None

    if c_rows.value == 0:
        empty: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            empty["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(empty)

    raw_chunks: list[tuple[int, int, pa.Buffer, int]] = []
    max_toks = 0
    c_r = ctypes.c_int64(0)
    c_t = ctypes.c_int64(0)
    c_off_p = ctypes.c_void_p(0)
    c_val_p = ctypes.c_void_p(0)
    c_msk_p = ctypes.c_void_p(0)
    for k in range(c_nchunks.value):
        lib.halo_bpe_chunked_get_chunk(
            res_ptr,
            k,
            ctypes.byref(c_r),
            ctypes.byref(c_t),
            ctypes.byref(c_off_p),
            ctypes.byref(c_val_p),
            ctypes.byref(c_msk_p),
        )
        nrows_k = c_r.value
        ntoks_k = c_t.value
        if nrows_k <= 0:
            continue
        off_buf = pa.foreign_buffer(int(c_off_p.value), (nrows_k + 1) * 4, owner)
        val_addr = int(c_val_p.value) if ntoks_k > 0 else 0
        raw_chunks.append((nrows_k, ntoks_k, off_buf, val_addr))
        if ntoks_k > max_toks:
            max_toks = ntoks_k

    list_i32 = pa.list_(pa.int32())
    list_i8 = pa.list_(pa.int8())
    empty_i32 = pa.array([], type=pa.int32()) if any(nt == 0 for _, nt, _, _ in raw_chunks) else None
    ones_buf = _shared_ones_buffer(max_toks) if emit_mask and max_toks > 0 else None
    empty_i8 = pa.array([], type=pa.int8()) if emit_mask and any(nt == 0 for _, nt, _, _ in raw_chunks) else None

    ids_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    for nrows_k, ntoks_k, off_buf, val_addr in raw_chunks:
        if ntoks_k > 0:
            val_buf = pa.foreign_buffer(val_addr, ntoks_k * 4, owner)
            val_arr = pa.Array.from_buffers(pa.int32(), ntoks_k, [None, val_buf])
        else:
            val_arr = empty_i32
        ids_chunks.append(pa.Array.from_buffers(list_i32, nrows_k, [None, off_buf], children=[val_arr]))
        if emit_mask:
            if ntoks_k > 0:
                assert ones_buf is not None
                msk_arr = pa.Array.from_buffers(pa.int8(), ntoks_k, [None, ones_buf.slice(0, ntoks_k)])
            else:
                msk_arr = empty_i8
            mask_chunks.append(pa.Array.from_buffers(list_i8, nrows_k, [None, off_buf], children=[msk_arr]))

    cols: dict[str, Any] = {"input_ids": pa.chunked_array(ids_chunks, type=list_i32)}
    if emit_mask:
        cols["attention_mask"] = pa.chunked_array(mask_chunks, type=list_i8)
    return pa.table(cols)


# ---------------------------------------------------------------------------
# Fused Local-Parquet Text Bake (C11 Parquet -> Fused Tokenize+BFD -> Arrow IPC)
# ---------------------------------------------------------------------------


def _extract_token_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str) and content:
            return content
    return None


def _validate_standalone_config(
    config: PreprocessingConfig,
) -> tuple[Path, dict[str, Any], str | None] | None:
    """Strictly validate local tokenizer_config.json / special_tokens_map.json before bypassing AutoTokenizer."""
    if config.pad_token or config.bos_token or config.chat_template:
        return None
    model_path = Path(config.model_name_or_path)
    if not model_path.is_dir():
        return None
    tjson = model_path / "tokenizer.json"
    tcfg_path = model_path / "tokenizer_config.json"
    if not tjson.is_file() or not tcfg_path.is_file():
        return None
    try:
        tcfg = _loads_json_fast(tcfg_path.read_bytes())
    except Exception:
        return None
    if not isinstance(tcfg, dict):
        return None
    if any(
        tcfg.get(k) for k in ("auto_map", "split_special_tokens", "add_prefix_space", "add_bos_token", "add_eos_token")
    ):
        return None
    cfg_added = tcfg.get("added_tokens_decoder")
    if isinstance(cfg_added, dict) and _has_unsupported_added_token_flags(cfg_added):
        return None

    smap_eos: str | None = None
    smap_path = model_path / "special_tokens_map.json"
    if smap_path.is_file():
        try:
            smap = _loads_json_fast(smap_path.read_bytes())
        except Exception:
            return None
        if not isinstance(smap, dict) or _has_unsupported_added_token_flags(smap):
            return None
        smap_eos = _extract_token_str(smap.get("eos_token"))

    tcfg_eos = _extract_token_str(tcfg.get("eos_token"))
    if smap_eos is not None and tcfg_eos is not None and smap_eos != tcfg_eos:
        return None
    eos_token_str = config.eos_token if config.eos_token else (tcfg_eos or smap_eos)
    if config.append_eos and eos_token_str is None:
        return None
    return tjson, tcfg, eos_token_str


def _verify_standalone_model_against_config(
    model: NativeBpeModel,
    tcfg: dict[str, Any],
    eos_token_str: str | None,
) -> tuple[int | None, int] | None:
    """Verify every added/extra/EOS token declared in tokenizer_config.json matches the C11 model exactly."""
    if model.has_complex_added:
        return None
    cfg_added = tcfg.get("added_tokens_decoder")
    if isinstance(cfg_added, dict):
        for tid_str, entry in cfg_added.items():
            content = _extract_token_str(entry)
            if content is None:
                return None
            actual_id = model.lookup_token(content)
            if actual_id is None or (str(tid_str).isdigit() and actual_id != int(tid_str)):
                return None
    extra_spec = tcfg.get("extra_special_tokens")
    if isinstance(extra_spec, list):
        for item in extra_spec:
            tok = _extract_token_str(item)
            if tok is not None and model.lookup_token(tok) is None:
                return None
    elif isinstance(extra_spec, dict):
        for item in extra_spec.values():
            tok = _extract_token_str(item)
            if tok is not None and model.lookup_token(tok) is None:
                return None

    eos_id: int | None = None
    if eos_token_str is not None:
        enc = model.encode_one(eos_token_str, split_special_tokens=False)
        if enc is None or len(enc) != 1:
            return None
        eos_id = int(enc[0])
    return eos_id, model.vocab_size


def _overflow_mode(strategy: str) -> int:
    if strategy == "bfd":
        return 0
    if strategy == "bfd_split":
        return 1
    if strategy == "wrapped":
        return 2
    raise ValueError(f"Unsupported packing strategy: {strategy!r}")


def try_run_native_text_parquet_bake(
    input_path: str,
    config: PreprocessingConfig,
    output_dir: str,
    *,
    test_size: float | None,
    write_artifact: Any,
) -> PreprocessedDatasetMetadata | None:
    """End-to-end pure-C11 local-Parquet -> fused 1000-row-batch Tokenize+BFD Pack -> parallel Arrow IPC bake."""
    if (
        not native_bpe_enabled()
        or config.is_vlm
        or config.mode != "text"
        or not config.pack_sequences
        or config.train_on_completions_only
        or test_size is not None
        or config.num_shards != 1
        or config.packing_strategy not in ("bfd", "bfd_split", "wrapped")
        or config.chat_template
        or config.reasoning_effort_field
    ):
        return None

    source_type, _bucket, local_key = parse_dataset_source(input_path)
    if source_type != "local" or not local_key.endswith(".parquet") or not os.path.isfile(local_key):
        return None

    try:
        pf = pq.ParquetFile(local_key)
        schema = pf.schema_arrow
    except Exception:
        return None
    col_names = set(schema.names)
    if config.text_field not in col_names:
        return None
    if any(img_col in col_names for img_col in VLM_IMAGE_COLUMNS):
        return None
    text_type = schema.field(config.text_field).type
    if not (pa.types.is_string(text_type) or pa.types.is_large_string(text_type)):
        return None
    col_idx = schema.get_field_index(config.text_field)
    meta = pf.metadata
    est_uncompressed = sum(
        meta.row_group(rg).column(col_idx).total_uncompressed_size for rg in range(meta.num_row_groups)
    )
    if not _fits_ram_budget(est_uncompressed, multiplier=6):
        logger.debug("Skipping native fused parquet bake: %d uncompressed bytes exceeds RAM budget", est_uncompressed)
        return None

    validated = _validate_standalone_config(config)
    if validated is None:
        return None
    tjson, tcfg, eos_token_str = validated
    start_native_data_compile()

    num_proc = resolve_map_num_proc(config.num_proc)
    threads = max(1, num_proc)
    pq_threads = min(threads, max(4, threads - 6)) if (threads >= 8 and not is_native_data_lib_loaded()) else threads

    def _read_text_column() -> pa.Table:
        res_tbl, _reason = read_table_native(
            local_key,
            columns=[config.text_field],
            num_threads=pq_threads,
            zero_copy_chunks=True,
        )
        if res_tbl is None:
            res_tbl = pq.read_table(local_key, columns=[config.text_field], use_threads=True)
        return res_tbl

    # Stage 1: Load 2-stage C11 lib, parse tokenizer.json, and Snappy-decode Parquet overlapped.
    with ThreadPoolExecutor(max_workers=1) as pq_pool:
        pq_fut = pq_pool.submit(_read_text_column)
        model = load_native_bpe_from_file(tjson, num_threads=threads)
        if model is None:
            pq_fut.cancel()
            return None
        verified = _verify_standalone_model_against_config(model, tcfg, eos_token_str)
        if verified is None:
            pq_fut.cancel()
            return None
        eos_id, vocab_size = verified
        tbl = pq_fut.result()
    original_rows = tbl.num_rows
    if original_rows == 0:
        return None

    # Stage 2+3: Fused 1000-row-batch Tokenize + Virtual-EOS + L3-Hot O(1) Bitset BFD Pack (zero 418 MB intermediate!).
    logger.info("[map operation (tokenizing train)] Main (rank 0)...")
    c_chunks, keepalive = _build_arrow_string_chunks(tbl.column(config.text_field))
    add_eos = config.append_eos and eos_id is not None
    mode = _overflow_mode(config.packing_strategy)
    lib = model._lib
    res_ptr = int(
        lib.halo_bpe_tokenize_and_pack_bfd(
            model._ptr,
            c_chunks,
            len(c_chunks),
            original_rows,
            int(eos_id) if add_eos else -1,
            int(config.max_length),
            mode,
            int(_PACK_BATCH_ROWS),
            threads,
        )
        or 0
    )
    keepalive.clear()
    if not res_ptr:
        return None

    owner = _NativeHandleOwner(res_ptr, lib.halo_bpe_fused_pack_free)
    c_nb = ctypes.c_int64(0)
    c_bins = ctypes.c_int64(0)
    c_elems = ctypes.c_int64(0)
    c_valid = ctypes.c_int64(0)
    status = int(
        lib.halo_bpe_fused_pack_info(
            res_ptr, ctypes.byref(c_nb), ctypes.byref(c_bins), ctypes.byref(c_elems), ctypes.byref(c_valid)
        )
    )
    if status != 0 or c_valid.value == 0:
        return None
    logger.info("[map operation (tokenizing train)] Main (rank 0) completed")
    report_rejected_rows(
        original_rows, int(c_valid.value), f"tokenization of 'train' (rows over max_length={config.max_length})"
    )

    logger.info("[packing the train split] Main (rank 0)...")
    sl_pa_type = pa.int32() if mode == 2 else pa.int64()
    sl_elem_bytes = 4 if mode == 2 else 8
    ids_chunks: list[pa.Array] = []
    sl_chunks: list[pa.Array] = []
    c_b = ctypes.c_int64(0)
    c_e = ctypes.c_int64(0)
    c_f = ctypes.c_int64(0)
    c_io = ctypes.c_void_p(0)
    c_iv = ctypes.c_void_p(0)
    c_so = ctypes.c_void_p(0)
    c_sv = ctypes.c_void_p(0)
    for bi in range(c_nb.value):
        lib.halo_bpe_fused_pack_get_batch(
            res_ptr,
            bi,
            ctypes.byref(c_b),
            ctypes.byref(c_e),
            ctypes.byref(c_f),
            ctypes.byref(c_io),
            ctypes.byref(c_iv),
            ctypes.byref(c_so),
            ctypes.byref(c_sv),
        )
        nbins = c_b.value
        if nbins <= 0:
            continue
        nelems = c_e.value
        nfrags = c_f.value
        io_buf = pa.foreign_buffer(int(c_io.value), (nbins + 1) * 4, owner)
        iv_buf = pa.foreign_buffer(int(c_iv.value), nelems * 4, owner)
        iv_arr = pa.Array.from_buffers(pa.int32(), nelems, [None, iv_buf])
        ids_chunks.append(pa.Array.from_buffers(pa.list_(pa.int32()), nbins, [None, io_buf], children=[iv_arr]))

        so_buf = pa.foreign_buffer(int(c_so.value), (nbins + 1) * 4, owner)
        sv_buf = pa.foreign_buffer(int(c_sv.value), nfrags * sl_elem_bytes, owner)
        sv_arr = pa.Array.from_buffers(sl_pa_type, nfrags, [None, sv_buf])
        sl_chunks.append(pa.Array.from_buffers(pa.list_(sl_pa_type), nbins, [None, so_buf], children=[sv_arr]))

    packed_table = pa.table(
        {
            "input_ids": pa.chunked_array(ids_chunks, type=pa.list_(pa.int32())),
            "seq_lengths": pa.chunked_array(sl_chunks, type=pa.list_(sl_pa_type)),
        }
    )
    logger.info("[packing the train split] Main (rank 0) completed")

    # Stage 4: Parallel 8-shard Arrow IPC write + metadata stamp.
    sl_val_type = Value("int32") if mode == 2 else Value("int64")
    features = Features({"input_ids": Sequence(Value("int32")), "seq_lengths": Sequence(sl_val_type)})
    fp = hashlib.sha256(
        f"{config.model_name_or_path}|{config.max_length}|{packed_table.num_rows}".encode()
    ).hexdigest()[:16]
    train_ds = Dataset(packed_table, info=datasets.DatasetInfo(features=features), fingerprint=fp)
    metadata = PreprocessedDatasetMetadata(
        model_name=config.model_name_or_path,
        tokenizer_vocab_size=vocab_size,
        rendered_chat_template=None,
        eos_token_ids=None,
        final_turn_closer_ids=None,
        max_length=config.max_length,
        packed=True,
        packing_strategy=config.packing_strategy,
        train_on_completions_only=False,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=config.num_shards,
        total_train_examples=packed_table.num_rows,
        total_test_examples=0,
        config=asdict(config),
    )
    write_artifact({"train": train_ds}, metadata, config, output_dir)
    return metadata
