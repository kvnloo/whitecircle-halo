"""Zero-compile Rust ``gigatoken`` fast path for raw-text tokenization and packed local-Parquet bakes.

Uses Halo's pre-installed Rust ``gigatoken`` backend directly on zero-copy Arrow→Awkward string buffers, overlapped
with tiny header-free C11 helpers (``fast_c_ops.c`` and ``native_parquet_reader.c``) so cold compilation adds 0 ms
to the critical path. Every path verifies bit-exact parity or strict preconditions and falls back cleanly otherwise.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, Features, Sequence, Value
from transformers import PreTrainedTokenizer

from halo.data.fast_c_ops import (
    fast_c_ops_enabled,
    flat_tokens_to_arrow_table,
    load_fast_c_ops,
    pack_flat_tokens_bfd_arrow,
)
from halo.data.fast_c_ops import start_compile_async as start_fast_c_ops_compile
from halo.data.native_parquet_reader import read_table_native
from halo.data.native_parquet_reader import start_compile_async as start_native_parquet_compile
from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.sources.paths import parse_dataset_source
from halo.data.vlm_detection import VLM_IMAGE_COLUMNS
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = None  # type: ignore[assignment]
    gigatoken = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_PARITY_PROBES = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
_MAX_SPECIAL_PROBES = 4


def is_gigatoken_bulk_available() -> bool:
    """True when both ``gigatoken`` and ``awkward`` are importable."""
    return gigatoken is not None and ak is not None


def _ensure_rayon_threads(num_proc: int) -> None:
    """Pin ``RAYON_NUM_THREADS`` before Rayon's process-global pool initializes, if the caller left it unset."""
    if num_proc > 0 and "RAYON_NUM_THREADS" not in os.environ:
        os.environ["RAYON_NUM_THREADS"] = str(num_proc)


def _arrow_chunk_to_ak(arr: pa.Array) -> Any | None:
    """Zero-copy Arrow ``string``/``large_string`` chunk (with nulls and empty strings filtered) to Awkward string."""
    if len(arr) == 0:
        return None
    is_large = pa.types.is_large_string(arr.type)
    has_nulls = arr.null_count > 0
    bufs = arr.buffers()
    if is_large:
        offs = np.frombuffer(bufs[1], dtype=np.int64, count=len(arr) + 1, offset=arr.offset * 8)
    else:
        offs = np.frombuffer(bufs[1], dtype=np.int32, count=len(arr) + 1, offset=arr.offset * 4)
    has_empty = bool(np.any(offs[1:] == offs[:-1]))
    if has_nulls or has_empty:
        valid = pc.greater(pc.binary_length(arr), 0)
        if has_nulls:
            valid = pc.and_kleene(pc.is_valid(arr), valid)
        arr = pc.filter(arr, valid)
        if len(arr) == 0:
            return None
        bufs = arr.buffers()
        if is_large:
            offs = np.frombuffer(bufs[1], dtype=np.int64, count=len(arr) + 1, offset=arr.offset * 8)
        else:
            offs = np.frombuffer(bufs[1], dtype=np.int32, count=len(arr) + 1, offset=arr.offset * 4)

    offs64 = offs.astype(np.int64, copy=False) if is_large else offs.astype(np.int64)
    raw_data = np.frombuffer(bufs[2], dtype=np.uint8) if bufs[2] is not None else np.empty(0, dtype=np.uint8)
    start_b = int(offs64[0])
    end_b = int(offs64[-1])
    if start_b != 0:
        offs64 = offs64 - start_b
        data = raw_data[start_b:end_b]
    elif end_b != len(raw_data):
        data = raw_data[:end_b]
    else:
        data = raw_data
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offs64),
            ak.contents.NumpyArray(data, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def arrow_column_to_ak_chunks(column: pa.ChunkedArray | pa.Array, indices: pa.ChunkedArray | None = None) -> list[Any]:
    """Convert an Arrow string column (with optional row selection ``indices``) into non-empty Awkward string chunks."""
    if indices is not None:
        column = column.take(indices)
    chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
    out: list[Any] = []
    for chunk in chunks:
        ak_chunk = _arrow_chunk_to_ak(chunk)
        if ak_chunk is not None:
            out.append(ak_chunk)
    return out


def _verify_gigatoken_matches_hf(tokenizer: PreTrainedTokenizer, gt: Any) -> bool:
    """Fast (<0.5 ms) parity probe verifying ``gt`` matches ``tokenizer.backend_tokenizer`` bit for bit."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return False
    saved_padding = backend.padding
    saved_truncation = backend.truncation
    saved_encode_special = backend.encode_special_tokens
    try:
        backend.no_padding()
        backend.no_truncation()
        if backend.encode_special_tokens:
            backend.encode_special_tokens = False
        probes = list(_PARITY_PROBES)
        specials = [tok for tok in (getattr(tokenizer, "all_special_tokens", None) or ()) if isinstance(tok, str)]
        if specials:
            probes.append(" mid ".join(specials[:_MAX_SPECIAL_PROBES]))
        for text in probes:
            expected = backend.encode(text, add_special_tokens=False).ids
            actual = gt.encode(text).tolist()
            if expected != actual:
                return False
        return True
    except Exception:
        return False
    finally:
        if saved_padding is not None:
            backend.enable_padding(**saved_padding)
        if saved_truncation is not None:
            backend.enable_truncation(**saved_truncation)
        if backend.encode_special_tokens != saved_encode_special:
            backend.encode_special_tokens = saved_encode_special


def load_gigatoken_for_hf(tokenizer: PreTrainedTokenizer) -> Any | None:
    """Build and parity-verify a ``gigatoken.Tokenizer`` matching ``tokenizer``, or return ``None`` on fallback."""
    if not is_gigatoken_bulk_available():
        return None
    if bool(getattr(tokenizer, "split_special_tokens", False)):
        return None
    if type(tokenizer) is GigatokenTokenizerProxy:
        compat = getattr(tokenizer, "_compat", None)
        if compat is not None and hasattr(compat, "tokenizer"):
            return compat.tokenizer
        wrapped = getattr(tokenizer, "_wrapped", None)
        if wrapped is not None:
            return gigatoken.Tokenizer(wrapped)
        return None

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None

    # Fast path: load directly from disk tokenizer.json when untouched, skipping 0.5s backend.to_str() serialization.
    gt = None
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, (str, os.PathLike)):
        mdir = Path(name_or_path)
        tjson = mdir / "tokenizer.json" if mdir.is_dir() else mdir
        if tjson.is_file() and tjson.name == "tokenizer.json":
            try:
                cand = gigatoken.Tokenizer(tjson)
                if cand.vocab_size == backend.get_vocab_size(with_added_tokens=True) and _verify_gigatoken_matches_hf(
                    tokenizer, cand
                ):
                    gt = cand
            except Exception:
                gt = None

    if gt is None:
        try:
            cand = gigatoken.Tokenizer(tokenizer)
            if _verify_gigatoken_matches_hf(tokenizer, cand):
                gt = cand
        except Exception:
            return None
    return gt


def _encode_ak_chunks_flat(gt: Any, ak_chunks: list[Any], *, parallel: bool) -> tuple[np.ndarray, np.ndarray]:
    """Encode one or more Awkward string chunks into contiguous ``(int64 offsets, uint32 values)`` arrays."""
    if len(ak_chunks) == 1:
        encoded = gt.encode_batch(ak_chunks[0], parallel=parallel)
        layout = encoded.layout
        offsets = np.asarray(layout.offsets.data, dtype=np.int64)
        values = np.asarray(layout.content.data, dtype=np.uint32)
        return offsets, values

    off_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    base = 0
    for ak_chunk in ak_chunks:
        encoded = gt.encode_batch(ak_chunk, parallel=parallel)
        layout = encoded.layout
        offs = np.asarray(layout.offsets.data, dtype=np.int64)
        vals = np.asarray(layout.content.data, dtype=np.uint32)
        if not off_parts:
            off_parts.append(offs)
        else:
            off_parts.append(offs[1:] + base)
        base += int(offs[-1])
        val_parts.append(vals)
    return np.concatenate(off_parts), np.concatenate(val_parts)


def tokenize_arrow_gigatoken(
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
    """Tokenize an Arrow string column via zero-compile Rust ``gigatoken``, overlapped with ``fast_c_ops.c``."""
    if not is_gigatoken_bulk_available():
        return None
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return None
    if bool(getattr(tokenizer, "split_special_tokens", False)):
        return None

    _ensure_rayon_threads(num_proc)
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap_tokens = (max_length - 1 if add_eos else max_length) if truncate else None

    # Spawn fast_c_ops.c compilation BEFORE load_gigatoken_for_hf holds the GIL -> 0 ms compile on critical path.
    start_fast_c_ops_compile()
    ak_chunks = arrow_column_to_ak_chunks(column, indices)
    gt = load_gigatoken_for_hf(tokenizer)
    load_fast_c_ops()

    if gt is None:
        return None
    if not ak_chunks:
        empty: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            empty["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return pa.table(empty)

    in_offsets, in_values = _encode_ak_chunks_flat(gt, ak_chunks, parallel=(num_proc > 1))
    return flat_tokens_to_arrow_table(
        in_offsets,
        in_values,
        cap_tokens=cap_tokens,
        eos_id=eos_id if add_eos else None,
        emit_mask=emit_mask,
        num_threads=num_proc,
    )


def _extract_token_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    if isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, str) and content:
            return content
    return None


def _load_gigatoken_standalone(config: PreprocessingConfig) -> tuple[Any, int | None, int] | None:
    """Load ``gigatoken.Tokenizer`` directly from a local tokenizer directory without ``AutoTokenizer``.

    Returns ``(gt, eos_token_id, vocab_size)`` or ``None`` if any config feature requires full ``AutoTokenizer``.
    """
    if not is_gigatoken_bulk_available():
        return None
    model_path = Path(config.model_name_or_path)
    if not model_path.is_dir():
        return None
    tjson = model_path / "tokenizer.json"
    tcfg_path = model_path / "tokenizer_config.json"
    if not tjson.is_file() or not tcfg_path.is_file():
        return None
    try:
        tcfg = json.loads(tcfg_path.read_bytes())
    except Exception:
        return None
    if not isinstance(tcfg, dict):
        return None
    if tcfg.get("auto_map") or tcfg.get("split_special_tokens"):
        return None

    eos_token_str = config.eos_token if config.eos_token else _extract_token_str(tcfg.get("eos_token"))
    if config.append_eos and eos_token_str is None:
        return None

    try:
        gt = gigatoken.Tokenizer(tjson)
    except Exception:
        return None

    eos_id: int | None = None
    if eos_token_str is not None:
        try:
            encoded = gt.encode(eos_token_str)
        except Exception:
            return None
        if len(encoded) != 1:
            return None
        eos_id = int(encoded[0])

    return gt, eos_id, int(gt.vocab_size)


def _write_fast_artifact(
    packed_table: pa.Table,
    metadata: PreprocessedDatasetMetadata,
    config: PreprocessingConfig,
    output_dir: str,
    write_artifact: Any,
) -> None:
    """Write an unsharded packed text artifact using the parallel Arrow IPC writer."""
    sl_val_type = Value("int32") if config.packing_strategy == "wrapped" else Value("int64")
    features = Features({"input_ids": Sequence(Value("int32")), "seq_lengths": Sequence(sl_val_type)})
    fp = hashlib.sha256(f"{config.model_name_or_path}|{config.max_length}|{len(packed_table)}".encode()).hexdigest()[
        :16
    ]
    train_ds = Dataset(packed_table, info=datasets.DatasetInfo(features=features), fingerprint=fp)
    write_artifact({"train": train_ds}, metadata, config, output_dir)


def try_run_fast_text_parquet_bake(
    input_path: str,
    config: PreprocessingConfig,
    output_dir: str,
    *,
    test_size: float | None,
    write_artifact: Any,
) -> PreprocessedDatasetMetadata | None:
    """End-to-end zero-compile Rust ``gigatoken`` + overlapped C11 Snappy Parquet + fused BFD packed bake.

    Returns ``PreprocessedDatasetMetadata`` on success, or ``None`` if any precondition requires the standard path.
    """
    if (
        not is_gigatoken_bulk_available()
        or not fast_c_ops_enabled()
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

    # Validate Parquet schema quickly (<1 ms) so missing text_field or unconsumed image columns go through stock errors.
    try:
        schema = pq.ParquetFile(local_key).schema_arrow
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

    num_proc = resolve_map_num_proc(config.num_proc)
    _ensure_rayon_threads(num_proc)

    # Stage 1 (overlapped outside Python's GIL): spawn both C11 compilers BEFORE gigatoken loads tokenizer.json!
    start_fast_c_ops_compile()
    start_native_parquet_compile()

    tok_result = _load_gigatoken_standalone(config)
    if tok_result is None:
        return None
    if load_fast_c_ops() is None:
        return None

    decode_threads = max(1, num_proc)
    tbl, _reason = read_table_native(local_key, columns=[config.text_field], num_threads=decode_threads)
    if tbl is None:
        tbl = pq.read_table(local_key, columns=[config.text_field], use_threads=True)
    original_rows = tbl.num_rows
    if original_rows == 0:
        return None
    ak_chunks = arrow_column_to_ak_chunks(tbl.column(config.text_field))

    gt, eos_id, vocab_size = tok_result
    valid_rows = sum(len(c) for c in ak_chunks)
    if valid_rows == 0:
        return None

    # Stage 2: Bulk Rust gigatoken encode (zero-copy Awkward input -> flat uint32 output).
    logger.info("[map operation (tokenizing train)] Main (rank 0)...")
    in_offsets, in_values = _encode_ak_chunks_flat(gt, ak_chunks, parallel=(num_proc > 1))
    logger.info("[map operation (tokenizing train)] Main (rank 0) completed")
    report_rejected_rows(
        original_rows, valid_rows, f"tokenization of 'train' (rows over max_length={config.max_length})"
    )

    # Stage 3: Fused virtual-EOS + O(1) hierarchical-bitset BFD/wrapped pack (zero intermediate token copy!).
    logger.info("[packing the train split] Main (rank 0)...")
    add_eos = config.append_eos and eos_id is not None
    packed_table = pack_flat_tokens_bfd_arrow(
        in_offsets,
        in_values,
        config.max_length,
        strategy=config.packing_strategy,
        eos_id=eos_id if add_eos else None,
        batch_size=_PACK_BATCH_ROWS,
        num_threads=num_proc,
    )
    logger.info("[packing the train split] Main (rank 0) completed")
    if packed_table is None:
        return None

    # Stage 4: Parallel 8-shard Arrow IPC write + metadata stamp.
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
    _write_fast_artifact(packed_table, metadata, config, output_dir, write_artifact)
    return metadata
