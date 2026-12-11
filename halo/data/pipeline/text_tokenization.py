"""Fast parallel raw-text tokenization to compact int32 Arrow tables, preserving exact HF tokenizer IDs."""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing as mp
import os
import re
import shutil
import struct
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import tokenizers
from datasets import Dataset, Features, Sequence, Value
from datasets.table import MemoryMappedTable, concat_tables
from transformers import PreTrainedTokenizer

from halo.data.pipeline.coordinated_map import ensure_cache_dir, run_load_rank_first
from halo.data.pipeline.map_cache_key import map_cache_file_name, stamp_cache_key
from halo.data.pipeline.native_text_engine import resolve_native_tokenizer
from halo.env import env_flag, env_pinned
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

# Fast-path switch; 0 routes text bakes through the standard datasets.map batch path.
_FAST_TEXT_ENV = "HALO_FAST_TEXT_TOKENIZATION"
# Below this row count fork startup costs more than in-process encoding.
_MIN_FORK_ROWS = 256
# Sample rows used to pre-warm the shared COW piece cache before fork().
_PREWARM_SAMPLE_ROWS = 200
# Flush an Arrow record batch before int32 list offsets can overflow (~2B tokens).
_MAX_BATCH_TOKENS = 1_500_000_000
# Pieces per worker chunk multiplier over worker count for balanced scheduling.
_CHUNKS_PER_WORKER = 2

_O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_QWEN2_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_CL100K_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

_ASCII_REGEX_BY_PATTERN: dict[str, re.Pattern[str]] = {
    _O200K_PATTERN: re.compile(
        r" ?[a-z]+(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])?"
        r"|[^\r\nA-Za-z0-9]?(?:[A-Z]*[a-z]+|[A-Z]+)(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])?"
        r"|[0-9]{1,3}"
        r"| ?[^\sA-Za-z0-9]+[\r\n/]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+",
        re.ASCII,
    ),
    _TEKKEN_PATTERN: re.compile(
        r" ?[a-z]+"
        r"|[^\r\nA-Za-z0-9]?(?:[A-Z]*[a-z]+|[A-Z]+)"
        r"|[0-9]"
        r"| ?[^\sA-Za-z0-9]+[\r\n/]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+",
        re.ASCII,
    ),
    _QWEN2_PATTERN: re.compile(
        r"(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])"
        r"|[^\r\nA-Za-z0-9]?[A-Za-z]+"
        r"|[0-9]"
        r"| ?[^\sA-Za-z0-9]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+",
        re.ASCII,
    ),
    _CL100K_PATTERN: re.compile(
        r"(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])"
        r"|[^\r\nA-Za-z0-9]?[A-Za-z]+"
        r"|[0-9]{1,3}"
        r"| ?[^\sA-Za-z0-9]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+",
        re.ASCII,
    ),
}

_SPIECE_SPACE = "\u2581"
_SPACE_NL_PIECE_RE = re.compile(r"\n+| *[^ \n]+| +")
_SPACE_NL_ASCII_PIECE_RE = re.compile(r"\n+| *[A-Za-z]+| *[0-9]| *[^ A-Za-z0-9\n]+| +", re.ASCII)
_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]+")

_PLAN_PROBES = (
    'Hello, world! It\'s 12345 — "quoted" text\n\n  indented   spaces  \t\r\n',
    "aAb Aab AaB aNb !A !!a 's 'RE foo///\nbar",
    "cafe\u0301 na\u00efve \u65e5\u672c\u8a9e and plain ASCII words around it",
)

# Inherited read-only by forked workers; cleared in finally after every call.
_worker_state: dict[str, Any] = {}


@dataclass(frozen=True)
class _PiecePlan:
    """How raw text splits into independent cacheable pieces for one fast BPE tokenizer."""

    mode: str  # "ascii_split" | "space_nl_split" | "space_nl_ascii_split" | "direct_batch"
    piece_re: re.Pattern[str] | None
    added_re: re.Pattern[str] | None
    fallback_non_ascii: bool = False


def fast_text_tokenization_enabled() -> bool:
    """Whether the direct Arrow-native text tokenization fast path is active."""
    return env_flag(_FAST_TEXT_ENV, default=True)


def _build_trie_regex(words: list[str]) -> re.Pattern[str] | None:
    """Prefix-trie regex matching any word in ``words`` in linear scan time even for 1,000+ added tokens."""
    trie: dict[str, Any] = {}
    for word in words:
        if not word:
            continue
        node = trie
        for ch in word:
            node = node.setdefault(ch, {})
        node[""] = True
    if not trie:
        return None

    def _emit(node: dict[str, Any]) -> str:
        has_end = "" in node
        children = {k: v for k, v in node.items() if k != ""}
        if not children:
            return ""
        if len(children) == 1 and not has_end:
            ch, sub = next(iter(children.items()))
            return re.escape(ch) + _emit(sub)
        alts: list[str] = []
        singles: list[str] = []
        for ch, sub in sorted(children.items()):
            sub_re = _emit(sub)
            if not sub_re:
                singles.append(ch)
            else:
                alts.append(re.escape(ch) + sub_re)
        if singles:
            if len(singles) == 1:
                alts.append(re.escape(singles[0]))
            else:
                alts.append("[" + "".join(re.escape(c) for c in singles) + "]")
        body = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        return f"(?:{body})?" if has_end else body

    return re.compile(_emit(trie))


def _is_byte_level_split_pretokenizer(pre_tokenizer: Any) -> str | None:
    """Return the split regex pattern when ``pre_tokenizer`` is ``Sequence([Split(Isolated), ByteLevel(no-regex)])``."""
    if not isinstance(pre_tokenizer, dict) or pre_tokenizer.get("type") != "Sequence":
        return None
    parts = pre_tokenizer.get("pretokenizers")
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


def _resolve_space_nl_plan(cfg: dict[str, Any]) -> tuple[str, list[str]] | None:
    """Return ``(mode, extra_guards)`` for SentencePiece-style BPE replacing ``' '`` with ``'\\u2581'`` whose vocab
    merges across ``'\\u2581'`` or ``'\\n'`` at most on a small guardable token set, else ``None``."""
    normalizer = cfg.get("normalizer")
    if normalizer != {"type": "Replace", "pattern": {"String": " "}, "content": _SPIECE_SPACE}:
        return None
    pre = cfg.get("pre_tokenizer")
    if pre is not None:
        if not isinstance(pre, dict) or pre.get("type") != "Split" or pre.get("invert", False):
            return None
        if pre.get("pattern") != {"String": " "}:
            return None
    model = cfg["model"]
    if model.get("fuse_unk") and not model.get("byte_fallback"):
        return None
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        return None
    extra_guards: list[str] = []
    ascii_subsplit = True
    for token in vocab:
        crosses_space = _SPIECE_SPACE in token[1:] and set(token) != {_SPIECE_SPACE}
        crosses_nl = "\n" in token and len(token) > 1 and set(token) != {"\n"}
        if crosses_space or crosses_nl:
            extra_guards.append(token.replace(_SPIECE_SPACE, " "))
            if len(extra_guards) > 64:
                return None
            continue
        if ascii_subsplit and len(token) > 1 and not (token.startswith("<") or token.startswith("[")):
            rest = token[1:] if token.startswith(_SPIECE_SPACE) else token
            if rest.isascii() and len(rest) > 1:
                has_alpha = any(ch.isalpha() for ch in rest)
                has_non_alpha = any(not ch.isalpha() for ch in rest)
                if (has_alpha and has_non_alpha) or any(ch.isdigit() for ch in rest):
                    ascii_subsplit = False
    mode = "space_nl_ascii_split" if ascii_subsplit else "space_nl_split"
    return mode, extra_guards


def _split_space_nl_pieces(text: str, *, ascii_subsplit: bool) -> list[str]:
    """Split SentencePiece-style BPE text into cacheable pieces without crossing any vocab merge boundary."""
    if not ascii_subsplit:
        return _SPACE_NL_PIECE_RE.findall(text)
    if text.isascii() and "<" not in text and "[" not in text:
        return _SPACE_NL_ASCII_PIECE_RE.findall(text)
    out: list[str] = []
    extend = out.extend
    append = out.append
    sub_findall = _SPACE_NL_ASCII_PIECE_RE.findall
    for piece in _SPACE_NL_PIECE_RE.findall(text):
        if piece.isascii() and "<" not in piece and "[" not in piece:
            extend(sub_findall(piece))
        else:
            append(piece)
    return out


def _split_non_ascii_segments(text: str) -> list[tuple[bool, str]]:
    """Split ``text`` into ``(is_ascii, slice)`` segments cut only at ``(?<=[A-Za-z])(?= [A-Za-z])`` boundaries,
    which no ByteLevel regex branch or NFC normalizer can cross."""
    length = len(text)
    bad: list[tuple[int, int]] = []
    for match in _NON_ASCII_RE.finditer(text):
        start, end = match.start(), match.end()
        left = 0
        pos = text.rfind(" ", 0, start)
        while pos >= 1:
            if (
                text[pos - 1].isascii()
                and text[pos - 1].isalpha()
                and pos + 1 < length
                and text[pos + 1].isascii()
                and text[pos + 1].isalpha()
            ):
                left = pos
                break
            pos = text.rfind(" ", 0, pos)
        right = length
        pos = text.find(" ", end)
        while pos != -1 and pos + 1 < length:
            if (
                pos >= 1
                and text[pos - 1].isascii()
                and text[pos - 1].isalpha()
                and text[pos + 1].isascii()
                and text[pos + 1].isalpha()
            ):
                right = pos
                break
            pos = text.find(" ", pos + 1)
        if bad and left <= bad[-1][1]:
            bad[-1] = (bad[-1][0], max(bad[-1][1], right))
        else:
            bad.append((left, right))

    segments: list[tuple[bool, str]] = []
    cursor = 0
    for start, end in bad:
        if cursor < start:
            segments.append((True, text[cursor:start]))
        segments.append((False, text[start:end]))
        cursor = end
    if cursor < length:
        segments.append((True, text[cursor:length]))
    return segments


def _encode_probe_with_plan(
    backend: tokenizers.Tokenizer, plan: _PiecePlan, text: str, cache: dict[str, bytes]
) -> list[int]:
    """Encode a single probe string through ``plan`` to verify exact ID equality against ``backend``."""
    if plan.added_re is not None and plan.added_re.search(text) is not None:
        return backend.encode(text, add_special_tokens=False).ids
    if plan.mode in ("space_nl_split", "space_nl_ascii_split"):
        if _SPIECE_SPACE in text:
            return backend.encode(text, add_special_tokens=False).ids
        pieces = _split_space_nl_pieces(text, ascii_subsplit=plan.mode == "space_nl_ascii_split")
        out: list[int] = []
        for piece in pieces:
            out.extend(backend.encode(piece, add_special_tokens=False).ids)
        return out
    if plan.mode == "ascii_split":
        assert plan.piece_re is not None
        out = []
        if text.isascii():
            for piece in plan.piece_re.findall(text):
                out.extend(backend.encode(piece, add_special_tokens=False).ids)
            return out
        if plan.fallback_non_ascii:
            return backend.encode(text, add_special_tokens=False).ids
        for is_ascii, seg in _split_non_ascii_segments(text):
            if is_ascii:
                for piece in plan.piece_re.findall(seg):
                    out.extend(backend.encode(piece, add_special_tokens=False).ids)
            else:
                out.extend(backend.encode(seg, add_special_tokens=False).ids)
        return out
    return backend.encode(text, add_special_tokens=False).ids


def _resolve_piece_plan(backend: tokenizers.Tokenizer) -> _PiecePlan:
    """Inspect ``backend``'s serialized config and choose a verified piece-splitting plan, else ``direct_batch``."""
    fallback = _PiecePlan(mode="direct_batch", piece_re=None, added_re=None)
    try:
        cfg = json.loads(backend.to_str())
    except Exception:
        return fallback
    model = cfg.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE" or model.get("dropout") is not None:
        return fallback
    if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
        return fallback

    added_entries = [
        entry
        for entry in cfg.get("added_tokens", [])
        if isinstance(entry, dict) and isinstance(entry.get("content"), str) and entry["content"]
    ]
    added_words = [entry["content"] for entry in added_entries]
    added_re = _build_trie_regex(added_words)
    has_non_ascii_normalized_added = any(
        entry.get("normalized", False) and not entry["content"].isascii() for entry in added_entries
    )

    candidate: _PiecePlan | None = None
    normalizer = cfg.get("normalizer")
    if normalizer is None or normalizer == {"type": "NFC"}:
        regex_pattern = _is_byte_level_split_pretokenizer(cfg.get("pre_tokenizer"))
        if regex_pattern is not None and regex_pattern in _ASCII_REGEX_BY_PATTERN:
            candidate = _PiecePlan(
                mode="ascii_split",
                piece_re=_ASCII_REGEX_BY_PATTERN[regex_pattern],
                added_re=added_re,
                fallback_non_ascii=normalizer is not None and has_non_ascii_normalized_added,
            )
    else:
        space_plan = _resolve_space_nl_plan(cfg)
        if space_plan is not None:
            space_mode, extra_guards = space_plan
            norm_guards = [
                entry["content"].replace(_SPIECE_SPACE, " ")
                for entry in added_entries
                if entry.get("normalized", False) and _SPIECE_SPACE in entry["content"]
            ]
            all_guards = extra_guards + norm_guards
            piece_re = _SPACE_NL_ASCII_PIECE_RE if space_mode == "space_nl_ascii_split" else _SPACE_NL_PIECE_RE
            plan_added_re = _build_trie_regex(added_words + all_guards) if all_guards else added_re
            candidate = _PiecePlan(mode=space_mode, piece_re=piece_re, added_re=plan_added_re)
    if candidate is None:
        return fallback

    for probe in _PLAN_PROBES:
        expected = backend.encode(probe, add_special_tokens=False).ids
        actual = _encode_probe_with_plan(backend, candidate, probe, {})
        if actual != expected:
            logger.warning("Piece-cache plan diverged on tokenizer probe; using direct batch encoding instead.")
            return fallback
    return candidate


def _prewarm_piece_cache(
    column: pa.ChunkedArray,
    indices: pa.ChunkedArray | None,
    backend: tokenizers.Tokenizer,
    plan: _PiecePlan,
) -> dict[str, bytes]:
    """Encode frequent pieces from a strided sample before ``fork()`` so workers share them copy-on-write."""
    logical_len = len(indices) if indices is not None else len(column)
    if plan.mode == "direct_batch" or plan.piece_re is None or logical_len == 0:
        return {}
    sample_n = min(_PREWARM_SAMPLE_ROWS, logical_len)
    stride = max(1, logical_len // sample_n)
    sample_pos = list(range(0, logical_len, stride))[:sample_n]
    take_idx = indices.take(sample_pos) if indices is not None else sample_pos
    texts = column.take(take_idx).to_pylist()
    findall = plan.piece_re.findall
    sp_search = plan.added_re.search if plan.added_re is not None else None
    unique_pieces: set[str] = set()
    update = unique_pieces.update
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        if sp_search is not None and sp_search(text) is not None:
            continue
        if plan.mode == "ascii_split":
            if text.isascii():
                update(findall(text))
        elif _SPIECE_SPACE not in text:
            update(_split_space_nl_pieces(text, ascii_subsplit=plan.mode == "space_nl_ascii_split"))
    if not unique_pieces:
        return {}
    piece_list = list(unique_pieces)
    pack = struct.pack
    cache: dict[str, bytes] = {}
    for piece, enc in zip(piece_list, backend.encode_batch_fast(piece_list, add_special_tokens=False), strict=True):
        ids = enc.ids
        cache[piece] = pack(f"<{len(ids)}i", *ids)
    return cache


def _byte_balanced_ranges(
    column: pa.ChunkedArray, indices: pa.ChunkedArray | None, n_chunks: int
) -> list[tuple[int, int, int]]:
    """Partition logical rows into up to ``n_chunks`` contiguous ``(chunk_idx, start, length)`` slices of near-equal
    UTF-8 byte volume."""
    total_rows = len(indices) if indices is not None else len(column)
    if total_rows == 0:
        return []
    n_chunks = max(1, min(n_chunks, total_rows))
    if n_chunks == 1:
        return [(0, 0, total_rows)]
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        lengths = pc.fill_null(pc.binary_length(column), 0).to_numpy(zero_copy_only=False)
        if indices is not None:
            lengths = lengths[indices.to_numpy(zero_copy_only=False)]
        cumulative = np.cumsum(lengths, dtype=np.int64)
        total_bytes = int(cumulative[-1])
        if total_bytes > 0:
            targets = np.linspace(0, total_bytes, n_chunks + 1, dtype=np.int64)[1:-1]
            cuts = np.searchsorted(cumulative, targets, side="right")
            bounds = [0, *(int(c) for c in cuts), total_rows]
            ranges: list[tuple[int, int, int]] = []
            chunk_idx = 0
            for start, end in zip(bounds, bounds[1:], strict=False):
                if end > start:
                    ranges.append((chunk_idx, start, end - start))
                    chunk_idx += 1
            return ranges
    step = (total_rows + n_chunks - 1) // n_chunks
    return [(i, i * step, min(step, total_rows - i * step)) for i in range(n_chunks) if i * step < total_rows]


def _arrow_schema(emit_mask: bool) -> pa.Schema:
    fields = [pa.field("input_ids", pa.list_(pa.int32()))]
    if emit_mask:
        fields.append(pa.field("attention_mask", pa.list_(pa.int8())))
    return pa.schema(fields)


def _output_features(emit_mask: bool) -> Features:
    features = {"input_ids": Sequence(Value("int32"))}
    if emit_mask:
        features["attention_mask"] = Sequence(Value("int8"))
    return Features(features)


def _build_record_batch(
    row_bufs: list[bytes], offsets: np.ndarray, row_count: int, total_tokens: int, emit_mask: bool
) -> pa.RecordBatch:
    """Zero-copy Arrow record batch from concatenated little-endian int32 row buffers."""
    flat = b"".join(row_bufs)
    off_arr = pa.array(offsets[: row_count + 1], type=pa.int32())
    id_vals = pa.Array.from_buffers(pa.int32(), total_tokens, [None, pa.py_buffer(flat)])
    arrays: list[pa.Array] = [pa.ListArray.from_arrays(off_arr, id_vals)]
    names = ["input_ids"]
    if emit_mask:
        mask_buf = np.ones(total_tokens, dtype=np.int8)
        mask_vals = pa.Array.from_buffers(pa.int8(), total_tokens, [None, pa.py_buffer(mask_buf)])
        arrays.append(pa.ListArray.from_arrays(off_arr, mask_vals))
        names.append("attention_mask")
    return pa.record_batch(arrays, names=names)


def _encode_chunk_to_batches(
    texts: list[Any],
    backend: tokenizers.Tokenizer,
    plan: _PiecePlan,
    cache: dict[str, bytes],
    *,
    cap_bytes: int | None,
    eos_bytes: bytes,
    emit_mask: bool,
) -> list[pa.RecordBatch]:
    """Encode ``texts`` into compact int32 Arrow record batches, dropping empty and zero-token rows inline."""
    pack = struct.pack
    join = b"".join
    batches: list[pa.RecordBatch] = []

    if plan.mode == "direct_batch" or plan.piece_re is None:
        valid = [t for t in texts if isinstance(t, str) and t]
        if not valid:
            return batches
        encs = backend.encode_batch_fast(valid, add_special_tokens=False)
        row_bufs: list[bytes] = []
        offsets = np.empty(len(encs) + 1, dtype=np.int32)
        offsets[0] = 0
        pos = 0
        out_i = 0
        for enc in encs:
            ids = enc.ids
            if cap_bytes is not None:
                cap = cap_bytes >> 2
                if len(ids) > cap:
                    ids = ids[:cap]
            rb = pack(f"<{len(ids)}i", *ids) + eos_bytes
            n_toks = len(rb) >> 2
            if n_toks == 0:
                continue
            if pos + n_toks > _MAX_BATCH_TOKENS and out_i > 0:
                batches.append(_build_record_batch(row_bufs, offsets, out_i, pos, emit_mask))
                row_bufs = []
                offsets[0] = 0
                pos = 0
                out_i = 0
            row_bufs.append(rb)
            pos += n_toks
            out_i += 1
            offsets[out_i] = pos
        if out_i > 0:
            batches.append(_build_record_batch(row_bufs, offsets, out_i, pos, emit_mask))
        return batches

    findall = plan.piece_re.findall
    sp_search = plan.added_re.search if plan.added_re is not None else None
    is_ascii_mode = plan.mode == "ascii_split"

    row_plan: list[Any] = []
    seen_pieces: set[str] = set()
    update_seen = seen_pieces.update
    fb_strs: list[str] = []
    fb_slots: list[tuple[int, int]] = []

    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        doc_idx = len(row_plan)
        if sp_search is not None and sp_search(text) is not None:
            fb_slots.append((doc_idx, -1))
            fb_strs.append(text)
            row_plan.append(None)
        elif is_ascii_mode:
            if text.isascii():
                pieces = findall(text)
                row_plan.append(pieces)
                update_seen(pieces)
            elif plan.fallback_non_ascii:
                fb_slots.append((doc_idx, -1))
                fb_strs.append(text)
                row_plan.append(None)
            else:
                parts: list[Any] = []
                for is_ascii, seg in _split_non_ascii_segments(text):
                    if is_ascii:
                        pieces = findall(seg)
                        parts.append(pieces)
                        update_seen(pieces)
                    else:
                        fb_slots.append((doc_idx, len(parts)))
                        fb_strs.append(seg)
                        parts.append(None)
                row_plan.append(parts)
        elif _SPIECE_SPACE in text:
            fb_slots.append((doc_idx, -1))
            fb_strs.append(text)
            row_plan.append(None)
        else:
            pieces = _split_space_nl_pieces(text, ascii_subsplit=plan.mode == "space_nl_ascii_split")
            row_plan.append(pieces)
            update_seen(pieces)

    if not row_plan:
        return batches

    seen_pieces.difference_update(cache)
    if seen_pieces:
        miss_list = list(seen_pieces)
        for piece, enc in zip(miss_list, backend.encode_batch_fast(miss_list, add_special_tokens=False), strict=True):
            ids = enc.ids
            cache[piece] = pack(f"<{len(ids)}i", *ids)

    if fb_strs:
        for (doc_idx, slot), enc in zip(
            fb_slots, backend.encode_batch_fast(fb_strs, add_special_tokens=False), strict=True
        ):
            ids = enc.ids
            raw = pack(f"<{len(ids)}i", *ids)
            if slot == -1:
                row_plan[doc_idx] = raw
            else:
                row_plan[doc_idx][slot] = raw

    cget = cache.__getitem__
    row_bufs = []
    offsets = np.empty(len(row_plan) + 1, dtype=np.int32)
    offsets[0] = 0
    pos = 0
    out_i = 0

    for item in row_plan:
        if isinstance(item, bytes):
            rb = item
        elif not item:
            rb = b""
        elif isinstance(item[0], str):
            rb = join(map(cget, item))
        else:
            rb = join(p if isinstance(p, bytes) else join(map(cget, p)) for p in item)
        if cap_bytes is not None and len(rb) > cap_bytes:
            rb = rb[:cap_bytes]
        if eos_bytes:
            rb = rb + eos_bytes
        n_toks = len(rb) >> 2
        if n_toks == 0:
            continue
        if pos + n_toks > _MAX_BATCH_TOKENS and out_i > 0:
            batches.append(_build_record_batch(row_bufs, offsets, out_i, pos, emit_mask))
            row_bufs = []
            offsets[0] = 0
            pos = 0
            out_i = 0
        row_bufs.append(rb)
        pos += n_toks
        out_i += 1
        offsets[out_i] = pos

    if out_i > 0:
        batches.append(_build_record_batch(row_bufs, offsets, out_i, pos, emit_mask))
    return batches


def _encode_chunk_to_shard(task: tuple[int, int, int]) -> str | None:
    """Worker entry point: tokenize one slice from ``_worker_state`` into an Arrow IPC stream shard."""
    chunk_idx, start, length = task
    state = _worker_state
    indices: pa.ChunkedArray | None = state["indices"]
    col = state["column"]
    texts = (
        col.take(indices.slice(start, length)).to_pylist()
        if indices is not None
        else col.slice(start, length).to_pylist()
    )
    batches = _encode_chunk_to_batches(
        texts,
        state["backend"],
        state["plan"],
        state["cache"],
        cap_bytes=state["cap_bytes"],
        eos_bytes=state["eos_bytes"],
        emit_mask=state["emit_mask"],
    )
    if not batches:
        return None
    shard_path = os.path.join(state["shard_dir"], f"shard_{chunk_idx:04d}.arrow")
    with pa.OSFile(shard_path, "wb") as sink, pa.ipc.new_stream(sink, state["schema"]) as writer:
        for batch in batches:
            writer.write_batch(batch)
    return shard_path


def _write_single_arrow_file(shard_paths: list[str], target_path: str, schema: pa.Schema) -> None:
    """Combine worker shards into one deterministic Arrow IPC stream file for multi-rank cache reuse."""
    tmp_path = f"{target_path}.tmp-{uuid.uuid4().hex}"
    try:
        with pa.OSFile(tmp_path, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
            for shard_path in shard_paths:
                table = MemoryMappedTable.from_file(shard_path).table
                for batch in table.to_batches():
                    writer.write_batch(batch)
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _write_batches_to_arrow_file(batches: list[pa.RecordBatch], target_path: str, schema: pa.Schema) -> None:
    """Write Arrow record batches atomically to one Arrow IPC stream file for multi-rank cache reuse."""
    tmp_path = f"{target_path}.tmp-{uuid.uuid4().hex}"
    try:
        with pa.OSFile(tmp_path, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
            for batch in batches:
                writer.write_batch(batch)
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _run_text_tokenization(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    *,
    max_length: int,
    text_field: str,
    append_eos: bool,
    truncate: bool,
    emit_mask: bool,
    num_proc: int,
    cache_dir: str,
    target_cache_file: str | None,
    fingerprint: str | None = None,
) -> Dataset:
    """Execute the fast raw-text bake into ``cache_dir`` (or ``target_cache_file`` when cached)."""
    features = _output_features(emit_mask)
    schema = _arrow_schema(emit_mask)
    info = datasets.DatasetInfo(features=features)
    if len(dataset) == 0 or text_field not in dataset.column_names:
        empty_cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if emit_mask:
            empty_cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        return Dataset(pa.table(empty_cols), info=info)

    backend: tokenizers.Tokenizer = tokenizer.backend_tokenizer
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap_tokens = (max_length - 1 if add_eos else max_length) if truncate else None
    eos_bytes = struct.pack("<i", eos_id) if add_eos else b""
    cap_bytes = (cap_tokens << 2) if cap_tokens is not None else None

    saved_padding = backend.padding
    saved_truncation = backend.truncation
    saved_encode_special = backend.encode_special_tokens
    split_special = bool(getattr(tokenizer, "split_special_tokens", False))

    column = dataset.with_format(None).data.table.column(text_field)
    indices = dataset._indices.column(0) if dataset._indices is not None else None

    # Fast path: zero-copy multi-threaded C++17 native BPE engine (no fork, no temporary shards).
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        native_batches: list[pa.RecordBatch] | None = None
        try:
            backend.no_padding()
            backend.no_truncation()
            if backend.encode_special_tokens != split_special:
                backend.encode_special_tokens = split_special
            with env_pinned("TOKENIZERS_PARALLELISM", "false"):
                native = resolve_native_tokenizer(tokenizer, backend, num_threads=num_proc)
                if native is not None:
                    native_batches = native.encode_column(
                        column,
                        indices,
                        backend,
                        cap_tokens=cap_tokens,
                        append_eos=add_eos,
                        eos_id=eos_id,
                        emit_mask=emit_mask,
                        num_threads=num_proc,
                    )
        finally:
            if saved_padding is not None:
                backend.enable_padding(**saved_padding)
            if saved_truncation is not None:
                backend.enable_truncation(**saved_truncation)
            if backend.encode_special_tokens != saved_encode_special:
                backend.encode_special_tokens = saved_encode_special

        if native_batches is not None:
            if not native_batches:
                empty_cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
                if emit_mask:
                    empty_cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
                if target_cache_file is not None:
                    _write_batches_to_arrow_file(
                        [pa.record_batch(list(empty_cols.values()), names=list(empty_cols))],
                        target_cache_file,
                        schema,
                    )
                    return Dataset(MemoryMappedTable.from_file(target_cache_file), info=info, fingerprint=fingerprint)
                return Dataset(pa.table(empty_cols), info=info, fingerprint=fingerprint)
            if target_cache_file is not None:
                _write_batches_to_arrow_file(native_batches, target_cache_file, schema)
                return Dataset(MemoryMappedTable.from_file(target_cache_file), info=info, fingerprint=fingerprint)
            return Dataset(pa.Table.from_batches(native_batches, schema=schema), info=info, fingerprint=fingerprint)

    shard_dir = os.path.join(cache_dir, f"text-tok-{uuid.uuid4().hex}")
    os.makedirs(shard_dir, exist_ok=True)
    keep_shards = False
    try:
        try:
            backend.no_padding()
            backend.no_truncation()
            if backend.encode_special_tokens != split_special:
                backend.encode_special_tokens = split_special

            # Pin TOKENIZERS_PARALLELISM=false before any backend call so Rayon never spawns threads prior to fork().
            with env_pinned("TOKENIZERS_PARALLELISM", "false"):
                plan = _resolve_piece_plan(backend)
                use_fork = num_proc > 1 and len(dataset) >= _MIN_FORK_ROWS and "fork" in mp.get_all_start_methods()
                workers = min(num_proc, len(dataset)) if use_fork else 1
                n_chunks = workers * _CHUNKS_PER_WORKER if use_fork else 1
                ranges = _byte_balanced_ranges(column, indices, n_chunks)
                cache = _prewarm_piece_cache(column, indices, backend, plan) if use_fork else {}

                _worker_state.clear()
                _worker_state.update(
                    {
                        "column": column,
                        "indices": indices,
                        "backend": backend,
                        "plan": plan,
                        "cache": cache,
                        "cap_bytes": cap_bytes,
                        "eos_bytes": eos_bytes,
                        "emit_mask": emit_mask,
                        "shard_dir": shard_dir,
                        "schema": schema,
                    }
                )
                try:
                    if use_fork and len(ranges) > 1:
                        ctx = mp.get_context("fork")
                        with ProcessPoolExecutor(max_workers=min(workers, len(ranges)), mp_context=ctx) as pool:
                            shard_paths = [p for p in pool.map(_encode_chunk_to_shard, ranges) if p]
                    else:
                        shard_paths = [p for p in (_encode_chunk_to_shard(r) for r in ranges) if p]
                finally:
                    _worker_state.clear()
        finally:
            if saved_padding is not None:
                backend.enable_padding(**saved_padding)
            if saved_truncation is not None:
                backend.enable_truncation(**saved_truncation)
            if backend.encode_special_tokens != saved_encode_special:
                backend.encode_special_tokens = saved_encode_special

        if not shard_paths:
            empty_cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
            if emit_mask:
                empty_cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
            if target_cache_file is not None:
                with pa.OSFile(target_cache_file, "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
                    writer.write_batch(pa.record_batch(list(empty_cols.values()), names=list(empty_cols)))
                return Dataset(MemoryMappedTable.from_file(target_cache_file), info=info)
            return Dataset(pa.table(empty_cols), info=info)

        if target_cache_file is not None:
            _write_single_arrow_file(shard_paths, target_cache_file, schema)
            return Dataset(MemoryMappedTable.from_file(target_cache_file), info=info)

        tables = [MemoryMappedTable.from_file(path) for path in shard_paths]
        result = Dataset(concat_tables(tables) if len(tables) > 1 else tables[0], info=info)
        keep_shards = True
        return result
    finally:
        if not keep_shards:
            shutil.rmtree(shard_dir, ignore_errors=True)


def tokenize_text_dataset_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    *,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    emit_mask: bool = True,
    num_proc: int = 1,
    desc: str = "tokenizing train",
) -> Dataset:
    """COLLECTIVE when multi-rank: tokenize a raw-text ``Dataset`` directly to compact int32 Arrow files, matching
    HF's tokenizer output bit for bit."""
    cache_dir = ensure_cache_dir()
    caching = datasets.is_caching_enabled() or get_global_world_size() > 1
    if caching:
        cache_key_extras = {
            "max_length": max_length,
            "text_field": text_field,
            "append_eos": append_eos,
            "truncate": truncate,
            "emit_mask": emit_mask,
            "eos_token_id": tokenizer.eos_token_id,
            "split_special_tokens": bool(getattr(tokenizer, "split_special_tokens", False)),
        }
        cache_name = map_cache_file_name(
            "map",
            tokenize_text_dataset_fast,
            dataset,
            desc,
            {"tokenizer": tokenizer},
            cache_key_extras=cache_key_extras,
        )
        target_path: str | None = os.path.join(cache_dir, cache_name)
    else:
        cache_name = f"scratch-text-tok-{uuid.uuid4().hex}"
        target_path = None
    info = datasets.DatasetInfo(features=_output_features(emit_mask))
    result_fp = hashlib.sha256(cache_name.encode("utf-8")).hexdigest()[:16]

    def _work() -> Dataset:
        if target_path is not None and os.path.exists(target_path):
            return Dataset(MemoryMappedTable.from_file(target_path), info=info, fingerprint=result_fp)
        return _run_text_tokenization(
            dataset,
            tokenizer,
            max_length=max_length,
            text_field=text_field,
            append_eos=append_eos,
            truncate=truncate,
            emit_mask=emit_mask,
            num_proc=num_proc,
            cache_dir=cache_dir,
            target_cache_file=target_path,
            fingerprint=result_fp,
        )

    result = run_load_rank_first(_work, f"map operation ({desc})")
    stamp_cache_key(result, cache_name)
    return result
