"""Exhaustive bit-exact parity, edge-case, and 1,000+ trial fuzz tests for halo.data.native_cpu_engine."""

from __future__ import annotations

import json
import pathlib
import pickle
from collections import defaultdict, deque
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import tokenizers
from tokenizers import AddedToken, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE, WordPiece
from transformers import PreTrainedTokenizerFast

from halo.data import native_cpu_engine
from halo.data.native_cpu_engine import (
    NativeTokenizerEngine,
    get_engine_build_info,
    is_native_engine_available,
    pack_bfd_arrow,
    tokenize_and_pack_bfd_arrow,
)

_HF_HUB_CACHE = pathlib.Path.home() / ".cache" / "huggingface" / "hub"

_CACHED_MODELS: dict[str, str] = {
    "gpt-oss": "models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee/tokenizer.json",
    "gemma4": "models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/tokenizer.json",
    "mistral-small-4": (
        "models--mistralai--Mistral-Small-4-119B-2603/snapshots/"
        "a11f36bebf709121056b1dbcc943d1c6afbe494d/tokenizer.json"
    ),
    "nemotron": (
        "models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/snapshots/"
        "a9904d24bcc1d289a1950fa9d2b978c47cf903b9/tokenizer.json"
    ),
    "qwen3-4b": "models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer.json",
    "inkling2-small": (
        "models--thinkingmachines--Inkling-2-Small/snapshots/885d78bfca61a7e9a498e33cfa7ad35850533b8c/tokenizer.json"
    ),
}


def _reference_pack_bfd(
    examples: pa.Table,
    seq_length: int,
    on_seq_length_overflow: Literal["truncate", "split"] = "truncate",
) -> pa.Table:
    """Exact reference TRL Best-Fit-Decreasing algorithm (segment tree + FIFO deques + stable descending sort)."""
    columns = [col.chunks[0] for col in examples.combine_chunks().columns]
    lengths = pc.list_value_length(columns[0])
    non_empty = pc.greater(lengths, 0)
    columns = [pc.filter(col, non_empty) for col in columns]
    lengths = pc.filter(lengths, non_empty)

    if on_seq_length_overflow == "truncate":
        columns = [pc.list_slice(col, 0, seq_length) for col in columns]
    elif on_seq_length_overflow == "split":
        len_np = lengths.to_numpy()
        num_frags = np.ceil(len_np / seq_length).astype(int)
        offsets = np.arange(np.sum(num_frags) + 1, dtype=columns[0].offsets.type.to_pandas_dtype()) * seq_length
        diff = np.zeros_like(offsets)
        diff[np.cumsum(num_frags)] = -len_np % seq_length
        offsets -= np.cumsum(diff)
        columns = [
            type(col).from_arrays(offsets.astype(col.offsets.type.to_pandas_dtype()), col.values) for col in columns
        ]
    else:
        raise ValueError(on_seq_length_overflow)

    tbl = pa.Table.from_arrays(columns, names=examples.column_names)
    lengths = pc.list_value_length(columns[0])
    tbl = tbl.append_column("seq_lengths", lengths)
    ids = np.arange(len(tbl))
    sorted_pairs = pc.make_struct(lengths, ids).sort("descending", by=0)

    tree_size = 1 << (seq_length - 1).bit_length()
    tree = [0] * (2 * tree_size)

    def _add(val: int) -> None:
        i = tree_size + val - 1
        tree[i] = val
        while i > 1:
            i >>= 1
            left, right = tree[i << 1], tree[(i << 1) + 1]
            tree[i] = left if left >= right else right

    def _remove(val: int) -> None:
        i = tree_size + val - 1
        tree[i] = 0
        while i > 1:
            i >>= 1
            left, right = tree[i << 1], tree[(i << 1) + 1]
            tree[i] = left if left >= right else right

    def _search(val: int) -> int:
        i = 1
        while i < tree_size:
            i = (i << 1) if tree[i << 1] >= val else ((i << 1) + 1)
        return tree[i]

    _add(seq_length)
    space_to_bin: dict[int, deque[dict[str, object]]] = defaultdict(deque)
    bins: list[dict[str, object]] = []
    for length, idx in zip(sorted_pairs.field(0).to_numpy(), sorted_pairs.field(1).to_numpy(), strict=True):
        length_i = int(length)
        space = _search(length_i)
        if space < seq_length:
            cur_bin = space_to_bin[space].popleft()
        else:
            cur_bin = {"ids": [], "length": 0}
            bins.append(cur_bin)
        cur_bin["ids"].append(int(idx))
        cur_bin["length"] = int(cur_bin["length"]) + length_i
        if space < seq_length and not space_to_bin[space]:
            _remove(space)
        rem = space - length_i
        space_to_bin[rem].append(cur_bin)
        if rem > 0:
            _add(rem)

    if not bins:
        seq_len_val_type = pa.int64() if pa.types.is_large_list(columns[0].type) else pa.int32()
        empty_cols = [pa.array([], type=col.type) for col in columns]
        empty_cols.append(pa.array([], type=pa.list_(seq_len_val_type)))
        return pa.Table.from_arrays(empty_cols, names=[*examples.column_names, "seq_lengths"])

    taken = pc.take(tbl, pa.array([item for cur_bin in bins for item in cur_bin["ids"]], type=pa.int64()))
    offsets = np.cumsum([0] + [int(cur_bin["length"]) for cur_bin in bins])
    seq_lens = taken["seq_lengths"].chunks[0]
    taken = taken.drop_columns("seq_lengths")
    seq_lens_arr = pa.ListArray.from_arrays(
        np.cumsum([0] + [len(cur_bin["ids"]) for cur_bin in bins], dtype=np.int32), seq_lens
    )
    out_cols = []
    for col in taken.columns:
        arr = col.chunks[0]
        dtype = arr.offsets.type.to_pandas_dtype()
        out_cols.append(type(arr).from_arrays(offsets.astype(dtype), arr.values))
    return pa.Table.from_arrays([*out_cols, seq_lens_arr], names=[*taken.column_names, "seq_lengths"])


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs), strict=True))


def _build_synthetic_bytelevel_tokenizer(
    regex_pattern: str,
    *,
    ignore_merges: bool = False,
    use_nfc: bool = False,
    added_tokens: list[AddedToken] | None = None,
) -> Tokenizer:
    b2u = _bytes_to_unicode()
    vocab: dict[str, int] = {b2u[b]: b for b in range(256)}
    next_id = 256
    # Deliberately include out-of-order merge rank ('ab','a') before ('a','b') to test exact HF priority queue.
    merges: list[tuple[str, str]] = []
    extra_tokens = [
        "ab",
        "aba",
        "th",
        "the",
        "Ġt",
        "Ġth",
        "Ġthe",
        "in",
        "ing",
        "Ġin",
        "12",
        "123",
        "///",
        "\u010a\u010a",
    ]
    for tok in extra_tokens:
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    # Merge ('ab', 'a') has lower rank (0) than ('a', 'b') (1)!
    merges.extend(
        [
            ("ab", "a"),
            ("a", "b"),
            ("t", "h"),
            ("th", "e"),
            ("Ġ", "t"),
            ("Ġt", "h"),
            ("Ġth", "e"),
            ("i", "n"),
            ("in", "g"),
            ("Ġ", "in"),
            ("1", "2"),
            ("12", "3"),
            ("\u010a", "\u010a"),
        ]
    )
    # Token '///' is in vocab with NO merge path: tests ignore_merges=True vs ignore_merges=False!
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges))
    if use_nfc:
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=tokenizers.Regex(regex_pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    if added_tokens:
        tok.add_tokens(added_tokens)
    return tok


def _build_synthetic_spiece_tokenizer() -> Tokenizer:
    sp = "\u2581"
    vocab: dict[str, int] = {"<unk>": 0}
    nid = 1
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = nid
        nid += 1
    vocab[sp] = nid
    nid += 1
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?\n\t<>/-'\"()[]":
        if ch != " " and ch not in vocab:
            vocab[ch] = nid
            nid += 1
    for ch in ["é", "日", "本"]:
        vocab[ch] = nid
        nid += 1
    for tok in [
        "he",
        "hel",
        "hell",
        "hello",
        f"{sp}w",
        f"{sp}wo",
        f"{sp}wor",
        f"{sp}world",
        f"{sp}{sp}",
        "\n\n",
        f">{sp}</",
    ]:
        vocab[tok] = nid
        nid += 1
    merges = [
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        (sp, sp),
        ("\n", "\n"),
        (sp, "w"),
        (f"{sp}w", "o"),
        (f"{sp}wo", "r"),
        (f"{sp}wor", "l"),
        (f"{sp}worl", "d"),
        (">", sp),
        (f">{sp}", "<"),
        (f">{sp}<", "/"),
    ]
    # Add intermediate '>{sp}' and '>{sp}<' to vocab so the crossing-space guard token merges!
    vocab[f">{sp}"] = nid
    nid += 1
    vocab[f">{sp}<"] = nid
    nid += 1
    vocab[f"{sp}worl"] = nid
    nid += 1
    tok = Tokenizer(BPE(vocab=vocab, merges=merges, unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok.normalizer = normalizers.Replace(" ", sp)
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous", invert=False)
    tok.add_special_tokens([AddedToken("<eos>", special=True), AddedToken("<bos>", special=True)])
    return tok


def _reference_encode_rows(
    backend: Tokenizer,
    texts: list[str | None],
    *,
    max_length: int | None,
    eos_token_id: int | None,
    truncate: bool,
    split_special_tokens: bool,
) -> list[list[int]]:
    backend.no_padding()
    backend.no_truncation()
    backend.encode_special_tokens = split_special_tokens
    add_eos = eos_token_id is not None
    cap = (max_length - 1 if add_eos else max_length) if (truncate and max_length is not None) else None
    out: list[list[int]] = []
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        ids = backend.encode(text, add_special_tokens=False).ids
        if cap is not None and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids = [*ids, eos_token_id]
        if ids:
            out.append(ids)
    return out


def test_engine_builds_and_reports_isa():
    assert is_native_engine_available()
    info = get_engine_build_info()
    assert info.available is True
    assert info.compiler is not None
    assert info.simd_isa in {"avx512", "avx2", "neon", "scalar"}
    assert info.cache_path is not None and pathlib.Path(info.cache_path).is_file()


def test_synthetic_bpe_exact_merge_order_and_ignore_merges():
    """Verify exact HF min-heap (rank, pos) merge ordering ('abab' -> 'aba'+'b') and ignore_merges semantics."""
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    corpus = [
        "abab ababab aaa aaaa /// the in ing 123456",
        "It's aAb Aab AaB foo'RE 's 't 'll 've 'm 'd",
        "café naïve 日本語 🚀 mixed with the abab ///\n\n  spaces  \t\r\n",
        "x" * 120 + " " + "ab" * 40,
        "",
        None,
    ]
    arr = pa.array(corpus, type=pa.string())
    for ignore_merges in (False, True):
        for use_nfc in (False, True):
            tok = _build_synthetic_bytelevel_tokenizer(o200k, ignore_merges=ignore_merges, use_nfc=use_nfc)
            eng = NativeTokenizerEngine(tok, verify_parity=True)
            assert eng.uses_native_bpe is True
            assert eng.mode == "bytelevel_o200k"
            got = eng.tokenize_arrow(arr, truncate=False, emit_mask=True, num_threads=4)
            expected = _reference_encode_rows(
                tok, corpus, max_length=None, eos_token_id=None, truncate=False, split_special_tokens=False
            )
            assert got.column("input_ids").to_pylist() == expected
            assert got.column("attention_mask").to_pylist() == [[1] * len(r) for r in expected]
            # Explicitly assert 'abab' produced ['aba', 'b'] (length 2) and ignore_merges toggled '///'!
            abab_ids = (
                eng.tokenize_arrow(pa.array(["abab"]), truncate=False, emit_mask=False).column("input_ids")[0].as_py()
            )
            assert abab_ids == tok.encode("abab", add_special_tokens=False).ids
            slash_ids = (
                eng.tokenize_arrow(pa.array(["///"]), truncate=False, emit_mask=False).column("input_ids")[0].as_py()
            )
            assert slash_ids == tok.encode("///", add_special_tokens=False).ids
            assert (len(slash_ids) == 1) is ignore_merges


@pytest.mark.parametrize(
    ("pattern_name", "regex_pattern"),
    [
        (
            "bytelevel_tekken",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
            r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        (
            "bytelevel_qwen2",
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        (
            "bytelevel_cl100k",
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        (
            "bytelevel_gpt2",
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
        ),
    ],
)
def test_all_bytelevel_dfa_families_match_hf_on_all_ascii_bytes(pattern_name, regex_pattern):
    added = [
        AddedToken("<|eos|>", special=True),
        AddedToken("<|special_long|>", special=True),
        AddedToken("left \u00e9 right", normalized=True),
        AddedToken("<strip>", lstrip=True, rstrip=True, special=False),
        AddedToken("SINGLEWORD", single_word=True, special=False),
    ]
    tok = _build_synthetic_bytelevel_tokenizer(regex_pattern, ignore_merges=True, use_nfc=True, added_tokens=added)
    eng = NativeTokenizerEngine(tok, verify_parity=True)
    assert eng.uses_native_bpe is True
    assert eng.mode == pattern_name

    samples = [f"a{chr(c)}b {chr(c)}A\n{chr(c)}" for c in range(128)]
    samples.extend(
        [
            "Hello <|eos|> world <|special_long|> end",
            "left e\u0301 right and plain ASCII",
            "before   <strip>   after SINGLEWORD notSINGLEWORD",
            "the quick 's 'RE 'll 'VE 123456 ///\n\n  \t\r\n   ",
        ]
    )
    arr = pa.array(samples, type=pa.string())
    for split_special in (False, True):
        got = eng.tokenize_arrow(
            arr, truncate=True, max_length=12, eos_token_id=10, split_special_tokens=split_special, num_threads=4
        )
        expected = _reference_encode_rows(
            tok, samples, max_length=12, eos_token_id=10, truncate=True, split_special_tokens=split_special
        )
        assert got.column("input_ids").to_pylist() == expected


def test_synthetic_spiece_bpe_with_byte_fallback_and_guards():
    tok = _build_synthetic_spiece_tokenizer()
    eng = NativeTokenizerEngine(tok, verify_parity=True)
    assert eng.uses_native_bpe is True
    assert eng.mode in {"spiece_ascii", "spiece_full"}

    samples = [
        "hello world",
        "hello   world\n\nhello",
        "a> </b guard crossing space",
        "emoji 🚀 café 日本語 mixed",
        "hello\r\n\tworld <0x41> literal",
        "pre<eos>mid<bos>post",
        "literal \u2581 spiece space",
        "",
        None,
    ]
    arr = pa.array(samples, type=pa.string())
    for split_special in (False, True):
        got = eng.tokenize_arrow(
            arr, truncate=False, emit_mask=True, split_special_tokens=split_special, num_threads=4
        )
        expected = _reference_encode_rows(
            tok, samples, max_length=None, eos_token_id=None, truncate=False, split_special_tokens=split_special
        )
        assert got.column("input_ids").to_pylist() == expected
        assert got.column("attention_mask").to_pylist() == [[1] * len(r) for r in expected]


def test_unsupported_wordpiece_routes_cleanly_to_rust_fallback():
    wp = Tokenizer(WordPiece(vocab={"[UNK]": 0, "hello": 1, "world": 2, "##s": 3}, unk_token="[UNK]"))
    wp.pre_tokenizer = pre_tokenizers.Whitespace()
    eng = NativeTokenizerEngine(wp, verify_parity=True)
    assert eng.uses_native_bpe is False
    assert eng.mode == "rust_fallback"
    texts = ["hello world", "hellos", "", None]
    got = eng.tokenize_arrow(pa.array(texts, type=pa.string()), max_length=8, eos_token_id=0, truncate=True)
    expected = _reference_encode_rows(
        wp, texts, max_length=8, eos_token_id=0, truncate=True, split_special_tokens=False
    )
    assert got.column("input_ids").to_pylist() == expected


def test_zero_crash_fallback_when_compiler_absent(monkeypatch):
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok = _build_synthetic_bytelevel_tokenizer(o200k)
    monkeypatch.setattr(native_cpu_engine, "_load_or_compile_native_lib", lambda: None)
    eng = NativeTokenizerEngine(tok, verify_parity=True)
    assert eng.uses_native_bpe is False
    got = eng.tokenize_arrow(pa.array(["hello world", "abab"]), truncate=False, emit_mask=False)
    assert got.column("input_ids").to_pylist() == [
        tok.encode("hello world", add_special_tokens=False).ids,
        tok.encode("abab", add_special_tokens=False).ids,
    ]


def test_ephemeral_l1_cache_has_zero_cross_call_leakage():
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok = _build_synthetic_bytelevel_tokenizer(o200k)
    eng = NativeTokenizerEngine(tok, verify_parity=True)
    arr_a = pa.array([f"corpus A line {i} the in ing abab" for i in range(500)])
    arr_b = pa.array([f"corpus B unseen {i} quick brown fox" for i in range(200)])
    out_b_before = eng.tokenize_arrow(arr_b, truncate=False, emit_mask=False, num_threads=4)
    _ = eng.tokenize_arrow(arr_a, truncate=False, emit_mask=False, num_threads=4)
    out_b_after = eng.tokenize_arrow(arr_b, truncate=False, emit_mask=False, num_threads=4)
    assert out_b_before.equals(out_b_after)


def test_arrow_slicing_large_string_chunked_and_logical_indices():
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok = _build_synthetic_bytelevel_tokenizer(o200k)
    eng = NativeTokenizerEngine(tok, verify_parity=True)
    texts = [f"row {i}: the abab {'🚀' if i % 7 == 0 else 'plain'} 1234" if i % 5 != 0 else None for i in range(60)]
    arr_str = pa.array(texts, type=pa.string())
    arr_large = pa.array(texts, type=pa.large_string())
    chunked = pa.chunked_array([arr_str.slice(0, 20), arr_str.slice(20, 40)])

    sliced_str = arr_str.slice(7, 35)
    sliced_large = arr_large.slice(7, 35)
    ref_sliced = _reference_encode_rows(
        tok, texts[7:42], max_length=16, eos_token_id=9, truncate=True, split_special_tokens=False
    )
    assert (
        eng.tokenize_arrow(sliced_str, max_length=16, eos_token_id=9, truncate=True, num_threads=4)
        .column("input_ids")
        .to_pylist()
        == ref_sliced
    )
    assert (
        eng.tokenize_arrow(sliced_large, max_length=16, eos_token_id=9, truncate=True, num_threads=4)
        .column("input_ids")
        .to_pylist()
        == ref_sliced
    )
    ref_full = _reference_encode_rows(
        tok, texts, max_length=16, eos_token_id=9, truncate=True, split_special_tokens=False
    )
    assert (
        eng.tokenize_arrow(chunked, max_length=16, eos_token_id=9, truncate=True, num_threads=4)
        .column("input_ids")
        .to_pylist()
        == ref_full
    )

    sel = np.array([59, 3, 14, 0, 7, 21, 5], dtype=np.int64)
    ref_sel = _reference_encode_rows(
        tok, [texts[i] for i in sel], max_length=16, eos_token_id=9, truncate=True, split_special_tokens=False
    )
    assert (
        eng.tokenize_arrow(arr_str, max_length=16, eos_token_id=9, truncate=True, indices=sel, num_threads=4)
        .column("input_ids")
        .to_pylist()
        == ref_sel
    )


@pytest.mark.parametrize("model_name", list(_CACHED_MODELS.keys()))
def test_cached_frontier_tokenizers_bit_exact_and_native_simd(model_name):
    tok_path = _HF_HUB_CACHE / _CACHED_MODELS[model_name]
    if not tok_path.is_file():
        pytest.skip(f"Cached tokenizer not present at {tok_path}")

    eng = NativeTokenizerEngine.from_file(tok_path, verify_parity=True)
    assert eng.uses_native_bpe is True, f"{model_name} unexpectedly fell back to {eng.mode}"
    assert eng.parity_passed is True
    assert eng.parity_probe_seconds < 0.05

    tok = eng._backend
    added_samples = [v.content for v in tok.get_added_tokens_decoder().values() if getattr(v, "content", "")][:4]

    samples = [
        "The quick brown fox jumps over the lazy dog. It's 1234567890!",
        "aAb Aab AaB aNb 's 'RE 've 'LL 'd 'M 't foo///\n\n  indented   tabs\t\t\r\nend",
        "Unicode mix: cafe\u0301 na\u00efve \u201csmart quotes\u201d \u2014 em-dash \u65e5\u672c\u8a9e \U0001f680 plain ASCII tail",
        "a> </b and a\u2581b and <0x41> literal",
        " ".join(added_samples) + " inline " + (added_samples[0] if added_samples else "") + "tail",
        "",
        None,
        "   ",
        "\n\n\n",
        ("Hello world 12345 — café!\n" * 3000),  # > 75 KB single document!
        "supercalifragilisticexpialidocious" * 8,
    ]
    samples.extend(f"a{chr(c)}b {chr(c)}a\n{chr(c)}" for c in range(128))
    arr = pa.array(samples, type=pa.string())

    for split_special in (False, True):
        for truncate, max_len, eos_id in ((False, None, None), (True, 24, 1)):
            expected = _reference_encode_rows(
                tok,
                samples,
                max_length=max_len,
                eos_token_id=eos_id,
                truncate=truncate,
                split_special_tokens=split_special,
            )
            t1 = eng.tokenize_arrow(
                arr,
                max_length=max_len,
                eos_token_id=eos_id,
                truncate=truncate,
                emit_mask=True,
                split_special_tokens=split_special,
                num_threads=1,
            )
            t8 = eng.tokenize_arrow(
                arr,
                max_length=max_len,
                eos_token_id=eos_id,
                truncate=truncate,
                emit_mask=True,
                split_special_tokens=split_special,
                num_threads=8,
            )
            assert t1.equals(t8)
            assert t1.column("input_ids").to_pylist() == expected
            assert t1.column("attention_mask").to_pylist() == [[1] * len(r) for r in expected]


def test_pack_bfd_exact_1000_randomized_fuzz_trials():
    """1,000+ randomized fuzz trials verifying 100% bitwise equality of O(1) 3-level bitset BFD vs TRL _pack_bfd."""
    rng = np.random.default_rng(20261211)
    # Include exact 64-bit word boundary capacities (63, 64, 65, 127, 128, 129, 4095, 4096, 4097)
    seq_lens = [1, 2, 7, 16, 63, 64, 65, 127, 128, 129, 256, 512, 4095, 4096, 4097]

    for trial in range(1000):
        seq_len = int(seq_lens[trial % len(seq_lens)])
        mode: Literal["truncate", "split"] = "truncate" if (trial % 2 == 0) else "split"
        n_rows = int(rng.integers(0, 80))

        dist_kind = trial % 5
        if n_rows == 0:
            lengths = np.array([], dtype=np.int32)
        elif dist_kind == 0:
            # Uniform including empty (0) and overflow (> seq_len)
            lengths = rng.integers(0, max(2, seq_len * 2 + 1), size=n_rows, dtype=np.int32)
        elif dist_kind == 1:
            # Heavy tie-breaking stress: many identical lengths + exact boundary lengths (0, 1, seq_len)
            choices = sorted({0, 1, max(1, seq_len // 2), max(1, seq_len - 1), seq_len, seq_len + 1})
            lengths = rng.choice(choices, size=n_rows).astype(np.int32)
        elif dist_kind == 2:
            # Power-law / zipf-like short rows + rare huge rows
            lengths = np.minimum(seq_len * 3, rng.zipf(1.8, size=n_rows)).astype(np.int32)
        elif dist_kind == 3:
            # All exact seq_len or 0
            lengths = rng.choice([0, seq_len], size=n_rows).astype(np.int32)
        else:
            # Bimodal tiny + near-capacity (maximizes best-fit bin reuse and FIFO queue cycling)
            lo_len = max(1, seq_len // 8)
            hi_len = max(1, seq_len - lo_len)
            lengths = rng.choice([1, lo_len, hi_len, seq_len], size=n_rows).astype(np.int32)

        total = int(lengths.sum())
        offs = np.empty(n_rows + 1, dtype=np.int32)
        offs[0] = 0
        if n_rows > 0:
            np.cumsum(lengths, out=offs[1:])

        vals_i32 = rng.integers(0, 50000, size=total, dtype=np.int32)
        use_large = trial % 7 == 0
        if use_large:
            arr_ids = pa.LargeListArray.from_arrays(pa.array(offs.astype(np.int64)), pa.array(vals_i32))
        else:
            arr_ids = pa.ListArray.from_arrays(pa.array(offs), pa.array(vals_i32))

        cols: dict[str, pa.Array] = {"input_ids": arr_ids}
        if trial % 3 == 0:
            vals_lbl = rng.integers(-100, 50000, size=total, dtype=np.int64)
            arr_lbl = (
                pa.LargeListArray.from_arrays(pa.array(offs.astype(np.int64)), pa.array(vals_lbl))
                if use_large
                else pa.ListArray.from_arrays(pa.array(offs), pa.array(vals_lbl))
            )
            cols["labels"] = arr_lbl

        tbl = pa.table(cols)
        if n_rows > 10 and trial % 11 == 0:
            tbl = tbl.slice(3, n_rows - 5)

        ref = _reference_pack_bfd(tbl, seq_len, on_seq_length_overflow=mode)
        got = pack_bfd_arrow(tbl, seq_len, on_seq_length_overflow=mode, batch_size=None, num_threads=1)
        assert got.column_names == ref.column_names, f"trial={trial} mode={mode} seq_len={seq_len}"
        assert got.num_rows == ref.num_rows, f"trial={trial} mode={mode} seq_len={seq_len}"
        for col_name in ref.column_names:
            assert got.column(col_name).to_pylist() == ref.column(col_name).to_pylist(), (
                f"Mismatch on trial={trial} mode={mode} seq_len={seq_len} col={col_name}"
            )


def test_pack_bfd_parallel_batches_and_fused_pipeline():
    """Verify multi-batch parallel BFD packing and fused tokenize_and_pack_bfd_arrow match stock reference bit-exact."""
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok = _build_synthetic_bytelevel_tokenizer(o200k, ignore_merges=True)
    eng = NativeTokenizerEngine(tok, verify_parity=True)
    texts = [
        f"Doc {i}: " + ("the abab 123 " * (1 + (i * 7) % 19)) + ("🚀" if i % 13 == 0 else "") for i in range(2503)
    ]
    arr = pa.array(texts, type=pa.string())

    for overflow in ("truncate", "split"):
        fused_1 = tokenize_and_pack_bfd_arrow(
            eng,
            arr,
            seq_length=64,
            eos_token_id=5,
            on_seq_length_overflow=overflow,
            pack_batch_size=1000,
            num_threads=1,
        )
        fused_8 = tokenize_and_pack_bfd_arrow(
            eng,
            arr,
            seq_length=64,
            eos_token_id=5,
            on_seq_length_overflow=overflow,
            pack_batch_size=1000,
            num_threads=8,
        )
        assert fused_1.equals(fused_8)

        ref_ids = _reference_encode_rows(
            tok, texts, max_length=None, eos_token_id=5, truncate=False, split_special_tokens=False
        )
        ref_tok_tbl = pa.table({"input_ids": pa.array(ref_ids, type=pa.list_(pa.int32()))})
        ref_packed = pa.concat_tables(
            [
                _reference_pack_bfd(ref_tok_tbl.slice(s, 1000), 64, on_seq_length_overflow=overflow)
                for s in range(0, len(ref_tok_tbl), 1000)
            ]
        )
        assert fused_8.column("input_ids").combine_chunks().equals(ref_packed.column("input_ids").combine_chunks())
        assert fused_8.column("seq_lengths").combine_chunks().equals(ref_packed.column("seq_lengths").combine_chunks())


def test_multi_chunk_single_call_with_fallbacks_and_indices():
    """Verify multi-chunk Arrow inputs execute in one C++ call, returning 1 contiguous chunk bit-exact with Rust."""
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok = _build_synthetic_bytelevel_tokenizer(o200k)
    eng = NativeTokenizerEngine(tok, verify_parity=True)

    c0 = [f"chunk0 row {i} abab {'🚀' if i % 4 == 0 else 'ascii'}" for i in range(40)]
    c1 = [f"chunk1 row {i} the {'😀' if i % 3 == 0 else 'plain'}" if i % 7 != 0 else None for i in range(50)]
    c2 = [f"chunk2 row {i} 1234 {'🔥' if i % 5 == 0 else 'tail'}" for i in range(30)]
    all_texts = c0 + c1 + c2
    chunked = pa.chunked_array(
        [pa.array(c0, type=pa.string()), pa.array(c1, type=pa.string()), pa.array(c2, type=pa.string())]
    )

    got = eng.tokenize_arrow(chunked, max_length=20, eos_token_id=7, truncate=True, emit_mask=True, num_threads=4)
    assert got.column("input_ids").num_chunks == 1
    assert got.column("attention_mask").num_chunks == 1
    expected = _reference_encode_rows(
        tok, all_texts, max_length=20, eos_token_id=7, truncate=True, split_special_tokens=False
    )
    assert got.column("input_ids").to_pylist() == expected
    assert got.column("attention_mask").to_pylist() == [[1] * len(r) for r in expected]

    # Multi-chunk with logical indices crossing chunk boundaries (including repeated indices)
    sel = np.array([119, 0, 40, 41, 89, 90, 40, 12, 7, 119], dtype=np.int64)
    got_sel = eng.tokenize_arrow(
        chunked, max_length=20, eos_token_id=7, truncate=True, emit_mask=True, indices=sel, num_threads=4
    )
    assert got_sel.column("input_ids").num_chunks == 1
    expected_sel = _reference_encode_rows(
        tok, [all_texts[int(i)] for i in sel], max_length=20, eos_token_id=7, truncate=True, split_special_tokens=False
    )
    assert got_sel.column("input_ids").to_pylist() == expected_sel
    assert got_sel.column("attention_mask").to_pylist() == [[1] * len(r) for r in expected_sel]


def test_parallel_json_compile_pretty_and_minified_parity():
    """Verify multi-threaded JSON vocab/merges parsing matches single-threaded on both pretty and minified JSON."""
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok = _build_synthetic_bytelevel_tokenizer(o200k)
    parsed = json.loads(tok.to_str())
    # Pad vocab + merges past the 32 KB parallel threshold with synthetic unused entries to exercise all threads.
    vocab = parsed["model"]["vocab"]
    merges = parsed["model"]["merges"]
    next_id = max(vocab.values()) + 1
    for i in range(2200):
        a = f"z{i:04d}"
        b = f"q{i:04d}"
        ab = a + b
        vocab[a] = next_id
        vocab[b] = next_id + 1
        vocab[ab] = next_id + 2
        merges.append([a, b])
        next_id += 3

    pretty_bytes = json.dumps(parsed, indent=2).encode("utf-8")
    minified_bytes = json.dumps(parsed, separators=(",", ":")).encode("utf-8")
    assert len(pretty_bytes) > 65536
    backend = Tokenizer.from_str(minified_bytes.decode("utf-8"))

    texts = ["Hello, world! z0001q0001 abab 12345 🚀", "the in ing café\nsecond line"]
    arr = pa.array(texts, type=pa.string())
    ref = _reference_encode_rows(
        backend, texts, max_length=None, eos_token_id=None, truncate=False, split_special_tokens=False
    )

    for raw in (pretty_bytes, minified_bytes):
        h1 = native_cpu_engine.compile_bpe_handle_from_bytes(raw, num_threads=1)
        h8 = native_cpu_engine.compile_bpe_handle_from_bytes(raw, num_threads=8)
        assert h1 is not None and h8 is not None
        assert h1.vocab_size == h8.vocab_size == len(vocab)
        assert h1.merge_count == h8.merge_count == len(merges)
        e1 = NativeTokenizerEngine(backend, precompiled_handle=h1, verify_parity=True)
        e8 = NativeTokenizerEngine(backend, precompiled_handle=h8, verify_parity=True)
        assert (
            e1.tokenize_arrow(arr, truncate=False, emit_mask=False, num_threads=2).column("input_ids").to_pylist()
            == ref
        )
        assert (
            e8.tokenize_arrow(arr, truncate=False, emit_mask=False, num_threads=2).column("input_ids").to_pylist()
            == ref
        )


def test_spiece_line_carved_guard_and_literal_space_fallback():
    """Verify multi-line SentencePiece docs with guard tokens and literal U+2581 carve per line bit-identically."""
    tok = _build_synthetic_spiece_tokenizer()
    eng = NativeTokenizerEngine(tok, verify_parity=True)
    assert eng.uses_native_bpe is True

    samples = [
        "line1 hello world\n\nline2 has > </ guard here\nline3 plain hello world",
        "first line\nsecond line with \u2581 literal spiece\n\n\nthird line hello world!",
        "line0 <eos> special\nline1 > </ guard and <bos>\nline2 \u2581 and > </ both\nline3 tail",
        "> </ only guard",
        "\n\n> </\n\n",
    ]
    arr = pa.array(samples, type=pa.string())
    for split_special in (False, True):
        got = eng.tokenize_arrow(
            arr, truncate=False, emit_mask=True, split_special_tokens=split_special, num_threads=4
        )
        expected = _reference_encode_rows(
            tok, samples, max_length=None, eos_token_id=None, truncate=False, split_special_tokens=split_special
        )
        assert got.column("input_ids").to_pylist() == expected
        assert got.column("attention_mask").to_pylist() == [[1] * len(r) for r in expected]


def test_in_memory_engine_attachment_invalidation_and_pickle_safety():
    """Verify attach/resolve reuses the in-memory engine, invalidates on mutation, and keeps tokenizer picklable."""
    o200k = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    backend = _build_synthetic_bytelevel_tokenizer(o200k)
    raw = backend.to_str().encode("utf-8")
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    handle = native_cpu_engine.compile_bpe_handle_from_bytes(raw, num_threads=2)
    assert handle is not None

    eng1 = native_cpu_engine.attach_native_tokenizer_engine(hf_tok, precompiled_handle=handle)
    assert eng1 is not None and eng1.uses_native_bpe
    eng2 = native_cpu_engine.resolve_native_tokenizer_engine(hf_tok)
    assert eng2 is eng1

    # Tokenizer stays 100% picklable (no ctypes objects stored in tokenizer.__dict__)
    roundtripped = pickle.loads(pickle.dumps(hf_tok))
    assert roundtripped.encode("hello world", add_special_tokens=False) == hf_tok.encode(
        "hello world", add_special_tokens=False
    )

    # Mutating tokenizer via add_tokens() must invalidate and recompile seamlessly
    hf_tok.add_tokens(["<CUSTOM_ADDED_TOK>"])
    eng3 = native_cpu_engine.resolve_native_tokenizer_engine(hf_tok)
    assert eng3 is not None and eng3 is not eng1
    got = eng3.tokenize_arrow(pa.array(["pre <CUSTOM_ADDED_TOK> post"]), truncate=False, emit_mask=False)
    assert got.column("input_ids").to_pylist() == [
        hf_tok.encode("pre <CUSTOM_ADDED_TOK> post", add_special_tokens=False)
    ]


def test_spiece_lstrip_rstrip_added_token_across_newline_parity():
    """Verify SentencePiece lstrip/rstrip added tokens crossing newline boundaries match Rust bit-for-bit."""
    tok = _build_synthetic_spiece_tokenizer()
    tok.add_special_tokens(
        [
            AddedToken("<LSTRIP>", lstrip=True, special=True),
            AddedToken("<RSTRIP>", rstrip=True, special=True),
        ]
    )
    eng = NativeTokenizerEngine(tok, verify_parity=True)
    assert eng.uses_native_bpe is True

    samples = [
        "hello\n<LSTRIP>world",
        "hello\n\n  <LSTRIP>world",
        "hello<RSTRIP>\nworld",
        "hello<RSTRIP>  \n\nworld",
        "line1\n  <LSTRIP>line2\n\u2581line3",
        "line1\n> </ line2\n<LSTRIP>line3<RSTRIP>\nline4",
    ]
    arr = pa.array(samples, type=pa.string())
    for split_special in (False, True):
        got = eng.tokenize_arrow(
            arr, truncate=False, emit_mask=True, split_special_tokens=split_special, num_threads=4
        )
        expected = _reference_encode_rows(
            tok, samples, max_length=None, eos_token_id=None, truncate=False, split_special_tokens=split_special
        )
        assert got.column("input_ids").to_pylist() == expected
        assert got.column("attention_mask").to_pylist() == [[1] * len(r) for r in expected]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
