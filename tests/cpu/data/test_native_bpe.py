"""CPU tests for Halo's unified C11 native BPE engine and fused local-Parquet BFD/wrapped bake."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import halo.data.native_data_lib as ndl
from halo.data._ucd_tables import load_prebaked_unicode_tables
from halo.data.native_bpe import (
    _has_unsupported_added_token_flags,
    load_native_bpe_from_bytes,
    tokenize_arrow_native_bpe,
    try_run_native_text_parquet_bake,
)
from halo.data.native_data_lib import native_data_lib_info
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import _write_artifact, preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset


def _make_bytelevel_bpe_tokenizer(
    tmp_path: Path,
    *,
    single_word_special: bool = False,
    add_bos_in_config: bool = False,
    extra_config_added: dict | None = None,
) -> tuple[PreTrainedTokenizerFast, Path]:
    """Build a synthetic ByteLevel BPE fast tokenizer saved to ``tmp_path``."""
    # Standard GPT-2 bytes_to_unicode mapping for all 256 byte values.
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs, strict=True)}
    vocab = {b2u[b]: b for b in range(256)}
    merges = [
        (b2u[ord("t")], b2u[ord("h")]),
        (b2u[ord("t")] + b2u[ord("h")], b2u[ord("e")]),
        (b2u[ord(" ")], b2u[ord("t")] + b2u[ord("h")] + b2u[ord("e")]),
        (b2u[ord("h")], b2u[ord("e")]),
        (b2u[ord("l")], b2u[ord("l")]),
        (b2u[ord("h")] + b2u[ord("e")], b2u[ord("l")] + b2u[ord("l")]),
        (b2u[ord("h")] + b2u[ord("e")] + b2u[ord("l")] + b2u[ord("l")], b2u[ord("o")]),
    ]
    next_id = 256
    for a, b in merges:
        vocab[a + b] = next_id
        next_id += 1

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    o200k_pattern = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(o200k_pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    eos = AddedToken("<|eos|>", special=True, single_word=single_word_special)
    tok.add_special_tokens([eos])

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_dir / "tokenizer.json"))
    cfg = {
        "eos_token": "<|eos|>",
        "pad_token": "<|eos|>",
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    if add_bos_in_config:
        cfg["add_bos_token"] = True
    if extra_config_added is not None:
        cfg["added_tokens_decoder"] = extra_config_added
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(cfg))
    (tok_dir / "special_tokens_map.json").write_text(json.dumps({"eos_token": "<|eos|>", "pad_token": "<|eos|>"}))

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        eos_token="<|eos|>",
        pad_token="<|eos|>",
    )
    hf_tok.name_or_path = str(tok_dir)
    return hf_tok, tok_dir


def _make_spiece_bpe_tokenizer(tmp_path: Path) -> tuple[PreTrainedTokenizerFast, Path]:
    """Build a synthetic SentencePiece-style BPE tokenizer with byte_fallback and cross-space guard."""
    vocab: dict[str, int] = {"<unk>": 0, "<eos>": 1, "\u2581": 2}
    idx = 3
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?\n-'\"":
        vocab[ch] = idx
        idx += 1
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = idx
        idx += 1
    merges = [
        ("\u2581", "t"),
        ("\u2581t", "h"),
        ("\u2581th", "e"),
        ("h", "i"),
        ("a", "\u2581"),
        ("a\u2581", "b"),  # cross-space guard token!
    ]
    for a, b in merges:
        vocab[a + b] = idx
        idx += 1

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>", byte_fallback=True, fuse_unk=False))
    tok.normalizer = normalizers.Replace(" ", "\u2581")
    tok.add_special_tokens([AddedToken("<eos>", special=True)])

    tok_dir = tmp_path / "sp_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<eos>", "pad_token": "<eos>", "tokenizer_class": "PreTrainedTokenizerFast"})
    )
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        eos_token="<eos>",
        pad_token="<eos>",
    )
    hf_tok.name_or_path = str(tok_dir)
    return hf_tok, tok_dir


def test_unified_native_data_lib_builds_in_launch_tmpdir() -> None:
    info = native_data_lib_info()
    assert info["available"] is True, info
    assert info["error"] is None
    assert info["cache_path"] is not None
    assert "halo_native_data_cache" in info["cache_path"]


def test_added_token_flag_check_ignores_plain_strings() -> None:
    # Regression guard: str.lstrip / str.rstrip are callable methods, never added-token boolean flags.
    assert _has_unsupported_added_token_flags({"eos_token": "<|return|>", "bos_token": "<|startoftext|>"}) is False
    assert _has_unsupported_added_token_flags({"1": {"content": "<x>", "single_word": True}}) is True
    assert _has_unsupported_added_token_flags({"1": {"content": "<x>", "lstrip": True}}) is True
    assert _has_unsupported_added_token_flags({"1": {"content": "<x>", "rstrip": True}}) is True
    assert _has_unsupported_added_token_flags({"1": {"content": "<x>", "normalized": True}}) is True


def test_native_bpe_bytelevel_and_fused_bfd_match_stock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hf_tok, tok_dir = _make_bytelevel_bpe_tokenizer(tmp_path)
    texts = [
        "hello the world! 12345",
        "",
        None,
        "the hello <|eos|> again\n\nline two",
        "the quick fox " * 20,
        "single",
    ]
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": pa.array(texts, type=pa.string())}), pq_path)

    # 1. Tokenization parity (with empty & null rows, truncation, mask)
    col = pa.chunked_array([pa.array(texts, type=pa.string())])
    native_tbl = tokenize_arrow_native_bpe(
        col, hf_tok, max_length=32, append_eos=True, truncate=True, emit_mask=True, indices=None, num_proc=2
    )
    assert native_tbl is not None
    ds_raw = Dataset(pa.table({"text": pa.array(texts, type=pa.string())}))
    cfg_tok = PreprocessingConfig(
        model_name_or_path=str(tok_dir),
        mode="text",
        text_field="text",
        max_length=32,
        append_eos=True,
        pack_sequences=False,
        num_proc=1,
    )
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "0")
    stock_tok = tokenize_dataset(ds_raw, hf_tok, cfg_tok, "train")
    assert native_tbl.column("input_ids").to_pylist() == stock_tok["input_ids"]
    assert native_tbl.column("attention_mask").to_pylist() == stock_tok["attention_mask"]

    # 2. Fused BFD, bfd_split, and wrapped packing parity with empty/null rows
    for strategy in ("bfd", "bfd_split", "wrapped"):
        cfg_pack = PreprocessingConfig(
            model_name_or_path=str(tok_dir),
            mode="text",
            text_field="text",
            max_length=24,
            append_eos=True,
            pack_sequences=True,
            packing_strategy=strategy,
            num_proc=2,
        )
        stock_dir = tmp_path / f"stock_{strategy}"
        native_dir = tmp_path / f"native_{strategy}"
        monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "0")
        stock_res = preprocess_dataset(ds_raw, hf_tok, cfg_pack, str(stock_dir))
        monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
        native_meta = try_run_native_text_parquet_bake(
            str(pq_path), cfg_pack, str(native_dir), test_size=None, write_artifact=_write_artifact
        )
        assert native_meta is not None

        stock_ds = load_from_disk(str(stock_dir))["train"]
        native_ds = load_from_disk(str(native_dir))["train"]
        assert native_ds["input_ids"] == stock_ds["input_ids"]
        assert native_ds["seq_lengths"] == stock_ds["seq_lengths"]
        assert native_meta.total_train_examples == stock_res["metadata"].total_train_examples


@pytest.mark.parametrize("spiece", [False, True])
def test_native_bpe_parallel_piece_boundaries(tmp_path: Path, spiece: bool) -> None:
    make = _make_spiece_bpe_tokenizer if spiece else _make_bytelevel_bpe_tokenizer
    tok, _ = make(tmp_path)
    # Vary alignment across the 64-byte scanner boundary and mix short,
    # long, repeated and special pieces in a sliced, multi-chunk input.
    cases = [
        "x" * i
        + (" the hello it's ABCdef 123456  the!!hi... " * 7)
        + " abcdefghijklmnop abcdefghijklmnopq eé\n\n"
        + tok.eos_token
        + " the hi"
        for i in range(64)
    ]
    # Bytes 4 and 8 differ by the same bit, so the folded home addresses
    # collide. A cached answer must still compare all bytes of the piece.
    cases.extend(word + " the hello" * 16 for word in ("hellohello", "hellnhelmo", "hellohello"))
    expected = [tok.encode(s, add_special_tokens=False) + [tok.eos_token_id] for s in cases]
    chunk = pa.array(["skip", *cases * 32], type=pa.large_string()).slice(1)
    result = tokenize_arrow_native_bpe(
        pa.chunked_array([chunk, chunk]),
        tok,
        max_length=4096,
        append_eos=True,
        truncate=False,
        emit_mask=False,
        indices=None,
        num_proc=4,
    )
    assert result is not None
    assert result.column("input_ids").to_pylist() == expected * 64


@pytest.mark.parametrize("spiece", [False, True])
def test_large_native_batches_preserve_pending_merges_and_row_tails(tmp_path: Path, spiece: bool) -> None:
    make = _make_spiece_bpe_tokenizer if spiece else _make_bytelevel_bpe_tokenizer
    _, directory = make(tmp_path)
    path = directory / "tokenizer.json"
    spec = json.loads(path.read_bytes())
    model = spec["model"]
    model["ignore_merges"] = not spiece
    # This spelling exists but is unreachable by the SentencePiece merge rules.
    vocab = model["vocab"]
    for added in spec["added_tokens"]:
        vocab[added["content"]] = added["id"]
    vocab["phantom"] = len(vocab)
    path.write_text(json.dumps(spec, indent=2))
    eos = "<eos>" if spiece else "<|eos|>"
    backend = Tokenizer.from_file(str(path))
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=eos)
    tok.name_or_path = str(directory)
    cases = [
        ("phantom the abcdefghijklmnop! hi it's 0012345678\r\n" * 14) + eos,
        ("hello _the \x00abcd don't've I'LL xyz\n/n 12345678 " * 16) + "hello",
        "abcd" * 511 + " the",
    ]
    # Exercise the shared cache, split a >4 KiB row at EOS, and retain output
    # slices after the input has been released. Null/empty rows are discarded.
    expected = [backend.encode(text, add_special_tokens=False).ids[:1024] + [tok.eos_token_id] for text in cases]
    chunk = pa.array(["skip", *([None, *cases, ""] * 256)], type=pa.large_string()).slice(1)
    table = tokenize_arrow_native_bpe(
        pa.chunked_array([chunk, chunk]),
        tok,
        max_length=1025,
        append_eos=True,
        truncate=True,
        emit_mask=True,
        indices=None,
        num_proc=4,
    )
    assert table is not None
    del chunk
    assert table["input_ids"].combine_chunks().equals(pa.array(expected * 512, type=pa.list_(pa.int32())))
    masks = [[1] * len(row) for row in expected] * 512
    assert table["attention_mask"].combine_chunks().equals(pa.array(masks, type=pa.list_(pa.int8())))


def test_native_bpe_checks_overlapping_and_replaced_special_tokens(tmp_path: Path) -> None:
    hf_tok, tok_dir = _make_bytelevel_bpe_tokenizer(tmp_path)
    backend = hf_tok.backend_tokenizer
    # U+0100 already has ID zero in this vocabulary. Only the new markers grow it.
    markers = [f"<|marker{i}|>" for i in range(8)]
    backend.add_special_tokens([AddedToken(s, special=True) for s in ["\u0100", *markers]])
    path = tok_dir / "tokenizer.json"
    backend.save(str(path))
    raw = json.loads(path.read_text())
    # Keep the same vocabulary size and IDs but change a marker beyond the small probe set.
    for entry in raw["added_tokens"]:
        if entry["content"] == markers[-1]:
            entry["content"] = "<|stale|>"
    path.write_text(json.dumps(raw))
    texts = [f"the {marker} hello" for marker in markers]
    result = tokenize_arrow_native_bpe(
        pa.chunked_array([texts]),
        hf_tok,
        max_length=64,
        append_eos=False,
        truncate=False,
        emit_mask=False,
        indices=None,
        num_proc=2,
    )
    assert result is not None
    assert result.column("input_ids").to_pylist() == [backend.encode(s, add_special_tokens=False).ids for s in texts]


def test_native_bpe_spiece_handles_guards_and_literal_metaspace_without_fallback(tmp_path: Path) -> None:
    hf_tok, tok_dir = _make_spiece_bpe_tokenizer(tmp_path)
    texts = [
        "the hi world",
        "a b cross space guard here",
        "literal \u2581 metaspace and emoji 🚀🔥",
        "line1\na b\nline3 <eos> tail",
    ]
    col = pa.chunked_array([pa.array(texts, type=pa.string())])
    native_tbl = tokenize_arrow_native_bpe(
        col, hf_tok, max_length=128, append_eos=True, truncate=False, emit_mask=False, indices=None, num_proc=2
    )
    assert native_tbl is not None
    expected = [hf_tok.encode(t, add_special_tokens=False) + [hf_tok.eos_token_id] for t in texts]
    assert native_tbl.column("input_ids").to_pylist() == expected


def test_native_bpe_rejects_complex_added_tokens_and_config_overrides(tmp_path: Path) -> None:
    # 1. single_word=True added token must be rejected by both JSON loader and tokenize fast path
    hf_tok, tok_dir = _make_bytelevel_bpe_tokenizer(tmp_path / "sw", single_word_special=True)
    assert load_native_bpe_from_bytes((tok_dir / "tokenizer.json").read_bytes(), num_threads=1) is None
    col = pa.chunked_array([pa.array(["foo<|eos|>bar"], type=pa.string())])
    assert (
        tokenize_arrow_native_bpe(
            col, hf_tok, max_length=64, append_eos=True, truncate=False, emit_mask=False, indices=None, num_proc=1
        )
        is None
    )

    # 2. add_bos_token=True in tokenizer_config.json must cause standalone bake to return None (fall back to AutoTokenizer)
    _, bos_dir = _make_bytelevel_bpe_tokenizer(tmp_path / "bos", add_bos_in_config=True)
    pq_path = tmp_path / "bos.parquet"
    pq.write_table(pa.table({"text": pa.array(["hello world"], type=pa.string())}), pq_path)
    cfg = PreprocessingConfig(
        model_name_or_path=str(bos_dir),
        mode="text",
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    assert (
        try_run_native_text_parquet_bake(
            str(pq_path), cfg, str(tmp_path / "out"), test_size=None, write_artifact=_write_artifact
        )
        is None
    )

    # 3. Added token in tokenizer_config.json absent from tokenizer.json must fall back cleanly
    _, extra_dir = _make_bytelevel_bpe_tokenizer(
        tmp_path / "extra",
        extra_config_added={"999": {"content": "<|missing_from_json|>", "special": True}},
    )
    cfg_extra = PreprocessingConfig(
        model_name_or_path=str(extra_dir),
        mode="text",
        text_field="text",
        max_length=64,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=1,
    )
    assert (
        try_run_native_text_parquet_bake(
            str(pq_path), cfg_extra, str(tmp_path / "out2"), test_size=None, write_artifact=_write_artifact
        )
        is None
    )


def test_bytelevel_terminal_merges_match_hf(tmp_path: Path) -> None:
    _, tok_dir = _make_bytelevel_bpe_tokenizer(tmp_path)
    config = json.loads((tok_dir / "tokenizer.json").read_bytes())
    for ignore_merges in (False, True):
        config["model"]["ignore_merges"] = ignore_merges
        payload = json.dumps(config)
        hf = Tokenizer.from_str(payload)
        native = load_native_bpe_from_bytes(payload.encode(), num_threads=4)
        assert native is not None
        for text in ("ax", "th", "tha", "ath", "the", " the", "hello", "helloth", "é", "l" * 24, "l" * 25):
            assert native.encode_one(text) == hf.encode(text, add_special_tokens=False).ids


def test_raw_vocab_miss_with_nonunique_or_added_ids(tmp_path: Path) -> None:
    _, tok_dir = _make_bytelevel_bpe_tokenizer(tmp_path)
    config = json.loads((tok_dir / "tokenizer.json").read_bytes())
    model = config["model"]
    model["ignore_merges"] = True
    vocab = model["vocab"]

    # Non-unique IDs: a rule for "th" now also applies to the absent "tb".
    original = vocab["b"]
    vocab["b"] = vocab["h"]
    native = load_native_bpe_from_bytes(json.dumps(config).encode(), num_threads=1)
    assert native is not None
    assert native.encode_one("tb") == [vocab["th"]]
    assert native.encode_one("tbe") == [vocab["the"]]
    vocab["b"] = original

    # The added spelling is not a literal input match, but its ID is reachable
    # by a merge of the mapped space and x, despite having no raw vocab entry.
    added = config["added_tokens"][0]
    added["content"] = "Ġx"
    model["merges"].append(["Ġ", "x"])
    native = load_native_bpe_from_bytes(json.dumps(config).encode(), num_threads=4)
    assert native is not None
    assert native.encode_one(" x") == [added["id"]]
    added["id"] = vocab["z"]
    native = load_native_bpe_from_bytes(json.dumps(config).encode(), num_threads=1)
    assert native is not None
    assert native.encode_one(" x") == [vocab["z"]]


def _fill_dense_pairs(model: dict) -> None:
    """Exercise the packed rank table without changing the priority of existing merges."""
    vocab = model["vocab"]
    symbols = [s for s, token_id in vocab.items() if token_id < 160]
    for left in symbols:
        for right in symbols:
            if left + right not in vocab:
                vocab[left + right] = len(vocab)
                model["merges"].append([left, right])


def test_dense_merge_ranks_and_sparse_ids_match_hf(tmp_path: Path) -> None:
    _, tok_dir = _make_bytelevel_bpe_tokenizer(tmp_path)
    config = json.loads((tok_dir / "tokenizer.json").read_bytes())
    model = config["model"]
    vocab = model["vocab"]
    vocab["<|eos|>"] = len(vocab)
    _fill_dense_pairs(model)

    # Each contraction changes both neighboring candidates. The winning
    # pair at the next step can be on either side, including at a rank tie.
    for left, right in (("aa", "aa"), ("aaaa", "aa"), ("aa", "aaaa"), ("ab", "cd"), ("abcd", "ef")):
        if left + right not in vocab:
            vocab[left + right] = len(vocab)
        model["merges"].append([left, right])
    vocab["abcdef"] = (1 << 18) - 1
    # These two right IDs agree in their low 16 bits. After the first
    # contractions the same left ID must still select two distinct rules.
    vocab["ef"] = vocab["cd"] + (1 << 16)
    vocab["abef"] = len(vocab)
    model["merges"].append(["ab", "ef"])

    # A newly exposed rank-zero rule beats the already available z + w.
    # Admit the rule before its operand is formed: ranks need not increase.
    vocab["xyz"] = len(vocab)
    model["merges"].insert(0, ["xy", "z"])

    # Overlapping pairs, ties, escaped strings and both inline and longer vocabulary keys.
    texts = ["a" * n for n in (2, 3, 16, 17, 24, 25, 127)]
    texts += ["abcdef", "abcdefabcdef", "xabcdefx", "a" * 23, "a" * 26, "abcdef" * 5]
    texts += ["abcd", "abef", "abcdabef", "abefabcd" * 4]
    texts += ["xyzw", "xyzwxyzw", "xyzw" * 6, "xyzw" * 6 + "q"]
    texts += ["the hell hello!", "abcabcabc", 'ab\\cd"\n', "café", "ab\x00ab", "abcdefgh"]
    vocab["abcdefgh"] = len(vocab)
    for ignore_merges in (False, True):
        model["ignore_merges"] = ignore_merges
        payload = json.dumps(config, ensure_ascii=False, indent=2)
        hf = Tokenizer.from_str(payload)
        native = load_native_bpe_from_bytes(payload.encode(), num_threads=4)
        assert native is not None
        for text in texts:
            assert native.encode_one(text) == hf.encode(text, add_special_tokens=False).ids

    # Reject a missing separator even in the middle of a run of uniform pairs.
    malformed = json.dumps(config).replace('["a", "b"]', '["a" "b"]', 1)
    assert load_native_bpe_from_bytes(malformed.encode(), num_threads=1) is None

    # A merged ID that cannot be represented in the compact table must not truncate.
    model["ignore_merges"] = False
    vocab["ab"] = 400_000
    native = load_native_bpe_from_bytes(json.dumps(config).encode(), num_threads=2)
    assert native is not None
    assert native.encode_one("ab") == [400_000]
    assert native.encode_one("abcdef") == [vocab["abcdef"]]
    assert native.encode_one("xyzw") == [vocab["xyz"], vocab["w"]]


def test_parallel_bpe_boundary_competition_and_rank_inversions(tmp_path: Path) -> None:
    _, tok_dir = _make_bytelevel_bpe_tokenizer(tmp_path)
    config = json.loads((tok_dir / "tokenizer.json").read_bytes())
    model = config["model"]
    vocab = model["vocab"]
    vocab["<|eos|>"] = len(vocab)
    # In abcd, premerging ab exposes abc before cd. In efgh and ijkl
    # a growing neighbor steals an atom from an apparent local winner.
    merges = [
        ("ab", "c"),
        ("c", "d"),
        ("a", "b"),
        ("ef", "g"),
        ("e", "f"),
        ("g", "h"),
        ("j", "kl"),
        ("k", "l"),
        ("i", "j"),
        ("m", "m"),
        ("mm", "m"),
        ("n", "o"),
        ("p", "q"),
        ("no", "pq"),
    ]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    model["merges"] = merges
    _fill_dense_pairs(model)
    backend = Tokenizer.from_str(json.dumps(config))
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|eos|>")
    words = ["abcd", "efgh", "ijkl", "mmm", "mmmmm", "nopq", "Abcd", "éabc"]
    words += ["m" * k for k in (14, 15, 16, 17)]
    # Exercise the queued Arrow path, not only the single-string encoder.
    cases = [word + " nopq abcd efgh ijkl mmm" * 24 for word in words]
    expected = [backend.encode(s, add_special_tokens=False).ids for s in cases]
    result = tokenize_arrow_native_bpe(
        pa.chunked_array([cases * 192]),
        tok,
        max_length=4096,
        append_eos=False,
        truncate=False,
        emit_mask=False,
        indices=None,
        num_proc=4,
    )
    assert result is not None
    assert result.column("input_ids").to_pylist() == expected * 192


def test_native_bpe_supplementary_nfc_and_malformed_json_guards(tmp_path: Path) -> None:
    # 1. Supplementary-plane NFC code point U+2F800 -> U+4E3D must trigger NFC fallback instead of
    # silently encoding un-normalized bytes, while already-NFC text encodes bit-for-bit.
    _, tok_dir = _make_bytelevel_bpe_tokenizer(tmp_path / "nfc")
    raw_json = json.loads((tok_dir / "tokenizer.json").read_text())
    raw_json["normalizer"] = {"type": "NFC"}
    nfc_json = tok_dir / "tokenizer.json"
    nfc_json.write_text(json.dumps(raw_json))
    nfc_tok = PreTrainedTokenizerFast(tokenizer_file=str(nfc_json), eos_token="<|eos|>", pad_token="<|eos|>")
    nfc_tok.name_or_path = str(tok_dir)

    needs_nfc_col = pa.chunked_array([pa.array(["hello \U0002f800 world"], type=pa.string())])
    assert (
        tokenize_arrow_native_bpe(
            needs_nfc_col,
            nfc_tok,
            max_length=64,
            append_eos=True,
            truncate=False,
            emit_mask=False,
            indices=None,
            num_proc=2,
        )
        is None
    )
    clean_texts = ["the \u4e3d same", "hello world"]
    clean_col = pa.chunked_array([pa.array(clean_texts, type=pa.string())])
    clean_tbl = tokenize_arrow_native_bpe(
        clean_col, nfc_tok, max_length=64, append_eos=True, truncate=False, emit_mask=False, indices=None, num_proc=2
    )
    assert clean_tbl is not None
    expected = [nfc_tok.encode(t, add_special_tokens=False) + [nfc_tok.eos_token_id] for t in clean_texts]
    assert clean_tbl.column("input_ids").to_pylist() == expected

    # 2. Malformed JSON (missing comma, trailing comma, trailing garbage) must be rejected cleanly.
    valid_bytes = nfc_json.read_bytes()
    assert load_native_bpe_from_bytes(valid_bytes, num_threads=1) is not None
    assert load_native_bpe_from_bytes(valid_bytes + b" trailing", num_threads=1) is None
    missing_comma = valid_bytes.replace(b'"version":', b'"_extra": 1 "version":', 1)
    assert missing_comma != valid_bytes
    assert load_native_bpe_from_bytes(missing_comma, num_threads=1) is None
    trailing_comma = valid_bytes[:-1] + b",}"
    assert load_native_bpe_from_bytes(trailing_comma, num_threads=1) is None


def test_prebaked_unicode_tables_match_live_ucd_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-baked UCD tables in _ucd_tables match live unicodedata scan bit-for-bit."""
    prebaked = load_prebaked_unicode_tables(unicodedata.unidata_version)
    assert prebaked is not None, f"Expected pre-baked UCD table for {unicodedata.unidata_version}"

    monkeypatch.setattr(ndl, "load_prebaked_unicode_tables", lambda _ver: None)
    monkeypatch.setattr(ndl, "_cache_dir", lambda: tmp_path / "empty_ucd_cache")
    live = ndl._build_unicode_tables()

    assert prebaked[0] == live[0]
    assert np.array_equal(prebaked[1], live[1])
    assert np.array_equal(prebaked[2], live[2])
    assert np.array_equal(prebaked[3], live[3])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
