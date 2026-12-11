"""CPU tests for Halo's unified C11 native BPE engine and fused local-Parquet BFD/wrapped bake."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
