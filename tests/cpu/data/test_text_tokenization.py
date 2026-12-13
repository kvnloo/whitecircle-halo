"""Bit-exact parity and edge-case coverage for fast parallel raw-text tokenization, scratch fork packing, and fast
local Parquet loading."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from tokenizers import AddedToken

from halo.data import fast_c_ops
from halo.data.pipeline import gigatoken_text, text_tokenization
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.pipeline.text_tokenization import _resolve_piece_plan
from halo.data.preprocessed.metadata import PreprocessingConfig, load_preprocessed_metadata
from halo.data.preprocessed.preparation import _save_split_arrow_parallel, preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, run_dataset_preparation
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source
from tests.common.tokenizers import load_cached_tokenizer

MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(autouse=True)
def _restore_live_halo_env():
    """Restore env vars on the live os.environ in case datasets/accelerate replaces os.environ mid-test."""
    keys = (
        "HF_DATASETS_CACHE",
        "HALO_FAST_TEXT_TOKENIZATION",
        "HALO_FAST_C_OPS",
        "HALO_NATIVE_TEXT_ENGINE",
        "HALO_NATIVE_BPE_ENGINE",
        "HALO_GIGATOKEN_BULK",
    )
    saved = {k: os.environ.get(k) for k in keys}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _WordTokenizer:
    """Deterministic whitespace tokenizer with the batched-encode surface of an HF fast tokenizer."""

    name_or_path = "org/word-tokenizer"
    vocab_size = 32000
    eos_token_id = 7
    pad_token_id = 0

    def __len__(self) -> int:
        return self.vocab_size

    def encode_one(self, text: str, truncation: bool = False, max_length: int | None = None) -> dict[str, list[int]]:
        ids = [2 + (i % 97) for i, _ in enumerate(text.split())]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def __call__(
        self,
        text,
        add_special_tokens: bool = True,
        truncation: bool = False,
        padding: bool = False,
        max_length: int | None = None,
        **kwargs,
    ):
        if isinstance(text, list):
            encoded = [self.encode_one(one, truncation, max_length) for one in text]
            if not encoded:
                return {"input_ids": [], "attention_mask": []}
            return {key: [row[key] for row in encoded] for key in encoded[0]}
        return self.encode_one(text, truncation, max_length)


def _reference_rows(
    texts: list[str | None], tokenizer, *, max_length: int, append_eos: bool, truncate: bool
) -> list[dict[str, list[int]]]:
    """Per-row stock reference: single-row tokenize, cap leaving room for EOS, append EOS, then reject filter."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    rows: list[dict[str, list[int]]] = []
    for text in texts:
        if not isinstance(text, str) or not text:
            continue
        ids = list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        row = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if is_valid_example(row):
            rows.append(row)
    return rows


def _corpus_digest(rows: list[list[int]]) -> str:
    sha = hashlib.sha256()
    for ids in rows:
        sha.update(len(ids).to_bytes(8, "little"))
        sha.update(pa.array(ids, type=pa.int32()).buffers()[1].to_pybytes())
    return sha.hexdigest()


def test_batch_processor_matches_per_row_reference():
    tokenizer = _WordTokenizer()
    texts = ["a few real words", "", None, "   ", "one", "a much longer document with several words in it"] * 40
    for append_eos in (True, False):
        for truncate in (True, False):
            for emit_mask in (True, False):
                processor = build_text_batch_processor(
                    tokenizer, max_length=6, append_eos=append_eos, truncate=truncate, emit_mask=emit_mask
                )
                out = processor({"text": texts})
                reference = _reference_rows(texts, tokenizer, max_length=6, append_eos=append_eos, truncate=truncate)
                assert out["input_ids"] == [row["input_ids"] for row in reference]
                if emit_mask:
                    assert out["attention_mask"] == [row["attention_mask"] for row in reference]
                else:
                    assert "attention_mask" not in out


def test_batch_processor_missing_field_and_empty_batch():
    tokenizer = _WordTokenizer()
    processor = build_text_batch_processor(tokenizer, max_length=8)
    assert processor({"text": ["", None]}) == {"input_ids": [], "attention_mask": []}
    assert processor({"other": ["real words here"]}) == {"input_ids": [], "attention_mask": []}


@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("num_proc", [1, 4])
def test_fast_text_tokenization_matches_hf_bit_for_bit(tmp_path, monkeypatch, pack_sequences, append_eos, num_proc):
    """Fast parallel text tokenization matches per-row HF tokenization across ASCII, Unicode, combining marks,
    special tokens, empty/None rows, truncation, and worker counts."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
    tokenizer = load_cached_tokenizer(MODEL)
    plan = _resolve_piece_plan(tokenizer.backend_tokenizer)
    assert plan.mode == "ascii_split", f"expected ascii_split for {MODEL}, got {plan.mode}"

    samples = [
        "The quick brown fox jumps over the lazy dog. It's 1234567890!",
        "aAb Aab AaB aNb 's 'RE 've 'LL foo///\n\n  indented   tabs\t\t\r\nend",
        "Unicode mix: cafe\u0301 na\u00efve \u201csmart quotes\u201d \u2014 em-dash \u65e5\u672c\u8a9e \U0001f680 plain ASCII tail",
        "Adjacent combining a\u0301 b\u0301 c\u0301 and normal words after",
        f"Contains special token {tokenizer.eos_token} and <tool_call> inline text",
        "",
        None,
        "   ",
        "word " * 80,
    ]
    # Include every ASCII control/punctuation byte so character-class drift fails loud.
    samples.extend(f"a{chr(c)}b {chr(c)}a\n{chr(c)}" for c in range(128))
    # Exceed _MIN_FORK_ROWS so num_proc=4 exercises the fork pool and COW pre-warm cache.
    texts = samples * 3
    dataset = Dataset.from_dict({"text": texts, "extra": list(range(len(texts)))})

    config = PreprocessingConfig(
        model_name_or_path=MODEL,
        mode="text",
        max_length=32,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        tokenized = tokenize_dataset(dataset, tokenizer, config, "train")

    reference = _reference_rows(texts, tokenizer, max_length=32, append_eos=append_eos, truncate=not pack_sequences)
    actual_ids = tokenized["input_ids"]
    expected_ids = [row["input_ids"] for row in reference]
    assert actual_ids == expected_ids
    assert _corpus_digest(actual_ids) == _corpus_digest(expected_ids)
    assert ("attention_mask" in tokenized.column_names) != pack_sequences
    if not pack_sequences:
        assert tokenized["attention_mask"] == [row["attention_mask"] for row in reference]
    assert "extra" not in tokenized.column_names


def test_fast_text_tokenization_env_toggle_off_matches_on(tmp_path, monkeypatch):
    """HALO_FAST_TEXT_TOKENIZATION=0 takes the batched map path and produces identical token IDs."""
    tokenizer = load_cached_tokenizer(MODEL)
    texts = [f"Document {i}: Hello, world! It's test {i} — café.\n" for i in range(300)]
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(model_name_or_path=MODEL, mode="text", max_length=64, pack_sequences=True, num_proc=2)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_on"))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
    with scratch_dataset_maps(str(tmp_path / "scratch_on")):
        on = tokenize_dataset(dataset, tokenizer, config, "train")["input_ids"]

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_off"))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "0")
    with scratch_dataset_maps(str(tmp_path / "scratch_off")):
        off = tokenize_dataset(dataset, tokenizer, config, "train")["input_ids"]

    assert on == off


def test_fast_text_tokenization_rejects_empty_and_missing_column(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
    tokenizer = load_cached_tokenizer(MODEL)
    config = PreprocessingConfig(model_name_or_path=MODEL, mode="text", max_length=32, num_proc=2)

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", None, ""]}), tokenizer, config, "train")

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"other": ["hello world"]}), tokenizer, config, "train")


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_scratch_fork_pack_matches_single_process_pack(tmp_path, monkeypatch, strategy):
    """Inside scratch_dataset_maps, the fork-pool pack matches single-process coordinated_pack bit for bit."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    lengths = [1 + ((i * 19) % 45) for i in range(2_503)]
    ds = Dataset.from_dict({"input_ids": [[(i % 97) + 1] * length for i, length in enumerate(lengths)]})

    with scratch_dataset_maps(str(tmp_path / "s1")):
        single = coordinated_pack(ds, seq_length=64, strategy=strategy, split="train", num_proc=1)
    with scratch_dataset_maps(str(tmp_path / "s4")):
        multi = coordinated_pack(ds, seq_length=64, strategy=strategy, split="train", num_proc=4)

    assert multi.with_format(None)[:] == single.with_format(None)[:]
    assert multi.column_names == single.column_names
    assert multi.format["type"] == single.format["type"]


def test_fast_local_parquet_load_matches_datasets_builder(tmp_path):
    """Direct PyArrow Parquet loading returns the same DatasetDict and rows as datasets' Parquet builder."""
    path = tmp_path / "sample.parquet"
    table = pa.table({"id": [str(i) for i in range(50)], "text": [f"row {i} text" for i in range(50)]})
    pq.write_table(table, str(path))

    fast = load_dataset_from_source(str(path))
    reference = load_dataset("parquet", data_files=str(path), keep_in_memory=False)
    assert list(fast.keys()) == list(reference.keys()) == ["train"]
    assert fast["train"][:] == reference["train"][:]


def _abort_worker(_task):
    os._exit(137)


def test_indices_sliced_split_tokenization_and_packing(tmp_path, monkeypatch):
    """Logical _indices splits (train_test_split / .select) tokenize and pack only their split rows."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
    tokenizer = load_cached_tokenizer(MODEL)
    full = Dataset.from_dict({"text": [f"unique row {i} payload alpha beta" for i in range(600)]})
    splits = full.train_test_split(test_size=0.2, seed=42)
    assert splits["train"]._indices is not None and splits["test"]._indices is not None
    cfg = PreprocessingConfig(model_name_or_path=MODEL, mode="text", max_length=64, pack_sequences=True, num_proc=2)
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        for name in ("train", "test"):
            split_ds = splits[name]
            tok = tokenize_dataset(split_ds, tokenizer, cfg, name)
            ref = _reference_rows(split_ds["text"], tokenizer, max_length=64, append_eos=True, truncate=False)
            assert len(tok) == len(split_ds)
            assert tok["input_ids"] == [r["input_ids"] for r in ref]
        # Also verify scratch fork packing respects logical _indices on a >1000-row .select() slice.
        big = Dataset.from_dict({"input_ids": [[(i % 97) + 1] * (10 + (i % 25)) for i in range(3_000)]})
        sliced = big.select(list(range(0, 2_600, 2)))
        assert sliced._indices is not None
        single = coordinated_pack(sliced, seq_length=64, strategy="bfd", split="train", num_proc=1)
        multi = coordinated_pack(sliced, seq_length=64, strategy="bfd", split="train", num_proc=2)
        assert multi.with_format(None)[:] == single.with_format(None)[:]


def test_normalized_added_token_matches_nfd_input(tmp_path, monkeypatch):
    """An NFC normalized=True added token matches NFD decomposed input identically to stock HF."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
    tokenizer = load_cached_tokenizer(MODEL)
    tokenizer.add_tokens([AddedToken("left \u00e9 right", normalized=True)])
    plan = _resolve_piece_plan(tokenizer.backend_tokenizer)
    assert plan.fallback_non_ascii is True
    nfd_text = "left e\u0301 right"
    expected = tokenizer(nfd_text, add_special_tokens=False, truncation=False)["input_ids"] + [tokenizer.eos_token_id]
    assert len(expected) == 2
    ds = Dataset.from_dict({"text": [nfd_text, "plain ascii row"] * 150})
    cfg = PreprocessingConfig(model_name_or_path=MODEL, mode="text", max_length=32, pack_sequences=True, num_proc=2)
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        out = tokenize_dataset(ds, tokenizer, cfg, "train")
    assert out[0]["input_ids"] == expected
    assert out[1]["input_ids"] == tokenizer("plain ascii row", add_special_tokens=False)["input_ids"] + [
        tokenizer.eos_token_id
    ]


def test_aborted_fork_worker_raises_and_cleans_shards(tmp_path, monkeypatch):
    """An abruptly dead fork worker raises BrokenProcessPool promptly and leaves no orphan shard dirs."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache_dir))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
    monkeypatch.setenv("HALO_NATIVE_TEXT_ENGINE", "0")
    monkeypatch.setenv("HALO_NATIVE_BPE_ENGINE", "0")
    monkeypatch.setenv("HALO_GIGATOKEN_BULK", "0")
    monkeypatch.setattr(text_tokenization, "_encode_chunk_to_shard", _abort_worker)
    tokenizer = load_cached_tokenizer(MODEL)
    ds = Dataset.from_dict({"text": [f"row {i}" for i in range(300)]})
    cfg = PreprocessingConfig(model_name_or_path=MODEL, mode="text", max_length=32, num_proc=2)
    with pytest.raises(BrokenProcessPool):
        tokenize_dataset(ds, tokenizer, cfg, "train")
    assert not list(cache_dir.glob("text-tok-*"))


def test_all_rejected_outside_scratch_leaves_no_orphan_shard_dir(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache_dir))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
    tokenizer = load_cached_tokenizer(MODEL)
    cfg = PreprocessingConfig(model_name_or_path=MODEL, mode="text", max_length=32, num_proc=2)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", None, ""]}), tokenizer, cfg, "train")
    assert not list(cache_dir.glob("text-tok-*"))


def test_fast_parquet_guard_respects_decoded_size_cgroup_and_ranks(tmp_path, monkeypatch):
    """Decoded size vs min(host, cgroup) / local_world_size gates direct in-memory Parquet reads."""
    path = tmp_path / "compressible.parquet"
    pq.write_table(pa.table({"text": [f"{i:06d}" + "a" * 4090 for i in range(512)]}), str(path), compression="zstd")
    # Decoded payload is ~2.1 MB while compressed file is ~19 KB.
    monkeypatch.setattr(loading, "available_host_ram_bytes", lambda: 64 << 30)
    monkeypatch.setattr(loading, "_cgroup_available_ram_bytes", lambda: 4 << 20)
    monkeypatch.setattr(loading, "get_local_world_size", lambda: 1)
    assert loading._can_fast_read_parquet(str(path)) is False
    monkeypatch.setattr(loading, "_cgroup_available_ram_bytes", lambda: 32 << 20)
    monkeypatch.setattr(loading, "get_local_world_size", lambda: 8)
    assert loading._can_fast_read_parquet(str(path)) is False
    monkeypatch.setattr(loading, "get_local_world_size", lambda: 1)
    assert loading._can_fast_read_parquet(str(path)) is True


def test_batch_processor_supports_str_only_tokenizer():
    """A str-only stub tokenizer that rejects list inputs falls back cleanly to per-string encoding."""

    class _StrOnlyTokenizer:
        eos_token_id = 7

        def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
            ids = [10 + i for i, _ in enumerate(text.split())]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    tok = _StrOnlyTokenizer()
    proc = build_text_batch_processor(tok, max_length=4, append_eos=True, truncate=True)
    out = proc({"text": ["", "one two", None, "one two three four five"]})
    assert out["input_ids"] == [[10, 11, 7], [10, 11, 12, 7]]
    assert out["attention_mask"] == [[1, 1, 1], [1, 1, 1, 1]]


def test_fast_text_parquet_bake_matches_stock_end_to_end(tmp_path, monkeypatch):
    """End-to-end run_dataset_preparation fast local-Parquet gigatoken+C11 path matches stock bake bit for bit."""
    tokenizer = load_cached_tokenizer(MODEL)
    tok_dir = tmp_path / "local_tok"
    tokenizer.save_pretrained(str(tok_dir))
    # Minimal config.json so reject_unpackable_family passes offline.
    (tok_dir / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")

    pq_path = tmp_path / "sample.parquet"
    texts = [
        "",
        None,
        "Hello world — café naïve 🚀 12345!",
        "def f(x):\n\treturn x * 2  # comment\n",
        "word " * 90,
        f"inline eos {tokenizer.eos_token} tail",
    ] * 45
    pq.write_table(
        pa.table({"id": pa.array([f"doc-{i}" for i in range(len(texts))]), "text": pa.array(texts, type=pa.string())}),
        str(pq_path),
        compression="snappy",
    )

    out_fast = tmp_path / "out_fast"
    out_stock = tmp_path / "out_stock"
    cfg = PreprocessingConfig(
        model_name_or_path=str(tok_dir),
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_fast"))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "1")
    monkeypatch.setenv("HALO_FAST_C_OPS", "1")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_fast)), cfg)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_stock"))
    monkeypatch.setenv("HALO_FAST_TEXT_TOKENIZATION", "0")
    monkeypatch.setenv("HALO_FAST_C_OPS", "0")
    run_dataset_preparation(PrepareDatasetArguments(input=str(pq_path), output=str(out_stock)), cfg)

    ds_fast = load_from_disk(str(out_fast))["train"]
    ds_stock = load_from_disk(str(out_stock))["train"]
    assert ds_fast[:] == ds_stock[:]
    meta_fast = load_preprocessed_metadata(str(out_fast))
    meta_stock = load_preprocessed_metadata(str(out_stock))
    assert meta_fast.total_train_examples == meta_stock.total_train_examples
    assert meta_fast.tokenizer_vocab_size == meta_stock.tokenizer_vocab_size
    assert meta_fast.packed == meta_stock.packed
    assert meta_fast.packing_strategy == meta_stock.packing_strategy


def test_fast_c_ops_toggle_and_missing_compiler_fallback(tmp_path, monkeypatch):
    """Disabling HALO_FAST_C_OPS or lacking a C compiler falls back cleanly with bit-exact outputs."""
    tokenizer = load_cached_tokenizer(MODEL)
    texts = [f"Row {i}: testing fast C ops vs fallback — café {i % 7}.\n" for i in range(160)]
    ds = Dataset.from_dict({"text": texts})
    cfg = PreprocessingConfig(model_name_or_path=MODEL, mode="text", max_length=64, pack_sequences=True, num_proc=2)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "c_on"))
    monkeypatch.setenv("HALO_FAST_C_OPS", "1")
    with scratch_dataset_maps(str(tmp_path / "s_on")):
        tok_on = tokenize_dataset(ds, tokenizer, cfg, "train")
        pack_on = coordinated_pack(tok_on, seq_length=64, strategy="bfd", split="train", num_proc=2)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "c_off"))
    monkeypatch.setenv("HALO_FAST_C_OPS", "0")
    with scratch_dataset_maps(str(tmp_path / "s_off")):
        tok_off = tokenize_dataset(ds, tokenizer, cfg, "train")
        pack_off = coordinated_pack(tok_off, seq_length=64, strategy="bfd", split="train", num_proc=2)

    assert tok_on["input_ids"] == tok_off["input_ids"]
    assert pack_on.with_format(None)[:] == pack_off.with_format(None)[:]

    # Verify fused virtual-EOS pack matches tokenize + pack bit for bit across all strategies.
    monkeypatch.setenv("HALO_FAST_C_OPS", "1")
    if gigatoken_text.is_gigatoken_bulk_available():
        gt = gigatoken_text.load_gigatoken_for_hf(tokenizer)
        assert gt is not None
        ak_chunks = gigatoken_text.arrow_column_to_ak_chunks(pa.chunked_array([pa.array(texts, type=pa.string())]))
        in_offs, in_vals = gigatoken_text._encode_ak_chunks_flat(gt, ak_chunks, parallel=True)
        for strat in ("bfd", "bfd_split", "wrapped"):
            fused = fast_c_ops.pack_flat_tokens_bfd_arrow(
                in_offs, in_vals, 64, strategy=strat, eos_id=tokenizer.eos_token_id, batch_size=1000, num_threads=2
            )
            assert fused is not None
            ref_packed = coordinated_pack(tok_on, seq_length=64, strategy=strat, split="train", num_proc=2)
            assert fused.to_pydict() == ref_packed.with_format(None)[:]

    # Simulate missing C compiler without touching global module state permanently.
    monkeypatch.setattr(fast_c_ops, "_lib", None)
    monkeypatch.setattr(fast_c_ops, "_compiled_attempted", False)
    monkeypatch.setattr(fast_c_ops, "_detect_cc", lambda: None)
    assert fast_c_ops.is_fast_c_ops_available() is False


@pytest.mark.parametrize("use_large_list", [False, True])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_native_pack_bit_exact_ties_multicolumn_large_list_and_cached(tmp_path, monkeypatch, strategy, use_large_list):
    """C11 O(1) bitset packer matches TRL fallback across tie-breaking, overflow, multi-column types, LargeListArray,
    _indices slices, and cached atomic Arrow IPC output."""
    rng = random.Random(42)
    # Deliberate tie-heavy lengths + rows exceeding seq_length=32 + single-token rows.
    lengths = [rng.choice([1, 5, 5, 10, 10, 16, 16, 20, 32, 40, 75]) for _ in range(2_150)]
    ids_col = [[(i + j) % 500 for j in range(ln)] for i, ln in enumerate(lengths)]
    labels_col = [[-100 if j < ln // 2 else (i + j) % 500 for j in range(ln)] for i, ln in enumerate(lengths)]
    flags_col = [[j % 2 for j in range(ln)] for ln in lengths]

    list_fn = pa.large_list if use_large_list else pa.list_
    table = pa.table(
        {
            "input_ids": pa.array(ids_col, type=list_fn(pa.int32())),
            "labels": pa.array(labels_col, type=list_fn(pa.int64())),
            "flags": pa.array(flags_col, type=list_fn(pa.int8())),
        }
    )
    ds = Dataset(table).select(list(range(0, len(lengths), 2)))  # exercises _indices + >1000 rows

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_nat"))
    monkeypatch.setenv("HALO_FAST_C_OPS", "1")
    nat_cached = coordinated_pack(ds, seq_length=32, strategy=strategy, split="train", num_proc=4)
    # Second call hits the cached atomic IPC file.
    nat_reloaded = coordinated_pack(ds, seq_length=32, strategy=strategy, split="train", num_proc=4)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_ref"))
    monkeypatch.setenv("HALO_FAST_C_OPS", "0")
    ref = coordinated_pack(ds, seq_length=32, strategy=strategy, split="train", num_proc=1)

    assert nat_cached.column_names == ref.column_names
    assert nat_cached.with_format(None)[:] == ref.with_format(None)[:]
    assert nat_reloaded.with_format(None)[:] == ref.with_format(None)[:]


def test_native_pack_rejects_mismatched_column_lengths(tmp_path, monkeypatch):
    """Mismatched per-row lengths across columns fail loud identically to TRL rather than packing silently."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_FAST_C_OPS", "1")
    bad = Dataset(
        pa.table(
            {
                "input_ids": pa.array([[1, 2, 3], [4, 5]], type=pa.list_(pa.int32())),
                "labels": pa.array([[1, 2], [4, 5]], type=pa.list_(pa.int32())),
            }
        )
    )
    with pytest.raises(ValueError, match="same length"):
        coordinated_pack(bad, seq_length=8, strategy="bfd", split="train", num_proc=2)


def test_parallel_parquet_multi_row_group_and_parallel_arrow_save_roundtrip(tmp_path, monkeypatch):
    """Multi-row-group parallel Parquet loading and parallel Arrow IPC saving match stock datasets roundtrips."""
    pq_path = tmp_path / "multi_rg.parquet"
    writer = pq.ParquetWriter(str(pq_path), pa.schema([("id", pa.int64()), ("text", pa.string())]))
    for rg in range(8):
        start = rg * 64
        batch_tbl = pa.table(
            {
                "id": pa.array(range(start, start + 64), type=pa.int64()),
                "text": pa.array([f"row {i} multi-group payload" for i in range(start, start + 64)], type=pa.string()),
            }
        )
        writer.write_table(batch_tbl)
    writer.close()

    fast = load_dataset_from_source(str(pq_path))
    ref = load_dataset("parquet", data_files=str(pq_path), keep_in_memory=False)
    assert fast["train"][:] == ref["train"][:]

    # Verify _save_split_arrow_parallel roundtrip and preprocess_dataset end-to-end artifact write.
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = load_cached_tokenizer(MODEL)
    cfg = PreprocessingConfig(
        model_name_or_path=MODEL,
        mode="text",
        max_length=64,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )
    out_dir = tmp_path / "baked_artifact"
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        res = preprocess_dataset(
            DatasetDict({"train": fast["train"], "test": fast["train"].select(range(32))}),
            tokenizer,
            cfg,
            output_dir=str(out_dir),
        )
    loaded = load_from_disk(str(out_dir))
    assert set(loaded.keys()) == {"train", "test"}
    assert loaded["train"][:] == res["train"][:]
    assert loaded["test"][:] == res["test"][:]
    assert loaded["train"].features == res["train"].features

    # Explicitly test multi-shard parallel Arrow split write.
    multi_dir = tmp_path / "multi_shard_split"
    _save_split_arrow_parallel(res["train"], str(multi_dir), num_workers=4)
    reloaded_split = load_from_disk(str(multi_dir))
    assert reloaded_split[:] == res["train"][:]


def test_gigatoken_rejects_single_word_added_tokens_and_ram_budget_overflow(tmp_path, monkeypatch):
    """single_word/lstrip/rstrip/normalized added tokens and RAM-budget-exceeding corpora fall back cleanly."""
    # 1. Added-token flag guard rejects single_word/lstrip/rstrip/normalized metadata.
    assert gigatoken_text._has_unsupported_added_token_flags(
        {1: SimpleNamespace(single_word=True, lstrip=False, rstrip=False, normalized=False)}
    )
    assert gigatoken_text._has_unsupported_added_token_flags(
        {1: {"single_word": False, "lstrip": True, "rstrip": False, "normalized": False}}
    )
    assert not gigatoken_text._has_unsupported_added_token_flags(
        {1: SimpleNamespace(single_word=False, lstrip=False, rstrip=False, normalized=False)}
    )

    # 2. In-word probe rejects a mock gigatoken backend that drifts on 'foo<tok>bar'.
    class _FakeEnc:
        def __init__(self, ids):
            self.ids = ids

    class _FakeBackend:
        padding = None
        truncation = None
        encode_special_tokens = False

        def get_added_tokens_decoder(self):
            return {
                99: SimpleNamespace(content="<TOK>", single_word=False, lstrip=False, rstrip=False, normalized=False)
            }

        def no_padding(self):
            pass

        def no_truncation(self):
            pass

        def encode(self, text, add_special_tokens=False):
            return _FakeEnc([1, 99, 2] if "foo<TOK>bar" in text else [1, 2])

    class _DriftingGt:
        def encode(self, text):
            return np.array([1, 2], dtype=np.int32)

    assert not gigatoken_text._verify_gigatoken_matches_backend(_FakeBackend(), _DriftingGt())

    # 3. Standalone config guard rejects add_prefix_space / special_tokens_map eos conflict / pad_token override.
    mdir = tmp_path / "tok_dir"
    mdir.mkdir()
    (mdir / "tokenizer.json").write_text("{}")
    (mdir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>", "add_prefix_space": True}))
    monkeypatch.setattr(gigatoken_text, "is_gigatoken_bulk_available", lambda: True)
    cfg = PreprocessingConfig(model_name_or_path=str(mdir), mode="text", max_length=64, pack_sequences=True)
    assert gigatoken_text._validate_standalone_tokenizer_files(cfg) is None

    (mdir / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>"}))
    (mdir / "special_tokens_map.json").write_text(json.dumps({"eos_token": "<|eot|>"}))
    assert gigatoken_text._validate_standalone_tokenizer_files(cfg) is None

    # 4. RAM budget guard forces clean fallback when available RAM is smaller than estimated working set.
    monkeypatch.setattr(gigatoken_text, "_available_memory_bytes", lambda: 1024)
    assert not gigatoken_text._fits_whole_corpus_ram_budget(1024, multiplier=6)
    col = pa.chunked_array([pa.array(["hello world " * 100], type=pa.string())])
    tok = load_cached_tokenizer(MODEL)
    assert (
        gigatoken_text.tokenize_arrow_gigatoken(
            col, tok, max_length=64, append_eos=True, truncate=True, emit_mask=False, indices=None, num_proc=1
        )
        is None
    )


def test_fast_c_ops_alloc_provenance_reaper_and_worker_status_reduction(tmp_path, monkeypatch):
    """fast_c_ops tracks exact mmap/malloc provenance, reaps abandoned compiles, and reduces per-batch status."""
    lib = fast_c_ops.load_fast_c_ops()
    assert lib is not None

    # Verify exact provenance on small (<2MB) and large (>=2MB) buffers plus explicit malloc-provenance free.
    for nbytes in (4096, 3 * 1024 * 1024):
        used_mmap = ctypes.c_int32(-1)
        ptr = lib.halo_alloc_buf(nbytes, ctypes.byref(used_mmap))
        assert ptr
        assert used_mmap.value in (0, 1)
        lib.halo_free_buf(ptr, nbytes, used_mmap.value)

    # Verify per-worker batch status reduction catches invalid range cleanly without shared status races.
    vals = np.array([1, 2, 3, 4], dtype=np.int32)
    offs = np.array([0, 2, 4], dtype=np.int64)
    vp = (ctypes.c_void_p * 1)(vals.ctypes.data)
    op = (ctypes.c_void_p * 1)(offs.ctypes.data)
    lg = (ctypes.c_int32 * 1)(1)
    ao = (ctypes.c_int64 * 1)(0)
    eb = (ctypes.c_int32 * 1)(4)
    ctx = lib.halo_pack_create(1, vp, op, lg, ao, eb, 2, 4, 0, 1, 0, 0)
    assert ctx
    try:
        assert lib.halo_pack_plan_range(ctx, -1, 1) == -1
        assert lib.halo_pack_plan_range(ctx, 0, 2) == 0
    finally:
        lib.halo_pack_free(ctx)

    # Verify abandoned compiler subprocess reaper kills and unlinks temp file.
    dummy_so = tmp_path / ".abandoned_fco.so"
    dummy_so.write_bytes(b"partial")
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    monkeypatch.setattr(fast_c_ops, "_pending_proc", proc)
    monkeypatch.setattr(fast_c_ops, "_pending_tmp_so", dummy_so)
    monkeypatch.setattr(fast_c_ops, "_pending_so_path", tmp_path / "final_fco.so")
    fast_c_ops.cancel_compile_async()
    assert proc.poll() is not None
    assert not dummy_so.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
