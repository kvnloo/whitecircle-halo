"""Bit-exact parity and edge-case coverage for fast parallel raw-text tokenization, scratch fork packing, and fast
local Parquet loading."""

from __future__ import annotations

import hashlib
import os
import random
from concurrent.futures.process import BrokenProcessPool

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers

from halo.data import native_cpu_engine
from halo.data.pipeline import text_tokenization
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.pipeline.text_tokenization import _resolve_piece_plan
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import _save_split_arrow_parallel, preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source
from tests.common.tokenizers import load_cached_tokenizer

MODEL = "Qwen/Qwen3-0.6B"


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


def _build_synthetic_bpe_backend(
    pattern: str | None, *, nfc: bool = False, ignore_merges: bool = False, spiece_replace: bool = False
) -> Tokenizer:
    """Construct a real HF ``tokenizers.Tokenizer`` BPE backend exercising all native pre-tokenizer and merge modes."""
    byte_to_uni = pre_tokenizers.ByteLevel.alphabet()
    vocab: dict[str, int] = {}
    if spiece_replace:
        vocab["<unk>"] = 0
        for b in range(256):
            vocab[f"<0x{b:02X}>"] = len(vocab)
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?'\"-\n\t\r/:;\u2581":
            if ch not in vocab:
                vocab[ch] = len(vocab)
        merges_pairs = [
            ("\u2581", "t"),
            ("\u2581t", "h"),
            ("\u2581th", "e"),
            ("i", "n"),
            ("in", "g"),
            ("a", "b"),
            ("ab", "a"),
            ("aba", "b"),
            ("e", "r"),
            ("\u2581", "a"),
        ]
        for a, b in merges_pairs:
            if a + b not in vocab:
                vocab[a + b] = len(vocab)
        model = models.BPE(
            vocab=vocab,
            merges=merges_pairs,
            unk_token="<unk>",
            byte_fallback=True,
            ignore_merges=ignore_merges,
        )
        tok = Tokenizer(model)
        tok.normalizer = normalizers.Replace(" ", "\u2581")
        tok.add_special_tokens([AddedToken("<|eos|>", special=True)])
        tok.add_tokens([AddedToken("\u2581SPECIAL", normalized=True)])
        return tok

    for ch in byte_to_uni:
        vocab[ch] = len(vocab)
    merges_pairs = [
        ("\u0120", "t"),
        ("\u0120t", "h"),
        ("\u0120th", "e"),
        ("i", "n"),
        ("in", "g"),
        ("a", "b"),
        ("ab", "a"),
        ("aba", "b"),
        ("'", "s"),
        ("'", "r"),
        ("'r", "e"),
        ("1", "2"),
        ("12", "3"),
        ("\u0120", "a"),
        ("a", "a"),
        ("aa", "a"),
    ]
    for a, b in merges_pairs:
        if a + b not in vocab:
            vocab[a + b] = len(vocab)
    model = models.BPE(vocab=vocab, merges=merges_pairs, ignore_merges=ignore_merges)
    tok = Tokenizer(model)
    if nfc:
        tok.normalizer = normalizers.NFC()
    assert pattern is not None
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.add_special_tokens([AddedToken("<|eos|>", special=True)])
    tok.add_tokens([AddedToken("GUARD_TOK", normalized=False)])
    return tok


@pytest.mark.parametrize(
    "case",
    [
        ("o200k", False, False, False),
        ("tekken", False, False, False),
        ("qwen2", True, False, False),
        ("cl100k", False, True, False),
        ("spiece", False, False, True),
        ("spiece_ig", False, True, True),
    ],
)
def test_native_bpe_synthetic_all_pretok_modes_and_edge_cases(case):
    """Native C++17 BPE matches HF tokenizers bit-for-bit across all pre-tokenizer families, long heap pieces,
    Unicode/NFC/emoji, added tokens, LargeStringArray, and randomized fuzz strings."""
    mode_name, nfc, ignore_merges, spiece_replace = case
    mode_patterns = {
        "o200k": (
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|\p{N}{1,3}"
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
            r"|\s*[\r\n]+"
            r"|\s+(?!\S)"
            r"|\s+"
        ),
        "tekken": (
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
            r"|\p{N}"
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
            r"|\s*[\r\n]+"
            r"|\s+(?!\S)"
            r"|\s+"
        ),
        "qwen2": (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
            r"|[^\r\n\p{L}\p{N}]?\p{L}+"
            r"|\p{N}"
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
            r"|\s*[\r\n]+"
            r"|\s+(?!\S)"
            r"|\s+"
        ),
        "cl100k": (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
            r"|[^\r\n\p{L}\p{N}]?\p{L}+"
            r"|\p{N}{1,3}"
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
            r"|\s*[\r\n]+"
            r"|\s+(?!\S)"
            r"|\s+"
        ),
    }
    pattern = None if spiece_replace else mode_patterns[mode_name]

    backend = _build_synthetic_bpe_backend(
        pattern, nfc=nfc, ignore_merges=ignore_merges, spiece_replace=spiece_replace
    )
    eos_id = backend.token_to_id("<|eos|>")
    assert eos_id is not None

    native = native_cpu_engine.NativeTokenizerEngine(backend, verify_parity=True)
    assert native.uses_native_bpe, f"expected native C++20 BPE to activate for {mode_name}"

    rng = random.Random(20261211)
    alphabet = list("abtheing0123456789'sre .,!?\n\t\r/\u2014\u201c\u00e9\u0301\u65e5\U0001f680\u2581")
    fuzz = ["".join(rng.choices(alphabet, k=rng.randint(1, 120))) for _ in range(80)]
    docs: list[str | None] = [
        "",
        None,
        " ",
        "a",
        "the",
        "the quick brown fox 1234567890 it's we're",
        "abab" * 30,  # > 48 symbols to exercise the O(L log L) min-heap merge path
        "a" * 95,
        "prefix <|eos|> middle GUARD_TOK suffix",
        "leading \u2581SPECIAL trailing and \u2581raw",
        "cafe\u0301 na\u00efve \u1100\u1161 \u65e5\u672c\u8a9e \U0001f680 ascii tail",
        "///\r\n  tabs\t\t  end   ",
        *fuzz,
    ]

    # Exercise both StringArray (chunked) and LargeStringArray with truncation + EOS and without truncation.
    for arr_type in (pa.string(), pa.large_string()):
        half = len(docs) // 2
        col = pa.chunked_array([pa.array(docs[:half], type=arr_type), pa.array(docs[half:], type=arr_type)])
        for cap_tokens, append_eos in ((24, True), (None, False)):
            out_tbl = native.tokenize_arrow(
                col,
                max_length=(cap_tokens + 1) if (cap_tokens is not None and append_eos) else cap_tokens,
                eos_token_id=eos_id if append_eos else None,
                truncate=cap_tokens is not None,
                emit_mask=True,
                num_threads=4,
            )
            actual_ids = out_tbl.column("input_ids").to_pylist()
            actual_masks = out_tbl.column("attention_mask").to_pylist()

            expected_ids: list[list[int]] = []
            for doc in docs:
                if not isinstance(doc, str) or not doc:
                    continue
                ids = list(backend.encode(doc, add_special_tokens=False).ids)
                if cap_tokens is not None and len(ids) > cap_tokens:
                    ids = ids[:cap_tokens]
                if append_eos:
                    ids.append(eos_id)
                if ids:
                    expected_ids.append(ids)

            assert actual_ids == expected_ids
            assert actual_masks == [[1] * len(r) for r in expected_ids]
            assert _corpus_digest(actual_ids) == _corpus_digest(expected_ids)


def test_native_engine_toggle_and_missing_compiler_fallback(tmp_path, monkeypatch):
    """Disabling HALO_NATIVE_TEXT_ENGINE or lacking a C++ compiler falls back cleanly with bit-exact outputs."""
    tokenizer = load_cached_tokenizer(MODEL)
    texts = [f"Row {i}: testing native vs fallback — café {i % 7}.\n" for i in range(160)]
    ds = Dataset.from_dict({"text": texts})
    cfg = PreprocessingConfig(model_name_or_path=MODEL, mode="text", max_length=64, pack_sequences=True, num_proc=2)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "c_on"))
    monkeypatch.setenv("HALO_NATIVE_TEXT_ENGINE", "1")
    with scratch_dataset_maps(str(tmp_path / "s_on")):
        tok_on = tokenize_dataset(ds, tokenizer, cfg, "train")
        pack_on = coordinated_pack(tok_on, seq_length=64, strategy="bfd", split="train", num_proc=2)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "c_off"))
    monkeypatch.setenv("HALO_NATIVE_TEXT_ENGINE", "0")
    with scratch_dataset_maps(str(tmp_path / "s_off")):
        tok_off = tokenize_dataset(ds, tokenizer, cfg, "train")
        pack_off = coordinated_pack(tok_off, seq_length=64, strategy="bfd", split="train", num_proc=2)

    assert tok_on["input_ids"] == tok_off["input_ids"]
    assert pack_on.with_format(None)[:] == pack_off.with_format(None)[:]

    # Simulate missing C++ compiler without touching global module state permanently.
    monkeypatch.setenv("HALO_NATIVE_TEXT_ENGINE", "1")
    monkeypatch.setattr(native_cpu_engine, "_native_lib", None)
    monkeypatch.setattr(native_cpu_engine, "_compile_attempted", False)
    monkeypatch.setattr(native_cpu_engine, "_detect_compiler", lambda: None)
    assert native_cpu_engine.is_native_engine_available() is False


@pytest.mark.parametrize("use_large_list", [False, True])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
def test_native_pack_bit_exact_ties_multicolumn_large_list_and_cached(tmp_path, monkeypatch, strategy, use_large_list):
    """Native C++17 packer matches TRL fallback across tie-breaking, overflow, multi-column types, LargeListArray,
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
    monkeypatch.setenv("HALO_NATIVE_TEXT_ENGINE", "1")
    nat_cached = coordinated_pack(ds, seq_length=32, strategy=strategy, split="train", num_proc=4)
    # Second call hits the cached atomic IPC file.
    nat_reloaded = coordinated_pack(ds, seq_length=32, strategy=strategy, split="train", num_proc=4)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache_ref"))
    monkeypatch.setenv("HALO_NATIVE_TEXT_ENGINE", "0")
    ref = coordinated_pack(ds, seq_length=32, strategy=strategy, split="train", num_proc=1)

    assert nat_cached.column_names == ref.column_names
    assert nat_cached.with_format(None)[:] == ref.with_format(None)[:]
    assert nat_reloaded.with_format(None)[:] == ref.with_format(None)[:]


def test_native_pack_rejects_mismatched_column_lengths(tmp_path, monkeypatch):
    """Mismatched per-row lengths across columns fail loud identically to TRL rather than packing silently."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HALO_NATIVE_TEXT_ENGINE", "1")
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
