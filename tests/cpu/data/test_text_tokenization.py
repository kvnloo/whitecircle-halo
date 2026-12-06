"""Bit-exact parity and edge-case coverage for fast parallel raw-text tokenization, scratch fork packing, and fast
local Parquet loading."""

from __future__ import annotations

import hashlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_dataset

from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.pipeline.text_tokenization import _resolve_piece_plan
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
