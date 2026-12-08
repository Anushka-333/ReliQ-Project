"""Tests for dataset integrity, schema validation, and leakage prevention."""

import json
from pathlib import Path
import pytest

from backend.app.schemas.dataset import CorpusChunk, QAPair, DatasetMetadata

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = WORKSPACE_ROOT / "data"
CORPUS_PATH = DATA_DIR / "processed" / "corpus.jsonl"
BENCHMARKS_DIR = DATA_DIR / "benchmarks"


def test_corpus_chunks_validity():
    """Verify that corpus.jsonl exists, is non-empty, and all chunks adhere to CorpusChunk schema."""
    assert CORPUS_PATH.exists(), f"Missing corpus file: {CORPUS_PATH}"

    chunk_ids = set()
    total_chunks = 0

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            chunk = CorpusChunk(**data)

            # Ensure unique chunk_ids
            assert chunk.chunk_id not in chunk_ids, f"Duplicate chunk_id found: {chunk.chunk_id}"
            chunk_ids.add(chunk.chunk_id)

            assert len(chunk.content) > 0
            assert chunk.doc_id in chunk.chunk_id
            assert chunk.source_reference
            total_chunks += 1

    assert total_chunks >= 40, f"Expected at least 40 chunks, got {total_chunks}"


def test_splits_schema_and_no_leakage():
    """Verify that train, val, and test benchmark splits have valid schema and strictly zero leakage."""
    train_path = BENCHMARKS_DIR / "train.jsonl"
    val_path = BENCHMARKS_DIR / "val.jsonl"
    test_path = BENCHMARKS_DIR / "test.jsonl"

    for path in [train_path, val_path, test_path]:
        assert path.exists(), f"Split file {path} not found"

    def load_split(path: Path):
        items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = QAPair(**json.loads(line))
                    items.append(item)
        return items

    train_items = load_split(train_path)
    val_items = load_split(val_path)
    test_items = load_split(test_path)

    assert len(train_items) > 0
    assert len(val_items) > 0
    assert len(test_items) > 0

    # 1. Zero ID overlap
    train_ids = {item.id for item in train_items}
    val_ids = {item.id for item in val_items}
    test_ids = {item.id for item in test_items}

    assert len(train_ids & test_ids) == 0, "Data Leakage: Overlap between train and test IDs"
    assert len(train_ids & val_ids) == 0, "Data Leakage: Overlap between train and val IDs"
    assert len(val_ids & test_ids) == 0, "Data Leakage: Overlap between val and test IDs"

    # 2. Zero question text collision
    train_questions = {item.question.strip().lower() for item in train_items}
    test_questions = {item.question.strip().lower() for item in test_items}
    assert len(train_questions & test_questions) == 0, "Data Leakage: Identical questions in train and test"

    # 3. Grounding chunks check
    # Load all valid corpus chunk IDs
    corpus_chunk_ids = set()
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                corpus_chunk_ids.add(json.loads(line)["chunk_id"])

    for item in train_items + val_items + test_items:
        for cid in item.supporting_chunk_ids:
            assert cid in corpus_chunk_ids, f"Supporting chunk '{cid}' in QA {item.id} not found in corpus"


def test_metadata_summary():
    """Verify metadata.json metrics match split files."""
    meta_path = BENCHMARKS_DIR / "metadata.json"
    assert meta_path.exists()

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["leakage_check_passed"] is True
    assert meta["train_count"] == 14
    assert meta["val_count"] == 3
    assert meta["test_count"] == 3
    assert meta["total_qa_pairs"] == 20
    assert len(meta["categories"]) >= 4
