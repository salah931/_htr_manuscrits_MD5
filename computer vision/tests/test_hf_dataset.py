"""Tests de l'export DatasetDict HuggingFace (Phase 7)."""

from datasets import DatasetDict, load_from_disk

from htr.export.hf_dataset import build_dataset_dict, document_to_dataset

COLUMNS = {"page_id", "line_id", "text", "confidence", "polygon", "baseline", "needs_review"}


def _doc() -> dict:
    return {
        "page_id": "page.jpg",
        "width": 100,
        "height": 50,
        "model": "trocr+lora",
        "n_lines": 2,
        "lines": [
            {"line_id": "line_0", "text": "abc", "confidence": 0.9,
             "polygon": [[0, 0], [10, 0], [10, 5]], "baseline": [[0, 4], [10, 4]], "needs_review": False},
            {"line_id": "line_1", "text": "de", "confidence": 0.4,
             "polygon": [[0, 6], [8, 6], [8, 10]], "baseline": None, "needs_review": True},
        ],
    }


def test_dataset_columns_and_rows():
    ds = document_to_dataset(_doc())
    assert len(ds) == 2
    assert set(ds.column_names) == COLUMNS
    assert ds[0]["text"] == "abc"
    assert ds[1]["baseline"] == []  # None -> liste vide


def test_dataset_dict_has_split():
    dd = build_dataset_dict(_doc(), split="transcriptions")
    assert isinstance(dd, DatasetDict)
    assert "transcriptions" in dd
    assert len(dd["transcriptions"]) == 2


def test_save_and_load_roundtrip(tmp_path):
    out = tmp_path / "htr_output"
    build_dataset_dict(_doc()).save_to_disk(out)
    loaded = load_from_disk(out)
    assert len(loaded["transcriptions"]) == 2
    assert loaded["transcriptions"][0]["needs_review"] is False
