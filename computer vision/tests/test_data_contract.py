"""Tests du data contract (Phase 7) — schéma JSON + validation de la vraie sortie."""

import json

import jsonschema
import pytest

from htr.config import DATASET_NLP_DIR
from htr.export.data_contract import load_and_validate, validate_document


def _valid_doc() -> dict:
    return {
        "page_id": "page.jpg",
        "width": 100,
        "height": 50,
        "model": "trocr+lora",
        "n_lines": 1,
        "lines": [
            {
                "line_id": "line_0",
                "text": "abc",
                "confidence": 0.9,
                "polygon": [[0, 0], [10, 0], [10, 5]],
                "baseline": None,
                "needs_review": False,
            }
        ],
    }


def test_valid_document_passes():
    validate_document(_valid_doc())  # ne lève pas


def test_missing_required_field_fails():
    doc = _valid_doc()
    del doc["lines"]
    with pytest.raises(jsonschema.ValidationError):
        validate_document(doc)


def test_confidence_out_of_range_fails():
    doc = _valid_doc()
    doc["lines"][0]["confidence"] = 1.5
    with pytest.raises(jsonschema.ValidationError):
        validate_document(doc)


def test_polygon_too_few_points_fails():
    doc = _valid_doc()
    doc["lines"][0]["polygon"] = [[0, 0], [1, 1]]  # < 3 points
    with pytest.raises(jsonschema.ValidationError):
        validate_document(doc)


def test_real_output_validates():
    """La vraie sortie du pipeline (si présente) doit valider le data contract."""
    path = DATASET_NLP_DIR / "page_transcription.json"
    if not path.exists():
        pytest.skip("aucune sortie produite dans dataset_nlp/")
    doc = load_and_validate(path)
    assert doc["n_lines"] == len(doc["lines"])
