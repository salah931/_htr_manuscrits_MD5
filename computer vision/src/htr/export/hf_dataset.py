"""Export du jeu de transcriptions en DatasetDict HuggingFace (Phase 7).

Le brief demande, en plus du JSON, un **DatasetDict HuggingFace versionné** : c'est le
format standard pour livrer un jeu de données ML (chargeable en une ligne par le module
NLP via ``load_from_disk`` / ``push_to_hub``).
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Sequence, Value

from htr.export.data_contract import validate_document

#: Schéma typé des colonnes (polygone/baseline = listes de points [x, y]).
_FEATURES = Features(
    {
        "page_id": Value("string"),
        "line_id": Value("string"),
        "text": Value("string"),
        "confidence": Value("float32"),
        "polygon": Sequence(Sequence(Value("float32"))),
        "baseline": Sequence(Sequence(Value("float32"))),
        "needs_review": Value("bool"),
    }
)


def document_to_dataset(document: dict) -> Dataset:
    """Convertit un document de transcription en ``datasets.Dataset``.

    Args:
        document: Le dict de transcription (conforme au data contract).

    Returns:
        Un Dataset HuggingFace, une ligne de manuscrit par ligne du dataset.
    """
    rows = []
    for line in document["lines"]:
        rows.append(
            {
                "page_id": document["page_id"],
                "line_id": line["line_id"],
                "text": line["text"],
                "confidence": float(line["confidence"]),
                "polygon": [[float(x), float(y)] for x, y in line["polygon"]],
                "baseline": [[float(x), float(y)] for x, y in (line.get("baseline") or [])],
                "needs_review": bool(line["needs_review"]),
            }
        )
    return Dataset.from_list(rows, features=_FEATURES)


def build_dataset_dict(document: dict, split: str = "transcriptions") -> DatasetDict:
    """Emballe le document dans un ``DatasetDict`` (un split).

    Args:
        document: Le dict de transcription.
        split: Nom du split (les sorties du pipeline forment le split livré au NLP).

    Returns:
        Un DatasetDict ``{split: Dataset}``.
    """
    return DatasetDict({split: document_to_dataset(document)})


def export_dataset_dict(
    json_path: str | Path, out_dir: str | Path, split: str = "transcriptions"
) -> Path:
    """Charge + valide le JSON, construit le DatasetDict et le sauvegarde sur disque.

    Args:
        json_path: Chemin du JSON de transcription (data contract).
        out_dir: Répertoire de sortie du DatasetDict.
        split: Nom du split.

    Returns:
        Le chemin du DatasetDict sauvegardé.

    Raises:
        jsonschema.ValidationError: Si le JSON ne respecte pas le data contract.
    """
    document = json.loads(Path(json_path).read_text(encoding="utf-8"))
    validate_document(document)
    out = Path(out_dir)
    build_dataset_dict(document, split=split).save_to_disk(out)
    return out
