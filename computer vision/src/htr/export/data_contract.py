"""Data contract : schéma JSON du jeu de données livré au module NLP (Phase 7).

Le brief impose un jeu de données JSON **validé par un schéma**, où chaque ligne porte
sa transcription, son score de confiance, son polygone (localisation) et un flag
``needs_review``. Ce module définit le schéma et la fonction de validation.
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema

#: Un point (x, y).
_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}

#: Schéma d'une ligne transcrite.
_LINE = {
    "type": "object",
    "required": ["line_id", "text", "confidence", "polygon", "needs_review"],
    "properties": {
        "line_id": {"type": "string"},
        "text": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "polygon": {"type": "array", "items": _POINT, "minItems": 3},
        "baseline": {"type": ["array", "null"], "items": _POINT},
        "needs_review": {"type": "boolean"},
    },
}

#: Schéma JSON complet du data contract (une page transcrite).
DATA_CONTRACT_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "HTR page transcription",
    "type": "object",
    "required": ["page_id", "width", "height", "lines"],
    "properties": {
        "page_id": {"type": "string"},
        "width": {"type": "integer", "minimum": 1},
        "height": {"type": "integer", "minimum": 1},
        "model": {"type": "string"},
        "n_lines": {"type": "integer", "minimum": 0},
        "lines": {"type": "array", "items": _LINE},
    },
}


def validate_document(document: dict) -> None:
    """Valide un document de transcription contre le data contract.

    Args:
        document: Le dict à valider (une page transcrite).

    Raises:
        jsonschema.ValidationError: Si le document ne respecte pas le schéma.
    """
    jsonschema.validate(document, DATA_CONTRACT_SCHEMA)


def load_and_validate(path: str | Path) -> dict:
    """Charge un fichier JSON et le valide contre le data contract.

    Args:
        path: Chemin du fichier JSON.

    Returns:
        Le document chargé (s'il est valide).

    Raises:
        jsonschema.ValidationError: Si le document est invalide.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_document(document)
    return document
