"""Journal d'expériences (``experiments/journal.jsonl``).

Le brief impose de tracer chaque expérience. Une entrée = une ligne JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

from htr.config import JOURNAL_PATH


def log_entry(entry: dict, journal_path: Path = JOURNAL_PATH) -> None:
    """Ajoute une entrée au journal d'expériences (format JSONL).

    Args:
        entry: Dictionnaire sérialisable JSON (hyperparamètres, métriques, notes).
        journal_path: Chemin du fichier ``.jsonl`` (défaut : config).

    Returns:
        None.
    """
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    with open(journal_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
