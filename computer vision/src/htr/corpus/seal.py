"""Scellage du corpus : hachage SHA-256 reproductible des splits (Phase 1).

Le brief impose de fournir le hash SHA-256 du jeu d'entraînement (non-contamination)
et de sceller le test. Le hash est calculé sur une sérialisation **canonique**
(lignes triées, ordre de colonnes fixe) : il ne dépend donc pas de l'ordre des
lignes en mémoire.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from htr.config import DATASET_NLP_DIR

#: Colonnes incluses dans le hash (identifient le contenu, hors image).
HASH_COLUMNS: list[str] = [
    "text", "shelfmark", "hand", "language", "century", "script_type",
]


def sha256_of_dataframe(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    """Calcule un SHA-256 reproductible du contenu d'un DataFrame.

    Args:
        df: DataFrame à hacher.
        columns: Colonnes à inclure (défaut : :data:`HASH_COLUMNS`, restreint à
            celles présentes).

    Returns:
        Le digest hexadécimal SHA-256.
    """
    cols = [c for c in (columns or HASH_COLUMNS) if c in df.columns]
    canonical = (
        df[cols].astype(str).sort_values(by=cols, kind="stable").reset_index(drop=True)
    )
    payload = canonical.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_manifest(df: pd.DataFrame, split_col: str = "split") -> dict:
    """Construit un manifeste {split: {n_rows, n_shelfmarks, sha256}}.

    Args:
        df: Métadonnées du corpus.
        split_col: Colonne de split.

    Returns:
        Dictionnaire manifeste (sérialisable JSON).
    """
    manifest: dict = {"columns_hashed": HASH_COLUMNS, "sha256_full": sha256_of_dataframe(df), "splits": {}}
    for split, group in df.groupby(split_col):
        manifest["splits"][str(split)] = {
            "n_rows": int(len(group)),
            "n_shelfmarks": int(group["shelfmark"].nunique()),
            "sha256": sha256_of_dataframe(group),
        }
    return manifest


def seal_corpus(df: pd.DataFrame, out_path: Path | None = None) -> dict:
    """Écrit le manifeste de scellage sur disque.

    Args:
        df: Métadonnées du corpus.
        out_path: Fichier de sortie (défaut : ``dataset_nlp/corpus_manifest.json``).

    Returns:
        Le manifeste écrit.
    """
    out_path = out_path or (DATASET_NLP_DIR / "corpus_manifest.json")
    manifest = build_manifest(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
