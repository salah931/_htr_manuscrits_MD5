"""Configuration centrale : chemins du projet et hyperparamètres globaux.

Aucun chemin "en dur" ne doit être dispersé dans le code : tous les modules
importent depuis ce fichier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Racine du projet = dossier contenant pyproject.toml (../../ depuis ce fichier).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# --- Données ---
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"

# --- Sorties ---
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
JOURNAL_PATH: Path = EXPERIMENTS_DIR / "journal.jsonl"
DATASET_NLP_DIR: Path = PROJECT_ROOT / "dataset_nlp"
SEGMENTATIONS_DIR: Path = PROJECT_ROOT / "segmentations"

# --- Reproductibilité ---
SEED: int = 42


@dataclass(frozen=True)
class CorpusConfig:
    """Paramètres de constitution du corpus.

    On réutilise les splits officiels CATMuS (train/validation/test) plutôt que
    de re-splitter au hasard : un split aléatoire ligne à ligne provoquerait une
    fuite de données entre pages d'un même manuscrit.

    Attributes:
        hf_dataset: Identifiant du dataset HuggingFace source.
        language_filter: Langue à conserver (cadrage brief : français). ``None``
            pour garder toutes les langues.
        use_official_splits: Si True, on garde les splits CATMuS d'origine.
    """

    hf_dataset: str = "CATMuS/medieval"
    language_filter: str | None = "French"
    use_official_splits: bool = True


@dataclass(frozen=True)
class HTRConfig:
    """Hyperparamètres du modèle HTR (étape 4).

    Attributes:
        base_model: Modèle TrOCR de départ.
        lora_r: Rang LoRA (le brief suggère 8 puis 16).
        max_target_length: Longueur max de séquence décodée.
    """

    base_model: str = "microsoft/trocr-base-handwritten"
    lora_r: int = 8
    max_target_length: int = 128


CORPUS = CorpusConfig()
HTR = HTRConfig()
