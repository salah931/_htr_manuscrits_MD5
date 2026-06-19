"""Chargement des métadonnées CATMuS sans les images (Phase 1).

Les fichiers parquet de CATMuS encodent la langue, le siècle, le script et le
manuscrit **dans leur nom** et sont rangés par dossier de split
(``train/``, ``dev/``, ``test/``). On peut donc :

1. filtrer le français **au niveau fichier** (préfixe ``L-Fre``) — aucune donnée
   non française n'est lue ;
2. ne lire que les **colonnes de métadonnées** (tout sauf ``im``) par requêtes
   HTTP à plages d'octets — les images (plusieurs Go) ne sont jamais téléchargées.

Le résultat est mis en cache local (``data/interim/``) pour une EDA rapide et
hors-ligne.
"""

from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from htr.config import CORPUS, INTERIM_DIR

#: Colonnes lues (toutes sauf l'image ``im``).
METADATA_COLUMNS: list[str] = [
    "text", "language", "century", "region", "script_type",
    "shelfmark", "verse", "genre", "project", "line_type", "gen_split",
]

#: Préfixe de nom de fichier CATMuS par langue (code « L-xxx »).
LANG_FILE_PREFIX: dict[str, str] = {
    "French": "L-Fre",
    "Castilian": "L-Cas",
    "Catalan": "L-Cat",
    "Italian": "L-Ita",
}

#: Dossier parquet -> nom de split normalisé (le brief parle de validation).
_FOLDER_TO_SPLIT: dict[str, str] = {"train": "train", "dev": "validation", "test": "test"}


def _parse_filename(path: str) -> dict[str, str]:
    """Extrait split, code langue et identifiant de main depuis un chemin parquet.

    Args:
        path: Chemin HfFileSystem, p. ex.
            ``datasets/CATMuS/medieval/train/L-Fre.C-13.S-Tex.<ms>.H-abcde.Part-0.parquet``.

    Returns:
        Dict avec les clés ``split``, ``lang_code``, ``hand``, ``source_file``.
    """
    parts = path.split("/")
    folder, basename = parts[-2], parts[-1]
    tokens = basename.split(".")
    hand = next((t for t in tokens if t.startswith("H-")), "")
    return {
        "split": _FOLDER_TO_SPLIT.get(folder, folder),
        "lang_code": tokens[0],            # « L-Fre »
        "hand": hand,                      # « H-e5fdf »
        "source_file": basename,
    }


def list_parquet_files(
    repo: str = CORPUS.hf_dataset, language: str | None = "French"
) -> list[str]:
    """Liste les fichiers parquet, éventuellement filtrés par langue.

    Args:
        repo: Identifiant du dataset HuggingFace.
        language: Langue à conserver (clé de :data:`LANG_FILE_PREFIX`). ``None``
            pour tout garder.

    Returns:
        Liste triée de chemins HfFileSystem.

    Raises:
        ValueError: Si la langue n'est pas connue de :data:`LANG_FILE_PREFIX`.
    """
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{repo}/**/*.parquet"))
    if language is None:
        return files
    if language not in LANG_FILE_PREFIX:
        raise ValueError(
            f"Langue inconnue : {language!r}. Connues : {list(LANG_FILE_PREFIX)}"
        )
    prefix = LANG_FILE_PREFIX[language]
    return [f for f in files if f.split("/")[-1].startswith(prefix)]


def _read_one(fs: HfFileSystem, path: str) -> pd.DataFrame:
    """Lit les colonnes de métadonnées d'un fichier parquet (sans l'image)."""
    with fs.open(path, "rb") as fh:
        table = pq.ParquetFile(fh).read(columns=METADATA_COLUMNS)
    df = table.to_pandas()
    for key, val in _parse_filename(path).items():
        df[key] = val
    return df


def load_metadata(
    repo: str = CORPUS.hf_dataset,
    language: str | None = "French",
    use_cache: bool = True,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Charge les métadonnées (sans images) du sous-ensemble demandé.

    Args:
        repo: Identifiant du dataset HuggingFace.
        language: Langue à conserver (défaut : français). ``None`` = tout.
        use_cache: Si True, lit/écrit un cache parquet dans ``data/interim/``.
        force_refresh: Si True, ignore le cache existant et re-télécharge.

    Returns:
        DataFrame ; une ligne = une ligne de manuscrit. Colonnes :
        :data:`METADATA_COLUMNS` + ``split``, ``lang_code``, ``hand``,
        ``source_file``.

    Example:
        >>> df = load_metadata(language="French")  # doctest: +SKIP
        >>> sorted(df["split"].unique())            # doctest: +SKIP
        ['test', 'train', 'validation']
    """
    cache = INTERIM_DIR / f"catmus_{language or 'all'}_metadata.parquet"
    if use_cache and cache.exists() and not force_refresh:
        return pd.read_parquet(cache)

    fs = HfFileSystem()
    files = list_parquet_files(repo, language)
    frames: list[pd.DataFrame] = []
    for i, path in enumerate(files, 1):
        print(f"  [{i:>3}/{len(files)}] {path.split('/')[-1]}", flush=True)
        frames.append(_read_one(fs, path))
    df = pd.concat(frames, ignore_index=True)

    if use_cache:
        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    return df
