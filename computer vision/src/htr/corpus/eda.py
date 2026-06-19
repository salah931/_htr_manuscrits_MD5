"""Analyse exploratoire (EDA) du corpus CATMuS français — Phase 1.

Produit les distributions demandées par le brief (par siècle, type d'écriture,
longueur des lignes…) et un contrôle anti-fuite par manuscrit, puis génère un
rapport Markdown + figures.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend non interactif (sauvegarde fichier)

import matplotlib.pyplot as plt
import pandas as pd

from htr.config import REPORTS_DIR

#: Ordre d'affichage des splits.
SPLIT_ORDER: list[str] = ["train", "validation", "test"]


def add_text_length(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute une colonne ``n_chars`` (longueur de la transcription).

    Args:
        df: Métadonnées CATMuS (doit contenir ``text``).

    Returns:
        Copie du DataFrame avec la colonne ``n_chars``.
    """
    out = df.copy()
    out["n_chars"] = out["text"].fillna("").str.len()
    return out


def leaking_shelfmarks(
    df: pd.DataFrame, key_col: str = "shelfmark", split_col: str = "split"
) -> set[str]:
    """Retourne les manuscrits présents dans plus d'un split (fuite potentielle).

    Une même cote à la fois en train et en test fausse l'évaluation (mémorisation).

    Args:
        df: Métadonnées avec colonnes ``key_col`` et ``split_col``.
        key_col: Colonne identifiant le manuscrit (cote).
        split_col: Colonne de split.

    Returns:
        Ensemble des cotes chevauchant plusieurs splits (vide = sain).
    """
    per_key = df.groupby(key_col)[split_col].nunique()
    return set(per_key[per_key > 1].index)


def distribution(df: pd.DataFrame, col: str, split_col: str = "split") -> pd.DataFrame:
    """Table croisée des effectifs de ``col`` par split.

    Args:
        df: Métadonnées.
        col: Colonne à ventiler (``century``, ``script_type``…).
        split_col: Colonne de split.

    Returns:
        DataFrame (valeurs de ``col`` en lignes, splits en colonnes).
    """
    table = pd.crosstab(df[col], df[split_col])
    cols = [c for c in SPLIT_ORDER if c in table.columns]
    return table[cols] if cols else table


def analyze_biases(
    df: pd.DataFrame, axes: tuple[str, ...] = ("century", "script_type")
) -> dict:
    """Détecte automatiquement les déséquilibres de représentation entre splits.

    Pour chaque axe (siècle, type d'écriture), repère :
    les valeurs **présentes uniquement en test** (jamais à l'entraînement),
    celles **absentes de la validation** (mais présentes en test), et la
    **valeur dominante** à l'entraînement.

    Args:
        df: Métadonnées (colonnes ``split`` + les axes audités).
        axes: Colonnes à auditer.

    Returns:
        Dict ``{axe: {only_in_test, missing_in_validation, dominant_train}}``
        où ``dominant_train`` est ``(valeur, part_%)`` ou ``None``.
    """
    findings: dict = {}
    for axis in axes:
        table = distribution(df, axis)

        def _col(name: str) -> pd.Series:
            return table[name] if name in table.columns else pd.Series(0, index=table.index)

        train, val, test = _col("train"), _col("validation"), _col("test")
        dominant = None
        if train.sum() > 0:
            dominant = (train.idxmax(), round(100 * train.max() / train.sum(), 1))
        findings[axis] = {
            "only_in_test": [v for v in table.index if train.get(v, 0) == 0 and test.get(v, 0) > 0],
            "missing_in_validation": [v for v in table.index if val.get(v, 0) == 0 and test.get(v, 0) > 0],
            "dominant_train": dominant,
        }
    return findings


def _save_bar(table: pd.DataFrame, title: str, path: Path) -> None:
    """Trace un diagramme à barres empilées et l'enregistre."""
    ax = table.plot(kind="bar", stacked=True, figsize=(9, 4))
    ax.set_title(title)
    ax.set_ylabel("nombre de lignes")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def generate_report(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    """Génère le rapport d'EDA (Markdown + figures).

    Args:
        df: Métadonnées du corpus (idéalement déjà passées par
            :func:`add_text_length`).
        out_dir: Répertoire de sortie (défaut : ``reports/eda``).

    Returns:
        Chemin du fichier ``report.md`` généré.
    """
    out_dir = out_dir or (REPORTS_DIR / "eda")
    out_dir.mkdir(parents=True, exist_ok=True)
    if "n_chars" not in df.columns:
        df = add_text_length(df)

    century = distribution(df, "century")
    script = distribution(df, "script_type")
    _save_bar(century, "Lignes par siècle et par split", out_dir / "century.png")
    _save_bar(script, "Lignes par type d'écriture et par split", out_dir / "script_type.png")

    ax = df["n_chars"].clip(upper=df["n_chars"].quantile(0.99)).plot(
        kind="hist", bins=50, figsize=(9, 4)
    )
    ax.set_title("Distribution de la longueur des lignes (caractères, ≤ p99)")
    ax.set_xlabel("caractères")
    plt.tight_layout()
    plt.savefig(out_dir / "line_length.png", dpi=120)
    plt.close()

    split_counts = df["split"].value_counts().reindex(SPLIT_ORDER).dropna().astype(int)
    ms_per_split = df.groupby("split")["shelfmark"].nunique().reindex(SPLIT_ORDER).dropna().astype(int)
    leaks = leaking_shelfmarks(df)

    lines = [
        "# Rapport d'EDA — corpus CATMuS (français)",
        "",
        f"- **Lignes totales** : {len(df):,}",
        f"- **Manuscrits (cotes)** : {df['shelfmark'].nunique()}",
        f"- **Mains** : {df['hand'].nunique() if 'hand' in df else 'n/a'}",
        f"- **Siècles couverts** : {sorted(df['century'].unique().tolist())}",
        "",
        "## Effectifs par split",
        "```",
        split_counts.to_string(),
        "```",
        "## Manuscrits par split",
        "```",
        ms_per_split.to_string(),
        "```",
        "## Contrôle anti-fuite (manuscrits sur >1 split)",
        f"{'⚠️ FUITE : ' + ', '.join(sorted(leaks)) if leaks else '✅ aucun chevauchement de cote entre splits.'}",
        "",
        "## Distribution par siècle",
        "```",
        century.to_string(),
        "```",
        "![Siècles](century.png)",
        "",
        "## Distribution par type d'écriture",
        "```",
        script.to_string(),
        "```",
        "![Scripts](script_type.png)",
        "",
        "## Longueur des lignes (caractères)",
        "```",
        df["n_chars"].describe().to_string(),
        "```",
        "![Longueurs](line_length.png)",
        "",
        "## Genres",
        "```",
        distribution(df, "genre").to_string(),
        "```",
        "",
    ]

    # --- Analyse automatique des biais de représentation ---
    axis_fr = {"century": "siècle", "script_type": "type d'écriture"}
    lines.append("## Analyse — biais de représentation (détection automatique)")
    lines.append("")
    for axis, finding in analyze_biases(df).items():
        only_test = ", ".join(map(str, finding["only_in_test"])) or "—"
        missing_val = ", ".join(map(str, finding["missing_in_validation"])) or "—"
        lines.append(f"**Par {axis_fr.get(axis, axis)}**")
        lines.append(f"- Présents **uniquement en test** (jamais à l'entraînement) : {only_test}")
        lines.append(f"- Absents de la **validation** (mais présents en test) : {missing_val}")
        if finding["dominant_train"]:
            value, pct = finding["dominant_train"]
            lines.append(f"- **Sur-représenté** à l'entraînement : {value} (≈ {pct} % des lignes train)")
        lines.append("")
    lines += [
        "> **Conséquences (à discuter dans l'article).** Les conditions présentes uniquement en test",
        "> sont évaluées « hors distribution » — le modèle ne les a jamais vues — ce qui tire",
        "> mécaniquement le CER de test vers le haut ; c'est un choix volontaire de CATMuS pour mesurer",
        "> la généralisation. Une validation étroite calibre mal l'early-stopping (Phase 4), et le fort",
        "> déséquilibre favorise le profil dominant au détriment des écritures rares.",
    ]

    report = out_dir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
