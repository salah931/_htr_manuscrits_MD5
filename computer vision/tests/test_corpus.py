"""Tests de la Phase 1 (corpus) — logique pure, sans réseau."""

import pandas as pd

from htr.corpus.eda import add_text_length, analyze_biases, leaking_shelfmarks
from htr.corpus.loader import _parse_filename
from htr.corpus.seal import sha256_of_dataframe


def _toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": ["abc", "de", "fghi"],
            "shelfmark": ["ms1", "ms2", "ms1"],
            "hand": ["H-1", "H-2", "H-3"],
            "language": ["French"] * 3,
            "century": [13, 14, 13],
            "script_type": ["Textualis", "Cursiva", "Textualis"],
            "split": ["train", "validation", "test"],
        }
    )


# --- loader ---------------------------------------------------------------

def test_parse_filename():
    path = "datasets/CATMuS/medieval/dev/L-Fre.C-13.S-Tex.Paris__BnF__NAF_10039.H-e5fdf.Part-0.parquet"
    meta = _parse_filename(path)
    assert meta["split"] == "validation"  # dev -> validation
    assert meta["lang_code"] == "L-Fre"
    assert meta["hand"] == "H-e5fdf"
    assert meta["source_file"].endswith(".parquet")


# --- eda ------------------------------------------------------------------

def test_add_text_length():
    df = add_text_length(_toy())
    assert df["n_chars"].tolist() == [3, 2, 4]


def test_leaking_shelfmarks_detects_overlap():
    # ms1 est en train ET en test -> fuite
    assert leaking_shelfmarks(_toy()) == {"ms1"}


def test_no_leak_when_disjoint():
    df = _toy()
    df.loc[2, "shelfmark"] = "ms3"
    assert leaking_shelfmarks(df) == set()


def test_analyze_biases():
    df = pd.DataFrame(
        {
            "split": ["train", "train", "train", "validation", "test"],
            "century": [13, 13, 15, 13, 12],
            "script_type": ["Textualis", "Textualis", "Cursiva", "Textualis", "Praegothica"],
        }
    )
    bias = analyze_biases(df)
    # Le XIIe et la Praegothica n'existent qu'en test.
    assert 12 in bias["century"]["only_in_test"]
    assert "Praegothica" in bias["script_type"]["only_in_test"]
    # Le XIIe est présent en test mais absent de la validation.
    assert 12 in bias["century"]["missing_in_validation"]
    # Le XIIIe domine l'entraînement (2 lignes sur 3).
    assert bias["century"]["dominant_train"][0] == 13


# --- seal -----------------------------------------------------------------

def test_hash_is_order_independent():
    df = _toy()
    shuffled = df.iloc[::-1].reset_index(drop=True)
    assert sha256_of_dataframe(df) == sha256_of_dataframe(shuffled)


def test_hash_changes_with_content():
    df = _toy()
    other = df.copy()
    other.loc[0, "text"] = "XYZ"
    assert sha256_of_dataframe(df) != sha256_of_dataframe(other)


def test_hash_is_hex_sha256():
    digest = sha256_of_dataframe(_toy())
    assert len(digest) == 64
    int(digest, 16)  # ne lève pas si hexadécimal
