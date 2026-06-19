"""Tests des métriques CER/WER (Phase 3a) — valeurs calculées à la main."""

import pytest

from htr.metrics.cer_wer import (
    bootstrap_cer_ci,
    cer,
    corpus_cer,
    corpus_wer,
    levenshtein,
    wer,
)


# --- distance de Levenshtein --------------------------------------------

def test_levenshtein_classic():
    # Exemple canonique : kitten -> sitting = 3 éditions.
    assert levenshtein("kitten", "sitting") == 3


def test_levenshtein_identical():
    assert levenshtein("abc", "abc") == 0


def test_levenshtein_on_word_lists():
    assert levenshtein(["le", "chat"], ["le", "chien"]) == 1


# --- CER -----------------------------------------------------------------

def test_cer_known_value():
    # "chat" -> "chats" : 1 insertion sur 4 caractères de référence = 0.25.
    assert cer("chat", "chats") == 0.25


def test_cer_perfect():
    assert cer("abc", "abc") == 0.0


def test_cer_empty_reference():
    assert cer("", "") == 0.0
    assert cer("", "x") == 1.0


# --- WER -----------------------------------------------------------------

def test_wer_one_substitution():
    # 1 mot substitué sur 3 = 1/3.
    assert wer("le chat noir", "le chien noir") == pytest.approx(1 / 3)


def test_wer_perfect():
    assert wer("a b c", "a b c") == 0.0


# --- corpus --------------------------------------------------------------

def test_corpus_cer_aggregates_globally():
    refs = ["abc", "abcd"]
    hyps = ["abx", "abcd"]  # 1 erreur au total, 7 caractères de référence
    assert corpus_cer(refs, hyps) == pytest.approx(1 / 7)


def test_corpus_wer_aggregates_globally():
    refs = ["le chat", "un chien"]
    hyps = ["le chat", "un chat"]  # 1 mot faux sur 4
    assert corpus_wer(refs, hyps) == pytest.approx(1 / 4)


def test_corpus_length_mismatch_raises():
    with pytest.raises(ValueError):
        corpus_cer(["a"], ["a", "b"])


# --- bootstrap -----------------------------------------------------------

def test_bootstrap_perfect_predictions_zero_ci():
    refs = ["abc", "def", "ghi"]
    low, high = bootstrap_cer_ci(refs, refs, n_resamples=200)
    assert low == 0.0 and high == 0.0


def test_bootstrap_ci_is_ordered_and_reproducible():
    refs = ["abcde", "fghij", "klmno", "pqrst"]
    hyps = ["abcde", "fghXj", "klmno", "pqrXt"]
    ci1 = bootstrap_cer_ci(refs, hyps, n_resamples=300, seed=42)
    ci2 = bootstrap_cer_ci(refs, hyps, n_resamples=300, seed=42)
    assert ci1 == ci2          # reproductible (seed)
    assert ci1[0] <= ci1[1]    # borne basse <= borne haute
