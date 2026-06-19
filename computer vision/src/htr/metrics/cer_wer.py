"""Métriques d'évaluation HTR : CER, WER et intervalle de confiance bootstrap.

Le **CER** (Character Error Rate) est la métrique principale du brief :
distance de Levenshtein entre prédiction et référence, divisée par la longueur
de la référence. Le **WER** est le même calcul au niveau des mots.

L'implémentation de la distance d'édition est volontairement explicite (pas de
boîte noire), pour qu'elle soit défendable à l'oral et testable sur des cas connus.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Distance de Levenshtein (nb minimal d'insertions/suppressions/substitutions).

    Fonctionne sur n'importe quelle séquence : chaîne (caractères) ou liste (mots).

    Args:
        a: Séquence de référence.
        b: Séquence hypothèse.

    Returns:
        La distance d'édition (entier ≥ 0).
    """
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    previous = list(range(m + 1))
    for i in range(1, n + 1):
        current = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
        previous = current
    return previous[m]


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate entre deux chaînes.

    Args:
        reference: Transcription de référence (vérité terrain).
        hypothesis: Transcription prédite.

    Returns:
        CER = distance(caractères) / longueur(référence). Vaut 0.0 si les deux
        chaînes sont vides, 1.0 si seule la référence est vide.

    Example:
        >>> round(cer("chat", "chats"), 2)
        0.25
    """
    if len(reference) == 0:
        return 0.0 if len(hypothesis) == 0 else 1.0
    return levenshtein(reference, hypothesis) / len(reference)


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate entre deux chaînes (mots séparés par des espaces).

    Args:
        reference: Transcription de référence.
        hypothesis: Transcription prédite.

    Returns:
        WER = distance(mots) / nombre de mots de la référence.

    Example:
        >>> round(wer("le chat noir", "le chien noir"), 2)
        0.33
    """
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0
    return levenshtein(ref_words, hyp_words) / len(ref_words)


def corpus_cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """CER global sur un corpus : total des erreurs / total des caractères de référence.

    C'est la définition « CER global » du brief (et non la moyenne des CER par ligne,
    qui sur-pondérerait les lignes courtes).

    Args:
        references: Liste des références.
        hypotheses: Liste des prédictions (même longueur).

    Returns:
        Le CER agrégé.

    Raises:
        ValueError: Si les deux listes n'ont pas la même longueur.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references et hypotheses doivent avoir la même longueur.")
    total_distance = sum(levenshtein(r, h) for r, h in zip(references, hypotheses))
    total_length = sum(len(r) for r in references)
    return total_distance / total_length if total_length else 0.0


def corpus_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """WER global sur un corpus : total des erreurs mots / total des mots de référence.

    Args:
        references: Liste des références.
        hypotheses: Liste des prédictions (même longueur).

    Returns:
        Le WER agrégé.

    Raises:
        ValueError: Si les deux listes n'ont pas la même longueur.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references et hypotheses doivent avoir la même longueur.")
    total_distance = sum(levenshtein(r.split(), h.split()) for r, h in zip(references, hypotheses))
    total_words = sum(len(r.split()) for r in references)
    return total_distance / total_words if total_words else 0.0


def bootstrap_cer_ci(
    references: Sequence[str],
    hypotheses: Sequence[str],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Intervalle de confiance bootstrap sur le CER global (brief : N = 1000).

    Ré-échantillonne les lignes avec remise ``n_resamples`` fois et calcule le CER
    global à chaque tirage, puis renvoie les percentiles correspondants.

    Args:
        references: Liste des références.
        hypotheses: Liste des prédictions (même longueur).
        n_resamples: Nombre de ré-échantillonnages bootstrap.
        confidence: Niveau de confiance (0.95 → IC à 95 %).
        seed: Graine pour la reproductibilité.

    Returns:
        Couple ``(borne_basse, borne_haute)`` du CER.
    """
    refs, hyps = list(references), list(hypotheses)
    n = len(refs)
    # Distances et longueurs par ligne calculées UNE fois : sinon Levenshtein serait
    # recalculé à chaque ré-échantillonnage (1000x) → très lent sur de gros corpus.
    dists = np.array([levenshtein(r, h) for r, h in zip(refs, hyps)], dtype=np.float64)
    lens = np.array([len(r) for r in refs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        denom = lens[idx].sum()
        samples[k] = dists[idx].sum() / denom if denom else 0.0
    alpha = (1.0 - confidence) / 2.0
    low = float(np.percentile(samples, 100 * alpha))
    high = float(np.percentile(samples, 100 * (1 - alpha)))
    return low, high
