"""Géométrie de segmentation : IoU de polygones et validation (Phase 5).

Sert à évaluer la qualité des polygones de lignes prédits par le segmenteur
(Kraken BLLA, Phase 5b) face à une référence — métrique **IoU** du brief
(seuil de validation > 0,75).
"""

from __future__ import annotations

from shapely.geometry import Polygon

#: Un point (x, y) en pixels.
Point = tuple[float, float]


def _as_polygon(points: list[Point]) -> Polygon:
    """Construit un polygone shapely valide (corrige les auto-intersections)."""
    poly = Polygon(points)
    if not poly.is_valid:
        poly = poly.buffer(0)  # répare les géométries invalides
    return poly


def polygon_iou(a: list[Point], b: list[Point]) -> float:
    """Intersection over Union entre deux polygones.

    Args:
        a: Sommets du premier polygone (liste de (x, y)).
        b: Sommets du second polygone.

    Returns:
        IoU dans [0, 1] (0 si les polygones sont disjoints ou dégénérés).
    """
    pa, pb = _as_polygon(a), _as_polygon(b)
    union = pa.union(pb).area
    if union == 0:
        return 0.0
    return pa.intersection(pb).area / union


def polygon_in_bounds(points: list[Point], width: int, height: int) -> bool:
    """Vérifie que tous les sommets sont dans l'image [0, width] x [0, height].

    Args:
        points: Sommets du polygone.
        width: Largeur de l'image (px).
        height: Hauteur de l'image (px).

    Returns:
        True si le polygone tient entièrement dans l'image.
    """
    return all(0 <= x <= width and 0 <= y <= height for x, y in points)


def mean_best_iou(
    predicted: list[list[Point]], reference: list[list[Point]]
) -> float:
    """IoU moyen : pour chaque polygone de référence, le meilleur IoU parmi les prédits.

    C'est l'agrégat utilisé pour le seuil du brief (IoU segmentation > 0,75).

    Args:
        predicted: Polygones prédits par le segmenteur.
        reference: Polygones de référence (vérité terrain partielle).

    Returns:
        IoU moyen sur les polygones de référence (0 si la référence est vide).
    """
    if not reference:
        return 0.0
    total = 0.0
    for ref in reference:
        total += max((polygon_iou(pred, ref) for pred in predicted), default=0.0)
    return total / len(reference)
