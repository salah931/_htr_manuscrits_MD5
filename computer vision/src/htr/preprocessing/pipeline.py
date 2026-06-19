"""Chaîne de prétraitement d'image (Phase 2 / canvas étape 1).

Implémente la chaîne documentaire du cours, paramétrable et reproductible :
**deskew → CLAHE → binarisation Sauvola → débruitage**. Chaque étape est une
fonction pure (entrée/sortie NumPy) testable indépendamment ; :func:`preprocess`
les enchaîne et retourne tous les états intermédiaires pour la visualisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_sauvola


@dataclass(frozen=True)
class PreprocessConfig:
    """Paramètres (reproductibles) de la chaîne de prétraitement.

    Attributes:
        deskew_angle_limit: Amplitude max de recherche d'inclinaison (degrés).
        deskew_angle_step: Pas de recherche d'angle (degrés).
        clahe_clip_limit: Plafond de contraste CLAHE.
        clahe_tile_grid: Taille de la grille de tuiles CLAHE.
        sauvola_window: Taille de fenêtre (impaire) de Sauvola.
        sauvola_k: Paramètre k de Sauvola.
        median_ksize: Taille (impaire) du filtre médian de débruitage.
    """

    deskew_angle_limit: float = 15.0
    deskew_angle_step: float = 0.5
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    sauvola_window: int = 25
    sauvola_k: float = 0.2
    median_ksize: int = 3


def load_image(path: str | Path) -> np.ndarray:
    """Charge une image en RGB (uint8).

    Args:
        path: Chemin du fichier image.

    Returns:
        Tableau ``(H, W, 3)`` uint8 en RGB.

    Raises:
        FileNotFoundError: Si l'image ne peut pas être lue.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Image illisible : {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convertit une image RGB en niveaux de gris (ou la renvoie telle quelle)."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def _rotate(image: np.ndarray, angle: float, border: float | tuple = 0) -> np.ndarray:
    """Rotation autour du centre, sans changer la taille du canevas."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        image, matrix, (w, h),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=border,
    )


def estimate_skew_angle(
    gray: np.ndarray, limit: float = 15.0, step: float = 0.5, max_dim: int = 1000
) -> float:
    """Estime l'angle d'inclinaison par profil de projection horizontale.

    On teste une plage d'angles et on retient celui qui rend les lignes de texte
    les plus « horizontales » — c.-à-d. qui maximise la netteté (variance des
    différences) du profil de projection des lignes.

    Args:
        gray: Image en niveaux de gris.
        limit: Amplitude de recherche (± degrés).
        step: Pas de recherche (degrés).
        max_dim: Réduit l'image sous cette dimension pour accélérer l'estimation.

    Returns:
        L'angle de correction à appliquer (degrés ; positif = sens trigonométrique).
    """
    scale = min(1.0, max_dim / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-limit, limit + step, step):
        projection = _rotate(binary, float(angle)).sum(axis=1, dtype=np.float64)
        score = float((np.diff(projection) ** 2).sum())
        if score > best_score:
            best_score, best_angle = score, float(angle)
    return best_angle


def deskew(image: np.ndarray, config: PreprocessConfig) -> tuple[np.ndarray, float]:
    """Corrige l'inclinaison de l'image.

    Args:
        image: Image RGB ou niveaux de gris.
        config: Paramètres de prétraitement.

    Returns:
        Couple ``(image_redressée, angle_appliqué)``.
    """
    gray = to_grayscale(image)
    angle = estimate_skew_angle(gray, config.deskew_angle_limit, config.deskew_angle_step)
    border = (255, 255, 255) if image.ndim == 3 else 255
    return _rotate(image, angle, border=border), angle


def apply_clahe(image: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Améliore le contraste local par CLAHE (sur le canal L en couleur).

    Args:
        image: Image RGB ou niveaux de gris.
        config: Paramètres de prétraitement.

    Returns:
        Image de même forme/typage, contraste rehaussé.
    """
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit, tileGridSize=config.clahe_tile_grid
    )
    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        merged = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return clahe.apply(image)


def binarize_sauvola(image: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Binarisation adaptative de Sauvola (texte noir, fond blanc).

    Args:
        image: Image RGB ou niveaux de gris.
        config: Paramètres de prétraitement.

    Returns:
        Image binaire ``(H, W)`` uint8 à valeurs {0, 255}.
    """
    gray = to_grayscale(image)
    window = config.sauvola_window + (1 - config.sauvola_window % 2)  # impair
    threshold = threshold_sauvola(gray, window_size=window, k=config.sauvola_k)
    return ((gray > threshold).astype(np.uint8) * 255)


def denoise(binary: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Débruite une image binaire (filtre médian + ouverture morphologique).

    Args:
        binary: Image binaire uint8.
        config: Paramètres de prétraitement.

    Returns:
        Image binaire débruitée, même forme.
    """
    ksize = config.median_ksize + (1 - config.median_ksize % 2)  # impair
    filtered = cv2.medianBlur(binary, ksize)
    kernel = np.ones((2, 2), np.uint8)
    return cv2.morphologyEx(filtered, cv2.MORPH_OPEN, kernel)


def preprocess(image: np.ndarray, config: PreprocessConfig | None = None) -> dict:
    """Applique toute la chaîne et retourne chaque état intermédiaire.

    Args:
        image: Image RGB (ou niveaux de gris) en entrée.
        config: Paramètres ; défaut : :class:`PreprocessConfig`.

    Returns:
        Dict avec les clés ``original``, ``deskewed``, ``clahe``, ``sauvola``,
        ``denoised`` (images) et ``skew_angle`` (float).

    Example:
        >>> stages = preprocess(load_image("page.jpg"))   # doctest: +SKIP
        >>> stages["denoised"].dtype                       # doctest: +SKIP
        dtype('uint8')
    """
    config = config or PreprocessConfig()
    deskewed, angle = deskew(image, config)
    enhanced = apply_clahe(deskewed, config)
    binary = binarize_sauvola(enhanced, config)
    cleaned = denoise(binary, config)
    return {
        "original": image,
        "deskewed": deskewed,
        "clahe": enhanced,
        "sauvola": binary,
        "denoised": cleaned,
        "skew_angle": angle,
    }
