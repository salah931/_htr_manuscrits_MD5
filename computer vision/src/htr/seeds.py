"""Reproductibilité : un point d'entrée unique pour fixer toutes les sources d'aléa.

Le brief (contrainte 3) impose un seed fixé pour toute source d'aléatoire. On
appelle :func:`fixer_seeds` au début de chaque script/notebook.
"""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED: int = 42


def fixer_seeds(seed: int = DEFAULT_SEED) -> None:
    """Fixe l'aléa de Python, NumPy et (si présents) PyTorch / TensorFlow.

    Les imports de PyTorch et TensorFlow sont paresseux : la fonction ne dépend
    pas de leur installation et reste utilisable dès la Phase 0.

    Args:
        seed: Graine commune à toutes les bibliothèques. Défaut : 42.

    Returns:
        None.

    Example:
        >>> from htr.seeds import fixer_seeds
        >>> fixer_seeds(42)
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:  # PyTorch : présent seulement avec l'extra `htr`.
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    try:  # TensorFlow : présent pour le TP U-Net éventuel.
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass
