"""Tests de reproductibilité — porte de sortie de la Phase 0."""

import random

import numpy as np

from htr.seeds import fixer_seeds


def test_seeds_numpy_reproducible():
    """Deux tirages NumPy après le même seed doivent être identiques."""
    fixer_seeds(42)
    a = np.random.rand(8)
    fixer_seeds(42)
    b = np.random.rand(8)
    assert np.array_equal(a, b)


def test_seeds_python_random_reproducible():
    """Idem pour le module ``random`` de la stdlib."""
    fixer_seeds(123)
    a = [random.random() for _ in range(5)]
    fixer_seeds(123)
    b = [random.random() for _ in range(5)]
    assert a == b


def test_different_seeds_differ():
    """Deux seeds distincts doivent produire des tirages différents."""
    fixer_seeds(1)
    a = np.random.rand(8)
    fixer_seeds(2)
    b = np.random.rand(8)
    assert not np.array_equal(a, b)
