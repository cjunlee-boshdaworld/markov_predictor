# src/forecaster/markov/powers.py
from __future__ import annotations
import numpy as np

def matrix_power(P: np.ndarray, n: int) -> np.ndarray:
    if n < 0:
        raise ValueError("n must be >= 0")
    return np.linalg.matrix_power(np.asarray(P, dtype=float), n)
