# src/forecaster/markov/transition.py
from __future__ import annotations

import numpy as np

def normalize_to_P(C: np.ndarray, alpha: float) -> np.ndarray:
    """
    Laplace/Dirichlet smoothing: P_ij = (C_ij + alpha) / sum_k(C_ik + alpha)
    Ensures each row sums to 1 and avoids zero-probability traps.
    """
    C = np.asarray(C, dtype=float)
    if C.shape != (3, 3):
        raise ValueError("normalize_to_P expects a 3x3 matrix")
    P = C + float(alpha)
    row_sums = P.sum(axis=1, keepdims=True)
    # avoid div-by-zero (if a row is all zeros and alpha==0)
    row_sums[row_sums == 0.0] = 1.0
    P = P / row_sums
    return P
