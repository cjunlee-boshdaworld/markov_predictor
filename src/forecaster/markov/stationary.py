# src/forecaster/markov/stationary.py
from __future__ import annotations

import numpy as np

def solve_stationary(P: np.ndarray, tol: float = 1e-12, max_iter: int = 1_000_000) -> np.ndarray:
    """
    Power method on P^T to find the left eigenvector pi with eigenvalue 1, normalized to sum=1.
    Works for irreducible/aperiodic chains; otherwise converges to a stationary *subspace*.
    """
    P = np.asarray(P, dtype=float)
    if P.shape != (3, 3):
        raise ValueError("solve_stationary expects 3x3 P")
    # start with uniform
    pi = np.array([1/3, 1/3, 1/3], dtype=float)
    for _ in range(max_iter):
        new = pi @ P
        if np.linalg.norm(new - pi, ord=1) < tol:
            return new / new.sum()
        pi = new
    return pi / pi.sum()

def check_invariance(pi: np.ndarray, P: np.ndarray) -> float:
    pi = np.asarray(pi, dtype=float)
    return float(np.linalg.norm(pi @ P - pi, ord=1))
