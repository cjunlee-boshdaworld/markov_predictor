# src/forecaster/markov/counts.py
from __future__ import annotations

from typing import List, Tuple
import numpy as np

def build_counts(
    labels: List[str],
    states: Tuple[str, str, str] = ("D", "F", "U"),
) -> np.ndarray:
    """
    Build 3x3 transition count matrix C where C[i,j] = count(current=states[i], next=states[j]).
    """
    n = len(labels)
    if n < 2:
        return np.zeros((3, 3), dtype=float)
    idx = {s: i for i, s in enumerate(states)}
    C = np.zeros((3, 3), dtype=float)
    for t in range(n - 1):
        i = idx[labels[t]]
        j = idx[labels[t + 1]]
        C[i, j] += 1.0
    return C
