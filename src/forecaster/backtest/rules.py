# src/forecaster/backtest/rules.py
from __future__ import annotations

from typing import List, Tuple, Dict
import numpy as np

def compute_state_returns(
    next_labels: List[str],
    delta_mid: np.ndarray,
    states: Tuple[str, str, str] = ("D", "F", "U"),
) -> Dict[str, float]:
    """
    r(s) = average delta_mid over steps whose *next* label is s.
    Aligns with forecasting one step ahead using P[row].
    """
    if len(next_labels) != len(delta_mid):
        # next_labels describes transitions t->t+1; delta_mid has same length
        raise ValueError("length mismatch: next_labels vs delta_mid")
    r = {s: 0.0 for s in states}
    c = {s: 0 for s in states}
    for lbl, d in zip(next_labels, delta_mid):
        r[lbl] += float(d)
        c[lbl] += 1
    for s in states:
        r[s] = (r[s] / c[s]) if c[s] > 0 else 0.0
    return r

def one_step_policy(
    curr_labels: List[str],
    P: np.ndarray,
    state_returns: Dict[str, float],
    states: Tuple[str, str, str],
    cost_per_round_trip: float,
) -> List[int]:
    """
    For each step t with current label L_t, compute E[Δp | L_t] = sum_j P[L_t,j] * r(j).
    If > cost -> long (+1); if < -cost -> short (-1); else 0.
    Position is for one step ahead (flat next step).
    """
    idx = {s: i for i, s in enumerate(states)}
    pos: List[int] = []
    for lbl in curr_labels:
        row = P[idx[lbl]]
        exp_move = 0.0
        for j, s in enumerate(states):
            exp_move += row[j] * state_returns[s]
        if exp_move > cost_per_round_trip:
            pos.append(1)
        elif exp_move < -cost_per_round_trip:
            pos.append(-1)
        else:
            pos.append(0)
    return pos
