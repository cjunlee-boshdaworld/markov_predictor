# src/forecaster/backtest/metrics.py
from __future__ import annotations

from typing import List, Dict, Tuple
import numpy as np

def pnl_from_positions(positions: List[int], delta_mid: np.ndarray) -> np.ndarray:
    """
    positions[t] applies to delta_mid[t] (one-step holds).
    """
    if len(positions) != len(delta_mid):
        raise ValueError("length mismatch: positions vs delta_mid")
    pos = np.asarray(positions, dtype=float)
    return pos * delta_mid

def sharpe_ratio(returns: np.ndarray, eps: float = 1e-12) -> float:
    if returns.size == 0:
        return 0.0
    mu = float(returns.mean())
    sd = float(returns.std(ddof=1)) if returns.size > 1 else 0.0
    return mu / (sd + eps)

def confusion_counts(pred_sign: np.ndarray, realized: np.ndarray, tau: float) -> Dict[str, int]:
    """
    Simple directional confusion using tau for realized state.
    """
    # realized label by tau
    D = realized <= -tau
    U = realized >= tau
    F = ~(D | U)
    # predicted sign from positions: >0 up, <0 down, =0 flat
    pU = pred_sign > 0
    pD = pred_sign < 0
    pF = pred_sign == 0

    return {
        "TP_up": int(np.sum(pU & U)),
        "FP_up": int(np.sum(pU & (D | F))),
        "TP_down": int(np.sum(pD & D)),
        "FP_down": int(np.sum(pD & (U | F))),
        "TN_flat_when_flat": int(np.sum(pF & F)),
    }

def summarize_backtest(
    pnl: np.ndarray,
    positions: List[int],
) -> Dict[str, float]:
    cum = float(pnl.sum())
    acc = float(np.mean(np.sign(pnl) >= 0.0)) if pnl.size else 0.0
    turn = float(np.mean(np.asarray(positions) != 0.0)) if positions else 0.0
    shp = sharpe_ratio(pnl)
    return {
        "cum_pnl": cum,
        "accuracy": acc,
        "turnover": turn,
        "sharpe": shp,
    }
