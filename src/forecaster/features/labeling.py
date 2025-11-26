# src/forecaster/features/labeling.py
from __future__ import annotations

from typing import List, Tuple, Dict
import numpy as np

Label = str  # 'D' | 'F' | 'U'

def label_states(
    resampled_mids: List[float],
    tau_price: float,
    states: Tuple[str, str, str] = ("D", "F", "U"),
) -> Tuple[List[Label], np.ndarray]:
    """
    Convert midprice series into {D,F,U} labels and return (labels, delta_mid).
    labels are aligned to steps: label[t] describes delta from t -> t+1.
    """
    if len(resampled_mids) < 2:
        return [], np.array([], dtype=float)

    mids = np.asarray(resampled_mids, dtype=float)
    delta = np.diff(mids)

    D, F, U = states
    labels: List[Label] = []
    for d in delta:
        if d <= -tau_price:
            labels.append(D)
        elif d >= tau_price:
            labels.append(U)
        else:
            labels.append(F)
    return labels, delta
