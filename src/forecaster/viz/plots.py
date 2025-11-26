# src/forecaster/viz/plots.py
from __future__ import annotations

from typing import Dict, Sequence
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def save_heatmap_P(P: np.ndarray, states: Sequence[str], path: Path) -> None:
    fig, ax = plt.subplots()
    im = ax.imshow(P, aspect="equal")
    ax.set_xticks(range(len(states)), states)
    ax.set_yticks(range(len(states)), states)
    ax.set_xlabel("Next state")
    ax.set_ylabel("Current state")
    ax.set_title("Transition matrix P")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def save_bar_pi(pi: np.ndarray, states: Sequence[str], path: Path) -> None:
    fig, ax = plt.subplots()
    ax.bar(range(len(states)), pi)
    ax.set_xticks(range(len(states)), states)
    ax.set_ylabel("Probability")
    ax.set_title("Stationary distribution π")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def save_equity_curve(pnl: np.ndarray, path: Path) -> None:
    equity = np.cumsum(pnl) if pnl.size else np.array([])
    fig, ax = plt.subplots()
    ax.plot(equity)
    ax.set_title("Cumulative P&L")
    ax.set_ylabel("P&L (price units)")
    ax.set_xlabel("Step")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
