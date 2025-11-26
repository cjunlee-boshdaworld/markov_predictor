from __future__ import annotations  # allows type hints of class names inside the class
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple
import yaml
from pathlib import Path

STATES: Tuple[str, str, str] = ("D", "F", "U")  # Down, Flat, Up (row/col order)

@dataclass(frozen=True)
class Params:
    dt_ms: int
    tau_price: float
    smoothing_alpha: float
    cost_per_round_trip: float
    data_mode: str
    symbol: Optional[str] = None
    window_start: Optional[str] = None
    window_end: Optional[str] = None
    states: Tuple[str, str, str] = STATES

def load_params(yaml_path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Params:
    # Setting the default cfg in case it's neither from yaml or overrides
    cfg: Dict[str, Any] = {
        "data": {
            "mode": "synthetic",
        },
        "symbol": None,
        "window": {
            "start": None,
            "end": None,
        },
        "sampling": {
            "dt_ms": 200,
        },
        "labeling": {
            "tau_price": 0.01,
        },
        "markov": {
            "smoothing_alpha" : 0.5
        },
        "backtest": {
            "cost_per_round_trip": 0.02
        },
        "states": list(STATES)
    }

    # If cfg is from YAML
    if yaml_path is not None:
        p = Path(yaml_path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")
        with p.open("r", encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, user_cfg)
    
    # If cfg is manually overrided
    if overrides:
        cfg = _apply_overrides(cfg, overrides)

    # Get values from cfg to create Params for output
    data_mode = str(cfg["data"]["mode"]).strip().lower()
    symbol = cfg.get("symbol", None)
    if symbol is not None:
        symbol = str(symbol)
    window = cfg.get("window") or {}
    window_start = window.get("start")
    window_end = window.get("end")
    if window_start is not None:
        window_start = str(window_start)
    if window_end is not None:
        window_end = str(window_end)
    dt_ms = int(cfg["sampling"]["dt_ms"])
    tau_price = float(cfg["labeling"]["tau_price"])
    smoothing_alpha = float(cfg["markov"]["smoothing_alpha"])
    cost_per_round_trip = float(cfg["backtest"]["cost_per_round_trip"])

    # When config is from YAML, we have to make sure that states are tuple
    states_list = cfg.get("states", list(STATES))
    try:
        states_tuple: Tuple[str, str, str] = tuple(states_list)
    except Exception:
        raise ValueError("Invalid config: 'states' must be a list/tuple of three strings, e.g. ['D', 'F', 'U'].")

    # Validations on every params' variables
    _validate_positive_int(dt_ms, name="sampling.dt_ms")
    _validate_nonneg_float(tau_price, name="labeling.tau_price")
    _validate_pos_float(smoothing_alpha, name="markov.smoothing_alpha")
    _validate_nonneg_float(cost_per_round_trip, name="backtest.cost_per_round_trip")
    _validate_states(states_tuple)

    # Valid only when both start and end is either provided or None
    if (window_start is None) ^ (window_end is None):
        raise ValueError("Invalid config: provide both window.start and window.end, or neither.")

    # Symbol is required for csv and alpaca(or API) mode
    if data_mode in {"csv", "alpaca"} and not symbol:
        raise ValueError(f"Invalid config: 'symbol' is required when data.mode is '{data_mode}'.")

    # Return Params
    return Params(
        dt_ms=dt_ms,
        tau_price=tau_price,
        smoothing_alpha=smoothing_alpha,
        cost_per_round_trip=cost_per_round_trip,
        data_mode=data_mode,
        symbol=symbol,
        window_start=window_start,
        window_end=window_end,
        states=states_tuple,
    )

# Validation functions
def _validate_positive_int(value: int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"Invalid config: {name} must be a positive integer (got {value})")

def _validate_nonneg_float(value: float, name: str) -> None:
    if value < 0:
        raise ValueError(f"Invalid config: {name} must be ≥ 0 (got {value})")

def _validate_pos_float(value: float, name: str) -> None:
    if value <= 0:
        raise ValueError(f"Invalid config: {name} must be > 0 (got {value})")

def _validate_states(states: Tuple[str, str, str]) -> None:
    if states != ("D", "F", "U"):
        raise ValueError("States must be exactly ('D','F','U') in this order.")

# Merge helpers
def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(base)

    for key, extra_val in extra.items():
        if key in merged:
            base_val = merged[key]
            # If both values are dicts, merge recursively
            if isinstance(base_val, dict) and isinstance(extra_val, dict):
                merged[key] = _deep_merge(base_val, extra_val)
            else:
                # Otherwise extra overrides base
                merged[key] = extra_val
        else:
            # New key from extra
            merged[key] = extra_val

    return merged

def _apply_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply flat 'dotted' keys like 'sampling.dt_ms' into nested dicts in cfg.
    Example: {"sampling.dt_ms": 500} sets cfg["sampling"]["dt_ms"] = 500
    """
    # implement later if you want CLI overrides
    return cfg