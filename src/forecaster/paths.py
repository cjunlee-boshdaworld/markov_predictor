# src/forecaster/paths.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

DEFAULT_DIR_OUT = "out"

def ensure_out_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    out_cfg = cfg.get("output", {}) if isinstance(cfg, dict) else {}
    base = Path(out_cfg.get("dir_out", DEFAULT_DIR_OUT)).resolve()
    tables = base / "tables"
    plots = base / "plots"
    reports = base / "reports"
    for p in (base, tables, plots, reports):
        p.mkdir(parents=True, exist_ok=True)
    return {"base": base, "tables": tables, "plots": plots, "reports": reports}

def data_dirs() -> Dict[str, Path]:
    root = Path(".").resolve()
    return {
        "raw": root / "data" / "raw",
        "interim": root / "data" / "interim",
        "synthetic": root / "data" / "synthetic",
    }
