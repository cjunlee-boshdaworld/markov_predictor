# src/forecaster/cli.py
from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from .logging_utils import get_logger
from .pipeline import run_pipeline

# We use your config.load_params for core Params.
from .config import load_params  # type: ignore

logger = get_logger()

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser("forecaster")
    ap.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to YAML config")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        logger.error(f"Config not found: {cfg_path}")
        return 2

    # Load full YAML (for output/report toggles etc.)
    with cfg_path.open("r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f) or {}

    # Load core Params with your loader
    params = load_params(str(cfg_path))

    res = run_pipeline(full_cfg, params)

    # Light console summary
    logger.info(f"Finished. num_quotes={res['num_quotes']}, num_resampled={res['num_resampled']}")
    logger.info(f"Invariance L1 error: {res['invariance_error']:.3e}")
    m = res["metrics"]
    logger.info(f"Backtest: cum_pnl={m['cum_pnl']:.6g}, sharpe={m['sharpe']:.3f}, "
                f"accuracy={m['accuracy']:.3f}, turnover={m['turnover']:.3f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
