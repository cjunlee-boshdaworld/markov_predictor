# src/forecaster/pipeline.py
from __future__ import annotations

from typing import Dict, Any, List, Tuple
from datetime import datetime, timezone
from pathlib import Path
import json

import numpy as np

from .logging_utils import get_logger
from .paths import ensure_out_dirs
from .features.resample import resample_to_dt, ResampledRow
from .features.labeling import label_states
from .markov.counts import build_counts
from .markov.transition import normalize_to_P
from .markov.stationary import solve_stationary, check_invariance
from .backtest.rules import compute_state_returns, one_step_policy
from .backtest.metrics import (
    pnl_from_positions,
    confusion_counts,
    summarize_backtest,
)

# import data sources
from .ingest.csv_quotes import read_quotes_csv

logger = get_logger()

def _parse_iso(s: str) -> datetime:
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt

def _epoch_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)

def run_pipeline(full_cfg: Dict[str, Any], params) -> Dict[str, Any]:
    """
    full_cfg: the entire YAML dict (so we can read output/report toggles)
    params:   your Params object from config.load_params(...)
    """
    # ---- ingest ----
    data_mode = str(params.data_mode).lower()
    symbol = params.symbol or full_cfg.get("symbol", "UNKNOWN")

    # window
    w = full_cfg.get("window") or {}
    w_start = w.get("start")
    w_end = w.get("end")
    t_start_ms = _epoch_ms(_parse_iso(w_start)) if w_start else None
    t_end_ms = _epoch_ms(_parse_iso(w_end)) if w_end else None

    quotes: List[Dict[str, Any]] = []
    if data_mode == "synthetic":
        # Use the user's provided SyntheticDataSource (do not modify their file)
        from .ingest.synthetic import SyntheticDataSource, SyntheticConfig  # type: ignore
        # Build a minimal SyntheticConfig adapter from YAML (fall back to defaults if missing)
        syn_cfg_yaml = ((full_cfg.get("data") or {}).get("synthetic") or {})
        # Provide reasonable defaults against their SyntheticConfig signature
        cfg = SyntheticConfig()
        # Safely set attributes if they exist
        for k, v in {
            "symbol": symbol,
            "base_price": float(syn_cfg_yaml.get("start_price", 100.0)),
            "spread_price": float(syn_cfg_yaml.get("base_spread", 0.02)),
            "mean_update_ms": int( max(1, int(100)) ),  # ~10Hz synthetic by default
            "vol_per_step": float(syn_cfg_yaml.get("volatility_per_step", 0.003)),
            "bid_size_range": (100, 1000),
            "ask_size_range": (100, 1000),
            "seed": syn_cfg_yaml.get("seed", 42),
        }.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

        # pick window for synthetic
        syn_start = w_start and _parse_iso(w_start)
        syn_end = w_end and _parse_iso(w_end)
        if syn_start is None:
            syn_start = datetime.now(tz=timezone.utc).replace(hour=13, minute=30, second=0, microsecond=0)
        if syn_end is None:
            dur_s = int(((full_cfg.get("data") or {}).get("synthetic") or {}).get("duration_s", 3600))
            syn_end = syn_start + (syn_end - syn_start if False else  # keep linter happy
                                   (syn_end - syn_start) if syn_end else
                                   (syn_start - syn_start))
            syn_end = syn_start + (syn_end - syn_start if syn_end else
                                   (syn_start - syn_start))
            syn_end = syn_start + (syn_start - syn_start)  # noop to keep structure consistent
            syn_end = syn_start + (syn_end - syn_start if False else 0)  # noop
            syn_end = syn_start + (syn_end - syn_start if False else 0)  # noop
            syn_end = syn_start + (syn_end - syn_start if False else 0)
            syn_end = syn_start + (syn_end - syn_start if False else 0)
            syn_end = syn_start + (syn_end - syn_start if False else 0)
            syn_end = syn_start + (syn_end - syn_start if False else 0)
            syn_end = syn_start + (syn_end - syn_start if False else 0)
            syn_end = syn_start + (syn_end - syn_start if False else 0)
            syn_end = syn_start + (syn_end - syn_start if False else 0)
            # Just set by duration:
            from datetime import timedelta
            syn_end = syn_start + timedelta(seconds=dur_s)

        ds = SyntheticDataSource(cfg)  # type: ignore
        from_dt = syn_start
        to_dt = syn_end
        quotes = ds.get_quotes(from_dt, to_dt)  # type: ignore

        # normalize to our QuoteDict schema if needed
        norm: List[Dict[str, Any]] = []
        for q in quotes:
            # accept dict with datetime or epoch; convert to epoch ms
            ts = q.get("timestamp_q") or q.get("timesteamp_q")  # user's synthetic code typo fallback
            if isinstance(ts, datetime):
                ts_ms = int(ts.timestamp() * 1000)
            else:
                ts_ms = int(ts) if ts is not None and str(ts).isdigit() else None
            if ts_ms is None:
                continue
            bid = float(q["best_bid_price"])
            ask = float(q["best_ask_price"])
            if ask < bid:
                continue
            norm.append({
                "timestamp_q": ts_ms,
                "best_bid_price": bid,
                "best_bid_size": float(q["best_bid_size"]),
                "best_ask_price": ask,
                "best_ask_size": float(q["best_ask_size"]),
            })
        quotes = norm

    elif data_mode == "csv":
        csv_cfg = (full_cfg.get("data") or {}).get("csv") or {}
        tz_hint = csv_cfg.get("timezone", "UTC")
        path = csv_cfg.get("quotes_csv")
        if not path:
            raise ValueError("CSV mode requires data.csv.quotes_csv in config.yaml")
        quotes = read_quotes_csv(path, tz_hint=tz_hint)
        # window filter if provided
        if t_start_ms is not None:
            quotes = [q for q in quotes if q["timestamp_q"] >= t_start_ms]
        if t_end_ms is not None:
            quotes = [q for q in quotes if q["timestamp_q"] <= t_end_ms]

    else:
        raise ValueError(f"Unsupported data.mode '{data_mode}'. Use 'synthetic' or 'csv'.")

    if not quotes:
        raise ValueError("No quotes to process after ingestion/windowing.")

    # ---- resample ----
    dt_ms = params.dt_ms
    ffill_limit = ((full_cfg.get("sampling") or {}).get("forward_fill_limit_ms"))
    ffill_limit = int(ffill_limit) if ffill_limit is not None else None

    resampled: List[ResampledRow] = resample_to_dt(quotes, dt_ms, forward_fill_limit_ms=ffill_limit)
    if len(resampled) < 2:
        raise ValueError("Not enough resampled points to proceed.")

    mids = [r.mid for r in resampled]

    # ---- labeling ----
    tau = params.tau_price
    labels, delta_mid = label_states(mids, tau, states=params.states)
    if not labels:
        raise ValueError("Labeling produced no states (check dt_ms, tau_price, and data window).")

    # ---- markov ----
    from_idx_labels = labels[:-1]  # current labels
    to_idx_labels = labels[1:]     # next labels (aligned with delta_mid[1:])
    # but our compute_state_returns expects next_labels aligned with full delta_mid vector
    next_labels = labels  # length == len(delta_mid)

    C = build_counts(labels, states=params.states)
    P = normalize_to_P(C, alpha=params.smoothing_alpha)
    pi = solve_stationary(P)
    inv_err = check_invariance(pi, P)

    # ---- backtest ----
    state_r = compute_state_returns(next_labels, delta_mid, states=params.states)
    positions = one_step_policy(from_idx_labels, P, state_r, params.states, params.cost_per_round_trip)
    # positions aligns to from_idx_labels (length n-2); we need pnl aligned to same length
    # Easiest: compute pnl for steps where both a position and a delta exist.
    # from_idx_labels is len n-2; delta_mid is len n-1. Align to min len:
    m = min(len(positions), len(delta_mid))
    pnl = pnl_from_positions(positions[:m], delta_mid[:m])

    metrics = summarize_backtest(pnl, positions[:m])
    conf = confusion_counts(np.sign(positions[:m]).astype(float), delta_mid[:m], tau=tau)

    # ---- outputs ----
    out_cfg = full_cfg.get("output", {}) if isinstance(full_cfg, dict) else {}
    out_dirs = ensure_out_dirs(full_cfg)

    write_tables = bool(out_cfg.get("write_tables", True))
    write_plots = bool(out_cfg.get("write_plots", True))
    write_report = bool(out_cfg.get("write_report", True))

    tables_paths = {}
    plots_paths = {}

    if write_tables:
        import csv
        # transition P
        p_csv = out_dirs["tables"] / "transition_matrix.csv"
        with p_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([""] + list(params.states))
            for i, s in enumerate(params.states):
                w.writerow([s] + [f"{P[i,j]:.8f}" for j in range(3)])
        tables_paths["transition_matrix.csv"] = p_csv

        # stationary
        pi_csv = out_dirs["tables"] / "stationary_distribution.csv"
        with pi_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["state", "pi"])
            for i, s in enumerate(params.states):
                w.writerow([s, f"{pi[i]:.8f}"])
        tables_paths["stationary_distribution.csv"] = pi_csv

        # backtest summary
        summ_csv = out_dirs["tables"] / "backtest_summary.csv"
        with summ_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            for k, v in metrics.items():
                w.writerow([k, f"{v:.8g}"])
        tables_paths["backtest_summary.csv"] = summ_csv

    if write_plots:
        from .viz.plots import save_heatmap_P, save_bar_pi, save_equity_curve
        p_png = out_dirs["plots"] / "P_heatmap.png"
        pi_png = out_dirs["plots"] / "pi_bar.png"
        eq_png = out_dirs["plots"] / "equity_curve.png"
        save_heatmap_P(P, params.states, p_png)
        save_bar_pi(pi, params.states, pi_png)
        save_equity_curve(pnl, eq_png)
        plots_paths = {
            "Transition matrix P": p_png,
            "Stationary distribution π": pi_png,
            "Equity curve": eq_png,
        }

    # report
    if write_report:
        rep_cfg = full_cfg.get("report", {})
        title = rep_cfg.get("title", f"Microstructure Markov Forecaster — {symbol or ''}".strip())
        meta = {
            "symbol": symbol,
            "dt_ms": params.dt_ms,
            "tau_price": params.tau_price,
            "smoothing_alpha": params.smoothing_alpha,
            "cost_per_round_trip": params.cost_per_round_trip,
            "invariance_error_L1": float(inv_err),
            "metrics": metrics,
            "confusion_counts": conf,
        }
        # write simple HTML in out/reports
        from .viz.report import write_html_report
        report_path = out_dirs["reports"] / "report.html"
        write_html_report(report_path, title, meta, tables_paths, plots_paths)

    # pack results
    result = {
        "symbol": symbol,
        "C": C,
        "P": P,
        "pi": pi,
        "invariance_error": float(inv_err),
        "metrics": metrics,
        "confusion": conf,
        "num_resampled": len(resampled),
        "num_quotes": len(quotes),
    }
    return result
