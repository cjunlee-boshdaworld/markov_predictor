# src/forecaster/ingest/csv_quotes.py
from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from . import QuoteDict

REQUIRED_COLS = [
    "timestamp_q",           # epoch ms OR ISO string (we'll auto-detect)
    "best_bid_price",
    "best_bid_size",
    "best_ask_price",
    "best_ask_size",
]

def _parse_timestamp(val: str, tz_hint: Optional[str]) -> int:
    """
    Accept integer ms or ISO-like strings. Convert to epoch ms UTC.
    tz_hint can be "UTC" or an Olson tz name like "America/Detroit".
    """
    val = str(val).strip()
    # integer epoch ms?
    if val.isdigit():
        return int(val)

    # ISO path
    # We keep it simple and expect 'Z' or '+00:00' for UTC. If tz_hint is given and
    # the string has no timezone, treat it as that timezone and convert to UTC.
    dt = None
    try:
        # Python's fromisoformat supports '+00:00' etc. For 'Z', replace.
        if val.endswith("Z"):
            val = val[:-1] + "+00:00"
        dt = datetime.fromisoformat(val)
    except Exception:
        raise ValueError(f"csv_quotes: cannot parse timestamp '{val}'")

    if dt.tzinfo is None:
        # naive → attach tz_hint or UTC
        if tz_hint and tz_hint.upper() != "UTC":
            try:
                import zoneinfo
                dt = dt.replace(tzinfo=zoneinfo.ZoneInfo(tz_hint))
                dt = dt.astimezone(timezone.utc)
            except Exception:
                raise ValueError(
                    "csv_quotes: naive timestamp with non-UTC tz_hint requires Python 3.9+ zoneinfo "
                    f"(got tz_hint={tz_hint})"
                )
        else:
            dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    return int(dt.timestamp() * 1000)

def read_quotes_csv(path: str | Path, tz_hint: Optional[str] = "UTC") -> List[QuoteDict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"csv_quotes: file not found: {path}")
    rows: List[QuoteDict] = []
    with p.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in (reader.fieldnames or [])]
        for c in REQUIRED_COLS:
            if c not in cols:
                raise ValueError(f"csv_quotes: missing column '{c}' (required={REQUIRED_COLS})")
        for raw in reader:
            try:
                ts_ms = _parse_timestamp(str(raw["timestamp_q"]), tz_hint)
                bid = float(raw["best_bid_price"])
                ask = float(raw["best_ask_price"])
                if ask < bid:
                    # skip crossed/locked for our mid-based labeling
                    continue
                row: QuoteDict = {
                    "timestamp_q": ts_ms,
                    "best_bid_price": bid,
                    "best_bid_size": float(raw["best_bid_size"]),
                    "best_ask_price": ask,
                    "best_ask_size": float(raw["best_ask_size"]),
                }
                rows.append(row)
            except Exception:
                # skip malformed line
                continue
    rows.sort(key=lambda r: r["timestamp_q"])
    return rows
