# src/forecaster/features/resample.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Callable, Any
import math

MS_PER_DAY = 86_400_000  # 24*60*60*1000

@dataclass
class ResampledRow:
    timestamp: int
    mid: float
    best_bid_price: float
    best_ask_price: float
    best_bid_size: float
    best_ask_size: float

def _accessors(first: Any):
    # decide dict vs object once
    if isinstance(first, dict):
        get_ts  = lambda r: r["timestamp_q"]
        get_bid = lambda r: r["best_bid_price"]
        get_ask = lambda r: r["best_ask_price"]
        get_bsz = lambda r: r["best_bid_size"]
        get_asz = lambda r: r["best_ask_size"]
    else:
        # QuoteRow-like
        get_ts  = lambda r: r.timestamp_q
        get_bid = lambda r: r.best_bid_price
        get_ask = lambda r: r.best_ask_price
        get_bsz = lambda r: r.best_bid_size
        get_asz = lambda r: r.best_ask_size
    return get_ts, get_bid, get_ask, get_bsz, get_asz

def resample_to_dt(
    quotes: List[dict] | List[Any],
    dt_ms: int,
    *,
    forward_fill_limit_ms: Optional[int] = None,
) -> List[ResampledRow]:
    if not quotes:
        return []

    # sort
    get_ts, get_bid, get_ask, get_bsz, get_asz = _accessors(quotes[0])
    quotes.sort(key=get_ts)

    first_ts = int(get_ts(quotes[0]))
    # anchor = UTC midnight for that day
    anchor = first_ts - (first_ts % MS_PER_DAY)
    # first grid tick g ≥ first_ts (ceil)
    k0 = (first_ts - anchor + dt_ms - 1) // dt_ms
    g = anchor + k0 * dt_ms

    limit = math.inf if forward_fill_limit_ms is None else int(forward_fill_limit_ms)

    out: List[ResampledRow] = []
    last = None
    i = 0
    last_quote_ts = int(get_ts(quotes[-1]))

    while g <= last_quote_ts:
        # consume all quotes ≤ g
        while i < len(quotes) and int(get_ts(quotes[i])) <= g:
            if get_ask(quotes[i]) >= get_bid(quotes[i]):
                last = quotes[i]
            i += 1

        if last is None:
            g += dt_ms
            continue

        age = g - int(get_ts(last))
        if age > limit:
            # stale, skip emitting until fresh quote arrives
            g += dt_ms
            continue

        bid = float(get_bid(last))
        ask = float(get_ask(last))
        mid = (bid + ask) / 2.0
        out.append(
            ResampledRow(
                timestamp=g,
                mid=mid,
                best_bid_price=bid,
                best_ask_price=ask,
                best_bid_size=float(get_bsz(last)),
                best_ask_size=float(get_asz(last)),
            )
        )
        g += dt_ms

    return out
