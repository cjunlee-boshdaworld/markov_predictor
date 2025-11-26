# src/forecaster/ingest/synthetic.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta, timezone
import math
import random

# Try to import SyntheticConfig class from config, if not, define below
try:
    from ..config import SyntheticConfig
except Exception:
    class SyntheticConfig:
        symbol: str
        base_price: float
        spread_price: float
        mean_update_ms: int
        vol_per_step: float
        bid_size_range: Tuple[int, int]
        ask_size_range: Tuple[int, int]
        seed: Optional[int] = None
        # Optional window convenience:
        start: Optional[datetime] = None
        end: Optional[datetime] = None
        duration_s: Optional[int] = None





@dataclass
class SyntheticDataSource:
    cfg: SyntheticConfig

    # Init class for SyntheticDataSource
    def __init__(self, cfg: SyntheticConfig):
        self.cfg = cfg # cfg
        self._rng = random.Random(cfg.seed) # Ramdom

    # Return list of quote starting the given datetime and end at given datetime
    def get_quotes(self, start: datetime, end: datetime) -> List[Dict[str, Any]]:
        
        start = self._ensure_utc(start)
        end = self._ensure_utc(end)

        # Chcek if start, end time is valid
        if end <= start:
            return []

        # Quotes
        quotes: List[Dict[str, Any]] = []

        midprice = self.cfg.base_price
        spread_price = self.cfg.spread_price
        half = spread / 2.0
        # Average time between two quote updates, measured in seconds
        mean_gap_s = max(self.cfg.mean_update_ms, 1) / 1000.0

        current_time = start

        while current_time < end:
            # Best selling and buying price
            bidprice = midprice - half
            askprice = midprice + half

            # Make sure best bid price is lower or equal to best ask price
            if askprice <= bidprice:
                askprice = bidprice + max(spred, 1e-6)
            
            # Best selling and buying price's size, randomized
            bid_sz = self._sample_size(self.cfg.bid_size_range)
            ask_sz = self._sample_size(self.cfg.ask_size_range)

            # New quote and append it to the lst
            new_quote = {'timesteamp_q': current_time, 
            "best_bid_price": bidprice, 
            "best_bid_size": bid_sz, 
            "best_ask_price": askprice,
            "best_ask_size": ask_sz,
            "symbol": self.cfg.symbol}

            quotes.append(new_quote)

            # Advance time by reasonable random amount
            gap_s = self._exp_gap_seconds(mean_gap_s)
            current_time += timedelta(seconds=gap_s)

            # Random mid bump
            mid = self._next_mid(mid)

        return quotes
    
    # get_quotes when start and end datetime is from cfg
    def get_quotes_from_cfg_window(self) -> List[Dict[str, Any]]:
        
        start = getattr(self.cfg, "start", None)
        end = getattr(self.cfg, "end", None)
        duration_s = getattr(self.cfg, "duration_s", None)

        if start is not None and end is not None:
            return self.get_quotes(start, end)
        
        else if start is not None and duration_s is not None:
            return self.get_quotes(start, start + timedelta(seconds=int(duration_s)))
        else:
            raise ValueError{
                "SyntheticDataSource: no window specified. "
                "Provide cfg.start+cfg.end or cfg.start+cfg.duration_s, "
                "or call get_quotes(start, end) directly."
            }

    # Make sure the timezone is UTC
    def _ensure_utc(self, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    # Return randomized gap_s
    def _exp_gap_seconds(self, mean_seconds: float) -> float:
        lam = 1.0 / max(mean_seconds, 1e-6)
        # Use inverse CDF method with our dedicated RNG
        u = self._rng.random()
        gap = -math.log(max(u, 1e-12)) / lam
        # Safety clamp to at least 1 millisecond
        return max(gap, 0.001)
        
    # Generate randomized size generator
    def _sample_size(self, lo_hi: Tuple[int, int]) -> int:
        lo, hi = lo_hi
        return self._rng.randint(int(lo), int(hi))

    # Generate next random mid price
    def _next_mid(self, mid; float) -> float:
        sigma = max(float(self.cfg.vol_per_step), 0.0)
        # If user set zero volatility, keep mid unchanged (but still positive)
        if sigma == 0.0:
            return max(mid, 1e-6)

        bump = self._rng.gauss(0.0, sigma)  # Normal(0, sigma)
        new_mid = mid + bump

        # Keep strictly positive to avoid pathological prices
        return new_mid if new_mid > 1e-6 else 1e-6




