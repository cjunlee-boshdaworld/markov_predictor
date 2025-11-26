# src/forecaster/ingest/__init__.py
from __future__ import annotations

from typing import TypedDict

class QuoteDict(TypedDict):
    timestamp_q: int
    best_bid_price: float
    best_bid_size: float
    best_ask_price: float
    best_ask_size: float
    # optional metadata like symbol/vendor can exist
