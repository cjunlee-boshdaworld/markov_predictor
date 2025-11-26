# src/forecaster/logging_utils.py
from __future__ import annotations

import logging
import sys

def get_logger(name: str = "forecaster", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        logger.setLevel(level)
        return logger
    logger.setLevel(level)
    h = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    h.setFormatter(fmt)
    logger.addHandler(h)
    return logger
