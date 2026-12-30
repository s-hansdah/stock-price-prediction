from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"open", "high", "low", "close", "volume"}


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load OHLCV data from CSV and return a clean, time-sorted DataFrame.

    Required CSV columns (case-insensitive): timestamp/date, open, high, low,
    close, volume. Extra numeric columns are retained as optional features.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    frame = pd.read_csv(path)
    return prepare_ohlcv(frame)


def prepare_ohlcv(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("The input dataset is empty.")

    df = frame.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    time_candidates = [c for c in ("timestamp", "datetime", "date", "time") if c in df.columns]
    if not time_candidates:
        raise ValueError(
            "CSV needs a timestamp column named timestamp, datetime, date, or time."
        )
    time_col = time_candidates[0]
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.rename(columns={time_col: "timestamp"})

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {', '.join(sorted(missing))}")

    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    df = df[(df["close"] > 0) & (df["volume"] >= 0)]
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")

    if len(df) < 150:
        raise ValueError(
            f"Only {len(df)} usable rows found. Use at least 150 bars; more data is strongly preferred."
        )

    # Keep external numeric columns (for example nifty_return, news_sentiment,
    # oi_change, delivery_pct) for feature engineering.
    for column in df.columns:
        if column not in {"timestamp", "open", "high", "low", "close", "volume"}:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.set_index("timestamp")
    df.index.name = "timestamp"
    return df


def validate_horizons(horizons: Iterable[int]) -> list[int]:
    values = sorted(set(int(h) for h in horizons))
    if not values or any(h <= 0 for h in values):
        raise ValueError("Horizons must be positive integers, measured in bars.")
    return values
