from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    previous_close = df["close"].shift(1)
    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create causal features using information available at each bar close."""
    x = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    volume = df["volume"].astype(float)

    # Price and candle features.
    for lag in (1, 2, 3, 5, 10, 20):
        x[f"return_{lag}"] = close.pct_change(lag)
    x["log_return_1"] = np.log(close).diff()
    x["intrabar_range_pct"] = (high - low) / close
    x["candle_body_pct"] = (close - open_) / open_.replace(0, np.nan)
    x["close_location"] = (close - low) / (high - low).replace(0, np.nan)

    # Moving averages and momentum.
    for period in (5, 9, 20, 50, 100, 200):
        ema = close.ewm(span=period, adjust=False, min_periods=period).mean()
        x[f"close_vs_ema_{period}"] = close / ema - 1
    x["rsi_7"] = _rsi(close, 7)
    x["rsi_14"] = _rsi(close, 14)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    x["macd_pct"] = macd / close
    x["macd_signal_pct"] = macd_signal / close
    x["macd_hist_pct"] = (macd - macd_signal) / close

    # Volatility and range.
    x["atr_14"] = _atr(df, 14)
    x["atr_14_pct"] = x["atr_14"] / close
    for period in (10, 20, 50):
        x[f"realized_vol_{period}"] = x["log_return_1"].rolling(period).std()
    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    upper = ma20 + 2 * std20
    lower = ma20 - 2 * std20
    x["bollinger_position"] = (close - lower) / (upper - lower).replace(0, np.nan)
    x["bollinger_width"] = (upper - lower) / ma20.replace(0, np.nan)

    # Volume and flow.
    x["volume_change"] = volume.pct_change()
    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std()
    x["volume_zscore_20"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    x["obv_change_5"] = obv.pct_change(5).replace([np.inf, -np.inf], np.nan)
    typical_price = (high + low + close) / 3
    rolling_pv = (typical_price * volume).rolling(20).sum()
    rolling_volume = volume.rolling(20).sum()
    rolling_vwap = rolling_pv / rolling_volume.replace(0, np.nan)
    x["close_vs_vwap_20"] = close / rolling_vwap - 1

    # Calendar effects. These are useful for intraday data and harmless for daily data.
    idx = pd.DatetimeIndex(df.index)
    minute_of_day = idx.hour * 60 + idx.minute
    x["day_of_week"] = idx.day_of_week
    x["minute_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    x["minute_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)

    # Optional aligned numeric features supplied by the data vendor/user.
    reserved = {"open", "high", "low", "close", "volume"}
    for column in df.columns:
        if column.lower() in reserved:
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            x[f"external_{column}"] = df[column]

    x = x.replace([np.inf, -np.inf], np.nan)
    # Remove any entirely empty features, which cannot help a model.
    x = x.dropna(axis=1, how="all")
    return x
