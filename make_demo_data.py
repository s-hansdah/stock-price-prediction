from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SYNTHETIC OHLCV data for a smoke test.")
    parser.add_argument("--timeframe", choices=["1m", "5m", "15m", "1d"], default="1m")
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--output", default="data/demo_ohlcv.csv")
    args = parser.parse_args()

    rng = np.random.default_rng(17)
    if args.timeframe == "1d":
        index = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=args.rows)
    else:
        minutes = {"1m": 1, "5m": 5, "15m": 15}[args.timeframe]
        # Generate regular bars during a simplified NSE-like session, weekdays only.
        dates = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=max(10, args.rows // 300 + 2))
        stamps = []
        for day in dates:
            session = pd.date_range(day + pd.Timedelta(hours=9, minutes=15),
                                    day + pd.Timedelta(hours=15, minutes=30), freq=f"{minutes}min")
            stamps.extend(session.tolist())
        index = pd.DatetimeIndex(stamps[-args.rows:])

    shocks = rng.normal(0.00015, 0.008 if args.timeframe == "1d" else 0.0015, len(index))
    close = 1000 * np.exp(np.cumsum(shocks))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.0005, len(index)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0.0001, 0.002, len(index)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.0001, 0.002, len(index)))
    volume = rng.integers(1000, 100000, len(index))
    nifty_return = shocks + rng.normal(0, 0.0005, len(index))
    frame = pd.DataFrame({
        "timestamp": index,
        "open": open_, "high": high, "low": low, "close": close,
        "volume": volume,
        "nifty_return": nifty_return,
    })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"Wrote {len(frame)} SYNTHETIC rows to {out}")
    print("Do not use synthetic demo results to make investment or trading decisions.")


if __name__ == "__main__":
    main()
