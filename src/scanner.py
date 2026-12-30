from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .market_data import UpstoxMarketData#, Instrument
from .modeling import predict_from_saved_models, run_forecast

DEFAULT_INTRADAY_HORIZONS = {"1m": [1, 5, 15], "5m": [1, 3, 6], "15m": [1, 2, 4]}
DEFAULT_DAILY_HORIZONS = [5, 10, 15, 30]


def read_symbols(symbols: list[str] | None, watchlist_path: str | Path | None) -> list[str]:
    if symbols:
        values = symbols
    elif watchlist_path:
        path = Path(watchlist_path)
        if not path.exists():
            raise FileNotFoundError(f"Watchlist CSV not found: {path}")
        frame = pd.read_csv(path)
        column = next((c for c in frame.columns if str(c).strip().lower() in {"symbol", "trading_symbol", "ticker"}), None)
        if column is None:
            raise ValueError("Watchlist CSV needs a 'symbol' or 'trading_symbol' column.")
        values = frame[column].dropna().astype(str).tolist()
    else:
        raise ValueError("Provide --symbols or --watchlist.")

    cleaned = list(dict.fromkeys(str(s).strip().upper() for s in values if str(s).strip()))
    if not cleaned:
        raise ValueError("No stock symbols found in the watchlist.")
    return cleaned


def _apply_signal(prediction: dict[str, Any], round_trip_cost_bps: float, min_edge_bps: float,
                  buy_probability: float, sell_probability: float) -> None:
    expected_return = float(prediction.get("expected_return_pct", 0.0)) / 100.0
    probability_up = float(prediction.get("probability_up_pct", 50.0)) / 100.0
    edge = (round_trip_cost_bps + min_edge_bps) / 10000.0
    if expected_return > edge and probability_up >= buy_probability:
        action = "BUY"
    elif expected_return < -edge and probability_up <= sell_probability:
        action = "SELL/EXIT"
    else:
        action = "HOLD"
    prediction["signal"] = action


def _prediction_rows(
    symbol: str,
    exchange: str,
    timeframe: str,
    result: dict[str, Any],
    round_trip_cost_bps: float,
    min_edge_bps: float,
    buy_probability: float,
    sell_probability: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for horizon, raw in result.get("predictions", {}).items():
        pred = dict(raw)
        _apply_signal(pred, round_trip_cost_bps, min_edge_bps, buy_probability, sell_probability)
        rows.append(
            {
                "exchange": exchange,
                "symbol": symbol,
                "timeframe": timeframe,
                "horizon_bars": int(horizon),
                "last_close": result.get("last_close"),
                "predicted_price": pred.get("predicted_price"),
                "expected_return_pct": pred.get("expected_return_pct"),
                "direction": pred.get("direction"),
                "probability_up_pct": pred.get("probability_up_pct"),
                "signal": pred.get("signal"),
                "last_bar_timestamp": result.get("last_bar_timestamp"),
            }
        )
    return rows


def run_market_scan(
    provider: UpstoxMarketData,
    symbols: list[str],
    exchange: str,
    timeframe: str,
    model: str,
    horizons: list[int] | None,
    output_dir: str | Path = "artifacts/scan",
    max_symbols: int = 25,
    retrain: bool = False,
    round_trip_cost_bps: float = 20.0,
    min_edge_bps: float = 10.0,
    buy_probability: float = 0.60,
    sell_probability: float = 0.40,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Path], dict[str, str]]:
    """Train missing symbol models and scan a watchlist using current broker candles."""
    if max_symbols < 1:
        raise ValueError("max_symbols must be at least 1")
    if horizons is None:
        horizons = DEFAULT_DAILY_HORIZONS if timeframe == "1d" else DEFAULT_INTRADAY_HORIZONS[timeframe]

    selected = symbols[:max_symbols]
    root = Path(output_dir) / exchange / timeframe
    root.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    model_paths: dict[str, Path] = {}
    instrument_keys: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    model_tag = model.lower()

    for position, symbol in enumerate(selected, start=1):
        print(f"[{position}/{len(selected)}] Resolving {exchange}:{symbol}...")
        try:
            instrument = provider.resolve_symbols([symbol], exchange)[0]
            frame = provider.fetch_candles(instrument.instrument_key, timeframe)
            model_dir = root / instrument.symbol
            model_path = model_dir / f"{model_tag}.joblib"
            if retrain or not model_path.exists():
                print(f"  Training model for {instrument.symbol} on {len(frame)} bars...")
                run_forecast(
                    df=frame,
                    horizons=horizons,
                    model=model,
                    output_dir=model_dir,
                    symbol=instrument.symbol,
                    timeframe=timeframe,
                    round_trip_cost_bps=round_trip_cost_bps,
                    min_edge_bps=min_edge_bps,
                    buy_probability=buy_probability,
                    sell_probability=sell_probability,
                )
            result = predict_from_saved_models(frame, model_path)
            result["last_bar_timestamp"] = frame.index[-1].isoformat()
            frames[instrument.symbol] = frame
            model_paths[instrument.symbol] = model_path
            instrument_keys[instrument.symbol] = instrument.instrument_key
            rows.extend(
                _prediction_rows(
                    instrument.symbol,
                    exchange,
                    timeframe,
                    result,
                    round_trip_cost_bps,
                    min_edge_bps,
                    buy_probability,
                    sell_probability,
                )
            )
        except Exception as exc:
            errors.append({"symbol": symbol, "error": str(exc)})
            print(f"  Skipped {symbol}: {type(exc).__name__}: {exc}")

    results = pd.DataFrame(rows)
    if not results.empty:
        results["signal_rank"] = results["signal"].map({"BUY": 0, "HOLD": 1, "SELL/EXIT": 2}).fillna(3)
        results = results.sort_values(
            ["signal_rank", "probability_up_pct", "expected_return_pct"],
            ascending=[True, False, False],
        ).drop(columns="signal_rank")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model_tag = model.lower()
    csv_path = output_path / f"{exchange}_{timeframe}_{model_tag}_report.csv"
    json_path = output_path / f"{exchange}_{timeframe}_{model_tag}_metrics.json"
    results.to_csv(csv_path, index=False)
    report = {
        "exchange": exchange,
        "timeframe": timeframe,
        "symbols_requested": len(selected),
        "symbols_scanned": len(frames),
        "failed_symbols": errors,
        "results_csv": str(csv_path),
        "predictions": results.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved scan results: {csv_path}")
    if not results.empty:
        print(results.head(30).to_string(index=False))
    if errors:
        print(f"\n{len(errors)} symbols could not be scanned. See the JSON report for details.")
    return results, frames, model_paths, instrument_keys


def start_live_scan(
    provider: UpstoxMarketData,
    frames: dict[str, pd.DataFrame],
    model_paths: dict[str, Path],
    instrument_keys: dict[str, str],
    output_dir: str | Path,
    round_trip_cost_bps: float = 20.0,
    min_edge_bps: float = 10.0,
    buy_probability: float = 0.60,
    sell_probability: float = 0.40,
    duration_seconds: int | None = None,
    poll_interval_seconds: float = 5.0,
) -> None:
    reverse_lookup = {key: symbol for symbol, key in instrument_keys.items()}
    tick_file = Path(output_dir) / "live_scan_ticks.csv"
    tick_file.parent.mkdir(parents=True, exist_ok=True)
    first_tick = not tick_file.exists()
    tick_count = 0

    def on_tick(instrument_key: str, tick: dict[str, Any]) -> None:
        nonlocal tick_count, first_tick
        symbol = reverse_lookup.get(instrument_key)
        if symbol is None or symbol not in frames:
            return
        try:
            live_frame = frames[symbol].copy()
            ltp = float(tick["ltp"])
            last_index = live_frame.index[-1]
            live_frame.at[last_index, "close"] = ltp
            live_frame.at[last_index, "high"] = max(float(live_frame.at[last_index, "high"]), ltp)
            live_frame.at[last_index, "low"] = min(float(live_frame.at[last_index, "low"]), ltp)
            frames[symbol] = live_frame
            prediction = predict_from_saved_models(live_frame, model_paths[symbol])
            record: dict[str, Any] = {
                "received_at": tick.get("received_at"),
                "exchange": instrument_keys[symbol].split("_")[0],
                "symbol": symbol,
                "live_ltp": ltp,
                "last_historical_bar": last_index.isoformat(),
            }
            for horizon, raw in prediction.get("predictions", {}).items():
                pred = dict(raw)
                _apply_signal(pred, round_trip_cost_bps, min_edge_bps, buy_probability, sell_probability)
                record[f"h{horizon}_signal"] = pred.get("signal")
                record[f"h{horizon}_expected_return_pct"] = pred.get("expected_return_pct")
                record[f"h{horizon}_probability_up_pct"] = pred.get("probability_up_pct")
            pd.DataFrame([record]).to_csv(tick_file, mode="a", header=first_tick, index=False)
            first_tick = False
            tick_count += 1
            summary = ", ".join(
                f"{k.replace('_signal', '')}:{v}" for k, v in record.items() if k.endswith("_signal")
            )
            print(f"{symbol:15s} LTP {ltp:10.2f} | {summary}")
        except Exception as exc:
            print(f"Could not score live tick for {symbol}: {exc}")

    if not instrument_keys:
        raise ValueError("No instruments are available for live scanning.")
    print(
        f"\nLive scoring is using the latest broker tick against the last historical candle. "
        f"Tick output: {tick_file}\nPress Ctrl+C to stop.\n"
    )
    provider.poll_live_quotes(
        list(instrument_keys.values()),
        on_tick=on_tick,
        interval_seconds=poll_interval_seconds,
        duration_seconds=duration_seconds,
    )
