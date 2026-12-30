from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from .data import load_ohlcv_csv, validate_horizons
from .market_data import UpstoxMarketData
from .modeling import predict_from_saved_models, run_forecast
from .scanner import read_symbols, run_market_scan, start_live_scan
from .recurrent_models import RecurrentConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Research-grade NSE/BSE multi-horizon stock forecasting starter."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train, evaluate and forecast from a CSV file.")
    train.add_argument("--csv", required=True, help="OHLCV CSV path")
    train.add_argument("--symbol", required=True, help="Ticker, e.g. RELIANCE or TCS")
    train.add_argument("--timeframe", required=True, choices=["1m", "5m", "15m", "1d"],
                       help="Bar timeframe represented by the CSV")
    train.add_argument("--horizons", nargs="+", type=int, required=True,
                       help="Forecast horizons measured in bars, e.g. 1 5 15")
    train.add_argument(
        "--model",
        choices=["ensemble", "lstm_gru"],
        default="ensemble",
    )
    train.add_argument("--out", default="artifacts", help="Output directory")
    train.add_argument("--round-trip-cost-bps", type=float, default=20.0,
                       help="Estimated all-in round-trip cost in basis points")
    train.add_argument("--min-edge-bps", type=float, default=10.0,
                       help="Additional expected-return buffer above costs")

    predict = sub.add_parser("predict", help="Apply saved models to a newer CSV file.")
    predict.add_argument("--csv", required=True)
    predict.add_argument("--models", required=True, help="Path to models.joblib")

    scan = sub.add_parser(
        "scan",
        help="Automatically scan a symbol watchlist using Upstox candles; optionally score live ticks.",
    )
    scan.add_argument("--exchange", default="NSE")
    scan.add_argument("--watchlist", default="watchlist_config.csv",
                      help="CSV with a symbol/trading_symbol/ticker column")
    scan.add_argument("--symbols", nargs="+", default=None,
                      help="Explicit symbols; overrides --watchlist")
    scan.add_argument("--timeframe", choices=["1m", "5m", "15m", "1d"], default="1d")
    scan.add_argument(
        "--model",
        choices=["ensemble", "lstm_gru"],
        default="ensemble",
    )
    scan.add_argument("--horizons", nargs="+", type=int, default=None,
                      help="Horizons in bars; defaults to 1/5/15m or 5/10/15/30 daily")
    scan.add_argument("--max-symbols", type=int, default=25,
                      help="Safety cap on number of symbols scanned per run")
    scan.add_argument("--output-dir", default="artifacts/scan")
    scan.add_argument("--retrain", action="store_true",
                      help="Retrain even if a saved model exists for a symbol/timeframe")
    scan.add_argument("--live", action="store_true",
                      help="After scanning, poll Upstox live LTP quotes and rescore models")
    scan.add_argument("--round-trip-cost-bps", type=float, default=20.0)
    scan.add_argument("--min-edge-bps", type=float, default=10.0)
    scan.add_argument("--buy-probability", type=float, default=0.60)
    scan.add_argument("--sell-probability", type=float, default=0.40)
    scan.add_argument("--poll-seconds", type=float, default=5.0,
                      help="Live LTP snapshot polling interval (minimum 1 second)")
    scan.add_argument("--duration-seconds", type=int, default=None,
                      help="Optional live-quote polling duration; defaults to Ctrl+C to stop")

    return parser


def main() -> None:
    load_dotenv()
    args = build_parser().parse_args()

    if args.command in {"train", "predict"}:
        df = load_ohlcv_csv(args.csv)
        if args.command == "train":
            horizons = validate_horizons(args.horizons)
            result = run_forecast(
                df=df,
                horizons=horizons,
                output_dir=args.out,
                symbol=args.symbol,
                timeframe=args.timeframe,
                round_trip_cost_bps=args.round_trip_cost_bps,
                min_edge_bps=args.min_edge_bps,
                model=args.model,
            )
        else:
            result = predict_from_saved_models(df, args.models)
        print(json.dumps(result, indent=2, default=str))
        return

    if args.command == "scan":
        symbols = read_symbols(args.symbols, args.watchlist if not args.symbols else None)
        provider = UpstoxMarketData()
        results, frames, model_paths, instrument_keys = run_market_scan(
            provider=provider,
            symbols=symbols,
            exchange=args.exchange,
            timeframe=args.timeframe,
            model=args.model,
            horizons=validate_horizons(args.horizons) if args.horizons else None,
            output_dir=args.output_dir,
            max_symbols=args.max_symbols,
            retrain=args.retrain,
            round_trip_cost_bps=args.round_trip_cost_bps,
            min_edge_bps=args.min_edge_bps,
            buy_probability=args.buy_probability,
            sell_probability=args.sell_probability,
        )
        if args.live and instrument_keys:
            start_live_scan(
                provider=provider,
                frames=frames,
                model_paths=model_paths,
                instrument_keys=instrument_keys,
                output_dir=args.output_dir,
                round_trip_cost_bps=args.round_trip_cost_bps,
                min_edge_bps=args.min_edge_bps,
                buy_probability=args.buy_probability,
                sell_probability=args.sell_probability,
                duration_seconds=args.duration_seconds,
                poll_interval_seconds=args.poll_seconds,
            )
        elif args.live:
            print("No symbols were scanned successfully; live quote polling was not started.")
        return


if __name__ == "__main__":
    main()
