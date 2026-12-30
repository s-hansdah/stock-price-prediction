# AI Stock Forecasting

A Python research project for forecasting NSE OHLCV data. It uses historical Open, High, Low, Close and Volume data to train separate models for each forecast horizon.

The project estimates:

- Future return
- Indicative future price
- Probability of an upward move
- Simple BUY, SELL/EXIT or HOLD research signals
- ATR-based stop and target reference levels

Predictions are uncertain. This system does not place orders or execute trades. Backtesting and paper trading should be completed before considering live use.

## Implemented features

- CSV ingestion with timestamps, OHLCV fields and optional numeric external features
- Technical indicators and derived price/volume features
- Two separate training modes:
  - `ensemble`: XGBoost + LightGBM models
  - `lstm_gru`: combined LSTM + GRU recurrent models
- Separate return-regression and UP/DOWN classification forecasts
- Chronological holdout evaluation
- Multi-stock scanning with saved models
- Upstox historical candles and read-only LTP quote integration
- CSV and JSON scan reports

## Forecast horizons

Horizon values represent numbers of bars, not calendar periods.

| Input timeframe | Example horizons | Forecast period |
|---|---:|---|
| 1-minute bars | 1, 5, 15 | 1, 5 and 15 minutes ahead |
| 5-minute bars | 1, 3, 6 | 5, 15 and 30 minutes ahead |
| 15-minute bars | 1, 2, 4 | 15, 30 and 60 minutes ahead |
| Daily bars | 5, 10, 15, 30 | 5, 10, 15 and 30 trading sessions ahead |

A 5-minute dataset cannot produce a genuine 1-minute forecast. Use 1-minute bars for 1-, 5- and 15-minute predictions.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Configure Upstox market data

This project uses Upstox as the initial broker/data-provider adapter.

1. Create an API app in the [Upstox developer console](https://account.upstox.com/developer/apps).
2. Generate an OAuth access token using Upstox's supported login flow.
3. Create`.env` and put the token in `UPSTOX_ACCESS_TOKEN`.
4. Keep `.env` private. Do not share the access token.

Example `.env`:

```dotenv
UPSTOX_ACCESS_TOKEN=your_access_token
```

Official references:

- [Upstox API documentation](https://upstox.com/developer/api-documentation)
- [Upstox instrument master files](https://upstox.com/developer/api-documentation/instruments/)
- [Historical Candle Data V3](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/)
- [LTP Quotes V3](https://upstox.com/developer/api-documentation/ltp-v3/)
- [Market Data Feed V3 WebSocket](https://upstox.com/developer/api-documentation/v3/get-market-data-feed/)
- [NSE real-time data products and licensing information](https://www.nseindia.com/market-data/real-time-data-subscription)

Real-time quote entitlements, instrument limits, account/API limits and data-use rights are determined by Upstox and applicable exchange/vendor terms. For direct NSE data, use NSE's licensed feed arrangements rather than scraping public pages.

## Multi-stock scanning

Create `watchlist_config.csv` with a `symbol` column containing NSE symbols.

Train or reuse the ensemble models:

```powershell
python -m src.cli scan --watchlist watchlist_config.csv --exchange NSE --timeframe 1d --model ensemble
```

Train or reuse the combined LSTM + GRU models:

```powershell
python -m src.cli scan --watchlist watchlist_config.csv --exchange NSE --timeframe 1d --model lstm_gru
```

To retrain a model:

```powershell
python -m src.cli scan --symbols BEL --exchange NSE --timeframe 1d --model lstm_gru --horizons 5 10 15 30 --retrain
```

Reports are saved separately by model, for example:

- `artifacts/scan/NSE_1d_ensemble_report.csv`
- `artifacts/scan/NSE_1d_ensemble_metrics.json`
- `artifacts/scan/NSE_1d_lstm_gru_report.csv`
- `artifacts/scan/NSE_1d_lstm_gru_metrics.json`

The first scan for a symbol and model can take longer because it trains the model. Later scans reuse saved models. Use `--retrain` to rebuild them.

## Real-time market quotes and live scoring

Append `--live` to a scan to poll Upstox LTP Quotes V3 after historical models have been loaded/trained. Each request batches up to 500 instruments; the default polling interval is five seconds:

```bash
python -m src.cli scan --watchlist watchlist_config.csv --exchange NSE --timeframe 1m --live
```

To stop live polling, press `Ctrl+C`. 
To run it for 300 seconds:

```bash
python -m src.cli scan --symbols symbol_name_1 symbol_name_2 --exchange NSE --timeframe 1m --live --duration-seconds 300
```

Live quote-based scores are appended to `artifacts/scan/live_scan_ticks.csv`. The code uses HTTPS LTP snapshot requests with certificate verification enabled. These are live quote snapshots, not a tick-by-tick multicast feed. The initial implementation overlays the latest LTP on the last fetched candle; it does **not** yet build a complete tick-aggregated OHLCV bar stream. 
Treat live scores as prototype indicators, not execution-ready intraday signals. Production intraday use should add exchange-session-aware 1-minute bar aggregation, tick-gap detection, stale-data guards and an exchange/broker feed suitable for the required latency.

## Data-window limits and scanning scope

Upstox Historical Candle Data V3 documents a maximum one-month request window for minute intervals from 1 to 15 minutes. This starter requests up to 28 calendar days for intraday bars. Daily candles are requested over a maximum ten-year window. If you require longer intraday history, archive candles locally each trading day or use a vendor/product that explicitly provides the history you need.

This scanner processes only the symbols in your watchlist, up to `--max-symbols`. It does not automatically train on every listed NSE instrument. Universe selection, liquidity filters, price-band handling, corporate-action adjustments and survivorship-bias control should be added before treating results as a market-wide ranking.

## CSV-based training and prediction

CSV must contain these columns (case-insensitive):

```text
timestamp,open,high,low,close,volume
```

Example:

```csv
timestamp,open,high,low,close,volume,nifty_return,news_sentiment
2026-11-02 09:15:00,100.0,100.8,99.7,100.5,15000,0.001,0.2
```

Use actual historical data from a broker or licensed market-data vendor. Keep timestamps consistent, sort by time, and do not mix adjusted and unadjusted prices. Extra numeric columns can be added if they are aligned to the same bar timestamp and were genuinely available at that time. Examples include `nifty_return`, `banknifty_return`, `news_sentiment`, `oi_change`, and `delivery_pct`.

Do not forward-fill future announcements or use end-of-day values in intraday rows before those values were known. This would cause look-ahead leakage.

### Synthetic smoke test

The demo generator creates artificial prices only to verify that the code runs. They are not real market observations.

```bash
python make_demo_data.py --timeframe 1m --rows 3000 --output data/demo_1m.csv
python -m src.cli train --csv data/demo_1m.csv --symbol DEMO --timeframe 1m --horizons 1 5 15 --out artifacts/demo_1m
```

For daily data:

```bash
python make_demo_data.py --timeframe 1d --rows 1200 --output data/demo_1d.csv
python -m src.cli train --csv data/demo_1d.csv --symbol DEMO --timeframe 1d --horizons 5 10 15 30 --out artifacts/demo_1d
```

### Train on real CSV data

```bash
python -m src.cli train --csv data/RELIANCE_1d.csv --symbol RELIANCE --timeframe 1d --horizons 5 10 15 30 --out artifacts/RELIANCE_1d
```

Apply saved models to newer bars:

```bash
python -m src.cli predict --csv data/RELIANCE_1d_latest.csv --models artifacts/RELIANCE_1d/models.joblib
```

## Evaluation and safety limitations

- Chronological holdout evaluation with a horizon-sized purge gap is implemented, but a full rolling walk-forward backtester is not yet included.
- Compare the ensemble with a no-change price forecast and a simple momentum baseline.
- Evaluate by stock, year, volatility regime and time of day; include brokerage, STT, exchange charges, GST, stamp duty, slippage and liquidity constraints.
- The probability output is a model estimate, not a calibrated guarantee.
- `SELL/EXIT` means reduce or close an existing long position. The code does not model short selling.
- ATR stop/target references are illustrative. They do not include gap risk, circuit limits, market impact or order execution logic.
- The live quote integration is read-only; this project does not place orders.
- LSTM/GRU, TFT, FinBERT, GARCH, options-chain ingestion and PPO reinforcement learning are not included in this starter. Add them only after the baseline beats simple benchmarks in strict walk-forward testing.
- Do not enable automated order placement until independent validation, risk limits, kill switches and extensive paper trading are complete.
