from __future__ import annotations

import gzip
import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import requests

IST = ZoneInfo("Asia/Kolkata")
UPSTOX_API = "https://api.upstox.com"
INSTRUMENT_URLS = {
    "NSE": "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz",
    #"BSE": "https://assets.upstox.com/market-quote/instruments/exchange/BSE.json.gz",
}


@dataclass(frozen=True)
class Instrument:
    exchange: str
    symbol: str
    instrument_key: str
    name: str = ""


class UpstoxMarketData:
    """Upstox adapter for historical candles and live LTP quote snapshots.

    The access token is read from UPSTOX_ACCESS_TOKEN. No order endpoints are used.
    """

    def __init__(self, access_token: str | None = None, cache_dir: str | Path = "data/instruments"):
        self.access_token = (access_token or os.getenv("UPSTOX_ACCESS_TOKEN", "")).strip()
        if not self.access_token:
            raise ValueError(
                "Missing UPSTOX_ACCESS_TOKEN. Create an Upstox API app and set the token "
                "in your local .env file or environment. Do not share it in chat."
            )
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.access_token}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            }
        )
        self._instrument_cache: dict[str, dict[str, Instrument]] = {}

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        response = self.session.get(url, params=params, timeout=30)
        if response.status_code == 401:
            raise RuntimeError("Upstox returned 401: access token is invalid or expired.")
        if response.status_code == 429:
            raise RuntimeError("Upstox rate limit reached (HTTP 429). Slow down the scanner.")
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected Upstox response type from {url}")
        if payload.get("status") == "error":
            raise RuntimeError(f"Upstox API error: {payload}")
        return payload

    def get_instruments(self, exchange: str = "NSE", refresh: bool = False) -> dict[str, Instrument]:
        exchange = exchange.upper()
        if exchange not in INSTRUMENT_URLS:
            raise ValueError("exchange must be NSE or BSE")
        if exchange in self._instrument_cache and not refresh:
            return self._instrument_cache[exchange]

        cache_path = self.cache_dir / f"{exchange}.json"
        records: Any = None
        # The BOD instrument master is refreshed by Upstox daily. Refresh the local copy
        # on demand, but allow an existing cache as a fallback if the vendor is offline.
        try:
            response = requests.get(INSTRUMENT_URLS[exchange], timeout=45)
            response.raise_for_status()
            raw = response.content
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
            records = json.loads(raw.decode("utf-8"))
            cache_path.write_text(json.dumps(records), encoding="utf-8")
        except Exception:
            if not cache_path.exists():
                raise
            records = json.loads(cache_path.read_text(encoding="utf-8"))

        if isinstance(records, dict):
            # Some instrument file versions wrap arrays inside a data/instruments key.
            records = records.get("data", records.get("instruments", []))
        if not isinstance(records, list):
            raise RuntimeError("Could not parse Upstox instrument master JSON.")

        segment = f"{exchange}_EQ"
        output: dict[str, Instrument] = {}
        for row in records:
            if not isinstance(row, dict):
                continue
            row_segment = str(row.get("segment", "")).strip().upper()
            row_exchange = str(row.get("exchange", "")).strip().upper()
            instrument_type = str(row.get("instrument_type", "")).strip().upper()

            if row_segment != segment and row_exchange != exchange:
                continue
            if instrument_type not in {"EQ", "EQUITY"}:
                continue
            symbol = str(row.get("trading_symbol", "")).strip().upper()
            key = str(row.get("instrument_key", "")).strip()
            if symbol and key:
                output[symbol] = Instrument(
                    exchange=exchange,
                    symbol=symbol,
                    instrument_key=key,
                    name=str(row.get("name", "")),
                )
        if not output:
            raise RuntimeError(f"No {exchange} equity instruments found in the Upstox master.")
        self._instrument_cache[exchange] = output
        return output

    def resolve_symbols(self, symbols: Iterable[str], exchange: str = "NSE") -> list[Instrument]:
        master = self.get_instruments(exchange)
        resolved: list[Instrument] = []
        missing: list[str] = []
        for raw in symbols:
            symbol = str(raw).strip().upper()
            if not symbol:
                continue
            instrument = master.get(symbol)
            if instrument is None:
                missing.append(symbol)
            else:
                resolved.append(instrument)
        if missing:
            raise ValueError(
                f"Symbols not found as {exchange} cash-equity instruments in the current Upstox "
                f"master: {', '.join(missing)}. Check spelling/listing or remove them from watchlist."
            )
        return resolved

    @staticmethod
    def _date_range(timeframe: str, lookback_days: int | None = None) -> tuple[date, date]:
        today = datetime.now(IST).date()
        if timeframe == "1d":
            days = lookback_days or 3650
        elif timeframe in {"1m", "5m", "15m"}:
            # Upstox V3 documents a maximum one-month request window for 1–15 minute candles.
            days = min(lookback_days or 28, 28)
        else:
            raise ValueError("timeframe must be 1m, 5m, 15m or 1d")
        return today - timedelta(days=days), today

    def fetch_candles(
        self,
        instrument_key: str,
        timeframe: str,
        lookback_days: int | None = None,
    ) -> pd.DataFrame:
        start, end = self._date_range(timeframe, lookback_days)
        if timeframe == "1d":
            unit, interval = "days", "1"
        else:
            unit, interval = "minutes", timeframe[:-1]

        encoded_key = quote(instrument_key, safe="")
        url = (
            f"{UPSTOX_API}/v3/historical-candle/{encoded_key}/"
            f"{unit}/{interval}/{end.isoformat()}/{start.isoformat()}"
        )
        payload = self._get_json(url)
        candles = payload.get("data", {}).get("candles", [])
        if not candles:
            raise ValueError(f"No {timeframe} candle history returned for {instrument_key}.")

        frame = pd.DataFrame(
            [row[:6] for row in candles if isinstance(row, (list, tuple)) and len(row) >= 6],
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        for col in ("open", "high", "low", "close", "volume"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame = frame.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
        frame = frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        frame = frame.set_index("timestamp")[["open", "high", "low", "close", "volume"]]
        frame.index.name = "timestamp"
        if len(frame) < 150:
            raise ValueError(
                f"Only {len(frame)} candles received for {instrument_key}; at least 150 usable bars are required."
            )
        return frame

    def poll_live_quotes(
        self,
        instrument_keys: list[str],
        on_tick: Callable[[str, dict[str, Any]], None],
        interval_seconds: float = 5.0,
        duration_seconds: int | None = None,
    ) -> None:
        """Poll Upstox LTP Quotes V3 and send each latest quote to on_tick.

        This uses HTTPS requests (certificate verification remains enabled) and
        batches up to 500 instrument keys per API call. Quotes are live snapshots,
        not a tick-by-tick exchange multicast feed.
        """
        if not instrument_keys:
            raise ValueError("At least one instrument key is required for live quotes.")
        if interval_seconds < 1.0:
            raise ValueError("interval_seconds must be at least 1 second.")

        chunks = [instrument_keys[i:i + 500] for i in range(0, len(instrument_keys), 500)]
        end_at = time.monotonic() + duration_seconds if duration_seconds else None
        print(
            f"Polling live LTP snapshots for {len(instrument_keys)} instruments "
            f"every {interval_seconds:g} seconds. Press Ctrl+C to stop."
        )
        while True:
            cycle_start = time.monotonic()
            for chunk in chunks:
                url = f"{UPSTOX_API}/v3/market-quote/ltp"
                payload = self._get_json(url, params={"instrument_key": ",".join(chunk)})
                data = payload.get("data", {})
                if not isinstance(data, dict):
                    continue
                for quote_row in data.values():
                    if not isinstance(quote_row, dict):
                        continue
                    instrument_key = str(
                        quote_row.get("instrument_key")
                        or quote_row.get("instrument_token")
                        or ""
                    ).strip()
                    if not instrument_key:
                        continue
                    try:
                        ltp = float(quote_row["last_price"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    tick = {
                        "ltp": ltp,
                        "ltq": quote_row.get("ltq"),
                        "volume": quote_row.get("volume"),
                        "close_price": quote_row.get("cp"),
                        "received_at": datetime.now(IST).isoformat(),
                    }
                    on_tick(instrument_key, tick)

            if end_at is not None and time.monotonic() >= end_at:
                break
            elapsed = time.monotonic() - cycle_start
            wait_for = max(0.0, interval_seconds - elapsed)
            if end_at is not None:
                wait_for = min(wait_for, max(0.0, end_at - time.monotonic()))
            if wait_for:
                time.sleep(wait_for)
