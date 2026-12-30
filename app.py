from pathlib import Path
import re
import subprocess
import sys

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "data" / "streamlit_uploads"
ARTIFACT_DIR = ROOT / "artifacts" / "streamlit"


def save_upload(upload, name: str) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / name
    path.write_bytes(upload.getvalue())
    return path


def run_cli(args: list[str]) -> None:
    command = [sys.executable, "-m", "src.cli", *args]
    with st.spinner("Running project CLI..."):
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=7200,
                check=False,
            )
        except subprocess.TimeoutExpired:
            st.error("The command exceeded the two-hour timeout.")
            return

    if result.stdout:
        st.code(result.stdout)
    if result.stderr:
        st.code(result.stderr, language="text")
    if result.returncode:
        st.error(f"CLI exited with code {result.returncode}.")
    else:
        st.success("Completed successfully.")


def show_csv(path: Path) -> None:
    if path.exists():
        st.subheader(path.name)
        try:
            st.dataframe(pd.read_csv(path), use_container_width=True)
            st.download_button(
                "Download report",
                data=path.read_bytes(),
                file_name=path.name,
                mime="text/csv",
                key=f"download_{path.name}",
            )
        except Exception as exc:
            st.warning(f"Could not display report: {exc}")


st.set_page_config(page_title="AI Stock Forecasting", page_icon="📈", layout="wide")
st.title("AI Stock Forecasting")
st.caption("Research forecasts only — not financial advice or trading instructions.")

train_tab, predict_tab, scan_tab = st.tabs(["Train", "Predict", "Scan"])

with train_tab:
    st.subheader("Train models from CSV")
    upload = st.file_uploader("OHLCV CSV", type="csv", key="train_csv")
    with st.form("train_form"):
        symbol = st.text_input("Symbol", value="RELIANCE").strip().upper()
        timeframe = st.selectbox("Timeframe", ["1m", "5m", "15m", "1d"], index=3)
        model = st.selectbox("Model", ["ensemble", "lstm_gru"])
        horizons = st.text_input("Forecast horizons (bars)", value="5 10 15 30")
        train_clicked = st.form_submit_button("Train")

    if train_clicked:
        if not upload or not symbol:
            st.error("Upload a CSV and enter a symbol.")
        else:
            try:
                data = pd.read_csv(upload)
                required = {"timestamp", "open", "high", "low", "close", "volume"}
                columns = {str(column).strip().lower() for column in data.columns}
                if not required.issubset(columns):
                    st.error("CSV must include timestamp, open, high, low, close and volume columns.")
                else:
                    parsed_horizons = [int(value) for value in horizons.split()]
                    if not parsed_horizons or any(value <= 0 for value in parsed_horizons):
                        raise ValueError("Horizons must be positive integers.")
                    filename = f"{re.sub(r'[^A-Za-z0-9_-]', '_', symbol)}_{timeframe}.csv"
                    csv_path = save_upload(upload, filename)
                    out_dir = ARTIFACT_DIR / f"{symbol}_{timeframe}_{model}"
                    run_cli([
                        "train", "--csv", str(csv_path), "--symbol", symbol,
                        "--timeframe", timeframe, "--model", model,
                        "--horizons", *map(str, parsed_horizons), "--out", str(out_dir),
                    ])
            except ValueError as exc:
                st.error(f"Check the horizon values: {exc}")
            except Exception as exc:
                st.error(f"Could not read the CSV: {exc}")

with predict_tab:
    st.subheader("Predict from newer bars")
    predict_upload = st.file_uploader("Latest-bars CSV", type="csv", key="predict_csv")
    model_path = st.text_input(
        "Saved model path",
        value="artifacts/RELIANCE_1d/models.joblib",
    )
    if st.button("Run prediction"):
        if not predict_upload:
            st.error("Upload a CSV to predict.")
        elif not (ROOT / model_path).exists():
            st.error(f"Model file not found: {model_path}")
        else:
            csv_path = save_upload(predict_upload, "prediction_input.csv")
            run_cli(["predict", "--csv", str(csv_path), "--models", model_path])

with scan_tab:
    st.subheader("Scan symbols")
    with st.form("scan_form"):
        symbols_text = st.text_input("NSE symbols, separated by spaces or commas", value="BEL")
        exchange = st.text_input("Exchange", value="NSE").strip().upper()
        scan_timeframe = st.selectbox(
            "Scan timeframe", ["1m", "5m", "15m", "1d"], index=3
        )
        scan_model = st.selectbox("Scan model", ["ensemble", "lstm_gru"], key="scan_model")
        scan_horizons = st.text_input("Horizons (bars)", value="5 10 15 30", key="scan_horizons")
        retrain = st.checkbox("Retrain saved models")
        scan_clicked = st.form_submit_button("Run scan")

    if scan_clicked:
        symbols = [item for item in re.split(r"[\s,]+", symbols_text.strip()) if item]
        if not symbols:
            st.error("Enter at least one symbol.")
        else:
            try:
                parsed_horizons = [int(value) for value in scan_horizons.split()]
                args = [
                    "scan", "--symbols", *[item.upper() for item in symbols],
                    "--exchange", exchange, "--timeframe", scan_timeframe,
                    "--model", scan_model, "--horizons", *map(str, parsed_horizons),
                ]
                if retrain:
                    args.append("--retrain")
                run_cli(args)

                report = ROOT / "artifacts" / "scan" / (
                    f"{exchange}_{scan_timeframe}_{scan_model}_report.csv"
                )
                show_csv(report)
            except ValueError as exc:
                st.error(f"Check the horizon values: {exc}")

st.divider()
st.caption("Forecasts are uncertain. Validate with walk-forward testing and paper trading.")