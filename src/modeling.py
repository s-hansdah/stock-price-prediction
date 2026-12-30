from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import joblib
import json
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn import metrics
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .features import build_features
from .recurrent_models import (
    RecurrentConfig,
    RecurrentEnsemble,
    make_sequences,
)


def _regression_ensemble(random_state: int = 42) -> VotingRegressor:
    xgboost = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                min_child_weight=3,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=-1,
            )),
        ]
    )
    lightgbm = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=-1,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=random_state,
                n_jobs=-1,
                verbosity=-1,
            )),
        ]
    )
    return VotingRegressor(
        [
            ("xgboost", xgboost),
            ("lightgbm", lightgbm),
        ]
    )


def _classification_ensemble(random_state: int = 42) -> VotingClassifier:
    xgboost = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                min_child_weight=3,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            )),
        ]
    )
    lightgbm = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=-1,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight="balanced",
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=random_state,
                n_jobs=-1,
                verbosity=-1,
            )),
        ]
    )
    return VotingClassifier(
        [
            ("xgboost", xgboost),
            ("lightgbm", lightgbm),
        ],
        voting="soft",
    )


def _metrics(y_return: pd.Series, y_direction: pd.Series,
             predicted_return: np.ndarray, predicted_direction: np.ndarray) -> dict[str, float]:
    return {
        "return_mae": float(mean_absolute_error(y_return, predicted_return)),
        "return_rmse": float(np.sqrt(mean_squared_error(y_return, predicted_return))),
        "regression_directional_accuracy": float(
            accuracy_score(y_direction, (predicted_return > 0).astype(int))
        ),
        "classifier_accuracy": float(accuracy_score(y_direction, predicted_direction)),
        "classifier_precision_up": float(
            precision_score(y_direction, predicted_direction, zero_division=0)
        ),
        "classifier_recall_up": float(
            recall_score(y_direction, predicted_direction, zero_division=0)
        ),
    }


def run_forecast(
    df: pd.DataFrame,
    horizons: list[int],
    output_dir: str | Path,
    symbol: str,
    timeframe: str,
    round_trip_cost_bps: float = 20.0,
    min_edge_bps: float = 10.0,
    buy_probability: float = 0.60,
    sell_probability: float = 0.40,
    test_fraction: float = 0.20,
    min_train_rows: int = 120,
    model: str = "ensemble",
) -> dict[str, Any]:
    """Train one regressor/classifier ensemble per horizon, evaluate and predict."""
    if model not in {"ensemble", "lstm_gru"}:
        raise ValueError("model must be 'ensemble' or 'lstm_gru'")
    if not 0.1 <= test_fraction <= 0.4:
        raise ValueError("test_fraction must be between 0.10 and 0.40.")
    if not 0.5 < buy_probability < 1 or not 0 < sell_probability < 0.5:
        raise ValueError("Use buy_probability > 0.5 and sell_probability < 0.5.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    features = build_features(df).replace([np.inf, -np.inf], np.nan)
    if features.empty or len(features.columns) < 3:
        raise ValueError("Not enough usable numeric features were generated.")

    close = df["close"].astype(float)
    latest_close = float(close.iloc[-1])
    latest_timestamp = df.index[-1].isoformat()
    atr_value = float(features["atr_14"].iloc[-1]) if "atr_14" in features else float("nan")

    all_models: dict[int, dict[str, Any]] = {}
    predictions: dict[str, Any] = {}
    evaluations: dict[str, Any] = {}

    for horizon in horizons:
        future_return = close.shift(-horizon) / close - 1.0
        direction = (future_return > 0).astype(int)

        valid = (
            future_return.notna()
            & np.isfinite(future_return)
            & features.notna().all(axis=1)
        )
        x_all = features.loc[valid].copy()
        y_return = future_return.loc[valid].astype(float)
        y_direction = direction.loc[valid].astype(int)

        n = len(x_all)
        split = int(n * (1.0 - test_fraction))
        # Purge the final `horizon` training rows so their labels cannot reach into
        # the out-of-sample test period.
        train_end = split - horizon
        if train_end < min_train_rows or (n - split) < 25:
            raise ValueError(
                f"Not enough rows for horizon={horizon}. Need at least {min_train_rows + horizon} "
                "training observations plus 25 test observations; use more historical data."
            )

        x_train = x_all.iloc[:train_end]
        y_train_return = y_return.iloc[:train_end]
        y_train_direction = y_direction.iloc[:train_end]
        x_test = x_all.iloc[split:]
        y_test_return = y_return.iloc[split:]
        y_test_direction = y_direction.iloc[split:]

        if y_train_direction.nunique() < 2:
            raise ValueError(
                f"Training labels for horizon={horizon} contain only one direction class. "
                "Use more data or a different period."
            )

        if model == "ensemble":
            eval_regressor = _regression_ensemble()
            eval_classifier = _classification_ensemble()
            eval_regressor.fit(x_train, y_train_return)
            eval_classifier.fit(x_train, y_train_direction)

            test_return_pred = eval_regressor.predict(x_test)
            test_direction_pred = eval_classifier.predict(x_test)
            probability_up_test = np.array([
                probability[1]
                for probability in eval_classifier.predict_proba(x_test)
            ])

            final_regressor = _regression_ensemble()
            final_classifier = _classification_ensemble()
            final_regressor.fit(x_all, y_return)
            final_classifier.fit(x_all, y_direction)

            latest_x = features.iloc[[-1]][x_all.columns]
            expected_return = float(final_regressor.predict(latest_x)[0])

            class_values = list(final_classifier.classes_)
            probability_up = float(
                final_classifier.predict_proba(latest_x)[0][class_values.index(1)]
            )
        else:
            recurrent_dir = output_path / "recurrent" / f"horizon_{horizon}"
            recurrent_dir.mkdir(parents=True, exist_ok=True)

            lookback = 30
            scaler = StandardScaler()
            x_train_array = x_train.to_numpy(dtype=np.float32)
            scaler.fit(x_train_array)
            x_train_scaled = scaler.transform(x_train_array)

            scaled_all = scaler.transform(x_all)
            x_all_sequences, y_sequence_return = make_sequences(
                scaled_all,
                y_return.to_numpy(),
                lookback,
            )
            _, y_sequence_direction = make_sequences(
                scaled_all,
                y_direction.to_numpy(),
                lookback,
            )

            sequence_positions = np.arange(lookback, len(x_all))
            train_mask = sequence_positions < train_end
            test_mask = sequence_positions >= split

            if train_mask.sum() < min_train_rows or test_mask.sum() < 25:
                raise ValueError(
                    f"Not enough recurrent sequences for horizon={horizon}"
                )

            eval_regressor = RecurrentEnsemble(
                x_all_sequences.shape[2],
                "regression",
                RecurrentConfig(lookback=lookback),
            )
            eval_classifier = RecurrentEnsemble(
                x_all_sequences.shape[2],
                "classification",
                RecurrentConfig(lookback=lookback),
            )

            eval_regressor.fit(
                x_all_sequences[train_mask],
                y_sequence_return[train_mask],
                x_all_sequences[test_mask],
                y_sequence_return[test_mask],
            )
            eval_classifier.fit(
                x_all_sequences[train_mask],
                y_sequence_direction[train_mask],
                x_all_sequences[test_mask],
                y_sequence_direction[test_mask],
            )

            test_return_pred = eval_regressor.predict(
                x_all_sequences[test_mask]
            )
            probability_up_test = eval_classifier.predict(
                x_all_sequences[test_mask]
            )
            test_direction_pred = (probability_up_test >= 0.5).astype(int)

            final_regressor = RecurrentEnsemble(
                x_all_sequences.shape[2],
                "regression",
                RecurrentConfig(lookback=lookback),
            )
            final_classifier = RecurrentEnsemble(
                x_all_sequences.shape[2],
                "classification",
                RecurrentConfig(lookback=lookback),
            )

            final_split = int(len(x_all_sequences) * 0.8)
            final_regressor.fit(
                x_all_sequences[:final_split],
                y_sequence_return[:final_split],
                x_all_sequences[final_split:],
                y_sequence_return[final_split:],
            )
            final_classifier.fit(
                x_all_sequences[:final_split],
                y_sequence_direction[:final_split],
                x_all_sequences[final_split:],
                y_sequence_direction[final_split:],
            )

            final_regressor.save(
                recurrent_dir / "regressor",
                scaler=scaler,
                feature_names=list(x_all.columns),
                horizon=horizon,
            )
            final_classifier.save(
                recurrent_dir / "classifier",
                scaler=scaler,
                feature_names=list(x_all.columns),
                horizon=horizon,
            )

            latest_features = features.iloc[-lookback:][x_all.columns]
            if len(latest_features) < lookback or latest_features.isna().any().any():
                raise ValueError(
                    f"Latest {lookback} feature rows contain missing values."
                )
            latest_x = _recurrent_latest_sequence(
                latest_features.to_numpy(dtype=float),
                scaler,
                lookback,
            )
            expected_return = float(final_regressor.predict(latest_x)[0])
            probability_up = float(final_classifier.predict(latest_x)[0])

        forecast_price = latest_close * (1.0 + expected_return)
        edge_threshold = (round_trip_cost_bps + min_edge_bps) / 10000.0

        if expected_return > edge_threshold and probability_up >= buy_probability:
            action = "BUY"
        elif expected_return < -edge_threshold and probability_up <= sell_probability:
            # For cash-equity delivery this means exit/reduce an existing long, not
            # an instruction to open a short position.
            action = "SELL/EXIT"
        else:
            action = "HOLD"

        stop_loss = target = None
        if action == "BUY" and np.isfinite(atr_value):
            stop_loss = max(0.01, latest_close - 1.5 * atr_value)
            target = latest_close + 3.0 * atr_value

        horizon_key = str(horizon)
        predictions[horizon_key] = {
            "horizon_bars": int(horizon),
            "predicted_price": round(forecast_price, 4),
            "expected_return_pct": round(expected_return * 100, 4),
            "direction": "UP" if probability_up >= 0.5 else "DOWN",
            "probability_up_pct": round(probability_up * 100, 2),
            "signal": action,
            "stop_loss_reference": round(stop_loss, 4) if stop_loss is not None else None,
            "target_reference": round(target, 4) if target is not None else None,
        }
        evaluations[horizon_key] = _metrics(
            y_test_return,
            y_test_direction,
            test_return_pred,
            test_direction_pred,
        )

        if model == "ensemble":
            all_models[horizon] = {
                "model_type": "ensemble",
                "regressor": final_regressor,
                "classifier": final_classifier,
                "feature_columns": list(x_all.columns),
                "metrics": evaluations[horizon_key],
            }
        else:
            all_models[horizon] = {
                "model_type": "lstm_gru",
                "recurrent_directory": str(recurrent_dir),
                "lookback": lookback,
                "feature_columns": list(x_all.columns),
                "metrics": evaluations[horizon_key],
            }

    model_payload = {
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "model_type": model,
        "models": all_models,
    }

    result = {
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "last_bar_timestamp": latest_timestamp,
        "latest_close": latest_close,
        "round_trip_cost_bps": round_trip_cost_bps,
        "min_edge_bps": min_edge_bps,
        "predictions": predictions,
        "evaluations": evaluations,
    }

    def _strip_module_objects(value, path="payload"):
        if isinstance(value, types.ModuleType):
            raise TypeError(f"Module object found at {path}: {value.__name__}")

        if isinstance(value, dict):
            return {
                key: _strip_module_objects(item, f"{path}.{key}")
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return type(value)(
                _strip_module_objects(item, f"{path}[{index}]")
                for index, item in enumerate(value)
            )

        return value

    safe_payload = _strip_module_objects(model_payload)
    joblib.dump(safe_payload, output_path / f"{model.lower()}.joblib")
    with (output_path / "result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    pd.DataFrame(
        [
            {"horizon_bars": int(h), **predictions[str(h)]}
            for h in horizons
        ]
    ).to_csv(output_path / "predictions.csv", index=False)
    pd.DataFrame(
        [{"horizon_bars": int(h), **evaluations[str(h)]} for h in horizons]
    ).to_csv(output_path / "evaluation.csv", index=False)
    return result


def predict_from_saved_models(
    df: pd.DataFrame, model_path: str | Path
) -> dict[str, Any]:
    """Apply previously fitted models to the latest row in a new OHLCV CSV."""
    saved = joblib.load(model_path)
    features = build_features(df)
    close = float(df["close"].iloc[-1])
    latest = features.iloc[[-1]]
    output: dict[str, Any] = {
        "symbol": saved["symbol"],
        "timeframe": saved["timeframe"],
        "last_bar_timestamp": df.index[-1].isoformat(),
        "last_close": close,
        "predictions": {},
    }
    model_type = saved.get("model_type", "ensemble")

    for horizon, bundle in saved["models"].items():
        if bundle.get("model_type") == "lstm_gru":
            recurrent_dir = Path(bundle["recurrent_directory"])
            lookback = bundle["lookback"]

            regressor, reg_metadata = RecurrentEnsemble.load(
                recurrent_dir / "regressor",
                "regression",
            )
            classifier, cls_metadata = RecurrentEnsemble.load(
                recurrent_dir / "classifier",
                "classification",
            )

            selected = features.reindex(columns=bundle["feature_columns"])
            scaled = reg_metadata["scaler"].transform(
                selected.iloc[-lookback:]
            )
            sequence = scaled.astype(np.float32).reshape(
                1,
                lookback,
                len(bundle["feature_columns"]),
            )

            expected_return = float(regressor.predict(sequence)[0])
            p_up = float(classifier.predict(sequence)[0])
        else:
            x = latest.reindex(columns=bundle["feature_columns"])
            expected_return = float(bundle["regressor"].predict(x)[0])
            classes = list(bundle["classifier"].classes_)
            p_up = float(
                bundle["classifier"].predict_proba(x)[0][classes.index(1)]
            )

        output["predictions"][str(horizon)] = {
            "predicted_price": round(close * (1 + expected_return), 4),
            "expected_return_pct": round(expected_return * 100, 4),
            "direction": "UP" if p_up >= 0.5 else "DOWN",
            "probability_up_pct": round(p_up * 100, 2),
        }
    return output


def _recurrent_latest_sequence(
    features: np.ndarray,
    scaler: StandardScaler,
    lookback: int,
) -> np.ndarray:
    scaled = scaler.transform(features)
    if len(scaled) < lookback:
        raise ValueError(f"Need at least {lookback} rows for recurrent prediction")

    return scaled[-lookback:].astype(np.float32).reshape(1, lookback, -1)
