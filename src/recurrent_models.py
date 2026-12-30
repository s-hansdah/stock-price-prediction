from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class RecurrentConfig:
    architecture: Literal["lstm", "gru"] = "lstm"
    lookback: int = 30
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 1e-3
    patience: int = 8
    seed: int = 42
    task: Literal["regression", "classification"] = "regression"


class RecurrentNetwork(nn.Module):
    def __init__(self, input_size: int, config: RecurrentConfig) -> None:
        super().__init__()

        recurrent_type = nn.LSTM if config.architecture == "lstm" else nn.GRU
        recurrent_dropout = config.dropout if config.num_layers > 1 else 0.0

        self.recurrent = recurrent_type(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(
                config.hidden_size // 2,
                1 if config.task == "regression" else 2,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, state = self.recurrent(x)
        final_hidden = state[0][-1] if isinstance(state, tuple) else state[-1]

        output = self.head(final_hidden)
        if self.head[-1].out_features == 1:
            return output.squeeze(-1)
        return output


def make_sequences(
    features: np.ndarray,
    targets: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create causal sequences. The target at position i follows each window."""
    if len(features) != len(targets):
        raise ValueError("features and targets must have the same length")
    if len(features) <= lookback:
        raise ValueError("not enough rows to create recurrent sequences")

    x = np.stack(
        [features[index - lookback:index] for index in range(lookback, len(features))]
    )
    y = targets[lookback:]
    return x.astype(np.float32), y.astype(np.float32)


class RecurrentModel:
    def __init__(self, input_size: int, config: RecurrentConfig) -> None:
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        self.input_size = input_size
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = RecurrentNetwork(input_size, config).to(self.device)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> dict[str, list[float]]:
        if self.config.task == "classification":
            y_train_tensor = torch.from_numpy(y_train.astype(np.int64))
            y_validation_tensor = torch.from_numpy(y_validation.astype(np.int64))
            criterion = nn.CrossEntropyLoss()
        else:
            y_train_tensor = torch.from_numpy(y_train.astype(np.float32))
            y_validation_tensor = torch.from_numpy(y_validation.astype(np.float32))
            criterion = nn.MSELoss()

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), y_train_tensor),
            batch_size=self.config.batch_size,
            shuffle=True,
        )
        validation_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_validation),
                y_validation_tensor,
            ),
            batch_size=self.config.batch_size,
            shuffle=False,
        )

        optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.config.learning_rate,
        )

        history = {"train_loss": [], "validation_loss": []}
        best_loss = float("inf")
        best_state = None
        no_improvement = 0

        for _ in range(self.config.epochs):
            self.network.train()
            train_losses = []

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                predictions = self.network(x_batch)
                loss = criterion(predictions, y_batch)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))

            self.network.eval()
            validation_losses = []

            with torch.no_grad():
                for x_batch, y_batch in validation_loader:
                    x_batch = x_batch.to(self.device)
                    y_batch = y_batch.to(self.device)
                    predictions = self.network(x_batch)
                    validation_losses.append(
                        float(criterion(predictions, y_batch).item())
                    )

            train_loss = float(np.mean(train_losses))
            validation_loss = float(np.mean(validation_losses))
            history["train_loss"].append(train_loss)
            history["validation_loss"].append(validation_loss)

            if validation_loss < best_loss:
                best_loss = validation_loss
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in self.network.state_dict().items()
                }
                no_improvement = 0
            else:
                no_improvement += 1

            if no_improvement >= self.config.patience:
                break

        if best_state is not None:
            self.network.load_state_dict(best_state)

        return history

    @torch.no_grad()
    def predict(self, features: np.ndarray) -> np.ndarray:
        self.network.eval()
        x = torch.from_numpy(features.astype(np.float32)).to(self.device)
        output = self.network(x)

        if self.config.task == "classification":
            return torch.softmax(output, dim=1)[:, 1].cpu().numpy()
        return output.detach().cpu().numpy()

    def save(
        self,
        path: str | Path,
        *,
        scaler,
        feature_names: list[str],
        horizon: int,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "input_size": self.input_size,
                "config": asdict(self.config),
                "state_dict": self.network.state_dict(),
            },
            path,
        )
        joblib.dump(
            {
                "scaler": scaler,
                "feature_names": feature_names,
                "horizon": horizon,
                "task": self.config.task,
                "lookback": self.config.lookback,
            },
            path.with_suffix(".preprocess.joblib"),
        )

    @classmethod
    def load(cls, path: str | Path) -> tuple["RecurrentModel", dict]:
        checkpoint = torch.load(path, map_location="cpu")
        config = RecurrentConfig(**checkpoint["config"])
        model = cls(checkpoint["input_size"], config)
        model.network.load_state_dict(checkpoint["state_dict"])
        metadata = joblib.load(Path(path).with_suffix(".preprocess.joblib"))
        return model, metadata


class RecurrentEnsemble:
    """Combined averaged LSTM and GRU predictions."""

    def __init__(
        self,
        input_size: int,
        task: Literal["regression", "classification"],
        config: RecurrentConfig | None = None,
    ) -> None:
        self.task = task
        self.models: dict[str, RecurrentModel] = {}

        for architecture in ("lstm", "gru"):
            model_config = RecurrentConfig(**asdict(config or RecurrentConfig()))
            model_config.architecture = architecture
            model_config.task = task
            self.models[architecture] = RecurrentModel(
                input_size,
                model_config,
            )

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> dict[str, dict[str, list[float]]]:
        return {
            name: model.fit(
                x_train,
                y_train,
                x_validation,
                y_validation,
            )
            for name, model in self.models.items()
        }

    def predict(self, x: np.ndarray) -> np.ndarray:
        predictions = np.stack([
            model.predict(x)
            for model in self.models.values()
        ])
        return predictions.mean(axis=0)

    def save(
        self,
        directory: str | Path,
        *,
        scaler,
        feature_names: list[str],
        horizon: int,
    ) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        for name, model in self.models.items():
            model.save(
                directory / f"{name}.pt",
                scaler=scaler,
                feature_names=feature_names,
                horizon=horizon,
            )

    @classmethod
    def load(
        cls,
        directory: str | Path,
        task: Literal["regression", "classification"],
    ) -> tuple["RecurrentEnsemble", dict]:
        directory = Path(directory)
        first_model, metadata = RecurrentModel.load(directory / "lstm.pt")

        ensemble = cls(
            input_size=first_model.input_size,
            task=task,
            config=first_model.config,
        )
        ensemble.models["lstm"] = first_model
        ensemble.models["gru"], _ = RecurrentModel.load(directory / "gru.pt")
        return ensemble, metadata