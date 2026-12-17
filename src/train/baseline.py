"""DVC stage `baseline`: tune the backoff CTR on tune_day, save it to models/baseline, report NCE on eval_day."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from src.common.io import read_stats_day
from src.common.params import load_params, publisher_column
from src.evaluate.nce import evaluate, load_scored_day, score
from src.features.build import build_features
from src.train.model import MODELS_ROOT, save_model, write_train_info

MODEL_DIR = MODELS_ROOT / "baseline"
METRICS_PATH = Path("metrics/p1.json")


class BaselineModel(mlflow.pyfunc.PythonModel):
    """Backoff CTR: the smoothed CTR of the publisher, else of the device model, else the global CTR (see k)."""

    def __init__(self, k: int):
        # A publisher or device model needs at least k impressions in the stats for its own CTR to be used.
        self.k = k

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        """model_input is the output of build_features; returns one click probability per row."""
        # Publisher is checked first, so it wins when both keys have at least k impressions.
        publisher_ready = model_input["publisher_imps"].to_numpy() >= self.k
        device_ready = model_input["device_imps"].to_numpy() >= self.k
        return np.select(
            [publisher_ready, device_ready],
            [
                model_input["publisher_ctr"].to_numpy(dtype=np.float64),
                model_input["device_ctr"].to_numpy(dtype=np.float64),
            ],
            default=model_input["global_ctr"].to_numpy(dtype=np.float64),
        ).astype(np.float64, copy=False)


def tune(params: dict) -> tuple[BaselineModel, dict]:
    """The model and feature parameters (see build_features) with the lowest NCE on params.baseline.tune_day."""
    # alpha changes the features; k only changes which column predict reads, so each alpha is built once.
    # eval_day is not read here. main scores it after the model is saved.
    tune_day = params["baseline"]["tune_day"]
    raw, clicks = load_scored_day(day=tune_day)
    stats = read_stats_day(day=tune_day)
    publisher_col = publisher_column(params)
    best_nce: float | None = None
    best: tuple[BaselineModel, dict] | None = None
    for alpha in params["baseline"]["alpha_grid"]:
        feature_params = {"publisher_col": publisher_col, "alpha": float(alpha)}
        features = build_features(raw=raw, stats=stats, params=feature_params)
        for k in params["baseline"]["k_grid"]:
            model = BaselineModel(k=int(k))
            nce_value = score(python_model=model, features=features, y=clicks)
            # Strict <: a tie keeps the earlier pair, so the search is deterministic.
            if best_nce is None or nce_value < best_nce:
                best_nce = nce_value
                best = (model, feature_params)
    if best is None:
        raise ValueError("params.yaml: baseline.k_grid and baseline.alpha_grid must not be empty")
    return best


def main() -> None:
    """Tunes, saves and scores the baseline, and writes metrics/p1.json."""
    params = load_params()
    model, feature_params = tune(params)
    save_model(model_dir=MODEL_DIR, python_model=model, feature_params=feature_params)
    # Both days are scored through the saved model, the way the registry will serve it.
    metrics = {
        "nce_tune_day": evaluate(model_dir=MODEL_DIR, day=params["baseline"]["tune_day"]),
        "nce_eval_day": evaluate(model_dir=MODEL_DIR, day=params["baseline"]["eval_day"]),
    }
    write_train_info(model_dir=MODEL_DIR, params={"k": model.k, **feature_params}, metrics=metrics)
    # The handout fixes this key: the NCE on day 4, which is eval_day.
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps({"baseline_nce_day4": metrics["nce_eval_day"]}, indent=2, sort_keys=True) + "\n")
    print(f"baseline: k={model.k} {feature_params} {metrics}")


if __name__ == "__main__":
    main()
