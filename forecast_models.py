"""Replay the archived forecasts and run a fixed chronological holdout experiment."""

import numpy as np
import pandas as pd
import torch
from torch import nn

CALENDAR = ["DayOfWeek", "Period", "NbrAppliances", "Hour"]
LAGS = [f"KWH-{n}" for n in range(6, 0, -1)]
MODELS = {
    "persistence": "Persistence",
    "linear": "Linear regression",
    "svd": "SVD regression",
    "normal": "Calendar and appliances MLP",
    "autoregressive": "Autoregressive MLP",
    "hybrid": "Hybrid MLP",
}


def supervised_data(history):
    """Align each target with six earlier observations, preserving file order."""
    out = history[CALENDAR + ["KWH"]].copy()
    for lag in range(6, 0, -1):
        out[f"KWH-{lag}"] = out["KWH"].shift(lag)
    out.insert(0, "reading", np.arange(1, len(out) + 1))
    return out.iloc[6:].reset_index(drop=True)


def _standardize(x_train, x_predict):
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return (x_train - center) / scale, (x_predict - center) / scale


def _linear(x_train, y_train, x_predict, components=None):
    x_train, x_predict = _standardize(x_train, x_predict)
    if components is not None:
        _, _, right = np.linalg.svd(x_train, full_matrices=False)
        basis = right[:components].T
        x_train, x_predict = x_train @ basis, x_predict @ basis
    weights = np.linalg.lstsq(x_train, y_train - y_train.mean(), rcond=None)[0]
    return y_train.mean() + x_predict @ weights


def _mlp(x_train, y_train, x_predict, seed=42):
    """Use the archived two layer ReLU architecture and full batch Adam recipe."""
    torch.manual_seed(seed)
    x_train, x_predict = _standardize(x_train, x_predict)
    yy = y_train.mean()
    ys = y_train.std() or 1.0
    target = torch.tensor((y_train - yy) / ys, dtype=torch.float32).reshape(-1, 1)
    features = torch.tensor(x_train, dtype=torch.float32)
    test = torch.tensor(x_predict, dtype=torch.float32)
    model = nn.Sequential(
        nn.Linear(features.shape[1], 50), nn.ReLU(),
        nn.Linear(50, 50), nn.ReLU(), nn.Linear(50, 1),
    )
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    loss = nn.MSELoss()
    for _ in range(100):
        optimizer.zero_grad()
        loss(model(features), target).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        return yy + ys * model(test).numpy().ravel()


def benchmark(history):
    """Compare one step predictions on a final chronological 20% holdout."""
    torch.set_num_threads(1)
    frame = supervised_data(history)
    k = int(.8 * len(frame))
    train, test = frame.iloc[:k], frame.iloc[k:]
    truth = test["KWH"].to_numpy()
    y_train = train["KWH"].to_numpy()
    results = pd.DataFrame({"reading": test["reading"].to_numpy(), "actual": truth})
    results["persistence"] = test["KWH-1"].to_numpy()
    for name, fields, use_svd in [
        ("linear", CALENDAR + LAGS, False), ("svd", CALENDAR + LAGS, True),
    ]:
        results[name] = _linear(train[fields].to_numpy(), y_train, test[fields].to_numpy(), 5 if use_svd else None)
    for name, fields in [
        ("normal", CALENDAR), ("autoregressive", LAGS), ("hybrid", CALENDAR + LAGS),
    ]:
        results[name] = _mlp(train[fields].to_numpy(), y_train, test[fields].to_numpy())
    metrics = []
    for key, label in MODELS.items():
        err = results[key].to_numpy() - truth
        metrics.append([key, label, float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))])
    return results, pd.DataFrame(metrics, columns=["key", "model", "mae", "rmse"]), k


def scenarios(history, archived):
    """Fit the calendar MLP to all historical rows for the original forecast inputs."""
    torch.set_num_threads(1)
    result = archived[CALENDAR + ["KWH_forcast"]].rename(columns={"KWH_forcast": "archived"}).copy()
    result.insert(0, "scenario", np.arange(1, len(result) + 1))
    result["rerun"] = _mlp(history[CALENDAR].to_numpy(), history["KWH"].to_numpy(),
                           result[CALENDAR].to_numpy())
    return result
