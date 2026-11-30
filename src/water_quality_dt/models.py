"""Detectors of the AI Layer: rule engine, Isolation Forest, LSTM forecaster and fusion."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader, TensorDataset

from . import config as C

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rule engine
# ---------------------------------------------------------------------------
def make_rules(feats: list[str]) -> dict:
    """Physical-plausibility rules for tropical surface seawater, on raw values."""
    return {
        "salinity_out_of_range": lambda x: (x["SEB45_Salinity"] < 30) | (x["SEB45_Salinity"] > 38),
        "turbidity_high": lambda x: x["C3_Turbidity"] > 5,
        "DO_saturation_abnormal": lambda x: (x["Optode_Saturation"] < 80) | (x["Optode_Saturation"] > 110),
        "temperature_jump": lambda x: x[C.TEMPS].diff().abs().max(axis=1) > 0.5,
        "frozen_sensors": lambda x: (x[feats].diff().abs().rolling(10).sum() == 0).sum(axis=1) >= 4,
    }


def rule_engine(x: pd.DataFrame, feats: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    """Return (any-rule-hit Series, per-rule hit DataFrame)."""
    hits = pd.DataFrame({name: rule(x) for name, rule in make_rules(feats).items()}).fillna(False)
    return hits.any(axis=1), hits


# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------
def make_iforest(seed: int) -> IsolationForest:
    return IsolationForest(n_estimators=C.IF_N_ESTIMATORS, max_samples=C.IF_MAX_SAMPLES,
                           contamination="auto", random_state=seed, n_jobs=-1)


def iforest_score(iforest: IsolationForest, F: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """Negated sample score, smoothed with a trailing mean."""
    s = pd.Series(-iforest.score_samples(F.loc[index]), index=index)
    return s.rolling(C.SCORE_SMOOTH_MIN, min_periods=1).mean()


# ---------------------------------------------------------------------------
# LSTM forecaster
# ---------------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    """Two-layer LSTM; the output is a residual added to the last observed value."""

    def __init__(self, n_features: int, hidden: int = C.HIDDEN, layers: int = C.LAYERS,
                 dropout: float = C.DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, n_features))

    def forward(self, x):
        out, _ = self.lstm(x)
        return x[:, -1, :] + self.head(out[:, -1, :])


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_lstm(model: LSTMForecaster, X_train, Y_train, X_val_normal, Y_val_normal,
               device: str) -> tuple[pd.DataFrame, dict]:
    """Train with Huber loss, AdamW, LR halving on plateau and early stopping."""
    loss_fn = nn.HuberLoss(delta=C.HUBER_DELTA)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=C.LR_FACTOR,
                                                           patience=C.LR_PATIENCE)
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(Y_train)),
                              batch_size=C.BATCH_SIZE, shuffle=True)
    Xv = torch.tensor(X_val_normal).to(device)
    Yv = torch.tensor(Y_val_normal).to(device)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "lr": [], "seconds": []}
    best_loss, best_state, wait = np.inf, None, 0
    t0 = time.time()
    stopped_at = C.EPOCHS
    for epoch in range(1, C.EPOCHS + 1):
        te = time.time()
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            optimizer.step()
            running += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), Yv).item()
        train_loss = running / len(train_loader.dataset)
        scheduler.step(val_loss)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["seconds"].append(time.time() - te)

        if val_loss < best_loss - 1e-5:
            best_loss, wait = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        log.info("Epoch %3d | train %.5f | val %.5f | lr %.1e",
                 epoch, train_loss, val_loss, history["lr"][-1])
        if wait >= C.PATIENCE:
            stopped_at = epoch
            log.info("Early stopping at epoch %d (no improvement for %d epochs)", epoch, C.PATIENCE)
            break

    model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    summary = {
        "best_epoch": int(hist.epoch[hist.val_loss.idxmin()]),
        "best_val_loss": float(best_loss),
        "stopped_epoch": int(stopped_at),
        "train_seconds": float(time.time() - t0),
    }
    log.info("Training time: %.1fs | best epoch: %d | best val loss: %.5f",
             summary["train_seconds"], summary["best_epoch"], best_loss)
    return hist, summary


def lstm_predict(model: nn.Module, X: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            out.append(model(torch.tensor(X[i:i + 2048]).to(device)).cpu().numpy())
    return np.concatenate(out)


def lstm_score(model, X, Y, T, residual_sd, device) -> pd.Series:
    """Largest per-sensor forecast error in units of the normal training error, smoothed."""
    err = np.abs((Y - lstm_predict(model, X, device)) / residual_sd).max(axis=1)
    return pd.Series(err, index=T).rolling(C.SCORE_SMOOTH_MIN, min_periods=1).mean()


# ---------------------------------------------------------------------------
# Fusion into the Digital Twin status
# ---------------------------------------------------------------------------
def fuse(rule_hit: np.ndarray, s_if: np.ndarray, s_lstm: np.ndarray):
    """Hybrid score S = max of calibrated learned scores; any rule hit escalates to Critical."""
    score = np.maximum(s_if, s_lstm)
    status = np.select([rule_hit | (score >= 3), score >= 2, score >= 1], [3, 2, 1], 0)
    return score, status


def resolve_device(name: str) -> str:
    if name == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name
