"""Point-wise, threshold-free, event-level and operational evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)


def event_detection(pred: np.ndarray, T: pd.DatetimeIndex, events: pd.DataFrame):
    """Per event: was it detected (any alarm inside it) and the delay to the first alarm."""
    hits, delays = [], []
    for _, ev in events.iterrows():
        m = (T >= ev.start) & (T <= ev.end) & pred
        hits.append(m.any())
        delays.append((T[m][0] - ev.start).total_seconds() / 60 if m.any() else np.nan)
    return np.array(hits), np.array(delays)


def detection_table(detectors: dict, y: np.ndarray, T, events) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main comparison table and event-level recall by event type."""
    normal_days = (~y).sum() / 1440
    rows, by_type = [], {}
    for name, (pred, score) in detectors.items():
        hits, delays = event_detection(pred, T, events)
        rows.append({"Model": name,
                     "Precision": precision_score(y, pred, zero_division=0),
                     "Recall": recall_score(y, pred),
                     "F1": f1_score(y, pred),
                     "AUC-PR": average_precision_score(y, score),
                     "Event recall": hits.mean(),
                     "Events detected": int(hits.sum()),
                     "Events": len(hits),
                     "Mean delay (min)": np.nanmean(delays),
                     "False alarms / day": (pred & ~y).sum() / normal_days})
        by_type[name] = pd.Series(hits, index=events.type).groupby(level=0).mean()
    by_type = pd.DataFrame(by_type)
    by_type["n"] = events.type.value_counts()
    return pd.DataFrame(rows).set_index("Model"), by_type


def source_table(detectors: dict, y, natural_T, injected_T) -> pd.DataFrame:
    """Precision/recall/F1 on each ground-truth source (the other source's minutes excluded)."""
    rows = []
    for name, (pred, _) in detectors.items():
        for label, keep in [("Natural events", ~injected_T), ("Injected events", ~natural_T)]:
            rows.append({"Model": name, "Subset": label,
                         "Precision": precision_score(y[keep], pred[keep], zero_division=0),
                         "Recall": recall_score(y[keep], pred[keep]),
                         "F1": f1_score(y[keep], pred[keep])})
    return pd.DataFrame(rows).pivot(index="Model", columns="Subset")


def alarm_level_table(status: np.ndarray, y, T, events) -> pd.DataFrame:
    normal_days = (~y).sum() / 1440
    rows = []
    for level, name in [(1, "Watch or higher"), (2, "Warning or higher"), (3, "Critical only")]:
        pred = status >= level
        hits, _ = event_detection(pred, T, events)
        rows.append({"Alarm at": name,
                     "Precision": precision_score(y, pred, zero_division=0),
                     "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
                     "Event recall": hits.mean(), "Events detected": int(hits.sum()),
                     "False alarms / day": (pred & ~y).sum() / normal_days})
    return pd.DataFrame(rows).set_index("Alarm at")


def forecast_table(Y, P, X, normal, feats) -> pd.DataFrame:
    """One-step forecast accuracy of the LSTM versus persistence on normal minutes."""
    return pd.DataFrame({
        "RMSE": [np.sqrt(mean_squared_error(Y[normal, i], P[normal, i])) for i in range(len(feats))],
        "MAE": [mean_absolute_error(Y[normal, i], P[normal, i]) for i in range(len(feats))],
        "R2 (LSTM)": [r2_score(Y[normal, i], P[normal, i]) for i in range(len(feats))],
        "R2 (persistence)": [r2_score(Y[normal, i], X[normal, -1, i]) for i in range(len(feats))],
        "RMSE (persistence)": [np.sqrt(mean_squared_error(Y[normal, i], X[normal, -1, i]))
                               for i in range(len(feats))],
    }, index=feats)
