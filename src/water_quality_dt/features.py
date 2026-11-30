"""Causal feature engineering, robust scaling and LSTM input windows."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from . import config as C
from .labels import Experiment


def make_features(x: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Three causal features per sensor: level deviation, first difference, volatility."""
    f = {}
    for c in feats:
        s = x[c]
        f[f"{c}_dev"] = s - s.rolling(C.MEDIAN_WIN, min_periods=10).median()
        f[f"{c}_d1"] = s.diff()
        f[f"{c}_sd"] = s.rolling(C.STD_WIN, min_periods=5).std()
    return pd.DataFrame(f, index=x.index)


def segment_features(exp: Experiment) -> pd.DataFrame:
    """Features computed per segment so rolling windows never cross segment boundaries."""
    return pd.concat([make_features(exp.stream[exp.segment == s], exp.feats)
                      for s in C.SEGMENTS]).sort_index()


def fit_mask(exp: Experiment, features: pd.DataFrame) -> pd.Series:
    """Normal training minutes with complete features: the only data used for fitting."""
    return (exp.segment == "train") & ~exp.y_true & features.notna().all(axis=1)


@dataclass
class Scalers:
    feature: RobustScaler
    value: RobustScaler

    @classmethod
    def fit(cls, exp: Experiment, features: pd.DataFrame, mask: pd.Series) -> "Scalers":
        return cls(RobustScaler().fit(features[mask]),
                   RobustScaler().fit(exp.stream.loc[mask, exp.feats]))

    def transform_features(self, features: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(self.feature.transform(features.fillna(0)), index=features.index,
                            columns=features.columns).clip(-50, 50)

    def transform_values(self, exp: Experiment) -> pd.DataFrame:
        return pd.DataFrame(self.value.transform(exp.stream[exp.feats]), index=exp.stream.index,
                            columns=exp.feats).clip(-10, 10)


def make_windows(V: pd.DataFrame, segment: pd.Series, segment_names: list[str]):
    """Sliding windows of LOOKBACK minutes; the target is the next minute."""
    X, Y, T = [], [], []
    for s in segment_names:
        values, times = V[segment == s].values, V.index[segment == s]
        for i in range(C.LOOKBACK, len(values) - C.HORIZON + 1):
            X.append(values[i - C.LOOKBACK:i])
            Y.append(values[i + C.HORIZON - 1])
            T.append(times[i + C.HORIZON - 1])
    return np.array(X, np.float32), np.array(Y, np.float32), pd.DatetimeIndex(T)


@dataclass
class Windows:
    X_train: np.ndarray
    Y_train: np.ndarray
    T_train: pd.DatetimeIndex
    X_val: np.ndarray
    Y_val: np.ndarray
    T_val: pd.DatetimeIndex
    X_test: np.ndarray
    Y_test: np.ndarray
    T_test: pd.DatetimeIndex


def build_windows(exp: Experiment, V: pd.DataFrame) -> Windows:
    X_train, Y_train, T_train = make_windows(V, exp.segment, ["train"])
    lb = pd.Timedelta(minutes=C.LOOKBACK)
    clean = np.array([not exp.y_true[t - lb:t].any() for t in T_train])
    X_val, Y_val, T_val = make_windows(V, exp.segment, ["val"])
    X_test, Y_test, T_test = make_windows(V, exp.segment, C.TEST_SEGMENTS)
    return Windows(X_train[clean], Y_train[clean], T_train[clean],
                   X_val, Y_val, T_val, X_test, Y_test, T_test)
