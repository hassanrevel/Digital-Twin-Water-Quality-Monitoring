"""Shared, deterministic data preparation used by training and evaluation."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from . import config as C
from .data import load_clean
from .features import fit_mask, segment_features
from .labels import Experiment, build_experiment

log = logging.getLogger(__name__)


@dataclass
class Prepared:
    exp: Experiment
    features: pd.DataFrame
    fit_mask: pd.Series


def prepare(seed: int = C.SEED) -> Prepared:
    """Clean data, ground truth, injected stream and causal features for one seed."""
    exp = build_experiment(load_clean(), seed)
    features = segment_features(exp)
    mask = fit_mask(exp, features)
    log.info("Feature matrix: %d rows x %d features | normal training minutes: %d",
             *features.shape, int(mask.sum()))
    return Prepared(exp, features, mask)


def save_processed(p: Prepared, out_dir) -> None:
    """Persist the evaluation stream with its labels, and the event table."""
    exp = p.exp
    frame = exp.stream.copy()
    frame["segment"] = exp.segment
    frame["label_natural"] = exp.natural.astype(int)
    frame["label_injected"] = exp.injected.astype(int)
    frame["label"] = exp.y_true.astype(int)
    frame.to_csv(out_dir / "evaluation_stream.csv", float_format="%.6g")
    exp.events.to_csv(out_dir / "test_events.csv", index=False)
