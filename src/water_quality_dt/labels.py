"""Ground truth: chronological segments, natural flow-stop events and injected events."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)


def assign_segments(index: pd.DatetimeIndex) -> pd.Series:
    """Label every minute with its chronological segment name."""
    segment = pd.Series("", index=index)
    for name, (start, end) in C.SEGMENTS.items():
        in_seg = (index >= pd.Timestamp(start, tz="UTC")) & (index < pd.Timestamp(end, tz="UTC"))
        segment[in_seg] = name
    return segment


def natural_labels(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Minutes with Flow_Flow below the stop threshold, widened before and after."""
    stopped = df[C.FLOW_COL] < C.FLOW_STOP_LPM
    natural = stopped.copy()
    for k in range(1, C.LABEL_POST_MIN + 1):
        natural |= stopped.shift(k, fill_value=False)
    for k in range(1, C.LABEL_PRE_MIN + 1):
        natural |= stopped.shift(-k, fill_value=False)

    event_id = (natural & ~natural.shift(fill_value=False)).cumsum().where(natural, 0)
    events = (df.index.to_series()[natural].groupby(event_id[natural])
              .agg(["min", "max", "count"])
              .rename(columns={"min": "start", "max": "end", "count": "minutes"}))
    events.index.name = "event"
    return natural, events


def event_shape(n: int, kind: str) -> np.ndarray:
    """Temporal profile of an injected event, scaled 0 to 1."""
    t = np.linspace(0, 1, n)
    return {"ramp": np.clip(np.minimum(t / 0.25, (1 - t) / 0.25), 0, 1),
            "step": np.ones(n),
            "smooth": np.sin(np.pi * t),
            "linear": t}[kind]


class Injector:
    """Injects controlled water-quality events into real data.

    A single random generator drives magnitudes, the drift sensor and event placement.
    The order of its calls defines the experiment, so it mirrors the research notebook.
    """

    def __init__(self, rng: np.random.Generator, sigma: pd.Series, feats: list[str]):
        self.rng, self.sigma, self.feats = rng, sigma, feats

    def inject(self, x: pd.DataFrame, idx: pd.DatetimeIndex, kind: str) -> str:
        """Modify stream x in place over index idx. Returns the affected sensor(s)."""
        rng, SIGMA = self.rng, self.sigma
        n, a = len(idx), rng.uniform(*C.EVENT_MAGNITUDE)  # magnitude in robust-sigma units
        if kind == "heavy_rainfall":
            s = event_shape(n, "ramp")
            x.loc[idx, "C3_Turbidity"] *= 1 + rng.uniform(1, 5) * s
            x.loc[idx, "SEB45_Salinity"] -= a * SIGMA["SEB45_Salinity"] * s
            x.loc[idx, "SEB45_Conductivity"] -= a * SIGMA["SEB45_Conductivity"] * s
        elif kind == "industrial_discharge":
            s = event_shape(n, "step")
            x.loc[idx, "SEB45_Conductivity"] += a * SIGMA["SEB45_Conductivity"] * s
            x.loc[idx, "Optode_Concentration"] -= a * SIGMA["Optode_Concentration"] * s
            x.loc[idx, "C3_Turbidity"] += a * SIGMA["C3_Turbidity"] * s
        elif kind == "algal_bloom":
            s = event_shape(n, "smooth")
            for c in ["Optode_Concentration", "Optode_Saturation"]:
                x.loc[idx, c] -= a * SIGMA[c] * s
            for c in C.TEMPS:
                x.loc[idx, c] += 0.5 * a * SIGMA[c] * s
        elif kind == "sensor_drift":
            c = rng.choice(self.feats)
            x.loc[idx, c] += rng.choice([-1, 1]) * a * SIGMA[c] * event_shape(n, "linear")
            return str(c)
        elif kind == "stuck_sensor_outage":
            x.loc[idx, self.feats] = x.loc[idx[0], self.feats].values
        else:
            raise ValueError(kind)
        return "multiple"


@dataclass
class Experiment:
    """Everything the detectors and the evaluation need, derived from the cleaned data."""
    clean: pd.DataFrame          # cleaned sensor data
    stream: pd.DataFrame         # evaluation stream (clean data + injected events)
    segment: pd.Series           # segment name per minute
    natural: pd.Series           # natural-event label per minute
    injected: pd.Series          # injected-event label per minute
    y_true: pd.Series            # natural | injected
    events: pd.DataFrame         # all test events (natural + injected)
    nat_events: pd.DataFrame     # all natural events
    feats: list[str]             # detector input sensors (Flow_Flow hidden)

    @property
    def is_test(self) -> pd.Series:
        return self.segment.str.startswith("test")


def build_experiment(df_clean: pd.DataFrame, seed: int = C.SEED) -> Experiment:
    """Construct labels, segments and the injected evaluation stream for one seed."""
    sensors = df_clean.columns.tolist()
    feats = [c for c in sensors if c != C.FLOW_COL]

    natural, nat_events = natural_labels(df_clean)
    log.info("Natural anomalous minutes: %d of %d (%.1f%%), %d events",
             natural.sum(), len(natural), 100 * natural.mean(), len(nat_events))

    segment = assign_segments(df_clean.index)

    rng = np.random.default_rng(seed)
    train_normal = (segment == "train") & ~natural
    sigma = (1.4826 * (df_clean.loc[train_normal, feats]
                       - df_clean.loc[train_normal, feats].median()).abs().median()).clip(lower=1e-3)
    injector = Injector(rng, sigma, feats)

    stream = df_clean.copy()
    injected = pd.Series(False, index=stream.index)
    blocked = natural.copy()  # keep injected events away from natural ones
    for k in range(1, C.EVENT_GUARD_MIN + 1):
        blocked |= natural.shift(k, fill_value=False) | natural.shift(-k, fill_value=False)

    records = []
    for seg_name in C.TEST_SEGMENTS:
        pos = np.where(segment == seg_name)[0]
        lo, hi = pos[0] + C.WARMUP_MIN, pos[-1] - 10
        for kind, ((dmin, dmax), count) in C.EVENT_TYPES.items():
            for _ in range(count):
                for _attempt in range(500):
                    d = int(rng.integers(dmin, dmax + 1))
                    s0 = int(rng.integers(lo, hi - d))
                    window = slice(s0 - C.EVENT_MARGIN_MIN, s0 + d + C.EVENT_MARGIN_MIN)
                    if not (blocked.iloc[window].any() or injected.iloc[window].any()):
                        break
                idx = stream.index[s0:s0 + d]
                sensor = injector.inject(stream, idx, kind)
                injected[idx] = True
                records.append(dict(segment=seg_name, type=kind, start=idx[0], end=idx[-1],
                                    minutes=d, sensor=sensor))

    natural_test = nat_events.assign(segment=segment[nat_events.start].values,
                                     type="natural_flow_stop", sensor="multiple").reset_index(drop=True)
    events = (pd.concat([pd.DataFrame(records),
                         natural_test[natural_test.segment.str.startswith("test")]],
                        ignore_index=True).sort_values("start").reset_index(drop=True))
    y_true = natural | injected

    is_test = segment.str.startswith("test")
    log.info("Test minutes: %d | anomalous: %d (%.1f%%) | natural: %d | injected: %d",
             is_test.sum(), y_true[is_test].sum(), 100 * y_true[is_test].mean(),
             natural[is_test].sum(), injected.sum())

    return Experiment(df_clean, stream, segment, natural, injected, y_true, events, nat_events, feats)
