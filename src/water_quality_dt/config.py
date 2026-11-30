"""Experiment configuration.

Every setting used by the pipeline lives here so that each reported number can be
traced back to one place. Values reproduce the original research notebook exactly.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
LOGS_DIR = ROOT / "logs"
REPORTS_DIR = ROOT / "reports"
RUNS_DIR = ROOT / "runs"  # extra seeds of the multi-seed study (git-ignored)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Data source: OpenMarineStream v1.0 (Zenodo record 18177103, CC BY 4.0)
# ---------------------------------------------------------------------------
ZENODO_RECORD = "18177103"
ZENODO_DOI = "10.5281/zenodo.18177103"
ZENODO_BASE = f"https://zenodo.org/records/{ZENODO_RECORD}/files/"
MAIN_FILE = "Labeled_PreProcessed_Dataset.csv"
GEO_FILE = "SEB45_Salinity_10-28_10-30.csv"  # raw file that also carries GPS position
FILE_MD5 = {
    MAIN_FILE: "08dab1c8d09852d3cc1428257280bcb3",
    GEO_FILE: "8e8bb37cf47c3c47182809e1492a9ac1",
}

# ---------------------------------------------------------------------------
# Natural-event labelling (pump / flow interruptions)
# ---------------------------------------------------------------------------
FLOW_COL = "Flow_Flow"
FLOW_STOP_LPM = 8.0  # Flow_Flow below this = pump stopped
LABEL_PRE_MIN = 2  # minutes labelled before the stop
LABEL_POST_MIN = 20  # minutes labelled after the stop (sensor recovery)

# ---------------------------------------------------------------------------
# Chronological segments (UTC, end-exclusive)
# ---------------------------------------------------------------------------
SEGMENTS = {
    "test_pre": ("2021-10-28 00:00", "2021-10-28 18:00"),
    "train": ("2021-10-28 18:00", "2021-10-29 22:00"),
    "val": ("2021-10-29 22:00", "2021-10-30 06:00"),
    "test_post": ("2021-10-30 06:00", "2021-10-31 00:00"),
}
TEST_SEGMENTS = ["test_pre", "test_post"]

# ---------------------------------------------------------------------------
# Injected events: name -> ((min, max) duration in minutes, events per test segment)
# The order of this dict is part of the random-number sequence; do not reorder.
# ---------------------------------------------------------------------------
EVENT_TYPES = {
    "heavy_rainfall": ((30, 50), 1),
    "industrial_discharge": ((15, 25), 1),
    "algal_bloom": ((40, 80), 1),
    "sensor_drift": ((45, 90), 1),
    "stuck_sensor_outage": ((15, 30), 1),
}
EVENT_MAGNITUDE = (3.0, 8.0)  # in robust standard deviations of the training data
EVENT_GUARD_MIN = 30  # minimum distance of an injected event from a natural one
EVENT_MARGIN_MIN = 15  # minimum spacing between injected events
WARMUP_MIN = 90  # skip the warm-up of rolling features at the start of a segment

TEMPS = ["C3_Temperature", "Flow_Temperature", "Optode_Temperature"]

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
MEDIAN_WIN = 60  # rolling-median window for the level-deviation feature
STD_WIN = 15  # rolling-std window for the volatility feature

# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------
IF_N_ESTIMATORS = 300
IF_MAX_SAMPLES = 256

# ---------------------------------------------------------------------------
# LSTM forecaster
# ---------------------------------------------------------------------------
LOOKBACK = 30  # minutes of history the LSTM sees
HORIZON = 1  # one-step-ahead forecast
HIDDEN = 64
LAYERS = 2
DROPOUT = 0.2
EPOCHS = 100
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 10
LR_FACTOR = 0.5
LR_PATIENCE = 4
GRAD_CLIP = 1.0
HUBER_DELTA = 1.0

# ---------------------------------------------------------------------------
# Scoring and alarm calibration
# ---------------------------------------------------------------------------
SCORE_SMOOTH_MIN = 5  # trailing mean over detector scores
CALIB_PERCENTILE = 99.5  # calibrated score 1.0 = this percentile of normal validation scores
STATUS = ["Normal", "Watch", "Warning", "Critical"]


def run_dirs(seed: int) -> dict[str, Path]:
    """Output folders for one seed, created on demand.

    The reference seed writes to the top-level data/processed, models, logs and reports
    folders. Any other seed (multi-seed study) writes to runs/seed_<N>/, which is not
    tracked by git; only the aggregated tables in reports/multi_seed are kept.
    """
    if seed == SEED:
        dirs = {
            "processed": PROCESSED_DIR,
            "models": MODELS_DIR,
            "logs": LOGS_DIR,
            "metrics": REPORTS_DIR / "metrics",
            "figures": REPORTS_DIR / "figures" / "evaluation",
            "paper": REPORTS_DIR / "figures" / "paper",
        }
    else:
        base = RUNS_DIR / f"seed_{seed}"
        dirs = {name: base / name for name in ("processed", "models", "logs", "metrics", "figures", "paper")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs
