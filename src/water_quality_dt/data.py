"""Download, verify, load and clean the OpenMarineStream v1.0 dataset."""
from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> None:
    """Download the dataset files from Zenodo into data/raw and verify their checksums."""
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in C.FILE_MD5.items():
        path = C.RAW_DIR / name
        if force or not path.exists():
            url = C.ZENODO_BASE + name + "?download=1"
            log.info("Downloading %s", url)
            urllib.request.urlretrieve(url, path)
        got = md5(path)
        if got != expected:
            raise RuntimeError(f"Checksum mismatch for {name}: {got} != {expected}")
        log.info("Verified %s (md5 %s)", name, got)


def load_raw() -> pd.DataFrame:
    path = C.RAW_DIR / C.MAIN_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python data.py` first.")
    return pd.read_csv(path)


def clean(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Sort, de-duplicate, place on a strict 1-minute grid and fill short gaps."""
    df = df_raw.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True)
    df = df.sort_values("Timestamp").drop_duplicates("Timestamp").set_index("Timestamp")

    full_index = pd.date_range(df.index.min(), df.index.max(), freq="1min")
    df = df.reindex(full_index)
    df.index.name = "Timestamp"
    log.info("Time range %s -> %s | missing minutes: %d",
             df.index.min(), df.index.max(), len(df) - len(df_raw))

    n_missing = int(df.isna().sum().sum())
    df = df.interpolate(method="time", limit=5, limit_area="inside").ffill().bfill()
    log.info("Missing values before: %d | after: %d", n_missing, int(df.isna().sum().sum()))
    return df


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def load_track() -> pd.DataFrame:
    """GPS track of the vessel, taken from the raw salinity file."""
    geo = pd.read_csv(C.RAW_DIR / C.GEO_FILE, header=None,
                      names=["ts", "salinity", "geo", "ts_local"])
    coords = geo["geo"].apply(lambda s: json.loads(s)["Coordinates"])
    geo["lon"], geo["lat"] = coords.str[0], coords.str[1]
    return geo


def robust_z(s: pd.Series, win: int = 61) -> pd.Series:
    """Distance from the rolling median in robust standard deviations (exploratory only)."""
    med = s.rolling(win, center=True, min_periods=10).median()
    mad = 1.4826 * (s - med).abs().rolling(win, center=True, min_periods=10).median()
    step = s.diff().abs()
    floor = 3 * step[step > 0].median()
    return (s - med) / np.maximum(mad, floor)
