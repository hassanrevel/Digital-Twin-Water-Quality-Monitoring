"""Download and verify the dataset, write the cleaned stream and exploratory figures.

Usage:
    python data.py [--force]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from water_quality_dt import config as C  # noqa: E402
from water_quality_dt import plots  # noqa: E402
from water_quality_dt.data import download, load_clean, load_raw, load_track, robust_z  # noqa: E402
from water_quality_dt.labels import natural_labels  # noqa: E402
from water_quality_dt.utils import setup_logging  # noqa: E402

log = logging.getLogger("data")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args()

    setup_logging(C.LOGS_DIR / "data.log")
    download(force=args.force)

    raw = load_raw()
    log.info("Raw rows: %d | columns: %d", *raw.shape)
    df = load_clean()

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED_DIR / "clean_stream.csv", float_format="%.6g")
    df.describe().T.round(4).to_csv(C.PROCESSED_DIR / "descriptive_statistics.csv")

    natural, nat_events = natural_labels(df)
    nat_events.to_csv(C.PROCESSED_DIR / "natural_events.csv")
    log.info("Natural events:\n%s", nat_events.to_string())

    flags = df.apply(robust_z).abs() > 8
    log.info("Exploratory outlier scan (|robust z| > 8, not used as ground truth):\n%s",
             flags.sum().sort_values(ascending=False).to_string())

    fig_dir = C.REPORTS_DIR / "figures" / "eda"
    fig_dir.mkdir(parents=True, exist_ok=True)
    geo = load_track()
    log.info("Latitude span: %.2f degrees", geo["lat"].max() - geo["lat"].min())
    plots.track(geo, fig_dir / "vessel_track")
    plots.sensors(df, fig_dir / "sensor_streams")
    plots.distributions(df, fig_dir / "sensor_distributions")
    plots.correlations(df, fig_dir / "sensor_correlations")
    plots.segments(df, fig_dir / "chronological_segments")
    log.info("Wrote %s and figures to %s", (C.PROCESSED_DIR / "clean_stream.csv").relative_to(C.ROOT),
             fig_dir.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
