"""Score the held-out test periods with the trained detectors and write metrics and figures.

Usage:
    python test.py [--seed 42]

Reads the trained models and writes metrics and figures (reports/ for seed 42,
runs/seed_<N>/ for other seeds).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from water_quality_dt import config as C  # noqa: E402
from water_quality_dt import plots  # noqa: E402
from water_quality_dt.evaluate import (alarm_level_table, detection_table, forecast_table,  # noqa: E402
                           source_table)
from water_quality_dt.features import build_windows  # noqa: E402
from water_quality_dt.models import (LSTMForecaster, fuse, iforest_score, lstm_predict,  # noqa: E402
                         lstm_score, rule_engine)
from water_quality_dt.pipeline import prepare  # noqa: E402
from water_quality_dt.utils import read_json, setup_logging, write_json  # noqa: E402

log = logging.getLogger("test")
DEVICE = "cpu"  # inference is fast and deterministic on CPU


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    dirs = C.run_dirs(args.seed)
    setup_logging(dirs["logs"] / "test.log")
    mdir = dirs["models"]
    if not (mdir / "calibration.json").exists():
        raise FileNotFoundError(f"No trained models in {mdir}. Run `python train.py --seed {args.seed}` first.")

    # Rebuild the deterministic evaluation stream and check it against training
    p = prepare(args.seed)
    exp = p.exp
    saved_events = pd.read_csv(dirs["processed"] / "test_events.csv")
    assert (pd.to_datetime(saved_events["start"], utc=True).values == exp.events["start"].values).all(), \
        "event table differs from the one used in training"

    scalers = joblib.load(mdir / "scalers.joblib")
    iforest = joblib.load(mdir / "isolation_forest.joblib")
    cal = read_json(mdir / "calibration.json")
    lstm = LSTMForecaster(len(exp.feats))
    lstm.load_state_dict(torch.load(mdir / "lstm_forecaster.pt", map_location=DEVICE))
    lstm.to(DEVICE).eval()
    residual_sd = np.array(cal["residual_sd"], dtype=np.float32)

    F = scalers.transform_features(p.features)
    V = scalers.transform_values(exp)
    w = build_windows(exp, V)
    T = w.T_test

    # Scores ---------------------------------------------------------------
    rule_hit_all, rule_detail = rule_engine(exp.stream, exp.feats)
    r_hit = rule_hit_all[T].values
    if_raw = iforest_score(iforest, F, T)
    s_if = (if_raw / cal["tau_if"]).values
    s_lstm = (lstm_score(lstm, w.X_test, w.Y_test, T, residual_sd, DEVICE) / cal["tau_lstm"]).values
    s_hyb, status = fuse(r_hit, s_if, s_lstm)
    y = exp.y_true[T].values
    log.info("Test minutes: %d | anomalous: %d (%.1f%%) | random AUC-PR = %.3f",
             len(y), y.sum(), 100 * y.mean(), y.mean())

    detectors = {
        "Threshold rules": (r_hit, r_hit.astype(float)),
        "Isolation Forest": (s_if >= 1, s_if),
        "LSTM forecaster": (s_lstm >= 1, s_lstm),
        "Hybrid (proposed)": (status > 0, np.where(r_hit, 1e6, s_hyb)),
    }

    # Metrics --------------------------------------------------------------
    results, type_table = detection_table(detectors, y, T, exp.events)
    subsets = source_table(detectors, y, exp.natural[T].values, exp.injected[T].values)
    levels = alarm_level_table(status, y, T, exp.events)
    P = lstm_predict(lstm, w.X_test, DEVICE)
    forecast = forecast_table(w.Y_test, P, w.X_test, ~y, exp.feats)

    status_names = pd.Series(np.array(C.STATUS)[status], index=T)
    truth_names = pd.Series(np.where(y, "Anomaly", "Normal"), index=T)
    confusion = pd.crosstab(status_names, truth_names).reindex(C.STATUS).fillna(0).astype(int)

    shift = {
        "if_raw_p995_val_normal": cal["tau_if"],
        "if_raw_p995_test_normal": float(np.percentile(if_raw[~y], C.CALIB_PERCENTILE)),
    }
    rule_hits = rule_detail.loc[T].sum().astype(int)

    m = dirs["metrics"]
    results.round(4).to_csv(m / "results_detection.csv")
    type_table.round(3).to_csv(m / "results_by_event_type.csv")
    subsets.round(4).to_csv(m / "results_by_source.csv")
    levels.round(4).to_csv(m / "results_alarm_levels.csv")
    forecast.round(4).to_csv(m / "results_forecast.csv")
    confusion.to_csv(m / "status_confusion.csv")
    rule_hits.to_csv(m / "rule_hits.csv", header=["test minutes"])
    pd.DataFrame({"rule_hit": r_hit, "s_if": s_if, "s_lstm": s_lstm, "score_hybrid": s_hyb,
                  "status": status_names.values, "label": y.astype(int)}, index=T
                 ).to_csv(m / "test_scores.csv", float_format="%.5g")
    write_json({
        "seed": args.seed,
        "test_minutes": int(len(y)), "anomalous_minutes": int(y.sum()), "prevalence": float(y.mean()),
        "natural_minutes": int(exp.natural[T].sum()), "injected_minutes": int(exp.injected[T].sum()),
        "thresholds": {"tau_if": cal["tau_if"], "tau_lstm": cal["tau_lstm"]},
        "distribution_shift": shift,
        "detection": results.to_dict(orient="index"),
        "alarm_levels": levels.to_dict(orient="index"),
        "by_event_type": type_table.to_dict(orient="index"),
        "by_source_f1": subsets["F1"].to_dict(orient="index"),
    }, m / "metrics.json")

    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.precision", 3):
        log.info("Detection on held-out test periods:\n%s", results)
        log.info("Event-level recall by type:\n%s", type_table)
        log.info("By ground-truth source:\n%s", subsets)
        log.info("Alarm levels (hybrid):\n%s", levels)
        log.info("Forecast accuracy on normal test minutes:\n%s", forecast)
        log.info("Status vs truth:\n%s", confusion)
        log.info("IF score 99.5th pct, normal minutes: val %.3f | test %.3f",
                 shift["if_raw_p995_val_normal"], shift["if_raw_p995_test_normal"])

    # Figures --------------------------------------------------------------
    f = dirs["figures"]
    plots.paper_detectors(results, dirs["paper"] / "fig5_real")
    plots.comparison(results, f / "detector_comparison")
    plots.pr_curves(detectors, results, y, f / "precision_recall_curves")
    plots.by_type(type_table, f / "event_recall_by_type")
    plots.status_confusion(confusion, f / "status_confusion")
    plots.forecast_example(T, w.Y_test, P, exp.feats, f / "lstm_forecast_example")
    for seg in C.TEST_SEGMENTS:
        plots.timeline(seg, T, exp.segment, exp.stream, s_if, s_lstm, status, exp.events, f / f"timeline_{seg}")
    log.info("Metrics in %s | figures in %s", m.relative_to(C.ROOT), f.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
