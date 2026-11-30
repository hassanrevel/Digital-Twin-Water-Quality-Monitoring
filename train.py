"""Fit the scalers, the Isolation Forest and the LSTM forecaster, then calibrate thresholds.

Usage:
    python train.py [--seed 42] [--device cpu|mps|cuda|auto]

The reference seed (42) writes to models/, logs/, data/processed/ and reports/.
Other seeds write to runs/seed_<N>/.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from water_quality_dt import config as C  # noqa: E402
from water_quality_dt import plots  # noqa: E402
from water_quality_dt.features import build_windows, Scalers  # noqa: E402
from water_quality_dt.models import (LSTMForecaster, iforest_score, lstm_predict, lstm_score,  # noqa: E402
                         make_iforest, n_params, resolve_device, train_lstm)
from water_quality_dt.pipeline import prepare, save_processed  # noqa: E402
from water_quality_dt.utils import environment, seed_everything, setup_logging, write_json  # noqa: E402

log = logging.getLogger("train")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--device", default="cpu", help="cpu (reference), mps, cuda or auto")
    args = ap.parse_args()

    dirs = C.run_dirs(args.seed)
    setup_logging(dirs["logs"] / "train.log")
    device = resolve_device(args.device)
    seed_everything(args.seed)
    log.info("Seed %d | device %s", args.seed, device)
    t_start = time.time()

    # Data, ground truth and features -------------------------------------
    p = prepare(args.seed)
    exp, mask = p.exp, p.fit_mask
    save_processed(p, dirs["processed"])

    scalers = Scalers.fit(exp, p.features, mask)
    F = scalers.transform_features(p.features)
    V = scalers.transform_values(exp)
    w = build_windows(exp, V)
    log.info("Windows: train %d | val %d | test %d | input %s",
             len(w.X_train), len(w.X_val), len(w.X_test), w.X_train.shape[1:])

    # Isolation Forest -----------------------------------------------------
    iforest = make_iforest(args.seed)
    t0 = time.time()
    iforest.fit(F[mask])
    if_seconds = time.time() - t0
    log.info("Isolation Forest trained on %d samples in %.2fs", int(mask.sum()), if_seconds)

    # LSTM forecaster ------------------------------------------------------
    lstm = LSTMForecaster(len(exp.feats)).to(device)
    log.info("LSTM parameters: %d", n_params(lstm))
    val_normal = ~exp.y_true[w.T_val].values
    hist, summary = train_lstm(lstm, w.X_train, w.Y_train,
                               w.X_val[val_normal], w.Y_val[val_normal], device)

    # Calibration on normal validation minutes -----------------------------
    residual_sd = (w.Y_train - lstm_predict(lstm, w.X_train, device)).std(axis=0) + 1e-6
    val_idx = w.T_val[val_normal]
    thr_if = float(np.percentile(iforest_score(iforest, F, w.T_val)[val_idx], C.CALIB_PERCENTILE))
    thr_lstm = float(np.percentile(lstm_score(lstm, w.X_val, w.Y_val, w.T_val, residual_sd, device)[val_idx],
                                   C.CALIB_PERCENTILE))
    log.info("Thresholds (%.1fth pct of normal validation): IF %.4f | LSTM %.4f",
             C.CALIB_PERCENTILE, thr_if, thr_lstm)

    # Save -----------------------------------------------------------------
    torch.save(lstm.cpu().state_dict(), dirs["models"] / "lstm_forecaster.pt")
    joblib.dump(iforest, dirs["models"] / "isolation_forest.joblib", compress=3)
    joblib.dump(scalers, dirs["models"] / "scalers.joblib")
    calibration = {"tau_if": thr_if, "tau_lstm": thr_lstm,
                   "residual_sd": residual_sd.tolist(), "feats": exp.feats,
                   "feature_cols": p.features.columns.tolist(), "percentile": C.CALIB_PERCENTILE}
    write_json(calibration, dirs["models"] / "calibration.json")

    hist.to_csv(dirs["logs"] / "lstm_history.csv", index=False)
    plots.training_curves(hist, summary["best_epoch"], dirs["figures"] / "lstm_training_curves")
    plots.paper_training(hist, summary["best_epoch"], summary["best_val_loss"], dirs["paper"] / "fig4_training")
    plots.evaluation_stream(exp.stream, exp.events, dirs["figures"] / "evaluation_stream")

    write_json({
        "seed": args.seed,
        "device": device,
        "counts": {"natural_minutes": int(exp.natural.sum()), "natural_events": len(exp.nat_events),
                   "fit_minutes": int(mask.sum()), "train_windows": len(w.X_train),
                   "val_windows": len(w.X_val), "test_windows": len(w.X_test),
                   "lstm_parameters": n_params(lstm)},
        "isolation_forest_seconds": if_seconds,
        "lstm": summary,
        "total_seconds": time.time() - t_start,
        "config": {k: getattr(C, k) for k in dir(C) if k.isupper() and not k.endswith("_DIR") and k != "ROOT"},
        "environment": environment(),
    }, dirs["logs"] / "run_config.json")
    log.info("Done in %.1fs. Models in %s", time.time() - t_start, dirs["models"].relative_to(C.ROOT))


if __name__ == "__main__":
    main()
