"""Repeat training and evaluation over several random seeds and summarise mean +/- std.

The seed controls event injection (placement, magnitude and the drifting sensor),
LSTM initialisation and batch order, and Isolation Forest subsampling.

Usage (from the repository root):
    PYTHONPATH=src python -m water_quality_dt.multiseed [--seeds 42 43 44 45 46]
or
    make seeds

Seed 42 uses the main output folders; other seeds write to runs/seed_<N>/ (not tracked
by git). The aggregated tables are written to reports/multi_seed/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pandas as pd

from . import config as C

METRICS = ["Precision", "Recall", "F1", "AUC-PR", "Event recall", "Mean delay (min)", "False alarms / day"]


def run(script: str, seed: int) -> None:
    subprocess.run([sys.executable, str(C.ROOT / script), "--seed", str(seed)], check=True,
                   stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--skip-existing", action="store_true", help="reuse metrics that already exist")
    args = ap.parse_args()

    det, lvl, typ = [], [], []
    for seed in args.seeds:
        mdir = C.run_dirs(seed)["metrics"]
        if not (args.skip_existing and (mdir / "metrics.json").exists()):
            print(f"seed {seed}: training and evaluating", flush=True)
            run("train.py", seed)
            run("test.py", seed)
        det.append(pd.read_csv(mdir / "results_detection.csv").assign(seed=seed))
        lvl.append(pd.read_csv(mdir / "results_alarm_levels.csv").assign(seed=seed))
        typ.append(pd.read_csv(mdir / "results_by_event_type.csv", index_col=0).drop(columns="n")
                   .rename_axis("Event type").reset_index().assign(seed=seed))

    out = C.REPORTS_DIR / "multi_seed"
    out.mkdir(parents=True, exist_ok=True)
    det, lvl, typ = pd.concat(det), pd.concat(lvl), pd.concat(typ)
    det.to_csv(out / "detection_all_seeds.csv", index=False)
    lvl.to_csv(out / "alarm_levels_all_seeds.csv", index=False)
    typ.to_csv(out / "by_event_type_all_seeds.csv", index=False)

    order = list(det["Model"].unique())
    summary = det.groupby("Model", sort=False)[METRICS].agg(["mean", "std"]).reindex(order)
    summary.round(4).to_csv(out / "detection_mean_std.csv")
    lvl_summary = (lvl.groupby("Alarm at", sort=False)
                   [["Precision", "Recall", "F1", "Event recall", "False alarms / day"]].agg(["mean", "std"]))
    lvl_summary.round(4).to_csv(out / "alarm_levels_mean_std.csv")
    typ.drop(columns="seed").groupby("Event type").mean().round(3).to_csv(out / "by_event_type_mean.csv")

    f1 = det.pivot(index="seed", columns="Model", values="F1")
    wins = {m: int((f1["Hybrid (proposed)"] > f1[m]).sum()) for m in f1.columns if m != "Hybrid (proposed)"}
    with open(out / "summary.json", "w") as f:
        json.dump({"seeds": args.seeds, "hybrid_f1_higher_in_n_seeds": wins,
                   "f1_by_seed": f1.round(4).to_dict(orient="index")}, f, indent=2)

    with pd.option_context("display.width", 200, "display.precision", 3, "display.max_columns", 20):
        print(summary)
        print(lvl_summary)
    print(f"Tables written to {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
