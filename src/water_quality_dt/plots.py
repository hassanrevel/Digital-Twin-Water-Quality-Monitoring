"""Figures: paper figures (column width, PDF + PNG) and diagnostic figures (PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import precision_recall_curve, precision_score, recall_score  # noqa: E402

from . import config as C  # noqa: E402

BLUE = "#2b70c9"
GREY = "#a3a39b"
LIGHT = "#d9dad6"
DARK = "#5a5a5a"

PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}


def _save(fig, path: Path, pdf: bool = False):
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=200)
    if pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _time_axis(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))


def _shade(ax, events):
    for _, r in events.iterrows():
        color = "tab:red" if r["type"] == "natural_flow_stop" else "tab:orange"
        ax.axvspan(r["start"], r["end"], color=color, alpha=0.25, lw=0)


# ---------------------------------------------------------------------------
# Paper figures
# ---------------------------------------------------------------------------
def paper_training(hist: pd.DataFrame, best_epoch: int, best_loss: float, out: Path):
    """Fig. 4: LSTM training and validation loss."""
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.5, 2.0))
        ax.plot(hist.epoch, hist.train_loss, "-o", c=GREY, ms=3, lw=1.4, label="Training")
        ax.plot(hist.epoch, hist.val_loss, "-o", c=BLUE, ms=3, lw=1.4, label="Validation")
        ax.axvline(best_epoch, ls="--", c=DARK, lw=1)
        ax.annotate(f"best epoch {best_epoch}\n(val. {best_loss:.4f})",
                    xy=(best_epoch, best_loss), xycoords="data",
                    xytext=(0.33, 0.97), textcoords="axes fraction", va="top", ha="center",
                    fontsize=7.5, arrowprops=dict(arrowstyle="-", color=DARK, lw=0.7))
        last = int(hist.epoch.max())
        ticks = sorted({1, *range(5, last + 1, 5), last})
        ax.set_xticks(ticks)
        ax.set(xlabel="Epoch", ylabel="Huber loss")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.36))
        _save(fig, out, pdf=True)


def paper_detectors(results: pd.DataFrame, out: Path):
    """Fig. 5: precision, recall and F1 per detector on held-out real data."""
    labels = {"Threshold rules": "Threshold\nrules", "Isolation Forest": "Isolation\nForest",
              "LSTM forecaster": "LSTM\nforecaster", "Hybrid (proposed)": "Hybrid\n(proposed)"}
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.5, 2.1))
        x = np.arange(len(results)) * 1.05
        w = 0.3
        for k, (col, color, name) in enumerate([("Precision", LIGHT, "Precision"),
                                                ("Recall", GREY, "Recall"),
                                                ("F1", BLUE, "F1-score")]):
            bars = ax.bar(x + (k - 1) * w, results[col], w, color=color, label=name)
            for b, v in zip(bars, results[col]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center",
                        va="bottom", fontsize=5.6, fontweight="bold" if col == "F1" else "normal")
        ax.set_xticks(x, [labels.get(i, i) for i in results.index])
        ax.set(ylim=(0, 1.15), ylabel="Score")
        ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.1),
                  handlelength=1.6, columnspacing=1.2)
        ax.tick_params(axis="x", length=0)
        _save(fig, out, pdf=True)


# ---------------------------------------------------------------------------
# Data and exploratory figures
# ---------------------------------------------------------------------------
def track(geo: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(geo["lon"], geo["lat"], c=np.arange(len(geo)), s=4, cmap="viridis")
    ax.set(title="Vessel track (colour = time)", xlabel="Longitude", ylabel="Latitude")
    fig.colorbar(sc, label="Minutes since start")
    fig.tight_layout()
    _save(fig, out)


def sensors(df: pd.DataFrame, out: Path):
    cols = df.columns.tolist()
    fig, axes = plt.subplots(len(cols), 1, figsize=(14, 1.8 * len(cols)), sharex=True)
    for ax, col in zip(axes, cols):
        ax.plot(df.index, df[col], lw=0.7)
        ax.set_ylabel(col, rotation=0, ha="right", va="center", fontsize=8)
    _time_axis(axes[-1])
    axes[0].set_title("All sensor streams (1-minute resolution)")
    fig.tight_layout()
    _save(fig, out)


def distributions(df: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(3, 3, figsize=(14, 9))
    for ax, col in zip(axes.flat, df.columns):
        lo, hi = df[col].quantile([0.01, 0.99])
        sns.histplot(df[col].clip(lo, hi), bins=50, ax=ax, kde=True)
        ax.set_title(col)
        ax.set_xlabel("")
    fig.suptitle("Sensor value distributions (1st to 99th percentile)", fontweight="bold")
    fig.tight_layout()
    _save(fig, out)


def correlations(df: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(df.corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
    ax.set_title("Spearman correlation between sensors")
    fig.tight_layout()
    _save(fig, out)


def segments(df: pd.DataFrame, out: Path):
    colors = {"test_pre": "tab:purple", "train": "tab:green", "val": "tab:blue", "test_post": "tab:purple"}
    fig, ax = plt.subplots(figsize=(14, 2.5))
    ax.plot(df.index, df["SEB45_Salinity"].clip(lower=30), lw=0.7, c="k")
    for name, (start, end) in C.SEGMENTS.items():
        ax.axvspan(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), color=colors[name], alpha=0.15)
        ax.text(pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=1), ax.get_ylim()[1], name,
                va="top", fontsize=9, fontweight="bold", color=colors[name])
    _time_axis(ax)
    ax.set(title="Chronological segments (salinity shown for reference)", ylabel="Salinity")
    fig.tight_layout()
    _save(fig, out)


def evaluation_stream(stream: pd.DataFrame, events: pd.DataFrame, out: Path):
    cols = ["C3_Turbidity", "SEB45_Salinity", "Optode_Concentration", "C3_Temperature"]
    fig, axes = plt.subplots(4, 1, figsize=(14, 8), sharex=True)
    for ax, col in zip(axes, cols):
        lo, hi = stream[col].quantile([0.005, 0.995])
        ax.plot(stream.index, stream[col].clip(lo, hi), lw=0.6)
        _shade(ax, events)
        ax.set_ylabel(col, fontsize=8)
    _time_axis(axes[-1])
    axes[0].set_title("Evaluation stream: natural events (red) and injected events (orange)")
    fig.tight_layout()
    _save(fig, out)


# ---------------------------------------------------------------------------
# Training and evaluation figures
# ---------------------------------------------------------------------------
def training_curves(hist: pd.DataFrame, best_epoch: int, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(hist.epoch, hist.train_loss, label="Train")
    axes[0].plot(hist.epoch, hist.val_loss, label="Validation")
    axes[0].axvline(best_epoch, ls="--", c="grey", label=f"Best epoch ({best_epoch})")
    axes[0].set(title="LSTM loss", xlabel="Epoch", ylabel="Huber loss", yscale="log")
    axes[0].legend()
    axes[1].plot(hist.epoch, hist.lr, c="tab:green")
    axes[1].set(title="Learning rate schedule", xlabel="Epoch", ylabel="Learning rate", yscale="log")
    fig.tight_layout()
    _save(fig, out)


def forecast_example(T, Y, P, feats, out: Path, sensor="Optode_Saturation", n=600):
    i = feats.index(sensor)
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.plot(T[:n], Y[:n, i], lw=1, label="Observed")
    ax.plot(T[:n], P[:n, i], lw=1, ls="--", label="LSTM forecast")
    _time_axis(ax)
    ax.set(title=f"LSTM one-step forecast vs observed: {sensor} (first 10 test hours, scaled)",
           ylabel="Scaled value")
    ax.legend()
    fig.tight_layout()
    _save(fig, out)


def comparison(results: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    results[["Precision", "Recall", "F1", "AUC-PR", "Event recall"]].plot.bar(ax=ax, rot=0, width=0.8)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=1)
    ax.set(ylim=(0, 1.12), ylabel="Score", xlabel="", title="Detector comparison on held-out test periods")
    ax.legend(ncol=5, loc="upper left", fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def pr_curves(detectors: dict, results: pd.DataFrame, y: np.ndarray, out: Path):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (pred, score) in detectors.items():
        if name == "Threshold rules":
            ax.scatter(recall_score(y, pred), precision_score(y, pred), s=60, marker="D", label=name, zorder=3)
            continue
        p, r, _ = precision_recall_curve(y, score)
        ax.plot(r, p, lw=1.5, label=f"{name} (AUC-PR {results.loc[name, 'AUC-PR']:.2f})")
    ax.axhline(y.mean(), ls=":", c="grey", label=f"Random ({y.mean():.2f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out)


def by_type(type_table: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.heatmap(type_table.drop(columns="n", errors="ignore"), annot=True, fmt=".2f", cmap="Greens",
                vmin=0, vmax=1, cbar=False, ax=ax)
    ax.set(title="Event-level recall by event type", xlabel="", ylabel="")
    fig.tight_layout()
    _save(fig, out)


def status_confusion(confusion: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set(title="Digital Twin status vs ground truth", xlabel="Ground truth", ylabel="Status")
    fig.tight_layout()
    _save(fig, out)


def timeline(seg_name, T, segment, stream, s_if, s_lstm, status, events, out: Path):
    m = (segment[T] == seg_name).values
    t = T[m]
    fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1]})
    axes[0].plot(t, stream.loc[t, "SEB45_Salinity"].clip(lower=30), lw=0.7, label="Salinity")
    ax2 = axes[0].twinx()
    ax2.plot(t, stream.loc[t, "Optode_Saturation"], lw=0.7, c="tab:green", label="DO saturation")
    axes[0].set_ylabel("Salinity")
    ax2.set_ylabel("DO sat (%)")
    axes[1].plot(t, np.minimum(s_if[m], 10), lw=0.8, label="Isolation Forest")
    axes[1].plot(t, np.minimum(s_lstm[m], 10), lw=0.8, label="LSTM")
    axes[1].axhline(1, c="k", ls="--", lw=0.8)
    axes[1].set_ylabel("Calibrated score")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].scatter(t, status[m], c=status[m], cmap="RdYlGn_r", vmin=0, vmax=3, s=5)
    axes[2].set_yticks(range(4))
    axes[2].set_yticklabels(C.STATUS, fontsize=8)
    for ax in axes:
        _shade(ax, events[events.segment == seg_name])
    _time_axis(axes[-1])
    axes[0].set_title(f"{seg_name}: data, scores and Digital Twin status "
                      "(red = natural event, orange = injected event)")
    fig.tight_layout()
    _save(fig, out)
