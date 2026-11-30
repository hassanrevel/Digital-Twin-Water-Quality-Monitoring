<div align="center">

# Digital Twin Water-Quality Monitoring

**Hybrid AI anomaly detection for the AI Layer of a Digital Twin water-quality monitoring framework,
evaluated on real marine sensor data.**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/data-10.5281%2Fzenodo.18177103-1682D4)](https://doi.org/10.5281/zenodo.18177103)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

This repository contains the code, data, trained models, logs and figures for the real-data evaluation of the
AI Layer in *An Advanced Digital Twin (DT)-Driven Framework for Intelligent Water Quality Monitoring, Assessment,
and Predictive Modelling*. The framework mirrors each monitoring station as a virtual station and assigns it one of
four statuses, **Normal**, **Watch**, **Warning** or **Critical**, by fusing three detectors:

| Detector | Input | What it captures |
|---|---|---|
| **Rule engine** | Raw sensor values | Physically implausible readings and named hazards (salinity, turbidity and dissolved-oxygen limits, temperature jumps, frozen sensors) |
| **Isolation Forest** | 24 causal features | Multivariate departures from normal behaviour, including gradual drift |
| **LSTM forecaster** | 30-minute windows of 8 sensors | Abrupt departures from the one-step-ahead forecast |
| **Hybrid fusion** | All of the above | $S = \max(s_\mathrm{IF}/\tau_\mathrm{IF},\ s_\mathrm{LSTM}/\tau_\mathrm{LSTM})$; any rule violation escalates to Critical |

The experiment is fully scripted: one command downloads and verifies the data, and two more train and evaluate
every model. With the pinned environment the results are bit-identical to the original research notebook.

## Contents

- [Results](#results)
- [Quick start](#quick-start)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)
- [Dataset and citation](#dataset-and-citation)

## Results

Held-out test periods: **2,099 minutes**, of which **537 (25.6%)** are anomalous: 4 natural flow-interruption
events (119 min) and 10 injected events (418 min). A random detector scores AUC-PR = 0.256.

### Reference run (seed 42)

| Model | Precision | Recall | F1 | AUC-PR | Events detected | Mean delay (min) | False alarms / day |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Threshold rules | **0.988** | 0.153 | 0.265 | 0.368 | 6 / 14 | 6.8 | **0.9** |
| Isolation Forest | 0.553 | 0.562 | 0.558 | 0.612 | 12 / 14 | 7.0 | 224.9 |
| LSTM forecaster | 0.622 | 0.190 | 0.291 | 0.447 | 8 / 14 | **2.3** | 57.2 |
| **Hybrid (proposed)** | 0.566 | **0.657** | **0.608** | **0.691** | **14 / 14** | 6.6 | 249.8 |

<p align="center">
  <img src="reports/figures/evaluation/detector_comparison.png" width="85%" alt="Detector comparison">
</p>

### Robustness over five seeds

The seed controls event injection (placement, magnitude, drifting sensor), LSTM initialisation and batch order,
and Isolation Forest subsampling. Mean ± standard deviation over seeds 42 to 46:

| Model | Precision | Recall | F1 | AUC-PR | Event recall | False alarms / day |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Threshold rules | 0.993 ± 0.007 | 0.162 ± 0.027 | 0.278 ± 0.040 | 0.377 ± 0.020 | 0.46 ± 0.04 | 0.6 ± 0.5 |
| Isolation Forest | 0.535 ± 0.026 | 0.544 ± 0.028 | 0.539 ± 0.023 | 0.606 ± 0.022 | 0.83 ± 0.04 | 237.4 ± 17.9 |
| LSTM forecaster | 0.625 ± 0.083 | 0.254 ± 0.098 | 0.346 ± 0.066 | 0.506 ± 0.049 | 0.64 ± 0.05 | 87.1 ± 72.7 |
| **Hybrid (proposed)** | 0.530 ± 0.039 | 0.635 ± 0.052 | 0.576 ± 0.034 | 0.671 ± 0.031 | 0.96 ± 0.04 | 283.5 ± 46.5 |

The hybrid has the highest F1 and AUC-PR in every one of the five seeds. Seed 42 is a favourable draw:
the hybrid detects all 14 events in two of the five seeds and 13 of 14 in the other three.

### Key observations

- **The detectors are complementary.** In the reference run only the rule engine detects stuck sensors, and only
  the Isolation Forest detects gradual drift and algal-bloom signatures. Over five seeds, the hybrid detects every
  instance of five of the six event types; sensor drift is the hardest (0.7 event recall).
- **The LSTM does not beat persistence at a one-minute horizon.** Its R² is slightly below that of repeating the last
  value on every sensor (see `reports/metrics/results_forecast.csv`). Its contribution is the fastest
  response to abrupt changes.
- **False alarms are the main limitation.** Thresholds are calibrated on a quiet eight-hour validation block. The
  99.5th percentile of the Isolation Forest score on normal minutes is 0.54 during validation but 0.70 during
  testing, a shift caused by the moving platform and post-interruption sensor recovery. Alarming at
  **Warning or higher** gives precision 0.875 and 17.5 false alarms per day, while detecting 10 of 14 events
  (0.883 ± 0.024 and 16.7 ± 2.8 over five seeds). This operating point was examined after the test results were
  available and is not a tuned configuration.

<p align="center">
  <img src="reports/figures/evaluation/timeline_test_post.png" width="95%" alt="Test-period timeline">
  <br><em>Sensor data, calibrated detector scores and the resulting Digital Twin status for the second test period.
  Red: natural flow interruptions. Orange: injected events.</em>
</p>

## Quick start

Requires Python 3.10 or newer. Tested on macOS (Apple M2) with Python 3.12.

```bash
git clone https://github.com/hassanrevel/Digital-Twin-Water-Quality-Monitoring.git
cd Digital-Twin-Water-Quality-Monitoring
python3.12 -m venv .venv && source .venv/bin/activate   # any Python 3.10+
pip install -r requirements.txt
```

The same setup is available as `make install PYTHON=python3.12`.

Run the full pipeline:

```bash
python data.py     # download and verify the dataset, write the cleaned stream and exploratory figures
python train.py    # fit scalers, Isolation Forest and LSTM; calibrate thresholds; save models and logs
python test.py     # score the held-out periods; write metrics and figures
```

or, equivalently, `make all`. The five-seed study runs with `make seeds`. The complete run (data, training and evaluation) takes about
20 seconds on an Apple M2 CPU.

| Option | Script | Default | Description |
|---|---|---|---|
| `--seed` | `train.py`, `test.py` | `42` | Seed for event injection, LSTM initialisation and Isolation Forest |
| `--device` | `train.py` | `cpu` | `cpu`, `mps` (Apple GPU), `cuda` or `auto` |
| `--seeds` | `make seeds` | `42 43 44 45 46` | Seeds of the multi-seed study |

> [!NOTE]
> The LSTM has 54,568 parameters and trains on 1,650 windows, so the Apple GPU (`--device mps`) offers no speed-up
> (7.9 s vs 6.7 s on CPU for the full training run on an M2). MPS kernels are also not bit-identical to CPU
> kernels, so an MPS run gives slightly different LSTM numbers. CPU is the reference device for all reported results.

## Method

```mermaid
flowchart LR
    A[OpenMarineStream v1.0<br/>9 sensors, 1-min] --> B[Clean<br/>1-min grid, gap fill]
    B --> C[Natural labels<br/>flow &lt; 8 L/min]
    B --> D[Chronological split]
    D --> E[Inject 5 event types<br/>into test periods]
    C --> F
    E --> F[Evaluation stream<br/>Flow hidden from detectors]
    F --> G1[Rule engine]
    F --> G2[Causal features<br/>→ Isolation Forest]
    F --> G3[30-min windows<br/>→ LSTM forecaster]
    G2 & G3 --> H[Calibrate τ on normal<br/>validation minutes]
    G1 & H --> I[Fusion →<br/>Normal / Watch / Warning / Critical]
```

**Data.** [OpenMarineStream v1.0](https://doi.org/10.5281/zenodo.18177103): 4,315 one-minute records from a
FerryBox-type flow-through system on a moving vessel, 28 to 30 October 2021 (UTC). Nine sensors: three water
temperature probes, turbidity, flow rate, dissolved-oxygen concentration and saturation, conductivity and salinity.
The dataset has no anomaly labels and no pH sensor, and the vessel covers about 3.8° of latitude.

**Ground truth.**
- *Natural events:* minutes with flow rate below 8 L/min, extended 2 min before and 20 min after (4 events,
  119 min). The flow rate is withheld from every detector.
- *Injected events:* five types added to real test-period data, one per test period each, with magnitudes of 3 to
  8 robust standard deviations of the training data, at least 30 min from any natural event.

| Event type | Affected sensors | Profile | Duration (min) |
|---|---|---|:---:|
| Heavy rainfall | Turbidity ↑, salinity ↓, conductivity ↓ | Rise, plateau, fall | 30–50 |
| Industrial discharge | Conductivity ↑, dissolved oxygen ↓, turbidity ↑ | Abrupt step | 15–25 |
| Algal bloom | Dissolved oxygen ↓, temperatures ↑ | Smooth bump | 40–80 |
| Sensor drift | One random sensor | Linear drift | 45–90 |
| Stuck sensor / outage | All sensors frozen | Flat line | 15–30 |

**Chronological split (UTC).** Test (pre) 28 Oct 00:00–18:00 · Train 28 Oct 18:00 – 29 Oct 22:00 ·
Validation 29 Oct 22:00 – 30 Oct 06:00 · Test (post) 30 Oct 06:00 – 31 Oct 00:00. Data is never shuffled across
time, and features, scalers and thresholds use no test-period data.

**Models.**
- *Isolation Forest:* 300 trees, 256 samples per tree, on 24 causal features (deviation from the 60-min rolling
  median, first difference and 15-min rolling standard deviation of each sensor), robustly scaled on the 1,671
  normal training minutes.
- *LSTM forecaster:* 2 layers × 64 units, dropout 0.2, dense head 64–32–8; predicts the next minute as a residual on
  the last observed value. Huber loss, AdamW (lr 1e-3, weight decay 1e-4), batch 64, learning rate halved on
  plateau, gradient clipping at 1.0, early stopping with patience 10 (best epoch 12, stopped at 22).
- *Calibration:* each score is divided by its 99.5th percentile on normal validation minutes; scores are smoothed
  with a 5-minute trailing mean.

## Repository structure

```
├── README.md
├── LICENSE
├── Makefile                      # make install | data | train | test | all | seeds | clean
├── pyproject.toml
├── requirements.txt              # pinned versions
│
├── data.py                       # 1. download + verify data, clean stream, EDA figures
├── train.py                      # 2. fit scalers, Isolation Forest, LSTM; calibrate thresholds
├── test.py                       # 3. evaluate on the held-out periods; metrics and figures
│
├── src/water_quality_dt/         # library code used by the three scripts
│   ├── config.py                 # every experimental setting and path
│   ├── data.py                   # download, checksums, cleaning, GPS track
│   ├── labels.py                 # segments, natural events, event injection
│   ├── features.py               # causal features, robust scaling, LSTM windows
│   ├── models.py                 # rule engine, Isolation Forest, LSTM, fusion
│   ├── evaluate.py               # point-wise, event-level and operational metrics
│   ├── plots.py                  # paper and diagnostic figures
│   ├── pipeline.py               # deterministic preparation shared by train and test
│   ├── multiseed.py              # multi-seed study and mean ± std summary
│   └── utils.py                  # logging, seeding, run metadata
│
├── data/
│   ├── raw/                      # OpenMarineStream v1.0 (CC BY 4.0), unchanged
│   └── processed/                # cleaned stream, labelled evaluation stream, event table
├── models/                       # LSTM weights, Isolation Forest, scalers, calibration
├── logs/                         # data/train/test logs, LSTM history, run_config.json
├── reports/
│   ├── metrics/                  # CSV + JSON results of the reference run
│   ├── multi_seed/               # per-seed results and mean ± std tables
│   └── figures/
│       ├── eda/                  # exploratory figures
│       ├── evaluation/           # evaluation figures
│       └── paper/                # figures used in the paper (PDF + PNG)
└── notebooks/
    └── Research.ipynb            # original exploratory notebook (Google Colab)
```

All committed outputs belong to the reference run (seed 42). Extra seeds of the multi-seed study are written to
`runs/`, which is not tracked; their results are aggregated in `reports/multi_seed/`.

## Reproducibility

- **Determinism.** A single seed drives all randomness. On CPU, rerunning `train.py` and `test.py` reproduces every
  metric exactly.
- **Pinned environment.** `requirements.txt` pins pandas 2.2.3 and scikit-learn 1.6.1, the versions of the original
  Colab environment. Newer versions also run but change the Isolation Forest results in the third decimal place
  (for example, F1 0.559 instead of 0.558), because of small numerical differences between library versions.
- **Run metadata.** Each run writes `logs/run_config.json` with all hyperparameters, sample counts,
  training times and package versions.
- **Data integrity.** `data.py` verifies the MD5 checksums published on Zenodo.

## Limitations

- The dataset covers about three days from a single moving platform, not several fixed coastal stations, and it
  contains no pH sensor.
- The natural ground truth consists of instrument flow interruptions. Pollution events are represented only by
  injected events.
- Thresholds are calibrated on a single eight-hour period, so they do not adapt to distribution shift, which leads to
  a high false-alarm rate at the Watch level.
- The LSTM is evaluated at a one-minute horizon only, where persistence is a strong baseline.
- System-level measurements of the framework (MQTT latency, database throughput, scalability) are not part of this
  repository.

## Dataset and citation

This work uses **OpenMarineStream v1.0** by S. M. Orokpo, released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw files in `data/raw` are redistributed unchanged.

```bibtex
@dataset{orokpo_2026_openmarinestream,
  author    = {Orokpo, Samuel Moses},
  title     = {{OpenMarineStream v1.0: Raw Multi-Sensor Marine Time Series for Online Anomaly Detection}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0},
  doi       = {10.5281/zenodo.18177103}
}
```

If you use this code, please cite the accompanying paper (manuscript in preparation):

```bibtex
@unpublished{imtiaz_dt_water_quality,
  author = {Imtiaz, Muhammad Aakash and Jamil, Muhammad and Kavak, Adnan},
  title  = {An Advanced Digital Twin ({DT})-Driven Framework for Intelligent Water Quality Monitoring,
            Assessment, and Predictive Modelling},
  note   = {Manuscript in preparation}
}
```

## License

The code is released under the [MIT License](LICENSE). The dataset remains under CC BY 4.0.
