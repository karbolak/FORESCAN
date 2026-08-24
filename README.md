# FORESCAN

**Early-warning cognitive overload forecasting from pupillometry, with budget-aware trigger policies.**

FORESCAN treats pupil dynamics as a prospective time-series prediction problem: clean the physiological signal, identify overload onsets, estimate near-future risk, and turn that risk into sparse alerts under operational constraints.

<p align="center">
  <img src="assets/pupil_preprocessing_example.png" alt="Pupil preprocessing example" width="780">
</p>

## What this project demonstrates

- End-to-end physiological time-series preprocessing: artifact masking, interpolation, smoothing, normalization, and sliding windows.
- A controlled comparison between **logistic regression** on engineered features and a **Temporal Convolutional Network (TCN)** on raw windows.
- **Leave-one-subject-out validation** to measure generalization to unseen people.
- Explicit separation between **model quality** (AUC-PR) and **alert quality** (early recall, lead time, trigger rate).
- Three alerting strategies: threshold + cooldown, risk hysteresis, and budget-ranked triggers.
- Reproducible experiment settings and a linked technical report.

## Key result

The strongest configuration was **logistic regression + threshold triggering**. Across three held-out subjects it reached a mean **AUC-PR of 0.297**, compared with **0.099** for a reactive slope baseline (`+0.198`). It detected **46.2%** of overload episodes before onset, with roughly **2.4 s median lead time** at **2.14 triggers/min**.

| Model | Trigger policy | AUC-PR | Early recall | Triggers/min |
|---|---|---:|---:|---:|
| Logistic Regression | Threshold | **0.297** | **0.462** | 2.14 |
| Logistic Regression | Hysteresis | 0.297 | 0.088 | **0.51** |
| Logistic Regression | Budget-ranked | 0.297 | 0.003 | 2.01 |
| TCN | Threshold | 0.180 | 0.347 | 1.25 |
| TCN | Hysteresis | 0.180 | 0.103 | **0.13** |
| TCN | Budget-ranked | 0.180 | 0.003 | 2.01 |

The main practical lesson is that a better risk ranking does not automatically produce a better alert stream: trigger-policy design materially changes recall and activation rate.

<p align="center">
  <img src="assets/reported_auc_pr.png" alt="Mean AUC-PR across held-out subjects" width="650">
</p>

> **Scope:** this is a small-sample proof of concept (three subjects), not a production or clinical system. The value of the project is the forecasting/evaluation pipeline and the engineering trade-offs it exposes.

## Pipeline

```mermaid
flowchart LR
    A[Raw pupil diameter] --> B[Mask blinks + low confidence]
    B --> C[Linear interpolation]
    C --> D[Gaussian smoothing]
    D --> E[Per-subject z-score]
    E --> F[5 s windows / 1 s step]
    F --> G1[Engineered features -> Logistic Regression]
    F --> G2[Raw sequence -> TCN]
    G1 --> H[Risk of upcoming overload]
    G2 --> H
    H --> I{Trigger policy}
    I --> J[Threshold + cooldown]
    I --> K[Risk hysteresis]
    I --> L[Budget-ranked]
    J --> M[Early recall / lead time / triggers per min]
    K --> M
    L --> M
```

### Overload-event definition

The final target definition uses **hysteresis on normalized pupil diameter**: an episode enters above the 95th percentile and exits below the 90th percentile. Short episodes are removed, nearby events are merged, and a slope gate can reject flat high plateaus. Windows are labeled as early-warning positives when an overload onset falls inside the future prediction interval.

## Dataset

The evaluation uses the public **OpenNeuro Digit Span dataset (`ds003838`)**, which contains pupillometry recorded during a working-memory task. The reported experiment uses `sub-013`, `sub-026`, and `sub-033`.

Dataset: https://openneuro.org/datasets/ds003838

The raw dataset is intentionally not committed here; place it at `./ds003838` (or pass another path with `--root`).

## Quick start

### 1. Install

For the core logistic-regression pipeline:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For TCN experiments too:

```bash
pip install -r requirements-tcn.txt
```

### 2. Run the reported LOSO configuration

```bash
python src/forescan_pipeline.py \
  --root ./ds003838 \
  --model both \
  --subs sub-013 sub-033 sub-026 \
  --loso \
  --val_time_frac 0.2 \
  --win_s 5.0 \
  --step_s 1.0 \
  --horizon_s 2.5 \
  --early_window_s 2.0 \
  --high_percentile 95 \
  --low_percentile 90 \
  --slope_gate \
  --cooldown_s 10 \
  --budget_tpm 6 \
  --epochs 20 \
  --lr 3e-4 \
  --seed 0 \
  --output_dir outputs/reproduction
```

For a faster classical-model run, use `--model logreg` and install only `requirements.txt`.

## Repository structure

```text
.
├── src/forescan_pipeline.py        # final LOSO forecasting + trigger evaluation pipeline
├── scripts/visualize_pupil.py      # preprocessing visualization helper
├── tests/test_pipeline.py          # dataset-free smoke/unit tests
├── results/                        # reported summary metrics
├── assets/                         # README figures
├── docs/
│   ├── forescan_report.pdf         # technical report
│   └── engineering_notes.md        # design decisions and lessons learned
├── REPRODUCIBILITY.md              # exact experiment setup
├── requirements.txt                # core dependencies
└── requirements-tcn.txt            # optional TCN dependency
```

## Technical report

For the full methodology, evaluation details, and discussion, see the **[FORESCAN technical report](docs/forescan_report.pdf)**.

## Design choices worth highlighting

**Why AUC-PR?** Early-warning positives are rare, so precision-recall performance is more informative than plain accuracy.

**Why subject-held-out evaluation?** Physiological signals can carry strong person-specific patterns. LOSO evaluation tests whether the pipeline transfers to an unseen participant instead of benefiting from subject leakage.

**Why did logistic regression beat the TCN?** The dataset is small, while the engineered window features already summarize level, variability, slope, roughness, and upper-tail pupil behavior. In this regime, the simpler model generalized more consistently.

**Why evaluate trigger policies separately?** A model can rank windows well while still generating unusable alerts. Early recall, lead time, and trigger frequency capture the operational side of the system.

More detail: **[engineering notes](docs/engineering_notes.md)**.

## Limitations and next steps

- Only three participants were used in the final evaluation, so generalization claims should remain modest.
- Pupillometry is noisy and influenced by factors beyond cognitive load.
- The TCN is data-hungry relative to the available training set.
- A natural next step is multimodal forecasting using additional gaze, blink, cardiovascular, or contextual signals.
- Trigger calibration could be made adaptive or personalized while preserving a strict activation budget.

## Data attribution

Pavlov, Y. G., Kasanov, D., Kosachenko, A. I., & Kotyusov, A. I. (2024). *EEG, pupillometry, ECG and photoplethysmography, and behavioral data in the digit span task and rest*. OpenNeuro dataset `ds003838`, version 1.0.6.
