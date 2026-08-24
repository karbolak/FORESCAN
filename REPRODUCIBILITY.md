# Reproducibility

## Dataset

This repository expects the OpenNeuro Digit Span dataset **ds003838** to be available locally. The dataset is not committed to the repository.

Expected structure for each selected subject:

```text
ds003838/
└── sub-013/
    └── pupil/
        ├── sub-013_task-memory_pupil.tsv
        ├── sub-013_task-memory_events.tsv
        └── sub-013_task-memory_eyetrack.json
```

The reported evaluation used `sub-013`, `sub-026`, and `sub-033`.

## Environment

Core logistic-regression pipeline:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For TCN experiments as well:

```bash
pip install -r requirements-tcn.txt
```

## Reproduce the reported configuration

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

The pipeline writes fold-level and macro summary CSVs when `--output_dir` is supplied.

## Quick smoke test

No dataset is required for the repository's unit tests:

```bash
python -m unittest discover -s tests -v
python src/forescan_pipeline.py --help
```
