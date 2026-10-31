# AGENTS.md

Instructions for AI coding tools working in this repository.

## Read this first

Before writing or changing any code, read `PROJECT_PLAN.md` (repo root). It is the single source of truth for what this project does, how the pieces connect, the data schemas, the module interfaces and the rules below in full. If the plan is ambiguous or seems wrong, stop and ask. Do not silently change the spec.

## Project in two sentences

An audit study: we compress medical-image classifiers (weight quantization and magnitude pruning) and measure whether some patient subgroups (sex, age band) lose more AUROC and calibration than others. Datasets: ISIC 2019 first, then NIH ChestX-ray14. Models: ResNet18, MobileNetV3, DeiT-Tiny.

## Non-negotiable rules

1. One evaluation path: predictions only through `src/evaluation/evaluate.py`, metrics only through `src/evaluation/metrics.py`.
2. Splits in `data/splits/` are fixed and committed. Never regenerate them. Never use the test set for training, tuning or model selection.
3. `results/results.csv` is append-only. Never overwrite or delete rows.
4. Seed everything with `set_seed`. Read all paths and hyperparameters from `configs/`, not from code.
5. Do not add dependencies without asking. Use `poetry add`.
6. Never commit raw data, the image cache or checkpoints.
7. Add type hints and short docstrings. Add tests for splits (no leakage) and metrics.
8. Do not claim inference speedup from unstructured pruning.
9. Do not guess about data columns. Check the real file and report what you find.

## Layout and commands

Flat layout: code lives in `src/data`, `src/models`, `src/compression`, `src/evaluation`, `src/utils`. Import as `from src.evaluation.evaluate import predict`. Entry points are in `scripts/`.

```bash
poetry install
poetry run pytest
poetry run python scripts/<script>.py --config configs/<file>.yaml
```

Device: use `get_device()` (MPS on the M1 Max). `PYTORCH_ENABLE_MPS_FALLBACK=1` is expected.

## When you finish a task

Say which files you changed, which part of `PROJECT_PLAN.md` it implements, and what is still unverified. If you resolved an open decision, say so, so the humans can log it in Section 15 of the plan.
