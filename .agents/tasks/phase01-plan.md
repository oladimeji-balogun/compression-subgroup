# Phase 0 + Phase 1 Implementation Plan — Data Foundation (ISIC + configs)

Scope: author three config files and build the data-foundation layer (seed, device, metadata, splits) with tests, then run data preparation on the ISIC config. **STOP BEFORE TRAINING.** No model / training / compression / evaluation code this phase.

This plan implements PROJECT_PLAN.md **Section 4** (data layer: 4.2 standard table, 4.3 splits, 4.4 subgroup rule, 4.5 cache gated), **Section 10** (module contracts for `utils/seed.py`, `utils/device.py`, `data/metadata.py`, `data/splits.py`), the config-driven rule in **Section 12.6**, and the resolved decisions in **Section 13** (D1, D4–D14). It does **not** touch `src/evaluation/*`, `src/models/*`, `src/compression/*`, or the train/compress/evaluate scripts — those stay 0 bytes.

## Context verified against real files before planning

- ISIC metadata header on disk: `image,age_approx,anatom_site_general,lesion_id,sex`; ground truth: `image,MEL,NV,BCC,AK,BKL,DF,VASC,SCC,UNK`; 25,331 JPEGs in `ISIC_2019_Training_Input/`. `sex` is lowercase `male`/`female` (+ blank).
- NIH `Data_Entry_2017.csv` header has a trailing empty column and extra columns — **select by name**. Images live under `images_001/images/` … `images_012/images/` as `<Image Index>.png`.
- Environment: `sklearn 1.9.1` (has `StratifiedGroupKFold` and `GroupShuffleSplit`), `pandas 3.0.6`, `torch 2.14.1`, MPS available. All required deps (sklearn, pandas, numpy, torch, torchvision, pillow, pyyaml, tqdm) present. **No new dependency is needed by this plan.**

## Design decisions made here (no design doc was provided)

- **Split algorithm:** use sklearn `StratifiedGroupKFold` to carve the test split, then apply it again on the remaining data to carve validation, giving a group-disjoint, label-stratified 70/15/15. Rationale: it is the only sklearn primitive that stratifies by label *and* keeps groups disjoint; `GroupShuffleSplit` would not stratify. Determinism comes from sorting input by `image_id` and passing the fixed seed as `random_state` where the estimator accepts it (`StratifiedGroupKFold` with `shuffle=True, random_state=seed`). Documented in `splits.py` docstring.
- **Two-cut ratio math:** test = 15% of all groups' labels; then val = 15/85 of the remainder so the final global split is ~70/15/15. Exact fold choice is derived from the ratios, not hard-coded, so the same function serves NIH later.
- **Config carries everything** (paths, column names, mappings, label rule, age boundaries, seed, ratios). Code reads them; nothing dataset-specific is hard-coded. One shared `metadata.py`/`splits.py` works for both datasets by config alone.
- **Missing-value sentinel:** use `pandas.NA` for missing `sex`/`age`/`age_group`; `group_id` is never missing (D7 fallback fills it).
- **Hashing for dedup:** streamed SHA-256 of raw file bytes (stdlib `hashlib`), grouped to report exact-duplicate clusters. No pixel decoding, so the verification run stays fast.

---

# Implementation Plan

- [ ] 1. Author `configs/experiment.yaml` — global experiment + training hyperparameters (config only; no code consumes the training keys this phase).
      Keys to carry: `seed: 42` (the split/prep seed) and `train_seeds: [0, 1, 2]`; `models: [resnet18, mobilenetv3_small, deit_tiny]` (D4: MobileNetV3 variant = small); `input_size: 224`; `quantization: {bits: [8, 6, 4], layers: "conv+linear incl first/last", norm_layers: "float"}` and `pruning: {sparsities: [30, 50, 70], exclude: "final_classifier", finetune_epochs: 3, finetune_lr: 1.0e-5}` (D5 layer policy as descriptive strings; D14 pruning LR = 1e-5 constant); `optimizer: {name: adamw, lr: 1.0e-4, weight_decay: 1.0e-4, batch_size: 32, scheduler: cosine, epochs: 12}` (D10). Add a short top comment noting these are authoritative per PROJECT_PLAN Sections 5/6/13; `mobilenetv3_small` / `deit_tiny` are names only — no model code this phase.
      Files: `configs/experiment.yaml`
      Verify: `poetry run python -c "import yaml; d=yaml.safe_load(open('configs/experiment.yaml')); assert d['pruning']['finetune_lr']==1e-5 and d['optimizer']['batch_size']==32 and d['models'][1]=='mobilenetv3_small'; print('ok')"` prints `ok`.

- [ ] 2. Author `configs/isic2019.yaml` — the ISIC data-layer config that drives `metadata.py` and `splits.py`.
      Keys to carry:
      `dataset: isic2019`;
      `paths: {ground_truth_csv: data/raw/isic2019/ISIC_2019_Training_GroundTruth.csv, metadata_csv: data/raw/isic2019/ISIC_2019_Training_Metadata.csv, image_dir: data/raw/isic2019/ISIC_2019_Training_Input, image_ext: .jpg, cache_dir: data/cache/isic2019, split_path: data/splits/isic2019_split.csv}`;
      `columns: {image_id: image, label_source: {type: onehot_equals, column: MEL, value: 1.0}, sex: sex, age: age_approx, group_id: lesion_id}` (D11: label = MEL==1);
      `mappings: {sex: {male: M, female: F}}` (raw lowercase → M/F; unmapped/blank → missing);
      `group_id_fallback: image_id` (D7: image is its own group when lesion_id missing);
      `age_boundaries: {young_max_exclusive: 40, mid_max_inclusive: 65}` with labels `young: "<40"`, `mid: "40-65"`, `old: ">65"`;
      `age_outlier_max: null` (ISIC has no implausible ages; NIH sets this to 100);
      `split: {seed: 42, ratios: {train: 0.70, val: 0.15, test: 0.15}, stratify_by: label, group_by: group_id}`.
      Files: `configs/isic2019.yaml`
      Verify: `poetry run python -c "import yaml; d=yaml.safe_load(open('configs/isic2019.yaml')); assert d['columns']['label_source']['column']=='MEL' and d['mappings']['sex']['male']=='M' and d['split']['ratios']['test']==0.15; print('ok')"` prints `ok`.

- [ ] 3. Author `configs/chestxray14.yaml` — NIH config (authored this phase per task; NIH splits are NOT built now). Same shape as ISIC so one code path serves both.
      Keys to carry:
      `dataset: chestxray14`;
      `paths: {metadata_csv: data/raw/chestxray14/archive/Data_Entry_2017.csv, image_dirs: [data/raw/chestxray14/archive/images_001/images, ... images_012/images], image_ext: .png, cache_dir: data/cache/chestxray14, split_path: data/splits/chestxray14_split.csv}` (list all 12 image dirs explicitly — select images by searching these dirs);
      `columns: {image_id: "Image Index", label_source: {type: token_in_pipe, column: "Finding Labels", token: Effusion}, sex: "Patient Gender", age: "Patient Age", group_id: "Patient ID"}` (D1: label = Effusion token present; column names quoted because they contain spaces and the file has a trailing empty column — read by name);
      `mappings: {sex: {M: M, F: F}}` (already M/F);
      `group_id_fallback: null` (Patient ID always present);
      `age_boundaries` same as ISIC; `age_outlier_max: 100` (D8: age > 100 → missing, row kept);
      `split` same shape as ISIC with `seed: 42`.
      Files: `configs/chestxray14.yaml`
      Verify: `poetry run python -c "import yaml; d=yaml.safe_load(open('configs/chestxray14.yaml')); assert d['columns']['label_source']['token']=='Effusion' and d['age_outlier_max']==100 and len(d['paths']['image_dirs'])==12; print('ok')"` prints `ok`.

- [ ] 4. Implement `src/utils/seed.py` — `set_seed(seed: int) -> None`.
      Seed Python `random`, `numpy.random`, `torch.manual_seed`; set `PYTHONHASHSEED` via `os.environ`; seed CUDA (`torch.cuda.manual_seed_all`) if available and MPS (`torch.mps.manual_seed`) if available; set `torch.use_deterministic_algorithms(True, warn_only=True)` and `torch.backends.cudnn.deterministic=True` where the attribute exists (guard with `hasattr`, since MPS/CPU-only builds lack cudnn). Type hint + one-line docstring. Implements PROJECT_PLAN Section 10 (`utils/seed.py`) and rule 12.5.
      Files: `src/utils/seed.py`
      Verify: `poetry run python -c "from src.utils.seed import set_seed; import numpy as np; set_seed(42); a=np.random.rand(3); set_seed(42); b=np.random.rand(3); assert (a==b).all(); print('ok')"` prints `ok`.

- [ ] 5. Implement `src/utils/device.py` — `get_device() -> torch.device`.
      Return `torch.device("mps")` if `torch.backends.mps.is_available()`, else `torch.device("cuda")` if `torch.cuda.is_available()`, else `torch.device("cpu")`. Type hint + docstring. Implements PROJECT_PLAN Section 10 (`utils/device.py`) and rule 12.9.
      Files: `src/utils/device.py`
      Verify: `poetry run python -c "from src.utils.device import get_device; d=get_device(); print(d.type); assert d.type in ('mps','cuda','cpu')"` prints `mps` on this machine.

- [ ] 6. (Optional helper) Implement `src/utils/logging.py` — a minimal `get_logger(name: str) -> logging.Logger` and/or `log_missing_counts(logger, df, columns)` that prints per-column missing counts in a consistent format. Keep it tiny; `metadata.py` and `prepare_data.py` reuse it. If skipped, fold the same formatting directly into `metadata.py`. Implements the "log counts" requirement of PROJECT_PLAN Section 4.2 / D6.
      Files: `src/utils/logging.py`
      Verify: `poetry run python -c "from src.utils.logging import get_logger; get_logger('t').info('ok')"` runs without error (prints `ok`).

- [ ] 7. Implement `src/data/metadata.py` — `load_metadata(dataset_cfg: dict) -> pandas.DataFrame` producing the Section 4.2 standard table for EITHER dataset, fully config-driven.
      Behavior, in order (PROJECT_PLAN Section 4.2 cleaning order): (a) read source CSV(s) selecting columns **by name** from `columns` config; for ISIC merge ground-truth + metadata on `image_id`; for NIH read the single CSV and select named columns (ignore trailing empty/extra columns). (b) Build `image_id` (str). (c) Build `label` (int 0/1): `onehot_equals` → `(df[column] == value).astype(int)`; `token_in_pipe` → token present in the pipe-split `Finding Labels`. (d) Build `path`: for ISIC `image_dir/<image_id><image_ext>`; for NIH, resolve each `image_id` against the configured `image_dirs` list (first existing match) — store the path string; do not open images. (e) Map `sex` via `mappings.sex`; unmapped/blank → `pandas.NA`. (f) Build `age` numeric (coerce errors to NA); if `age_outlier_max` set, values `> age_outlier_max` → NA (D8); never drop rows. (g) Build `group_id`: use `columns.group_id`; where missing and `group_id_fallback == image_id`, fill with `image_id` (D7); for NIH no fallback. (h) Build `age_group` from boundaries: `age < 40 → '<40'`; `40 <= age <= 65 → '40-65'`; `age > 65 → '>65'`; NA age → NA (D-less spec in task). (i) Compute and attach per-column missing counts (return via a module-level logger call and/or a `.attrs['missing_counts']` dict) — never drop rows (D6). Return DataFrame with exactly `image_id, path, group_id, label, sex, age, age_group`. Type hints + docstrings. Implements PROJECT_PLAN Section 4.2 and D6/D7/D8/D11/D1.
      Files: `src/data/metadata.py`
      Verify: `PYTORCH_ENABLE_MPS_FALLBACK=1 poetry run python -c "import yaml; from src.data.metadata import load_metadata; df=load_metadata(yaml.safe_load(open('configs/isic2019.yaml'))); assert len(df)==25331; assert set(df.columns)=={'image_id','path','group_id','label','sex','age','age_group'}; assert df['label'].sum()==4522; assert df['group_id'].isna().sum()==0; assert df['sex'].isna().sum()==384; print('ok', df['label'].mean())"` prints `ok` and ~0.1785. (Confirms row count, label count 4,522 = D11, group_id fully filled = D7 fallback, 384 missing sex = D6.)

- [ ] 8. Implement `src/data/splits.py` — `make_splits(df, seed, ratios)` and `load_splits(path)`; group-aware, label-stratified 70/15/15.
      `make_splits(df: pandas.DataFrame, seed: int, ratios: dict) -> pandas.DataFrame`: sort df by `image_id` for determinism; use sklearn `StratifiedGroupKFold(shuffle=True, random_state=seed)` to pull a test fold whose size matches `ratios['test']` (choose `n_splits = round(1/ratios['test'])`, take one fold as test), then run it again on the remaining rows to split train/val at the equivalent proportion (`val_frac = ratios['val']/(ratios['train']+ratios['val'])`). Assign a `split` column with values `train`/`val`/`test`. Guarantee no `group_id` spans two splits (StratifiedGroupKFold property). Return df plus `split` column. Document the two-cut method and determinism in the docstring. `load_splits(path: str) -> pandas.DataFrame`: read the CSV (`image_id,split`). Add a thin `write_splits(df, path)` (or inline in the script) that writes `data/splits/<dataset>_split.csv` with exactly `image_id,split`. Type hints + docstrings. Implements PROJECT_PLAN Section 4.3 and D9/D12 split rules.
      Files: `src/data/splits.py`
      Verify: covered by the test in item 9 (run `poetry run pytest tests/test_splits.py`).

- [ ] 9. Write `tests/test_splits.py` — unit tests against a small SYNTHETIC DataFrame fixture (NOT the real 25k data).
      Fixture: build ~200 synthetic rows with `image_id`, a `group_id` where some groups own several images, a binary `label` with a fixed prevalence (~20%), plus `sex`/`age_group`. Seed the construction. Tests: (a) **no leakage** — intersection of `group_id` sets across the three splits is empty; (b) **ratios within tolerance** — train/val/test image fractions within ±0.05 of 0.70/0.15/0.15; (c) **label balance** — per-split positive rate within a tolerance (e.g. ±0.10) of the overall rate; (d) **partition** — every `image_id` appears in exactly one split and the union equals all input rows; (e) **determinism** — `make_splits` twice with the same seed yields identical assignments. Implements PROJECT_PLAN Section 4.3 test requirement + rule 12.11.
      Files: `tests/test_splits.py`
      Verify: `poetry run pytest tests/test_splits.py -q` — all tests pass.

- [ ] 10. Implement `scripts/prepare_data.py` — thin entry point wiring metadata → splits → split CSV, plus the verification-gate reports; a `--build-cache` flag gates the slow 224×224 cache build.
      CLI: `--config <path>` (required), `--build-cache` (optional flag, default off). Flow: parse args; load YAML; `set_seed(cfg['split']['seed'])`; `df = load_metadata(cfg)`; **print per-column missing counts** (sex, age, age_group, group_id-fallback count) — D6. Then the **D1/D4.4 + D7 verification reports** (ISIC run, fast path):
      (i) **Exact-duplicate hash check** — SHA-256 over raw file bytes of the image paths in `df` (stream in chunks via `hashlib`; wrap the loop in `tqdm`); report the number of duplicate hash groups (size > 1) and total images involved. **Missing-lesion_id concentration** — cross-tab of the "group_id came from fallback" flag against `sex` and against `label`, printed as counts/fractions, to show whether the ~8.2% missing concentrates in a subgroup (D7 follow-up).
      (ii) `df = make_splits(df, cfg['split']['seed'], cfg['split']['ratios'])`; `write_splits(df, cfg['paths']['split_path'])`. Then **positives/negatives PER SUBGROUP (sex, age_group) PER SPLIT** — grouped counts of label 0/1 for each sex value and each age_group value within train/val/test, printed as a table, so the human can confirm the Section 4.4 rule (TEST split needs ≥50 pos and ≥50 neg for the smallest subgroup). Rows with missing sex/age simply don't join that subgroup (D6); overall counts use all rows.
      Cache: a separate `build_cache(df, cfg)` function (resize each image to 224×224 with PIL, write under `cache_dir`, `tqdm` progress) called **only when `--build-cache` is passed** — so the gate run is fast. Implements PROJECT_PLAN Section 4.2/4.3/4.4/4.5 (cache gated) and D1/D6/D7.
      Files: `scripts/prepare_data.py`
      Verify: `PYTORCH_ENABLE_MPS_FALLBACK=1 poetry run python scripts/prepare_data.py --config configs/isic2019.yaml` runs to completion (no `--build-cache`), prints the missing-count report, the duplicate-hash summary, the lesion_id concentration cross-tabs, and the per-subgroup-per-split pos/neg table, and writes `data/splits/isic2019_split.csv` with header `image_id,split`.

- [ ] 11. Validate the generated ISIC split end-to-end and confirm the gate numbers.
      Re-run the test suite against the real artifact indirectly (tests use synthetic data) and sanity-check the written CSV: exactly 25,331 data rows, two columns `image_id,split`, three split values, and (reload via `load_splits`) no `group_id` spanning splits. Do NOT commit the CSV in this step and do NOT regenerate it afterward (PROJECT_PLAN rule 12.3 — splits become frozen once produced; committing is a human decision after reviewing the gate output).
      Files: none (produces/inspects `data/splits/isic2019_split.csv`).
      Verify: `poetry run python -c "import pandas as pd; from src.data.splits import load_splits; from src.data.metadata import load_metadata; import yaml; s=load_splits('data/splits/isic2019_split.csv'); assert len(s)==25331 and list(s.columns)==['image_id','split'] and set(s['split'])=={'train','val','test'}; print('ok', s['split'].value_counts(normalize=True).round(2).to_dict())"` prints `ok` and fractions ≈ `{train:0.70, val:0.15, test:0.15}`.

- [ ] 12. Final gate: run the full test suite and leave untouched modules empty.
      Confirm `poetry run pytest` passes (only `tests/test_splits.py` has content; `tests/test_metrics.py` stays 0 bytes and is collected as empty — acceptable). Confirm `src/evaluation/*`, `src/models/*`, `src/compression/*`, `scripts/train.py`, `scripts/compress.py`, `scripts/evaluate.py`, `src/evaluation/stats.py`, `src/utils/results_log.py` were NOT created/filled this phase.
      Files: none.
      Verify: `poetry run pytest -q` passes; `find src/models src/compression src/evaluation scripts/train.py scripts/compress.py scripts/evaluate.py -name '*.py' -size +0c` returns nothing.

---

## Notes, assumptions, and open items for the humans

- **Split seed = 42** chosen as the single prep/split seed (distinct from the three *training* seeds 0/1/2 in `experiment.yaml`). If Person A prefers a different value, change it in both configs' `split.seed` before the split CSV is committed — after commit it is frozen (rule 12.3).
- **`StratifiedGroupKFold` fold-size approximation:** group-disjoint + stratified splitting cannot hit 70/15/15 exactly; item 9 test (b) allows ±0.05. If the human wants tighter ratios, that is a tolerance decision, not a code bug.
- **Committing the split CSV and logging decisions:** this phase *produces* the ISIC split and the gate numbers but intentionally stops short of `git commit` and of editing PROJECT_PLAN Section 14/15 — those are human review gates (confirm the Section 4.4 ≥50/≥50 rule from the printed table first).
- **No new dependencies required** — sklearn/pandas/numpy/torch/torchvision/pillow/pyyaml/tqdm cover everything. `hashlib`/`logging`/`argparse` are stdlib.
- **NIH:** config authored, no metadata/splits/cache built this phase (per task scope). The shared `load_metadata`/`make_splits` are written to accept the NIH config as-is when that phase arrives.
- **Documentation mismatch (out of scope, flagged):** AGENTS.md points to `docs/PROJECT_PLAN.md` but the plan is at repo root. Not fixed here; left for a human/housekeeping task.
