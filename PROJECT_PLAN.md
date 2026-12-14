# Project Plan: Compression and Subgroup Performance in Medical Imaging

Single source of truth for the project. Written for humans and for AI coding tools.
Target: TAIMMA 2027 short paper (Springer CCIS template). Submission deadline: 5 Nov 2026. Internal target: 3 Nov 2026 (submit on CMT).
Source experiment-design doc: prepared 15 Oct 2026. This file extends it with interfaces, schemas and build order.

---

## 0. How to use this document

- **AI coding tools:** read this file before writing or changing any code. Sections 2, 9, 10 and 12 are the most important. If the spec is ambiguous, or you believe it is wrong, stop and ask. Do not silently change it.
- **Humans:** keep Section 13 (open decisions), Section 14 (status) and Section 15 (decision log) current. Everything else changes only by agreement of both authors.
- Items marked **[VERIFY]** are assumptions about external data that must be checked against the real files.
- Items marked **[DECIDE]** are open decisions listed in Section 13.

## 1. The project in one paragraph

We run an **audit study**: we take standard medical-image classifiers, compress them with off-the-shelf methods (post-training weight quantization and magnitude pruning), and measure whether some patient subgroups (sex, age band) lose more performance than others, and whether calibration degrades. We do **not** propose a new fairness method. Results are framed around deployment in low-resource settings.

**Research question:** when a medical imaging classifier is compressed, do some patient subgroups lose more performance than others, and does subgroup calibration degrade too?

> **Scope of the submitted study (2026-10-30, D3/D18):** ISIC 2019 only, ResNet18 and MobileNetV3-small, 10 settings, 3 seeds (60 runs), plus the `ft0` no-pruning fine-tune control (Section 9). DeiT-Tiny and NIH ChestX-ray14 were dropped for time and are future work; where this plan describes them, read it as the original design, not as pending work.

| ID | Hypothesis |
|----|-----------|
| H1 | Compression lowers subgroup AUROC unevenly; the drop is larger for smaller subgroups. |
| H2 | Calibration (ECE) degrades more than AUROC, and also unevenly across subgroups. |
| H3 | Damage grows with compression strength (4-bit and 70% sparsity are worse than 8-bit and 30%). |

## 2. Big picture: how everything connects

```mermaid
flowchart TD
  A["Raw data<br/>ISIC 2019, ChestX-ray14"] --> B["prepare_data<br/>clean metadata, dedup"]
  B --> C["Split files<br/>data/splits/*.csv (committed)"]
  B --> D["Image cache<br/>224x224, data/cache"]
  C --> E["train<br/>baseline fine-tune"]
  D --> E
  E --> F["Baseline checkpoint"]
  F --> G["compress: quantize<br/>8 / 6 / 4 bit, no retraining"]
  F --> H["compress: prune<br/>30 / 50 / 70 pct, then 3-epoch fine-tune"]
  G --> I["Compressed model"]
  H --> I
  F --> J["predict<br/>ONE shared code path"]
  I --> J
  J --> K["Prediction files<br/>per-image probabilities"]
  K --> L["metrics<br/>AUROC, ECE per subgroup"]
  K --> N["stats<br/>paired bootstrap"]
  L --> M["results/results.csv<br/>append-only"]
  N --> O["results/stats.csv"]
  M --> P["Tables and figures"]
  O --> P
  P --> Q["Paper"]
```

**The three ideas that hold the design together**

1. **Fixed splits.** Split files are created once, committed to git, and reused by every model, setting and seed.
2. **One evaluation path.** Baseline and compressed models are scored by the same `predict` and metrics code. This prevents the evaluation-mismatch error that produced a fake "compression improves fairness" result in a published preprint.
3. **Predictions are saved.** Every run writes per-image probabilities to disk. Metrics and bootstrap statistics are computed from those files, so they can be recomputed without rerunning any model, and baseline vs compressed comparisons are naturally paired. (Proposed design decision; see D13.)

## 3. Repository map

```
compression-subgroup/
├── AGENTS.md                  # entry point for AI tools (points here)
├── CLAUDE.md                  # imports AGENTS.md
├── README.md                  # dataset citations (CC-BY-NC), setup, how to run
├── pyproject.toml, poetry.lock
├── PROJECT_PLAN.md            # this file (repo root; there is no docs/ directory)
├── configs/
│   ├── isic2019.yaml          # paths, columns, image size, split seed and ratios
│   ├── chestxray14.yaml
│   └── experiment.yaml        # models, bit widths, sparsities, seeds, optimiser
├── data/
│   ├── raw/{isic2019,chestxray14}/   # gitignored
│   ├── cache/                        # gitignored, resized images
│   └── splits/                       # COMMITTED
├── src/                       # flat layout: `from src.evaluation.evaluate import ...`
│   ├── data/        metadata.py, splits.py, dataset.py
│   ├── models/      factory.py
│   ├── compression/ quantization.py, pruning.py
│   ├── evaluation/  evaluate.py, metrics.py, stats.py   (stats.py is new)
│   └── utils/       seed.py, device.py, logging.py, results_log.py   (results_log.py is new)
├── scripts/         prepare_data.py, train.py, compress.py, evaluate.py
├── tests/           test_splits.py, test_metrics.py (add more as needed)
├── notebooks/       exploration only, never the source of results
├── results/         results.csv, stats.csv, figures/, predictions/
└── checkpoints/     gitignored
```

Rule of thumb: `src/` holds reusable logic, `scripts/` are thin command-line entry points that read a config and call `src/`, notebooks are for looking at things.

## 4. Data layer

### 4.1 Datasets

| | ISIC 2019 (priority 1) | NIH ChestX-ray14 (priority 2) |
|---|---|---|
| Modality | Dermoscopy, skin lesions | Frontal chest X-ray |
| Size | 25,331 training JPEGs (use training set only; we split it ourselves) | About 112k images, about 30k patients |
| Task | Binary: melanoma (1) vs everything else (0) | Binary: one finding with enough positives in every subgroup (D1) |
| Subgroups | Sex (M/F), age band | Sex (M/F), age band |
| Files | Images, ground-truth CSV, metadata CSV | Image archives, `Data_Entry_2017.csv` |
| Group ID for splitting | `lesion_id` where present (common lesion identifier) | Patient ID |
| License | CC-BY-NC; cite BCN_20000, HAM10000, MSK as listed on the ISIC page | Check NIH terms; cite the ChestX-ray8/14 papers |

Bonus datasets (CheXpert, MIMIC-CXR, Fitzpatrick17k) are **not** to be depended on. Do not write code for them unless the plan is updated.

**[VERIFY] after download.** ISIC ground truth is expected to have columns `image, MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK`. ISIC metadata is expected to have `image, age_approx, anatom_site_general, lesion_id, sex`. NIH `Data_Entry_2017.csv` is expected to have `Image Index, Finding Labels (pipe-separated), Patient ID, Patient Age, Patient Gender, View Position`. NIH also ships official train/val and test list files; we use our own splits for consistency across datasets (D12). Record the real column names in `configs/*.yaml`.

### 4.2 Standard metadata table

`metadata.py` converts each dataset into **one standard table**. Everything downstream uses only these columns:

| Column | Meaning |
|---|---|
| `image_id` | Unique image name |
| `path` | Path to the raw image |
| `group_id` | ID used for leakage-safe splitting (lesion ID or patient ID) |
| `label` | 0 or 1 |
| `sex` | `M` or `F`; missing values stay missing |
| `age` | Numeric, may be missing |
| `age_group` | `<40`, `40-65`, `>65` (under 40, 40 to 65 inclusive, over 65); missing if age missing |

Cleaning steps, in order: load, build the binary label, remove duplicate images, build `group_id`, build `age_group`, report missing counts per column. Missing-sex or missing-age rows stay in training but cannot be assigned to that subgroup in evaluation (D6). Never silently drop rows; log counts.

### 4.3 Splits

- 70% train, 15% validation, 15% test.
- **Split by `group_id`** so that one lesion or patient never appears in two splits. Stratify by label.
- Created once with a fixed seed, saved to `data/splits/<dataset>_split.csv` (columns: `image_id`, `split`), committed to git. **Never regenerate** unless both authors agree and the change is logged.
- The test split is used only for final evaluation. Model selection uses validation.
- Tests (`tests/test_splits.py`) must check: no `group_id` in two splits, ratios within tolerance, label balance per split, and that every image has exactly one split.

### 4.4 Subgroup reporting rule

A subgroup is reported only if the **test set has at least 50 positives and 50 negatives** in it. Smaller groups are flagged or merged, never silently dropped. Wide confidence intervals on small groups are findings, not failures.

### 4.5 Image cache

Resize every image to 224 x 224 once and store it in `data/cache/<dataset>/`. Training reads the cache, never the raw files. Raw folders stay read-only.

## 5. Models and training

| Item | Spec |
|---|---|
| Models | ResNet18, MobileNetV3 (variant: D4), DeiT-Tiny. All ImageNet-pretrained (torchvision or timm). |
| Head | Replace the final layer with a single logit; probability = sigmoid. |
| Input | 224 x 224 |
| Fine-tuning | Full fine-tune, AdamW, learning rate about 1e-4, 10 to 15 epochs |
| Loss | Class-weighted binary cross-entropy (weight from training-set class counts) |
| Augmentation | Horizontal flip, small rotation; colour jitter for skin images only |
| Model selection | Keep the epoch with the best **validation AUROC** |
| Seeds | 3 training seeds per model and dataset (0, 1, 2) |
| Hardware | M1 Max (PyTorch MPS) for ResNet18 and MobileNetV3. Cloud credit only for DeiT-Tiny or reruns. |

Batch size, weight decay, scheduler and number of workers are not fixed by the plan; set them once in `experiment.yaml` and do not vary them between models without logging it (D10).

## 6. Compression specification

Apply identical settings to every model so results are comparable. Both methods start from the **trained baseline checkpoint of the same seed**.

### 6.1 Quantization (weights only, simulated)

- Symmetric uniform **per-channel** weight quantization at **8, 6 and 4 bits**.
- Applied after training, **no retraining**.
- "Simulated" means weights are quantized and dequantized back to float, so the same procedure applies to CNNs and ViTs. Activations stay in float. State this clearly in the paper.
- Which layers are quantized (convolution and linear only? first and last layers?) and how batch-norm is handled: D5.
- Nominal size in MB = parameters x bits / 8 for quantized layers plus float32 size for the rest.

### 6.2 Pruning

- **Global unstructured magnitude pruning** at **30%, 50% and 70%** sparsity using `torch.nn.utils.prune`.
- Main setting: prune, then **fine-tune for 3 epochs** with the pruning mask held fixed, then make the pruning permanent.
- Optional ablation: one-shot pruning with no fine-tuning.
- Which layers are prunable (for example, exclude the final classifier): D5.
- Report sparsity actually achieved (measure it; do not assume it).
- Unstructured pruning gives **no inference speedup** without sparse kernels. Report size and sparsity only. Make no speed claims.

### 6.3 Baseline

The original full-precision model, evaluated by exactly the same code path as every compressed model.

## 7. Evaluation and metrics

### 7.1 The single evaluation path

`src/evaluation/evaluate.py` contains the **only** function that runs a model over a split and returns predictions. `src/evaluation/metrics.py` contains the **only** metric implementations. No script, notebook or other module may compute AUROC or ECE on its own.

### 7.2 Prediction file

One file per run and split, in `results/predictions/<run_id>_<split>.csv` (or parquet), with columns: `image_id`, `y_true`, `p`, plus `sex`, `age_group` copied from the metadata. All metrics are computed from these files.

### 7.3 Metrics (per run)

| Metric | Definition |
|---|---|
| Overall AUROC | AUROC on the full test set |
| Subgroup AUROC | AUROC within each sex group and each age group |
| Worst-group AUROC | Minimum subgroup AUROC |
| Maximum gap | Largest difference between subgroup AUROCs |
| **Degradation per subgroup** | `AUROC_compressed(g) - AUROC_baseline(g)`, computed per group. **This is the key quantity.** Baseline = same dataset, model and seed. |
| ECE | Expected calibration error, **15 equal-width bins** on the positive-class probability; overall and per subgroup |
| Brier score | Optional |
| TPR/FPR gap (optional) | One threshold chosen by the Youden index on the **baseline's validation set**, then TPR and FPR per group at that same threshold for baseline and compressed models |
| Size and sparsity | Nominal model size in MB, actual sparsity |

## 8. Statistics

- **Bootstrap:** 1,000 resamples of the test set for confidence intervals. The resampling unit should be `group_id` when a patient or lesion has several images (D9).
- **Paired:** use the same resample indices for baseline and compressed models, so differences are paired.
- **Main test:** the degradation of group A minus the degradation of group B (difference of differences), with a 95% bootstrap interval. If the interval excludes zero, the compression effect is uneven.
- **Size analysis:** correlate subgroup size with degradation across all runs (Spearman is a safe default).
- **Seeds:** report mean and standard deviation over the 3 seeds.

## 9. Run identity and results logging

**Run ID:** `<dataset>_<model>_<setting>_s<seed>`, for example `isic2019_resnet18_q4_s0`.

| Setting code | Meaning |
|---|---|
| `base` | Full-precision baseline |
| `q8`, `q6`, `q4` | Weight quantization at 8, 6, 4 bits |
| `p30`, `p50`, `p70` | Pruning plus 3-epoch fine-tune |
| `p30_oneshot`, `p50_oneshot`, `p70_oneshot` | Optional one-shot ablation |
| `ft0` | Control: sparsity 0 (no pruning), then the identical 3-epoch fine-tune used by `p30`/`p50`/`p70` (same code path in `scripts/compress.py`), from the same-seed baseline. Logged as float32 size, sparsity 0. Shown as a labelled control row in Table 1 only. |

**Results table** `results/results.csv`: long format, **append-only, never overwrite a row**. One row per run and per group.

`run_id, dataset, model, setting, seed, git_commit, timestamp, split, group_type, group_value, n, n_pos, n_neg, auroc, ece, brier, model_size_mb, sparsity`

`group_type` is one of `overall`, `sex`, `age_group`. Degradation is **derived** at analysis time by joining each run to its same-seed baseline; it is not stored as a source of truth. `results/stats.csv` holds bootstrap outputs (contrasts, intervals) with the same identifying columns.

Checkpoints live in `checkpoints/<run_id>.pt` and are never committed.

## 10. Module contracts

These are the interfaces other code can rely on. Names are the contract; internals are free. (Signatures are descriptions, not implementations.)

| Module | Function | Inputs | Output |
|---|---|---|---|
| `utils/seed.py` | `set_seed(seed)` | int | Seeds Python, NumPy, torch (and MPS/CUDA) |
| `utils/device.py` | `get_device()` | none | MPS if available, else CUDA, else CPU |
| `data/metadata.py` | `load_metadata(dataset_cfg)` | config | Standard table (Section 4.2) |
| `data/splits.py` | `make_splits(df, seed, ratios)` / `load_splits(path)` | table, seed | Table with a `split` column; split CSV |
| `data/dataset.py` | `ImageDataset(df, split, transform, cache_dir)` | table, split name | Items: image tensor, label, `image_id` |
| `models/factory.py` | `build_model(name, pretrained=True)` | `resnet18`, `mobilenetv3`, `deit_tiny` | Model with a one-logit head |
| `compression/quantization.py` | `quantize_weights(model, bits)` | trained model, bits | **New** model with simulated-quantized weights; original untouched |
| `compression/pruning.py` | `prune_global(model, sparsity)` and `finalize_pruning(model)` | model, sparsity | Masked model; permanent pruning; `measure_sparsity(model)` |
| `evaluation/evaluate.py` | `predict(model, loader, device)` | model, loader | Prediction table (Section 7.2) |
| `evaluation/metrics.py` | `auroc`, `ece`, `subgroup_metrics(pred_df)` | predictions | Metric rows in the results schema |
| `evaluation/stats.py` | `paired_bootstrap(pred_base, pred_comp, ...)` | two prediction tables | Intervals for degradation and for the group contrast |
| `utils/results_log.py` | `append_results(rows)` | rows | Appends to `results.csv`, refuses to overwrite |

Scripts (thin): `prepare_data.py` (metadata, splits, cache), `train.py` (baseline for one dataset, model, seed), `compress.py` (one setting on one baseline), `evaluate.py` (predict, metrics and log for a run).

## 11. Experiment matrix and run order

**2 datasets x 3 models x (1 baseline + 3 quantization + 3 pruning settings) x 3 seeds.**
That is 18 baseline fine-tunes plus 54 short pruning fine-tunes. Quantization needs no training.

**Run order (do not skip ahead):** ISIC + ResNet18 baseline for one seed, end to end, through evaluation and the results log. Only when that works and is tested, add seeds, then models, then compression settings, then the second dataset.

**If time runs short, drop in this order:** DeiT-Tiny, the 6-bit setting, the one-shot pruning ablation, then the second dataset's third model.

> **Scope note (2026-10-30, D3/D18):** the study as run is **ISIC 2019 only**: 1 dataset × 2 models (ResNet18, MobileNetV3-small) × 10 settings (base, q8/q6/q4, p30/p50/p70, p30/p50/p70 one-shot) × 3 seeds = 60 runs, plus 6 `ft0` control runs (2 models × 3 seeds). DeiT-Tiny and NIH ChestX-ray14 were dropped and are future work, not pending.

## 12. Rules for anyone writing code here (humans and AI)

1. Read this file first. Do not change the spec in code; propose spec changes here and log them in Section 15.
2. **One evaluation path.** All predictions go through `evaluation/evaluate.py`; all metrics through `evaluation/metrics.py`.
3. **Splits are fixed.** Never regenerate or edit split files. Never use the test set for training, tuning or model selection.
4. **Results are append-only.** Never overwrite or delete rows in `results.csv`.
5. **Everything is seeded** through `set_seed`. No hidden randomness; record the seed in the run ID.
6. **Config-driven.** No hard-coded paths, hyperparameters, bit widths or sparsities in code; read them from `configs/`.
7. **Do not add dependencies without asking.** Use `poetry add`; commit `poetry.lock`.
8. **Never commit** raw data, the image cache or checkpoints. Split CSVs and result tables are committed.
9. Use `get_device()`. On the M1, MPS fallback is enabled (`PYTORCH_ENABLE_MPS_FALLBACK=1`).
10. Type hints and a short docstring on every public function. Keep functions small.
11. Tests are required for splits (no leakage) and metrics (known inputs, known outputs). Run `poetry run pytest` before every commit.
12. Make no speedup claims for unstructured pruning.
13. Do not compute any number for the paper in a notebook. Notebooks explore; scripts and `src/` produce.
14. When unsure about a data column or behaviour, check the real file and tell the humans; do not guess.

## 13. Decisions

Most decisions were resolved on 2026-10-16 after verifying the real data files (see Section 15 for the log, and the investigation report at `.agents/tasks/project-setup-investigation.md`). Status: **RESOLVED** = settled and encoded in config/code; **OPEN** = still needs an owner's call.

| ID | Decision | Status | Resolution and notes |
|----|----------|--------|----------------------|
| D1 | Which chest X-ray label | **RESOLVED** | **Effusion** (13,317 positives, matches the published count). Before locking, `prepare_data` must print positives and negatives **per subgroup per split** using the 15% test share; the 50-pos/50-neg rule (Section 4.4) applies to the **test split**. Watch the smallest subgroup. |
| D2 | Task ownership, and where code and results live | **OPEN** | Person A experiments, Person B reading and writing. Confirm with collaborator. |
| D3 | Keep DeiT-Tiny in scope? | **RESOLVED** | **Dropped (2026-10-30).** The ~22 Oct checkpoint passed; with the 3 Nov target, writing is the critical path. First item the plan says to cut (Section 11). Factory support stays in code; no DeiT-Tiny runs. |
| D18 | Second dataset (NIH ChestX-ray14) in scope? | **RESOLVED** | **Dropped from the submission (2026-10-30).** It still needs a frozen split and image cache before any training, which would take time from writing. Paper scope: **ISIC 2019 × {ResNet18, MobileNetV3-small} × 10 settings × 3 seeds (60 runs)**. Single dataset stated as a limitation. `chestxray14.yaml` stays authored for future work. |
| D4 | MobileNetV3 variant (small or large) | **RESOLVED** | **MobileNetV3-small** (fits the low-resource framing). Risk: depthwise-conv networks are sensitive to low-bit quantization; if 4-bit collapses the model for every group that is itself a finding, but leaves little to say about subgroups at that setting. **Run the compression settings on one baseline early** to check. |
| D5 | Which layers are quantized and pruned; batch-norm handling | **RESOLVED** | **Quantize** the weights of all convolution and linear layers, **including the first and last** (keeps the rule uniform). Leave **batch-norm and layer-norm in float**. **Prune** everything except the **final classification layer**. |
| D6 | Policy for rows with missing sex or age | **RESOLVED** | Keep for training; exclude from that subgroup's evaluation. **Log missing-value counts per split.** Overall metrics still use **all** rows. |
| D7 | Fallback group ID when `lesion_id` is missing (ISIC) | **RESOLVED** | ~8.2% (2,084/25,331) missing. Treat each such **image as its own group**. Follow-ups ran: (a) exact-duplicate hash check found **50 byte-identical pairs (100 images)**; (b) missing `lesion_id` is NOT concentrated by sex (F/M both ~7.3%) or label (~8% both), but **68.5% of missing-sex rows also lack `lesion_id`** — note in limitations. See **D15** for how duplicates are handled. |
| D15 | Duplicate-image handling (new) | **RESOLVED** | Section 4.2's cleaning order names "remove duplicate images". **Decision: co-locate** — byte-identical images (same SHA-256 over file bytes) are assigned a **shared `group_id` before splitting**, so they never straddle splits. Logic lives in the **config-driven loader** (`metadata.py`) so BOTH datasets inherit it; no rows are dropped. This removes the residual leakage channel from D7 while keeping all data. Splitting is group-disjoint, so co-located duplicates land in one split by construction. |
| D17 | Baseline epoch-selection criterion | **RESOLVED** | A validation sweep (lr {1e-4,5e-5,3e-5} × wd {1e-4,1e-3}, 8 epochs) showed calibration is strongly epoch-dependent: val ECE is **worst at epoch 1** (~0.20–0.24) and improves to ~0.08–0.12 by epochs 6–8, while val AUROC is flat-to-highest at epoch 1. Best-val-AUROC selection therefore deterministically picks the least-calibrated epoch, and no lr/wd config was better at its best-AUROC epoch. **Decision: keep best-val-AUROC selection UNCHANGED (Section 5); do NOT adopt a calibration-aware tie-break.** Rationale: selecting the baseline toward low ECE would contaminate the H2 measurement (we would engineer the reference calibration we then claim compression degrades). The high baseline ECE (~0.20) is a **reported finding** (realistic deployment), not a defect. The F4 overfit/pruning-recovery concern is addressed via the **one-shot pruning ablation** (already in configs), not baseline re-selection. Existing base/q4/p70 runs remain valid; no rerun. |
| D16 | Split stratification key (new) | **RESOLVED** | Label-only stratification let the rare young-melanoma cases scatter: the `age <40` TEST subgroup held only 35 positives (< the Section 4.4 ≥50 rule), varying with the shuffle. **Decision: stratify the split on a composite `label × age_group` key** (not label alone), while keeping groups disjoint, so every (age band, label) cell is proportionally represented in each split. **`sex` is deliberately excluded from the key:** adding it fragments strata to as few as 1 group per cell (e.g. `label=1, age=NA, sex=M`), which breaks the group-disjoint splitter and silently reverts to label-only; `label × age_group` keeps a minimum of 75 groups per stratum. Sex is already well balanced without explicit stratification; the young-positive age cell is what needs protection. Keep the three age bands `<40 / 40-65 / >65` — do NOT merge them (young-patient behaviour is a target finding). Pick the method once, fixed seed, regenerate **once**, freeze — no seed-shopping (that would p-hack the frozen split). Rows missing age fall into a dedicated `NA` stratum so they still split proportionally (D6; kept, just not assigned to a subgroup at eval time). If a subgroup still cannot clear ≥50 positives under proper stratification, only THEN is merging the honest fallback. Label balance per split remains the priority if it ever conflicts with subgroup balance. |
| D8 | NIH age outliers (implausible ages) | **RESOLVED** | 16 rows with age > 100 (max 414). **Set age to missing** (do not drop the rows) — consistent with D6, keeps those images for training and for sex-subgroup evaluation. |
| D9 | Bootstrap resampling unit | **RESOLVED** | Resample by **`group_id`**. |
| D10 | Batch size, weight decay, scheduler | **RESOLVED** | **Batch 32, weight decay 1e-4, cosine schedule.** Fixed once in `experiment.yaml`; do not vary between models without logging. |
| D11 | ISIC binary label | **RESOLVED** | **`MEL == 1`.** Confirmed `UNK = 0` across all rows and every row carries one diagnosis; label is clean. |
| D12 | Own splits vs NIH official lists | **RESOLVED** | Use our **own** splits for consistency across datasets. |
| D13 | Save per-image predictions for every run | **RESOLVED** | **Yes.** Small files; makes stats reproducible and baseline-vs-compressed comparisons naturally paired. |
| D14 | Learning rate for the 3-epoch pruning fine-tune | **RESOLVED** | The plan never fixed this. Use a **small constant LR well below the baseline's** so recovery does not retrain from scratch. Default **1e-5** (~10x below the 1e-4 baseline); apply the same value to **all models**. Adjustable if recovery is clearly under- or over-shooting, but log any change. **As implemented (noted 2026-10-31, unchanged):** `torch.optim.AdamW(params, lr=1e-5)` with no `weight_decay` argument, so PyTorch's default **weight decay 0.01** applies (not the baseline's 1e-4, D10); constant LR, no scheduler, no validation-based selection (the model after the last of 3 epochs is kept). The `ft0` control uses exactly this fine-tune. |
| D19 | Baseline-adequacy sensitivity analysis (camera-ready revision) | **RESOLVED** | Checks whether the epoch-1 best-val-AUROC baseline reflects a training fault and whether the quantization and one-shot results hold for a converged reference. **Decision: add a sensitivity family, not a replacement.** Retrain each baseline (2 models × seeds 0–2) with the identical recipe (Section 5, D10), log per-epoch validation AUROC/ECE to `results/training_curves/`, and keep the **final-epoch** checkpoint as setting `last` (`train.py --selection last`). Apply q8/q6/q4, p30/p50/p70 one-shot, `ft0` and p70 +FT to it as `last_<setting>` (paired against `last`, via `src/utils/run_id.split_setting`). Final epoch, not a val-ECE-selected epoch, so D17's reasoning (do not tune the reference toward low ECE) still holds. Main study, frozen `base` checkpoints and all existing rows are unchanged; new rows are appended. MPS is not bit-deterministic, so the re-run's curves are reported as a re-run, not as the original runs' curves. Settings listed under `sensitivity:` in `experiment.yaml`; runner `scripts/run_sensitivity.sh`. |

## 14. Status (update as you go)

- [x] Repository skeleton and Poetry environment
- [x] ISIC 2019 downloaded (images, ground truth, metadata) — citations in README (copied from the ISIC data page, pre-submission Task 9)
- [x] NIH ChestX-ray14 downloaded (112,120 PNGs, `Data_Entry_2017.csv`) — not used: NIH **dropped** (D18)
- [x] Metadata explored: columns verified against real files, missing counts measured (ISIC: 384 missing sex, 437 missing age, 2,084 missing lesion_id, 17.9% MEL; NIH: Effusion 13,317 pos, 16 ages > 100)
- [ ] Open decisions resolved (D1, D3–D18 settled; **D2 still open**) and configs authored (configs done)
- [x] Standard metadata table and tests
- [x] Splits created, tested and committed (ISIC)
- [x] Image cache built (ISIC)
- [x] Model factory, dataset class, training loop
- [x] ResNet18 baseline (one seed) trained
- [x] `predict` and metrics implemented and tested
- [x] Quantization and pruning implemented and tested
- [x] First end-to-end run logged in `results.csv`
- [x] NIH label chosen (D1: Effusion) — NIH runs **dropped, not pending** (D18)
- [x] Full matrix run for the frozen scope: ISIC × {ResNet18, MobileNetV3-small} × 10 settings × 3 seeds (60 runs)
- [x] ~~DeiT-Tiny runs~~ — **dropped, not pending** (D3)
- [x] ~~NIH ChestX-ray14 split, cache and runs~~ — **dropped, not pending** (D18)
- [x] Statistics and figures (main F1–F5, supplementary S1–S8, Tables 1, 2, 2b)
- [ ] Draft complete; outside reader; submitted on CMT

Pre-submission fixes (2026-10-31; spec in `.agents/tasks/presubmission-fixes.md`):

- [x] Task 1: `ft0` no-pruning fine-tune control (code, config and 6 runs done 2026-10-31; control row in Table 1)
- [x] Task 2: one standard-deviation convention (sample std, ddof=1) in one shared function (`src/analysis/aggregate.sample_std`); FINDINGS seed tables generated by `scripts/update_docs.py`
- [x] Task 3: every k/3 claim audited against `stats.csv` with `_consistent_k` (`scripts/k_audit.py`)
- [x] Task 4: Figure 3 ECE vs base-rate sanity check and caption sentence
- [x] Task 5: main figure set changed (Figure 5 panel (a) only; Figure 3 main)
- [x] Task 6: normalised subgroup loss table (floor-effect check) in FINDINGS F12
- [x] Task 7: wording and Limitations in `FINDINGS.md`, plus the generated `ft0` result note (F4, F7)
- [x] Task 8: plan and decision log updated to the real scope
- [x] Task 9: freeze, reproducibility check, README, tag `submission-v1` (local tag, not pushed)

## 15. Decision log

| Date | Decision | Who |
|------|----------|-----|
| 2026-10-16 | Flat `src/` layout (no package-name folder); Poetry for environments | Person A |
| 2026-10-16 | Verified real data columns against the plan's [VERIFY] expectations: ISIC ground-truth and metadata headers match exactly; NIH `Data_Entry_2017.csv` matches with extra harmless columns (select by name, not position). | Person A |
| 2026-10-16 | D1: chest X-ray label = **Effusion**. `prepare_data` must print pos/neg per subgroup per split before locking. | Person A |
| 2026-10-16 | D4: model variant = **MobileNetV3-small**. Watch depthwise-conv sensitivity at 4-bit; run compression on one baseline early. | Person A |
| 2026-10-16 | D5: quantize all conv+linear weights incl. first/last; BN/LN stay float; prune all but the final classifier. | Person A |
| 2026-10-16 | D6: missing sex/age kept for training, excluded from that subgroup's eval; log counts per split; overall metrics use all rows. | Person A |
| 2026-10-16 | D7: missing `lesion_id` (~8.2%) → each image its own group. Add exact-duplicate hash check; check missingness concentration by subgroup/label; note residual leakage risk in limitations. | Person A |
| 2026-10-16 | D8: NIH ages > 100 (16 rows) → set age to missing, keep the rows (consistent with D6). | Person A |
| 2026-10-16 | D9: bootstrap resampling unit = `group_id`. | Person A |
| 2026-10-16 | D10: batch 32, weight decay 1e-4, cosine schedule. | Person A |
| 2026-10-16 | D11: ISIC binary label = `MEL == 1` (confirmed `UNK = 0` everywhere, one diagnosis per row). | Person A |
| 2026-10-16 | D12: use our own splits (not NIH official lists). D13: save per-image predictions for every run. | Person A |
| 2026-10-16 | **D14 (new): pruning fine-tune LR = small constant well below baseline; default 1e-5, same for all models.** | Person A |
| 2026-10-16 | D3: keep DeiT-Tiny provisionally; re-evaluate ~22 Oct and drop if the pipeline isn't solid. | Person A |
| 2026-10-16 | D2 remains **open**: confirm task ownership with collaborator. | — |
| 2026-10-16 | **D15 (new): duplicate images co-located** — byte-identical images (SHA-256 of file bytes) get a shared `group_id` before splitting, implemented in the config-driven loader so ISIC and NIH both inherit it; no rows dropped. Resolves the D7 residual-leakage channel (50 ISIC pairs). | Person A |
| 2026-10-30 | **D3: DeiT-Tiny dropped. D18 (new): NIH ChestX-ray14 dropped from the submission.** Scope frozen at ISIC × {ResNet18, MobileNetV3-small} × 10 settings × 3 seeds (60 runs). Moving to figures, tables and writing. | Person A |
| 2026-10-31 | Scope (a): DeiT-Tiny and NIH ChestX-ray14 dropped for time, paper scoped to ISIC 2019 with both as future work. **Already logged as D3 and D18 (2026-10-30, entry above); not a new decision.** Scope notes added to Sections 1, 11 and 17; Section 14 marks both as dropped, not pending. | Authors (pre-submission task list) |
| 2026-10-31 | **(b) `ft0` control added** (Section 9): sparsity 0, then the identical +FT fine-tune (same `_finetune_pruned` code path: 3 epochs, AdamW lr 1e-5 constant, default weight decay 0.01, no scheduler, last epoch kept, class-weighted BCE, augmented train loader), from the same-seed baseline; 2 models × 3 seeds. Tests whether the +FT gain over the epoch-1 baseline comes from extra training rather than pruning. Table 1 control row only; kept out of figures and Table 2. | Authors (pre-submission task list) |
| 2026-10-31 | D14 implementation fact recorded (no behaviour change): the fine-tune AdamW uses PyTorch's default weight decay 0.01, not the baseline's 1e-4 (D10). Methods should state it. | Authors (pre-submission task list) |
| 2026-10-31 | **(c) Standard-deviation convention = sample std (ddof=1)** over the 3 seeds, in one shared function for every table, figure and the findings log (pre-submission Task 2). | Authors (pre-submission task list) |
| 2026-10-31 | **(d) Main figure set changed** (pre-submission Task 5): Figure 5 keeps panel (a) only (quantization vs nominal size); Figure 3 becomes a main figure. Main set: Figures 1, 2, 3, 4, 5(a) plus Tables 1 and 2. | Authors (pre-submission task list) |
| 2026-12-05 | Paper accepted at TAIMMA 2027. Camera-ready revision tracked in the private paper repo. **D19 (new): final-epoch baseline sensitivity family (`last`, `last_<setting>`)** with per-epoch validation curves; main study unchanged. | Authors (camera-ready revision) |
| 2026-10-22 | **D17 (new): keep best-val-AUROC baseline selection** — sweep showed calibration is epoch-dependent (ECE worst at epoch 1, better by epoch 6–8) but no lr/wd config wins at its best-AUROC epoch. Rejected calibration-aware selection to avoid contaminating the H2 ECE measurement; high baseline ECE is a reported finding; F4 handled via the one-shot pruning ablation. Existing runs stand. | Person A |
| 2026-10-16 | **D16 (new): composite-key stratification** — splits stratify on `label × age_group` (not label alone; sex excluded because it fragments strata to ~1 group/cell and breaks the group-disjoint splitter) so rare age×label cells (e.g. young melanoma) stay proportional across splits. Keep the three age bands; no merging unless a group genuinely cannot clear ≥50 positives. Fixed seed, regenerate once, freeze; no seed-shopping. | Person A |

## 16. Timeline

- **15 to 21 Oct: working pipeline.** Agree on plan, shared repo. ISIC download, splits, ResNet18 baseline. Quantization, pruning and evaluation code. Start NIH download; request CheXpert or MIMIC access (bonus only). Person B: Springer template, reading list, check TAIMMA's legitimacy (Springer CCIS listing, fees, remote presentation option).
- **22 to 28 Oct: full study.** Add MobileNetV3, DeiT-Tiny and chest X-ray (DeiT-Tiny and chest X-ray later dropped, D3/D18). Run the full matrix, build tables and figures as results arrive. Draft Methods and Results.
- **29 Oct to 3 Nov: write and submit.** Introduction, Related Work, Discussion, Limitations. One outside reader. Submit by 3 Nov on CMT.

## 17. From results to paper

| Paper output | Comes from |
|---|---|
| Table: overall AUROC by model and compression setting | `results.csv`, `group_type = overall` |
| Figure: per-subgroup degradation with confidence intervals | Same-seed join of compressed vs baseline rows; `stats.csv` |
| Figure: calibration (ECE) by subgroup and compression level | `results.csv`, `ece` column |
| Figure: subgroup size vs degradation | `n`, `n_pos` vs derived degradation |

Paper outline (short paper, 6+ pages): Introduction; Related work (fairness-aware pruning and quantization, and why an audit of standard compression is still needed); Method; Results (overall, subgroup, calibration, compression strength); Discussion and limitations; Conclusion.

**Limitations to state:** sex and age are coarse proxy attributes; one dataset only (ISIC 2019; NIH ChestX-ray14 dropped, D18) and two models (DeiT-Tiny dropped, D3); quantization is simulated and weights-only; no clinical conclusions are claimed. The full list is in the Limitations section of `FINDINGS.md`.

> **Scope note (2026-10-30, D3/D18):** every paper output above comes from the ISIC 2019 runs of ResNet18 and MobileNetV3-small only.
