# Project Setup Investigation — compression-subgroup

Read-only investigation of the current state of the medical-imaging compression/subgroup audit study, carried out so the orchestrator can plan the next steps. No files were modified.

Project root: `/Users/oladimeji/Dev/research/compression-subgroup`
Investigation date: based on repo state as of the last commit `f0227e8` (2026-10-16).

---

## Summary answer (read this first)

The project is a **committed skeleton with real data downloaded, but zero implementation**. Concretely:

- **Every Python file under `src/`, `scripts/`, and `tests/` is 0 bytes** (empty stub). No functions, no classes, nothing. The directory tree matches the plan's layout, but no module contract from Section 10 is implemented — not even as a stub body.
- **All three config YAMLs (`configs/isic2019.yaml`, `configs/chestxray14.yaml`, `configs/experiment.yaml`) are also 0 bytes.** No paths, columns, seeds, ratios, bit-widths, or sparsities are configured. No open decision (D1–D13) has been encoded in config.
- **Two modules the plan explicitly adds as "new" do not exist at all on disk:** `src/evaluation/stats.py` and `src/utils/results_log.py`.
- **The data is genuinely present and healthy.** ISIC 2019 (25,331 images + both CSVs) and NIH ChestX-ray14 (112,120 PNGs across 12 archive folders + `Data_Entry_2017.csv`) are downloaded. Column names were verified against the real files and **match the plan's expectations** (NIH has a few extra columns the plan did not list).
- **The environment works:** Poetry `.venv` present, `poetry.lock` committed, `torch 2.14.1` imports and **MPS is available (`True`)**.
- **`data/splits/` is empty** (only `.gitkeep`). Nothing to protect yet; splits have never been generated. Good — this is the correct state before the pipeline exists.
- **`README.md` is a one-line title** ("# compression-subgroup"), missing the dataset citations and setup instructions the plan (Section 3) requires.
- **A documentation-location mismatch:** `AGENTS.md` and `CLAUDE.md` point to `docs/PROJECT_PLAN.md`, but the plan actually lives at the repo **root** (`PROJECT_PLAN.md`) and `docs/` does not exist. Also, `PROJECT_PLAN.md`, `AGENTS.md`, and `CLAUDE.md` are **untracked** (not yet committed).

**The single most logical next step** (per Section 11 run order) is to start building the ISIC + ResNet18 baseline pipeline end-to-end for one seed: fill in the ISIC config, then `metadata.py` → `splits.py` (+ tests) → commit the split → cache → `factory.py`/`dataset.py` → `train.py` → `evaluate.py`/`metrics.py` → first `results.csv` row. Before coding, a handful of open decisions (D1, D7, D8, D11) are now answerable from the data scanned below and should be logged.

---

## 1. Code state

### Directory trees (actual, on disk)

```
src/
  __init__.py                     (0 bytes)
  compression/__init__.py         (0 bytes)
  compression/pruning.py          (0 bytes)
  compression/quantization.py     (0 bytes)
  data/__init__.py                (0 bytes)
  data/dataset.py                 (0 bytes)
  data/metadata.py                (0 bytes)
  data/splits.py                  (0 bytes)
  evaluation/__init__.py          (0 bytes)
  evaluation/evaluate.py          (0 bytes)
  evaluation/metrics.py           (0 bytes)
  models/__init__.py              (0 bytes)
  models/factory.py               (0 bytes)
  utils/__init__.py               (0 bytes)
  utils/device.py                 (0 bytes)
  utils/logging.py                (0 bytes)
  utils/seed.py                   (0 bytes)
  # MISSING: evaluation/stats.py, utils/results_log.py

scripts/
  compress.py                     (0 bytes)
  evaluate.py                     (0 bytes)
  prepare_data.py                 (0 bytes)
  train.py                        (0 bytes)

tests/
  test_metrics.py                 (0 bytes)
  test_splits.py                  (0 bytes)

configs/
  chestxray14.yaml                (0 bytes)
  experiment.yaml                 (0 bytes)
  isic2019.yaml                   (0 bytes)

notebooks/                        (empty directory)

results/
  .gitkeep                        (only this)

data/splits/
  .gitkeep                        (only this)
```

`docs/` does not exist. `checkpoints/` contains only `.gitkeep`.

### Module-contract checklist (Section 10 of the plan)

Every expected symbol is **absent** — the file may exist as a 0-byte placeholder, but there is no implementation and no stub body.

| Module | Expected function(s) | File exists? | Implemented? |
|---|---|---|---|
| `utils/seed.py` | `set_seed(seed)` | yes (empty) | **No — empty** |
| `utils/device.py` | `get_device()` | yes (empty) | **No — empty** |
| `utils/logging.py` | (logging helpers) | yes (empty) | **No — empty** |
| `utils/results_log.py` | `append_results(rows)` | **No — file missing** | **No** |
| `data/metadata.py` | `load_metadata(dataset_cfg)` | yes (empty) | **No — empty** |
| `data/splits.py` | `make_splits(...)`, `load_splits(path)` | yes (empty) | **No — empty** |
| `data/dataset.py` | `ImageDataset(...)` | yes (empty) | **No — empty** |
| `models/factory.py` | `build_model(name, pretrained=True)` | yes (empty) | **No — empty** |
| `compression/quantization.py` | `quantize_weights(model, bits)` | yes (empty) | **No — empty** |
| `compression/pruning.py` | `prune_global`, `finalize_pruning`, `measure_sparsity` | yes (empty) | **No — empty** |
| `evaluation/evaluate.py` | `predict(model, loader, device)` | yes (empty) | **No — empty** |
| `evaluation/metrics.py` | `auroc`, `ece`, `subgroup_metrics(pred_df)` | yes (empty) | **No — empty** |
| `evaluation/stats.py` | `paired_bootstrap(...)` | **No — file missing** | **No** |
| `scripts/prepare_data.py` | metadata + splits + cache entry point | yes (empty) | **No — empty** |
| `scripts/train.py` | baseline training entry point | yes (empty) | **No — empty** |
| `scripts/compress.py` | compression entry point | yes (empty) | **No — empty** |
| `scripts/evaluate.py` | predict + metrics + log entry point | yes (empty) | **No — empty** |
| `tests/test_splits.py` | leakage/ratio/balance tests | yes (empty) | **No — empty** |
| `tests/test_metrics.py` | known-input metric tests | yes (empty) | **No — empty** |

Evidence: `find src scripts tests -name "*.py" -size +0c` returns nothing — i.e., not a single Python file exceeds 0 bytes. `src/evaluation/stats.py` and `src/utils/results_log.py` are not present in the tree at all.

Nothing can be said to "match the module contracts" yet — there is no code to compare against the contracts. The *scaffolding* (file names, directory layout, flat `src/` with `__init__.py` in every package) does match the plan's Section 3 layout, with the two "new" modules not yet created.

---

## 2. Config state

All three config files are **empty (0 bytes)**:

- `configs/isic2019.yaml` — 0 bytes
- `configs/chestxray14.yaml` — 0 bytes
- `configs/experiment.yaml` — 0 bytes

Consequences / observations:

- **No open decision is resolved in config.** The plan expects configs to carry paths, verified column names, split seed and ratios (Section 4.3), model list, bit widths `{8,6,4}`, sparsities `{30,50,70}`, seeds `{0,1,2}`, optimiser settings, batch size / weight decay / scheduler (D10). None of this exists yet.
- **No placeholders are filled** because there are no placeholders — the files are blank.
- This directly violates the project rule "read all paths and hyperparameters from `configs/`" in the sense that there is nothing to read; the configs must be authored before any script can run.

---

## 3. Data state — verified real columns

### 3a. ISIC 2019 (`data/raw/isic2019/`)

Directory listing:

```
ISIC_2019_Training_GroundTruth.csv   (1.29 MB)
ISIC_2019_Training_Metadata.csv      (1.21 MB)
ISIC_2019_Training_Input/            (directory, 25,335 entries)
```

**Ground-truth CSV header (exact, verified):**

```
image,MEL,NV,BCC,AK,BKL,DF,VASC,SCC,UNK
```

This **matches the plan's expectation exactly** (`image, MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK`).

Sample rows:
```
ISIC_0000000,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0
ISIC_0000002,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0
```

**Metadata CSV header (exact, verified):**

```
image,age_approx,anatom_site_general,lesion_id,sex
```

This **matches the plan's expectation exactly** (`image, age_approx, anatom_site_general, lesion_id, sex`).

Sample rows:
```
ISIC_0000000,55,anterior torso,,female
ISIC_0000003,30,upper extremity,,male
```

**Counts and missing-value scan (pandas):**

| Quantity | Value |
|---|---|
| Ground-truth rows | 25,331 (+ header) |
| Metadata rows | 25,331 (+ header) |
| Image JPEGs in `ISIC_2019_Training_Input/` | **25,331** (dir has 25,335 entries incl. `.DS_Store`, licence files etc.) |
| **MEL positives** (binary label) | **4,522 / 25,331 = 17.9%** |
| **UNK positives** | **0** (no `UNK=1` rows — relevant to D11: label is clean) |
| `sex` missing | **384** (male 13,286; female 11,661; NaN 384) |
| `age_approx` missing | **437** (range 0–85, mean 54.0, median 55) |
| `lesion_id` missing | **2,084 / 25,331 (~8.2%)**; 11,847 distinct non-null lesion IDs |

Notes:
- `sex` is lowercase `male`/`female` in the raw file, **not** `M`/`F`. The standard table (Section 4.2) wants `M`/`F`, so `metadata.py` must map it. (Not a conflict with the plan, just a transformation to implement.)
- `lesion_id` missing for ~8% of rows → **directly relevant to D7** (fallback group ID when `lesion_id` is missing). A common choice: use `image` as its own group when `lesion_id` is absent.
- `UNK=0` everywhere and `MEL` well-populated → **D11 (ISIC binary label = MEL==1) looks safe**; no unusual rows.
- `age_approx` max is 85, min 0; no implausible outliers on the ISIC side.

### 3b. NIH ChestX-ray14 (`data/raw/chestxray14/archive/`)

Directory listing (abridged):
```
Data_Entry_2017.csv   (7.86 MB)
BBox_List_2017.csv    (92 KB)
train_val_list.txt, test_list.txt
images_001 ... images_012   (12 archive folders, each containing an images/ subfolder of PNGs)
ARXIV_V5_CHESTXRAY.pdf, FAQ_CHESTXRAY.pdf, LOG_CHESTXRAY.pdf, README_CHESTXRAY.pdf
```

**`Data_Entry_2017.csv` header (exact, verified):**

```
Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Gender,View Position,OriginalImage[Width,Height],OriginalImagePixelSpacing[x,y],
```

Compared to the plan's expectation (`Image Index, Finding Labels (pipe-separated), Patient ID, Patient Age, Patient Gender, View Position`): **all expected columns are present with the exact names.** The real file has **extra columns** the plan did not mention — `Follow-up #`, `OriginalImage[Width,Height]`, `OriginalImagePixelSpacing[x,y]`, and a trailing empty column. These are harmless but the config/`metadata.py` should select columns by name, not position.

Sample rows (note pipe-separated multi-labels):
```
00000001_000.png,Cardiomegaly,0,1,58,M,PA,2682,2749,0.143,0.143
00000001_001.png,Cardiomegaly|Emphysema,1,1,58,M,PA,2894,2729,0.143,0.143
```

`BBox_List_2017.csv` header: `Image Index,Finding Label,Bbox [x,y,w,h],,,` (not needed for this study).

**Counts (pandas + find):**

| Quantity | Value |
|---|---|
| Data rows | 112,120 (+ header) |
| PNGs across `images_001..012` | **112,120** (matches row count) |
| Image archive folders | **12** (`images_001` through `images_012`) |
| Unique patients (`Patient ID`) | **30,805** |
| `Patient Gender` | M 63,340; F 48,780 (no missing) |
| `Patient Age` | mean 46.9, median 49, min 1, **max 414** |
| Ages > 100 (implausible) | **16** |
| `View Position` | PA 67,310; AP 44,810 |

**Finding-label frequencies (image-level, exploded on `|`)** — relevant to **D1 (which chest X-ray label to use)**:

| Finding | Count |
|---|---|
| No Finding | 60,361 |
| Infiltration | 19,894 |
| **Effusion** | **13,317** |
| Atelectasis | 11,559 |
| Nodule | 6,331 |
| Mass | 5,782 |
| Pneumothorax | 5,302 |
| Consolidation | 4,667 |
| Pleural_Thickening | 3,385 |
| Cardiomegaly | 2,776 |
| Emphysema | 2,516 |
| Edema | 2,303 |
| Fibrosis | 1,686 |
| Pneumonia | 1,431 |
| Hernia | 227 |

Interpretation for D1: the plan names **Effusion** as the example label, and with 13,317 positives it comfortably clears the Section 4.4 rule (≥50 positives and ≥50 negatives per subgroup) across sex and age bands. Infiltration (19,894) and Atelectasis (11,559) are the other high-count candidates. Pneumonia (1,431) and Hernia (227) are too small for robust subgroup analysis. **Effusion is the natural default for D1** and the data supports it.

Also note **D8 (NIH age outliers):** `Patient Age` max is 414 with 16 rows > 100 — a cleaning rule (e.g. drop or cap ages > 100) must be defined before building age bands, exactly as D8 anticipates.

---

## 4. Splits state

`data/splits/` contains **only `.gitkeep`** — no split CSVs exist. Nothing has been generated.

This is the **correct and expected** state at this stage: the plan says splits are created once and then frozen, and the generation code (`src/data/splits.py`, `scripts/prepare_data.py`) does not exist yet. There is nothing to protect or avoid-regenerating. When splits are generated, the file should be `data/splits/isic2019_split.csv` with columns `image_id, split`, committed, and covered by `tests/test_splits.py`.

---

## 5. Environment state

| Check | Result |
|---|---|
| `.venv/` present | **Yes** (Poetry virtualenv in-project) |
| `poetry.lock` present/committed | **Yes** (351 KB, tracked in git) |
| `pyproject.toml` deps | torch ≥2.14.1, torchvision, timm, numpy, pandas, scipy, scikit-learn, pillow, pyyaml, tqdm, matplotlib; dev: pytest, ruff, ipykernel, kaggle. Python `>=3.12,<3.14`. |
| `torch` import | **OK — `torch 2.14.1`** |
| **MPS available** | **`True`** |
| Packaging | `[tool.poetry] packages = [{ include = "src" }]` — flat `src` layout is installed, so `from src.evaluation.evaluate import ...` will resolve. |

The environment is ready for development on the M1 Max; `PYTORCH_ENABLE_MPS_FALLBACK=1` is expected to be set at runtime per the plan.

---

## 6. Git state

- **Current branch:** `main`
- **Recent commits:**
  - `f0227e8 (HEAD -> main)` chore: set up the project scaffolding and install dependencies
  - `947f809 (origin/main, origin/HEAD)` Initial commit
- **HEAD is one commit ahead of `origin/main`** (the scaffolding commit is local, not pushed).
- **Uncommitted / untracked changes (`git status --short`):**
  ```
  ?? AGENTS.md
  ?? CLAUDE.md
  ?? PROJECT_PLAN.md
  ```
  The three governing documents are **untracked** — they exist on disk but have never been committed. Everything else (empty source stubs, empty configs, lockfile, `.gitkeep`s) is already tracked (32 files tracked total).
- **`.gitignore`** ignores: `.venv/`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, `.DS_Store`, `.env`, `data/raw/`, `data/cache/`, `checkpoints/`, `*.pt`, `*.pth`, `*.onnx`. This correctly implements the plan's rule 8 (never commit raw data, cache, or checkpoints). Split CSVs and result tables are **not** ignored, so they can be committed as required.

Minor flag: `.DS_Store` files exist on disk in several data folders but are gitignored, so they won't be committed.

---

## 7. README

`README.md` contains exactly one line: `# compression-subgroup`. It is missing everything the plan (Section 3) expects of it: dataset citations (CC-BY-NC for ISIC — BCN_20000, HAM10000, MSK; ChestX-ray8/14 papers for NIH), setup instructions, and how-to-run. **This should be filled in**, though it is not on the critical path for the first pipeline run.

---

## 8. Plan vs reality gap

### Section 14 status checklist vs disk

| Plan checklist item | Marked in plan | Reality on disk |
|---|---|---|
| Repository skeleton and Poetry environment | **[x]** | ✅ True — tree + `.venv` + lockfile all present |
| ISIC 2019 downloaded and cited in README | [ ] | **Downloaded ✅ (25,331 images + both CSVs), but NOT cited** (README empty) |
| Metadata explored (columns, missing, subgroup counts) | [ ] | **Partially done by this investigation** (columns + missing counts now known); no code/config captures it yet |
| Standard metadata table and tests | [ ] | ❌ `metadata.py` empty; no tests |
| Splits created, tested, committed | [ ] | ❌ none exist |
| Image cache built | [ ] | ❌ `data/cache/` empty |
| Model factory, dataset class, training loop | [ ] | ❌ all empty |
| ResNet18 baseline (one seed) trained | [ ] | ❌ no checkpoints |
| `predict` and metrics implemented/tested | [ ] | ❌ empty |
| Quantization and pruning implemented/tested | [ ] | ❌ empty |
| First end-to-end run logged in `results.csv` | [ ] | ❌ no `results.csv` |
| NIH downloaded; label chosen (D1) | [ ] | **Downloaded ✅ (112,120 PNGs + CSV); D1 not yet chosen** but data now supports Effusion |
| Full matrix / stats / figures / draft | [ ] | ❌ not started |

**Net delta:** reality is slightly *ahead* of the checklist on data (both datasets are actually downloaded, not just ISIC) and slightly *behind* on documentation (README not updated, the three governing docs uncommitted). Everything from "standard metadata table" onward is untouched — all code is empty.

### Open decisions now answerable from the data (to log in Section 15)

- **D1 (chest X-ray label):** data supports **Effusion** (13,317 positives) as the default; Infiltration/Atelectasis are alternatives. Pneumonia/Hernia too small.
- **D7 (ISIC fallback group ID):** 2,084 / 25,331 rows (~8.2%) have no `lesion_id`; a fallback (e.g. treat `image` as its own group) is required.
- **D8 (NIH age outliers):** 16 rows with age > 100 (max 414); a capping/drop rule is needed before age bands.
- **D11 (ISIC binary label):** `UNK=0` across the board and MEL cleanly populated (17.9%); `MEL==1` is a safe binary label.
- **D6 (missing sex/age):** ISIC has 384 missing sex and 437 missing age — the "keep for training, exclude from that subgroup's evaluation, log counts" policy will actually be exercised.

### Documentation inconsistency to fix

`AGENTS.md` and `CLAUDE.md` both reference `docs/PROJECT_PLAN.md`, but the plan is at the repo **root** (`PROJECT_PLAN.md`) and `docs/` does not exist. Either move the plan into `docs/` or update the two pointers. Also commit the three untracked governing docs.

---

## Bottom line / recommended next step

**State:** A clean, correctly-structured skeleton with a working Poetry/MPS environment and both datasets fully downloaded and verified. **No implementation exists** — every `.py` and every config is empty, and two planned modules (`evaluation/stats.py`, `utils/results_log.py`) aren't created yet. Data columns were checked against the real files and match the plan; ISIC has 25,331 images (17.9% melanoma, ~8% missing lesion_id) and NIH has 112,120 images (Effusion = 13,317 positives, 16 age outliers).

**Most logical next step (follows Section 11 run order — ISIC + ResNet18, one seed, end-to-end first):**

1. **Author `configs/isic2019.yaml`** with verified paths and the real column names/mappings found above (sex `male`/`female` → `M`/`F`, label = `MEL==1`, group_id = `lesion_id` with image-level fallback, age bands `<40 / 40–65 / >65`), plus split seed and 70/15/15 ratios. Author `configs/experiment.yaml` with models, seeds `{0,1,2}`, bit widths `{8,6,4}`, sparsities `{30,50,70}`, optimiser and the D10 settings.
2. **Implement bottom-up:** `utils/seed.py`, `utils/device.py` → `data/metadata.py` (standard table + missing-count logging) → `data/splits.py` **with `tests/test_splits.py`** (leakage, ratios, label balance) → run `prepare_data.py`, then **commit the split CSV** (and never regenerate it).
3. **Then** `models/factory.py` (ResNet18, one-logit head) and `data/dataset.py` (cache-backed) → `scripts/train.py` for one ISIC+ResNet18 baseline seed → `evaluation/evaluate.py` + `evaluation/metrics.py` (**with `tests/test_metrics.py`**) + the new `utils/results_log.py` → produce the **first `results.csv` row end-to-end**. Compression (`quantization.py`, `pruning.py`, `evaluation/stats.py`) comes only after that baseline path works and is tested.
4. **Housekeeping (parallel, low priority):** fill in `README.md` with dataset citations + setup; fix the `docs/PROJECT_PLAN.md` vs root `PROJECT_PLAN.md` path mismatch in `AGENTS.md`/`CLAUDE.md`; commit the three untracked governing docs. Log D1/D6/D7/D8/D11 in Section 15 while the author is deciding.

Nothing in `data/splits/`, `results/`, or `checkpoints/` needs protecting yet — the append-only / never-regenerate rules become live the moment step 2 produces real artifacts.
