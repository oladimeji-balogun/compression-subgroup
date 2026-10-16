# Phase 0 + Phase 1 data-foundation review

The change authors three dataset configs (`isic2019`, `chestxray14`, `experiment`) and fills the data-foundation code: `set_seed`, `get_device`, a logging helper, a config-driven `load_metadata`, group-aware `make_splits`/`load_splits`/`write_splits`, split tests, and a `prepare_data.py` entry point that prints the verification-gate reports and writes the ISIC split CSV. Everything dataset-specific lives in YAML; the Python reads it. The ISIC run was executed and recorded (25,331 rows, 4,522 MEL positives, 384 missing sex, 2,084 fallback group_ids, split 0.714/0.143/0.143), `poetry run pytest` passed (5 tests), and no model/training/compression/evaluation code was created. Nothing was committed and the split CSV is left on disk for human review.

Watch for: the spec's cleaning order lists "remove duplicate images" as a step (Section 4.2), but the pipeline only *reports* byte-identical duplicates and never removes or co-locates them, so the 50 duplicate pairs (100 images) can straddle splits (confirmed). This is the one gap against the written spec; it is disclosed in the verification note as a limitation left to a human, which is a reasonable call for an audit study but should be an explicit logged decision rather than an implicit deferral.

**Verdict**: APPROVED

## High-level view

The config-driven contract holds. No path, column, hyperparameter, or decision value is hard-coded in Python; NIH's space-bearing columns and trailing empty column are handled by name-based selection, and the resolved decisions (D1, D6, D7, D8, D10, D11, D14) are each encoded where expected and match the verified data facts.

The split is group-disjoint and label-stratified via a two-cut `StratifiedGroupKFold`, deterministic under the fixed seed, and the recorded real-data run shows no group spanning splits with ratios inside the stated ±0.05 tolerance. The four required split properties plus determinism are tested on a synthetic fixture, not the real data.

The duplicate-image handling is the one divergence from the spec text. Section 4.2 names duplicate removal as a cleaning step; the implementation detects duplicates and prints them but does not act on them, so byte-identical images with different image_ids (and different fallback group_ids when lesion_id is missing) can land in different splits. The verification note calls this out as a residual leakage limitation.

The phase boundary is clean: `src/models`, `src/compression`, `src/evaluation`, the train/compress/evaluate scripts, and `tests/test_metrics.py` are untouched; `stats.py` and `results_log.py` were not created; no dependencies were added; nothing was git-committed.

<details>
<summary>Issues (2)</summary>

1. **Duplicate images not removed (spec divergence)** — Section 4.2 lists "remove duplicate images" in the cleaning order, but `load_metadata` never removes duplicates and `prepare_data` only reports them, so 50 byte-identical pairs can straddle splits (confirmed). Not blocking for a first gate run, but make the deferral an explicit logged decision (treat/keep) rather than an implicit limitation before the split is frozen.
2. **Duplicate detection is report-only and lives in the script, not the loader** — the dedup belongs in `metadata.py`'s cleaning order per the spec; if the human decides to co-locate or drop duplicates, that logic must move into the config-driven loader so NIH gets the same treatment (possible; currently only ISIC's fast path exercises it).

</details>

<details>
<summary>Details</summary>

### Config-driven contract and column-by-name selection

Nothing dataset-specific is hard-coded in Python. `load_metadata` pulls paths, column names, the label rule, the sex mapping, the group_id fallback, age boundaries, and the age-outlier cap entirely from the config dict, and `prepare_data` reads the split seed and ratios from the same source. The ISIC/NIH fork in `_read_source` keys off the presence of `ground_truth_csv` in the config rather than a dataset name literal, so one code path serves both.

NIH's awkward header is handled correctly: `_read_source` selects `[image_id, label column, sex, age, group_id]` by name and drops everything else, so the trailing empty column and the extra `Follow-up #` / `OriginalImage[...]` columns never enter the frame. The space-bearing names (`"Image Index"`, `"Finding Labels"`, `"Patient Gender"`, `"Patient Age"`, `"Patient ID"`) are quoted in the YAML and used as keys, never by position. This satisfies rule 9 and the Section 4.1 [VERIFY] note.

### Resolved decisions encoded correctly

D11 (ISIC label = MEL==1) is `onehot_equals` on column `MEL`, value `1.0`; the recorded run produced 4,522 positives, matching the verified count. D1 (NIH Effusion) is `token_in_pipe` splitting `Finding Labels` on `|` and testing membership, which correctly avoids substring false positives (e.g. a hypothetical "Effusion"-containing compound token is matched only as a whole pipe token). D6 is honored throughout: `set_seed` aside, no code path drops a row for missing sex or age, missing sex maps to `pd.NA`, and per-column missing counts are logged. D7 fills missing `lesion_id` with `image_id` and the run confirms 0 missing group_ids after fallback with 2,084 filled. D8 is config-gated by `age_outlier_max` (null for ISIC, 100 for NIH) and masks `age > cap` to NA without dropping rows.

The age-band boundaries match the spec exactly: `age < 40 → "<40"`, `40 <= age <= 65 → "40-65"`, `age > 65 → ">65"`, NA age stays NA. Both ends of the 40-65 band are inclusive as written. The sex mapping (`male→M`, `female→F` for ISIC; identity for NIH) is applied via `Series.map`, which yields `NA` for any unmapped or blank value — exactly the D6 "unmapped → missing" behavior.

D10 and D14 live in `experiment.yaml` (batch 32, weight decay 1e-4, cosine, AdamW lr 1e-4; pruning finetune_lr 1e-5 constant) with a comment stating no code consumes them this phase. D4 (mobilenetv3_small) and D5 (layer policy as descriptive strings) are recorded as names/strings only.

### Group-disjoint, label-stratified splits

`make_splits` sorts by `image_id` for a deterministic input order, then carves the test fold with `StratifiedGroupKFold(n_splits=round(1/test_frac), shuffle=True, random_state=seed)` and re-applies the same primitive to the remainder for validation at `val/(train+val)`. `StratifiedGroupKFold` is the right (and only) sklearn primitive that stratifies by label while keeping groups disjoint, so the "no group spans two splits" guarantee is structural, not probabilistic — the recorded run confirms 13,931 groups each in exactly one split. The split CSV carries exactly `image_id,split` and `load_splits` reads it back with string dtypes.

The two-cut approach cannot hit 70/15/15 exactly under group-disjoint stratification; the run landed at 0.714/0.143/0.143, inside the stated ±0.05 tolerance.

### Split tests cover the four required properties

`tests/test_splits.py` runs against a ~200-row synthetic fixture (not the real data, per rule 12.11) where each group owns 1-3 images sharing one label at ~20% prevalence. It checks all four spec-mandated properties — no group across splits (pairwise disjoint sets), ratios within ±0.05, per-split positive rate within ±0.10 of overall, and exact partition (every image in exactly one split, union equals input, uniqueness) — plus determinism (same seed → identical assignment). The fixture's group-constant labels correctly mirror the real data model where a lesion/patient has a single label.

### Duplicate-image handling diverges from the cleaning order

This is the one place the implementation departs from the spec text. Section 4.2's cleaning order is "load, build the binary label, remove duplicate images, build group_id, build age_group, report missing counts." `load_metadata` performs every step except duplicate removal; `prepare_data.report_duplicate_hashes` computes SHA-256 over file bytes and prints the 50 duplicate groups (100 images) but neither drops them nor forces them into one split. The consequence is concrete: two byte-identical images with different image_ids, and (when lesion_id is missing) different `image_id` fallback group_ids, can be assigned to different splits — a genuine, if small, leakage channel in an audit study whose whole point is clean subgroup measurement.

The verification note discloses this as a residual limitation and frames acting on it as a human decision, because de-duplicating would change the split — a defensible position for a first gate run since the data is reported, not silently mishandled. But the spec names removal as a step, so the deferral should be an explicit logged decision (keep vs. treat, and if treating, whether to drop or co-locate) before the split is frozen under rule 12.3. If the decision is to treat them, the logic belongs in the config-driven loader so NIH inherits it, not in the ISIC-only script path.

### Gate output completeness

`prepare_data` prints everything the gate requires: per-column missing counts (sex 384, age 437, age_group 437, group_id 0, label 0), the exact-duplicate hash summary, the lesion_id-missingness cross-tabs against sex and label (surfacing that fallback rows overlap heavily with missing-sex rows — a useful D7 follow-up finding), and the per-subgroup-per-split pos/neg table with an explicit ≥50/≥50 flag on the test split. The recorded test-split numbers clear the Section 4.4 rule for every subgroup, smallest being age `<40` at 55 positives. The 224×224 cache build is isolated in `build_cache` behind `--build-cache` and was not run, so the gate pass stayed fast.

### Phase boundary, dependencies, and git state

Confirmed on disk: `src/models`, `src/compression`, `src/evaluation`, `scripts/train.py`, `scripts/compress.py`, `scripts/evaluate.py`, and `tests/test_metrics.py` remain 0 bytes; `src/evaluation/stats.py` and `src/utils/results_log.py` do not exist. `pyproject.toml` and `poetry.lock` are unchanged (no dependency added). Git log shows HEAD still at the scaffolding commit with only working-tree modifications — nothing committed — and `data/splits/isic2019_split.csv` is present and untracked. All phase-boundary constraints hold.

### Utility helpers

`set_seed` seeds Python/NumPy/torch, sets `PYTHONHASHSEED`, guards MPS and cuDNN behind `hasattr`/availability checks, and requests deterministic algorithms with `warn_only=True` so MPS-unsupported ops don't hard-fail. `get_device` prefers MPS then CUDA then CPU. Both match the Section 10 contract.

</details>

<details>
<summary>File map</summary>

- `configs/isic2019.yaml` — ISIC paths, columns, D11 label rule, sex map, D7 fallback, age bands, split seed/ratios.
- `configs/chestxray14.yaml` — NIH config (authored, not run): 12 image dirs, D1 Effusion token, D8 age cap 100, name-quoted columns.
- `configs/experiment.yaml` — models, seeds, D10 optimizer, D5 layer policy strings, D14 pruning lr (config only).
- `src/utils/seed.py` — `set_seed` across RNGs with backend guards.
- `src/utils/device.py` — `get_device` (MPS/CUDA/CPU).
- `src/utils/logging.py` — `get_logger`, `log_missing_counts`.
- `src/data/metadata.py` — config-driven `load_metadata` standard table (no duplicate removal).
- `src/data/splits.py` — `make_splits` (two-cut StratifiedGroupKFold), `write_splits`, `load_splits`.
- `tests/test_splits.py` — synthetic-fixture tests: leakage, ratios, balance, partition, determinism.
- `scripts/prepare_data.py` — metadata→splits→CSV, gate reports, `--build-cache` gated.

</details>
