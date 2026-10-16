# Phase 0 + Phase 1 — Verification Note

First iteration (no `phase01-review.json` present). Implements PROJECT_PLAN.md Section 4
(4.2 standard table, 4.3 splits, 4.4 subgroup rule, 4.5 cache gated), Section 10 module
contracts for `utils/seed.py`, `utils/device.py`, `data/metadata.py`, `data/splits.py`,
the config-driven rule (12.6), and decisions D1, D4–D14.

**No git commit was made** (per instruction — the human reviews the gate numbers before
the split is frozen). The split CSV is left on disk for review and was not regenerated
after the clean run.

## Files created/filled

| File | Implements |
|---|---|
| `configs/isic2019.yaml` | Section 4.1/4.2/4.3 for ISIC; D11, D7, D6 (sex mapping), age bands |
| `configs/chestxray14.yaml` | Section 4 config for NIH (authored only; no splits built); D1, D8 |
| `configs/experiment.yaml` | Sections 5/6/9; D4, D5, D10, D14 (config only, no code consumes yet) |
| `src/utils/seed.py` | Section 10 `set_seed`; rule 12.5 |
| `src/utils/device.py` | Section 10 `get_device`; rule 12.9 |
| `src/utils/logging.py` | Section 4.2 / D6 missing-count logging helper |
| `src/data/metadata.py` | Section 4.2 standard table; D1, D6, D7, D8, D11 |
| `src/data/splits.py` | Section 4.3 splits (`make_splits`, `load_splits`, `write_splits`); D9/D12 |
| `tests/test_splits.py` | Section 4.3 split tests (leakage/ratio/balance/partition/determinism) |
| `scripts/prepare_data.py` | Sections 4.2–4.5 entry point + D1/D6/D7 gate reports; `--build-cache` gated |

Untouched (confirmed still 0 bytes): `src/models/*`, `src/compression/*`,
`src/evaluation/*`, `scripts/train.py`, `scripts/compress.py`, `scripts/evaluate.py`,
`tests/test_metrics.py`. Not created: `src/evaluation/stats.py`, `src/utils/results_log.py`.

## Commands run and results

### 1. `poetry run pytest` — PASS
```
5 passed in 6.32s
```
(`tests/test_splits.py`; `tests/test_metrics.py` is empty/collected as nothing.)

### 2. Config assertions — PASS (`configs ok`)
experiment.yaml finetune_lr==1e-5, batch_size==32, models[1]==mobilenetv3_small;
isic2019 label column MEL, sex male->M, test ratio 0.15; chestxray14 token Effusion,
age_outlier_max 100, 12 image dirs.

### 3. Metadata loader on real ISIC — PASS (matches verified data facts)
- rows: **25,331**
- columns: exactly `image_id, path, group_id, label, sex, age, age_group`
- positives (MEL==1, D11): **4,522** (prevalence 0.1785)
- missing sex: **384**; missing age: **437**; missing age_group: **437**
- group_id missing after D7 fallback: **0**; rows filled from fallback: **2,084** (8.23%)

### 4. `poetry run python scripts/prepare_data.py --config configs/isic2019.yaml` — clean run

Per-column missing counts (D6): sex 384, age 437, age_group 437, group_id 0, label 0.

**Exact-duplicate image hash check (D7 follow-up a):**
- images hashed: 25,331; unreadable: 0
- duplicate hash groups (size > 1): **50**; images involved: **100**
- examples include `['ISIC_0012127_downsampled', 'ISIC_0012970_downsampled']`,
  `['ISIC_0024366', 'ISIC_0029861']`, …
- **Residual leakage risk:** 50 byte-identical image pairs exist; some can straddle
  splits because they carry different image_ids (and, if lesion_id is missing, different
  fallback group_ids). Flag in the paper's limitations (D7 note).

**Missing-lesion_id concentration (D7 follow-up b):**
- overall fallback rate: 2,084 / 25,331 = **8.23%**
- by sex: F 7.30%, M 7.30%, **missing-sex 68.49%** (263/384) — missingness is NOT
  concentrated in M vs F, but the missing-lesion_id rows overlap heavily with the
  missing-sex rows.
- by label: negative 8.40%, positive 7.45% — no meaningful concentration by label.

**Per-subgroup per-split pos/neg (Section 4.4 gate) — TEST split:**

sex:
- F: pos 260, neg 1403 — OK
- M: pos 377, neg 1530 — OK

age_group:
- 40-65: pos 375, neg 1641 — OK
- <40:  pos 55,  neg 620  — OK (smallest positive count; the one to watch)
- >65:  pos 207, neg 666  — OK

All test subgroups clear the ≥50 positives AND ≥50 negatives rule. Smallest is
age `<40` at 55 positives.

### 5. Split CSV integrity — PASS
- `data/splits/isic2019_split.csv`: 25,331 rows, columns exactly `image_id,split`,
  split values {train, val, test}.
- counts: train 18,093 (0.7143), val 3,619 (0.1429), test 3,619 (0.1429) — within the
  ±0.05 tolerance of 70/15/15 (group-disjoint stratification cannot hit it exactly).
- **No group_id spans splits** on the real data (13,931 groups, each in exactly 1 split).

## Still unverified / out of scope this phase

- **NIH end-to-end:** `chestxray14.yaml` is authored but `load_metadata`/`make_splits`
  were NOT run on NIH (per task scope). The NIH-specific code paths (token_in_pipe label,
  multi-dir path resolution, age>100→missing D8) are exercised only via the ISIC run and
  code review, not against the 112k-row NIH file.
- **Image cache (`--build-cache`):** implemented but not executed (gated; verification run
  is fast). The 224×224 resize/write loop is unverified at scale.
- **Exact duplicate split-straddling:** the 50 duplicate pairs were detected and reported
  but NOT de-duplicated or forced into the same split — this is a decision for the human
  (treating it would change the split, which is out of scope here). Left as a limitation.
- **experiment.yaml training/compression keys:** config only; no code reads them yet.
- **Split is not committed** — awaiting human review of the gate numbers above.
