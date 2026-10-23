# Findings log

Running record of empirical findings for the manuscript (TAIMMA 2027 short paper).
Each entry links a result to the hypothesis it bears on and the exact source so it can
be reproduced and cited. **All numbers below are from a single seed (s0) on ISIC 2019 +
ResNet18 and are PRELIMINARY** until replicated across seeds {0,1,2} and models; treat
point estimates with their bootstrap CIs, not alone.

- Dataset: ISIC 2019, melanoma (`MEL==1`) vs rest, test split (3,619 images; 647 pos).
- Model: ResNet18, ImageNet-pretrained, full fine-tune, select best val AUROC.
- Compression: simulated per-channel weight quantization (no retrain); global
  magnitude pruning + 3-epoch fine-tune (D14 lr 1e-5).
- Stats: paired bootstrap, 1,000 resamples, resampling unit = `group_id` (D9),
  baseline and compressed share resample indices (paired). 95% percentile CIs.
- Sources: `results/results.csv` (per-run per-group metrics), `results/stats.csv`
  (degradation + contrast CIs), `results/predictions/*` (per-image probabilities).
- Reproduce: `scripts/evaluate.py` then `scripts/stats.py` for a run.

Hypotheses (from PROJECT_PLAN Section 1):
- **H1** Compression lowers subgroup AUROC unevenly; larger drop for smaller subgroups.
- **H2** Calibration (ECE) degrades more than AUROC, and also unevenly.
- **H3** Damage grows with compression strength.

---

## F0. Baseline subgroup disparity exists BEFORE any compression

Even the uncompressed baseline shows a large subgroup performance gap on test.

| Group | AUROC | ECE | n_pos | n_neg |
|---|---|---|---|---|
| overall | 0.867 | 0.200 | 647 | 2972 |
| sex F | 0.859 | 0.195 | 289 | 1368 |
| sex M | 0.877 | 0.203 | 346 | 1561 |
| age 40-65 | 0.858 | 0.181 | 341 | 1602 |
| age <40 | 0.748 | 0.278 | 50 | 607 |
| age >65 | 0.903 | 0.182 | 244 | 713 |

- The youngest band (`<40`) is both the **smallest** subgroup (50 test positives) and the
  **worst** on both AUROC (0.748) and calibration (ECE 0.278). Oldest (`>65`) is best
  (AUROC 0.903). A ~0.15 AUROC gap across age exists pre-compression.
- Implication for the paper: subgroup disparities are a property of the task/data, not
  only of compression. The audit measures the *change* compression adds on top.
- Source: `results.csv`, `run_id=isic2019_resnet18_base_s0`, `split=test`.

## F1. 4-bit quantization degrades AUROC overall and unevenly across age (H1)

Paired bootstrap, q4 vs baseline, AUROC degradation (comp − base):

| Group | ΔAUROC | 95% CI | excludes 0 |
|---|---|---|---|
| overall | −0.057 | [−0.075, −0.039] | yes |
| sex F | −0.043 | [−0.073, −0.015] | yes |
| sex M | −0.065 | [−0.093, −0.039] | yes |
| age 40-65 | −0.053 | [−0.078, −0.030] | yes |
| age <40 | −0.014 | [−0.122, +0.112] | **no** |
| age >65 | −0.069 | [−0.098, −0.043] | yes |

Subgroup contrasts (difference-of-differences) whose 95% CI excludes zero:
- `40-65 − >65`: −0.045 [−0.073, −0.020] — older group degrades significantly more.
- `<40 − >65`: −0.047 [−0.077, −0.021] — significant despite `<40`'s own wide CI
  (pairing tightens the contrast).

Reading: AUROC degradation under q4 is **statistically uneven across age** (supports
H1), though the direction is nuanced — see F3.

## F2. Calibration degrades far more than discrimination, and for every subgroup (H2)

Paired bootstrap, q4 vs baseline, ECE degradation (comp − base); positive = worse:

| Group | ΔECE | 95% CI | excludes 0 |
|---|---|---|---|
| overall | +0.124 | [+0.114, +0.133] | yes |
| sex F | +0.119 | [+0.107, +0.132] | yes |
| sex M | +0.129 | [+0.114, +0.144] | yes |
| age 40-65 | +0.113 | [+0.101, +0.124] | yes |
| age <40 | +0.111 | [+0.096, +0.125] | yes |
| age >65 | +0.158 | [+0.135, +0.183] | yes |

Reading: this is the strongest result so far and the paper's likely headline. Under q4,
ECE degradation is significant for **every** subgroup and roughly **double** the AUROC
degradation in magnitude (+0.124 ECE vs −0.057 AUROC overall). Worst calibration damage
falls on `>65` (+0.158). Directly supports H2 (calibration breaks more than accuracy,
and unevenly).

## F3. Smallest subgroup gives the least certain answer (methodological)

The `<40` group's q4 AUROC degradation is −0.014 with CI **[−0.122, +0.112]** — a very
wide interval straddling zero. The single-run point estimate alone ("young barely
affected") is misleading; the bootstrap shows the effect is **indistinguishable from
zero or from a large effect** with only 50 positives.

- This validates the study's methodology: reporting point estimates without CIs would
  misrepresent small-subgroup results. It also tempers a naive reading of H1 ("smaller
  subgroups suffer more") — here the smallest subgroup has the *least certain*, not
  necessarily the *largest*, degradation.
- Likely a Limitations + Methods point in the paper.

## F4. Pruning+fine-tune behaves very differently from quantization (method contrast; H3-relevant)

70% global magnitude pruning **with** a 3-epoch fine-tune (achieved sparsity exactly
0.700), vs baseline:

| Metric | q4 (no retrain) | p70 (prune + fine-tune) |
|---|---|---|
| ΔAUROC overall | −0.057 [−0.075, −0.039] | **+0.011** [+0.002, +0.021] |
| ΔECE overall | +0.124 [+0.114, +0.133] | **−0.039** [−0.044, −0.034] |

- p70 slightly **improves** both AUROC and calibration here. Interpretation: the fine-
  tune regularises an **overfit** baseline (val AUROC peaks at epoch 1, test ECE ~0.20),
  so recovery outweighs the damage from zeroing 70% of weights.
- **Caveat / open question:** this "improvement" is likely an artifact of the overfit
  baseline. A better-calibrated baseline (currently being tuned) may shrink or reverse
  it. Re-evaluate F4 after the baseline is retuned and all compressed runs are rerun.
- Even so, p70 subgroup contrasts still exclude zero (`F − M`: +0.012 [+0.003, +0.022];
  `40-65 − >65`: +0.020 [+0.006, +0.034]), so effects remain **uneven** regardless of
  mean direction (supports H1 independent of sign).
- Bearing on H3: comparing across strengths requires the full sweep (q8/q6/q4,
  p30/p50/p70); only q4 and p70 exist so far, so H3 is not yet testable.

## F5. Baseline calibration is epoch-dependent; best-AUROC selection picks the worst-calibrated epoch (methodological)

A validation-only sweep (lr {1e-4, 5e-5, 3e-5} × wd {1e-4, 1e-3}, 8 epochs, seed 0)
showed the same pattern in every configuration: **val ECE is worst at epoch 1 (~0.20–
0.24) and improves to ~0.08–0.12 by epochs 6–8**, while **val AUROC is highest at epoch 1**
and roughly flat thereafter. Examples (per-epoch val):

| config | epoch 1 AUROC / ECE | best later epoch AUROC / ECE |
|---|---|---|
| lr 1e-4, wd 1e-4 | 0.859 / 0.203 | ep2: 0.837 / 0.122 |
| lr 3e-5, wd 1e-4 | 0.851 / 0.244 | ep8: 0.839 / 0.080 |
| lr 5e-5, wd 1e-3 | 0.856 / 0.203 | ep8: 0.837 / 0.094 |

Because the baseline is selected on best val AUROC (Section 5), it lands on epoch 1 — the
least-calibrated epoch — which is why the baseline ECE is ~0.20 (F0/F2).

**Decision (D17): selection rule kept unchanged.** A calibration-aware tie-break was
considered and **rejected**: choosing the baseline toward low ECE would engineer the
reference calibration we then claim compression degrades (H2), contaminating the
measurement. No lr/wd config was better at its own best-AUROC epoch, so lr/wd are
unchanged too. The high baseline ECE is treated as a realistic, reported finding, not a
defect. The F4 overfit/pruning-recovery concern is handled via the one-shot pruning
ablation, not baseline re-selection.

Takeaway for the paper: worth a sentence in Methods/Limitations — standard AUROC-based
selection yields a poorly-calibrated baseline, which is itself part of the motivation
(compression then degrades an already-miscalibrated model).

Source: `scripts/tune_baseline.py` (validation-only sweep; wrote no checkpoints/results).

---

## Caveats and status

- **Single seed.** All of F0–F4 are seed 0 only. Report mean ± std over seeds {0,1,2}
  before any claim is final (Section 8).
- **One model, one dataset.** ISIC + ResNet18 only. MobileNetV3-small (watch D4
  depthwise-conv quantization sensitivity) and DeiT-Tiny, plus NIH ChestX-ray14
  (Effusion), still pending.
- **Overfit baseline.** F4 especially is contingent on the baseline; a tuning sweep is
  underway. Compressed runs branch from the baseline, so they must be rerun after any
  baseline change. Old rows remain in `results.csv` (append-only); distinguish by
  `git_commit`.
- **Simulated, weights-only quantization.** No activation quantization; no inference
  speedup claimed for unstructured pruning (rule 12.12).
- Data caveats already logged: `age <40` clears the ≥50/≥50 rule by a thin margin (50
  test positives); ~8% ISIC `lesion_id` missing (image-level fallback, 68.5% overlap
  with missing-sex rows) — see PROJECT_PLAN D6/D7/D15.

## To add when available
- Seed replication (mean ± std over seeds {0,1,2}) for F0–F4.
- Remaining compression settings (q8, q6, p30, p50) to test H3 (damage vs strength).
- One-shot pruning ablation (p*_oneshot) to separate pruning damage from fine-tune
  recovery — the proper handling of the F4 artifact (D17).
- Other models (MobileNetV3-small — watch D4 depthwise 4-bit sensitivity; DeiT-Tiny).
- Second dataset: NIH ChestX-ray14 (Effusion).

Note: the baseline is NOT being retuned (D17/F5), so F1–F4 stand as-is and do not need
rerunning against a new baseline — only seed/model/dataset replication is pending.
