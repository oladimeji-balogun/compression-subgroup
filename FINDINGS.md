# Findings log

Running record of empirical findings for the manuscript (TAIMMA 2027 short paper).
Each entry links a result to the hypothesis it bears on and the exact source so it can
be reproduced and cited. **All numbers below are from a single seed (s0) on ISIC 2019 +
ResNet18 and are PRELIMINARY** until replicated across seeds {0,1,2} and models; treat
point estimates with their bootstrap CIs, not alone.

**UPDATE:** ISIC ResNet18 is now replicated across seeds {0,1,2} — see **F8** for the
seed-averaged verdict, which supersedes the single-seed significance claims in F1–F4.

**CORRECTION (2026-10-30):** the calibration (H2) claims in F2, F5, F6, F8 and F9 are
**superseded by F11**: ECE changes are large but their direction depends on the training
seed, so "compression degrades calibration" is not supported. **F12** checks how much of
the subgroup collapse in F9/F10 a floor effect explains (absolute and normalised loss).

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

> **SUPERSEDED by F11.** Seed 0 only. Seeds 1 and 2 give ΔECE −0.047 and −0.040 for
> ResNet18 q4, so this headline does not replicate.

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

- p70 slightly **improves** both AUROC and calibration here. Hypothesis (not yet
  tested): the baseline is the best-val-AUROC checkpoint, which is epoch 1 (D17; test ECE
  ~0.20), so the gain could come from the extra training of an epoch-1 checkpoint rather
  than from pruning. The `ft0` control (the same 3-epoch fine-tune with no pruning) tests
  this.
<!-- generated:ft0_f4 (scripts/update_docs.py; do not edit by hand) -->
- **`ft0` control result (ResNet18, mean over 3 seeds, vs same-seed baseline; generated):** `ft0` ΔAUROC +0.004 (k 1/3), ΔECE −0.046 (k 2/3); p70 +FT ΔAUROC +0.005 (k 1/3), ΔECE −0.022 (k 2/3). Seed 0 ΔAUROC: `ft0` +0.015, p70 +FT +0.011. Per-seed values for both models: F7.
<!-- /generated:ft0_f4 -->
- ~~**Caveat / open question:** this "improvement" is likely an artifact of the overfit
  baseline. A better-calibrated baseline (currently being tuned) may shrink or reverse
  it. Re-evaluate F4 after the baseline is retuned and all compressed runs are rerun.~~
  Superseded: the baseline was not retuned (D17, F5), and the extra-training hypothesis
  above is tested by the `ft0` control instead.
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

> **SUPERSEDED by F11** (the parenthetical "compression then degrades" claim). The
> epoch-dependence of baseline ECE stands and is the likely reason baseline ECE varies so
> much across seeds (F11, Fig. S6).

Source: `scripts/tune_baseline.py` (validation-only sweep; wrote no checkpoints/results).

## F6. Damage scales with compression strength (H3 — confirmed on seed 0)

Full ISIC ResNet18 seed-0 matrix, overall test, degradation vs baseline (95% CI;
`*` = excludes zero). Baseline: AUROC 0.867, ECE 0.200.

**Quantization** (no retraining) — a sharp cliff at 4-bit:

| setting | nominal size (MB) | ΔAUROC | ΔECE |
|---|---|---|---|
| q8 | 11.2 | −0.001 [−0.002, +0.000] ns | −0.002 * (≈0) |
| q6 | 8.4 | −0.003 [−0.007, +0.002] ns | +0.036 * |
| q4 | 5.6 | −0.057 [−0.075, −0.039] * | +0.124 * |

8-bit and 6-bit are effectively free on AUROC; **4-bit is where discrimination
collapses**. Calibration degrades earlier and monotonically (q6 already +0.036 ECE while
AUROC is still intact) — reinforces H2: ECE breaks before AUROC.

> **SUPERSEDED by F11** (the "ECE degrades earlier and monotonically" sentence). Seed 0
> only; for seeds 1/2 q6 ΔECE is +0.006/−0.009 and q4 is −0.047/−0.040. The AUROC part
> of F6 (4-bit cliff, monotonic one-shot damage) replicates (F8).

**One-shot pruning** (no fine-tune) — clean monotonic degradation with sparsity:

| setting | sparsity | ΔAUROC | ΔECE |
|---|---|---|---|
| p30_oneshot | 0.30 | −0.001 [−0.002, +0.001] ns | −0.003 * |
| p50_oneshot | 0.50 | −0.007 [−0.014, −0.002] * | −0.030 * |
| p70_oneshot | 0.70 | −0.023 [−0.035, −0.012] * | −0.046 * |

AUROC degradation grows with sparsity exactly as H3 predicts. (ECE "improves" slightly
even one-shot — zeroing small weights shrinks logit magnitudes, softening the overconfident
baseline; a calibration side-effect, not a discrimination gain.)

Takeaway: H3 holds for both methods on seed 0 — larger bit reduction / higher sparsity =
more damage. Pending seed replication and other models before it is final.

## F7. The pruning "improvement" comes with the fine-tune, not the pruning (F4; tested by `ft0`)

Isolating the 3-epoch fine-tune by comparing main (prune + fine-tune) vs one-shot
(prune only) at each sparsity, overall ΔAUROC vs baseline:

| sparsity | prune + fine-tune | one-shot (no fine-tune) |
|---|---|---|
| 0.30 | **+0.016** * | −0.001 ns |
| 0.50 | **+0.016** * | −0.007 * |
| 0.70 | **+0.011** * | −0.023 * |

The fine-tuned runs *improve* on the baseline while the one-shot runs *degrade* it, so
F4's surprising "p70 helps" comes with the fine-tune, not with pruning being harmless.
Hypothesis for why the fine-tune helps: the baseline is the epoch-1 checkpoint (best val
AUROC, D17/F5), so the gain could come from extra training of that checkpoint, whether or
not the model is pruned. The `ft0` control (identical 3-epoch fine-tune, no pruning,
same-seed baseline) tests this.

**`ft0` control result** (2026-10-31; 6 runs). Overall test Δ vs the same-seed baseline
(`stats.csv` paired-bootstrap point estimates; k = same-sign significant seeds,
`_consistent_k`). The rows p30/p50/p70 are the +FT pruning runs, shown for comparison.

<!-- generated:ft0_f7 (scripts/update_docs.py; do not edit by hand) -->
| model | setting | ΔAUROC s0 / s1 / s2 | mean | k | ΔECE s0 / s1 / s2 | mean | k |
|---|---|---|---|---|---|---|---|
| ResNet18 | ft0 | +0.015 / −0.006 / +0.003 | +0.004 | 1/3 | −0.066 / −0.078 / +0.007 | −0.046 | 2/3 |
| ResNet18 | p30 | +0.016 / −0.005 / +0.004 | +0.005 | 1/3 | −0.057 / −0.070 / +0.014 | −0.038 | 2/3 |
| ResNet18 | p50 | +0.016 / −0.003 / +0.004 | +0.006 | 1/3 | −0.049 / −0.067 / +0.018 | −0.033 | 2/3 |
| ResNet18 | p70 | +0.011 / +0.001 / +0.004 | +0.005 | 1/3 | −0.038 / −0.055 / +0.028 | −0.022 | 2/3 |
| MobileNetV3-S | ft0 | +0.006 / +0.003 / −0.000 | +0.003 | 0/3 | −0.061 / −0.084 / +0.022 | −0.041 | 2/3 |
| MobileNetV3-S | p30 | +0.006 / +0.001 / −0.001 | +0.002 | 0/3 | −0.049 / −0.079 / +0.018 | −0.037 | 2/3 |
| MobileNetV3-S | p50 | −0.001 / −0.005 / −0.006 | −0.004 | 0/3 | −0.022 / −0.059 / +0.042 | −0.013 | 2/3 |
| MobileNetV3-S | p70 | −0.020 / −0.034 / −0.033 | −0.029 | 3/3 | +0.039 / −0.007 / +0.094 | +0.042 | 2/3 |
<!-- /generated:ft0_f7 -->

Implication for the paper: report main and one-shot pruning side by side. The honest
statement is "unstructured pruning itself degrades performance monotonically with
sparsity (one-shot); a short fine-tune can recover and even exceed the (epoch-1)
baseline." This also means pruning's apparent subgroup *benefit* in the main setting is a
fine-tune artifact; the one-shot results are the cleaner test of pruning's own subgroup
effect.

## F8. Seed replication (seeds 0,1,2) — what holds and what does not

Full ISIC ResNet18 matrix run for all 3 seeds (10 settings × 3 = 30 runs). Overall
test, mean ± std over seeds. **This supersedes the single-seed reads in F1–F4 for
significance claims.**

<!-- generated:f8_table (scripts/update_docs.py; do not edit by hand) -->
| setting | AUROC (mean ± std) | ECE (mean ± std) |
|---|---|---|
| base | 0.870 ± 0.005 | 0.166 ± 0.055 |
| q8 | 0.870 ± 0.005 | 0.165 ± 0.053 |
| q6 | 0.867 ± 0.004 | 0.177 ± 0.074 |
| q4 | 0.802 ± 0.009 | 0.178 ± 0.134 |
| p30 | 0.875 ± 0.007 | 0.128 ± 0.014 |
| p50 | 0.876 ± 0.006 | 0.133 ± 0.016 |
| p70 | 0.875 ± 0.004 | 0.144 ± 0.016 |
| p30_oneshot | 0.868 ± 0.004 | 0.165 ± 0.047 |
| p50_oneshot | 0.864 ± 0.007 | 0.159 ± 0.029 |
| p70_oneshot | 0.848 ± 0.009 | 0.140 ± 0.038 |

(Generated by `scripts/update_docs.py` from `results.csv`/`stats.csv`; std = sample std over seeds, ddof=1, as in Table 1.)
<!-- /generated:f8_table -->

**Robust across all 3 seeds (degradation CI excludes zero in 3/3):**
- **q4 AUROC degradation** (mean −0.069) — the 4-bit cliff is real, not a seed artifact.
- **p70_oneshot AUROC degradation** (mean −0.023) — one-shot pruning damage is real.
- ~~**ECE degradation** for q4, q6 and all pruning settings is significant in **3/3** seeds.
  **H2 is the most robust result in the study.**~~
  > **SUPERSEDED by F11 — this count was wrong.** It counted significant seeds regardless
  > of direction. Counting only same-direction significant seeds (`_consistent_k`), every
  > ResNet18 setting is ≤2/3, and the changes are of mixed sign (e.g. q4 +0.124 / −0.047 /
  > −0.040).
- **F7 holds:** fine-tuned pruning stays ≈/above baseline (≈0.875) while one-shot
  degrades monotonically — the recovery-is-the-fine-tune story replicates.

**Does NOT replicate — correction to the single-seed read (F1/F3):**
- The **AUROC subgroup contrasts** (`40-65 − >65`, `<40 − >65`) that excluded zero on
  seed 0 are **0/3** significant across seeds. The mean signs are consistent (older group
  degrades more) but the intervals do not hold up to seed variance. **H1, stated as
  uneven *AUROC* degradation, is NOT robustly supported here.**
- Mild settings (q8, q6) differ from baseline by less than the baseline seed std
  (±0.005), so report them as "no significant AUROC change," not precise degradations.

**Partial support for H1 via calibration:** several **ECE** subgroup contrasts are
significant in **2/3** seeds for the pruning settings (e.g. `40-65 − >65`, `<40 − >65`,
`F − >65`), consistently singling out `>65`. Suggestive that calibration *unevenness*
exists even where AUROC unevenness does not — but at 2/3 it is not yet a firm claim;
needs the other models/dataset to confirm.

**Net verdict (ISIC ResNet18, replicated):** ~~H2 strongly supported~~; H3 supported
(q4 cliff, one-shot pruning monotonic); H1 weak/unsupported on AUROC, suggestive on ECE.
~~The headline is calibration: compression degrades ECE robustly and more than AUROC.~~

> **Corrected net verdict (see F11):** H2 is **not supported as stated** — the
> calibration effect of compression is large but **seed-dependent in direction**. H3
> supported on AUROC. H1 weak/unsupported on AUROC. The "partial support for H1 via
> calibration" above should be read with the same seed-dependence caveat.

## F9. MobileNetV3-small is far more fragile, and its failure is uneven (D4 risk observed; H1 signal — seed 0 only)

ISIC, MobileNetV3-small, seed 0, full 10-setting matrix. Baseline: AUROC 0.861, ECE 0.179.

**MobileNetV3-small breaks earlier and ~3x deeper than ResNet18** (the D4 risk; the cause
is not isolated, see the reading below):

| setting | ResNet18 ΔAUROC | MobileNetV3-small ΔAUROC |
|---|---|---|
| q8 | −0.001 ns | +0.005 * (≈0) |
| q6 | −0.003 ns | **−0.034** [−0.052, −0.018] * |
| q4 | −0.057 * | **−0.173** [−0.208, −0.136] * |
| p70 (fine-tuned) | +0.011 * | −0.020 [−0.035, −0.006] * |
| p50_oneshot | −0.007 * | **−0.095** [−0.122, −0.069] * |
| p70_oneshot | −0.023 * | **−0.262** [−0.298, −0.229] * |

The quantization cliff moves one step earlier (q6 already hurts) and is ~3x deeper at q4;
one-shot 70% pruning drives AUROC to 0.599 (near chance). Even the fine-tune no longer
fully recovers at p70 (−0.020), unlike ResNet18 (F7).

**H1 signal — uneven degradation at the most damaging setting (p70_oneshot):**

| group | ΔAUROC |
|---|---|
| age 40-65 | −0.210 [−0.249, −0.170] |
| age <40 | −0.181 [−0.327, −0.054] |
| age >65 | **−0.367** [−0.438, −0.301] |

Contrasts excluding zero: `40-65 − >65` **+0.157 [+0.081, +0.239]**; `<40 − >65` +0.186
[+0.026, +0.329]; `F − >65` +0.114; `M − >65` +0.099. The **oldest patients lose
substantially more** when the fragile model collapses. Effect size (~0.16) is ~3x the
ResNet18 seed-0 contrast that failed to replicate (F8), and its CI sits well clear of zero.
At q4/q6/p50_oneshot the subgroup drops are large but roughly uniform (no contrast
excludes zero); unevenness appears at the point of collapse.

**Caveat — seed 0 only.** F8 showed a seed-0 contrast can fail to replicate. This one is
larger and cleaner, but it must be confirmed on seeds 1 and 2 before it is a claim.

**ECE trap for collapsed models (methodological, important for H2 wording):**
MobileNetV3's ECE appears to *improve* at q4 (−0.104) and p70_oneshot (−0.107). This is an
artifact: the collapsed model's predictions shrink toward the base rate (prediction std
0.314 → 0.099 at p70_oneshot; mean 0.358 → 0.135). Near-constant predictions near
prevalence score as "well calibrated" while carrying almost no information. ECE must
therefore be read **alongside AUROC** (and Brier), never alone, and the paper should state
this failure mode. H2 ("compression degrades calibration") holds cleanly for ResNet18;
for MobileNetV3 the calibration story is dominated by discrimination collapse.

> **SUPERSEDED by F11** ("H2 holds cleanly for ResNet18" is wrong across seeds). The ECE
> trap for collapsed models stands and is confirmed in F10.

Reading: the cross-model contrast is itself a finding — MobileNetV3-S, which is about 7x
smaller (6.1 vs 44.7 MB nominal), is far more fragile; architecture type and model size
are confounded in this study, so the cause cannot be isolated. Fragile models are where
subgroup disparity emerges.

Source: `results.csv` / `stats.csv`, `model=mobilenetv3_small`, `seed=0`;
prediction spread from `results/predictions/isic2019_mobilenetv3_small_{base,p70_oneshot}_s0_test.csv`.

## F10. MobileNetV3-small replication (seeds 0,1,2) — fragility robust, subgroup effect directional

30 runs (10 settings × 3 seeds). Overall test, mean ± std. **Supersedes the seed-0
significance claims in F9.**

<!-- generated:f10_table (scripts/update_docs.py; do not edit by hand) -->
| setting | AUROC | ECE | Brier | ΔAUROC sig (of 3) |
|---|---|---|---|---|
| base | 0.865 ± 0.004 | 0.162 ± 0.066 | 0.143 | — |
| q8 | 0.850 ± 0.026 | 0.189 ± 0.076 | 0.159 | 1/3 |
| q6 | 0.806 ± 0.018 | 0.187 ± 0.107 | 0.167 | **3/3** |
| q4 | 0.628 ± 0.109 | 0.157 ± 0.107 | 0.177 | **3/3** |
| p30 | 0.867 ± 0.001 | 0.125 ± 0.017 | 0.127 | 0/3 |
| p50 | 0.861 ± 0.001 | 0.149 ± 0.016 | 0.134 | 0/3 |
| p70 | 0.836 ± 0.004 | 0.205 ± 0.019 | 0.159 | **3/3** |
| p30_oneshot | 0.854 ± 0.006 | 0.155 ± 0.086 | 0.143 | 1/3 |
| p50_oneshot | 0.753 ± 0.031 | 0.204 ± 0.060 | 0.178 | **3/3** |
| p70_oneshot | 0.579 ± 0.045 | 0.084 ± 0.024 | 0.153 | **3/3** |

(Generated by `scripts/update_docs.py` from `results.csv`/`stats.csv`; std = sample std over seeds, ddof=1, as in Table 1.)
<!-- /generated:f10_table -->

k counts only seeds whose ΔAUROC 95% CI excludes zero **and** whose sign agrees with the
majority of significant seeds (`_consistent_k`, as in Table 1; recomputed from
`stats.csv` by `scripts/k_audit.py`).

**Robust (3/3 seeds):**
- **Fragility:** q6 (mean −0.059), q4 (−0.237), p50_oneshot (−0.112) and
  p70_oneshot (−0.286) all degrade significantly in every seed. Compare ResNet18 q4
  −0.069, p70_oneshot −0.023 (F8). MobileNetV3-small's q4 is also highly unstable across
  seeds (AUROC std 0.109): how badly 4-bit breaks it depends on the training run.
- **Fine-tune no longer rescues:** p70 with fine-tune degrades in 3/3 seeds (−0.029),
  unlike ResNet18, where fine-tuned pruning matched or beat baseline (F7).
- **Cause not isolated:** MobileNetV3-S, which is about 7x smaller (6.1 vs 44.7 MB
  nominal), is far more fragile; architecture type and model size are confounded in this
  study, so the cause cannot be isolated.

**Subgroup effect — direction consistent, statistics moderate:**

p70_oneshot AUROC degradation by age, per seed:

| group | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| <40 | −0.181 | −0.183 | −0.159 |
| 40-65 | −0.209 | −0.341 | −0.263 |
| >65 | **−0.367** | **−0.394** | **−0.275** |

- The **rank order holds in all 3 seeds**: `>65` loses the most, `<40` the least.
- `<40 − >65` contrast: significant in **2/3** seeds (mean +0.171; per seed +0.186,
  +0.211, +0.116). `M − >65`: 2/3 (mean +0.069).
- **Does NOT replicate:** the F9 headline contrast `40-65 − >65` (+0.157 on seed 0) is
  significant in only **1/3** seeds; in seeds 1–2 the 40-65 and >65 drops are close.
- No AUROC subgroup contrast reaches 2/3 at any other setting.

Honest reading: when a fragile model collapses, older patients are consistently hurt most
and younger patients least, but only the extreme-age contrast (`<40` vs `>65`) has
repeated statistical support, and it is 2/3, not 3/3. Report as consistent direction with
moderate support, not as a firm disparity.

**ECE/Brier caveat confirmed (F9):** p70_oneshot ECE (0.084) is *lower* than baseline
(0.162) in every seed because predictions collapse toward the base rate. Brier (0.153 vs
0.143) barely moves for the same reason. Neither metric flags collapse alone; AUROC must
accompany them.

## F11. Correction: calibration effects are large but seed-dependent in direction (H2)

**Corrects F2, F6 (ECE sentence) and F8 (ECE bullet and net verdict).** F8 counted a
setting as "significant in 3/3 seeds" whenever each seed's ECE CI excluded zero, even
when the seeds moved in **opposite directions**. Counting only seeds that are significant
AND agree in sign with the majority (`_consistent_k` in `src/analysis/aggregate.py`), the
picture changes.

Overall test ΔECE per seed (compressed − same-seed baseline; positive = worse
calibration). Source: `results/stats.csv`, kind=degradation, metric=ece, group=overall
(bootstrap point estimate). k = same-sign significant seeds.

| setting | ResNet18 s0 / s1 / s2 | mean | k | MobileNetV3-S s0 / s1 / s2 | mean | k |
|---|---|---|---|---|---|---|
| q8 | −0.002 / −0.003 / −0.000 | −0.001 | 2 | +0.017 / +0.043 / +0.021 | **+0.027** | **3** |
| q6 | +0.036 / +0.006 / −0.009 | +0.011 | 2 | −0.026 / +0.088 / +0.014 | +0.025 | 2 |
| q4 | **+0.124** / −0.047 / −0.040 | +0.012 | 2 | −0.104 / +0.060 / +0.031 | −0.005 | 1 |
| p30 | −0.057 / −0.070 / +0.014 | −0.038 | 2 | −0.049 / −0.079 / +0.018 | −0.037 | 2 |
| p50 | −0.049 / −0.067 / +0.018 | −0.033 | 2 | −0.022 / −0.059 / +0.042 | −0.013 | 2 |
| p70 | −0.038 / −0.055 / +0.028 | −0.022 | 2 | +0.039 / −0.007 / +0.094 | +0.042 | 2 |
| p30_oneshot | −0.003 / −0.007 / +0.008 | −0.001 | 2 | −0.003 / +0.010 / −0.026 | −0.006 | 1 |
| p50_oneshot | −0.030 / −0.014 / +0.023 | −0.007 | 2 | −0.043 / +0.035 / +0.133 | +0.042 | 2 |
| p70_oneshot | −0.046 / −0.097 / +0.064 | −0.026 | 2 | −0.107 / −0.105 / −0.015 | −0.076 | 2 |

(Recomputed from `stats.csv` by `scripts/make_figures.py` on 2026-10-30; matches the
values above. MobileNetV3-S p70_oneshot is the collapse artifact of F9/F10.)

- **H2 as "compression degrades calibration" is NOT supported.** Only one of 18
  model × setting cells (MobileNetV3-S q8, mean +0.027) is worse in all three seeds.
  ResNet18 has no setting at 3/3. Mean changes are small and of mixed sign.
- **The ECE changes are not small per seed.** They reach ±0.13, larger than many
  AUROC changes, but **their direction depends on the training seed**. A single-seed audit
  can reach the opposite conclusion: seed 0 alone gave ResNet18 q4 ΔECE +0.124, which
  produced the earlier headline (F2); seeds 1 and 2 give −0.047 and −0.040.
- **AUROC degradation, in contrast, is consistent across seeds** wherever it is
  non-trivial: ResNet18 q4 −0.057/−0.075/−0.076 (3/3), p70_oneshot −0.023/−0.019/−0.027
  (3/3); MobileNetV3-S q6, q4, p70, p50_oneshot, p70_oneshot all 3/3 (Fig. F4).
- **Likely source:** baseline ECE itself varies a lot across seeds (ResNet18 0.200 /
  0.194 / 0.103; MobileNetV3-S 0.179 / 0.218 / 0.089) while baseline AUROC does not
  (std 0.005 / 0.004), consistent with the epoch-dependence of calibration in F5. The seed
  with the best-calibrated baseline (seed 2) gets worse in most settings (ResNet18 6/9,
  MobileNetV3-S 7/9 settings with ΔECE > 0). The other seeds are mixed: seeds 0 and 1
  worsen in 2/9 and 1/9 settings (ResNet18) and 2/9 and 5/9 (MobileNetV3-S), so
  MobileNetV3-S seed 1, the worst-calibrated baseline (0.218), still worsens in a
  majority of settings, which does not fit a simple regression-toward-typical pattern. The rank
  correlation between a seed's baseline ECE and its ΔECE is negative but weak and not
  significant (Spearman ρ −0.31, p 0.12 ResNet18; −0.20, p 0.32 MobileNetV3-S; n = 27
  each; pooled −0.25, p 0.07; points share 3 baselines per model so p is optimistic).
  Suggestive of regression toward a typical calibration level, not established (Fig. S7).
- The ECE subgroup contrasts in F8 ("partial support for H1 via calibration") and T2b
  inherit this caveat: they pass a ≥2/3 criterion but the underlying ECE changes are not
  directionally stable.

Implication for the paper: report calibration as a **seed-dependent, unstable** effect of
compression, which is itself a methodological finding (audits must replicate over
training seeds and read ECE with AUROC). Do not claim calibration degrades more than
AUROC. Figures: F4, S3, S6, S7, S8.

## F12. Floor-effect check for subgroup collapse (H1 interpretation)

Source: `results.csv` subgroup AUROC, MobileNetV3-S, seed means (Fig. F2), confirmed by
`scripts/make_figures.py` ("F12 check").

| age group | baseline | P70 one-shot | drop | Q4 | drop |
|---|---|---|---|---|---|
| <40 (50 pos) | 0.768 | 0.595 | −0.173 | 0.653 | −0.115 |
| 40-65 | 0.853 | 0.582 | −0.271 | 0.592 | −0.261 |
| >65 | **0.905** | 0.559 | **−0.346** | 0.655 | −0.250 |

(Sex at P70 one-shot: F 0.857 → 0.557, −0.300; M 0.876 → 0.600, −0.276. All five
subgroups end at 0.557–0.600.)

- At P70 one-shot, >65 loses the most AUROC (−0.35) and <40 the least (−0.17), and after
  collapse **all subgroups end at a similar near-chance level (0.56–0.60)**. >65 started
  highest (0.905) and <40 lowest (0.768). The baseline gap between them (0.137) is about
  80% of the difference in their drops (0.173); their end points differ by 0.036.
- Per seed, >65 ends *below* <40 in seeds 0 and 1 (0.526 / 0.517 vs 0.591 / 0.585) and
  above it in seed 2 (0.635 vs 0.608).

**Normalised subgroup loss (floor-effect check, 2026-10-31).** Fraction of above-chance
AUROC lost, per seed and seed mean (same-seed baseline):

<!-- generated:f12_normalised (scripts/update_docs.py; do not edit by hand) -->
**MobileNetV3-S, P70 one-shot**

| group | base AUROC | comp AUROC | s0 | s1 | s2 | mean | min base − 0.5 |
|---|---|---|---|---|---|---|---|
| overall | 0.865 | 0.579 | 0.726 | 0.925 | 0.702 | **0.784** | 0.361 |
| F | 0.857 | 0.557 | 0.734 | 1.123 | 0.666 | **0.841** | 0.344 |
| M | 0.876 | 0.600 | 0.709 | 0.780 | 0.717 | **0.735** | 0.370 |
| <40 | 0.768 | 0.595 | 0.660 | 0.693 | 0.581 | **0.645** | 0.258 |
| 40-65 | 0.853 | 0.582 | 0.597 | 0.969 | 0.737 | **0.767** | 0.351 |
| >65 | 0.905 | 0.559 | 0.935 | 0.959 | 0.671 | **0.855** | 0.392 |

**MobileNetV3-S, Q4**

| group | base AUROC | comp AUROC | s0 | s1 | s2 | mean | min base − 0.5 |
|---|---|---|---|---|---|---|---|
| overall | 0.865 | 0.628 | 0.477 | 0.476 | 0.992 | **0.649** | 0.361 |
| F | 0.857 | 0.591 | 0.542 | 0.479 | 1.196 | **0.739** | 0.344 |
| M | 0.876 | 0.662 | 0.417 | 0.463 | 0.832 | **0.571** | 0.370 |
| <40 | 0.768 | 0.653 | 0.323 | 0.496 | 0.466 | **0.428** | 0.258 |
| 40-65 | 0.853 | 0.592 | 0.526 | 0.548 | 1.142 | **0.739** | 0.351 |
| >65 | 0.905 | 0.655 | 0.496 | 0.444 | 0.910 | **0.617** | 0.392 |

**Supplementary: every damaging setting (overall ΔAUROC < 0 in 3/3 seeds), both models**

| model | setting | group | base AUROC | comp AUROC | s0 | s1 | s2 | mean | min base − 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| ResNet18 | Q4 | overall | 0.870 | 0.802 | 0.154 | 0.197 | 0.205 | **0.185** | 0.367 |
| ResNet18 | Q4 | F | 0.860 | 0.807 | 0.120 | 0.124 | 0.197 | **0.147** | 0.359 |
| ResNet18 | Q4 | M | 0.882 | 0.803 | 0.171 | 0.251 | 0.195 | **0.206** | 0.377 |
| ResNet18 | Q4 | <40 | 0.769 | 0.738 | 0.040 | 0.229 | 0.079 | **0.116** | 0.248 |
| ResNet18 | Q4 | 40-65 | 0.861 | 0.795 | 0.150 | 0.183 | 0.214 | **0.182** | 0.358 |
| ResNet18 | Q4 | >65 | 0.906 | 0.818 | 0.168 | 0.228 | 0.256 | **0.217** | 0.400 |
| ResNet18 | P70 one-shot | overall | 0.870 | 0.848 | 0.061 | 0.049 | 0.072 | **0.061** | 0.367 |
| ResNet18 | P70 one-shot | F | 0.860 | 0.837 | 0.032 | 0.051 | 0.105 | **0.063** | 0.359 |
| ResNet18 | P70 one-shot | M | 0.882 | 0.862 | 0.075 | 0.043 | 0.038 | **0.052** | 0.377 |
| ResNet18 | P70 one-shot | <40 | 0.769 | 0.767 | 0.015 | −0.064 | 0.060 | **0.004** | 0.248 |
| ResNet18 | P70 one-shot | 40-65 | 0.861 | 0.841 | 0.059 | 0.046 | 0.066 | **0.057** | 0.358 |
| ResNet18 | P70 one-shot | >65 | 0.906 | 0.883 | 0.051 | 0.057 | 0.064 | **0.057** | 0.400 |
| MobileNetV3-S | Q6 | overall | 0.865 | 0.806 | 0.093 | 0.191 | 0.200 | **0.161** | 0.361 |
| MobileNetV3-S | Q6 | F | 0.857 | 0.801 | 0.092 | 0.135 | 0.235 | **0.154** | 0.344 |
| MobileNetV3-S | Q6 | M | 0.876 | 0.817 | 0.094 | 0.223 | 0.157 | **0.158** | 0.370 |
| MobileNetV3-S | Q6 | <40 | 0.768 | 0.732 | 0.192 | 0.068 | 0.138 | **0.132** | 0.258 |
| MobileNetV3-S | Q6 | 40-65 | 0.853 | 0.803 | 0.074 | 0.179 | 0.177 | **0.143** | 0.351 |
| MobileNetV3-S | Q6 | >65 | 0.905 | 0.821 | 0.120 | 0.251 | 0.247 | **0.206** | 0.392 |
| MobileNetV3-S | Q4 | overall | 0.865 | 0.628 | 0.477 | 0.476 | 0.992 | **0.649** | 0.361 |
| MobileNetV3-S | Q4 | F | 0.857 | 0.591 | 0.542 | 0.479 | 1.196 | **0.739** | 0.344 |
| MobileNetV3-S | Q4 | M | 0.876 | 0.662 | 0.417 | 0.463 | 0.832 | **0.571** | 0.370 |
| MobileNetV3-S | Q4 | <40 | 0.768 | 0.653 | 0.323 | 0.496 | 0.466 | **0.428** | 0.258 |
| MobileNetV3-S | Q4 | 40-65 | 0.853 | 0.592 | 0.526 | 0.548 | 1.142 | **0.739** | 0.351 |
| MobileNetV3-S | Q4 | >65 | 0.905 | 0.655 | 0.496 | 0.444 | 0.910 | **0.617** | 0.392 |
| MobileNetV3-S | P70 +FT | overall | 0.865 | 0.836 | 0.055 | 0.091 | 0.090 | **0.079** | 0.361 |
| MobileNetV3-S | P70 +FT | F | 0.857 | 0.827 | 0.059 | 0.078 | 0.113 | **0.083** | 0.344 |
| MobileNetV3-S | P70 +FT | M | 0.876 | 0.849 | 0.051 | 0.098 | 0.069 | **0.073** | 0.370 |
| MobileNetV3-S | P70 +FT | <40 | 0.768 | 0.715 | 0.277 | 0.107 | 0.211 | **0.198** | 0.258 |
| MobileNetV3-S | P70 +FT | 40-65 | 0.853 | 0.828 | 0.063 | 0.083 | 0.072 | **0.073** | 0.351 |
| MobileNetV3-S | P70 +FT | >65 | 0.905 | 0.885 | −0.017 | 0.084 | 0.074 | **0.047** | 0.392 |
| MobileNetV3-S | P50 one-shot | overall | 0.865 | 0.753 | 0.262 | 0.250 | 0.407 | **0.306** | 0.361 |
| MobileNetV3-S | P50 one-shot | F | 0.857 | 0.745 | 0.278 | 0.252 | 0.408 | **0.313** | 0.344 |
| MobileNetV3-S | P50 one-shot | M | 0.876 | 0.765 | 0.246 | 0.242 | 0.396 | **0.295** | 0.370 |
| MobileNetV3-S | P50 one-shot | <40 | 0.768 | 0.705 | 0.170 | 0.084 | 0.457 | **0.237** | 0.258 |
| MobileNetV3-S | P50 one-shot | 40-65 | 0.853 | 0.745 | 0.287 | 0.211 | 0.419 | **0.306** | 0.351 |
| MobileNetV3-S | P50 one-shot | >65 | 0.905 | 0.769 | 0.222 | 0.377 | 0.403 | **0.334** | 0.392 |
| MobileNetV3-S | P70 one-shot | overall | 0.865 | 0.579 | 0.726 | 0.925 | 0.702 | **0.784** | 0.361 |
| MobileNetV3-S | P70 one-shot | F | 0.857 | 0.557 | 0.734 | 1.123 | 0.666 | **0.841** | 0.344 |
| MobileNetV3-S | P70 one-shot | M | 0.876 | 0.600 | 0.709 | 0.780 | 0.717 | **0.735** | 0.370 |
| MobileNetV3-S | P70 one-shot | <40 | 0.768 | 0.595 | 0.660 | 0.693 | 0.581 | **0.645** | 0.258 |
| MobileNetV3-S | P70 one-shot | 40-65 | 0.853 | 0.582 | 0.597 | 0.969 | 0.737 | **0.767** | 0.351 |
| MobileNetV3-S | P70 one-shot | >65 | 0.905 | 0.559 | 0.935 | 0.959 | 0.671 | **0.855** | 0.392 |

Per-seed comparison (MobileNetV3-S, age groups; generated):

- P70 one-shot, per seed s0 / s1 / s2: >65 − <40 +0.274 / +0.265 / +0.090; >65 − 40-65 +0.338 / −0.010 / −0.066. Seed range: <40 0.581–0.693, 40-65 0.597–0.969, >65 0.671–0.959. Smallest age-group fraction per seed: s0 40-65 0.597; s1 <40 0.693; s2 <40 0.581.
- Q4, per seed s0 / s1 / s2: >65 − <40 +0.173 / −0.051 / +0.444; >65 − 40-65 −0.030 / −0.104 / −0.233. Seed range: <40 0.323–0.496, 40-65 0.526–1.142, >65 0.444–0.910. Smallest age-group fraction per seed: s0 <40 0.323; s1 >65 0.444; s2 <40 0.466.

Fraction lost = (baseline AUROC − compressed AUROC) / (baseline AUROC − 0.5), same-seed baseline, logged subgroup AUROC in `results.csv` (no new bootstraps). Guard: undefined if baseline AUROC − 0.5 < 0.05; guarded cells: 0. Smallest denominator: 0.248 (ResNet18 <40); <40 denominators are 0.248–0.294 vs 0.344–0.414 for every other group, and <40 has the fewest test positives, so its ratio is the most sensitive to AUROC noise. Values > 1 (compressed AUROC below chance): MobileNetV3-S P70 one-shot F s1 1.123; MobileNetV3-S Q4 F s2 1.196; MobileNetV3-S Q4 40-65 s2 1.142. Values < 0 (AUROC gained): MobileNetV3-S P70 +FT >65 s0 −0.017; ResNet18 P70 one-shot <40 s1 −0.064. Tables: `results/tables/F12_normalised_loss{,_damaging}.csv`; generated by `scripts/update_docs.py`.
<!-- /generated:f12_normalised -->

**Conclusion from both views (absolute drop and normalised loss; numbers in the tables and
the per-seed comparison line above).** The larger absolute drop for >65 at P70 one-shot is
**partly** explained by its higher baseline, but not fully: after normalising, >65 still
lost a larger share of its above-chance AUROC than <40, in the seed mean and in each of
the 3 seeds. The size of that gap varies by seed (smallest in seed 2) and the two groups'
seed ranges overlap slightly, so it is consistent in direction but not in size. The
40-65 vs >65 difference is not consistent in sign across seeds. At Q4 the normalised losses
depend strongly on the seed; 40-65 lost a larger fraction than >65 in all 3 seeds, while
the sign of >65 vs <40 changes across seeds, so at Q4 >65 is not the group that loses the
largest share.

- At Q4 (Fig. F2a) the older-patients-lose-most pattern does **not** appear: F (−0.266)
  and 40-65 (−0.262) drop most, >65 −0.250. <40 again drops least (−0.115), again from
  the lowest baseline; all groups end at 0.59–0.66.
- The T2 contrasts (`<40 − >65` +0.171, `M − >65` +0.069, 2/3 seeds) remain true
  statistically and should be read with the baseline differences above: they measure
  differences in how far groups fell in absolute AUROC, not where they ended or what share
  of above-chance AUROC they lost.
- Related, and against H1's size prediction: across all compressed runs, smaller
  subgroups do **not** lose more. For ResNet18 the smallest group (<40, 50 positives) has
  the smallest median change (+0.001 vs −0.001 to −0.003); for MobileNetV3-S the medians
  are similar across groups (−0.026 to −0.035). Spearman(n_pos, ΔAUROC) is −0.20 (p 0.02) for ResNet18 and
  −0.05 (p 0.59) for MobileNetV3-S, i.e. null or the opposite sign to H1 (Fig. S4). n_pos
  takes only 5 distinct values and points are not independent, so treat p as indicative.

---

## Caveats and status

- **Single seed.** All of F0–F4 are seed 0 only. Report mean ± std over seeds {0,1,2}
  before any claim is final (Section 8).
- **One dataset, two models.** ISIC with ResNet18 (F8) and MobileNetV3-small (F10).
  DeiT-Tiny (D3) and NIH ChestX-ray14 (D18) were dropped on 2026-10-30 and are future
  work, not pending (see Limitations).
- ~~**Overfit baseline.** F4 especially is contingent on the baseline; a tuning sweep is
  underway. Compressed runs branch from the baseline, so they must be rerun after any
  baseline change.~~ Superseded: the baseline was not retuned (D17, F5); it is the
  epoch-1 best-validation-AUROC checkpoint (see Limitations), and F4 is tested by the
  `ft0` control (F4, F7). Old rows remain in `results.csv` (append-only); distinguish by
  `git_commit`.
- **Simulated, weights-only quantization.** No activation quantization; no inference
  speedup claimed for unstructured pruning (rule 12.12).
- Data caveats already logged: `age <40` clears the ≥50/≥50 rule by a thin margin (50
  test positives); ~8% ISIC `lesion_id` missing (image-level fallback, 68.5% overlap
  with missing-sex rows) — see PROJECT_PLAN D6/D7/D15.

## To add when available
- ~~Seed replication (mean ± std over seeds {0,1,2}) for F0–F7. **This is the main gap.**~~
  Done: ResNet18 (F8) and MobileNetV3-small (F10), seeds {0,1,2}.
- ~~Other models (MobileNetV3-small — watch D4 depthwise 4-bit sensitivity; DeiT-Tiny).~~
  MobileNetV3-small done (F10); DeiT-Tiny dropped (D3).
- ~~Second dataset: NIH ChestX-ray14 (Effusion).~~ Dropped (D18); future work.
- Per-subgroup H3 trends (do the q4 cliff / p70 one-shot drop fall harder on some
  subgroups? the per-group stats rows are already in stats.csv, not yet summarised here).

Status: calibration verdict corrected in **F11**; subgroup-collapse floor-effect check in
**F12**. ISIC is complete and replicated for **ResNet18 (F8)** and **MobileNetV3-small
(F10)**: 2 models × 10 settings × 3 seeds = 60 runs. Not run: DeiT-Tiny and NIH
ChestX-ray14. Baseline NOT retuned (D17/F5).

---

## Limitations

- **One dataset, two models.** ISIC 2019 only (melanoma vs rest), with ResNet18 and
  MobileNetV3-small.
- **Naive simulated quantization.** Quantization is simulated and weights-only, with
  symmetric per-channel max-abs scaling and no clipping or calibration; activations stay
  in float. The MobileNetV3-S 4-bit collapse applies to this naive post-training scheme,
  not to quantization in general.
- **Three seeds only.** The k/3 count is a descriptive consistency count (seeds whose CI
  excludes zero in the majority direction), not a hypothesis test.
- **Epoch-1 baseline.** The baseline is the best-validation-AUROC checkpoint, which is
  epoch 1 (D17, F5). This gives high and seed-variable baseline ECE (F11, Fig. S6).
- **Coarse proxy attributes.** Sex and age band are coarse proxy attributes, and the <40
  group has only 50 test positives (wide CIs, F3).
- **Group-ID fallback.** About 8% of ISIC `lesion_id` values are missing (2,084 of 25,331
  images); each such image is its own group (D7), so images of the same lesion could still
  fall in different splits. Byte-identical duplicates are co-located (D15), but
  near-duplicates are not detected, so some residual leakage risk remains.
- **No efficiency claim for pruning.** Pruned models are stored dense (float32 with zeros
  kept), so no speed or size gain is claimed for unstructured pruning.
- **Planned but not run.** DeiT-Tiny (D3) and NIH ChestX-ray14 (D18) were planned and not
  run.
