# Draft captions (Figures 1–5, Tables 1–2, Table 2b, Supplementary S1–S8)

Common to every item: ISIC 2019 test split (3,619 images, 647 melanoma), melanoma vs rest.
Two models (ResNet18, MobileNetV3-small) × 10 settings × 3 seeds {0, 1, 2}. All AUROC and
ECE values are the logged values in `results/results.csv` (statistics from
`results/stats.csv`); none is recomputed for the figures. Quantization is simulated and
weights-only (symmetric per-channel, no retraining, no activation quantization). Sizes of
pruned models are nominal float32 (zeros still stored); no inference speedup is claimed
for unstructured pruning. ECE must always be read together with AUROC: a model whose
discrimination collapses can score a *lower* ECE (Fig. 3). Compression does **not**
reliably degrade calibration in this study: per-seed ECE changes are often large but
change sign across training seeds (Fig. 4, FINDINGS F11). Degradations (Δ, compressed
minus same-seed baseline) in Figs. 4, S1, S4, S7, S8 are the paired-bootstrap point
estimates in `results/stats.csv` (within 0.003 of the plain difference of logged values);
AUROC/ECE printed inside panels are the logged values in `results.csv`. Every "± std" and
every std error bar is the sample standard deviation over the 3 seeds (ddof=1).

**Main paper:** Figures 1, 2, 3, 4 and 5 (quantization vs nominal size only; the former
panel (a)) plus Tables 1 and 2. **Supplementary:** Table 2b and Figures S1–S8.

## Figure 1 — `F1_auroc_strength.{pdf,png}`

**Overall AUROC as compression gets stronger.** Test AUROC for (a) simulated weight
quantization at 8, 6 and 4 bits, (b) global magnitude pruning at 30/50/70% sparsity
followed by a 3-epoch fine-tune, and (c) the same pruning with no fine-tune (one-shot).
Lines with markers: mean over 3 seeds (ResNet18: blue circles, solid line;
MobileNetV3-S: vermillion squares, dash-dot line). Shaded band: min–max over the 3 seeds.
Dashed horizontal lines: each model's uncompressed baseline (seed mean; 0.870 and 0.865,
so the two nearly coincide). Dotted line: chance (0.5). ResNet18 barely moves except at
4 bits; MobileNetV3-S drops steeply at 4 bits (0.628, seeds 0.50–0.69) and at 50–70%
one-shot pruning (0.579 at 70%), while fine-tuning keeps pruned models near baseline.

## Figure 2 — `F2_subgroup_bars.{pdf,png}`

**Who loses most when MobileNetV3-S collapses.** Test AUROC per subgroup (sex: F, M; age:
<40, 40–65, >65) for (a) 4-bit quantization and (b) 70% one-shot pruning. Grey bars:
baseline; hatched vermillion bars: compressed model. Bar height: mean over 3 seeds; error
bars: standard deviation over the 3 seeds. Numbers above each pair: AUROC drop
(compressed minus baseline, seed means). Dotted line: chance (0.5). At 70% one-shot the
>65 group loses the most (−0.35) and <40 the least (−0.17), and this order holds in each
of the 3 seeds; of the age contrasts only <40 vs >65 has repeated statistical support
(2/3 seeds), and the only other supported contrast is M vs >65 (2/3 seeds; Table 2). At 4 bits the drops are large but the seed spread is wide and no contrast is
supported. The <40 group is the smallest (50 test positives). Note that before
compression >65 has the highest AUROC (0.905) and <40 the lowest (0.768), and after 70%
one-shot pruning every subgroup ends at a similar near-chance AUROC (0.56–0.60), so the
larger drop for >65 is partly explained by its higher starting point. Not fully: as a
share of its above-chance baseline AUROC, >65 still lost more than <40 in each of the 3
seeds (FINDINGS F12).

## Figure 3 — `F3_prediction_collapse.{pdf,png}`

**Why ECE is misleading when a model collapses.** Distribution of predicted melanoma
probability on the test set for MobileNetV3-S, seed 0: (a) baseline, (b) 70% one-shot
pruning. Filled blue: non-melanoma (y = 0); hatched vermillion outline: melanoma
(y = 1). Same 20 bins on [0, 1] and the same density scale in both panels. Dashed line:
test-set melanoma prevalence (base rate, 0.179). The AUROC and ECE in each panel are the
logged values for that run (`results.csv`, overall, test). The baseline ECE (0.17944) and
the base rate (647/3619 = 0.17878) are computed independently and agree only to three
decimals; their equality in this panel is a coincidence for this seed. The baseline separates the
classes; the pruned model squeezes both classes toward the base rate, so ECE improves
(0.179 → 0.070) while AUROC falls to 0.599, close to chance. Seed 0 was chosen as the
seed closest to the 3-seed means of prediction mean/std, AUROC and ECE across both
settings; the same pattern holds in every seed (70% one-shot ECE 0.070–0.113 vs
baseline 0.089–0.218, prediction std 0.08–0.10 vs 0.30–0.31).

## Figure 4 — `F4_calibration_by_seed.{pdf,png}`

**Calibration changes are large but flip sign across seeds; AUROC changes do not.**
Overall test ΔECE (top; positive = worse calibration) and ΔAUROC (bottom; negative =
worse) for each compressed setting, compressed minus the same-seed baseline, for (a, c)
ResNet18 and (b, d) MobileNetV3-S. Each seed is plotted separately (circle: seed 0,
triangle: seed 1, diamond: seed 2); filled markers: that seed's paired-bootstrap 95% CI
excludes zero; open: it does not. Black tick: mean over seeds. x: bit width for
quantization, sparsity (%) for pruning with fine-tune (+FT) and without (one-shot). Rows
share a y-axis across models. ECE changes reach ±0.13 but their sign depends on the seed:
ResNet18 4-bit is +0.124 for seed 0 and −0.047 / −0.040 for seeds 1 and 2. Only
MobileNetV3-S 8-bit is worse in all three seeds (mean +0.027). AUROC losses, where
non-trivial, have the same sign and similar size in every seed (e.g. ResNet18 4-bit
−0.057 / −0.075 / −0.076).

## Figure 5 — `F5_size_vs_auroc.{pdf,png}`

**How small can each model get before AUROC breaks?** Overall test AUROC under simulated
weight quantization against nominal model size (MB, log scale; size = bits × parameters),
joined baseline (32) → 8 → 6 → 4 bits, label = bits. Marker: mean over 3 seeds; error
bar: seed min–max. Dotted horizontal line: chance. ResNet18 keeps most of its AUROC down
to 4 bits (5.6 MB, 0.802 vs 0.870), while MobileNetV3-S loses AUROC already at 6 bits
(1.2 MB, 0.806) and breaks at 4 bits (0.8 MB, 0.628, seeds 0.50–0.69). Pruned models are
not shown (their AUROC is in Fig. 1(b, c); their nominal size is in Table 1).

## Table 1 — `results/tables/T1_main.{csv,tex}`

**Overall test performance by model and compression setting.** AUROC and ECE are
mean ± sample standard deviation (ddof=1) over 3 seeds. "ΔAUROC sig" = k/3, the number of seeds whose paired-bootstrap
95% CI for ΔAUROC (compressed minus the same-seed baseline; 1,000 resamples by
`group_id`, baseline and compressed sharing resample indices, 95% percentile interval)
excludes zero in a consistent direction (two significant seeds of opposite sign do not
count as a replication). Size is the nominal model size in MB: for quantized models,
bits × parameters; for pruned models, float32 with zeros still stored, so the size does
not shrink and no speedup is implied. Sparsity is the measured fraction of zero weights in
the prunable layers (all but the final classifier). Quantization is simulated and
weights-only. The last row, "FT only, 0% (control)" (setting `ft0`), is not a compression
setting: it applies the same 3-epoch fine-tune as the +FT rows with no pruning, starting
from the same-seed baseline, and its k/3 is against that baseline.

## Table 2 — `results/tables/T2_contrasts_auroc.{csv,tex}`

**Subgroup AUROC contrasts with repeated statistical support.** A contrast "A − B" is
ΔAUROC(A) − ΔAUROC(B), the difference of degradations; positive means B lost more AUROC
than A. Each per-seed contrast and its 95% CI come from the same paired bootstrap as
Table 1 (1,000 resamples by `group_id`, 95% percentile interval). Listed: contrasts whose
CI excludes zero in a consistent direction in at least 2 of 3 seeds (k/3), with the
across-seed mean. Only two qualify, both for MobileNetV3-S at 70% one-shot pruning:
<40 − >65 (+0.171, 2/3) and M − >65 (+0.069, 2/3). No AUROC contrast reaches 3/3.

## Table 2b (supplementary) — `results/tables/T2b_contrasts_all.csv`

The same ≥2/3-seed criterion applied to both metrics: 47 contrasts, of which 45 are ECE
and 2 are AUROC (the two rows of Table 2). ECE intervals are narrow, so many small ECE gaps
pass the criterion (|mean diff| median 0.019, range 0.004–0.078). They are reported for
completeness, not as headline disparities, and should be read with the collapse caveat
(Fig. 3).

---

# Supplementary figures

## Figure S1 — `S1_subgroup_heatmap.{pdf,png}`

**Subgroup AUROC degradation for every setting.** Mean over 3 seeds of ΔAUROC
(compressed minus same-seed baseline) per compressed setting (rows) and group (columns:
overall, sex, age) for (a) ResNet18 and (b) MobileNetV3-S. Same diverging colour scale in
both panels (PuOr; orange = AUROC lost, purple = gained); the value is printed in every
cell. `*`: the paired-bootstrap 95% CI excludes zero in the same direction in all 3
seeds. For ResNet18 only 4-bit and 70% one-shot cause consistent losses (≤0.09); the
fine-tuned pruned models gain slightly, most for <40. MobileNetV3-S loses up to 0.35;
the <40 group loses the least in every damaging setting except 70% +FT (where it loses
the most, −0.059), and its change is consistent across seeds only once (70% one-shot),
partly because it has only 50 test positives (wide CIs).

## Figure S2 — `S2_subgroup_bars_resnet18.{pdf,png}`

**Same as Figure 2, for ResNet18.** Test AUROC per subgroup, baseline (grey) vs
compressed (hatched blue), mean ± std over 3 seeds, for (a) 4-bit quantization and (b) 70%
one-shot pruning. Numbers: AUROC drop (seed means, 2 decimals). Exact drops at 4 bits:
F −0.053, M −0.079, <40 −0.031, 40–65 −0.066, >65 −0.088; at 70% one-shot: −0.023,
−0.020, −0.002, −0.021, −0.023. Drops are small and roughly uniform, with <40 losing least;
no ResNet18 AUROC contrast is supported in ≥2/3 seeds (Table 2).

## Figure S3 — `S3_reliability.{pdf,png}`

**Reliability diagrams: the same compression moves calibration in opposite directions.**
Observed melanoma rate vs mean predicted probability in the 15 equal-width bins used for
ECE (`src/evaluation/metrics.reliability_curve`), baseline (grey dashed, open circles) vs
compressed (model colour). Bins holding fewer than 20 images are drawn as small open
markers without a connecting line. Strip below: images per bin (log scale; grey =
baseline, hatched = compressed). Text: logged ECE and AUROC, baseline → compressed.
(a) ResNet18 4-bit, seed 0: ECE 0.200 → 0.324. (b) The same setting, seed 1: ECE
0.194 → 0.147, with a similar AUROC loss in both seeds (0.867 → 0.810; 0.876 → 0.802). (c)
MobileNetV3-S 70% one-shot, seed 0: predictions pile up below 0.5 and the curve flattens
near the base rate; ECE improves (0.179 → 0.070) while AUROC falls to 0.599.

## Figure S4 — `S4_size_vs_degradation.{pdf,png}`

**Smaller subgroups do not lose more AUROC.** Subgroup ΔAUROC for every compressed
setting and seed (9 × 3 = 27 points per subgroup, n = 135 per model) against subgroup
size, for (a) ResNet18 and (b) MobileNetV3-S. x: the five subgroups ordered by number of
test positives (shown under each label: <40 50, >65 244, F 289, 40–65 341, M 346); small
fixed horizontal jitter for visibility; black tick = median. Spearman rank correlation
between test positives and ΔAUROC (scipy): ResNet18 ρ = −0.20, p = 0.02; MobileNetV3-S
ρ = −0.05, p = 0.59 (pooled ρ = −0.10, p = 0.095). H1 predicts ρ > 0 (smaller groups lose
more); the data show no such effect, and for ResNet18 a weak effect in the opposite
direction. Points are not independent (shared settings, seeds and only five distinct
sizes), so the nominal p-values overstate significance and are not shown in the figure;
the ResNet18 value in particular should not be read as significant.

## Figure S5 — `S5_prediction_collapse_q4.{pdf,png}`

**4-bit MobileNetV3-S shrinks and shifts its predictions, but does not collapse onto the
base rate.** Same design as Figure 3 for MobileNetV3-S, seed 0: (a) baseline, (b) 4-bit
quantization. Seed 0 is the seed closest to the 3-seed means of 4-bit prediction
mean/std, AUROC and ECE. Prediction std falls from 0.314 to 0.191 (vs 0.099 at 70%
one-shot, Fig. 3) and the classes overlap more (AUROC 0.861 → 0.689), while ECE improves
(0.179 → 0.074). The other seeds differ: seed 1 shifts the mean prediction up (0.40 →
0.46) and ECE worsens (0.218 → 0.278); seed 2 shifts it down (0.26 → 0.16) from an already
well-calibrated baseline and ECE also worsens (0.089 → 0.119), with AUROC 0.503 (collapse).
So 4-bit changes MobileNetV3-S calibration in a seed-dependent direction.

## Figure S6 — `S6_baseline_seed_variability.{pdf,png}`

**Baseline AUROC is stable across seeds; baseline ECE is not.** Overall test (a) AUROC and
(b) ECE of the uncompressed baselines for each training seed (circle 0, triangle 1,
diamond 2); black tick and text: mean ± std over seeds. Both panels span the same
y-range width (0.25) so the spreads are directly comparable. AUROC: ResNet18 0.870 ±
0.005, MobileNetV3-S 0.865 ± 0.004. ECE: ResNet18 0.166 ± 0.055 (0.200, 0.194, 0.103),
MobileNetV3-S 0.162 ± 0.066 (0.179, 0.218, 0.089). Every compressed model is compared
against a baseline whose calibration differs this much across seeds, which is why ECE
changes flip sign (Fig. 4).

## Figure S7 — `S7_dece_vs_baseline_ece.{pdf,png}`

**Is the direction of the ECE change set by how well calibrated the baseline was?**
Overall ΔECE of each compressed setting (one point per setting; 9 per seed) against the
overall ECE of the same-seed baseline, for (a) ResNet18 and (b) MobileNetV3-S. Marker =
seed; filled = 95% CI excludes zero. Seed 2, the best-calibrated baseline for both models,
gets worse in most settings (6/9 and 7/9). The other seeds are mixed: seeds 0 and 1 worsen
in 2/9 and 1/9 settings (ResNet18) and 2/9 and 5/9 (MobileNetV3-S; seed 1 is its
worst-calibrated baseline yet worsens in a majority). The rank
correlation is negative but weak and not significant (Spearman ρ = −0.31, p = 0.12 and
ρ = −0.20, p = 0.32; n = 27 each; points share three baselines per model, so p is
optimistic). Suggestive of regression toward a typical calibration level, not
established.

## Figure S8 — `S8_subgroup_heatmap_ece.{pdf,png}`

**Subgroup ECE change for every setting (seed means hide sign flips).** Same layout as
Fig. S1 for ΔECE (positive = worse; orange = worse, purple = better; shared scale across
panels). `*`: CI excludes zero in the same direction in 3/3 seeds. Only 5 of 108 cells
qualify (MobileNetV3-S 8-bit overall, M, 40–65, >65; 70% one-shot <40, an improvement
caused by collapse). Seed means are small (|mean| ≤ 0.11) because per-seed changes of up
to ±0.13 often cancel (Fig. 4); read this figure as "no consistent subgroup calibration
effect", not as small effects.
