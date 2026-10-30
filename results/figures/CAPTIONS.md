# Draft captions (Figures 1–3, Tables 1–2, Table 2b)

Common to every item: ISIC 2019 test split (3,619 images, 647 melanoma), melanoma vs rest.
Two models (ResNet18, MobileNetV3-small) × 10 settings × 3 seeds {0, 1, 2}. All AUROC and
ECE values are the logged values in `results/results.csv` (statistics from
`results/stats.csv`); none is recomputed for the figures. Quantization is simulated and
weights-only (symmetric per-channel, no retraining, no activation quantization). Sizes of
pruned models are nominal float32 (zeros still stored); no inference speedup is claimed
for unstructured pruning. ECE must always be read together with AUROC: a model whose
discrimination collapses can score a *lower* ECE (Fig. 3).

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
of the 3 seeds; only the <40 vs >65 contrast has repeated statistical support (2/3 seeds,
Table 2). At 4 bits the drops are large but the seed spread is wide and no contrast is
supported. The <40 group is the smallest (50 test positives). Note that before
compression >65 has the highest AUROC (0.905) and <40 the lowest (0.768).

## Figure 3 — `F3_prediction_collapse.{pdf,png}`

**Why ECE is misleading when a model collapses.** Distribution of predicted melanoma
probability on the test set for MobileNetV3-S, seed 0: (a) baseline, (b) 70% one-shot
pruning. Filled blue: non-melanoma (y = 0); hatched vermillion outline: melanoma
(y = 1). Same 20 bins on [0, 1] and the same density scale in both panels. Dashed line:
test-set melanoma prevalence (base rate, 0.179). The AUROC and ECE in each panel are the
logged values for that run (`results.csv`, overall, test). The baseline separates the
classes; the pruned model squeezes both classes toward the base rate, so ECE improves
(0.179 → 0.070) while AUROC falls to 0.599, close to chance. Seed 0 was chosen as the
seed closest to the 3-seed means of prediction mean/std, AUROC and ECE across both
settings; the same pattern holds in every seed (70% one-shot ECE 0.070–0.113 vs
baseline 0.089–0.218, prediction std 0.08–0.10 vs 0.30–0.31).

## Table 1 — `results/tables/T1_main.{csv,tex}`

**Overall test performance by model and compression setting.** AUROC and ECE are
mean ± std over 3 seeds. "ΔAUROC sig" = k/3, the number of seeds whose paired-bootstrap
95% CI for ΔAUROC (compressed minus the same-seed baseline; 1,000 resamples by
`group_id`, baseline and compressed sharing resample indices, 95% percentile interval)
excludes zero in a consistent direction (two significant seeds of opposite sign do not
count as a replication). Size is the nominal model size in MB: for quantized models,
bits × parameters; for pruned models, float32 with zeros still stored, so the size does
not shrink and no speedup is implied. Sparsity is the measured fraction of zero weights in
the prunable layers (all but the final classifier). Quantization is simulated and
weights-only.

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
