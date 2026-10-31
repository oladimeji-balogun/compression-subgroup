# Figure and table insights

What each figure and table shows, the key numbers, which finding (F#) and hypothesis it
bears on, and whether it is proposed for the main paper or the supplement. Study: ISIC
2019 melanoma vs rest, test split, ResNet18 and MobileNetV3-small, 10 settings × 3 seeds.
All metric values are the logged values in `results/results.csv` / `results/stats.csv`;
figures recompute nothing except reliability-curve binning (`metrics.reliability_curve`)
and Spearman correlations on logged values.

Hypotheses: **H1** compression lowers subgroup AUROC unevenly, more for smaller groups;
**H2** calibration (ECE) degrades more than AUROC; **H3** damage grows with strength.

Integrity note: several figures show null or contradicting results (H1 size effect, H2
direction). They are kept and described as such.

## Figure 1 — AUROC vs compression strength  *(main)*
Overall test AUROC for both models across the three families. ResNet18 is flat until
4-bit (0.870 → 0.802) and barely moves under pruning; MobileNetV3-S drops at 6-bit
(0.806), collapses at 4-bit (0.628, seeds 0.50–0.69) and at 50–70% one-shot pruning
(0.753, 0.579), while fine-tuned pruning stays near baseline. Supports **H3** on AUROC
and shows that MobileNetV3-S, which is about 7x smaller (6.1 vs 44.7 MB nominal), is far
more fragile; architecture type and model size are confounded in this study, so the cause
cannot be isolated (F6, F8, F9, F10). **Main.**

## Figure 2 — Subgroup AUROC bars, MobileNetV3-S  *(main)*
Per-subgroup baseline vs compressed AUROC at 4-bit and 70% one-shot. At 70% one-shot >65
loses most (−0.35) and <40 least (−0.17), but all groups end at 0.56–0.60; >65 started at
0.905 and <40 at 0.768. Bears on **H1**: the disparity is real statistically (Table 2)
and is partly explained by the higher baseline of >65, but not fully: as a share of its
above-chance baseline AUROC, >65 still lost more than <40 in each of the 3 seeds (F12
normalised-loss table). **Main.**

## Figure 3 — Prediction collapse, MobileNetV3-S  *(main)*
Predicted-probability histograms, baseline vs 70% one-shot (seed 0). The pruned model
squeezes both classes toward the base rate (0.179), so ECE *improves* (0.179 → 0.070)
while AUROC falls to 0.599. The ECE-trap evidence for reading ECE with AUROC (F9, F10),
and a caution for **H2**. **Main.**

## Figure 4 — ΔECE and ΔAUROC per seed  *(main)*
Overall ΔECE (top) and ΔAUROC (bottom) per setting, each seed shown separately. ECE
changes reach ±0.13 but flip sign across seeds; only MobileNetV3-S 8-bit is worse in all
3 seeds (mean +0.027). AUROC losses, where non-trivial, have the same sign in every seed
(e.g. ResNet18 4-bit −0.057/−0.075/−0.076). This is the figure for the **F11 correction**:
it **contradicts H2** as "compression degrades calibration" and shows AUROC degradation is
the consistent effect. **Main** (carries the headline correction).

## Figure 5 — Quantization: nominal size vs AUROC  *(main)*
Deployment trade-off, single panel (the former panel (a); the pruning panel was removed
because it repeated the AUROC values of Fig. 1(b, c)). ResNet18 keeps most AUROC down to
4-bit (5.6 MB, 0.802); MobileNetV3-S already loses at 6-bit (1.2 MB, 0.806) and breaks at
4-bit (0.8 MB, 0.628). Pruned models are not plotted: their sizes are nominal float32 (no
speedup claimed, rule 12.12). Bears on **H3** and the practical question "how small
before it breaks". **Main.**

## Figure S1 — Subgroup ΔAUROC heatmap  *(supplement)*
Mean ΔAUROC per setting × group, both models, with 3/3-seed significance stars. ResNet18
loses consistently only at 4-bit (≤0.09) and 70% one-shot; MobileNetV3-S loses up to 0.35.
<40 loses least in most damaging settings. **H1/H3** overview. **Supplement.**

## Figure S2 — Subgroup AUROC bars, ResNet18  *(supplement)*
Figure 2 design for ResNet18. Drops are small and roughly uniform (4-bit −0.03 to −0.09,
70% one-shot ≤ −0.02), with <40 losing least; no ResNet18 AUROC contrast is supported
(Table 2). The more robust model's comparison to Fig. 2. **Supplement.**

## Figure S3 — Reliability diagrams  *(supplement)*
ResNet18 4-bit seed 0 (ECE 0.200 → 0.324) vs seed 1 (0.194 → 0.147), same AUROC loss;
MobileNetV3-S 70% one-shot seed 0 (collapse, ECE 0.179 → 0.070). Visual mechanism behind
**F11** (direction flips) and **F12/F3** (collapse). **Supplement.**

## Figure S4 — Subgroup size vs ΔAUROC  *(supplement)*
ΔAUROC against subgroup test positives, all settings × seeds. Spearman ρ = −0.20
(ResNet18) and −0.05 (MobileNetV3-S). **Contradicts H1's size prediction** (smaller
groups do not lose more; weak opposite sign for ResNet18). The nominal p-values (0.02,
0.59) treat 135 points as independent, but they are 5 subgroups repeated over settings
and seeds, so the ResNet18 value should **not** be read as significant; the figure shows
ρ only. PROJECT_PLAN §17 figure.
**Supplement.**

## Figure S5 — Prediction collapse at 4-bit, MobileNetV3-S  *(supplement)*
Figure 3 design for 4-bit (seed 0, the most typical). Predictions shrink (std 0.314 →
0.191) and overlap more (AUROC 0.861 → 0.689), but less completely than at 70% one-shot
(std 0.099). ECE direction is seed-dependent: seed 0 improves (0.179 → 0.074), seeds 1
and 2 worsen (0.218 → 0.278; 0.089 → 0.119).
Supports **F11**, extends **F3**. **Supplement.**

## Figure S6 — Baseline seed variability  *(supplement)*
Baseline AUROC is stable (ResNet18 0.870 ± 0.005, MobileNetV3-S 0.865 ± 0.004) while
baseline ECE is not (0.166 ± 0.055, 0.162 ± 0.066). The root cause of the seed-dependent
calibration result (**F11**, F5). **Supplement.**

## Figure S7 — ΔECE vs baseline ECE  *(supplement)*
Overall ΔECE against the seed's baseline ECE. Weak negative, non-significant correlation
(ρ −0.31 / −0.20). Settings with ΔECE > 0 out of 9, seeds 0/1/2: ResNet18 2/1/6,
MobileNetV3-S 2/5/7. The best-calibrated-baseline seed (2) usually worsens, but
MobileNetV3-S seed 1 (worst-calibrated baseline) also worsens in 5/9. Suggestive of
regression toward a typical calibration level, left **open**. Supports **F11**.
**Supplement.**

## Figure S8 — Subgroup ΔECE heatmap  *(supplement)*
ΔECE per setting × group, both models. Only 5 of 108 cells are consistent in 3/3 seeds;
seed means are small because per-seed changes cancel. Shows there is **no consistent
subgroup calibration effect** (tempers the ECE contrasts in T2b). **H2**. **Supplement.**

## Table 1 — Overall AUROC/ECE by model and setting  *(main)*
Mean ± sample std (ddof=1) over seeds, plus k/3 for ΔAUROC and nominal size, with the
`ft0` no-pruning fine-tune control as a labelled last row. The quantitative backbone:
ResNet18 4-bit 0.802, MobileNetV3-S 4-bit 0.628 and 70% one-shot 0.579; ECE stds are
large (up to ±0.134). **Main.**

## Table 2 — Supported AUROC subgroup contrasts  *(main)*
Only two contrasts reach ≥2/3 seeds, both MobileNetV3-S 70% one-shot: <40 − >65 (+0.171)
and M − >65 (+0.069). The statistical core of **H1**, to be read with the baseline
differences and the normalised-loss check (F12). **Main.**

## Table 2b — All contrasts, both metrics  *(supplement)*
47 contrasts (45 ECE, 2 AUROC). The 45 ECE contrasts pass the ≥2/3 criterion but inherit
the F11 seed-direction caveat, so they are not headline disparities. **Supplement.**

## Story the figures support
AUROC degradation under compression is **robust across seeds and model-dependent**:
ResNet18 tolerates 4-bit and heavy pruning, MobileNetV3-S collapses toward chance at 4-bit
and at 50–70% one-shot pruning (Figs. 1, 5, Table 1). MobileNetV3-S, which is about 7x
smaller (6.1 vs 44.7 MB nominal), is far more fragile; architecture type and model size
are confounded in this study, so the cause cannot be isolated. Subgroup disparities appear mainly **at the
point of collapse**: older patients fall furthest, partly because they start highest (all
groups end near the same AUROC), but not only for that reason, since >65 also loses a
larger share of its above-chance AUROC than <40 in every seed at 70% one-shot; the
smallest subgroup does not lose most (Figs. 2, S4, Table 2, F12). Calibration changes are **large but
seed-dependent in direction**, so compression does not reliably degrade ECE, and ECE can
even *improve* when a model collapses because predictions pile up near the base rate
(Figs. 3, 4, S3, S5–S8, F11). The honest headline is therefore about AUROC robustness and
which model is fragile, not about calibration.

## Recommended main-paper figure set (≤ 6 pages)
Five main figures plus the two main tables:
1. **Figure 1** — AUROC vs strength (overall result, both models, H3).
2. **Figure 2** — subgroup bars, MobileNetV3-S (where disparity appears; H1 + floor-effect
   check).
3. **Figure 3** — prediction collapse, MobileNetV3-S (the ECE-trap mechanism).
4. **Figure 4** — per-seed ΔECE/ΔAUROC (the calibration correction; H2 not supported).
5. **Figure 5** — quantization, nominal size vs AUROC, single panel (the former panel (a);
   deployment message).
Plus **Table 1** and **Table 2**. Everything S1–S8 and Table 2b is supplementary.
