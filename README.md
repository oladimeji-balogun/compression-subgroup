# compression-subgroup

Code and results for **Beyond Overall Performance: A Multi-Seed Audit of Compression-Induced
Performance and Fairness Shifts in Melanoma Classification** (O. Balogun and T. Ayelagbe),
accepted at **TAIMMA 2027** (Springer CCIS).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25184968.svg)](https://doi.org/10.5281/zenodo.25184968)

The camera-ready code and results are release
[`camera-ready-v1`](https://github.com/oladimeji-balogun/compression-subgroup/releases/tag/camera-ready-v1).
To cite them, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).


Audit study: we compress medical-image classifiers (simulated weight quantization and
global magnitude pruning) and measure whether patient subgroups (sex, age band) lose more
AUROC and calibration (ECE) than others. Scope (as in the paper): ISIC 2019 (melanoma vs rest),
ResNet18 and MobileNetV3-small, 10 settings, 3 seeds, plus the `ft0` fine-tune control.
See `PROJECT_PLAN.md` for the full specification.

## Reproducing the results

The paper was produced from code/results commit
`5eadfb2495963381cb25f549a2ca41fb4aa255a2` (tag `submission-v1` is on the commit that adds
this README section on top of it). For the camera-ready version, use release `camera-ready-v1`. Each row of `results/results.csv` also records the
`git_commit` of the code that produced that run.

Setup (Python dependencies are pinned in the committed `poetry.lock`):

```bash
poetry install
poetry run pytest
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Data: download the ISIC 2019 training images, ground truth and metadata into `data/raw/isic2019/`
(paths in `configs/isic2019.yaml`). The split in `data/splits/` is fixed and committed; do not
regenerate it. Note that `prepare_data.py` rewrites the split CSV (fixed seed) as well as
building the cache, so after running it confirm `git diff data/splits/` is empty and restore
the committed file with `git checkout -- data/splits/` if it is not. Build the image cache,
train the baseline and compress (per model and seed):

```bash
poetry run python scripts/prepare_data.py --config configs/isic2019.yaml --build-cache
poetry run python scripts/train.py --config configs/isic2019.yaml --model <model> --seed <seed>
poetry run python scripts/compress.py --config configs/isic2019.yaml --model <model> --seed <seed> --setting <setting>
```

`<model>` is `resnet18` or `mobilenetv3_small`; `<seed>` is 0, 1 or 2; `<setting>` is one of
`q8 q6 q4 p30 p50 p70 p30_oneshot p50_oneshot p70_oneshot ft0` (Plan Section 9).
`scripts/run_seed.sh <seed> <model>` and `scripts/run_ft0.sh` run these steps resumably.

Then, in order:

1. Evaluate (writes `results/predictions/<run_id>_test.csv`, appends to `results/results.csv`;
   run once per run, including `--setting base`):

   ```bash
   poetry run python scripts/evaluate.py --config configs/isic2019.yaml --model <model> --seed <seed> --setting <setting> --split test
   ```

2. Paired-bootstrap statistics against the same-seed baseline (appends to `results/stats.csv`;
   compressed settings and `ft0` only):

   ```bash
   poetry run python scripts/stats.py --config configs/isic2019.yaml --model <model> --seed <seed> --setting <setting> --split test
   ```

3. Tables and 4. figures (one script writes both: `results/tables/` and `results/figures/`,
   from `results.csv` and `stats.csv` only), then refresh the generated blocks in `FINDINGS.md`
   and check every mean ± std in the documents against Table 1:

   ```bash
   poetry run python scripts/make_figures.py
   poetry run python scripts/update_docs.py
   ```

`results.csv` and `stats.csv` are append-only: steps 1 and 2 must not be re-run for a run
that is already logged. Steps 3 and 4 can be re-run at any time and are deterministic.

## Licences

- **Code** (everything under `src/`, `scripts/`, `tests/`, `configs/`): MIT, see `LICENSE`.
- **Derived data** (`data/splits/`, `results/predictions/`, `results/results.csv`,
  `results/stats.csv`, `results/tables/`, `results/training_curves/`): derived from ISIC 2019
  images and metadata (per-image ISIC IDs, labels, sex and age band), so they are distributed
  under the ISIC 2019 licence, **CC-BY-NC**, with the attribution below. They are not covered by
  the MIT licence. No ISIC images are included in this repository.

## Data and citations

ISIC 2019 data is licensed CC-BY-NC. The citation text below is copied from the official ISIC
data page (https://challenge.isic-archive.com/data/, section "Citing 2019 datasets").

To comply with the attribution requirements of the CC-BY-NC license, the aggregate
"ISIC 2019: Training" data must be cited as:

- BCN_20000 Dataset: (c) Department of Dermatology, Hospital Clínic de Barcelona
- HAM10000 Dataset: (c) by ViDIR Group, Department of Dermatology, Medical University of
  Vienna; https://doi.org/10.1038/sdata.2018.161
- MSK Dataset: (c) Anonymous; https://arxiv.org/abs/1710.05006; https://arxiv.org/abs/1902.03368

Full citations for manuscripts and publications:

1. Tschandl P., Rosendahl C. & Kittler H. The HAM10000 dataset, a large collection of
   multi-source dermatoscopic images of common pigmented skin lesions. Sci. Data 5, 180161
   doi.10.1038/sdata.2018.161 (2018)
2. Noel C. F. Codella, David Gutman, M. Emre Celebi, Brian Helba, Michael A. Marchetti,
   Stephen W. Dusza, Aadi Kalloo, Konstantinos Liopyris, Nabin Mishra, Harald Kittler, Allan
   Halpern: "Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017
   International Symposium on Biomedical Imaging (ISBI), Hosted by the International Skin
   Imaging Collaboration (ISIC)", 2017; arXiv:1710.05006.
3. Hernández-Pérez C, Combalia M, Podlipnik S, Codella NC, Rotemberg V, Halpern AC, Reiter O,
   Carrera C, Barreiro A, Helba B, Puig S, Vilaplana V, Malvehy J. BCN20000: Dermoscopic
   lesions in the wild. Scientific Data. 2024 Jun 17;11(1):641.
