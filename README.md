# SABER

SABER: sequence-anchored bilinear expression reconstruction for imputing and expanding mass-spectrometry single-cell proteomes

SABER reconstructs each protein abundance as a bilinear interaction between a
learned cell state and a protein embedding derived from ESM-2. One fitted model
returns imputed expression, cell embeddings, protein embeddings, and zero-shot
predictions for proteins held out of training.

This repository contains the implementation accompanying the manuscript.

## Install

```bash
conda env create -f environment.yml
conda activate saber
pip install -e ".[dev,figures]"
```

## Configure the data roots

For the manuscript revision, use the data DOI listed on the [v1.1 release](https://github.com/Xiaoran0213/SABER/releases/tag/v1.1). Download the archive and its checksum from Zenodo, then extract it.

```bash
sha256sum -c saber-data-v1.1.sha256
tar -xzf saber-data-v1.1.tar.gz
export SABER_DATA_ROOT="$PWD/saber-data-v1.1"
export SABER_PLM_ROOT="$SABER_DATA_ROOT/precomputed_plm"
(cd "$SABER_DATA_ROOT" && sha256sum -c MANIFEST.sha256)
```

Optional: `SABER_EXTERNAL_REPOS` (upstream clones of the external
baselines; the adapters themselves ship under `external_adapters/`, see
[external_adapters/README.md](external_adapters/README.md)),
`SABER_OUTPUTS_ROOT` (default `./outputs`), `SABER_FIGURES_ROOT` (default
`./figures`). Full contract: [docs/DATA.md](docs/DATA.md).

## Regenerate the figures

The following command recreates the quantitative panels for Figs. 2–5 and S1–S12 from the distributed data and places the two editable schematics alongside the plots.

```bash
python scripts/plot_all.py --run results
```

The output directory is `figures/manuscript/`. The [reproduction guide](docs/REPRODUCE.md) covers retraining and checkpoint-based scoring. The [figure map](docs/FIGURE_MAP.md) identifies the measurements underlying each panel.

## Train

The templates read aligned inputs from a one-time preparation step (the raw
benchmark matrices contain two Derks proteins without a sequence in the
UniProt reference proteome, and duplicate IDs on some datasets):

```bash
saber prepare-aligned-inputs \
    --data-path $SABER_DATA_ROOT/saber_benchmark/anndata/Derks_2022.h5ad \
    --cache $SABER_DATA_ROOT/saber_benchmark/esm2_650m/Derks_2022_3ct_embeddings.npy \
    --cache-protein-ids $SABER_DATA_ROOT/saber_benchmark/esm2_650m/Derks_2022_3ct_protein_ids.npy \
    --outdir outputs/prepared/Derks_2022 --name Derks_2022 \
    --duplicate-cache-policy first --duplicate-dataset-policy first \
    --drop-missing-proteins

saber train --config configs/templates/imputation_base.yaml
saber train-expansion --config configs/templates/expansion_base.yaml
```

Case studies use `configs/case_study/` + `scripts/case_study/`:

- EasySCP protein hold-outs (Fig. 2b–e) use `scripts/case_study/liver_holdout.py`.
- Rosenberger external validation (Fig. 2f,g) uses `scripts/case_study/liver_external_expansion.py`.
- Liver and HeLa gap-filling (Fig. 5 and Fig. S9) use the reduced-panel fits and retain measured values when scoring.

## Tests

```bash
pytest -q
```

These check model shapes, trainable and frozen feature settings, config rules, evaluation
helpers, and the environment-variable path contract. They are not manuscript
results.

## Repository layout

```text
saber/                 model, training, data, evaluation, CLI, portable paths
configs/benchmarks/    benchmark dataset registry
configs/templates/     imputation and expansion YAML
configs/case_study/    liver + Brunner configs (per-seed variants are generated)
scripts/               campaign drivers, case-study chains, figure scripts
scripts/figures/       manuscript figure scripts (common.py = shared loaders)
external_adapters/     external-baseline adapters (PIMMS, omicsGMF, scPROTEIN, kNN)
results/source_data/   shipped evaluation tables (figures without retraining)
docs/                  data contract, figure map, reproduction guide
tests/                 unit tests
```
