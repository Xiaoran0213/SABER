# Data

SABER does not download data at training time. It reads a cells-by-proteins
`.h5ad` matrix and a precomputed protein-feature cache. Configure the roots
with environment variables (or `.saber_env`, see `env.example` at the
repository root); `saber/paths.py` is the single resolution point.

## Environment variables

| Variable | Required | What it points to |
|---|---|---|
| `SABER_DATA_ROOT` | yes | Proteomics data root: `anndata/` matrices, case-study folders (`easyscp_liver/`, `brunner2022/`), `Pretrained_embeddings/` FASTAs |
| `SABER_PLM_ROOT` | yes | Precomputed PLM caches, one subdir per model (`esm2_650m/`, ...) |
| `SABER_BENCHMARK_ROOT` | no | Benchmark slice copy (default: `$SABER_DATA_ROOT/saber_benchmark`) |
| `SABER_EXT_METHODS_ROOT` | no | External-baseline adapters (default: the repository's `external_adapters/`; see [external_adapters/README.md](../external_adapters/README.md)) |
| `SABER_EXTERNAL_REPOS` | no | Upstream clones of the external baselines (PIMMS, omicsGMF, scPROTEIN); needed only when running external baselines |
| `SABER_PROTAE_ROOT` | no | Legacy annotation source for `saber prepare-benchmark-data` when re-materializing the benchmark slice from the original evaluation tree |
| `SABER_OUTPUTS_ROOT` | no | Where training runs are written (default `./outputs`) |
| `SABER_FIGURES_ROOT` | no | Where figures are rendered (default `./figures`) |
| `SABER_HF_CACHE` | no | HuggingFace weight cache for rebuilding PLM features (default `$HF_HOME`) |
| `SABER_SAPROT_TOKENS` | no | Foldseek structure-token TSV for the SaProt prior (Table S5 ablation only) |

## Manuscript datasets

| Dataset | Accession / source | Role |
|---|---|---|
| Specht 2021 (SCoPE2) | Slavov Lab / SPDB | Benchmark: imputation, embeddings, expansion |
| Derks 2022 (plexDIA) | Slavov Lab / SPDB | Benchmark: imputation, embeddings, expansion |
| Huffman 2023 | Slavov Lab / SPDB | Benchmark: imputation, expansion |
| Woo 2021 | Slavov Lab / SPDB | Benchmark: imputation, expansion |
| PXD071205 | PRIDE | LFQ spike-in fold-change benchmark (Fig. 4) |
| EasySCP liver | PRIDE PXD070185 (+ Zenodo 10.5281/zenodo.19627167) | Liver-zonation case study (Fig. 2, 5a-d, S4) |
| Rosenberger liver | PRIDE PXD038699 | Independent liver panel for Fig. 2f,g |
| Brunner 2022 | PRIDE PXD024043 | Cell-cycle case study (Fig. 5e–h, S9) |

The registry in `configs/benchmarks/saber_benchmark.yaml` defines the benchmark preparation inputs. The `saber prepare-benchmark-data` command materializes the slice. Dou 2019 and
Derks 2023 are not part of the manuscript; rows for them may still appear in
historical long CSVs and are filtered out by the figure scripts.

### Case-study input folders

Fig. 2f,g use `results/inputs/liver_external/rosenberger.h5ad` (400 cells ×
3,718 proteins, standardized per protein, natural missing entries stored as
NaN) and `features.npz` (5,835 UniProt accessions with ESM-2 650M features).
The matrix includes the imaging-based position `obs.s_ratio` for 390 cells.
The source study deposited its measurements under PXD038699. [Rosenberger et al.](https://doi.org/10.1038/s41592-023-02007-6)

`results/source_data/case_study/liver_external/targets.csv` contains the
2,117 expansion accessions, the EasySCP correlation with HSS and its
adjusted P value, the relative gate 1–8 difference from Ben-Moshe
Supplementary Table 4, and the whole-cell PC/PP log2 fold change from Kang
Supplementary Data 1 (`Cell_DEG`). Positive scores indicate pericentral
enrichment. Empty scores indicate unavailable or ambiguous matches.
[EasySCP](https://www.ebi.ac.uk/pride/archive/projects/PXD070185) · [Ben-Moshe et al.](https://doi.org/10.1038/s42255-019-0109-9) · [Kang et al.](https://doi.org/10.1038/s41467-024-45751-9)

- `$SABER_DATA_ROOT/easyscp_liver/` — `prepared/EasySCP_liver.h5ad` (608
  hepatocytes × 5,223 proteins, UniProt-AC var names, GSVA hepatocyte
  spatial-status score `hss_score`, FACS `gate` A-H), `prepared/
  EasySCP_liver_features.npz` (ESM-2 650M), `markers/` (canonical / hss /
  zonated tier tables + `*_targets.txt` hold-out lists + `axis_targets.txt`).
  These are built from the Zenodo/PRIDE download during dataset onboarding.
- `$SABER_DATA_ROOT/brunner2022/` contains the prepared expression matrix
  (`prepared/Brunner2022.h5ad`, 434 HeLa cells × 2,137 proteins), the aligned
  ESM-2 features, marker lists and the accession-to-gene annotation table.
  The matrix includes the cell-cycle score in `obs.cell_cycle_score`.
  Use these files directly for Fig. 5e–h. The optional upstream preparation
  script `scripts/case_study/build_brunner_inputs.py` takes the original
  DIA-NN output, sequence embeddings, annotations and cell scores as inputs.

The four benchmark datasets and LFQ use the aligned ESM-2 arrays in `saber_benchmark/esm2_650m/`. These arrays match the features in the archived fits. Table S5 uses its own reference extraction under `precomputed_plm/esm2_650m/`.

## Input contract

- `adata.X`: cells × proteins. Finite entries are observed.
- `adata.obs[batch_key]`, `adata.obs[cell_type_key]`: optional labels.
- Protein features: `.npz` with `features` and `protein_ids`, or a matching
  `.npy` pair. Rows are aligned to the AnnData protein order.

See `saber/data.py` and `scripts/extract_plm_cache.py`.

## External baselines

The adapters for PIMMS, omicsGMF, scPROTEIN, and the kNN baseline ship
with the repository under `external_adapters/` — nothing to configure for
SABER itself. The upstream method implementations are not redistributed;
clone them into one directory, install their environments, and export
`SABER_EXTERNAL_REPOS` pointing at it (full instructions and pinned
versions: [external_adapters/README.md](../external_adapters/README.md)).
External baselines are optional and used only for the comparison rows of
the benchmark; `saber list-external-methods --check` verifies the setup.

## Shipped tables (`results/source_data/`)

| File | Content |
|---|---|
| `source_metrics_long.csv` | Ten-seed trainable benchmark campaign |
| `source_metrics_grid_long.csv` | Trainable missingness grid |
| `manuscript/` | Fixed tables, small arrays and schematics behind the manuscript |
| `case_study/liver_external/` | Accession-level external measurements, per-seed profiles and gradient agreement |
| `fusion_trainable_long.csv` and `fusion_frozen_long.csv` | Fused-prior analyses with separate trainable and frozen protocols |

The v1.1 Zenodo archive includes `liver_external/` with the processed matrix, ESM-2 cache, three external measurement tables, labelled targets and the twenty fitted checkpoints. Exact reconstruction commands are in the [reproduction guide](REPRODUCE.md).
