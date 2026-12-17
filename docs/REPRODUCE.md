# Reproducing SABER v1.1

Install the package and set the data roots as described in the [README](../README.md). The figures can be rendered directly from the tables and arrays in the checkout. The environment installs Matplotlib 3.10.8 from PyPI, the version used for the archived PDFs.

```bash
python scripts/plot_all.py --run results
```

This writes 29 main-panel PDFs and 12 supplementary PDFs under `figures/manuscript/`. Two are editable schematics. The driver checks every expected output before reporting success. To choose one group use `--panels main` or `--panels supp`. The [figure map](FIGURE_MAP.md) lists the underlying measurements.

## EasySCP hold-out experiments

Run the three target sets (18 canonical, 215 HSS-defining and 1,123 zonated proteins) over ten paired seeds. Use `--seeds 42 --tiers zonated` for a single fit pair. All four methods share the training input and evaluation cells for each target. Output includes per-protein scores and the gate profiles for the two illustrated proteins.

```bash
python scripts/case_study/liver_holdout.py --order published --out outputs/holdout
python scripts/case_study/liver_holdout.py --order split-first --out outputs/holdout
```

`published` applies the artificial mask to the matrix before partitioning proteins, as in Fig. 2b–e. `split-first` partitions proteins first and masks the training and held-out sets separately. The naturally observed training proteins define the per-cell scoring offset in both settings. Fig. 2f,g uses natural missingness.

## Rosenberger training and external scoring

The model is fitted on 400 hepatocytes and 3,718 proteins. The v1.1 data archive includes the three external measurement tables and the 20 paired checkpoints. The following commands rebuild the target table, apply the fitted model to new proteins, score the 390 cells with positions, and check every output against the released results.

```bash
study="$SABER_DATA_ROOT/liver_external"
measurements="$study/external_measurements"
run="$PWD/outputs/reproduction"
analysis=scripts/case_study/liver_external_expansion.py
python "$analysis" targets --easy "$measurements/zonation_A.tsv" \
    --ben "$measurements/zonation_benmoshe2019_prot.tsv" \
    --kang "$measurements/zonation_kang2024.tsv" --out "$run/targets"
python "$analysis" score --targets "$run/targets/targets.csv" \
    --manifests "$study"/fits/*/artifact_manifest.json --out "$run/scores"
python scripts/case_study/check_liver_reproduction.py \
    --targets "$run/targets/targets.csv" --scores "$run/scores"
```

To refit both variants, generate their configs and use the normal training command. Add `--seeds 42` to both `configs` and `score` for a one-seed run. Add `--device cpu` to `configs` for a CPU fit.

```bash
python "$analysis" configs --out "$run/refit"
for config in "$run"/refit/configs/*.yaml; do
    saber train --config "$config" || exit 1
done
python "$analysis" score --targets "$run/targets/targets.csv" \
    --manifests "$run"/refit/liver_external_*/artifact_manifest.json --out "$run/refit-scores"
```

## Woo scaling sensitivity

The data package includes the aligned Woo matrix and all 20 fixed masks. The sensitivity tables give the archived benchmark scores and the scores under each scaling procedure for the six methods in Fig. 3a and PIMMS-VAE. Run `python scripts/case_study/woo_scaling.py --scaling natural --out outputs/woo_natural.csv` and repeat with `--scaling visible-only --out outputs/woo_visible.csv`. For a single SABER fit use `--methods saber --seeds 42 --masking 80`. External methods use their adapter environments.

## Main benchmark campaign (Fig. 3, Fig. 4 and supplementary benchmarks)

The benchmark uses the archived input vectors in `saber_benchmark/esm2_650m/`. The prior-choice comparison uses the separately extracted vectors in `precomputed_plm/`. Both are included in the data release.

```bash
python scripts/run_all.py --tag main --seeds 42,123,2024,2025,7,2026,2027,2028,2029,2030
python scripts/run_all.py --tag grid --seeds 42,123,2024,2025,7,2026,2027,2028,2029,2030 --missingness-grid
python scripts/run_all.py --tag sequence --seeds 42,123,2024,2025,7 --sequence-holdout
```

- Each command prepares configs and job lists under `$SABER_OUTPUTS_ROOT/paper_benchmark_<date>_<tag>/`. Add `--submit` to run the jobs on SLURM. The collection step writes `source_data/source_metrics_long.csv` in each campaign directory.
- The sequence campaign uses the five seeds in Supplementary Fig. S3. Its matched per-run scores are in `results/source_data/manuscript/Supplementary/paired/S3_matched_reference_check.csv`. Average the three identity thresholds within each seed before summarizing across the five seeds.
- The sequence arm uses the nine MMseqs2 assignments in `saber_benchmark/sequence_clusters/` in the data archive. To regenerate them from the released sequences, run the following commands. Locally generated assignments take precedence.

```bash
python scripts/expansion_cluster_holdout/extract_sequences.py
python scripts/expansion_cluster_holdout/cluster_sequences.py   # needs mmseqs
```

- The species-only LFQ control in Fig. S8 comes from one extra step after collect:

```bash
python scripts/figures/lfq_species_only.py --run <run> --merge
```

- External baselines (PIMMS-DAE/VAE, omicsGMF, scProtein) run inside the farm
  via the adapters in `external_adapters/` (upstream clones +
  `SABER_EXTERNAL_REPOS` required; see `external_adapters/README.md`).

## Natural gaps in EasySCP liver and HeLa

```bash
python scripts/case_study/realimpute_axisholdout.py --dataset liver
python scripts/case_study/run_externals_reduced.py liver
python scripts/case_study/liver_axisholdout_metrics.py
python scripts/case_study/realimpute_axisholdout.py --dataset brunner
python scripts/case_study/run_externals_reduced.py brunner
python scripts/case_study/brunner_metrics_axisholdout.py
```

The external adapters have their own environment requirements in [external_adapters/README.md](../external_adapters/README.md). Fig. 5a retains observed entries and scores all methods against the same 1,003 in-panel zonated proteins. Fig. 5e averages the mitotic–ribosomal difference within each run before averaging across seeds. Its source is `results/source_data/manuscript/Fig5/brunner_substrates.csv`.

## Prior-choice ablation (Table S5)

```bash
python scripts/run_prior_ablation.py materialize   # generate plan + jobs
bash <plan_root>/submit_prior_ablation.sh            # SLURM
python scripts/run_prior_ablation.py collect   --root <plan_root>
python scripts/run_prior_ablation.py compare --root <plan_root>
```

The data archive includes the prior caches used for training. To rebuild the scGPT gene cache, run `python scripts/build_scgpt_gene_cache.py`. To rebuild the SaProt cache, set `SABER_SAPROT_TOKENS` to the Foldseek structure-token TSV (see `docs/DATA.md`).


The default updates sequence-derived features for proteins observed during training. ESM-2 is used only for feature extraction. The frozen-feature blocks of Table S5 explicitly use fixed features.
