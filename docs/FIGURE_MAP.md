# Figures and source data in SABER v1.1

Run `python scripts/plot_all.py --run results` to render the manuscript. Paths below are relative to `results/source_data/manuscript/` unless indicated.

| Figure | Source | Measurement |
|---|---|---|
| 1, 2a | `schematics/` | Editable diagrams and vector PDFs |
| 2b | `Fig2/b_per_seed.csv` | Three sets of held-out proteins, ten paired seeds |
| 2c,d | `Fig2/marker_gates.csv` | CYP1A2 and PCK1 gate profiles, seed 42 |
| 2e | `Fig2/per_protein.csv.gz` | 1,123 zonated proteins, seed 42 |
| 2f,g | `../case_study/liver_external/{targets,profiles,agreement}.csv` | External zonation curves and agreement on 341 shared targets |
| 3a,b | `Fig3/fig3a_*`, `Fig3/fig3b_*`, `Fig3/imputation_80_per_seed.csv` | Imputation by dataset and masking fraction |
| 3c–e | `Fig3/fig3[cde]_*_source.csv` | Paired per-protein accuracy |
| 3f–i | `Fig3/expression_maps_80.npz` | Four proteins in the same Derks cells, at 80% masking |
| 4a–d | `Fig4/lfq_per_seed.csv` | LFQ fold-change error by protein subset, species and contrast |
| 5a | `Fig5/liver_gradient.csv` | Gap-filled signed gradient on 1,003 zonated proteins |
| 5b–d | `Fig5/fig5[bc]*_source.csv`, `Fig5/liver_umap.csv` | AUROC, cosine similarity and coordinates of the 215 HSS markers |
| 5e–h | `Fig5/brunner_substrates.csv`, `Fig5/brunner_profiles.csv` | Mitotic and ribosomal proteins, HeLa cell-cycle score |
| S1–S5 | `Supplementary/FigS01–05` | PLM ablation, masking grid, sequence hold-out, liver matrix and large hold-outs |
| S6–S9 | `Supplementary/FigS06–09` | Cell embeddings, random hold-out, LFQ species control, mitotic proteins |
| S10–S12 | `Supplementary/FigS10–12` | Spearman by masking fraction, alternative metrics, observed-entry reconstruction |
| Table S6 | `Supplementary/TableS6_statistics.csv` | Paired tests and Holm-adjusted P values |

The `Supplementary/paired/` and `sensitivity/` directories provide supporting per-seed observations. The [reproduction guide](REPRODUCE.md) describes how to regenerate the external comparison from either released weights or new training runs.
