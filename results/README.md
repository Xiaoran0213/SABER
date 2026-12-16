# Manuscript results

The v1.1 panel data are in `source_data/manuscript/` and `source_data/case_study/liver_external/`. Run `python scripts/plot_all.py --run results` from the repository root. The [figure map](../docs/FIGURE_MAP.md) lists the source for each figure.

The long tables include the trainable benchmark, the missingness grid, and method-specific LFQ comparisons. The two fusion tables distinguish the trainable and frozen protocols used by the supplementary analyses. The per-figure S5 table uses uniform learning rates. The panel-specific tables are the source for the manuscript figures.

The older proteome-wide campaign in `source_data/source_proteome_wide_long.csv` includes exploratory GO results and uses the original fitting protocol. For the revised Fig. S5 use `source_data/manuscript/Supplementary/paired/S5_uniform_learning_rate_check.csv`.
