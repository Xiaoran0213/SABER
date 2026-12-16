import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.case_study.liver_external_expansion import atlas_scores, score_prediction


def test_ambiguous_external_accessions_are_excluded(tmp_path):
    path = tmp_path / "atlas.tsv"
    path.write_text("protein_id\tscore\nA\t1\nB\t2\nB\t3\nC\t\n")
    assert atlas_scores(path).to_dict() == {"A": 1}


def test_gradients_center_on_full_panel_before_matching_external_studies():
    rng = np.random.default_rng(91)
    position = np.r_[np.linspace(1, 0, 16), np.nan]
    bins = np.array_split(np.arange(16), 8)
    prediction = rng.normal(size=(17, 9)) + np.arange(17)[:, None]
    targets = pd.DataFrame(rng.normal(size=(9, 3)), columns=["EasySCP", "Ben-Moshe", "Kang"])
    targets["EasySCP_q"] = [.001] * 5 + [.9] * 4
    targets.loc[[1, 4, 5], "Kang"] = np.nan
    targets.loc[2, "Ben-Moshe"] = np.nan
    profiles, agreements = score_prediction(prediction, targets, position, bins, "SABER", 42)

    centered = prediction - prediction.mean(axis=1, keepdims=True)
    gradient = np.array([spearmanr(column[:16], position[:16]).statistic for column in centered.T])
    matched = targets[["EasySCP", "Ben-Moshe", "Kang"]].notna().all(axis=1)
    for panel, ref, method, seed, count, rho in agreements:
        selected = matched if panel == "common" else targets[ref].notna()
        assert (method, seed, count) == ("SABER", 42, selected.sum())
        np.testing.assert_allclose(rho, spearmanr(gradient[selected], targets.loc[selected, ref]).statistic)

    for seed, zone, spatial_bin, n_cells, n_proteins, value in profiles:
        group = targets.EasySCP_q.lt(.05) & (targets.EasySCP.gt(0) if zone == "CV" else targets.EasySCP.lt(0))
        bin_means = np.stack([centered[idx][:, group].mean(axis=0) for idx in bins])
        expected = (bin_means[spatial_bin - 1] - bin_means.mean(axis=0)).mean()
        assert (seed, n_cells, n_proteins) == (42, 2, group.sum())
        np.testing.assert_allclose(value, expected)
