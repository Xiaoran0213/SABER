#!/usr/bin/env python
"""Brunner cell-cycle metrics on the axis-holdout runs.

Protocol: the 22 quantified cycle-score markers were removed from the training
matrix of every method (SABER / KNN / omicsGMF / PIMMS-DAE / cell-mean). The
cell-cycle score itself stays the observed 22-marker axis (external ground
truth). Metric = protein-wise standardized space: every raw
matrix is z-standardised per protein with the observed stats of the reduced
matrix, the per-cell mean of the observed z matrix is subtracted, and the
gradient g_j = corr_i(x_ij - m_i, cc_i).

Class definitions (cleaned): axis members are absent from the matrix by
construction, so classes are automatically marker-free:
  mitotic panel n=8 in-matrix + 7 axis members reported separately (zero-shot)
  degron   = D-box|KEN|gold among kept proteins
  ribo     = RPL/RPS among kept proteins (no axis overlap)

Writes $SABER_OUTPUTS_ROOT/easyscp_expansion_logs/brunner_metrics_axisholdout_{methods,
perseed,perprotein,zeroshot}.csv and prints the summary.
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from saber.paths import data_root, outputs_root  # noqa: E402
GOLD_APC = set(("CCNA2 CCNB1 CCNB2 CCND1 CCNE1 CDK1 CDC20 PTTG1 GMNN BUB1 BUB1B PLK1 AURKA AURKB "
                "KIF11 KIF4A KIF20A KIF23 KIF18A TPX2 MKI67 TOP2A SGO1 CDCA5 NUSAP1 BIRC5 UBE2C UBE2S "
                "CDCA8 PRC1 ANLN RACGAP1 NCAPG NCAPD2 NCAPH FOXM1").split())


def corr(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20 or np.std(x[m]) < 1e-9 or np.std(y[m]) < 1e-9:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--brunner-dir", default="",
                    help="brunner2022 data dir (default: $SABER_DATA_ROOT/brunner2022)")
    ap.add_argument("--axisholdout-dir", default="",
                    help="axis-holdout run dir (default: $SABER_OUTPUTS_ROOT/brunner_realimpute_axisholdout)")
    ap.add_argument("--out-dir", default="",
                    help="metrics output dir (default: $SABER_OUTPUTS_ROOT/easyscp_expansion_logs)")
    args = ap.parse_args()
    B = Path(args.brunner_dir) if args.brunner_dir else data_root() / "brunner2022"
    OUT = Path(args.axisholdout_dir) if args.axisholdout_dir else outputs_root() / "brunner_realimpute_axisholdout"
    LOGS = Path(args.out_dir) if args.out_dir else outputs_root() / "easyscp_expansion_logs"
    LOGS.mkdir(parents=True, exist_ok=True)

    a = ad.read_h5ad(B / "prepared" / "Brunner2022.h5ad")
    cc = np.asarray(a.obs["cell_cycle_score"], float)
    Z = dict(np.load(OUT / "matrices.npz"))
    acs_keep = [str(x) for x in Z["acs_keep"]]
    acs_axis = [str(x) for x in Z["acs_axis"]]
    obs_raw = np.asarray(Z["observed_reduced"], float)      # raw, NaN = missing

    d = pd.read_csv(B / "brunner_derisk2_results.csv")
    ac2g = {ac: (str(g) if pd.notna(g) else "") for ac, g in zip(d.AC_base, d.gene)}
    ac2deg = dict(zip(d.AC_base, d.dbox | d.ken))
    genes = np.array([ac2g.get(ac, "") for ac in acs_keep])
    gold = np.array([g in GOLD_APC for g in genes])
    ribo = np.array([bool(re.match(r"^RP[SL]\d", g)) for g in genes])
    degm = np.array([bool(ac2deg.get(ac, False)) or g in GOLD_APC for ac, g in zip(acs_keep, genes)])
    print(f"kept {len(acs_keep)} | gold {gold.sum()} | degron {degm.sum()} | ribo {ribo.sum()}")

    # ---- metric (B): common z space from observed stats of the reduced matrix ----
    sc = np.nanmean(np.where(np.isfinite(obs_raw), obs_raw, np.nan), axis=0)
    ss = np.nanstd(np.where(np.isfinite(obs_raw), obs_raw, np.nan), axis=0)
    ss = np.where(np.isfinite(ss) & (ss > 1e-8), ss, 1.0)
    zobs = (obs_raw - sc) / ss
    zcellmean = np.nanmean(np.where(np.isfinite(zobs), zobs, np.nan), axis=1)

    def grads(Mz):
        return np.array([corr(Mz[:, j] - zcellmean, cc) for j in range(Mz.shape[1])])

    def z_of(Mraw):
        return (np.asarray(Mraw, float) - sc) / ss

    sab = np.asarray(Z["saber_seeds"], float)
    seeds = [int(value) for value in Z["seeds"]]
    if not seeds:
        raise ValueError("The run contains no SABER seeds")
    representative_seed = 42 if 42 in seeds else seeds[0]
    variants = {
        "observed": [(None, zobs)], "SABER": list(zip(seeds, sab)),
        "KNN": [(None, z_of(Z["knn"]))], "cell-mean": [(None, z_of(Z["cellmean"]))],
    }
    for method in ("omicsgmf", "pimms_dae"):
        available = [(seed, z_of(Z[f"{method}_seed{seed}"])) for seed in (42, 123, 7)
                     if f"{method}_seed{seed}" in Z]
        if available:
            variants[method] = available

    names = {"observed": "Observed", "cell-mean": "Cell mean", "omicsgmf": "omicsGMF",
             "pimms_dae": "PIMMS-DAE", "SABER": "SABER", "KNN": "KNN"}
    methods, per_seed, mitotic = [], [], []
    for method, predictions in variants.items():
        absolute = []
        for seed, prediction in predictions:
            filled = np.where(np.isfinite(zobs), zobs, prediction)
            gradient = grads(filled)
            values = np.abs(gradient)
            absolute.append(values)
            reference = values[ribo].mean()
            for gene, score in zip(genes[gold], values[gold]):
                mitotic.append(dict(method=names[method], seed=seed, gene=gene, delta=score-reference))
            if method == "SABER":
                per_seed.append(dict(seed=seed, gold=values[gold].mean(), degron=values[degm].mean(),
                                     ribo=reference, p_deg_vs_ribo=mannwhitneyu(
                                         values[degm], values[ribo], alternative="greater").pvalue))
                if seed == representative_seed:
                    representative = gradient
        average = np.mean(absolute, axis=0)
        methods.append(dict(method=method, gold=average[gold].mean(), degron=average[degm].mean(),
                            ribo=average[ribo].mean(), p_gold_vs_ribo=mannwhitneyu(
                                average[gold], average[ribo], alternative="greater").pvalue,
                            p_deg_vs_ribo=mannwhitneyu(average[degm], average[ribo], alternative="greater").pvalue))
    pd.DataFrame(mitotic).to_csv(LOGS / "brunner_substrates.csv", index=False)
    pd.DataFrame(methods).to_csv(LOGS / "brunner_metrics_axisholdout_methods.csv", index=False)
    pd.DataFrame(per_seed).to_csv(LOGS / "brunner_metrics_axisholdout_perseed.csv", index=False)
    pd.DataFrame(dict(AC=acs_keep, gene=genes, g_obs=grads(zobs), g_imp=representative, gold=gold,
                      degron=degm, ribo=ribo, obsfrac=np.isfinite(obs_raw).mean(0))).to_csv(
                          LOGS / "brunner_metrics_axisholdout_perprotein.csv", index=False)
    deciles = pd.qcut(cc, 10, labels=False) + 1
    profiles = []
    for gene in ("NCAPH", "NCAPD2", "RPS14"):
        column = np.flatnonzero(genes == gene).item()
        observed = zobs[:, column]
        filled = np.where(np.isfinite(observed), observed, sab[:, :, column].mean(axis=0))
        profiles.append(pd.DataFrame(dict(gene=gene, decile=deciles, score=cc,
                                          observed=observed-zcellmean, filled=filled-zcellmean)))
    pd.concat(profiles, ignore_index=True).to_csv(LOGS / "brunner_profiles.csv", index=False)

    # ---- zero-shot side note: gradients of the 22 axis proteins themselves ----
    zs_rows = []
    genes_ax = [ac2g.get(ac, "") for ac in acs_axis]
    for k, s in enumerate(Z["seeds"]):
        gzs = grads(np.asarray(Z["zeroshot_axis_seeds"], float)[k])
        zs_rows.append(np.abs(gzs))
    gzs_mean = np.mean(zs_rows, axis=0)
    ax_gold = np.array([g in GOLD_APC for g in genes_ax])
    zs = pd.DataFrame({"AC": acs_axis, "gene": genes_ax, "g_zeroshot_abs": gzs_mean, "gold": ax_gold})
    zs.to_csv(f"{LOGS}/brunner_metrics_axisholdout_zeroshot.csv", index=False)
    print(f"\nzero-shot axis proteins: gold-members |g| = {np.nanmean(gzs_mean[ax_gold]):.3f} (n={ax_gold.sum()}), "
          f"other axis |g| = {np.nanmean(gzs_mean[~ax_gold]):.3f}")


if __name__ == "__main__":
    main()
