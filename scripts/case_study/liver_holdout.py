"""Train and score the EasySCP protein hold-outs in Fig. 2b–e."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import zscore

from saber.config import DataConfig, MissingConfig, ModelConfig, SaberConfig, TrainingConfig
from saber.data import load_data_bundle
from saber.expansion import _build_model, _predict_heldout, choose_expansion_targets_explicit, subset_data_bundle
from saber.expansion_references import compute_expansion_reference_predictions
from saber.missing import fill_missing, inject_missing
from saber.paths import data_root
from saber.train import set_seed, train_model

TIERS = ("zonated", "canonical", "hss_markers")
SEEDS = (42, 0, 1, 2, 3, 4, 7, 123, 2024, 2025)


def protein_correlations(truth, prediction, visible):
    valid = visible & np.isfinite(truth) & np.isfinite(prediction)
    count = valid.sum(axis=0)
    def center(x):
        means = np.where(valid, x, 0).sum(axis=0) / count.clip(1)
        return np.where(valid, x - means, 0)
    a, b = center(truth), center(prediction)
    denominator = np.sqrt((a*a).sum(axis=0) * (b*b).sum(axis=0))
    return np.divide((a*b).sum(axis=0), denominator, out=np.full(len(count), np.nan),
                     where=(count >= 3) & (denominator > 0))


def run_tier(args, liver, tier, seed):
    matrix = liver / "prepared/EasySCP_liver.h5ad"
    features = liver / "prepared/EasySCP_liver_features.npz"
    table = pd.read_csv(liver / "markers" / f"{tier}_table.csv").dropna(subset=["AC"]).set_index("AC", verify_integrity=True)
    hss = pd.read_csv(liver / "markers/hss_markers_table.csv").AC.dropna()
    config = SaberConfig(data=DataConfig(path=str(matrix), protein_features_path=str(features), scale_mode="zscore"),
                         missing=MissingConfig(enabled=False),
                         model=ModelConfig(protein_feature_dim=1280, trainable_protein_features=True),
                         training=TrainingConfig(epochs=args.epochs, batch_size=32, val_frac=.05, device=args.device))
    full = load_data_bundle(config.data, config.missing, config.model, seed)
    table = table.loc[table.index.isin(full.protein_ids)]
    targets, _ = choose_expansion_targets_explicit(full, list(table.index) + list(hss))
    train = np.setdiff1d(np.arange(full.x_true.shape[1]), targets)
    train_data = subset_data_bundle(full, train)
    missing = dict(total_fraction=.5, mnar_fraction=.5, threshold_quantile=.1, threshold_scale=.3)
    if args.order == "published":
        _, visible, _, _ = inject_missing(full.x_true, seed=seed, **missing)
        inputs = np.where(visible[:, train], train_data.x_true, np.nan)
        fit_mask, eval_mask = visible[:, train], visible[:, targets]
    else:
        inputs, fit_mask, _, _ = inject_missing(train_data.x_true, seed=seed, **missing)
        scoring_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
        _, eval_mask, _, _ = inject_missing(full.x_true[:, targets], seed=scoring_seed, **missing)
    train_data = replace(train_data, observed_mask=fit_mask, x_input=fill_missing(inputs))
    refs, _ = compute_expansion_reference_predictions(
        references=["plm_knn", "plm_ridge"], plm_train=train_data.protein_features,
        plm_target=full.protein_features[targets], x_train=inputs, ridge_lambda=1.0, knn_ks=[5])
    predictions = {"PLM-kNN": refs["plm_knn"], "PLM-ridge": refs["plm_ridge"]}
    for method in ("SABER", "SABER no PLM"):
        fit_data, target_features = train_data, full.protein_features[targets]
        if method == "SABER no PLM":
            random_cfg = replace(config.data, protein_features_path="", allow_random_protein_features=True)
            random_features = load_data_bundle(random_cfg, config.missing, config.model, seed).protein_features
            fit_data = replace(train_data, protein_features=random_features[train])
            target_features = random_features[targets]
        set_seed(seed)
        model = _build_model(config, fit_data)
        result = train_model(model, fit_data, config.training, seed)
        predictions[method], _, _ = _predict_heldout(model, fit_data.x_input, target_features, result.device)
    ids = full.protein_ids[targets]
    select = np.isin(ids, table.index)
    ids = ids[select]
    if set(ids) != set(table.index):
        raise ValueError("Scored proteins do not match the marker table")
    offset = np.nanmean(train_data.x_true, axis=1)[:, None]
    truth = full.x_true[:, targets[select]].astype(float) - offset
    mask = eval_mask[:, select].astype(bool)
    profiles = {method: x[:, select].astype(float) - offset for method, x in predictions.items()}
    frames = [pd.DataFrame(dict(tier=tier, seed=seed, method=method, protein=ids,
                                r=protein_correlations(truth, x, mask), n_eval=mask.sum(axis=0)))
              for method, x in profiles.items()]
    folder = args.out / args.order
    folder.mkdir(parents=True, exist_ok=True)
    if tier == "canonical":
        cells = ad.read_h5ad(matrix, backed="r")
        try:
            gates = cells.obs["gate"].astype(str).to_numpy()
        finally:
            cells.file.close()
        rows = []
        genes = table.loc[ids, "gene"].str.upper().to_numpy()
        for gene in ("CYP1A2", "PCK1"):
            j = np.flatnonzero(genes == gene).item()
            for method, x in {"observed": np.where(mask, truth, np.nan), **profiles}.items():
                values = zscore(x[:, j], nan_policy="omit")
                for gate in "ABCDEFGH":
                    v = values[(gates == gate) & np.isfinite(values)]
                    rows.append((seed, gene, method, gate, len(v), v.mean(), v.std()/np.sqrt(len(v))))
        pd.DataFrame(rows, columns=["seed","gene","method","gate","n","mean","se"]).to_csv(
            folder / f"marker_gates_s{seed}.csv", index=False)
    scores = pd.concat(frames)
    scores.to_csv(folder / f"{tier}_s{seed}.csv.gz", index=False)
    print(args.order, tier, seed, scores.groupby("method").r.mean().round(5).to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", choices=("published", "split-first"), default="published")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=TIERS)
    parser.add_argument("--liver", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for seed in args.seeds:
        for tier in args.tiers:
            run_tier(args, args.liver or data_root() / "easyscp_liver", tier, seed)
