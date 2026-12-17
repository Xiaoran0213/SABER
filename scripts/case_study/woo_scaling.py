"""Recalculate the Woo benchmark using natural or training-visible protein statistics."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from saber.cli import _build_model
from saber.config import DataConfig, MissingConfig, ModelConfig, SaberConfig, TrainingConfig
from saber.data import _scale_matrix, load_data_bundle
from saber.evaluate.imputation import _cell_mean_baseline
from saber.external_methods import (build_external_command, _adapter_input_columns, _expand_reduced_prediction_csv,
                                    _read_csv_matrix, _write_csv_matrix)
from saber.metrics import pearson
from saber.missing import fill_missing
from saber.paths import data_root
from saber.train import predict_all, set_seed, train_model

SEEDS = (42, 123, 2024, 2025, 7, 2026, 2027, 2028, 2029, 2030)
METHODS = ("saber", "noplm", "pimms_dae", "pimms_vae", "omicsgmf", "knn", "cell_mean")


def external_prediction(method, seed, observed):
    with TemporaryDirectory() as directory:
        work = Path(directory)
        inputs, keep, _ = _adapter_input_columns(observed)
        _write_csv_matrix(work / "input.csv", inputs)
        command, _, env = build_external_command(method, "imputation", work / "input.csv", work / "output.csv", seed=seed)
        subprocess.run(command, cwd=work, env=env, check=True)
        output, _ = _expand_reduced_prediction_csv(work / "output.csv", keep_columns=keep, fallback_matrix=observed,
                                                   expected_shape=observed.shape, expanded_csv=work / "expanded.csv")
        return _read_csv_matrix(output)


def evaluate(source, seed, masking, method, scaling):
    features = "" if method == "noplm" else str(source / "Woo_2021_features.npz")
    cfg = SaberConfig(
        data=DataConfig(path=str(source / "Woo_2021.h5ad"), protein_features_path=features,
                        allow_random_protein_features=not features, scale_mode="zscore"),
        missing=MissingConfig(seed=seed, total_fraction=masking / 100, mnar_fraction=.5),
        model=ModelConfig(protein_feature_dim=1280, trainable_protein_features=True),
        training=TrainingConfig(epochs=300, batch_size=32, val_frac=.05, device="cpu"))
    data = load_data_bundle(cfg.data, cfg.missing, cfg.model, seed)
    with np.load(source / "masks.npz") as archive:
        mask = archive[f"mask{masking}_seed{seed}"]
    np.testing.assert_array_equal(data.injected_missing_mask, mask)
    visible = data.observed_mask
    truth = data.x_true
    if scaling == "visible-only":
        _, scale = _scale_matrix(np.where(visible, data.x_raw, np.nan), "zscore")
        truth = (data.x_raw - scale["center"]) / scale["scale"]
    observed = np.where(visible, truth, np.nan)
    if method in ("saber", "noplm"):
        data = replace(data, x_true=truth, x_input=fill_missing(observed, cfg.data.fill_mode, cfg.data.fill_seed))
        set_seed(seed)
        model = _build_model(cfg, data)
        fit = train_model(model, data, cfg.training, seed)
        pred, _, _ = predict_all(model, data.x_input, fit.device)
    elif method == "cell_mean":
        pred = _cell_mean_baseline(observed, visible)
    else:
        pred = external_prediction(method, seed, observed)
    values = []
    for j in range(truth.shape[1]):
        use = mask[:, j] & np.isfinite(truth[:, j]) & np.isfinite(pred[:, j])
        value = pearson(truth[use, j], pred[use, j])
        if value is not None:
            values.append(value)
    return dict(seed=seed, masking=masking, method=method, scaling=scaling, pearson=np.mean(values),
                n_evaluable_proteins=len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--masking", type=int, nargs="+", choices=(50, 80), default=(50, 80))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--scaling", choices=("natural", "visible-only"), default="visible-only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = data_root() / "woo_scaling"
    rows = [evaluate(source, seed, masking, method, args.scaling)
            for seed in args.seeds for masking in args.masking for method in args.methods]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
