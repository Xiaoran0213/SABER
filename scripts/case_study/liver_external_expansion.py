"""Rosenberger-only proteome expansion with external zonation measurements (Fig. 2f,g)."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from scipy.stats import rankdata, spearmanr
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from saber.artifacts import load_json
from saber.expansion_references import compute_plm_knn_predictions, compute_plm_ridge_predictions
from saber.feature_cache import load_protein_feature_cache
from saber.model import SABER
from saber.paths import data_root

SOURCE_DATA = REPO / "results/source_data/case_study/liver_external"
CONFIG = REPO / "configs/case_study/liver_external.yaml"
SEEDS = [42, *range(9)]
REFERENCES = ["EasySCP", "Ben-Moshe", "Kang"]


def make_configs(args):
    base = yaml.safe_load(CONFIG.read_text())
    base["data"]["path"] = str(args.source.resolve(strict=True))
    base["project"]["outdir"] = str(args.out.resolve())
    features = str(args.features.resolve(strict=True))
    if args.device is not None:
        base["training"]["device"] = args.device
    directory = args.out / "configs"
    directory.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for variant in ("saber", "noplm"):
            config = deepcopy(base)
            name = f"liver_external_{variant}_s{seed}"
            config["project"].update(name=name, seed=seed)
            config["data"].update(protein_features_path=features if variant == "saber" else "",
                                  allow_random_protein_features=variant == "noplm")
            (directory / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def atlas_scores(path):
    table = pd.read_csv(path, sep="\t", usecols=["protein_id", "score"]).dropna()
    table = table.loc[np.isfinite(table.score)]
    return table[~table.protein_id.duplicated(keep=False)].set_index("protein_id").score


def make_targets(args):
    source = ad.read_h5ad(args.source, backed="r")
    try:
        source_ids = source.var_names.copy()
    finally:
        source.file.close()
    cache = load_protein_feature_cache(args.features)
    if cache.protein_ids is None:
        raise ValueError("The feature cache must contain UniProt accessions")
    easy = pd.read_csv(args.easy, sep="\t", usecols=["protein_id", "rho", "q"]).set_index("protein_id", verify_integrity=True)
    # Fix the accession order before generating the no-PLM vectors. Include
    # every sequence-covered target, irrespective of external effect or coverage.
    ids = easy.index.intersection(cache.protein_ids).difference(source_ids).sort_values()
    table = easy.loc[ids].rename(columns={"rho": "EasySCP", "q": "EasySCP_q"})
    table["Ben-Moshe"] = atlas_scores(args.ben)
    table["Kang"] = atlas_scores(args.kang)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "targets.csv", index_label="protein_id")


def score_prediction(prediction, targets, position, bins, method, seed):
    if prediction.shape != (len(position), len(targets)) or not np.isfinite(prediction).all():
        raise ValueError(f"Invalid prediction matrix for {method}, seed {seed}")
    # Center on the complete expansion panel, before intersecting reference IDs.
    centered = prediction - prediction.mean(axis=1, keepdims=True)
    mapped = np.isfinite(position)
    ranks = rankdata(centered[mapped], axis=0)
    ranks -= ranks.mean(axis=0)
    axis = rankdata(position[mapped])
    axis -= axis.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        gradient = (axis @ ranks) / (np.linalg.norm(axis) * np.linalg.norm(ranks, axis=0))
    scores = targets[REFERENCES]
    common = np.isfinite(scores).all(axis=1)
    agreement = []
    for reference in REFERENCES:
        for panel, keep in (("common", common), ("all available", np.isfinite(scores[reference]))):
            if keep.sum() < 2 or not np.isfinite(gradient[keep]).all():
                raise ValueError(f"Undefined gradient on {reference} ({panel}) for {method}, seed {seed}")
            rho = spearmanr(gradient[keep], scores.loc[keep, reference]).statistic
            if not np.isfinite(rho):
                raise ValueError(f"Undefined rank agreement on {reference} for {method}, seed {seed}")
            agreement.append((panel, reference, method, seed, keep.sum(), rho))
    profiles = []
    if method == "SABER":
        # Use double precision for group averages; gradient ranks above retain
        # the precision of the original predictions.
        values = prediction.astype(float)
        values -= values.mean(axis=1, keepdims=True)
        profile = np.stack([values[members].mean(axis=0) for members in bins])
        profile -= profile.mean(axis=0)
        called = targets.EasySCP_q.lt(.05)
        for zone, keep in (("CV", called & targets.EasySCP.gt(0)), ("PV", called & targets.EasySCP.lt(0))):
            if not keep.any():
                raise ValueError(f"No EasySCP targets in group {zone}")
            for j, value in enumerate(profile[:, keep].mean(axis=1)):
                profiles.append((seed, zone, j+1, len(bins[j]), keep.sum(), value))
    return profiles, agreement


def predict_fit(manifest_path, manifest, source_ids, matrix, target_features):
    # Use the standard artifact layout relative to the manifest, so runs remain
    # usable after moving a campaign to another machine.
    directory = manifest_path.parent / "artifacts"
    checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    saved_config = json.loads(json.dumps(checkpoint["config"]))
    if not np.array_equal(checkpoint["protein_ids"], source_ids) or saved_config != manifest["config"]:
        raise ValueError(f"Checkpoint does not match source panel or manifest: {manifest_path}")
    with np.load(directory / "imputation.npz") as data:
        if data["injected_missing_mask"].any() or not np.array_equal(data["x_true"], matrix, equal_nan=True):
            raise ValueError(f"Training cells, proteins, or natural missingness differ: {manifest_path}")
        cells = torch.from_numpy(data["x_input"])
    options = checkpoint["config"]["model"].copy()
    dimension = options.pop("protein_feature_dim")
    if target_features.shape[1] != dimension:
        raise ValueError("Target feature dimensions differ from the training features")
    model = SABER(n_proteins=len(source_ids), protein_features=torch.zeros(len(source_ids), dimension), **options)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        return model.predict_new_proteins(cells, torch.from_numpy(target_features)).numpy()


def score_runs(args):
    source = ad.read_h5ad(args.source)
    matrix = np.asarray(source.X.toarray() if issparse(source.X) else source.X, dtype=np.float32)
    targets = pd.read_csv(args.targets).set_index("protein_id", verify_integrity=True).sort_index()
    if not source.var_names.is_unique or not targets.index.intersection(source.var_names).empty:
        raise ValueError("Expansion targets must be absent from the uniquely indexed source panel")
    position = source.obs["s_ratio"].to_numpy(dtype=float)
    mapped = np.flatnonzero(np.isfinite(position))
    if mapped.size < 8 or np.unique(position[mapped]).size < 2:
        raise ValueError("Eight spatial bins require at least eight mapped cells with varying positions")
    bins = np.array_split(mapped[np.argsort(-position[mapped])], 8)
    ids = source.var_names.append(targets.index)
    cache = load_protein_feature_cache(args.features, protein_ids=ids.to_numpy())
    if cache.metadata.get("id_alignment") != "protein_id" or not np.isfinite(cache.features).all():
        raise ValueError("Provide finite, accession-keyed protein sequence features")
    seen, unseen = np.split(cache.features, [len(source.var_names)])
    # Continue the source loader's N(0,1) stream for the unseen accessions.
    rng = np.random.default_rng(42)
    rng.normal(size=seen.shape)
    random_features = rng.normal(size=unseen.shape).astype(np.float32)
    profiles, agreement = [], []
    fitted = set()
    training_setup = None
    for path in args.manifests:
        manifest = load_json(path)
        cfg = manifest["config"]
        prior = manifest["data"]["feature_cache_info"]["feature_source"]
        method = {"cache": "SABER", "deterministic_random": "SABER-noPLM"}[prior]
        seed = cfg["project"]["seed"]
        if cfg["missing"]["enabled"] or (method, seed) in fitted:
            raise ValueError(f"Artificially masked or duplicate fit: {path}")
        setup = (cfg["model"], cfg["training"], cfg["data"]["fill_mode"], cfg["data"]["fill_seed"])
        if training_setup is None:
            training_setup = setup
        if setup != training_setup:
            raise ValueError(f"Model or training settings differ between fitted runs: {path}")
        fitted.add((method, seed))
        features = unseen if method == "SABER" else random_features
        pred = predict_fit(path, manifest, source.var_names, matrix, features)
        f, g = score_prediction(pred, targets, position, bins, method, seed)
        profiles.extend(f)
        agreement.extend(g)
    expected = {(method, seed) for method in ("SABER", "SABER-noPLM") for seed in args.seeds}
    if fitted != expected:
        raise ValueError(f"Unmatched campaign: missing {sorted(expected - fitted)}, extra {sorted(fitted - expected)}")
    controls = {"PLM-kNN": compute_plm_knn_predictions(seen, unseen, matrix, ks=(5,))[5],
                "PLM-ridge": compute_plm_ridge_predictions(seen, unseen, matrix, ridge_lambda=1.0)}
    for method, pred in controls.items():
        _, g = score_prediction(pred, targets, position, bins, method, None)
        agreement.extend(g)
    f = pd.DataFrame(profiles, columns=["seed", "zone", "bin", "n_cells", "n_proteins", "mean"])
    g = pd.DataFrame(agreement, columns=["panel", "reference", "method", "seed", "n_proteins", "rho"])
    g["seed"] = g.seed.astype("Int64")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temporary:
        stage = Path(temporary)
        f.sort_values(["seed", "zone", "bin"]).to_csv(stage / "profiles.csv", index=False)
        g.sort_values(["panel", "reference", "method", "seed"]).to_csv(stage / "agreement.csv", index=False)
        for name in ("profiles.csv", "agreement.csv"):
            (stage / name).replace(args.out / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    configs = commands.add_parser("configs", help="Write paired configurations for the standard saber train command")
    configs.add_argument("--out", type=Path, required=True, help="Run directory; YAMLs are written under configs/")
    configs.add_argument("--device", choices=("cpu", "cuda", "auto"), help="Training device for both variants")
    prepare = commands.add_parser("targets", help="Build the distributed accession-keyed external measurement table")
    prepare.add_argument("--easy", type=Path, required=True, help="TSV: protein_id, rho (vs HSS), q")
    prepare.add_argument("--ben", type=Path, required=True, help="TSV: protein_id, score (relative gate 1 minus 8)")
    prepare.add_argument("--kang", type=Path, required=True, help="TSV: protein_id, score (PC/PP log2 fold change)")
    score = commands.add_parser("score", help="Predict from single-study checkpoints and score against external data")
    score.add_argument("--targets", type=Path, default=SOURCE_DATA / "targets.csv")
    score.add_argument("--manifests", nargs="+", type=Path, required=True)
    for cmd in (configs, score):
        cmd.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="Expected paired training seeds")
    for cmd in (configs, prepare, score):
        cmd.add_argument("--source", type=Path, help="Per-protein standardized Rosenberger h5ad")
        cmd.add_argument("--features", type=Path, help="Accession-keyed source and target ESM-2 cache")
    for cmd in (prepare, score):
        cmd.add_argument("--out", type=Path, default=SOURCE_DATA)
    args = parser.parse_args()
    if args.source is None or args.features is None:
        try:
            directory = data_root() / "liver_external"
        except RuntimeError:
            directory = REPO / "results/inputs/liver_external"
        if args.source is None:
            args.source = directory / "rosenberger.h5ad"
        if args.features is None:
            args.features = directory / "features.npz"
    {"configs": make_configs, "targets": make_targets, "score": score_runs}[args.command](args)


if __name__ == "__main__":
    main()
