from pathlib import Path

import anndata as ad
import numpy as np
import yaml


def test_feature_protocol_reaches_both_prior_ablation_tasks(saber_env, tmp_path, monkeypatch):
    from scripts import run_prior_ablation

    cache_root = saber_env["plm_root"]
    monkeypatch.delenv("SABER_PROTAE_ROOT", raising=False)
    monkeypatch.setattr(run_prior_ablation, "PLM_ROOT", cache_root)
    matrices = saber_env["data_root"] / "saber_benchmark" / "anndata"
    matrices.mkdir()
    matrix = ad.AnnData(np.ones((3, 2), dtype=np.float32))
    matrix.var_names = ["P1", "P2"]
    matrix.write_h5ad(matrices / "Derks_2022.h5ad")
    cache = cache_root / "esm2_650m"
    cache.mkdir()
    np.save(cache / "Derks_2022_3ct_embeddings.npy", np.ones((2, 1280), dtype=np.float32))
    np.save(cache / "Derks_2022_3ct_protein_ids.npy", matrix.var_names.to_numpy(dtype=str))

    for trainable in (False, True):
        plan = run_prior_ablation.materialize(
            root=tmp_path / ("trainable" if trainable else "frozen"),
            seeds=[42], epochs=1, batch_size=2, device="cpu",
            plm_filter=["esm2_650m"], datasets=["Derks_2022"],
            train_partition="cpu", shards=1, trainable_features=trainable,
        )
        assert {job["task"] for job in plan["train_jobs"]} == {"imputation", "proteome_expansion"}
        for job in plan["train_jobs"]:
            config = yaml.safe_load(Path(job["config"]).read_text())
            assert config["model"]["trainable_protein_features"] is trainable
