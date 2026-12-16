"""Compare independently rebuilt Fig. 2f,g targets and predictions with the release."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[2] / "results/source_data/case_study/liver_external"


def indexed(path, keys):
    data = pd.read_csv(path)
    if "seed" in keys:
        data["seed"] = data.seed.fillna(-1).astype(int)
    return data.set_index(keys, verify_integrity=True).sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--refit-seed", type=int, help="Report deviations for one independently retrained seed")
    args = parser.parse_args()

    expected = indexed(SOURCE / "targets.csv", ["protein_id"])
    actual = indexed(args.targets, ["protein_id"])
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-10, rtol=1e-9)
    print(f"{len(actual):,} targets verified")
    tables = [
        ("agreement", ["panel", "reference", "method", "seed"], "rho", 1e-4),
        ("profiles", ["zone", "bin", "seed"], "mean", 1e-6),
    ]
    for name, keys, measure, tolerance in tables:
        expected = indexed(SOURCE / (name + ".csv"), keys)
        actual = indexed(args.scores / (name + ".csv"), keys)
        if args.refit_seed is not None:
            expected = expected.loc[expected.index.get_level_values("seed").isin([-1, args.refit_seed])]
        pd.testing.assert_index_equal(actual.index, expected.index)
        pd.testing.assert_frame_equal(actual.drop(columns=measure), expected.drop(columns=measure))
        np.testing.assert_array_equal(actual[measure].isna(), expected[measure].isna())
        difference = actual[measure] - expected[measure]
        print(f"{name}: {len(actual)} rows, maximum absolute difference {difference.abs().max():.8g}")
        if args.refit_seed is None:
            np.testing.assert_allclose(actual[measure], expected[measure], atol=tolerance, rtol=0, equal_nan=True)
        if name == "agreement":
            report = pd.DataFrame({"calculated": actual[measure], "archived": expected[measure],
                                   "difference": difference}).reset_index()
            common = report[report.panel.eq("common") & report.method.isin(["SABER", "SABER-noPLM"])]
            print(common.groupby(["reference", "method"])[["calculated", "archived", "difference"]].mean().round(6))


if __name__ == "__main__":
    main()
