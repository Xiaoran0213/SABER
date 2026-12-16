#!/usr/bin/env python
"""Render SABER manuscript panels from the release tables or explore a benchmark campaign.

    python scripts/plot_all.py --run results
    python scripts/plot_all.py --run results --panels main
    python scripts/plot_all.py --run /path/to/campaign --grid-run /path/to/grid

With the distributed tables, outputs are written to SABER_FIGURES_ROOT/manuscript.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from shutil import copyfile
from tempfile import TemporaryDirectory
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "scripts" / "figures"

# (label, script, arg-kind). arg-kind: "run" = --run; "run_pw" = --run + --proteome-wide-dir;
# "csv" = --csv <grid-run>/source_data/source_metrics_long.csv.
MAIN = [
    ("Fig. 3 imputation", "imputation_figures.py", "run"),
    ("Fig. 4 LFQ", "lfq_figures.py", "run"),
]
SUPP = [
    ("Fig. S7 cell / protein embedding", "representation_figures.py", "run"),
    ("Fig. S8 random-holdout expansion", "expansion_figures.py", "run_pw"),
    ("Fig. S2 missingness grid", "missingness_grid_figures.py", "csv"),
    ("Fig. S3 sequence-cluster holdout", "expansion_holdout_figures.py", "csv"),
    ("Supp efficiency", "efficiency_figures.py", "run"),
]


def _build(script: str, kind: str, run: str, grid_csv: str, pw_dir: str, env: str) -> list[str]:
    # Children are plain python scripts; they resolve the `saber` package from
    # this checkout themselves. --conda-env wraps them for the authors' cluster.
    cmd = ([sys.executable, str(FIG / script)] if not env
           else ["conda", "run", "--no-capture-output", "-n", env, "python", str(FIG / script)])
    if kind == "run":
        cmd += ["--run", run]
    elif kind == "run_pw":
        cmd += ["--run", run, "--proteome-wide-dir", pw_dir]
    elif kind == "csv":
        cmd += ["--csv", grid_csv]
    return cmd


def render_manuscript(source, root, groups, conda_env):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary)
        destination = stage / "manuscript"
        env = dict(os.environ, SABER_FIGURES_ROOT=str(stage), SABER_MANUSCRIPT_SOURCE=str(source))
        prefix = [sys.executable] if not conda_env else ["conda", "run", "-n", conda_env, "python"]
        expected = []
        if "main" in groups:
            for number, schematic in ((1, "Fig1_SABER"), (2, "Fig2a_expansion")):
                directory = destination / f"Fig{number}"
                directory.mkdir(parents=True, exist_ok=True)
                copyfile(source / "schematics" / f"{schematic}.pdf", directory / f"{schematic}.pdf")
                expected.append((directory, schematic))
            for number, letters in [(2, "bcdefg"), (3, "abcdefghi"), (4, "abcd"), (5, "abcdefgh")]:
                subprocess.run(prefix + [str(FIG / f"manuscript_fig{number}.py")],
                               cwd=REPO, env=env, check=True)
                expected.extend((destination / f"Fig{number}", f"Fig{number}{letter}_*") for letter in letters)
        if "supp" in groups:
            subprocess.run(prefix + [str(FIG / "manuscript_supplementary.py")],
                           cwd=REPO, env=env, check=True)
            expected.extend((destination / "Supplementary", f"FigS{number:02d}") for number in range(1, 13))
        for directory, pattern in expected:
            files = list(directory.glob(pattern + ".pdf"))
            if len(files) != 1 or files[0].stat().st_size == 0:
                raise RuntimeError(f"Expected one nonempty PDF for {directory.name}/{pattern}")
        for path in destination.rglob("*"):
            if path.is_file():
                final = root / path.relative_to(stage)
                final.parent.mkdir(parents=True, exist_ok=True)
                path.replace(final)
    print(f"Verified {len(expected)} manuscript PDFs in {root / 'manuscript'}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sys.path.insert(0, str(REPO))
    from saber.paths import campaign_run_dir, outputs_root, figures_root
    p.add_argument("--run", default="results",
                   help="main campaign run (name under $SABER_OUTPUTS_ROOT or a path; "
                        "'results' uses the tables shipped in the repository)")
    p.add_argument("--grid-run", default="paper_benchmark_20260904_grid",
                   help="grid+sequence campaign run (for supp grid/seq panels)")
    p.add_argument("--proteome-wide-dir", default=str(outputs_root() / "proteome-wide"),
                   help="proteome-wide campaign dir (GO enrichment + degradation; expansion panels)")
    p.add_argument("--panels", default="main,supp",
                   help="comma list of: main, supp")
    p.add_argument("--conda-env", default="",
                   help="optional conda env to wrap child invocations (default: current python)")
    args = p.parse_args()

    groups = {name.strip() for name in args.panels.split(",")}
    if not groups or not groups <= {"main", "supp"}:
        p.error("--panels accepts main and supp")
    release = REPO / "results" if args.run == "results" else Path(args.run).expanduser()
    source = release.resolve() / "source_data" / "manuscript"
    if args.run == "results" or source.is_dir():
        return render_manuscript(source, figures_root(), groups, args.conda_env)

    grid_csv_path = campaign_run_dir(args.grid_run) / "source_data" / "source_metrics_long.csv"
    if not grid_csv_path.is_file():
        shipped_grid = REPO / "results" / "source_data" / "source_metrics_grid_long.csv"
        grid_csv_path = shipped_grid if shipped_grid.is_file() else grid_csv_path
    grid_csv = str(grid_csv_path)
    args.run = str(campaign_run_dir(args.run))
    selected = {s.strip() for s in args.panels.split(",") if s.strip()}
    groups: list[tuple[str, str, str]] = []
    if "main" in selected:
        groups += MAIN
    if "supp" in selected:
        groups += SUPP
    if not groups:
        print("[plot_all] no panel groups selected (--panels). Nothing to do.")
        return 0

    env = {**os.environ, "MPLBACKEND": "Agg"}
    print(f"[plot_all] run={args.run}  grid-run={args.grid_run}  proteome-wide={args.proteome_wide_dir}")
    print(f"[plot_all] panels: {', '.join(label for label, _, _ in groups)}\n")

    rc_total = 0
    for label, script, kind in groups:
        cmd = _build(script, kind, args.run, grid_csv, args.proteome_wide_dir, args.conda_env)
        print(f"=== {label} ===\n  $ {' '.join(cmd)}", flush=True)
        rc = subprocess.call(cmd, cwd=str(REPO), env=env)
        status = "OK" if rc == 0 else f"FAIL (rc={rc})"
        print(f"  -> {status}\n", flush=True)
        if rc != 0:
            rc_total = rc

    print(f"[plot_all] done. {'Campaign scripts finished.' if rc_total == 0 else f'Some panels failed (last rc={rc_total}).'}")
    n_ok = sum(1 for label, _, _ in groups) - (1 if rc_total else 0)
    return rc_total


if __name__ == "__main__":
    sys.exit(main())
