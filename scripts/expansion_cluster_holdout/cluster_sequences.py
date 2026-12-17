#!/usr/bin/env python3
"""Cluster the extracted human benchmark sequences by identity with MMseqs2.

Each output TSV lists the representative and member of each cluster.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from saber.full_benchmark import SEQUENCE_HOLDOUT_DATASETS, SEQUENCE_ID_THRESHOLDS  # noqa: E402
from saber.paths import outputs_root  # noqa: E402

FASTA_DIR = outputs_root() / "expansion_cluster_holdout" / "fasta"
OUT_DIR = outputs_root() / "expansion_cluster_holdout" / "clusters"
COVERAGE = 0.80  # mutual (bidirectional) coverage, --cov-mode 0


def run_mmseqs(fasta: Path, out_prefix: Path, min_id: float, mmseqs: str, threads: int) -> Path:
    tmp = out_prefix.parent / f"tmp_{out_prefix.name}"
    tmp.mkdir(parents=True, exist_ok=True)
    cmd = [
        mmseqs, "easy-cluster", str(fasta), str(out_prefix), str(tmp),
        "--min-seq-id", str(min_id), "-c", str(COVERAGE), "--cov-mode", "0",
        "--threads", str(threads), "-s", "7.5",
    ]
    subprocess.run(cmd, check=True)
    tsv = Path(str(out_prefix) + "_cluster.tsv")
    return tsv


def summarize(tsv: Path) -> dict:
    clusters = {}
    with tsv.open() as f:
        for line in f:
            rep, member = line.strip().split("\t")[:2]
            clusters.setdefault(rep, []).append(member)
    sizes = sorted((len(v) for v in clusters.values()), reverse=True)
    return {
        "n_clusters": len(clusters),
        "n_sequences": sum(sizes),
        "largest": sizes[0] if sizes else 0,
        "singletons": sum(1 for s in sizes if s == 1),
        "top5": sizes[:5],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mmseqs", default="mmseqs")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for ds in SEQUENCE_HOLDOUT_DATASETS:
        fa = FASTA_DIR / f"{ds}.fasta"
        if not fa.exists() or fa.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty FASTA {fa}. Run extract_sequences.py first.")
        for tid in SEQUENCE_ID_THRESHOLDS:
            tag = f"id{int(round(tid*100)):02d}"
            prefix = OUT_DIR / f"{ds}_{tag}"
            tsv = run_mmseqs(fa, prefix, tid, args.mmseqs, args.threads)
            s = summarize(tsv)
            print(f"[{ds} {tag}] clusters={s['n_clusters']:4d} seqs={s['n_sequences']:4d} "
                  f"largest={s['largest']:3d} singletons={s['singletons']:4d} top5={s['top5']}")


if __name__ == "__main__":
    main()
