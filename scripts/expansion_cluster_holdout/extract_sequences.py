#!/usr/bin/env python3
"""Extract per-dataset protein FASTA from the human proteome, by UniProt accession.

Reads the accessions of the aligned benchmark proteins and writes one FASTA
per dataset for MMseqs2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from saber.full_benchmark import DATASET_PLM_CACHE_NAMES, SEQUENCE_HOLDOUT_DATASETS  # noqa: E402
from saber.paths import data_root, esm2_cache_dir, outputs_root  # noqa: E402

HUMAN_FASTA = data_root() / "Pretrained_embeddings" / "UP000005640_9606.fasta"
OUT = outputs_root() / "expansion_cluster_holdout" / "fasta"


def parse_fasta_accessions(fasta: Path):
    """Yield (accession, header, [seq_lines]) for each record. accession = 2nd pipe field if present."""
    acc = header = None
    seq = []
    with fasta.open() as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if acc is not None:
                    yield acc, header, "".join(seq)
                header = line[1:]
                # formats: "sp|P12345|NAME ..." / "tr|A0A024..|..." / ">A6NCW0 ..."
                toks = header.split()
                first = toks[0]
                parts = first.split("|")
                acc = parts[1] if len(parts) >= 3 else parts[0]
                seq = []
            else:
                seq.append(line)
    if acc is not None:
        yield acc, header, "".join(seq)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default=",".join(SEQUENCE_HOLDOUT_DATASETS))
    ap.add_argument("--prepared-root", type=Path, help="Read protein IDs from prepared <dataset>/<dataset>.h5ad matrices")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"loading human proteome {HUMAN_FASTA.name} ...", flush=True)
    ref = {}
    for acc, header, seq in parse_fasta_accessions(HUMAN_FASTA):
        if acc not in ref:  # keep first
            ref[acc] = (header, seq)
    print(f"  reference records: {len(ref)}")

    for ds in args.datasets.split(","):
        ds = ds.strip()
        if args.prepared_root is not None:
            matrix = ad.read_h5ad(args.prepared_root / ds / f"{ds}.h5ad", backed="r")
            ids = list(map(str, matrix.var_names))
            matrix.file.close()
        else:
            cache = DATASET_PLM_CACHE_NAMES.get(ds, ds)
            ids = np.load(esm2_cache_dir() / f"{cache}_protein_ids.npy", allow_pickle=True).astype(str)
        ids = list(dict.fromkeys(ids))
        found = [x for x in ids if x in ref]
        miss = [x for x in ids if x not in ref]
        out_fa = OUT / f"{ds}.fasta"
        with out_fa.open("w") as f:
            for x in found:
                h, s = ref[x]
                f.write(f">{x} {h}\n{s}\n")
        print(f"[{ds}] {len(ids)} proteins | {len(found)} seqs found ({100*len(found)/len(ids):.1f}%) | {len(miss)} missing -> {out_fa}")
        if miss[:5]:
            print(f"        missing examples: {miss[:5]}")


if __name__ == "__main__":
    main()
