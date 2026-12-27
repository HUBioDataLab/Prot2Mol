#!/usr/bin/env python
"""Build FEP-decontaminated variants of the scaffold-component training split.

Produces five training sets of increasing strictness, all sharing the same
untouched validation and test splits, so the only thing that varies between
the trained models is what was removed from TRAIN.

    control                        unfiltered train, min-ligand cleanup only
    1_no_same_ligands              - duplicate assays, - benchmark ligands
    2_no_similar_ligands           1 + ECFP4 Tanimoto filter
    3_no_similar_proteins          1 + protein sequence identity filter
    4_no_similar_ligands_proteins  1 + both

DETECT BEFORE DELETING: every lookup table (InChIKeys, max Tanimoto to the
benchmark, max protein identity to the benchmark, duplicate-assay list) is
computed once against the RAW unfiltered train split and cached to disk.
Deletions are then applied to copies. No filter ever runs on the output of
another filter, so removing benchmark ligands first cannot hide a duplicate
assay from the correlation check.

    python prepare_fep_decontaminated_splits.py \
        --split-dir ../dataset/processed/chembl_37/scaffold_component_split_median \
        --benchmark reward_model/data/fep_benchmark.parquet \
        --output-dir ../dataset/processed/chembl_37/fep_decontaminated
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import pearsonr
from Bio import Align

RDLogger.DisableLog("rdApp.*")

FP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int32)
_BENCH_TARGETS: list[tuple[str, str]] = []


# ---------------------------------------------------------------- worker fns
def _inchikey(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol) if mol is not None else None


def _fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    arr = np.zeros((2048,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(FP_GEN.GetFingerprint(mol), arr)
    return np.packbits(arr)


def _identity(item):
    """Max identity of one training protein to any benchmark target.

    Identity is computed cd-hit style: identical residues divided by the length
    of the SHORTER of the two full sequences. Dividing by the aligned-column
    count instead would call every protein pair >30% identical, because a local
    aligner always finds some short high-scoring patch.
    """
    accession, sequence = item
    aligner = Align.PairwiseAligner(scoring="blastp")
    aligner.mode = "local"
    best = 0.0
    for _, bench_seq in _BENCH_TARGETS:
        try:
            alignment = aligner.align(sequence, bench_seq)[0]
        except Exception:
            continue
        top, bottom = alignment[0], alignment[1]
        identical = sum(
            a == b for a, b in zip(top, bottom) if a != "-" and b != "-"
        )
        denom = min(len(sequence), len(bench_seq))
        if denom:
            best = max(best, identical / denom)
    return accession, best


def _init_targets(targets):
    global _BENCH_TARGETS
    _BENCH_TARGETS = targets


# ------------------------------------------------------------------ lookups
def build_lookups(train, bench, cache_dir, num_proc):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "lookups.parquet")
    prot_path = os.path.join(cache_dir, "protein_identity.parquet")

    smiles = train.smiles.unique().tolist()
    if os.path.exists(path):
        lut = pd.read_parquet(path)
        print(f"  reusing molecule lookups ({len(lut)} molecules)")
    else:
        t0 = time.time()
        with Pool(num_proc) as pool:
            keys = pool.map(_inchikey, smiles, chunksize=500)
            train_fps = pool.map(_fingerprint, smiles, chunksize=500)
            bench_fps = pool.map(_fingerprint, bench.smiles.tolist(), chunksize=16)
        print(f"  InChIKeys + fingerprints for {len(smiles)} molecules in {time.time()-t0:.0f}s")

        valid = [i for i, f in enumerate(train_fps) if f is not None]
        T = np.stack([train_fps[i] for i in valid])
        B = np.stack([f for f in bench_fps if f is not None])
        t_bits = _POPCOUNT[T].sum(1)
        b_bits = _POPCOUNT[B].sum(1)
        best = np.zeros(len(T), dtype=np.float32)
        for j in range(len(B)):
            inter = _POPCOUNT[np.bitwise_and(T, B[j])].sum(1)
            np.maximum(best, inter / (t_bits + b_bits[j] - inter), out=best)
        max_tanimoto = np.full(len(smiles), np.nan, dtype=np.float32)
        max_tanimoto[valid] = best

        lut = pd.DataFrame({"smiles": smiles, "inchikey": keys, "max_tanimoto": max_tanimoto})
        lut["ik14"] = lut.inchikey.str[:14]
        lut.to_parquet(path, index=False)
        print(f"  wrote {path}")

    if os.path.exists(prot_path):
        prot = pd.read_parquet(prot_path)
        print(f"  reusing protein identities ({len(prot)} proteins)")
    else:
        proteins = (train[["protein_accession", "protein_sequence"]]
                    .drop_duplicates("protein_accession")
                    .values.tolist())
        targets = bench.drop_duplicates("target")[["target", "protein_sequence"]].values.tolist()
        t0 = time.time()
        with Pool(num_proc, initializer=_init_targets, initargs=(targets,)) as pool:
            rows = pool.map(_identity, proteins, chunksize=4)
        print(f"  pairwise identity for {len(proteins)} proteins x {len(targets)} targets "
              f"in {time.time()-t0:.0f}s")
        prot = pd.DataFrame(rows, columns=["protein_accession", "max_identity"])
        prot.to_parquet(prot_path, index=False)
        print(f"  wrote {prot_path}")

    return lut, prot


def find_duplicate_assays(train, bench, min_shared, r_threshold, out_csv):
    """Training assays that re-measure a benchmark congeneric series."""
    bench = bench.copy()
    bench["ik14"] = bench.ik.str[:14]
    per_target = {
        target: dict(zip(frame.ik14, frame.p))
        for target, frame in bench.groupby("target")
    }
    bench_keys = set(bench.ik14)
    touched = train[train.ik14.isin(bench_keys)]

    hits = []
    for assay_id, frame in touched.groupby("assay_group_id"):
        for target, affinities in per_target.items():
            shared = frame[frame.ik14.isin(affinities)].drop_duplicates("ik14")
            if len(shared) < min_shared:
                continue
            x = shared.pchembl_value.to_numpy(dtype=float)
            y = np.array([affinities[k] for k in shared.ik14], dtype=float)
            r = float("nan") if (x.std() == 0 or y.std() == 0) else pearsonr(x, y)[0]
            hits.append((assay_id, target, len(shared), r))

    frame = pd.DataFrame(hits, columns=["assay_group_id", "bench_target", "n_shared", "pearson_r"])
    frame.to_csv(out_csv, index=False)
    if r_threshold is None:
        selected = set(frame.assay_group_id)
    else:
        selected = set(frame.loc[frame.pearson_r > r_threshold, "assay_group_id"])
    return selected, frame


# ------------------------------------------------------------------- output
def write_set(name, frame, out_root, split_dir, min_ligands, stats):
    grouped = frame.groupby("assay_group_id").size()
    keep = set(grouped[grouped >= min_ligands].index)
    frame = frame[frame.assay_group_id.isin(keep)]

    target = os.path.join(out_root, name)
    os.makedirs(target, exist_ok=True)
    frame.drop(columns=["ik14", "max_tanimoto", "max_identity"], errors="ignore").to_parquet(
        os.path.join(target, "train.parquet"), index=False)
    for split in ("val", "test"):
        shutil.copyfile(os.path.join(split_dir, f"{split}.parquet"),
                        os.path.join(target, f"{split}.parquet"))
    src_meta = os.path.join(split_dir, "label_harmonization.json")
    if os.path.exists(src_meta):
        shutil.copyfile(src_meta, os.path.join(target, "label_harmonization.json"))

    row = {
        "name": name,
        "train_rows": int(len(frame)),
        "train_assays": int(frame.assay_group_id.nunique()),
        "train_proteins": int(frame.protein_accession.nunique()),
        "train_molecules": int(frame.smiles.nunique()),
    }
    stats.append(row)
    print(f"  {name:32s} rows {row['train_rows']:8d}  assays {row['train_assays']:6d}  "
          f"proteins {row['train_proteins']:5d}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--tanimoto-threshold", type=float, default=0.50)
    ap.add_argument("--identity-threshold", type=float, default=0.30)
    ap.add_argument("--min-shared-ligands", type=int, default=3)
    ap.add_argument("--duplicate-assay-r", type=float, default=None,
                    help="Pearson cutoff for calling a training assay a duplicate. "
                         "Default: no cutoff, drop every assay sharing >= "
                         "--min-shared-ligands ligands with a benchmark target.")
    ap.add_argument("--min-ligands-per-assay", type=int, default=5)
    ap.add_argument("--num-proc", type=int, default=64)
    args = ap.parse_args()

    out_root = os.path.abspath(args.output_dir)
    cache_dir = os.path.abspath(args.cache_dir or os.path.join(out_root, "_lookups"))
    os.makedirs(out_root, exist_ok=True)

    print("Loading inputs")
    train = pd.read_parquet(os.path.join(args.split_dir, "train.parquet"))
    bench = pd.read_parquet(args.benchmark)
    print(f"  train {len(train)} rows / {train.assay_group_id.nunique()} assays "
          f"/ {train.protein_accession.nunique()} proteins")
    print(f"  benchmark {len(bench)} ligands / {bench.target.nunique()} targets")

    print("Building lookup tables against the RAW train split")
    lut, prot = build_lookups(train, bench, cache_dir, args.num_proc)
    train = train.merge(lut[["smiles", "ik14", "max_tanimoto"]], on="smiles", how="left")
    train = train.merge(prot, on="protein_accession", how="left")

    print("Step 1a - duplicate assays")
    dup_assays, dup_frame = find_duplicate_assays(
        train, bench, args.min_shared_ligands, args.duplicate_assay_r,
        os.path.join(cache_dir, "duplicate_assays.csv"))
    print(f"  {len(dup_frame)} assay/target pairs with >= {args.min_shared_ligands} shared ligands")
    print(f"  dropping {len(dup_assays)} training assays "
          f"({int(train.assay_group_id.isin(dup_assays).sum())} rows)")

    bench_keys = set(bench.ik.dropna().str[:14])
    is_bench = train.ik14.isin(bench_keys)
    print(f"Step 1b - {int(is_bench.sum())} rows / {train.loc[is_bench,'ik14'].nunique()} molecules "
          f"match a benchmark ligand by connectivity")

    base = train[~train.assay_group_id.isin(dup_assays) & ~is_bench]
    too_similar = base.max_tanimoto > args.tanimoto_threshold
    too_close = base.max_identity > args.identity_threshold
    print(f"Step 2 - Tanimoto > {args.tanimoto_threshold}: {int(too_similar.sum())} rows")
    print(f"Step 3 - identity > {args.identity_threshold}: {int(too_close.sum())} rows "
          f"({int(prot.max_identity.gt(args.identity_threshold).sum())} proteins)")

    print(f"Writing sets (min {args.min_ligands_per_assay} ligands per assay)")
    stats: list[dict] = []
    write_set("control", train, out_root, args.split_dir, args.min_ligands_per_assay, stats)
    write_set("1_no_same_ligands", base, out_root, args.split_dir, args.min_ligands_per_assay, stats)
    write_set("2_no_similar_ligands", base[~too_similar], out_root, args.split_dir,
              args.min_ligands_per_assay, stats)
    write_set("3_no_similar_proteins", base[~too_close], out_root, args.split_dir,
              args.min_ligands_per_assay, stats)
    write_set("4_no_similar_ligands_and_proteins", base[~too_similar & ~too_close], out_root,
              args.split_dir, args.min_ligands_per_assay, stats)

    manifest = {
        "source_split_dir": os.path.abspath(args.split_dir),
        "benchmark": os.path.abspath(args.benchmark),
        "benchmark_ligands": int(len(bench)),
        "benchmark_targets": int(bench.target.nunique()),
        "parameters": {
            "ligand_matching": "InChIKey connectivity block (first 14 characters)",
            "tanimoto_threshold": args.tanimoto_threshold,
            "tanimoto_fingerprint": "ECFP4 / Morgan radius 2, 2048 bits",
            "identity_threshold": args.identity_threshold,
            "identity_definition": "identical residues / length of shorter full sequence (cd-hit style)",
            "min_shared_ligands": args.min_shared_ligands,
            "duplicate_assay_r": args.duplicate_assay_r,
            "min_ligands_per_assay": args.min_ligands_per_assay,
        },
        "detected": {
            "duplicate_assays": int(len(dup_assays)),
            "benchmark_ligand_rows": int(is_bench.sum()),
            "benchmark_ligands_found_in_train": int(train.loc[is_bench, "ik14"].nunique()),
            "proteins_over_identity_threshold": int(prot.max_identity.gt(args.identity_threshold).sum()),
        },
        "sets": stats,
        "val_test": "copied unchanged from the source split; identical across all sets",
    }
    with open(os.path.join(out_root, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Wrote {os.path.join(out_root, 'manifest.json')}")


if __name__ == "__main__":
    main()
