#!/usr/bin/env python
"""Rebuild `in_chembl_train` per arm.

The stored column in fep_benchmark.parquet was computed once, against the OLD
unfiltered ChEMBL train split, using the EXACT InChIKey. Both of those are wrong
for the decontaminated arms:

  * exact key misses benchmark ligands that sit in ChEMBL as neutral forms while
    the benchmark SDFs ship binding-site protomers -> same connectivity, different
    InChIKey block 2.  Connectivity (ik[:14]) is the level the decontamination used.
  * each arm has its own training set, so "was this ligand in training" has a
    different answer per arm.

Writes one benchmark parquet per arm with the column recomputed.
"""
import argparse, os, json
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--benchmark', required=True)
ap.add_argument('--decon-dir', required=True)
ap.add_argument('--out-dir', required=True)
a = ap.parse_args()

ARMS = ['control', '1_no_same_ligands', '2_no_similar_ligands',
        '3_no_similar_proteins', '4_no_similar_ligands_and_proteins']

bench = pd.read_parquet(a.benchmark)
bench['ik14'] = bench.ik.str[:14]
look = pd.read_parquet(os.path.join(a.decon_dir, '_lookups', 'lookups.parquet'),
                       columns=['smiles', 'ik14']).set_index('smiles')
os.makedirs(a.out_dir, exist_ok=True)

print(f"{'arm':36s} {'train rows':>11} {'seen (ik14)':>12} {'old col':>8}")
manifest = {}
for arm in ARMS:
    tr = pd.read_parquet(os.path.join(a.decon_dir, arm, 'train.parquet'), columns=['smiles'])
    seen_ik14 = set(tr.join(look, on='smiles').ik14.dropna())
    out = bench.copy()
    out['in_chembl_train'] = out.ik14.isin(seen_ik14)
    path = os.path.join(a.out_dir, f'fep_benchmark_{arm}.parquet')
    out.drop(columns=['ik14']).to_parquet(path, index=False)
    manifest[arm] = dict(train_rows=int(len(tr)), seen=int(out.in_chembl_train.sum()),
                         total=int(len(out)), path=path)
    print(f"{arm:36s} {len(tr):>11,} {out.in_chembl_train.sum():>8}/{len(out):<3} "
          f"{int(bench.in_chembl_train.sum()):>8}")

json.dump(manifest, open(os.path.join(a.out_dir, 'manifest.json'), 'w'), indent=2)
print(f"\nwrote {len(ARMS)} per-arm benchmark tables -> {a.out_dir}")
