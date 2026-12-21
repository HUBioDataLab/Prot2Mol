"""Fast (~25s) CPU prep adding stereochemistry-preserving canonical SMILES (isomericSmiles=True).

Writes /home/atabey/prot2mol_diagnostics/full1p68m/molecules_full_iso.parquet
with identical mol_index order as molecules_full.parquet so existing train/val/test parquets
stay 100% compatible with zero duplication.
"""
from __future__ import annotations

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import DATA_DIR, OUT_ROOT

FULL_DIR = OUT_ROOT / "full1p68m"


def _canon_smi_iso(smi: str) -> str:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def main() -> None:
    t0 = time.time()
    mols_old = pd.read_parquet(FULL_DIR / "molecules_full.parquet")
    mcols = ["compound_id", "smiles"]
    raw_all = (
        pd.concat(
            [
                pd.read_parquet(DATA_DIR / "train.parquet", columns=mcols).drop_duplicates("compound_id"),
                pd.read_parquet(DATA_DIR / "val.parquet", columns=mcols).drop_duplicates("compound_id"),
                pd.read_parquet(DATA_DIR / "test.parquet", columns=mcols).drop_duplicates("compound_id"),
            ],
            ignore_index=True,
        )
        .drop_duplicates("compound_id")
    )
    cid_to_raw = dict(zip(raw_all["compound_id"], raw_all["smiles"]))
    raw_smis = [cid_to_raw[cid] for cid in mols_old["compound_id"].tolist()]
    print(f"[IsoPrep] Canonicalizing {len(raw_smis):,} SMILES with isomericSmiles=True on 16 cores...", flush=True)
    with Pool(16) as pool:
        iso_smis = pool.map(_canon_smi_iso, raw_smis, chunksize=4000)

    out = mols_old.copy()
    out["canonical_smiles"] = iso_smis
    out.to_parquet(FULL_DIR / "molecules_full_iso.parquet", index=False)

    n_changed = int((out["canonical_smiles"].to_numpy() != mols_old["canonical_smiles"].to_numpy()).sum())
    n_uniq_old = int(mols_old["canonical_smiles"].nunique())
    n_uniq_new = int(out["canonical_smiles"].nunique())
    print(
        f"[IsoPrep] Done in {time.time()-t0:.1f}s! Changed={n_changed:,}/{len(out):,} "
        f"({100*n_changed/len(out):.1f}%), unique SMILES: {n_uniq_old:,} -> {n_uniq_new:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
