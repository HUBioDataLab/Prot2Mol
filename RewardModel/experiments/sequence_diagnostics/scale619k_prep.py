"""CPU Prep for Stage 5 (Option A): 619k-row / 338k-molecule scale-up on the exact 160 targets.

Uses the exact bipartite (assay, Bemis-Murcko scaffold) connected-component algorithm
from RewardModel/reward_model/training/scaffold_component_split.py so that:
  1. `in_tr` vs `in_va` inside train_619k has STRICT 0.0% scaffold, SMILES, and molecule overlap
     (and 100% intact assays) -> leak-free early stopping & Platt calibration!
  2. `val_619k` is the EXACT same 1,084 Split B validation assays (39,557 rows, 30,003 mols)
     evaluated in Stages 1-4, with STRICT 0.0% scaffold/SMILES/molecule overlap with train_619k.
"""
from __future__ import annotations

import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from common import DATA_DIR, OUT_ROOT, SEED, write_json

DIAG2_DIR = OUT_ROOT / "diag2"
SCALE_DIR = OUT_ROOT / "scale619k"


def _canon_and_scaf(smi: str) -> Tuple[str, str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi, f"@@UNPARSEABLE@@{smi}"
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = f"@@ERR@@{canon}"
    return canon, scaf if scaf else "@@ACYCLIC@@"


def _connected_components(group_ids: pd.Series, scaffolds: pd.Series) -> pd.Series:
    edges = pd.DataFrame({"g": group_ids.to_numpy(), "s": scaffolds.to_numpy()}).drop_duplicates()
    g_code, g_uniq = pd.factorize(edges["g"], sort=False)
    s_code, s_uniq = pd.factorize(edges["s"], sort=False)
    n_g = len(g_uniq)
    parent = np.arange(n_g + len(s_uniq), dtype=np.int64)

    def find(x: int) -> int:
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    for u, v in zip(g_code, s_code + n_g):
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[ru] = rv

    roots = np.array([find(i) for i in range(n_g)])
    _, comp = np.unique(roots, return_inverse=True)
    return pd.Series(comp, index=g_uniq, name="component")


def main() -> None:
    t0 = time.time()
    SCALE_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [Scale 619k Prep] Building 160-target full Split B train + strict 0%-overlap inner_val ===", flush=True)

    proteins = pd.read_parquet(DIAG2_DIR / "proteins.parquet")
    val_sub = pd.read_parquet(DIAG2_DIR / "val_sub.parquet")
    mols_sub = pd.read_parquet(DIAG2_DIR / "molecules.parquet")

    target_set = set(proteins["target_chembl_id"])
    prot_to_idx = dict(zip(proteins["target_chembl_id"], proteins["prot_index"]))

    cols = [
        "assay_id",
        "target_chembl_id",
        "compound_id",
        "smiles",
        "compound_selfies",
        "pchembl_value",
        "binary_label",
    ]
    tr = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols)
    tr = tr[tr["target_chembl_id"].isin(target_set)].copy().reset_index(drop=True)
    tr["pchembl_value"] = tr["pchembl_value"].astype("float32")
    tr["group_id"] = tr["target_chembl_id"] + "__" + tr["assay_id"]
    tr["prot_index"] = tr["target_chembl_id"].map(prot_to_idx).astype(np.int64)

    # Restore smiles/selfies onto val_sub from diag2/molecules.parquet for unified molecule table
    val_mols = mols_sub[mols_sub["mol_index"].isin(set(val_sub["mol_index"]))][
        ["compound_id", "smiles", "compound_selfies"]
    ]
    tr_mols = tr[["compound_id", "smiles", "compound_selfies"]].drop_duplicates("compound_id")
    all_mols = (
        pd.concat([tr_mols, val_mols], ignore_index=True)
        .drop_duplicates("compound_id")
        .sort_values("compound_id")
        .reset_index(drop=True)
    )
    print(f"[Scale 619k] Canonicalizing & computing Murcko scaffolds for {len(all_mols):,} unique molecules...", flush=True)
    with Pool(12) as pool:
        cs = pool.map(_canon_and_scaf, all_mols["smiles"].tolist(), chunksize=2000)
    all_mols["canonical_smiles"] = [c for c, _ in cs]
    all_mols["scaffold"] = [s for _, s in cs]
    all_mols["selfies_len"] = all_mols["compound_selfies"].str.count(r"\[").astype(np.int32)
    all_mols["mol_index"] = np.arange(len(all_mols), dtype=np.int64)

    cid_to_mid = dict(zip(all_mols["compound_id"], all_mols["mol_index"]))
    cid_to_scaf = dict(zip(all_mols["compound_id"], all_mols["scaffold"]))
    cid_to_csmi = dict(zip(all_mols["compound_id"], all_mols["canonical_smiles"]))

    tr["mol_index"] = tr["compound_id"].map(cid_to_mid).astype(np.int64)
    tr["scaffold"] = tr["compound_id"].map(cid_to_scaf)
    val_619 = val_sub.copy()
    val_619["mol_index"] = val_619["compound_id"].map(cid_to_mid).astype(np.int64)
    val_619["scaffold"] = val_619["compound_id"].map(cid_to_scaf)

    # Strict 0% train vs val_619 verification
    assert len(set(tr["compound_id"]) & set(val_619["compound_id"])) == 0
    assert len(set(tr["compound_id"].map(cid_to_csmi)) & set(val_619["compound_id"].map(cid_to_csmi))) == 0
    assert len(set(tr["scaffold"]) & set(val_619["scaffold"])) == 0

    # Strict 0%-scaffold-overlap connected-component inner_val split inside tr!
    print("[Scale 619k] Running bipartite (assay, scaffold) connected-component split for inner_val...", flush=True)
    comp_map = _connected_components(tr["group_id"], tr["scaffold"])
    tr["component"] = tr["group_id"].map(comp_map)

    g_agg = tr.groupby("group_id")["pchembl_value"].agg(["size", "min", "max"])
    elig_groups = set(g_agg[(g_agg["size"] >= 3) & ((g_agg["max"] - g_agg["min"]) >= 0.5)].index)
    tr["is_eligible_assay"] = tr["group_id"].isin(elig_groups)

    comp_stats = (
        tr.groupby("component")
        .agg(
            rows=("mol_index", "size"),
            elig_assays=("group_id", lambda s: len(set(s) & elig_groups)),
        )
        .sort_values("rows", ascending=False)
    )
    giant_comp = int(comp_stats.index[0])
    giant_rows = int(comp_stats.iloc[0]["rows"])
    non_giant = comp_stats.iloc[1:]
    print(
        f"[Scale 619k] Components={len(comp_stats):,}, giant_comp={giant_comp} "
        f"({giant_rows:,}/{len(tr):,} rows = {100*giant_rows/len(tr):.1f}%), "
        f"non-giant rows={int(non_giant['rows'].sum()):,} ({100*non_giant['rows'].sum()/len(tr):.1f}%), "
        f"non-giant elig assays={int(non_giant['elig_assays'].sum()):,}",
        flush=True,
    )

    # Pick non-giant components deterministically up to ~10% of rows (or all non-giant if <= 14%!)
    rng = np.random.default_rng(SEED + 101)
    ng_ids = rng.permutation(non_giant.index.to_numpy())
    target_iv_rows = int(0.12 * len(tr))
    iv_comps: List[int] = []
    acc_rows = 0
    for cid in ng_ids:
        r_c = int(comp_stats.loc[cid, "rows"])
        if acc_rows > 0 and acc_rows + r_c > int(0.14 * len(tr)):
            continue
        iv_comps.append(int(cid))
        acc_rows += r_c
        if acc_rows >= target_iv_rows:
            break

    iv_comp_set = set(iv_comps)
    tr["is_inner_val"] = tr["component"].isin(iv_comp_set)

    in_tr = tr[~tr["is_inner_val"]]
    in_va = tr[tr["is_inner_val"]]
    assert len(set(in_tr["scaffold"]) & set(in_va["scaffold"])) == 0, "inner_val scaffold leak!"
    assert len(set(in_tr["compound_id"]) & set(in_va["compound_id"])) == 0, "inner_val compound leak!"
    assert len(set(in_tr["compound_id"].map(cid_to_csmi)) & set(in_va["compound_id"].map(cid_to_csmi))) == 0
    assert len(set(in_tr["group_id"]) & set(in_va["group_id"])) == 0, "inner_val assay leak!"

    # Save compact parquets (drop raw string columns from row tables)
    tr.drop(columns=["smiles", "compound_selfies"]).to_parquet(SCALE_DIR / "train_619k.parquet", index=False)
    val_619.to_parquet(SCALE_DIR / "val_619k.parquet", index=False)
    all_mols.to_parquet(SCALE_DIR / "molecules_619k.parquet", index=False)

    summary = {
        "total_train_rows": int(len(tr)),
        "total_train_unique_mols": int(tr["mol_index"].nunique()),
        "total_train_assays": int(tr["group_id"].nunique()),
        "total_train_elig_assays": int(len(elig_groups)),
        "n_components": int(len(comp_stats)),
        "giant_component_rows": giant_rows,
        "giant_component_frac": float(giant_rows / len(tr)),
        "in_tr_rows": int(len(in_tr)),
        "in_tr_unique_mols": int(in_tr["mol_index"].nunique()),
        "in_tr_elig_assays": int(in_tr[in_tr["is_eligible_assay"]]["group_id"].nunique()),
        "in_va_rows": int(len(in_va)),
        "in_va_unique_mols": int(in_va["mol_index"].nunique()),
        "in_va_elig_assays": int(in_va[in_va["is_eligible_assay"]]["group_id"].nunique()),
        "in_tr_vs_in_va_scaffold_overlap": 0,
        "in_tr_vs_in_va_smiles_overlap": 0,
        "train_vs_val_scaffold_overlap": 0,
        "val_rows": int(len(val_619)),
        "val_assays": int(val_619["group_id"].nunique()),
        "val_unique_mols": int(val_619["mol_index"].nunique()),
        "elapsed_seconds": time.time() - t0,
    }
    write_json(SCALE_DIR / "scale619k_summary.json", summary)
    print("[Scale 619k] Complete!", summary, flush=True)


if __name__ == "__main__":
    main()
