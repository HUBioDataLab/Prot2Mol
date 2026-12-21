"""CPU Prep for Stage 6: Full 1.68M Split B Training & Evaluation (train + val + held-out test).

Writes compact indexed parquets + verified UniProt binding/active-site masks (top 2,000 targets,
~96.6% of all 1.68M train rows!) + aligned 160-target MSA conservation (~53.1% of train rows!)
to /home/atabey/prot2mol_diagnostics/full1p68m/ (< 250 MB total on disk).
"""
from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

from common import DATA_DIR, M012_NPZ_EP6, OUT_ROOT, write_json

DIAG2_DIR = OUT_ROOT / "diag2"
STAGE13_DIR = OUT_ROOT / "stage1_3"
FULL_DIR = OUT_ROOT / "full1p68m"


def _canon_smi(smi: str) -> str:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


def _fetch_uniprot_sites_batch(
    acc_to_seq: Dict[str, str],
    existing: Dict[str, Any],
    batch_size: int = 80,
) -> Dict[str, Any]:
    """Fast UniProt batch REST fetcher returning verified 0-indexed binding+active site positions."""
    results = dict(existing)
    todo = [acc for acc in acc_to_seq if acc not in results and acc and isinstance(acc, str)]
    print(f"[UniProt Batch] {len(acc_to_seq) - len(todo)} already cached; fetching {len(todo)} accessions...", flush=True)
    headers = {"User-Agent": "prot2mol-diag"}
    t0 = time.time()
    for s in range(0, len(todo), batch_size):
        chunk = todo[s : s + batch_size]
        url = "https://rest.uniprot.org/uniprotkb/accessions"
        params = {
            "accessions": ",".join(chunk),
            "fields": "accession,sequence,ft_binding,ft_act_site",
            "format": "json",
        }
        data = None
        for attempt in range(4):
            try:
                r = requests.get(url, params=params, timeout=30.0, headers=headers)
                if r.status_code == 200:
                    data = r.json()
                    break
            except Exception:
                pass
            time.sleep(2 * (attempt + 1))
        found_acc = set()
        if data and "results" in data:
            for entry in data["results"]:
                acc = entry.get("primaryAccession", "")
                if acc not in acc_to_seq:
                    # Also match secondary accession if returned
                    for sec in entry.get("secondaryAccessions", []):
                        if sec in acc_to_seq:
                            acc = sec
                            break
                if acc not in acc_to_seq:
                    continue
                found_acc.add(acc)
                u_seq = entry.get("sequence", {}).get("value", "")
                q_seq = acc_to_seq[acc]
                exact = (u_seq == q_seq)
                pos_set = set()
                for ft in entry.get("features", []):
                    ftype = ft.get("type", "")
                    if ftype not in ("Binding site", "Active site"):
                        continue
                    loc = ft.get("location", {})
                    st = loc.get("start", {}).get("value")
                    en = loc.get("end", {}).get("value")
                    if isinstance(st, int) and isinstance(en, int):
                        for p1 in range(st, en + 1):
                            if 1 <= p1 <= len(q_seq):
                                pos_set.add(p1 - 1)
                results[acc] = {
                    "exact_seq_match": exact,
                    "site_positions_0idx": sorted(pos_set),
                }
        for acc in chunk:
            if acc not in found_acc and acc not in results:
                results[acc] = {"exact_seq_match": False, "site_positions_0idx": []}
        if (s // batch_size) % 5 == 0 or s + batch_size >= len(todo):
            print(f"  [UniProt Batch] {min(s + batch_size, len(todo))}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)
    return results


def main() -> None:
    t0 = time.time()
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [Full 1.68M Split B Prep] Indexing train + val + test, UniProt sites & MSA masks ===", flush=True)

    cols = [
        "assay_id",
        "target_chembl_id",
        "protein_accession",
        "protein_sequence",
        "protein_length",
        "compound_id",
        "smiles",
        "compound_selfies",
        "pchembl_value",
        "binary_label",
    ]
    tr = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols)
    va = pd.read_parquet(DATA_DIR / "val.parquet", columns=cols)
    te = pd.read_parquet(DATA_DIR / "test.parquet", columns=cols)

    for df in (tr, va, te):
        df["pchembl_value"] = df["pchembl_value"].astype("float32")
        df["group_id"] = df["target_chembl_id"] + "__" + df["assay_id"]
        g = df.groupby("group_id")["pchembl_value"].agg(["size", "min", "max"])
        elig = set(g[(g["size"] >= 3) & ((g["max"] - g["min"]) >= 0.5)].index)
        df["is_eligible_assay"] = df["group_id"].isin(elig)

    # Attach exact M012 ep6 predictions onto va (exact row_index alignment!)
    z = np.load(M012_NPZ_EP6)
    va = va.iloc[z["row_index"]].reset_index(drop=True)
    assert (va["compound_id"].to_numpy() == z["compound_id"]).all()
    va["m012_ranking_score"] = z["ranking_score"].astype(np.float32)
    va["m012_shuffled_score"] = z["protein_shuffled_score"].astype(np.float32)
    va["m012_activity_logits"] = z["activity_logits"].astype(np.float32)

    # Mark val_sub assays (our 1,084 assays from Stages 1-5) so we can track exact 72k->546k->1.68M curve!
    val_sub = pd.read_parquet(DIAG2_DIR / "val_sub.parquet", columns=["group_id"])
    va["in_val_sub_1084"] = va["group_id"].isin(set(val_sub["group_id"].unique()))

    # 1. Unified proteins table (7,873 targets)
    pcols = ["target_chembl_id", "protein_accession", "protein_sequence", "protein_length"]
    proteins = (
        pd.concat([tr[pcols].drop_duplicates("target_chembl_id"), va[pcols].drop_duplicates("target_chembl_id"), te[pcols].drop_duplicates("target_chembl_id")], ignore_index=True)
        .drop_duplicates("target_chembl_id")
        .sort_values("target_chembl_id")
        .reset_index(drop=True)
    )
    proteins["prot_index"] = np.arange(len(proteins), dtype=np.int64)
    prot_to_idx = dict(zip(proteins["target_chembl_id"], proteins["prot_index"]))

    # 2. Unified molecules table (~1,001,148 unique molecules) + canonical SMILES (16 cores, ~25s)
    mcols = ["compound_id", "smiles", "compound_selfies"]
    all_mols = (
        pd.concat(
            [
                tr[mcols].drop_duplicates("compound_id"),
                va[mcols].drop_duplicates("compound_id"),
                te[mcols].drop_duplicates("compound_id"),
            ],
            ignore_index=True,
        )
        .drop_duplicates("compound_id")
        .sort_values("compound_id")
        .reset_index(drop=True)
    )
    print(f"[Full 1.68M] Canonicalizing {len(all_mols):,} unique SMILES on 16 cores...", flush=True)
    t_can = time.time()
    with Pool(16) as pool:
        canon_list = pool.map(_canon_smi, all_mols["smiles"].tolist(), chunksize=4000)
    all_mols["canonical_smiles"] = canon_list
    all_mols["selfies_len"] = all_mols["compound_selfies"].str.count(r"\[").astype(np.int32)
    all_mols["mol_index"] = np.arange(len(all_mols), dtype=np.int64)
    print(f"[Full 1.68M] Canonicalized {len(all_mols):,} SMILES in {time.time()-t_can:.1f}s", flush=True)
    cid_to_mid = dict(zip(all_mols["compound_id"], all_mols["mol_index"]))

    for df in (tr, va, te):
        df["prot_index"] = df["target_chembl_id"].map(prot_to_idx).astype(np.int64)
        df["mol_index"] = df["compound_id"].map(cid_to_mid).astype(np.int64)

    # 3. Fetch verified UniProt binding/active sites for top 2,000 targets (~96.6% of train rows!)
    top2k_tids = set(tr["target_chembl_id"].value_counts().head(2000).index)
    top_p = proteins[proteins["target_chembl_id"].isin(top2k_tids)]
    acc_to_seq = dict(zip(top_p["protein_accession"], top_p["protein_sequence"]))
    existing_uni = json.loads((DIAG2_DIR / "uniprot_cohort.json").read_text()) if (DIAG2_DIR / "uniprot_cohort.json").exists() else {}
    uni_path = FULL_DIR / "uniprot_top2000.json"
    if uni_path.exists():
        existing_uni.update(json.loads(uni_path.read_text()))
    uni_all = _fetch_uniprot_sites_batch(acc_to_seq, existing_uni, batch_size=80)
    write_json(uni_path, uni_all)

    # Build contiguous residue site mask & aligned 160-target MSA conservation JSD!
    old_prots = pd.read_parquet(DIAG2_DIR / "proteins.parquet")
    old_msa = np.load(STAGE13_DIR / "prot_msa_feats.npy")
    old_msa_off = np.load(STAGE13_DIR / "prot_msa_offsets.npy")
    old_tid_to_msa: Dict[str, np.ndarray] = {}
    for row in old_prots.itertuples(index=False):
        s, e = int(old_msa_off[row.prot_index]), int(old_msa_off[row.prot_index + 1])
        old_tid_to_msa[row.target_chembl_id] = old_msa[s:e, 0].astype(np.float16)  # JSD conservation [L]

    prot_offsets = [0]
    site_chunks: List[np.ndarray] = []
    jsd_chunks: List[np.ndarray] = []
    has_site: List[bool] = []
    has_msa: List[bool] = []

    for row in proteins.itertuples(index=False):
        L = len(row.protein_sequence)
        prot_offsets.append(prot_offsets[-1] + L)

        info = uni_all.get(row.protein_accession, {})
        ok = bool(info.get("exact_seq_match") and len(info.get("site_positions_0idx", [])) >= 2)
        sm = np.zeros(L, dtype=np.uint8)
        if ok:
            for p0 in info["site_positions_0idx"]:
                if 0 <= p0 < L:
                    sm[p0] = 1
        site_chunks.append(sm)
        has_site.append(ok and sm.sum() > 0)

        msa_vec = old_tid_to_msa.get(row.target_chembl_id)
        if msa_vec is not None and len(msa_vec) == L:
            jsd_chunks.append(msa_vec)
            has_msa.append(True)
        else:
            jsd_chunks.append(np.zeros(L, dtype=np.float16))
            has_msa.append(False)

    np.save(FULL_DIR / "prot_offsets.npy", np.array(prot_offsets, dtype=np.int64))
    np.save(FULL_DIR / "prot_site_mask.npy", np.concatenate(site_chunks, axis=0))
    np.save(FULL_DIR / "prot_msa_jsd.npy", np.concatenate(jsd_chunks, axis=0))
    np.save(FULL_DIR / "prot_has_site.npy", np.array(has_site, dtype=bool))
    np.save(FULL_DIR / "prot_has_msa.npy", np.array(has_msa, dtype=bool))

    # Drop raw strings from row tables -> super compact parquets!
    drop_c = ["protein_sequence", "smiles", "compound_selfies"]
    tr.drop(columns=drop_c).to_parquet(FULL_DIR / "train_full.parquet", index=False)
    va.drop(columns=drop_c).to_parquet(FULL_DIR / "val_full.parquet", index=False)
    te.drop(columns=drop_c).to_parquet(FULL_DIR / "test_full.parquet", index=False)
    proteins.to_parquet(FULL_DIR / "proteins_full.parquet", index=False)
    all_mols[["mol_index", "compound_id", "canonical_smiles", "selfies_len"]].to_parquet(
        FULL_DIR / "molecules_full.parquet", index=False
    )

    site_tids = set(proteins[np.array(has_site)]["target_chembl_id"])
    msa_tids = set(proteins[np.array(has_msa)]["target_chembl_id"])
    summary = {
        "train_rows": int(len(tr)),
        "train_elig_assays": int(tr[tr["is_eligible_assay"]]["group_id"].nunique()),
        "train_elig_rows": int(tr["is_eligible_assay"].sum()),
        "val_rows": int(len(va)),
        "val_elig_assays": int(va[va["is_eligible_assay"]]["group_id"].nunique()),
        "test_rows": int(len(te)),
        "test_elig_assays": int(te[te["is_eligible_assay"]]["group_id"].nunique()),
        "n_proteins": int(len(proteins)),
        "total_residues": int(prot_offsets[-1]),
        "n_molecules": int(len(all_mols)),
        "targets_with_verified_uniprot_site": int(sum(has_site)),
        "train_row_cov_uniprot_site": float(tr["target_chembl_id"].isin(site_tids).mean()),
        "targets_with_msa_jsd": int(sum(has_msa)),
        "train_row_cov_msa_jsd": float(tr["target_chembl_id"].isin(msa_tids).mean()),
        "elapsed_seconds": time.time() - t0,
    }
    write_json(FULL_DIR / "full1p68m_summary.json", summary)
    print("[Full 1.68M Prep] Complete!", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
