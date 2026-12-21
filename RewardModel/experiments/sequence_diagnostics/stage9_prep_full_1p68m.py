"""Stage 9 Full 1.68M Split B Prep (CPU-Only, Strictly Zero-Leakage).

Extracts ALL 7 explicit 2D scaffold-hopping chemistry views + flat CSR 2D Atom-Bond graphs +
exact Bemis-Murcko scaffold IDs for ALL 1,001,148 molecules of full ChEMBL37 Split B!

Standardizers (mean/std) are fit STRICTLY on unique `train_full` molecules ONLY (0% touching val_full or test_full!).
Verifies exact Bemis-Murcko scaffold disjointness across train_full, val_full, and test_full.
Runs strictly on CPU (0 GPU memory/compute).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from common import OUT_ROOT, write_json
from stage8_chem_plus import _worker_chunk as _chem_plus_chunk
from stage8_prep import _featurize_mol_chunk as _stage8_base_chunk

FULL_DIR = OUT_ROOT / "full1p68m"
STAGE9_DIR = OUT_ROOT / "stage9_full"


def _combined_worker(smis: List[str]) -> Dict[str, Any]:
    b = _stage8_base_chunk(smis)
    cp_cont, rdkp, gobbi = _chem_plus_chunk(smis)
    b["cp_cont"] = cp_cont
    b["rdkp"] = rdkp
    b["gobbi"] = gobbi
    return b


def main() -> None:
    t0 = time.time()
    STAGE9_DIR.mkdir(parents=True, exist_ok=True)

    mols = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet").sort_values("mol_index").reset_index(drop=True)
    assert np.array_equal(mols["mol_index"].to_numpy(), np.arange(len(mols))), "mol_index mismatch!"
    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet")
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet")
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet")

    smis = [str(s) if pd.notna(s) else "" for s in mols["canonical_smiles"].tolist()]
    n_mol = len(smis)
    # Check isomeric stereo preservation!
    stereo_frac = float(np.mean([("@" in s or "/" in s or "\\" in s) for s in smis[:20000]]))
    n_workers = min(64, max(16, (os.cpu_count() or 32) // 4))
    chunk_size = 2048
    chunks = [smis[i : i + chunk_size] for i in range(0, n_mol, chunk_size)]
    print(
        f"[Stage9 Prep] Extracting 7-view 2D chemistry + Atom-Bond CSR graphs + scaffolds for {n_mol:,} mols "
        f"(stereo_frac={stereo_frac:.3f}) on {n_workers} CPU workers...",
        flush=True,
    )

    desc_l, cp_l, f4_l, f6_l, e4_l, atm_l, rdkp_l, gob_l = [], [], [], [], [], [], [], []
    scaf_l: List[str] = []
    ac_l, ec_l, af_l, es_l, ed_l, ef_l = [], [], [], [], [], []

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, res in enumerate(ex.map(_combined_worker, chunks)):
            desc_l.append(res["desc"])
            cp_l.append(res["cp_cont"])
            f4_l.append(res["fcfp4"])
            f6_l.append(res["fcfp6"])
            e4_l.append(res["ecfp4"])
            atm_l.append(res["atm"])
            rdkp_l.append(res["rdkp"])
            gob_l.append(res["gobbi"])
            scaf_l.extend(res["scafs"])
            ac_l.append(res["atom_counts"])
            ec_l.append(res["edge_counts"])
            af_l.append(res["atom_feats"])
            es_l.append(res["edge_src"])
            ed_l.append(res["edge_dst"])
            ef_l.append(res["edge_feats"])
            if (idx + 1) % 50 == 0 or (idx + 1) == len(chunks):
                done = min((idx + 1) * chunk_size, n_mol)
                print(f"  [Stage9 Prep] {done:,}/{n_mol:,} mols ({time.time() - t0:.1f}s)", flush=True)

    X_desc = np.concatenate(desc_l, axis=0)
    X_cp = np.concatenate(cp_l, axis=0)
    X_f4 = np.concatenate(f4_l, axis=0)
    X_f6 = np.concatenate(f6_l, axis=0)
    X_e4 = np.concatenate(e4_l, axis=0)
    X_atm = np.concatenate(atm_l, axis=0)
    X_rdkp = np.concatenate(rdkp_l, axis=0)
    X_gob = np.concatenate(gob_l, axis=0)
    del desc_l, cp_l, f4_l, f6_l, e4_l, atm_l, rdkp_l, gob_l

    atom_counts = np.concatenate(ac_l, axis=0)
    edge_counts = np.concatenate(ec_l, axis=0)
    atom_feats = np.concatenate(af_l, axis=0)
    edge_src = np.concatenate(es_l, axis=0)
    edge_dst = np.concatenate(ed_l, axis=0)
    edge_feats = np.concatenate(ef_l, axis=0)
    del ac_l, ec_l, af_l, es_l, ed_l, ef_l

    # Factorize Bemis-Murcko scaffolds and verify Split B zero-overlap!
    scaf_codes, _ = pd.factorize(pd.Series(scaf_l), sort=False)
    mol_scaf_id = scaf_codes.astype(np.int64)
    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    ov_tv = len(sc_tr & sc_va)
    ov_tt = len(sc_tr & sc_te)
    ov_vt = len(sc_va & sc_te)
    print(
        f"  [Split B Scaffold Audit] train={len(sc_tr):,} val={len(sc_va):,} test={len(sc_te):,} | "
        f"overlaps: tr∩va={ov_tv}, tr∩te={ov_tt}, va∩te={ov_vt}",
        flush=True,
    )

    # STRICT ZERO-LEAKAGE STANDARDIZATION: fit mean/std ONLY on unique train_full molecules!
    tr_mids = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    mu_d = X_desc[tr_mids].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_d = X_desc[tr_mids].std(axis=0, dtype=np.float64).astype(np.float32)
    sd_d = np.where(sd_d > 1e-6, sd_d, 1.0)
    X_desc_z = np.clip((X_desc - mu_d) / sd_d, -10.0, 10.0).astype(np.float16)
    del X_desc

    mu_c = X_cp[tr_mids].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_c = X_cp[tr_mids].std(axis=0, dtype=np.float64).astype(np.float32)
    sd_c = np.where(sd_c > 1e-6, sd_c, 1.0)
    X_cp_z = np.clip((X_cp - mu_c) / sd_c, -8.0, 8.0).astype(np.float16)
    del X_cp

    atom_offsets = np.zeros(n_mol + 1, dtype=np.int64)
    np.cumsum(atom_counts, out=atom_offsets[1:])
    edge_offsets = np.zeros(n_mol + 1, dtype=np.int64)
    np.cumsum(edge_counts, out=edge_offsets[1:])

    print("[Stage9 Prep] Saving compact numpy arrays to disk...", flush=True)
    np.save(STAGE9_DIR / "rdkit210_z.npy", X_desc_z)
    np.save(STAGE9_DIR / "chem_plus_z.npy", X_cp_z)
    np.save(STAGE9_DIR / "fcfp4.npy", X_f4)
    np.save(STAGE9_DIR / "fcfp6.npy", X_f6)
    np.save(STAGE9_DIR / "ecfp4.npy", X_e4)
    np.save(STAGE9_DIR / "ap_tt_maccs.npy", X_atm)
    np.save(STAGE9_DIR / "rdkpath.npy", X_rdkp)
    np.save(STAGE9_DIR / "gobbi2d.npy", X_gob)
    np.save(STAGE9_DIR / "mol_scaf_id.npy", mol_scaf_id)
    np.save(STAGE9_DIR / "atom_offsets.npy", atom_offsets)
    np.save(STAGE9_DIR / "atom_feats.npy", atom_feats)
    np.save(STAGE9_DIR / "edge_offsets.npy", edge_offsets)
    np.save(STAGE9_DIR / "edge_src.npy", edge_src)
    np.save(STAGE9_DIR / "edge_dst.npy", edge_dst)
    np.save(STAGE9_DIR / "edge_feats.npy", edge_feats)
    np.savez(STAGE9_DIR / "scalers_train_full.npz", mu_d=mu_d, sd_d=sd_d, mu_c=mu_c, sd_c=sd_c)

    summary = {
        "n_molecules": int(n_mol),
        "n_train_fit_mols": int(len(tr_mids)),
        "stereo_frac_20k": round(stereo_frac, 4),
        "n_atoms_total": int(len(atom_feats)),
        "n_edges_total": int(len(edge_src)),
        "scaffolds": {"train": len(sc_tr), "val": len(sc_va), "test": len(sc_te), "ov_tr_va": ov_tv, "ov_tr_te": ov_tt, "ov_va_te": ov_vt},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(STAGE9_DIR / "stage9_prep_summary.json", summary)
    print(f"[STAGE 9 FULL 1.68M PREP COMPLETE] {summary}", flush=True)


if __name__ == "__main__":
    main()
