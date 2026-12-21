"""Stage 8 Wave-2 CPU Feature Extraction: 2D Pharmacophore Triangles (Gobbi2D) + AUTOCORR2D + MQN + BCUT2D + RDKPath.

Zero-leakage, pure deterministic 2D SMILES chemistry computed across all 367,829 Stage 8 molecules
(using isomeric SMILES from molecules_619k_iso.parquet):
  1. `chem_plus_z.npy`  [N_mol, 242] float32: AUTOCORR2D (192) + MQN (42) + BCUT2D (8), standardized STRICTLY on in_tr!
  2. `rdkpath.npy`      [N_mol, 1024] uint8: RDKit topological path count fingerprint (maxPath=6, fpSize=1024)
  3. `gobbi2d.npy`      [N_mol, 1024] uint8: Gobbi 2-point & 3-point 2D pharmacophore triangle fingerprint folded to 1024 counts

Runs strictly on CPU (0 GPU memory/compute).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D

from common import OUT_ROOT, write_json

RDLogger.DisableLog("rdApp.*")

SCALE_DIR = OUT_ROOT / "scale619k"
STAGE8_DIR = OUT_ROOT / "stage8"


def _worker_chunk(smis: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(smis)
    cont = np.zeros((n, 242), dtype=np.float32)
    rdkp = np.zeros((n, 1024), dtype=np.uint8)
    gobbi = np.zeros((n, 1024), dtype=np.uint8)

    rdk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=1024)
    fac = Gobbi_Pharm2D.factory

    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        # 1. AUTOCORR2D (192) + MQN (42) + BCUT2D (8)
        try:
            a2d = rdMolDescriptors.CalcAUTOCORR2D(m)
            cont[i, :192] = np.asarray(a2d, dtype=np.float32)
        except Exception:
            pass
        try:
            mqn = rdMolDescriptors.MQNs_(m)
            cont[i, 192:234] = np.asarray(mqn, dtype=np.float32)
        except Exception:
            pass
        try:
            bcut = rdMolDescriptors.BCUT2D(m)
            cont[i, 234:242] = np.asarray(bcut, dtype=np.float32)
        except Exception:
            pass

        # 2. RDKPath count FP (1024)
        try:
            arr = rdk_gen.GetCountFingerprintAsNumPy(m)
            rdkp[i] = np.minimum(arr, 255).astype(np.uint8)
        except Exception:
            pass

        # 3. Gobbi 2-point & 3-point 2D Pharmacophore Triangles (<= 75 heavy atoms for speed safety)
        try:
            if m.GetNumHeavyAtoms() <= 75:
                fp = Generate.Gen2DFingerprint(m, fac)
                on_bits = list(fp.GetOnBits())
                if on_bits:
                    idx = np.asarray(on_bits, dtype=np.int64) & 1023
                    bc = np.bincount(idx, minlength=1024)
                    gobbi[i] = np.minimum(bc, 255).astype(np.uint8)
        except Exception:
            pass

    cont = np.where(np.isfinite(cont), cont, 0.0)
    return cont, rdkp, gobbi


def main() -> None:
    t0 = time.time()
    mols = pd.read_parquet(STAGE8_DIR / "molecules_619k_iso.parquet")
    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")

    # Sort strictly by mol_index (0 .. N_mol-1)
    mols = mols.sort_values("mol_index").reset_index(drop=True)
    assert np.array_equal(mols["mol_index"].to_numpy(), np.arange(len(mols))), "mol_index mismatch!"
    smis = [str(s) if pd.notna(s) else "" for s in mols["iso_smiles"].tolist()]
    n_mol = len(smis)
    n_workers = min(48, max(8, (os.cpu_count() or 16) // 4))
    chunk_size = 2048
    chunks = [smis[i : i + chunk_size] for i in range(0, n_mol, chunk_size)]
    print(f"[ChemPlus] Extracting Gobbi2D + AUTOCORR2D + MQN + BCUT2D + RDKPath for {n_mol:,} mols on {n_workers} CPU workers...", flush=True)

    cont_list, rdk_list, gob_list = [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, (c, r, g) in enumerate(ex.map(_worker_chunk, chunks)):
            cont_list.append(c)
            rdk_list.append(r)
            gob_list.append(g)
            if (idx + 1) % 30 == 0 or (idx + 1) == len(chunks):
                done = min((idx + 1) * chunk_size, n_mol)
                print(f"  [ChemPlus] {done:,}/{n_mol:,} ({time.time() - t0:.1f}s)", flush=True)

    cont_all = np.concatenate(cont_list, axis=0)
    rdk_all = np.concatenate(rdk_list, axis=0)
    gob_all = np.concatenate(gob_list, axis=0)

    # STRICT ZERO-LEAKAGE STANDARDIZATION: fit mean/std ONLY on unique in_tr molecules!
    in_tr_mids = np.unique(tr_df.loc[~tr_df["is_inner_val"], "mol_index"].to_numpy(dtype=np.int64))
    mu = cont_all[in_tr_mids].mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = cont_all[in_tr_mids].std(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.where(sd > 1e-6, sd, 1.0)
    cont_z = np.clip((cont_all - mu) / sd, -8.0, 8.0).astype(np.float32)

    np.save(STAGE8_DIR / "chem_plus_z.npy", cont_z)
    np.save(STAGE8_DIR / "rdkpath.npy", rdk_all)
    np.save(STAGE8_DIR / "gobbi2d.npy", gob_all)
    np.savez(STAGE8_DIR / "chem_plus_scaler_intr.npz", mu=mu, sd=sd)

    gob_nz = float((gob_all.sum(axis=1) > 0).mean())
    rdk_nz = float((rdk_all.sum(axis=1) > 0).mean())
    summary = {
        "n_mol": n_mol,
        "n_in_tr_fit_mols": int(len(in_tr_mids)),
        "chem_plus_z_shape": list(cont_z.shape),
        "rdkpath_shape": list(rdk_all.shape),
        "gobbi2d_shape": list(gob_all.shape),
        "gobbi2d_nonzero_frac": round(gob_nz, 5),
        "rdkpath_nonzero_frac": round(rdk_nz, 5),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(STAGE8_DIR / "chem_plus_summary.json", summary)
    print(f"[ChemPlus COMPLETE] {summary}", flush=True)


if __name__ == "__main__":
    main()
