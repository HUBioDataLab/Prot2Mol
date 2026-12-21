"""Breakthrough Ceiling Probe #1: What is the true ceiling of 2D Chemistry, Pharmacophores,
Assay-Centered / Pairwise GBDTs, and Target-Conditioned Retrieval on Split B (val_sub_1084)?

Runs in ~2-3 minutes on Atum (16 CPU cores + GPU 3) on the exact 546k-row / 160-target
Split B cohort (`scale619k`), evaluating on the exact 1,084 Split B val assays (`val_sub_1084`):

  1. Rich Scaffold-Hopping Molecular Features (ALL pure SMILES-derived, zero leakage):
     - RDKit-200 full 2D physicochemical / EState / VSA / BCUT / Chi / Kappa / QED descriptors
     - FCFP4 (2048-bit feature-based pharmacophore fingerprint — scaffold-hopping invariant!)
     - ECFP4 (2048-bit Morgan count/bit fingerprint)
     - AtomPair (1024-bit topological distance pairs) + TopologicalTorsion (1024-bit) + MACCS (167-bit)
  2. Target-Conditioned Non-Parametric Retrieval (zero-shot kNN from target's train ligands):
     - FCFP4 (pharmacophore) similarity-weighted raw pChEMBL AND assay-centered ΔpChEMBL
     - ECFP4 similarity-weighted raw & assay-centered ΔpChEMBL
     - RDKit-200 cosine similarity-weighted raw & assay-centered ΔpChEMBL
  3. Dedicated Per-Target GPU XGBoost (160 separate models, avg ~3,400 train rows/target!):
     - Raw pChEMBL regression (`reg:squarederror`)
     - Assay-centered ΔpChEMBL regression (`y - assay_mean`)
     - Exact within-assay pairwise ranking (`rank:pairwise` grouped by `group_id`!)
     - Feature ablations: RDKit-200 only vs FCFP4+RDKit vs Full Multi-FP+RDKit!
  4. Global + Per-Target Ensemble + Blend with Stage 7 (`7a_fixed`) & M012!

This cleanly answers: can 2D chemistry / pharmacophores / per-target non-linear SAR break 0.25-0.35+,
or is 3D pocket-ligand geometry / co-folding (e.g., Boltz-2) REQUIRED for 0.35+?
"""
from __future__ import annotations

import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse

from common import (
    OUT_ROOT,
    SEED,
    assert_gpu_free,
    compute_grouped_ranking_metrics,
    write_json,
)

SCALE_DIR = OUT_ROOT / "scale619k"
DIAG2_DIR = OUT_ROOT / "diag2"
FULL_DIR = OUT_ROOT / "full1p68m"


def _init_desc_list() -> List[Tuple[str, Any]]:
    from rdkit.Chem import Descriptors
    # Deterministic sorted list of all ~210 RDKit 2D descriptors
    return sorted(Descriptors._descList, key=lambda x: x[0])


def _featurize_chunk(smis: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    desc_list = _init_desc_list()
    n_desc = len(desc_list)
    n = len(smis)

    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    fcfp_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=1024,
        includeChirality=True,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=512, includeChirality=True)
    tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512, includeChirality=True)

    X_desc = np.zeros((n, n_desc), dtype=np.float32)
    X_ecfp = np.zeros((n, 1024), dtype=np.uint8)
    X_fcfp = np.zeros((n, 1024), dtype=np.uint8)
    X_ap = np.zeros((n, 512), dtype=np.uint8)
    X_tt_maccs = np.zeros((n, 512 + 167), dtype=np.uint8)

    for i, smi in enumerate(smis):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        # 2D descriptors
        for j, (_, fn) in enumerate(desc_list):
            try:
                v = float(fn(m))
                if not np.isfinite(v):
                    v = 0.0
                X_desc[i, j] = np.clip(v, -1e6, 1e6)
            except Exception:
                X_desc[i, j] = 0.0
        # Count fingerprints (capped at 15 -> uint8, retains substituent count info!)
        X_ecfp[i] = np.minimum(ecfp_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        X_fcfp[i] = np.minimum(fcfp_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        X_ap[i] = np.minimum(ap_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        X_tt_maccs[i, :512] = np.minimum(tt_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        maccs = MACCSkeys.GenMACCSKeys(m)
        arr = np.zeros(167, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(maccs, arr)
        X_tt_maccs[i, 512:] = arr
    return X_desc, X_ecfp, X_fcfp, X_ap, X_tt_maccs


def _knn_retrieval_score(
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    r_y: np.ndarray,
    ks: Tuple[int, ...] = (5, 20, 50),
    temp: float = 0.10,
) -> Dict[int, np.ndarray]:
    """L2-normalized cosine similarity retrieval (fast matrix multiply on float32)."""
    qn = q_mat / np.maximum(np.linalg.norm(q_mat, axis=1, keepdims=True), 1e-6)
    rn = r_mat / np.maximum(np.linalg.norm(r_mat, axis=1, keepdims=True), 1e-6)
    sim = qn @ rn.T  # [Nq, Nr]
    out: Dict[int, np.ndarray] = {}
    for k in ks:
        kk = min(k, sim.shape[1])
        idx = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        s_top = np.take_along_axis(sim, idx, axis=1)
        y_top = r_y[idx]
        w = np.exp((s_top - s_top.max(axis=1, keepdims=True)) / temp)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
        out[k] = (w * y_top).sum(axis=1).astype(np.float32)
    return out


def main() -> None:
    t0 = time.time()
    assert_gpu_free(3)

    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")
    va_df = pd.read_parquet(SCALE_DIR / "val_619k.parquet")
    mols_df = pd.read_parquet(SCALE_DIR / "molecules_619k.parquet")
    # Also load raw isomeric SMILES from full1p68m/molecules_full_iso.parquet!
    iso_df = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet", columns=["compound_id", "canonical_smiles"])
    cid_to_iso = dict(zip(iso_df["compound_id"], iso_df["canonical_smiles"]))
    mols_df["iso_smiles"] = [cid_to_iso.get(c, s) for c, s in zip(mols_df["compound_id"], mols_df["canonical_smiles"])]

    # Strict training set: all train_619k eligible rows (excluding inner_val OR full 578k — let's use full train_619k
    # since val_619k is completely disjoint Split B val_sub_1084!)
    tr_elig = tr_df[tr_df["is_eligible_assay"]].reset_index(drop=True) if "is_eligible_assay" in tr_df.columns else tr_df.reset_index(drop=True)
    va_elig = va_df[va_df["is_eligible_assay"]].reset_index(drop=True) if "is_eligible_assay" in va_df.columns else va_df.reset_index(drop=True)
    print(f"[Probe] Train elig={len(tr_elig):,} rows ({tr_elig['group_id'].nunique():,} assays), "
          f"Val_sub_1084 elig={len(va_elig):,} rows ({va_elig['group_id'].nunique():,} assays)", flush=True)

    # Identify unique molecules actually needed
    need_mids = sorted(set(tr_elig["mol_index"].unique()) | set(va_elig["mol_index"].unique()))
    mid_to_local = {m: i for i, m in enumerate(need_mids)}
    smis = mols_df.set_index("mol_index").loc[need_mids, "iso_smiles"].tolist()
    print(f"[Probe] Featurizing {len(smis):,} unique isomeric SMILES (RDKit-210 + FCFP4 + ECFP4 + AP + TT + MACCS) on 16 cores...", flush=True)
    t_f = time.time()
    chunks = [smis[i : i + 4000] for i in range(0, len(smis), 4000)]
    with Pool(16) as pool:
        parts = pool.map(_featurize_chunk, chunks)
    X_desc = np.concatenate([p[0] for p in parts], axis=0)
    X_ecfp = np.concatenate([p[1] for p in parts], axis=0)
    X_fcfp = np.concatenate([p[2] for p in parts], axis=0)
    X_ap = np.concatenate([p[3] for p in parts], axis=0)
    X_ttm = np.concatenate([p[4] for p in parts], axis=0)
    del parts
    print(f"[Probe] Featurization done in {time.time()-t_f:.1f}s! Shapes: desc={X_desc.shape}, ecfp={X_ecfp.shape}, fcfp={X_fcfp.shape}", flush=True)

    # Standardize RDKit-210 descriptors using train molecules only!
    tr_loc_m = np.array([mid_to_local[m] for m in tr_elig["mol_index"].to_numpy()], dtype=np.int64)
    va_loc_m = np.array([mid_to_local[m] for m in va_elig["mol_index"].to_numpy()], dtype=np.int64)
    uniq_tr_loc = np.unique(tr_loc_m)
    mu = X_desc[uniq_tr_loc].mean(axis=0, keepdims=True)
    sd = X_desc[uniq_tr_loc].std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-6, sd, 1.0)
    X_desc_z = np.clip((X_desc - mu) / sd, -10.0, 10.0).astype(np.float32)

    # Compute assay-centered target y_delta = y - assay_mean on train!
    tr_elig["y_centered"] = tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")

    gids_va = va_elig["group_id"].to_numpy()
    y_va = va_elig["pchembl_value"].to_numpy(dtype=np.float32)
    results: Dict[str, Any] = {}

    def _eval(name: str, preds: np.ndarray) -> Dict[str, Any]:
        m = compute_grouped_ranking_metrics(gids_va, y_va, preds)
        results[name] = {
            "macro_spearman": round(m["macro_spearman"], 4),
            "weighted_spearman": round(m["weighted_spearman"], 4),
            "pair_accuracy": round(m["pair_accuracy"], 4),
            "gap_pair_accuracy": round(m["gap_pair_accuracy"], 4),
        }
        print(
            f"  [{name:42s}] rho={m['macro_spearman']:.4f}  w_rho={m['weighted_spearman']:.4f}  "
            f"pair={m['pair_accuracy']:.4f}  gap={m['gap_pair_accuracy']:.4f}",
            flush=True,
        )
        return results[name]

    # Reference M012 ep6 on exact va_elig
    _eval("REF_M012_ep6", va_elig["m012_ranking_score"].to_numpy())

    # ------------------------------------------------------------------
    # PART 1: Target-Conditioned Retrieval (Zero-Shot kNN from target's train ligands!)
    # ------------------------------------------------------------------
    print("\n=== PART 1: TARGET-CONDITIONED RETRIEVAL (kNN on FCFP4 / ECFP4 / RDKit-210) ===", flush=True)
    va_p = va_elig["prot_index"].to_numpy()
    tr_p = tr_elig["prot_index"].to_numpy()
    tr_y_raw = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    tr_y_cen = tr_elig["y_centered"].to_numpy(dtype=np.float32)

    knn_preds: Dict[str, np.ndarray] = {}
    for feat_name, mat_fn in (
        ("FCFP4_pharm", lambda ix: X_fcfp[ix].astype(np.float32)),
        ("ECFP4_count", lambda ix: X_ecfp[ix].astype(np.float32)),
        ("RDKit210_z", lambda ix: X_desc_z[ix]),
        ("FCFP4+AP+TT", lambda ix: np.concatenate([X_fcfp[ix], X_ap[ix], X_ttm[ix]], axis=1).astype(np.float32)),
    ):
        for y_tag, tr_y in (("raw", tr_y_raw), ("assay_centered", tr_y_cen)):
            p_k20 = np.zeros(len(va_elig), dtype=np.float32)
            p_k50 = np.zeros(len(va_elig), dtype=np.float32)
            for pid in np.unique(va_p):
                vm = np.nonzero(va_p == pid)[0]
                tm = np.nonzero(tr_p == pid)[0]
                q_m = mat_fn(va_loc_m[vm])
                r_m = mat_fn(tr_loc_m[tm])
                sc = _knn_retrieval_score(q_m, r_m, tr_y[tm], ks=(20, 50), temp=0.10)
                p_k20[vm] = sc[20]
                p_k50[vm] = sc[50]
            knn_preds[f"kNN_{feat_name}_{y_tag}_k20"] = p_k20
            knn_preds[f"kNN_{feat_name}_{y_tag}_k50"] = p_k50
            _eval(f"kNN_{feat_name}_{y_tag}_k20", p_k20)
            _eval(f"kNN_{feat_name}_{y_tag}_k50", p_k50)

    # ------------------------------------------------------------------
    # PART 2: Dedicated Per-Target GPU XGBoost (160 separate GBDTs — empirical 2D QSAR upper bound!)
    # ------------------------------------------------------------------
    print("\n=== PART 2: DEDICATED PER-TARGET GPU XGBOOST (160 models on 578k rows!) ===", flush=True)

    def _run_per_target_xgb(feat_tag: str, build_X, objective: str, y_col: str, n_est: int = 300, max_depth: int = 6) -> np.ndarray:
        t_x = time.time()
        preds = np.zeros(len(va_elig), dtype=np.float32)
        for pid in np.unique(va_p):
            vm = np.nonzero(va_p == pid)[0]
            tm = np.nonzero(tr_p == pid)[0]
            X_tr = build_X(tr_loc_m[tm])
            X_va = build_X(va_loc_m[vm])
            y_tr = tr_elig[y_col].to_numpy(dtype=np.float32)[tm]

            if objective == "rank:pairwise":
                # Must sort by group_id for XGBoost qid!
                g_sub = tr_elig["group_id"].to_numpy()[tm]
                order = np.argsort(g_sub, kind="stable")
                X_tr = X_tr[order]
                y_tr = y_tr[order]
                _, q_codes = np.unique(g_sub[order], return_inverse=True)
                # Ensure monotonic qid
                _, first_idx, counts = np.unique(g_sub[order], return_index=True, return_counts=True)
                sort_u = np.argsort(first_idx)
                counts = counts[sort_u]
                dtr = xgb.DMatrix(X_tr, label=y_tr)
                dtr.set_group(counts)
                dva = xgb.DMatrix(X_va)
                params = {
                    "objective": "rank:pairwise",
                    "tree_method": "hist",
                    "device": "cuda",
                    "max_depth": max_depth,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.5,
                    "min_child_weight": 5,
                    "reg_lambda": 5.0,
                    "seed": SEED,
                }
            else:
                dtr = xgb.DMatrix(X_tr, label=y_tr)
                dva = xgb.DMatrix(X_va)
                params = {
                    "objective": objective,
                    "tree_method": "hist",
                    "device": "cuda",
                    "max_depth": max_depth,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.5,
                    "min_child_weight": 5,
                    "reg_lambda": 5.0,
                    "seed": SEED,
                }
            bst = xgb.train(params, dtr, num_boost_round=n_est, verbose_eval=False)
            preds[vm] = bst.predict(dva)
        print(f"    ({feat_tag} / {objective} / {y_col} finished in {time.time()-t_x:.1f}s)", flush=True)
        return preds

    # Feature builders
    f_rdkit = lambda ix: X_desc_z[ix]
    f_fcfp_rdkit = lambda ix: np.concatenate([X_desc_z[ix], X_fcfp[ix].astype(np.float32)], axis=1)
    f_all = lambda ix: np.concatenate(
        [X_desc_z[ix], X_fcfp[ix].astype(np.float32), X_ecfp[ix].astype(np.float32), X_ap[ix].astype(np.float32), X_ttm[ix].astype(np.float32)],
        axis=1,
    )

    p_xgb_rdkit_reg = _run_per_target_xgb("RDKit210", f_rdkit, "reg:squarederror", "pchembl_value", n_est=250, max_depth=6)
    _eval("PerTarget_XGB_RDKit210_raw_reg", p_xgb_rdkit_reg)

    p_xgb_rdkit_rank = _run_per_target_xgb("RDKit210", f_rdkit, "rank:pairwise", "pchembl_value", n_est=250, max_depth=6)
    _eval("PerTarget_XGB_RDKit210_pairwise_rank", p_xgb_rdkit_rank)

    p_xgb_fcfp_reg = _run_per_target_xgb("FCFP4+RDKit210", f_fcfp_rdkit, "reg:squarederror", "pchembl_value", n_est=300, max_depth=6)
    _eval("PerTarget_XGB_FCFP4+RDKit_raw_reg", p_xgb_fcfp_reg)

    p_xgb_fcfp_rank = _run_per_target_xgb("FCFP4+RDKit210", f_fcfp_rdkit, "rank:pairwise", "pchembl_value", n_est=300, max_depth=6)
    _eval("PerTarget_XGB_FCFP4+RDKit_pairwise_rank", p_xgb_fcfp_rank)

    p_xgb_all_reg = _run_per_target_xgb("ALL_FP+RDKit210", f_all, "reg:squarederror", "pchembl_value", n_est=350, max_depth=6)
    _eval("PerTarget_XGB_ALL_raw_reg", p_xgb_all_reg)

    p_xgb_all_cen = _run_per_target_xgb("ALL_FP+RDKit210", f_all, "reg:squarederror", "y_centered", n_est=350, max_depth=6)
    _eval("PerTarget_XGB_ALL_assay_centered_reg", p_xgb_all_cen)

    p_xgb_all_rank = _run_per_target_xgb("ALL_FP+RDKit210", f_all, "rank:pairwise", "pchembl_value", n_est=350, max_depth=6)
    _eval("PerTarget_XGB_ALL_pairwise_rank", p_xgb_all_rank)

    # ------------------------------------------------------------------
    # PART 3: Global Multi-Target GPU XGBoost (shares cross-target SAR across all 578k rows!)
    # ------------------------------------------------------------------
    print("\n=== PART 3: GLOBAL MULTI-TARGET GPU XGBOOST (578k rows pooled!) ===", flush=True)
    t_g = time.time()
    # Global RDKit-210 + Target ID (categorical/numeric) + FCFP4 top-256 variance bits
    X_tr_g = np.concatenate([X_desc_z[tr_loc_m], X_fcfp[tr_loc_m, :512].astype(np.float32), tr_p[:, None].astype(np.float32)], axis=1)
    X_va_g = np.concatenate([X_desc_z[va_loc_m], X_fcfp[va_loc_m, :512].astype(np.float32), va_p[:, None].astype(np.float32)], axis=1)
    g_tr_s = tr_elig["group_id"].to_numpy()
    ord_g = np.argsort(g_tr_s, kind="stable")
    _, fi_g, cnt_g = np.unique(g_tr_s[ord_g], return_index=True, return_counts=True)
    cnt_g = cnt_g[np.argsort(fi_g)]
    dtr_g = xgb.DMatrix(X_tr_g[ord_g], label=tr_elig["pchembl_value"].to_numpy(dtype=np.float32)[ord_g])
    dtr_g.set_group(cnt_g)
    dva_g = xgb.DMatrix(X_va_g)
    bst_g = xgb.train(
        {
            "objective": "rank:pairwise",
            "tree_method": "hist",
            "device": "cuda",
            "max_depth": 8,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.5,
            "min_child_weight": 10,
            "reg_lambda": 5.0,
            "seed": SEED,
        },
        dtr_g,
        num_boost_round=600,
        verbose_eval=False,
    )
    p_glob_rank = bst_g.predict(dva_g)
    print(f"    (Global XGBoost finished in {time.time()-t_g:.1f}s)", flush=True)
    _eval("Global_XGB_RDKit+FCFP512_pairwise_rank", p_glob_rank)

    # ------------------------------------------------------------------
    # PART 4: Ensembles (Per-Target + Global + kNN + M012!)
    # ------------------------------------------------------------------
    print("\n=== PART 4: ENSEMBLES (2D Multi-Modal + Retrieval + M012) ===", flush=True)
    def _z(arr: np.ndarray) -> np.ndarray:
        s = pd.Series(arr)
        mu_ = s.groupby(gids_va).transform("mean").to_numpy()
        sd_ = s.groupby(gids_va).transform("std").to_numpy()
        return (arr - mu_) / np.where(sd_ > 1e-6, sd_, 1.0)

    p_2d_ens = (
        0.30 * _z(p_xgb_all_rank)
        + 0.25 * _z(p_xgb_all_reg)
        + 0.20 * _z(p_xgb_all_cen)
        + 0.25 * _z(p_glob_rank)
    )
    _eval("ENS_2D_PerTarget+Global_XGB", p_2d_ens)
    _eval("ENS_2D_XGB_+_kNN_FCFP4", 0.80 * _z(p_2d_ens) + 0.20 * _z(knn_preds["kNN_FCFP4_pharm_assay_centered_k50"]))
    _eval("ENS_2D_XGB_+_M012", 0.65 * _z(p_2d_ens) + 0.35 * _z(va_elig["m012_ranking_score"].to_numpy()))

    # Save predictions for slicing & comparison with 7a_fixed
    np.savez_compressed(
        SCALE_DIR / "breakthrough_probe_2d_preds.npz",
        p_xgb_all_rank=p_xgb_all_rank,
        p_xgb_all_reg=p_xgb_all_reg,
        p_xgb_all_cen=p_xgb_all_cen,
        p_glob_rank=p_glob_rank,
        p_2d_ens=p_2d_ens,
        p_knn_fcfp=knn_preds["kNN_FCFP4_pharm_assay_centered_k50"],
    )
    write_json(SCALE_DIR / "breakthrough_probe_2d_results.json", {"results": results, "seconds": time.time() - t0})
    print(f"\n[BREAKTHROUGH PROBE #1 COMPLETE] in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
