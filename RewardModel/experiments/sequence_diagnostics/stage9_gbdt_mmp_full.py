"""Stage 9B Full 1.68M Split B: Pure-7-View Global + Per-Target GBDTs & Global + Per-Target Antisymmetric Pairwise MMP!

Strictly Zero-Leakage:
  - 100% fit on `train_full` (`1,683,487` rows, `72,201` eligible assays, `7,873` proteins, `274,667` scaffolds).
  - Asserts 0 Bemis-Murcko scaffold overlap across `train_full`, `val_full`, and `test_full`.
  - Clean fallback from per-target models to global ESM2+ChemPlus models on sparse targets (< 30 rows / < 250 pairs).
  - Evaluates cleanly on `val_full` (3,969 assays), `val_sub_1084` (1,084 assays), and 100% UNTOUCHED `test_full` (3,972 assays).
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD

from common import OUT_ROOT, SEED, write_json
from stage8_prep import assert_stage8_gpu_free
from stage9_esm_and_gp_full import FULL_DIR, STAGE9_DIR, _eval_split, _z_by_group


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    t0 = time.time()

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet")
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet")
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet")
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SCAFFOLD LEAK!"
    print(f"[Stage9 GBDT+MMP] Zero-Leakage Verified! Loading 7-view 1.0M-mol chemistry + ESM2-7873...", flush=True)

    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy").astype(np.float32)
    cplus = np.load(STAGE9_DIR / "chem_plus_z.npy").astype(np.float32)
    fcfp4 = np.load(STAGE9_DIR / "fcfp4.npy", mmap_mode="r")
    fcfp6 = np.load(STAGE9_DIR / "fcfp6.npy", mmap_mode="r")
    ecfp4 = np.load(STAGE9_DIR / "ecfp4.npy", mmap_mode="r")
    atm = np.load(STAGE9_DIR / "ap_tt_maccs.npy", mmap_mode="r")
    rdkp = np.load(STAGE9_DIR / "rdkpath.npy", mmap_mode="r")
    gobbi = np.load(STAGE9_DIR / "gobbi2d.npy", mmap_mode="r")

    prot_esm = np.load(STAGE9_DIR / "prot_mean_esm150.npy").astype(np.float32)
    prot_esm = prot_esm / np.maximum(np.linalg.norm(prot_esm, axis=1, keepdims=True), 1e-6)
    esm_svd = TruncatedSVD(n_components=64, random_state=SEED).fit_transform(prot_esm).astype(np.float32)

    # Fit 96-dim Pharmacophore (FCFP4+FCFP6+Gobbi2D) & 64-dim Substructure (ECFP4+AP+RDKPath) SVDs strictly on train_full!
    t_svd = time.time()
    rng = np.random.default_rng(SEED + 911)
    tr_mids_uniq = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    fit_mids = rng.choice(tr_mids_uniq, min(120_000, len(tr_mids_uniq)), replace=False)

    svd_ph = TruncatedSVD(n_components=96, random_state=SEED).fit(
        np.log1p(np.concatenate([fcfp4[fit_mids], fcfp6[fit_mids], gobbi[fit_mids]], axis=1).astype(np.float32))
    )
    svd_sb = TruncatedSVD(n_components=64, random_state=SEED).fit(
        np.log1p(np.concatenate([ecfp4[fit_mids], atm[fit_mids, :512], rdkp[fit_mids]], axis=1).astype(np.float32))
    )

    n_mol = len(rdkit)
    mol_ph96 = np.zeros((n_mol, 96), dtype=np.float32)
    mol_sb64 = np.zeros((n_mol, 64), dtype=np.float32)
    for s0 in range(0, n_mol, 50_000):
        s1 = min(s0 + 50_000, n_mol)
        mol_ph96[s0:s1] = svd_ph.transform(np.log1p(np.concatenate([fcfp4[s0:s1], fcfp6[s0:s1], gobbi[s0:s1]], axis=1).astype(np.float32)))
        mol_sb64[s0:s1] = svd_sb.transform(np.log1p(np.concatenate([ecfp4[s0:s1], atm[s0:s1, :512], rdkp[s0:s1]], axis=1).astype(np.float32)))
    print(f"[Stage9 SVD 96+64] Fit strictly on train_full & transformed 1.0M mols in {time.time() - t_svd:.1f}s", flush=True)

    # Labels strictly inside train_full
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig = tr_df[elig_m].copy().reset_index(drop=True)
    tr_elig["y_ac"] = tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")
    y_ns = np.zeros(len(tr_elig), dtype=np.float32)
    yv_el = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    for idx in pd.Series(tr_elig["group_id"].to_numpy()).groupby(tr_elig["group_id"].to_numpy(), sort=False).indices.values():
        if len(idx) >= 3:
            r = rankdata(yv_el[idx])
            y_ns[idx] = ndtri(np.clip((r - 0.5) / len(idx), 1e-4, 1.0 - 1e-4)).astype(np.float32)
    tr_elig["y_ns"] = y_ns

    va_m = va_df["mol_index"].to_numpy(dtype=np.int64)
    va_p = va_df["prot_index"].to_numpy(dtype=np.int64)
    te_m = te_df["mol_index"].to_numpy(dtype=np.int64)
    te_p = te_df["prot_index"].to_numpy(dtype=np.int64)
    sub_m = va_df["in_val_sub_1084"].to_numpy(dtype=bool)
    va_sub_df = va_df[sub_m].reset_index(drop=True)

    preds_va: Dict[str, np.ndarray] = {}
    preds_te: Dict[str, np.ndarray] = {}
    res: Dict[str, Dict] = {}

    def _report(name: str, sv: np.ndarray, st: np.ndarray) -> None:
        mv = _eval_split(va_df, sv)
        ms = _eval_split(va_sub_df, sv[sub_m])
        mt = _eval_split(te_df, st)
        res[name] = {"val_full_3969": mv, "val_sub_1084": ms, "test_full_3972": mt}
        print(
            f"  [{name:17s}] VAL_FULL: rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} wAUC={mv['within_assay_auc']:.4f} | "
            f"VAL_SUB: rho={ms['macro_spearman']:.4f} w={ms['weighted_spearman']:.4f} | "
            f"TEST_FULL: rho={mt['macro_spearman']:.4f} w={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}",
            flush=True,
        )

    # =========================================================================
    # PART 1: Global Full-1.68M ESM2-SVD64 + 7-View Dense GBDTs (covers ALL 7,873 targets!)
    # =========================================================================
    t1 = time.time()
    print("\n[Part 1/4] Training Global Full-1.68M ESM2-SVD64 + 7-View GBDTs...", flush=True)

    def build_X_glob(mids: np.ndarray, pids: np.ndarray) -> np.ndarray:
        return np.concatenate([rdkit[mids], cplus[mids], mol_ph96[mids], mol_sb64[mids], esm_svd[pids]], axis=1)  # 676 dims

    X_va_g = build_X_glob(va_m, va_p)
    X_te_g = build_X_glob(te_m, te_p)
    dva_g = xgb.DMatrix(X_va_g)
    dte_g = xgb.DMatrix(X_te_g)

    el_m = tr_elig["mol_index"].to_numpy(dtype=np.int64)
    el_p = tr_elig["prot_index"].to_numpy(dtype=np.int64)
    el_y = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    el_g = tr_elig["group_id"].to_numpy()

    X_tr_el = build_X_glob(el_m, el_p)
    ord_e = np.argsort(el_g, kind="stable")
    _, fi_e, cnt_e = np.unique(el_g[ord_e], return_index=True, return_counts=True)
    dtr_rk = xgb.DMatrix(X_tr_el[ord_e], label=el_y[ord_e])
    dtr_rk.set_group(cnt_e[np.argsort(fi_e)])
    bst_grk = xgb.train(
        {"objective": "rank:pairwise", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.50, "min_child_weight": 15, "reg_lambda": 10.0, "seed": SEED},
        dtr_rk, num_boost_round=1000, verbose_eval=False,
    )
    preds_va["g9_glob_rnk"] = bst_grk.predict(dva_g)
    preds_te["g9_glob_rnk"] = bst_grk.predict(dte_g)
    del dtr_rk, bst_grk

    dtr_gac = xgb.DMatrix(X_tr_el, label=tr_elig["y_ac"].to_numpy(dtype=np.float32))
    bst_gac = xgb.train(
        {"objective": "reg:squarederror", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.50, "min_child_weight": 15, "reg_lambda": 10.0, "seed": SEED + 1},
        dtr_gac, num_boost_round=1000, verbose_eval=False,
    )
    preds_va["g9_glob_ac"] = bst_gac.predict(dva_g)
    preds_te["g9_glob_ac"] = bst_gac.predict(dte_g)
    del dtr_gac, bst_gac

    dtr_gns = xgb.DMatrix(X_tr_el, label=tr_elig["y_ns"].to_numpy(dtype=np.float32))
    bst_gns = xgb.train(
        {"objective": "reg:squarederror", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.50, "min_child_weight": 15, "reg_lambda": 10.0, "seed": SEED + 2},
        dtr_gns, num_boost_round=1000, verbose_eval=False,
    )
    preds_va["g9_glob_ns"] = bst_gns.predict(dva_g)
    preds_te["g9_glob_ns"] = bst_gns.predict(dte_g)
    del X_tr_el, dtr_gns, bst_gns

    X_tr_all = build_X_glob(tr_df["mol_index"].to_numpy(dtype=np.int64), tr_df["prot_index"].to_numpy(dtype=np.int64))
    dtr_gb = xgb.DMatrix(X_tr_all, label=tr_df["binary_label"].to_numpy(dtype=np.float32))
    bst_gb = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.50, "min_child_weight": 15, "reg_lambda": 10.0, "seed": SEED + 3},
        dtr_gb, num_boost_round=1000, verbose_eval=False,
    )
    preds_va["g9_glob_bin"] = bst_gb.predict(dva_g, output_margin=True)
    preds_te["g9_glob_bin"] = bst_gb.predict(dte_g, output_margin=True)
    del X_tr_all, dtr_gb, bst_gb, X_va_g, X_te_g, dva_g, dte_g
    print(f"  [Part 1 Global 1.68M] done in {time.time() - t1:.1f}s", flush=True)
    for k in ("g9_glob_rnk", "g9_glob_ac", "g9_glob_ns", "g9_glob_bin"):
        _report(k, preds_va[k], preds_te[k])

    # =========================================================================
    # PART 2: Global Full-1.68M Antisymmetric Pairwise MMP Difference GBDT (3.0M pairs across 72k assays!)
    # =========================================================================
    t2 = time.time()
    print("\n[Part 2/4] Training Global Full-1.68M Antisymmetric Pairwise MMP GBDT (3.0M pairs, depth=9)...", flush=True)
    u_ph = mol_ph96 / np.maximum(np.linalg.norm(mol_ph96, axis=1, keepdims=True), 1e-6)
    u_sb = mol_sb64 / np.maximum(np.linalg.norm(mol_sb64, axis=1, keepdims=True), 1e-6)
    u_rk = rdkit / np.maximum(np.linalg.norm(rdkit, axis=1, keepdims=True), 1e-6)
    u_cp = cplus / np.maximum(np.linalg.norm(cplus, axis=1, keepdims=True), 1e-6)
    top32_rdk = np.argsort(-rdkit[tr_mids_uniq].std(axis=0))[:32]

    def build_pair_glob(mi: np.ndarray, mj: np.ndarray, pids: np.ndarray) -> np.ndarray:
        s_ph = (u_ph[mi] * u_ph[mj]).sum(axis=1, keepdims=True)
        s_sb = (u_sb[mi] * u_sb[mj]).sum(axis=1, keepdims=True)
        s_rk = (u_rk[mi] * u_rk[mj]).sum(axis=1, keepdims=True)
        s_cp = (u_cp[mi] * u_cp[mj]).sum(axis=1, keepdims=True)
        d_l1 = np.abs(rdkit[mi] - rdkit[mj]).mean(axis=1, keepdims=True)
        d_l2 = np.linalg.norm(rdkit[mi] - rdkit[mj], axis=1, keepdims=True) / np.sqrt(210.0)
        return np.concatenate([
            rdkit[mi] - rdkit[mj],                    # 210
            cplus[mi] - cplus[mj],                    # 242
            mol_ph96[mi] - mol_ph96[mj],              # 96
            mol_sb64[mi] - mol_sb64[mj],              # 64
            0.5 * (rdkit[mi][:, top32_rdk] + rdkit[mj][:, top32_rdk]),  # 32
            s_ph, s_sb, s_rk, s_cp, d_l1, d_l2,       # 6
            esm_svd[pids],                            # 64
        ], axis=1).astype(np.float32)  # 714 dims!

    pi_l, pj_l, dy_l = [], [], []
    for _, idx in pd.Series(el_g).groupby(el_g, sort=False).indices.items():
        mg = len(idx)
        if mg < 2:
            continue
        ys = el_y[idx]
        if mg <= 18:
            ii, jj = np.meshgrid(np.arange(mg), np.arange(mg), indexing="ij")
            m_ = (ii != jj) & (np.abs(ys[ii] - ys[jj]) >= 0.25)
            ai, aj = idx[ii[m_]], idx[jj[m_]]
        else:
            nt = min(240, mg * 10)
            ri, rj = rng.integers(0, mg, size=nt), rng.integers(0, mg, size=nt)
            ok = (ri != rj) & (np.abs(ys[ri] - ys[rj]) >= 0.25)
            ai, aj = idx[ri[ok]], idx[rj[ok]]
        if len(ai) > 100:
            tk = rng.choice(len(ai), 100, replace=False)
            ai, aj = ai[tk], aj[tk]
        if len(ai) > 0:
            pi_l.append(ai); pj_l.append(aj); dy_l.append(el_y[ai] - el_y[aj])

    pair_i, pair_j, pair_dy = np.concatenate(pi_l), np.concatenate(pj_l), np.concatenate(dy_l).astype(np.float32)
    if len(pair_i) > 3_000_000:
        tk = rng.choice(len(pair_i), 3_000_000, replace=False)
        pair_i, pair_j, pair_dy = pair_i[tk], pair_j[tk], pair_dy[tk]
    print(f"  [Global MMP 1.68M] Sampled {len(pair_i):,} pairs across 72,201 train_full assays", flush=True)

    X_pg = build_pair_glob(el_m[pair_i], el_m[pair_j], el_p[pair_i])
    w_pg = np.clip(np.abs(pair_dy), 0.25, 2.5).astype(np.float32)
    dtr_pb = xgb.DMatrix(X_pg, label=(pair_dy > 0).astype(np.float32), weight=w_pg)
    bst_mpb = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.45, "min_child_weight": 20, "reg_lambda": 12.0, "seed": SEED + 21},
        dtr_pb, num_boost_round=1100, verbose_eval=False,
    )
    del dtr_pb
    dtr_pr = xgb.DMatrix(X_pg, label=np.clip(pair_dy, -4.0, 4.0))
    bst_mpr = xgb.train(
        {"objective": "reg:pseudohubererror", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.45, "min_child_weight": 20, "reg_lambda": 12.0, "seed": SEED + 22},
        dtr_pr, num_boost_round=1100, verbose_eval=False,
    )
    del X_pg, dtr_pr

    def _hodge_eval_glob(df: pd.DataFrame, max_anc: int = 48) -> Tuple[np.ndarray, np.ndarray]:
        n = len(df)
        mids, pids, gids = df["mol_index"].to_numpy(np.int64), df["prot_index"].to_numpy(np.int64), df["group_id"].to_numpy()
        rng_e = np.random.default_rng(SEED + 999)
        qi_l, qj_l = [], []
        for _, idx in pd.Series(gids).groupby(gids, sort=False).indices.items():
            mg = len(idx)
            if mg < 2:
                continue
            anc = idx if mg <= max_anc else idx[rng_e.choice(mg, max_anc, replace=False)]
            ii, jj = np.repeat(idx, len(anc)), np.tile(anc, mg)
            kp = ii != jj
            qi_l.append(ii[kp]); qj_l.append(jj[kp])
        qi, qj = np.concatenate(qi_l), np.concatenate(qj_l)
        pb, pr, sw = np.zeros(len(qi), np.float32), np.zeros(len(qi), np.float32), np.zeros(len(qi), np.float32)
        bs = 150_000
        for s0 in range(0, len(qi), bs):
            s1 = min(s0 + bs, len(qi))
            a, b = qi[s0:s1], qj[s0:s1]
            dab = xgb.DMatrix(build_pair_glob(mids[a], mids[b], pids[a]))
            dba = xgb.DMatrix(build_pair_glob(mids[b], mids[a], pids[a]))
            pb[s0:s1] = 0.5 * (bst_mpb.predict(dab, output_margin=True) - bst_mpb.predict(dba, output_margin=True))
            pr[s0:s1] = 0.5 * (bst_mpr.predict(dab) - bst_mpr.predict(dba))
            sw[s0:s1] = 0.35 + np.clip((u_ph[mids[a]] * u_ph[mids[b]]).sum(axis=1), 0.0, 1.0)
        wsum = np.maximum(np.bincount(qi, weights=sw, minlength=n).astype(np.float32), 1e-6)
        return (np.bincount(qi, weights=pb * sw, minlength=n) / wsum).astype(np.float32), (np.bincount(qi, weights=pr * sw, minlength=n) / wsum).astype(np.float32)

    preds_va["g9_mmp_glob_bin"], preds_va["g9_mmp_glob_reg"] = _hodge_eval_glob(va_df)
    preds_te["g9_mmp_glob_bin"], preds_te["g9_mmp_glob_reg"] = _hodge_eval_glob(te_df)
    del bst_mpb, bst_mpr
    print(f"  [Part 2 Global MMP 1.68M] done in {time.time() - t2:.1f}s", flush=True)
    _report("g9_mmp_glob_bin", preds_va["g9_mmp_glob_bin"], preds_te["g9_mmp_glob_bin"])
    _report("g9_mmp_glob_reg", preds_va["g9_mmp_glob_reg"], preds_te["g9_mmp_glob_reg"])

    # =========================================================================
    # PART 3: Pure-7-View Per-Target GBDTs (clean fallback to Global on sparse targets!)
    # =========================================================================
    t3 = time.time()
    eval_pids = sorted(set(va_p.tolist()) | set(te_p.tolist()))
    print(f"\n[Part 3/4] Training Pure-7-View Per-Target GBDTs across {len(eval_pids):,} eval targets...", flush=True)

    tr_all_by_p = {int(p): idx for p, idx in pd.Series(tr_df["prot_index"].to_numpy(np.int64)).groupby(tr_df["prot_index"].to_numpy(np.int64), sort=False).indices.items()}
    tr_el_by_p = {int(p): idx for p, idx in pd.Series(el_p).groupby(el_p, sort=False).indices.items()}
    va_by_p = {int(p): idx for p, idx in pd.Series(va_p).groupby(va_p, sort=False).indices.items()}
    te_by_p = {int(p): idx for p, idx in pd.Series(te_p).groupby(te_p, sort=False).indices.items()}

    def build_X_pt7(mids: np.ndarray) -> np.ndarray:
        # Crisp sparse pharmacophore/substructure bits + RDKit-210 + MQN/BCUT2D (zero dense SVD overfitting!)
        return np.concatenate([
            rdkit[mids],
            cplus[mids, 192:],  # 50 MQN + BCUT2D
            fcfp4[mids].astype(np.float32),
            fcfp6[mids].astype(np.float32),
            ecfp4[mids].astype(np.float32),
            atm[mids].astype(np.float32),
            gobbi[mids, :512].astype(np.float32),
        ], axis=1)

    tr_m_all = tr_df["mol_index"].to_numpy(np.int64)
    tr_y_all = tr_df["pchembl_value"].to_numpy(np.float32)
    tr_yb_all = tr_df["binary_label"].to_numpy(np.float32)
    el_yac = tr_elig["y_ac"].to_numpy(np.float32)
    el_yns = tr_elig["y_ns"].to_numpy(np.float32)

    # Initialize per-target outputs with global fallback so sparse targets (< 30 train rows) have strong predictions!
    preds_va["g9_pt_reg"] = preds_va["g9_glob_rnk"].copy(); preds_te["g9_pt_reg"] = preds_te["g9_glob_rnk"].copy()
    preds_va["g9_pt_ac"] = preds_va["g9_glob_ac"].copy(); preds_te["g9_pt_ac"] = preds_te["g9_glob_ac"].copy()
    preds_va["g9_pt_ns"] = preds_va["g9_glob_ns"].copy(); preds_te["g9_pt_ns"] = preds_te["g9_glob_ns"].copy()
    preds_va["g9_pt_rnk"] = preds_va["g9_glob_rnk"].copy(); preds_te["g9_pt_rnk"] = preds_te["g9_glob_rnk"].copy()
    preds_va["g9_pt_bin"] = preds_va["g9_glob_bin"].copy(); preds_te["g9_pt_bin"] = preds_te["g9_glob_bin"].copy()

    n_fit_pt = 0
    for ti, pid in enumerate(eval_pids):
        ix_a = tr_all_by_p.get(pid, np.empty(0, np.int64))
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        if len(ix_a) < 30:
            continue
        n_fit_pt += 1
        dva = xgb.DMatrix(build_X_pt7(va_m[vm])) if len(vm) > 0 else None
        dte = xgb.DMatrix(build_X_pt7(te_m[tm])) if len(tm) > 0 else None

        # Reg + Bin on all target rows
        Xa = build_X_pt7(tr_m_all[ix_a])
        n_est = 320 if len(ix_a) >= 200 else 180
        md = 6 if len(ix_a) >= 150 else 5
        base_p = {"tree_method": "hist", "device": "cuda", "max_depth": md, "learning_rate": 0.045,
                  "subsample": 0.8, "colsample_bytree": 0.35, "min_child_weight": 6, "reg_lambda": 8.0, "seed": SEED + pid}

        bst_r = xgb.train(dict(base_p, objective="reg:squarederror"), xgb.DMatrix(Xa, label=tr_y_all[ix_a]), num_boost_round=n_est, verbose_eval=False)
        if dva is not None: preds_va["g9_pt_reg"][vm] = bst_r.predict(dva)
        if dte is not None: preds_te["g9_pt_reg"][tm] = bst_r.predict(dte)

        yb_t = tr_yb_all[ix_a]
        if yb_t.min() != yb_t.max():
            bst_b = xgb.train(dict(base_p, objective="binary:logistic"), xgb.DMatrix(Xa, label=yb_t), num_boost_round=n_est, verbose_eval=False)
            if dva is not None: preds_va["g9_pt_bin"][vm] = bst_b.predict(dva, output_margin=True)
            if dte is not None: preds_te["g9_pt_bin"][tm] = bst_b.predict(dte, output_margin=True)

        # Assay-centered + normal-score + pairwise rank on eligible rows
        ix_e = tr_el_by_p.get(pid, np.empty(0, np.int64))
        if len(ix_e) >= 30:
            Xe = build_X_pt7(el_m[ix_e])
            bst_ac = xgb.train(dict(base_p, objective="reg:squarederror"), xgb.DMatrix(Xe, label=el_yac[ix_e]), num_boost_round=n_est, verbose_eval=False)
            bst_ns = xgb.train(dict(base_p, objective="reg:squarederror"), xgb.DMatrix(Xe, label=el_yns[ix_e]), num_boost_round=n_est, verbose_eval=False)
            if dva is not None:
                preds_va["g9_pt_ac"][vm] = bst_ac.predict(dva)
                preds_va["g9_pt_ns"][vm] = bst_ns.predict(dva)
            if dte is not None:
                preds_te["g9_pt_ac"][tm] = bst_ac.predict(dte)
                preds_te["g9_pt_ns"][tm] = bst_ns.predict(dte)

            gs = el_g[ix_e]
            ord_ = np.argsort(gs, kind="stable")
            _, fi, cnt = np.unique(gs[ord_], return_index=True, return_counts=True)
            drk = xgb.DMatrix(Xe[ord_], label=el_y[ix_e][ord_]); drk.set_group(cnt[np.argsort(fi)])
            bst_rk = xgb.train(dict(base_p, objective="rank:pairwise"), drk, num_boost_round=n_est, verbose_eval=False)
            if dva is not None: preds_va["g9_pt_rnk"][vm] = bst_rk.predict(dva)
            if dte is not None: preds_te["g9_pt_rnk"][tm] = bst_rk.predict(dte)

        if (ti + 1) % 250 == 0 or (ti + 1) == len(eval_pids):
            print(f"  [PT-7View] {ti + 1}/{len(eval_pids)} eval targets ({n_fit_pt} fitted) ({time.time() - t3:.1f}s)", flush=True)

    for k in ("g9_pt_reg", "g9_pt_ac", "g9_pt_ns", "g9_pt_rnk", "g9_pt_bin"):
        _report(k, preds_va[k], preds_te[k])

    # =========================================================================
    # PART 4: Per-Target Bespoke Antisymmetric Pairwise MMP Difference GBDTs!
    # =========================================================================
    t4 = time.time()
    print("\n[Part 4/4] Training Per-Target Bespoke Antisymmetric Pairwise MMP Difference GBDTs...", flush=True)
    preds_va["g9_mmp_pt_bin"] = preds_va["g9_mmp_glob_bin"].copy()
    preds_va["g9_mmp_pt_reg"] = preds_va["g9_mmp_glob_reg"].copy()
    preds_te["g9_mmp_pt_bin"] = preds_te["g9_mmp_glob_bin"].copy()
    preds_te["g9_mmp_pt_reg"] = preds_te["g9_mmp_glob_reg"].copy()

    def build_pair_pt(mi: np.ndarray, mj: np.ndarray) -> np.ndarray:
        s_ph = (u_ph[mi] * u_ph[mj]).sum(axis=1, keepdims=True)
        s_sb = (u_sb[mi] * u_sb[mj]).sum(axis=1, keepdims=True)
        s_rk = (u_rk[mi] * u_rk[mj]).sum(axis=1, keepdims=True)
        d_l1 = np.abs(rdkit[mi] - rdkit[mj]).mean(axis=1, keepdims=True)
        return np.concatenate([
            rdkit[mi] - rdkit[mj],
            cplus[mi, 192:] - cplus[mj, 192:],
            mol_ph96[mi] - mol_ph96[mj],
            mol_sb64[mi] - mol_sb64[mj],
            0.5 * (rdkit[mi][:, top32_rdk[:24]] + rdkit[mj][:, top32_rdk[:24]]),
            s_ph, s_sb, s_rk, d_l1,
        ], axis=1).astype(np.float32)

    assays_by_p: Dict[int, List[np.ndarray]] = {}
    for _, idx in pd.Series(el_g).groupby(el_g, sort=False).indices.items():
        if len(idx) >= 2:
            p0 = int(el_p[idx[0]])
            assays_by_p.setdefault(p0, []).append(idx)

    def _eval_pt_hodge(df: pd.DataFrame, loc: np.ndarray, pid: int, bst_b, bst_r, out_b: np.ndarray, out_r: np.ndarray) -> None:
        if len(loc) == 0:
            return
        mids = df["mol_index"].to_numpy(np.int64)
        gids = df["group_id"].to_numpy()[loc]
        rng_e = np.random.default_rng(SEED + 5000 + pid)
        qi_l, qj_l = [], []
        for _, sub_ix in pd.Series(gids).groupby(gids, sort=False).indices.items():
            idx = loc[sub_ix]
            mg = len(idx)
            if mg < 2:
                continue
            anc = idx if mg <= 44 else idx[rng_e.choice(mg, 44, replace=False)]
            ii, jj = np.repeat(idx, len(anc)), np.tile(anc, mg)
            kp = ii != jj
            qi_l.append(ii[kp]); qj_l.append(jj[kp])
        if not qi_l:
            return
        qi, qj = np.concatenate(qi_l), np.concatenate(qj_l)
        dab = xgb.DMatrix(build_pair_pt(mids[qi], mids[qj]))
        dba = xgb.DMatrix(build_pair_pt(mids[qj], mids[qi]))
        pb = 0.5 * (bst_b.predict(dab, output_margin=True) - bst_b.predict(dba, output_margin=True))
        pr = 0.5 * (bst_r.predict(dab) - bst_r.predict(dba))
        sw = 0.35 + np.clip((u_ph[mids[qi]] * u_ph[mids[qj]]).sum(axis=1), 0.0, 1.0)
        loc_map = {int(r): k for k, r in enumerate(loc)}
        qil = np.array([loc_map[int(r)] for r in qi], dtype=np.int64)
        wsum = np.maximum(np.bincount(qil, weights=sw, minlength=len(loc)).astype(np.float32), 1e-6)
        out_b[loc] = (np.bincount(qil, weights=pb * sw, minlength=len(loc)) / wsum).astype(np.float32)
        out_r[loc] = (np.bincount(qil, weights=pr * sw, minlength=len(loc)) / wsum).astype(np.float32)

    n_mmp_pt = 0
    for ti, pid in enumerate(eval_pids):
        as_l = assays_by_p.get(pid, [])
        if not as_l:
            continue
        pi_p, pj_p, dy_p = [], [], []
        for idx in as_l:
            mg = len(idx)
            ys = el_y[idx]
            if mg <= 18:
                ii, jj = np.meshgrid(np.arange(mg), np.arange(mg), indexing="ij")
                m_ = (ii != jj) & (np.abs(ys[ii] - ys[jj]) >= 0.25)
                ai, aj = idx[ii[m_]], idx[jj[m_]]
            else:
                nt = min(300, mg * 12)
                ri, rj = rng.integers(0, mg, size=nt), rng.integers(0, mg, size=nt)
                ok = (ri != rj) & (np.abs(ys[ri] - ys[rj]) >= 0.25)
                ai, aj = idx[ri[ok]], idx[rj[ok]]
            if len(ai) > 180:
                tk = rng.choice(len(ai), 180, replace=False)
                ai, aj = ai[tk], aj[tk]
            if len(ai) > 0:
                pi_p.append(ai); pj_p.append(aj); dy_p.append(el_y[ai] - el_y[aj])
        if not pi_p:
            continue
        pi_a, pj_a, dy_a = np.concatenate(pi_p), np.concatenate(pj_p), np.concatenate(dy_p).astype(np.float32)
        if len(pi_a) < 250:
            continue
        if len(pi_a) > 30_000:
            tk = rng.choice(len(pi_a), 30_000, replace=False)
            pi_a, pj_a, dy_a = pi_a[tk], pj_a[tk], dy_a[tk]
        n_mmp_pt += 1
        Xp = build_pair_pt(el_m[pi_a], el_m[pj_a])
        wp = np.clip(np.abs(dy_a), 0.25, 2.5).astype(np.float32)
        pb_cfg = {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_depth": 6,
                  "learning_rate": 0.045, "subsample": 0.8, "colsample_bytree": 0.45, "min_child_weight": 10, "reg_lambda": 12.0, "seed": SEED + pid}
        pr_cfg = dict(pb_cfg, objective="reg:pseudohubererror")
        n_est = 260 if len(pi_a) >= 2000 else 160
        bst_b = xgb.train(pb_cfg, xgb.DMatrix(Xp, label=(dy_a > 0).astype(np.float32), weight=wp), num_boost_round=n_est, verbose_eval=False)
        bst_r = xgb.train(pr_cfg, xgb.DMatrix(Xp, label=np.clip(dy_a, -4.0, 4.0)), num_boost_round=n_est, verbose_eval=False)
        _eval_pt_hodge(va_df, va_by_p.get(pid, np.empty(0, np.int64)), pid, bst_b, bst_r, preds_va["g9_mmp_pt_bin"], preds_va["g9_mmp_pt_reg"])
        _eval_pt_hodge(te_df, te_by_p.get(pid, np.empty(0, np.int64)), pid, bst_b, bst_r, preds_te["g9_mmp_pt_bin"], preds_te["g9_mmp_pt_reg"])
        if (ti + 1) % 250 == 0 or (ti + 1) == len(eval_pids):
            print(f"  [PT-MMP] {ti + 1}/{len(eval_pids)} eval targets ({n_mmp_pt} bespoke engines) ({time.time() - t4:.1f}s)", flush=True)

    _report("g9_mmp_pt_bin", preds_va["g9_mmp_pt_bin"], preds_te["g9_mmp_pt_bin"])
    _report("g9_mmp_pt_reg", preds_va["g9_mmp_pt_reg"], preds_te["g9_mmp_pt_reg"])

    # Save ALL val_full & UNTOUCHED test_full predictions!
    save_d = {}
    for k in preds_va:
        save_d[f"val_{k}"] = preds_va[k]
        save_d[f"test_{k}"] = preds_te[k]
    np.savez_compressed(STAGE9_DIR / "preds_stage9_gbdt_mmp_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_gbdt_mmp_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9B FULL 1.68M GBDT + PAIRWISE MMP COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
