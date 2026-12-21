"""Stage 9 Weapon 10: 14-View + 3D Bioisostere Cross-Set Out-of-Scaffold Anchored Directional Delta-QSAR (ADQ-v2)
+ Fixed Full-1.68M 14-View Anchor-Augmented Global Raw pChEMBL XGBoost (`g14_glob_raw_mse`, `g14_glob_raw_hub`)!

Strictly Zero-Leakage (0.0% Bemis-Murcko scaffold overlap asserted; LEAKS=0 asserted on all pairs; GPU 4 ONLY!):
  - Upgrades our #1 all-time single-model binary AUROC architecture (`adq_gbdt_raw`, 0.7870) from 10 views to ALL 14 views
    (Stage 9F MoLFormer-XL + Pretrained 1.1B MoLFormer-XL + 9F Chem7 + 361d 3D Bioisostere + SELFormer + 2D-GINE + 7-View 2D)!
  - Evaluates every val_full & test_full compound against its strictly out-of-scaffold K=20 support anchors weighted by
    14-View + 3D similarity -> huge leap for BOTH Global Binary AUROC (`gAUC`) and within-assay ranking!
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from common import SEED, write_json
from stage6_full1p68m import FULL_DIR
from stage8_prep import assert_stage8_gpu_free
from stage9_esm_and_gp_full import STAGE9_DIR, _eval_split
from stage9_weapon9_14v_glob_adq_mmp_full import _compute_loo_target_priors, _l2, compute_14v_anchor_summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    device = torch.device("cuda:0")
    t0 = time.time()

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet").reset_index(drop=True)
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet").reset_index(drop=True)
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet").reset_index(drop=True)
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SCAFFOLD LEAK!"
    print("[Weapon 10 ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    z_old = np.load(STAGE9_DIR / "mol_lm_svd_cache.npz")
    z_new = np.load(STAGE9_DIR / "mol_14v_svd_cache.npz")
    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy").astype(np.float32)
    prot_ctx = np.load(STAGE9_DIR / "prot_ctx160.npy").astype(np.float32)

    tr_mids_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    def _std(a: np.ndarray) -> np.ndarray:
        a = a.astype(np.float32)
        mu = a[tr_mids_u].mean(axis=0, keepdims=True)
        sd = np.maximum(a[tr_mids_u].std(axis=0, keepdims=True), 1e-5)
        return np.clip((a - mu) / sd, -8.0, 8.0).astype(np.float32)

    mol_9f = _std(z_new["mol_9f"])
    mol_pt = _std(z_new["mol_ptmf"])
    mol_c9 = _std(z_new["mol_c9f"])
    mol_3d = _std(z_new["mol_3d"])
    mol_sf = _std(z_old["mol_sf"][:, :48])
    mol_gn = _std(z_old["mol_gn"][:, :48])
    mol_ph = _std(z_old["mol_ph"][:, :48])
    top40_rdk = np.argsort(-rdkit[tr_mids_u].std(axis=0))[:40]
    top96_rdk = np.argsort(-rdkit[tr_mids_u].std(axis=0))[:96]
    del z_old, z_new
    gc.collect()

    u_9f, u_pt, u_c9, u_3d = _l2(mol_9f), _l2(mol_pt), _l2(mol_c9), _l2(mol_3d)
    u_sf, u_gn, u_ph = _l2(mol_sf), _l2(mol_gn), _l2(mol_ph)

    tr_m, tr_p = tr_df["mol_index"].to_numpy(np.int64), tr_df["prot_index"].to_numpy(np.int64)
    va_m, va_p = va_df["mol_index"].to_numpy(np.int64), va_df["prot_index"].to_numpy(np.int64)
    te_m, te_p = te_df["mol_index"].to_numpy(np.int64), te_df["prot_index"].to_numpy(np.int64)
    tr_y, tr_b = tr_df["pchembl_value"].to_numpy(np.float32), tr_df["binary_label"].to_numpy(np.float32)

    tr_sm, tr_mt = np.load(STAGE9_DIR / "s9_tr_sup_mol.npy"), np.load(STAGE9_DIR / "s9_tr_sup_meta.npy")
    va_sm, va_mt = np.load(STAGE9_DIR / "s9_va_sup_mol.npy"), np.load(STAGE9_DIR / "s9_va_sup_meta.npy")
    te_sm, te_mt = np.load(STAGE9_DIR / "s9_te_sup_mol.npy"), np.load(STAGE9_DIR / "s9_te_sup_meta.npy")

    out_va: Dict[str, np.ndarray] = {}
    out_te: Dict[str, np.ndarray] = {}

    # -----------------------------------------------------------------------
    # ENGINE 10B: Fixed Full-1.68M 14-View Anchor-Augmented Global Raw pChEMBL XGBoost (MSE + Zero-Centered Huber!)
    # -----------------------------------------------------------------------
    t_b = time.time()
    print("[Weapon 10B] Fitting Full-1.68M 14-View Anchor-Augmented Global Raw pChEMBL (MSE + Zero-Centered Huber)...", flush=True)
    u_esm = _l2(np.load(STAGE9_DIR / "prot_mean_esm150.npy") - np.load(STAGE9_DIR / "prot_mean_esm150.npy").mean(0, keepdims=True))
    u_sap = _l2(np.load(STAGE9_DIR / "prot_mean_saprot650.npy") - np.load(STAGE9_DIR / "prot_mean_saprot650.npy").mean(0, keepdims=True))
    u_t5 = _l2(np.load(STAGE9_DIR / "prot_mean_prott5.npy") - np.load(STAGE9_DIR / "prot_mean_prott5.npy").mean(0, keepdims=True))
    S_pharm = np.load(STAGE9_DIR / "prot_pharmtwin_sim.npy").astype(np.float32)
    prot_struct = _l2(np.concatenate([0.52 * u_sap, 0.30 * u_t5, 0.18 * u_esm], axis=1))
    tr_pri, va_pri, te_pri = _compute_loo_target_priors(tr_df, va_df, te_df, mol_scaf_id, S_pharm, prot_struct)
    del u_esm, u_sap, u_t5, S_pharm, prot_struct

    u_views_gpu = {
        "9f": torch.from_numpy(u_9f).to(device), "pt": torch.from_numpy(u_pt).to(device),
        "c9f": torch.from_numpy(u_c9).to(device), "gn": torch.from_numpy(u_gn).to(device),
        "sf": torch.from_numpy(u_sf).to(device), "3d": torch.from_numpy(u_3d).to(device),
    }
    tr_anc = compute_14v_anchor_summaries(tr_m, tr_sm, tr_mt, mol_scaf_id, u_views_gpu, device, is_train=True, seed=SEED + 1001)
    va_anc = compute_14v_anchor_summaries(va_m, va_sm, va_mt, mol_scaf_id, u_views_gpu, device, is_train=False, seed=SEED + 1002)
    te_anc = compute_14v_anchor_summaries(te_m, te_sm, te_mt, mol_scaf_id, u_views_gpu, device, is_train=False, seed=SEED + 1003)
    del u_views_gpu
    torch.cuda.empty_cache()

    M_glob = np.concatenate([mol_9f[:, :48], mol_pt[:, :40], mol_c9[:, :32], mol_3d[:, :32], mol_sf[:, :24], mol_gn[:, :32], mol_ph[:, :32], rdkit[:, top40_rdk]], axis=1).astype(np.float32)
    P_glob = prot_ctx[:, :96].astype(np.float32)
    X_tr_g = np.concatenate([tr_anc, tr_pri, M_glob[tr_m], P_glob[tr_p]], axis=1).astype(np.float32)
    dva_g = xgb.DMatrix(np.concatenate([va_anc, va_pri, M_glob[va_m], P_glob[va_p]], axis=1).astype(np.float32))
    dte_g = xgb.DMatrix(np.concatenate([te_anc, te_pri, M_glob[te_m], P_glob[te_p]], axis=1).astype(np.float32))
    del tr_anc, va_anc, te_anc, tr_pri, va_pri, te_pri, M_glob, P_glob

    y_tr_c = np.clip(tr_y, 3.5, 11.5) - 6.5  # zero-centered so Pseudo-Huber has exact Hessian stability!
    p_glob = {"tree_method": "hist", "device": "cuda", "max_depth": 8, "learning_rate": 0.032,
              "subsample": 0.78, "colsample_bytree": 0.32, "min_child_weight": 35, "reg_lambda": 25.0, "reg_alpha": 2.0}
    bst_rm = xgb.train({**p_glob, "objective": "reg:squarederror", "seed": SEED + 1011}, xgb.DMatrix(X_tr_g, label=y_tr_c), num_boost_round=1500, verbose_eval=False)
    out_va["g14_glob_raw_mse"] = (bst_rm.predict(dva_g) + 6.5).astype(np.float32)
    out_te["g14_glob_raw_mse"] = (bst_rm.predict(dte_g) + 6.5).astype(np.float32)
    del bst_rm

    bst_rh = xgb.train({**p_glob, "objective": "reg:pseudohubererror", "base_score": 0.0, "seed": SEED + 1012}, xgb.DMatrix(X_tr_g, label=y_tr_c), num_boost_round=1500, verbose_eval=False)
    out_va["g14_glob_raw_hub"] = (bst_rh.predict(dva_g) + 6.5).astype(np.float32)
    out_te["g14_glob_raw_hub"] = (bst_rh.predict(dte_g) + 6.5).astype(np.float32)
    del bst_rh, X_tr_g, dva_g, dte_g
    gc.collect()
    print(f"  [Weapon 10B] Done in {time.time() - t_b:.1f}s!", flush=True)

    # -----------------------------------------------------------------------
    # ENGINE 10A: 14-View + 3D Cross-Set Out-of-Scaffold Anchored Directional Delta-QSAR (ADQ-v2, 3.8M pairs!)
    # -----------------------------------------------------------------------
    t_a = time.time()
    print("\n[Weapon 10A] Sampling 3.8M strictly out-of-scaffold 14-View+3D (query -> train anchor) pairs...", flush=True)
    t_means = tr_df.groupby("prot_index")["pchembl_value"].mean().to_dict()
    tr_ytc = (tr_y - tr_df["prot_index"].map(t_means).to_numpy(np.float32)).astype(np.float32)

    rng = np.random.default_rng(SEED + 1044)
    n_tr = len(tr_df)
    row_pool = rng.choice(n_tr, size=min(n_tr, 1_550_000), replace=False)
    slot_choices = [0, 1, 2, 3, 4, 5, 7, 10, 13, 16, 18, 24, 26, 32, 34]
    qi_l, tm_l, meta_l = [], [], []
    for s0 in range(0, len(row_pool), 100_000):
        rows = row_pool[s0 : s0 + 100_000]
        ks = rng.choice(slot_choices, size=(len(rows), 3))
        rr = np.repeat(rows, 3); kk = ks.reshape(-1)
        mt = tr_mt[rr, kk].astype(np.float32)
        tm = tr_sm[rr, kk].astype(np.int64)
        sim0 = mt[:, 0]
        valid = sim0 > -100.0
        keep_sim = (sim0 <= 0.85) | (rng.random(len(rr)) < 0.15)
        ok = valid & keep_sim & (mol_scaf_id[tr_m[rr]] != mol_scaf_id[tm])
        qi_l.append(rr[ok]); tm_l.append(tm[ok]); meta_l.append(mt[ok])

    q_rows = np.concatenate(qi_l); anc_m = np.concatenate(tm_l); anc_mt = np.concatenate(meta_l)
    if len(q_rows) > 3_800_000:
        tk = rng.choice(len(q_rows), 3_800_000, replace=False)
        q_rows, anc_m, anc_mt = q_rows[tk], anc_m[tk], anc_mt[tk]
    assert int((mol_scaf_id[tr_m[q_rows]] == mol_scaf_id[anc_m]).sum()) == 0, "ADQ-v2 SCAFFOLD LEAK!"
    print(f"  [Weapon 10A] Built {len(q_rows):,} strictly out-of-scaffold pairs (LEAKS=0, mean sim={anc_mt[:,0].mean():.3f})!", flush=True)

    M_adq = np.concatenate([mol_9f, mol_pt, mol_c9, mol_3d, mol_sf, mol_gn, mol_ph, rdkit[:, top96_rdk]], axis=1).astype(np.float32)  # 464d
    P_adq = prot_ctx[:, :96].astype(np.float32)
    D_adq = 464 + 24 + 24 + 8 + 9 + 96  # 625d
    top24_rdk = top40_rdk[:24]

    def _build_adq_batch(qm: np.ndarray, tm: np.ndarray, pids: np.ndarray, mt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s9 = (u_9f[qm] * u_9f[tm]).sum(axis=1, keepdims=True)
        sp = (u_pt[qm] * u_pt[tm]).sum(axis=1, keepdims=True)
        sc = (u_c9[qm] * u_c9[tm]).sum(axis=1, keepdims=True)
        s3 = (u_3d[qm] * u_3d[tm]).sum(axis=1, keepdims=True)
        sf = (u_sf[qm] * u_sf[tm]).sum(axis=1, keepdims=True)
        sg = (u_gn[qm] * u_gn[tm]).sum(axis=1, keepdims=True)
        sh = (u_ph[qm] * u_ph[tm]).sum(axis=1, keepdims=True)
        dl1 = np.abs(rdkit[qm][:, top96_rdk] - rdkit[tm][:, top96_rdk]).mean(axis=1, keepdims=True)
        wsim = (0.25 * np.clip(mt[:, 0:1], 0.0, 1.0) + 0.22 * s9 + 0.14 * sp + 0.12 * sc + 0.10 * s3 + 0.07 * sf + 0.10 * sg).astype(np.float32)
        X = np.concatenate([
            M_adq[qm] - M_adq[tm],
            rdkit[qm][:, top24_rdk], rdkit[tm][:, top24_rdk],
            s9, sp, sc, s3, sf, sg, sh, dl1,
            mt,
            P_adq[pids],
        ], axis=1).astype(np.float32)
        return X, wsim[:, 0]

    X_anc = np.empty((len(q_rows), D_adq), dtype=np.float32)
    for s0 in range(0, len(q_rows), 300_000):
        s1 = min(s0 + 300_000, len(q_rows))
        X_anc[s0:s1], _ = _build_adq_batch(tr_m[q_rows[s0:s1]], anc_m[s0:s1], tr_p[q_rows[s0:s1]], anc_mt[s0:s1])

    y_anc_raw = 6.0 + 2.0 * anc_mt[:, 5]
    y_anc_tc = anc_mt[:, 7]
    dy_raw = np.clip(tr_y[q_rows] - y_anc_raw, -4.5, 4.5).astype(np.float32)
    dy_tc = np.clip(tr_ytc[q_rows] - y_anc_tc, -4.5, 4.5).astype(np.float32)
    y_act_q = tr_b[q_rows].astype(np.float32)

    p_adq = {"tree_method": "hist", "device": "cuda", "max_depth": 10, "learning_rate": 0.036,
             "subsample": 0.80, "colsample_bytree": 0.30, "min_child_weight": 32, "reg_lambda": 22.0}
    print("  [Weapon 10A] Training 4 14-View+3D ADQ-v2 GPU XGBoost Models (MSE-Raw, Huber-Raw, TC, Binary)...", flush=True)
    b_raw = xgb.train({**p_adq, "objective": "reg:squarederror", "seed": SEED + 1021}, xgb.DMatrix(X_anc, label=dy_raw), num_boost_round=1300, verbose_eval=False)
    b_hub = xgb.train({**p_adq, "objective": "reg:pseudohubererror", "base_score": 0.0, "seed": SEED + 1022}, xgb.DMatrix(X_anc, label=dy_raw), num_boost_round=1300, verbose_eval=False)
    b_tc = xgb.train({**p_adq, "objective": "reg:squarederror", "seed": SEED + 1023}, xgb.DMatrix(X_anc, label=dy_tc), num_boost_round=1200, verbose_eval=False)
    b_act = xgb.train({**p_adq, "max_depth": 9, "objective": "binary:logistic", "seed": SEED + 1024}, xgb.DMatrix(X_anc, label=y_act_q), num_boost_round=1200, verbose_eval=False)
    del X_anc
    gc.collect()
    print(f"  [Weapon 10A] Trained all 4 ADQ-v2 models in {time.time() - t_a:.1f}s!", flush=True)

    # Evaluate across top-20 strictly out-of-scaffold anchors (slots 0..15 own-target + 32..35 homologs)!
    eval_slots = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 32, 33, 34, 35]
    def _eval_adq(m_arr: np.ndarray, p_arr: np.ndarray, sm_arr: np.ndarray, mt_arr: np.ndarray, tag: str) -> Dict[str, np.ndarray]:
        N = len(m_arr)
        num_r, num_ro, num_h, num_tc, num_a = [np.zeros(N, np.float64) for _ in range(5)]
        den_all, den_own = np.zeros(N, np.float64), np.zeros(N, np.float64)
        for sl in eval_slots:
            is_own = sl < 16
            mt = mt_arr[:, sl].astype(np.float32)
            tm = sm_arr[:, sl].astype(np.int64)
            ok = mt[:, 0] > -100.0
            if not ok.any():
                continue
            rows = np.nonzero(ok)[0]
            assert int((mol_scaf_id[m_arr[rows]] == mol_scaf_id[tm[rows]]).sum()) == 0, f"EVAL LEAK in {tag} slot {sl}!"
            Xb, ws = _build_adq_batch(m_arr[rows], tm[rows], p_arr[rows], mt[rows])
            db = xgb.DMatrix(Xb)
            yr_a = 6.0 + 2.0 * mt[rows, 5]
            yt_a = mt[rows, 7]
            pr = yr_a + b_raw.predict(db)
            ph = yr_a + b_hub.predict(db)
            ptc = yt_a + b_tc.predict(db)
            pa = b_act.predict(db, output_margin=True)
            w = np.exp(np.clip(ws, -0.5, 1.0) * 4.5) * (1.0 if is_own else 0.45)
            num_r[rows] += w * pr; num_h[rows] += w * ph; num_tc[rows] += w * ptc; num_a[rows] += w * pa; den_all[rows] += w
            if is_own:
                num_ro[rows] += w * pr; den_own[rows] += w
        r_all = (num_r / np.maximum(den_all, 1e-6)).astype(np.float32)
        r_own = np.where(den_own > 1e-6, num_ro / np.maximum(den_own, 1e-6), r_all).astype(np.float32)
        return {
            "adq14_raw": r_all,
            "adq14_raw_own": r_own,
            "adq14_huber": (num_h / np.maximum(den_all, 1e-6)).astype(np.float32),
            "adq14_tc": (num_tc / np.maximum(den_all, 1e-6)).astype(np.float32),
            "adq14_act": (num_a / np.maximum(den_all, 1e-6)).astype(np.float32),
        }

    out_va.update(_eval_adq(va_m, va_p, va_sm, va_mt, "VAL"))
    out_te.update(_eval_adq(te_m, te_p, te_sm, te_mt, "TEST"))

    save_d, res = {}, {}
    print("\n" + "=" * 120)
    print("STAGE 9 WEAPON 10: 14-VIEW+3D ADQ-v2 (ANCHORED DELTA-QSAR) + FIXED GLOBAL 14-VIEW RAW pChEMBL XGBOOST!")
    print("=" * 120)
    for k in out_va:
        save_d[f"val_{k}"] = out_va[k]; save_d[f"test_{k}"] = out_te[k]
        mv = _eval_split(va_df, out_va[k]); mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(
            f"  [{k:20s}] VAL: {mv['macro_spearman']:.4f}/{mv['weighted_spearman']:.4f} gAUC={mv['global_auc']:.4f} | "
            f"TEST(3972): {mt['macro_spearman']:.4f}/{mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}",
            flush=True,
        )
    np.savez_compressed(STAGE9_DIR / "preds_stage9_weapon10_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_weapon10_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 WEAPON 10 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
