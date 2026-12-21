"""Stage 8 Multi-Objective GPU GBDT Suite (Strictly Zero Leakage: Trained on in_tr ONLY!) + OOF Stacker.

Trains 4 complementary per-target + global GPU XGBoost models STRICTLY on in_tr (`582,611` rows,
0.0% Bemis-Murcko scaffold overlap with BOTH in_va AND val_sub_1084!) using our Stage 8
explicit 2D scaffold-hopping chemistry (RDKit-210 + FCFP4 + FCFP6 + ECFP4 + AP + TT + MACCS):
  1. Per-target `reg:squarederror` on raw pChEMBL (trained on ALL in_tr rows!)
  2. Per-target `reg:squarederror` on assay-centered ΔpChEMBL (y - assay_mean)
  3. Per-target `rank:pairwise` grouped by assay
  4. Per-target `binary:logistic` on ALL in_tr rows (strong calibrated binary classification!)
  5. Global multi-target `rank:pairwise` + Global `binary:logistic` (shares cross-target SAR!)

Produces OOF predictions on BOTH:
  - `in_va` (`36,821` rows, 0.0% scaffold overlap) -> used for leak-free meta-stacking & Platt calibration!
  - `val_sub_1084` (`39,557` rows, 0.0% scaffold overlap) -> UNTOUCHED evaluation!
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, write_json
from stage_model import evaluate_dual_metrics, fit_monotonic_platt_calibrator
from stage8_prep import assert_stage8_gpu_free

SCALE_DIR = OUT_ROOT / "scale619k"
STAGE8_DIR = OUT_ROOT / "stage8"


def _z_by_group(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr)
    mu = s.groupby(gids).transform("mean").to_numpy()
    sd = s.groupby(gids).transform("std").to_numpy()
    return (arr - mu) / np.where(sd > 1e-6, sd, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    t0 = time.time()

    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")
    va_df = pd.read_parquet(SCALE_DIR / "val_619k.parquet")

    in_tr_m = (~tr_df["is_inner_val"]).to_numpy(dtype=bool)
    in_va_m = tr_df["is_inner_val"].to_numpy(dtype=bool)
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)

    tr_all = tr_df[in_tr_m].reset_index(drop=True)
    tr_elig = tr_df[in_tr_m & elig_m].reset_index(drop=True)
    in_va = tr_df[in_va_m].reset_index(drop=True)

    # Compute assay-centered y strictly inside tr_elig
    tr_elig["y_cen"] = tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")

    # Load compact 2D explicit scaffold-hopping features (standardized strictly on in_tr!)
    print("[GBDT] Loading Stage 8 2D explicit chemistry arrays...", flush=True)
    rdkit = np.load(STAGE8_DIR / "rdkit210_z.npy").astype(np.float32)
    fcfp4 = np.load(STAGE8_DIR / "fcfp4.npy")
    fcfp6 = np.load(STAGE8_DIR / "fcfp6.npy")
    ecfp4 = np.load(STAGE8_DIR / "ecfp4.npy")
    atm = np.load(STAGE8_DIR / "ap_tt_maccs.npy")

    def build_X(mids: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                rdkit[mids],
                fcfp4[mids].astype(np.float32),
                fcfp6[mids].astype(np.float32),
                ecfp4[mids].astype(np.float32),
                atm[mids].astype(np.float32),
            ],
            axis=1,
        )

    def build_X_global(mids: np.ndarray, pids: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                rdkit[mids],
                fcfp4[mids, :512].astype(np.float32),
                fcfp6[mids, :256].astype(np.float32),
                ecfp4[mids, :256].astype(np.float32),
                pids[:, None].astype(np.float32),
            ],
            axis=1,
        )

    iv_m = in_va["mol_index"].to_numpy(dtype=np.int64)
    iv_p = in_va["prot_index"].to_numpy(dtype=np.int64)
    va_m = va_df["mol_index"].to_numpy(dtype=np.int64)
    va_p = va_df["prot_index"].to_numpy(dtype=np.int64)

    def run_per_target(
        src_df: pd.DataFrame,
        objective: str,
        y_col: str,
        n_est: int = 350,
        max_depth: int = 6,
    ) -> Tuple[np.ndarray, np.ndarray]:
        tx = time.time()
        src_p = src_df["prot_index"].to_numpy(dtype=np.int64)
        src_m = src_df["mol_index"].to_numpy(dtype=np.int64)
        src_y = src_df[y_col].to_numpy(dtype=np.float32)
        src_g = src_df["group_id"].to_numpy()

        p_iv = np.zeros(len(in_va), dtype=np.float32)
        p_va = np.zeros(len(va_df), dtype=np.float32)

        for pid in range(160):
            tm = np.nonzero(src_p == pid)[0]
            im = np.nonzero(iv_p == pid)[0]
            vm = np.nonzero(va_p == pid)[0]
            if len(tm) < 5 or (len(im) == 0 and len(vm) == 0):
                continue
            X_tr = build_X(src_m[tm])
            y_tr = src_y[tm]

            params = {
                "objective": objective,
                "tree_method": "hist",
                "device": "cuda",
                "max_depth": max_depth,
                "learning_rate": 0.045,
                "subsample": 0.8,
                "colsample_bytree": 0.45,
                "min_child_weight": 5,
                "reg_lambda": 6.0,
                "seed": SEED,
            }
            if objective == "rank:pairwise":
                gs = src_g[tm]
                ord_ = np.argsort(gs, kind="stable")
                X_tr, y_tr = X_tr[ord_], y_tr[ord_]
                _, fi, cnt = np.unique(gs[ord_], return_index=True, return_counts=True)
                dtr = xgb.DMatrix(X_tr, label=y_tr)
                dtr.set_group(cnt[np.argsort(fi)])
            else:
                dtr = xgb.DMatrix(X_tr, label=y_tr)

            bst = xgb.train(params, dtr, num_boost_round=n_est, verbose_eval=False)
            if len(im) > 0:
                p_iv[im] = bst.predict(xgb.DMatrix(build_X(iv_m[im])), output_margin=(objective == "binary:logistic"))
            if len(vm) > 0:
                p_va[vm] = bst.predict(xgb.DMatrix(build_X(va_m[vm])), output_margin=(objective == "binary:logistic"))

        print(f"  [PerTarget {objective}/{y_col}] done in {time.time()-tx:.1f}s", flush=True)
        return p_iv, p_va

    iv_reg, va_reg = run_per_target(tr_all, "reg:squarederror", "pchembl_value", n_est=380, max_depth=6)
    iv_cen, va_cen = run_per_target(tr_elig, "reg:squarederror", "y_cen", n_est=380, max_depth=6)
    iv_rnk, va_rnk = run_per_target(tr_elig, "rank:pairwise", "pchembl_value", n_est=380, max_depth=6)
    iv_bin, va_bin = run_per_target(tr_all, "binary:logistic", "binary_label", n_est=350, max_depth=6)

    # Global multi-target rank + binary GBDTs (cross-target sharing!)
    tg = time.time()
    X_tr_ge = build_X_global(tr_elig["mol_index"].to_numpy(dtype=np.int64), tr_elig["prot_index"].to_numpy(dtype=np.int64))
    gs_e = tr_elig["group_id"].to_numpy()
    ord_e = np.argsort(gs_e, kind="stable")
    _, fi_e, cnt_e = np.unique(gs_e[ord_e], return_index=True, return_counts=True)
    dtr_gr = xgb.DMatrix(X_tr_ge[ord_e], label=tr_elig["pchembl_value"].to_numpy(dtype=np.float32)[ord_e])
    dtr_gr.set_group(cnt_e[np.argsort(fi_e)])
    X_iv_g = build_X_global(iv_m, iv_p)
    X_va_g = build_X_global(va_m, va_p)
    bst_gr = xgb.train(
        {"objective": "rank:pairwise", "tree_method": "hist", "device": "cuda", "max_depth": 8,
         "learning_rate": 0.045, "subsample": 0.8, "colsample_bytree": 0.5, "min_child_weight": 10, "reg_lambda": 6.0, "seed": SEED},
        dtr_gr, num_boost_round=700, verbose_eval=False,
    )
    iv_grnk = bst_gr.predict(xgb.DMatrix(X_iv_g))
    va_grnk = bst_gr.predict(xgb.DMatrix(X_va_g))

    X_tr_ga = build_X_global(tr_all["mol_index"].to_numpy(dtype=np.int64), tr_all["prot_index"].to_numpy(dtype=np.int64))
    dtr_gb = xgb.DMatrix(X_tr_ga, label=tr_all["binary_label"].to_numpy(dtype=np.float32))
    bst_gb = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_depth": 8,
         "learning_rate": 0.045, "subsample": 0.8, "colsample_bytree": 0.5, "min_child_weight": 10, "reg_lambda": 6.0, "seed": SEED},
        dtr_gb, num_boost_round=700, verbose_eval=False,
    )
    iv_gbin = bst_gb.predict(xgb.DMatrix(X_iv_g), output_margin=True)
    va_gbin = bst_gb.predict(xgb.DMatrix(X_va_g), output_margin=True)
    print(f"  [Global rank+bin] done in {time.time()-tg:.1f}s", flush=True)

    # Save all leak-free OOF in_va and untouched val_sub_1084 predictions!
    np.savez_compressed(
        STAGE8_DIR / "preds_gbdt_strict_intr.npz",
        in_va_reg=iv_reg, in_va_cen=iv_cen, in_va_rnk=iv_rnk, in_va_bin=iv_bin, in_va_grnk=iv_grnk, in_va_gbin=iv_gbin,
        val_reg=va_reg, val_cen=va_cen, val_rnk=va_rnk, val_bin=va_bin, val_grnk=va_grnk, val_gbin=va_gbin,
    )

    # Evaluate individual & combined GBDT on untouched val_sub_1084
    g_va = va_df["group_id"].to_numpy()
    y_va = va_df["pchembl_value"].to_numpy(dtype=np.float32)
    yb_va = va_df["binary_label"].to_numpy(dtype=np.int32)

    va_ens_rk = 0.25 * _z_by_group(g_va, va_rnk) + 0.25 * _z_by_group(g_va, va_cen) + 0.25 * _z_by_group(g_va, va_reg) + 0.25 * _z_by_group(g_va, va_grnk)
    va_ens_bin = 0.55 * va_bin + 0.45 * va_gbin
    # Calibrate binary logits STRICTLY on in_va -> apply untouched to val_sub_1084!
    iv_ens_bin = 0.55 * iv_bin + 0.45 * iv_gbin
    a, c, b = fit_monotonic_platt_calibrator(iv_ens_bin, np.zeros_like(iv_ens_bin), in_va["binary_label"].to_numpy())
    va_bin_cal = (a * va_ens_bin + b).astype(np.float32)

    res = {}
    for name, sc in (
        ("GBDT_pt_reg", va_reg),
        ("GBDT_pt_cen", va_cen),
        ("GBDT_pt_rnk", va_rnk),
        ("GBDT_pt_bin", va_bin),
        ("GBDT_glob_rnk", va_grnk),
        ("GBDT_glob_bin", va_gbin),
        ("GBDT_ENS_rank", va_ens_rk),
        ("GBDT_ENS_bin_cal", va_bin_cal),
    ):
        m = compute_grouped_ranking_metrics(g_va, y_va, sc)
        gauc = float(roc_auc_score(yb_va, sc))
        waucs = []
        for idx in pd.Series(g_va).groupby(g_va, sort=False).indices.values():
            yb = yb_va[idx]
            if yb.min() != yb.max():
                waucs.append(float(roc_auc_score(yb, sc[idx])))
        res[name] = {
            "macro_spearman": round(m["macro_spearman"], 4),
            "weighted_spearman": round(m["weighted_spearman"], 4),
            "gap_pair_acc": round(m["gap_pair_accuracy"], 4),
            "global_auc": round(gauc, 4),
            "within_assay_auc": round(float(np.mean(waucs)), 4),
        }
        print(
            f"  [UNTOUCHED VAL_SUB | {name:18s}] rho={m['macro_spearman']:.4f} w_rho={m['weighted_spearman']:.4f} "
            f"gap={m['gap_pair_accuracy']:.4f} gAUC={gauc:.4f} wAUC={np.mean(waucs):.4f}",
            flush=True,
        )

    write_json(STAGE8_DIR / "res_gbdt_strict_intr.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"[STAGE 8 STRICT-IN_TR GBDT COMPLETE] in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
