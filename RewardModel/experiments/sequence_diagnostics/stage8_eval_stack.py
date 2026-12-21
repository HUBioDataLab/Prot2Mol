"""Stage 8 Unified Zero-Leakage Evaluation & IN_VA-Fit Meta-Stacker.

Auto-discovers ALL completed Stage 8 models (Neural 8a..8g, Exact Multi-Kernel GP, GBDT v1, GBDT v2 + Pairwise MMP),
verifies 0.0% Bemis-Murcko scaffold overlap across in_tr / in_va / val_sub_1084, fits ALL meta-stackers and binary
calibrators STRICTLY on `in_va` (zero touching of `val_sub_1084`!), and evaluates 100% UNTOUCHED on `val_sub_1084`!
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, write_json
from stage_model import fit_monotonic_platt_calibrator

SCALE_DIR = OUT_ROOT / "scale619k"
STAGE8_DIR = OUT_ROOT / "stage8"


def _z_by_group(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr.astype(np.float64))
    mu = s.groupby(gids).transform("mean").to_numpy()
    sd = s.groupby(gids).transform("std").to_numpy()
    out = (arr - mu) / np.where(sd > 1e-6, sd, 1.0)
    return np.clip(out, -5.0, 5.0).astype(np.float32)


def _rank_by_group(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    out = np.zeros(len(arr), dtype=np.float32)
    for idx in pd.Series(gids).groupby(gids, sort=False).indices.values():
        if len(idx) > 1:
            r = rankdata(arr[idx])
            out[idx] = (r - 1.0) / (len(idx) - 1.0) - 0.5
    return out


def _eval_full(gids: np.ndarray, y: np.ndarray, yb: np.ndarray, score: np.ndarray, logit_cal: np.ndarray | None = None) -> Dict[str, float]:
    m = compute_grouped_ranking_metrics(gids, y, score)
    gauc = float(roc_auc_score(yb, score))
    waucs = []
    for idx in pd.Series(gids).groupby(gids, sort=False).indices.values():
        yb_g = yb[idx]
        if yb_g.min() != yb_g.max():
            waucs.append(float(roc_auc_score(yb_g, score[idx])))
    out = {
        "macro_spearman": round(float(m["macro_spearman"]), 4),
        "weighted_spearman": round(float(m["weighted_spearman"]), 4),
        "gap_pair_acc": round(float(m["gap_pair_accuracy"]), 4),
        "global_auc": round(gauc, 4),
        "within_assay_auc": round(float(np.mean(waucs)), 4),
    }
    if logit_cal is not None:
        p = np.clip(expit(logit_cal), 1e-6, 1.0 - 1e-6)
        out["cal_gAUC"] = round(float(roc_auc_score(yb, p)), 4)
        out["cal_LL"] = round(float(log_loss(yb, p)), 4)
        out["cal_Br"] = round(float(brier_score_loss(yb, p)), 4)
    return out


def fit_simplex_spearman_stack(
    names: List[str],
    iv_mats: np.ndarray,  # [N_iv, M] already group-normalized
    g_iv: np.ndarray,
    y_iv: np.ndarray,
    l2_reg: float = 0.002,
) -> np.ndarray:
    """Strictly on in_va: find non-negative simplex weights maximizing 0.5*macro_rho + 0.5*weighted_rho."""
    M = iv_mats.shape[1]
    # Pre-extract eligible in_va groups once for blazing-fast optimization!
    groups = []
    for idx in pd.Series(g_iv).groupby(g_iv, sort=False).indices.values():
        if len(idx) >= 3:
            yv = y_iv[idx]
            if float(yv.max() - yv.min()) > 1e-6:
                yr = rankdata(yv)
                yr = yr - yr.mean()
                yn = float(np.linalg.norm(yr))
                if yn > 1e-8:
                    groups.append((idx, yr / yn, float(len(idx))))

    def _obj(w: np.ndarray) -> float:
        w_pos = np.maximum(w, 0.0)
        s_w = w_pos.sum()
        if s_w <= 1e-9:
            return 1.0
        wn = w_pos / s_w
        sc = iv_mats @ wn
        rhos, wts = [], []
        for idx, yr_u, n_g in groups:
            sr = rankdata(sc[idx])
            sr = sr - sr.mean()
            sn = float(np.linalg.norm(sr))
            r = float(np.dot(yr_u, sr / sn)) if sn > 1e-8 else 0.0
            rhos.append(r)
            wts.append(n_g)
        rhos_a = np.asarray(rhos)
        wts_a = np.asarray(wts)
        macro_r = float(rhos_a.mean())
        weigh_r = float(np.sum(rhos_a * wts_a) / np.sum(wts_a))
        reg = l2_reg * float(np.sum((wn - 1.0 / M) ** 2))
        return -(0.5 * macro_r + 0.5 * weigh_r) + reg

    # Coordinate-ascent + greedy forward-step initialization (robust against local optima in Powell!)
    w = np.ones(M, dtype=np.float64) / M
    best_val = _obj(w)
    # Check each individual model first
    for j in range(M):
        ej = np.zeros(M); ej[j] = 1.0
        v = _obj(ej)
        if v < best_val:
            best_val, w = v, ej.copy()
    # Greedy additive boosting on simplex (60 steps of 0.05) -> super stable & non-overfitting!
    counts = np.zeros(M, dtype=np.float64)
    # Seed with best single
    best_j = int(np.argmax(w))
    counts[best_j] = 2.0
    best_val = _obj(counts)
    for step in range(80):
        cand_best_v = best_val
        cand_best_j = -1
        for j in range(M):
            c_try = counts.copy()
            c_try[j] += 1.0
            v = _obj(c_try)
            if v < cand_best_v - 1e-6:
                cand_best_v = v
                cand_best_j = j
        if cand_best_j < 0:
            break
        counts[cand_best_j] += 1.0
        best_val = cand_best_v

    w_init = counts / counts.sum()
    # Local Nelder-Mead polish
    res = minimize(_obj, w_init, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4})
    w_fin = np.maximum(res.x, 0.0)
    if w_fin.sum() > 1e-8 and _obj(w_fin) < _obj(w_init):
        w_fin = w_fin / w_fin.sum()
    else:
        w_fin = w_init
    return w_fin


def main() -> None:
    t0 = time.time()
    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")
    va_df = pd.read_parquet(SCALE_DIR / "val_619k.parquet")
    mol_scaf_id = np.load(STAGE8_DIR / "mol_scaf_id.npy")

    in_tr_m = (~tr_df["is_inner_val"]).to_numpy(dtype=bool)
    in_va_m = tr_df["is_inner_val"].to_numpy(dtype=bool)
    in_va = tr_df[in_va_m].reset_index(drop=True)

    # STRICT ZERO-LEAKAGE CHECK
    sc_tr = set(mol_scaf_id[tr_df.loc[in_tr_m, "mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_iv = set(mol_scaf_id[in_va["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_iv) == 0 and len(sc_tr & sc_va) == 0 and len(sc_iv & sc_va) == 0, "SCAFFOLD LEAK!"
    print(f"[ZERO-LEAKAGE VERIFIED] 0% Bemis-Murcko overlap across in_tr ({len(sc_tr):,}), in_va ({len(sc_iv):,}), val_sub ({len(sc_va):,})!\n", flush=True)

    g_iv = in_va["group_id"].to_numpy()
    y_iv = in_va["pchembl_value"].to_numpy(dtype=np.float32)
    yb_iv = in_va["binary_label"].to_numpy(dtype=np.int32)
    iv_elig = in_va["is_eligible_assay"].to_numpy(dtype=bool)

    g_va = va_df["group_id"].to_numpy()
    y_va = va_df["pchembl_value"].to_numpy(dtype=np.float32)
    yb_va = va_df["binary_label"].to_numpy(dtype=np.int32)

    # Collect all available model streams: (name, family, is_pointwise, iv_arr, va_arr)
    rank_streams: List[Tuple[str, str, bool, np.ndarray, np.ndarray]] = []
    bin_streams: List[Tuple[str, str, np.ndarray, np.ndarray]] = []

    def _add_rank(name: str, fam: str, is_pw: bool, iv_a: np.ndarray, va_a: np.ndarray) -> None:
        if len(iv_a) != len(in_va) or len(va_a) != len(va_df):
            print(f"  [SKIP] {name}: shape mismatch ({len(iv_a)} vs {len(in_va)}, {len(va_a)} vs {len(va_df)})")
            return
        if not (np.all(np.isfinite(iv_a)) and np.all(np.isfinite(va_a))):
            iv_a = np.nan_to_num(iv_a, nan=0.0, posinf=0.0, neginf=0.0)
            va_a = np.nan_to_num(va_a, nan=0.0, posinf=0.0, neginf=0.0)
        rank_streams.append((name, fam, is_pw, iv_a.astype(np.float32), va_a.astype(np.float32)))

    def _add_bin(name: str, fam: str, iv_a: np.ndarray, va_a: np.ndarray) -> None:
        if len(iv_a) == len(in_va) and len(va_a) == len(va_df):
            bin_streams.append((name, fam, np.nan_to_num(iv_a).astype(np.float32), np.nan_to_num(va_a).astype(np.float32)))

    # 1. Neural Stage 8 arms
    neural_files = [
        ("8a_p1_p4", "preds_8a_p1_p4.npz", True),
        ("8b_p1_p2_p4", "preds_8b_p1_p2_p4.npz", True),
        ("8c_all4", "preds_8c_all4_pillars.npz", False),
        ("8d_molformer", "preds_8d_omni_molformer.npz", False),
        ("8e_selformer_mmp", "preds_8e_selformer_mmp.npz", False),
        ("8f_pairwise_mmp", "preds_8f_pairwise_mmp.npz", False),
        ("8g_molf_pair_mmp", "preds_8g_molformer_pairwise_mmp.npz", False),
    ]
    for tag, fn, is_pw_only in neural_files:
        p = STAGE8_DIR / fn
        if not p.exists():
            continue
        z = np.load(p)
        if "in_va_s_set" in z and "val_s_set" in z:
            _add_rank(f"{tag}_set", "neural", is_pw_only, z["in_va_s_set"], z["val_s_set"])
        if "in_va_s_pair" in z and "val_s_pair" in z and not is_pw_only:
            _add_rank(f"{tag}_pair", "neural", True, z["in_va_s_pair"], z["val_s_pair"])
        if "in_va_z_act" in z and "val_z_act" in z:
            _add_bin(f"{tag}_bin", "neural", z["in_va_z_act"], z["val_z_act"])

    # 2. Exact Multi-Kernel GP
    gp_std_iv, gp_std_va = None, None
    p_gp = STAGE8_DIR / "preds_gp_kernel_intr.npz"
    if p_gp.exists():
        z = np.load(p_gp)
        for k in ("gp_full_raw", "gp_full_ac", "gp_full_ns", "gp_pharm_raw", "gp_pharm_ac", "gp_pharm_ns", "gp_sharp_raw", "gp_sharp_ac", "gp_sharp_ns", "gp_hom_tc", "gp_hom_ac"):
            if f"in_va_{k}" in z:
                _add_rank(k, "gp", True, z[f"in_va_{k}"], z[f"val_{k}"])
        for k in ("gp_full_bin", "gp_pharm_bin", "gp_hom_bin"):
            _add_bin(k, "gp", z[f"in_va_{k}"], z[f"val_{k}"])
        gp_std_iv, gp_std_va = z["in_va_gp_std"], z["val_gp_std"]

    # 3. GBDT v1 (strict in_tr)
    p_g1 = STAGE8_DIR / "preds_gbdt_strict_intr.npz"
    if p_g1.exists():
        z = np.load(p_g1)
        for k in ("reg", "cen", "rnk", "grnk"):
            _add_rank(f"g1_{k}", "gbdt", True, z[f"in_va_{k}"], z[f"val_{k}"])
        for k in ("bin", "gbin"):
            _add_bin(f"g1_{k}", "gbdt", z[f"in_va_{k}"], z[f"val_{k}"])

    # 4. GBDT v2 + Pairwise MMP
    p_g2 = STAGE8_DIR / "preds_gbdt_v2_mmp_intr.npz"
    if p_g2.exists():
        z = np.load(p_g2)
        for k in ("pt_reg", "pt_ac", "pt_rnk", "grnk", "gac"):
            _add_rank(f"g2_{k}", "gbdt_v2", True, z[f"in_va_{k}"], z[f"val_{k}"])
        for k in ("mmp_bu", "mmp_bw", "mmp_rw"):
            _add_rank(f"g2_{k}", "mmp_gbdt", False, z[f"in_va_{k}"], z[f"val_{k}"])
        for k in ("pt_bin", "gbin"):
            _add_bin(f"g2_{k}", "gbdt_v2", z[f"in_va_{k}"], z[f"val_{k}"])

    # 5. Stage 8 V3 (GP v2 Laplacian/Cubic + Pure-7-View PT GBDT + Global & Per-Target Pure-Chem Pairwise MMP!)
    p_v3 = STAGE8_DIR / "preds_v3_purechem_mmp_intr.npz"
    if p_v3.exists():
        z = np.load(p_v3)
        for k in ("gp2_lap_raw", "gp2_lap_ac", "gp2_lap_ns", "gp2_cub_raw", "gp2_cub_ac", "gp2_bin_raw", "gp2_bin_ac"):
            if f"in_va_{k}" in z:
                _add_rank(k, "gp", True, z[f"in_va_{k}"], z[f"val_{k}"])
        for k in ("v3_pt_reg", "v3_pt_ac", "v3_pt_ns", "v3_pt_rnk"):
            if f"in_va_{k}" in z:
                _add_rank(k, "gbdt_v3", True, z[f"in_va_{k}"], z[f"val_{k}"])
        if "in_va_v3_pt_bin" in z:
            _add_bin("v3_pt_bin", "gbdt_v3", z["in_va_v3_pt_bin"], z["val_v3_pt_bin"])
        for k in ("v3_mmp_glob_bin", "v3_mmp_glob_reg", "v3_mmp_pt_bin", "v3_mmp_pt_reg"):
            if f"in_va_{k}" in z:
                _add_rank(k, "mmp_gbdt", False, z[f"in_va_{k}"], z[f"val_{k}"])

    print(f"Discovered {len(rank_streams)} ranking streams and {len(bin_streams)} binary streams!\n", flush=True)

    # Print individual model performance on BOTH in_va and UNTOUCHED val_sub_1084
    indiv_results = {}
    print(f"{'Model Stream':24s} | {'Fam':8s} | {'PW':2s} | {'IN_VA rho':9s} | {'VAL rho':7s} | {'VAL w_rho':9s} | {'VAL gap':7s} | {'VAL wAUC':8s} | {'VAL gAUC':8s}")
    print("-" * 106)
    for name, fam, is_pw, iv_a, va_a in rank_streams:
        m_iv = compute_grouped_ranking_metrics(g_iv[iv_elig], y_iv[iv_elig], iv_a[iv_elig])
        m_va = _eval_full(g_va, y_va, yb_va, va_a)
        indiv_results[name] = {"family": fam, "pointwise": is_pw, "in_va_rho": round(m_iv["macro_spearman"], 4), "val_sub": m_va}
        print(
            f"{name:24s} | {fam:8s} | {'Y' if is_pw else 'N':2s} | {m_iv['macro_spearman']:9.4f} | "
            f"{m_va['macro_spearman']:7.4f} | {m_va['weighted_spearman']:9.4f} | {m_va['gap_pair_acc']:7.4f} | "
            f"{m_va['within_assay_auc']:8.4f} | {m_va['global_auc']:8.4f}"
        )

    # Build normalized matrices (z-score + rank-percentile inside assay group, ZERO labels used!)
    iv_z = np.stack([_z_by_group(g_iv, x[3]) for x in rank_streams], axis=1)
    va_z = np.stack([_z_by_group(g_va, x[4]) for x in rank_streams], axis=1)
    iv_r = np.stack([_rank_by_group(g_iv, x[3]) for x in rank_streams], axis=1)
    va_r = np.stack([_rank_by_group(g_va, x[4]) for x in rank_streams], axis=1)
    names_all = [x[0] for x in rank_streams]

    # Fit leak-free Binary Meta-Classifier strictly on in_va (L2 LogisticRegression)
    bin_iv_mat = np.stack([x[2] for x in bin_streams], axis=1)
    bin_va_mat = np.stack([x[3] for x in bin_streams], axis=1)
    b_mu = bin_iv_mat.mean(axis=0, keepdims=True)
    b_sd = np.maximum(bin_iv_mat.std(axis=0, keepdims=True), 1e-6)
    lr_bin = LogisticRegression(C=0.15, max_iter=500)
    lr_bin.fit((bin_iv_mat - b_mu) / b_sd, yb_iv)
    iv_bin_meta = lr_bin.decision_function((bin_iv_mat - b_mu) / b_sd).astype(np.float32)
    va_bin_meta = lr_bin.decision_function((bin_va_mat - b_mu) / b_sd).astype(np.float32)

    # Helper to fit a simplex stack strictly on a subset of streams on IN_VA and evaluate UNTOUCHED on VAL_SUB!
    stack_results = {}
    print("\n" + "=" * 106)
    print("STRICTLY ZERO-LEAKAGE META-STACKERS (ALL WEIGHTS & CALIBRATORS FIT STRICTLY ON IN_VA -> EVALUATED UNTOUCHED ON VAL_SUB_1084!)")
    print("=" * 106)

    def _run_stack(label: str, col_idx: List[int], use_rank_blend: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if not col_idx:
            return np.zeros(len(in_va)), np.zeros(len(va_df))
        sub_names = [names_all[i] for i in col_idx]
        M_iv = 0.65 * iv_z[:, col_idx] + 0.35 * (iv_r[:, col_idx] * 3.46) if use_rank_blend else iv_z[:, col_idx]
        M_va = 0.65 * va_z[:, col_idx] + 0.35 * (va_r[:, col_idx] * 3.46) if use_rank_blend else va_z[:, col_idx]

        w = fit_simplex_spearman_stack(sub_names, M_iv, g_iv, y_iv, l2_reg=0.002)
        sc_iv = (M_iv @ w).astype(np.float32)
        sc_va = (M_va @ w).astype(np.float32)

        # Also fit Rank-Locked Monotonic Binary Calibration strictly on in_va: p = sigmoid(a*sc_z + c*bin_meta + b)
        a_c, c_c, b_c = fit_monotonic_platt_calibrator(sc_iv, iv_bin_meta, yb_iv)
        cal_va_logit = (a_c * sc_va + c_c * va_bin_meta + b_c).astype(np.float32)

        m_iv = compute_grouped_ranking_metrics(g_iv[iv_elig], y_iv[iv_elig], sc_iv[iv_elig])
        m_va = _eval_full(g_va, y_va, yb_va, sc_va, logit_cal=cal_va_logit)
        m_va_rl = _eval_full(g_va, y_va, yb_va, cal_va_logit, logit_cal=cal_va_logit)
        top_w = {sub_names[i]: round(float(w[i]), 3) for i in np.argsort(-w) if w[i] >= 0.015}
        stack_results[label] = {
            "in_va_macro_rho": round(m_iv["macro_spearman"], 4),
            "in_va_weighted_rho": round(m_iv["weighted_spearman"], 4),
            "val_sub_rank": m_va,
            "val_sub_rank_locked_cal": m_va_rl,
            "weights": top_w,
        }
        print(
            f"  [{label:26s}] IN_VA rho={m_iv['macro_spearman']:.4f} | UNTOUCHED VAL_SUB: "
            f"rho={m_va['macro_spearman']:.4f} w_rho={m_va['weighted_spearman']:.4f} gap={m_va['gap_pair_acc']:.4f} "
            f"wAUC={m_va['within_assay_auc']:.4f} | cal_gAUC={m_va['cal_gAUC']:.4f} cal_LL={m_va['cal_LL']:.4f} cal_Br={m_va['cal_Br']:.4f}",
            flush=True,
        )
        print(f"      Rank-Locked Cal Score   : rho={m_va_rl['macro_spearman']:.4f} w_rho={m_va_rl['weighted_spearman']:.4f} wAUC={m_va_rl['within_assay_auc']:.4f} gAUC={m_va_rl['global_auc']:.4f}")
        print(f"      Weights (fit on IN_VA)  : {top_w}", flush=True)
        return sc_iv, sc_va

    idx_neural = [i for i, x in enumerate(rank_streams) if x[1] == "neural"]
    idx_gp = [i for i, x in enumerate(rank_streams) if x[1] == "gp"]
    idx_gbdt = [i for i, x in enumerate(rank_streams) if x[1] in ("gbdt", "gbdt_v2", "gbdt_v3", "mmp_gbdt")]
    idx_pw = [i for i, x in enumerate(rank_streams) if x[2]]
    idx_all = list(range(len(rank_streams)))

    _run_stack("STACK_NEURAL_ONLY", idx_neural)
    if idx_gp:
        _run_stack("STACK_GP_ONLY", idx_gp)
    if idx_gbdt:
        _run_stack("STACK_GBDT_MMP_ONLY", idx_gbdt)
    _run_stack("STACK_POINTWISE_ALL", idx_pw)
    sc_all_iv, sc_all_va = _run_stack("STACK_ALL_Z", idx_all, use_rank_blend=False)
    sc_allr_iv, sc_allr_va = _run_stack("STACK_ALL_Z_PLUS_RANK", idx_all, use_rank_blend=True)

    # Pure Binary Meta-Classifier summary
    m_bin_va = _eval_full(g_va, y_va, yb_va, va_bin_meta, logit_cal=va_bin_meta)
    stack_results["BINARY_META_LR"] = {"val_sub": m_bin_va}
    print(
        f"  [{'BINARY_META_LR':26s}] UNTOUCHED VAL_SUB: gAUC={m_bin_va['global_auc']:.4f} wAUC={m_bin_va['within_assay_auc']:.4f} "
        f"LL={m_bin_va['cal_LL']:.4f} Br={m_bin_va['cal_Br']:.4f} rho={m_bin_va['macro_spearman']:.4f}",
        flush=True,
    )

    # Ridge Meta-Stacker on assay-centered y_ac strictly inside IN_VA (checks linear regression vs simplex!)
    y_iv_ac = y_iv - pd.Series(y_iv).groupby(g_iv).transform("mean").to_numpy()
    ridge = Ridge(alpha=500.0)
    ridge.fit(iv_z[iv_elig], y_iv_ac[iv_elig])
    sc_ridge_iv = ridge.predict(iv_z).astype(np.float32)
    sc_ridge_va = ridge.predict(va_z).astype(np.float32)
    m_rg_va = _eval_full(g_va, y_va, yb_va, sc_ridge_va)
    stack_results["META_RIDGE_IN_VA"] = {"val_sub": m_rg_va}
    print(
        f"  [{'META_RIDGE_IN_VA':26s}] UNTOUCHED VAL_SUB: rho={m_rg_va['macro_spearman']:.4f} w_rho={m_rg_va['weighted_spearman']:.4f} "
        f"gap={m_rg_va['gap_pair_acc']:.4f} wAUC={m_rg_va['within_assay_auc']:.4f}",
        flush=True,
    )

    # Uncertainty-Gated Meta-Stacker (if GP std is available: blends GP vs Neural/MMP conditioned on gp_std!)
    if gp_std_iv is not None and idx_neural and idx_gp:
        # Build 3 family consensus scores (fit strictly on in_va!)
        iv_fam_n = iv_z[:, idx_neural].mean(axis=1)
        va_fam_n = va_z[:, idx_neural].mean(axis=1)
        iv_fam_g = iv_z[:, idx_gp].mean(axis=1)
        va_fam_g = va_z[:, idx_gp].mean(axis=1)
        iv_fam_t = iv_z[:, idx_gbdt].mean(axis=1) if idx_gbdt else iv_fam_n
        va_fam_t = va_z[:, idx_gbdt].mean(axis=1) if idx_gbdt else va_fam_n

        # Standardize gp_std strictly on in_va
        gs_mu, gs_sd = float(gp_std_iv.mean()), max(float(gp_std_iv.std()), 1e-6)
        u_iv = np.clip((gp_std_iv - gs_mu) / gs_sd, -3.0, 3.0)
        u_va = np.clip((gp_std_va - gs_mu) / gs_sd, -3.0, 3.0)
        X_ug_iv = np.column_stack([iv_z, iv_fam_n * u_iv, iv_fam_g * u_iv, iv_fam_t * u_iv])
        X_ug_va = np.column_stack([va_z, va_fam_n * u_va, va_fam_g * u_va, va_fam_t * u_va])
        rg_ug = Ridge(alpha=800.0).fit(X_ug_iv[iv_elig], y_iv_ac[iv_elig])
        sc_ug_va = rg_ug.predict(X_ug_va).astype(np.float32)
        m_ug_va = _eval_full(g_va, y_va, yb_va, sc_ug_va)
        stack_results["META_UNCERTAINTY_GATED"] = {"val_sub": m_ug_va}
        print(
            f"  [{'META_UNCERTAINTY_GATED':26s}] UNTOUCHED VAL_SUB: rho={m_ug_va['macro_spearman']:.4f} w_rho={m_ug_va['weighted_spearman']:.4f} "
            f"gap={m_ug_va['gap_pair_acc']:.4f} wAUC={m_ug_va['within_assay_auc']:.4f}",
            flush=True,
        )

    # Save final stack predictions & report!
    np.savez_compressed(
        STAGE8_DIR / "preds_stage8_stack_final.npz",
        val_stack_z=sc_all_va, val_stack_zr=sc_allr_va, val_bin_meta=va_bin_meta,
        in_va_stack_z=sc_all_iv, in_va_stack_zr=sc_allr_iv, in_va_bin_meta=iv_bin_meta,
    )
    write_json(
        STAGE8_DIR / "stage8_eval_stack_report.json",
        {"individual": indiv_results, "stacks": stack_results, "seconds": round(time.time() - t0, 1)},
    )
    print(f"\n[STAGE 8 EVAL + STACK COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
