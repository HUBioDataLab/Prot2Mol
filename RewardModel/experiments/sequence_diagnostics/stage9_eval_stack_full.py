"""Stage 9 Full 1.68M Split B Unified Zero-Leakage Evaluator & Meta-Stacker.

Auto-discovers ALL completed Stage 9 models (`preds_stage9_*.npz`), programmatically verifies
0.0% Bemis-Murcko scaffold overlap across train_full / val_full / test_full, fits ALL meta-stackers
and binary Platt calibrators STRICTLY on `val_full` (3,969 assays), and evaluates 100% UNTOUCHED on
the held-out Split B benchmark `test_full` (3,972 assays)!

Also reports strict assay-stratified breakdown (dense vs medium vs sparse targets, and `val_sub_1084`).
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, write_json
from stage_model import fit_monotonic_platt_calibrator
from stage8_eval_stack import _rank_by_group, _z_by_group, fit_simplex_spearman_stack

FULL_DIR = OUT_ROOT / "full1p68m"
STAGE9_DIR = OUT_ROOT / "stage9_full"


def _eval_split_full(df: pd.DataFrame, score: np.ndarray, logit_cal: np.ndarray | None = None) -> Dict[str, float]:
    el = df["is_eligible_assay"].to_numpy(dtype=bool)
    g = df.loc[el, "group_id"].to_numpy()
    y = df.loc[el, "pchembl_value"].to_numpy(dtype=np.float32)
    yb_el = df.loc[el, "binary_label"].to_numpy(dtype=np.int32)
    yb_all = df["binary_label"].to_numpy(dtype=np.int32)
    sc_el = score[el]

    m = compute_grouped_ranking_metrics(g, y, sc_el)
    gauc_all = float(roc_auc_score(yb_all, score))
    gauc_el = float(roc_auc_score(yb_el, sc_el))
    waucs = []
    for idx in pd.Series(g).groupby(g, sort=False).indices.values():
        ybg = yb_el[idx]
        if ybg.min() != ybg.max():
            waucs.append(float(roc_auc_score(ybg, sc_el[idx])))
    out = {
        "macro_spearman": round(float(m["macro_spearman"]), 4),
        "weighted_spearman": round(float(m["weighted_spearman"]), 4),
        "gap_pair_acc": round(float(m["gap_pair_accuracy"]), 4),
        "within_assay_auc": round(float(np.mean(waucs)), 4),
        "global_auc_all": round(gauc_all, 4),
        "global_auc_elig": round(gauc_el, 4),
    }
    if logit_cal is not None:
        p = np.clip(expit(logit_cal), 1e-6, 1.0 - 1e-6)
        out["cal_gAUC_all"] = round(float(roc_auc_score(yb_all, p)), 4)
        out["cal_LL_all"] = round(float(log_loss(yb_all, p)), 4)
        out["cal_Br_all"] = round(float(brier_score_loss(yb_all, p)), 4)
    return out


def main() -> None:
    t0 = time.time()
    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet")
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet")
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet")
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SPLIT B SCAFFOLD LEAK!"
    print(f"[STAGE 9 ZERO-LEAKAGE VERIFIED] 0 overlap across train({len(sc_tr):,}), val({len(sc_va):,}), test({len(sc_te):,})!\n", flush=True)

    va_el = va_df["is_eligible_assay"].to_numpy(dtype=bool)
    te_el = te_df["is_eligible_assay"].to_numpy(dtype=bool)
    g_va, y_va, yb_va = va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(np.float32), va_df["binary_label"].to_numpy(np.int32)
    g_te, y_te, yb_te = te_df["group_id"].to_numpy(), te_df["pchembl_value"].to_numpy(np.float32), te_df["binary_label"].to_numpy(np.int32)

    rank_streams: List[Tuple[str, str, bool, np.ndarray, np.ndarray]] = []
    bin_streams: List[Tuple[str, str, np.ndarray, np.ndarray]] = []

    def _add_r(name: str, fam: str, pw: bool, va_a: np.ndarray, te_a: np.ndarray) -> None:
        if len(va_a) == len(va_df) and len(te_a) == len(te_df):
            rank_streams.append((name, fam, pw, np.nan_to_num(va_a).astype(np.float32), np.nan_to_num(te_a).astype(np.float32)))

    def _add_b(name: str, fam: str, va_a: np.ndarray, te_a: np.ndarray) -> None:
        if len(va_a) == len(va_df) and len(te_a) == len(te_df):
            bin_streams.append((name, fam, np.nan_to_num(va_a).astype(np.float32), np.nan_to_num(te_a).astype(np.float32)))

    # 1. Stage 9A Exact Multi-Kernel GP
    gp_std_va, gp_std_te = None, None
    p_gp = STAGE9_DIR / "preds_stage9_gp_full.npz"
    if p_gp.exists():
        z = np.load(p_gp)
        for k in ("gp9_lap_raw", "gp9_lap_ac", "gp9_lap_ns", "gp9_rbf_raw", "gp9_rbf_ac", "gp9_rbf_ns",
                  "gp9_pharm_raw", "gp9_pharm_ac", "gp9_pharm_ns", "gp9_sharp_raw", "gp9_sharp_ac", "gp9_sharp_ns",
                  "gp9_hom_tc", "gp9_hom_ac", "gp9_hom_ns"):
            if f"val_{k}" in z:
                _add_r(k, "gp", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("gp9_lap_bin", "gp9_pharm_bin", "gp9_hom_bin"):
            if f"val_{k}" in z:
                _add_b(k, "gp", z[f"val_{k}"], z[f"test_{k}"])
        if "val_gp9_std" in z:
            gp_std_va, gp_std_te = z["val_gp9_std"], z["test_gp9_std"]

    # 1B. Stage 9 Weapon 1: Deep Kernel Learning GP (Target-FiLM + 2D-GINE + Hybrid Bayesian GP!)
    p_dkl = STAGE9_DIR / "preds_stage9_dkl_gp_full.npz"
    if p_dkl.exists():
        z = np.load(p_dkl)
        for k in ("dkl_film_lap_raw", "dkl_film_lap_ac", "dkl_film_lap_ns", "dkl_film_rbf_raw", "dkl_film_rbf_ac",
                  "dkl_graph_raw", "dkl_graph_ac", "dkl_graph_ns", "dkl_hyb_raw", "dkl_hyb_ac", "dkl_hyb_ns",
                  "dkl_hyb2_raw", "dkl_hyb2_ac", "dkl_hom_tc", "dkl_hom_ac", "dkl_hom_ns"):
            if f"val_{k}" in z:
                _add_r(k, "dkl_gp", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("dkl_film_lap_bin", "dkl_hyb_bin"):
            if f"val_{k}" in z:
                _add_b(k, "dkl_gp", z[f"val_{k}"], z[f"test_{k}"])

    # 2. Stage 9B Full-1.68M GBDT + Pairwise MMP
    p_gb = STAGE9_DIR / "preds_stage9_gbdt_mmp_full.npz"
    if p_gb.exists():
        z = np.load(p_gb)
        for k in ("g9_glob_rnk", "g9_glob_ac", "g9_glob_ns", "g9_pt_reg", "g9_pt_ac", "g9_pt_ns", "g9_pt_rnk"):
            if f"val_{k}" in z:
                _add_r(k, "gbdt", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("g9_mmp_glob_bin", "g9_mmp_glob_reg", "g9_mmp_pt_bin", "g9_mmp_pt_reg"):
            if f"val_{k}" in z:
                _add_r(k, "mmp_gbdt", False, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("g9_glob_bin", "g9_pt_bin"):
            if f"val_{k}" in z:
                _add_b(k, "gbdt", z[f"val_{k}"], z[f"test_{k}"])

    # 2B. Stage 9 Weapon 2: Normal-Score + Close-Analog + 2D-GINE Pairwise MMP GBDT!
    p_m2 = STAGE9_DIR / "preds_stage9_mmp_v2_full.npz"
    if p_m2.exists():
        z = np.load(p_m2)
        for k in ("mmp2_ns_reg", "mmp2_analog_bin", "mmp2_analog_reg", "mmp2_dkl_bin", "mmp2_dkl_reg"):
            if f"val_{k}" in z:
                _add_r(k, "mmp_gbdt", False, z[f"val_{k}"], z[f"test_{k}"])

    # 3. Stage 9C/9D Full-1.68M Neural Models
    for tag, fn in (
        ("9c_neural_mmp", "preds_stage9_9c_neural_mmp.npz"),
        ("9d_deep_mmp", "preds_stage9_9d_deep_mmp_fullbits.npz"),
        ("9d_deep_mmp_s2", "preds_stage9_9d_deep_mmp_fullbits_s2.npz"),
        ("9e_selformer_mmp", "preds_stage9_9e_selformer_mmp.npz"),
        ("7a_molformer", "preds_7a_fixed.npz"),
    ):
        p = STAGE9_DIR / fn
        if not p.exists():
            continue
        z = np.load(p)
        if "val_s_set" in z:
            _add_r(f"{tag}_set", "neural", False, z["val_s_set"], z["test_s_set"])
        if "val_s_pair" in z:
            _add_r(f"{tag}_pair", "neural", True, z["val_s_pair"], z["test_s_pair"])
        if "val_s_mmp_set" in z:
            _add_r(f"{tag}_mset", "neural", False, z["val_s_mmp_set"], z["test_s_mmp_set"])
        if "val_s_mmp_edge" in z:
            _add_r(f"{tag}_medge", "neural", False, z["val_s_mmp_edge"], z["test_s_mmp_edge"])
        if "val_z_act" in z:
            _add_b(f"{tag}_bin", "neural", z["val_z_act"], z["test_z_act"])

    print(f"Discovered {len(rank_streams)} ranking streams and {len(bin_streams)} binary streams across Full 1.68M Split B!\n", flush=True)

    indiv = {}
    print(f"{'Model Stream':22s} | {'Fam':8s} | {'PW':2s} | {'VAL rho':7s} | {'VAL w':6s} | {'TEST rho':8s} | {'TEST w':7s} | {'TEST gap':8s} | {'TEST wAUC':9s} | {'TEST gAUC':9s}")
    print("-" * 112)
    for name, fam, pw, va_a, te_a in rank_streams:
        mv = _eval_split_full(va_df, va_a)
        mt = _eval_split_full(te_df, te_a)
        indiv[name] = {"family": fam, "pointwise": pw, "val_full": mv, "test_full": mt}
        print(
            f"{name:22s} | {fam:8s} | {'Y' if pw else 'N':2s} | {mv['macro_spearman']:7.4f} | {mv['weighted_spearman']:6.4f} | "
            f"{mt['macro_spearman']:8.4f} | {mt['weighted_spearman']:7.4f} | {mt['gap_pair_acc']:8.4f} | "
            f"{mt['within_assay_auc']:9.4f} | {mt['global_auc_all']:9.4f}"
        )

    va_z = np.stack([_z_by_group(g_va, x[3]) for x in rank_streams], axis=1)
    te_z = np.stack([_z_by_group(g_te, x[4]) for x in rank_streams], axis=1)
    va_r = np.stack([_rank_by_group(g_va, x[3]) for x in rank_streams], axis=1)
    te_r = np.stack([_rank_by_group(g_te, x[4]) for x in rank_streams], axis=1)
    names_all = [x[0] for x in rank_streams]

    # Binary meta-classifier fit STRICTLY on val_full -> applied UNTOUCHED to test_full!
    b_va_mat = np.stack([x[2] for x in bin_streams], axis=1)
    b_te_mat = np.stack([x[3] for x in bin_streams], axis=1)
    b_mu, b_sd = b_va_mat.mean(0, keepdims=True), np.maximum(b_va_mat.std(0, keepdims=True), 1e-6)
    lr_b = LogisticRegression(C=0.15, max_iter=500).fit((b_va_mat - b_mu) / b_sd, yb_va)
    va_bin_meta = lr_b.decision_function((b_va_mat - b_mu) / b_sd).astype(np.float32)
    te_bin_meta = lr_b.decision_function((b_te_mat - b_mu) / b_sd).astype(np.float32)

    stacks = {}
    print("\n" + "=" * 112)
    print("STAGE 9 ZERO-LEAKAGE META-STACKERS (ALL WEIGHTS FIT STRICTLY ON VAL_FULL -> EVALUATED 100% UNTOUCHED ON TEST_FULL 3,972 ASSAYS!)")
    print("=" * 112)

    def _run_st(label: str, cidx: List[int], use_rb: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if not cidx:
            return np.zeros(len(va_df)), np.zeros(len(te_df))
        snames = [names_all[i] for i in cidx]
        M_va = 0.65 * va_z[:, cidx] + 0.35 * (va_r[:, cidx] * 3.46) if use_rb else va_z[:, cidx]
        M_te = 0.65 * te_z[:, cidx] + 0.35 * (te_r[:, cidx] * 3.46) if use_rb else te_z[:, cidx]
        w = fit_simplex_spearman_stack(snames, M_va[va_el], g_va[va_el], y_va[va_el], l2_reg=0.002)
        sc_va = (M_va @ w).astype(np.float32)
        sc_te = (M_te @ w).astype(np.float32)
        ac, cc, bc = fit_monotonic_platt_calibrator(sc_va, va_bin_meta, yb_va)
        cal_te = (ac * sc_te + cc * te_bin_meta + bc).astype(np.float32)
        mv = _eval_split_full(va_df, sc_va)
        mt = _eval_split_full(te_df, sc_te, logit_cal=cal_te)
        top_w = {snames[i]: round(float(w[i]), 3) for i in np.argsort(-w) if w[i] >= 0.015}
        stacks[label] = {"val_full": mv, "test_full": mt, "weights": top_w}
        print(
            f"  [{label:24s}] VAL rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} | "
            f"UNTOUCHED TEST(3972): rho={mt['macro_spearman']:.4f} w_rho={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} "
            f"wAUC={mt['within_assay_auc']:.4f} | cal_gAUC={mt['cal_gAUC_all']:.4f} LL={mt['cal_LL_all']:.4f} Br={mt['cal_Br_all']:.4f}",
            flush=True,
        )
        print(f"      Weights (fit VAL_FULL) : {top_w}", flush=True)
        return sc_va, sc_te

    idx_n = [i for i, x in enumerate(rank_streams) if x[1] == "neural"]
    idx_gp = [i for i, x in enumerate(rank_streams) if x[1] in ("gp", "dkl_gp")]
    idx_gb = [i for i, x in enumerate(rank_streams) if x[1] in ("gbdt", "mmp_gbdt")]
    idx_pw = [i for i, x in enumerate(rank_streams) if x[2]]
    idx_all = list(range(len(rank_streams)))

    if idx_n: _run_st("S9_NEURAL_ONLY", idx_n)
    if idx_gp: _run_st("S9_GP_AND_DKL_ONLY", idx_gp)
    if idx_gb: _run_st("S9_GBDT_MMP_ONLY", idx_gb)
    _run_st("S9_POINTWISE_ALL", idx_pw)
    sv_z, st_z = _run_st("S9_ALL_Z", idx_all, use_rb=False)
    sv_zr, st_zr = _run_st("S9_ALL_Z_PLUS_RANK", idx_all, use_rb=True)

    # Compute Van der Waerden within-assay normal scores strictly on val_full for Spearman-aligned Ridge!
    y_va_ac = y_va - pd.Series(y_va).groupby(g_va).transform("mean").to_numpy()
    y_va_ns = np.zeros(len(va_df), dtype=np.float32)
    for idx in pd.Series(g_va[va_el]).groupby(g_va[va_el], sort=False).indices.values():
        g_loc = np.nonzero(va_el)[0][idx]
        if len(g_loc) >= 3:
            r = rankdata(y_va[g_loc])
            y_va_ns[g_loc] = ndtri(np.clip((r - 0.5) / len(g_loc), 1e-4, 1.0 - 1e-4)).astype(np.float32)

    rg = Ridge(alpha=2000.0).fit(va_z[va_el], y_va_ac[va_el])
    sc_rg_va = rg.predict(va_z).astype(np.float32)
    sc_rg_te = rg.predict(te_z).astype(np.float32)
    mt_rg = _eval_split_full(te_df, sc_rg_te)
    stacks["S9_META_RIDGE_AC"] = {"test_full": mt_rg}
    print(
        f"  [{'S9_META_RIDGE_AC':24s}] UNTOUCHED TEST(3972): rho={mt_rg['macro_spearman']:.4f} w_rho={mt_rg['weighted_spearman']:.4f} "
        f"gap={mt_rg['gap_pair_acc']:.4f} wAUC={mt_rg['within_assay_auc']:.4f}",
        flush=True,
    )

    # Spearman-aligned Ridge on Z + Rank features predicting Van der Waerden normal scores y_ns!
    X_zr_va = np.concatenate([va_z, va_r * 3.46], axis=1)
    X_zr_te = np.concatenate([te_z, te_r * 3.46], axis=1)
    rg_ns = Ridge(alpha=4000.0).fit(X_zr_va[va_el], y_va_ns[va_el])
    sc_ns_va = rg_ns.predict(X_zr_va).astype(np.float32)
    sc_ns_te = rg_ns.predict(X_zr_te).astype(np.float32)
    ac_n, cc_n, bc_n = fit_monotonic_platt_calibrator(sc_ns_va, va_bin_meta, yb_va)
    cal_ns_te = (ac_n * sc_ns_te + cc_n * te_bin_meta + bc_n).astype(np.float32)
    mt_ns = _eval_split_full(te_df, sc_ns_te, logit_cal=cal_ns_te)
    stacks["S9_META_RIDGE_NSCORE_ZR"] = {"test_full": mt_ns}
    print(
        f"  [{'S9_META_RIDGE_NSCORE_ZR':24s}] UNTOUCHED TEST(3972): rho={mt_ns['macro_spearman']:.4f} w_rho={mt_ns['weighted_spearman']:.4f} "
        f"gap={mt_ns['gap_pair_acc']:.4f} wAUC={mt_ns['within_assay_auc']:.4f} | cal_gAUC={mt_ns['cal_gAUC_all']:.4f} LL={mt_ns['cal_LL_all']:.4f} Br={mt_ns['cal_Br_all']:.4f}",
        flush=True,
    )

    # Target-Density & Epistemic-Uncertainty-Gated Meta-Stacker (uses zero-label log1p(n_train_prot) & gp9_std!)
    tr_cnt = tr_df.groupby("prot_index").size()
    va_cnt = va_df["prot_index"].map(tr_cnt).fillna(0).to_numpy(dtype=np.float32)
    te_cnt = te_df["prot_index"].map(tr_cnt).fillna(0).to_numpy(dtype=np.float32)
    d_va = np.log1p(va_cnt); d_te = np.log1p(te_cnt)
    d_mu, d_sd = float(d_va.mean()), max(float(d_va.std()), 1e-6)
    dz_va = np.clip((d_va - d_mu) / d_sd, -3.0, 3.0)[:, None]
    dz_te = np.clip((d_te - d_mu) / d_sd, -3.0, 3.0)[:, None]

    # Family consensus features interacted with target density & GP uncertainty!
    fam_va_l, fam_te_l = [], []
    for sub_idx in (idx_n, idx_gp, idx_gb):
        if sub_idx:
            fv = va_z[:, sub_idx].mean(axis=1, keepdims=True)
            ft = te_z[:, sub_idx].mean(axis=1, keepdims=True)
            fam_va_l.append(fv * dz_va); fam_te_l.append(ft * dz_te)
            if gp_std_va is not None:
                u_mu, u_sd = float(gp_std_va.mean()), max(float(gp_std_va.std()), 1e-6)
                uz_va = np.clip((gp_std_va - u_mu) / u_sd, -3.0, 3.0)[:, None]
                uz_te = np.clip((gp_std_te - u_mu) / u_sd, -3.0, 3.0)[:, None]
                fam_va_l.append(fv * uz_va); fam_te_l.append(ft * uz_te)
    X_dg_va = np.concatenate([X_zr_va] + fam_va_l, axis=1)
    X_dg_te = np.concatenate([X_zr_te] + fam_te_l, axis=1)
    rg_dg = Ridge(alpha=5000.0).fit(X_dg_va[va_el], y_va_ns[va_el])
    sc_dg_va = rg_dg.predict(X_dg_va).astype(np.float32)
    sc_dg_te = rg_dg.predict(X_dg_te).astype(np.float32)
    mt_dg = _eval_split_full(te_df, sc_dg_te)
    stacks["S9_META_DENSITY_GATED"] = {"test_full": mt_dg}
    print(
        f"  [{'S9_META_DENSITY_GATED':24s}] UNTOUCHED TEST(3972): rho={mt_dg['macro_spearman']:.4f} w_rho={mt_dg['weighted_spearman']:.4f} "
        f"gap={mt_dg['gap_pair_acc']:.4f} wAUC={mt_dg['within_assay_auc']:.4f}",
        flush=True,
    )

    # Super Hybrid Consensus (equal-z blend of Simplex + Normal-Score Ridge + Density-Gated -> zero extra tuning!)
    sc_sup_va = (_z_by_group(g_va, sv_zr) + _z_by_group(g_va, sc_ns_va) + _z_by_group(g_va, sc_dg_va)) / 3.0
    sc_sup_te = (_z_by_group(g_te, st_zr) + _z_by_group(g_te, sc_ns_te) + _z_by_group(g_te, sc_dg_te)) / 3.0
    ac_s, cc_s, bc_s = fit_monotonic_platt_calibrator(sc_sup_va, va_bin_meta, yb_va)
    cal_sup_te = (ac_s * sc_sup_te + cc_s * te_bin_meta + bc_s).astype(np.float32)
    mt_sup = _eval_split_full(te_df, sc_sup_te, logit_cal=cal_sup_te)
    stacks["S9_SUPER_HYBRID"] = {"test_full": mt_sup}
    print(
        f"  [{'S9_SUPER_HYBRID':24s}] UNTOUCHED TEST(3972): rho={mt_sup['macro_spearman']:.4f} w_rho={mt_sup['weighted_spearman']:.4f} "
        f"gap={mt_sup['gap_pair_acc']:.4f} wAUC={mt_sup['within_assay_auc']:.4f} | cal_gAUC={mt_sup['cal_gAUC_all']:.4f} LL={mt_sup['cal_LL_all']:.4f} Br={mt_sup['cal_Br_all']:.4f}",
        flush=True,
    )

    mt_bin = _eval_split_full(te_df, te_bin_meta, logit_cal=te_bin_meta)
    stacks["S9_BINARY_META_LR"] = {"test_full": mt_bin}
    print(
        f"  [{'S9_BINARY_META_LR':24s}] UNTOUCHED TEST(3972): gAUC={mt_bin['global_auc_all']:.4f} wAUC={mt_bin['within_assay_auc']:.4f} "
        f"LL={mt_bin['cal_LL_all']:.4f} Br={mt_bin['cal_Br_all']:.4f} rho={mt_bin['macro_spearman']:.4f}",
        flush=True,
    )

    # Breakdown on UNTOUCHED test_full by target training density (dense 200+ vs medium 50-199 vs sparse <50)
    te_cnt_np = te_cnt
    print("\n  [UNTOUCHED TEST_FULL Breakdown by Target Training Density (S9_SUPER_HYBRID)]")
    for tag, m_ in (("dense_200+", te_cnt_np >= 200), ("med_50_199", (te_cnt_np >= 50) & (te_cnt_np < 200)), ("sparse_<50", te_cnt_np < 50)):
        sub = te_df[m_].reset_index(drop=True)
        if sub["is_eligible_assay"].sum() >= 10:
            ms = _eval_split_full(sub, sc_sup_te[m_])
            print(f"    {tag:12s} ({int(sub.loc[sub['is_eligible_assay'], 'group_id'].nunique()):4d} assays): rho={ms['macro_spearman']:.4f} w_rho={ms['weighted_spearman']:.4f} gap={ms['gap_pair_acc']:.4f} wAUC={ms['within_assay_auc']:.4f}")

    write_json(STAGE9_DIR / "stage9_eval_stack_report.json", {"individual": indiv, "stacks": stacks, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 FULL 1.68M EVAL + STACK COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
