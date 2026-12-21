"""Stage 8 Wave-2.5 Breakthroughs (Strictly Zero-Leakage, Fit ONLY on in_tr!):

Directly exploits two major empirical discoveries from Wave-2:
  Discovery A: `in_tr` kNN retrieval has closer cousin scaffolds (`sim=0.888`) than Split B val (`0.806`),
               so per-target GBDTs WITH kNN over-relied on kNN (`0.162` vs `0.191`). Removing kNN and
               upgrading to ALL 7 pure 2D chemistry views (+ Van der Waerden normal scores!) eliminates shift!
  Discovery B: Antisymmetric Pairwise MMP Difference GBDT (`x_i - x_j`) was our biggest breakout (`w_rho=0.244`,
               `gap=0.681`) because subtracting cancels out the unseen novel scaffold `S_new`!

Builds FOUR new strictly zero-leakage orthogonal engines:
  1. Upgraded Multi-Kernel GP v2: Matern-1/2 (Laplacian) chemical-cliff kernel + Binary/Count Tanimoto
     + Cubic interaction kernel `K^3` on `y_raw`, `y_ac`, and `y_ns` (within-assay normal scores).
  2. Pure-7-View Chemistry Per-Target GBDTs (ZERO kNN!): reg + y_ac + y_ns + rank + binary across all 7 views.
  3. Pure-Chemistry Global Pairwise MMP Difference GBDT (2.0M pairs, depth=9, ALL 242 ChemPlus + 160 FP SVD deltas, ZERO kNN!).
  4. PER-TARGET Bespoke Antisymmetric Pairwise MMP Difference GBDTs (160 target-specific R-group SAR difference engines!).
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, write_json
from stage8_gp_kernel import _solve_gp_multi, _tanimoto_kernel
from stage8_prep import assert_stage8_gpu_free

SCALE_DIR = OUT_ROOT / "scale619k"
STAGE13_DIR = OUT_ROOT / "stage1_3"
STAGE8_DIR = OUT_ROOT / "stage8"


def _z_by_group(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr)
    mu = s.groupby(gids).transform("mean").to_numpy()
    sd = s.groupby(gids).transform("std").to_numpy()
    return (arr - mu) / np.where(sd > 1e-6, sd, 1.0)


def _laplacian_kernel(A: torch.Tensor, B: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Matern-1/2 / Laplacian PSD kernel exp(-||a-b||_1 / (sigma * D)) - sharper on chemical activity cliffs!"""
    d = float(A.shape[1])
    dist1 = torch.cdist(A, B, p=1.0)
    return torch.exp(-dist1 / (sigma * d))


def _eval_print(name: str, g_va: np.ndarray, y_va: np.ndarray, yb_va: np.ndarray, sc: np.ndarray, res: Dict) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    device = torch.device("cuda:0")
    t0 = time.time()

    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")
    va_df = pd.read_parquet(SCALE_DIR / "val_619k.parquet")
    mol_scaf_id = np.load(STAGE8_DIR / "mol_scaf_id.npy")

    in_tr_m = (~tr_df["is_inner_val"]).to_numpy(dtype=bool)
    in_va_m = tr_df["is_inner_val"].to_numpy(dtype=bool)
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)

    tr_all = tr_df[in_tr_m].copy().reset_index(drop=True)
    tr_elig = tr_df[in_tr_m & elig_m].copy().reset_index(drop=True)
    in_va = tr_df[in_va_m].copy().reset_index(drop=True)

    # STRICT ZERO-LEAKAGE CHECK
    sc_tr = set(mol_scaf_id[tr_all["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_iv = set(mol_scaf_id[in_va["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_iv) == 0 and len(sc_tr & sc_va) == 0, "SCAFFOLD LEAK!"
    print(f"[Stage8 V3] Zero-Leakage Verified: 0 scaffold overlap! Loading 7-view pure chemistry...", flush=True)

    # Assay-centered + Van der Waerden within-assay normal-scores strictly inside in_tr
    tr_elig["y_ac"] = tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")
    y_ns = np.zeros(len(tr_elig), dtype=np.float32)
    yv_el = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    for idx in pd.Series(tr_elig["group_id"].to_numpy()).groupby(tr_elig["group_id"].to_numpy(), sort=False).indices.values():
        if len(idx) >= 3:
            r = rankdata(yv_el[idx])
            y_ns[idx] = ndtri(np.clip((r - 0.5) / len(idx), 1e-4, 1.0 - 1e-4)).astype(np.float32)
    tr_elig["y_ns"] = y_ns

    rdkit = np.load(STAGE8_DIR / "rdkit210_z.npy").astype(np.float32)
    cplus = np.load(STAGE8_DIR / "chem_plus_z.npy").astype(np.float32)
    fcfp4 = np.load(STAGE8_DIR / "fcfp4.npy")
    fcfp6 = np.load(STAGE8_DIR / "fcfp6.npy")
    ecfp4 = np.load(STAGE8_DIR / "ecfp4.npy")
    atm = np.load(STAGE8_DIR / "ap_tt_maccs.npy")
    rdkp = np.load(STAGE8_DIR / "rdkpath.npy")
    gobbi = np.load(STAGE8_DIR / "gobbi2d.npy")

    prot_esm = np.load(STAGE13_DIR / "prot_mean_esm150.npy").astype(np.float32)
    prot_esm = prot_esm / np.maximum(np.linalg.norm(prot_esm, axis=1, keepdims=True), 1e-6)
    esm_svd = TruncatedSVD(n_components=48, random_state=SEED).fit_transform(prot_esm).astype(np.float32)

    iv_m = in_va["mol_index"].to_numpy(dtype=np.int64)
    iv_p = in_va["prot_index"].to_numpy(dtype=np.int64)
    va_m = va_df["mol_index"].to_numpy(dtype=np.int64)
    va_p = va_df["prot_index"].to_numpy(dtype=np.int64)
    g_va = va_df["group_id"].to_numpy()
    y_va = va_df["pchembl_value"].to_numpy(dtype=np.float32)
    yb_va = va_df["binary_label"].to_numpy(dtype=np.int32)

    preds_iv: Dict[str, np.ndarray] = {}
    preds_va: Dict[str, np.ndarray] = {}
    res: Dict[str, Dict] = {}

    # =========================================================================
    # ENGINE 1: Upgraded GP v2 (Laplacian/Matern-1/2 Cliff Kernel + Binary Tanimoto + Cubic K^3!)
    # =========================================================================
    t1 = time.time()
    print("\n[Engine 1/4] Solving Exact GP v2 (Laplacian Matern-1/2 + Binary/Count Tanimoto + Cubic K^3)...", flush=True)
    cont_all = np.concatenate([rdkit, cplus], axis=1)
    lf4 = np.log1p(fcfp4.astype(np.float32))
    lf6 = np.log1p(fcfp6.astype(np.float32))
    le4 = np.log1p(ecfp4.astype(np.float32))
    lat = np.log1p(atm.astype(np.float32))
    lrp = np.log1p(rdkp.astype(np.float32))
    lgb = np.log1p(gobbi.astype(np.float32))

    # Pre-aggregate per target
    agg_all = {}
    for pid, grp in tr_all.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(y_raw=("pchembl_value", "mean"), n_obs=("pchembl_value", "size")).reset_index()
        agg_all[int(pid)] = (g["mol_index"].to_numpy(np.int64), g["y_raw"].to_numpy(np.float32), g["n_obs"].to_numpy(np.float32))
    agg_el = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(y_ac=("y_ac", "mean"), y_ns=("y_ns", "mean"), n_obs=("y_ac", "size")).reset_index()
        agg_el[int(pid)] = (g["mol_index"].to_numpy(np.int64), g["y_ac"].to_numpy(np.float32), g["y_ns"].to_numpy(np.float32), g["n_obs"].to_numpy(np.float32))

    for k in ("gp2_lap_raw", "gp2_lap_ac", "gp2_lap_ns", "gp2_cub_raw", "gp2_cub_ac", "gp2_bin_raw", "gp2_bin_ac"):
        preds_iv[k] = np.zeros(len(in_va), dtype=np.float32)
        preds_va[k] = np.zeros(len(va_df), dtype=np.float32)

    @torch.no_grad()
    def _gp2_k(mA: np.ndarray, mB: np.ndarray, same: bool = False):
        cA = torch.from_numpy(cont_all[mA]).to(device)
        cB = cA if same else torch.from_numpy(cont_all[mB]).to(device)
        k_lap = _laplacian_kernel(cA, cB, sigma=1.1)

        f4A = torch.from_numpy(lf4[mA]).to(device); f4B = f4A if same else torch.from_numpy(lf4[mB]).to(device)
        f6A = torch.from_numpy(lf6[mA]).to(device); f6B = f6A if same else torch.from_numpy(lf6[mB]).to(device)
        e4A = torch.from_numpy(le4[mA]).to(device); e4B = e4A if same else torch.from_numpy(le4[mB]).to(device)
        gbA = torch.from_numpy(lgb[mA]).to(device); gbB = gbA if same else torch.from_numpy(lgb[mB]).to(device)
        atA = torch.from_numpy(lat[mA]).to(device); atB = atA if same else torch.from_numpy(lat[mB]).to(device)
        rpA = torch.from_numpy(lrp[mA]).to(device); rpB = rpA if same else torch.from_numpy(lrp[mB]).to(device)

        k_cnt = (
            0.20 * _tanimoto_kernel(f4A, f4B) + 0.11 * _tanimoto_kernel(f6A, f6B)
            + 0.15 * _tanimoto_kernel(e4A, e4B) + 0.15 * _tanimoto_kernel(gbA, gbB)
            + 0.12 * _tanimoto_kernel(atA, atB) + 0.09 * _tanimoto_kernel(rpA, rpB) + 0.18 * k_lap
        )
        # Classical binary Jaccard/Tanimoto kernel (>0 bits)!
        k_bin = (
            0.25 * _tanimoto_kernel((f4A > 0).float(), (f4B > 0).float())
            + 0.15 * _tanimoto_kernel((f6A > 0).float(), (f6B > 0).float())
            + 0.20 * _tanimoto_kernel((e4A > 0).float(), (e4B > 0).float())
            + 0.20 * _tanimoto_kernel((gbA > 0).float(), (gbB > 0).float())
            + 0.20 * k_lap
        )
        k_cub = k_cnt * k_cnt * k_cnt
        return k_cnt, k_bin, k_cub

    with torch.no_grad():
        for pid in range(160):
            im = np.nonzero(iv_p == pid)[0]
            vm = np.nonzero(va_p == pid)[0]
            if pid not in agg_all or (len(im) == 0 and len(vm) == 0):
                continue
            q_m = np.concatenate([iv_m[im], va_m[vm]])
            n_im = len(im)

            mids, yr, nobs = agg_all[pid]
            if len(mids) > 20000:
                sel = np.argsort(-nobs)[:20000]
                mids, yr, nobs = mids[sel], yr[sel], nobs[sel]
            mu_r = float(yr.mean())
            Y = torch.from_numpy((yr - mu_r)[:, None]).to(device)
            nw = torch.from_numpy(1.0 / np.sqrt(np.maximum(nobs, 1.0))).to(device)
            K1, K2, K3 = _gp2_k(mids, mids, same=True)
            Q1, Q2, Q3 = _gp2_k(q_m, mids, same=False)
            p1, _ = _solve_gp_multi(K1, Q1, Y, 0.22 * nw)
            p2, _ = _solve_gp_multi(K2, Q2, Y, 0.25 * nw)
            p3, _ = _solve_gp_multi(K3, Q3, Y, 0.12 * nw)
            p1, p2, p3 = p1.cpu().numpy()[:, 0] + mu_r, p2.cpu().numpy()[:, 0] + mu_r, p3.cpu().numpy()[:, 0] + mu_r
            if n_im > 0:
                preds_iv["gp2_lap_raw"][im] = p1[:n_im]; preds_iv["gp2_bin_raw"][im] = p2[:n_im]; preds_iv["gp2_cub_raw"][im] = p3[:n_im]
            if len(vm) > 0:
                preds_va["gp2_lap_raw"][vm] = p1[n_im:]; preds_va["gp2_bin_raw"][vm] = p2[n_im:]; preds_va["gp2_cub_raw"][vm] = p3[n_im:]
            del K1, K2, K3, Q1, Q2, Q3

            if pid in agg_el and len(agg_el[pid][0]) >= 10:
                ma, yac, ynsa, na = agg_el[pid]
                if len(ma) > 20000:
                    sel = np.argsort(-na)[:20000]
                    ma, yac, ynsa, na = ma[sel], yac[sel], ynsa[sel], na[sel]
                Ya = torch.from_numpy(np.stack([yac, ynsa], axis=1)).to(device)
                nwa = torch.from_numpy(1.0 / np.sqrt(np.maximum(na, 1.0))).to(device)
                K1, K2, K3 = _gp2_k(ma, ma, same=True)
                Q1, Q2, Q3 = _gp2_k(q_m, ma, same=False)
                pa1, _ = _solve_gp_multi(K1, Q1, Ya, 0.26 * nwa)
                pa2, _ = _solve_gp_multi(K2, Q2, Ya[:, :1], 0.28 * nwa)
                pa3, _ = _solve_gp_multi(K3, Q3, Ya[:, :1], 0.15 * nwa)
                pa1, pa2, pa3 = pa1.cpu().numpy(), pa2.cpu().numpy()[:, 0], pa3.cpu().numpy()[:, 0]
                if n_im > 0:
                    preds_iv["gp2_lap_ac"][im] = pa1[:n_im, 0]; preds_iv["gp2_lap_ns"][im] = pa1[:n_im, 1]
                    preds_iv["gp2_bin_ac"][im] = pa2[:n_im]; preds_iv["gp2_cub_ac"][im] = pa3[:n_im]
                if len(vm) > 0:
                    preds_va["gp2_lap_ac"][vm] = pa1[n_im:, 0]; preds_va["gp2_lap_ns"][vm] = pa1[n_im:, 1]
                    preds_va["gp2_bin_ac"][vm] = pa2[n_im:]; preds_va["gp2_cub_ac"][vm] = pa3[n_im:]
                del K1, K2, K3, Q1, Q2, Q3

    del lf4, lf6, le4, lat, lrp, lgb, cont_all
    torch.cuda.empty_cache()
    print(f"  [Engine 1 GP v2] done in {time.time() - t1:.1f}s!", flush=True)
    for k in ("gp2_lap_raw", "gp2_lap_ac", "gp2_lap_ns", "gp2_cub_raw", "gp2_cub_ac", "gp2_bin_raw", "gp2_bin_ac"):
        _eval_print(k, g_va, y_va, yb_va, preds_va[k], res)

    # Fit richer FP SVDs strictly on unique in_tr molecules!
    t_svd = time.time()
    in_tr_mids = np.unique(tr_all["mol_index"].to_numpy(dtype=np.int64))
    rng = np.random.default_rng(SEED + 33)
    fit_mids = in_tr_mids if len(in_tr_mids) <= 90000 else rng.choice(in_tr_mids, 90000, replace=False)
    svd_ph = TruncatedSVD(n_components=96, random_state=SEED).fit(
        np.log1p(np.concatenate([fcfp4[fit_mids], fcfp6[fit_mids], gobbi[fit_mids]], axis=1).astype(np.float32))
    )
    svd_sb = TruncatedSVD(n_components=64, random_state=SEED).fit(
        np.log1p(np.concatenate([ecfp4[fit_mids], atm[fit_mids, :512], rdkp[fit_mids]], axis=1).astype(np.float32))
    )
    n_mol = len(rdkit)
    mol_ph96 = np.zeros((n_mol, 96), dtype=np.float32)
    mol_sb64 = np.zeros((n_mol, 64), dtype=np.float32)
    for s0 in range(0, n_mol, 40000):
        s1 = min(s0 + 40000, n_mol)
        mol_ph96[s0:s1] = svd_ph.transform(np.log1p(np.concatenate([fcfp4[s0:s1], fcfp6[s0:s1], gobbi[s0:s1]], axis=1).astype(np.float32)))
        mol_sb64[s0:s1] = svd_sb.transform(np.log1p(np.concatenate([ecfp4[s0:s1], atm[s0:s1, :512], rdkp[s0:s1]], axis=1).astype(np.float32)))
    print(f"[SVD 96+64] Fit strictly on in_tr in {time.time() - t_svd:.1f}s", flush=True)

    # =========================================================================
    # ENGINE 2: Pure-7-View Chemistry Per-Target GBDTs (ZERO kNN -> ZERO covariate shift!)
    # =========================================================================
    t2 = time.time()
    print("\n[Engine 2/4] Training Pure-7-View Per-Target GBDTs (ZERO kNN!)...", flush=True)

    def build_X_pure7(mids: np.ndarray) -> np.ndarray:
        return np.concatenate([
            rdkit[mids],
            cplus[mids],
            mol_ph96[mids],
            mol_sb64[mids],
            fcfp4[mids].astype(np.float32),
            gobbi[mids, :512].astype(np.float32),
            ecfp4[mids, :512].astype(np.float32),
            atm[mids, :512].astype(np.float32),
            rdkp[mids, :256].astype(np.float32),
        ], axis=1)

    def run_pt_pure(src_df: pd.DataFrame, obj: str, ycol: str, n_est: int = 380) -> Tuple[np.ndarray, np.ndarray]:
        tx = time.time()
        sp, sm, sy, sg = src_df["prot_index"].to_numpy(np.int64), src_df["mol_index"].to_numpy(np.int64), src_df[ycol].to_numpy(np.float32), src_df["group_id"].to_numpy()
        p_iv = np.zeros(len(in_va), dtype=np.float32)
        p_va = np.zeros(len(va_df), dtype=np.float32)
        for pid in range(160):
            tm, im, vm = np.nonzero(sp == pid)[0], np.nonzero(iv_p == pid)[0], np.nonzero(va_p == pid)[0]
            if len(tm) < 5 or (len(im) == 0 and len(vm) == 0):
                continue
            X_tr, y_tr = build_X_pure7(sm[tm]), sy[tm]
            params = {
                "objective": obj, "tree_method": "hist", "device": "cuda",
                "max_depth": 6, "learning_rate": 0.04, "subsample": 0.8,
                "colsample_bytree": 0.35, "min_child_weight": 6, "reg_lambda": 8.0, "seed": SEED + 7,
            }
            if obj == "rank:pairwise":
                gs = sg[tm]; ord_ = np.argsort(gs, kind="stable")
                X_tr, y_tr = X_tr[ord_], y_tr[ord_]
                _, fi, cnt = np.unique(gs[ord_], return_index=True, return_counts=True)
                dtr = xgb.DMatrix(X_tr, label=y_tr); dtr.set_group(cnt[np.argsort(fi)])
            else:
                dtr = xgb.DMatrix(X_tr, label=y_tr)
            bst = xgb.train(params, dtr, num_boost_round=n_est, verbose_eval=False)
            if len(im) > 0:
                p_iv[im] = bst.predict(xgb.DMatrix(build_X_pure7(iv_m[im])), output_margin=(obj == "binary:logistic"))
            if len(vm) > 0:
                p_va[vm] = bst.predict(xgb.DMatrix(build_X_pure7(va_m[vm])), output_margin=(obj == "binary:logistic"))
        print(f"  [PT-Pure7 {obj}/{ycol}] done in {time.time() - tx:.1f}s", flush=True)
        return p_iv, p_va

    for tag, sdf, obj, yc, ne in (
        ("v3_pt_reg", tr_all, "reg:squarederror", "pchembl_value", 380),
        ("v3_pt_ac", tr_elig, "reg:squarederror", "y_ac", 380),
        ("v3_pt_ns", tr_elig, "reg:squarederror", "y_ns", 380),
        ("v3_pt_rnk", tr_elig, "rank:pairwise", "pchembl_value", 380),
        ("v3_pt_bin", tr_all, "binary:logistic", "binary_label", 350),
    ):
        piv, pva = run_pt_pure(sdf, obj, yc, ne)
        preds_iv[tag], preds_va[tag] = piv, pva
        _eval_print(tag, g_va, y_va, yb_va, pva, res)

    # =========================================================================
    # ENGINE 3: PURE-CHEMISTRY GLOBAL PAIRWISE MMP DIFFERENCE GBDT (2.0M pairs, depth=9, ZERO kNN!)
    # =========================================================================
    t3 = time.time()
    print("\n[Engine 3/4] Training Pure-Chemistry Global Pairwise MMP GBDT (2.0M pairs, depth=9, ZERO kNN!)...", flush=True)
    u_ph = mol_ph96 / np.maximum(np.linalg.norm(mol_ph96, axis=1, keepdims=True), 1e-6)
    u_sb = mol_sb64 / np.maximum(np.linalg.norm(mol_sb64, axis=1, keepdims=True), 1e-6)
    u_rk = rdkit / np.maximum(np.linalg.norm(rdkit, axis=1, keepdims=True), 1e-6)
    u_cp = cplus / np.maximum(np.linalg.norm(cplus, axis=1, keepdims=True), 1e-6)
    top32_rdk = np.argsort(-rdkit[in_tr_mids].std(axis=0))[:32]

    el_m = tr_elig["mol_index"].to_numpy(np.int64)
    el_p = tr_elig["prot_index"].to_numpy(np.int64)
    el_y = tr_elig["pchembl_value"].to_numpy(np.float32)
    el_g = tr_elig["group_id"].to_numpy()

    def build_pair_pure_glob(mi: np.ndarray, mj: np.ndarray, pids: np.ndarray) -> np.ndarray:
        s_ph = (u_ph[mi] * u_ph[mj]).sum(axis=1, keepdims=True)
        s_sb = (u_sb[mi] * u_sb[mj]).sum(axis=1, keepdims=True)
        s_rk = (u_rk[mi] * u_rk[mj]).sum(axis=1, keepdims=True)
        s_cp = (u_cp[mi] * u_cp[mj]).sum(axis=1, keepdims=True)
        d_l1 = np.abs(rdkit[mi] - rdkit[mj]).mean(axis=1, keepdims=True)
        d_l2 = np.linalg.norm(rdkit[mi] - rdkit[mj], axis=1, keepdims=True) / np.sqrt(210.0)
        return np.concatenate([
            rdkit[mi] - rdkit[mj],                    # 210 physchem deltas
            cplus[mi] - cplus[mj],                    # 242 AUTOCORR2D + MQN + BCUT2D deltas!
            mol_ph96[mi] - mol_ph96[mj],              # 96 FCFP4+FCFP6+Gobbi2D deltas!
            mol_sb64[mi] - mol_sb64[mj],              # 64 ECFP4+AP+RDKPath deltas!
            0.5 * (rdkit[mi][:, top32_rdk] + rdkit[mj][:, top32_rdk]),  # 32 midpoint context
            s_ph, s_sb, s_rk, s_cp, d_l1, d_l2,       # 6 analog-closeness features
            esm_svd[pids],                            # 48 ESM2 protein features
        ], axis=1).astype(np.float32)  # 698 dims!

    pi_l, pj_l, dy_l = [], [], []
    for _, idx in pd.Series(el_g).groupby(el_g, sort=False).indices.items():
        mg = len(idx)
        if mg < 2:
            continue
        ys = el_y[idx]
        if mg <= 24:
            ii, jj = np.meshgrid(np.arange(mg), np.arange(mg), indexing="ij")
            mask = (ii != jj) & (np.abs(ys[ii] - ys[jj]) >= 0.25)
            ai, aj = idx[ii[mask]], idx[jj[mask]]
        else:
            nt = min(400, mg * 14)
            ri, rj = rng.integers(0, mg, size=nt), rng.integers(0, mg, size=nt)
            ok = (ri != rj) & (np.abs(ys[ri] - ys[rj]) >= 0.25)
            ai, aj = idx[ri[ok]], idx[rj[ok]]
        if len(ai) > 220:
            tk = rng.choice(len(ai), 220, replace=False)
            ai, aj = ai[tk], aj[tk]
        if len(ai) > 0:
            pi_l.append(ai); pj_l.append(aj); dy_l.append(el_y[ai] - el_y[aj])

    pair_i, pair_j, pair_dy = np.concatenate(pi_l), np.concatenate(pj_l), np.concatenate(dy_l).astype(np.float32)
    if len(pair_i) > 2_000_000:
        tk = rng.choice(len(pair_i), 2_000_000, replace=False)
        pair_i, pair_j, pair_dy = pair_i[tk], pair_j[tk], pair_dy[tk]
    print(f"  [Pure-MMP Global] Sampled {len(pair_i):,} pairs strictly inside in_tr", flush=True)

    X_pg = build_pair_pure_glob(el_m[pair_i], el_m[pair_j], el_p[pair_i])
    w_pg = np.clip(np.abs(pair_dy), 0.25, 2.5).astype(np.float32)
    dtr_gb = xgb.DMatrix(X_pg, label=(pair_dy > 0).astype(np.float32), weight=w_pg)
    bst_gp_bin = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.45, "min_child_weight": 18, "reg_lambda": 12.0, "seed": SEED + 11},
        dtr_gb, num_boost_round=1000, verbose_eval=False,
    )
    del dtr_gb

    dtr_gr = xgb.DMatrix(X_pg, label=np.clip(pair_dy, -4.0, 4.0))
    bst_gp_reg = xgb.train(
        {"objective": "reg:pseudohubererror", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.45, "min_child_weight": 18, "reg_lambda": 12.0, "seed": SEED + 11},
        dtr_gr, num_boost_round=1000, verbose_eval=False,
    )
    del X_pg, dtr_gr

    def _hodge_glob(df: pd.DataFrame, max_anc: int = 56) -> Tuple[np.ndarray, np.ndarray]:
        n = len(df)
        mids, pids, gids = df["mol_index"].to_numpy(np.int64), df["prot_index"].to_numpy(np.int64), df["group_id"].to_numpy()
        rng_e = np.random.default_rng(SEED + 99)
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
            dab = xgb.DMatrix(build_pair_pure_glob(mids[a], mids[b], pids[a]))
            dba = xgb.DMatrix(build_pair_pure_glob(mids[b], mids[a], pids[a]))
            pb[s0:s1] = 0.5 * (bst_gp_bin.predict(dab, output_margin=True) - bst_gp_bin.predict(dba, output_margin=True))
            pr[s0:s1] = 0.5 * (bst_gp_reg.predict(dab) - bst_gp_reg.predict(dba))
            sw[s0:s1] = 0.35 + np.clip((u_ph[mids[a]] * u_ph[mids[b]]).sum(axis=1), 0.0, 1.0)
        wsum = np.maximum(np.bincount(qi, weights=sw, minlength=n).astype(np.float32), 1e-6)
        return (np.bincount(qi, weights=pb * sw, minlength=n) / wsum).astype(np.float32), (np.bincount(qi, weights=pr * sw, minlength=n) / wsum).astype(np.float32)

    preds_iv["v3_mmp_glob_bin"], preds_iv["v3_mmp_glob_reg"] = _hodge_glob(in_va)
    preds_va["v3_mmp_glob_bin"], preds_va["v3_mmp_glob_reg"] = _hodge_glob(va_df)
    print(f"  [Engine 3 Pure-MMP Global] done in {time.time() - t3:.1f}s!", flush=True)
    _eval_print("v3_mmp_glob_bin", g_va, y_va, yb_va, preds_va["v3_mmp_glob_bin"], res)
    _eval_print("v3_mmp_glob_reg", g_va, y_va, yb_va, preds_va["v3_mmp_glob_reg"], res)

    # =========================================================================
    # ENGINE 4: PER-TARGET BESPOKE ANTISYMMETRIC PAIRWISE MMP DIFFERENCE GBDTs!
    # 160 target-specific R-group SAR difference engines where S_new cancels out!
    # =========================================================================
    t4 = time.time()
    print("\n[Engine 4/4] Training 160 Per-Target Bespoke Antisymmetric Pairwise MMP Difference GBDTs...", flush=True)

    def build_pair_pt(mi: np.ndarray, mj: np.ndarray) -> np.ndarray:
        s_ph = (u_ph[mi] * u_ph[mj]).sum(axis=1, keepdims=True)
        s_sb = (u_sb[mi] * u_sb[mj]).sum(axis=1, keepdims=True)
        s_rk = (u_rk[mi] * u_rk[mj]).sum(axis=1, keepdims=True)
        d_l1 = np.abs(rdkit[mi] - rdkit[mj]).mean(axis=1, keepdims=True)
        return np.concatenate([
            rdkit[mi] - rdkit[mj],                    # 210
            cplus[mi, 192:] - cplus[mj, 192:],        # 50 (MQN + BCUT2D)
            mol_ph96[mi] - mol_ph96[mj],              # 96
            mol_sb64[mi] - mol_sb64[mj],              # 64
            0.5 * (rdkit[mi][:, top32_rdk[:24]] + rdkit[mj][:, top32_rdk[:24]]),  # 24
            s_ph, s_sb, s_rk, d_l1,                   # 4
        ], axis=1).astype(np.float32)  # 448 dims!

    preds_iv["v3_mmp_pt_bin"] = np.zeros(len(in_va), dtype=np.float32)
    preds_iv["v3_mmp_pt_reg"] = np.zeros(len(in_va), dtype=np.float32)
    preds_va["v3_mmp_pt_bin"] = np.zeros(len(va_df), dtype=np.float32)
    preds_va["v3_mmp_pt_reg"] = np.zeros(len(va_df), dtype=np.float32)

    # Pre-index eligible assays by prot_index
    assays_by_p: Dict[int, List[np.ndarray]] = {p: [] for p in range(160)}
    for _, idx in pd.Series(el_g).groupby(el_g, sort=False).indices.items():
        if len(idx) >= 2:
            assays_by_p[int(el_p[idx[0]])].append(idx)

    def _eval_pt_hodge(df: pd.DataFrame, pid: int, bst_b, bst_r, out_b: np.ndarray, out_r: np.ndarray) -> None:
        loc = np.nonzero(df["prot_index"].to_numpy(np.int64) == pid)[0]
        if len(loc) == 0:
            return
        mids = df["mol_index"].to_numpy(np.int64)
        gids = df["group_id"].to_numpy()[loc]
        rng_e = np.random.default_rng(SEED + 500 + pid)
        qi_l, qj_l = [], []
        for _, sub_ix in pd.Series(gids).groupby(gids, sort=False).indices.items():
            idx = loc[sub_ix]
            mg = len(idx)
            if mg < 2:
                continue
            anc = idx if mg <= 48 else idx[rng_e.choice(mg, 48, replace=False)]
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
        # Aggregate onto loc
        loc_map = {int(r): k for k, r in enumerate(loc)}
        qil = np.array([loc_map[int(r)] for r in qi], dtype=np.int64)
        wsum = np.maximum(np.bincount(qil, weights=sw, minlength=len(loc)).astype(np.float32), 1e-6)
        out_b[loc] = (np.bincount(qil, weights=pb * sw, minlength=len(loc)) / wsum).astype(np.float32)
        out_r[loc] = (np.bincount(qil, weights=pr * sw, minlength=len(loc)) / wsum).astype(np.float32)

    for pid in range(160):
        as_list = assays_by_p[pid]
        if not as_list:
            continue
        pi_p, pj_p, dy_p = [], [], []
        for idx in as_list:
            mg = len(idx)
            ys = el_y[idx]
            if mg <= 20:
                ii, jj = np.meshgrid(np.arange(mg), np.arange(mg), indexing="ij")
                m_ = (ii != jj) & (np.abs(ys[ii] - ys[jj]) >= 0.25)
                ai, aj = idx[ii[m_]], idx[jj[m_]]
            else:
                nt = min(400, mg * 14)
                ri, rj = rng.integers(0, mg, size=nt), rng.integers(0, mg, size=nt)
                ok = (ri != rj) & (np.abs(ys[ri] - ys[rj]) >= 0.25)
                ai, aj = idx[ri[ok]], idx[rj[ok]]
            if len(ai) > 250:
                tk = rng.choice(len(ai), 250, replace=False)
                ai, aj = ai[tk], aj[tk]
            if len(ai) > 0:
                pi_p.append(ai); pj_p.append(aj); dy_p.append(el_y[ai] - el_y[aj])
        if not pi_p:
            continue
        pi_a, pj_a, dy_a = np.concatenate(pi_p), np.concatenate(pj_p), np.concatenate(dy_p).astype(np.float32)
        if len(pi_a) < 40:
            continue
        if len(pi_a) > 35_000:
            tk = rng.choice(len(pi_a), 35_000, replace=False)
            pi_a, pj_a, dy_a = pi_a[tk], pj_a[tk], dy_a[tk]

        Xp = build_pair_pt(el_m[pi_a], el_m[pj_a])
        wp = np.clip(np.abs(dy_a), 0.25, 2.5).astype(np.float32)
        params_b = {
            "objective": "binary:logistic", "tree_method": "hist", "device": "cuda",
            "max_depth": 6, "learning_rate": 0.045, "subsample": 0.8, "colsample_bytree": 0.45,
            "min_child_weight": 10, "reg_lambda": 12.0, "seed": SEED + pid,
        }
        params_r = dict(params_b, objective="reg:pseudohubererror")
        bst_b = xgb.train(params_b, xgb.DMatrix(Xp, label=(dy_a > 0).astype(np.float32), weight=wp), num_boost_round=280, verbose_eval=False)
        bst_r = xgb.train(params_r, xgb.DMatrix(Xp, label=np.clip(dy_a, -4.0, 4.0)), num_boost_round=280, verbose_eval=False)
        _eval_pt_hodge(in_va, pid, bst_b, bst_r, preds_iv["v3_mmp_pt_bin"], preds_iv["v3_mmp_pt_reg"])
        _eval_pt_hodge(va_df, pid, bst_b, bst_r, preds_va["v3_mmp_pt_bin"], preds_va["v3_mmp_pt_reg"])
        if (pid + 1) % 40 == 0 or pid == 159:
            print(f"  [PT-MMP] {pid + 1}/160 target difference engines trained ({time.time() - t4:.1f}s)", flush=True)

    _eval_print("v3_mmp_pt_bin", g_va, y_va, yb_va, preds_va["v3_mmp_pt_bin"], res)
    _eval_print("v3_mmp_pt_reg", g_va, y_va, yb_va, preds_va["v3_mmp_pt_reg"], res)

    # Save ALL leak-free OOF in_va + untouched val_sub_1084 V3 predictions!
    save_d = {}
    for k in preds_iv:
        save_d[f"in_va_{k}"] = preds_iv[k]
        save_d[f"val_{k}"] = preds_va[k]
    np.savez_compressed(STAGE8_DIR / "preds_v3_purechem_mmp_intr.npz", **save_d)
    write_json(STAGE8_DIR / "res_v3_purechem_mmp_intr.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 8 V3 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
