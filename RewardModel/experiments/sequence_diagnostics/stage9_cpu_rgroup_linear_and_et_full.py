"""Stage 9 CPU Weapon (0 GPU!): Within-Assay-Demeaned Uncompressed 6,251-Bit R-Group SAR Linear/ElasticNet + Per-Target ExtraTrees QSAR!

Mathematical Breakthrough (100% Zero-Leakage, 100% Pointwise, runs on idle CPU cores while GPU 4 trains!):
  1. Exact Pairwise-Difference Equivalence Identity:
       sum_{g} sum_{i,j in g} (w^T (x_i - x_j) - (y_i - y_j))^2  ==  2 * sum_g |g| * sum_{i in g} (w^T (x_i - mean_g(x)) - (y_i - mean_g(y)))^2
     Subtracting the within-assay mean feature vector `mean_g(x)` across ALL 6,251 UNCOMPRESSED 7-view bits
     (RDKit210 + ChemPlus + FCFP4 + FCFP6 + Gobbi2D + ECFP4 + AP/TT/MACCS + RDKPath) mathematically CANCELS OUT
     shared scaffold bits inside congeneric training assays, leaving PURE R-group & pharmacophore SAR differences!
  2. Solves EXACT streaming normal equations `(X_ac^T X_ac + lam*I) w = X_ac^T Y` across ALL 1,559,000 eligible
     `train_full` rows for a Global Scaffold-Invariant R-Group SAR Prior (`rgrp_glob_ac`, `rgrp_glob_ns`), then solves:
       - Per-Target Hierarchical Shrinkage R-Group Ridge (`rgrp_pt_ac`, `rgrp_pt_ns`) on ALL 6,251 uncompressed bits
       - Per-Target Raw 6,251-Bit Ridge (`lin_pt_raw`, `lin_pt_bin`)
       - Per-Target Sparse L1+L2 ElasticNet (`rgrp_pt_enet_ac`, `rgrp_pt_enet_ns`) for explicit pharmacophore bit selection
       - Per-Target Bagged ExtraTrees QSAR (`et_pt_raw`, `et_pt_ac`, `et_pt_ns`, `et_pt_bin`) — zero sequential residual chasing!
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet

from common import OUT_ROOT, SEED, write_json
from stage9_esm_and_gp_full import FULL_DIR, STAGE9_DIR, _eval_split


def main() -> None:
    t0 = time.time()
    # Strictly CPU-only! Never touch any GPU!
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet").reset_index(drop=True)
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet").reset_index(drop=True)
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet").reset_index(drop=True)
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SCAFFOLD LEAK!"
    print(f"[CPU R-Group + ExtraTrees ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    # Memory-map ALL 7 uncompressed views (6,251 dims total!)
    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy", mmap_mode="r")
    cplus = np.load(STAGE9_DIR / "chem_plus_z.npy", mmap_mode="r")
    fcfp4 = np.load(STAGE9_DIR / "fcfp4.npy", mmap_mode="r")
    fcfp6 = np.load(STAGE9_DIR / "fcfp6.npy", mmap_mode="r")
    gobbi = np.load(STAGE9_DIR / "gobbi2d.npy", mmap_mode="r")
    ecfp4 = np.load(STAGE9_DIR / "ecfp4.npy", mmap_mode="r")
    atm = np.load(STAGE9_DIR / "ap_tt_maccs.npy", mmap_mode="r")
    rdkp = np.load(STAGE9_DIR / "rdkpath.npy", mmap_mode="r")

    D_FULL = (
        rdkit.shape[1] + cplus.shape[1] + fcfp4.shape[1] + fcfp6.shape[1]
        + gobbi.shape[1] + ecfp4.shape[1] + atm.shape[1] + rdkp.shape[1]
    )
    print(f"[CPU R-Group] Uncompressed 7-View feature dim = {D_FULL:,} (ZERO SVD compression!)", flush=True)

    def gather_6251(mids: np.ndarray) -> np.ndarray:
        """Assemble exact uncompressed 6,251-dim 7-view float32 matrix with balanced view scaling."""
        return np.concatenate([
            rdkit[mids].astype(np.float32) * 0.35,
            cplus[mids].astype(np.float32) * 0.25,
            np.log1p(fcfp4[mids].astype(np.float32)),
            np.log1p(fcfp6[mids].astype(np.float32)) * 0.85,
            np.log1p(gobbi[mids].astype(np.float32)) * 0.90,
            np.log1p(ecfp4[mids].astype(np.float32)) * 0.85,
            np.log1p(atm[mids].astype(np.float32)) * 0.70,
            np.log1p(rdkp[mids].astype(np.float32)) * 0.60,
        ], axis=1).astype(np.float32)

    # Labels strictly inside train_full!
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig = tr_df[elig_m].copy().reset_index(drop=True)
    tr_elig["y_ac"] = (tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")).astype(np.float32)
    yv_el = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    y_ns = np.zeros(len(tr_elig), dtype=np.float32)
    el_groups_idx = list(pd.Series(tr_elig["group_id"].to_numpy()).groupby(tr_elig["group_id"].to_numpy(), sort=False).indices.values())
    for idx in el_groups_idx:
        if len(idx) >= 3:
            r = rankdata(yv_el[idx])
            y_ns[idx] = ndtri(np.clip((r - 0.5) / len(idx), 1e-4, 1.0 - 1e-4)).astype(np.float32)
    tr_elig["y_ns"] = y_ns

    # -----------------------------------------------------------------------
    # PART 1: EXACT Streaming Global Within-Assay-Demeaned 6,251-Bit R-Group Prior!
    # -----------------------------------------------------------------------
    t1 = time.time()
    print(f"[Part 1] Accumulating exact streaming X_ac^T X_ac ({D_FULL}x{D_FULL}) across {len(el_groups_idx):,} train_full assays...", flush=True)
    el_m_all = tr_elig["mol_index"].to_numpy(dtype=np.int64)
    el_yac_all = tr_elig["y_ac"].to_numpy(dtype=np.float32)
    el_yns_all = tr_elig["y_ns"].to_numpy(dtype=np.float32)

    XtX = np.zeros((D_FULL, D_FULL), dtype=np.float64)
    XtY = np.zeros((D_FULL, 2), dtype=np.float64)
    # Process in chunks of ~12,000 rows (whole assays!) -> exact BLAS DGEMM!
    buf_ix, buf_cnt = [], 0

    def _flush_chunk(g_list: List[np.ndarray]) -> None:
        nonlocal XtX, XtY
        cat_ix = np.concatenate(g_list)
        X = gather_6251(el_m_all[cat_ix])
        Y = np.stack([el_yac_all[cat_ix], el_yns_all[cat_ix]], axis=1).astype(np.float32)
        # Demean X strictly within each assay -> cancels shared scaffold bits!
        off = 0
        for gix in g_list:
            m = len(gix)
            X[off : off + m] -= X[off : off + m].mean(axis=0, keepdims=True)
            off += m
        XtX += (X.T @ X).astype(np.float64)
        XtY += (X.T @ Y).astype(np.float64)

    for gi, gix in enumerate(el_groups_idx):
        if len(gix) < 3:
            continue
        buf_ix.append(gix)
        buf_cnt += len(gix)
        if buf_cnt >= 12_000:
            _flush_chunk(buf_ix)
            buf_ix, buf_cnt = [], 0
            if (gi + 1) % 15000 < 800:
                print(f"  [Part 1] Processed {gi + 1:,}/{len(el_groups_idx):,} assays ({time.time() - t1:.1f}s)", flush=True)
    if buf_ix:
        _flush_chunk(buf_ix)

    # Solve Global Scaffold-Invariant R-Group Prior via Cholesky!
    lam_g = 25_000.0
    A_g = XtX.copy()
    A_g[np.arange(D_FULL), np.arange(D_FULL)] += lam_g
    cf = cho_factor(A_g, overwrite_a=True, check_finite=False)
    W_glob = cho_solve(cf, XtY, check_finite=False).astype(np.float32)  # [6251, 2] -> (w_glob_ac, w_glob_ns)
    w_glob_ac, w_glob_ns = W_glob[:, 0], W_glob[:, 1]
    del XtX, A_g, cf
    print(f"[Part 1] Solved exact 6,251-bit Global Scaffold-Invariant R-Group Prior in {time.time() - t1:.1f}s!", flush=True)

    # Pre-score global R-group prior on val_full & test_full!
    va_m, va_p = va_df["mol_index"].to_numpy(np.int64), va_df["prot_index"].to_numpy(np.int64)
    te_m, te_p = te_df["mol_index"].to_numpy(np.int64), te_df["prot_index"].to_numpy(np.int64)

    def _score_glob(mids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p_ac = np.zeros(len(mids), dtype=np.float32)
        p_ns = np.zeros(len(mids), dtype=np.float32)
        for s0 in range(0, len(mids), 16384):
            s1 = min(s0 + 16384, len(mids))
            X = gather_6251(mids[s0:s1])
            p_ac[s0:s1] = X @ w_glob_ac
            p_ns[s0:s1] = X @ w_glob_ns
        return p_ac, p_ns

    g_va_ac, g_va_ns = _score_glob(va_m)
    g_te_ac, g_te_ns = _score_glob(te_m)

    # -----------------------------------------------------------------------
    # PART 2: Per-Target Uncompressed 6,251-Bit Hierarchical R-Group Ridge + ElasticNet + Raw Ridge!
    # -----------------------------------------------------------------------
    t2 = time.time()
    target_pids = sorted(set(va_p.tolist()) | set(te_p.tolist()))
    va_by_p = {int(p): ix for p, ix in pd.Series(va_p).groupby(va_p, sort=False).indices.items()}
    te_by_p = {int(p): ix for p, ix in pd.Series(te_p).groupby(te_p, sort=False).indices.items()}

    # Pre-index train_full & tr_elig rows by target!
    tr_all_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_df.groupby("prot_index", sort=False):
        if int(pid) not in va_by_p and int(pid) not in te_by_p:
            continue
        g = grp.groupby("mol_index", sort=False).agg(y_raw=("pchembl_value", "mean"), y_bin=("binary_label", "mean")).reset_index()
        tr_all_by_p[int(pid)] = (g["mol_index"].to_numpy(np.int64), g["y_raw"].to_numpy(np.float32), g["y_bin"].to_numpy(np.float32))

    tr_el_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        if int(pid) not in va_by_p and int(pid) not in te_by_p:
            continue
        gcodes, _ = pd.factorize(grp["group_id"].to_numpy(), sort=False)
        tr_el_by_p[int(pid)] = (
            grp["mol_index"].to_numpy(np.int64),
            gcodes.astype(np.int32),
            grp["y_ac"].to_numpy(np.float32),
            grp["y_ns"].to_numpy(np.float32),
        )

    # Compact crisp pharmacophore matrix for Per-Target ExtraTrees (Part 3): RDKit210 + FCFP4_SVD96 + Gobbi_SVD64 + ECFP4_SVD64 = 434d!
    print("[Part 2/3] Fitting crisp pharmacophore SVDs (strictly on train_full) for Per-Target ExtraTrees...", flush=True)
    rng = np.random.default_rng(SEED + 971)
    tr_u = np.unique(tr_df["mol_index"].to_numpy(np.int64))
    fit_m = rng.choice(tr_u, min(120_000, len(tr_u)), replace=False)
    svd_f4 = TruncatedSVD(n_components=96, random_state=SEED + 7).fit(np.log1p(fcfp4[fit_m].astype(np.float32)))
    svd_gb = TruncatedSVD(n_components=64, random_state=SEED + 7).fit(np.log1p(gobbi[fit_m].astype(np.float32)))
    svd_e4 = TruncatedSVD(n_components=64, random_state=SEED + 7).fit(np.log1p(ecfp4[fit_m].astype(np.float32)))

    # Pre-transform only the molecules that actually appear in target_pids train/val/test!
    needed_m_set = set(va_m.tolist()) | set(te_m.tolist())
    for pid in target_pids:
        if pid in tr_all_by_p:
            needed_m_set.update(tr_all_by_p[pid][0].tolist())
    needed_m = np.array(sorted(needed_m_set), dtype=np.int64)
    m_to_loc = {int(m): i for i, m in enumerate(needed_m)}
    X_et_bank = np.zeros((len(needed_m), 434), dtype=np.float32)
    for s0 in range(0, len(needed_m), 40_000):
        s1 = min(s0 + 40_000, len(needed_m))
        ms = needed_m[s0:s1]
        X_et_bank[s0:s1, :210] = rdkit[ms].astype(np.float32)
        X_et_bank[s0:s1, 210:306] = svd_f4.transform(np.log1p(fcfp4[ms].astype(np.float32)))
        X_et_bank[s0:s1, 306:370] = svd_gb.transform(np.log1p(gobbi[ms].astype(np.float32)))
        X_et_bank[s0:s1, 370:434] = svd_e4.transform(np.log1p(ecfp4[ms].astype(np.float32)))
    print(f"  Built compact 434d ExtraTrees bank for {len(needed_m):,} active molecules in {time.time() - t2:.1f}s!", flush=True)

    keys = [
        "rgrp_glob_ac", "rgrp_glob_ns",
        "rgrp_pt_ac", "rgrp_pt_ns",
        "rgrp_pt_enet_ac", "rgrp_pt_enet_ns",
        "lin_pt_raw", "lin_pt_bin",
        "et_pt_raw", "et_pt_ac", "et_pt_ns", "et_pt_bin",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in keys}
    out_va["rgrp_glob_ac"], out_va["rgrp_glob_ns"] = g_va_ac, g_va_ns
    out_te["rgrp_glob_ac"], out_te["rgrp_glob_ns"] = g_te_ac, g_te_ns
    # Default fallback to global R-group prior for ultra-sparse targets
    for k, gva, gte in (
        ("rgrp_pt_ac", g_va_ac, g_te_ac), ("rgrp_pt_ns", g_va_ns, g_te_ns),
        ("rgrp_pt_enet_ac", g_va_ac, g_te_ac), ("rgrp_pt_enet_ns", g_va_ns, g_te_ns),
        ("et_pt_ac", g_va_ac, g_te_ac), ("et_pt_ns", g_va_ns, g_te_ns),
    ):
        out_va[k] = gva.copy(); out_te[k] = gte.copy()

    def _dual_or_primal_ridge(X: np.ndarray, Y: np.ndarray, lam: float, Xq: np.ndarray) -> np.ndarray:
        """Exact Woodbury dual/primal Ridge solve: O(min(N, D)^3) -> millisecond speed for ANY target size!"""
        n, d = X.shape
        if n <= d:
            K = (X @ X.T).astype(np.float64)
            K[np.arange(n), np.arange(n)] += lam
            alpha = np.linalg.solve(K, Y.astype(np.float64))
            return (Xq.astype(np.float64) @ (X.T.astype(np.float64) @ alpha)).astype(np.float32)
        else:
            A = (X.T @ X).astype(np.float64)
            A[np.arange(d), np.arange(d)] += lam
            W = np.linalg.solve(A, (X.T @ Y).astype(np.float64))
            return (Xq.astype(np.float64) @ W).astype(np.float32)

    t_pt = time.time()
    print(f"[Part 2+3] Solving Per-Target 6,251-Bit R-Group Ridge + ElasticNet + ExtraTrees across {len(target_pids):,} targets...", flush=True)

    def _solve_one_target(pid: int) -> Tuple[int, Dict[str, np.ndarray]]:
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        if len(q_mids) == 0:
            return pid, {}
        Xq_6251 = gather_6251(q_mids)
        Xq_et = X_et_bank[[m_to_loc[int(m)] for m in q_mids]]
        res_p: Dict[str, np.ndarray] = {}

        # A) Per-Target 6,251-bit Raw Ridge (y_raw & y_bin) + ExtraTrees (y_raw & y_bin)
        if pid in tr_all_by_p and len(tr_all_by_p[pid][0]) >= 8:
            m_tr, yr_tr, yb_tr = tr_all_by_p[pid]
            if len(m_tr) > 8000:
                tk = np.random.default_rng(SEED + pid).choice(len(m_tr), 8000, replace=False)
                m_tr, yr_tr, yb_tr = m_tr[tk], yr_tr[tk], yb_tr[tk]
            mu_r, mu_b = float(yr_tr.mean()), float(yb_tr.mean())
            X_tr = gather_6251(m_tr)
            X_mu = X_tr.mean(axis=0, keepdims=True)
            Y_c = np.stack([yr_tr - mu_r, yb_tr - mu_b], axis=1)
            pred_raw_b = _dual_or_primal_ridge(X_tr - X_mu, Y_c, lam=180.0, Xq=Xq_6251 - X_mu)
            res_p["lin_pt_raw"] = pred_raw_b[:, 0] + mu_r
            res_p["lin_pt_bin"] = pred_raw_b[:, 1] + mu_b

            if len(m_tr) >= 25:
                X_et_tr = X_et_bank[[m_to_loc[int(m)] for m in m_tr]]
                et_r = ExtraTreesRegressor(n_estimators=140, max_features=0.22, min_samples_leaf=3, n_jobs=1, random_state=SEED + pid)
                et_r.fit(X_et_tr, yr_tr)
                res_p["et_pt_raw"] = et_r.predict(Xq_et).astype(np.float32)

                et_b = ExtraTreesRegressor(n_estimators=120, max_features=0.22, min_samples_leaf=4, n_jobs=1, random_state=SEED + 10000 + pid)
                et_b.fit(X_et_tr, yb_tr)
                res_p["et_pt_bin"] = et_b.predict(Xq_et).astype(np.float32)

        # B) Per-Target WITHIN-ASSAY DEMEANED 6,251-Bit Hierarchical R-Group Ridge + Sparse ElasticNet + ExtraTrees(y_ac, y_ns)!
        if pid in tr_el_by_p and len(tr_el_by_p[pid][0]) >= 12:
            m_el, gc_el, yac_el, yns_el = tr_el_by_p[pid]
            if len(m_el) > 7000:
                # Sample whole assays deterministically!
                ug = np.unique(gc_el)
                rng_l = np.random.default_rng(SEED + 20000 + pid)
                rng_l.shuffle(ug)
                keep_g, cnt_g = [], 0
                for g_ in ug:
                    keep_g.append(g_)
                    cnt_g += int((gc_el == g_).sum())
                    if cnt_g >= 7000:
                        break
                mk = np.isin(gc_el, keep_g)
                m_el, gc_el, yac_el, yns_el = m_el[mk], gc_el[mk], yac_el[mk], yns_el[mk]

            X_el = gather_6251(m_el)
            # Demean strictly inside each training assay -> scaffold bits cancel to 0!
            for g_ in np.unique(gc_el):
                ix = np.nonzero(gc_el == g_)[0]
                if len(ix) >= 2:
                    X_el[ix] -= X_el[ix].mean(axis=0, keepdims=True)
            # Hierarchical Empirical-Bayes residual over global R-group prior!
            base_ac = X_el @ w_glob_ac
            base_ns = X_el @ w_glob_ns
            Y_res = np.stack([yac_el - base_ac, yns_el - base_ns], axis=1)
            d_pred = _dual_or_primal_ridge(X_el, Y_res, lam=260.0, Xq=Xq_6251)
            res_p["rgrp_pt_ac"] = (Xq_6251 @ w_glob_ac + d_pred[:, 0]).astype(np.float32)
            res_p["rgrp_pt_ns"] = (Xq_6251 @ w_glob_ns + d_pred[:, 1]).astype(np.float32)

            # Sparse L1+L2 ElasticNet for explicit pharmacophore R-group bit selection (targets >= 60 elig rows)!
            if len(m_el) >= 60:
                # Use compact top-variance active columns for fast exact coordinate-descent ElasticNet
                col_var = X_el.var(axis=0)
                top_c = np.nonzero(col_var > 1e-4)[0]
                if len(top_c) > 2000:
                    top_c = top_c[np.argpartition(-col_var[top_c], 2000)[:2000]]
                if len(top_c) >= 20:
                    en_ac = ElasticNet(alpha=0.04, l1_ratio=0.35, max_iter=400, fit_intercept=False, random_state=SEED).fit(X_el[:, top_c], yac_el - base_ac)
                    en_ns = ElasticNet(alpha=0.04, l1_ratio=0.35, max_iter=400, fit_intercept=False, random_state=SEED).fit(X_el[:, top_c], yns_el - base_ns)
                    res_p["rgrp_pt_enet_ac"] = (Xq_6251 @ w_glob_ac + en_ac.predict(Xq_6251[:, top_c])).astype(np.float32)
                    res_p["rgrp_pt_enet_ns"] = (Xq_6251 @ w_glob_ns + en_ns.predict(Xq_6251[:, top_c])).astype(np.float32)

            # Per-Target ExtraTrees on (y_ac, y_ns) aggregated per unique molecule!
            df_el_p = pd.DataFrame({"m": m_el, "yac": yac_el, "yns": yns_el}).groupby("m", sort=False).mean().reset_index()
            if len(df_el_p) >= 25:
                X_et_el = X_et_bank[[m_to_loc[int(m)] for m in df_el_p["m"].to_numpy(np.int64)]]
                et_ac = ExtraTreesRegressor(n_estimators=140, max_features=0.22, min_samples_leaf=3, n_jobs=1, random_state=SEED + 30000 + pid)
                et_ac.fit(X_et_el, df_el_p["yac"].to_numpy(np.float32))
                res_p["et_pt_ac"] = et_ac.predict(Xq_et).astype(np.float32)

                et_ns = ExtraTreesRegressor(n_estimators=140, max_features=0.22, min_samples_leaf=3, n_jobs=1, random_state=SEED + 40000 + pid)
                et_ns.fit(X_et_el, df_el_p["yns"].to_numpy(np.float32))
                res_p["et_pt_ns"] = et_ns.predict(Xq_et).astype(np.float32)

        return pid, res_p

    # ThreadPoolExecutor shares read-only arrays cleanly across 16 cores (NumPy/SciPy/sklearn release GIL!)
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for pid, rp in ex.map(_solve_one_target, target_pids):
            vm = va_by_p.get(pid, np.empty(0, np.int64))
            tm = te_by_p.get(pid, np.empty(0, np.int64))
            n_vm = len(vm)
            for k, arr in rp.items():
                if n_vm > 0:
                    out_va[k][vm] = arr[:n_vm]
                if len(tm) > 0:
                    out_te[k][tm] = arr[n_vm:]
            done_cnt += 1
            if done_cnt % 300 == 0 or done_cnt == len(target_pids):
                print(f"  [CPU R-Group + ExtraTrees] {done_cnt}/{len(target_pids)} targets solved ({time.time() - t_pt:.1f}s)", flush=True)

    save_d, res = {}, {}
    print("\n" + "=" * 108)
    print("STAGE 9 CPU WEAPON: UNCOMPRESSED 6,251-BIT WITHIN-ASSAY R-GROUP SAR + PER-TARGET EXTRATREES (0 GPU!)")
    print("=" * 108)
    for k in keys:
        save_d[f"val_{k}"] = out_va[k]
        save_d[f"test_{k}"] = out_te[k]
        mv = _eval_split(va_df, out_va[k])
        mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(
            f"  [{k:18s}] VAL_FULL: rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} | "
            f"UNTOUCHED TEST(3972): rho={mt['macro_spearman']:.4f} w={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}",
            flush=True,
        )
    np.savez_compressed(STAGE9_DIR / "preds_stage9_cpu_rgroup_et_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_cpu_rgroup_et_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 CPU WEAPON COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
