"""Stage 9 CPU Weapon 4 (0 GPU!): 14-View Uncompressed (10,196-dim) Within-Assay-Demeaned R-Group SAR
+ IRLS Huber-Robust R-Group + Multi-Task PharmTwin/SaProt Linear Diff-Kernel + 14-View+3D Per-Target ExtraTrees!

Runs 100% on idle CPU cores (`CUDA_VISIBLE_DEVICES=''`, ZERO GPU touched!) in parallel with Stage 9G on GPU 4!
Combines ALL 14 molecular views uncompressed:
  - 6,251 7-View 2D bits (RDKit210 + ChemPlus + FCFP4/6 + Gobbi2D + ECFP4 + AP/TT/MACCS + RDKPath)
  - 361 Explicit 3D Bioisostere descriptors (ETKDGv3 USRCAT + 3D-Shape + AUTOCORR3D + 3D-RDF, gated by chem3d_ok)
  - 768 Stage 9F Fine-Tuned MoLFormer-XL + 768 Pure Pretrained 1.1B MoLFormer-XL + 768 7a-MoLFormer + 768 SELFormer
  - 256 Stage 9C 2D-GINE + 256 Stage 9F Chem7
  -> 10,196 uncompressed multi-modal features!
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor

from common import OUT_ROOT, SEED, write_json
from stage9_esm_and_gp_full import FULL_DIR, STAGE9_DIR, _eval_split


def _l2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)).astype(np.float32)


def main() -> None:
    t0 = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet").reset_index(drop=True)
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet").reset_index(drop=True)
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet").reset_index(drop=True)
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SCAFFOLD LEAK!"
    print("[CPU 14-View+3D R-Group + ET ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    # Memory-map all 14 molecular views!
    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy", mmap_mode="r")
    cplus = np.load(STAGE9_DIR / "chem_plus_z.npy", mmap_mode="r")
    fcfp4 = np.load(STAGE9_DIR / "fcfp4.npy", mmap_mode="r")
    fcfp6 = np.load(STAGE9_DIR / "fcfp6.npy", mmap_mode="r")
    gobbi = np.load(STAGE9_DIR / "gobbi2d.npy", mmap_mode="r")
    ecfp4 = np.load(STAGE9_DIR / "ecfp4.npy", mmap_mode="r")
    atm = np.load(STAGE9_DIR / "ap_tt_maccs.npy", mmap_mode="r")
    rdkp = np.load(STAGE9_DIR / "rdkpath.npy", mmap_mode="r")
    c3d_raw = np.load(STAGE9_DIR / "chem3d_z.npy", mmap_mode="r")
    c3d_ok = np.load(STAGE9_DIR / "chem3d_ok.npy")
    emb_9f_raw = np.load(STAGE9_DIR / "emb_molformer_9f.npy", mmap_mode="r")
    emb_pt_raw = np.load(STAGE9_DIR / "emb_molformer_pt.npy", mmap_mode="r")
    emb_mf_raw = np.load(STAGE9_DIR / "emb_molformer_ft.npy", mmap_mode="r")
    emb_sf_raw = np.load(STAGE9_DIR / "emb_selformer_ft.npy", mmap_mode="r")
    emb_gn_raw = np.load(STAGE9_DIR / "emb_g9c_z.npy", mmap_mode="r")
    emb_c9_raw = np.load(STAGE9_DIR / "emb_c9f.npy", mmap_mode="r")

    # Strict train_full-only mean/std standardization!
    rng = np.random.default_rng(SEED + 991)
    tr_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    sub_u = rng.choice(tr_u, min(120_000, len(tr_u)), replace=False)

    def _stats(arr, mask_ok=None):
        su = sub_u if mask_ok is None else sub_u[mask_ok[sub_u]]
        x = arr[su].astype(np.float32)
        return x.mean(axis=0, keepdims=True), np.maximum(x.std(axis=0, keepdims=True), 1e-5)

    m9_mu, m9_sd = _stats(emb_9f_raw)
    pt_mu, pt_sd = _stats(emb_pt_raw)
    mf_mu, mf_sd = _stats(emb_mf_raw)
    sf_mu, sf_sd = _stats(emb_sf_raw)
    c3_mu, c3_sd = _stats(c3d_raw, c3d_ok)

    def _norm_block(arr, mids, mu, sd, scale, ok_m=None):
        z = np.clip((arr[mids].astype(np.float32) - mu) / sd, -6.0, 6.0)
        z = (z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)) * scale
        if ok_m is not None:
            z[~ok_m[mids]] = 0.0
        return z

    def gather_10k(mids: np.ndarray) -> np.ndarray:
        gn = emb_gn_raw[mids].astype(np.float32)
        gn = (gn / np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-6)) * 8.5
        c9 = emb_c9_raw[mids].astype(np.float32)
        c9 = (c9 / np.maximum(np.linalg.norm(c9, axis=1, keepdims=True), 1e-6)) * 9.0
        return np.concatenate([
            rdkit[mids].astype(np.float32) * 0.35,
            cplus[mids].astype(np.float32) * 0.25,
            np.log1p(fcfp4[mids].astype(np.float32)),
            np.log1p(fcfp6[mids].astype(np.float32)) * 0.85,
            np.log1p(gobbi[mids].astype(np.float32)) * 0.90,
            np.log1p(ecfp4[mids].astype(np.float32)) * 0.85,
            np.log1p(atm[mids].astype(np.float32)) * 0.70,
            np.log1p(rdkp[mids].astype(np.float32)) * 0.60,
            _norm_block(c3d_raw, mids, c3_mu, c3_sd, 7.5, c3d_ok),
            _norm_block(emb_9f_raw, mids, m9_mu, m9_sd, 11.5),
            _norm_block(emb_pt_raw, mids, pt_mu, pt_sd, 10.0),
            _norm_block(emb_mf_raw, mids, mf_mu, mf_sd, 8.5),
            _norm_block(emb_sf_raw, mids, sf_mu, sf_sd, 8.0),
            gn, c9,
        ], axis=1).astype(np.float32)

    # Compact 620d 14-view+3D SVD bank for Per-Target ExtraTrees (fit strictly on train_full!)
    z_old = np.load(STAGE9_DIR / "mol_lm_svd_cache.npz")
    z_new = np.load(STAGE9_DIR / "mol_14v_svd_cache.npz")
    X_et = np.concatenate([
        z_new["mol_9f"].astype(np.float32),
        z_new["mol_ptmf"].astype(np.float32),
        z_new["mol_c9f"].astype(np.float32),
        z_new["mol_3d"].astype(np.float32),
        z_old["mol_sf"][:, :48].astype(np.float32),
        z_old["mol_gn"][:, :48].astype(np.float32),
        z_old["mol_ph"][:, :48].astype(np.float32),
        np.load(STAGE9_DIR / "rdkit210_z.npy").astype(np.float32),
    ], axis=1).astype(np.float32)  # 578d
    del z_old, z_new

    u_esm = _l2(np.load(STAGE9_DIR / "prot_mean_esm150.npy") - np.load(STAGE9_DIR / "prot_mean_esm150.npy").mean(0, keepdims=True))
    u_sap = _l2(np.load(STAGE9_DIR / "prot_mean_saprot650.npy") - np.load(STAGE9_DIR / "prot_mean_saprot650.npy").mean(0, keepdims=True))
    u_t5 = _l2(np.load(STAGE9_DIR / "prot_mean_prott5.npy") - np.load(STAGE9_DIR / "prot_mean_prott5.npy").mean(0, keepdims=True))
    S_pharm = np.load(STAGE9_DIR / "prot_pharmtwin_sim.npy").astype(np.float32)
    u_ph_p = _l2(np.load(STAGE9_DIR / "prot_pharmtwin_spec.npy"))
    prot_struct = _l2(np.concatenate([0.52 * u_sap, 0.30 * u_t5, 0.18 * u_esm], axis=1))
    prot_joint = _l2(np.concatenate([0.55 * prot_struct, 0.45 * u_ph_p], axis=1))

    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig = tr_df[elig_m].copy().reset_index(drop=True)
    tr_elig["y_ac"] = (tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")).astype(np.float32)
    yv_el = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    y_ns = np.zeros(len(tr_elig), dtype=np.float32)
    for idx in pd.Series(tr_elig["group_id"].to_numpy()).groupby(tr_elig["group_id"].to_numpy(), sort=False).indices.values():
        if len(idx) >= 3:
            r = rankdata(yv_el[idx])
            y_ns[idx] = ndtri(np.clip((r - 0.5) / len(idx), 1e-4, 1.0 - 1e-4)).astype(np.float32)
    tr_elig["y_ns"] = y_ns

    va_m, va_p = va_df["mol_index"].to_numpy(np.int64), va_df["prot_index"].to_numpy(np.int64)
    te_m, te_p = te_df["mol_index"].to_numpy(np.int64), te_df["prot_index"].to_numpy(np.int64)
    target_pids = sorted(set(va_p.tolist()) | set(te_p.tolist()))
    va_by_p = {int(p): ix for p, ix in pd.Series(va_p).groupby(va_p, sort=False).indices.items()}
    te_by_p = {int(p): ix for p, ix in pd.Series(te_p).groupby(te_p, sort=False).indices.items()}

    tr_all_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_df.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(y_raw=("pchembl_value", "mean"), y_bin=("binary_label", "mean")).reset_index()
        tr_all_by_p[int(pid)] = (g["mol_index"].to_numpy(np.int64), g["y_raw"].to_numpy(np.float32), g["y_bin"].to_numpy(np.float32))

    tr_el_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        gcodes, _ = pd.factorize(grp["group_id"].to_numpy(), sort=False)
        tr_el_by_p[int(pid)] = (grp["mol_index"].to_numpy(np.int64), gcodes.astype(np.int32), grp["y_ac"].to_numpy(np.float32), grp["y_ns"].to_numpy(np.float32))

    el_pool_pids = np.array([p for p, d in tr_el_by_p.items() if len(d[0]) >= 15], dtype=np.int64)
    el_pool_struct = prot_struct[el_pool_pids]

    def _sample_assays(d, cap: int, rng_l: np.random.Generator, max_per: int = 380):
        m, gc, yac, yns = d
        by_g = pd.Series(np.arange(len(m), dtype=np.int64)).groupby(gc, sort=False).indices
        ug = list(by_g.keys())
        rng_l.shuffle(ug)
        ix_l, gc_l = [], []
        cnt, ng = 0, 0
        for g_ in ug:
            ix = by_g[g_]
            if len(ix) < 3: continue
            if len(ix) > max_per: ix = ix[rng_l.choice(len(ix), max_per, replace=False)]
            if cnt + len(ix) > cap:
                if cnt == 0: ix = ix[:cap]
                else: continue
            ix_l.append(ix); gc_l.append(np.full(len(ix), ng, np.int32))
            cnt += len(ix); ng += 1
            if cnt >= cap: break
        if not ix_l: return m[:0], gc[:0], yac[:0], yns[:0]
        sel = np.concatenate(ix_l)
        return m[sel], np.concatenate(gc_l), yac[sel], yns[sel]

    def _dual_ridge(X: np.ndarray, Y: np.ndarray, lam: float, Xq: np.ndarray, K_prot_tt=None, K_prot_qt=None) -> np.ndarray:
        K = (X @ X.T).astype(np.float64)
        Kq = (Xq @ X.T).astype(np.float64)
        if K_prot_tt is not None and K_prot_qt is not None:
            K *= K_prot_tt; Kq *= K_prot_qt
        K[np.arange(len(K)), np.arange(len(K))] += lam
        alpha = np.linalg.solve(K, Y.astype(np.float64))
        return (Kq @ alpha).astype(np.float32)

    def _dual_huber_irls(X: np.ndarray, y: np.ndarray, lam: float, Xq: np.ndarray, delta: float = 1.0, n_iter: int = 3) -> np.ndarray:
        """3-step Iterative Reweighted Least Squares (IRLS) Huber-Robust R-Group Ridge in dual space!"""
        K0 = (X @ X.T).astype(np.float64)
        Kq = (Xq @ X.T).astype(np.float64)
        y64 = y.astype(np.float64)
        w = np.ones(len(y64), dtype=np.float64)
        alpha = np.zeros_like(y64)
        for _ in range(n_iter):
            K = K0.copy()
            K[np.arange(len(K)), np.arange(len(K))] += lam / np.maximum(w, 0.15)
            alpha = np.linalg.solve(K, y64)
            resid = np.abs(y64 - K0 @ alpha)
            w = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-6))
        return (Kq @ alpha).astype(np.float32)

    keys = [
        "rg14v_pt_raw", "rg14v_pt_bin", "rg14v_pt_ac", "rg14v_pt_ns", "rg14v_huber_ac",
        "rg14v_mt_ac", "rg14v_mt_ns",
        "et14v_pt_raw", "et14v_pt_bin", "et14v_pt_ac", "et14v_pt_ns",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in keys}

    t_pt = time.time()
    print(f"[CPU 14-View+3D R-Group + ET] Solving 10,196-dim R-Group + Huber IRLS + Multi-Task + 14V-ET across {len(target_pids):,} targets (48 CPU threads)...", flush=True)

    def _solve_target(pid: int) -> Tuple[int, Dict[str, np.ndarray]]:
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        if len(q_mids) == 0:
            return pid, {}
        rng_l = np.random.default_rng(SEED + 70000 + pid)
        Xq_10k = gather_10k(q_mids)
        Xq_et = X_et[q_mids]
        rp: Dict[str, np.ndarray] = {}

        if pid in tr_all_by_p and len(tr_all_by_p[pid][0]) >= 6:
            m_tr, yr_tr, yb_tr = tr_all_by_p[pid]
            if len(m_tr) > 4500:
                tk = rng_l.choice(len(m_tr), 4500, replace=False)
                m_tr, yr_tr, yb_tr = m_tr[tk], yr_tr[tk], yb_tr[tk]
            mu_r, mu_b = float(yr_tr.mean()), float(yb_tr.mean())
            X_tr = gather_10k(m_tr)
            X_mu = X_tr.mean(axis=0, keepdims=True)
            pr = _dual_ridge(X_tr - X_mu, np.stack([yr_tr - mu_r, yb_tr - mu_b], axis=1), lam=450.0, Xq=Xq_10k - X_mu)
            rp["rg14v_pt_raw"] = pr[:, 0] + mu_r
            rp["rg14v_pt_bin"] = pr[:, 1] + mu_b

            if len(m_tr) >= 25:
                X_et_tr = X_et[m_tr]
                rp["et14v_pt_raw"] = ExtraTreesRegressor(n_estimators=150, max_features=0.20, min_samples_leaf=3, n_jobs=1, random_state=SEED + pid).fit(X_et_tr, yr_tr).predict(Xq_et).astype(np.float32)
                rp["et14v_pt_bin"] = ExtraTreesRegressor(n_estimators=130, max_features=0.20, min_samples_leaf=4, n_jobs=1, random_state=SEED + 10000 + pid).fit(X_et_tr, yb_tr).predict(Xq_et).astype(np.float32)

        if pid in tr_el_by_p and len(tr_el_by_p[pid][0]) >= 9:
            m_el, gc_el, yac_el, yns_el = _sample_assays(tr_el_by_p[pid], cap=4500, rng_l=rng_l)
            if len(m_el) >= 9:
                X_el = gather_10k(m_el)
                for g_ in np.unique(gc_el):
                    ix = np.nonzero(gc_el == g_)[0]
                    if len(ix) >= 2:
                        X_el[ix] -= X_el[ix].mean(axis=0, keepdims=True)
                pd_ = _dual_ridge(X_el, np.stack([yac_el, yns_el], axis=1), lam=520.0, Xq=Xq_10k)
                rp["rg14v_pt_ac"] = pd_[:, 0]
                rp["rg14v_pt_ns"] = pd_[:, 1]
                rp["rg14v_huber_ac"] = _dual_huber_irls(X_el, yac_el, lam=540.0, Xq=Xq_10k, delta=1.0, n_iter=3)

                df_e = pd.DataFrame({"m": m_el, "yac": yac_el, "yns": yns_el}).groupby("m", sort=False).mean().reset_index()
                if len(df_e) >= 25:
                    Xe_et = X_et[df_e["m"].to_numpy(np.int64)]
                    rp["et14v_pt_ac"] = ExtraTreesRegressor(n_estimators=140, max_features=0.20, min_samples_leaf=3, n_jobs=1, random_state=SEED + 20000 + pid).fit(Xe_et, df_e["yac"].to_numpy(np.float32)).predict(Xq_et).astype(np.float32)
                    rp["et14v_pt_ns"] = ExtraTreesRegressor(n_estimators=140, max_features=0.20, min_samples_leaf=3, n_jobs=1, random_state=SEED + 30000 + pid).fit(Xe_et, df_e["yns"].to_numpy(np.float32)).predict(Xq_et).astype(np.float32)

        # Multi-Task PharmTwin + SaProt-650M 10,196-dim Linear Diff-GP!
        sims_s = el_pool_struct @ prot_struct[pid]
        sap_n = [int(el_pool_pids[j]) for j in np.argsort(-sims_s)[:8] if int(el_pool_pids[j]) != pid and sims_s[j] >= 0.48][:5]
        sims_ph = S_pharm[pid, el_pool_pids]
        ph_n = [int(el_pool_pids[j]) for j in np.argsort(-sims_ph)[:8] if int(el_pool_pids[j]) != pid and sims_ph[j] >= 0.14][:5]
        nbrs = list(dict.fromkeys(sap_n + ph_n))[:7]

        X_l, P_l, Y_l = [], [], []
        if pid in tr_el_by_p and len(tr_el_by_p[pid][0]) >= 3:
            m0, gc0, yac0, yns0 = _sample_assays(tr_el_by_p[pid], cap=2200, rng_l=rng_l, max_per=280)
            if len(m0) >= 3:
                X0 = gather_10k(m0)
                for g_ in np.unique(gc0):
                    ix = np.nonzero(gc0 == g_)[0]
                    if len(ix) >= 2: X0[ix] -= X0[ix].mean(axis=0, keepdims=True)
                X_l.append(X0); P_l.append(np.full(len(m0), pid, np.int64)); Y_l.append(np.stack([yac0, yns0], axis=1))
        for hp in nbrs:
            mh, gch, yach, ynsh = _sample_assays(tr_el_by_p[hp], cap=350, rng_l=rng_l, max_per=180)
            if len(mh) >= 3:
                Xh = gather_10k(mh)
                for g_ in np.unique(gch):
                    ix = np.nonzero(gch == g_)[0]
                    if len(ix) >= 2: Xh[ix] -= Xh[ix].mean(axis=0, keepdims=True)
                X_l.append(Xh); P_l.append(np.full(len(mh), hp, np.int64)); Y_l.append(np.stack([yach, ynsh], axis=1))
        if X_l:
            X_cat = np.concatenate(X_l, axis=0)
            P_cat = np.concatenate(P_l, axis=0)
            Y_cat = np.concatenate(Y_l, axis=0)
            pe_cat = prot_joint[P_cat].astype(np.float64)
            pe_q = prot_joint[pid : pid + 1].astype(np.float64)
            Kp_tt = np.exp(-np.maximum(2.0 - 2.0 * (pe_cat @ pe_cat.T), 0.0) / (2.0 * 0.50 * 0.50))
            Kp_qt = np.exp(-np.maximum(2.0 - 2.0 * (pe_q @ pe_cat.T), 0.0) / (2.0 * 0.50 * 0.50))
            pm = _dual_ridge(X_cat, Y_cat, lam=520.0, Xq=Xq_10k, K_prot_tt=Kp_tt, K_prot_qt=Kp_qt)
            rp["rg14v_mt_ac"] = pm[:, 0]
            rp["rg14v_mt_ns"] = pm[:, 1]
        return pid, rp

    done = 0
    with ThreadPoolExecutor(max_workers=48) as ex:
        for pid, rp in ex.map(_solve_target, target_pids):
            vm = va_by_p.get(pid, np.empty(0, np.int64))
            tm = te_by_p.get(pid, np.empty(0, np.int64))
            n_vm = len(vm)
            for k, arr in rp.items():
                if n_vm > 0: out_va[k][vm] = arr[:n_vm]
                if len(tm) > 0: out_te[k][tm] = arr[n_vm:]
            done += 1
            if done % 400 == 0 or done == len(target_pids):
                print(f"  [CPU 14V R-Group+ET] {done}/{len(target_pids)} targets ({time.time() - t_pt:.1f}s)", flush=True)

    save_d, res = {}, {}
    print("\n" + "=" * 116)
    print("STAGE 9 CPU WEAPON 4: 10,196-DIM 14-VIEW+3D R-GROUP + IRLS HUBER + MULTI-TASK + 14V EXTRATREES!")
    print("=" * 116)
    for k in keys:
        save_d[f"val_{k}"] = out_va[k]; save_d[f"test_{k}"] = out_te[k]
        mv = _eval_split(va_df, out_va[k]); mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(f"  [{k:18s}] VAL: {mv['macro_spearman']:.4f}/{mv['weighted_spearman']:.4f} | TEST(3972): {mt['macro_spearman']:.4f}/{mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}", flush=True)
    np.savez_compressed(STAGE9_DIR / "preds_stage9_cpu_14v_rgroup_et_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_cpu_14v_rgroup_et_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 CPU WEAPON 4 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
