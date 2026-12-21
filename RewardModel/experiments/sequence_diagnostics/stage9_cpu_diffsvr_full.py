"""Stage 9 CPU Weapon 5 (0 GPU!): Exact RKHS Assay-Centered Differential Support Vector Regression (`Diff-SVR`)
+ Multi-Task PharmTwin/SaProt `Diff-SVR` + Raw-pChEMBL `SVR` & Calibrated Kernel `SVC` on 14-View + 3D + Exact Tanimoto!

Mathematical Breakthrough (Strictly Zero-Leakage, 100% Pointwise, 0 GPU touched!):
  - Plugs our Assay-Centered Differential RKHS Kernel K_diff = P_ac K_14v P_ac directly into libsvm's exact global-optimum
    epsilon-insensitive Support Vector Regression:
        min_{f in H} 0.5 ||f||_H^2 + C * sum_i max(0, |f(x_i) - mean_{a(i)}(f) - y_ac,i| - eps)
    with exact query Gram matrix K_qt_diff = K_qt @ P_ac!
  - Unlike L2 GP / Ridge, epsilon-insensitive L1 loss (eps=0.18 pChEMBL) ignores ChEMBL experimental replicate jitter
    inside [-eps, +eps], places sparse support vectors ONLY on genuine SAR cliffs, and has linear (robust) outlier tails!
  - Runs 100% on 48 idle CPU cores (`CUDA_VISIBLE_DEVICES=''`) in parallel with Stage 9G on GPU 4!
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
from sklearn.svm import SVC, SVR

from common import SEED, write_json
from stage9_esm_and_gp_full import FULL_DIR, STAGE9_DIR, _eval_split


def _l2(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)).astype(np.float32)


def _tanimoto_np(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    dot = A @ B.T
    na = (A * A).sum(axis=1, keepdims=True)
    nb = (B * B).sum(axis=1, keepdims=True).T
    return (dot / np.maximum(na + nb - dot, 1e-6)).astype(np.float32)


def _sphere_k_np(A: np.ndarray, B: np.ndarray, l_m12: float = 0.88, l_rbf: float = 0.82) -> np.ndarray:
    d2 = np.maximum(2.0 - 2.0 * (A @ B.T), 0.0)
    return (0.60 * np.exp(-np.sqrt(d2 + 1e-8) / l_m12) + 0.40 * np.exp(-d2 / (2.0 * l_rbf * l_rbf))).astype(np.float32)


def _center_cols_np(M: np.ndarray, gcodes: np.ndarray, n_g: int) -> np.ndarray:
    out = M.copy()
    for g_ in range(n_g):
        ix = np.nonzero(gcodes == g_)[0]
        if len(ix) >= 2:
            out[:, ix] -= out[:, ix].mean(axis=1, keepdims=True)
        elif len(ix) == 1:
            out[:, ix] = 0.0
    return out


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
    print("[CPU Weapon 5 Diff-SVR ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    # Compact precomputed 14-View + 3D + Tanimoto views (fast CPU matmuls across 48 threads!)
    fcfp4 = np.load(STAGE9_DIR / "fcfp4.npy", mmap_mode="r")
    gobbi = np.load(STAGE9_DIR / "gobbi2d.npy", mmap_mode="r")
    ecfp4 = np.load(STAGE9_DIR / "ecfp4.npy", mmap_mode="r")
    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy").astype(np.float32)

    z_old = np.load(STAGE9_DIR / "mol_lm_svd_cache.npz")
    z_new = np.load(STAGE9_DIR / "mol_14v_svd_cache.npz")
    tr_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    def _std_u(a: np.ndarray) -> np.ndarray:
        a = a.astype(np.float32)
        mu = a[tr_u].mean(axis=0, keepdims=True)
        sd = np.maximum(a[tr_u].std(axis=0, keepdims=True), 1e-5)
        return _l2(np.clip((a - mu) / sd, -8.0, 8.0))

    u_9f = _std_u(z_new["mol_9f"])
    u_pt = _std_u(z_new["mol_ptmf"])
    u_c9 = _std_u(z_new["mol_c9f"])
    u_3d = _std_u(z_new["mol_3d"])
    u_sf = _std_u(z_old["mol_sf"][:, :48])
    u_gn = _std_u(z_old["mol_gn"][:, :48])
    u_rdk = _l2(rdkit)
    del z_old, z_new

    def _compute_k14(ma: np.ndarray, mb: np.ndarray) -> np.ndarray:
        kf4 = _tanimoto_np(np.log1p(fcfp4[ma].astype(np.float32)), np.log1p(fcfp4[mb].astype(np.float32)))
        kgb = _tanimoto_np(np.log1p(gobbi[ma].astype(np.float32)), np.log1p(gobbi[mb].astype(np.float32)))
        ke4 = _tanimoto_np(np.log1p(ecfp4[ma].astype(np.float32)), np.log1p(ecfp4[mb].astype(np.float32)))
        k_2d = 0.36 * kf4 + 0.28 * kgb + 0.24 * ke4 + 0.12 * _sphere_k_np(u_rdk[ma], u_rdk[mb], 0.95, 0.90)
        k_lm = (
            0.28 * _sphere_k_np(u_9f[ma], u_9f[mb]) + 0.20 * _sphere_k_np(u_pt[ma], u_pt[mb])
            + 0.16 * _sphere_k_np(u_c9[ma], u_c9[mb]) + 0.14 * _sphere_k_np(u_gn[ma], u_gn[mb])
            + 0.10 * _sphere_k_np(u_sf[ma], u_sf[mb]) + 0.12 * _sphere_k_np(u_3d[ma], u_3d[mb], 0.95, 0.90)
        )
        return (0.42 * k_2d + 0.58 * k_lm).astype(np.float64)

    # 4-View Protein representations for Multi-Task PharmTwin+SaProt Diff-SVR!
    u_esm = _l2(np.load(STAGE9_DIR / "prot_mean_esm150.npy") - np.load(STAGE9_DIR / "prot_mean_esm150.npy").mean(0, keepdims=True))
    u_sap = _l2(np.load(STAGE9_DIR / "prot_mean_saprot650.npy") - np.load(STAGE9_DIR / "prot_mean_saprot650.npy").mean(0, keepdims=True))
    u_t5 = _l2(np.load(STAGE9_DIR / "prot_mean_prott5.npy") - np.load(STAGE9_DIR / "prot_mean_prott5.npy").mean(0, keepdims=True))
    S_pharm = np.load(STAGE9_DIR / "prot_pharmtwin_sim.npy").astype(np.float32)
    u_ph_p = _l2(np.load(STAGE9_DIR / "prot_pharmtwin_spec.npy"))
    prot_struct = _l2(np.concatenate([0.52 * u_sap, 0.30 * u_t5, 0.18 * u_esm], axis=1))
    prot_joint = _l2(np.concatenate([0.55 * prot_struct, 0.45 * u_ph_p], axis=1))

    # Labels strictly inside train_full!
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
        tr_all_by_p[int(pid)] = (g["mol_index"].to_numpy(np.int64), g["y_raw"].to_numpy(np.float32), (g["y_bin"].to_numpy(np.float32) >= 0.5).astype(np.int32))

    tr_el_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        gcodes, _ = pd.factorize(grp["group_id"].to_numpy(), sort=False)
        tr_el_by_p[int(pid)] = (grp["mol_index"].to_numpy(np.int64), gcodes.astype(np.int32), grp["y_ac"].to_numpy(np.float32), grp["y_ns"].to_numpy(np.float32))

    el_pool_pids = np.array([p for p, d in tr_el_by_p.items() if len(d[0]) >= 15], dtype=np.int64)
    el_pool_struct = prot_struct[el_pool_pids]

    def _sample_assays(d, cap: int, rng_l: np.random.Generator, max_per: int = 260):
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
        if not ix_l: return m[:0], gc[:0], yac[:0], yns[:0], 0
        sel = np.concatenate(ix_l)
        return m[sel], np.concatenate(gc_l), yac[sel], yns[sel], ng

    keys = [
        "svr14v_raw", "svc14v_bin",
        "diffsvr_14v_ac", "diffsvr_14v_ns", "diffsvr_14v_tight_ac",
        "diffsvr_mt_ac", "diffsvr_mt_ns",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in keys}

    t_pt = time.time()
    print(f"[CPU Weapon 5 Diff-SVR] Solving Exact RKHS Diff-SVR + Multi-Task Diff-SVR + Raw SVR/SVC across {len(target_pids):,} targets (48 CPU threads)...", flush=True)

    def _solve_target(pid: int) -> Tuple[int, Dict[str, np.ndarray]]:
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        if len(q_mids) == 0:
            return pid, {}
        rng_l = np.random.default_rng(SEED + 85000 + pid)
        rp: Dict[str, np.ndarray] = {}

        # A) Raw pChEMBL Kernel SVR (eps=0.18) + Kernel SVC (calibrated decision margin!)
        if pid in tr_all_by_p and len(tr_all_by_p[pid][0]) >= 6:
            m_tr, yr_tr, yb_tr = tr_all_by_p[pid]
            if len(m_tr) > 2400:
                tk = rng_l.choice(len(m_tr), 2400, replace=False)
                m_tr, yr_tr, yb_tr = m_tr[tk], yr_tr[tk], yb_tr[tk]
            K_tt = _compute_k14(m_tr, m_tr)
            K_qt = _compute_k14(q_mids, m_tr)
            rp["svr14v_raw"] = SVR(kernel="precomputed", C=2.2, epsilon=0.18, cache_size=64).fit(K_tt, yr_tr).predict(K_qt).astype(np.float32)
            if yb_tr.min() != yb_tr.max():
                rp["svc14v_bin"] = SVC(kernel="precomputed", C=1.6, cache_size=64).fit(K_tt, yb_tr).decision_function(K_qt).astype(np.float32)
            else:
                rp["svc14v_bin"] = np.full(len(q_mids), 2.5 if yb_tr[0] == 1 else -2.5, dtype=np.float32)

        # B) Exact RKHS Assay-Centered Differential SVR (`P_ac K P_ac` -> exact sparse L1 epsilon-insensitive margin!)
        if pid in tr_el_by_p and len(tr_el_by_p[pid][0]) >= 9:
            m_el, gc_el, yac_el, yns_el, ng_el = _sample_assays(tr_el_by_p[pid], cap=2200, rng_l=rng_l)
            if len(m_el) >= 9 and ng_el >= 1:
                K_tt = _compute_k14(m_el, m_el)
                K_qt = _compute_k14(q_mids, m_el)

                # Linear K_14v Diff-SVR (ac & ns)
                Kd = _center_cols_np(K_tt, gc_el, ng_el)
                Kd = _center_cols_np(Kd.T, gc_el, ng_el).T
                Kd = 0.5 * (Kd + Kd.T)
                Kd[np.arange(len(Kd)), np.arange(len(Kd))] += 1e-4
                Kqd = _center_cols_np(K_qt, gc_el, ng_el)

                rp["diffsvr_14v_ac"] = SVR(kernel="precomputed", C=2.5, epsilon=0.18, cache_size=64).fit(Kd, yac_el).predict(Kqd).astype(np.float32)
                rp["diffsvr_14v_ns"] = SVR(kernel="precomputed", C=2.5, epsilon=0.15, cache_size=64).fit(Kd, yns_el).predict(Kqd).astype(np.float32)

                # Tight Squared K_14v^2 Diff-SVR (sharp local scaffold-hop SAR cliffs!)
                Kd2 = _center_cols_np(K_tt * K_tt, gc_el, ng_el)
                Kd2 = _center_cols_np(Kd2.T, gc_el, ng_el).T
                Kd2 = 0.5 * (Kd2 + Kd2.T)
                Kd2[np.arange(len(Kd2)), np.arange(len(Kd2))] += 1e-4
                Kqd2 = _center_cols_np(K_qt * K_qt, gc_el, ng_el)
                rp["diffsvr_14v_tight_ac"] = SVR(kernel="precomputed", C=3.0, epsilon=0.16, cache_size=64).fit(Kd2, yac_el).predict(Kqd2).astype(np.float32)

        # C) Multi-Task PharmTwin + SaProt-650M 14-View Diff-SVR!
        sims_s = el_pool_struct @ prot_struct[pid]
        sap_n = [int(el_pool_pids[j]) for j in np.argsort(-sims_s)[:8] if int(el_pool_pids[j]) != pid and sims_s[j] >= 0.48][:4]
        sims_ph = S_pharm[pid, el_pool_pids]
        ph_n = [int(el_pool_pids[j]) for j in np.argsort(-sims_ph)[:8] if int(el_pool_pids[j]) != pid and sims_ph[j] >= 0.14][:4]
        nbrs = list(dict.fromkeys(sap_n + ph_n))[:6]

        m_l, p_l, gc_l, yac_l, yns_l, g_off = [], [], [], [], [], 0
        if pid in tr_el_by_p and len(tr_el_by_p[pid][0]) >= 3:
            m0, gc0, yac0, yns0, ng0 = _sample_assays(tr_el_by_p[pid], cap=1400, rng_l=rng_l, max_per=200)
            if len(m0) >= 3 and ng0 >= 1:
                m_l.append(m0); p_l.append(np.full(len(m0), pid, np.int64)); gc_l.append(gc0 + g_off); yac_l.append(yac0); yns_l.append(yns0); g_off += ng0
        for hp in nbrs:
            mh, gch, yach, ynsh, ngh = _sample_assays(tr_el_by_p[hp], cap=220, rng_l=rng_l, max_per=140)
            if len(mh) >= 3 and ngh >= 1:
                m_l.append(mh); p_l.append(np.full(len(mh), hp, np.int64)); gc_l.append(gch + g_off); yac_l.append(yach); yns_l.append(ynsh); g_off += ngh
        if m_l and g_off >= 1:
            mc, pc, gcc = np.concatenate(m_l), np.concatenate(p_l), np.concatenate(gc_l)
            yacc, ynsc = np.concatenate(yac_l), np.concatenate(yns_l)
            pe_cat = prot_joint[pc].astype(np.float64); pe_q = prot_joint[pid : pid + 1].astype(np.float64)
            Kp_tt = np.exp(-np.maximum(2.0 - 2.0 * (pe_cat @ pe_cat.T), 0.0) / (2.0 * 0.50 * 0.50))
            Kp_qt = np.exp(-np.maximum(2.0 - 2.0 * (pe_q @ pe_cat.T), 0.0) / (2.0 * 0.50 * 0.50))
            Kmt_tt = (_compute_k14(mc, mc) ** 2) * Kp_tt
            Kmt_qt = (_compute_k14(q_mids, mc) ** 2) * Kp_qt
            Kd = _center_cols_np(Kmt_tt, gcc, g_off)
            Kd = _center_cols_np(Kd.T, gcc, g_off).T
            Kd = 0.5 * (Kd + Kd.T)
            Kd[np.arange(len(Kd)), np.arange(len(Kd))] += 1e-4
            Kqd = _center_cols_np(Kmt_qt, gcc, g_off)
            rp["diffsvr_mt_ac"] = SVR(kernel="precomputed", C=2.8, epsilon=0.18, cache_size=64).fit(Kd, yacc).predict(Kqd).astype(np.float32)
            rp["diffsvr_mt_ns"] = SVR(kernel="precomputed", C=2.8, epsilon=0.15, cache_size=64).fit(Kd, ynsc).predict(Kqd).astype(np.float32)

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
                print(f"  [CPU Diff-SVR] {done}/{len(target_pids)} targets ({time.time() - t_pt:.1f}s)", flush=True)

    save_d, res = {}, {}
    print("\n" + "=" * 116)
    print("STAGE 9 CPU WEAPON 5: EXACT RKHS ASSAY-CENTERED DIFFERENTIAL SVR (`Diff-SVR`) + MULTI-TASK + RAW SVR/SVC!")
    print("=" * 116)
    for k in keys:
        save_d[f"val_{k}"] = out_va[k]; save_d[f"test_{k}"] = out_te[k]
        mv = _eval_split(va_df, out_va[k]); mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(f"  [{k:22s}] VAL: {mv['macro_spearman']:.4f}/{mv['weighted_spearman']:.4f} | TEST(3972): {mt['macro_spearman']:.4f}/{mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}", flush=True)
    np.savez_compressed(STAGE9_DIR / "preds_stage9_cpu_diffsvr_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_cpu_diffsvr_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 CPU WEAPON 5 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
