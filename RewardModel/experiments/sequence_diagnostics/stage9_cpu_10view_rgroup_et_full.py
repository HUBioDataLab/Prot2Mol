"""Stage 9 CPU Weapon 2 (0 GPU!): 10-View Uncompressed (8,043-dim) Within-Assay-Demeaned R-Group SAR
+ Multi-Task PharmTwin/SaProt Linear Diff-Kernel + 10-View Per-Target ExtraTrees QSAR!

Runs 100% on idle CPU cores (`CUDA_VISIBLE_DEVICES=''`) while Weapon 4 trains on GPU 4!
Combines:
  - All 6,251 uncompressed 7-View chemistry bits (RDKit210 + ChemPlus + FCFP4/6 + Gobbi2D + ECFP4 + AP/TT/MACCS + RDKPath)
  - Isotropic train_full-standardized Exact Arc-Cosine MoLFormer-XL (768d) + Fine-Tuned SELFormer (768d) + 2D-GINE (256d)
  -> 8,043 uncompressed multi-modal features!
Solves strictly inside `train_full` (0.0% Bemis-Murcko scaffold overlap asserted):
  1. Per-Target 8,043-dim Within-Assay-Demeaned R-Group Ridge (`rg10v_pt_ac`, `rg10v_pt_ns`) + Raw (`rg10v_pt_raw`, `rg10v_pt_bin`)
  2. Multi-Task (SaProt-650M + ProtT5 + ESM2 + Empirical PharmTwin) 8,043-dim Within-Assay-Demeaned Linear Diff-GP
     (`rg10v_mt_ac`, `rg10v_mt_ns`) — exact linear multi-target scaffold-cancelled SAR across all 8,043 dims!
  3. 10-View Per-Target Bagged ExtraTrees QSAR (`et10v_pt_raw`, `et10v_pt_ac`, `et10v_pt_ns`, `et10v_pt_bin`) on 530d
     `[MoLFormer96, SELFormer96, GINE64, Pharm64, RDKit210]`!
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
    print("[CPU 10-View R-Group + ET ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    # Memory-map all 10 molecular views!
    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy", mmap_mode="r")
    cplus = np.load(STAGE9_DIR / "chem_plus_z.npy", mmap_mode="r")
    fcfp4 = np.load(STAGE9_DIR / "fcfp4.npy", mmap_mode="r")
    fcfp6 = np.load(STAGE9_DIR / "fcfp6.npy", mmap_mode="r")
    gobbi = np.load(STAGE9_DIR / "gobbi2d.npy", mmap_mode="r")
    ecfp4 = np.load(STAGE9_DIR / "ecfp4.npy", mmap_mode="r")
    atm = np.load(STAGE9_DIR / "ap_tt_maccs.npy", mmap_mode="r")
    rdkp = np.load(STAGE9_DIR / "rdkpath.npy", mmap_mode="r")
    emb_mf_raw = np.load(STAGE9_DIR / "emb_molformer_ft.npy", mmap_mode="r")
    emb_sf_raw = np.load(STAGE9_DIR / "emb_selformer_ft.npy", mmap_mode="r")
    emb_gn_raw = np.load(STAGE9_DIR / "emb_g9c_z.npy", mmap_mode="r")

    # Compute strict train_full-only mean/std on MoLFormer & SELFormer (subsampled 120k unique train mols -> 2s!)
    rng = np.random.default_rng(SEED + 981)
    tr_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    sub_u = rng.choice(tr_u, min(120_000, len(tr_u)), replace=False)
    mf_mu = emb_mf_raw[sub_u].astype(np.float32).mean(axis=0, keepdims=True)
    mf_sd = np.maximum(emb_mf_raw[sub_u].astype(np.float32).std(axis=0, keepdims=True), 1e-5)
    sf_mu = emb_sf_raw[sub_u].astype(np.float32).mean(axis=0, keepdims=True)
    sf_sd = np.maximum(emb_sf_raw[sub_u].astype(np.float32).std(axis=0, keepdims=True), 1e-5)

    def gather_8043(mids: np.ndarray) -> np.ndarray:
        mf = np.clip((emb_mf_raw[mids].astype(np.float32) - mf_mu) / mf_sd, -6.0, 6.0)
        mf = (mf / np.maximum(np.linalg.norm(mf, axis=1, keepdims=True), 1e-6)) * 11.0
        sf = np.clip((emb_sf_raw[mids].astype(np.float32) - sf_mu) / sf_sd, -6.0, 6.0)
        sf = (sf / np.maximum(np.linalg.norm(sf, axis=1, keepdims=True), 1e-6)) * 9.0
        gn = emb_gn_raw[mids].astype(np.float32)
        gn = (gn / np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-6)) * 9.0
        return np.concatenate([
            rdkit[mids].astype(np.float32) * 0.35,
            cplus[mids].astype(np.float32) * 0.25,
            np.log1p(fcfp4[mids].astype(np.float32)),
            np.log1p(fcfp6[mids].astype(np.float32)) * 0.85,
            np.log1p(gobbi[mids].astype(np.float32)) * 0.90,
            np.log1p(ecfp4[mids].astype(np.float32)) * 0.85,
            np.log1p(atm[mids].astype(np.float32)) * 0.70,
            np.log1p(rdkp[mids].astype(np.float32)) * 0.60,
            mf, sf, gn,
        ], axis=1).astype(np.float32)

    # Compact 530d 10-view SVD bank for Per-Target ExtraTrees (already fit strictly on train_full in Weapon 3!)
    z_svd = np.load(STAGE9_DIR / "mol_lm_svd_cache.npz")
    X_et530 = np.concatenate([
        z_svd["mol_mf"].astype(np.float32),
        z_svd["mol_sf"].astype(np.float32),
        z_svd["mol_gn"].astype(np.float32),
        z_svd["mol_ph"].astype(np.float32),
        np.load(STAGE9_DIR / "rdkit210_z.npy").astype(np.float32),
    ], axis=1).astype(np.float32)

    # Joint 4-View Protein Similarity Matrix (SaProt-650M + ProtT5 + ESM2 + train-only PharmTwin!)
    u_esm = _l2(np.load(STAGE9_DIR / "prot_mean_esm150.npy") - np.load(STAGE9_DIR / "prot_mean_esm150.npy").mean(0, keepdims=True))
    u_sap = _l2(np.load(STAGE9_DIR / "prot_mean_saprot650.npy") - np.load(STAGE9_DIR / "prot_mean_saprot650.npy").mean(0, keepdims=True))
    u_t5 = _l2(np.load(STAGE9_DIR / "prot_mean_prott5.npy") - np.load(STAGE9_DIR / "prot_mean_prott5.npy").mean(0, keepdims=True))
    S_pharm = np.load(STAGE9_DIR / "prot_pharmtwin_sim.npy").astype(np.float32)
    u_ph_p = _l2(np.load(STAGE9_DIR / "prot_pharmtwin_spec.npy"))
    prot_struct = _l2(np.concatenate([0.50 * u_sap, 0.30 * u_t5, 0.20 * u_esm], axis=1))
    prot_joint = _l2(np.concatenate([0.60 * prot_struct, 0.40 * u_ph_p], axis=1))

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

    # Index ALL train_full targets (needed for homolog/PharmTwin sharing!)
    tr_all_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_df.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(y_raw=("pchembl_value", "mean"), y_bin=("binary_label", "mean")).reset_index()
        tr_all_by_p[int(pid)] = (g["mol_index"].to_numpy(np.int64), g["y_raw"].to_numpy(np.float32), g["y_bin"].to_numpy(np.float32))

    tr_el_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        gcodes, _ = pd.factorize(grp["group_id"].to_numpy(), sort=False)
        tr_el_by_p[int(pid)] = (
            grp["mol_index"].to_numpy(np.int64),
            gcodes.astype(np.int32),
            grp["y_ac"].to_numpy(np.float32),
            grp["y_ns"].to_numpy(np.float32),
        )

    el_pool_pids = np.array([p for p, d in tr_el_by_p.items() if len(d[0]) >= 15], dtype=np.int64)
    el_pool_struct = prot_struct[el_pool_pids]

    def _sample_assays(d: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], cap: int, rng_l: np.random.Generator, max_per: int = 350):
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

    def _dual_ridge(X: np.ndarray, Y: np.ndarray, lam: float, Xq: np.ndarray, K_prot_tt: np.ndarray | None = None, K_prot_qt: np.ndarray | None = None) -> np.ndarray:
        K = (X @ X.T).astype(np.float64)
        Kq = (Xq @ X.T).astype(np.float64)
        if K_prot_tt is not None and K_prot_qt is not None:
            K *= K_prot_tt
            Kq *= K_prot_qt
        K[np.arange(len(K)), np.arange(len(K))] += lam
        alpha = np.linalg.solve(K, Y.astype(np.float64))
        return (Kq @ alpha).astype(np.float32)

    keys = [
        "rg10v_pt_raw", "rg10v_pt_bin", "rg10v_pt_ac", "rg10v_pt_ns",
        "rg10v_mt_ac", "rg10v_mt_ns",
        "et10v_pt_raw", "et10v_pt_ac", "et10v_pt_ns", "et10v_pt_bin",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in keys}

    t_pt = time.time()
    print(f"[CPU 10-View R-Group + ET] Solving 8,043-dim R-Group + Multi-Task PharmTwin/SaProt + 10-View ET across {len(target_pids):,} targets...", flush=True)

    def _solve_target(pid: int) -> Tuple[int, Dict[str, np.ndarray]]:
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        if len(q_mids) == 0:
            return pid, {}
        rng_l = np.random.default_rng(SEED + 60000 + pid)
        Xq_8k = gather_8043(q_mids)
        Xq_et = X_et530[q_mids]
        rp: Dict[str, np.ndarray] = {}

        # A) Per-Target 8,043-dim Raw Ridge + 10-View ExtraTrees (y_raw & y_bin)
        if pid in tr_all_by_p and len(tr_all_by_p[pid][0]) >= 6:
            m_tr, yr_tr, yb_tr = tr_all_by_p[pid]
            if len(m_tr) > 4500:
                tk = rng_l.choice(len(m_tr), 4500, replace=False)
                m_tr, yr_tr, yb_tr = m_tr[tk], yr_tr[tk], yb_tr[tk]
            mu_r, mu_b = float(yr_tr.mean()), float(yb_tr.mean())
            X_tr = gather_8043(m_tr)
            X_mu = X_tr.mean(axis=0, keepdims=True)
            Y_c = np.stack([yr_tr - mu_r, yb_tr - mu_b], axis=1)
            pr = _dual_ridge(X_tr - X_mu, Y_c, lam=320.0, Xq=Xq_8k - X_mu)
            rp["rg10v_pt_raw"] = pr[:, 0] + mu_r
            rp["rg10v_pt_bin"] = pr[:, 1] + mu_b

            if len(m_tr) >= 25:
                X_et_tr = X_et530[m_tr]
                et_r = ExtraTreesRegressor(n_estimators=140, max_features=0.22, min_samples_leaf=3, n_jobs=1, random_state=SEED + pid).fit(X_et_tr, yr_tr)
                rp["et10v_pt_raw"] = et_r.predict(Xq_et).astype(np.float32)
                et_b = ExtraTreesRegressor(n_estimators=120, max_features=0.22, min_samples_leaf=4, n_jobs=1, random_state=SEED + 10000 + pid).fit(X_et_tr, yb_tr)
                rp["et10v_pt_bin"] = et_b.predict(Xq_et).astype(np.float32)

        # B) Per-Target 8,043-dim WITHIN-ASSAY DEMEANED R-Group Ridge + 10-View ExtraTrees (y_ac & y_ns)
        if pid in tr_el_by_p and len(tr_el_by_p[pid][0]) >= 9:
            m_el, gc_el, yac_el, yns_el = _sample_assays(tr_el_by_p[pid], cap=4200, rng_l=rng_l)
            if len(m_el) >= 9:
                X_el = gather_8043(m_el)
                for g_ in np.unique(gc_el):
                    ix = np.nonzero(gc_el == g_)[0]
                    if len(ix) >= 2:
                        X_el[ix] -= X_el[ix].mean(axis=0, keepdims=True)
                pd_ = _dual_ridge(X_el, np.stack([yac_el, yns_el], axis=1), lam=380.0, Xq=Xq_8k)
                rp["rg10v_pt_ac"] = pd_[:, 0]
                rp["rg10v_pt_ns"] = pd_[:, 1]

                df_e = pd.DataFrame({"m": m_el, "yac": yac_el, "yns": yns_el}).groupby("m", sort=False).mean().reset_index()
                if len(df_e) >= 25:
                    Xe_et = X_et530[df_e["m"].to_numpy(np.int64)]
                    rp["et10v_pt_ac"] = ExtraTreesRegressor(n_estimators=140, max_features=0.22, min_samples_leaf=3, n_jobs=1, random_state=SEED + 20000 + pid).fit(Xe_et, df_e["yac"].to_numpy(np.float32)).predict(Xq_et).astype(np.float32)
                    rp["et10v_pt_ns"] = ExtraTreesRegressor(n_estimators=140, max_features=0.22, min_samples_leaf=3, n_jobs=1, random_state=SEED + 30000 + pid).fit(Xe_et, df_e["yns"].to_numpy(np.float32)).predict(Xq_et).astype(np.float32)

        # C) Multi-Task Joint (SaProt-650M + ProtT5 + ESM2 + Empirical PharmTwin) 8,043-dim Within-Assay Demeaned Linear Diff-GP!
        sims_s = el_pool_struct @ prot_struct[pid]
        top_s = np.argsort(-sims_s)[:8]
        sap_n = [int(el_pool_pids[j]) for j in top_s if int(el_pool_pids[j]) != pid and sims_s[j] >= 0.48][:5]
        sims_ph = S_pharm[pid, el_pool_pids]
        top_ph = np.argsort(-sims_ph)[:8]
        ph_n = [int(el_pool_pids[j]) for j in top_ph if int(el_pool_pids[j]) != pid and sims_ph[j] >= 0.14][:5]
        nbrs = list(dict.fromkeys(sap_n + ph_n))[:7]

        X_l, P_l, Y_l = [], [], []
        if pid in tr_el_by_p and len(tr_el_by_p[pid][0]) >= 3:
            m0, gc0, yac0, yns0 = _sample_assays(tr_el_by_p[pid], cap=2000, rng_l=rng_l, max_per=250)
            if len(m0) >= 3:
                X0 = gather_8043(m0)
                for g_ in np.unique(gc0):
                    ix = np.nonzero(gc0 == g_)[0]
                    if len(ix) >= 2: X0[ix] -= X0[ix].mean(axis=0, keepdims=True)
                X_l.append(X0); P_l.append(np.full(len(m0), pid, np.int64)); Y_l.append(np.stack([yac0, yns0], axis=1))
        for hp in nbrs:
            mh, gch, yach, ynsh = _sample_assays(tr_el_by_p[hp], cap=320, rng_l=rng_l, max_per=180)
            if len(mh) >= 3:
                Xh = gather_8043(mh)
                for g_ in np.unique(gch):
                    ix = np.nonzero(gch == g_)[0]
                    if len(ix) >= 2: Xh[ix] -= Xh[ix].mean(axis=0, keepdims=True)
                X_l.append(Xh); P_l.append(np.full(len(mh), hp, np.int64)); Y_l.append(np.stack([yach, ynsh], axis=1))
        if X_l:
            X_cat = np.concatenate(X_l, axis=0)
            P_cat = np.concatenate(P_l)
            Y_cat = np.concatenate(Y_l, axis=0)
            pe = prot_joint[P_cat].astype(np.float64)
            pq = prot_joint[pid : pid + 1].astype(np.float64)
            d2_tt = np.maximum(2.0 - 2.0 * (pe @ pe.T), 0.0)
            d2_qt = np.maximum(2.0 - 2.0 * (pq @ pe.T), 0.0)
            Kp_tt = np.exp(-d2_tt / (2.0 * 0.50 * 0.50))
            Kp_qt = np.exp(-d2_qt / (2.0 * 0.50 * 0.50))
            pmt = _dual_ridge(X_cat, Y_cat, lam=420.0, Xq=Xq_8k, K_prot_tt=Kp_tt, K_prot_qt=Kp_qt)
            rp["rg10v_mt_ac"] = pmt[:, 0]
            rp["rg10v_mt_ns"] = pmt[:, 1]

        return pid, rp

    done = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for pid, rp in ex.map(_solve_target, target_pids):
            vm = va_by_p.get(pid, np.empty(0, np.int64))
            tm = te_by_p.get(pid, np.empty(0, np.int64))
            n_vm = len(vm)
            for k, arr in rp.items():
                if n_vm > 0: out_va[k][vm] = arr[:n_vm]
                if len(tm) > 0: out_te[k][tm] = arr[n_vm:]
            done += 1
            if done % 300 == 0 or done == len(target_pids):
                print(f"  [CPU 10-View R-Group + ET] {done}/{len(target_pids)} targets solved ({time.time() - t_pt:.1f}s)", flush=True)

    save_d, res = {}, {}
    print("\n" + "=" * 108)
    print("STAGE 9 CPU WEAPON 2: 10-VIEW (8,043-DIM) MULTI-TASK PHARMTWIN+SaProt R-GROUP SAR + 10-VIEW EXTRATREES!")
    print("=" * 108)
    for k in keys:
        save_d[f"val_{k}"] = out_va[k]; save_d[f"test_{k}"] = out_te[k]
        mv = _eval_split(va_df, out_va[k]); mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(
            f"  [{k:16s}] VAL_FULL: rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} | "
            f"UNTOUCHED TEST(3972): rho={mt['macro_spearman']:.4f} w={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}",
            flush=True,
        )
    np.savez_compressed(STAGE9_DIR / "preds_stage9_cpu_10view_rgroup_et_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_cpu_10view_rgroup_et_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 CPU WEAPON 2 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
