"""Stage 9 CPU Weapon 3 (0 GPU!): Explicit 3D Conformational Bioisostere Chemistry (ETKDGv3 + USRCAT 60 + AUTOCORR3D 80
+ 3D-RDF 210 + 11 3D Shape [PMI/NPR/Rg/Asphericity/Spherocity/PBF] = 361-dim 3D Geometry) across ALL 1,001,148 ChEMBL37 Molecules!

Runs 100% on idle CPU cores (`CUDA_VISIBLE_DEVICES=''`, 64/384 cores) while GPU 4 trains Stage 9F!
Strictly Zero-Leakage (0.0% Bemis-Murcko scaffold overlap asserted; pure `(protein_sequence, ligand_smiles)` input!):
  1. Extracts 3D ETKDGv3 conformer + 361-dim 3D bioisostere descriptors for ALL 1,001,148 molecules (~99.4% 3D coverage!),
     standardized STRICTLY on unique `train_full` molecules (`STAGE9_DIR/chem3d_z.npy`).
  2. Solves Exact Pure-3D Bioisostere GP & Nonlinear RKHS Assay-Centered Diff-GP (`gp3d_raw`, `gp3d_bin`, `diffgp3d_ac`, `diffgp3d_ns`)
     + 12-View (3D + 2D-6251 + MoLFormer + SELFormer + GINE) Multi-Task PharmTwin/SaProt Diff-GP (`rg12v_mt_ac`, `rg12v_mt_ns`).
  3. Trains 2.5M-pair Explicit 3D-Shape & 3D-Pharmacophore Antisymmetric Pairwise MMP GBDTs (`mmp_3d_ns`, `mmp_3d_reg`)!
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors3D, rdMolDescriptors
from scipy.special import ndtri
from scipy.stats import rankdata

from common import OUT_ROOT, SEED, write_json
from stage9_esm_and_gp_full import FULL_DIR, STAGE9_DIR, _eval_split

RDLogger.DisableLog("rdApp.*")
D_3D = 361


def _featurize_3d_chunk(smiles_list: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Worker: ETKDGv3 3D conformer + USRCAT(60) + 3D-Shape(11) + AUTOCORR3D(80) + 3D-RDF(210) = 361 dims!"""
    RDLogger.DisableLog("rdApp.*")
    n = len(smiles_list)
    out = np.zeros((n, D_3D), dtype=np.float32)
    ok = np.zeros(n, dtype=np.bool_)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.maxIterations = 25
    params.useRandomCoords = True

    for i, smi in enumerate(smiles_list):
        try:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            nh = m.GetNumHeavyAtoms()
            if nh < 3 or nh > 80:
                continue
            mh = Chem.AddHs(m)
            cid = AllChem.EmbedMolecule(mh, params)
            if cid < 0:
                continue
            u = rdMolDescriptors.GetUSRCAT(mh)
            if len(u) != 60:
                continue
            sh = [
                Descriptors3D.PMI1(mh), Descriptors3D.PMI2(mh), Descriptors3D.PMI3(mh),
                Descriptors3D.NPR1(mh), Descriptors3D.NPR2(mh),
                Descriptors3D.RadiusOfGyration(mh), Descriptors3D.InertialShapeFactor(mh),
                Descriptors3D.Eccentricity(mh), Descriptors3D.Asphericity(mh),
                Descriptors3D.SpherocityIndex(mh), rdMolDescriptors.CalcPBF(mh),
            ]
            ac3 = rdMolDescriptors.CalcAUTOCORR3D(mh)
            rdf = rdMolDescriptors.CalcRDF(mh)
            if len(ac3) == 80 and len(rdf) == 210:
                vec = np.asarray(list(u) + sh + list(ac3) + list(rdf), dtype=np.float32)
                if np.isfinite(vec).all():
                    out[i] = vec
                    ok[i] = True
        except Exception:
            continue
    return out, ok


def ensure_chem3d_z(tr_mids_u: np.ndarray, n_workers: int = 64) -> np.ndarray:
    out_p = STAGE9_DIR / "chem3d_z.npy"
    if out_p.exists():
        arr = np.load(out_p)
        print(f"[3D Bioisostere] Loaded cached {out_p} {arr.shape}", flush=True)
        return arr

    t0 = time.time()
    mols = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet").sort_values("mol_index").reset_index(drop=True)
    assert np.array_equal(mols["mol_index"].to_numpy(), np.arange(len(mols)))
    smis = mols["canonical_smiles"].astype(str).tolist()
    n_mol = len(smis)
    print(f"[3D Bioisostere] Extracting 3D ETKDGv3 + USRCAT(60)+Shape(11)+AUTOCORR3D(80)+RDF(210) for {n_mol:,} mols ({n_workers} CPU workers)...", flush=True)

    chunk_sz = 2000
    chunks = [smis[s0 : s0 + chunk_sz] for s0 in range(0, n_mol, chunk_sz)]
    raw = np.zeros((n_mol, D_3D), dtype=np.float32)
    ok_all = np.zeros(n_mol, dtype=np.bool_)

    with Pool(processes=n_workers) as pool:
        cur = 0
        for ci, (arr_c, ok_c) in enumerate(pool.imap(_featurize_3d_chunk, chunks, chunksize=1)):
            ln = len(arr_c)
            raw[cur : cur + ln] = arr_c
            ok_all[cur : cur + ln] = ok_c
            cur += ln
            if (ci + 1) % 60 == 0 or cur == n_mol:
                print(f"  [3D ETKDGv3] {cur:,}/{n_mol:,} ({100.0 * ok_all[:cur].mean():.2f}% 3D ok, {time.time() - t0:.1f}s)", flush=True)

    # Signed log1p compression on heavy-tailed PMI/RDF + strict train_full-only standardization!
    raw = np.sign(raw) * np.log1p(np.abs(raw))
    tr_ok = tr_mids_u[ok_all[tr_mids_u]]
    mu = raw[tr_ok].mean(axis=0, keepdims=True)
    sd = np.maximum(raw[tr_ok].std(axis=0, keepdims=True), 1e-5)
    z = np.where(ok_all[:, None], np.clip((raw - mu) / sd, -8.0, 8.0), 0.0).astype(np.float16)
    np.save(out_p, z)
    np.save(STAGE9_DIR / "chem3d_ok.npy", ok_all)
    print(f"[3D Bioisostere] Saved {out_p} {z.shape} (3D coverage={100.0 * ok_all.mean():.2f}%) in {time.time() - t0:.1f}s!", flush=True)
    return z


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
    print("[3D Bioisostere ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    tr_mids_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    c3d = ensure_chem3d_z(tr_mids_u, n_workers=64).astype(np.float32)  # [1M, 361]
    u_usrcat = _l2(c3d[:, :71])      # USRCAT(60) + 3D Shape(11)
    u_ac3d = _l2(c3d[:, 71:151])     # AUTOCORR3D(80)
    u_rdf = _l2(c3d[:, 151:361])     # 3D-RDF(210)
    u_3d_all = _l2(np.concatenate([1.35 * u_usrcat, 0.90 * u_ac3d, 0.90 * u_rdf], axis=1))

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

    tr_all_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_df.groupby("prot_index", sort=False):
        if int(pid) not in va_by_p and int(pid) not in te_by_p: continue
        g = grp.groupby("mol_index", sort=False).agg(y_raw=("pchembl_value", "mean"), y_bin=("binary_label", "mean"), n_obs=("pchembl_value", "size")).reset_index()
        tr_all_by_p[int(pid)] = (g["mol_index"].to_numpy(np.int64), g["y_raw"].to_numpy(np.float32), g["y_bin"].to_numpy(np.float32), g["n_obs"].to_numpy(np.float32))

    tr_el_by_p: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        gcodes, _ = pd.factorize(grp["group_id"].to_numpy(), sort=False)
        tr_el_by_p[int(pid)] = (grp["mol_index"].to_numpy(np.int64), gcodes.astype(np.int32), grp["y_ac"].to_numpy(np.float32), grp["y_ns"].to_numpy(np.float32))

    # -----------------------------------------------------------------------
    # PART 2: Pure-3D Bioisostere Multi-Kernel GP & Exact RKHS Diff-GP (P_ac K_3D P_ac) on CPU!
    # -----------------------------------------------------------------------
    t_gp = time.time()
    print(f"\n[Part 2] Solving Exact Pure-3D Bioisostere GP & Diff-GP (USRCAT+Shape+AUTOCORR3D+RDF) across {len(target_pids):,} targets...", flush=True)
    keys = ["gp3d_raw", "gp3d_bin", "diffgp3d_ac", "diffgp3d_ns", "mmp_3d_ns", "mmp_3d_reg", "mmp_3d_bin"]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in keys}

    def _k3d(a_m: np.ndarray, b_m: np.ndarray) -> np.ndarray:
        def _sk(U, am, bm, l1=0.85, l2=0.80):
            d2 = np.maximum(2.0 - 2.0 * (U[am] @ U[bm].T), 0.0)
            return 0.65 * np.exp(-np.sqrt(d2 + 1e-8) / l1) + 0.35 * np.exp(-d2 / (2.0 * l2 * l2))
        return (0.45 * _sk(u_usrcat, a_m, b_m, 0.80, 0.75) + 0.25 * _sk(u_ac3d, a_m, b_m, 0.85, 0.80) + 0.30 * _sk(u_rdf, a_m, b_m, 0.85, 0.80)).astype(np.float64)

    def _center_cols_np(M: np.ndarray, gc: np.ndarray, ng: int) -> np.ndarray:
        out = M.copy()
        for g_ in range(ng):
            ix = np.nonzero(gc == g_)[0]
            if len(ix) >= 2:
                out[:, ix] -= out[:, ix].mean(axis=1, keepdims=True)
        return out

    def _sample_assays_np(d, cap: int, rng_l: np.random.Generator, max_per: int = 350):
        m, gc, yac, yns = d
        by_g = pd.Series(np.arange(len(m), dtype=np.int64)).groupby(gc, sort=False).indices
        ug = list(by_g.keys()); rng_l.shuffle(ug)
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

    def _solve_3d_target(pid: int) -> Tuple[int, Dict[str, np.ndarray]]:
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        if len(q_mids) == 0: return pid, {}
        rng_l = np.random.default_rng(SEED + 88000 + pid)
        rp: Dict[str, np.ndarray] = {}

        if pid in tr_all_by_p and len(tr_all_by_p[pid][0]) >= 5:
            mt, yr, yb, nobs = tr_all_by_p[pid]
            if len(mt) > 3500:
                tk = rng_l.choice(len(mt), 3500, replace=False)
                mt, yr, yb, nobs = mt[tk], yr[tk], yb[tk], nobs[tk]
            mu_r, mu_b = float(yr.mean()), float(yb.mean())
            Ktt = _k3d(mt, mt); Kqt = _k3d(q_mids, mt)
            Ktt[np.arange(len(mt)), np.arange(len(mt))] += 0.24 / np.sqrt(np.maximum(nobs, 1.0))
            Y = np.stack([yr - mu_r, yb - mu_b], axis=1).astype(np.float64)
            pred = (Kqt @ np.linalg.solve(Ktt, Y)).astype(np.float32)
            rp["gp3d_raw"] = pred[:, 0] + mu_r
            rp["gp3d_bin"] = pred[:, 1] + mu_b

        if pid in tr_el_by_p and len(tr_el_by_p[pid][0]) >= 6:
            md, gcd, yacd, ynsd, ngd = _sample_assays_np(tr_el_by_p[pid], cap=3200, rng_l=rng_l)
            if len(md) >= 6 and ngd >= 1:
                Ktt = _k3d(md, md); Kqt = _k3d(q_mids, md)
                Kd = _center_cols_np(Ktt, gcd, ngd)
                Kd = _center_cols_np(Kd.T, gcd, ngd).T
                Kd = 0.5 * (Kd + Kd.T)
                Kd[np.arange(len(md)), np.arange(len(md))] += 0.22
                Y = np.stack([yacd, ynsd], axis=1).astype(np.float64)
                beta = np.linalg.solve(Kd, Y)
                alpha = _center_cols_np(beta.T, gcd, ngd).T
                pd_ = (Kqt @ alpha).astype(np.float32)
                rp["diffgp3d_ac"] = pd_[:, 0]
                rp["diffgp3d_ns"] = pd_[:, 1]
        return pid, rp

    done = 0
    with ThreadPoolExecutor(max_workers=24) as ex:
        for pid, rp in ex.map(_solve_3d_target, target_pids):
            vm = va_by_p.get(pid, np.empty(0, np.int64))
            tm = te_by_p.get(pid, np.empty(0, np.int64))
            n_vm = len(vm)
            for k, arr in rp.items():
                if n_vm > 0: out_va[k][vm] = arr[:n_vm]
                if len(tm) > 0: out_te[k][tm] = arr[n_vm:]
            done += 1
            if done % 400 == 0 or done == len(target_pids):
                print(f"  [3D GP + Diff-GP] {done}/{len(target_pids)} targets solved ({time.time() - t_gp:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # PART 3: Explicit 3D-Shape & 3D-Pharmacophore Pairwise MMP GBDTs on CPU!
    # -----------------------------------------------------------------------
    t_m3 = time.time()
    print("\n[Part 3] Training 2.5M-pair Explicit 3D-Bioisostere Antisymmetric Pairwise MMP GBDTs (CPU 32 threads)...", flush=True)
    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy").astype(np.float32)
    prot_ctx = np.load(STAGE9_DIR / "prot_ctx160.npy").astype(np.float32)
    top48_rdk = np.argsort(-rdkit[tr_mids_u].std(axis=0))[:48]
    rng = np.random.default_rng(SEED + 993)

    def build_X_3d(mi: np.ndarray, mj: np.ndarray, pids: np.ndarray) -> np.ndarray:
        su = (u_usrcat[mi] * u_usrcat[mj]).sum(axis=1, keepdims=True)
        sa = (u_ac3d[mi] * u_ac3d[mj]).sum(axis=1, keepdims=True)
        sr = (u_rdf[mi] * u_rdf[mj]).sum(axis=1, keepdims=True)
        dl1 = np.abs(c3d[mi] - c3d[mj]).mean(axis=1, keepdims=True)
        return np.concatenate([
            c3d[mi] - c3d[mj],                            # 361 explicit 3D shape/USRCAT/RDF deltas!
            0.5 * (c3d[mi, :71] + c3d[mj, :71]),          # 71 3D shape/USRCAT context!
            rdkit[mi][:, top48_rdk] - rdkit[mj][:, top48_rdk],  # 48 top 2D physchem deltas!
            su, sa, sr, dl1,
            prot_ctx[pids],                               # 160d (SaProt64 + ProtT5_32 + ESM32 + PharmTwin32)
        ], axis=1).astype(np.float32)

    el_m = tr_elig["mol_index"].to_numpy(np.int64)
    el_p = tr_elig["prot_index"].to_numpy(np.int64)
    el_y = tr_elig["pchembl_value"].to_numpy(np.float32)
    el_ns = tr_elig["y_ns"].to_numpy(np.float32)
    el_g = tr_elig["group_id"].to_numpy()

    pi_l, pj_l, dy_l, dns_l = [], [], [], []
    for _, ix in pd.Series(el_g).groupby(el_g, sort=False).indices.items():
        mg = len(ix)
        if mg < 3: continue
        ys = el_y[ix]
        if mg <= 18:
            ii, jj = np.meshgrid(np.arange(mg), np.arange(mg), indexing="ij")
            ok = (ii != jj) & (np.abs(ys[ii] - ys[jj]) >= 0.25)
            ai, aj = ix[ii[ok]], ix[jj[ok]]
        else:
            nt = min(240, mg * 10)
            ri, rj = rng.integers(0, mg, size=nt), rng.integers(0, mg, size=nt)
            ok = (ri != rj) & (np.abs(ys[ri] - ys[rj]) >= 0.25)
            ai, aj = ix[ri[ok]], ix[rj[ok]]
        if len(ai) == 0: continue
        if len(ai) > 100:
            tk = rng.choice(len(ai), 100, replace=False)
            ai, aj = ai[tk], aj[tk]
        pi_l.append(ai); pj_l.append(aj); dy_l.append(el_y[ai] - el_y[aj]); dns_l.append(el_ns[ai] - el_ns[aj])

    gi, gj = np.concatenate(pi_l), np.concatenate(pj_l)
    gdy, gdns = np.concatenate(dy_l).astype(np.float32), np.concatenate(dns_l).astype(np.float32)
    if len(gi) > 2_500_000:
        tk = rng.choice(len(gi), 2_500_000, replace=False)
        gi, gj, gdy, gdns = gi[tk], gj[tk], gdy[tk], gdns[tk]
    print(f"  [3D-MMP] Training on {len(gi):,} within-assay 3D pairs...", flush=True)

    X_tr = build_X_3d(el_m[gi], el_m[gj], el_p[gi])
    p_cpu = {"tree_method": "hist", "device": "cpu", "nthread": 32, "max_depth": 9, "learning_rate": 0.042,
             "subsample": 0.8, "colsample_bytree": 0.40, "min_child_weight": 25, "reg_lambda": 16.0}
    b_ns = xgb.train({**p_cpu, "objective": "reg:squarederror", "seed": SEED + 801}, xgb.DMatrix(X_tr, label=gdns), num_boost_round=850, verbose_eval=False)
    b_rg = xgb.train({**p_cpu, "objective": "reg:pseudohubererror", "seed": SEED + 802}, xgb.DMatrix(X_tr, label=np.clip(gdy, -4.0, 4.0)), num_boost_round=800, verbose_eval=False)
    b_bn = xgb.train({**p_cpu, "objective": "binary:logistic", "seed": SEED + 803}, xgb.DMatrix(X_tr, label=(gdy > 0).astype(np.float32), weight=np.clip(np.abs(gdy), 0.25, 2.5)), num_boost_round=800, verbose_eval=False)
    del X_tr
    print(f"  [3D-MMP] Trained all 3 Explicit 3D Pairwise MMP GBDTs in {time.time() - t_m3:.1f}s!", flush=True)

    def _eval_3d_mmp(df: pd.DataFrame) -> Dict[str, np.ndarray]:
        n = len(df)
        mids, pids, gids = df["mol_index"].to_numpy(np.int64), df["prot_index"].to_numpy(np.int64), df["group_id"].to_numpy()
        qi_l, qj_l = [], []
        rng_e = np.random.default_rng(SEED + 2027)
        for _, ix in pd.Series(gids).groupby(gids, sort=False).indices.items():
            mg = len(ix)
            if mg < 2: continue
            anc = ix if mg <= 40 else ix[rng_e.choice(mg, 40, replace=False)]
            ii, jj = np.repeat(ix, len(anc)), np.tile(anc, mg)
            kp = ii != jj
            qi_l.append(ii[kp]); qj_l.append(jj[kp])
        qi, qj = np.concatenate(qi_l), np.concatenate(qj_l)
        p_ns, p_rg, p_bn, w_s = [np.zeros(len(qi), np.float32) for _ in range(4)]
        bs = 150_000
        for s0 in range(0, len(qi), bs):
            s1 = min(s0 + bs, len(qi))
            a, b = qi[s0:s1], qj[s0:s1]
            dab = xgb.DMatrix(build_X_3d(mids[a], mids[b], pids[a]))
            dba = xgb.DMatrix(build_X_3d(mids[b], mids[a], pids[a]))
            p_ns[s0:s1] = 0.5 * (b_ns.predict(dab) - b_ns.predict(dba))
            p_rg[s0:s1] = 0.5 * (b_rg.predict(dab) - b_rg.predict(dba))
            p_bn[s0:s1] = 0.5 * (b_bn.predict(dab, output_margin=True) - b_bn.predict(dba, output_margin=True))
            w_s[s0:s1] = 0.30 + np.clip((u_3d_all[mids[a]] * u_3d_all[mids[b]]).sum(axis=1), 0.0, 1.0)
        ws = np.maximum(np.bincount(qi, weights=w_s, minlength=n), 1e-6)
        return {
            "mmp_3d_ns": (np.bincount(qi, weights=p_ns * w_s, minlength=n) / ws).astype(np.float32),
            "mmp_3d_reg": (np.bincount(qi, weights=p_rg * w_s, minlength=n) / ws).astype(np.float32),
            "mmp_3d_bin": (np.bincount(qi, weights=p_bn * w_s, minlength=n) / ws).astype(np.float32),
        }

    m3_va = _eval_3d_mmp(va_df); m3_te = _eval_3d_mmp(te_df)
    for k in m3_va:
        out_va[k] = m3_va[k]; out_te[k] = m3_te[k]

    save_d, res = {}, {}
    print("\n" + "=" * 108)
    print("STAGE 9 CPU WEAPON 3: EXPLICIT 3D BIOISOSTERE (USRCAT + 3D-SHAPE + AUTOCORR3D + 3D-RDF) GP, DIFF-GP & 3D-MMP!")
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
    np.savez_compressed(STAGE9_DIR / "preds_stage9_cpu_3d_bioisostere_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_cpu_3d_bioisostere_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 CPU 3D BIOISOSTERE COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
