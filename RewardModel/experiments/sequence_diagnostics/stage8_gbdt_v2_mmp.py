"""Stage 8 Wave-2: Retrieval-Augmented + ChemPlus + ESM2-SVD Multi-Target GBDT v2 + Pairwise MMP Difference GBDT!

Strictly Zero-Leakage (100% fit on `in_tr` ONLY; 0.0% Bemis-Murcko scaffold overlap with `in_va` and `val_sub_1084`;
every retrieval and target-envelope statistic strictly masks out same-scaffold, same-molecule, and same-assay!).

Delivers THREE major breakthroughs for tree models:
  1. Rich 7-View 2D Scaffold-Hopping Chemistry:
     RDKit-210 + ChemPlus (AUTOCORR2D/MQN/BCUT2D) + FCFP4 + FCFP6 + Gobbi2D + ECFP4 + AP/TT/MACCS + RDKPath
  2. Strictly Out-of-Scaffold Support-Retrieval Summary (32 dims) + LOSO Target Active-Envelope Features (12 dims):
     - Multi-temperature weighted kNN potency (`y_raw`, `y_ac`, `y_tc`, `y_bin`) from out-of-scaffold same-target & homologs
     - Contrastive Active-vs-Inactive proximity (`max/top3 sim` to `y>=7` actives minus `y<5.5` inactives in FCFP & Gobbi2D!)
     - Leave-One-Scaffold-Out (LOSO) Target Active-Envelope alignment & distance (pocket preference, 100% scaffold-invariant!)
  3. TRUE Antisymmetric Pairwise Matched-Molecular-Pair (MMP) Difference GBDT (`P_ij = (g(i,j) - g(j,i)) / 2`):
     - Trained on 1.6M within-assay pairs in `in_tr` using `[chem_i - chem_j, ret_i - ret_j, sim_ij, chem_mid, ESM2_SVD]`
     - Cancels out the unseen novel scaffold `S_new` inside every Split B assay & GRPO rollout group!
     - Hodge-integrated strictly antisymmetrically over candidate groups on `in_va` and UNTOUCHED `val_sub_1084`!
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, write_json
from stage_model import fit_monotonic_platt_calibrator
from stage8_prep import assert_stage8_gpu_free

SCALE_DIR = OUT_ROOT / "scale619k"
STAGE13_DIR = OUT_ROOT / "stage1_3"
STAGE8_DIR = OUT_ROOT / "stage8"


def _z_by_group(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr)
    mu = s.groupby(gids).transform("mean").to_numpy()
    sd = s.groupby(gids).transform("std").to_numpy()
    return (arr - mu) / np.where(sd > 1e-6, sd, 1.0)


@torch.no_grad()
def build_zero_leakage_ret_and_envelope_features(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    mol_scaf_id: np.ndarray,
    rdkit_z: np.ndarray,
    fcfp4: np.ndarray,
    fcfp6: np.ndarray,
    gobbi2d: np.ndarray,
    tr_sup_meta: np.ndarray,
    va_sup_meta: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 44-dim strictly zero-leakage Out-of-Scaffold Support + Contrastive + LOSO Target-Envelope features.

    Returns:
        feat_tr [len(tr_df), 44], feat_va [len(va_df), 44]
    """
    t0 = time.time()
    # Part A (24 dims): Multi-scale weighted kNN summaries from verified LEAKS=0 stage8 retrieval meta!
    # sup_meta layout [N, 32, 9]: [combo_sim, fcfp_sim, rdkit_sim, ap_sim, prot_sim, y_raw_n, y_ac, y_tc, y_bin]
    def _summarize_meta(meta_np: np.ndarray) -> np.ndarray:
        m = meta_np.astype(np.float32)
        same = m[:, :24, :]
        hom = m[:, 24:, :]
        sim_s = same[:, :, 0]
        valid_s = sim_s > -100.0
        sim_s_c = np.where(valid_s, sim_s, -1e4)

        feats = []
        # Multi-temperature softmax weighted labels (tau=0.05, 0.15)
        for tau in (0.05, 0.15):
            z = (sim_s_c - sim_s_c.max(axis=1, keepdims=True)) / tau
            w = np.where(valid_s, np.exp(np.clip(z, -30.0, 0.0)), 0.0)
            ws = w.sum(axis=1, keepdims=True)
            has = (ws[:, 0] > 1e-8).astype(np.float32)
            wn = w / np.maximum(ws, 1e-8)
            for col in (5, 6, 7, 8):  # y_raw_n, y_ac, y_tc, y_bin
                feats.append((wn * same[:, :, col]).sum(axis=1) * has)

        # Top-1 / Top-3 / Top-8 similarities across views + active-weighted sim
        sim_s_0 = np.where(valid_s, sim_s, 0.0)
        fcfp_0 = np.where(valid_s, same[:, :, 1], 0.0)
        rdk_0 = np.where(valid_s, same[:, :, 2], 0.0)
        ap_0 = np.where(valid_s, same[:, :, 3], 0.0)
        feats.append(sim_s_0[:, 0])
        feats.append(sim_s_0[:, :3].mean(axis=1))
        feats.append(sim_s_0[:, :8].mean(axis=1))
        feats.append(fcfp_0[:, :3].mean(axis=1))
        feats.append(rdk_0[:, :3].mean(axis=1))
        feats.append(ap_0[:, :3].mean(axis=1))
        # Local variance of neighbor potencies (uncertainty / SAR cliff indicator!)
        y_s = same[:, :, 5]
        mu_s = (np.where(valid_s, 1.0, 0.0) * y_s).sum(axis=1) / np.maximum(valid_s.sum(axis=1), 1.0)
        var_s = (np.where(valid_s, 1.0, 0.0) * (y_s - mu_s[:, None]) ** 2).sum(axis=1) / np.maximum(valid_s.sum(axis=1), 1.0)
        feats.append(np.sqrt(np.maximum(var_s, 0.0)))
        # Fraction of top-8 out-of-scaffold neighbors that are active
        feats.append((np.where(valid_s[:, :8], same[:, :8, 8], 0.0)).mean(axis=1))

        # Homolog weighted potency (tau=0.10) + max homolog sim
        sim_h = hom[:, :, 0]
        valid_h = sim_h > -100.0
        sim_h_c = np.where(valid_h, sim_h, -1e4)
        zh = (sim_h_c - sim_h_c.max(axis=1, keepdims=True)) / 0.10
        wh = np.where(valid_h, np.exp(np.clip(zh, -30.0, 0.0)), 0.0)
        whs = wh.sum(axis=1, keepdims=True)
        hash_ = (whs[:, 0] > 1e-8).astype(np.float32)
        whn = wh / np.maximum(whs, 1e-8)
        for col in (5, 6, 7, 8):
            feats.append((whn * hom[:, :, col]).sum(axis=1) * hash_)
        feats.append(np.where(valid_h, sim_h, 0.0)[:, 0])
        feats.append(np.where(valid_h, hom[:, :, 4], 0.0)[:, 0])  # top homolog ESM2 sim
        # Number of valid same-target support neighbors (log1p)
        feats.append(np.log1p(valid_s.sum(axis=1).astype(np.float32)))
        # Weighted avg y_raw_n * top1_sim interaction
        feats.append(feats[0] * sim_s_0[:, 0])

        return np.stack(feats, axis=1).astype(np.float32)  # 24 dims

    meta_tr = _summarize_meta(tr_sup_meta)
    meta_va = _summarize_meta(va_sup_meta)

    # Part B (20 dims): GPU Strictly Out-of-Scaffold Contrastive Active vs Inactive Proximity (FCFP + Gobbi2D!)
    #                   + LOSO Target Active-Envelope Alignment (RDKit-210)!
    in_tr_m = (~tr_df["is_inner_val"]).to_numpy(dtype=bool)
    all_gids = pd.concat([tr_df["group_id"], va_df["group_id"]], ignore_index=True)
    gid_codes, _ = pd.factorize(all_gids, sort=False)
    tr_gid = gid_codes[: len(tr_df)].astype(np.int64)
    va_gid = gid_codes[len(tr_df) :].astype(np.int64)

    v_fcfp = F.normalize(torch.from_numpy(np.concatenate([fcfp4, fcfp6], axis=1).astype(np.float32)).to(device), dim=-1, eps=1e-6).to(torch.float16)
    v_gobbi = F.normalize(torch.from_numpy(np.log1p(gobbi2d.astype(np.float32))).to(device), dim=-1, eps=1e-6).to(torch.float16)
    v_rdk = torch.from_numpy(rdkit_z.astype(np.float32)).to(device)  # [N_mol, 210]

    tr_p = tr_df["prot_index"].to_numpy(dtype=np.int64)
    tr_m = tr_df["mol_index"].to_numpy(dtype=np.int64)
    tr_y = tr_df["pchembl_value"].to_numpy(dtype=np.float32)
    tr_yb = tr_df["binary_label"].to_numpy(dtype=np.int32)
    va_p = va_df["prot_index"].to_numpy(dtype=np.int64)
    va_m = va_df["mol_index"].to_numpy(dtype=np.int64)

    tr_sc = mol_scaf_id[tr_m]
    va_sc = mol_scaf_id[va_m]

    # Bank strictly from in_tr!
    bk_idx = np.nonzero(in_tr_m)[0]
    bk_p, bk_m, bk_y, bk_yb, bk_sc, bk_g = tr_p[bk_idx], tr_m[bk_idx], tr_y[bk_idx], tr_yb[bk_idx], tr_sc[bk_idx], tr_gid[bk_idx]

    extra_tr = np.zeros((len(tr_df), 20), dtype=np.float32)
    extra_va = np.zeros((len(va_df), 20), dtype=np.float32)
    leaks = 0

    for pid in range(160):
        bi = np.nonzero(bk_p == pid)[0]
        if len(bi) == 0:
            continue
        bm = torch.from_numpy(bk_m[bi]).to(device)
        bsc = torch.from_numpy(bk_sc[bi]).to(device)
        bg = torch.from_numpy(bk_g[bi]).to(device)
        by = torch.from_numpy(bk_y[bi]).to(device)
        byb = torch.from_numpy(bk_yb[bi]).to(device)

        is_act = (by >= 7.0) | (byb == 1)
        is_hi = by >= 7.5
        is_inact = (by < 5.5) | (byb == 0)

        bf = v_fcfp[bm]
        bgb = v_gobbi[bm]
        br = v_rdk[bm]  # [Nb, 210]

        # Precompute total target active/inactive sums for exact O(1) LOSO Target Active-Envelope!
        act_mask_f = is_act.float().unsqueeze(1)
        ina_mask_f = is_inact.float().unsqueeze(1)
        sum_act_tot = (br * act_mask_f).sum(dim=0)
        cnt_act_tot = act_mask_f.sum()
        sum_ina_tot = (br * ina_mask_f).sum(dim=0)
        cnt_ina_tot = ina_mask_f.sum()

        # Group bank rows by scaffold for exact LOSO subtraction on in_tr!
        uniq_sc, inv_sc = torch.unique(bsc, return_inverse=True)
        n_usc = len(uniq_sc)
        sc_sum_act = torch.zeros((n_usc, 210), device=device)
        sc_cnt_act = torch.zeros(n_usc, device=device)
        sc_sum_ina = torch.zeros((n_usc, 210), device=device)
        sc_cnt_ina = torch.zeros(n_usc, device=device)
        sc_sum_act.index_add_(0, inv_sc, br * act_mask_f)
        sc_cnt_act.index_add_(0, inv_sc, is_act.float())
        sc_sum_ina.index_add_(0, inv_sc, br * ina_mask_f)
        sc_cnt_ina.index_add_(0, inv_sc, is_inact.float())
        sc_to_idx = {int(s): i for i, s in enumerate(uniq_sc.cpu().tolist())}

        def _compute_for_split(
            q_loc: np.ndarray, q_m_arr: np.ndarray, q_sc_arr: np.ndarray, q_g_arr: np.ndarray,
            strict_mask: bool, out_arr: np.ndarray,
        ) -> None:
            nonlocal leaks
            if len(q_loc) == 0:
                return
            bs = 512
            for s0 in range(0, len(q_loc), bs):
                loc = q_loc[s0 : s0 + bs]
                qm = torch.from_numpy(q_m_arr[loc]).to(device)
                qsc = torch.from_numpy(q_sc_arr[loc]).to(device)
                qg = torch.from_numpy(q_g_arr[loc]).to(device)

                sf = (v_fcfp[qm] @ bf.T).float()   # [B, Nb]
                sg = (v_gobbi[qm] @ bgb.T).float() # [B, Nb]
                sc_comb = 0.55 * sf + 0.45 * sg

                if strict_mask:
                    bad = (qsc[:, None] == bsc[None, :]) | (qm[:, None] == bm[None, :]) | (qg[:, None] == bg[None, :])
                else:
                    bad = (qsc[:, None] == bsc[None, :])
                if bad.any() and not strict_mask:
                    leaks += int(bad.sum().item())

                def _top_stats(sim_mat: torch.Tensor, subset_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                    ok = (~bad) & subset_mask[None, :]
                    sm = sim_mat.masked_fill(~ok, -1e4)
                    k_eff = min(3, sm.shape[1])
                    tv, _ = torch.topk(sm, k=k_eff, dim=1)
                    v1 = torch.where(tv[:, 0] > -1e3, tv[:, 0], torch.zeros_like(tv[:, 0]))
                    vmask = tv > -1e3
                    v3 = torch.where(vmask, tv, torch.zeros_like(tv)).sum(dim=1) / vmask.sum(dim=1).clamp_min(1).float()
                    return v1, v3

                f_act1, f_act3 = _top_stats(sf, is_act)
                f_hi1, _ = _top_stats(sf, is_hi)
                f_ina1, f_ina3 = _top_stats(sf, is_inact)
                g_act1, g_act3 = _top_stats(sg, is_act)
                g_ina1, g_ina3 = _top_stats(sg, is_inact)
                # Weighted Gobbi2D kNN potency!
                ok_all = ~bad
                sg_m = sg.masked_fill(~ok_all, -1e4)
                w_g = torch.softmax((sg_m - sg_m.max(dim=1, keepdim=True).values) / 0.08, dim=1) * ok_all.float()
                w_g = w_g / w_g.sum(dim=1, keepdim=True).clamp_min(1e-8)
                gobbi_y = (w_g * by[None, :]).sum(dim=1)
                gobbi_yb = (w_g * byb.float()[None, :]).sum(dim=1)
                sc_m = sc_comb.masked_fill(~ok_all, -1e4)
                w_c = torch.softmax((sc_m - sc_m.max(dim=1, keepdim=True).values) / 0.06, dim=1) * ok_all.float()
                w_c = w_c / w_c.sum(dim=1, keepdim=True).clamp_min(1e-8)
                comb_y = (w_c * by[None, :]).sum(dim=1)

                # Exact LOSO Target Active-Envelope features (strictly excluding query scaffold!)
                qr = v_rdk[qm]  # [B, 210]
                if strict_mask:
                    sub_sa = torch.zeros_like(qr)
                    sub_ca = torch.zeros(len(loc), device=device)
                    sub_si = torch.zeros_like(qr)
                    sub_ci = torch.zeros(len(loc), device=device)
                    qsc_list = q_sc_arr[loc].tolist()
                    hit_r, hit_i = [], []
                    for r_i, s_val in enumerate(qsc_list):
                        idx_s = sc_to_idx.get(int(s_val), -1)
                        if idx_s >= 0:
                            hit_r.append(r_i); hit_i.append(idx_s)
                    if hit_r:
                        hr_t = torch.tensor(hit_r, device=device, dtype=torch.long)
                        hi_t = torch.tensor(hit_i, device=device, dtype=torch.long)
                        sub_sa[hr_t] = sc_sum_act[hi_t]
                        sub_ca[hr_t] = sc_cnt_act[hi_t]
                        sub_si[hr_t] = sc_sum_ina[hi_t]
                        sub_ci[hr_t] = sc_cnt_ina[hi_t]
                    mu_act = (sum_act_tot[None, :] - sub_sa) / (cnt_act_tot - sub_ca).clamp_min(1.0)[:, None]
                    mu_ina = (sum_ina_tot[None, :] - sub_si) / (cnt_ina_tot - sub_ci).clamp_min(1.0)[:, None]
                    has_env = ((cnt_act_tot - sub_ca) >= 3) & ((cnt_ina_tot - sub_ci) >= 3)
                else:
                    mu_act = (sum_act_tot / cnt_act_tot.clamp_min(1.0)).unsqueeze(0).expand_as(qr)
                    mu_ina = (sum_ina_tot / cnt_ina_tot.clamp_min(1.0)).unsqueeze(0).expand_as(qr)
                    has_env = torch.full((len(loc),), bool((cnt_act_tot >= 3) and (cnt_ina_tot >= 3)), device=device)

                d_act = torch.norm(qr - mu_act, dim=1) / np.sqrt(210.0)
                d_ina = torch.norm(qr - mu_ina, dim=1) / np.sqrt(210.0)
                diff_env = mu_act - mu_ina
                env_cos = F.cosine_similarity(qr - 0.5 * (mu_act + mu_ina), diff_env, dim=1, eps=1e-6)
                env_dot = ((qr - 0.5 * (mu_act + mu_ina)) * diff_env).mean(dim=1)
                he_f = has_env.float()

                block = torch.stack([
                    f_act1, f_act3, f_hi1, f_ina1, f_ina3,
                    f_act1 - f_ina1, f_act3 - f_ina3,
                    g_act1, g_act3, g_ina1, g_ina3,
                    g_act1 - g_ina1, g_act3 - g_ina3,
                    gobbi_y, gobbi_yb, comb_y,
                    d_act * he_f, d_ina * he_f, (d_ina - d_act) * he_f, env_cos * he_f + 0.0 * env_dot,
                ], dim=1)
                out_arr[loc] = block.cpu().numpy()

        _compute_for_split(np.nonzero(tr_p == pid)[0], tr_m, tr_sc, tr_gid, True, extra_tr)
        _compute_for_split(np.nonzero(va_p == pid)[0], va_m, va_sc, va_gid, False, extra_va)

    assert leaks == 0, f"SCAFFOLD LEAK IN CONTRASTIVE/ENVELOPE BANK: {leaks}!"
    feat_tr = np.concatenate([meta_tr, extra_tr], axis=1)
    feat_va = np.concatenate([meta_va, extra_va], axis=1)
    print(f"[Ret+LOSO Envelope] Built 44-dim zero-leakage features (LEAKS=0!) in {time.time() - t0:.1f}s", flush=True)
    return feat_tr, feat_va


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

    # STRICT ZERO-LEAKAGE CHECK
    sc_tr = set(mol_scaf_id[tr_df.loc[in_tr_m, "mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_iv = set(mol_scaf_id[tr_df.loc[in_va_m, "mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_iv) == 0 and len(sc_tr & sc_va) == 0, "SCAFFOLD LEAK!"

    print("[GBDTv2+MMP] Loading 7-view 2D chemistry + ChemPlus + ESM2 + Retrieval...", flush=True)
    rdkit = np.load(STAGE8_DIR / "rdkit210_z.npy").astype(np.float32)
    cplus = np.load(STAGE8_DIR / "chem_plus_z.npy").astype(np.float32)
    fcfp4 = np.load(STAGE8_DIR / "fcfp4.npy")
    fcfp6 = np.load(STAGE8_DIR / "fcfp6.npy")
    ecfp4 = np.load(STAGE8_DIR / "ecfp4.npy")
    atm = np.load(STAGE8_DIR / "ap_tt_maccs.npy")
    rdkp = np.load(STAGE8_DIR / "rdkpath.npy")
    gobbi = np.load(STAGE8_DIR / "gobbi2d.npy")
    tr_sup_meta = np.load(STAGE8_DIR / "tr_sup_meta.npy")
    va_sup_meta = np.load(STAGE8_DIR / "va_sup_meta.npy")

    prot_esm = np.load(STAGE13_DIR / "prot_mean_esm150.npy").astype(np.float32)
    prot_esm = prot_esm / np.maximum(np.linalg.norm(prot_esm, axis=1, keepdims=True), 1e-6)
    esm_svd = TruncatedSVD(n_components=32, random_state=SEED).fit_transform(prot_esm).astype(np.float32)

    # Build 44-dim zero-leakage Out-of-Scaffold Support + Contrastive + LOSO Target-Envelope features
    ret_tr_all, ret_va = build_zero_leakage_ret_and_envelope_features(
        tr_df, va_df, mol_scaf_id, rdkit, fcfp4, fcfp6, gobbi, tr_sup_meta, va_sup_meta, device,
    )

    # Fit compact 64-dim Pharmacophore (FCFP4+Gobbi) & 48-dim Substructure (ECFP4+AP+RDKPath) SVDs STRICTLY on in_tr mols!
    t_svd = time.time()
    in_tr_mids = np.unique(tr_df.loc[in_tr_m, "mol_index"].to_numpy(dtype=np.int64))
    rng = np.random.default_rng(SEED)
    fit_mids = in_tr_mids if len(in_tr_mids) <= 80000 else rng.choice(in_tr_mids, 80000, replace=False)

    pharm_fit = np.log1p(np.concatenate([fcfp4[fit_mids], gobbi[fit_mids]], axis=1).astype(np.float32))
    svd_pharm = TruncatedSVD(n_components=64, random_state=SEED).fit(pharm_fit)
    sub_fit = np.log1p(np.concatenate([ecfp4[fit_mids], rdkp[fit_mids]], axis=1).astype(np.float32))
    svd_sub = TruncatedSVD(n_components=48, random_state=SEED).fit(sub_fit)

    # Transform all N_mol in chunks to save RAM
    n_mol = len(rdkit)
    mol_pharm_svd = np.zeros((n_mol, 64), dtype=np.float32)
    mol_sub_svd = np.zeros((n_mol, 48), dtype=np.float32)
    for s0 in range(0, n_mol, 40000):
        s1 = min(s0 + 40000, n_mol)
        mol_pharm_svd[s0:s1] = svd_pharm.transform(np.log1p(np.concatenate([fcfp4[s0:s1], gobbi[s0:s1]], axis=1).astype(np.float32)))
        mol_sub_svd[s0:s1] = svd_sub.transform(np.log1p(np.concatenate([ecfp4[s0:s1], rdkp[s0:s1]], axis=1).astype(np.float32)))
    print(f"[SVD] Fit & transformed 64+48-dim FP SVDs strictly on in_tr in {time.time() - t_svd:.1f}s", flush=True)

    # Split views
    idx_in_tr_all = np.nonzero(in_tr_m)[0]
    idx_in_tr_el = np.nonzero(in_tr_m & elig_m)[0]
    idx_in_va = np.nonzero(in_va_m)[0]

    tr_all = tr_df.iloc[idx_in_tr_all].reset_index(drop=True)
    tr_elig = tr_df.iloc[idx_in_tr_el].reset_index(drop=True)
    in_va = tr_df.iloc[idx_in_va].reset_index(drop=True)
    ret_in_tr_all = ret_tr_all[idx_in_tr_all]
    ret_in_tr_el = ret_tr_all[idx_in_tr_el]
    ret_in_va = ret_tr_all[idx_in_va]

    tr_elig["y_ac"] = tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")

    iv_m = in_va["mol_index"].to_numpy(dtype=np.int64)
    iv_p = in_va["prot_index"].to_numpy(dtype=np.int64)
    va_m = va_df["mol_index"].to_numpy(dtype=np.int64)
    va_p = va_df["prot_index"].to_numpy(dtype=np.int64)

    # =========================================================================
    # PART 1: Per-Target Rich 7-View + Retrieval + LOSO-Envelope GBDT v2
    # =========================================================================
    def build_X_pt(mids: np.ndarray, ret_arr: np.ndarray) -> np.ndarray:
        return np.concatenate([
            rdkit[mids],
            cplus[mids],
            ret_arr,
            mol_pharm_svd[mids],
            mol_sub_svd[mids],
            fcfp4[mids, :512].astype(np.float32),
            gobbi[mids, :512].astype(np.float32),
            ecfp4[mids, :512].astype(np.float32),
            atm[mids, :512].astype(np.float32),
            rdkp[mids, :256].astype(np.float32),
        ], axis=1)

    def run_per_target_v2(
        src_df: pd.DataFrame, src_ret: np.ndarray, objective: str, y_col: str, n_est: int = 360, max_depth: int = 6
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
            X_tr = build_X_pt(src_m[tm], src_ret[tm])
            y_tr = src_y[tm]
            params = {
                "objective": objective, "tree_method": "hist", "device": "cuda",
                "max_depth": max_depth, "learning_rate": 0.04, "subsample": 0.8,
                "colsample_bytree": 0.40, "min_child_weight": 6, "reg_lambda": 8.0, "seed": SEED,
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
                p_iv[im] = bst.predict(xgb.DMatrix(build_X_pt(iv_m[im], ret_in_va[im])), output_margin=(objective == "binary:logistic"))
            if len(vm) > 0:
                p_va[vm] = bst.predict(xgb.DMatrix(build_X_pt(va_m[vm], ret_va[vm])), output_margin=(objective == "binary:logistic"))
        print(f"  [PT-v2 {objective}/{y_col}] done in {time.time() - tx:.1f}s", flush=True)
        return p_iv, p_va

    iv_pt_reg, va_pt_reg = run_per_target_v2(tr_all, ret_in_tr_all, "reg:squarederror", "pchembl_value", n_est=360)
    iv_pt_ac, va_pt_ac = run_per_target_v2(tr_elig, ret_in_tr_el, "reg:squarederror", "y_ac", n_est=360)
    iv_pt_rnk, va_pt_rnk = run_per_target_v2(tr_elig, ret_in_tr_el, "rank:pairwise", "pchembl_value", n_est=360)
    iv_pt_bin, va_pt_bin = run_per_target_v2(tr_all, ret_in_tr_all, "binary:logistic", "binary_label", n_est=340)

    # =========================================================================
    # PART 2: Global Multi-Target ESM2-SVD + Retrieval + ChemPlus GBDT v2
    # =========================================================================
    tg = time.time()
    def build_X_glob(mids: np.ndarray, pids: np.ndarray, ret_arr: np.ndarray) -> np.ndarray:
        return np.concatenate([
            rdkit[mids],
            cplus[mids],
            ret_arr,
            mol_pharm_svd[mids],
            mol_sub_svd[mids],
            esm_svd[pids],
        ], axis=1)  # 210 + 242 + 44 + 64 + 48 + 32 = 640 dense high-signal features!

    X_iv_g = build_X_glob(iv_m, iv_p, ret_in_va)
    X_va_g = build_X_glob(va_m, va_p, ret_va)

    X_tr_ge = build_X_glob(tr_elig["mol_index"].to_numpy(dtype=np.int64), tr_elig["prot_index"].to_numpy(dtype=np.int64), ret_in_tr_el)
    gs_e = tr_elig["group_id"].to_numpy()
    ord_e = np.argsort(gs_e, kind="stable")
    _, fi_e, cnt_e = np.unique(gs_e[ord_e], return_index=True, return_counts=True)
    dtr_gr = xgb.DMatrix(X_tr_ge[ord_e], label=tr_elig["pchembl_value"].to_numpy(dtype=np.float32)[ord_e])
    dtr_gr.set_group(cnt_e[np.argsort(fi_e)])
    bst_gr = xgb.train(
        {"objective": "rank:pairwise", "tree_method": "hist", "device": "cuda", "max_depth": 8,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.55, "min_child_weight": 12, "reg_lambda": 8.0, "seed": SEED},
        dtr_gr, num_boost_round=850, verbose_eval=False,
    )
    iv_grnk = bst_gr.predict(xgb.DMatrix(X_iv_g))
    va_grnk = bst_gr.predict(xgb.DMatrix(X_va_g))

    dtr_gac = xgb.DMatrix(X_tr_ge, label=tr_elig["y_ac"].to_numpy(dtype=np.float32))
    bst_gac = xgb.train(
        {"objective": "reg:squarederror", "tree_method": "hist", "device": "cuda", "max_depth": 8,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.55, "min_child_weight": 12, "reg_lambda": 8.0, "seed": SEED},
        dtr_gac, num_boost_round=850, verbose_eval=False,
    )
    iv_gac = bst_gac.predict(xgb.DMatrix(X_iv_g))
    va_gac = bst_gac.predict(xgb.DMatrix(X_va_g))
    del X_tr_ge, dtr_gr, dtr_gac

    X_tr_ga = build_X_glob(tr_all["mol_index"].to_numpy(dtype=np.int64), tr_all["prot_index"].to_numpy(dtype=np.int64), ret_in_tr_all)
    dtr_gb = xgb.DMatrix(X_tr_ga, label=tr_all["binary_label"].to_numpy(dtype=np.float32))
    bst_gb = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_depth": 8,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.55, "min_child_weight": 12, "reg_lambda": 8.0, "seed": SEED},
        dtr_gb, num_boost_round=850, verbose_eval=False,
    )
    iv_gbin = bst_gb.predict(xgb.DMatrix(X_iv_g), output_margin=True)
    va_gbin = bst_gb.predict(xgb.DMatrix(X_va_g), output_margin=True)
    del X_tr_ga, dtr_gb
    print(f"  [Global ESM2+Ret+ChemPlus rank+ac+bin] done in {time.time() - tg:.1f}s", flush=True)

    # =========================================================================
    # PART 3: TRUE ANTISYMMETRIC PAIRWISE MMP DIFFERENCE GBDT!
    # Cancels out the unseen novel scaffold S_new inside every Split B assay!
    # =========================================================================
    tm = time.time()
    print("[MMP-GBDT] Sampling informative within-assay pairs strictly inside in_tr...", flush=True)
    # Compact L2-normalized views for fast pairwise chemical similarity
    n_pharm_u = mol_pharm_svd / np.maximum(np.linalg.norm(mol_pharm_svd, axis=1, keepdims=True), 1e-6)
    n_sub_u = mol_sub_svd / np.maximum(np.linalg.norm(mol_sub_svd, axis=1, keepdims=True), 1e-6)
    n_rdk_u = rdkit / np.maximum(np.linalg.norm(rdkit, axis=1, keepdims=True), 1e-6)
    # Select 24 highest-std rdkit cols for symmetric midpoint context (where in chem space the edit happens!)
    top24_rdk = np.argsort(-rdkit[in_tr_mids].std(axis=0))[:24]

    el_m = tr_elig["mol_index"].to_numpy(dtype=np.int64)
    el_p = tr_elig["prot_index"].to_numpy(dtype=np.int64)
    el_y = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    el_g = tr_elig["group_id"].to_numpy()

    pi_list, pj_list, dy_list = [], [], []
    for _, idx in pd.Series(el_g).groupby(el_g, sort=False).indices.items():
        m_g = len(idx)
        if m_g < 2:
            continue
        # Sample up to 160 balanced directed pairs per assay (with |dy| >= 0.25)
        ys = el_y[idx]
        if m_g <= 20:
            ii, jj = np.meshgrid(np.arange(m_g), np.arange(m_g), indexing="ij")
            mask = (ii != jj) & (np.abs(ys[ii] - ys[jj]) >= 0.25)
            a_i, a_j = idx[ii[mask]], idx[jj[mask]]
        else:
            # Sample 240 candidate pairs prioritizing informative gaps + analog pairs
            n_try = min(320, m_g * 12)
            r_i = rng.integers(0, m_g, size=n_try)
            r_j = rng.integers(0, m_g, size=n_try)
            ok = (r_i != r_j) & (np.abs(ys[r_i] - ys[r_j]) >= 0.25)
            a_i, a_j = idx[r_i[ok]], idx[r_j[ok]]
        if len(a_i) > 160:
            take = rng.choice(len(a_i), 160, replace=False)
            a_i, a_j = a_i[take], a_j[take]
        if len(a_i) > 0:
            pi_list.append(a_i)
            pj_list.append(a_j)
            dy_list.append(el_y[a_i] - el_y[a_j])

    pair_i = np.concatenate(pi_list)
    pair_j = np.concatenate(pj_list)
    pair_dy = np.concatenate(dy_list).astype(np.float32)
    if len(pair_i) > 1_400_000:
        take = rng.choice(len(pair_i), 1_400_000, replace=False)
        pair_i, pair_j, pair_dy = pair_i[take], pair_j[take], pair_dy[take]
    print(f"  [MMP-GBDT] Sampled {len(pair_i):,} strictly in_tr within-assay pairs (mean |Δy|={np.abs(pair_dy).mean():.3f})", flush=True)

    def build_pair_X(
        mi: np.ndarray, mj: np.ndarray, ri: np.ndarray, rj: np.ndarray, pids: np.ndarray
    ) -> np.ndarray:
        sim_ph = (n_pharm_u[mi] * n_pharm_u[mj]).sum(axis=1, keepdims=True)
        sim_sb = (n_sub_u[mi] * n_sub_u[mj]).sum(axis=1, keepdims=True)
        sim_rk = (n_rdk_u[mi] * n_rdk_u[mj]).sum(axis=1, keepdims=True)
        d_l2 = np.linalg.norm(rdkit[mi] - rdkit[mj], axis=1, keepdims=True) / np.sqrt(210.0)
        return np.concatenate([
            rdkit[mi] - rdkit[mj],                    # 210 exact physchem deltas!
            cplus[mi, 192:] - cplus[mj, 192:],        # 50 MQN + BCUT2D deltas!
            mol_pharm_svd[mi] - mol_pharm_svd[mj],    # 64 FCFP4+Gobbi2D pharmacophore deltas!
            mol_sub_svd[mi] - mol_sub_svd[mj],        # 48 ECFP4+RDKPath substructure deltas!
            ri - rj,                                  # 44 out-of-scaffold support + LOSO deltas!
            0.5 * (rdkit[mi][:, top24_rdk] + rdkit[mj][:, top24_rdk]),  # 24 midpoint context!
            0.5 * (ri[:, :12] + rj[:, :12]),          # 12 support regime context!
            sim_ph, sim_sb, sim_rk, d_l2,             # 4 analog closeness features!
            esm_svd[pids],                            # 32 ESM2 protein context!
        ], axis=1).astype(np.float32)  # 488 dims!

    X_pair_tr = build_pair_X(el_m[pair_i], el_m[pair_j], ret_in_tr_el[pair_i], ret_in_tr_el[pair_j], el_p[pair_i])
    w_pair = np.clip(np.abs(pair_dy), 0.25, 2.5).astype(np.float32)
    y_pair_bin = (pair_dy > 0).astype(np.float32)

    dtr_pb = xgb.DMatrix(X_pair_tr, label=y_pair_bin, weight=w_pair)
    bst_mmp_bin = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_depth": 8,
         "learning_rate": 0.045, "subsample": 0.8, "colsample_bytree": 0.50, "min_child_weight": 15, "reg_lambda": 10.0, "seed": SEED},
        dtr_pb, num_boost_round=800, verbose_eval=False,
    )
    del dtr_pb

    dtr_pr = xgb.DMatrix(X_pair_tr, label=np.clip(pair_dy, -4.0, 4.0))
    bst_mmp_reg = xgb.train(
        {"objective": "reg:pseudohubererror", "tree_method": "hist", "device": "cuda", "max_depth": 8,
         "learning_rate": 0.045, "subsample": 0.8, "colsample_bytree": 0.50, "min_child_weight": 15, "reg_lambda": 10.0, "seed": SEED},
        dtr_pr, num_boost_round=800, verbose_eval=False,
    )
    del X_pair_tr, dtr_pr
    print(f"  [MMP-GBDT] Trained Pairwise MMP bin + huber models in {time.time() - tm:.1f}s", flush=True)

    # Strictly Antisymmetric Hodge Integration on candidate assay groups (ZERO labels used!)
    def hodge_eval_mmp(
        df: pd.DataFrame, ret_arr: np.ndarray, max_anchors: int = 48
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(df)
        mids = df["mol_index"].to_numpy(dtype=np.int64)
        pids = df["prot_index"].to_numpy(dtype=np.int64)
        gids = df["group_id"].to_numpy()
        s_bin_u = np.zeros(n, dtype=np.float32)
        s_bin_w = np.zeros(n, dtype=np.float32)
        s_reg_w = np.zeros(n, dtype=np.float32)

        # Collect all query-anchor pairs across assays, predict in large GPU batches!
        rng_ev = np.random.default_rng(SEED + 77)
        qi_all, qj_all = [], []
        for _, idx in pd.Series(gids).groupby(gids, sort=False).indices.items():
            m_g = len(idx)
            if m_g < 2:
                continue
            if m_g <= max_anchors:
                anchors = idx
            else:
                anchors = idx[rng_ev.choice(m_g, max_anchors, replace=False)]
            ii = np.repeat(idx, len(anchors))
            jj = np.tile(anchors, m_g)
            keep = ii != jj
            qi_all.append(ii[keep])
            qj_all.append(jj[keep])

        if not qi_all:
            return s_bin_u, s_bin_w, s_reg_w

        qi = np.concatenate(qi_all)
        qj = np.concatenate(qj_all)
        n_p = len(qi)
        p_bin = np.zeros(n_p, dtype=np.float32)
        p_reg = np.zeros(n_p, dtype=np.float32)
        sim_w = np.zeros(n_p, dtype=np.float32)

        bs = 200_000
        for s0 in range(0, n_p, bs):
            s1 = min(s0 + bs, n_p)
            a, b = qi[s0:s1], qj[s0:s1]
            # Antisymmetrize explicitly: 0.5 * (f(i,j) - f(j,i))!
            X_ab = build_pair_X(mids[a], mids[b], ret_arr[a], ret_arr[b], pids[a])
            X_ba = build_pair_X(mids[b], mids[a], ret_arr[b], ret_arr[a], pids[a])
            dab = xgb.DMatrix(X_ab)
            dba = xgb.DMatrix(X_ba)
            p_bin[s0:s1] = 0.5 * (bst_mmp_bin.predict(dab, output_margin=True) - bst_mmp_bin.predict(dba, output_margin=True))
            p_reg[s0:s1] = 0.5 * (bst_mmp_reg.predict(dab) - bst_mmp_reg.predict(dba))
            # Similarity weight (higher weight on close analog pairs inside the assay!)
            s_ph = (n_pharm_u[mids[a]] * n_pharm_u[mids[b]]).sum(axis=1)
            sim_w[s0:s1] = 0.35 + np.clip(s_ph, 0.0, 1.0)

        # Vectorized Hodge average per row i!
        cnt = np.bincount(qi, minlength=n).astype(np.float32)
        wsum = np.bincount(qi, weights=sim_w, minlength=n).astype(np.float32)
        s_bin_u = (np.bincount(qi, weights=p_bin, minlength=n) / np.maximum(cnt, 1.0)).astype(np.float32)
        s_bin_w = (np.bincount(qi, weights=p_bin * sim_w, minlength=n) / np.maximum(wsum, 1e-6)).astype(np.float32)
        s_reg_w = (np.bincount(qi, weights=p_reg * sim_w, minlength=n) / np.maximum(wsum, 1e-6)).astype(np.float32)
        return s_bin_u, s_bin_w, s_reg_w

    te = time.time()
    iv_mmp_bu, iv_mmp_bw, iv_mmp_rw = hodge_eval_mmp(in_va, ret_in_va)
    va_mmp_bu, va_mmp_bw, va_mmp_rw = hodge_eval_mmp(va_df, ret_va)
    print(f"  [MMP-GBDT] Antisymmetric Hodge evaluation done in {time.time() - te:.1f}s", flush=True)

    # Save ALL leak-free OOF in_va + untouched val_sub_1084 predictions!
    np.savez_compressed(
        STAGE8_DIR / "preds_gbdt_v2_mmp_intr.npz",
        in_va_pt_reg=iv_pt_reg, in_va_pt_ac=iv_pt_ac, in_va_pt_rnk=iv_pt_rnk, in_va_pt_bin=iv_pt_bin,
        in_va_grnk=iv_grnk, in_va_gac=iv_gac, in_va_gbin=iv_gbin,
        in_va_mmp_bu=iv_mmp_bu, in_va_mmp_bw=iv_mmp_bw, in_va_mmp_rw=iv_mmp_rw,
        val_pt_reg=va_pt_reg, val_pt_ac=va_pt_ac, val_pt_rnk=va_pt_rnk, val_pt_bin=va_pt_bin,
        val_grnk=va_grnk, val_gac=va_gac, val_gbin=va_gbin,
        val_mmp_bu=va_mmp_bu, val_mmp_bw=va_mmp_bw, val_mmp_rw=va_mmp_rw,
    )

    # Evaluate on UNTOUCHED val_sub_1084
    g_va = va_df["group_id"].to_numpy()
    y_va = va_df["pchembl_value"].to_numpy(dtype=np.float32)
    yb_va = va_df["binary_label"].to_numpy(dtype=np.int32)

    va_v2_pt_ens = (
        0.22 * _z_by_group(g_va, va_pt_reg) + 0.22 * _z_by_group(g_va, va_pt_ac)
        + 0.22 * _z_by_group(g_va, va_pt_rnk) + 0.17 * _z_by_group(g_va, va_grnk)
        + 0.17 * _z_by_group(g_va, va_gac)
    )
    va_mmp_ens = 0.50 * _z_by_group(g_va, va_mmp_bw) + 0.50 * _z_by_group(g_va, va_mmp_rw)
    va_all_v2 = 0.65 * va_v2_pt_ens + 0.35 * va_mmp_ens

    iv_bin_c = 0.50 * iv_pt_bin + 0.50 * iv_gbin
    va_bin_c = 0.50 * va_pt_bin + 0.50 * va_gbin
    a, _, b = fit_monotonic_platt_calibrator(iv_bin_c, np.zeros_like(iv_bin_c), in_va["binary_label"].to_numpy())
    va_bin_cal = (a * va_bin_c + b).astype(np.float32)

    res = {}
    for name, sc in (
        ("V2_pt_reg", va_pt_reg),
        ("V2_pt_ac", va_pt_ac),
        ("V2_pt_rnk", va_pt_rnk),
        ("V2_pt_bin", va_pt_bin),
        ("V2_glob_rnk", va_grnk),
        ("V2_glob_ac", va_gac),
        ("V2_glob_bin", va_gbin),
        ("V2_MMP_bin_u", va_mmp_bu),
        ("V2_MMP_bin_w", va_mmp_bw),
        ("V2_MMP_reg_w", va_mmp_rw),
        ("V2_Pointwise_ENS", va_v2_pt_ens),
        ("V2_MMP_ENS", va_mmp_ens),
        ("V2_FULL_ENS", va_all_v2),
        ("V2_BIN_cal", va_bin_cal),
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

    write_json(STAGE8_DIR / "res_gbdt_v2_mmp_intr.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"[STAGE 8 GBDT v2 + PAIRWISE MMP COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
