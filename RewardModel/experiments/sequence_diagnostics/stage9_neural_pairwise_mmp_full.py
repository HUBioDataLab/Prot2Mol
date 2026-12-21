"""Stage 9C Full 1.68M Split B Crown-Jewel Neural Model: OmniReward-7View-PairwiseMMP-EMA.

Trained on ALL 1,683,487 rows of ChEMBL37 Split B (72,201 eligible assays + 124,072 binary-only rows
across 7,873 proteins and 1,001,148 molecules; 0.0% Bemis-Murcko scaffold overlap across train/val/test!):
  - Pillar 1: Untruncated ESM2-150M (top-4 unfrozen, UniProt/MSA pocket aux) + 5-layer 2D Atom-Bond GINE
              + 7-View Target-Conditioned Chemistry FiLM (RDKit210 + ChemPlus [AUTOCORR2D/MQN/BCUT2D]
              + FCFP4/6 + Gobbi2D Pharmacophore Triangles + ECFP4 + AP/TT/MACCS + RDKPath)
  - Pillar 2: 7,873-Target Contrastive K=40 Out-of-Scaffold Support Bank (16 all + 8 potent + 8 weak + 8 ESM2-homolog,
              Gobbi2D-upgraded similarity, Split-B-matched close-cousin training dropout, STRICT LEAKS=0 asserted!)
  - Pillar 3: Strictly Antisymmetric Target-Conditioned Pairwise MMP EdgeNet (P_ij = -P_ji) with direct
              within-assay (y_i - y_j) supervision + similarity-weighted Hodge integration
  - Pillar 4: LigUnity listwise + soft pairwise + assay-centered Huber + Pairwise MMP edge loss
              + full-dataset dual binary BCE + balanced xprot + EMA weights (decay=0.996)

Early-stopped strictly on `val_full` (3,969 assays) and evaluated 100% UNTOUCHED on `test_full` (3,972 assays)!
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, setup_offline_env, write_json
from run_stages_1_to_3 import _build_known_positive_table, _fixed_swap_ids
from stage_model import (
    anchored_binary_loss,
    evaluate_dual_metrics,
    fit_monotonic_platt_calibrator,
    pocket_auxiliary_losses,
    soft_pairwise_assay_loss,
)
from stage6_full1p68m import FULL_DIR, FullESM2Layer26Cache, FullESM2TopUnfrozen
from stage8_omnireward import (
    InContextSARModule,
    MolGraph2DEncoder,
    TargetFiLMBlock,
    assay_centered_huber_loss,
    ligunity_margin_listwise_loss,
)
from stage8_prep import assert_stage8_gpu_free
from stage8f_pairwise_mmp import PairwiseMMPEdgeNet, pairwise_mmp_edge_loss

STAGE9_DIR = OUT_ROOT / "stage9_full"


# ---------------------------------------------------------------------------
# Compact 1.0M-Molecule 7-View GPU Store (~6.6 GB VRAM) + CPU CSR Graph Store
# ---------------------------------------------------------------------------
class Stage9NeuralStore:
    def __init__(self, device: torch.device) -> None:
        t0 = time.time()
        self.device = device
        # Keep continuous views as float16, count FPs as uint8 on GPU -> only 6.6 GB VRAM for ALL 1,001,148 mols!
        self.rdkit_z = torch.from_numpy(np.load(STAGE9_DIR / "rdkit210_z.npy")).to(device=device, dtype=torch.float16)
        self.cplus_z = torch.from_numpy(np.load(STAGE9_DIR / "chem_plus_z.npy")).to(device=device, dtype=torch.float16)
        self.fcfp4_u8 = torch.from_numpy(np.load(STAGE9_DIR / "fcfp4.npy")).to(device=device)
        self.fcfp6_u8 = torch.from_numpy(np.load(STAGE9_DIR / "fcfp6.npy")).to(device=device)
        self.ecfp4_u8 = torch.from_numpy(np.load(STAGE9_DIR / "ecfp4.npy")).to(device=device)
        self.atm_u8 = torch.from_numpy(np.load(STAGE9_DIR / "ap_tt_maccs.npy")).to(device=device)
        self.rdkp_u8 = torch.from_numpy(np.load(STAGE9_DIR / "rdkpath.npy")).to(device=device)
        self.gobbi_u8 = torch.from_numpy(np.load(STAGE9_DIR / "gobbi2d.npy")).to(device=device)

        # Flat CSR 2D Atom-Bond graphs in CPU RAM (~4.2 GB)
        self.atom_offsets = np.load(STAGE9_DIR / "atom_offsets.npy")
        self.atom_feats = np.load(STAGE9_DIR / "atom_feats.npy")
        self.edge_offsets = np.load(STAGE9_DIR / "edge_offsets.npy")
        self.edge_src = np.load(STAGE9_DIR / "edge_src.npy")
        self.edge_dst = np.load(STAGE9_DIR / "edge_dst.npy")
        self.edge_feats = np.load(STAGE9_DIR / "edge_feats.npy")
        print(f"[Stage9NeuralStore] Loaded 1.0M mols (7 views ~6.6GB VRAM) + CSR graphs in {time.time() - t0:.1f}s!", flush=True)

    def gather_chem7(self, mids_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "rdkit": self.rdkit_z[mids_t],
            "cplus": self.cplus_z[mids_t],
            "fcfp": torch.log1p(torch.cat([self.fcfp4_u8[mids_t], self.fcfp6_u8[mids_t]], dim=-1).float()).to(torch.float16),
            "gobbi": torch.log1p(self.gobbi_u8[mids_t].float()).to(torch.float16),
            "ecfp": torch.log1p(self.ecfp4_u8[mids_t].float()).to(torch.float16),
            "atm": torch.log1p(self.atm_u8[mids_t].float()).to(torch.float16),
            "rdkp": torch.log1p(self.rdkp_u8[mids_t].float()).to(torch.float16),
        }

    def collate_graphs(self, mol_ids: np.ndarray) -> Tuple[torch.Tensor, ...]:
        B = len(mol_ids)
        a_off, e_off = self.atom_offsets, self.edge_offsets
        a_st = a_off[mol_ids]; a_en = a_off[mol_ids + 1]; a_cnt = a_en - a_st
        max_a = int(a_cnt.max()) if B > 0 else 1
        tot_a = int(a_cnt.sum())

        node_x = np.empty((tot_a, 54), dtype=np.float16)
        node_batch = np.empty(tot_a, dtype=np.int64)
        node_pos = np.empty(tot_a, dtype=np.int64)
        node_base = np.empty(B, dtype=np.int64)
        cur = 0
        for i in range(B):
            na = int(a_cnt[i])
            node_base[i] = cur
            node_x[cur : cur + na] = self.atom_feats[a_st[i] : a_en[i]]
            node_batch[cur : cur + na] = i
            node_pos[cur : cur + na] = np.arange(na, dtype=np.int64)
            cur += na

        e_st = e_off[mol_ids]; e_en = e_off[mol_ids + 1]; e_cnt = e_en - e_st
        tot_e = int(e_cnt.sum())
        if tot_e > 0:
            edge_src = np.empty(tot_e, dtype=np.int64)
            edge_dst = np.empty(tot_e, dtype=np.int64)
            edge_attr = np.empty((tot_e, 10), dtype=np.float16)
            ecur = 0
            for i in range(B):
                ne = int(e_cnt[i])
                if ne == 0:
                    continue
                nb = node_base[i]
                edge_src[ecur : ecur + ne] = self.edge_src[e_st[i] : e_en[i]].astype(np.int64) + nb
                edge_dst[ecur : ecur + ne] = self.edge_dst[e_st[i] : e_en[i]].astype(np.int64) + nb
                edge_attr[ecur : ecur + ne] = self.edge_feats[e_st[i] : e_en[i]]
                ecur += ne
        else:
            edge_src = np.zeros(0, dtype=np.int64)
            edge_dst = np.zeros(0, dtype=np.int64)
            edge_attr = np.zeros((0, 10), dtype=np.float16)

        dev = self.device
        return (
            torch.from_numpy(node_x).to(dev, non_blocking=True),
            torch.from_numpy(node_batch).to(dev, non_blocking=True),
            torch.from_numpy(node_pos).to(dev, non_blocking=True),
            torch.from_numpy(edge_src).to(dev, non_blocking=True),
            torch.from_numpy(edge_dst).to(dev, non_blocking=True),
            torch.from_numpy(edge_attr).to(dev, non_blocking=True),
            max_a,
        )


# ---------------------------------------------------------------------------
# 7,873-Target Contrastive K=40 Out-of-Scaffold Support Bank (Gobbi2D-Upgraded!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_or_load_stage9_bank(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    store: Stage9NeuralStore,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paths = [
        STAGE9_DIR / f"s9_{sp}_sup_{t}.npy"
        for sp in ("tr", "va", "te")
        for t in ("mol", "meta")
    ]
    if all(p.exists() for p in paths):
        print("[Stage9 Bank] Loading cached K=40 zero-leakage contrastive support banks...", flush=True)
        return tuple(np.load(p) for p in paths)  # type: ignore

    t0 = time.time()
    print("[Stage9 Bank] Building 7,873-target K=40 Contrastive Support Bank (Gobbi2D-upgraded, STRICT LEAKS=0!)...", flush=True)
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")
    prot_esm = np.load(STAGE9_DIR / "prot_mean_esm150.npy").astype(np.float32)
    prot_esm = prot_esm / np.maximum(np.linalg.norm(prot_esm, axis=1, keepdims=True), 1e-6)

    # Compact L2-normalized GPU retrieval views (~5.5 GB temporary VRAM, freed after bank built!)
    def _norm_chunks(fn) -> torch.Tensor:
        n = store.rdkit_z.size(0)
        out = None
        for s0 in range(0, n, 100_000):
            s1 = min(s0 + 100_000, n)
            v = F.normalize(fn(s0, s1).float(), dim=-1, eps=1e-6).to(torch.float16)
            if out is None:
                out = torch.empty((n, v.size(1)), device=device, dtype=torch.float16)
            out[s0:s1] = v
        assert out is not None
        return out

    v_fcfp = _norm_chunks(lambda a, b: torch.log1p(torch.cat([store.fcfp4_u8[a:b], store.fcfp6_u8[a:b]], dim=-1).float()))
    v_gobbi = _norm_chunks(lambda a, b: torch.log1p(store.gobbi_u8[a:b].float()))
    v_rdkit = _norm_chunks(lambda a, b: store.rdkit_z[a:b])
    v_ap = _norm_chunks(lambda a, b: torch.log1p(store.atm_u8[a:b, :1024].float()))

    # Compute labels strictly inside train_full!
    g_mean = tr_df.groupby("group_id")["pchembl_value"].transform("mean").to_numpy(dtype=np.float32)
    g_size = tr_df.groupby("group_id")["pchembl_value"].transform("size").to_numpy(dtype=np.int32)
    t_mean = tr_df.groupby("prot_index")["pchembl_value"].transform("mean").to_numpy(dtype=np.float32)
    y_raw = tr_df["pchembl_value"].to_numpy(dtype=np.float32)
    y_ac = np.where(g_size >= 3, y_raw - g_mean, 0.0).astype(np.float32)
    y_tc = (y_raw - t_mean).astype(np.float32)
    y_bin = tr_df["binary_label"].to_numpy(dtype=np.float32)

    all_gids = pd.concat([tr_df["group_id"], va_df["group_id"], te_df["group_id"]], ignore_index=True)
    gid_codes, _ = pd.factorize(all_gids, sort=False)
    n_tr, n_va = len(tr_df), len(va_df)
    tr_gid = gid_codes[:n_tr].astype(np.int64)
    va_gid = gid_codes[n_tr : n_tr + n_va].astype(np.int64)
    te_gid = gid_codes[n_tr + n_va :].astype(np.int64)

    bk_p = tr_df["prot_index"].to_numpy(dtype=np.int64)
    bk_m = tr_df["mol_index"].to_numpy(dtype=np.int64)
    bk_sc = mol_scaf_id[bk_m]

    # Organize train_full bank rows by prot_index (keep CPU indices, move per-target slices to GPU on demand -> tiny VRAM!)
    tr_by_p: Dict[int, np.ndarray] = {int(p): ix for p, ix in pd.Series(bk_p).groupby(bk_p, sort=False).indices.items()}
    # Targets with >= 10 train rows eligible for homolog pool
    hom_pids_all = np.array([p for p, ix in tr_by_p.items() if len(ix) >= 10], dtype=np.int64)
    hom_esm_all = prot_esm[hom_pids_all]

    K_all, K_pos, K_neg, K_hom = 16, 8, 8, 8
    K_tot = 40
    rng = np.random.default_rng(SEED + 991)

    def _pack(st_m, sf, sr, sa, b_mol, b_sc, b_yr, b_yac, b_ytc, b_yb, qs, psim_vec, kk):
        k_use = min(kk, st_m.size(1))
        tv, ti = torch.topk(st_m, k=k_use, dim=1, largest=True)
        val = tv > -1e3
        leaks = int(((b_sc[ti] == qs[:, None]) & val).sum().item())
        rm = b_mol[ti].masked_fill(~val, 0)
        ps = torch.ones_like(tv) if psim_vec is None else psim_vec[ti]
        meta = torch.stack([
            tv, torch.gather(sf, 1, ti), torch.gather(sr, 1, ti), torch.gather(sa, 1, ti), ps,
            (b_yr[ti] - 6.0) / 2.0, b_yac[ti], b_ytc[ti], b_yb[ti],
        ], dim=-1)
        meta = meta.masked_fill(~val.unsqueeze(-1), 0.0)
        meta[:, :, 0] = torch.where(val, tv, torch.full_like(tv, -1e3))
        if k_use < kk:
            rm = F.pad(rm, (0, kk - k_use), value=0)
            pm = torch.zeros((rm.size(0), kk - k_use, 9), device=rm.device, dtype=meta.dtype)
            pm[:, :, 0] = -1e3
            meta = torch.cat([meta, pm], dim=1)
        return rm.cpu().numpy().astype(np.int32), meta.to(torch.float16).cpu().numpy(), leaks

    # Process all 3 splits in ONE pass per target pid so each target's bank & homolog bank is built ONCE!
    tr_sm = np.zeros((n_tr, K_tot), dtype=np.int32); tr_mt = np.zeros((n_tr, K_tot, 9), dtype=np.float16); tr_mt[:, :, 0] = -1e3
    va_sm = np.zeros((n_va, K_tot), dtype=np.int32); va_mt = np.zeros((n_va, K_tot, 9), dtype=np.float16); va_mt[:, :, 0] = -1e3
    te_sm = np.zeros((len(te_df), K_tot), dtype=np.int32); te_mt = np.zeros((len(te_df), K_tot, 9), dtype=np.float16); te_mt[:, :, 0] = -1e3

    tr_q_by_p = tr_by_p
    va_q_by_p = {int(p): ix for p, ix in pd.Series(va_df["prot_index"].to_numpy(np.int64)).groupby(va_df["prot_index"].to_numpy(np.int64), sort=False).indices.items()}
    te_q_by_p = {int(p): ix for p, ix in pd.Series(te_df["prot_index"].to_numpy(np.int64)).groupby(te_df["prot_index"].to_numpy(np.int64), sort=False).indices.items()}

    va_m_np = va_df["mol_index"].to_numpy(np.int64)
    te_m_np = te_df["mol_index"].to_numpy(np.int64)
    all_pids = sorted(set(tr_q_by_p.keys()) | set(va_q_by_p.keys()) | set(te_q_by_p.keys()))
    leaks_tot = {"tr": 0, "va": 0, "te": 0}

    for pi, pid in enumerate(all_pids):
        # Build target's own bank (cap at 18,000 rows for ultra-huge targets like 50k so matmul stays instant!)
        bix = tr_by_p.get(pid, np.empty(0, np.int64))
        has_own = len(bix) > 0
        if has_own:
            if len(bix) > 18000:
                bix = bix[rng.choice(len(bix), 18000, replace=False)]
            bm = torch.from_numpy(bk_m[bix]).to(device)
            bsc = torch.from_numpy(bk_sc[bix]).to(device)
            bg = torch.from_numpy(tr_gid[bix]).to(device)
            byr = torch.from_numpy(y_raw[bix]).to(device)
            byac = torch.from_numpy(y_ac[bix]).to(device)
            bytc = torch.from_numpy(y_tc[bix]).to(device)
            byb = torch.from_numpy(y_bin[bix]).to(device)
            b_pos = (byac > 0.35) | (byr >= 7.2)
            b_neg = (byac < -0.35) | (byr < 5.7)
            bf, bgb, br, ba = v_fcfp[bm], v_gobbi[bm], v_rdkit[bm], v_ap[bm]

        # Build homolog bank (top-5 ESM2 homologs across ALL 7,873 proteins, up to 500 rows each!)
        psims = hom_esm_all @ prot_esm[pid]
        top_ix = np.argsort(-psims)[:8]
        h_ix_l, h_ps_l = [], []
        for j in top_ix:
            hp = int(hom_pids_all[j])
            if hp == pid:
                continue
            ixh = tr_by_p[hp]
            tk = ixh if len(ixh) <= 500 else ixh[rng.choice(len(ixh), 500, replace=False)]
            h_ix_l.append(tk)
            h_ps_l.append(np.full(len(tk), float(psims[j]), dtype=np.float32))
            if len(h_ix_l) >= 5:
                break
        h_ix = np.concatenate(h_ix_l)
        hm = torch.from_numpy(bk_m[h_ix]).to(device)
        hsc = torch.from_numpy(bk_sc[h_ix]).to(device)
        hps = torch.from_numpy(np.concatenate(h_ps_l)).to(device)
        hyr = torch.from_numpy(y_raw[h_ix]).to(device)
        hyac = torch.from_numpy(y_ac[h_ix]).to(device)
        hytc = torch.from_numpy(y_tc[h_ix]).to(device)
        hyb = torch.from_numpy(y_bin[h_ix]).to(device)
        hf, hgb, hr, ha = v_fcfp[hm], v_gobbi[hm], v_rdkit[hm], v_ap[hm]

        def _fill_split(q_loc: np.ndarray, q_m_src: np.ndarray, q_g_src: np.ndarray, strict_same: bool, sm_out, mt_out, sp_key: str):
            if len(q_loc) == 0:
                return
            for s0 in range(0, len(q_loc), 2048):
                loc = q_loc[s0 : s0 + 2048]
                qm = torch.from_numpy(q_m_src[loc]).to(device)
                qs = torch.from_numpy(mol_scaf_id[q_m_src[loc]]).to(device)
                qg = torch.from_numpy(q_g_src[loc]).to(device)
                qf, qgb, qr, qa = v_fcfp[qm], v_gobbi[qm], v_rdkit[qm], v_ap[qm]

                if has_own:
                    sf = (qf @ bf.T).float(); sgb = (qgb @ bgb.T).float(); sr = (qr @ br.T).float(); sa = (qa @ ba.T).float()
                    st = 0.35 * sf + 0.25 * sgb + 0.20 * sr + 0.20 * sa
                    if strict_same:
                        bad = (qs[:, None] == bsc[None, :]) | (qm[:, None] == bm[None, :]) | (qg[:, None] == bg[None, :])
                    else:
                        bad = (qs[:, None] == bsc[None, :])
                    st_all = st.masked_fill(bad, -1e4)
                    st_pos = st.masked_fill(bad | (~b_pos[None, :]), -1e4)
                    st_neg = st.masked_fill(bad | (~b_neg[None, :]), -1e4)
                    m0, t0_, l0 = _pack(st_all, sf, sr, sa, bm, bsc, byr, byac, bytc, byb, qs, None, K_all)
                    m1, t1_, l1 = _pack(st_pos, sf, sr, sa, bm, bsc, byr, byac, bytc, byb, qs, None, K_pos)
                    m2, t2_, l2 = _pack(st_neg, sf, sr, sa, bm, bsc, byr, byac, bytc, byb, qs, None, K_neg)
                    sm_out[loc, 0:16] = m0; mt_out[loc, 0:16] = t0_
                    sm_out[loc, 16:24] = m1; mt_out[loc, 16:24] = t1_
                    sm_out[loc, 24:32] = m2; mt_out[loc, 24:32] = t2_
                    leaks_tot[sp_key] += l0 + l1 + l2

                hsf = (qf @ hf.T).float(); hsgb = (qgb @ hgb.T).float(); hsr = (qr @ hr.T).float(); hsa = (qa @ ha.T).float()
                hst = (0.35 * hsf + 0.25 * hsgb + 0.20 * hsr + 0.20 * hsa) * hps[None, :].clamp_min(0.2)
                hbad = (qs[:, None] == hsc[None, :]) | (qm[:, None] == hm[None, :])
                mh_, th_, lh = _pack(hst.masked_fill(hbad, -1e4), hsf, hsr, hsa, hm, hsc, hyr, hyac, hytc, hyb, qs, hps, K_hom)
                sm_out[loc, 32:40] = mh_; mt_out[loc, 32:40] = th_
                leaks_tot[sp_key] += lh

        _fill_split(tr_q_by_p.get(pid, np.empty(0, np.int64)), bk_m, tr_gid, True, tr_sm, tr_mt, "tr")
        _fill_split(va_q_by_p.get(pid, np.empty(0, np.int64)), va_m_np, va_gid, False, va_sm, va_mt, "va")
        _fill_split(te_q_by_p.get(pid, np.empty(0, np.int64)), te_m_np, te_gid, False, te_sm, te_mt, "te")

        if (pi + 1) % 1500 == 0 or (pi + 1) == len(all_pids):
            print(f"  [Stage9 Bank] {pi + 1}/{len(all_pids)} targets indexed ({time.time() - t0:.1f}s) leaks={leaks_tot}", flush=True)

    assert all(v == 0 for v in leaks_tot.values()), f"SCAFFOLD LEAK IN STAGE 9 BANK: {leaks_tot}!"
    del v_fcfp, v_gobbi, v_rdkit, v_ap
    torch.cuda.empty_cache()

    for arr, p in zip((tr_sm, tr_mt, va_sm, va_mt, te_sm, te_mt), paths):
        np.save(p, arr)
    print(f"[Stage9 Bank COMPLETE] 0 LEAKS ACROSS ALL 3 SPLITS in {time.time() - t0:.1f}s!", flush=True)
    return tr_sm, tr_mt, va_sm, va_mt, te_sm, te_mt


# ---------------------------------------------------------------------------
# 7-View Chemistry Target-FiLM Tower + Full Stage 9 OmniReward Model
# ---------------------------------------------------------------------------
class Chem7FiLMTower(nn.Module):
    def __init__(self, hid: int = 256, fp_drop: float = 0.25, dropout: float = 0.20):
        super().__init__()
        self.fp_drop = nn.Dropout(fp_drop)
        self.p_rdkit = nn.Sequential(nn.Linear(210, 128), nn.LayerNorm(128), nn.GELU())
        self.p_cplus = nn.Sequential(nn.Linear(242, 128), nn.LayerNorm(128), nn.GELU())
        self.p_fcfp = nn.Sequential(nn.Linear(1536, 128), nn.LayerNorm(128), nn.GELU())
        self.p_gobbi = nn.Sequential(nn.Linear(1024, 128), nn.LayerNorm(128), nn.GELU())
        self.p_ecfp = nn.Sequential(nn.Linear(1024, 128), nn.LayerNorm(128), nn.GELU())
        self.p_atm = nn.Sequential(nn.Linear(1191, 128), nn.LayerNorm(128), nn.GELU())
        self.p_rdkp = nn.Sequential(nn.Linear(1024, 128), nn.LayerNorm(128), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Linear(128 * 7, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
        )
        self.film_blocks = nn.ModuleList([TargetFiLMBlock(hid, dropout=dropout) for _ in range(4)])
        self.out_head = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 64), nn.GELU(), nn.Linear(64, 1))

    def encode_mol(self, ch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = torch.cat([
            self.p_rdkit(ch["rdkit"]),
            self.p_cplus(ch["cplus"]),
            self.p_fcfp(self.fp_drop(ch["fcfp"])),
            self.p_gobbi(self.fp_drop(ch["gobbi"])),
            self.p_ecfp(self.fp_drop(ch["ecfp"])),
            self.p_atm(self.fp_drop(ch["atm"])),
            self.p_rdkp(self.fp_drop(ch["rdkp"])),
        ], dim=-1)
        return self.fuse(x)

    def score_target_film(self, m_chem: torch.Tensor, p_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = m_chem
        for blk in self.film_blocks:
            h = blk(h, p_ctx)
        return self.out_head(h).squeeze(-1), h


class OmniRewardStage9(nn.Module):
    def __init__(self, hid: int = 256, num_heads: int = 4, top_k: int = 128, dropout: float = 0.20):
        super().__init__()
        self.hid = hid; self.num_heads = num_heads; self.head_dim = hid // num_heads; self.top_k = top_k
        self.pocket_trunk = nn.Sequential(nn.Linear(640, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout))
        self.site_head = nn.Linear(128, 1); self.cons_head = nn.Linear(128, 1); self.gate_head = nn.Linear(128, 1)
        self.prot_proj = nn.Sequential(nn.Linear(640, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.p_ctx_proj = nn.Sequential(nn.Linear(hid * 2, hid), nn.LayerNorm(hid), nn.GELU())

        self.graph_enc = MolGraph2DEncoder(hid=hid, num_layers=5, dropout=0.15)
        self.ban_q = nn.Linear(hid, hid, bias=False); self.ban_k = nn.Linear(hid, hid, bias=False)
        self.ban_u = nn.Linear(hid, hid, bias=False); self.ban_v = nn.Linear(hid, hid, bias=False)
        self.ban_head = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(dropout), nn.Linear(hid, 64), nn.GELU(), nn.Linear(64, 1))
        self.ms_p = nn.Linear(hid, 128, bias=False); self.ms_m = nn.Linear(hid, 128, bias=False)
        self.ms_w = nn.Linear(hid, 1); self.ms_scale = nn.Parameter(torch.tensor(1.0))

        self.chem_tower = Chem7FiLMTower(hid=hid, fp_drop=0.25, dropout=dropout)
        self.g_head = nn.Sequential(nn.LayerNorm(hid * 2), nn.Dropout(0.15), nn.Linear(hid * 2, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

        self.ret_mol_proj = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU())
        self.in_context = InContextSARModule(hid=hid, num_heads=num_heads, dropout=dropout, sup_drop=0.20)
        self.ret_scale = nn.Parameter(torch.tensor(0.6))

        # Antisymmetric Pairwise MMP EdgeNet (reusing battle-tested PairwiseMMPEdgeNet!)
        self.mmp_net = PairwiseMMPEdgeNet(u_dim=hid * 3, hid=hid, dropout=0.15)

        self.prot_drug_hard = nn.Sequential(nn.LayerNorm(hid * 2), nn.Dropout(0.2), nn.Linear(hid * 2, 128), nn.GELU(), nn.Linear(128, 1))
        self.raw_alpha_hard = nn.Parameter(torch.tensor(0.5)); self.bias0_hard = nn.Parameter(torch.tensor(0.5))
        self.prot_drug_soft = nn.Linear(hid * 2, 1)
        self.raw_alpha_soft = nn.Parameter(torch.tensor(0.5)); self.bias0_soft = nn.Parameter(torch.tensor(0.5))
        self.delta_scale = nn.Parameter(torch.tensor(0.6))

    def encode_proteins(self, p_raw: torch.Tensor, p_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        trunk = self.pocket_trunk(p_raw)
        z_site = self.site_head(trunk).squeeze(-1)
        c_hat = torch.sigmoid(self.cons_head(trunk).squeeze(-1))
        z_gate = self.gate_head(trunk).squeeze(-1) + 1.0 * torch.tanh(z_site.detach() / 3.0) + 0.5 * (2.0 * c_hat.detach() - 1.0)
        w = torch.sigmoid(z_gate)
        K = min(self.top_k, p_raw.size(1))
        _, top_idx = torch.topk(z_gate.masked_fill(~p_mask, -1e9), k=K, dim=1, sorted=True)
        p_full = self.prot_proj(p_raw)
        p_sel = torch.gather(p_full, 1, top_idx.unsqueeze(-1).expand(-1, -1, self.hid))
        w_sel = torch.gather(w, 1, top_idx); m_sel = torch.gather(p_mask, 1, top_idx)
        p_pocket = p_sel * (0.5 + 0.5 * w_sel).unsqueeze(-1) * m_sel.unsqueeze(-1).to(p_sel.dtype)
        wn = w_sel * m_sel.to(w_sel.dtype); wn = wn / wn.sum(dim=1, keepdim=True).clamp_min(1e-6)
        p_pm = (p_pocket * wn.unsqueeze(-1)).sum(dim=1)
        pmf = p_mask.to(p_full.dtype)
        p_fm = (p_full * pmf.unsqueeze(-1)).sum(dim=1) / pmf.sum(dim=1, keepdim=True).clamp_min(1.0)
        p_pool = torch.cat([p_pm, p_fm], dim=-1)
        return {
            "p_pocket": p_pocket, "w_sel": w_sel, "m_sel": m_sel, "p_pool": p_pool, "p_ctx": self.p_ctx_proj(p_pool),
            "f_p": self.prot_drug_hard(p_pool).squeeze(-1),
            "f_p_detached": self.prot_drug_hard(p_pool.detach()).squeeze(-1),
            "f_p_soft": self.prot_drug_soft(p_pool).squeeze(-1),
            "z_site": z_site, "c_hat": c_hat, "z_gate": z_gate,
        }

    def score_pocket_atoms(self, p_pocket, w_sel, p_mask, a_hid, a_mask) -> torch.Tensor:
        B, K, D = p_pocket.shape; La, H, Dh = a_hid.size(1), self.num_heads, self.head_dim
        q, k = self.ban_q(p_pocket).view(B, K, H, Dh), self.ban_k(a_hid).view(B, La, H, Dh)
        u, v = self.ban_u(p_pocket).view(B, K, H, Dh), self.ban_v(a_hid).view(B, La, H, Dh)
        logits = torch.einsum("bkhd,blhd->bhkl", q, k) / math.sqrt(Dh)
        v2d = p_mask[:, None, :, None] & a_mask[:, None, None, :]
        logits = logits.masked_fill(~v2d, -1e9)
        attn = torch.softmax(logits.reshape(B, H, K * La), dim=-1).view(B, H, K, La) * v2d.to(logits.dtype)
        h_val = self.ban_head((u.permute(0, 2, 1, 3) * torch.einsum("bhkl,blhd->bhkd", attn, v)).sum(dim=2).reshape(B, D)).squeeze(-1)
        mp, mm = F.normalize(self.ms_p(p_pocket), dim=-1, eps=1e-6), F.normalize(self.ms_m(a_hid), dim=-1, eps=1e-6)
        sim = torch.einsum("bkd,bld->bkl", mp, mm)
        lw = torch.log(w_sel.clamp_min(1e-4)).masked_fill(~p_mask, -1e9); lw = lw - torch.logsumexp(lw, dim=1, keepdim=True)
        tok_e = 0.2 * torch.logsumexp((sim / 0.2) + lw[:, :, None], dim=1)
        mw = torch.softmax(self.ms_w(a_hid).squeeze(-1).masked_fill(~a_mask, -1e9), dim=1)
        return h_val + self.ms_scale * (mw * tok_e).sum(dim=1)

    def score_pairs(self, p_enc, loc_p, a_hid, a_mask, m_graph, m_chem, ch_raw, m_sup_chem, sup_meta, group_lengths, detach_bin_anchor: bool = False):
        p_ctx = p_enc["p_ctx"][loc_p]
        h_ap = self.score_pocket_atoms(p_enc["p_pocket"][loc_p], p_enc["w_sel"][loc_p], p_enc["m_sel"][loc_p], a_hid, a_mask)
        h_cf, chem_vec = self.chem_tower.score_target_film(m_chem, p_ctx)
        h_tot = h_ap + h_cf

        # Split-B-matched training support dropout: mask close-cousin neighbors (sim > 0.85) with p=0.5 during training!
        meta_use = sup_meta
        if self.training:
            too_close = (sup_meta[:, :, 0] > 0.85) & (torch.rand_like(sup_meta[:, :, 0]) < 0.50)
            if too_close.any():
                meta_use = sup_meta.clone()
                meta_use[:, :, 0] = torch.where(too_close, torch.full_like(meta_use[:, :, 0], -1e3), meta_use[:, :, 0])

        m_q_ret = self.ret_mol_proj(m_chem + m_graph)
        m_s_ret = self.ret_mol_proj(m_sup_chem)
        h_ret, z_ret_bin, ret_ctx = self.in_context(m_q_ret, p_ctx, m_s_ret, meta_use)
        h_tot = h_tot + self.ret_scale * h_ret

        g_m = self.g_head(torch.cat([m_graph, m_chem], dim=-1)).squeeze(-1)
        s_pair = h_tot + F.softplus(self.raw_beta) * g_m

        u_cand = torch.cat([chem_vec, m_graph, ret_ctx], dim=-1)
        s_set, p_mats = self.mmp_net(u_cand, ch_raw["rdkit"], ch_raw["fcfp"], ch_raw["ecfp"], ch_raw["atm"], p_ctx, s_pair, group_lengths)

        alpha_h = F.softplus(self.raw_alpha_hard) + 0.1
        alpha_s = F.softplus(self.raw_alpha_soft) + 0.1
        sr_det = s_set.detach() if detach_bin_anchor else s_set
        f_h = (p_enc["f_p_detached"][loc_p] if detach_bin_anchor else p_enc["f_p"][loc_p]) + 0.25 * (z_ret_bin.detach() if detach_bin_anchor else z_ret_bin)
        z_act = alpha_h * sr_det + f_h + self.bias0_hard
        z_soft = alpha_s * s_set + p_enc["f_p_soft"][loc_p] + 0.25 * z_ret_bin + self.bias0_soft
        return {"s_pair": s_pair, "s_set": s_set, "p_mats": p_mats, "h": h_tot, "g": g_m, "f_p": f_h, "z_act": z_act, "z_soft": z_soft}


def encode_proteins_stage9(esm_cache: FullESM2Layer26Cache, prot_enc: FullESM2TopUnfrozen, model: OmniRewardStage9, uniq_p: Sequence[int], max_toks: int = 18000):
    """Length-chunked differentiable protein encoding across 7,873 proteins (handles >3000aa cleanly!)."""
    lens = [int(esm_cache.prot_lengths[pid]) for pid in uniq_p]
    chunks: List[List[Tuple[int, int]]] = []
    cur: List[Tuple[int, int]] = []
    cur_max = 0
    for i, (pid, L) in enumerate(zip(uniq_p, lens)):
        nm = max(cur_max, L)
        if cur and nm * (len(cur) + 1) > max_toks:
            chunks.append(cur); cur = [(i, pid)]; cur_max = L
        else:
            cur.append((i, pid)); cur_max = nm
    if cur:
        chunks.append(cur)

    if len(chunks) == 1:
        p_msk, p_site, p_hs, p_jsd, p_hm = esm_cache.gather_aux_targets(uniq_p)
        p_raw, _ = prot_enc(esm_cache, uniq_p)
        pe = model.encode_proteins(p_raw, p_msk)
        ls, lc = pocket_auxiliary_losses(pe, p_msk, p_site, p_hs, p_jsd, p_hm)
        return pe, ls, lc

    U = len(uniq_p); K = model.top_k
    out_lists: Dict[str, List[Optional[torch.Tensor]]] = {k: [None] * U for k in ("p_pocket", "w_sel", "m_sel", "p_pool", "p_ctx", "f_p", "f_p_detached", "f_p_soft")}
    ls_l, lc_l = [], []
    for ch in chunks:
        c_pids = [pid for _, pid in ch]
        p_msk, p_site, p_hs, p_jsd, p_hm = esm_cache.gather_aux_targets(c_pids)
        p_raw, _ = prot_enc(esm_cache, c_pids)
        pe = model.encode_proteins(p_raw, p_msk)
        ls_c, lc_c = pocket_auxiliary_losses(pe, p_msk, p_site, p_hs, p_jsd, p_hm)
        if p_hs.any(): ls_l.append(ls_c)
        if p_hm.any(): lc_l.append(lc_c)
        kc = pe["p_pocket"].size(1)
        for ci, (oi, _) in enumerate(ch):
            pp, ws, ms = pe["p_pocket"][ci], pe["w_sel"][ci], pe["m_sel"][ci]
            if kc < K:
                pp = F.pad(pp, (0, 0, 0, K - kc)); ws = F.pad(ws, (0, K - kc)); ms = F.pad(ms, (0, K - kc), value=False)
            out_lists["p_pocket"][oi] = pp; out_lists["w_sel"][oi] = ws; out_lists["m_sel"][oi] = ms
            for k in ("p_pool", "p_ctx", "f_p", "f_p_detached", "f_p_soft"):
                out_lists[k][oi] = pe[k][ci]
    merged = {k: torch.stack(v, dim=0) for k, v in out_lists.items()}  # type: ignore
    zero = merged["f_p"].sum() * 0.0
    return merged, (torch.stack(ls_l).mean() if ls_l else zero), (torch.stack(lc_l).mean() if lc_l else zero)


@torch.no_grad()
def evaluate_stage9(
    prot_enc: FullESM2TopUnfrozen,
    model: OmniRewardStage9,
    esm_cache: FullESM2Layer26Cache,
    store: Stage9NeuralStore,
    df: pd.DataFrame,
    sup_mol_arr: np.ndarray,
    sup_meta_arr: np.ndarray,
    device: torch.device,
    *,
    platt_abc: Optional[Tuple[float, float, float]] = None,
    return_raw: bool = False,
) -> Dict[str, Any]:
    prot_enc.eval(); model.eval()
    N = len(df)
    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    g_ids = df["group_id"].to_numpy()
    p_swap = _fixed_swap_ids(p_idx)

    uniq_p = sorted(set(p_idx.tolist()) | set(p_swap.tolist()))
    p_to_loc = {p: i for i, p in enumerate(uniq_p)}
    # Pre-encode all unique eval proteins in safe chunks (~1,050 proteins -> ~2.5s!)
    p_buf: Dict[str, List[torch.Tensor]] = {k: [] for k in ("p_pocket", "w_sel", "m_sel", "p_pool", "p_ctx", "f_p", "f_p_detached", "f_p_soft")}
    K = model.top_k
    for s0 in range(0, len(uniq_p), 24):
        sub_p = uniq_p[s0 : s0 + 24]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pe, _, _ = encode_proteins_stage9(esm_cache, prot_enc, model, sub_p, max_toks=14000)
        kc = pe["p_pocket"].size(1)
        if kc < K:
            pe["p_pocket"] = F.pad(pe["p_pocket"], (0, 0, 0, K - kc))
            pe["w_sel"] = F.pad(pe["w_sel"], (0, K - kc))
            pe["m_sel"] = F.pad(pe["m_sel"], (0, K - kc), value=False)
        for k in p_buf:
            p_buf[k].append(pe[k])
    p_enc = {k: torch.cat(v, dim=0) for k, v in p_buf.items()}

    rows_by_p: Dict[int, np.ndarray] = {int(p): ix for p, ix in pd.Series(p_idx).groupby(p_idx, sort=False).indices.items()}
    s_pair_t, s_pair_s = np.zeros(N, np.float32), np.zeros(N, np.float32)
    s_set_t, s_set_s = np.zeros(N, np.float32), np.zeros(N, np.float32)
    za_t, fp_t, h_t, h_s, g_t = [np.zeros(N, np.float32) for _ in range(5)]

    groups = list(pd.Series(g_ids).groupby(g_ids, sort=False).indices.values())
    bg, br = [], 0

    def _run_b(g_list):
        r_ix = np.concatenate(g_list)
        g_lens = [len(x) for x in g_list]
        lp = torch.tensor([p_to_loc[int(x)] for x in p_idx[r_ix]], dtype=torch.long, device=device)
        lps = torch.tensor([p_to_loc[int(x)] for x in p_swap[r_ix]], dtype=torch.long, device=device)
        mb = m_idx[r_ix]
        um, inv_m = np.unique(mb, return_inverse=True)
        inv_t = torch.from_numpy(inv_m).to(device); um_t = torch.from_numpy(um).to(device)
        nx, nb, np_, es, ed, ea, max_a = store.collate_graphs(um)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ah_u, am_u, mg_u = model.graph_enc(nx, nb, np_, es, ed, ea, len(um), max_a)
            ch_u = store.gather_chem7(um_t)
            mc_u = model.chem_tower.encode_mol(ch_u)
            ch_b = {k: v[inv_t] for k, v in ch_u.items()}

            sm_b = sup_mol_arr[r_ix]; mt_t = torch.from_numpy(sup_meta_arr[r_ix]).to(device).float()
            u_sm, inv_sm = np.unique(sm_b.reshape(-1), return_inverse=True)
            ms_t = model.chem_tower.encode_mol(store.gather_chem7(torch.from_numpy(u_sm.astype(np.int64)).to(device)))[
                torch.from_numpy(inv_sm).to(device)
            ].view(len(r_ix), sm_b.shape[1], -1)

            sw_rows = np.array([rows_by_p[int(ps)][0] for ps in p_swap[r_ix]], dtype=np.int64)
            sm_s = sup_mol_arr[sw_rows]; mt_s = torch.from_numpy(sup_meta_arr[sw_rows]).to(device).float()
            u_sms, inv_sms = np.unique(sm_s.reshape(-1), return_inverse=True)
            ms_s = model.chem_tower.encode_mol(store.gather_chem7(torch.from_numpy(u_sms.astype(np.int64)).to(device)))[
                torch.from_numpy(inv_sms).to(device)
            ].view(len(r_ix), sm_s.shape[1], -1)

            ot = model.score_pairs(p_enc, lp, ah_u[inv_t], am_u[inv_t], mg_u[inv_t], mc_u[inv_t], ch_b, ms_t, mt_t, g_lens)
            os_ = model.score_pairs(p_enc, lps, ah_u[inv_t], am_u[inv_t], mg_u[inv_t], mc_u[inv_t], ch_b, ms_s, mt_s, g_lens)
        s_pair_t[r_ix] = ot["s_pair"].float().cpu().numpy(); s_pair_s[r_ix] = os_["s_pair"].float().cpu().numpy()
        s_set_t[r_ix] = ot["s_set"].float().cpu().numpy(); s_set_s[r_ix] = os_["s_set"].float().cpu().numpy()
        za_t[r_ix] = ot["z_act"].float().cpu().numpy(); fp_t[r_ix] = ot["f_p"].float().cpu().numpy()
        h_t[r_ix] = ot["h"].float().cpu().numpy(); h_s[r_ix] = os_["h"].float().cpu().numpy(); g_t[r_ix] = ot["g"].float().cpu().numpy()

    for g_ix in groups:
        if bg and br + len(g_ix) > 420:
            _run_b(bg); bg, br = [], 0
        bg.append(g_ix); br += len(g_ix)
    if bg:
        _run_b(bg)

    el_m = df["is_eligible_assay"].to_numpy(dtype=bool)
    df_el = df[el_m].reset_index(drop=True)
    m_set = evaluate_dual_metrics(df_el, s_set_t[el_m], s_set_s[el_m], za_t[el_m], h_only_true=h_t[el_m], h_only_swap=h_s[el_m])
    m_pair = compute_grouped_ranking_metrics(df_el["group_id"].to_numpy(), df_el["pchembl_value"].to_numpy(np.float32), s_pair_t[el_m])
    m_set["ranking"]["single_pair_macro"] = m_pair["macro_spearman"]
    m_set["ranking"]["single_pair_weighted"] = m_pair["weighted_spearman"]
    # Also compute global AUC over ALL rows (including binary-only!)
    m_set["binary"]["all_rows_gAUC"] = float(roc_auc_score(df["binary_label"].to_numpy(np.int32), za_t))
    if platt_abc is not None:
        a, c, b = platt_abc
        z_cal = (a * s_set_t + c * fp_t + b).astype(np.float32)
        cm = evaluate_dual_metrics(df_el, s_set_t[el_m], s_set_s[el_m], z_cal[el_m])
        m_set["binary_calibrated"] = dict(cm["binary"])
        m_set["binary_calibrated"]["all_rows_gAUC"] = float(roc_auc_score(df["binary_label"].to_numpy(np.int32), z_cal))
    if return_raw:
        m_set["_raw"] = {"s_set": s_set_t, "s_pair": s_pair_t, "f_p": fp_t, "z_act": za_t, "h": h_t, "g": g_t}
    return m_set


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--batch-assays", type=int, default=48)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    setup_offline_env()
    device = torch.device("cuda:0")
    t0 = time.time()

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet").reset_index(drop=True)
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet").reset_index(drop=True)
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet").reset_index(drop=True)

    esm_cache = FullESM2Layer26Cache(device, split_layer=26)
    store = Stage9NeuralStore(device)
    tr_sm, tr_mt, va_sm, va_mt, te_sm, te_mt = build_or_load_stage9_bank(tr_df, va_df, te_df, store, device)

    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig_idx = np.nonzero(elig_m)[0]
    tr_bin_idx = np.nonzero(~elig_m)[0]  # 124,072 binary-only rows!
    tr_elig_sub = tr_df.iloc[tr_elig_idx]
    assays = []
    for _, g_sub in tr_elig_sub.groupby("group_id", sort=False):
        assays.append({
            "row_indices": g_sub.index.to_numpy(dtype=np.int64),
            "prot_index": int(g_sub["prot_index"].iloc[0]),
            "mol_indices": g_sub["mol_index"].to_numpy(dtype=np.int64),
            "pchembl": g_sub["pchembl_value"].to_numpy(dtype=np.float32),
            "binary": g_sub["binary_label"].to_numpy(dtype=np.float32),
        })
    known_pos = _build_known_positive_table(tr_df)

    torch.manual_seed(SEED + 909)
    rng = np.random.default_rng(SEED + 909)
    prot_enc = esm_cache.make_top_module()
    model = OmniRewardStage9(hid=256, num_heads=4, top_k=128, dropout=0.20).to(device)
    ema_prot = copy.deepcopy(prot_enc).eval()
    ema_model = copy.deepcopy(model).eval()
    for p in list(ema_prot.parameters()) + list(ema_model.parameters()):
        p.requires_grad_(False)

    @torch.no_grad()
    def _update_ema(decay: float = 0.996):
        for ep_, p_ in zip(ema_prot.parameters(), prot_enc.parameters()):
            ep_.data.mul_(decay).add_(p_.data, alpha=1.0 - decay)
        for em_, m_ in zip(ema_model.parameters(), model.parameters()):
            em_.data.mul_(decay).add_(m_.data, alpha=1.0 - decay)

    g_p, h_p = [], []
    for pn, p in model.named_parameters():
        if not p.requires_grad: continue
        (g_p if pn.startswith(("g_head", "raw_beta")) else h_p).append(p)
    pr_p = [p for p in prot_enc.parameters() if p.requires_grad]

    opt = torch.optim.AdamW([
        {"params": h_p, "lr": 5.5e-4, "weight_decay": 2e-2},
        {"params": g_p, "lr": 8.0e-4, "weight_decay": 1e-2},
        {"params": pr_p, "lr": 3.5e-5, "weight_decay": 5e-2},
    ])
    steps_per_ep = math.ceil(len(assays) / args.batch_assays)
    tot_steps = steps_per_ep * args.max_epochs
    warm = min(steps_per_ep, 600)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / max(1, warm) if s < warm else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warm) / max(1, tot_steps - warm))))
    )
    all_params = h_p + g_p + pr_p

    tr_p_all = tr_df["prot_index"].to_numpy(np.int64)
    tr_m_all = tr_df["mol_index"].to_numpy(np.int64)
    tr_y_all = tr_df["pchembl_value"].to_numpy(np.float32)
    tr_b_all = tr_df["binary_label"].to_numpy(np.float32)

    best_val, best_ep, wait = -1e9, 0, 0
    best_snap = None
    curve = []
    step_i = 0

    def _snap(pe_, mo_):
        return {"prot": {k: v.detach().cpu().clone() for k, v in pe_.state_dict().items()},
                "model": {k: v.detach().cpu().clone() for k, v in mo_.state_dict().items()}}

    def _load(pe_, mo_, sn):
        pe_.load_state_dict({k: v.to(device) for k, v in sn["prot"].items()})
        mo_.load_state_dict({k: v.to(device) for k, v in sn["model"].items()})

    print(f"[Stage9C Neural] Starting training: {len(assays):,} elig assays + {len(tr_bin_idx):,} bin-only rows | {steps_per_ep} steps/ep!", flush=True)
    for ep in range(1, args.max_epochs + 1):
        ep_t0 = time.time()
        prot_enc.train(); model.train()
        order = rng.permutation(len(assays))

        for s0 in range(0, len(assays), args.batch_assays):
            step_i += 1
            ba = [assays[i] for i in order[s0 : s0 + args.batch_assays]]
            r_l, p_l, m_l, y_l, b_l, g_lens = [], [], [], [], [], []
            for a in ba:
                n = len(a["mol_indices"])
                sel = rng.choice(n, 20, replace=False) if n > 20 else np.arange(n)
                r_l.append(a["row_indices"][sel]); p_l.append(np.full(len(sel), a["prot_index"], np.int64))
                m_l.append(a["mol_indices"][sel]); y_l.append(a["pchembl"][sel]); b_l.append(a["binary"][sel])
                g_lens.append(len(sel))
            # Append 32 binary-only 1-2 mol rows for full-dataset binary calibration!
            bsel = rng.choice(tr_bin_idx, 32, replace=False)
            r_l.append(bsel); p_l.append(tr_p_all[bsel]); m_l.append(tr_m_all[bsel]); y_l.append(tr_y_all[bsel]); b_l.append(tr_b_all[bsel])
            g_lens.extend([1] * 32)

            r_ix = np.concatenate(r_l); p_np = np.concatenate(p_l); m_np = np.concatenate(m_l)
            y_np = np.concatenate(y_l); b_np = np.concatenate(b_l)
            n_el_rows = len(r_ix) - 32

            uniq_p, inv_p = np.unique(p_np, return_inverse=True)
            loc_p = torch.from_numpy(inv_p).to(device)
            uniq_m, inv_m = np.unique(m_np, return_inverse=True)
            inv_m_t = torch.from_numpy(inv_m).to(device); um_t = torch.from_numpy(uniq_m).to(device)
            nx, nb, np_, es, ed, ea, max_a = store.collate_graphs(uniq_m)
            yi = torch.from_numpy(y_np).to(device); bi = torch.from_numpy(b_np).to(device)

            sm_b = tr_sm[r_ix]; mt_t = torch.from_numpy(tr_mt[r_ix]).to(device).float()
            u_sm, inv_sm = np.unique(sm_b.reshape(-1), return_inverse=True)
            u_sm_t = torch.from_numpy(u_sm.astype(np.int64)).to(device); inv_sm_t = torch.from_numpy(inv_sm).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_enc, loss_site, loss_cons = encode_proteins_stage9(esm_cache, prot_enc, model, uniq_p.tolist(), max_toks=16000)
                ah_u, am_u, mg_u = model.graph_enc(nx, nb, np_, es, ed, ea, len(uniq_m), max_a)
                ch_u = store.gather_chem7(um_t)
                mc_u = model.chem_tower.encode_mol(ch_u)
                ah, am, mg, mc = ah_u[inv_m_t], am_u[inv_m_t], mg_u[inv_m_t], mc_u[inv_m_t]
                ch_b = {k: v[inv_m_t] for k, v in ch_u.items()}
                ms_t = model.chem_tower.encode_mol(store.gather_chem7(u_sm_t))[inv_sm_t].view(len(r_ix), sm_b.shape[1], -1)

                out = model.score_pairs(p_enc, loc_p, ah, am, mg, mc, ch_b, ms_t, mt_t, g_lens, detach_bin_anchor=True)
                el_gl = g_lens[: len(ba)]
                sp_el, ss_el, y_el = out["s_pair"][:n_el_rows].float(), out["s_set"][:n_el_rows].float(), yi[:n_el_rows]

                loss_list = 0.65 * ligunity_margin_listwise_loss(ss_el, y_el, el_gl) + 0.35 * ligunity_margin_listwise_loss(sp_el, y_el, el_gl)
                loss_pair = 0.65 * soft_pairwise_assay_loss(ss_el, y_el, el_gl, noise_temp=0.50) + 0.35 * soft_pairwise_assay_loss(sp_el, y_el, el_gl, noise_temp=0.50)
                loss_ac = assay_centered_huber_loss(ss_el, model.delta_scale.float(), y_el, el_gl)
                loss_mmp = pairwise_mmp_edge_loss(out["p_mats"], yi, temp=0.50)
                loss_b = anchored_binary_loss(out["z_act"].float(), bi, yi, bce_mode="dual_detached", z_soft=out["z_soft"].float(), noise_temp=0.77)

                # Balanced cross-protein InfoNCE on active molecules (max 32 anchors!)
                loss_x = p_enc["f_p"].sum() * 0.0
                if len(uniq_p) >= 6:
                    act = np.nonzero(y_np >= 6.0)[0]
                    if len(act) > 0:
                        if len(act) > 32: act = rng.choice(act, 32, replace=False)
                        U_p = min(len(uniq_p), 32)
                        p_sub = np.arange(U_p)
                        # Ensure every anchor's true protein is in p_sub
                        act_t = torch.from_numpy(act).to(device)
                        tp_loc = loc_p[act_t]
                        ok_a = tp_loc < U_p
                        if ok_a.any():
                            act_t = act_t[ok_a]; act = act[ok_a.cpu().numpy()]; tp_loc = tp_loc[ok_a]
                            na = len(act_t)
                            rep_p = torch.arange(U_p, device=device).repeat(na)
                            rep_m = act_t.repeat_interleave(U_p)
                            hx_ap = model.score_pocket_atoms(p_enc["p_pocket"][rep_p], p_enc["w_sel"][rep_p], p_enc["m_sel"][rep_p], ah[rep_m], am[rep_m])
                            hx_cf, _ = model.chem_tower.score_target_film(mc[rep_m], p_enc["p_ctx"][rep_p])
                            lgx = ((hx_ap + hx_cf).float() / 0.6).view(na, U_p)
                            fn_m = torch.zeros((na, U_p), dtype=torch.bool, device=device)
                            for ri_, row_i in enumerate(act):
                                mid_ = int(m_np[row_i]); tp_ = int(tp_loc[ri_].item())
                                for pj in range(U_p):
                                    if pj != tp_ and mid_ in known_pos.get(int(uniq_p[pj]), ()): fn_m[ri_, pj] = True
                            loss_x = F.cross_entropy(lgx.masked_fill(fn_m, -1e9), tp_loc)

                total_loss = 0.45 * loss_list + 0.55 * loss_pair + 0.45 * loss_mmp + 0.35 * loss_ac + 0.45 * loss_b + 0.05 * loss_x + 0.15 * loss_site + 0.25 * loss_cons

            if not torch.isfinite(total_loss):
                opt.zero_grad(set_to_none=True)
                continue
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()
            _update_ema(0.996 if step_i > 300 else 0.96)

        # Evaluate EMA weights strictly on val_full (3,969 elig assays)!
        vm = evaluate_stage9(ema_prot, ema_model, esm_cache, store, va_df, va_sm, va_mt, device)
        vr, vw, vsp, vd = vm["ranking"]["true"]["macro_spearman"], vm["ranking"]["true"]["weighted_spearman"], vm["ranking"]["single_pair_macro"], vm["ranking"]["protein_drop"]
        vg, vwa = vm["binary"]["all_rows_gAUC"], vm["binary"]["within_assay_roc_auc"]
        curve.append({"epoch": ep, "val_macro": vr, "val_weighted": vw, "val_pair": vsp, "val_drop": vd, "val_gauc": vg, "val_wauc": vwa, "sec": time.time() - ep_t0})
        print(
            f"    [Stage9C_Neural_MMP_EMA] ep={ep:2d}/{args.max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"VAL_FULL(3969): set_rho={vr:.4f} w_rho={vw:.4f} pair_rho={vsp:.4f} Δ={vd:+.4f} gAUC={vg:.4f} wAUC={vwa:.4f}",
            flush=True,
        )
        sel = 0.5 * (vr + vw)
        if sel > best_val + 1e-4:
            best_val, best_ep, wait = sel, ep, 0
            best_snap = _snap(ema_prot, ema_model)
            # Save rolling checkpoint immediately so work is never lost!
            torch.save({"arm": "stage9_9c_neural_mmp", "best_epoch": best_ep, "trainable_state": best_snap}, STAGE9_DIR / "best_stage9_9c_neural_mmp.pt")
        else:
            wait += 1
            if wait >= 3:
                break

    assert best_snap is not None
    _load(ema_prot, ema_model, best_snap)
    val_res = evaluate_stage9(ema_prot, ema_model, esm_cache, store, va_df, va_sm, va_mt, device, return_raw=True)
    platt_abc = fit_monotonic_platt_calibrator(val_res["_raw"]["s_set"], val_res["_raw"]["f_p"], va_df["binary_label"].to_numpy())
    val_raw = val_res.pop("_raw")

    test_res = evaluate_stage9(ema_prot, ema_model, esm_cache, store, te_df, te_sm, te_mt, device, platt_abc=platt_abc, return_raw=True)
    test_raw = test_res.pop("_raw")

    np.savez_compressed(
        STAGE9_DIR / "preds_stage9_9c_neural_mmp.npz",
        val_s_set=val_raw["s_set"], val_s_pair=val_raw["s_pair"], val_f_p=val_raw["f_p"], val_z_act=val_raw["z_act"], val_h=val_raw["h"], val_g=val_raw["g"],
        test_s_set=test_raw["s_set"], test_s_pair=test_raw["s_pair"], test_f_p=test_raw["f_p"], test_z_act=test_raw["z_act"], test_h=test_raw["h"], test_g=test_raw["g"],
    )

    rk, bn, bc = test_res["ranking"], test_res["binary"], test_res.get("binary_calibrated", {})
    print(
        f"\n  === [100% UNTOUCHED TEST_FULL (3,972 assays) | Stage9C_Neural_MMP (ep={best_ep})] ===\n"
        f"    SET  : rho={rk['true']['macro_spearman']:.4f}  w_rho={rk['true']['weighted_spearman']:.4f}  Δ={rk['protein_drop']:+.4f}  gap={rk['true']['gap_pair_accuracy']:.4f}\n"
        f"    PAIR : rho={rk['single_pair_macro']:.4f}  w_rho={rk['single_pair_weighted']:.4f}\n"
        f"    BIN  : gAUC={bn['all_rows_gAUC']:.4f}  wAUC={bn['within_assay_roc_auc']:.4f}(Δw={bn['within_assay_auc_drop']:+.4f})  cal(AUC={bc.get('all_rows_gAUC', float('nan')):.4f} LL={bc.get('log_loss', float('nan')):.4f} Br={bc.get('brier', float('nan')):.4f})",
        flush=True,
    )
    write_json(STAGE9_DIR / "res_stage9_9c_neural_mmp.json", {"best_epoch": best_ep, "platt_abc": list(platt_abc), "val_full": val_res, "test_full": test_res, "curve": curve, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
