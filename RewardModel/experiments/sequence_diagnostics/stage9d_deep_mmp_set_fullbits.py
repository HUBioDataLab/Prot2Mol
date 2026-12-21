"""Stage 9D Full 1.68M Split B: Deep 7-View Uncompressed-Bit MMP Set-Transformer + Antisymmetric Pairwise MMP Network!

Combines EVERY winning neural breakthrough at FULL 1.68M scale (72,201 elig assays + 124,072 binary-only rows,
ALL 7,873 proteins, ALL 1,001,148 molecules, 0.0% Bemis-Murcko scaffold overlap across train/val/test!)
with ultra-fast cached untruncated ESM2-150M (~80s/epoch -> ~22 minutes total!):

  1. ALL 6,251 UNCOMPRESSED 7-VIEW CHEMISTRY BITS (zero SVD truncation!):
       RDKit-210 + ChemPlus-242 (AUTOCORR2D/MQN/BCUT2D) + FCFP4 (1024) + FCFP6 (512)
       + Gobbi2D Pharmacophore Triangles (1024) + ECFP4 (1024) + AP+TT+MACCS (1191) + RDKPath (1024)
       through a wide hid=384 5-block Target-Conditioned FiLM Tower!
  2. 7,873-Target Contrastive K=40 Out-of-Scaffold Support Cross-Attention (LEAKS=0 cached bank
     with Split-B-matched close-cousin sim>0.85 training dropout).
  3. DUAL PILLAR-3 SYNERGY:
       - Branch A (8e's +0.051 breakthrough upgraded!): 3-Layer MMP Set-Transformer with explicit
         group-centered deltas of RDKit210+ChemPlus (452), FCFP4/6 (1536), and Gobbi2D (1024)
         + 4-View Pairwise Similarity Attention Bias (FCFP, Gobbi2D, ECFP4, RDKit+ChemPlus)!
       - Branch B (8f's +0.019 breakthrough!): Strictly Antisymmetric Pairwise MMP EdgeNet (P_ij = -P_ji)
         directly supervised on within-assay (y_i - y_j) + similarity-weighted Hodge integration!
  4. EMA Weight Averaging (decay=0.996), early-stopped strictly on `val_full` (3,969 assays),
     evaluated 100% UNTOUCHED on `test_full` (3,972 assays)!
"""
from __future__ import annotations

import argparse
import copy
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

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, write_json
from run_stages_1_to_3 import _build_known_positive_table, _fixed_swap_ids
from stage_model import (
    anchored_binary_loss,
    evaluate_dual_metrics,
    fit_monotonic_platt_calibrator,
    soft_pairwise_assay_loss,
)
from stage8_omnireward import (
    InContextSARModule,
    TargetFiLMBlock,
    assay_centered_huber_loss,
    ligunity_margin_listwise_loss,
)
from stage8_prep import assert_stage8_gpu_free
from stage8f_pairwise_mmp import PairwiseMMPEdgeNet, pairwise_mmp_edge_loss

FULL_DIR = OUT_ROOT / "full1p68m"
STAGE9_DIR = OUT_ROOT / "stage9_full"


class FastChem7GPUStore:
    """Loads ALL 1,001,148 molecules' 7 chemistry views into ~6.6 GB GPU VRAM for blazing-fast training."""

    def __init__(self, device: torch.device) -> None:
        t0 = time.time()
        self.device = device
        self.rdkit_z = torch.from_numpy(np.load(STAGE9_DIR / "rdkit210_z.npy")).to(device=device, dtype=torch.float16)
        self.cplus_z = torch.from_numpy(np.load(STAGE9_DIR / "chem_plus_z.npy")).to(device=device, dtype=torch.float16)
        self.fcfp4_u8 = torch.from_numpy(np.load(STAGE9_DIR / "fcfp4.npy")).to(device=device)
        self.fcfp6_u8 = torch.from_numpy(np.load(STAGE9_DIR / "fcfp6.npy")).to(device=device)
        self.ecfp4_u8 = torch.from_numpy(np.load(STAGE9_DIR / "ecfp4.npy")).to(device=device)
        self.atm_u8 = torch.from_numpy(np.load(STAGE9_DIR / "ap_tt_maccs.npy")).to(device=device)
        self.rdkp_u8 = torch.from_numpy(np.load(STAGE9_DIR / "rdkpath.npy")).to(device=device)
        self.gobbi_u8 = torch.from_numpy(np.load(STAGE9_DIR / "gobbi2d.npy")).to(device=device)

        prot_esm = np.load(STAGE9_DIR / "prot_mean_esm150.npy").astype(np.float32)
        prot_esm = prot_esm / np.maximum(np.linalg.norm(prot_esm, axis=1, keepdims=True), 1e-6)
        self.prot_esm = torch.from_numpy(prot_esm).to(device=device, dtype=torch.float16)
        print(f"[FastChem7GPUStore] Loaded 1.0M mols (7 views) + 7,873 ESM2 embeddings on GPU in {time.time() - t0:.1f}s!", flush=True)

    def gather(self, mids_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "rdkit": self.rdkit_z[mids_t],
            "cplus": self.cplus_z[mids_t],
            "fcfp": torch.log1p(torch.cat([self.fcfp4_u8[mids_t], self.fcfp6_u8[mids_t]], dim=-1).float()).to(torch.float16),
            "gobbi": torch.log1p(self.gobbi_u8[mids_t].float()).to(torch.float16),
            "ecfp": torch.log1p(self.ecfp4_u8[mids_t].float()).to(torch.float16),
            "atm": torch.log1p(self.atm_u8[mids_t].float()).to(torch.float16),
            "rdkp": torch.log1p(self.rdkp_u8[mids_t].float()).to(torch.float16),
        }


class WideChem7FiLMTower(nn.Module):
    def __init__(self, hid: int = 384, fp_drop: float = 0.25, dropout: float = 0.20):
        super().__init__()
        self.fp_drop = nn.Dropout(fp_drop)
        d_v = 160
        self.p_rdkit = nn.Sequential(nn.Linear(210, d_v), nn.LayerNorm(d_v), nn.GELU())
        self.p_cplus = nn.Sequential(nn.Linear(242, d_v), nn.LayerNorm(d_v), nn.GELU())
        self.p_fcfp = nn.Sequential(nn.Linear(1536, d_v), nn.LayerNorm(d_v), nn.GELU())
        self.p_gobbi = nn.Sequential(nn.Linear(1024, d_v), nn.LayerNorm(d_v), nn.GELU())
        self.p_ecfp = nn.Sequential(nn.Linear(1024, d_v), nn.LayerNorm(d_v), nn.GELU())
        self.p_atm = nn.Sequential(nn.Linear(1191, d_v), nn.LayerNorm(d_v), nn.GELU())
        self.p_rdkp = nn.Sequential(nn.Linear(1024, d_v), nn.LayerNorm(d_v), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Linear(d_v * 7, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
        )
        self.film_blocks = nn.ModuleList([TargetFiLMBlock(hid, dropout=dropout) for _ in range(5)])
        self.out_head = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 128), nn.GELU(), nn.Linear(128, 1))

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


class MMPSetTransformer7View(nn.Module):
    """3-Layer Deep MMP Set-Transformer with FULL uncompressed 7-view group-centered deltas & 4-view pairwise sim bias!"""

    def __init__(self, in_dim: int, hid: int = 384, num_heads: int = 6, dropout: float = 0.15):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hid // num_heads
        # Pre-project chemical delta bases BEFORE group-centering (exact linearity: W(x_i - mean(x)) = Wx_i - mean(Wx)!)
        self.d_cont = nn.Linear(452, 160, bias=False)     # RDKit-210 + ChemPlus-242
        self.d_fcfp = nn.Linear(1536, 128, bias=False)    # FCFP4 + FCFP6
        self.d_gobbi = nn.Linear(1024, 128, bias=False)   # Gobbi2D pharmacophore triangles!
        self.d_ecfp = nn.Linear(1024, 96, bias=False)     # ECFP4
        self.delta_norm = nn.Sequential(nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout))

        tot_in = in_dim * 2 + 512 + hid + 2
        self.in_proj = nn.Sequential(nn.LayerNorm(tot_in), nn.Linear(tot_in, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "qkv": nn.Linear(hid, hid * 3, bias=False),
                "o": nn.Linear(hid, hid),
                "sb": nn.Linear(4, num_heads),  # [cos_fcfp, cos_gobbi, cos_ecfp, cos_cont]
                "ln1": nn.LayerNorm(hid),
                "ffn": nn.Sequential(nn.Linear(hid, hid * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid * 2, hid)),
                "ln2": nn.LayerNorm(hid),
            })
            for _ in range(3)
        ])
        self.drop = nn.Dropout(dropout)
        self.out_head = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 128), nn.GELU(), nn.Linear(128, 1))
        self.set_scale = nn.Parameter(torch.tensor(0.45))

    def _pair_attn(self, x: torch.Tensor, pair_sim: torch.Tensor, msk: torch.Tensor, lyr: nn.ModuleDict) -> torch.Tensor:
        B, G, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        q, k, v = lyr["qkv"](x).view(B, G, 3, H, Dh).unbind(dim=2)
        logits = torch.einsum("bghd,bjhd->bhgj", q, k) / math.sqrt(Dh)
        logits = logits + lyr["sb"](pair_sim).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~msk[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1) * msk[:, None, :, None].to(logits.dtype)
        ctx = torch.einsum("bhgj,bjhd->bghd", attn, v).reshape(B, G, D)
        return self.drop(lyr["o"](ctx))

    def forward(
        self,
        cand_vecs: torch.Tensor,
        ch: Dict[str, torch.Tensor],
        p_ctx: torch.Tensor,
        s_pair: torch.Tensor,
        group_lengths: Sequence[int],
    ) -> torch.Tensor:
        # Linear projections O(N) before group-centering
        cont_all = torch.cat([ch["rdkit"], ch["cplus"]], dim=-1)
        c_proj = torch.cat([self.d_cont(cont_all), self.d_fcfp(ch["fcfp"]), self.d_gobbi(ch["gobbi"]), self.d_ecfp(ch["ecfp"])], dim=-1)

        nf = F.normalize(ch["fcfp"].float(), dim=-1, eps=1e-6).to(cand_vecs.dtype)
        ng = F.normalize(ch["gobbi"].float(), dim=-1, eps=1e-6).to(cand_vecs.dtype)
        ne = F.normalize(ch["ecfp"].float(), dim=-1, eps=1e-6).to(cand_vecs.dtype)
        nc = F.normalize(cont_all.float(), dim=-1, eps=1e-6).to(cand_vecs.dtype)

        G_max = max(group_lengths)
        B_g = len(group_lengths)
        D, H = cand_vecs.size(-1), p_ctx.size(-1)
        dev, dt = cand_vecs.device, cand_vecs.dtype

        u_pad = torch.zeros((B_g, G_max, D), device=dev, dtype=dt)
        c_pad = torch.zeros((B_g, G_max, 512), device=dev, dtype=dt)
        p_pad = torch.zeros((B_g, G_max, H), device=dev, dtype=dt)
        s_pad = torch.zeros((B_g, G_max), device=dev, dtype=dt)
        nf_p = torch.zeros((B_g, G_max, nf.size(-1)), device=dev, dtype=dt)
        ng_p = torch.zeros((B_g, G_max, ng.size(-1)), device=dev, dtype=dt)
        ne_p = torch.zeros((B_g, G_max, ne.size(-1)), device=dev, dtype=dt)
        nc_p = torch.zeros((B_g, G_max, nc.size(-1)), device=dev, dtype=dt)
        msk = torch.zeros((B_g, G_max), device=dev, dtype=torch.bool)

        cur = 0
        for gi, gl in enumerate(group_lengths):
            sl = slice(cur, cur + gl)
            u_pad[gi, :gl] = cand_vecs[sl]
            c_pad[gi, :gl] = c_proj[sl]
            p_pad[gi, :gl] = p_ctx[sl]
            s_pad[gi, :gl] = s_pair[sl]
            nf_p[gi, :gl] = nf[sl]; ng_p[gi, :gl] = ng[sl]; ne_p[gi, :gl] = ne[sl]; nc_p[gi, :gl] = nc[sl]
            msk[gi, :gl] = True
            cur += gl

        mf = msk.to(dt)
        cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        u_delta = (u_pad - (u_pad * mf.unsqueeze(-1)).sum(dim=1, keepdim=True) / cnt.unsqueeze(-1)) * mf.unsqueeze(-1)
        c_delta = self.delta_norm((c_pad - (c_pad * mf.unsqueeze(-1)).sum(dim=1, keepdim=True) / cnt.unsqueeze(-1)) * mf.unsqueeze(-1))
        s_mean = (s_pad * mf).sum(dim=1, keepdim=True) / cnt
        s_var = (((s_pad - s_mean) * mf) ** 2).sum(dim=1, keepdim=True) / cnt
        s_z = ((s_pad - s_mean) / torch.sqrt(s_var + 1e-4)) * mf

        pair_sim = torch.stack([
            torch.einsum("bgd,bjd->bgj", nf_p, nf_p),
            torch.einsum("bgd,bjd->bgj", ng_p, ng_p),
            torch.einsum("bgd,bjd->bgj", ne_p, ne_p),
            torch.einsum("bgd,bjd->bgj", nc_p, nc_p),
        ], dim=-1)

        x = self.in_proj(torch.cat([u_pad, u_delta, c_delta, p_pad, s_pad.unsqueeze(-1), s_z.unsqueeze(-1)], dim=-1))
        for lyr in self.layers:
            x = x + self._pair_attn(lyr["ln1"](x), pair_sim, msk, lyr)
            x = x + self.drop(lyr["ffn"](lyr["ln2"](x)))

        deltas = self.out_head(x).squeeze(-1)
        d_mean = (deltas * mf).sum(dim=1, keepdim=True) / cnt
        deltas = (deltas - d_mean) * mf
        # Singletons get 0 delta
        is_multi = (cnt > 1.5).to(dt)
        deltas = deltas * is_multi
        flat = torch.cat([deltas[gi, :gl] for gi, gl in enumerate(group_lengths)], dim=0)
        return s_pair + self.set_scale * flat


class DeepMMPFullBitsModel(nn.Module):
    def __init__(self, hid: int = 384, num_heads: int = 6, dropout: float = 0.20):
        super().__init__()
        self.hid = hid
        self.prot_enc = nn.Sequential(
            nn.Linear(640, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
        )
        self.chem_tower = WideChem7FiLMTower(hid=hid, fp_drop=0.25, dropout=dropout)
        self.g_head = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(0.15), nn.Linear(hid, 128), nn.GELU(), nn.Linear(128, 1))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

        self.ret_mol_proj = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU())
        self.in_context = InContextSARModule(hid=hid, num_heads=num_heads, dropout=dropout, sup_drop=0.20)
        self.ret_scale = nn.Parameter(torch.tensor(0.6))

        # Dual Pillar-3 Synergy: Branch A (3-layer 7-view MMP Set-Transformer) + Branch B (Antisymmetric Pairwise MMP EdgeNet)
        self.mmp_set = MMPSetTransformer7View(in_dim=hid * 2, hid=hid, num_heads=num_heads, dropout=0.15)
        self.mmp_edge = PairwiseMMPEdgeNet(u_dim=hid * 2, hid=hid, dropout=0.15)
        self.mix_logit = nn.Parameter(torch.tensor(0.0))

        # Dual Rank-Locked Binary Heads
        self.prot_drug_hard = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(0.2), nn.Linear(hid, 128), nn.GELU(), nn.Linear(128, 1))
        self.raw_alpha_hard = nn.Parameter(torch.tensor(0.5)); self.bias0_hard = nn.Parameter(torch.tensor(0.5))
        self.prot_drug_soft = nn.Linear(hid, 1)
        self.raw_alpha_soft = nn.Parameter(torch.tensor(0.5)); self.bias0_soft = nn.Parameter(torch.tensor(0.5))
        self.delta_scale = nn.Parameter(torch.tensor(0.6))

    def forward(
        self,
        p_esm: torch.Tensor,         # [U_p, 640]
        loc_p: torch.Tensor,         # [N]
        ch: Dict[str, torch.Tensor], # [N, *]
        m_chem: torch.Tensor,        # [N, hid]
        m_sup_chem: torch.Tensor,    # [N, K, hid]
        sup_meta: torch.Tensor,      # [N, K, 9]
        group_lengths: Sequence[int],
        detach_bin_anchor: bool = False,
    ) -> Dict[str, Any]:
        p_u = self.prot_enc(p_esm)
        p_ctx = p_u[loc_p]
        f_p_u = self.prot_drug_hard(p_u).squeeze(-1)
        f_p_det_u = self.prot_drug_hard(p_u.detach()).squeeze(-1)
        f_p_soft_u = self.prot_drug_soft(p_u).squeeze(-1)

        h_cf, chem_vec = self.chem_tower.score_target_film(m_chem, p_ctx)

        # Split-B-matched close-cousin training dropout
        meta_use = sup_meta
        if self.training:
            too_close = (sup_meta[:, :, 0] > 0.85) & (torch.rand_like(sup_meta[:, :, 0]) < 0.50)
            if too_close.any():
                meta_use = sup_meta.clone()
                meta_use[:, :, 0] = torch.where(too_close, torch.full_like(meta_use[:, :, 0], -1e3), meta_use[:, :, 0])

        m_q = self.ret_mol_proj(m_chem)
        m_s = self.ret_mol_proj(m_sup_chem)
        h_ret, z_ret_bin, ret_ctx = self.in_context(m_q, p_ctx, m_s, meta_use)
        h_tot = h_cf + self.ret_scale * h_ret

        g_m = self.g_head(m_chem).squeeze(-1)
        s_pair = h_tot + F.softplus(self.raw_beta) * g_m

        u_cand = torch.cat([chem_vec, ret_ctx], dim=-1)
        s_mmp_set = self.mmp_set(u_cand, ch, p_ctx, s_pair, group_lengths)
        s_mmp_edge, p_mats = self.mmp_edge(u_cand, ch["rdkit"], ch["fcfp"], ch["ecfp"], ch["atm"], p_ctx, s_pair, group_lengths)
        w_mix = torch.sigmoid(self.mix_logit)
        s_set = w_mix * s_mmp_set + (1.0 - w_mix) * s_mmp_edge

        alpha_h = F.softplus(self.raw_alpha_hard) + 0.1
        alpha_s = F.softplus(self.raw_alpha_soft) + 0.1
        sr_det = s_set.detach() if detach_bin_anchor else s_set
        f_h = (f_p_det_u[loc_p] if detach_bin_anchor else f_p_u[loc_p]) + 0.25 * (z_ret_bin.detach() if detach_bin_anchor else z_ret_bin)
        z_act = alpha_h * sr_det + f_h + self.bias0_hard
        z_soft = alpha_s * s_set + f_p_soft_u[loc_p] + 0.25 * z_ret_bin + self.bias0_soft
        return {
            "s_pair": s_pair, "s_mmp_set": s_mmp_set, "s_mmp_edge": s_mmp_edge, "s_set": s_set,
            "p_mats": p_mats, "h": h_tot, "g": g_m, "f_p": f_h, "z_act": z_act, "z_soft": z_soft,
            "p_u": p_u,
        }


@torch.no_grad()
def evaluate_9d(
    model: DeepMMPFullBitsModel,
    store: FastChem7GPUStore,
    df: pd.DataFrame,
    sup_mol_arr: np.ndarray,
    sup_meta_arr: np.ndarray,
    device: torch.device,
    *,
    platt_abc: Optional[Tuple[float, float, float]] = None,
    return_raw: bool = False,
) -> Dict[str, Any]:
    model.eval()
    N = len(df)
    p_idx = df["prot_index"].to_numpy(np.int64)
    m_idx = df["mol_index"].to_numpy(np.int64)
    g_ids = df["group_id"].to_numpy()
    p_swap = _fixed_swap_ids(p_idx)
    rows_by_p = {int(p): ix for p, ix in pd.Series(p_idx).groupby(p_idx, sort=False).indices.items()}

    s_pair_t, s_set_t, s_set_s = np.zeros(N, np.float32), np.zeros(N, np.float32), np.zeros(N, np.float32)
    s_ms_t, s_me_t, za_t, fp_t = [np.zeros(N, np.float32) for _ in range(4)]

    groups = list(pd.Series(g_ids).groupby(g_ids, sort=False).indices.values())
    bg, br = [], 0

    def _run_b(g_list):
        r_ix = np.concatenate(g_list)
        g_lens = [len(x) for x in g_list]
        pb_t, pb_s = p_idx[r_ix], p_swap[r_ix]
        up = np.unique(np.concatenate([pb_t, pb_s]))
        p_map = {int(p): i for i, p in enumerate(up)}
        lp = torch.tensor([p_map[int(x)] for x in pb_t], dtype=torch.long, device=device)
        lps = torch.tensor([p_map[int(x)] for x in pb_s], dtype=torch.long, device=device)
        p_esm = store.prot_esm[torch.from_numpy(up).to(device)]

        mb = m_idx[r_ix]
        um, inv_m = np.unique(mb, return_inverse=True)
        inv_t = torch.from_numpy(inv_m).to(device); um_t = torch.from_numpy(um).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ch_u = store.gather(um_t)
            mc_u = model.chem_tower.encode_mol(ch_u)
            ch_b = {k: v[inv_t] for k, v in ch_u.items()}
            mc_b = mc_u[inv_t]

            sm_b = sup_mol_arr[r_ix]; mt_t = torch.from_numpy(sup_meta_arr[r_ix]).to(device).float()
            u_sm, inv_sm = np.unique(sm_b.reshape(-1), return_inverse=True)
            ms_t = model.chem_tower.encode_mol(store.gather(torch.from_numpy(u_sm.astype(np.int64)).to(device)))[
                torch.from_numpy(inv_sm).to(device)
            ].view(len(r_ix), sm_b.shape[1], -1)

            sw_rows = np.array([rows_by_p[int(ps)][0] for ps in pb_s], dtype=np.int64)
            sm_s = sup_mol_arr[sw_rows]; mt_s = torch.from_numpy(sup_meta_arr[sw_rows]).to(device).float()
            u_sms, inv_sms = np.unique(sm_s.reshape(-1), return_inverse=True)
            ms_s = model.chem_tower.encode_mol(store.gather(torch.from_numpy(u_sms.astype(np.int64)).to(device)))[
                torch.from_numpy(inv_sms).to(device)
            ].view(len(r_ix), sm_s.shape[1], -1)

            ot = model(p_esm, lp, ch_b, mc_b, ms_t, mt_t, g_lens)
            os_ = model(p_esm, lps, ch_b, mc_b, ms_s, mt_s, g_lens)
        s_pair_t[r_ix] = ot["s_pair"].float().cpu().numpy()
        s_set_t[r_ix] = ot["s_set"].float().cpu().numpy()
        s_set_s[r_ix] = os_["s_set"].float().cpu().numpy()
        s_ms_t[r_ix] = ot["s_mmp_set"].float().cpu().numpy()
        s_me_t[r_ix] = ot["s_mmp_edge"].float().cpu().numpy()
        za_t[r_ix] = ot["z_act"].float().cpu().numpy()
        fp_t[r_ix] = ot["f_p"].float().cpu().numpy()

    for g_ix in groups:
        if bg and br + len(g_ix) > 512:
            _run_b(bg); bg, br = [], 0
        bg.append(g_ix); br += len(g_ix)
    if bg:
        _run_b(bg)

    el_m = df["is_eligible_assay"].to_numpy(dtype=bool)
    df_el = df[el_m].reset_index(drop=True)
    m_set = evaluate_dual_metrics(df_el, s_set_t[el_m], s_set_s[el_m], za_t[el_m])
    m_pair = compute_grouped_ranking_metrics(df_el["group_id"].to_numpy(), df_el["pchembl_value"].to_numpy(np.float32), s_pair_t[el_m])
    m_ms = compute_grouped_ranking_metrics(df_el["group_id"].to_numpy(), df_el["pchembl_value"].to_numpy(np.float32), s_ms_t[el_m])
    m_me = compute_grouped_ranking_metrics(df_el["group_id"].to_numpy(), df_el["pchembl_value"].to_numpy(np.float32), s_me_t[el_m])
    m_set["ranking"]["single_pair_macro"] = m_pair["macro_spearman"]
    m_set["ranking"]["mmp_set_macro"] = m_ms["macro_spearman"]
    m_set["ranking"]["mmp_edge_macro"] = m_me["macro_spearman"]
    m_set["binary"]["all_rows_gAUC"] = float(roc_auc_score(df["binary_label"].to_numpy(np.int32), za_t))
    if platt_abc is not None:
        a, c, b = platt_abc
        z_cal = (a * s_set_t + c * fp_t + b).astype(np.float32)
        cm = evaluate_dual_metrics(df_el, s_set_t[el_m], s_set_s[el_m], z_cal[el_m])
        m_set["binary_calibrated"] = dict(cm["binary"])
        m_set["binary_calibrated"]["all_rows_gAUC"] = float(roc_auc_score(df["binary_label"].to_numpy(np.int32), z_cal))
    if return_raw:
        m_set["_raw"] = {"s_set": s_set_t, "s_pair": s_pair_t, "s_mmp_set": s_ms_t, "s_mmp_edge": s_me_t, "f_p": fp_t, "z_act": za_t}
    return m_set


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=16)
    parser.add_argument("--batch-assays", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED + 944)
    parser.add_argument("--tag", default="9d_deep_mmp_fullbits")
    parser.add_argument("--max-wall-minutes", type=float, default=54.0)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    device = torch.device("cuda:0")
    t0 = time.time()

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet").reset_index(drop=True)
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet").reset_index(drop=True)
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet").reset_index(drop=True)

    store = FastChem7GPUStore(device)
    tr_sm_gpu = torch.from_numpy(np.load(STAGE9_DIR / "s9_tr_sup_mol.npy")).to(device=device)
    tr_mt_gpu = torch.from_numpy(np.load(STAGE9_DIR / "s9_tr_sup_meta.npy")).to(device=device)
    va_sm = np.load(STAGE9_DIR / "s9_va_sup_mol.npy")
    va_mt = np.load(STAGE9_DIR / "s9_va_sup_meta.npy")
    te_sm = np.load(STAGE9_DIR / "s9_te_sup_mol.npy")
    te_mt = np.load(STAGE9_DIR / "s9_te_sup_meta.npy")

    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig_idx = np.nonzero(elig_m)[0]
    tr_bin_idx = np.nonzero(~elig_m)[0]
    assays = []
    for _, g_sub in tr_df.iloc[tr_elig_idx].groupby("group_id", sort=False):
        assays.append({
            "row_indices": g_sub.index.to_numpy(np.int64),
            "prot_index": int(g_sub["prot_index"].iloc[0]),
            "mol_indices": g_sub["mol_index"].to_numpy(np.int64),
            "pchembl": g_sub["pchembl_value"].to_numpy(np.float32),
            "binary": g_sub["binary_label"].to_numpy(np.float32),
        })
    known_pos = _build_known_positive_table(tr_df)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = DeepMMPFullBitsModel(hid=384, num_heads=6, dropout=0.20).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def _update_ema(decay: float = 0.996):
        for em_, m_ in zip(ema_model.parameters(), model.parameters()):
            em_.data.mul_(decay).add_(m_.data, alpha=1.0 - decay)

    opt = torch.optim.AdamW(model.parameters(), lr=5.5e-4, weight_decay=2.5e-2)
    steps_per_ep = math.ceil(len(assays) / args.batch_assays)
    tot_steps = steps_per_ep * args.max_epochs
    warm = min(steps_per_ep, 500)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / max(1, warm) if s < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warm) / max(1, tot_steps - warm))))
    )

    tr_p_all = tr_df["prot_index"].to_numpy(np.int64)
    tr_m_all = tr_df["mol_index"].to_numpy(np.int64)
    tr_y_all = tr_df["pchembl_value"].to_numpy(np.float32)
    tr_b_all = tr_df["binary_label"].to_numpy(np.float32)

    best_val, best_ep, wait, best_snap = -1e9, 0, 0, None
    curve, step_i = [], 0
    print(f"[{args.tag}] Starting Full 1.68M training ({len(assays):,} assays, {steps_per_ep} steps/ep, hid=384)...", flush=True)

    for ep in range(1, args.max_epochs + 1):
        ep_t0 = time.time()
        model.train()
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
            bsel = rng.choice(tr_bin_idx, 32, replace=False)
            r_l.append(bsel); p_l.append(tr_p_all[bsel]); m_l.append(tr_m_all[bsel]); y_l.append(tr_y_all[bsel]); b_l.append(tr_b_all[bsel])
            g_lens.extend([1] * 32)

            r_ix = np.concatenate(r_l); p_np = np.concatenate(p_l); m_np = np.concatenate(m_l)
            y_np = np.concatenate(y_l); b_np = np.concatenate(b_l)
            n_el = len(r_ix) - 32

            uniq_p, inv_p = np.unique(p_np, return_inverse=True)
            loc_p = torch.from_numpy(inv_p).to(device)
            p_esm = store.prot_esm[torch.from_numpy(uniq_p).to(device)]

            uniq_m, inv_m = np.unique(m_np, return_inverse=True)
            inv_m_t = torch.from_numpy(inv_m).to(device); um_t = torch.from_numpy(uniq_m).to(device)
            yi = torch.from_numpy(y_np).to(device); bi = torch.from_numpy(b_np).to(device)

            r_ix_t = torch.from_numpy(r_ix).to(device)
            sm_t = tr_sm_gpu[r_ix_t]
            mt_t = tr_mt_gpu[r_ix_t].float()
            u_sm_t, inv_sm_t = torch.unique(sm_t.reshape(-1), return_inverse=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ch_u = store.gather(um_t)
                mc_u = model.chem_tower.encode_mol(ch_u)
                ch_b = {k: v[inv_m_t] for k, v in ch_u.items()}
                mc = mc_u[inv_m_t]
                # MoCo-style EMA stop-grad encoding of K=40 support keys (4x faster & prevents key collapse!)
                with torch.no_grad():
                    ms_t = ema_model.chem_tower.encode_mol(store.gather(u_sm_t.long()))[inv_sm_t].view(len(r_ix), sm_t.size(1), -1)

                out = model(p_esm, loc_p, ch_b, mc, ms_t, mt_t, g_lens, detach_bin_anchor=True)
                el_gl = g_lens[: len(ba)]
                sp_e, ss_e, sms_e, sme_e, y_e = (
                    out["s_pair"][:n_el].float(), out["s_set"][:n_el].float(),
                    out["s_mmp_set"][:n_el].float(), out["s_mmp_edge"][:n_el].float(), yi[:n_el],
                )

                loss_list = (
                    0.40 * ligunity_margin_listwise_loss(ss_e, y_e, el_gl)
                    + 0.25 * ligunity_margin_listwise_loss(sms_e, y_e, el_gl)
                    + 0.20 * ligunity_margin_listwise_loss(sme_e, y_e, el_gl)
                    + 0.15 * ligunity_margin_listwise_loss(sp_e, y_e, el_gl)
                )
                loss_pair = (
                    0.45 * soft_pairwise_assay_loss(ss_e, y_e, el_gl, noise_temp=0.50)
                    + 0.25 * soft_pairwise_assay_loss(sms_e, y_e, el_gl, noise_temp=0.50)
                    + 0.15 * soft_pairwise_assay_loss(sme_e, y_e, el_gl, noise_temp=0.50)
                    + 0.15 * soft_pairwise_assay_loss(sp_e, y_e, el_gl, noise_temp=0.50)
                )
                loss_ac = assay_centered_huber_loss(ss_e, model.delta_scale.float(), y_e, el_gl)
                loss_mmp = pairwise_mmp_edge_loss(out["p_mats"], yi, temp=0.50)
                loss_b = anchored_binary_loss(out["z_act"].float(), bi, yi, bce_mode="dual_detached", z_soft=out["z_soft"].float(), noise_temp=0.77)

                # Fast cross-protein InfoNCE on active molecules!
                loss_x = sp_e.sum() * 0.0
                if len(uniq_p) >= 6:
                    act = np.nonzero(y_np >= 6.0)[0]
                    if len(act) > 0:
                        if len(act) > 32: act = rng.choice(act, 32, replace=False)
                        U_p = min(len(uniq_p), 32)
                        act_t = torch.from_numpy(act).to(device)
                        tp_loc = loc_p[act_t]
                        ok_a = tp_loc < U_p
                        if ok_a.any():
                            act_t, act, tp_loc = act_t[ok_a], act[ok_a.cpu().numpy()], tp_loc[ok_a]
                            na = len(act_t)
                            rep_p = torch.arange(U_p, device=device).repeat(na)
                            rep_m = act_t.repeat_interleave(U_p)
                            hx, _ = model.chem_tower.score_target_film(mc[rep_m], out["p_u"][rep_p])
                            lgx = (hx.float() / 0.6).view(na, U_p)
                            fn_m = torch.zeros((na, U_p), dtype=torch.bool, device=device)
                            for ri_, row_i in enumerate(act):
                                mid_ = int(m_np[row_i]); tp_ = int(tp_loc[ri_].item())
                                for pj in range(U_p):
                                    if pj != tp_ and mid_ in known_pos.get(int(uniq_p[pj]), ()): fn_m[ri_, pj] = True
                            loss_x = F.cross_entropy(lgx.masked_fill(fn_m, -1e9), tp_loc)

                total_loss = 0.45 * loss_list + 0.55 * loss_pair + 0.45 * loss_mmp + 0.35 * loss_ac + 0.45 * loss_b + 0.06 * loss_x

            if not torch.isfinite(total_loss):
                opt.zero_grad(set_to_none=True)
                continue
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            _update_ema(0.996 if step_i > 300 else 0.96)

        vm = evaluate_9d(ema_model, store, va_df, va_sm, va_mt, device)
        vr, vw = vm["ranking"]["true"]["macro_spearman"], vm["ranking"]["true"]["weighted_spearman"]
        vsp, vms, vme, vd = vm["ranking"]["single_pair_macro"], vm["ranking"]["mmp_set_macro"], vm["ranking"]["mmp_edge_macro"], vm["ranking"]["protein_drop"]
        vg, vwa = vm["binary"]["all_rows_gAUC"], vm["binary"]["within_assay_roc_auc"]
        curve.append({"epoch": ep, "val_macro": vr, "val_weighted": vw, "val_pair": vsp, "val_mmp_set": vms, "val_mmp_edge": vme, "val_drop": vd, "val_gauc": vg, "val_wauc": vwa, "sec": time.time() - ep_t0})
        print(
            f"    [{args.tag}_EMA] ep={ep:2d}/{args.max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"VAL_FULL(3969): set={vr:.4f} w={vw:.4f} | pair={vsp:.4f} mmpSet={vms:.4f} mmpEdge={vme:.4f} Δ={vd:+.4f} gAUC={vg:.4f} wAUC={vwa:.4f}",
            flush=True,
        )
        sel = 0.5 * (vr + vw)
        if sel > best_val + 1e-4:
            best_val, best_ep, wait = sel, ep, 0
            best_snap = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            torch.save({"tag": args.tag, "best_epoch": best_ep, "state_dict": best_snap}, STAGE9_DIR / f"best_stage9_{args.tag}.pt")
        else:
            wait += 1
            if wait >= 4:
                break
        if (time.time() - t0) / 60.0 >= args.max_wall_minutes:
            print(f"    [{args.tag}] Reached wall-clock deadline ({args.max_wall_minutes:.1f}m); stopping cleanly to export test_full!", flush=True)
            break

    assert best_snap is not None
    ema_model.load_state_dict({k: v.to(device) for k, v in best_snap.items()})
    val_res = evaluate_9d(ema_model, store, va_df, va_sm, va_mt, device, return_raw=True)
    platt_abc = fit_monotonic_platt_calibrator(val_res["_raw"]["s_set"], val_res["_raw"]["f_p"], va_df["binary_label"].to_numpy())
    val_raw = val_res.pop("_raw")

    test_res = evaluate_9d(ema_model, store, te_df, te_sm, te_mt, device, platt_abc=platt_abc, return_raw=True)
    test_raw = test_res.pop("_raw")

    np.savez_compressed(
        STAGE9_DIR / f"preds_stage9_{args.tag}.npz",
        val_s_set=val_raw["s_set"], val_s_pair=val_raw["s_pair"], val_s_mmp_set=val_raw["s_mmp_set"],
        val_s_mmp_edge=val_raw["s_mmp_edge"], val_f_p=val_raw["f_p"], val_z_act=val_raw["z_act"],
        test_s_set=test_raw["s_set"], test_s_pair=test_raw["s_pair"], test_s_mmp_set=test_raw["s_mmp_set"],
        test_s_mmp_edge=test_raw["s_mmp_edge"], test_f_p=test_raw["f_p"], test_z_act=test_raw["z_act"],
    )
    torch.save({"tag": args.tag, "best_epoch": best_ep, "platt_abc": list(platt_abc), "state_dict": best_snap}, STAGE9_DIR / f"best_stage9_{args.tag}.pt")

    rk, bn, bc = test_res["ranking"], test_res["binary"], test_res.get("binary_calibrated", {})
    print(
        f"\n  === [100% UNTOUCHED TEST_FULL (3,972 assays) | {args.tag} (ep={best_ep})] ===\n"
        f"    SET  : rho={rk['true']['macro_spearman']:.4f}  w_rho={rk['true']['weighted_spearman']:.4f}  Δ={rk['protein_drop']:+.4f}  gap={rk['true']['gap_pair_accuracy']:.4f}\n"
        f"    HEADS: pair={rk['single_pair_macro']:.4f}  mmpSet={rk['mmp_set_macro']:.4f}  mmpEdge={rk['mmp_edge_macro']:.4f}\n"
        f"    BIN  : gAUC={bn['all_rows_gAUC']:.4f}  wAUC={bn['within_assay_roc_auc']:.4f}(Δw={bn['within_assay_auc_drop']:+.4f})  cal(AUC={bc.get('all_rows_gAUC', float('nan')):.4f} LL={bc.get('log_loss', float('nan')):.4f} Br={bc.get('brier', float('nan')):.4f})",
        flush=True,
    )
    write_json(STAGE9_DIR / f"res_stage9_{args.tag}.json", {"tag": args.tag, "best_epoch": best_ep, "platt_abc": list(platt_abc), "val_full": val_res, "test_full": test_res, "curve": curve, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
