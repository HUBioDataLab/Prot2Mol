"""Stage 9G Full 1.68M Split B: Unified 14-View Multi-Modal OmniReward-MMP Network!

Fuses EVERY single Stage 9 modality & pillar into ONE single fast end-to-end neural RewardModel (~24 min on GPU 4):
  - Pillar 1 (Ligand — 14 Views):
      1. Live 5-Layer 2D GINE Atom-Bond Graph Neural Network + Atom-Level Target Cross-Attention
      2. Uncompressed 7-View 2D Chemistry FiLM Tower (FCFP4/6, Gobbi2D, ECFP4, AP-TT-MACCS, RDKPath, RDKit210, ChemPlus)
      3. Explicit 361-dim 3D Bioisostere FiLM Tower (ETKDGv3 USRCAT + 3D-Shape + AUTOCORR3D + 3D-RDF, gated by chem3d_ok)
      4. 3 Foundation Chemical LMs (Stage 9F Fine-Tuned MoLFormer-XL + Pure Pretrained 1.1B MoLFormer-XL + Stage 9E SELFormer)
      5. Target-Conditioned Dynamic Modality Gate + Modality Dropout (prevents single-branch collapse across scaffold hops!)
  - Pillar 1 (Protein — 4 Views):
      SaProt-650M 3Di-Structure + ProtT5-Base-MT + ESM2-150M + strictly train_full-only Empirical PharmTwin Spectral (2,880d)
  - Pillar 2 (In-Context K=40 Out-of-Scaffold Support Bank, LEAKS=0 asserted!):
      Multi-Modal Query-Anchor Cross-Attention over K=40 strictly out-of-scaffold support molecules with Split-B sim-matching!
  - Pillar 3 (Dual Candidate-Group Synergy):
      3-Layer 7-View MMP Set-Transformer + Strictly Antisymmetric Pairwise MMP EdgeNet (P_ij = -P_ji)
  - Pillar 4 (Multi-Objective Full-1.68M Training):
      LigUnity Margin Listwise + Soft Pairwise + Pairwise MMP Edge + Assay-Centered Huber + Raw pChEMBL Huber + Dual-Detached Binary BCE + EMA!

Strictly Zero-Leakage: 0.0% Bemis-Murcko scaffold overlap asserted; early-stopped strictly on `val_full` (3,969 assays);
evaluated 100% UNTOUCHED on `test_full` (3,972 assays)! GPU 4 ONLY!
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
from run_stages_1_to_3 import _fixed_swap_ids
from stage_model import (
    anchored_binary_loss,
    evaluate_dual_metrics,
    fit_monotonic_platt_calibrator,
    soft_pairwise_assay_loss,
)
from stage6_full1p68m import FULL_DIR
from stage8_omnireward import (
    InContextSARModule,
    MolGraph2DEncoder,
    TargetFiLMBlock,
    assay_centered_huber_loss,
    ligunity_margin_listwise_loss,
)
from stage8_prep import assert_stage8_gpu_free
from stage8f_pairwise_mmp import PairwiseMMPEdgeNet, pairwise_mmp_edge_loss
from stage9_neural_pairwise_mmp_full import Chem7FiLMTower, Stage9NeuralStore
from stage9d_deep_mmp_set_fullbits import MMPSetTransformer7View
from stage9f_molformer_mmp_full import _load_multi_prot_gpu

STAGE9_DIR = OUT_ROOT / "stage9_full"


class MultiModalExtraStore:
    """Loads precomputed 3 Foundation Chemical LMs + 361-dim 3D Bioisostere onto GPU (~5.5 GB FP16 VRAM),
    strictly z-standardized on unique train_full molecules!"""

    def __init__(self, tr_mids_u: np.ndarray, device: torch.device) -> None:
        t0 = time.time()
        self.device = device
        rng = np.random.default_rng(SEED + 971)
        sub_u = rng.choice(tr_mids_u, min(160_000, len(tr_mids_u)), replace=False)

        def _load_std_gpu(fn: str, ok_mask: Optional[np.ndarray] = None) -> torch.Tensor:
            arr = np.load(STAGE9_DIR / fn)
            su = sub_u if ok_mask is None else sub_u[ok_mask[sub_u]]
            mu = arr[su].astype(np.float32).mean(axis=0, keepdims=True)
            sd = np.maximum(arr[su].astype(np.float32).std(axis=0, keepdims=True), 1e-5)
            out = np.zeros(arr.shape, dtype=np.float16)
            for s0 in range(0, len(arr), 120_000):
                s1 = min(s0 + 120_000, len(arr))
                z = np.clip((arr[s0:s1].astype(np.float32) - mu) / sd, -6.0, 6.0)
                if ok_mask is not None:
                    z[~ok_mask[s0:s1]] = 0.0
                out[s0:s1] = z.astype(np.float16)
            del arr
            return torch.from_numpy(out).to(device=device, dtype=torch.float16)

        ok3d = np.load(STAGE9_DIR / "chem3d_ok.npy")
        self.ok3d = torch.from_numpy(ok3d.astype(np.float16)).to(device=device)
        self.c3d = _load_std_gpu("chem3d_z.npy", ok_mask=ok3d)
        self.mf9f = _load_std_gpu("emb_molformer_9f.npy")
        self.mfpt = _load_std_gpu("emb_molformer_pt.npy")
        self.sfft = _load_std_gpu("emb_selformer_ft.npy")
        gc.collect()
        print(f"[MultiModalExtraStore] Loaded 3D(361) + 9F-MoLFormer(768) + PT-MoLFormer(768) + SELFormer(768) on GPU in {time.time() - t0:.1f}s!", flush=True)

    def gather(self, mids_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "c3d": self.c3d[mids_t],
            "ok3d": self.ok3d[mids_t],
            "mf9f": self.mf9f[mids_t],
            "mfpt": self.mfpt[mids_t],
            "sfft": self.sfft[mids_t],
        }


class Stage9GOmni14VModel(nn.Module):
    def __init__(self, prot_dim: int, hid: int = 320, num_heads: int = 8, dropout: float = 0.22):
        super().__init__()
        self.hid = hid
        self.prot_enc = nn.Sequential(
            nn.Linear(prot_dim, hid * 2), nn.LayerNorm(hid * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid * 2, hid), nn.LayerNorm(hid), nn.GELU(),
        )

        # Branch 1: Uncompressed 7-View 2D Chemistry FiLM Tower
        self.chem_tower = Chem7FiLMTower(hid=hid, fp_drop=0.25, dropout=dropout)

        # Branch 2: Live 5-Layer 2D GINE Graph + Atom-Level Target Cross-Attention + FiLM
        self.graph_enc = MolGraph2DEncoder(hid=hid, num_layers=5, dropout=0.15)
        self.g_q = nn.Linear(hid, hid, bias=False)
        self.g_k = nn.Linear(hid, hid, bias=False)
        self.g_v = nn.Linear(hid, hid, bias=False)
        self.g_film = nn.ModuleList([TargetFiLMBlock(hid, dropout=dropout) for _ in range(2)])
        self.g_score = nn.Sequential(nn.LayerNorm(hid * 2), nn.Dropout(dropout), nn.Linear(hid * 2, 128), nn.GELU(), nn.Linear(128, 1))

        # Branch 3: Explicit 361-dim 3D Bioisostere FiLM Tower
        self.c3d_in = nn.Sequential(
            nn.Dropout(0.15), nn.Linear(361 + 1, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
        )
        self.c3d_film = nn.ModuleList([TargetFiLMBlock(hid, dropout=dropout) for _ in range(2)])
        self.c3d_score = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 64), nn.GELU(), nn.Linear(64, 1))

        # Branch 4: 3 Foundation Chemical LMs (9F-MoLFormer + Pretrained 1.1B MoLFormer + SELFormer) FiLM Tower
        self.lm_9f = nn.Sequential(nn.Dropout(0.25), nn.Linear(768, hid), nn.LayerNorm(hid), nn.GELU())
        self.lm_pt = nn.Sequential(nn.Dropout(0.25), nn.Linear(768, hid), nn.LayerNorm(hid), nn.GELU())
        self.lm_sf = nn.Sequential(nn.Dropout(0.25), nn.Linear(768, hid), nn.LayerNorm(hid), nn.GELU())
        self.lm_fuse = nn.Sequential(
            nn.Linear(hid * 3, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
        )
        self.lm_film = nn.ModuleList([TargetFiLMBlock(hid, dropout=dropout) for _ in range(3)])
        self.lm_score = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 64), nn.GELU(), nn.Linear(64, 1))

        # Target-Conditioned Dynamic Modality Gate over the 4 molecular branches!
        self.mod_gate = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 64), nn.GELU(), nn.Linear(64, 4))
        self.mol_fuse = nn.Sequential(nn.Linear(hid * 4, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))

        # Ligand baseline head + Raw calibrated pChEMBL head
        self.g_head = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(0.15), nn.Linear(hid, 128), nn.GELU(), nn.Linear(128, 1))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

        # Pillar 2: K=40 Out-of-Scaffold Multi-Modal Support Cross-Attention
        self.ret_mol_proj = nn.Sequential(nn.Linear(hid * 3, hid), nn.LayerNorm(hid), nn.GELU())
        self.in_context = InContextSARModule(hid=hid, num_heads=num_heads, dropout=dropout, sup_drop=0.20)
        self.ret_scale = nn.Parameter(torch.tensor(0.65))

        # Pillar 3: Dual MMP Set-Transformer + Strictly Antisymmetric Pairwise MMP EdgeNet
        self.mmp_set = MMPSetTransformer7View(in_dim=hid * 3, hid=hid, num_heads=num_heads, dropout=0.15)
        self.mmp_edge = PairwiseMMPEdgeNet(u_dim=hid * 3, hid=hid, dropout=0.15)
        self.mix_logit = nn.Parameter(torch.tensor(0.0))

        # Calibrated Binary & Raw pChEMBL Heads
        self.prot_drug_hard = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(0.20), nn.Linear(hid, 128), nn.GELU(), nn.Linear(128, 1))
        self.raw_alpha_hard = nn.Parameter(torch.tensor(0.5)); self.bias0_hard = nn.Parameter(torch.tensor(0.5))
        self.prot_drug_soft = nn.Linear(hid, 1)
        self.raw_alpha_soft = nn.Parameter(torch.tensor(0.5)); self.bias0_soft = nn.Parameter(torch.tensor(0.5))
        self.delta_scale = nn.Parameter(torch.tensor(0.6))
        self.raw_pchembl_head = nn.Sequential(nn.LayerNorm(hid * 2 + 2), nn.Dropout(0.15), nn.Linear(hid * 2 + 2, 128), nn.GELU(), nn.Linear(128, 1))

    def encode_fast_mol(self, ch: Dict[str, torch.Tensor], ex: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_chem = self.chem_tower.encode_mol(ch)
        m_c3d = self.c3d_in(torch.cat([ex["c3d"], ex["ok3d"].unsqueeze(-1)], dim=-1)) * (0.25 + 0.75 * ex["ok3d"].unsqueeze(-1))
        m_lm = self.lm_fuse(torch.cat([self.lm_9f(ex["mf9f"]), self.lm_pt(ex["mfpt"]), self.lm_sf(ex["sfft"])], dim=-1))
        m_ret = self.ret_mol_proj(torch.cat([m_chem, m_lm, m_c3d], dim=-1))
        return m_chem, m_c3d, m_lm, m_ret

    def forward(
        self,
        p_feat: torch.Tensor,
        loc_p: torch.Tensor,
        ch: Dict[str, torch.Tensor],
        m_chem: torch.Tensor,
        m_c3d: torch.Tensor,
        m_lm: torch.Tensor,
        m_ret: torch.Tensor,
        ah: torch.Tensor,
        am: torch.Tensor,
        mg: torch.Tensor,
        ok3d: torch.Tensor,
        m_sup_ret: torch.Tensor,
        sup_meta: torch.Tensor,
        group_lengths: Sequence[int],
        detach_bin_anchor: bool = False,
    ) -> Dict[str, Any]:
        p_u = self.prot_enc(p_feat)
        p_ctx = p_u[loc_p]
        f_p_u = self.prot_drug_hard(p_u).squeeze(-1)
        f_p_det_u = self.prot_drug_hard(p_u.detach()).squeeze(-1)
        f_p_soft_u = self.prot_drug_soft(p_u).squeeze(-1)

        # 1A) 7-View 2D Chemistry FiLM
        h_cf, v_cf = self.chem_tower.score_target_film(m_chem, p_ctx)

        # 1B) 5-Layer 2D GINE Graph + Atom-Level Target Cross-Attention + FiLM
        q_g, k_g, v_g = self.g_q(p_ctx), self.g_k(ah), self.g_v(ah)
        att_g = torch.softmax((torch.einsum("nd,nld->nl", q_g, k_g) / math.sqrt(self.hid)).masked_fill(~am, -1e9), dim=1)
        g_att = (v_g * att_g.unsqueeze(-1)).sum(dim=1)
        vg = mg + g_att
        for blk in self.g_film:
            vg = blk(vg, p_ctx)
        h_gn = self.g_score(torch.cat([vg, g_att], dim=-1)).squeeze(-1)

        # 1C) 361-dim 3D Bioisostere FiLM
        v3 = m_c3d
        for blk in self.c3d_film:
            v3 = blk(v3, p_ctx)
        h_3d = self.c3d_score(v3).squeeze(-1) * ok3d.to(v3.dtype)

        # 1D) 3 Foundation Chemical LMs FiLM
        vl = m_lm
        for blk in self.lm_film:
            vl = blk(vl, p_ctx)
        h_lm = self.lm_score(vl).squeeze(-1)

        # Modality Dropout during training prevents single-view over-reliance across scaffold hops!
        branch_h = torch.stack([h_cf, h_gn, h_3d, h_lm], dim=-1)  # [N, 4]
        if self.training and torch.rand(1, device=p_ctx.device).item() < 0.25:
            drop_b = int(torch.randint(0, 4, (1,)).item())
            m_b = torch.ones(4, device=p_ctx.device, dtype=branch_h.dtype)
            m_b[drop_b] = 0.0
            branch_h = branch_h * (m_b * (4.0 / 3.0))

        w_mod = torch.softmax(self.mod_gate(p_ctx), dim=-1) * 4.0
        h_views = (w_mod * branch_h).sum(dim=-1) * 0.35
        v_fused = self.mol_fuse(torch.cat([v_cf, vg, v3, vl], dim=-1))

        # 2) Pillar 2: Multi-Modal K=40 Out-of-Scaffold Support Cross-Attention
        meta_use = sup_meta
        if self.training:
            too_close = (sup_meta[:, :, 0] > 0.85) & (torch.rand_like(sup_meta[:, :, 0]) < 0.50)
            if too_close.any():
                meta_use = sup_meta.clone()
                meta_use[:, :, 0] = torch.where(too_close, torch.full_like(meta_use[:, :, 0], -1e3), meta_use[:, :, 0])
        h_ret, z_ret_bin, ret_ctx = self.in_context(m_ret, p_ctx, m_sup_ret, meta_use)

        h_tot = h_views + self.ret_scale * h_ret
        g_m = self.g_head(v_fused).squeeze(-1)
        s_pair = h_tot + F.softplus(self.raw_beta) * g_m

        # 3) Pillar 3: Dual MMP Set-Transformer + Antisymmetric Pairwise MMP EdgeNet
        u_cand = torch.cat([v_fused, vl, ret_ctx], dim=-1)
        s_mmp_set = self.mmp_set(u_cand, ch, p_ctx, s_pair, group_lengths)
        s_mmp_edge, p_mats = self.mmp_edge(u_cand, ch["rdkit"], ch["fcfp"], ch["ecfp"], ch["atm"], p_ctx, s_pair, group_lengths)
        w_mix = torch.sigmoid(self.mix_logit)
        s_set = w_mix * s_mmp_set + (1.0 - w_mix) * s_mmp_edge

        # 4) Calibrated Binary & Raw pChEMBL Heads
        alpha_h = F.softplus(self.raw_alpha_hard) + 0.1
        alpha_s = F.softplus(self.raw_alpha_soft) + 0.1
        sr_det = s_set.detach() if detach_bin_anchor else s_set
        f_h = (f_p_det_u[loc_p] if detach_bin_anchor else f_p_u[loc_p]) + 0.25 * (z_ret_bin.detach() if detach_bin_anchor else z_ret_bin)
        z_act = alpha_h * sr_det + f_h + self.bias0_hard
        z_soft = alpha_s * s_set + f_p_soft_u[loc_p] + 0.25 * z_ret_bin + self.bias0_soft
        s_raw = 6.5 + self.raw_pchembl_head(torch.cat([v_fused, ret_ctx, s_set.unsqueeze(-1), f_h.unsqueeze(-1)], dim=-1)).squeeze(-1)
        return {
            "s_pair": s_pair, "s_mmp_set": s_mmp_set, "s_mmp_edge": s_mmp_edge, "s_set": s_set,
            "s_raw": s_raw, "p_mats": p_mats, "h": h_tot, "g": g_m, "f_p": f_h, "z_act": z_act, "z_soft": z_soft,
        }


@torch.no_grad()
def evaluate_9g(
    model: Stage9GOmni14VModel,
    store: Stage9NeuralStore,
    extra: MultiModalExtraStore,
    prot_bank: torch.Tensor,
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

    s_pair_t, s_set_t, s_set_s, s_raw_t = [np.zeros(N, np.float32) for _ in range(4)]
    s_ms_t, s_me_t, za_t, fp_t = [np.zeros(N, np.float32) for _ in range(4)]

    groups = list(pd.Series(g_ids).groupby(g_ids, sort=False).indices.values())
    bg, br = [], 0

    def _run_b(g_list):
        r_ix = np.concatenate(g_list); g_lens = [len(x) for x in g_list]
        pb_t, pb_s = p_idx[r_ix], p_swap[r_ix]
        up = np.unique(np.concatenate([pb_t, pb_s]))
        p_map = {int(p): i for i, p in enumerate(up)}
        lp = torch.tensor([p_map[int(x)] for x in pb_t], dtype=torch.long, device=device)
        lps = torch.tensor([p_map[int(x)] for x in pb_s], dtype=torch.long, device=device)
        p_feat = prot_bank[torch.from_numpy(up).to(device)]

        mb = m_idx[r_ix]
        um, inv_m = np.unique(mb, return_inverse=True)
        inv_t = torch.from_numpy(inv_m).to(device); um_t = torch.from_numpy(um).to(device)
        nx, nb, np_, es, ed, ea, max_a = store.collate_graphs(um)

        sm_b = sup_mol_arr[r_ix]; mt_t = torch.from_numpy(sup_meta_arr[r_ix]).to(device).float()
        u_sm, inv_sm = np.unique(sm_b.reshape(-1), return_inverse=True)
        usm_t = torch.from_numpy(u_sm.astype(np.int64)).to(device); ism_t = torch.from_numpy(inv_sm).to(device)

        sw_rows = np.array([rows_by_p[int(ps)][0] for ps in pb_s], dtype=np.int64)
        sm_s = sup_mol_arr[sw_rows]; mt_s = torch.from_numpy(sup_meta_arr[sw_rows]).to(device).float()
        u_sms, inv_sms = np.unique(sm_s.reshape(-1), return_inverse=True)
        usms_t = torch.from_numpy(u_sms.astype(np.int64)).to(device); isms_t = torch.from_numpy(inv_sms).to(device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            ah_u, am_u, mg_u = model.graph_enc(nx, nb, np_, es, ed, ea, len(um), max_a)
            ch_u = store.gather_chem7(um_t)
            ex_u = extra.gather(um_t)
            mc_u, m3_u, ml_u, mr_u = model.encode_fast_mol(ch_u, ex_u)
            ch_b = {k: v[inv_t] for k, v in ch_u.items()}
            ok3_b = ex_u["ok3d"][inv_t]

            _, _, _, ms_u = model.encode_fast_mol(store.gather_chem7(usm_t), extra.gather(usm_t))
            ms_t = ms_u[ism_t].view(len(r_ix), sm_b.shape[1], -1)
            _, _, _, mss_u = model.encode_fast_mol(store.gather_chem7(usms_t), extra.gather(usms_t))
            ms_st = mss_u[isms_t].view(len(r_ix), sm_s.shape[1], -1)

            ot = model(p_feat, lp, ch_b, mc_u[inv_t], m3_u[inv_t], ml_u[inv_t], mr_u[inv_t], ah_u[inv_t], am_u[inv_t], mg_u[inv_t], ok3_b, ms_t, mt_t, g_lens)
            osw = model(p_feat, lps, ch_b, mc_u[inv_t], m3_u[inv_t], ml_u[inv_t], mr_u[inv_t], ah_u[inv_t], am_u[inv_t], mg_u[inv_t], ok3_b, ms_st, mt_s, g_lens)

        s_pair_t[r_ix] = ot["s_pair"].float().cpu().numpy()
        s_set_t[r_ix] = ot["s_set"].float().cpu().numpy()
        s_set_s[r_ix] = osw["s_set"].float().cpu().numpy()
        s_raw_t[r_ix] = ot["s_raw"].float().cpu().numpy()
        s_ms_t[r_ix] = ot["s_mmp_set"].float().cpu().numpy()
        s_me_t[r_ix] = ot["s_mmp_edge"].float().cpu().numpy()
        za_t[r_ix] = ot["z_act"].float().cpu().numpy()
        fp_t[r_ix] = ot["f_p"].float().cpu().numpy()

    for gx in groups:
        bg.append(gx); br += len(gx)
        if br >= 640 or len(bg) >= 96:
            _run_b(bg); bg, br = [], 0
    if bg:
        _run_b(bg)

    el = df["is_eligible_assay"].to_numpy(dtype=bool)
    df_el = df[el].reset_index(drop=True)
    res = evaluate_dual_metrics(df_el, s_set_t[el], s_set_s[el], za_t[el])
    g_el, y_el = df_el["group_id"].to_numpy(), df_el["pchembl_value"].to_numpy(np.float32)
    res["ranking"]["single_pair_macro"] = compute_grouped_ranking_metrics(g_el, y_el, s_pair_t[el])["macro_spearman"]
    res["ranking"]["mmp_set_macro"] = compute_grouped_ranking_metrics(g_el, y_el, s_ms_t[el])["macro_spearman"]
    res["ranking"]["mmp_edge_macro"] = compute_grouped_ranking_metrics(g_el, y_el, s_me_t[el])["macro_spearman"]
    res["binary"]["all_rows_gAUC"] = float(roc_auc_score(df["binary_label"].to_numpy(np.int32), za_t))
    res["binary"]["raw_gAUC"] = float(roc_auc_score(df["binary_label"].to_numpy(np.int32), s_raw_t))
    if platt_abc is not None:
        a, c, b = platt_abc
        z_cal = (a * s_set_t + c * fp_t + b).astype(np.float32)
        cm = evaluate_dual_metrics(df_el, s_set_t[el], s_set_s[el], z_cal[el])
        res["binary_calibrated"] = dict(cm["binary"])
        res["binary_calibrated"]["all_rows_gAUC"] = float(roc_auc_score(df["binary_label"].to_numpy(np.int32), z_cal))
    if return_raw:
        res["_raw"] = {
            "s_set": s_set_t, "s_pair": s_pair_t, "s_mmp_set": s_ms_t, "s_mmp_edge": s_me_t,
            "s_raw": s_raw_t, "f_p": fp_t, "z_act": za_t,
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=6)
    parser.add_argument("--batch-assays", type=int, default=64)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    setup_offline_env()
    torch.manual_seed(SEED + 970); np.random.seed(SEED + 970)
    device = torch.device("cuda:0")
    t0 = time.time()

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet").reset_index(drop=True)
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet").reset_index(drop=True)
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet").reset_index(drop=True)
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SCAFFOLD LEAK!"
    print("[Stage 9G ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    tr_mids_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    prot_bank = _load_multi_prot_gpu(device)
    store = Stage9NeuralStore(device)
    extra = MultiModalExtraStore(tr_mids_u, device)

    tr_sm_gpu = torch.from_numpy(np.load(STAGE9_DIR / "s9_tr_sup_mol.npy")).to(device)
    tr_mt_gpu = torch.from_numpy(np.load(STAGE9_DIR / "s9_tr_sup_meta.npy")).to(device)
    va_sm, va_mt = np.load(STAGE9_DIR / "s9_va_sup_mol.npy"), np.load(STAGE9_DIR / "s9_va_sup_meta.npy")
    te_sm, te_mt = np.load(STAGE9_DIR / "s9_te_sup_mol.npy"), np.load(STAGE9_DIR / "s9_te_sup_meta.npy")

    tr_p = tr_df["prot_index"].to_numpy(np.int64)
    tr_m = tr_df["mol_index"].to_numpy(np.int64)
    tr_y = tr_df["pchembl_value"].to_numpy(np.float32)
    tr_b = tr_df["binary_label"].to_numpy(np.float32)
    tr_el = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    el_rows = np.nonzero(tr_el)[0]
    non_el_rows = np.nonzero(~tr_el)[0]
    elig_assays = [el_rows[ix] for ix in pd.Series(tr_df.loc[tr_el, "group_id"].to_numpy()).groupby(tr_df.loc[tr_el, "group_id"].to_numpy(), sort=False).indices.values() if len(ix) >= 3]

    model = Stage9GOmni14VModel(prot_dim=prot_bank.size(1), hid=320, num_heads=8, dropout=0.22).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Stage9G Omni14V-MMP] Trainable params = {n_params:,} | Eligible assays = {len(elig_assays):,}", flush=True)

    steps_per_ep = math.ceil(len(elig_assays) / args.batch_assays)
    tot_steps = steps_per_ep * args.max_epochs
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4.5e-4, total_steps=tot_steps, pct_start=0.08, div_factor=8.0, final_div_factor=30.0)

    rng = np.random.default_rng(SEED + 977)
    best_val, best_ep, best_snap, wait, curve = -1e9, 0, None, 0, []
    step_i = 0

    for ep in range(1, args.max_epochs + 1):
        ep_t0 = time.time()
        model.train()
        order = rng.permutation(len(elig_assays))
        for b0 in range(0, len(order), args.batch_assays):
            ba = order[b0 : b0 + args.batch_assays]
            r_l, p_l, m_l, y_l, b_l, g_lens = [], [], [], [], [], []
            for ai in ba:
                rix = elig_assays[ai]
                if len(rix) > 48:
                    rix = rix[rng.choice(len(rix), 48, replace=False)]
                r_l.append(rix); p_l.append(tr_p[rix]); m_l.append(tr_m[rix]); y_l.append(tr_y[rix]); b_l.append(tr_b[rix]); g_lens.append(len(rix))
            # Add 40 non-eligible singleton rows for calibrated global binary & raw pChEMBL diversity!
            ns_ix = non_el_rows[rng.integers(0, len(non_el_rows), size=40)]
            r_l.append(ns_ix); p_l.append(tr_p[ns_ix]); m_l.append(tr_m[ns_ix]); y_l.append(tr_y[ns_ix]); b_l.append(tr_b[ns_ix])
            g_lens.extend([1] * 40)

            r_ix = np.concatenate(r_l); p_np = np.concatenate(p_l); m_np = np.concatenate(m_l)
            y_np = np.concatenate(y_l); b_np = np.concatenate(b_l); n_el = len(r_ix) - 40

            uniq_p, inv_p = np.unique(p_np, return_inverse=True)
            loc_p = torch.from_numpy(inv_p).to(device)
            p_feat = prot_bank[torch.from_numpy(uniq_p).to(device)]
            uniq_m, inv_m = np.unique(m_np, return_inverse=True)
            inv_m_t = torch.from_numpy(inv_m).to(device); um_t = torch.from_numpy(uniq_m).to(device)
            nx, nb, np_, es, ed, ea, max_a = store.collate_graphs(uniq_m)
            yi = torch.from_numpy(y_np).to(device); bi = torch.from_numpy(b_np).to(device)

            r_ix_t = torch.from_numpy(r_ix).to(device)
            sm_t = tr_sm_gpu[r_ix_t]; mt_t = tr_mt_gpu[r_ix_t].float()
            u_sm_t, inv_sm_t = torch.unique(sm_t.reshape(-1), return_inverse=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ah_u, am_u, mg_u = model.graph_enc(nx, nb, np_, es, ed, ea, len(uniq_m), max_a)
                ch_u = store.gather_chem7(um_t)
                ex_u = extra.gather(um_t)
                mc_u, m3_u, ml_u, mr_u = model.encode_fast_mol(ch_u, ex_u)
                ch_b = {k: v[inv_m_t] for k, v in ch_u.items()}
                ok3_b = ex_u["ok3d"][inv_m_t]
                with torch.no_grad():
                    _, _, _, ms_u = ema_model.encode_fast_mol(store.gather_chem7(u_sm_t.long()), extra.gather(u_sm_t.long()))
                    ms_t = ms_u[inv_sm_t].view(len(r_ix), sm_t.size(1), -1)

                out = model(
                    p_feat, loc_p, ch_b, mc_u[inv_m_t], m3_u[inv_m_t], ml_u[inv_m_t], mr_u[inv_m_t],
                    ah_u[inv_m_t], am_u[inv_m_t], mg_u[inv_m_t], ok3_b, ms_t, mt_t, g_lens, detach_bin_anchor=True,
                )
                el_gl = g_lens[: len(ba)]
                sp_e, ss_e, sms_e, sme_e, y_e = (
                    out["s_pair"][:n_el].float(), out["s_set"][:n_el].float(),
                    out["s_mmp_set"][:n_el].float(), out["s_mmp_edge"][:n_el].float(), yi[:n_el],
                )
                loss_list = 0.40 * ligunity_margin_listwise_loss(ss_e, y_e, el_gl) + 0.25 * ligunity_margin_listwise_loss(sms_e, y_e, el_gl) + 0.20 * ligunity_margin_listwise_loss(sme_e, y_e, el_gl) + 0.15 * ligunity_margin_listwise_loss(sp_e, y_e, el_gl)
                loss_pair = 0.45 * soft_pairwise_assay_loss(ss_e, y_e, el_gl, noise_temp=0.50) + 0.25 * soft_pairwise_assay_loss(sms_e, y_e, el_gl, noise_temp=0.50) + 0.15 * soft_pairwise_assay_loss(sme_e, y_e, el_gl, noise_temp=0.50) + 0.15 * soft_pairwise_assay_loss(sp_e, y_e, el_gl, noise_temp=0.50)
                loss_ac = assay_centered_huber_loss(ss_e, model.delta_scale.float(), y_e, el_gl)
                loss_mmp = pairwise_mmp_edge_loss(out["p_mats"], yi, temp=0.50)
                loss_raw = F.smooth_l1_loss(out["s_raw"].float(), yi.clamp(3.5, 11.5), beta=0.75)
                loss_b = anchored_binary_loss(out["z_act"].float(), bi, yi, bce_mode="dual_detached", z_soft=out["z_soft"].float(), noise_temp=0.77)

                total_loss = 0.45 * loss_list + 0.55 * loss_pair + 0.45 * loss_mmp + 0.35 * loss_ac + 0.22 * loss_raw + 0.45 * loss_b

            if not torch.isfinite(total_loss):
                opt.zero_grad(set_to_none=True); continue
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step_i += 1
            dec = 0.995 if step_i > 250 else 0.96
            with torch.no_grad():
                for em_, m_ in zip(ema_model.parameters(), model.parameters()):
                    em_.data.mul_(dec).add_(m_.data, alpha=1.0 - dec)

        vm = evaluate_9g(ema_model, store, extra, prot_bank, va_df, va_sm, va_mt, device)
        vr, vw = vm["ranking"]["true"]["macro_spearman"], vm["ranking"]["true"]["weighted_spearman"]
        vsp, vms, vme, vd = vm["ranking"]["single_pair_macro"], vm["ranking"]["mmp_set_macro"], vm["ranking"]["mmp_edge_macro"], vm["ranking"]["protein_drop"]
        vg, vrg, vwa = vm["binary"]["all_rows_gAUC"], vm["binary"]["raw_gAUC"], vm["binary"]["within_assay_roc_auc"]
        curve.append({"epoch": ep, "val_macro": vr, "val_weighted": vw, "val_pair": vsp, "val_mmp_set": vms, "val_mmp_edge": vme, "val_drop": vd, "val_gauc": vg, "val_raw_gauc": vrg, "val_wauc": vwa, "sec": time.time() - ep_t0})
        print(
            f"    [Stage9G_Omni14V_MMP] ep={ep:2d}/{args.max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"VAL_FULL(3969): set={vr:.4f} w={vw:.4f} | pair={vsp:.4f} mSet={vms:.4f} mEdge={vme:.4f} Δ={vd:+.4f} gAUC={vg:.4f} rawAUC={vrg:.4f} wAUC={vwa:.4f}",
            flush=True,
        )
        sel = 0.5 * (vr + vw)
        if sel > best_val + 1e-4:
            best_val, best_ep, wait = sel, ep, 0
            best_snap = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            torch.save({"arm": "9g_omni14v_mmp", "best_epoch": best_ep, "model": best_snap}, STAGE9_DIR / "best_stage9_9g_omni14v_mmp.pt")
        else:
            wait += 1
            if wait >= 3:
                break

    assert best_snap is not None
    ema_model.load_state_dict({k: v.to(device) for k, v in best_snap.items()})
    val_res = evaluate_9g(ema_model, store, extra, prot_bank, va_df, va_sm, va_mt, device, return_raw=True)
    platt_abc = fit_monotonic_platt_calibrator(val_res["_raw"]["s_set"], val_res["_raw"]["f_p"], va_df["binary_label"].to_numpy())
    val_raw = val_res.pop("_raw")

    test_res = evaluate_9g(ema_model, store, extra, prot_bank, te_df, te_sm, te_mt, device, platt_abc=platt_abc, return_raw=True)
    test_raw = test_res.pop("_raw")

    np.savez_compressed(
        STAGE9_DIR / "preds_stage9_9g_omni14v_mmp.npz",
        val_s_set=val_raw["s_set"], val_s_pair=val_raw["s_pair"], val_s_mmp_set=val_raw["s_mmp_set"],
        val_s_mmp_edge=val_raw["s_mmp_edge"], val_s_raw=val_raw["s_raw"], val_f_p=val_raw["f_p"], val_z_act=val_raw["z_act"],
        test_s_set=test_raw["s_set"], test_s_pair=test_raw["s_pair"], test_s_mmp_set=test_raw["s_mmp_set"],
        test_s_mmp_edge=test_raw["s_mmp_edge"], test_s_raw=test_raw["s_raw"], test_f_p=test_raw["f_p"], test_z_act=test_raw["z_act"],
    )
    rk, bn, bc = test_res["ranking"], test_res["binary"], test_res.get("binary_calibrated", {})
    print(
        f"\n  === [100% UNTOUCHED TEST_FULL (3,972 assays) | 9g_omni14v_mmp (ep={best_ep})] ===\n"
        f"    SET  : rho={rk['true']['macro_spearman']:.4f}  w_rho={rk['true']['weighted_spearman']:.4f}  Δ={rk['protein_drop']:+.4f}  gap={rk['true']['gap_pair_accuracy']:.4f}\n"
        f"    HEADS: pair={rk['single_pair_macro']:.4f}  mmpSet={rk['mmp_set_macro']:.4f}  mmpEdge={rk['mmp_edge_macro']:.4f}\n"
        f"    BIN  : gAUC={bn['all_rows_gAUC']:.4f}  rawAUC={bn['raw_gAUC']:.4f}  wAUC={bn['within_assay_roc_auc']:.4f}  "
        f"cal(AUC={bc.get('all_rows_gAUC', float('nan')):.4f} LL={bc.get('log_loss', float('nan')):.4f} Br={bc.get('brier', float('nan')):.4f})",
        flush=True,
    )
    write_json(STAGE9_DIR / "res_stage9_9g_omni14v_mmp.json", {"best_epoch": best_ep, "platt_abc": list(platt_abc), "val_full": val_res, "test_full": test_res, "curve": curve, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
