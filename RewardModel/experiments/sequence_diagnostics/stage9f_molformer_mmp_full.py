"""Stage 9F Full 1.68M Split B: Exact Deterministic Arc-Cosine MoLFormer-XL LoRA-16 + SaProt-650M/ProtT5/ESM2/PharmTwin
+ 7-View Chem FiLM + K=40 Out-of-Scaffold Support + Dual MMP Set-Transformer + Antisymmetric Pairwise MMP EdgeNet + EMA!

The direct 1.1B-SMILES-LM 4-Pillar twin of Stage 9E (SELFormer):
  - Replaces old pointwise `7a_fixed` (which earned 18.4% of the 54-model stack weight despite having NO 2D chemistry,
    NO support bank, and NO Pillar-3 MMP!) with a full 4-Pillar Exact Arc-Cosine MoLFormer-XL architecture!
  - Conditions Target-FiLM, MoLFormer token cross-attention, K=40 support cross-attention, and Dual MMP Set+Edge
    on ALL FOUR protein views (`SaProt-650M + ProtT5-MT + ESM2-150M + strictly train_full-only PharmTwin`)!
  - Strictly Zero-Leakage: 0.0% Bemis-Murcko scaffold overlap across train_full / val_full / test_full;
    early-stopped strictly on `val_full` (3,969 assays); evaluated 100% UNTOUCHED on `test_full` (3,972 assays)!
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

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, setup_offline_env, write_json
from run_stages_1_to_3 import _fixed_swap_ids
from stage_model import (
    anchored_binary_loss,
    evaluate_dual_metrics,
    fit_monotonic_platt_calibrator,
    soft_pairwise_assay_loss,
)
from stage6_full1p68m import FULL_DIR, FlatMolFormerTokenizer
from stage7_fixed_1p68m import ExactMolFormerLoRAEncoder
from stage8_omnireward import (
    InContextSARModule,
    assay_centered_huber_loss,
    ligunity_margin_listwise_loss,
)
from stage8_prep import assert_stage8_gpu_free
from stage8f_pairwise_mmp import PairwiseMMPEdgeNet, pairwise_mmp_edge_loss
from stage9_neural_pairwise_mmp_full import Chem7FiLMTower
from stage9d_deep_mmp_set_fullbits import FastChem7GPUStore, MMPSetTransformer7View

STAGE9_DIR = OUT_ROOT / "stage9_full"


def _load_multi_prot_gpu(device: torch.device) -> torch.Tensor:
    """Load all 4 protein views (SaProt-650M + ProtT5-MT + ESM2-150M + train-only PharmTwin) -> [7873, D_p]."""
    def _l2(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        x = x - x.mean(axis=0, keepdims=True)
        return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)).astype(np.float32)

    parts = [_l2(np.load(STAGE9_DIR / "prot_mean_esm150.npy"))]
    for fn in ("prot_mean_saprot650.npy", "prot_mean_prott5.npy"):
        p = STAGE9_DIR / fn
        if p.exists():
            parts.append(_l2(np.load(p)))
    p_ph = STAGE9_DIR / "prot_pharmtwin_spec.npy"
    if p_ph.exists():
        ph = np.load(p_ph).astype(np.float32)
        ph = ph / np.maximum(np.linalg.norm(ph, axis=1, keepdims=True), 1e-6)
        parts.append(ph)
    mat = np.concatenate(parts, axis=1).astype(np.float32)
    print(f"[Stage9F Prot] Loaded multi-foundation protein bank {mat.shape} ({len(parts)} views)!", flush=True)
    return torch.from_numpy(mat).to(device)


class Stage9FMolFormerMMPModel(nn.Module):
    def __init__(self, prot_dim: int, hid: int = 256, num_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.hid = hid
        self.prot_enc = nn.Sequential(
            nn.Linear(prot_dim, hid * 2), nn.LayerNorm(hid * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid * 2, hid), nn.LayerNorm(hid), nn.GELU(),
        )
        self.chem_tower = Chem7FiLMTower(hid=hid, fp_drop=0.25, dropout=dropout)

        # All-Token Exact Arc-Cosine MoLFormer-XL Target-Cross-Attention!
        self.mf_proj = nn.Sequential(nn.Linear(768, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.mf_attn = nn.Linear(hid, 1)
        self.mf_cross_q = nn.Linear(hid, hid, bias=False)
        self.mf_cross_k = nn.Linear(hid, hid, bias=False)
        self.mf_cross_v = nn.Linear(hid, hid, bias=False)
        self.mf_inter = nn.Sequential(nn.LayerNorm(hid * 3), nn.Dropout(dropout), nn.Linear(hid * 3, 128), nn.GELU(), nn.Linear(128, 1))
        self.mf_scale = nn.Parameter(torch.tensor(0.70))

        self.g_head = nn.Sequential(nn.LayerNorm(hid * 2), nn.Dropout(0.15), nn.Linear(hid * 2, 128), nn.GELU(), nn.Linear(128, 1))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

        self.ret_mol_proj = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU())
        self.in_context = InContextSARModule(hid=hid, num_heads=num_heads, dropout=dropout, sup_drop=0.20)
        self.ret_scale = nn.Parameter(torch.tensor(0.60))

        # Dual Pillar-3 Synergy: 3-Layer 7-View MMP Set-Transformer + Antisymmetric Pairwise MMP EdgeNet
        self.mmp_set = MMPSetTransformer7View(in_dim=hid * 3, hid=hid, num_heads=num_heads, dropout=0.15)
        self.mmp_edge = PairwiseMMPEdgeNet(u_dim=hid * 3, hid=hid, dropout=0.15)
        self.mix_logit = nn.Parameter(torch.tensor(0.0))

        self.prot_drug_hard = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(0.2), nn.Linear(hid, 128), nn.GELU(), nn.Linear(128, 1))
        self.raw_alpha_hard = nn.Parameter(torch.tensor(0.5)); self.bias0_hard = nn.Parameter(torch.tensor(0.5))
        self.prot_drug_soft = nn.Linear(hid, 1)
        self.raw_alpha_soft = nn.Parameter(torch.tensor(0.5)); self.bias0_soft = nn.Parameter(torch.tensor(0.5))
        self.delta_scale = nn.Parameter(torch.tensor(0.6))

    def forward(
        self,
        p_feat: torch.Tensor,
        loc_p: torch.Tensor,
        ch: Dict[str, torch.Tensor],
        m_chem: torch.Tensor,
        mf_toks: torch.Tensor,
        mf_mask: torch.Tensor,
        m_sup_chem: torch.Tensor,
        sup_meta: torch.Tensor,
        group_lengths: Sequence[int],
        detach_bin_anchor: bool = False,
    ) -> Dict[str, Any]:
        p_u = self.prot_enc(p_feat)
        p_ctx = p_u[loc_p]
        f_p_u = self.prot_drug_hard(p_u).squeeze(-1)
        f_p_det_u = self.prot_drug_hard(p_u.detach()).squeeze(-1)
        f_p_soft_u = self.prot_drug_soft(p_u).squeeze(-1)

        # 1A) 7-View Chemistry Target-FiLM
        h_cf, chem_vec = self.chem_tower.score_target_film(m_chem, p_ctx)

        # 1B) All-Token MoLFormer-XL Target-Cross-Attended Interaction
        mf_h = self.mf_proj(mf_toks) * mf_mask.unsqueeze(-1).to(mf_toks.dtype)
        q = self.mf_cross_q(p_ctx)
        k = self.mf_cross_k(mf_h)
        v = self.mf_cross_v(mf_h)
        att_p = torch.softmax((torch.einsum("nd,nld->nl", q, k) / math.sqrt(self.hid)).masked_fill(~mf_mask, -1e9), dim=1)
        mf_pctx = (v * att_p.unsqueeze(-1)).sum(dim=1)
        att_m = torch.softmax(self.mf_attn(mf_h).squeeze(-1).masked_fill(~mf_mask, -1e9), dim=1)
        mf_pool = (mf_h * att_m.unsqueeze(-1)).sum(dim=1)
        h_mf = self.mf_inter(torch.cat([mf_pctx, p_ctx * mf_pctx, (p_ctx - mf_pctx).abs()], dim=-1)).squeeze(-1)

        # 2) Contrastive K=40 Out-of-Scaffold Support Cross-Attention
        meta_use = sup_meta
        if self.training:
            too_close = (sup_meta[:, :, 0] > 0.85) & (torch.rand_like(sup_meta[:, :, 0]) < 0.50)
            if too_close.any():
                meta_use = sup_meta.clone()
                meta_use[:, :, 0] = torch.where(too_close, torch.full_like(meta_use[:, :, 0], -1e3), meta_use[:, :, 0])
        m_q = self.ret_mol_proj(m_chem + 0.5 * mf_pool)
        m_s = self.ret_mol_proj(m_sup_chem)
        h_ret, z_ret_bin, ret_ctx = self.in_context(m_q, p_ctx, m_s, meta_use)

        h_tot = h_cf + self.mf_scale * h_mf + self.ret_scale * h_ret
        g_m = self.g_head(torch.cat([m_chem, mf_pool], dim=-1)).squeeze(-1)
        s_pair = h_tot + F.softplus(self.raw_beta) * g_m

        # 3) Dual Pillar-3 Synergy (7-View MMP Set-Transformer + Antisymmetric Pairwise MMP EdgeNet)
        u_cand = torch.cat([chem_vec, mf_pctx, ret_ctx], dim=-1)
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
        }


def _encode_molformer_chunked(mol_enc: ExactMolFormerLoRAEncoder, mol_toks: FlatMolFormerTokenizer, uniq_m: np.ndarray, device: torch.device, chunk: int = 160):
    n = len(uniq_m)
    lens = mol_toks.seq_lens[uniq_m]
    ord_ = np.argsort(lens)
    inv_ord = np.empty(n, dtype=np.int64); inv_ord[ord_] = np.arange(n)

    toks_l, masks_l = [], []
    max_c = 1
    for s0 in range(0, n, chunk):
        sub_m = uniq_m[ord_[s0 : s0 + chunk]]
        ids, attn, cm = mol_toks.collate(sub_m.tolist(), device)
        t_, m_ = mol_enc(ids, attn, cm)
        toks_l.append(t_); masks_l.append(m_)
        max_c = max(max_c, t_.size(1))
    toks_p = [F.pad(t_, (0, 0, 0, max_c - t_.size(1))) if t_.size(1) < max_c else t_ for t_ in toks_l]
    masks_p = [F.pad(m_, (0, max_c - m_.size(1)), value=False) if m_.size(1) < max_c else m_ for m_ in masks_l]
    inv_t = torch.from_numpy(inv_ord).to(device)
    return torch.cat(toks_p, dim=0)[inv_t], torch.cat(masks_p, dim=0)[inv_t]


@torch.no_grad()
def evaluate_9f(
    mol_enc: ExactMolFormerLoRAEncoder,
    model: Stage9FMolFormerMMPModel,
    store: FastChem7GPUStore,
    prot_bank: torch.Tensor,
    mol_toks: FlatMolFormerTokenizer,
    df: pd.DataFrame,
    sup_mol_arr: np.ndarray,
    sup_meta_arr: np.ndarray,
    device: torch.device,
    *,
    platt_abc: Optional[Tuple[float, float, float]] = None,
    return_raw: bool = False,
) -> Dict[str, Any]:
    mol_enc.eval(); model.eval()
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
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ch_u = store.gather(um_t)
            mc_u = model.chem_tower.encode_mol(ch_u)
            mf_t_u, mf_m_u = _encode_molformer_chunked(mol_enc, mol_toks, um, device, chunk=256)
            ch_b = {k: v[inv_t] for k, v in ch_u.items()}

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

            ot = model(p_feat, lp, ch_b, mc_u[inv_t], mf_t_u[inv_t], mf_m_u[inv_t], ms_t, mt_t, g_lens)
            os_ = model(p_feat, lps, ch_b, mc_u[inv_t], mf_t_u[inv_t], mf_m_u[inv_t], ms_s, mt_s, g_lens)
        s_pair_t[r_ix] = ot["s_pair"].float().cpu().numpy(); s_set_t[r_ix] = ot["s_set"].float().cpu().numpy()
        s_set_s[r_ix] = os_["s_set"].float().cpu().numpy(); s_ms_t[r_ix] = ot["s_mmp_set"].float().cpu().numpy()
        s_me_t[r_ix] = ot["s_mmp_edge"].float().cpu().numpy(); za_t[r_ix] = ot["z_act"].float().cpu().numpy()
        fp_t[r_ix] = ot["f_p"].float().cpu().numpy()

    for g_ix in groups:
        if bg and br + len(g_ix) > 420:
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
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=5)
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
    mols_iso = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet").sort_values("mol_index").reset_index(drop=True)

    store = FastChem7GPUStore(device)
    prot_bank = _load_multi_prot_gpu(device)
    mol_toks = FlatMolFormerTokenizer(mols_iso)
    tr_sm_gpu = torch.from_numpy(np.load(STAGE9_DIR / "s9_tr_sup_mol.npy")).to(device=device)
    tr_mt_gpu = torch.from_numpy(np.load(STAGE9_DIR / "s9_tr_sup_meta.npy")).to(device=device)
    va_sm = np.load(STAGE9_DIR / "s9_va_sup_mol.npy"); va_mt = np.load(STAGE9_DIR / "s9_va_sup_meta.npy")
    te_sm = np.load(STAGE9_DIR / "s9_te_sup_mol.npy"); te_mt = np.load(STAGE9_DIR / "s9_te_sup_meta.npy")

    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig_idx = np.nonzero(elig_m)[0]; tr_bin_idx = np.nonzero(~elig_m)[0]
    assays = []
    for _, g_sub in tr_df.iloc[tr_elig_idx].groupby("group_id", sort=False):
        assays.append({
            "row_indices": g_sub.index.to_numpy(np.int64),
            "prot_index": int(g_sub["prot_index"].iloc[0]),
            "mol_indices": g_sub["mol_index"].to_numpy(np.int64),
            "pchembl": g_sub["pchembl_value"].to_numpy(np.float32),
            "binary": g_sub["binary_label"].to_numpy(np.float32),
        })

    torch.manual_seed(SEED + 966); rng = np.random.default_rng(SEED + 966)
    mol_enc = ExactMolFormerLoRAEncoder(max_content=196, lora_r=16, lora_alpha=32.0, lora_dropout=0.05, chunk_size=160).to(device)
    model = Stage9FMolFormerMMPModel(prot_dim=int(prot_bank.size(1)), hid=256, num_heads=4, dropout=0.20).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)

    mol_p = [p for p in mol_enc.parameters() if p.requires_grad]
    head_p = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": head_p, "lr": 5.5e-4, "weight_decay": 2e-2},
        {"params": mol_p, "lr": 1.2e-4, "weight_decay": 5e-2},
    ])
    steps_per_ep = math.ceil(len(assays) / args.batch_assays)
    tot_steps = steps_per_ep * args.max_epochs
    warm = min(steps_per_ep, 500)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / max(1, warm) if s < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warm) / max(1, tot_steps - warm))))
    )
    all_params = head_p + mol_p

    tr_p_all, tr_m_all = tr_df["prot_index"].to_numpy(np.int64), tr_df["mol_index"].to_numpy(np.int64)
    tr_y_all, tr_b_all = tr_df["pchembl_value"].to_numpy(np.float32), tr_df["binary_label"].to_numpy(np.float32)

    best_val, best_ep, wait, best_snap = -1e9, 0, 0, None
    curve, step_i = [], 0
    print(f"[Stage9F MoLFormer-MMP] Starting Full 1.68M training ({len(assays):,} assays, {steps_per_ep} steps/ep)...", flush=True)

    def _snap():
        return {
            "mol": {k: v.detach().cpu().clone() for k, v in mol_enc.named_parameters() if v.requires_grad},
            "model": {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()},
        }

    for ep in range(1, args.max_epochs + 1):
        ep_t0 = time.time()
        mol_enc.train(); model.train()
        order = rng.permutation(len(assays))

        for s0 in range(0, len(assays), args.batch_assays):
            step_i += 1
            ba = [assays[i] for i in order[s0 : s0 + args.batch_assays]]
            r_l, p_l, m_l, y_l, b_l, g_lens = [], [], [], [], [], []
            for a in ba:
                n = len(a["mol_indices"])
                sel = rng.choice(n, 18, replace=False) if n > 18 else np.arange(n)
                r_l.append(a["row_indices"][sel]); p_l.append(np.full(len(sel), a["prot_index"], np.int64))
                m_l.append(a["mol_indices"][sel]); y_l.append(a["pchembl"][sel]); b_l.append(a["binary"][sel])
                g_lens.append(len(sel))
            bsel = rng.choice(tr_bin_idx, 32, replace=False)
            r_l.append(bsel); p_l.append(tr_p_all[bsel]); m_l.append(tr_m_all[bsel]); y_l.append(tr_y_all[bsel]); b_l.append(tr_b_all[bsel])
            g_lens.extend([1] * 32)

            r_ix = np.concatenate(r_l); p_np = np.concatenate(p_l); m_np = np.concatenate(m_l)
            y_np = np.concatenate(y_l); b_np = np.concatenate(b_l); n_el = len(r_ix) - 32

            uniq_p, inv_p = np.unique(p_np, return_inverse=True)
            loc_p = torch.from_numpy(inv_p).to(device)
            p_feat = prot_bank[torch.from_numpy(uniq_p).to(device)]
            uniq_m, inv_m = np.unique(m_np, return_inverse=True)
            inv_m_t = torch.from_numpy(inv_m).to(device); um_t = torch.from_numpy(uniq_m).to(device)
            yi = torch.from_numpy(y_np).to(device); bi = torch.from_numpy(b_np).to(device)

            r_ix_t = torch.from_numpy(r_ix).to(device)
            sm_t = tr_sm_gpu[r_ix_t]; mt_t = tr_mt_gpu[r_ix_t].float()
            u_sm_t, inv_sm_t = torch.unique(sm_t.reshape(-1), return_inverse=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ch_u = store.gather(um_t)
                mc_u = model.chem_tower.encode_mol(ch_u)
                mf_t_u, mf_m_u = _encode_molformer_chunked(mol_enc, mol_toks, uniq_m, device, chunk=160)
                ch_b = {k: v[inv_m_t] for k, v in ch_u.items()}
                mc = mc_u[inv_m_t]
                with torch.no_grad():
                    ms_t = ema_model.chem_tower.encode_mol(store.gather(u_sm_t.long()))[inv_sm_t].view(len(r_ix), sm_t.size(1), -1)

                out = model(p_feat, loc_p, ch_b, mc, mf_t_u[inv_m_t], mf_m_u[inv_m_t], ms_t, mt_t, g_lens, detach_bin_anchor=True)
                el_gl = g_lens[: len(ba)]
                sp_e, ss_e, sms_e, sme_e, y_e = (
                    out["s_pair"][:n_el].float(), out["s_set"][:n_el].float(),
                    out["s_mmp_set"][:n_el].float(), out["s_mmp_edge"][:n_el].float(), yi[:n_el],
                )
                loss_list = 0.40 * ligunity_margin_listwise_loss(ss_e, y_e, el_gl) + 0.25 * ligunity_margin_listwise_loss(sms_e, y_e, el_gl) + 0.20 * ligunity_margin_listwise_loss(sme_e, y_e, el_gl) + 0.15 * ligunity_margin_listwise_loss(sp_e, y_e, el_gl)
                loss_pair = 0.45 * soft_pairwise_assay_loss(ss_e, y_e, el_gl, noise_temp=0.50) + 0.25 * soft_pairwise_assay_loss(sms_e, y_e, el_gl, noise_temp=0.50) + 0.15 * soft_pairwise_assay_loss(sme_e, y_e, el_gl, noise_temp=0.50) + 0.15 * soft_pairwise_assay_loss(sp_e, y_e, el_gl, noise_temp=0.50)
                loss_ac = assay_centered_huber_loss(ss_e, model.delta_scale.float(), y_e, el_gl)
                loss_mmp = pairwise_mmp_edge_loss(out["p_mats"], yi, temp=0.50)
                loss_b = anchored_binary_loss(out["z_act"].float(), bi, yi, bce_mode="dual_detached", z_soft=out["z_soft"].float(), noise_temp=0.77)

                total_loss = 0.45 * loss_list + 0.55 * loss_pair + 0.45 * loss_mmp + 0.35 * loss_ac + 0.45 * loss_b

            if not torch.isfinite(total_loss):
                opt.zero_grad(set_to_none=True); continue
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step(); sched.step()
            dec = 0.996 if step_i > 300 else 0.96
            with torch.no_grad():
                for em_, m_ in zip(ema_model.parameters(), model.parameters()):
                    em_.data.mul_(dec).add_(m_.data, alpha=1.0 - dec)

        vm = evaluate_9f(mol_enc, ema_model, store, prot_bank, mol_toks, va_df, va_sm, va_mt, device)
        vr, vw = vm["ranking"]["true"]["macro_spearman"], vm["ranking"]["true"]["weighted_spearman"]
        vsp, vms, vme, vd = vm["ranking"]["single_pair_macro"], vm["ranking"]["mmp_set_macro"], vm["ranking"]["mmp_edge_macro"], vm["ranking"]["protein_drop"]
        vg, vwa = vm["binary"]["all_rows_gAUC"], vm["binary"]["within_assay_roc_auc"]
        curve.append({"epoch": ep, "val_macro": vr, "val_weighted": vw, "val_pair": vsp, "val_mmp_set": vms, "val_mmp_edge": vme, "val_drop": vd, "val_gauc": vg, "val_wauc": vwa, "sec": time.time() - ep_t0})
        print(
            f"    [Stage9F_MoLFormer_MMP] ep={ep:2d}/{args.max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"VAL_FULL(3969): set={vr:.4f} w={vw:.4f} | pair={vsp:.4f} mmpSet={vms:.4f} mmpEdge={vme:.4f} Δ={vd:+.4f} gAUC={vg:.4f} wAUC={vwa:.4f}",
            flush=True,
        )
        sel = 0.5 * (vr + vw)
        if sel > best_val + 1e-4:
            best_val, best_ep, wait = sel, ep, 0
            best_snap = _snap()
            torch.save({"arm": "9f_molformer_mmp", "best_epoch": best_ep, "snap": best_snap}, STAGE9_DIR / "best_stage9_9f_molformer_mmp.pt")
        else:
            wait += 1
            if wait >= 3:
                break

    assert best_snap is not None
    for k, v in mol_enc.named_parameters():
        if v.requires_grad: v.data.copy_(best_snap["mol"][k].to(v.device))
    ema_model.load_state_dict({k: v.to(device) for k, v in best_snap["model"].items()})

    val_res = evaluate_9f(mol_enc, ema_model, store, prot_bank, mol_toks, va_df, va_sm, va_mt, device, return_raw=True)
    platt_abc = fit_monotonic_platt_calibrator(val_res["_raw"]["s_set"], val_res["_raw"]["f_p"], va_df["binary_label"].to_numpy())
    val_raw = val_res.pop("_raw")

    test_res = evaluate_9f(mol_enc, ema_model, store, prot_bank, mol_toks, te_df, te_sm, te_mt, device, platt_abc=platt_abc, return_raw=True)
    test_raw = test_res.pop("_raw")

    np.savez_compressed(
        STAGE9_DIR / "preds_stage9_9f_molformer_mmp.npz",
        val_s_set=val_raw["s_set"], val_s_pair=val_raw["s_pair"], val_s_mmp_set=val_raw["s_mmp_set"],
        val_s_mmp_edge=val_raw["s_mmp_edge"], val_f_p=val_raw["f_p"], val_z_act=val_raw["z_act"],
        test_s_set=test_raw["s_set"], test_s_pair=test_raw["s_pair"], test_s_mmp_set=test_raw["s_mmp_set"],
        test_s_mmp_edge=test_raw["s_mmp_edge"], test_f_p=test_raw["f_p"], test_z_act=test_raw["z_act"],
    )
    rk, bn, bc = test_res["ranking"], test_res["binary"], test_res.get("binary_calibrated", {})
    print(
        f"\n  === [100% UNTOUCHED TEST_FULL (3,972 assays) | 9f_molformer_mmp (ep={best_ep})] ===\n"
        f"    SET  : rho={rk['true']['macro_spearman']:.4f}  w_rho={rk['true']['weighted_spearman']:.4f}  Δ={rk['protein_drop']:+.4f}  gap={rk['true']['gap_pair_accuracy']:.4f}\n"
        f"    HEADS: pair={rk['single_pair_macro']:.4f}  mmpSet={rk['mmp_set_macro']:.4f}  mmpEdge={rk['mmp_edge_macro']:.4f}\n"
        f"    BIN  : gAUC={bn['all_rows_gAUC']:.4f}  wAUC={bn['within_assay_roc_auc']:.4f}  cal(AUC={bc.get('all_rows_gAUC', float('nan')):.4f} LL={bc.get('log_loss', float('nan')):.4f} Br={bc.get('brier', float('nan')):.4f})",
        flush=True,
    )
    write_json(STAGE9_DIR / "res_stage9_9f_molformer_mmp.json", {"best_epoch": best_ep, "platt_abc": list(platt_abc), "val_full": val_res, "test_full": test_res, "curve": curve, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
