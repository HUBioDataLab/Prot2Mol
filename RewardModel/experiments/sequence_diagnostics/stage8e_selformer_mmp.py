"""Stage 8 Arm 8e: OmniReward-SELFormer-MMP (ALL 4 Pillars + SELFormer LoRA-12 + Neural MMP Set-Transformer).

Runs on verified-empty GPU 2 in parallel with GPU 3 (8a/8b/8c) and GPU 4 (8d_omni_molformer).
Key breakthroughs beyond 8d:
  1. All-token SELFormer (SELFIES, exact softmax attention, LoRA-12 r=16) for cross-representation
     diversity alongside 2D Atom-Bond Graph + RDKit-210 + FCFP4/6 + ECFP4 + AP/TT/MACCS!
  2. Neural Matched-Molecular-Pair (MMP) Set-Transformer (Upgraded Pillar 3):
       - Explicitly injects group-centered raw RDKit-210 deltas (rdkit_i - mean_group(rdkit)) AND
         target-conditioned pairwise chemical-similarity attention bias (FCFP4 cosine between mols i & j)!
       - Lets close analogs (Tan ~ 0.7-0.9) directly compare ΔLogP, ΔTPSA, ΔPEOE_VSA, ΔHBD/HBA, ΔEState!
  3. Contrastive Retrieval Alignment (Upgraded Pillar 2):
       - Includes In-Context Support-Set Retrieval inside cross-protein InfoNCE (using wrong-target
         support sets as hard negatives!) so protein specificity Δ stays huge!
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from common import MODEL_SNAPSHOTS, OUT_ROOT, SEED, compute_grouped_ranking_metrics, setup_offline_env, write_json
from run_stages_1_to_3 import _build_known_positive_table, _fixed_swap_ids
from stage_model import (
    anchored_binary_loss,
    evaluate_dual_metrics,
    fit_monotonic_platt_calibrator,
    pocket_auxiliary_losses,
    soft_pairwise_assay_loss,
)
from stage4_train import ESM2Layer26Cache, ESM2TopUnfrozen, _inject_lora
from stage5_scale619k import ScaleMoleculeTokenizer
from stage8_omnireward import (
    SCALE_DIR,
    STAGE8_DIR,
    Chem2DFiLMTower,
    InContextSARModule,
    MolGraph2DEncoder,
    Stage8DataStore,
    assay_centered_huber_loss,
    ligunity_margin_listwise_loss,
    xprot_infonce_omni,
)
from stage8_prep import assert_stage8_gpu_free


class SELFormerLoRAAllTokenEncoder(nn.Module):
    """Exact-softmax RoBERTa SELFormer (all non-special SELFIES tokens, LoRA-12 r=16)."""

    def __init__(self, *, max_content: int = 160, lora_r: int = 16, lora_alpha: float = 32.0, lora_dropout: float = 0.05):
        super().__init__()
        from transformers import AutoModel

        self.max_content = max_content
        snap = str(MODEL_SNAPSHOTS["selformer"])
        self.backbone = AutoModel.from_pretrained(snap, add_pooling_layer=False, local_files_only=True)
        for p in self.backbone.parameters():
            p.requires_grad = False
        _inject_lora(self.backbone.encoder.layer, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
        # Unfreeze final layer norm if present
        for n, p in self.backbone.named_parameters():
            if "encoder.layer.11.output.LayerNorm" in n:
                p.requires_grad = True
        n_tr = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in self.backbone.parameters())
        print(f"[SELFormer/LoRA-r{lora_r}] Trainable = {n_tr:,} / {n_tot:,}", flush=True)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, content_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        B, _, D = h.shape
        c_lens = content_mask.sum(dim=1)
        max_c = int(min(self.max_content, max(1, int(c_lens.max().item()))))
        pos_idx = content_mask.cumsum(dim=1) - 1
        keep = content_mask & (pos_idx < max_c)
        b_ix, s_ix = torch.nonzero(keep, as_tuple=True)
        dst_ix = pos_idx[b_ix, s_ix]
        out_toks = torch.zeros((B, max_c, D), device=h.device, dtype=h.dtype)
        out_toks = out_toks.index_put((b_ix, dst_ix), h[b_ix, s_ix])
        out_mask = torch.zeros((B, max_c), device=h.device, dtype=torch.bool)
        out_mask[b_ix, dst_ix] = True
        return out_toks, out_mask


class MMPSetTransformer(nn.Module):
    """Neural Matched-Molecular-Pair (MMP) Set-Transformer (Upgraded Pillar 3!).

    Injects:
      - Group-centered raw RDKit-210 physical deltas (rdkit_i - mean_group(rdkit))
      - Group-centered learned interaction deltas (u_i - mean_group(u))
      - Pairwise FCFP4 similarity attention bias between candidates (i, j) so close analogs
        directly compare subtle R-group physicochemical changes conditioned on target p_ctx!
    """

    def __init__(self, in_dim: int, hid: int = 256, num_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hid // num_heads
        self.rdkit_delta_enc = nn.Sequential(nn.Linear(210, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout))
        # Input per candidate: [u_i, u_delta, rdkit_delta_emb, p_ctx, s_pair, s_z]
        tot_in = in_dim * 2 + 128 + hid + 2
        self.in_proj = nn.Sequential(nn.LayerNorm(tot_in), nn.Linear(tot_in, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))

        # 2 custom pair-biased self-attention layers
        self.qkv1 = nn.Linear(hid, hid * 3, bias=False)
        self.o1 = nn.Linear(hid, hid)
        self.sim_bias1 = nn.Linear(2, num_heads)  # [fcfp_cos_ij, rdkit_cos_ij] -> per-head bias
        self.ln1a = nn.LayerNorm(hid)
        self.ffn1 = nn.Sequential(nn.Linear(hid, hid * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid * 2, hid))
        self.ln1b = nn.LayerNorm(hid)

        self.qkv2 = nn.Linear(hid, hid * 3, bias=False)
        self.o2 = nn.Linear(hid, hid)
        self.sim_bias2 = nn.Linear(2, num_heads)
        self.ln2a = nn.LayerNorm(hid)
        self.ffn2 = nn.Sequential(nn.Linear(hid, hid * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid * 2, hid))
        self.ln2b = nn.LayerNorm(hid)

        self.drop = nn.Dropout(dropout)
        self.out_head = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, 64), nn.GELU(), nn.Linear(64, 1))
        self.set_scale = nn.Parameter(torch.tensor(0.35))

    def _pair_attn(self, x: torch.Tensor, pair_sim: torch.Tensor, msk: torch.Tensor, qkv, out_p, sb_p) -> torch.Tensor:
        B, G, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        q, k, v = qkv(x).view(B, G, 3, H, Dh).unbind(dim=2)
        logits = torch.einsum("bghd,bjhd->bhgj", q, k) / math.sqrt(Dh)
        bias = sb_p(pair_sim).permute(0, 3, 1, 2)  # [B, H, G, G]
        logits = logits + bias
        logits = logits.masked_fill(~msk[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1) * msk[:, None, :, None].to(logits.dtype)
        ctx = torch.einsum("bhgj,bjhd->bghd", attn, v).reshape(B, G, D)
        return self.drop(out_p(ctx))

    def forward(
        self,
        cand_vecs: torch.Tensor,     # [N, D]
        rdkit_raw: torch.Tensor,     # [N, 210]
        fcfp_raw: torch.Tensor,      # [N, 1536]
        p_ctx: torch.Tensor,         # [N, H]
        s_pair: torch.Tensor,        # [N]
        group_lengths: Sequence[int],
    ) -> torch.Tensor:
        G_max = max(group_lengths)
        B_g = len(group_lengths)
        D, H = cand_vecs.size(-1), p_ctx.size(-1)
        dev, dt = cand_vecs.device, cand_vecs.dtype

        u_pad = torch.zeros((B_g, G_max, D), device=dev, dtype=dt)
        r_pad = torch.zeros((B_g, G_max, 210), device=dev, dtype=dt)
        f_pad = torch.zeros((B_g, G_max, fcfp_raw.size(-1)), device=dev, dtype=dt)
        p_pad = torch.zeros((B_g, G_max, H), device=dev, dtype=dt)
        s_pad = torch.zeros((B_g, G_max), device=dev, dtype=dt)
        msk = torch.zeros((B_g, G_max), device=dev, dtype=torch.bool)

        cur = 0
        for gi, gl in enumerate(group_lengths):
            u_pad[gi, :gl] = cand_vecs[cur : cur + gl]
            r_pad[gi, :gl] = rdkit_raw[cur : cur + gl]
            f_pad[gi, :gl] = fcfp_raw[cur : cur + gl]
            p_pad[gi, :gl] = p_ctx[cur : cur + gl]
            s_pad[gi, :gl] = s_pair[cur : cur + gl]
            msk[gi, :gl] = True
            cur += gl

        mf = msk.to(dt)
        cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        u_delta = (u_pad - (u_pad * mf.unsqueeze(-1)).sum(dim=1, keepdim=True) / cnt.unsqueeze(-1)) * mf.unsqueeze(-1)
        r_delta = (r_pad - (r_pad * mf.unsqueeze(-1)).sum(dim=1, keepdim=True) / cnt.unsqueeze(-1)) * mf.unsqueeze(-1)
        r_delta_emb = self.rdkit_delta_enc(r_delta)

        s_mean = (s_pad * mf).sum(dim=1, keepdim=True) / cnt
        s_var = (((s_pad - s_mean) * mf) ** 2).sum(dim=1, keepdim=True) / cnt
        s_z = ((s_pad - s_mean) / torch.sqrt(s_var + 1e-4)) * mf

        # Pairwise scaffold-hopping similarities [B_g, G, G, 2]
        fn = F.normalize(f_pad.float(), dim=-1, eps=1e-6)
        rn = F.normalize(r_pad.float(), dim=-1, eps=1e-6)
        sim_f = torch.einsum("bgd,bjd->bgj", fn, fn).to(dt)
        sim_r = torch.einsum("bgd,bjd->bgj", rn, rn).to(dt)
        pair_sim = torch.stack([sim_f, sim_r], dim=-1)

        x = self.in_proj(torch.cat([u_pad, u_delta, r_delta_emb, p_pad, s_pad.unsqueeze(-1), s_z.unsqueeze(-1)], dim=-1))
        x = x + self._pair_attn(self.ln1a(x), pair_sim, msk, self.qkv1, self.o1, self.sim_bias1)
        x = x + self.drop(self.ffn1(self.ln1b(x)))
        x = x + self._pair_attn(self.ln2a(x), pair_sim, msk, self.qkv2, self.o2, self.sim_bias2)
        x = x + self.drop(self.ffn2(self.ln2b(x)))

        delta_s = self.out_head(x).squeeze(-1) * mf
        delta_s = (delta_s - (delta_s.sum(dim=1, keepdim=True) / cnt)) * mf
        flat_delta = torch.cat([delta_s[gi, :gl] for gi, gl in enumerate(group_lengths)], dim=0)
        return s_pair + self.set_scale * flat_delta


class OmniRewardSELFormerMMP(nn.Module):
    def __init__(self, hid: int = 256, num_heads: int = 4, top_k: int = 128, dropout: float = 0.20):
        super().__init__()
        self.hid = hid
        self.num_heads = num_heads
        self.head_dim = hid // num_heads
        self.top_k = top_k

        # Protein Pocket Head
        self.pocket_trunk = nn.Sequential(nn.Linear(640, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout))
        self.site_head = nn.Linear(128, 1)
        self.cons_head = nn.Linear(128, 1)
        self.gate_head = nn.Linear(128, 1)
        self.prot_proj = nn.Sequential(nn.Linear(640, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.p_ctx_proj = nn.Sequential(nn.Linear(hid * 2, hid), nn.LayerNorm(hid), nn.GELU())

        # Pillar 1A: 2D Atom-Bond Graph + Pocket BAN & MaxSim
        self.graph_enc = MolGraph2DEncoder(hid=hid, num_layers=4, dropout=0.15)
        self.ban_q = nn.Linear(hid, hid, bias=False)
        self.ban_k = nn.Linear(hid, hid, bias=False)
        self.ban_u = nn.Linear(hid, hid, bias=False)
        self.ban_v = nn.Linear(hid, hid, bias=False)
        self.ban_head = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(dropout), nn.Linear(hid, 64), nn.GELU(), nn.Linear(64, 1))
        self.ms_p = nn.Linear(hid, 128, bias=False)
        self.ms_m = nn.Linear(hid, 128, bias=False)
        self.ms_w = nn.Linear(hid, 1)
        self.ms_scale = nn.Parameter(torch.tensor(1.0))

        # Pillar 1B: 2D Chemistry + Target-FiLM
        self.chem_tower = Chem2DFiLMTower(hid=hid, fp_drop=0.25, dropout=dropout)

        # Pillar 1C: All-Token SELFormer (SELFIES!) Interaction Branch
        self.sf_proj = nn.Sequential(nn.Linear(768, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.sf_attn = nn.Linear(hid, 1)
        self.sf_inter = nn.Sequential(nn.LayerNorm(hid * 2), nn.Dropout(dropout), nn.Linear(hid * 2, 64), nn.GELU(), nn.Linear(64, 1))
        self.sf_scale = nn.Parameter(torch.tensor(0.6))

        # Factorized molecule-only g(m)
        self.g_head = nn.Sequential(nn.LayerNorm(hid * 3), nn.Dropout(0.15), nn.Linear(hid * 3, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

        # Pillar 2: Zero-Leakage In-Context Support-Set Cross-Attention
        self.ret_mol_proj = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU())
        self.in_context = InContextSARModule(hid=hid, num_heads=num_heads, dropout=dropout, sup_drop=0.20)
        self.ret_scale = nn.Parameter(torch.tensor(0.5))

        # Pillar 3: Neural MMP Set-Transformer
        self.mmp_set = MMPSetTransformer(in_dim=hid * 4, hid=hid, num_heads=num_heads, dropout=0.15)

        # Pillar 4: Dual Rank-Locked Binary Heads + Delta Scale
        self.prot_drug_hard = nn.Sequential(nn.LayerNorm(hid * 2), nn.Dropout(0.2), nn.Linear(hid * 2, 128), nn.GELU(), nn.Linear(128, 1))
        self.raw_alpha_hard = nn.Parameter(torch.tensor(0.5))
        self.bias0_hard = nn.Parameter(torch.tensor(0.5))
        self.prot_drug_soft = nn.Linear(hid * 2, 1)
        self.raw_alpha_soft = nn.Parameter(torch.tensor(0.5))
        self.bias0_soft = nn.Parameter(torch.tensor(0.5))
        self.delta_scale = nn.Parameter(torch.tensor(0.6))

    def encode_proteins(self, p_raw: torch.Tensor, p_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        trunk = self.pocket_trunk(p_raw)
        z_site = self.site_head(trunk).squeeze(-1)
        c_hat = torch.sigmoid(self.cons_head(trunk).squeeze(-1))
        z_gate_raw = self.gate_head(trunk).squeeze(-1)
        z_gate = z_gate_raw + 1.0 * torch.tanh(z_site.detach() / 3.0) + 0.5 * (2.0 * c_hat.detach() - 1.0)
        w = torch.sigmoid(z_gate)

        U, L, _ = p_raw.shape
        K = min(self.top_k, L)
        _, top_idx = torch.topk(z_gate.masked_fill(~p_mask, -1e9), k=K, dim=1, sorted=True)
        p_full = self.prot_proj(p_raw)
        p_sel = torch.gather(p_full, 1, top_idx.unsqueeze(-1).expand(-1, -1, self.hid))
        w_sel = torch.gather(w, 1, top_idx)
        m_sel = torch.gather(p_mask, 1, top_idx)
        p_pocket = p_sel * (0.5 + 0.5 * w_sel).unsqueeze(-1) * m_sel.unsqueeze(-1).to(p_sel.dtype)

        wn = w_sel * m_sel.to(w_sel.dtype)
        wn = wn / wn.sum(dim=1, keepdim=True).clamp_min(1e-6)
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
        B, K, D = p_pocket.shape
        La, H, Dh = a_hid.size(1), self.num_heads, self.head_dim
        q, k = self.ban_q(p_pocket).view(B, K, H, Dh), self.ban_k(a_hid).view(B, La, H, Dh)
        u, v = self.ban_u(p_pocket).view(B, K, H, Dh), self.ban_v(a_hid).view(B, La, H, Dh)
        logits = torch.einsum("bkhd,blhd->bhkl", q, k) / math.sqrt(Dh)
        v2d = p_mask[:, None, :, None] & a_mask[:, None, None, :]
        logits = logits.masked_fill(~v2d, -1e9)
        attn = torch.softmax(logits.reshape(B, H, K * La), dim=-1).view(B, H, K, La) * v2d.to(logits.dtype)
        av = torch.einsum("bhkl,blhd->bhkd", attn, v)
        h_val = self.ban_head((u.permute(0, 2, 1, 3) * av).sum(dim=2).reshape(B, D)).squeeze(-1)
        mp, mm = F.normalize(self.ms_p(p_pocket), dim=-1, eps=1e-6), F.normalize(self.ms_m(a_hid), dim=-1, eps=1e-6)
        sim = torch.einsum("bkd,bld->bkl", mp, mm)
        lw = torch.log(w_sel.clamp_min(1e-4)).masked_fill(~p_mask, -1e9)
        lw = lw - torch.logsumexp(lw, dim=1, keepdim=True)
        tok_e = 0.2 * torch.logsumexp((sim / 0.2) + lw[:, :, None], dim=1)
        mw = torch.softmax(self.ms_w(a_hid).squeeze(-1).masked_fill(~a_mask, -1e9), dim=1)
        return h_val + self.ms_scale * (mw * tok_e).sum(dim=1)

    def score_pairs(
        self,
        p_enc: Dict[str, torch.Tensor],
        loc_p: torch.Tensor,
        a_hid: torch.Tensor,
        a_mask: torch.Tensor,
        m_graph: torch.Tensor,
        m_chem: torch.Tensor,
        sf_toks: torch.Tensor,
        sf_mask: torch.Tensor,
        rdkit_raw: torch.Tensor,
        fcfp_raw: torch.Tensor,
        m_sup_chem: torch.Tensor,
        sup_meta: torch.Tensor,
        group_lengths: Sequence[int],
        *,
        detach_bin_anchor: bool = False,
    ) -> Dict[str, torch.Tensor]:
        p_ctx = p_enc["p_ctx"][loc_p]
        h_ap = self.score_pocket_atoms(p_enc["p_pocket"][loc_p], p_enc["w_sel"][loc_p], p_enc["m_sel"][loc_p], a_hid, a_mask)
        h_cf, cf_vec = self.chem_tower.score_target_film(m_chem, p_ctx)

        sf_h = self.sf_proj(sf_toks) * sf_mask.unsqueeze(-1).to(sf_toks.dtype)
        sf_w = torch.softmax(self.sf_attn(sf_h).squeeze(-1).masked_fill(~sf_mask, -1e9), dim=1)
        sf_pool = (sf_h * sf_w.unsqueeze(-1)).sum(dim=1)
        h_sf = self.sf_inter(torch.cat([p_ctx * sf_pool, (p_ctx - sf_pool).abs()], dim=-1)).squeeze(-1)

        m_q_ret = self.ret_mol_proj(m_chem + m_graph + 0.5 * sf_pool)
        m_s_ret = self.ret_mol_proj(m_sup_chem)
        h_ret, z_ret_bin, ret_ctx = self.in_context(m_q_ret, p_ctx, m_s_ret, sup_meta)

        h_total = h_ap + h_cf + self.sf_scale * h_sf + self.ret_scale * h_ret
        g_m = self.g_head(torch.cat([m_graph, m_chem, sf_pool], dim=-1)).squeeze(-1)
        s_pair = h_total + F.softplus(self.raw_beta) * g_m

        cand_vecs = torch.cat([cf_vec, m_graph, sf_pool, ret_ctx], dim=-1)
        s_set = self.mmp_set(cand_vecs, rdkit_raw, fcfp_raw, p_ctx, s_pair, group_lengths)

        ah = F.softplus(self.raw_alpha_hard) + 0.1
        as_ = F.softplus(self.raw_alpha_soft) + 0.1
        sr_det = s_set.detach() if detach_bin_anchor else s_set
        f_hard = (p_enc["f_p_detached"][loc_p] if detach_bin_anchor else p_enc["f_p"][loc_p]) + 0.25 * (
            z_ret_bin.detach() if detach_bin_anchor else z_ret_bin
        )
        z_act = ah * sr_det + f_hard + self.bias0_hard
        z_soft = as_ * s_set + p_enc["f_p_soft"][loc_p] + 0.25 * z_ret_bin + self.bias0_soft
        return {
            "s_pair": s_pair, "s_set": s_set, "h": h_total, "g": g_m,
            "z_act": z_act, "z_soft": z_soft, "f_p": p_enc["f_p"][loc_p] + 0.25 * z_ret_bin,
        }


@torch.no_grad()
def evaluate_8e(
    prot_enc: ESM2TopUnfrozen,
    mol_enc: SELFormerLoRAAllTokenEncoder,
    model: OmniRewardSELFormerMMP,
    esm_cache: ESM2Layer26Cache,
    store: Stage8DataStore,
    mol_toks: ScaleMoleculeTokenizer,
    df: pd.DataFrame,
    sup_mol_arr: np.ndarray,
    sup_meta_arr: np.ndarray,
    device: torch.device,
    *,
    platt_abc: Optional[Tuple[float, float, float]] = None,
    return_raw: bool = False,
) -> Dict[str, Any]:
    prot_enc.eval(); mol_enc.eval(); model.eval()
    uniq_p = sorted(df["prot_index"].unique().tolist())
    p_to_loc = {pid: i for i, pid in enumerate(uniq_p)}
    U_p, K, H = len(uniq_p), model.top_k, model.hid
    p_pocket_all = torch.zeros((U_p, K, H), dtype=torch.bfloat16, device=device)
    w_sel_all = torch.zeros((U_p, K), dtype=torch.bfloat16, device=device)
    m_sel_all = torch.zeros((U_p, K), dtype=torch.bool, device=device)
    p_ctx_all = torch.zeros((U_p, H), dtype=torch.bfloat16, device=device)
    f_p_all = torch.zeros(U_p, dtype=torch.float32, device=device)
    f_p_soft_all = torch.zeros(U_p, dtype=torch.float32, device=device)

    for ps in range(0, U_p, 32):
        pe_ = min(ps + 32, U_p)
        c_pids = uniq_p[ps:pe_]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p_raw, _ = prot_enc(esm_cache, c_pids)
            p_msk, _, _, _, _ = esm_cache.gather_aux_targets(c_pids)
            pe = model.encode_proteins(p_raw, p_msk)
        kc = pe["p_pocket"].size(1)
        p_pocket_all[ps:pe_, :kc] = pe["p_pocket"].to(torch.bfloat16)
        w_sel_all[ps:pe_, :kc] = pe["w_sel"].to(torch.bfloat16)
        m_sel_all[ps:pe_, :kc] = pe["m_sel"]
        p_ctx_all[ps:pe_] = pe["p_ctx"].to(torch.bfloat16)
        f_p_all[ps:pe_] = pe["f_p"].float()
        f_p_soft_all[ps:pe_] = pe["f_p_soft"].float()

    p_enc = {"p_pocket": p_pocket_all, "w_sel": w_sel_all, "m_sel": m_sel_all, "p_ctx": p_ctx_all, "f_p": f_p_all, "f_p_detached": f_p_all, "f_p_soft": f_p_soft_all}
    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    p_swap = _fixed_swap_ids(p_idx)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    n = len(df)
    rows_by_p = {int(p): np.nonzero(p_idx == p)[0] for p in uniq_p}

    s_pair_t, s_pair_s, s_set_t, s_set_s, za_t, fp_t, h_t, h_s, g_t = [np.empty(n, dtype=np.float32) for _ in range(9)]
    groups = [idx for idx in pd.Series(df["group_id"].to_numpy()).groupby(df["group_id"].to_numpy(), sort=False).indices.values()]
    batch_g, batch_rows = [], 0

    def _run_b(g_list: List[np.ndarray]) -> None:
        r_ix = np.concatenate(g_list)
        g_lens = [len(x) for x in g_list]
        lp = torch.tensor([p_to_loc[int(x)] for x in p_idx[r_ix]], dtype=torch.long, device=device)
        lps = torch.tensor([p_to_loc[int(x)] for x in p_swap[r_ix]], dtype=torch.long, device=device)
        m_b = m_idx[r_ix]
        uniq_m, inv_m = np.unique(m_b, return_inverse=True)
        inv_m_t = torch.from_numpy(inv_m).to(device)
        um_t = torch.from_numpy(uniq_m).to(device)
        nx, nb, np_, es, ed, ea, max_a = store.collate_graphs(uniq_m)
        ids, attn, cm = mol_toks.collate(uniq_m.tolist(), device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            a_hid_u, a_msk_u, m_graph_u = model.graph_enc(nx, nb, np_, es, ed, ea, len(uniq_m), max_a)
            chem_u = store.gather_chem2d(um_t)
            m_chem_u = model.chem_tower.encode_mol(chem_u)
            sf_t_u, sf_m_u = mol_enc(ids, attn, cm)

            sm_b = sup_mol_arr[r_ix]
            meta_t = torch.from_numpy(sup_meta_arr[r_ix]).to(device).float()
            u_sm, inv_sm = np.unique(sm_b.reshape(-1), return_inverse=True)
            m_sup_t = model.chem_tower.encode_mol(store.gather_chem2d(torch.from_numpy(u_sm.astype(np.int64)).to(device)))[
                torch.from_numpy(inv_sm).to(device)
            ].view(len(r_ix), sm_b.shape[1], -1)

            sw_rows = np.array([rows_by_p[int(ps)][0] for ps in p_swap[r_ix]], dtype=np.int64)
            sm_s = sup_mol_arr[sw_rows]
            meta_s = torch.from_numpy(sup_meta_arr[sw_rows]).to(device).float()
            u_sms, inv_sms = np.unique(sm_s.reshape(-1), return_inverse=True)
            m_sup_s = model.chem_tower.encode_mol(store.gather_chem2d(torch.from_numpy(u_sms.astype(np.int64)).to(device)))[
                torch.from_numpy(inv_sms).to(device)
            ].view(len(r_ix), sm_s.shape[1], -1)

            rd_b, fc_b = chem_u["rdkit"][inv_m_t], chem_u["fcfp"][inv_m_t]
            ot = model.score_pairs(p_enc, lp, a_hid_u[inv_m_t], a_msk_u[inv_m_t], m_graph_u[inv_m_t], m_chem_u[inv_m_t],
                                   sf_t_u[inv_m_t], sf_m_u[inv_m_t], rd_b, fc_b, m_sup_t, meta_t, g_lens)
            os_ = model.score_pairs(p_enc, lps, a_hid_u[inv_m_t], a_msk_u[inv_m_t], m_graph_u[inv_m_t], m_chem_u[inv_m_t],
                                    sf_t_u[inv_m_t], sf_m_u[inv_m_t], rd_b, fc_b, m_sup_s, meta_s, g_lens)
        s_pair_t[r_ix] = ot["s_pair"].float().cpu().numpy()
        s_pair_s[r_ix] = os_["s_pair"].float().cpu().numpy()
        s_set_t[r_ix] = ot["s_set"].float().cpu().numpy()
        s_set_s[r_ix] = os_["s_set"].float().cpu().numpy()
        za_t[r_ix] = ot["z_act"].float().cpu().numpy()
        fp_t[r_ix] = ot["f_p"].float().cpu().numpy()
        h_t[r_ix] = ot["h"].float().cpu().numpy()
        h_s[r_ix] = os_["h"].float().cpu().numpy()
        g_t[r_ix] = ot["g"].float().cpu().numpy()

    for g_ix in groups:
        if batch_g and batch_rows + len(g_ix) > 384:
            _run_b(batch_g)
            batch_g, batch_rows = [], 0
        batch_g.append(g_ix)
        batch_rows += len(g_ix)
    if batch_g:
        _run_b(batch_g)

    m_set = evaluate_dual_metrics(df, s_set_t, s_set_s, za_t, h_only_true=h_t, h_only_swap=h_s)
    m_pair = compute_grouped_ranking_metrics(df["group_id"].to_numpy(), df["pchembl_value"].to_numpy(dtype=np.float32), s_pair_t)
    m_pair_s = compute_grouped_ranking_metrics(df["group_id"].to_numpy(), df["pchembl_value"].to_numpy(dtype=np.float32), s_pair_s)
    m_set["ranking"]["single_pair_macro"] = m_pair["macro_spearman"]
    m_set["ranking"]["single_pair_weighted"] = m_pair["weighted_spearman"]
    m_set["ranking"]["single_pair_drop"] = m_pair["macro_spearman"] - m_pair_s["macro_spearman"]
    if platt_abc is not None:
        a, c, b = platt_abc
        z_cal = (a * s_set_t + c * fp_t + b).astype(np.float32)
        m_set["binary_calibrated"] = dict(evaluate_dual_metrics(df, s_set_t, s_set_s, z_cal)["binary"])
        m_set["binary_calibrated"]["platt_abc"] = [a, c, b]
    if return_raw:
        m_set["_raw"] = {"s_set": s_set_t, "s_pair": s_pair_t, "f_p": fp_t, "z_act": za_t, "h": h_t, "g": g_t}
    return m_set


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=12)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    device = torch.device("cuda:0")
    t0 = time.time()
    torch.manual_seed(SEED + 8)
    rng = np.random.default_rng(SEED + 8)

    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")
    va_df = pd.read_parquet(SCALE_DIR / "val_619k.parquet")
    mols_df = pd.read_parquet(SCALE_DIR / "molecules_619k.parquet")
    assert (tr_df.index.to_numpy() == np.arange(len(tr_df))).all()

    esm_cache = ESM2Layer26Cache(device, split_layer=26)
    store = Stage8DataStore(device)
    mol_toks = ScaleMoleculeTokenizer(mols_df, "selformer")

    in_tr_m = (~tr_df["is_inner_val"]).to_numpy(dtype=bool)
    in_va_m = tr_df["is_inner_val"].to_numpy(dtype=bool)
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig_idx = np.nonzero(in_tr_m & elig_m)[0]
    tr_binonly_idx = np.nonzero(in_tr_m & (~elig_m))[0]
    in_va_idx = np.nonzero(in_va_m)[0]
    in_va_elig_idx = np.nonzero(in_va_m & elig_m)[0]

    assays = []
    for gid, g_sub in tr_df.iloc[tr_elig_idx].groupby("group_id", sort=False):
        assays.append({
            "row_indices": g_sub.index.to_numpy(dtype=np.int64),
            "prot_index": int(g_sub["prot_index"].iloc[0]),
            "mol_indices": g_sub["mol_index"].to_numpy(dtype=np.int64),
            "pchembl": g_sub["pchembl_value"].to_numpy(dtype=np.float32),
            "binary": g_sub["binary_label"].to_numpy(dtype=np.float32),
        })
    known_pos = _build_known_positive_table(tr_df.iloc[np.nonzero(in_tr_m)[0]])

    in_va_df = tr_df.iloc[in_va_idx].reset_index(drop=True)
    in_va_elig_df = tr_df.iloc[in_va_elig_idx].reset_index(drop=True)

    prot_enc = esm_cache.make_top_module()
    mol_enc = SELFormerLoRAAllTokenEncoder(max_content=160, lora_r=16, lora_alpha=32.0).to(device)
    model = OmniRewardSELFormerMMP(hid=256, num_heads=4, top_k=128, dropout=0.20).to(device)

    head_params = [p for p in model.parameters() if p.requires_grad]
    prot_params = [p for p in prot_enc.parameters() if p.requires_grad]
    mol_params = [p for p in mol_enc.parameters() if p.requires_grad]
    all_params = head_params + prot_params + mol_params
    opt = torch.optim.AdamW([
        {"params": head_params, "lr": 6e-4, "weight_decay": 2e-2},
        {"params": prot_params, "lr": 4e-5, "weight_decay": 5e-2},
        {"params": mol_params, "lr": 8e-5, "weight_decay": 5e-2},
    ])

    batch_assays, max_mols = 32, 20
    n_assays = len(assays)
    steps_per_ep = math.ceil(n_assays / batch_assays)
    total_steps = steps_per_ep * args.max_epochs
    warmup = min(steps_per_ep, 400)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / max(1, warmup) if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))
    )

    def _snap():
        s = {}
        for pfx, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", model)):
            for k, v in mod.named_parameters():
                if v.requires_grad:
                    s[f"{pfx}.{k}"] = v.detach().cpu().clone()
        return s

    def _load(s):
        for pfx, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", model)):
            for k, v in mod.named_parameters():
                if v.requires_grad:
                    v.data.copy_(s[f"{pfx}.{k}"].to(v.device))

    bin_prots = tr_df["prot_index"].to_numpy(dtype=np.int64)
    bin_mols = tr_df["mol_index"].to_numpy(dtype=np.int64)
    bin_y = tr_df["pchembl_value"].to_numpy(dtype=np.float32)
    bin_b = tr_df["binary_label"].to_numpy(dtype=np.float32)

    best_iv, best_ep, best_snap, wait = -999.0, 0, None, 0
    curve = []
    for ep in range(1, args.max_epochs + 1):
        prot_enc.train(); mol_enc.train(); model.train()
        order = rng.permutation(n_assays)
        ep_t0 = time.time()
        for start in range(0, n_assays, batch_assays):
            batch = [assays[i] for i in order[start : start + batch_assays]]
            b_sel = rng.choice(tr_binonly_idx, size=32, replace=False)
            uniq_p = sorted({a["prot_index"] for a in batch} | {int(bin_prots[r]) for r in b_sel})
            p_to_loc = {pid: i for i, pid in enumerate(uniq_p)}

            rix_l, lp_l, m_l, y_l, b_l, lens, own_l = [], [], [], [], [], [], []
            for ai, a in enumerate(batch):
                k = len(a["mol_indices"])
                sel = np.arange(k) if k <= max_mols else rng.choice(k, size=max_mols, replace=False)
                rix_l.append(a["row_indices"][sel])
                lp_l.append(np.full(len(sel), p_to_loc[a["prot_index"]], dtype=np.int64))
                m_l.append(a["mol_indices"][sel])
                y_l.append(a["pchembl"][sel])
                b_l.append(a["binary"][sel])
                lens.append(len(sel))
                own_l.append(np.full(len(sel), ai, dtype=np.int64))
            rix_l.append(b_sel)
            lp_l.append(np.array([p_to_loc[int(bin_prots[r])] for r in b_sel], dtype=np.int64))
            m_l.append(bin_mols[b_sel]); y_l.append(bin_y[b_sel]); b_l.append(bin_b[b_sel])
            lens.extend([1] * len(b_sel)); own_l.append(np.full(len(b_sel), -1, dtype=np.int64))

            row_ix_np = np.concatenate(rix_l)
            loc_p = torch.from_numpy(np.concatenate(lp_l)).to(device)
            mol_ids_np = np.concatenate(m_l)
            y_np = np.concatenate(y_l)
            yi = torch.from_numpy(y_np).to(device)
            bi = torch.from_numpy(np.concatenate(b_l)).to(device)
            owner_np = np.concatenate(own_l)

            uniq_m, inv_m = np.unique(mol_ids_np, return_inverse=True)
            inv_m_t = torch.from_numpy(inv_m).to(device)
            um_t = torch.from_numpy(uniq_m).to(device)
            nx, nb, np_, es, ed, ea, max_a = store.collate_graphs(uniq_m)
            ids, attn, cm = mol_toks.collate(uniq_m.tolist(), device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_msk, p_site, p_hs, p_msa, p_hm = esm_cache.gather_aux_targets(uniq_p)
                p_raw, _ = prot_enc(esm_cache, uniq_p)
                p_enc = model.encode_proteins(p_raw, p_msk)
                loss_site, loss_cons = pocket_auxiliary_losses(p_enc, p_msk, p_site, p_hs, p_msa[:, :, 0], p_hm)

                a_hid_u, a_msk_u, m_graph_u = model.graph_enc(nx, nb, np_, es, ed, ea, len(uniq_m), max_a)
                chem_u = store.gather_chem2d(um_t)
                m_chem_u = model.chem_tower.encode_mol(chem_u)
                sf_t_u, sf_m_u = mol_enc(ids, attn, cm)

                sm_b = store.tr_sup_mol[row_ix_np]
                meta_t = torch.from_numpy(store.tr_sup_meta[row_ix_np]).to(device).float()
                u_sm, inv_sm = np.unique(sm_b.reshape(-1), return_inverse=True)
                m_sup_t = model.chem_tower.encode_mol(store.gather_chem2d(torch.from_numpy(u_sm.astype(np.int64)).to(device)))[
                    torch.from_numpy(inv_sm).to(device)
                ].view(len(row_ix_np), sm_b.shape[1], -1)

                a_hid_b, a_msk_b, m_chem_b = a_hid_u[inv_m_t], a_msk_u[inv_m_t], m_chem_u[inv_m_t]
                out = model.score_pairs(
                    p_enc, loc_p, a_hid_b, a_msk_b, m_graph_u[inv_m_t], m_chem_b,
                    sf_t_u[inv_m_t], sf_m_u[inv_m_t], chem_u["rdkit"][inv_m_t], chem_u["fcfp"][inv_m_t],
                    m_sup_t, meta_t, lens, detach_bin_anchor=True,
                )

                sp, ss = out["s_pair"].float(), out["s_set"].float()
                lr_pair = 0.5 * soft_pairwise_assay_loss(sp, yi, lens, noise_temp=0.50) + 0.5 * ligunity_margin_listwise_loss(sp, yi, lens)
                lr_set = 0.5 * soft_pairwise_assay_loss(ss, yi, lens, noise_temp=0.50) + 0.5 * ligunity_margin_listwise_loss(ss, yi, lens)
                loss_rank = 0.35 * lr_pair + 0.65 * lr_set
                loss_delta = assay_centered_huber_loss(ss, model.delta_scale.float(), yi, lens)
                loss_bin = anchored_binary_loss(out["z_act"].float(), bi, yi, bce_mode="dual_detached", z_soft=out["z_soft"].float(), noise_temp=0.77)
                loss_xprot = xprot_infonce_omni(model, p_enc, a_hid_b, a_msk_b, m_chem_b, uniq_p, loc_p, mol_ids_np, y_np, owner_np, known_pos, rng, device, temp=0.6, max_anchors=32)
                total_loss = loss_rank + 0.35 * loss_delta + 0.50 * loss_bin + 0.08 * loss_xprot + 0.25 * loss_site + 0.40 * loss_cons

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()

        iv_m = evaluate_8e(prot_enc, mol_enc, model, esm_cache, store, mol_toks, in_va_elig_df, store.tr_sup_mol[in_va_elig_idx], store.tr_sup_meta[in_va_elig_idx], device)
        vr, vw, vsp, vd = iv_m["ranking"]["true"]["macro_spearman"], iv_m["ranking"]["true"]["weighted_spearman"], iv_m["ranking"]["single_pair_macro"], iv_m["ranking"]["protein_drop"]
        vg, vwa = iv_m["binary"]["global_roc_auc"], iv_m["binary"]["within_assay_roc_auc"]
        curve.append({"epoch": ep, "in_va_macro": vr, "in_va_weighted": vw, "in_va_pair": vsp, "in_va_drop": vd, "in_va_gauc": vg, "in_va_wauc": vwa, "sec": time.time() - ep_t0})
        print(
            f"    [8e_selformer_mmp] ep={ep:2d}/{args.max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"IN_VA(0%scaf): set_rho={vr:.4f} w_rho={vw:.4f} pair_rho={vsp:.4f} Δ={vd:+.4f} gAUC={vg:.4f} wAUC={vwa:.4f}",
            flush=True,
        )
        sel = 0.5 * (vr + vw)
        if sel > best_iv + 1e-4:
            best_iv, best_ep, wait = sel, ep, 0
            best_snap = _snap()
        else:
            wait += 1
            if wait >= 4:
                break

    assert best_snap is not None
    _load(best_snap)
    iv_full = evaluate_8e(prot_enc, mol_enc, model, esm_cache, store, mol_toks, in_va_df, store.tr_sup_mol[in_va_idx], store.tr_sup_meta[in_va_idx], device, return_raw=True)
    platt_abc = fit_monotonic_platt_calibrator(iv_full["_raw"]["s_set"], iv_full["_raw"]["f_p"], in_va_df["binary_label"].to_numpy())
    iv_raw = iv_full.pop("_raw")

    val_res = evaluate_8e(prot_enc, mol_enc, model, esm_cache, store, mol_toks, va_df, store.va_sup_mol, store.va_sup_meta, device, platt_abc=platt_abc, return_raw=True)
    val_raw = val_res.pop("_raw")

    np.savez_compressed(
        STAGE8_DIR / "preds_8e_selformer_mmp.npz",
        in_va_s_set=iv_raw["s_set"], in_va_s_pair=iv_raw["s_pair"], in_va_f_p=iv_raw["f_p"], in_va_z_act=iv_raw["z_act"],
        val_s_set=val_raw["s_set"], val_s_pair=val_raw["s_pair"], val_f_p=val_raw["f_p"], val_z_act=val_raw["z_act"],
        val_h=val_raw["h"], val_g=val_raw["g"],
    )
    torch.save({"arm": "8e_selformer_mmp", "best_epoch": best_ep, "platt_abc": list(platt_abc), "trainable_state": best_snap}, STAGE8_DIR / "best_8e_selformer_mmp.pt")

    rk, bn, bc = val_res["ranking"], val_res["binary"], val_res.get("binary_calibrated", {})
    print(
        f"\n  === [UNTOUCHED VAL_SUB_1084 | 8e_selformer_mmp (ep={best_ep})] ===\n"
        f"    SET  : rho={rk['true']['macro_spearman']:.4f}  w_rho={rk['true']['weighted_spearman']:.4f}  swap={rk['swapped']['macro_spearman']:.4f}  Δ={rk['protein_drop']:+.4f}  gap={rk['true']['gap_pair_accuracy']:.4f}\n"
        f"    PAIR : rho={rk['single_pair_macro']:.4f}  w_rho={rk['single_pair_weighted']:.4f}  Δ_pair={rk['single_pair_drop']:+.4f}\n"
        f"    BIN  : gAUC={bn['global_roc_auc']:.4f}  wAUC={bn['within_assay_roc_auc']:.4f}(Δw={bn['within_assay_auc_drop']:+.4f})  cal(AUC={bc.get('global_roc_auc', float('nan')):.4f} LL={bc.get('log_loss', float('nan')):.4f} Br={bc.get('brier', float('nan')):.4f})",
        flush=True,
    )
    write_json(STAGE8_DIR / "res_8e_selformer_mmp.json", {"arm": "8e_selformer_mmp", "best_epoch": best_ep, "platt_abc": list(platt_abc), "in_va_full": iv_full, "val_sub_1084": val_res, "epoch_curve": curve, "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
