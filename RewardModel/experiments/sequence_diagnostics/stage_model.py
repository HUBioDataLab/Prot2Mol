"""Models, unified anchored ranking + binary + cross-protein + pocket losses, and dual evaluator.

Architecture family:
  1. PooledBaselineModel: mean(ESM2-150M) + mean(MoLFormer-XL) -> bilinear+concat MLP
  2. PocketTokenInteractionModel:
       - Per-residue single-sequence Pocket Saliency Head over FULL untruncated protein:
           * z_site  (aux UniProt Binding/Active site logit)
           * c_hat   (aux MSA JSD conservation prediction)
           * z_gate  (residue pocket gate w_i = sigmoid(z_gate_i))
       - Differentiable Top-K Pocket Selection (K=64 or K=128) across entire protein
       - Whole-molecule token interaction (ALL non-special MoLFormer-XL tokens, no CLS/mean!):
           * Multi-Head Bilinear Attention Network (BAN) over [K x L_m] contact map
           * Optional ColBERT Soft-MaxSim Contact Energy companion branch
       - Unified Factorized & Anchored Output:
           s_rank(p, m) = h(p, m) + beta * g(m)
           z_act(p, m)  = alpha * s_rank(p, m) + f(p) + b0    (alpha = softplus(a) + 0.1 > 0)
         Guarantees 100% identical within-protein rank order between ranking and binary probability!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from common import compute_grouped_ranking_metrics


def fit_monotonic_platt_calibrator(
    s_rank: np.ndarray,
    f_p: np.ndarray,
    y_bin: np.ndarray,
) -> Tuple[float, float, float]:
    """Fit z_cal = a * s_rank + c * f_p + b (a >= 0.05) on inner_val hard binary labels.

    Strictly preserves 100% within-protein rank order while calibrating unseen-scaffold SNR!
    """
    sr = np.asarray(s_rank, dtype=np.float64)
    fp = np.asarray(f_p, dtype=np.float64)
    yb = np.asarray(y_bin, dtype=np.float64)

    def _loss(params: np.ndarray) -> float:
        a, c, b = params
        z = a * sr + c * fp + b
        nll = np.mean(np.logaddexp(0.0, z) - yb * z)
        reg = 1e-3 * (a * a + c * c)
        return float(nll + reg)

    res = minimize(
        _loss,
        x0=np.array([0.5, 0.5, 0.5], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.05, 10.0), (-5.0, 5.0), (-10.0, 10.0)],
    )
    a, c, b = [float(x) for x in res.x]
    return a, c, b


def evaluate_dual_metrics(
    df: pd.DataFrame,
    s_rank_true: np.ndarray,
    s_rank_swap: np.ndarray,
    z_act_true: np.ndarray,
    h_only_true: Optional[np.ndarray] = None,
    h_only_swap: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Comprehensive ranking + binary evaluation against Split B ground truth."""
    gids = df["group_id"].to_numpy()
    y_cont = df["pchembl_value"].to_numpy(dtype=np.float32)
    y_bin = df["binary_label"].to_numpy(dtype=np.int32)

    rank_true = compute_grouped_ranking_metrics(gids, y_cont, s_rank_true)
    rank_swap = compute_grouped_ranking_metrics(gids, y_cont, s_rank_swap)

    # Exact rank agreement check between s_rank and z_act within assays
    z_rank_check = compute_grouped_ranking_metrics(gids, y_cont, z_act_true)

    # Global binary classification metrics against exact hard binary_label
    z = np.asarray(z_act_true, dtype=np.float64)
    p = expit(np.clip(z, -40.0, 40.0))
    pred_bin = (z >= 0.0).astype(np.int32)
    log_loss = float(np.mean(np.logaddexp(0.0, z) - y_bin * z))
    brier = float(np.mean((p - y_bin) ** 2))
    g_auc = float(roc_auc_score(y_bin, z))
    g_ap = float(average_precision_score(y_bin, z))
    f1 = float(f1_score(y_bin, pred_bin, zero_division=0))
    bacc = float(balanced_accuracy_score(y_bin, pred_bin))

    # Within-assay binary ROC AUC (strips out target base-rate offset f(p)!)
    within_aucs: List[float] = []
    within_aucs_swap: List[float] = []
    g_series = pd.Series(gids)
    for idx in g_series.groupby(g_series, sort=False).indices.values():
        yb = y_bin[idx]
        if yb.min() == yb.max():
            continue
        within_aucs.append(float(roc_auc_score(yb, z[idx])))
        within_aucs_swap.append(float(roc_auc_score(yb, s_rank_swap[idx])))

    out: Dict[str, Any] = {
        "ranking": {
            "true": rank_true,
            "swapped": rank_swap,
            "protein_drop": rank_true["macro_spearman"] - rank_swap["macro_spearman"],
            "z_act_macro_spearman": z_rank_check["macro_spearman"],
        },
        "binary": {
            "global_roc_auc": g_auc,
            "global_pr_auc": g_ap,
            "within_assay_roc_auc": float(np.mean(within_aucs)) if within_aucs else float("nan"),
            "within_assay_roc_auc_swapped": float(np.mean(within_aucs_swap)) if within_aucs_swap else float("nan"),
            "within_assay_auc_drop": (
                float(np.mean(within_aucs) - np.mean(within_aucs_swap)) if within_aucs else float("nan")
            ),
            "mixed_label_assays": len(within_aucs),
            "log_loss": log_loss,
            "brier": brier,
            "f1_at_0_5": f1,
            "balanced_acc_at_0_5": bacc,
        },
    }
    if h_only_true is not None:
        ht = compute_grouped_ranking_metrics(gids, y_cont, h_only_true)
        hs = compute_grouped_ranking_metrics(gids, y_cont, h_only_swap) if h_only_swap is not None else None
        out["ranking"]["h_only_true_macro"] = ht["macro_spearman"]
        if hs is not None:
            out["ranking"]["h_only_swap_macro"] = hs["macro_spearman"]
            out["ranking"]["h_only_protein_drop"] = ht["macro_spearman"] - hs["macro_spearman"]
    return out


class PooledBaselineModel(nn.Module):
    """Stage 1a baseline: mean-pooled ESM2-150M + mean-pooled MoLFormer-XL interaction MLP."""

    def __init__(self, d_p: int = 640, d_m: int = 768, hid: int = 256, dropout: float = 0.25):
        super().__init__()
        self.proj_p = nn.Sequential(nn.Linear(d_p, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.proj_m = nn.Sequential(nn.Linear(d_m, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(
            nn.Linear(hid * 4, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 1),
        )
        self.prot_bias = nn.Linear(hid, 1)
        self.raw_alpha = nn.Parameter(torch.tensor(0.5))
        self.bias0 = nn.Parameter(torch.tensor(0.5))

    def forward_pooled(self, xp: torch.Tensor, xm: torch.Tensor) -> Dict[str, torch.Tensor]:
        zp = self.proj_p(xp)
        zm = self.proj_m(xm)
        inter = torch.cat([zp, zm, zp * zm, (zp - zm).abs()], dim=-1)
        h = self.head(inter).squeeze(-1)
        alpha = F.softplus(self.raw_alpha) + 0.1
        fp = self.prot_bias(zp).squeeze(-1)
        z_act = alpha * h + fp + self.bias0
        return {"s_rank": h, "z_act": z_act, "h": h, "g": torch.zeros_like(h), "f": fp}


@dataclass
class PocketTokenConfig:
    d_p: int = 640
    d_m: int = 768
    d_msa: int = 23
    use_msa_input: bool = False
    hid: int = 256
    num_heads: int = 4
    top_k: int = 64
    interaction_mode: str = "ban"  # "ban" | "ban_maxsim"
    factorized: bool = True
    dropout: float = 0.25
    g_dropout: float = 0.35
    maxsim_temp: float = 0.2
    gate_aux_mode: str = "legacy"  # "legacy" | "rep_only" | "bounded_gate"
    ban_gate_bias: bool = True
    use_full_prot_druggability: bool = False
    independent_g_proj: bool = False
    hard_druggability_mlp: bool = False


class PocketTokenInteractionModel(nn.Module):
    """Pocket-gated Top-K protein tokens x ALL molecule tokens (BAN / BAN+MaxSim) with anchored dual output."""

    def __init__(self, cfg: PocketTokenConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.hid % cfg.num_heads == 0
        self.head_dim = cfg.hid // cfg.num_heads
        p_in = cfg.d_p + (cfg.d_msa if cfg.use_msa_input else 0)

        # Single-sequence per-residue Pocket Localization Head
        self.pocket_trunk = nn.Sequential(
            nn.Linear(p_in, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.site_head = nn.Linear(128, 1)   # supervised by UniProt binding+active sites
        self.cons_head = nn.Linear(128, 1)   # supervised by MSA JSD conservation in [0, 1]
        self.gate_head = nn.Linear(128, 1)   # learned pocket selection gate
        self.gate_aux_mix = nn.Parameter(torch.tensor([0.5, 0.5]))  # mixes z_site & cons into gate

        # Token projections (NO CLS / NO mean collapse!)
        self.prot_proj = nn.Sequential(
            nn.Linear(p_in, cfg.hid),
            nn.LayerNorm(cfg.hid),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.mol_proj = nn.Sequential(
            nn.Linear(cfg.d_m, cfg.hid),
            nn.LayerNorm(cfg.hid),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # Multi-Head Bilinear Attention Network (BAN) over [K x L_m]
        self.ban_q = nn.Linear(cfg.hid, cfg.hid, bias=False)
        self.ban_k = nn.Linear(cfg.hid, cfg.hid, bias=False)
        self.ban_u = nn.Linear(cfg.hid, cfg.hid, bias=False)
        self.ban_v = nn.Linear(cfg.hid, cfg.hid, bias=False)
        self.gate_logit_scale = nn.Parameter(torch.tensor(0.5))
        self.ban_head = nn.Sequential(
            nn.LayerNorm(cfg.hid),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hid, 64),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 1),
        )

        # Optional ColBERT Soft-MaxSim contact energy branch
        if cfg.interaction_mode == "ban_maxsim":
            self.ms_p = nn.Linear(cfg.hid, 128, bias=False)
            self.ms_m = nn.Linear(cfg.hid, 128, bias=False)
            self.ms_mol_weight = nn.Linear(cfg.hid, 1)
            self.ms_scale = nn.Parameter(torch.tensor(1.0))
        else:
            self.ms_p = None

        # Regularized molecule-only baseline g(m) (via learned attention pooling over all molecule tokens)
        if cfg.factorized:
            if cfg.independent_g_proj:
                self.g_proj = nn.Sequential(
                    nn.Linear(cfg.d_m, cfg.hid),
                    nn.LayerNorm(cfg.hid),
                    nn.GELU(),
                    nn.Dropout(cfg.g_dropout),
                )
            else:
                self.g_proj = None
            self.g_attn = nn.Linear(cfg.hid, 1)
            self.g_head = nn.Sequential(
                nn.Dropout(cfg.g_dropout),
                nn.Linear(cfg.hid, 64),
                nn.GELU(),
                nn.Dropout(cfg.g_dropout),
                nn.Linear(64, 1),
            )
            self.raw_beta = nn.Parameter(torch.tensor(0.0))  # softplus -> ~0.69
        else:
            self.g_proj = None
            self.g_head = None

        # Anchored global binary calibration: z_act = alpha * s_rank + f(p) + b0
        # Plus companion continuous-pChEMBL soft-BCE anchor z_soft (both monotonic in s_rank!)
        f_in = cfg.hid * 2 if cfg.use_full_prot_druggability else cfg.hid
        if cfg.hard_druggability_mlp:
            self.prot_druggability = nn.Sequential(
                nn.LayerNorm(f_in),
                nn.Dropout(0.2),
                nn.Linear(f_in, 128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )
        else:
            self.prot_druggability = nn.Linear(f_in, 1)
        self.raw_alpha = nn.Parameter(torch.tensor(0.5))
        self.bias0 = nn.Parameter(torch.tensor(0.5))

        self.prot_druggability_soft = nn.Linear(f_in, 1)
        self.raw_alpha_soft = nn.Parameter(torch.tensor(0.5))
        self.bias0_soft = nn.Parameter(torch.tensor(0.5))

    def encode_proteins_to_pocket_tokens(
        self,
        prot_tokens_padded: torch.Tensor,  # [U_p, L_max, D_p]
        prot_mask: torch.Tensor,           # [U_p, L_max] bool
        prot_msa_padded: Optional[torch.Tensor] = None,  # [U_p, L_max, 23]
    ) -> Dict[str, torch.Tensor]:
        """Compress each unique protein into top-K pocket tokens + return full-length aux predictions."""
        if self.cfg.use_msa_input:
            assert prot_msa_padded is not None
            x = torch.cat([prot_tokens_padded, prot_msa_padded], dim=-1)
        else:
            x = prot_tokens_padded

        trunk = self.pocket_trunk(x)
        z_site = self.site_head(trunk).squeeze(-1)                 # [U_p, L_max]
        c_logit = self.cons_head(trunk).squeeze(-1)                # [U_p, L_max]
        c_hat = torch.sigmoid(c_logit)
        z_gate_raw = self.gate_head(trunk).squeeze(-1)             # [U_p, L_max]
        if self.cfg.gate_aux_mode == "rep_only":
            # Representation-shaping aux only: z_site/c_hat adapt trunk & ESM2 without hijacking Top-K gate!
            z_gate = z_gate_raw
        elif self.cfg.gate_aux_mode == "bounded_gate":
            # Detached, bounded soft prior in [-0.5, +0.5] so aux guides gate without logit explosion
            z_gate = z_gate_raw + 0.25 * (torch.tanh(z_site.detach() / 3.0) + (2.0 * c_hat.detach() - 1.0))
        else:
            w_mix = F.softplus(self.gate_aux_mix)
            z_gate = z_gate_raw + w_mix[0] * z_site + w_mix[1] * c_logit
        w = torch.sigmoid(z_gate)                                  # [U_p, L_max]

        U_p, L_max, _ = x.shape
        K = min(self.cfg.top_k, L_max)
        # Mask invalid padding positions out of top-K
        score_for_topk = z_gate.masked_fill(~prot_mask, -1e9)
        _, top_idx = torch.topk(score_for_topk, k=K, dim=1, sorted=True)  # [U_p, K]

        # Gather selected residues & masks
        p_full = self.prot_proj(x)                                 # [U_p, L_max, hid]
        idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, self.cfg.hid)
        p_sel = torch.gather(p_full, 1, idx_exp)                   # [U_p, K, hid]
        w_sel = torch.gather(w, 1, top_idx)                        # [U_p, K]
        m_sel = torch.gather(prot_mask, 1, top_idx)                # [U_p, K]
        # Gate selected residue representations so gradients flow back into z_gate/trunk/ESM2
        p_pocket = p_sel * (0.5 + 0.5 * w_sel).unsqueeze(-1) * m_sel.unsqueeze(-1).to(p_sel.dtype)

        # Pocket-pooled vector (+ optional full-protein mean) for protein druggability bias f(p)
        w_norm = (w_sel * m_sel.to(w_sel.dtype))
        w_norm = w_norm / w_norm.sum(dim=1, keepdim=True).clamp_min(1e-6)
        p_pool = (p_pocket * w_norm.unsqueeze(-1)).sum(dim=1)      # [U_p, hid]
        if self.cfg.use_full_prot_druggability:
            pm_f = prot_mask.to(p_full.dtype)
            p_mean_full = (p_full * pm_f.unsqueeze(-1)).sum(dim=1) / pm_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            f_feat = torch.cat([p_pool, p_mean_full], dim=-1)
        else:
            f_feat = p_pool
        f_p_soft = self.prot_druggability_soft(f_feat).squeeze(-1) # [U_p]

        return {
            "p_pocket": p_pocket,
            "p_pool": f_feat,
            "w_sel": w_sel,
            "m_sel": m_sel,
            "f_p": self.prot_druggability(f_feat).squeeze(-1),
            "f_p_detached": self.prot_druggability(f_feat.detach()).squeeze(-1),
            "f_p_soft": f_p_soft,
            "z_site": z_site,
            "c_hat": c_hat,
            "z_gate": z_gate,
            "top_idx": top_idx,
        }

    def encode_molecules_tokens(
        self,
        mol_tokens_padded: torch.Tensor,  # [U_m, Lm_max, D_m]
        mol_mask: torch.Tensor,           # [U_m, Lm_max] bool
    ) -> Dict[str, torch.Tensor]:
        m_hid = self.mol_proj(mol_tokens_padded) * mol_mask.unsqueeze(-1).to(mol_tokens_padded.dtype)
        if self.g_head is not None:
            g_src = (
                self.g_proj(mol_tokens_padded) * mol_mask.unsqueeze(-1).to(mol_tokens_padded.dtype)
                if self.g_proj is not None
                else m_hid
            )
            att_logits = self.g_attn(g_src).squeeze(-1).masked_fill(~mol_mask, -1e9)
            att = torch.softmax(att_logits, dim=1)
            m_pool = (g_src * att.unsqueeze(-1)).sum(dim=1)
            g_m = self.g_head(m_pool).squeeze(-1)
        else:
            g_m = torch.zeros(mol_tokens_padded.size(0), device=mol_tokens_padded.device, dtype=m_hid.dtype)
        return {"m_hid": m_hid, "m_mask": mol_mask, "g_m": g_m}

    def score_interaction(
        self,
        p_pocket: torch.Tensor,   # [B, K, hid]
        w_sel: torch.Tensor,      # [B, K]
        p_mask: torch.Tensor,     # [B, K] bool
        m_hid: torch.Tensor,      # [B, Lm, hid]
        m_mask: torch.Tensor,     # [B, Lm] bool
        *,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute target-specific h(p, m) via Multi-Head BAN (+ optional ColBERT Soft-MaxSim)."""
        B, K, D = p_pocket.shape
        Lm = m_hid.size(1)
        H, Dh = self.cfg.num_heads, self.head_dim

        q = self.ban_q(p_pocket).view(B, K, H, Dh)
        k = self.ban_k(m_hid).view(B, Lm, H, Dh)
        u = self.ban_u(p_pocket).view(B, K, H, Dh)
        v = self.ban_v(m_hid).view(B, Lm, H, Dh)

        # Pairwise contact logits [B, H, K, Lm]
        logits = torch.einsum("bkhd,blhd->bhkl", q, k) / math.sqrt(Dh)
        # Optional pocket gate prior bias along residue axis (disabled in Stage 4 for ligand-specific BAN!)
        if self.cfg.ban_gate_bias:
            gamma = F.softplus(self.gate_logit_scale)
            logits = logits + gamma * torch.log(w_sel.clamp_min(1e-4))[:, None, :, None]

        valid_2d = p_mask[:, None, :, None] & m_mask[:, None, None, :]  # [B, 1, K, Lm]
        logits = logits.masked_fill(~valid_2d, -1e9)
        # 2D softmax over all valid (i, j) pairs in [K x Lm]
        attn_flat = torch.softmax(logits.reshape(B, H, K * Lm), dim=-1)
        attn = attn_flat.view(B, H, K, Lm) * valid_2d.to(logits.dtype)

        # Bilinear contact aggregation: sum_{i,j} A_{ij} (u_i * v_j)
        # Fast factored contraction: first contract over Lm -> [B, H, K, Dh], then multiply u and sum over K!
        av = torch.einsum("bhkl,blhd->bhkd", attn, v)
        u_t = u.permute(0, 2, 1, 3)  # [B, H, K, Dh]
        z_ban = (u_t * av).sum(dim=2).reshape(B, D)  # [B, hid]
        h_val = self.ban_head(z_ban).squeeze(-1)

        if self.ms_p is not None:
            # ColBERT Soft-MaxSim contact energy: each molecule token matches its best pocket residue
            mp = F.normalize(self.ms_p(p_pocket), dim=-1, eps=1e-6)  # [B, K, 128]
            mm = F.normalize(self.ms_m(m_hid), dim=-1, eps=1e-6)     # [B, Lm, 128]
            sim = torch.einsum("bkd,bld->bkl", mp, mm)               # [B, K, Lm] in [-1, 1]
            # Pocket-weighted LogSumExp over K pocket residues per molecule token
            log_w = torch.log(w_sel.clamp_min(1e-4)).masked_fill(~p_mask, -1e9)
            log_w = log_w - torch.logsumexp(log_w, dim=1, keepdim=True)
            tau = self.cfg.maxsim_temp
            token_e = tau * torch.logsumexp((sim / tau) + log_w[:, :, None], dim=1)  # [B, Lm]
            # Length-normalized attention pool over molecule tokens (safe for >128 token molecules!)
            mw = self.ms_mol_weight(m_hid).squeeze(-1).masked_fill(~m_mask, -1e9)
            mw = torch.softmax(mw, dim=1)
            h_ms = (mw * token_e).sum(dim=1)
            h_val = h_val + self.ms_scale * h_ms

        return h_val, (attn.mean(dim=1) if return_attn else None)

    def combine_scores(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        f_p: torch.Tensor,
        *,
        f_p_soft: Optional[torch.Tensor] = None,
        detach_bin_anchor: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if self.g_head is not None:
            beta = F.softplus(self.raw_beta)
            s_rank = h + beta * g
        else:
            s_rank = h
        alpha = F.softplus(self.raw_alpha) + 0.1
        sr_for_bin = s_rank.detach() if detach_bin_anchor else s_rank
        z_act = alpha * sr_for_bin + f_p + self.bias0

        alpha_soft = F.softplus(self.raw_alpha_soft) + 0.1
        fp_s = f_p_soft if f_p_soft is not None else f_p
        z_soft = alpha_soft * s_rank + fp_s + self.bias0_soft
        return {"s_rank": s_rank, "z_act": z_act, "z_soft": z_soft, "h": h, "g": g, "f": f_p}


def soft_pairwise_assay_loss(
    scores: torch.Tensor,
    pchembl: torch.Tensor,
    assay_lengths: Sequence[int],
    *,
    noise_temp: float = 0.77,
) -> torch.Tensor:
    """Per-assay normalized noise-calibrated soft pairwise logistic loss."""
    losses = []
    cur = 0
    for k in assay_lengths:
        gs = scores[cur : cur + k]
        gy = pchembl[cur : cur + k]
        cur += k
        if k < 3 or float((gy.max() - gy.min()).item()) < 0.5:
            continue
        i0, i1 = torch.triu_indices(k, k, offset=1, device=scores.device)
        targets = torch.sigmoid((gy[i0] - gy[i1]) / noise_temp)
        losses.append(F.binary_cross_entropy_with_logits(gs[i0] - gs[i1], targets))
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def anchored_binary_loss(
    z_act: torch.Tensor,
    binary_labels: torch.Tensor,
    pchembl: torch.Tensor,
    *,
    bce_mode: str = "hard",
    z_soft: Optional[torch.Tensor] = None,
    noise_temp: float = 0.77,
) -> torch.Tensor:
    if bce_mode == "hard":
        return F.binary_cross_entropy_with_logits(z_act, binary_labels.float())
    if bce_mode == "soft":
        targets = torch.sigmoid((pchembl - 6.0) / noise_temp)
        return F.binary_cross_entropy_with_logits(z_act, targets)
    if bce_mode in ("dual_detached", "dual_joint"):
        assert z_soft is not None
        soft_targets = torch.sigmoid((pchembl - 6.0) / noise_temp)
        loss_hard = F.binary_cross_entropy_with_logits(z_act, binary_labels.float())
        loss_soft = F.binary_cross_entropy_with_logits(z_soft, soft_targets)
        return loss_hard + loss_soft
    raise ValueError(bce_mode)


def pocket_auxiliary_losses(
    p_enc: Dict[str, torch.Tensor],
    prot_mask: torch.Tensor,       # [U_p, L_max] bool
    site_mask: torch.Tensor,       # [U_p, L_max] float 0/1
    has_site: torch.Tensor,        # [U_p] bool
    msa_jsd: torch.Tensor,         # [U_p, L_max] float in [0, 1]
    has_msa: torch.Tensor,         # [U_p] bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Masked UniProt binding/active-site BCE + MSA per-residue JSD conservation Smooth-L1."""
    zero = p_enc["z_site"].sum() * 0.0

    # 1) UniProt Binding/Active site loss (only on annotated proteins!)
    site_valid = prot_mask & has_site[:, None]
    if site_valid.any():
        logits_s = p_enc["z_site"][site_valid]
        target_s = site_mask[site_valid]
        # Pos-weighted BCE (binding sites are ~2-4% of residues)
        pos_w = torch.tensor(12.0, device=logits_s.device, dtype=logits_s.dtype)
        loss_site = F.binary_cross_entropy_with_logits(logits_s, target_s, pos_weight=pos_w)
    else:
        loss_site = zero

    # 2) MSA per-residue conservation loss (only on proteins with MSA depth >= 5!)
    msa_valid = prot_mask & has_msa[:, None]
    if msa_valid.any():
        loss_cons = F.smooth_l1_loss(p_enc["c_hat"][msa_valid], msa_jsd[msa_valid], beta=0.1)
    else:
        loss_cons = zero

    return loss_site, loss_cons
