"""Stage 5 (Option A): Apples-to-Apples 619k-Row / 338k-Molecule Scale-Up on the 160 Cohort Targets.

Trains on the full Split B 160-target training set (582,611 in_tr rows / 313,231 unique mols,
8.1x more rows & 5.2x more unique molecules than Stages 1-4) with a STRICT 0.0%-scaffold-overlap
connected-component inner_val (1,383 assays) and evaluates on the EXACT same 1,084 Split B val assays!

Three direct apples-to-apples arms:
  - 5b_frozen_molformer_esmtop4_K128 : Frozen MoLFormer-XL (all content tokens) + unfrozen ESM2-150M top-4,
                                       K=128 BAN+MaxSim, rep-shaping UniProt+MSA aux, post-fusion xprot + soft BCE
  - 5c_lora12_molformer_esmtop4_K128 : Same with all-12-layer LoRA (r=16, alpha=32) on MoLFormer-XL
  - 5a_m012_control_619k             : Actual RewardModel class (ESM2-35M trunc1024 + SELFormer-CLS,
                                       pre-fusion C=1.0 + R=0.25 + B=0.25) trained on the exact same 582k rows!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from common import (
    ARCHIVE_REPO,
    MODEL_SNAPSHOTS,
    OUT_ROOT,
    SEED,
    assert_gpu_free,
    compute_grouped_ranking_metrics,
    setup_offline_env,
    write_json,
)
from run_stages_1_to_3 import (
    _build_known_positive_table,
    _compute_post_fusion_xprot_loss,
    _fixed_swap_ids,
    _prepare_assay_list,
)
from stage_model import (
    PocketTokenConfig,
    PocketTokenInteractionModel,
    anchored_binary_loss,
    evaluate_dual_metrics,
    fit_monotonic_platt_calibrator,
    pocket_auxiliary_losses,
    soft_pairwise_assay_loss,
)
from stage4_train import (
    ESM2Layer26Cache,
    ESM2TopUnfrozen,
    LoRALinear,
    _inject_lora,
)

DIAG2_DIR = OUT_ROOT / "diag2"
SCALE_DIR = OUT_ROOT / "scale619k"
STAGE13_DIR = OUT_ROOT / "stage1_3"


class ScaleMoleculeTokenizer:
    """Fast pre-tokenized ID store for all ~368k molecules (canonical SMILES or SELFIES)."""

    def __init__(self, mols_df: pd.DataFrame, kind: str):
        from transformers import AutoTokenizer

        self.kind = kind
        t0 = time.time()
        if kind == "molformer":
            snap = str(MODEL_SNAPSHOTS["molformer_xl"])
            tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
            texts = mols_df["canonical_smiles"].tolist()
            self.max_len = 202
            self.max_content = 128
        elif kind == "selformer":
            snap = str(MODEL_SNAPSHOTS["selformer"])
            tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
            texts = mols_df["compound_selfies"].tolist()
            self.max_len = 256
            self.max_content = 160
        else:
            raise ValueError(kind)

        self.pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
        self.input_ids: List[List[int]] = []
        self.spec_masks: List[List[int]] = []
        # Chunked tokenization for smooth memory footprint on 368k strings
        for s in range(0, len(texts), 50000):
            enc = tok(
                texts[s : s + 50000],
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_len,
                return_special_tokens_mask=True,
            )
            self.input_ids.extend(enc["input_ids"])
            self.spec_masks.extend(enc["special_tokens_mask"])
        self.seq_lens = np.array([len(x) for x in self.input_ids], dtype=np.int32)
        self.selfies_lens = mols_df["selfies_len"].to_numpy(dtype=np.int32)
        print(
            f"[ScaleMolTok:{kind}] Pre-tokenized {len(self.input_ids):,} mols "
            f"(mean={self.seq_lens.mean():.1f}, p99={np.percentile(self.seq_lens, 99):.0f}) in {time.time()-t0:.1f}s",
            flush=True,
        )

    def collate(self, mol_ids: Sequence[int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(mol_ids)
        S = max(len(self.input_ids[m]) for m in mol_ids)
        ids = torch.full((B, S), self.pad_id, dtype=torch.long)
        attn = torch.zeros((B, S), dtype=torch.long)
        content = torch.zeros((B, S), dtype=torch.bool)
        for i, m in enumerate(mol_ids):
            seq = self.input_ids[m]
            sp = self.spec_masks[m]
            L = len(seq)
            ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            attn[i, :L] = 1
            c = torch.tensor([x == 0 for x in sp], dtype=torch.bool)
            if not c.any():
                c[:] = True
            content[i, :L] = c
        return (
            ids.to(device, non_blocking=True),
            attn.to(device, non_blocking=True),
            content.to(device, non_blocking=True),
        )


class MolFormerAllTokenEncoder(nn.Module):
    """Frozen, Top-4 unfrozen, OR LoRA-12 MoLFormer-XL returning ALL non-special content tokens."""

    def __init__(self, adapt_mode: str, *, max_content: int = 128, lora_r: int = 16, lora_alpha: float = 32.0):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.adapt_mode = adapt_mode
        self.max_content = max_content
        snap = str(MODEL_SNAPSHOTS["molformer_xl"])
        cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
        cfg.deterministic_eval = True
        self.backbone = AutoModel.from_pretrained(snap, config=cfg, trust_remote_code=True, local_files_only=True)

        for p in self.backbone.parameters():
            p.requires_grad = False

        if adapt_mode == "frozen":
            self.backbone.eval()
        elif adapt_mode == "top4":
            layers = self.backbone.encoder.layer
            for lyr in layers[len(layers) - 4 :]:
                for p in lyr.parameters():
                    p.requires_grad = True
            if hasattr(self.backbone, "LayerNorm"):
                for p in self.backbone.LayerNorm.parameters():
                    p.requires_grad = True
        elif adapt_mode == "lora12":
            _inject_lora(self.backbone.encoder.layer, r=lora_r, alpha=lora_alpha, dropout=0.1)
            if hasattr(self.backbone, "LayerNorm"):
                for p in self.backbone.LayerNorm.parameters():
                    p.requires_grad = True
        else:
            raise ValueError(adapt_mode)

        n_tr = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in self.backbone.parameters())
        print(f"[MolFormer/{adapt_mode}] Trainable params = {n_tr:,} / {n_tot:,}", flush=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.adapt_mode == "frozen":
            self.backbone.eval()
            with torch.no_grad():
                h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        else:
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


def _compute_slices(
    df: pd.DataFrame,
    sr_t: np.ndarray,
    sr_s: np.ndarray,
    prot_lengths: Sequence[int],
    selfies_lens: np.ndarray,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    gids = df["group_id"].to_numpy()
    y = df["pchembl_value"].to_numpy(dtype=np.float32)

    plen = np.array([prot_lengths[int(p)] for p in p_idx])
    trunc_m = plen > 1022
    if trunc_m.sum() > 0:
        rt = compute_grouped_ranking_metrics(gids[trunc_m], y[trunc_m], sr_t[trunc_m])
        rs = compute_grouped_ranking_metrics(gids[trunc_m], y[trunc_m], sr_s[trunc_m])
        ru = compute_grouped_ranking_metrics(gids[~trunc_m], y[~trunc_m], sr_t[~trunc_m])
        rus = compute_grouped_ranking_metrics(gids[~trunc_m], y[~trunc_m], sr_s[~trunc_m])
        out["slice_truncation"] = {
            "gt1022_macro": rt["macro_spearman"],
            "gt1022_drop": rt["macro_spearman"] - rs["macro_spearman"],
            "le1022_macro": ru["macro_spearman"],
            "le1022_drop": ru["macro_spearman"] - rus["macro_spearman"],
        }

    sf_l = selfies_lens[m_idx]
    g_med = pd.Series(sf_l).groupby(gids).transform("median").to_numpy()
    big_m = g_med > 128
    if big_m.sum() > 0:
        rb = compute_grouped_ranking_metrics(gids[big_m], y[big_m], sr_t[big_m])
        rbs = compute_grouped_ranking_metrics(gids[big_m], y[big_m], sr_s[big_m])
        out["slice_large_mols_gt128"] = {
            "n_groups": rb["eligible_groups"],
            "macro_spearman": rb["macro_spearman"],
            "protein_drop": rb["macro_spearman"] - rbs["macro_spearman"],
        }
    return out


# ---------------------------------------------------------------------------
# Evaluation & Training for Our New Architecture (5b Frozen / 5c LoRA-12)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_pocket_model(
    prot_enc: ESM2TopUnfrozen,
    mol_enc: MolFormerAllTokenEncoder,
    head: PocketTokenInteractionModel,
    esm_cache: ESM2Layer26Cache,
    mol_toks: ScaleMoleculeTokenizer,
    df: pd.DataFrame,
    device: torch.device,
    *,
    compute_diagnostics: bool = True,
    platt_abc: Optional[Tuple[float, float, float]] = None,
    return_raw_arrays: bool = False,
) -> Dict[str, Any]:
    prot_enc.eval()
    mol_enc.eval()
    head.eval()

    uniq_p = sorted(df["prot_index"].unique().tolist())
    p_to_local = {pid: i for i, pid in enumerate(uniq_p)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p_raw, _ = prot_enc(esm_cache, uniq_p)
        p_msk, p_site, p_hs, p_msa, p_hm = esm_cache.gather_aux_targets(uniq_p)
        p_enc = head.encode_proteins_to_pocket_tokens(p_raw, p_msk, p_msa)

    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    p_swap = _fixed_swap_ids(p_idx)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    n = len(df)
    row_order = np.argsort(mol_toks.seq_lens[m_idx], kind="stable")

    sr_t, sr_s, za_t, fp_t, h_t, h_s = [np.empty(n, dtype=np.float32) for _ in range(6)]
    bs = 256
    for s in range(0, n, bs):
        r_ix = row_order[s : s + bs]
        lp = torch.tensor([p_to_local[int(x)] for x in p_idx[r_ix]], dtype=torch.long, device=device)
        lps = torch.tensor([p_to_local[int(x)] for x in p_swap[r_ix]], dtype=torch.long, device=device)
        ids, attn, cmask = mol_toks.collate(m_idx[r_ix].tolist(), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mtok, mmsk = mol_enc(ids, attn, cmask)
            m_enc = head.encode_molecules_tokens(mtok, mmsk)
            hv_t, _ = head.score_interaction(
                p_enc["p_pocket"][lp], p_enc["w_sel"][lp], p_enc["m_sel"][lp], m_enc["m_hid"], m_enc["m_mask"]
            )
            hv_s, _ = head.score_interaction(
                p_enc["p_pocket"][lps], p_enc["w_sel"][lps], p_enc["m_sel"][lps], m_enc["m_hid"], m_enc["m_mask"]
            )
            out_t = head.combine_scores(hv_t, m_enc["g_m"], p_enc["f_p"][lp])
            out_s = head.combine_scores(hv_s, m_enc["g_m"], p_enc["f_p"][lps])
        sr_t[r_ix] = out_t["s_rank"].float().cpu().numpy()
        za_t[r_ix] = out_t["z_act"].float().cpu().numpy()
        fp_t[r_ix] = out_t["f"].float().cpu().numpy()
        sr_s[r_ix] = out_s["s_rank"].float().cpu().numpy()
        h_t[r_ix] = hv_t.float().cpu().numpy()
        h_s[r_ix] = hv_s.float().cpu().numpy()

    metrics = evaluate_dual_metrics(df, sr_t, sr_s, za_t, h_only_true=h_t, h_only_swap=h_s)
    if platt_abc is not None:
        a, c, b = platt_abc
        z_cal = (a * sr_t + c * fp_t + b).astype(np.float32)
        cal_m = evaluate_dual_metrics(df, sr_t, sr_s, z_cal)
        metrics["binary_calibrated"] = dict(cal_m["binary"])
        metrics["binary_calibrated"]["platt_abc"] = [a, c, b]
        metrics["binary_calibrated"]["z_cal_macro_spearman"] = cal_m["ranking"]["z_act_macro_spearman"]

    if compute_diagnostics:
        metrics.update(_compute_slices(df, sr_t, sr_s, esm_cache.prot_lengths, mol_toks.selfies_lens))
        gate_aucs, site_aucs, cons_corrs = [], [], []
        for li in range(len(uniq_p)):
            L = int(p_msk[li].sum().item())
            if bool(p_hs[li].item()):
                ys = p_site[li, :L].cpu().numpy()
                if 0 < ys.sum() < L:
                    gate_aucs.append(float(roc_auc_score(ys, p_enc["z_gate"][li, :L].float().cpu().numpy())))
                    site_aucs.append(float(roc_auc_score(ys, p_enc["z_site"][li, :L].float().cpu().numpy())))
            if bool(p_hm[li].item()):
                yt = p_msa[li, :L, 0].cpu().numpy()
                yp = p_enc["c_hat"][li, :L].float().cpu().numpy()
                if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
                    cons_corrs.append(float(np.corrcoef(yt, yp)[0, 1]))
        metrics["pocket_diagnostics"] = {
            "gate_uniprot_site_auroc": float(np.mean(gate_aucs)) if gate_aucs else None,
            "site_head_uniprot_auroc": float(np.mean(site_aucs)) if site_aucs else None,
            "cons_head_msa_pearson": float(np.mean(cons_corrs)) if cons_corrs else None,
        }

    if return_raw_arrays:
        metrics["_raw"] = {"s_rank": sr_t, "f_p": fp_t, "z_act": za_t}
    return metrics


def train_pocket_619k(
    name: str,
    adapt_mode: str,
    esm_cache: ESM2Layer26Cache,
    mol_toks: ScaleMoleculeTokenizer,
    in_tr_elig: pd.DataFrame,
    in_va_elig: pd.DataFrame,
    va_df: pd.DataFrame,
    device: torch.device,
    *,
    max_epochs: int = 12,
    patience: int = 3,
    lr_head: float = 5e-4,
    lr_prot: float = 3e-5,
    lr_mol: float = 8e-5,
    g_dropout: float = 0.25,
    g_wd: float = 5e-2,
    independent_g_proj: bool = False,
    hard_druggability_mlp: bool = False,
    bce_mode: str = "soft",
    max_content: int = 128,
    seed: int = SEED,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    assays = _prepare_assay_list(in_tr_elig)
    known_pos = _build_known_positive_table(in_tr_elig)

    prot_enc = esm_cache.make_top_module()
    mol_enc = MolFormerAllTokenEncoder(adapt_mode, max_content=max_content).to(device)
    cfg = PocketTokenConfig(
        top_k=128,
        interaction_mode="ban_maxsim",
        factorized=True,
        dropout=0.25,
        g_dropout=g_dropout,
        gate_aux_mode="rep_only",
        ban_gate_bias=False,
        use_full_prot_druggability=True,
        independent_g_proj=independent_g_proj,
        hard_druggability_mlp=hard_druggability_mlp,
    )
    head = PocketTokenInteractionModel(cfg).to(device)

    g_params, head_params = [], []
    for pn, p in head.named_parameters():
        if not p.requires_grad:
            continue
        if pn.startswith(("g_proj", "g_head", "g_attn", "raw_beta")):
            g_params.append(p)
        else:
            head_params.append(p)
    prot_params = [p for p in prot_enc.parameters() if p.requires_grad]
    mol_params = [p for p in mol_enc.parameters() if p.requires_grad]

    param_groups = [
        {"params": head_params, "lr": lr_head, "weight_decay": 2e-2},
        {"params": g_params, "lr": lr_head, "weight_decay": g_wd},
        {"params": prot_params, "lr": lr_prot, "weight_decay": 5e-2},
    ]
    if mol_params:
        param_groups.append({"params": mol_params, "lr": lr_mol, "weight_decay": 5e-2})
    opt = torch.optim.AdamW(param_groups)

    n_assays = len(assays)
    steps_per_ep = math.ceil(n_assays / 16)
    total_steps = steps_per_ep * max_epochs
    warmup_steps = min(steps_per_ep, 500)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _snap() -> Dict[str, torch.Tensor]:
        s: Dict[str, torch.Tensor] = {}
        for pfx, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", head)):
            for k, v in mod.named_parameters():
                if v.requires_grad:
                    s[f"{pfx}.{k}"] = v.detach().cpu().clone()
        return s

    def _load(s: Dict[str, torch.Tensor]) -> None:
        for pfx, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", head)):
            for k, v in mod.named_parameters():
                if v.requires_grad:
                    v.data.copy_(s[f"{pfx}.{k}"].to(v.device))

    all_train_params = head_params + g_params + prot_params + mol_params
    best_iv, best_ep, best_snap, wait = -999.0, 0, None, 0
    ep_curve: List[Dict[str, float]] = []
    t0 = time.time()

    for ep in range(1, max_epochs + 1):
        prot_enc.train()
        if adapt_mode != "frozen":
            mol_enc.train()
        else:
            mol_enc.eval()
        head.train()
        order = rng.permutation(n_assays)
        ep_t0 = time.time()

        for start in range(0, n_assays, 16):
            batch = [assays[i] for i in order[start : start + 16]]
            uniq_p = sorted({a["prot_index"] for a in batch})
            p_to_loc = {pid: i for i, pid in enumerate(uniq_p)}

            loc_p_list, mol_id_list, y_list, b_list, lens, assay_owner = [], [], [], [], [], []
            for ai, a in enumerate(batch):
                k = len(a["mol_indices"])
                sel = np.arange(k) if k <= 12 else rng.choice(k, size=12, replace=False)
                loc_p_list.append(np.full(len(sel), p_to_loc[a["prot_index"]], dtype=np.int64))
                mol_id_list.append(a["mol_indices"][sel])
                y_list.append(a["pchembl"][sel])
                b_list.append(a["binary"][sel])
                lens.append(len(sel))
                assay_owner.append(np.full(len(sel), ai, dtype=np.int64))

            loc_p = torch.from_numpy(np.concatenate(loc_p_list)).to(device)
            mol_ids_np = np.concatenate(mol_id_list)
            y_np = np.concatenate(y_list)
            yi = torch.from_numpy(y_np).to(device)
            bi = torch.from_numpy(np.concatenate(b_list)).to(device)
            owner_np = np.concatenate(assay_owner)

            uniq_m, inv_m = np.unique(mol_ids_np, return_inverse=True)
            inv_m_t = torch.from_numpy(inv_m).to(device)
            m_ids_t, m_attn_t, m_cmask_t = mol_toks.collate(uniq_m.tolist(), device)
            p_msk, p_site, p_hs, p_msa, p_hm = esm_cache.gather_aux_targets(uniq_p)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_raw, _ = prot_enc(esm_cache, uniq_p)
                p_enc = head.encode_proteins_to_pocket_tokens(p_raw, p_msk, p_msa)

                m_raw, m_msk = mol_enc(m_ids_t, m_attn_t, m_cmask_t)
                m_enc_u = head.encode_molecules_tokens(m_raw, m_msk)
                m_enc = {
                    "m_hid": m_enc_u["m_hid"][inv_m_t],
                    "m_mask": m_enc_u["m_mask"][inv_m_t],
                    "g_m": m_enc_u["g_m"][inv_m_t],
                }

                hv, _ = head.score_interaction(
                    p_enc["p_pocket"][loc_p],
                    p_enc["w_sel"][loc_p],
                    p_enc["m_sel"][loc_p],
                    m_enc["m_hid"],
                    m_enc["m_mask"],
                )
                is_dual_det = (bce_mode == "dual_detached")
                out = head.combine_scores(
                    hv,
                    m_enc["g_m"],
                    p_enc["f_p_detached"][loc_p] if is_dual_det else p_enc["f_p"][loc_p],
                    f_p_soft=p_enc["f_p_soft"][loc_p],
                    detach_bin_anchor=is_dual_det,
                )

                loss_r = soft_pairwise_assay_loss(out["s_rank"].float(), yi, lens, noise_temp=0.77)
                loss_b = anchored_binary_loss(
                    out["z_act"].float(), bi, yi,
                    bce_mode=bce_mode, z_soft=out["z_soft"].float(), noise_temp=0.77,
                )
                loss_xprot = _compute_post_fusion_xprot_loss(
                    head, p_enc, m_enc, uniq_p, loc_p, mol_ids_np, y_np, owner_np,
                    known_pos, rng, device, xprot_temp=0.3,
                )
                loss_site, loss_cons = pocket_auxiliary_losses(
                    p_enc, p_msk, p_site, p_hs, p_msa[:, :, 0], p_hm
                )
                total_loss = loss_r + 0.5 * loss_b + 0.3 * loss_xprot + 0.25 * loss_site + 0.40 * loss_cons

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
            opt.step()
            sched.step()

        iv_m = eval_pocket_model(prot_enc, mol_enc, head, esm_cache, mol_toks, in_va_elig, device, compute_diagnostics=False)
        iv_rho = iv_m["ranking"]["true"]["macro_spearman"]
        iv_drop = iv_m["ranking"]["protein_drop"]
        iv_wauc = iv_m["binary"]["within_assay_roc_auc"]
        iv_gauc = iv_m["binary"]["global_roc_auc"]
        ep_curve.append({"epoch": ep, "iv_macro": iv_rho, "iv_drop": iv_drop, "iv_wauc": iv_wauc, "iv_gauc": iv_gauc, "sec": time.time() - ep_t0})
        print(
            f"    [{name}] ep={ep:2d}/{max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"strict_0pct_inner_val: rho={iv_rho:.4f} Δ={iv_drop:+.4f} gAUC={iv_gauc:.4f} wAUC={iv_wauc:.4f}",
            flush=True,
        )
        if iv_rho > best_iv + 1e-4:
            best_iv, best_ep, wait = iv_rho, ep, 0
            best_snap = _snap()
        else:
            wait += 1
            if wait >= patience:
                break

    assert best_snap is not None
    _load(best_snap)
    iv_cal = eval_pocket_model(
        prot_enc, mol_enc, head, esm_cache, mol_toks, in_va_elig, device,
        compute_diagnostics=False, return_raw_arrays=True,
    )
    platt_abc = fit_monotonic_platt_calibrator(
        iv_cal["_raw"]["s_rank"], iv_cal["_raw"]["f_p"], in_va_elig["binary_label"].to_numpy()
    )
    res = eval_pocket_model(
        prot_enc, mol_enc, head, esm_cache, mol_toks, va_df, device,
        compute_diagnostics=True, platt_abc=platt_abc,
    )
    res["meta"] = {
        "name": name,
        "adapt_mode": adapt_mode,
        "cfg": asdict(cfg),
        "best_epoch": best_ep,
        "inner_val_macro": best_iv,
        "epoch_curve": ep_curve,
        "seconds": time.time() - t0,
    }
    del prot_enc, mol_enc, head, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return res, best_snap


# ---------------------------------------------------------------------------
# Faithful Apples-to-Apples M012 Control on the Exact Same 619k Dataset!
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_m012_control(
    model: nn.Module,
    prot_ids_cache: List[List[int]],
    prot_pad_id: int,
    prot_lengths: Sequence[int],
    sf_toks: ScaleMoleculeTokenizer,
    df: pd.DataFrame,
    device: torch.device,
    *,
    compute_slices: bool = True,
) -> Dict[str, Any]:
    model.eval()
    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    p_swap = _fixed_swap_ids(p_idx)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    n = len(df)
    row_order = np.argsort(sf_toks.seq_lens[m_idx], kind="stable")

    sr_t, sr_s, za_t = [np.empty(n, dtype=np.float32) for _ in range(3)]
    bs = 128

    def _collate_prots(pids: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(pids)
        S = max(len(prot_ids_cache[p]) for p in pids)
        ids = torch.full((B, S), prot_pad_id, dtype=torch.long)
        attn = torch.zeros((B, S), dtype=torch.long)
        for i, p in enumerate(pids):
            seq = prot_ids_cache[p]
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[i, : len(seq)] = 1
        return ids.to(device, non_blocking=True), attn.to(device, non_blocking=True)

    for s in range(0, n, bs):
        r_ix = row_order[s : s + bs]
        m_ids, m_attn, _ = sf_toks.collate(m_idx[r_ix].tolist(), device)
        p_ids_t, p_attn_t = _collate_prots(p_idx[r_ix].tolist())
        p_ids_s, p_attn_s = _collate_prots(p_swap[r_ix].tolist())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ot = model(
                protein_input_ids=p_ids_t,
                molecule_input_ids=m_ids,
                protein_attention_mask=p_attn_t,
                molecule_attention_mask=m_attn,
            )
            os_ = model(
                protein_input_ids=p_ids_s,
                molecule_input_ids=m_ids,
                protein_attention_mask=p_attn_s,
                molecule_attention_mask=m_attn,
            )
        sr_t[r_ix] = ot.ranking_score.float().cpu().numpy()
        za_t[r_ix] = ot.activity_logits.float().cpu().numpy()
        sr_s[r_ix] = os_.ranking_score.float().cpu().numpy()

    metrics = evaluate_dual_metrics(df, sr_t, sr_s, za_t)
    if compute_slices:
        metrics.update(_compute_slices(df, sr_t, sr_s, prot_lengths, sf_toks.selfies_lens))
    return metrics


def train_m012_control_619k(
    proteins_df: pd.DataFrame,
    sf_toks: ScaleMoleculeTokenizer,
    in_tr_elig: pd.DataFrame,
    in_va_elig: pd.DataFrame,
    va_df: pd.DataFrame,
    device: torch.device,
    *,
    max_epochs: int = 10,
    patience: int = 3,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Trains the ACTUAL archive RewardModel class (exact M012 config) on the exact same 619k rows."""
    sys.path.insert(0, str(ARCHIVE_REPO / "RewardModel"))
    from reward_model.model import RewardModel, RewardModelConfig
    from transformers import AutoTokenizer

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Pre-tokenize all 160 proteins with ESM2-35M tokenizer (max_length=1024, exact M012!)
    p_snap = str(MODEL_SNAPSHOTS["esm2_35m"])
    p_tok = AutoTokenizer.from_pretrained(p_snap, local_files_only=True)
    prot_pad_id = int(p_tok.pad_token_id if p_tok.pad_token_id is not None else 1)
    p_enc_all = p_tok(proteins_df["protein_sequence"].tolist(), add_special_tokens=True, truncation=True, max_length=1024)
    prot_ids_cache: List[List[int]] = p_enc_all["input_ids"]
    prot_lengths = proteins_df["protein_length"].to_numpy(dtype=np.int32).tolist()

    cfg = RewardModelConfig(
        protein_model_name_or_path=p_snap,
        molecule_model_name_or_path=str(MODEL_SNAPSHOTS["selformer"]),
        protein_hidden_dropout_prob=0.0,
        protein_attention_probs_dropout_prob=0.0,
        molecule_hidden_dropout_prob=0.1,
        molecule_attention_probs_dropout_prob=0.1,
        protein_max_length=1024,
        molecule_max_length=256,
        fusion_hidden_dim=512,
        projection_type="nonlinear",
        fusion_num_heads=8,
        fusion_attention_backend="sdpa",
        fusion_residual=True,
        dropout=0.0,
        pooling_type="cls",
        protein_pooling_type="mean",
        molecule_pooling_type="cls",
        pair_scoring_mode="mlp_contrastive",
        cosine_scale_init=13.0,
        cosine_scale_max=100.0,
        activity_threshold=6.0,
        ranking_loss_weight=0.25,
        contrastive_loss_weight=1.0,
        contrastive_active_threshold=6.0,
        contrastive_strict_active_only=True,
        classification_loss_weight=0.25,
        ranking_head_hidden_dims=[128],
        classification_head_hidden_dims=[128],
        ranking_temperature=1.0,
        ranking_affinity_margin=0.47712125472,
        ranking_min_pchembl_span=0.5,
        bce_pos_weight=1.0,
        deduplicate_protein_inputs=True,
        deduplicate_molecule_inputs=True,
        freeze_protein_encoder=False,
        freeze_molecule_encoder=False,
    )
    model = RewardModel(cfg).to(device)
    print(f"[M012 Control] Loaded actual RewardModel: trainable={model.num_trainable_parameters():,}", flush=True)

    # Exact M012 YAML differential LRs: prot=1e-5, mol=1e-5, heads/fusion/proj=1e-4, wd=0.01
    prot_p, mol_p, other_p = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("protein_encoder"):
            prot_p.append(p)
        elif n.startswith("molecule_encoder"):
            mol_p.append(p)
        else:
            other_p.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": prot_p, "lr": 1e-5, "weight_decay": 1e-2},
            {"params": mol_p, "lr": 1e-5, "weight_decay": 1e-2},
            {"params": other_p, "lr": 1e-4, "weight_decay": 1e-2},
        ]
    )

    assays = _prepare_assay_list(in_tr_elig)
    n_assays = len(assays)
    steps_per_ep = math.ceil(n_assays / 16)
    total_steps = steps_per_ep * max_epochs
    warmup_steps = max(1, int(0.06 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _collate_prots(pids: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(pids)
        S = max(len(prot_ids_cache[p]) for p in pids)
        ids = torch.full((B, S), prot_pad_id, dtype=torch.long)
        attn = torch.zeros((B, S), dtype=torch.long)
        for i, p in enumerate(pids):
            seq = prot_ids_cache[p]
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[i, : len(seq)] = 1
        return ids.to(device, non_blocking=True), attn.to(device, non_blocking=True)

    best_iv, best_ep, best_state, wait = -999.0, 0, None, 0
    ep_curve: List[Dict[str, float]] = []
    t0 = time.time()

    for ep in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(n_assays)
        ep_t0 = time.time()

        for start in range(0, n_assays, 16):
            batch = [assays[i] for i in order[start : start + 16]]
            p_list, m_list, y_list, b_list, owner_list = [], [], [], [], []
            for ai, a in enumerate(batch):
                k = len(a["mol_indices"])
                sel = np.arange(k) if k <= 12 else rng.choice(k, size=12, replace=False)
                p_list.append(np.full(len(sel), a["prot_index"], dtype=np.int64))
                m_list.append(a["mol_indices"][sel])
                y_list.append(a["pchembl"][sel])
                b_list.append(a["binary"][sel])
                owner_list.append(np.full(len(sel), ai, dtype=np.int64))

            p_np = np.concatenate(p_list)
            m_np = np.concatenate(m_list)
            y_t = torch.from_numpy(np.concatenate(y_list)).to(device)
            b_t = torch.from_numpy(np.concatenate(b_list)).to(device)
            own_t = torch.from_numpy(np.concatenate(owner_list)).to(device)
            pt_t = torch.from_numpy(p_np).to(device)
            mt_t = torch.from_numpy(m_np).to(device)

            p_ids, p_attn = _collate_prots(p_np.tolist())
            m_ids, m_attn, _ = sf_toks.collate(m_np.tolist(), device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    protein_input_ids=p_ids,
                    molecule_input_ids=m_ids,
                    protein_attention_mask=p_attn,
                    molecule_attention_mask=m_attn,
                    activity_labels=b_t,
                    pchembl_values=y_t,
                    ranking_group_ids=own_t,
                    contrastive_group_ids=own_t,
                    contrastive_target_ids=pt_t,
                    contrastive_molecule_ids=mt_t,
                )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        iv_m = eval_m012_control(model, prot_ids_cache, prot_pad_id, prot_lengths, sf_toks, in_va_elig, device, compute_slices=False)
        iv_rho = iv_m["ranking"]["true"]["macro_spearman"]
        iv_drop = iv_m["ranking"]["protein_drop"]
        iv_wauc = iv_m["binary"]["within_assay_roc_auc"]
        ep_curve.append({"epoch": ep, "iv_macro": iv_rho, "iv_drop": iv_drop, "iv_wauc": iv_wauc, "sec": time.time() - ep_t0})
        print(
            f"    [5a_m012_control_619k] ep={ep:2d}/{max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"strict_0pct_inner_val: rho={iv_rho:.4f} Δ={iv_drop:+.4f} z_rk={iv_m['ranking']['z_act_macro_spearman']:.4f} wAUC={iv_wauc:.4f}",
            flush=True,
        )
        if iv_rho > best_iv + 1e-4:
            best_iv, best_ep, wait = iv_rho, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    res = eval_m012_control(model, prot_ids_cache, prot_pad_id, prot_lengths, sf_toks, va_df, device, compute_slices=True)
    res["meta"] = {
        "name": "5a_m012_control_619k",
        "best_epoch": best_ep,
        "inner_val_macro": best_iv,
        "epoch_curve": ep_curve,
        "seconds": time.time() - t0,
    }
    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _fmt_s5(tag: str, r: Dict[str, Any]) -> str:
    rk = r["ranking"]
    bn = r["binary"]
    bc = r.get("binary_calibrated", {})
    sl_tr = r.get("slice_truncation", {})
    sl_bg = r.get("slice_large_mols_gt128", {})
    def _f(v: Any) -> float:
        return float("nan") if v is None else float(v)
    return (
        f"  [{tag:34s}] ep={r.get('meta',{}).get('best_epoch',0):2d} iv={_f(r.get('meta',{}).get('inner_val_macro')):.4f} | "
        f"rho={rk['true']['macro_spearman']:.4f} w_rho={rk['true']['weighted_spearman']:.4f} "
        f"swap={rk['swapped']['macro_spearman']:.4f} Δ={rk['protein_drop']:+.4f} "
        f"z_rk={rk['z_act_macro_spearman']:.4f} | "
        f"gAUC={bn['global_roc_auc']:.4f} wAUC={bn['within_assay_roc_auc']:.4f} "
        f"LL={bn['log_loss']:.4f} cal(AUC={_f(bc.get('global_roc_auc')):.4f} LL={_f(bc.get('log_loss')):.4f}) "
        f"bAcc={bn['balanced_acc_at_0_5']:.4f} | gt1022={_f(sl_tr.get('gt1022_macro')):.4f} bigMol={_f(sl_bg.get('macro_spearman')):.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--arms", default="5b,5c,5a", help="Comma-separated subset of 5a,5b,5c")
    parser.add_argument("--out-name", default="stage5_scale619k_results.json")
    args = parser.parse_args()

    assert_gpu_free(args.gpu)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu), f"Launch with CUDA_VISIBLE_DEVICES={args.gpu}"
    device = torch.device("cuda:0")
    t_all = time.time()

    proteins_df = pd.read_parquet(DIAG2_DIR / "proteins.parquet")
    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")
    va_df = pd.read_parquet(SCALE_DIR / "val_619k.parquet")
    mols_df = pd.read_parquet(SCALE_DIR / "molecules_619k.parquet")

    in_tr_elig = tr_df[(~tr_df["is_inner_val"]) & tr_df["is_eligible_assay"]].reset_index(drop=True)
    in_va_elig = tr_df[tr_df["is_inner_val"] & tr_df["is_eligible_assay"]].reset_index(drop=True)
    print(
        f"[Scale 619k] in_tr_elig={len(in_tr_elig):,} rows ({in_tr_elig['group_id'].nunique():,} assays, "
        f"{in_tr_elig['mol_index'].nunique():,} mols) | "
        f"in_va_elig={len(in_va_elig):,} rows ({in_va_elig['group_id'].nunique():,} assays, "
        f"{in_va_elig['mol_index'].nunique():,} mols) | "
        f"val_619k={len(va_df):,} rows ({va_df['group_id'].nunique():,} assays)",
        flush=True,
    )

    out_path = SCALE_DIR / args.out_name
    results: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {}

    m012_full = evaluate_dual_metrics(
        va_df,
        va_df["m012_ranking_score"].to_numpy(),
        va_df["m012_shuffled_score"].to_numpy(),
        va_df["m012_activity_logits"].to_numpy(),
    )
    m012_full.update(
        _compute_slices(
            va_df,
            va_df["m012_ranking_score"].to_numpy(),
            va_df["m012_shuffled_score"].to_numpy(),
            proteins_df["protein_length"].to_numpy(dtype=np.int32).tolist(),
            mols_df["selfies_len"].to_numpy(dtype=np.int32),
        )
    )
    results["anchor_m012_ep6_full1p68M"] = m012_full
    results.setdefault("arms", {})
    print("=== [Anchor] M012 ep6 (full 1.68M train) ===", flush=True)
    print(_fmt_s5("anchor_m012_ep6_1p68M", m012_full), flush=True)

    run_list = [x.strip() for x in args.arms.split(",") if x.strip()]

    esm_cache: Optional[ESM2Layer26Cache] = None
    mf_toks: Optional[ScaleMoleculeTokenizer] = None
    if any(x in run_list for x in ("5b", "5c", "5d", "5e")):
        esm_cache = ESM2Layer26Cache(device, split_layer=26)
        mf_toks = ScaleMoleculeTokenizer(mols_df, "molformer")

    if "5b" in run_list:
        print("\n--- Running 5b_frozen_molformer_esmtop4_K128_619k ---", flush=True)
        res_5b, snap_5b = train_pocket_619k(
            "5b_frozen_molformer_esmtop4_K128", "frozen", esm_cache, mf_toks,
            in_tr_elig, in_va_elig, va_df, device, max_epochs=12, patience=3,
        )
        results["arms"]["5b_frozen_molformer_esmtop4_K128"] = res_5b
        print(_fmt_s5("5b_frozen_molformer_esmtop4_K128", res_5b), flush=True)
        torch.save({"arm": "5b", "meta": res_5b["meta"], "trainable_state": snap_5b}, SCALE_DIR / "ckpt_5b.pt")
        write_json(out_path, results)

    if "5c" in run_list:
        print("\n--- Running 5c_lora12_molformer_esmtop4_K128_619k ---", flush=True)
        res_5c, snap_5c = train_pocket_619k(
            "5c_lora12_molformer_esmtop4_K128", "lora12", esm_cache, mf_toks,
            in_tr_elig, in_va_elig, va_df, device, max_epochs=12, patience=3,
        )
        results["arms"]["5c_lora12_molformer_esmtop4_K128"] = res_5c
        print(_fmt_s5("5c_lora12_molformer_esmtop4_K128", res_5c), flush=True)
        torch.save({"arm": "5c", "meta": res_5c["meta"], "trainable_state": snap_5c}, SCALE_DIR / "ckpt_5c.pt")
        write_json(out_path, results)

    if "5d" in run_list:
        print("\n--- Running 5d_lora12_K128_opt1 (18 ep, indep g_proj + decoupled hard-BCE f_hard + max_c=192) ---", flush=True)
        res_5d, snap_5d = train_pocket_619k(
            "5d_lora12_K128_opt1", "lora12", esm_cache, mf_toks,
            in_tr_elig, in_va_elig, va_df, device,
            max_epochs=18, patience=4, lr_mol=8e-5,
            g_dropout=0.20, g_wd=2e-2,
            independent_g_proj=True, hard_druggability_mlp=True,
            bce_mode="dual_detached", max_content=192,
        )
        results["arms"]["5d_lora12_K128_opt1"] = res_5d
        print(_fmt_s5("5d_lora12_K128_opt1", res_5d), flush=True)
        torch.save({"arm": "5d", "meta": res_5d["meta"], "trainable_state": snap_5d}, SCALE_DIR / "ckpt_5d.pt")
        write_json(out_path, results)

    if "5e" in run_list:
        print("\n--- Running 5e_top4_K128_opt1 (18 ep, MoLFormer top-4 unfrozen + opt1) ---", flush=True)
        res_5e, snap_5e = train_pocket_619k(
            "5e_top4_K128_opt1", "top4", esm_cache, mf_toks,
            in_tr_elig, in_va_elig, va_df, device,
            max_epochs=18, patience=4, lr_mol=3e-5,
            g_dropout=0.20, g_wd=2e-2,
            independent_g_proj=True, hard_druggability_mlp=True,
            bce_mode="dual_detached", max_content=192,
        )
        results["arms"]["5e_top4_K128_opt1"] = res_5e
        print(_fmt_s5("5e_top4_K128_opt1", res_5e), flush=True)
        torch.save({"arm": "5e", "meta": res_5e["meta"], "trainable_state": snap_5e}, SCALE_DIR / "ckpt_5e.pt")
        write_json(out_path, results)

    # Free ESM2-150M cache before loading actual M012 RewardModel
    if esm_cache is not None:
        del esm_cache, mf_toks
        gc.collect()
        torch.cuda.empty_cache()

    if "5a" in run_list:
        print("\n--- Running 5a_m012_control_619k (Exact archive RewardModel) ---", flush=True)
        sf_toks = ScaleMoleculeTokenizer(mols_df, "selformer")
        res_5a = train_m012_control_619k(
            proteins_df, sf_toks, in_tr_elig, in_va_elig, va_df, device, max_epochs=10, patience=3,
        )
        results["arms"]["5a_m012_control_619k"] = res_5a
        print(_fmt_s5("5a_m012_control_619k", res_5a), flush=True)
        write_json(out_path, results)

    results["total_elapsed_seconds"] = time.time() - t_all
    write_json(out_path, results)
    print(f"\n[STAGE 5 SCALE-619K COMPLETE] in {results['total_elapsed_seconds']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
