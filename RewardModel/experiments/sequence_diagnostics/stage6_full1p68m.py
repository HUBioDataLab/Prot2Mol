"""Stage 6: Full 1.68M Split B Production Training & Held-Out Test Evaluation.

Trains on ALL 72,202 eligible Split B assays (1,559,418 rows, ~800k unique mols, 7,873 targets)
with our winning sequence-only architecture:
  - ESM2-150M (full untruncated sliding-window, top-4 layers unfrozen; batched layer-26 cache)
  - MoLFormer-XL (canonical SMILES, ALL non-special tokens up to 192; Top-4 OR LoRA-12)
  - K=128 Pocket Selector + Multi-Head BAN + ColBERT Soft-MaxSim (no static gate lock)
  - Unified Factorized & Rank-Locked Dual Score:
      s_rank = h(p, m) + beta * g_indep(m)
      z_soft = alpha_s * s_rank + f_soft(p) + b_s      (soft BCE, T=0.77)
      z_act  = alpha   * s_rank.det() + f_hard(p.det()) + b_0  (decoupled hard BCE)
      + 3-scalar monotonic Platt calibration (OOF on val; val-fit applied untouched to test!)
  - Post-fusion bidirectional InfoNCE (w_xprot=0.3, T=0.3) with measured same-assay inactives (<5.5)
  - Training-only rep-shaping UniProt binding-site BCE (top 2,000 targets = 96.6% rows)
    + MSA conservation Smooth-L1 (top 160 targets = 53.1% rows); pure single-sequence inference!

Evaluates cleanly on:
  1. Full Split B val (136,957 rows, 3,969 eligible assays)
  2. Cohort val_sub_1084 (exact 72k -> 546k -> 1.68M scaling curve!)
  3. Untouched Held-Out Split B test (136,956 rows, 3,971 eligible assays)
  + Exact M012 ep6 reference on full val (eval_step00005262.npz) and full test (checkpoint-5262)!
"""
from __future__ import annotations

import argparse
import copy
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
from stage5_scale619k import MolFormerAllTokenEncoder, _compute_slices

FULL_DIR = OUT_ROOT / "full1p68m"
M012_CKPT_EP6 = Path(
    "/media/16TB/archive/atabey/Prot2Mol/paired-generalization-storage/RewardModel/outputs/"
    "paired_generalization/controlled/runs/full__B__seed42__lr1p0/checkpoint-5262"
)


# ---------------------------------------------------------------------------
# Fast Batched ESM2-150M Layer-26 Cache for ALL 7,873 Proteins (~6.5 GB VRAM)
# ---------------------------------------------------------------------------
class FullESM2Layer26Cache:
    def __init__(self, device: torch.device, split_layer: int = 26, max_res_window: int = 1022, stride: int = 512):
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.split_layer = split_layer
        self.proteins = pd.read_parquet(FULL_DIR / "proteins_full.parquet")
        self.prot_offsets = np.load(FULL_DIR / "prot_offsets.npy")
        self.site_flat = torch.from_numpy(np.load(FULL_DIR / "prot_site_mask.npy")).to(device)
        self.has_site = torch.from_numpy(np.load(FULL_DIR / "prot_has_site.npy")).to(device)
        self.jsd_flat = torch.from_numpy(np.load(FULL_DIR / "prot_msa_jsd.npy")).to(device)
        self.has_msa = torch.from_numpy(np.load(FULL_DIR / "prot_has_msa.npy")).to(device)
        self.prot_lengths: List[int] = [len(s) for s in self.proteins["protein_sequence"].tolist()]

        t0 = time.time()
        p_snap = str(MODEL_SNAPSHOTS["esm2_150m"])
        tok = AutoTokenizer.from_pretrained(p_snap, local_files_only=True)
        full_esm = AutoModel.from_pretrained(p_snap, add_pooling_layer=False, local_files_only=True).eval().to(device)
        self.top_layers_template = copy.deepcopy(full_esm.encoder.layer[split_layer:]).cpu()
        self.final_ln_template = copy.deepcopy(full_esm.encoder.emb_layer_norm_after).cpu()

        # Build list of all sliding windows across all 7,873 proteins
        win_jobs: List[Tuple[int, int, int, str]] = []  # (pid, start, end, chunk_seq)
        for pid, seq in enumerate(self.proteins["protein_sequence"].tolist()):
            L = len(seq)
            pos = 0
            while True:
                end = min(pos + max_res_window, L)
                win_jobs.append((pid, pos, end, seq[pos:end]))
                if end == L:
                    break
                pos += stride

        # Length-sort windows for minimal padding -> fast batched GPU extraction (~30s for 7,873 proteins!)
        order = np.argsort([len(w[3]) for w in win_jobs], kind="stable")
        self.prot_windows: List[List[Tuple[int, int, torch.Tensor]]] = [[] for _ in range(len(self.prot_lengths))]
        total_toks = 0
        bs = 32
        with torch.no_grad():
            for s in range(0, len(order), bs):
                ix = order[s : s + bs]
                chunks = [win_jobs[i][3] for i in ix]
                enc = tok(chunks, add_special_tokens=True, padding=True, truncation=False, return_tensors="pt")
                ids = enc["input_ids"].to(device)
                mask = enc["attention_mask"].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = full_esm(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                h_sp = out.hidden_states[split_layer].to(torch.float16)  # [B, S, 640]
                for bi, job_i in enumerate(ix):
                    pid, ws, we, cseq = win_jobs[job_i]
                    wlen = len(cseq) + 2
                    h_one = h_sp[bi, :wlen].contiguous()
                    self.prot_windows[pid].append((ws, we, h_one))
                    total_toks += wlen

        # Sort each protein's windows by start position
        for pid in range(len(self.prot_windows)):
            self.prot_windows[pid].sort(key=lambda t: t[0])

        del full_esm, tok
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[FullESM2Cache] Cached layer-{split_layer} for {len(self.prot_lengths):,} proteins "
            f"({len(win_jobs):,} windows, {total_toks:,} toks, {total_toks * 640 * 2 / 1e9:.2f} GB VRAM) in {time.time()-t0:.1f}s",
            flush=True,
        )

    def make_top_module(self) -> "FullESM2TopUnfrozen":
        return FullESM2TopUnfrozen(self.top_layers_template, self.final_ln_template).to(self.device)

    def gather_aux_targets(
        self, prot_ids: Sequence[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lens = [self.prot_lengths[p] for p in prot_ids]
        L_max = max(lens)
        U = len(prot_ids)
        site = torch.zeros((U, L_max), dtype=torch.float32, device=self.device)
        jsd = torch.zeros((U, L_max), dtype=torch.float32, device=self.device)
        mask = torch.zeros((U, L_max), dtype=torch.bool, device=self.device)
        hs = torch.zeros(U, dtype=torch.bool, device=self.device)
        hm = torch.zeros(U, dtype=torch.bool, device=self.device)
        for i, pid in enumerate(prot_ids):
            s, e = int(self.prot_offsets[pid]), int(self.prot_offsets[pid + 1])
            L = e - s
            site[i, :L] = self.site_flat[s:e].float()
            jsd[i, :L] = self.jsd_flat[s:e].float()
            mask[i, :L] = True
            hs[i] = self.has_site[pid]
            hm[i] = self.has_msa[pid]
        return mask, site, hs, jsd, hm


class FullESM2TopUnfrozen(nn.Module):
    """Differentiable top-4 ESM2-150M layers + final LN with window-chunked forward (Titin-safe!)."""

    def __init__(self, layers_template: nn.ModuleList, final_ln_template: nn.Module):
        super().__init__()
        self.layers = copy.deepcopy(layers_template)
        self.final_ln = copy.deepcopy(final_ln_template)

    def _run_windows(self, win_tensors: List[torch.Tensor], device: torch.device) -> torch.Tensor:
        W = len(win_tensors)
        max_w = max(t.size(0) for t in win_tensors)
        D = win_tensors[0].size(1)
        x = torch.zeros((W, max_w, D), dtype=torch.float32, device=device)
        attn_mask = torch.zeros((W, max_w), dtype=torch.float32, device=device)
        for wi, h_w in enumerate(win_tensors):
            wl = h_w.size(0)
            x[wi, :wl] = h_w.float()
            attn_mask[wi, :wl] = 1.0
        ext_mask = (1.0 - attn_mask[:, None, None, :]) * (-1e9)
        for layer in self.layers:
            out = layer(x, attention_mask=ext_mask)
            x = out[0] if isinstance(out, tuple) else out
        return self.final_ln(x)

    def forward(
        self,
        cache: FullESM2Layer26Cache,
        prot_ids: Sequence[int],
        *,
        max_win_batch: int = 64,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        win_tensors: List[torch.Tensor] = []
        win_meta: List[Tuple[int, int, int]] = []
        for li, pid in enumerate(prot_ids):
            for s, e, h_w in cache.prot_windows[pid]:
                win_tensors.append(h_w)
                win_meta.append((li, s, e))

        # Run windows in sub-batches if W > max_win_batch (guards against 34,350-aa Titin!)
        win_outputs: List[torch.Tensor] = []
        for ws in range(0, len(win_tensors), max_win_batch):
            sub = win_tensors[ws : ws + max_win_batch]
            h_sub = self._run_windows(sub, device)
            for bi in range(len(sub)):
                win_outputs.append(h_sub[bi])

        U = len(prot_ids)
        lens = [cache.prot_lengths[p] for p in prot_ids]
        L_max = max(lens)
        D = win_tensors[0].size(1)

        by_prot: List[List[Tuple[int, int, int]]] = [[] for _ in range(U)]
        for wi, (li, s, e) in enumerate(win_meta):
            by_prot[li].append((wi, s, e))

        per_prot_h: List[torch.Tensor] = []
        per_prot_m: List[torch.Tensor] = []
        for li in range(U):
            L = lens[li]
            wins_p = by_prot[li]
            if len(wins_p) == 1:
                wi, s, e = wins_p[0]
                res_h = win_outputs[wi][1 : 1 + L]
            else:
                acc = torch.zeros((L, D), dtype=win_outputs[0].dtype, device=device)
                cnt = torch.zeros((L, 1), dtype=win_outputs[0].dtype, device=device)
                for wi, s, e in wins_p:
                    wlen = e - s
                    idx = torch.arange(s, e, device=device)
                    acc = acc.index_add(0, idx, win_outputs[wi][1 : 1 + wlen])
                    cnt = cnt.index_add(0, idx, torch.ones((wlen, 1), dtype=acc.dtype, device=device))
                res_h = acc / cnt.clamp_min(1.0)
            if L < L_max:
                pad = torch.zeros((L_max - L, D), dtype=res_h.dtype, device=device)
                res_h = torch.cat([res_h, pad], dim=0)
            m_p = torch.zeros(L_max, dtype=torch.bool, device=device)
            m_p[:L] = True
            per_prot_h.append(res_h)
            per_prot_m.append(m_p)

        return torch.stack(per_prot_h, dim=0), torch.stack(per_prot_m, dim=0)


# ---------------------------------------------------------------------------
# Compact Flat Numpy Tokenizer for 1,001,148 Molecules (~280 MB RAM, ultra-fast!)
# ---------------------------------------------------------------------------
class FlatMolFormerTokenizer:
    def __init__(self, mols_df: pd.DataFrame):
        from transformers import AutoTokenizer

        t0 = time.time()
        snap = str(MODEL_SNAPSHOTS["molformer_xl"])
        tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
        self.pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
        texts = mols_df["canonical_smiles"].tolist()
        n = len(texts)

        id_chunks: List[np.ndarray] = []
        cm_chunks: List[np.ndarray] = []
        lens = np.empty(n, dtype=np.int32)
        for s in range(0, n, 100000):
            e = min(s + 100000, n)
            enc = tok(
                texts[s:e],
                add_special_tokens=True,
                truncation=True,
                max_length=202,
                return_special_tokens_mask=True,
            )
            flat_ids: List[int] = []
            flat_cm: List[bool] = []
            for i_loc, (seq, sp) in enumerate(zip(enc["input_ids"], enc["special_tokens_mask"])):
                lens[s + i_loc] = len(seq)
                flat_ids.extend(seq)
                c = [x == 0 for x in sp]
                if not any(c):
                    c = [True] * len(seq)
                flat_cm.extend(c)
            id_chunks.append(np.asarray(flat_ids, dtype=np.int32))
            cm_chunks.append(np.asarray(flat_cm, dtype=np.bool_))

        self.flat_ids = np.concatenate(id_chunks, axis=0)
        self.flat_cm = np.concatenate(cm_chunks, axis=0)
        self.seq_lens = lens
        self.offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(lens, out=self.offsets[1:])
        self.selfies_lens = mols_df["selfies_len"].to_numpy(dtype=np.int32)
        print(
            f"[FlatMolTok] Pre-tokenized {n:,} canonical SMILES "
            f"(mean={lens.mean():.1f}, p99={np.percentile(lens, 99):.0f}, "
            f"{(self.flat_ids.nbytes + self.flat_cm.nbytes)/1e6:.0f} MB RAM) in {time.time()-t0:.1f}s",
            flush=True,
        )

    def collate(self, mol_ids: Sequence[int], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_arr = np.asarray(mol_ids, dtype=np.int64)
        B = len(m_arr)
        ls = self.seq_lens[m_arr]
        S = int(ls.max())
        ids = np.full((B, S), self.pad_id, dtype=np.int64)
        attn = np.zeros((B, S), dtype=np.int64)
        cm = np.zeros((B, S), dtype=np.bool_)
        offs = self.offsets[m_arr]
        for i in range(B):
            L = int(ls[i])
            st = int(offs[i])
            ids[i, :L] = self.flat_ids[st : st + L]
            attn[i, :L] = 1
            cm[i, :L] = self.flat_cm[st : st + L]
        return (
            torch.from_numpy(ids).to(device, non_blocking=True),
            torch.from_numpy(attn).to(device, non_blocking=True),
            torch.from_numpy(cm).to(device, non_blocking=True),
        )


# ---------------------------------------------------------------------------
# Chunked Protein + Molecule Evaluation (OOM-proof on 1,723 targets & 137k rows!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_full_split(
    prot_enc: FullESM2TopUnfrozen,
    mol_enc: MolFormerAllTokenEncoder,
    head: PocketTokenInteractionModel,
    esm_cache: FullESM2Layer26Cache,
    mol_toks: FlatMolFormerTokenizer,
    df: pd.DataFrame,
    device: torch.device,
    *,
    compute_diagnostics: bool = True,
    platt_abc: Optional[Tuple[float, float, float]] = None,
    oof_platt_folds: int = 0,
    return_raw_arrays: bool = False,
) -> Dict[str, Any]:
    prot_enc.eval()
    mol_enc.eval()
    head.eval()

    # 1) Encode all unique proteins in df in window-budgeted chunks (<= 48 windows/chunk -> OOM-proof!)
    uniq_p = sorted(df["prot_index"].unique().tolist())
    p_to_local = {pid: i for i, pid in enumerate(uniq_p)}
    K = head.cfg.top_k
    H = head.cfg.hid
    U_p = len(uniq_p)

    p_pocket_all = torch.zeros((U_p, K, H), dtype=torch.bfloat16, device=device)
    w_sel_all = torch.zeros((U_p, K), dtype=torch.bfloat16, device=device)
    m_sel_all = torch.zeros((U_p, K), dtype=torch.bool, device=device)
    f_p_all = torch.zeros(U_p, dtype=torch.float32, device=device)

    gate_aucs, site_aucs, cons_corrs = [], [], []
    # Build window-budgeted chunks of uniq_p
    p_chunks: List[List[Tuple[int, int]]] = []  # list of [(local_i, pid)]
    cur_c: List[Tuple[int, int]] = []
    cur_w = 0
    for li, pid in enumerate(uniq_p):
        nw = len(esm_cache.prot_windows[pid])
        if cur_c and cur_w + nw > 48:
            p_chunks.append(cur_c)
            cur_c, cur_w = [], 0
        cur_c.append((li, pid))
        cur_w += nw
    if cur_c:
        p_chunks.append(cur_c)

    for chunk in p_chunks:
        l_ids = [li for li, _ in chunk]
        pids = [pid for _, pid in chunk]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p_raw, _ = prot_enc(esm_cache, pids)
            p_msk, p_site, p_hs, p_jsd, p_hm = esm_cache.gather_aux_targets(pids)
            p_enc = head.encode_proteins_to_pocket_tokens(p_raw, p_msk)
        k_cur = p_enc["p_pocket"].size(1)
        idx_t = torch.tensor(l_ids, dtype=torch.long, device=device)
        p_pocket_all[idx_t, :k_cur] = p_enc["p_pocket"].to(torch.bfloat16)
        w_sel_all[idx_t, :k_cur] = p_enc["w_sel"].to(torch.bfloat16)
        m_sel_all[idx_t, :k_cur] = p_enc["m_sel"]
        f_p_all[idx_t] = p_enc["f_p"].float()

        if compute_diagnostics:
            for ci in range(len(pids)):
                L = int(p_msk[ci].sum().item())
                if bool(p_hs[ci].item()):
                    ys = p_site[ci, :L].cpu().numpy()
                    if 0 < ys.sum() < L:
                        gate_aucs.append(float(roc_auc_score(ys, p_enc["z_gate"][ci, :L].float().cpu().numpy())))
                        site_aucs.append(float(roc_auc_score(ys, p_enc["z_site"][ci, :L].float().cpu().numpy())))
                if bool(p_hm[ci].item()):
                    yt = p_jsd[ci, :L].cpu().numpy()
                    yp = p_enc["c_hat"][ci, :L].float().cpu().numpy()
                    if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
                        cons_corrs.append(float(np.corrcoef(yt, yp)[0, 1]))

    # 2) Score all rows in length-sorted batches of 512 (fast on Blackwell!)
    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    p_swap = _fixed_swap_ids(p_idx)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    n = len(df)
    row_order = np.argsort(mol_toks.seq_lens[m_idx], kind="stable")

    sr_t, sr_s, za_t, fp_t, h_t, h_s = [np.empty(n, dtype=np.float32) for _ in range(6)]
    bs = 512
    for s in range(0, n, bs):
        r_ix = row_order[s : s + bs]
        lp = torch.tensor([p_to_local[int(x)] for x in p_idx[r_ix]], dtype=torch.long, device=device)
        lps = torch.tensor([p_to_local[int(x)] for x in p_swap[r_ix]], dtype=torch.long, device=device)
        ids, attn, cmask = mol_toks.collate(m_idx[r_ix].tolist(), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mtok, mmsk = mol_enc(ids, attn, cmask)
            m_enc = head.encode_molecules_tokens(mtok, mmsk)
            hv_t, _ = head.score_interaction(
                p_pocket_all[lp], w_sel_all[lp], m_sel_all[lp], m_enc["m_hid"], m_enc["m_mask"]
            )
            hv_s, _ = head.score_interaction(
                p_pocket_all[lps], w_sel_all[lps], m_sel_all[lps], m_enc["m_hid"], m_enc["m_mask"]
            )
            out_t = head.combine_scores(hv_t, m_enc["g_m"], f_p_all[lp])
            out_s = head.combine_scores(hv_s, m_enc["g_m"], f_p_all[lps])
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
    elif oof_platt_folds >= 2:
        # Strict assay-grouped K-fold OOF Platt calibration (zero leakage on val!)
        gids = df["group_id"].to_numpy()
        uniq_g = np.unique(gids)
        rng_p = np.random.default_rng(SEED + 77)
        g_folds = np.array_split(rng_p.permutation(uniq_g), oof_platt_folds)
        g_to_f = {g: fi for fi, arr in enumerate(g_folds) for g in arr}
        row_f = np.array([g_to_f[g] for g in gids], dtype=np.int32)
        yb = df["binary_label"].to_numpy()
        z_oof = np.empty(n, dtype=np.float32)
        for fi in range(oof_platt_folds):
            tr_m = row_f != fi
            va_m = row_f == fi
            a, c, b = fit_monotonic_platt_calibrator(sr_t[tr_m], fp_t[tr_m], yb[tr_m])
            z_oof[va_m] = (a * sr_t[va_m] + c * fp_t[va_m] + b).astype(np.float32)
        cal_m = evaluate_dual_metrics(df, sr_t, sr_s, z_oof)
        metrics["binary_calibrated"] = dict(cal_m["binary"])
        metrics["binary_calibrated"]["oof_folds"] = oof_platt_folds
        metrics["binary_calibrated"]["z_cal_macro_spearman"] = cal_m["ranking"]["z_act_macro_spearman"]

    if compute_diagnostics:
        metrics.update(_compute_slices(df, sr_t, sr_s, esm_cache.prot_lengths, mol_toks.selfies_lens))
        metrics["pocket_diagnostics"] = {
            "gate_uniprot_site_auroc": float(np.mean(gate_aucs)) if gate_aucs else None,
            "site_head_uniprot_auroc": float(np.mean(site_aucs)) if site_aucs else None,
            "cons_head_msa_pearson": float(np.mean(cons_corrs)) if cons_corrs else None,
            "n_site_targets": len(site_aucs),
            "n_msa_targets": len(cons_corrs),
        }
        if "in_val_sub_1084" in df.columns:
            sub_m = df["in_val_sub_1084"].to_numpy(dtype=bool)
            if sub_m.sum() > 0:
                sub_df = df[sub_m].reset_index(drop=True)
                sub_cal = None
                if platt_abc is not None:
                    a, c, b = platt_abc
                    sub_cal = (a * sr_t[sub_m] + c * fp_t[sub_m] + b).astype(np.float32)
                elif oof_platt_folds >= 2:
                    sub_cal = z_oof[sub_m]
                sub_eval = evaluate_dual_metrics(
                    sub_df, sr_t[sub_m], sr_s[sub_m],
                    sub_cal if sub_cal is not None else za_t[sub_m],
                    h_only_true=h_t[sub_m], h_only_swap=h_s[sub_m],
                )
                metrics["val_sub_1084_slice"] = sub_eval

    if return_raw_arrays:
        metrics["_raw"] = {"s_rank": sr_t, "f_p": fp_t, "z_act": za_t}
    return metrics


# ---------------------------------------------------------------------------
# Evaluate Archived M012 ep6 Checkpoint on Full Held-Out Test Set (30s on GPU!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_m012_ckpt_on_test(
    proteins_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: torch.device,
) -> Dict[str, Any]:
    """Loads read-only M012 ep6 checkpoint-5262 and scores full Split B test.parquet."""
    sys.path.insert(0, str(ARCHIVE_REPO / "RewardModel"))
    from common import DATA_DIR
    from reward_model.model import RewardModel
    from transformers import AutoTokenizer

    t0 = time.time()
    print(f"[M012 Test Eval] Loading read-only checkpoint {M012_CKPT_EP6}...", flush=True)
    # Load config and rewrite HF names to local offline snapshots so zero network is needed!
    cfg_raw = json.loads((M012_CKPT_EP6 / "config.json").read_text())
    from reward_model.model import RewardModelConfig
    cfg_raw["protein_model_name_or_path"] = str(MODEL_SNAPSHOTS["esm2_35m"])
    cfg_raw["molecule_model_name_or_path"] = str(MODEL_SNAPSHOTS["selformer"])
    cfg = RewardModelConfig(**{k: v for k, v in cfg_raw.items() if k in RewardModelConfig.__dataclass_fields__})
    model = RewardModel(cfg).to(device)
    state = torch.load(M012_CKPT_EP6 / "pytorch_model.bin", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[M012 Test Eval] Loaded weights (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    model.eval()

    # Load raw test selfies directly from read-only DATA_DIR/test.parquet aligned by row order
    raw_te = pd.read_parquet(DATA_DIR / "test.parquet", columns=["compound_id", "compound_selfies"])
    assert (raw_te["compound_id"].to_numpy() == test_df["compound_id"].to_numpy()).all()

    p_tok = AutoTokenizer.from_pretrained(str(MODEL_SNAPSHOTS["esm2_35m"]), local_files_only=True)
    m_tok = AutoTokenizer.from_pretrained(str(MODEL_SNAPSHOTS["selformer"]), local_files_only=True)
    p_pad = int(p_tok.pad_token_id if p_tok.pad_token_id is not None else 1)
    m_pad = int(m_tok.pad_token_id if m_tok.pad_token_id is not None else 1)

    uniq_p = sorted(test_df["prot_index"].unique().tolist())
    p_seqs = proteins_df.set_index("prot_index").loc[uniq_p, "protein_sequence"].tolist()
    p_enc = p_tok(p_seqs, add_special_tokens=True, truncation=True, max_length=1024)["input_ids"]
    p_map = dict(zip(uniq_p, p_enc))

    m_enc = m_tok(raw_te["compound_selfies"].tolist(), add_special_tokens=True, truncation=True, max_length=256)["input_ids"]
    m_lens = np.array([len(x) for x in m_enc], dtype=np.int32)

    p_idx = test_df["prot_index"].to_numpy(dtype=np.int64)
    p_swap = _fixed_swap_ids(p_idx)
    n = len(test_df)
    order = np.argsort(m_lens, kind="stable")

    sr_t, sr_s, za_t = [np.empty(n, dtype=np.float32) for _ in range(3)]
    bs = 128

    def _pad_ids(seqs_list: List[List[int]], pad_val: int) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(seqs_list)
        S = max(len(x) for x in seqs_list)
        ids = torch.full((B, S), pad_val, dtype=torch.long)
        attn = torch.zeros((B, S), dtype=torch.long)
        for i, sq in enumerate(seqs_list):
            ids[i, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            attn[i, : len(sq)] = 1
        return ids.to(device, non_blocking=True), attn.to(device, non_blocking=True)

    for s in range(0, n, bs):
        r_ix = order[s : s + bs]
        m_ids, m_attn = _pad_ids([m_enc[i] for i in r_ix], m_pad)
        pt_ids, pt_attn = _pad_ids([p_map[int(p_idx[i])] for i in r_ix], p_pad)
        ps_ids, ps_attn = _pad_ids([p_map[int(p_swap[i])] for i in r_ix], p_pad)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ot = model(protein_input_ids=pt_ids, molecule_input_ids=m_ids, protein_attention_mask=pt_attn, molecule_attention_mask=m_attn)
            os_ = model(protein_input_ids=ps_ids, molecule_input_ids=m_ids, protein_attention_mask=ps_attn, molecule_attention_mask=m_attn)
        sr_t[r_ix] = ot.ranking_score.float().cpu().numpy()
        za_t[r_ix] = ot.activity_logits.float().cpu().numpy()
        sr_s[r_ix] = os_.ranking_score.float().cpu().numpy()

    res = evaluate_dual_metrics(test_df, sr_t, sr_s, za_t)
    print(f"[M012 Test Eval] Done in {time.time()-t0:.1f}s!", flush=True)
    del model, state
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _encode_proteins_safe_train(
    prot_enc: FullESM2TopUnfrozen,
    head: PocketTokenInteractionModel,
    esm_cache: FullESM2Layer26Cache,
    uniq_p: Sequence[int],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Encode unique batch proteins + compute pocket aux losses without giant-protein padding spikes."""
    # Group proteins so len(chunk) * max_L(chunk) <= 80_000 (keeps 34,350-aa Titin solo & safe!)
    indexed = sorted(enumerate(uniq_p), key=lambda t: esm_cache.prot_lengths[t[1]])
    chunks: List[List[Tuple[int, int]]] = []
    cur: List[Tuple[int, int]] = []
    for item in indexed:
        L = esm_cache.prot_lengths[item[1]]
        if cur and (len(cur) + 1) * L > 80_000:
            chunks.append(cur)
            cur = []
        cur.append(item)
    if cur:
        chunks.append(cur)

    if len(chunks) == 1:
        p_msk, p_site, p_hs, p_jsd, p_hm = esm_cache.gather_aux_targets(uniq_p)
        p_raw, _ = prot_enc(esm_cache, uniq_p)
        p_enc = head.encode_proteins_to_pocket_tokens(p_raw, p_msk)
        ls, lc = pocket_auxiliary_losses(p_enc, p_msk, p_site, p_hs, p_jsd, p_hm)
        return p_enc, ls, lc

    U = len(uniq_p)
    K = head.cfg.top_k
    H = head.cfg.hid
    dev = esm_cache.device
    # Collect chunk outputs and scatter cleanly into original uniq_p order (differentiable!)
    p_pockets: List[Optional[torch.Tensor]] = [None] * U
    w_sels: List[Optional[torch.Tensor]] = [None] * U
    m_sels: List[Optional[torch.Tensor]] = [None] * U
    f_ps: List[Optional[torch.Tensor]] = [None] * U
    f_p_dets: List[Optional[torch.Tensor]] = [None] * U
    f_p_softs: List[Optional[torch.Tensor]] = [None] * U
    ls_terms, lc_terms = [], []

    for ch in chunks:
        c_pids = [pid for _, pid in ch]
        p_msk, p_site, p_hs, p_jsd, p_hm = esm_cache.gather_aux_targets(c_pids)
        p_raw, _ = prot_enc(esm_cache, c_pids)
        pe = head.encode_proteins_to_pocket_tokens(p_raw, p_msk)
        ls_c, lc_c = pocket_auxiliary_losses(pe, p_msk, p_site, p_hs, p_jsd, p_hm)
        if p_hs.any():
            ls_terms.append(ls_c)
        if p_hm.any():
            lc_terms.append(lc_c)
        k_c = pe["p_pocket"].size(1)
        for ci, (orig_i, _) in enumerate(ch):
            pp = pe["p_pocket"][ci]
            ws = pe["w_sel"][ci]
            ms = pe["m_sel"][ci]
            if k_c < K:
                pp = F.pad(pp, (0, 0, 0, K - k_c))
                ws = F.pad(ws, (0, K - k_c))
                ms = F.pad(ms, (0, K - k_c), value=False)
            p_pockets[orig_i] = pp
            w_sels[orig_i] = ws
            m_sels[orig_i] = ms
            f_ps[orig_i] = pe["f_p"][ci]
            f_p_dets[orig_i] = pe["f_p_detached"][ci]
            f_p_softs[orig_i] = pe["f_p_soft"][ci]

    merged = {
        "p_pocket": torch.stack(p_pockets, dim=0),
        "w_sel": torch.stack(w_sels, dim=0),
        "m_sel": torch.stack(m_sels, dim=0),
        "f_p": torch.stack(f_ps, dim=0),
        "f_p_detached": torch.stack(f_p_dets, dim=0),
        "f_p_soft": torch.stack(f_p_softs, dim=0),
    }
    zero = merged["f_p"].sum() * 0.0
    loss_site = torch.stack(ls_terms).mean() if ls_terms else zero
    loss_cons = torch.stack(lc_terms).mean() if lc_terms else zero
    return merged, loss_site, loss_cons


# ---------------------------------------------------------------------------
# Full 1.68M Training Loop
# ---------------------------------------------------------------------------
def train_full_1p68m(
    name: str,
    adapt_mode: str,
    esm_cache: FullESM2Layer26Cache,
    mol_toks: FlatMolFormerTokenizer,
    tr_elig: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    device: torch.device,
    *,
    batch_assays: int = 32,
    max_epochs: int = 15,
    patience: int = 5,
    lr_head: float = 6e-4,
    lr_prot: float = 3.5e-5,
    lr_mol: float = 3.5e-5,
    seed: int = SEED,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    assays = _prepare_assay_list(tr_elig)
    known_pos = _build_known_positive_table(tr_elig)

    prot_enc = esm_cache.make_top_module()
    mol_enc = MolFormerAllTokenEncoder(adapt_mode, max_content=192).to(device)
    cfg = PocketTokenConfig(
        top_k=128,
        interaction_mode="ban_maxsim",
        factorized=True,
        dropout=0.25,
        g_dropout=0.20,
        gate_aux_mode="rep_only",
        ban_gate_bias=False,
        use_full_prot_druggability=True,
        independent_g_proj=True,
        hard_druggability_mlp=True,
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

    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr_head, "weight_decay": 2e-2},
            {"params": g_params, "lr": lr_head, "weight_decay": 2e-2},
            {"params": prot_params, "lr": lr_prot, "weight_decay": 5e-2},
            {"params": mol_params, "lr": lr_mol, "weight_decay": 5e-2},
        ]
    )

    n_assays = len(assays)
    steps_per_ep = math.ceil(n_assays / batch_assays)
    total_steps = steps_per_ep * max_epochs
    warmup_steps = min(steps_per_ep, 800)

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
    best_val, best_ep, best_snap, wait = -999.0, 0, None, 0
    ep_curve: List[Dict[str, float]] = []
    t0 = time.time()

    # Fast validation subset (all eligible rows of val_full -> 125,988 rows / 3,969 assays) for epoch selection
    va_elig = va_df[va_df["is_eligible_assay"]].reset_index(drop=True)

    for ep in range(1, max_epochs + 1):
        prot_enc.train()
        mol_enc.train()
        head.train()
        order = rng.permutation(n_assays)
        ep_t0 = time.time()

        for start in range(0, n_assays, batch_assays):
            batch = [assays[i] for i in order[start : start + batch_assays]]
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

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_enc, loss_site, loss_cons = _encode_proteins_safe_train(prot_enc, head, esm_cache, uniq_p)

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
                out = head.combine_scores(
                    hv,
                    m_enc["g_m"],
                    p_enc["f_p_detached"][loc_p],
                    f_p_soft=p_enc["f_p_soft"][loc_p],
                    detach_bin_anchor=True,
                )

                loss_r = soft_pairwise_assay_loss(out["s_rank"].float(), yi, lens, noise_temp=0.77)
                loss_b = anchored_binary_loss(
                    out["z_act"].float(), bi, yi,
                    bce_mode="dual_detached", z_soft=out["z_soft"].float(), noise_temp=0.77,
                )
                loss_xprot = _compute_post_fusion_xprot_loss(
                    head, p_enc, m_enc, uniq_p, loc_p, mol_ids_np, y_np, owner_np,
                    known_pos, rng, device, xprot_temp=0.3,
                    max_m2p_anchors=48, max_p2m_anchors=32,
                )
                total_loss = loss_r + 0.5 * loss_b + 0.3 * loss_xprot + 0.25 * loss_site + 0.40 * loss_cons

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
            opt.step()
            sched.step()

        # Evaluate on FULL Split B val (3,969 eligible assays!) — same selection criterion as M012!
        vm = evaluate_full_split(prot_enc, mol_enc, head, esm_cache, mol_toks, va_elig, device, compute_diagnostics=False)
        v_rho = vm["ranking"]["true"]["macro_spearman"]
        v_wrho = vm["ranking"]["true"]["weighted_spearman"]
        v_drop = vm["ranking"]["protein_drop"]
        v_gauc = vm["binary"]["global_roc_auc"]
        v_wauc = vm["binary"]["within_assay_roc_auc"]
        ep_curve.append({
            "epoch": ep, "val_macro": v_rho, "val_weighted": v_wrho,
            "val_drop": v_drop, "val_gauc": v_gauc, "val_wauc": v_wauc, "sec": time.time() - ep_t0,
        })
        print(
            f"    [{name}] ep={ep:2d}/{max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"FULL_VAL(3969): rho={v_rho:.4f} w_rho={v_wrho:.4f} Δ={v_drop:+.4f} gAUC={v_gauc:.4f} wAUC={v_wauc:.4f}",
            flush=True,
        )
        if v_rho > best_val + 1e-4:
            best_val, best_ep, wait = v_rho, ep, 0
            best_snap = _snap()
        else:
            wait += 1
            if wait >= patience:
                break

    assert best_snap is not None
    _load(best_snap)

    # Final comprehensive evaluation on FULL val (with 5-fold assay-grouped OOF Platt + val_sub_1084 slice!)
    print(f"  [{name}] Evaluating best epoch={best_ep} on FULL val (136,957 rows) & UNTOUCHED test (136,956 rows)...", flush=True)
    val_full_res = evaluate_full_split(
        prot_enc, mol_enc, head, esm_cache, mol_toks, va_df, device,
        compute_diagnostics=True, oof_platt_folds=5, return_raw_arrays=True,
    )
    # Fit 3-scalar monotonic Platt calibrator ONCE on FULL val -> apply UNTOUCHED to FULL test!
    platt_val_abc = fit_monotonic_platt_calibrator(
        val_full_res["_raw"]["s_rank"], val_full_res["_raw"]["f_p"], va_df["binary_label"].to_numpy()
    )
    del val_full_res["_raw"]

    test_full_res = evaluate_full_split(
        prot_enc, mol_enc, head, esm_cache, mol_toks, te_df, device,
        compute_diagnostics=True, platt_abc=platt_val_abc,
    )

    out_bundle = {
        "val_full": val_full_res,
        "test_full": test_full_res,
        "meta": {
            "name": name,
            "adapt_mode": adapt_mode,
            "cfg": asdict(cfg),
            "batch_assays": batch_assays,
            "lrs": {"head": lr_head, "prot": lr_prot, "mol": lr_mol},
            "best_epoch": best_ep,
            "best_val_elig_macro": best_val,
            "platt_val_abc": list(platt_val_abc),
            "epoch_curve": ep_curve,
            "seconds": time.time() - t0,
        },
    }
    del prot_enc, mol_enc, head, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return out_bundle, best_snap


def _fmt_full(tag: str, r: Dict[str, Any]) -> str:
    rk = r["ranking"]
    bn = r["binary"]
    bc = r.get("binary_calibrated", {})
    pk = r.get("pocket_diagnostics", {})
    def _f(v: Any) -> float:
        return float("nan") if v is None else float(v)
    return (
        f"  [{tag:30s}] rho={rk['true']['macro_spearman']:.4f} w_rho={rk['true']['weighted_spearman']:.4f} "
        f"swap={rk['swapped']['macro_spearman']:.4f} Δ={rk['protein_drop']:+.4f} "
        f"z_rk={rk['z_act_macro_spearman']:.4f} (Δh={_f(rk.get('h_only_protein_drop')):+.4f}) | "
        f"gAUC={bn['global_roc_auc']:.4f} wAUC={bn['within_assay_roc_auc']:.4f}(Δw={bn['within_assay_auc_drop']:+.4f}) "
        f"cal(AUC={_f(bc.get('global_roc_auc')):.4f} LL={_f(bc.get('log_loss')):.4f} Br={_f(bc.get('brier')):.4f}) "
        f"| gateAUC={_f(pk.get('gate_uniprot_site_auroc')):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--arm", choices=["6a_top4", "6b_lora12", "m012_test_only"], required=True)
    parser.add_argument("--out-name", required=True)
    args = parser.parse_args()

    assert_gpu_free(args.gpu)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu), f"Launch with CUDA_VISIBLE_DEVICES={args.gpu}"
    device = torch.device("cuda:0")
    t_all = time.time()

    proteins_df = pd.read_parquet(FULL_DIR / "proteins_full.parquet")
    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet")
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet")
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet")
    mols_df = pd.read_parquet(FULL_DIR / "molecules_full.parquet")
    tr_elig = tr_df[tr_df["is_eligible_assay"]].reset_index(drop=True)

    # Exact M012 ep6 reference on FULL val (3,969 eligible assays + all 136,957 rows!)
    m012_val_full = evaluate_dual_metrics(
        va_df,
        va_df["m012_ranking_score"].to_numpy(),
        va_df["m012_shuffled_score"].to_numpy(),
        va_df["m012_activity_logits"].to_numpy(),
    )
    sub_m = va_df["in_val_sub_1084"].to_numpy(dtype=bool)
    m012_val_1084 = evaluate_dual_metrics(
        va_df[sub_m].reset_index(drop=True),
        va_df["m012_ranking_score"].to_numpy()[sub_m],
        va_df["m012_shuffled_score"].to_numpy()[sub_m],
        va_df["m012_activity_logits"].to_numpy()[sub_m],
    )
    print("=== [Reference] M012 ep6 on FULL Split B val (3,969 assays / 136,957 rows) ===", flush=True)
    print(_fmt_full("M012_ep6_FULL_VAL", m012_val_full), flush=True)
    print(_fmt_full("M012_ep6_VAL_SUB_1084", m012_val_1084), flush=True)

    out_path = FULL_DIR / args.out_name
    if args.arm == "m012_test_only":
        m012_test = evaluate_m012_ckpt_on_test(proteins_df, te_df, device)
        print(_fmt_full("M012_ep6_FULL_TEST", m012_test), flush=True)
        write_json(out_path, {
            "m012_val_full": m012_val_full,
            "m012_val_sub_1084": m012_val_1084,
            "m012_test_full": m012_test,
        })
        return

    esm_cache = FullESM2Layer26Cache(device, split_layer=26)
    mol_toks = FlatMolFormerTokenizer(mols_df)

    if args.arm == "6a_top4":
        bundle, snap = train_full_1p68m(
            "6a_full1p68M_top4_K128", "top4", esm_cache, mol_toks,
            tr_elig, va_df, te_df, device,
            batch_assays=32, max_epochs=14, patience=5,
            lr_head=6e-4, lr_prot=3.5e-5, lr_mol=3.5e-5,
        )
    else:
        bundle, snap = train_full_1p68m(
            "6b_full1p68M_lora12_K128", "lora12", esm_cache, mol_toks,
            tr_elig, va_df, te_df, device,
            batch_assays=32, max_epochs=15, patience=5,
            lr_head=6e-4, lr_prot=3.5e-5, lr_mol=1e-4,
        )

    print("\n=== [FINAL FULL 1.68M EVALUATION] ===", flush=True)
    print(_fmt_full(f"{args.arm}_FULL_VAL", bundle["val_full"]), flush=True)
    if "val_sub_1084_slice" in bundle["val_full"]:
        print(_fmt_full(f"{args.arm}_VAL_SUB_1084", bundle["val_full"]["val_sub_1084_slice"]), flush=True)
    print(_fmt_full(f"{args.arm}_FULL_TEST", bundle["test_full"]), flush=True)

    torch.save(
        {"arm": args.arm, "meta": bundle["meta"], "trainable_state": snap},
        FULL_DIR / f"best_{args.arm}.pt",
    )
    write_json(out_path, {
        "m012_val_full": m012_val_full,
        "m012_val_sub_1084": m012_val_1084,
        "result": bundle,
        "total_elapsed_seconds": time.time() - t_all,
    })
    print(f"\n[STAGE 6 {args.arm} COMPLETE] in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
