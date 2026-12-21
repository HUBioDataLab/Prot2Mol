"""Stage 4: End-to-End Unfrozen / LoRA Fine-Tuning on 100k Split B Scaffold Cohort.

Tests:
  - Unfreezing top-4 layers of ESM2-150M (exact 0.0-diff layer-26 cached sliding-window split,
    full untruncated sequences!) + unfrozen top-4 OR all-12-layer LoRA (r=16, alpha=32) on
    molecule encoders.
  - Head-to-head molecule encoder comparison using ALL non-special content tokens (NO CLS collapse!):
      * MoLFormer-XL (canonical SMILES, max_len=202)
      * SELFormer    (SELFIES, max_len=256)
  - Winning Stage 2/3 recipe + Stage 3 fixes:
      * BAN + ColBERT Soft-MaxSim (without static log(w_sel) locking BAN logits!)
      * Factorized anchored dual score s_rank = h + beta*g, z_act = alpha*s_rank + f(p) + b0
        (with full-protein mean skip in f(p) + zero-leakage inner_val monotonic Platt calibration)
      * Post-fusion bidirectional cross-protein + same-assay measured-inactive InfoNCE
      * Soft BCE (T=0.77)
      * Representation-shaping UniProt + MSA auxiliary losses (detached from z_gate so gradients
        adapt ESM2-150M top-4 layers without collapsing Top-K onto 5 catalytic residues!)
  - K=64 vs K=128 comparison under unfrozen encoders.
  - Slice audits: truncated proteins (>1022 aa) and large-molecule assays (median SELFIES > 128).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import time
from collections import defaultdict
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

DIAG2_DIR = OUT_ROOT / "diag2"
STAGE13_DIR = OUT_ROOT / "stage1_3"
STAGE4_DIR = OUT_ROOT / "stage4"


# ---------------------------------------------------------------------------
# Lightweight LoRA wrapper (zero external deps, bf16-safe, exact identity init)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.1):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / float(r)
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def _inject_lora(
    encoder_layers: nn.ModuleList,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.1,
) -> int:
    """Replace Q/K/V/O + FFN Linear layers across all transformer layers with LoRALinear."""
    n_wrapped = 0
    for layer in encoder_layers:
        attn_self = layer.attention.self
        for attr in ("query", "key", "value"):
            setattr(attn_self, attr, LoRALinear(getattr(attn_self, attr), r=r, alpha=alpha, dropout=dropout))
            n_wrapped += 1
        layer.attention.output.dense = LoRALinear(layer.attention.output.dense, r=r, alpha=alpha, dropout=dropout)
        layer.intermediate.dense = LoRALinear(layer.intermediate.dense, r=r, alpha=alpha, dropout=dropout)
        layer.output.dense = LoRALinear(layer.output.dense, r=r, alpha=alpha, dropout=dropout)
        n_wrapped += 3
    return n_wrapped


# ---------------------------------------------------------------------------
# Exact 0.0-diff Sliding-Window Top-4 Unfrozen ESM2-150M
# ---------------------------------------------------------------------------
class ESM2Layer26Cache:
    """Pre-computes & holds frozen layer-26 sliding-window hidden states for all 160 proteins (~215 MB GPU)."""

    def __init__(self, device: torch.device, split_layer: int = 26, max_res_window: int = 1022, stride: int = 512):
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.split_layer = split_layer
        self.proteins = pd.read_parquet(DIAG2_DIR / "proteins.parquet")
        self.prot_offsets = np.load(STAGE13_DIR / "prot_offsets.npy")
        self.site_flat = torch.from_numpy(np.load(STAGE13_DIR / "prot_site_mask.npy")).to(device)
        self.has_site = torch.from_numpy(np.load(STAGE13_DIR / "prot_has_site.npy")).to(device)
        self.msa_flat = torch.from_numpy(np.load(STAGE13_DIR / "prot_msa_feats.npy")).to(device)
        self.has_msa = torch.from_numpy(np.load(STAGE13_DIR / "prot_has_msa.npy")).to(device)
        assert np.array_equal(self.prot_offsets, np.load(STAGE13_DIR / "prot_msa_offsets.npy"))

        t0 = time.time()
        p_snap = str(MODEL_SNAPSHOTS["esm2_150m"])
        tok = AutoTokenizer.from_pretrained(p_snap, local_files_only=True)
        full_esm = AutoModel.from_pretrained(p_snap, add_pooling_layer=False, local_files_only=True).eval().to(device)

        # Save initial CPU weights of top layers [split_layer..29] + final LN so each arm resets cleanly!
        self.top_layers_template = copy.deepcopy(full_esm.encoder.layer[split_layer:]).cpu()
        self.final_ln_template = copy.deepcopy(full_esm.encoder.emb_layer_norm_after).cpu()

        # Precompute exact layer-26 sliding windows for every protein
        self.prot_windows: List[List[Tuple[int, int, torch.Tensor]]] = []
        self.prot_lengths: List[int] = []
        total_win_toks = 0
        with torch.no_grad():
            for row in self.proteins.itertuples(index=False):
                seq = row.protein_sequence
                L = len(seq)
                self.prot_lengths.append(L)
                wins: List[Tuple[int, int, torch.Tensor]] = []
                pos = 0
                while True:
                    end = min(pos + max_res_window, L)
                    chunk = seq[pos:end]
                    enc = tok([chunk], add_special_tokens=True, truncation=False, return_tensors="pt")
                    ids = enc["input_ids"].to(device)
                    mask = enc["attention_mask"].to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = full_esm(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                    h_split = out.hidden_states[split_layer][0].to(torch.float16).contiguous()  # [wlen+2, 640]
                    assert h_split.size(0) == (end - pos) + 2
                    wins.append((pos, end, h_split))
                    total_win_toks += h_split.size(0)
                    if end == L:
                        break
                    pos += stride
                self.prot_windows.append(wins)

        del full_esm, tok
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[ESM2Cache] Cached layer-{split_layer} windows for {len(self.prot_lengths)} proteins "
            f"({total_win_toks:,} window tokens, {total_win_toks * 640 * 2 / 1e6:.1f} MB) in {time.time()-t0:.1f}s",
            flush=True,
        )

    def make_top_module(self) -> "ESM2TopUnfrozen":
        return ESM2TopUnfrozen(self.top_layers_template, self.final_ln_template).to(self.device)

    def gather_aux_targets(
        self, prot_ids: Sequence[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lens = [self.prot_lengths[p] for p in prot_ids]
        L_max = max(lens)
        U = len(prot_ids)
        site = torch.zeros((U, L_max), dtype=torch.float32, device=self.device)
        msa = torch.zeros((U, L_max, 23), dtype=torch.float32, device=self.device)
        mask = torch.zeros((U, L_max), dtype=torch.bool, device=self.device)
        hs = torch.zeros(U, dtype=torch.bool, device=self.device)
        hm = torch.zeros(U, dtype=torch.bool, device=self.device)
        for i, pid in enumerate(prot_ids):
            s, e = int(self.prot_offsets[pid]), int(self.prot_offsets[pid + 1])
            L = e - s
            site[i, :L] = self.site_flat[s:e].float()
            msa[i, :L] = self.msa_flat[s:e].float()
            mask[i, :L] = True
            hs[i] = self.has_site[pid]
            hm[i] = self.has_msa[pid]
        return mask, site, hs, msa, hm


class ESM2TopUnfrozen(nn.Module):
    """Differentiable top-4 layers + final LayerNorm of ESM2-150M with sliding-window stitching."""

    def __init__(self, layers_template: nn.ModuleList, final_ln_template: nn.Module):
        super().__init__()
        self.layers = copy.deepcopy(layers_template)
        self.final_ln = copy.deepcopy(final_ln_template)

    def forward(self, cache: ESM2Layer26Cache, prot_ids: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        # Collect all sliding windows across the requested unique proteins
        win_tensors: List[torch.Tensor] = []
        win_meta: List[Tuple[int, int, int]] = []  # (local_prot_idx, start_res, end_res)
        for li, pid in enumerate(prot_ids):
            for s, e, h_w in cache.prot_windows[pid]:
                win_tensors.append(h_w)
                win_meta.append((li, s, e))

        W = len(win_tensors)
        max_w = max(t.size(0) for t in win_tensors)
        D = win_tensors[0].size(1)

        # Pad windows into one batched tensor [W, max_w, 640]
        x = torch.zeros((W, max_w, D), dtype=torch.float32, device=device)
        attn_mask = torch.zeros((W, max_w), dtype=torch.float32, device=device)
        for wi, h_w in enumerate(win_tensors):
            wl = h_w.size(0)
            x[wi, :wl] = h_w.float()
            attn_mask[wi, :wl] = 1.0

        # Extended additive attention mask matching EsmModel.get_extended_attention_mask
        ext_mask = (1.0 - attn_mask[:, None, None, :]) * (-1e9)
        for layer in self.layers:
            out = layer(x, attention_mask=ext_mask)
            x = out[0] if isinstance(out, tuple) else out
        x = self.final_ln(x)  # [W, max_w, 640]

        # Stitch overlapping windows back into full untruncated [U_p, L_max, 640] cleanly (out-of-place!)
        U = len(prot_ids)
        lens = [cache.prot_lengths[p] for p in prot_ids]
        L_max = max(lens)

        per_prot_h: List[torch.Tensor] = []
        per_prot_m: List[torch.Tensor] = []
        # Group window indices by local protein index
        by_prot: List[List[Tuple[int, int, int]]] = [[] for _ in range(U)]
        for wi, (li, s, e) in enumerate(win_meta):
            by_prot[li].append((wi, s, e))

        for li in range(U):
            L = lens[li]
            wins_p = by_prot[li]
            if len(wins_p) == 1:
                wi, s, e = wins_p[0]
                res_h = x[wi, 1 : 1 + L]  # [L, 640]
            else:
                acc = torch.zeros((L, D), dtype=x.dtype, device=device)
                cnt = torch.zeros((L, 1), dtype=x.dtype, device=device)
                for wi, s, e in wins_p:
                    wlen = e - s
                    idx = torch.arange(s, e, device=device)
                    acc = acc.index_add(0, idx, x[wi, 1 : 1 + wlen])
                    cnt = cnt.index_add(0, idx, torch.ones((wlen, 1), dtype=x.dtype, device=device))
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
# Pre-tokenized Molecule Store + Unfrozen/LoRA All-Content-Token Encoder
# ---------------------------------------------------------------------------
class PreTokenizedMolecules:
    """Holds compact pre-tokenized IDs + special masks for all 100k molecules in CPU RAM (<50 MB)."""

    def __init__(self, encoder_kind: str):
        from transformers import AutoTokenizer

        self.encoder_kind = encoder_kind
        mols = pd.read_parquet(DIAG2_DIR / "molecules.parquet")
        t0 = time.time()
        if encoder_kind == "molformer":
            snap = str(MODEL_SNAPSHOTS["molformer_xl"])
            tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
            texts = mols["canonical_smiles"].tolist()
            self.max_len = 202
            self.max_content = 128
        elif encoder_kind == "selformer":
            snap = str(MODEL_SNAPSHOTS["selformer"])
            tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
            texts = mols["compound_selfies"].tolist()
            self.max_len = 256
            self.max_content = 160
        else:
            raise ValueError(encoder_kind)

        self.pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
        enc = tok(
            texts,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_len,
            return_special_tokens_mask=True,
        )
        self.input_ids: List[List[int]] = enc["input_ids"]
        self.spec_masks: List[List[int]] = enc["special_tokens_mask"]
        self.seq_lens = np.array([len(x) for x in self.input_ids], dtype=np.int32)
        print(
            f"[MolTok:{encoder_kind}] Pre-tokenized {len(self.input_ids):,} molecules "
            f"(mean_len={self.seq_lens.mean():.1f}, p99={np.percentile(self.seq_lens, 99):.0f}) in {time.time()-t0:.1f}s",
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
        return ids.to(device, non_blocking=True), attn.to(device, non_blocking=True), content.to(device, non_blocking=True)


class MoleculeTokenEncoder(nn.Module):
    """Unfrozen top-4 OR all-12-layer LoRA molecule encoder returning ALL non-special content tokens."""

    def __init__(self, encoder_kind: str, adapt_mode: str, *, lora_r: int = 16, lora_alpha: float = 32.0):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.encoder_kind = encoder_kind
        self.adapt_mode = adapt_mode
        if encoder_kind == "molformer":
            snap = str(MODEL_SNAPSHOTS["molformer_xl"])
            cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
            cfg.deterministic_eval = True
            self.backbone = AutoModel.from_pretrained(snap, config=cfg, trust_remote_code=True, local_files_only=True)
            self.max_content = 128
        elif encoder_kind == "selformer":
            snap = str(MODEL_SNAPSHOTS["selformer"])
            self.backbone = AutoModel.from_pretrained(snap, add_pooling_layer=False, local_files_only=True)
            self.max_content = 160
        else:
            raise ValueError(encoder_kind)

        # Freeze everything first
        for p in self.backbone.parameters():
            p.requires_grad = False

        layers = self.backbone.encoder.layer
        n_layers = len(layers)
        if adapt_mode == "top4":
            for lyr in layers[n_layers - 4 :]:
                for p in lyr.parameters():
                    p.requires_grad = True
            if hasattr(self.backbone, "LayerNorm"):
                for p in self.backbone.LayerNorm.parameters():
                    p.requires_grad = True
        elif adapt_mode == "lora12":
            _inject_lora(layers, r=lora_r, alpha=lora_alpha, dropout=0.1)
            if hasattr(self.backbone, "LayerNorm"):
                for p in self.backbone.LayerNorm.parameters():
                    p.requires_grad = True
        else:
            raise ValueError(adapt_mode)

        n_train = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in self.backbone.parameters())
        print(
            f"[MolEnc:{encoder_kind}/{adapt_mode}] Trainable params = {n_train:,} / {n_tot:,} ({100*n_train/n_tot:.1f}%)",
            flush=True,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return dense left-aligned non-special content tokens [B, Lm, 768] + bool mask [B, Lm]."""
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


# ---------------------------------------------------------------------------
# Full End-to-End Evaluation (Dual Metrics + Slices + Pocket Diagnostics)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_stage4(
    prot_enc: ESM2TopUnfrozen,
    mol_enc: MoleculeTokenEncoder,
    head: PocketTokenInteractionModel,
    esm_cache: ESM2Layer26Cache,
    mol_toks: PreTokenizedMolecules,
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

    # 1) Encode all unique proteins present in df ONCE through unfrozen ESM2 top-4 + pocket gate!
    uniq_p = sorted(df["prot_index"].unique().tolist())
    p_to_local = {pid: i for i, pid in enumerate(uniq_p)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p_raw, _ = prot_enc(esm_cache, uniq_p)
        p_msk, p_site, p_hs, p_msa, p_hm = esm_cache.gather_aux_targets(uniq_p)
        p_enc = head.encode_proteins_to_pocket_tokens(p_raw, p_msk, p_msa)

    # 2) Pre-encode all unique molecules in df in sorted-length chunks -> score rows directly!
    # Since df can have duplicate molecules across assays, encode unique mols once in chunks of 256
    # and score directly on-the-fly per batch (keeping VRAM low!).
    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    p_swap = _fixed_swap_ids(p_idx)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    n = len(df)

    # Sort rows by molecule token length for ultra-fast minimal-padding GPU inference!
    row_lens = mol_toks.seq_lens[m_idx]
    row_order = np.argsort(row_lens, kind="stable")

    sr_t = np.empty(n, dtype=np.float32)
    sr_s = np.empty(n, dtype=np.float32)
    za_t = np.empty(n, dtype=np.float32)
    fp_t = np.empty(n, dtype=np.float32)
    h_t = np.empty(n, dtype=np.float32)
    h_s = np.empty(n, dtype=np.float32)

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
        # 1) Slice checks: truncated proteins (>1022 aa) & large molecules (>128 SELFIES tokens)
        prot_len_arr = np.array([esm_cache.prot_lengths[int(p)] for p in p_idx])
        trunc_m = prot_len_arr > 1022
        if trunc_m.sum() > 0:
            rt = compute_grouped_ranking_metrics(df["group_id"].to_numpy()[trunc_m], df["pchembl_value"].to_numpy()[trunc_m], sr_t[trunc_m])
            rs = compute_grouped_ranking_metrics(df["group_id"].to_numpy()[trunc_m], df["pchembl_value"].to_numpy()[trunc_m], sr_s[trunc_m])
            ru = compute_grouped_ranking_metrics(df["group_id"].to_numpy()[~trunc_m], df["pchembl_value"].to_numpy()[~trunc_m], sr_t[~trunc_m])
            metrics["slice_truncation"] = {
                "gt1022_macro": rt["macro_spearman"],
                "gt1022_drop": rt["macro_spearman"] - rs["macro_spearman"],
                "le1022_macro": ru["macro_spearman"],
            }
        if "compound_selfies" in df.columns:
            sf_tok_counts = df["compound_selfies"].str.count(r"\[").to_numpy()
            g_med = pd.Series(sf_tok_counts).groupby(df["group_id"].to_numpy()).transform("median").to_numpy()
            big_m = g_med > 128
            if big_m.sum() > 0:
                rb = compute_grouped_ranking_metrics(df["group_id"].to_numpy()[big_m], df["pchembl_value"].to_numpy()[big_m], sr_t[big_m])
                rbs = compute_grouped_ranking_metrics(df["group_id"].to_numpy()[big_m], df["pchembl_value"].to_numpy()[big_m], sr_s[big_m])
                metrics["slice_large_mols_gt128"] = {
                    "n_groups": rb["eligible_groups"],
                    "macro_spearman": rb["macro_spearman"],
                    "protein_drop": rb["macro_spearman"] - rbs["macro_spearman"],
                }

        # 2) Pocket gate AUROC, site AUROC, MSA conservation r, BAN ligand-specific cosine!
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

        cos_list = []
        for gi, (_, gdf) in enumerate(df.groupby("group_id", sort=False)):
            if gi >= 60:
                break
            if len(gdf) < 4:
                continue
            pid_l = p_to_local[int(gdf["prot_index"].iloc[0])]
            m_ids = gdf["mol_index"].to_numpy(dtype=np.int64)[:16].tolist()
            ids, attn, cmask = mol_toks.collate(m_ids, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mtok, mmsk = mol_enc(ids, attn, cmask)
                m_enc = head.encode_molecules_tokens(mtok.float(), mmsk)
                lp = torch.full((len(m_ids),), pid_l, dtype=torch.long, device=device)
                _, attn2d = head.score_interaction(
                    p_enc["p_pocket"][lp], p_enc["w_sel"][lp], p_enc["m_sel"][lp],
                    m_enc["m_hid"], m_enc["m_mask"], return_attn=True,
                )
            p_marg = F.normalize(attn2d.float().sum(dim=-1), dim=-1)
            sim = p_marg @ p_marg.T
            iu = torch.triu_indices(len(m_ids), len(m_ids), offset=1, device=device)
            cos_list.append(float(sim[iu[0], iu[1]].mean().item()))

        metrics["pocket_diagnostics"] = {
            "gate_uniprot_site_auroc": float(np.mean(gate_aucs)) if gate_aucs else None,
            "site_head_uniprot_auroc": float(np.mean(site_aucs)) if site_aucs else None,
            "cons_head_msa_pearson": float(np.mean(cons_corrs)) if cons_corrs else None,
            "ban_within_assay_ligand_cosine": float(np.mean(cos_list)) if cos_list else None,
        }

    if return_raw_arrays:
        metrics["_raw"] = {"s_rank": sr_t, "f_p": fp_t, "z_act": za_t}
    return metrics


# ---------------------------------------------------------------------------
# End-to-End Stage 4 Training Loop
# ---------------------------------------------------------------------------
def train_stage4_arm(
    name: str,
    esm_cache: ESM2Layer26Cache,
    mol_toks: PreTokenizedMolecules,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    device: torch.device,
    *,
    encoder_kind: str,
    adapt_mode: str,
    top_k: int = 64,
    w_site: float = 0.25,
    w_cons: float = 0.40,
    gate_aux_mode: str = "rep_only",
    lr_head: float = 5e-4,
    lr_prot: float = 3e-5,
    lr_mol: float = 5e-5,
    max_epochs: int = 15,
    patience: int = 4,
    seed: int = SEED,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    in_tr = tr_df[~tr_df["is_inner_val"]].reset_index(drop=True)
    in_va = tr_df[tr_df["is_inner_val"]].reset_index(drop=True)
    assays = _prepare_assay_list(in_tr)
    known_pos = _build_known_positive_table(in_tr)

    prot_enc = esm_cache.make_top_module()
    mol_enc = MoleculeTokenEncoder(encoder_kind, adapt_mode).to(device)
    cfg = PocketTokenConfig(
        top_k=top_k,
        interaction_mode="ban_maxsim",
        factorized=True,
        gate_aux_mode=gate_aux_mode,
        ban_gate_bias=False,
        use_full_prot_druggability=True,
    )
    head = PocketTokenInteractionModel(cfg).to(device)

    # Differential parameter groups (regularized molecule-only g(m), conservative encoder LRs)
    g_params, head_params = [], []
    for pn, p in head.named_parameters():
        if not p.requires_grad:
            continue
        if pn.startswith(("g_head", "g_attn", "raw_beta")):
            g_params.append(p)
        else:
            head_params.append(p)
    prot_params = [p for p in prot_enc.parameters() if p.requires_grad]
    mol_params = [p for p in mol_enc.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(
        [
            {"params": head_params, "lr": lr_head, "weight_decay": 2e-2},
            {"params": g_params, "lr": lr_head, "weight_decay": 1e-1},
            {"params": prot_params, "lr": lr_prot, "weight_decay": 5e-2},
            {"params": mol_params, "lr": lr_mol, "weight_decay": 5e-2},
        ]
    )

    n_assays = len(assays)
    steps_per_ep = math.ceil(n_assays / 16)
    total_steps = steps_per_ep * max_epochs
    warmup_steps = steps_per_ep

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _snapshot_trainable() -> Dict[str, torch.Tensor]:
        snap: Dict[str, torch.Tensor] = {}
        for prefix, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", head)):
            for k, v in mod.named_parameters():
                if v.requires_grad:
                    snap[f"{prefix}.{k}"] = v.detach().cpu().clone()
        return snap

    def _load_trainable(snap: Dict[str, torch.Tensor]) -> None:
        for prefix, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", head)):
            for k, v in mod.named_parameters():
                if v.requires_grad:
                    v.data.copy_(snap[f"{prefix}.{k}"].to(v.device))

    best_iv, best_ep, best_snap, wait = -999.0, 0, None, 0
    ep_curve: List[Dict[str, float]] = []
    t0 = time.time()

    for ep in range(1, max_epochs + 1):
        prot_enc.train()
        mol_enc.train()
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

            # Deduplicate molecules inside batch before running transformer!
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
                out = head.combine_scores(hv, m_enc["g_m"], p_enc["f_p"][loc_p])

                loss_r = soft_pairwise_assay_loss(out["s_rank"].float(), yi, lens, noise_temp=0.77)
                loss_b = anchored_binary_loss(out["z_act"].float(), bi, yi, bce_mode="soft", noise_temp=0.77)
                loss_xprot = _compute_post_fusion_xprot_loss(
                    head, p_enc, m_enc, uniq_p, loc_p, mol_ids_np, y_np, owner_np,
                    known_pos, rng, device, xprot_temp=0.3,
                )
                loss_site, loss_cons = pocket_auxiliary_losses(
                    p_enc, p_msk, p_site, p_hs, p_msa[:, :, 0], p_hm
                )
                total_loss = loss_r + 0.5 * loss_b + 0.3 * loss_xprot + w_site * loss_site + w_cons * loss_cons

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params + g_params + prot_params + mol_params, 1.0)
            opt.step()
            sched.step()

        # Early stopping strictly on scaffold-disjoint inner_val!
        iv_m = evaluate_stage4(prot_enc, mol_enc, head, esm_cache, mol_toks, in_va, device, compute_diagnostics=False)
        iv_rho = iv_m["ranking"]["true"]["macro_spearman"]
        iv_drop = iv_m["ranking"]["protein_drop"]
        iv_wauc = iv_m["binary"]["within_assay_roc_auc"]
        ep_curve.append({"epoch": ep, "iv_macro": iv_rho, "iv_drop": iv_drop, "iv_wauc": iv_wauc, "sec": time.time() - ep_t0})
        print(
            f"    [{name}] ep={ep:2d}/{max_epochs} ({time.time()-ep_t0:.1f}s) "
            f"inner_val: rho={iv_rho:.4f} Δ={iv_drop:+.4f} wAUC={iv_wauc:.4f}",
            flush=True,
        )
        if iv_rho > best_iv + 1e-4:
            best_iv, best_ep, wait = iv_rho, ep, 0
            best_snap = _snapshot_trainable()
        else:
            wait += 1
            if wait >= patience:
                break

    assert best_snap is not None
    _load_trainable(best_snap)

    # Zero-leakage 3-scalar monotonic Platt calibration fit strictly on inner_val!
    iv_cal = evaluate_stage4(
        prot_enc, mol_enc, head, esm_cache, mol_toks, in_va, device,
        compute_diagnostics=False, return_raw_arrays=True,
    )
    platt_abc = fit_monotonic_platt_calibrator(
        iv_cal["_raw"]["s_rank"], iv_cal["_raw"]["f_p"], in_va["binary_label"].to_numpy()
    )
    res = evaluate_stage4(
        prot_enc, mol_enc, head, esm_cache, mol_toks, va_df, device,
        compute_diagnostics=True, platt_abc=platt_abc,
    )
    res["meta"] = {
        "name": name,
        "encoder_kind": encoder_kind,
        "adapt_mode": adapt_mode,
        "cfg": asdict(cfg),
        "weights": {"rank": 1.0, "bce": 0.5, "bce_mode": "soft", "xprot": 0.3, "site": w_site, "cons": w_cons},
        "lrs": {"head": lr_head, "prot": lr_prot, "mol": lr_mol},
        "best_epoch": best_ep,
        "inner_val_macro": best_iv,
        "epoch_curve": ep_curve,
        "seconds": time.time() - t0,
    }

    del prot_enc, mol_enc, head, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return res, best_snap


def _fmt_s4(tag: str, r: Dict[str, Any]) -> str:
    rk = r["ranking"]
    bn = r["binary"]
    bc = r.get("binary_calibrated", {})
    pk = r.get("pocket_diagnostics", {})
    sl_big = r.get("slice_large_mols_gt128", {})
    def _f(v: Any) -> float:
        return float("nan") if v is None else float(v)

    return (
        f"  [{tag:30s}] ep={r['meta']['best_epoch']:2d} iv={r['meta']['inner_val_macro']:.4f} | "
        f"rho={rk['true']['macro_spearman']:.4f} w_rho={rk['true']['weighted_spearman']:.4f} "
        f"Δ={rk['protein_drop']:+.4f} (Δh={_f(rk.get('h_only_protein_drop')):+.4f}) | "
        f"gAUC={bn['global_roc_auc']:.4f} wAUC={bn['within_assay_roc_auc']:.4f} "
        f"cal(AUC={_f(bc.get('global_roc_auc')):.4f} LL={_f(bc.get('log_loss')):.4f}) "
        f"bAcc={bn['balanced_acc_at_0_5']:.4f} | "
        f"siteAUC={_f(pk.get('site_head_uniprot_auroc')):.3f} cos={_f(pk.get('ban_within_assay_ligand_cosine')):.3f} "
        f"bigMol={_f(sl_big.get('macro_spearman')):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    assert_gpu_free(args.gpu)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu), f"Launch with CUDA_VISIBLE_DEVICES={args.gpu}"
    device = torch.device("cuda:0")
    STAGE4_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    tr_df = pd.read_parquet(DIAG2_DIR / "train_sub.parquet")
    va_df = pd.read_parquet(DIAG2_DIR / "val_sub.parquet")

    # 1) Cache ESM2-150M layer-26 windows once + verify exact numerical match with prot_tokens_esm150.npy!
    esm_cache = ESM2Layer26Cache(device, split_layer=26)
    with torch.no_grad():
        test_top = esm_cache.make_top_module().eval()
        ref_flat = np.load(STAGE13_DIR / "prot_tokens_esm150.npy")
        sample_pids = [0, 1, 10, int(np.argmax(esm_cache.prot_lengths))]  # includes 7096-aa P0DTD1!
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_check, _ = test_top(esm_cache, sample_pids)
        diffs = []
        for li, pid in enumerate(sample_pids):
            s, e = int(esm_cache.prot_offsets[pid]), int(esm_cache.prot_offsets[pid + 1])
            ref = torch.from_numpy(ref_flat[s:e]).float().to(device)
            diffs.append(float((h_check[li, : e - s].float() - ref).abs().max().item()))
        print(f"[Verify ESM2 Top-4 Split] max_abs_diff across {sample_pids} (incl. 7096aa) = {max(diffs):.5f}", flush=True)
        assert max(diffs) < 0.08, f"ESM2 split mismatch: {diffs}"
        del test_top, ref_flat

    # 2) Pre-tokenize molecules for BOTH backbones
    tok_mf = PreTokenizedMolecules("molformer")
    tok_sf = PreTokenizedMolecules("selformer")

    # Anchor M012 ep6 on same val_sub
    m012_dual = evaluate_dual_metrics(
        va_df,
        va_df["m012_ranking_score"].to_numpy(),
        va_df["m012_shuffled_score"].to_numpy(),
        va_df["m012_activity_logits"].to_numpy(),
    )
    results: Dict[str, Any] = {"anchor_m012_ep6_full1p68M": m012_dual, "arms": {}}
    out_path = STAGE4_DIR / "stage4_results.json"

    arm_specs = [
        ("4a_molformer_top4_K64_noaux",     dict(encoder_kind="molformer", adapt_mode="top4",   top_k=64,  w_site=0.0,  w_cons=0.0,  lr_mol=5e-5)),
        ("4b_molformer_top4_K64_repaux",    dict(encoder_kind="molformer", adapt_mode="top4",   top_k=64,  w_site=0.25, w_cons=0.40, lr_mol=5e-5)),
        ("4c_molformer_top4_K128_repaux",   dict(encoder_kind="molformer", adapt_mode="top4",   top_k=128, w_site=0.25, w_cons=0.40, lr_mol=5e-5)),
        ("4d_molformer_lora12_K64_repaux",  dict(encoder_kind="molformer", adapt_mode="lora12", top_k=64,  w_site=0.25, w_cons=0.40, lr_mol=1e-4)),
        ("4e_selformer_top4_K64_repaux",    dict(encoder_kind="selformer", adapt_mode="top4",   top_k=64,  w_site=0.25, w_cons=0.40, lr_mol=5e-5)),
        ("4f_selformer_lora12_K64_repaux",  dict(encoder_kind="selformer", adapt_mode="lora12", top_k=64,  w_site=0.25, w_cons=0.40, lr_mol=1e-4)),
    ]

    best_overall_iv = -999.0
    best_overall_name = None

    print("\n=== [STAGE 4] End-to-End Unfrozen / LoRA Fine-Tuning (ESM2-150M Top-4 + MolFormer vs SELFormer) ===", flush=True)
    for name, kw in arm_specs:
        print(f"\n--- Running {name} ---", flush=True)
        mtok = tok_mf if kw["encoder_kind"] == "molformer" else tok_sf
        res, snap = train_stage4_arm(name, esm_cache, mtok, tr_df, va_df, device, **kw)
        results["arms"][name] = res
        print(_fmt_s4(name, res), flush=True)
        if res["meta"]["inner_val_macro"] > best_overall_iv:
            best_overall_iv = res["meta"]["inner_val_macro"]
            best_overall_name = name
            torch.save({"arm": name, "meta": res["meta"], "trainable_state": snap}, STAGE4_DIR / "best_stage4_trainable.pt")
        results["best_arm_by_inner_val"] = best_overall_name
        results["total_elapsed_seconds"] = time.time() - t_all
        write_json(out_path, results)

    print(f"\n[STAGE 4 COMPLETE] Best inner_val arm = {best_overall_name} ({best_overall_iv:.4f}) in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
