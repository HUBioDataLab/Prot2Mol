"""Orchestrator for Stages 1, 2, and 3 on the 100k Split B scaffold cohort.

Runs cleanly on cached untruncated ESM2-150M per-residue tokens + MoLFormer-XL all-content tokens
+ UniProt binding/active sites + ColabFold MSA per-residue conservation.

Stages:
  Stage 1 (Whole-molecule token interaction vs mean-pooling, K=64, rank + hard BCE):
    - 1a_pooled_mlp
    - 1b_token_ban
    - 1c_token_ban_maxsim
  Stage 2 (Unified anchored factorized score + Post-Fusion Cross-Protein & Measured-Inactive Loss):
    - 2a_factorized_rank_hardbce
    - 2b_factorized_rank_softbce
    - 2c_post_xprot_hardbce
    - 2d_post_xprot_softbce
  Stage 3 (Pocket localization K=64 vs K=128 + UniProt site & MSA conservation aux vs direct MSA input):
    - For K in (64, 128):
        * 3a_no_aux
        * 3b_uniprot_aux
        * 3c_msa_aux
        * 3d_uniprot_msa_aux      (single-sequence inference!)
        * 3e_msa_direct_input     (MSA conservation + PSSM concatenated as direct input!)
    - Plus 5-fold Cold-Target + Cold-Scaffold CV for key Stage 3 arms on the best K!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from common import OUT_ROOT, SEED, assert_gpu_free, write_json
from stage_model import (
    PocketTokenConfig,
    PocketTokenInteractionModel,
    PooledBaselineModel,
    anchored_binary_loss,
    evaluate_dual_metrics,
    fit_monotonic_platt_calibrator,
    pocket_auxiliary_losses,
    soft_pairwise_assay_loss,
)

DIAG2_DIR = OUT_ROOT / "diag2"
STAGE_DIR = OUT_ROOT / "stage1_3"


class CachedTokenStore:
    """Keeps all 160 protein token arrays + 100k molecule token arrays in CPU/GPU RAM for fast batching."""

    def __init__(self, device: torch.device, *, require_msa: bool = True):
        self.device = device
        # Proteins (~150 MB -> keep directly on GPU!)
        self.prot_flat = torch.from_numpy(np.load(STAGE_DIR / "prot_tokens_esm150.npy")).to(device)
        self.prot_offsets = np.load(STAGE_DIR / "prot_offsets.npy")
        self.prot_mean = torch.from_numpy(np.load(STAGE_DIR / "prot_mean_esm150.npy")).to(device)
        self.prot_mean = F.normalize(self.prot_mean.float(), dim=-1)
        self.site_flat = torch.from_numpy(np.load(STAGE_DIR / "prot_site_mask.npy")).to(device)
        self.has_site = torch.from_numpy(np.load(STAGE_DIR / "prot_has_site.npy")).to(device)
        self.n_prot = len(self.prot_offsets) - 1

        msa_path = STAGE_DIR / "prot_msa_feats.npy"
        if msa_path.exists():
            self.msa_flat = torch.from_numpy(np.load(msa_path)).to(device)
            self.prot_msa_offsets = np.load(STAGE_DIR / "prot_msa_offsets.npy")
            assert np.array_equal(self.prot_offsets, self.prot_msa_offsets), "Protein token & MSA offset mismatch!"
            self.has_msa = torch.from_numpy(np.load(STAGE_DIR / "prot_has_msa.npy")).to(device)
        else:
            if require_msa:
                raise FileNotFoundError(f"Missing {msa_path}; run stage_prep.py msa first.")
            self.msa_flat = torch.zeros((self.prot_flat.size(0), 23), dtype=torch.float16, device=device)
            self.prot_msa_offsets = self.prot_offsets
            self.has_msa = torch.zeros(self.n_prot, dtype=torch.bool, device=device)

        # Molecules (~6 GB -> keep directly on GPU 96GB VRAM for instant zero-copy gather!)
        self.mol_flat = torch.from_numpy(np.load(STAGE_DIR / "mol_tokens_molformer.npy")).to(device)
        self.mol_offsets = np.load(STAGE_DIR / "mol_offsets_molformer.npy")
        self.mol_mean = torch.from_numpy(np.load(STAGE_DIR / "mol_mean_molformer.npy")).to(device)
        self.mol_mean = F.normalize(self.mol_mean.float(), dim=-1)
        self.n_mol = len(self.mol_offsets) - 1
        print(
            f"[Store] Loaded on GPU: prot_flat={tuple(self.prot_flat.shape)} ({self.prot_flat.nbytes/1e6:.0f} MB), "
            f"mol_flat={tuple(self.mol_flat.shape)} ({self.mol_flat.nbytes/1e9:.2f} GB)",
            flush=True,
        )

    def gather_proteins(self, prot_ids: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lens = [int(self.prot_offsets[p + 1] - self.prot_offsets[p]) for p in prot_ids]
        L_max = max(lens)
        U = len(prot_ids)
        D_p = self.prot_flat.size(1)
        D_m = self.msa_flat.size(1)

        toks = torch.zeros((U, L_max, D_p), dtype=torch.float32, device=self.device)
        msa = torch.zeros((U, L_max, D_m), dtype=torch.float32, device=self.device)
        site = torch.zeros((U, L_max), dtype=torch.float32, device=self.device)
        mask = torch.zeros((U, L_max), dtype=torch.bool, device=self.device)
        hs = torch.zeros(U, dtype=torch.bool, device=self.device)
        hm = torch.zeros(U, dtype=torch.bool, device=self.device)

        for i, pid in enumerate(prot_ids):
            s, e = int(self.prot_offsets[pid]), int(self.prot_offsets[pid + 1])
            L = e - s
            toks[i, :L] = self.prot_flat[s:e].float()
            msa[i, :L] = self.msa_flat[s:e].float()
            site[i, :L] = self.site_flat[s:e].float()
            mask[i, :L] = True
            hs[i] = self.has_site[pid]
            hm[i] = self.has_msa[pid]
        return toks, mask, site, hs, msa, hm

    def gather_molecules(self, mol_ids: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        lens = [int(self.mol_offsets[m + 1] - self.mol_offsets[m]) for m in mol_ids]
        L_max = max(lens)
        U = len(mol_ids)
        D = self.mol_flat.size(1)
        toks = torch.zeros((U, L_max, D), dtype=torch.float32, device=self.device)
        mask = torch.zeros((U, L_max), dtype=torch.bool, device=self.device)
        for i, mid in enumerate(mol_ids):
            s, e = int(self.mol_offsets[mid]), int(self.mol_offsets[mid + 1])
            L = e - s
            toks[i, :L] = self.mol_flat[s:e].float()
            mask[i, :L] = True
        return toks, mask


def _fixed_swap_ids(prot_idx: np.ndarray) -> np.ndarray:
    present = np.sort(np.unique(prot_idx))
    m = {int(t): int(present[(i + 1) % len(present)]) for i, t in enumerate(present)}
    return np.array([m[int(x)] for x in prot_idx], dtype=np.int64)


def _build_known_positive_table(tr_df: pd.DataFrame) -> Dict[int, set[int]]:
    """Training-only (prot_index -> set of active mol_index with pChEMBL >= 6.0) for false-negative masking."""
    pos = tr_df[tr_df["pchembl_value"] >= 6.0]
    table: Dict[int, set[int]] = defaultdict(set)
    for pid, mid in zip(pos["prot_index"].to_numpy(), pos["mol_index"].to_numpy()):
        table[int(pid)].add(int(mid))
    return table


def _compute_post_fusion_xprot_loss(
    model: PocketTokenInteractionModel,
    p_enc: Dict[str, torch.Tensor],
    m_enc: Dict[str, torch.Tensor],
    uniq_p: Sequence[int],
    loc_p: torch.Tensor,
    mol_ids_np: np.ndarray,
    y_np: np.ndarray,
    owner_np: np.ndarray,
    known_pos: Dict[int, set[int]],
    rng: np.random.Generator,
    device: torch.device,
    *,
    xprot_temp: float = 0.3,
    max_m2p_anchors: int = 40,
    max_p2m_anchors: int = 24,
) -> torch.Tensor:
    """Post-fusion bidirectional cross-protein + same-assay measured-inactive InfoNCE directly through h(p, m)."""
    zero = p_enc["f_p"].sum() * 0.0
    if len(uniq_p) < 4:
        return zero
    active_idx = np.nonzero(y_np >= 6.0)[0]
    if len(active_idx) == 0:
        return zero

    if len(active_idx) > max_m2p_anchors:
        active_idx = rng.choice(active_idx, size=max_m2p_anchors, replace=False)
    n_act = len(active_idx)
    U_p = len(uniq_p)

    # Direction A (M -> P): score each active molecule against ALL U_p proteins in batch through h(p, m)!
    act_t = torch.from_numpy(active_idx).to(device)
    rep_p = torch.arange(U_p, device=device).repeat(n_act)
    rep_m = act_t.repeat_interleave(U_p)
    h_mp, _ = model.score_interaction(
        p_enc["p_pocket"][rep_p],
        p_enc["w_sel"][rep_p],
        p_enc["m_sel"][rep_p],
        m_enc["m_hid"][rep_m],
        m_enc["m_mask"][rep_m],
    )
    logits_mp = (h_mp.float() / xprot_temp).view(n_act, U_p)
    true_p_local = loc_p[act_t]

    fn_mask = torch.zeros((n_act, U_p), dtype=torch.bool, device=device)
    for ri, row_i in enumerate(active_idx):
        mid = int(mol_ids_np[row_i])
        tp = int(true_p_local[ri].item())
        for pj, pid in enumerate(uniq_p):
            if pj != tp and mid in known_pos.get(pid, ()):
                fn_mask[ri, pj] = True
    logits_mp = logits_mp.masked_fill(fn_mask, -1e9)
    loss_m2p = F.cross_entropy(logits_mp, true_p_local)

    # Direction B (P -> M): compete active anchor against MEASURED same-assay inactives + other-target mols!
    n_total_m = len(mol_ids_np)
    sel_p2m = active_idx if n_act <= max_p2m_anchors else rng.choice(active_idx, size=max_p2m_anchors, replace=False)
    loc_p_np = loc_p.cpu().numpy()
    cand_p_idx, cand_m_idx, cand_counts = [], [], []
    for row_i in sel_p2m:
        lp_i = int(loc_p_np[row_i])
        pid_i = uniq_p[lp_i]
        ow_i = int(owner_np[row_i])
        same_inact = np.nonzero((owner_np == ow_i) & (y_np < 5.5))[0]
        other_cand = [
            j for j in range(n_total_m)
            if int(loc_p_np[j]) != lp_i and int(mol_ids_np[j]) not in known_pos.get(pid_i, ())
        ]
        negs: List[int] = list(same_inact[:6])
        need = max(0, 15 - len(negs))
        if need > 0 and other_cand:
            take = min(need, len(other_cand))
            negs.extend(rng.choice(other_cand, size=take, replace=False).tolist())
        if not negs:
            continue
        cands = [int(row_i)] + negs
        cand_p_idx.extend([lp_i] * len(cands))
        cand_m_idx.extend(cands)
        cand_counts.append(len(cands))

    if cand_counts:
        cp_t = torch.tensor(cand_p_idx, dtype=torch.long, device=device)
        cm_t = torch.tensor(cand_m_idx, dtype=torch.long, device=device)
        h_pm, _ = model.score_interaction(
            p_enc["p_pocket"][cp_t],
            p_enc["w_sel"][cp_t],
            p_enc["m_sel"][cp_t],
            m_enc["m_hid"][cm_t],
            m_enc["m_mask"][cm_t],
        )
        s_pm = h_pm.float() / xprot_temp
        p_neg_losses = []
        cur = 0
        for cnt in cand_counts:
            row_logits = s_pm[cur : cur + cnt]
            cur += cnt
            p_neg_losses.append(
                F.cross_entropy(row_logits.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=device))
            )
        loss_p2m = torch.stack(p_neg_losses).mean()
        return 0.5 * (loss_m2p + loss_p2m)
    return loss_m2p


def _prepare_assay_list(df: pd.DataFrame) -> List[Dict[str, Any]]:
    assays = []
    for gid, gdf in df.groupby("group_id", sort=False):
        assays.append(
            {
                "group_id": gid,
                "prot_index": int(gdf["prot_index"].iloc[0]),
                "mol_indices": gdf["mol_index"].to_numpy(dtype=np.int64),
                "pchembl": gdf["pchembl_value"].to_numpy(dtype=np.float32),
                "binary": gdf["binary_label"].to_numpy(dtype=np.float32),
            }
        )
    return assays


@torch.inference_mode()
def _eval_pooled_model(
    model: PooledBaselineModel,
    store: CachedTokenStore,
    df: pd.DataFrame,
) -> Dict[str, Any]:
    model.eval()
    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    p_swap = _fixed_swap_ids(p_idx)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    n = len(df)
    sr_t, sr_s, za_t = np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32)
    for s in range(0, n, 4096):
        e = min(s + 4096, n)
        mi = torch.from_numpy(m_idx[s:e]).to(store.device)
        pi = torch.from_numpy(p_idx[s:e]).to(store.device)
        ps = torch.from_numpy(p_swap[s:e]).to(store.device)
        ot = model.forward_pooled(store.prot_mean[pi], store.mol_mean[mi])
        os_ = model.forward_pooled(store.prot_mean[ps], store.mol_mean[mi])
        sr_t[s:e] = ot["s_rank"].cpu().numpy()
        za_t[s:e] = ot["z_act"].cpu().numpy()
        sr_s[s:e] = os_["s_rank"].cpu().numpy()
    return evaluate_dual_metrics(df, sr_t, sr_s, za_t)


@torch.inference_mode()
def _eval_token_model(
    model: PocketTokenInteractionModel,
    store: CachedTokenStore,
    df: pd.DataFrame,
    *,
    compute_pocket_diagnostics: bool = True,
    platt_abc: Optional[Tuple[float, float, float]] = None,
    return_raw_arrays: bool = False,
) -> Dict[str, Any]:
    model.eval()
    # 1) Pre-encode every unique protein present in df ONCE!
    uniq_p = sorted(df["prot_index"].unique().tolist())
    p_to_local = {pid: i for i, pid in enumerate(uniq_p)}
    p_tok, p_msk, p_site, p_hs, p_msa, p_hm = store.gather_proteins(uniq_p)
    p_enc = model.encode_proteins_to_pocket_tokens(p_tok, p_msk, p_msa)

    # Score df in batches by gathering molecule tokens on the fly (fast, low peak memory!)
    p_idx = df["prot_index"].to_numpy(dtype=np.int64)
    p_swap = _fixed_swap_ids(p_idx)
    m_idx = df["mol_index"].to_numpy(dtype=np.int64)
    n = len(df)

    sr_t = np.empty(n, dtype=np.float32)
    sr_s = np.empty(n, dtype=np.float32)
    za_t = np.empty(n, dtype=np.float32)
    fp_t = np.empty(n, dtype=np.float32)
    h_t = np.empty(n, dtype=np.float32)
    h_s = np.empty(n, dtype=np.float32)

    bs = 256
    for s in range(0, n, bs):
        e = min(s + bs, n)
        lp = torch.tensor([p_to_local[int(x)] for x in p_idx[s:e]], dtype=torch.long, device=store.device)
        lps = torch.tensor([p_to_local[int(x)] for x in p_swap[s:e]], dtype=torch.long, device=store.device)
        mtok, mmsk = store.gather_molecules(m_idx[s:e].tolist())
        m_enc = model.encode_molecules_tokens(mtok, mmsk)

        hv_t, _ = model.score_interaction(
            p_enc["p_pocket"][lp], p_enc["w_sel"][lp], p_enc["m_sel"][lp], m_enc["m_hid"], m_enc["m_mask"]
        )
        hv_s, _ = model.score_interaction(
            p_enc["p_pocket"][lps], p_enc["w_sel"][lps], p_enc["m_sel"][lps], m_enc["m_hid"], m_enc["m_mask"]
        )
        out_t = model.combine_scores(hv_t, m_enc["g_m"], p_enc["f_p"][lp])
        out_s = model.combine_scores(hv_s, m_enc["g_m"], p_enc["f_p"][lps])
        sr_t[s:e] = out_t["s_rank"].cpu().numpy()
        za_t[s:e] = out_t["z_act"].cpu().numpy()
        fp_t[s:e] = out_t["f"].cpu().numpy()
        sr_s[s:e] = out_s["s_rank"].cpu().numpy()
        h_t[s:e] = hv_t.cpu().numpy()
        h_s[s:e] = hv_s.cpu().numpy()

    metrics = evaluate_dual_metrics(df, sr_t, sr_s, za_t, h_only_true=h_t, h_only_swap=h_s)
    if platt_abc is not None:
        a, c, b = platt_abc
        z_cal = (a * sr_t + c * fp_t + b).astype(np.float32)
        cal_m = evaluate_dual_metrics(df, sr_t, sr_s, z_cal)
        metrics["binary_calibrated"] = dict(cal_m["binary"])
        metrics["binary_calibrated"]["platt_abc"] = [a, c, b]
        metrics["binary_calibrated"]["z_cal_macro_spearman"] = cal_m["ranking"]["z_act_macro_spearman"]
    if return_raw_arrays:
        metrics["_raw"] = {"s_rank": sr_t, "f_p": fp_t, "z_act": za_t}

    if compute_pocket_diagnostics:
        # Check pocket gate AUROC on UniProt binding/active sites + attention diversity across ligands!
        gate_aucs, site_aucs, cons_corrs = [], [], []
        for li, pid in enumerate(uniq_p):
            L = int(p_msk[li].sum().item())
            if bool(p_hs[li].item()):
                ys = p_site[li, :L].cpu().numpy()
                if 0 < ys.sum() < L:
                    gate_aucs.append(float(roc_auc_score(ys, p_enc["z_gate"][li, :L].cpu().numpy())))
                    site_aucs.append(float(roc_auc_score(ys, p_enc["z_site"][li, :L].cpu().numpy())))
            if bool(p_hm[li].item()):
                yt = p_msa[li, :L, 0].cpu().numpy()
                yp = p_enc["c_hat"][li, :L].cpu().numpy()
                if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
                    cons_corrs.append(float(np.corrcoef(yt, yp)[0, 1]))

        # Check within-assay ligand cosine similarity of BAN pocket marginal (on 60 assays)
        cos_list = []
        for gi, (_, gdf) in enumerate(df.groupby("group_id", sort=False)):
            if gi >= 60:
                break
            if len(gdf) < 4:
                continue
            pid_l = p_to_local[int(gdf["prot_index"].iloc[0])]
            m_ids = gdf["mol_index"].to_numpy(dtype=np.int64)[:16].tolist()
            mtok, mmsk = store.gather_molecules(m_ids)
            m_enc = model.encode_molecules_tokens(mtok, mmsk)
            lp = torch.full((len(m_ids),), pid_l, dtype=torch.long, device=store.device)
            _, attn2d = model.score_interaction(
                p_enc["p_pocket"][lp], p_enc["w_sel"][lp], p_enc["m_sel"][lp],
                m_enc["m_hid"], m_enc["m_mask"], return_attn=True,
            )
            # Marginal over molecule tokens -> [N_mols, K] pocket attention profile per molecule
            p_marg = F.normalize(attn2d.sum(dim=-1), dim=-1)
            sim = p_marg @ p_marg.T
            iu = torch.triu_indices(len(m_ids), len(m_ids), offset=1, device=store.device)
            cos_list.append(float(sim[iu[0], iu[1]].mean().item()))

        metrics["pocket_diagnostics"] = {
            "gate_uniprot_site_auroc": float(np.mean(gate_aucs)) if gate_aucs else None,
            "site_head_uniprot_auroc": float(np.mean(site_aucs)) if site_aucs else None,
            "cons_head_msa_pearson": float(np.mean(cons_corrs)) if cons_corrs else None,
            "ban_within_assay_ligand_cosine": float(np.mean(cos_list)) if cos_list else None,
        }
    return metrics


def train_pooled_arm(
    store: CachedTokenStore,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    *,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = SEED,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_tr = tr_df[~tr_df["is_inner_val"]].reset_index(drop=True)
    in_va = tr_df[tr_df["is_inner_val"]].reset_index(drop=True)
    assays = _prepare_assay_list(in_tr)

    model = PooledBaselineModel(d_p=640, d_m=768, hid=256, dropout=0.25).to(store.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)

    best_iv, best_ep, best_state, wait = -999.0, 0, None, 0
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(assays))
        for start in range(0, len(order), 16):
            batch = [assays[i] for i in order[start : start + 16]]
            p_list, m_list, y_list, b_list, lens = [], [], [], [], []
            for a in batch:
                k = len(a["mol_indices"])
                sel = np.arange(k) if k <= 12 else rng.choice(k, size=12, replace=False)
                p_list.append(np.full(len(sel), a["prot_index"], dtype=np.int64))
                m_list.append(a["mol_indices"][sel])
                y_list.append(a["pchembl"][sel])
                b_list.append(a["binary"][sel])
                lens.append(len(sel))
            pi = torch.from_numpy(np.concatenate(p_list)).to(store.device)
            mi = torch.from_numpy(np.concatenate(m_list)).to(store.device)
            yi = torch.from_numpy(np.concatenate(y_list)).to(store.device)
            bi = torch.from_numpy(np.concatenate(b_list)).to(store.device)

            opt.zero_grad(set_to_none=True)
            out = model.forward_pooled(store.prot_mean[pi], store.mol_mean[mi])
            loss_r = soft_pairwise_assay_loss(out["s_rank"], yi, lens, noise_temp=0.77)
            loss_b = anchored_binary_loss(out["z_act"], bi, yi, bce_mode="hard")
            loss = loss_r + 0.5 * loss_b
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        iv_m = _eval_pooled_model(model, store, in_va)
        iv_score = iv_m["ranking"]["true"]["macro_spearman"]
        if iv_score > best_iv + 1e-4:
            best_iv, best_ep, wait = iv_score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    res = _eval_pooled_model(model, store, va_df)
    res["meta"] = {"best_epoch": best_ep, "inner_val_macro": best_iv, "seconds": time.time() - t0}
    return res


def train_token_arm(
    store: CachedTokenStore,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    cfg: PocketTokenConfig,
    *,
    w_rank: float = 1.0,
    w_bce: float = 0.5,
    bce_mode: str = "hard",
    w_xprot: float = 0.0,
    xprot_temp: float = 0.3,
    w_site: float = 0.0,
    w_cons: float = 0.0,
    max_epochs: int = 25,
    patience: int = 5,
    lr: float = 8e-4,
    seed: int = SEED,
    compute_pocket_diagnostics: bool = True,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_tr = tr_df[~tr_df["is_inner_val"]].reset_index(drop=True)
    in_va = tr_df[tr_df["is_inner_val"]].reset_index(drop=True)
    assays = _prepare_assay_list(in_tr)
    known_pos = _build_known_positive_table(in_tr) if w_xprot > 0 else {}

    model = PocketTokenInteractionModel(cfg).to(store.device)
    # Stronger weight decay on g_head so molecule-only baseline cannot swamp h(p, m)
    g_params, other_params = [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if pname.startswith(("g_head", "g_attn", "raw_beta")):
            g_params.append(param)
        else:
            other_params.append(param)
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "weight_decay": 2e-2},
            {"params": g_params, "weight_decay": 1e-1},
        ],
        lr=lr,
    )

    best_iv, best_ep, best_state, wait = -999.0, 0, None, 0
    t0 = time.time()
    n_assays = len(assays)

    for ep in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(n_assays)
        for start in range(0, n_assays, 16):
            batch = [assays[i] for i in order[start : start + 16]]
            # Collect unique proteins in batch + sampled rows
            uniq_p = sorted({a["prot_index"] for a in batch})
            p_to_loc = {pid: i for i, pid in enumerate(uniq_p)}

            loc_p_list, mol_id_list, y_list, b_list, lens, assay_owner = [], [], [], [], [], []
            for ai, a in enumerate(batch):
                k = len(a["mol_indices"])
                sel = np.arange(k) if k <= 12 else rng.choice(k, size=12, replace=False)
                lp = p_to_loc[a["prot_index"]]
                loc_p_list.append(np.full(len(sel), lp, dtype=np.int64))
                mol_id_list.append(a["mol_indices"][sel])
                y_list.append(a["pchembl"][sel])
                b_list.append(a["binary"][sel])
                lens.append(len(sel))
                assay_owner.append(np.full(len(sel), ai, dtype=np.int64))

            loc_p = torch.from_numpy(np.concatenate(loc_p_list)).to(store.device)
            mol_ids_np = np.concatenate(mol_id_list)
            y_np = np.concatenate(y_list)
            yi = torch.from_numpy(y_np).to(store.device)
            bi = torch.from_numpy(np.concatenate(b_list)).to(store.device)
            owner_np = np.concatenate(assay_owner)

            p_tok, p_msk, p_site, p_hs, p_msa, p_hm = store.gather_proteins(uniq_p)
            m_tok, m_msk = store.gather_molecules(mol_ids_np.tolist())

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_enc = model.encode_proteins_to_pocket_tokens(p_tok, p_msk, p_msa)
                m_enc = model.encode_molecules_tokens(m_tok, m_msk)

                hv, _ = model.score_interaction(
                    p_enc["p_pocket"][loc_p],
                    p_enc["w_sel"][loc_p],
                    p_enc["m_sel"][loc_p],
                    m_enc["m_hid"],
                    m_enc["m_mask"],
                )
                is_dual_det = (bce_mode == "dual_detached")
                out = model.combine_scores(
                    hv,
                    m_enc["g_m"],
                    p_enc["f_p_detached"][loc_p] if is_dual_det else p_enc["f_p"][loc_p],
                    f_p_soft=p_enc["f_p_soft"][loc_p],
                    detach_bin_anchor=is_dual_det,
                )

                # 1) Within-assay noise-calibrated soft pairwise ranking
                loss_r = soft_pairwise_assay_loss(out["s_rank"].float(), yi, lens, noise_temp=0.77)

                # 2) Anchored binary classification loss on z_act (+ optional soft continuous anchor z_soft)
                loss_b = anchored_binary_loss(
                    out["z_act"].float(), bi, yi,
                    bce_mode=bce_mode, z_soft=out["z_soft"].float(), noise_temp=0.77,
                )

                # 3) Post-fusion cross-protein + measured-inactive contrastive loss directly through h(p, m)!
                if w_xprot > 0.0:
                    loss_xprot = _compute_post_fusion_xprot_loss(
                        model, p_enc, m_enc, uniq_p, loc_p, mol_ids_np, y_np, owner_np,
                        known_pos, rng, store.device, xprot_temp=xprot_temp,
                    )
                else:
                    loss_xprot = hv.sum() * 0.0

                # 4) Auxiliary Pocket Localization losses (UniProt site + MSA conservation)
                loss_site, loss_cons = pocket_auxiliary_losses(
                    p_enc, p_msk, p_site, p_hs, p_msa[:, :, 0], p_hm
                )

                total_loss = (
                    w_rank * loss_r
                    + w_bce * loss_b
                    + w_xprot * loss_xprot
                    + w_site * loss_site
                    + w_cons * loss_cons
                )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Early stopping strictly on inner_val inside train_sub (joint ranking + within-assay AUC!)
        iv_m = _eval_token_model(model, store, in_va, compute_pocket_diagnostics=False)
        iv_score = iv_m["ranking"]["true"]["macro_spearman"]
        if iv_score > best_iv + 1e-4:
            best_iv, best_ep, wait = iv_score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    # Fit 3-parameter monotonic Platt calibrator strictly on inner_val (unseen scaffolds, zero val leakage!)
    iv_cal_eval = _eval_token_model(model, store, in_va, compute_pocket_diagnostics=False, return_raw_arrays=True)
    platt_abc = fit_monotonic_platt_calibrator(
        iv_cal_eval["_raw"]["s_rank"],
        iv_cal_eval["_raw"]["f_p"],
        in_va["binary_label"].to_numpy(),
    )
    res = _eval_token_model(
        model, store, va_df, compute_pocket_diagnostics=compute_pocket_diagnostics, platt_abc=platt_abc
    )
    res["meta"] = {
        "cfg": asdict(cfg),
        "weights": {"rank": w_rank, "bce": w_bce, "bce_mode": bce_mode, "xprot": w_xprot, "site": w_site, "cons": w_cons},
        "best_epoch": best_ep,
        "inner_val_macro": best_iv,
        "seconds": time.time() - t0,
    }
    return res


def run_cold_target_cv(
    store: CachedTokenStore,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    cfg: PocketTokenConfig,
    *,
    w_rank: float,
    w_bce: float,
    bce_mode: str,
    w_xprot: float,
    w_site: float,
    w_cons: float,
) -> Dict[str, Any]:
    """5-fold target-disjoint CV: train on 80% targets' train_sub, test on held-out 20% targets' val_sub!

    Tests TRUE cold-protein + cold-scaffold generalization (and unseen-protein pocket-gate AUROC!).
    """
    all_targets = np.sort(tr_df["prot_index"].unique())
    rng = np.random.default_rng(SEED + 314)
    folds = np.array_split(rng.permutation(all_targets), 5)

    fold_dfs, sr_t_all, sr_s_all, za_t_all, zc_t_all, ht_all, hs_all = [], [], [], [], [], [], []
    unseen_gate_aucs, unseen_site_aucs, unseen_cons_corrs = [], [], []

    for fi in range(5):
        test_t = set(folds[fi].tolist())
        train_t = set(all_targets.tolist()) - test_t
        tr_f = tr_df[tr_df["prot_index"].isin(train_t)].reset_index(drop=True)
        va_f = va_df[va_df["prot_index"].isin(test_t)].reset_index(drop=True)
        if len(va_f) == 0:
            continue

        # Train quickly (max 16 epochs, patience 4)
        torch.manual_seed(SEED + fi)
        in_tr = tr_f[~tr_f["is_inner_val"]].reset_index(drop=True)
        in_va = tr_f[tr_f["is_inner_val"]].reset_index(drop=True)
        assays = _prepare_assay_list(in_tr)
        known_pos = _build_known_positive_table(in_tr) if w_xprot > 0 else {}

        model = PocketTokenInteractionModel(cfg).to(store.device)
        g_params = [p for n, p in model.named_parameters() if n.startswith(("g_head", "g_attn", "raw_beta"))]
        o_params = [p for n, p in model.named_parameters() if not n.startswith(("g_head", "g_attn", "raw_beta"))]
        opt = torch.optim.AdamW([{"params": o_params, "weight_decay": 2e-2}, {"params": g_params, "weight_decay": 1e-1}], lr=8e-4)

        best_iv, best_state, wait = -999.0, None, 0
        rng_ep = np.random.default_rng(SEED + fi)
        for _ep in range(16):
            model.train()
            order = rng_ep.permutation(len(assays))
            for start in range(0, len(order), 16):
                batch = [assays[i] for i in order[start : start + 16]]
                uniq_p = sorted({a["prot_index"] for a in batch})
                p_to_loc = {pid: i for i, pid in enumerate(uniq_p)}
                lp_l, mid_l, y_l, b_l, lens, own_l = [], [], [], [], [], []
                for ai, a in enumerate(batch):
                    k = len(a["mol_indices"])
                    sel = np.arange(k) if k <= 12 else rng_ep.choice(k, size=12, replace=False)
                    lp_l.append(np.full(len(sel), p_to_loc[a["prot_index"]], dtype=np.int64))
                    mid_l.append(a["mol_indices"][sel])
                    y_l.append(a["pchembl"][sel])
                    b_l.append(a["binary"][sel])
                    lens.append(len(sel))
                    own_l.append(np.full(len(sel), ai, dtype=np.int64))
                loc_p = torch.from_numpy(np.concatenate(lp_l)).to(store.device)
                mol_ids_np = np.concatenate(mid_l)
                y_np = np.concatenate(y_l)
                yi = torch.from_numpy(y_np).to(store.device)
                bi = torch.from_numpy(np.concatenate(b_l)).to(store.device)
                owner_np = np.concatenate(own_l)
                p_tok, p_msk, p_site, p_hs, p_msa, p_hm = store.gather_proteins(uniq_p)
                m_tok, m_msk = store.gather_molecules(mol_ids_np.tolist())
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p_enc = model.encode_proteins_to_pocket_tokens(p_tok, p_msk, p_msa)
                    m_enc = model.encode_molecules_tokens(m_tok, m_msk)
                    hv, _ = model.score_interaction(
                        p_enc["p_pocket"][loc_p], p_enc["w_sel"][loc_p], p_enc["m_sel"][loc_p],
                        m_enc["m_hid"], m_enc["m_mask"],
                    )
                    is_dual_det = (bce_mode == "dual_detached")
                    out = model.combine_scores(
                        hv, m_enc["g_m"],
                        p_enc["f_p_detached"][loc_p] if is_dual_det else p_enc["f_p"][loc_p],
                        f_p_soft=p_enc["f_p_soft"][loc_p],
                        detach_bin_anchor=is_dual_det,
                    )
                    loss_r = soft_pairwise_assay_loss(out["s_rank"].float(), yi, lens, noise_temp=0.77)
                    loss_b = anchored_binary_loss(
                        out["z_act"].float(), bi, yi,
                        bce_mode=bce_mode, z_soft=out["z_soft"].float(), noise_temp=0.77,
                    )
                    if w_xprot > 0.0:
                        loss_xprot = _compute_post_fusion_xprot_loss(
                            model, p_enc, m_enc, uniq_p, loc_p, mol_ids_np, y_np, owner_np,
                            known_pos, rng_ep, store.device, xprot_temp=0.3,
                            max_m2p_anchors=32, max_p2m_anchors=16,
                        )
                    else:
                        loss_xprot = hv.sum() * 0.0
                    loss_site, loss_cons = pocket_auxiliary_losses(p_enc, p_msk, p_site, p_hs, p_msa[:, :, 0], p_hm)
                    loss = w_rank * loss_r + w_bce * loss_b + w_xprot * loss_xprot + w_site * loss_site + w_cons * loss_cons
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            iv_m = _eval_token_model(model, store, in_va, compute_pocket_diagnostics=False)
            if iv_m["ranking"]["true"]["macro_spearman"] > best_iv + 1e-4:
                best_iv, wait = iv_m["ranking"]["true"]["macro_spearman"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= 4:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)

        iv_cal = _eval_token_model(model, store, in_va, compute_pocket_diagnostics=False, return_raw_arrays=True)
        a_c, c_c, b_c = fit_monotonic_platt_calibrator(
            iv_cal["_raw"]["s_rank"], iv_cal["_raw"]["f_p"], in_va["binary_label"].to_numpy()
        )

        # Evaluate on unseen test_t proteins!
        model.eval()
        with torch.inference_mode():
            uniq_p = sorted(va_f["prot_index"].unique().tolist())
            p_to_l = {pid: i for i, pid in enumerate(uniq_p)}
            p_tok, p_msk, p_site, p_hs, p_msa, p_hm = store.gather_proteins(uniq_p)
            p_enc = model.encode_proteins_to_pocket_tokens(p_tok, p_msk, p_msa)

            for li in range(len(uniq_p)):
                L = int(p_msk[li].sum().item())
                if bool(p_hs[li].item()):
                    ys = p_site[li, :L].cpu().numpy()
                    if 0 < ys.sum() < L:
                        unseen_gate_aucs.append(float(roc_auc_score(ys, p_enc["z_gate"][li, :L].cpu().numpy())))
                        unseen_site_aucs.append(float(roc_auc_score(ys, p_enc["z_site"][li, :L].cpu().numpy())))
                if bool(p_hm[li].item()):
                    yt = p_msa[li, :L, 0].cpu().numpy()
                    yp = p_enc["c_hat"][li, :L].cpu().numpy()
                    if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
                        unseen_cons_corrs.append(float(np.corrcoef(yt, yp)[0, 1]))

            p_idx = va_f["prot_index"].to_numpy(dtype=np.int64)
            p_swap = _fixed_swap_ids(p_idx)
            m_idx = va_f["mol_index"].to_numpy(dtype=np.int64)
            n = len(va_f)
            srt, srs, zat, fpt, hvt, hvs = [np.empty(n, dtype=np.float32) for _ in range(6)]
            for s in range(0, n, 256):
                e = min(s + 256, n)
                lp = torch.tensor([p_to_l[int(x)] for x in p_idx[s:e]], dtype=torch.long, device=store.device)
                lps = torch.tensor([p_to_l[int(x)] for x in p_swap[s:e]], dtype=torch.long, device=store.device)
                mtok, mmsk = store.gather_molecules(m_idx[s:e].tolist())
                m_enc = model.encode_molecules_tokens(mtok, mmsk)
                ht, _ = model.score_interaction(p_enc["p_pocket"][lp], p_enc["w_sel"][lp], p_enc["m_sel"][lp], m_enc["m_hid"], m_enc["m_mask"])
                hs, _ = model.score_interaction(p_enc["p_pocket"][lps], p_enc["w_sel"][lps], p_enc["m_sel"][lps], m_enc["m_hid"], m_enc["m_mask"])
                ot = model.combine_scores(ht, m_enc["g_m"], p_enc["f_p"][lp])
                os_ = model.combine_scores(hs, m_enc["g_m"], p_enc["f_p"][lps])
                srt[s:e], zat[s:e], srs[s:e] = ot["s_rank"].cpu().numpy(), ot["z_act"].cpu().numpy(), os_["s_rank"].cpu().numpy()
                fpt[s:e] = ot["f"].cpu().numpy()
                hvt[s:e], hvs[s:e] = ht.cpu().numpy(), hs.cpu().numpy()
            fold_dfs.append(va_f)
            sr_t_all.append(srt)
            sr_s_all.append(srs)
            za_t_all.append(zat)
            zc_t_all.append((a_c * srt + c_c * fpt + b_c).astype(np.float32))
            ht_all.append(hvt)
            hs_all.append(hvs)

    cat_df = pd.concat(fold_dfs, ignore_index=True)
    sr_cat = np.concatenate(sr_t_all)
    srs_cat = np.concatenate(sr_s_all)
    res = evaluate_dual_metrics(
        cat_df,
        sr_cat,
        srs_cat,
        np.concatenate(za_t_all),
        h_only_true=np.concatenate(ht_all),
        h_only_swap=np.concatenate(hs_all),
    )
    cal_m = evaluate_dual_metrics(cat_df, sr_cat, srs_cat, np.concatenate(zc_t_all))
    res["binary_calibrated"] = dict(cal_m["binary"])
    res["binary_calibrated"]["z_cal_macro_spearman"] = cal_m["ranking"]["z_act_macro_spearman"]
    res["unseen_protein_pocket_eval"] = {
        "gate_uniprot_site_auroc": float(np.mean(unseen_gate_aucs)) if unseen_gate_aucs else None,
        "site_head_uniprot_auroc": float(np.mean(unseen_site_aucs)) if unseen_site_aucs else None,
        "cons_head_msa_pearson": float(np.mean(unseen_cons_corrs)) if unseen_cons_corrs else None,
    }
    return res


def _fmt_line(tag: str, r: Dict[str, Any]) -> str:
    rk = r["ranking"]
    bn = r["binary"]
    bc = r.get("binary_calibrated")
    h_s = f"h={rk.get('h_only_true_macro', float('nan')):.4f}(Δh={rk.get('h_only_protein_drop', float('nan')):+.4f})" if "h_only_true_macro" in rk else ""
    cal_s = f" cal(AUC={bc['global_roc_auc']:.4f} LL={bc['log_loss']:.4f})" if bc else ""
    pk = r.get("pocket_diagnostics", {})
    pk_s = f"gateAUC={pk['gate_uniprot_site_auroc']:.3f} cos={pk['ban_within_assay_ligand_cosine']:.3f}" if pk and pk.get("gate_uniprot_site_auroc") is not None else ""
    return (
        f"  [{tag:28s}] rank={rk['true']['macro_spearman']:.4f} (Δ={rk['protein_drop']:+.4f}) {h_s:22s} | "
        f"AUC={bn['global_roc_auc']:.4f} wAUC={bn['within_assay_roc_auc']:.4f} LL={bn['log_loss']:.4f}{cal_s} | {pk_s}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--stages", choices=["12", "2cal", "3", "all"], default="all")
    args = parser.parse_args()

    assert_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu), f"Launch with CUDA_VISIBLE_DEVICES={args.gpu}"
    device = torch.device("cuda:0")
    t_all = time.time()

    tr_df = pd.read_parquet(DIAG2_DIR / "train_sub.parquet")
    va_df = pd.read_parquet(DIAG2_DIR / "val_sub.parquet")
    store = CachedTokenStore(device, require_msa=(args.stages in ("3", "all")))

    out_path = STAGE_DIR / "stages_1_to_3_results.json"
    results: Dict[str, Any] = json.loads(out_path.read_text()) if (args.stages in ("2cal", "3") and out_path.exists()) else {}

    stage2_specs = [
        ("2a_fact_rank_hardbce",       dict(w_rank=1.0, w_bce=0.5, bce_mode="hard", w_xprot=0.0)),
        ("2b_fact_rank_softbce",       dict(w_rank=1.0, w_bce=0.5, bce_mode="soft", w_xprot=0.0)),
        ("2c_fact_xprot0p3_hardbce",   dict(w_rank=1.0, w_bce=0.5, bce_mode="hard", w_xprot=0.3)),
        ("2d_fact_xprot0p3_softbce",   dict(w_rank=1.0, w_bce=0.5, bce_mode="soft", w_xprot=0.3)),
        ("2e_fact_xprot0p75_hardbce",  dict(w_rank=1.0, w_bce=0.5, bce_mode="hard", w_xprot=0.75)),
        ("2f_fact_xprot0p3_dual_det",  dict(w_rank=1.0, w_bce=0.5, bce_mode="dual_detached", w_xprot=0.3)),
        ("2g_fact_xprot0p3_dual_jnt",  dict(w_rank=1.0, w_bce=0.5, bce_mode="dual_joint", w_xprot=0.3)),
    ]

    if args.stages == "2cal":
        s2 = results["stage2"]
        s1_mode = s2["selected_interaction_mode"]
        print(f"\n=== [STAGE 2b — Calibrated Dual Soft+Hard Anchored Head] (mode={s1_mode}) ===", flush=True)
        for name, kw in stage2_specs[-2:]:
            r = train_token_arm(
                store, tr_df, va_df,
                PocketTokenConfig(top_k=64, interaction_mode=s1_mode, factorized=True),
                **kw,
            )
            s2[name] = r
            print(_fmt_line(name, r), flush=True)
        results["stage2"] = s2
        write_json(out_path, results)
        print(f"\n[STAGE 2cal COMPLETE] in {time.time() - t_all:.1f}s!", flush=True)
        return

    if args.stages in ("12", "all"):
        # 0. Full dual anchor for existing M012 (epoch 6, trained on all 1.68M rows!)
        m012_dual = evaluate_dual_metrics(
            va_df,
            va_df["m012_ranking_score"].to_numpy(),
            va_df["m012_shuffled_score"].to_numpy(),
            va_df["m012_activity_logits"].to_numpy(),
        )
        results["anchor_m012_ep6_full1p68M"] = m012_dual
        print("=== [Anchor] M012 ep6 (1.68M train, SELFormer-CLS + ESM2-35M) ===", flush=True)
        print(_fmt_line("anchor_m012_ep6", m012_dual), flush=True)

        # ---------------- STAGE 1: Whole-Molecule Tokens vs Mean-Pooling ----------------
        print("\n=== [STAGE 1] Whole-Molecule Tokens (BAN / BAN+MaxSim) vs Mean-Pooled MLP (K=64, R + hard BCE) ===", flush=True)
        s1: Dict[str, Any] = {}
        s1["1a_pooled_mlp"] = train_pooled_arm(store, tr_df, va_df)
        print(_fmt_line("1a_pooled_mlp", s1["1a_pooled_mlp"]), flush=True)

        s1["1b_token_ban_k64"] = train_token_arm(
            store, tr_df, va_df,
            PocketTokenConfig(top_k=64, interaction_mode="ban", factorized=False),
            w_rank=1.0, w_bce=0.5, bce_mode="hard", w_xprot=0.0,
        )
        print(_fmt_line("1b_token_ban_k64", s1["1b_token_ban_k64"]), flush=True)

        s1["1c_token_ban_maxsim_k64"] = train_token_arm(
            store, tr_df, va_df,
            PocketTokenConfig(top_k=64, interaction_mode="ban_maxsim", factorized=False),
            w_rank=1.0, w_bce=0.5, bce_mode="hard", w_xprot=0.0,
        )
        print(_fmt_line("1c_token_ban_maxsim_k64", s1["1c_token_ban_maxsim_k64"]), flush=True)
        results["stage1"] = s1
        write_json(out_path, results)

        # Pick best Stage 1 interaction mode strictly by inner_val!
        s1_mode = (
            "ban_maxsim"
            if s1["1c_token_ban_maxsim_k64"]["meta"]["inner_val_macro"] >= s1["1b_token_ban_k64"]["meta"]["inner_val_macro"]
            else "ban"
        )
        print(f"--> Stage 1 inner_val winner interaction_mode = {s1_mode!r}", flush=True)

        # ---------------- STAGE 2: Unified Anchored Loss + Post-Fusion Cross-Protein ----------------
        print("\n=== [STAGE 2] Factorized Anchored Score + Post-Fusion Cross-Protein & Hard-Inactive Loss ===", flush=True)
        s2: Dict[str, Any] = {"selected_interaction_mode": s1_mode}
        for name, kw in stage2_specs:
            r = train_token_arm(
                store, tr_df, va_df,
                PocketTokenConfig(top_k=64, interaction_mode=s1_mode, factorized=True),
                **kw,
            )
            s2[name] = r
            print(_fmt_line(name, r), flush=True)
        results["stage2"] = s2
        write_json(out_path, results)
        if args.stages == "12":
            print(f"\n[STAGES 1-2 COMPLETE] in {time.time() - t_all:.1f}s!", flush=True)
            return

    s2 = results["stage2"]
    s1_mode = s2["selected_interaction_mode"]

    # Select best Stage 2 loss spec strictly by inner_val macro (among post-fusion xprot arms!)
    xprot_names = [
        n for n in (
            "2c_fact_xprot0p3_hardbce",
            "2d_fact_xprot0p3_softbce",
            "2e_fact_xprot0p75_hardbce",
            "2f_fact_xprot0p3_dual_det",
            "2g_fact_xprot0p3_dual_jnt",
        )
        if n in s2
    ]
    best_s2_name = max(xprot_names, key=lambda k: s2[k]["meta"]["inner_val_macro"])
    best_s2_kw = dict(stage2_specs[[n for n, _ in stage2_specs].index(best_s2_name)][1])
    print(f"--> Stage 2 inner_val winner (with post-fusion xprot) = {best_s2_name} ({best_s2_kw})", flush=True)

    # ---------------- STAGE 3: Pocket Gate K=64 vs K=128 + UniProt/MSA Aux vs Direct MSA ----------------
    print("\n=== [STAGE 3] Pocket Localization: K=64 vs K=128 + UniProt Site & MSA Conservation Aux vs Direct MSA ===", flush=True)
    s3: Dict[str, Any] = {"selected_stage2": best_s2_name, "selected_stage2_weights": best_s2_kw, "seen_splitB": {}, "cold_target_5fold": {}}

    for K in (64, 128):
        s3_arms = [
            (f"3a_no_aux_K{K}",           dict(use_msa_input=False, w_site=0.0, w_cons=0.0)),
            (f"3b_uniprot_aux_K{K}",      dict(use_msa_input=False, w_site=0.3, w_cons=0.0)),
            (f"3c_msa_aux_K{K}",          dict(use_msa_input=False, w_site=0.0, w_cons=0.5)),
            (f"3d_uniprot_msa_aux_K{K}",  dict(use_msa_input=False, w_site=0.3, w_cons=0.5)),
            (f"3e_msa_direct_in_K{K}",    dict(use_msa_input=True,  w_site=0.3, w_cons=0.5)),
        ]
        for name, pkw in s3_arms:
            cfg = PocketTokenConfig(
                top_k=K,
                interaction_mode=s1_mode,
                factorized=True,
                use_msa_input=pkw["use_msa_input"],
            )
            r = train_token_arm(
                store, tr_df, va_df, cfg,
                w_site=pkw["w_site"], w_cons=pkw["w_cons"], **best_s2_kw,
            )
            s3["seen_splitB"][name] = r
            print(_fmt_line(name, r), flush=True)
        results["stage3"] = s3
        write_json(out_path, results)

    # 5-fold Cold-Target + Cold-Scaffold CV at best K (comparing no_aux vs uniprot_msa_aux vs msa_direct_input!)
    best_K = 64 if s3["seen_splitB"]["3d_uniprot_msa_aux_K64"]["meta"]["inner_val_macro"] >= s3["seen_splitB"]["3d_uniprot_msa_aux_K128"]["meta"]["inner_val_macro"] else 128
    print(f"\n=== [STAGE 3 — COLD TARGET + COLD SCAFFOLD 5-FOLD CV at K={best_K}] ===", flush=True)
    for cname, use_msa_in, ws, wc in [
        (f"cold_no_aux_K{best_K}",          False, 0.0, 0.0),
        (f"cold_uniprot_msa_aux_K{best_K}", False, 0.3, 0.5),
        (f"cold_msa_direct_in_K{best_K}",   True,  0.3, 0.5),
    ]:
        cfg = PocketTokenConfig(top_k=best_K, interaction_mode=s1_mode, factorized=True, use_msa_input=use_msa_in)
        rc = run_cold_target_cv(store, tr_df, va_df, cfg, w_site=ws, w_cons=wc, **best_s2_kw)
        s3["cold_target_5fold"][cname] = rc
        unp = rc["unseen_protein_pocket_eval"]
        print(
            _fmt_line(cname, rc)
            + f" [UNSEEN-PROT gateAUC={unp['gate_uniprot_site_auroc']:.3f} siteAUC={unp['site_head_uniprot_auroc']:.3f} consR={unp['cons_head_msa_pearson']:.3f}]",
            flush=True,
        )

    results["stage3"] = s3
    results["total_elapsed_seconds"] = time.time() - t_all
    write_json(out_path, results)
    print(f"\n[ALL STAGES 1-3 COMPLETE] in {results['total_elapsed_seconds']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
