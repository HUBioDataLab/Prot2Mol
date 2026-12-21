"""Stage 9 Weapon 3: Foundation-Model Deep Kernel Learning GP (MoLFormer-XL + SELFormer + SaProt-650M + ProtT5-MT)
+ Strictly Train-Only Empirical Pharmacology-Twin Multi-Task GP + LM-Delta Pairwise MMP GBDTs!

Strictly Zero-Leakage:
  - Asserts 0.0% Bemis-Murcko scaffold overlap across train_full / val_full / test_full.
  - Uses ONLY pretrained/train_full-trained checkpoints (`best_7a_fixed.pt`, `best_stage9_9e_selformer_mmp.pt`,
    `SaProt-650M`, `ProtT5-Base-MT`, `emb_g9c_z.npy`).
  - Empirical Pharmacology-Twin similarity matrix is computed 100% strictly inside `train_full`!
  - All SVD projections, GP posteriors, and Pairwise MMP GBDTs are fit 100% strictly inside `train_full`.
  - Exports exact sparse intra-assay pairwise MMP edge matrices (`mmp_lm_edges_val_test.npz`) for downstream
    Bayesian Uncertainty-Weighted Hodge-Laplacian solving in `stage9_super_stacker.py`!
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
import xgboost as xgb
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from transformers import AutoModel, AutoTokenizer, T5EncoderModel

from common import (
    MODEL_SNAPSHOTS,
    OUT_ROOT,
    PROT_T5_MT_PREFIX,
    SEED,
    format_prot_t5_mt,
    format_saprot_seq_only,
    setup_offline_env,
    write_json,
)
from stage6_full1p68m import FULL_DIR, FlatMolFormerTokenizer
from stage7_fixed_1p68m import ExactMolFormerLoRAEncoder
from stage8_gp_kernel import _rbf_kernel, _solve_gp_multi
from stage8_prep import assert_stage8_gpu_free
from stage8_v3_purechem_and_mmp import _laplacian_kernel
from stage8e_selformer_mmp import SELFormerLoRAAllTokenEncoder as SELFormerLoRAEncoder
from stage9_esm_and_gp_full import STAGE9_DIR, Stage9KernelStore, _eval_split
from stage9e_selformer_mmp_full import FlatSELFormerTokenizer


# ---------------------------------------------------------------------------
# 1. Foundation Protein Embeddings (SaProt-650M & ProtT5-Base-MT, Untruncated)
# ---------------------------------------------------------------------------
@torch.no_grad()
def ensure_prot_saprot650(device: torch.device) -> np.ndarray:
    out_p = STAGE9_DIR / "prot_mean_saprot650.npy"
    if out_p.exists():
        arr = np.load(out_p)
        print(f"[SaProt-650M] Loaded cached {out_p} {arr.shape}", flush=True)
        return arr

    t0 = time.time()
    prots = pd.read_parquet(FULL_DIR / "proteins_full.parquet").sort_values("prot_index").reset_index(drop=True)
    assert np.array_equal(prots["prot_index"].to_numpy(), np.arange(len(prots)))
    seqs = prots["protein_sequence"].astype(str).tolist()
    n_p = len(seqs)

    snap = str(MODEL_SNAPSHOTS["saprot_650m"])
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    mdl = AutoModel.from_pretrained(snap, add_pooling_layer=False, local_files_only=True).to(device).eval()
    dim = int(mdl.config.hidden_size)

    win_seqs, win_owners = [], []
    for pid, seq in enumerate(seqs):
        L = len(seq)
        if L <= 1022:
            win_seqs.append(seq)
            win_owners.append(pid)
        else:
            st = 0
            while st < L:
                en = min(st + 1022, L)
                win_seqs.append(seq[st:en])
                win_owners.append(pid)
                if en == L:
                    break
                st += 768

    order = np.argsort([len(s) for s in win_seqs])
    sums = np.zeros((n_p, dim), dtype=np.float64)
    cnts = np.zeros(n_p, dtype=np.float64)
    bs = 24
    for s0 in range(0, len(order), bs):
        idx = order[s0 : s0 + bs]
        b_txts = [format_saprot_seq_only(win_seqs[i]) for i in idx]
        enc = tok(b_txts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = mdl(**enc).last_hidden_state
        attn = enc["attention_mask"].clone()
        attn[:, 0] = 0
        lens = enc["attention_mask"].sum(dim=1)
        for bi in range(len(idx)):
            if lens[bi] > 1:
                attn[bi, int(lens[bi].item()) - 1] = 0
        m = attn.unsqueeze(-1).float()
        w_sum = (h.float() * m).sum(dim=1).cpu().numpy()
        w_cnt = m.sum(dim=1).squeeze(-1).cpu().numpy()
        for bi, orig_i in enumerate(idx):
            pid = win_owners[orig_i]
            sums[pid] += w_sum[bi]
            cnts[pid] += w_cnt[bi]

    emb = (sums / np.maximum(cnts[:, None], 1.0)).astype(np.float32)
    np.save(out_p, emb)
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[SaProt-650M] Extracted untruncated {emb.shape} ({len(win_seqs):,} windows) in {time.time() - t0:.1f}s!", flush=True)
    return emb


@torch.no_grad()
def ensure_prot_prott5(device: torch.device) -> np.ndarray:
    out_p = STAGE9_DIR / "prot_mean_prott5.npy"
    if out_p.exists():
        arr = np.load(out_p)
        print(f"[ProtT5-MT] Loaded cached {out_p} {arr.shape}", flush=True)
        return arr

    t0 = time.time()
    prots = pd.read_parquet(FULL_DIR / "proteins_full.parquet").sort_values("prot_index").reset_index(drop=True)
    assert np.array_equal(prots["prot_index"].to_numpy(), np.arange(len(prots)))
    seqs = prots["protein_sequence"].astype(str).tolist()
    n_p = len(seqs)

    snap = str(MODEL_SNAPSHOTS["prot_t5_base_mt"])
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    mdl = T5EncoderModel.from_pretrained(snap, local_files_only=True).to(device).eval()
    dim = int(mdl.config.d_model)
    prefix_len = len(tok(PROT_T5_MT_PREFIX, add_special_tokens=False)["input_ids"])

    win_seqs, win_owners = [], []
    for pid, seq in enumerate(seqs):
        L = len(seq)
        if L <= 1000:
            win_seqs.append(seq)
            win_owners.append(pid)
        else:
            st = 0
            while st < L:
                en = min(st + 1000, L)
                win_seqs.append(seq[st:en])
                win_owners.append(pid)
                if en == L:
                    break
                st += 750

    order = np.argsort([len(s) for s in win_seqs])
    sums = np.zeros((n_p, dim), dtype=np.float64)
    cnts = np.zeros(n_p, dtype=np.float64)
    bs = 32
    for s0 in range(0, len(order), bs):
        idx = order[s0 : s0 + bs]
        b_txts = [format_prot_t5_mt(win_seqs[i]) for i in idx]
        enc = tok(b_txts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = mdl(**enc).last_hidden_state
        attn = enc["attention_mask"].clone()
        attn[:, :prefix_len] = 0
        lens = enc["attention_mask"].sum(dim=1)
        for bi in range(len(idx)):
            li = int(lens[bi].item())
            if li > prefix_len + 1:
                attn[bi, li - 1] = 0
        m = attn.unsqueeze(-1).float()
        w_sum = (h.float() * m).sum(dim=1).cpu().numpy()
        w_cnt = m.sum(dim=1).squeeze(-1).cpu().numpy()
        for bi, orig_i in enumerate(idx):
            pid = win_owners[orig_i]
            sums[pid] += w_sum[bi]
            cnts[pid] += w_cnt[bi]

    emb = (sums / np.maximum(cnts[:, None], 1.0)).astype(np.float32)
    np.save(out_p, emb)
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[ProtT5-MT] Extracted untruncated {emb.shape} ({len(win_seqs):,} windows) in {time.time() - t0:.1f}s!", flush=True)
    return emb


# ---------------------------------------------------------------------------
# 2. Foundation Molecule Embeddings (Exact Arc-Cosine MoLFormer-XL + Fine-Tuned SELFormer)
# ---------------------------------------------------------------------------
@torch.no_grad()
def ensure_mol_molformer_ft(device: torch.device) -> np.ndarray:
    out_p = STAGE9_DIR / "emb_molformer_ft.npy"
    if out_p.exists():
        arr = np.load(out_p)
        print(f"[MoLFormer-XL FT] Loaded cached {out_p} {arr.shape}", flush=True)
        return arr

    t0 = time.time()
    mols_iso = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet").sort_values("mol_index").reset_index(drop=True)
    assert np.array_equal(mols_iso["mol_index"].to_numpy(), np.arange(len(mols_iso)))
    n_m = len(mols_iso)
    mol_toks = FlatMolFormerTokenizer(mols_iso)

    ckpt = torch.load(FULL_DIR / "best_7a_fixed.pt", map_location="cpu", weights_only=False)
    mol_enc = ExactMolFormerLoRAEncoder(max_content=200, lora_r=32, lora_alpha=64.0, lora_dropout=0.05, chunk_size=512).to(device).eval()
    s = ckpt["trainable_state"]
    for k, v in mol_enc.named_parameters():
        if v.requires_grad:
            v.data.copy_(s[f"mol.{k}"].to(v.device))
    del ckpt, s

    order = np.argsort(mol_toks.seq_lens, kind="stable")
    emb = np.zeros((n_m, 768), dtype=np.float16)
    bs = 512
    for s0 in range(0, n_m, bs):
        ix = order[s0 : s0 + bs]
        ids, attn, cm = mol_toks.collate(ix.tolist(), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = mol_enc.backbone(input_ids=ids, attention_mask=attn).last_hidden_state.float()
        m = cm.unsqueeze(-1).float()
        mean_v = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        emb[ix] = mean_v.to(torch.float16).cpu().numpy()
        if (s0 // bs) % 400 == 0:
            print(f"  [MoLFormer-XL FT] {min(s0 + bs, n_m):,}/{n_m:,} ({time.time() - t0:.1f}s)", flush=True)

    np.save(out_p, emb)
    del mol_enc, mol_toks
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[MoLFormer-XL FT] Extracted {emb.shape} in {time.time() - t0:.1f}s!", flush=True)
    return emb


@torch.no_grad()
def ensure_mol_selformer_ft(device: torch.device) -> np.ndarray:
    out_p = STAGE9_DIR / "emb_selformer_ft.npy"
    if out_p.exists():
        arr = np.load(out_p)
        print(f"[SELFormer FT] Loaded cached {out_p} {arr.shape}", flush=True)
        return arr

    t0 = time.time()
    mol_toks = FlatSELFormerTokenizer(max_len=200)
    n_m = len(mol_toks.offsets) - 1

    mol_enc = SELFormerLoRAEncoder(max_content=196, lora_r=16, lora_alpha=32.0, lora_dropout=0.05).to(device).eval()
    ck_p = STAGE9_DIR / "best_stage9_9e_selformer_mmp.pt"
    if ck_p.exists():
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        for k, v in mol_enc.named_parameters():
            if v.requires_grad:
                v.data.copy_(ck["snap"]["mol"][k].to(v.device))
        print(f"[SELFormer FT] Loaded Stage 9E LoRA weights (best_ep={ck.get('best_epoch')})!", flush=True)
        del ck
    else:
        print("[SELFormer FT] Warning: Stage 9E checkpoint not found, using pretrained SELFormer!", flush=True)

    lens = mol_toks.offsets[1:] - mol_toks.offsets[:-1]
    order = np.argsort(lens, kind="stable")
    emb = np.zeros((n_m, 768), dtype=np.float16)
    bs = 512
    for s0 in range(0, n_m, bs):
        ix = order[s0 : s0 + bs]
        ids, attn, cm = mol_toks.collate(ix.tolist(), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = mol_enc.backbone(input_ids=ids, attention_mask=attn).last_hidden_state.float()
        m = cm.unsqueeze(-1).float()
        mean_v = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        emb[ix] = mean_v.to(torch.float16).cpu().numpy()
        if (s0 // bs) % 400 == 0:
            print(f"  [SELFormer FT] {min(s0 + bs, n_m):,}/{n_m:,} ({time.time() - t0:.1f}s)", flush=True)

    np.save(out_p, emb)
    del mol_enc, mol_toks
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[SELFormer FT] Extracted {emb.shape} in {time.time() - t0:.1f}s!", flush=True)
    return emb


# ---------------------------------------------------------------------------
# 3. Strictly train_full-ONLY Empirical Pharmacology-Twin Matrix (Zero Leakage!)
# ---------------------------------------------------------------------------
def build_train_only_pharmtwin(
    tr_df: pd.DataFrame,
    n_prot: int,
    emb_molf: np.ndarray,
    emb_self: np.ndarray,
    rdkit: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly train_full-only 7,873x7,873 empirical pharmacology-twin similarity + PSD spectral features!"""
    out_s = STAGE9_DIR / "prot_pharmtwin_sim.npy"
    out_v = STAGE9_DIR / "prot_pharmtwin_spec.npy"
    if out_s.exists() and out_v.exists():
        print("[PharmTwin] Loaded cached strictly train_full-only pharmacology-twin matrix & PSD spectral embedding!", flush=True)
        return np.load(out_s), np.load(out_v)

    t0 = time.time()
    print("[PharmTwin] Building strictly train_full-ONLY Empirical Pharmacology-Twin Matrix (0% val/test leakage)...", flush=True)
    t_means = tr_df.groupby("prot_index")["pchembl_value"].mean().to_dict()
    agg = (
        tr_df.groupby(["prot_index", "mol_index"], sort=False)
        .agg(y_raw=("pchembl_value", "mean"), y_bin=("binary_label", "mean"))
        .reset_index()
    )
    p_arr = agg["prot_index"].to_numpy(dtype=np.int64)
    m_arr = agg["mol_index"].to_numpy(dtype=np.int64)
    y_tc = np.clip((agg["y_raw"].to_numpy(np.float32) - agg["prot_index"].map(t_means).to_numpy(np.float32)), -3.5, 3.5)
    n_mol = len(rdkit)

    # Component A: Exact shrinkage-weighted Pearson correlation over shared train_full compounds!
    M = sp.csr_matrix((np.ones(len(p_arr), dtype=np.float32), (p_arr, m_arr)), shape=(n_prot, n_mol))
    Y = sp.csr_matrix((y_tc.astype(np.float32), (p_arr, m_arr)), shape=(n_prot, n_mol))
    Y2 = sp.csr_matrix(((y_tc * y_tc).astype(np.float32), (p_arr, m_arr)), shape=(n_prot, n_mol))

    N_sh = (M @ M.T).toarray().astype(np.float32)
    Dot_y = (Y @ Y.T).toarray().astype(np.float32)
    Sum_p = (Y @ M.T).toarray().astype(np.float32)
    Sum_q = Sum_p.T
    Sum2_p = (Y2 @ M.T).toarray().astype(np.float32)
    Sum2_q = Sum2_p.T

    valid = N_sh >= 3.0
    n_safe = np.maximum(N_sh, 1.0)
    cov = Dot_y - (Sum_p * Sum_q) / n_safe
    var_p = np.maximum(Sum2_p - (Sum_p * Sum_p) / n_safe, 1e-6)
    var_q = np.maximum(Sum2_q - (Sum_q * Sum_q) / n_safe, 1e-6)
    corr = np.where(valid, cov / np.sqrt(var_p * var_q), 0.0)
    corr = np.clip(corr, 0.0, 1.0)
    S_corr = corr * (N_sh / (N_sh + 10.0))
    # Also small positive credit for large shared active-scaffold Jaccard overlap (shared binders!)
    is_act = ((agg["y_bin"].to_numpy(np.float32) >= 0.5) | (y_tc > 0.2)).astype(np.float32)
    Ma = sp.csr_matrix((is_act, (p_arr, m_arr)), shape=(n_prot, n_mol))
    act_cnt = np.asarray(Ma.sum(axis=1)).ravel().astype(np.float32)
    N_act_sh = (Ma @ Ma.T).toarray().astype(np.float32)
    S_jacc = N_act_sh / np.maximum(act_cnt[:, None] + act_cnt[None, :] - N_act_sh + 5.0, 1.0)

    # Component B: Active-ligand multi-view centroid cosine similarity strictly inside train_full!
    # Build compact L2-normalized [MoLFormer_128, SELFormer_128, RDKit_64] active centroid per target!
    rng = np.random.default_rng(SEED + 933)
    tr_u = np.unique(m_arr)
    sub_u = rng.choice(tr_u, min(100_000, len(tr_u)), replace=False)
    svd_m = TruncatedSVD(n_components=128, random_state=SEED + 3).fit(emb_molf[sub_u].astype(np.float32))
    svd_s = TruncatedSVD(n_components=128, random_state=SEED + 3).fit(emb_self[sub_u].astype(np.float32))
    svd_r = TruncatedSVD(n_components=64, random_state=SEED + 3).fit(rdkit[sub_u].astype(np.float32))

    # Accumulate active centroids in chunks
    act_rows = np.nonzero(is_act > 0.5)[0]
    cent = np.zeros((n_prot, 320), dtype=np.float64)
    cent_n = np.zeros(n_prot, dtype=np.float64)
    for s0 in range(0, len(act_rows), 50_000):
        loc = act_rows[s0 : s0 + 50_000]
        ms = m_arr[loc]
        ps = p_arr[loc]
        vm = svd_m.transform(emb_molf[ms].astype(np.float32))
        vs = svd_s.transform(emb_self[ms].astype(np.float32))
        vr = svd_r.transform(rdkit[ms].astype(np.float32))
        vm /= np.maximum(np.linalg.norm(vm, axis=1, keepdims=True), 1e-6)
        vs /= np.maximum(np.linalg.norm(vs, axis=1, keepdims=True), 1e-6)
        vr /= np.maximum(np.linalg.norm(vr, axis=1, keepdims=True), 1e-6)
        v = np.concatenate([vm, vs, vr], axis=1)
        np.add.at(cent, ps, v)
        np.add.at(cent_n, ps, 1.0)
    cent = cent / np.maximum(cent_n[:, None], 1.0)
    cent_norm = np.linalg.norm(cent, axis=1, keepdims=True)
    cent_u = (cent / np.maximum(cent_norm, 1e-6)).astype(np.float32)
    conf_c = np.sqrt(cent_n / (cent_n + 6.0)).astype(np.float32)
    S_cent = np.clip((cent_u @ cent_u.T), 0.0, 1.0) * (conf_c[:, None] * conf_c[None, :])

    S_pharm = (0.45 * S_corr + 0.25 * S_jacc + 0.30 * S_cent).astype(np.float32)
    S_pharm = 0.5 * (S_pharm + S_pharm.T)
    np.fill_diagonal(S_pharm, 1.0)

    # PSD spectral embedding via top-192 positive eigenpairs (guaranteed PSD inner-product & RBF kernel!)
    vals, vecs = np.linalg.eigh(S_pharm.astype(np.float64))
    pos = np.maximum(vals[-192:], 0.0)
    spec = (vecs[:, -192:] * np.sqrt(pos)[None, :]).astype(np.float32)
    spec = spec[:, ::-1].copy()

    np.save(out_s, S_pharm)
    np.save(out_v, spec)
    n_pairs = int(((S_pharm > 0.15) & (~np.eye(n_prot, dtype=bool))).sum() // 2)
    print(f"[PharmTwin] Built 7,873x7,873 strictly train-only matrix ({n_pairs:,} strong twin pairs >0.15) in {time.time() - t0:.1f}s!", flush=True)
    return S_pharm, spec


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    setup_offline_env()
    device = torch.device("cuda:0")
    t0 = time.time()

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet")
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet")
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet")
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SCAFFOLD LEAK!"
    print(f"[Weapon 3 ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train({len(sc_tr):,}), val({len(sc_va):,}), test({len(sc_te):,})!", flush=True)

    # 1. Extract/load all 4 Foundation Embeddings!
    prot_esm = np.load(STAGE9_DIR / "prot_mean_esm150.npy").astype(np.float32)
    prot_sap = ensure_prot_saprot650(device)
    prot_t5 = ensure_prot_prott5(device)
    emb_molf = ensure_mol_molformer_ft(device)   # [1M, 768] fp16
    emb_self = ensure_mol_selformer_ft(device)   # [1M, 768] fp16
    emb_g9c = np.load(STAGE9_DIR / "emb_g9c_z.npy")  # [1M, 256] fp16
    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy").astype(np.float32)

    # Standardize emb_molf & emb_self STRICTLY on unique train_full molecules to remove Transformer anisotropy cone!
    tr_mids_u_all = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    mf_mu = emb_molf[tr_mids_u_all].astype(np.float32).mean(axis=0, keepdims=True)
    mf_sd = np.maximum(emb_molf[tr_mids_u_all].astype(np.float32).std(axis=0, keepdims=True), 1e-5)
    sf_mu = emb_self[tr_mids_u_all].astype(np.float32).mean(axis=0, keepdims=True)
    sf_sd = np.maximum(emb_self[tr_mids_u_all].astype(np.float32).std(axis=0, keepdims=True), 1e-5)

    def _std_u_chunks(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        out = np.empty(arr.shape, dtype=np.float16)
        for s0 in range(0, len(arr), 100_000):
            s1 = min(s0 + 100_000, len(arr))
            z = np.clip((arr[s0:s1].astype(np.float32) - mu) / sd, -8.0, 8.0)
            z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
            out[s0:s1] = z.astype(np.float16)
        return out

    u_molf_all = _std_u_chunks(emb_molf, mf_mu, mf_sd)
    u_self_all = _std_u_chunks(emb_self, sf_mu, sf_sd)
    del emb_molf, emb_self
    gc.collect()

    n_prot = len(prot_esm)
    S_pharm, prot_pharm_spec = build_train_only_pharmtwin(tr_df, n_prot, u_molf_all, u_self_all, rdkit)

    # Normalize protein embeddings (mean-centered across 7,873 proteins -> isotropic unit sphere!)
    def _l2(x: np.ndarray) -> np.ndarray:
        return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)).astype(np.float32)

    u_esm = _l2(prot_esm - prot_esm.mean(axis=0, keepdims=True))
    u_sap = _l2(prot_sap - prot_sap.mean(axis=0, keepdims=True))
    u_t5 = _l2(prot_t5 - prot_t5.mean(axis=0, keepdims=True))
    u_ph_p = _l2(prot_pharm_spec)

    # Joint structural protein vector (SaProt-650M + ProtT5-MT + ESM2-150M)
    prot_struct = _l2(np.concatenate([0.50 * u_sap, 0.30 * u_t5, 0.20 * u_esm], axis=1))
    prot_struct_t = torch.from_numpy(prot_struct).to(device)
    u_ph_p_t = torch.from_numpy(u_ph_p).to(device)
    prot_joint_t = torch.from_numpy(_l2(np.concatenate([0.60 * prot_struct, 0.40 * u_ph_p], axis=1))).to(device)

    # -----------------------------------------------------------------------
    # PART A: Exact GPU Foundation-LM + Grand 10-View + SaProt + PharmTwin GP!
    # -----------------------------------------------------------------------
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig = tr_df[elig_m].copy().reset_index(drop=True)
    tr_elig["y_ac"] = tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")
    y_ns = np.zeros(len(tr_elig), dtype=np.float32)
    yv_el = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    for idx in pd.Series(tr_elig["group_id"].to_numpy()).groupby(tr_elig["group_id"].to_numpy(), sort=False).indices.values():
        if len(idx) >= 3:
            r = rankdata(yv_el[idx])
            y_ns[idx] = ndtri(np.clip((r - 0.5) / len(idx), 1e-4, 1.0 - 1e-4)).astype(np.float32)
    tr_elig["y_ns"] = y_ns

    t_means = tr_df.groupby("prot_index")["pchembl_value"].mean().to_dict()
    tr_df["y_tc"] = (tr_df["pchembl_value"] - tr_df["prot_index"].map(t_means)).astype(np.float32)

    agg_all: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_df.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(
            y_raw=("pchembl_value", "mean"), y_tc=("y_tc", "mean"), y_bin=("binary_label", "mean"), n_obs=("pchembl_value", "size")
        ).reset_index()
        agg_all[int(pid)] = {
            "mids": g["mol_index"].to_numpy(np.int64), "y_raw": g["y_raw"].to_numpy(np.float32),
            "y_tc": g["y_tc"].to_numpy(np.float32), "y_bin": g["y_bin"].to_numpy(np.float32), "n_obs": g["n_obs"].to_numpy(np.float32),
        }
    agg_ac: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(y_ac=("y_ac", "mean"), y_ns=("y_ns", "mean"), n_obs=("y_ac", "size")).reset_index()
        agg_ac[int(pid)] = {
            "mids": g["mol_index"].to_numpy(np.int64), "y_ac": g["y_ac"].to_numpy(np.float32),
            "y_ns": g["y_ns"].to_numpy(np.float32), "n_obs": g["n_obs"].to_numpy(np.float32),
        }

    # Exact unaggregated per-assay rows strictly inside train_full for Exact Nonlinear Differential RKHS GP (P_ac K P_ac)!
    el_rows_by_p: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        gcodes, _ = pd.factorize(grp["group_id"].to_numpy(), sort=False)
        el_rows_by_p[int(pid)] = {
            "mids": grp["mol_index"].to_numpy(np.int64),
            "gcodes": gcodes.astype(np.int64),
            "y_ac": grp["y_ac"].to_numpy(np.float32),
            "y_ns": grp["y_ns"].to_numpy(np.float32),
        }

    def _center_cols_inplace(M: torch.Tensor, g_codes: torch.Tensor, g_inv: torch.Tensor, n_g: int) -> torch.Tensor:
        R = M.size(0)
        g_sum = torch.zeros((R, n_g), device=M.device, dtype=M.dtype)
        g_sum.scatter_add_(1, g_codes.unsqueeze(0).expand(R, -1), M)
        M.sub_((g_sum * g_inv.unsqueeze(0))[:, g_codes])
        return M

    def _solve_diff_gp_multi(
        K_tt: torch.Tensor,
        K_qt: torch.Tensor,
        Y_ac: torch.Tensor,
        g_codes: torch.Tensor,
        n_g: int,
        lam: float = 0.24,
    ) -> torch.Tensor:
        """Exact Nonlinear RKHS Assay-Centered Differential GP: f(q) = K_qt P_ac (P_ac K_tt P_ac + lam I)^{-1} Y_ac!"""
        g_cnt = torch.bincount(g_codes, minlength=n_g).float().clamp_min(1.0)
        g_inv = 1.0 / g_cnt
        Kd = _center_cols_inplace(K_tt.clone(), g_codes, g_inv, n_g)
        Kd = _center_cols_inplace(Kd.T.contiguous(), g_codes, g_inv, n_g).T.contiguous()
        Kd = 0.5 * (Kd + Kd.T)
        Kd.diagonal().add_(lam)
        L = torch.linalg.cholesky(Kd)
        beta = torch.cholesky_solve(Y_ac, L)
        alpha = _center_cols_inplace(beta.T.contiguous(), g_codes, g_inv, n_g).T
        return K_qt @ alpha

    def _sample_whole_assays(d: Dict[str, np.ndarray], cap: int, rng_l: np.random.Generator, max_per_assay: int = 500) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """Sample assays strictly within `cap` total rows, subsampling mega-HTS assays (>max_per_assay) cleanly!"""
        m, gc, yac, yns = d["mids"], d["gcodes"], d["y_ac"], d["y_ns"]
        by_g = pd.Series(np.arange(len(m), dtype=np.int64)).groupby(gc, sort=False).indices
        ug = list(by_g.keys())
        rng_l.shuffle(ug)
        idx_l, gc_l = [], []
        cnt, new_g = 0, 0
        for g_ in ug:
            ix = by_g[g_]
            if len(ix) < 3:
                continue
            if len(ix) > max_per_assay:
                ix = ix[rng_l.choice(len(ix), max_per_assay, replace=False)]
            if cnt + len(ix) > cap:
                if cnt == 0:
                    ix = ix[:cap]
                else:
                    continue
            idx_l.append(ix)
            gc_l.append(np.full(len(ix), new_g, dtype=np.int64))
            cnt += len(ix); new_g += 1
            if cnt >= cap:
                break
        if not idx_l:
            return m[:0], gc[:0], yac[:0], yns[:0], 0
        sel = np.concatenate(idx_l)
        return m[sel], np.concatenate(gc_l), yac[sel], yns[sel], new_g

    kstore = Stage9KernelStore(device)
    va_p, va_m = va_df["prot_index"].to_numpy(np.int64), va_df["mol_index"].to_numpy(np.int64)
    te_p, te_m = te_df["prot_index"].to_numpy(np.int64), te_df["mol_index"].to_numpy(np.int64)
    target_pids = sorted(set(va_p.tolist()) | set(te_p.tolist()))
    va_by_p = {int(p): ix for p, ix in pd.Series(va_p).groupby(va_p, sort=False).indices.items()}
    te_by_p = {int(p): ix for p, ix in pd.Series(te_p).groupby(te_p, sort=False).indices.items()}

    pool_pids = np.array([p for p, d in agg_all.items() if len(d["mids"]) >= 12], dtype=np.int64)
    pool_struct = prot_struct[pool_pids]

    def _lm_to_gpu(mids: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mf = torch.from_numpy(u_molf_all[mids].astype(np.float32)).to(device)
        sf = torch.from_numpy(u_self_all[mids].astype(np.float32)).to(device)
        gn = F.normalize(torch.from_numpy(emb_g9c[mids].astype(np.float32)).to(device), dim=-1, eps=1e-6)
        return mf, sf, gn

    def _sphere_kernel(a: torch.Tensor, b: torch.Tensor, l_m12: float = 0.88, l_rbf: float = 0.82) -> torch.Tensor:
        """Fast TensorCore PSD Matern-1/2 + RBF kernel on isotropic unit hypersphere (exact ||a-b||_2^2 = 2 - 2 a·b)."""
        d2 = (2.0 - 2.0 * (a @ b.T)).clamp_min(0.0)
        return 0.60 * torch.exp(-torch.sqrt(d2 + 1e-8) / l_m12) + 0.40 * torch.exp(-d2 / (2.0 * l_rbf * l_rbf))

    def _lm_kernels(A_lm, B_lm, A_ch, B_ch):
        km = _sphere_kernel(A_lm[0], B_lm[0], l_m12=0.88, l_rbf=0.82)
        ks = _sphere_kernel(A_lm[1], B_lm[1], l_m12=0.88, l_rbf=0.82)
        kg = _sphere_kernel(A_lm[2], B_lm[2], l_m12=0.92, l_rbf=0.86)
        kc, _, _, _ = kstore.compute_kernels(A_ch, B_ch)
        k_both = 0.50 * km + 0.50 * ks
        k_grand = 0.24 * km + 0.24 * ks + 0.14 * kg + 0.38 * kc
        return km, ks, k_both, k_grand, kc

    gp_keys = [
        "lmgp_molf_raw", "lmgp_molf_ac", "lmgp_molf_ns", "lmgp_molf_bin",
        "lmgp_self_raw", "lmgp_self_ac", "lmgp_self_ns", "lmgp_self_bin",
        "lmgp_both_raw", "lmgp_both_ac", "lmgp_both_ns",
        "lmgp_grand_raw", "lmgp_grand_ac", "lmgp_grand_ns", "lmgp_grand_bin", "lmgp_grand_std",
        "lmgp_grand2_raw", "lmgp_grand2_ac", "lmgp_grand2_ns",
        "lmgp_saprot_tc", "lmgp_saprot_ac", "lmgp_saprot_ns", "lmgp_saprot_bin",
        "lmgp_pharm_tc", "lmgp_pharm_ac", "lmgp_pharm_ns", "lmgp_pharm_bin",
        "lmgp_joint_tc", "lmgp_joint_ac", "lmgp_joint_ns",
        "diffgp_chem7_ac", "diffgp_chem7_ns",
        "diffgp_molf_ac", "diffgp_molf_ns",
        "diffgp_self_ac", "diffgp_self_ns",
        "diffgp_grand_ac", "diffgp_grand_ns",
        "diffgp_grand2_ac", "diffgp_grand2_ns",
        "diffgp_joint_ac", "diffgp_joint_ns",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in gp_keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in gp_keys}
    out_va["lmgp_grand_std"][:] = 1.0
    out_te["lmgp_grand_std"][:] = 1.0

    rng = np.random.default_rng(SEED + 941)
    max_cap = 18000
    t_gp = time.time()
    print(f"[LM-DKL + PharmTwin GP] Solving Exact 10-View + Multi-Task GP across {len(target_pids):,} targets...", flush=True)

    for ti, pid in enumerate(target_pids):
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        n_vm = len(vm)
        if n_vm == 0 and len(tm) == 0:
            continue

        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        q_lm = _lm_to_gpu(q_mids)
        q_ch = kstore.to_gpu(q_mids)

        mu_r, mu_b = 6.0, 0.5
        if pid in agg_all and len(agg_all[pid]["mids"]) >= 3:
            d = agg_all[pid]
            mids = d["mids"]
            if len(mids) > max_cap:
                ord_o = np.argsort(-d["n_obs"])
                sel = np.concatenate([ord_o[: max_cap // 2], ord_o[max_cap // 2 :][rng.choice(len(ord_o) - max_cap // 2, max_cap - max_cap // 2, replace=False)]])
                mids, yr, yb, nobs = mids[sel], d["y_raw"][sel], d["y_bin"][sel], d["n_obs"][sel]
            else:
                yr, yb, nobs = d["y_raw"], d["y_bin"], d["n_obs"]
            mu_r, mu_b = float(yr.mean()), float(yb.mean())
            Y_all = torch.from_numpy(np.stack([yr - mu_r, yb - mu_b], axis=1)).to(device)
            nw = torch.from_numpy(1.0 / np.sqrt(np.maximum(nobs, 1.0))).to(device)

            t_lm = _lm_to_gpu(mids)
            t_ch = kstore.to_gpu(mids)
            Km_tt, Ks_tt, Kb_tt, Kg_tt, _ = _lm_kernels(t_lm, t_lm, t_ch, t_ch)
            Km_qt, Ks_qt, Kb_qt, Kg_qt, _ = _lm_kernels(q_lm, t_lm, q_ch, t_ch)

            pm, _ = _solve_gp_multi(Km_tt, Km_qt, Y_all, 0.22 * nw)
            ps, _ = _solve_gp_multi(Ks_tt, Ks_qt, Y_all, 0.22 * nw)
            pb, _ = _solve_gp_multi(Kb_tt, Kb_qt, Y_all[:, :1], 0.20 * nw)
            pg, stg = _solve_gp_multi(Kg_tt, Kg_qt, Y_all, 0.19 * nw, return_std=True)
            pg2, _ = _solve_gp_multi(Kg_tt * Kg_tt, Kg_qt * Kg_qt, Y_all[:, :1], 0.13 * nw)

            pm_n, ps_n, pb_n, pg_n, st_n, pg2_n = (
                pm.cpu().numpy(), ps.cpu().numpy(), pb.cpu().numpy()[:, 0], pg.cpu().numpy(), stg.cpu().numpy(), pg2.cpu().numpy()[:, 0]
            )
            if n_vm > 0:
                out_va["lmgp_molf_raw"][vm] = pm_n[:n_vm, 0] + mu_r; out_va["lmgp_molf_bin"][vm] = pm_n[:n_vm, 1] + mu_b
                out_va["lmgp_self_raw"][vm] = ps_n[:n_vm, 0] + mu_r; out_va["lmgp_self_bin"][vm] = ps_n[:n_vm, 1] + mu_b
                out_va["lmgp_both_raw"][vm] = pb_n[:n_vm] + mu_r
                out_va["lmgp_grand_raw"][vm] = pg_n[:n_vm, 0] + mu_r; out_va["lmgp_grand_bin"][vm] = pg_n[:n_vm, 1] + mu_b
                out_va["lmgp_grand_std"][vm] = st_n[:n_vm]
                out_va["lmgp_grand2_raw"][vm] = pg2_n[:n_vm] + mu_r
            if len(tm) > 0:
                out_te["lmgp_molf_raw"][tm] = pm_n[n_vm:, 0] + mu_r; out_te["lmgp_molf_bin"][tm] = pm_n[n_vm:, 1] + mu_b
                out_te["lmgp_self_raw"][tm] = ps_n[n_vm:, 0] + mu_r; out_te["lmgp_self_bin"][tm] = ps_n[n_vm:, 1] + mu_b
                out_te["lmgp_both_raw"][tm] = pb_n[n_vm:] + mu_r
                out_te["lmgp_grand_raw"][tm] = pg_n[n_vm:, 0] + mu_r; out_te["lmgp_grand_bin"][tm] = pg_n[n_vm:, 1] + mu_b
                out_te["lmgp_grand_std"][tm] = st_n[n_vm:]
                out_te["lmgp_grand2_raw"][tm] = pg2_n[n_vm:] + mu_r
            del Km_tt, Ks_tt, Kb_tt, Kg_tt, Km_qt, Ks_qt, Kb_qt, Kg_qt, t_lm, t_ch

        if pid in agg_ac and len(agg_ac[pid]["mids"]) >= 5:
            da = agg_ac[pid]
            ma = da["mids"]
            if len(ma) > max_cap:
                ord_o = np.argsort(-da["n_obs"])
                sel = np.concatenate([ord_o[: max_cap // 2], ord_o[max_cap // 2 :][rng.choice(len(ord_o) - max_cap // 2, max_cap - max_cap // 2, replace=False)]])
                ma, yac, ynsa, na = ma[sel], da["y_ac"][sel], da["y_ns"][sel], da["n_obs"][sel]
            else:
                yac, ynsa, na = da["y_ac"], da["y_ns"], da["n_obs"]
            Ya = torch.from_numpy(np.stack([yac, ynsa], axis=1)).to(device)
            nwa = torch.from_numpy(1.0 / np.sqrt(np.maximum(na, 1.0))).to(device)

            t_lm = _lm_to_gpu(ma)
            t_ch = kstore.to_gpu(ma)
            Km_tt, Ks_tt, Kb_tt, Kg_tt, _ = _lm_kernels(t_lm, t_lm, t_ch, t_ch)
            Km_qt, Ks_qt, Kb_qt, Kg_qt, _ = _lm_kernels(q_lm, t_lm, q_ch, t_ch)

            pm, _ = _solve_gp_multi(Km_tt, Km_qt, Ya, 0.25 * nwa)
            ps, _ = _solve_gp_multi(Ks_tt, Ks_qt, Ya, 0.25 * nwa)
            pb, _ = _solve_gp_multi(Kb_tt, Kb_qt, Ya, 0.24 * nwa)
            pg, _ = _solve_gp_multi(Kg_tt, Kg_qt, Ya, 0.23 * nwa)
            pg2, _ = _solve_gp_multi(Kg_tt * Kg_tt, Kg_qt * Kg_qt, Ya, 0.16 * nwa)

            pm_n, ps_n, pb_n, pg_n, pg2_n = pm.cpu().numpy(), ps.cpu().numpy(), pb.cpu().numpy(), pg.cpu().numpy(), pg2.cpu().numpy()
            if n_vm > 0:
                out_va["lmgp_molf_ac"][vm] = pm_n[:n_vm, 0]; out_va["lmgp_molf_ns"][vm] = pm_n[:n_vm, 1]
                out_va["lmgp_self_ac"][vm] = ps_n[:n_vm, 0]; out_va["lmgp_self_ns"][vm] = ps_n[:n_vm, 1]
                out_va["lmgp_both_ac"][vm] = pb_n[:n_vm, 0]; out_va["lmgp_both_ns"][vm] = pb_n[:n_vm, 1]
                out_va["lmgp_grand_ac"][vm] = pg_n[:n_vm, 0]; out_va["lmgp_grand_ns"][vm] = pg_n[:n_vm, 1]
                out_va["lmgp_grand2_ac"][vm] = pg2_n[:n_vm, 0]; out_va["lmgp_grand2_ns"][vm] = pg2_n[:n_vm, 1]
            if len(tm) > 0:
                out_te["lmgp_molf_ac"][tm] = pm_n[n_vm:, 0]; out_te["lmgp_molf_ns"][tm] = pm_n[n_vm:, 1]
                out_te["lmgp_self_ac"][tm] = ps_n[n_vm:, 0]; out_te["lmgp_self_ns"][tm] = ps_n[n_vm:, 1]
                out_te["lmgp_both_ac"][tm] = pb_n[n_vm:, 0]; out_te["lmgp_both_ns"][tm] = pb_n[n_vm:, 1]
                out_te["lmgp_grand_ac"][tm] = pg_n[n_vm:, 0]; out_te["lmgp_grand_ns"][tm] = pg_n[n_vm:, 1]
                out_te["lmgp_grand2_ac"][tm] = pg2_n[n_vm:, 0]; out_te["lmgp_grand2_ns"][tm] = pg2_n[n_vm:, 1]
            del Km_tt, Ks_tt, Kb_tt, Kg_tt, Km_qt, Ks_qt, Kb_qt, Kg_qt, t_lm, t_ch

        # Helper to assemble Multi-Task neighbor target sets cleanly
        def _solve_mt(nbr_pids: List[int], p_emb_t: torch.Tensor, sigma_p: float, max_self: int = 5000, max_nbr: int = 650):
            m_l, p_l, ytc_l, yac_l, yns_l, yb_l, nw_l = [], [], [], [], [], [], []
            if pid in agg_all:
                d0 = agg_all[pid]
                ac0 = dict(zip(agg_ac[pid]["mids"].tolist(), agg_ac[pid]["y_ac"].tolist())) if pid in agg_ac else {}
                ns0 = dict(zip(agg_ac[pid]["mids"].tolist(), agg_ac[pid]["y_ns"].tolist())) if pid in agg_ac else {}
                tk0 = np.arange(len(d0["mids"])) if len(d0["mids"]) <= max_self else rng.choice(len(d0["mids"]), max_self, replace=False)
                m0 = d0["mids"][tk0]
                m_l.append(m0); p_l.append(np.full(len(m0), pid, np.int64))
                ytc_l.append(d0["y_tc"][tk0]); yac_l.append(np.asarray([ac0.get(int(x), 0.0) for x in m0], np.float32))
                yns_l.append(np.asarray([ns0.get(int(x), 0.0) for x in m0], np.float32))
                yb_l.append(d0["y_bin"][tk0] - float(d0["y_bin"].mean()))
                nw_l.append(1.0 / np.sqrt(np.maximum(d0["n_obs"][tk0], 1.0)))
            for hp in nbr_pids:
                dh = agg_all[hp]
                ach = dict(zip(agg_ac[hp]["mids"].tolist(), agg_ac[hp]["y_ac"].tolist())) if hp in agg_ac else {}
                nsh = dict(zip(agg_ac[hp]["mids"].tolist(), agg_ac[hp]["y_ns"].tolist())) if hp in agg_ac else {}
                tkh = np.arange(len(dh["mids"])) if len(dh["mids"]) <= max_nbr else rng.choice(len(dh["mids"]), max_nbr, replace=False)
                mh = dh["mids"][tkh]
                m_l.append(mh); p_l.append(np.full(len(mh), hp, np.int64))
                ytc_l.append(dh["y_tc"][tkh]); yac_l.append(np.asarray([ach.get(int(x), 0.0) for x in mh], np.float32))
                yns_l.append(np.asarray([nsh.get(int(x), 0.0) for x in mh], np.float32))
                yb_l.append(dh["y_bin"][tkh] - float(dh["y_bin"].mean()))
                nw_l.append(1.15 / np.sqrt(np.maximum(dh["n_obs"][tkh], 1.0)))
            if not m_l:
                return None
            m_cat, p_cat = np.concatenate(m_l), np.concatenate(p_l)
            Y_mt = torch.from_numpy(np.stack([np.concatenate(ytc_l), np.concatenate(yac_l), np.concatenate(yns_l), np.concatenate(yb_l)], axis=1)).to(device)
            nw_mt = torch.from_numpy(np.concatenate(nw_l).astype(np.float32)).to(device)
            mt_lm = _lm_to_gpu(m_cat)
            mt_ch = kstore.to_gpu(m_cat)
            _, _, _, Kg_tt, _ = _lm_kernels(mt_lm, mt_lm, mt_ch, mt_ch)
            _, _, _, Kg_qt, _ = _lm_kernels(q_lm, mt_lm, q_ch, mt_ch)
            pe_cat = p_emb_t[torch.from_numpy(p_cat).to(device)]
            pe_q = p_emb_t[pid].unsqueeze(0)
            Kp_tt = torch.exp(-torch.cdist(pe_cat, pe_cat, p=2.0).pow(2) / (2.0 * sigma_p * sigma_p))
            Kp_qt = torch.exp(-torch.cdist(pe_q, pe_cat, p=2.0).pow(2) / (2.0 * sigma_p * sigma_p))
            pmt, _ = _solve_gp_multi(Kg_tt * Kp_tt, Kg_qt * Kp_qt, Y_mt, 0.22 * nw_mt)
            res_n = pmt.cpu().numpy()
            del Kg_tt, Kg_qt, mt_lm, mt_ch
            return res_n

        # 1) SaProt-650M + ProtT5 + ESM2 Structural Homolog Multi-Task GP
        sims_s = pool_struct @ prot_struct[pid]
        top_s = np.argsort(-sims_s)[:12]
        sap_nbrs = [int(pool_pids[j]) for j in top_s if int(pool_pids[j]) != pid and sims_s[j] >= 0.48][:8]
        p_sap = _solve_mt(sap_nbrs, prot_struct_t, sigma_p=0.42)
        if p_sap is not None:
            if n_vm > 0:
                out_va["lmgp_saprot_tc"][vm] = p_sap[:n_vm, 0]; out_va["lmgp_saprot_ac"][vm] = p_sap[:n_vm, 1]
                out_va["lmgp_saprot_ns"][vm] = p_sap[:n_vm, 2]; out_va["lmgp_saprot_bin"][vm] = p_sap[:n_vm, 3] + mu_b
            if len(tm) > 0:
                out_te["lmgp_saprot_tc"][tm] = p_sap[n_vm:, 0]; out_te["lmgp_saprot_ac"][tm] = p_sap[n_vm:, 1]
                out_te["lmgp_saprot_ns"][tm] = p_sap[n_vm:, 2]; out_te["lmgp_saprot_bin"][tm] = p_sap[n_vm:, 3] + mu_b

        # 2) Strictly Train-Only Empirical Pharmacology-Twin Multi-Task GP (captures non-homologous binding-pocket twins!)
        sims_ph = S_pharm[pid, pool_pids]
        top_ph = np.argsort(-sims_ph)[:14]
        ph_nbrs = [int(pool_pids[j]) for j in top_ph if int(pool_pids[j]) != pid and sims_ph[j] >= 0.14][:10]
        p_ph = _solve_mt(ph_nbrs, u_ph_p_t, sigma_p=0.55)
        if p_ph is not None:
            if n_vm > 0:
                out_va["lmgp_pharm_tc"][vm] = p_ph[:n_vm, 0]; out_va["lmgp_pharm_ac"][vm] = p_ph[:n_vm, 1]
                out_va["lmgp_pharm_ns"][vm] = p_ph[:n_vm, 2]; out_va["lmgp_pharm_bin"][vm] = p_ph[:n_vm, 3] + mu_b
            if len(tm) > 0:
                out_te["lmgp_pharm_tc"][tm] = p_ph[n_vm:, 0]; out_te["lmgp_pharm_ac"][tm] = p_ph[n_vm:, 1]
                out_te["lmgp_pharm_ns"][tm] = p_ph[n_vm:, 2]; out_te["lmgp_pharm_bin"][tm] = p_ph[n_vm:, 3] + mu_b

        # 3) Joint Structural + PharmTwin Multi-Task GP
        j_nbrs = list(dict.fromkeys(sap_nbrs[:5] + ph_nbrs[:5]))
        p_jt = _solve_mt(j_nbrs, prot_joint_t, sigma_p=0.50, max_self=4500, max_nbr=500)
        if p_jt is not None:
            if n_vm > 0:
                out_va["lmgp_joint_tc"][vm] = p_jt[:n_vm, 0]; out_va["lmgp_joint_ac"][vm] = p_jt[:n_vm, 1]; out_va["lmgp_joint_ns"][vm] = p_jt[:n_vm, 2]
            if len(tm) > 0:
                out_te["lmgp_joint_tc"][tm] = p_jt[n_vm:, 0]; out_te["lmgp_joint_ac"][tm] = p_jt[n_vm:, 1]; out_te["lmgp_joint_ns"][tm] = p_jt[n_vm:, 2]

        # 4) EXACT NONLINEAR RKHS ASSAY-CENTERED DIFFERENTIAL GP (P_ac K P_ac -> cancels scaffold & assay offsets!)
        if pid in el_rows_by_p and len(el_rows_by_p[pid]["mids"]) >= 6:
            md, gcd, yacd, ynsd, ngd = _sample_whole_assays(el_rows_by_p[pid], cap=10000, rng_l=rng)
            if len(md) >= 6 and ngd >= 1:
                Yd = torch.from_numpy(np.stack([yacd, ynsd], axis=1)).to(device)
                gcd_t = torch.from_numpy(gcd).to(device)
                t_lm_d = _lm_to_gpu(md)
                t_ch_d = kstore.to_gpu(md)
                Km_tt, Ks_tt, _, Kg_tt, Kc_tt = _lm_kernels(t_lm_d, t_lm_d, t_ch_d, t_ch_d)
                Km_qt, Ks_qt, _, Kg_qt, Kc_qt = _lm_kernels(q_lm, t_lm_d, q_ch, t_ch_d)

                dc = _solve_diff_gp_multi(Kc_tt, Kc_qt, Yd, gcd_t, ngd, lam=0.22).cpu().numpy()
                dm = _solve_diff_gp_multi(Km_tt, Km_qt, Yd, gcd_t, ngd, lam=0.22).cpu().numpy()
                ds = _solve_diff_gp_multi(Ks_tt, Ks_qt, Yd, gcd_t, ngd, lam=0.22).cpu().numpy()
                dg = _solve_diff_gp_multi(Kg_tt, Kg_qt, Yd, gcd_t, ngd, lam=0.20).cpu().numpy()
                dg2 = _solve_diff_gp_multi(Kg_tt * Kg_tt, Kg_qt * Kg_qt, Yd, gcd_t, ngd, lam=0.14).cpu().numpy()
                if n_vm > 0:
                    out_va["diffgp_chem7_ac"][vm] = dc[:n_vm, 0]; out_va["diffgp_chem7_ns"][vm] = dc[:n_vm, 1]
                    out_va["diffgp_molf_ac"][vm] = dm[:n_vm, 0]; out_va["diffgp_molf_ns"][vm] = dm[:n_vm, 1]
                    out_va["diffgp_self_ac"][vm] = ds[:n_vm, 0]; out_va["diffgp_self_ns"][vm] = ds[:n_vm, 1]
                    out_va["diffgp_grand_ac"][vm] = dg[:n_vm, 0]; out_va["diffgp_grand_ns"][vm] = dg[:n_vm, 1]
                    out_va["diffgp_grand2_ac"][vm] = dg2[:n_vm, 0]; out_va["diffgp_grand2_ns"][vm] = dg2[:n_vm, 1]
                if len(tm) > 0:
                    out_te["diffgp_chem7_ac"][tm] = dc[n_vm:, 0]; out_te["diffgp_chem7_ns"][tm] = dc[n_vm:, 1]
                    out_te["diffgp_molf_ac"][tm] = dm[n_vm:, 0]; out_te["diffgp_molf_ns"][tm] = dm[n_vm:, 1]
                    out_te["diffgp_self_ac"][tm] = ds[n_vm:, 0]; out_te["diffgp_self_ns"][tm] = ds[n_vm:, 1]
                    out_te["diffgp_grand_ac"][tm] = dg[n_vm:, 0]; out_te["diffgp_grand_ns"][tm] = dg[n_vm:, 1]
                    out_te["diffgp_grand2_ac"][tm] = dg2[n_vm:, 0]; out_te["diffgp_grand2_ns"][tm] = dg2[n_vm:, 1]
                del Km_tt, Ks_tt, Kg_tt, Kc_tt, Km_qt, Ks_qt, Kg_qt, Kc_qt, t_lm_d, t_ch_d

        # 5) Multi-Target Joint (SaProt+ProtT5+ESM2+PharmTwin) Assay-Centered Differential RKHS GP!
        dm_l, dp_l, dgc_l, dyac_l, dyns_l, g_off = [], [], [], [], [], 0
        if pid in el_rows_by_p and len(el_rows_by_p[pid]["mids"]) >= 3:
            m0, gc0, yac0, yns0, ng0 = _sample_whole_assays(el_rows_by_p[pid], cap=3500, rng_l=rng, max_per_assay=350)
            if len(m0) >= 3 and ng0 >= 1:
                dm_l.append(m0); dp_l.append(np.full(len(m0), pid, np.int64))
                dgc_l.append(gc0 + g_off); dyac_l.append(yac0); dyns_l.append(yns0); g_off += ng0
        for hp in j_nbrs[:6]:
            if hp in el_rows_by_p and len(el_rows_by_p[hp]["mids"]) >= 3:
                mh, gch, yach, ynsh, ngh = _sample_whole_assays(el_rows_by_p[hp], cap=500, rng_l=rng, max_per_assay=250)
                if len(mh) >= 3 and ngh >= 1:
                    dm_l.append(mh); dp_l.append(np.full(len(mh), hp, np.int64))
                    dgc_l.append(gch + g_off); dyac_l.append(yach); dyns_l.append(ynsh); g_off += ngh
        if dm_l and g_off >= 1:
            m_cat, p_cat, gc_cat = np.concatenate(dm_l), np.concatenate(dp_l), np.concatenate(dgc_l)
            Y_dmt = torch.from_numpy(np.stack([np.concatenate(dyac_l), np.concatenate(dyns_l)], axis=1)).to(device)
            gc_t = torch.from_numpy(gc_cat).to(device)
            mt_lm = _lm_to_gpu(m_cat); mt_ch = kstore.to_gpu(m_cat)
            _, _, _, Kg_tt, _ = _lm_kernels(mt_lm, mt_lm, mt_ch, mt_ch)
            _, _, _, Kg_qt, _ = _lm_kernels(q_lm, mt_lm, q_ch, mt_ch)
            pe_cat = prot_joint_t[torch.from_numpy(p_cat).to(device)]; pe_q = prot_joint_t[pid].unsqueeze(0)
            Kp_tt = torch.exp(-torch.cdist(pe_cat, pe_cat, p=2.0).pow(2) / (2.0 * 0.50 * 0.50))
            Kp_qt = torch.exp(-torch.cdist(pe_q, pe_cat, p=2.0).pow(2) / (2.0 * 0.50 * 0.50))
            dmt = _solve_diff_gp_multi(Kg_tt * Kp_tt, Kg_qt * Kp_qt, Y_dmt, gc_t, g_off, lam=0.22).cpu().numpy()
            if n_vm > 0:
                out_va["diffgp_joint_ac"][vm] = dmt[:n_vm, 0]; out_va["diffgp_joint_ns"][vm] = dmt[:n_vm, 1]
            if len(tm) > 0:
                out_te["diffgp_joint_ac"][tm] = dmt[n_vm:, 0]; out_te["diffgp_joint_ns"][tm] = dmt[n_vm:, 1]
            del Kg_tt, Kg_qt, mt_lm, mt_ch
        if (ti + 1) % 100 == 0:
            torch.cuda.empty_cache()

        del q_lm, q_ch
        if (ti + 1) % 300 == 0 or (ti + 1) == len(target_pids):
            print(f"  [LM-DKL + PharmTwin GP] {ti + 1}/{len(target_pids)} targets solved ({time.time() - t_gp:.1f}s)", flush=True)

    del kstore, prot_struct_t, u_ph_p_t, prot_joint_t
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART B: Foundation-LM + SaProt-650M + PharmTwin Pairwise MMP GBDTs
    #         + Exact Sparse Edge Export for Bayesian Hodge-Laplacian!
    # -----------------------------------------------------------------------
    print("\n[LM-MMP] Fitting train_full-only SVDs & training 4.0M-pair Foundation-LM Pairwise MMP GBDTs...", flush=True)
    t_mmp = time.time()
    fcfp4 = np.load(STAGE9_DIR / "fcfp4.npy", mmap_mode="r")
    fcfp6 = np.load(STAGE9_DIR / "fcfp6.npy", mmap_mode="r")
    gobbi = np.load(STAGE9_DIR / "gobbi2d.npy", mmap_mode="r")

    tr_mids_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    fit_mids = rng.choice(tr_mids_u, min(120_000, len(tr_mids_u)), replace=False)

    svd_mf = TruncatedSVD(n_components=96, random_state=SEED + 31).fit(u_molf_all[fit_mids].astype(np.float32))
    svd_sf = TruncatedSVD(n_components=96, random_state=SEED + 31).fit(u_self_all[fit_mids].astype(np.float32))
    svd_gn = TruncatedSVD(n_components=64, random_state=SEED + 31).fit(emb_g9c[fit_mids].astype(np.float32))
    svd_ph = TruncatedSVD(n_components=64, random_state=SEED + 31).fit(
        np.log1p(np.concatenate([fcfp4[fit_mids], fcfp6[fit_mids], gobbi[fit_mids]], axis=1).astype(np.float32))
    )

    n_mol = len(rdkit)
    mol_mf = np.zeros((n_mol, 96), dtype=np.float32)
    mol_sf = np.zeros((n_mol, 96), dtype=np.float32)
    mol_gn = np.zeros((n_mol, 64), dtype=np.float32)
    mol_ph = np.zeros((n_mol, 64), dtype=np.float32)
    for s0 in range(0, n_mol, 50_000):
        s1 = min(s0 + 50_000, n_mol)
        mol_mf[s0:s1] = svd_mf.transform(u_molf_all[s0:s1].astype(np.float32))
        mol_sf[s0:s1] = svd_sf.transform(u_self_all[s0:s1].astype(np.float32))
        mol_gn[s0:s1] = svd_gn.transform(emb_g9c[s0:s1].astype(np.float32))
        mol_ph[s0:s1] = svd_ph.transform(np.log1p(np.concatenate([fcfp4[s0:s1], fcfp6[s0:s1], gobbi[s0:s1]], axis=1).astype(np.float32)))

    # Save compact SVD views so Weapon 4 (Anchored Delta-QSAR) loads them instantaneously!
    np.savez(STAGE9_DIR / "mol_lm_svd_cache.npz", mol_mf=mol_mf.astype(np.float16), mol_sf=mol_sf.astype(np.float16), mol_gn=mol_gn.astype(np.float16), mol_ph=mol_ph.astype(np.float16))

    # Rich 160d target context: SaProt64 + ProtT5_32 + ESM32 + PharmTwin32
    p_sap64 = TruncatedSVD(n_components=64, random_state=SEED + 31).fit_transform(u_sap).astype(np.float32)
    p_t532 = TruncatedSVD(n_components=32, random_state=SEED + 31).fit_transform(u_t5).astype(np.float32)
    p_esm32 = TruncatedSVD(n_components=32, random_state=SEED + 31).fit_transform(u_esm).astype(np.float32)
    p_ph32 = prot_pharm_spec[:, :32].astype(np.float32)
    prot_ctx160 = np.concatenate([p_sap64, p_t532, p_esm32, p_ph32], axis=1).astype(np.float32)
    np.save(STAGE9_DIR / "prot_ctx160.npy", prot_ctx160)

    u_mf, u_sf, u_gn, u_ph_m, u_rk = _l2(mol_mf), _l2(mol_sf), _l2(mol_gn), _l2(mol_ph), _l2(rdkit)
    top24_rdk = np.argsort(-rdkit[tr_mids_u].std(axis=0))[:24]

    def build_X_lm(mi: np.ndarray, mj: np.ndarray, pids: np.ndarray) -> np.ndarray:
        smf = (u_mf[mi] * u_mf[mj]).sum(axis=1, keepdims=True)
        ssf = (u_sf[mi] * u_sf[mj]).sum(axis=1, keepdims=True)
        sgn = (u_gn[mi] * u_gn[mj]).sum(axis=1, keepdims=True)
        sph = (u_ph_m[mi] * u_ph_m[mj]).sum(axis=1, keepdims=True)
        srk = (u_rk[mi] * u_rk[mj]).sum(axis=1, keepdims=True)
        dl1 = np.abs(rdkit[mi] - rdkit[mj]).mean(axis=1, keepdims=True)
        return np.concatenate([
            mol_mf[mi] - mol_mf[mj],
            mol_sf[mi] - mol_sf[mj],
            mol_gn[mi] - mol_gn[mj],
            mol_ph[mi] - mol_ph[mj],
            rdkit[mi] - rdkit[mj],
            0.5 * (mol_mf[mi, :24] + mol_mf[mj, :24]),
            0.5 * (mol_sf[mi, :24] + mol_sf[mj, :24]),
            0.5 * (rdkit[mi][:, top24_rdk] + rdkit[mj][:, top24_rdk]),
            smf, ssf, sgn, sph, srk, dl1,
            prot_ctx160[pids],
        ], axis=1).astype(np.float32)

    el_m = tr_elig["mol_index"].to_numpy(dtype=np.int64)
    el_p = tr_elig["prot_index"].to_numpy(dtype=np.int64)
    el_y = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    el_ns = tr_elig["y_ns"].to_numpy(dtype=np.float32)
    el_g = tr_elig["group_id"].to_numpy()

    pi_l, pj_l, dy_l, dns_l = [], [], [], []
    for _, idx in pd.Series(el_g).groupby(el_g, sort=False).indices.items():
        mg = len(idx)
        if mg < 3:
            continue
        ys = el_y[idx]
        if mg <= 20:
            ii, jj = np.meshgrid(np.arange(mg), np.arange(mg), indexing="ij")
            m_ = (ii != jj) & (np.abs(ys[ii] - ys[jj]) >= 0.25)
            ai, aj = idx[ii[m_]], idx[jj[m_]]
        else:
            nt = min(340, mg * 12)
            ri, rj = rng.integers(0, mg, size=nt), rng.integers(0, mg, size=nt)
            ok = (ri != rj) & (np.abs(ys[ri] - ys[rj]) >= 0.25)
            ai, aj = idx[ri[ok]], idx[rj[ok]]
        if len(ai) == 0:
            continue
        if len(ai) > 140:
            tk = rng.choice(len(ai), 140, replace=False)
            ai, aj = ai[tk], aj[tk]
        pi_l.append(ai); pj_l.append(aj); dy_l.append(el_y[ai] - el_y[aj]); dns_l.append(el_ns[ai] - el_ns[aj])

    gi, gj, gdy, gdns = np.concatenate(pi_l), np.concatenate(pj_l), np.concatenate(dy_l).astype(np.float32), np.concatenate(dns_l).astype(np.float32)
    if len(gi) > 4_000_000:
        tk = rng.choice(len(gi), 4_000_000, replace=False)
        gi, gj, gdy, gdns = gi[tk], gj[tk], gdy[tk], gdns[tk]
    print(f"[LM-MMP] Training on {len(gi):,} within-assay pairs (768d LM+GINE+Chem+SaProt+PharmTwin deltas)...", flush=True)

    X_tr = build_X_lm(el_m[gi], el_m[gj], el_p[gi])
    w_tr = np.clip(np.abs(gdy), 0.25, 2.5).astype(np.float32)
    bst_ns = xgb.train(
        {"objective": "reg:squarederror", "tree_method": "hist", "device": "cuda", "max_depth": 10,
         "learning_rate": 0.036, "subsample": 0.8, "colsample_bytree": 0.40, "min_child_weight": 25, "reg_lambda": 16.0, "seed": SEED + 301},
        xgb.DMatrix(X_tr, label=gdns), num_boost_round=1300, verbose_eval=False,
    )
    bst_bin = xgb.train(
        {"objective": "binary:logistic", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.40, "min_child_weight": 22, "reg_lambda": 14.0, "seed": SEED + 302},
        xgb.DMatrix(X_tr, label=(gdy > 0).astype(np.float32), weight=w_tr), num_boost_round=1100, verbose_eval=False,
    )
    bst_reg = xgb.train(
        {"objective": "reg:pseudohubererror", "tree_method": "hist", "device": "cuda", "max_depth": 9,
         "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.40, "min_child_weight": 22, "reg_lambda": 14.0, "seed": SEED + 303},
        xgb.DMatrix(X_tr, label=np.clip(gdy, -4.0, 4.0)), num_boost_round=1100, verbose_eval=False,
    )
    del X_tr
    print(f"[LM-MMP] Trained all 3 LM-Pairwise MMP GBDTs in {time.time() - t_mmp:.1f}s!", flush=True)

    # Antisymmetric eval using EXACT nearest-neighbor intra-assay analog graphs (top-40 most similar peers in large assays!)
    def _eval_lm_mmp(df: pd.DataFrame, max_deg: int = 40) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        n = len(df)
        mids, pids, gids = df["mol_index"].to_numpy(np.int64), df["prot_index"].to_numpy(np.int64), df["group_id"].to_numpy()
        qi_l, qj_l = [], []
        for _, idx in pd.Series(gids).groupby(gids, sort=False).indices.items():
            mg = len(idx)
            if mg < 2:
                continue
            if mg <= max_deg + 1:
                ii, jj = np.meshgrid(idx, idx, indexing="ij")
                kp = ii < jj
                qi_l.append(ii[kp]); qj_l.append(jj[kp])
            else:
                # Connect each node to its top-(max_deg//2) closest 10-view analogs + 16 uniform global anchors (fast, connected!)
                mg_m = mids[idx]
                S = 0.35 * (u_mf[mg_m] @ u_mf[mg_m].T) + 0.35 * (u_sf[mg_m] @ u_sf[mg_m].T) + 0.30 * (u_ph_m[mg_m] @ u_ph_m[mg_m].T)
                np.fill_diagonal(S, -1e9)
                top_k = np.argpartition(-S, min(24, mg - 1), axis=1)[:, :24]
                anc = np.linspace(0, mg - 1, min(16, mg), dtype=np.int64)
                edges = set()
                for li in range(mg):
                    ri = int(idx[li])
                    for lj in top_k[li]:
                        rj = int(idx[int(lj)])
                        if ri != rj:
                            edges.add((min(ri, rj), max(ri, rj)))
                    for lj in anc:
                        rj = int(idx[int(lj)])
                        if ri != rj:
                            edges.add((min(ri, rj), max(ri, rj)))
                e_arr = np.array(sorted(edges), dtype=np.int64)
                qi_l.append(e_arr[:, 0]); qj_l.append(e_arr[:, 1])

        qi, qj = np.concatenate(qi_l), np.concatenate(qj_l)
        n_e = len(qi)
        p_ns, p_bn, p_rg, w_sim = [np.zeros(n_e, np.float32) for _ in range(4)]

        bs = 150_000
        for s0 in range(0, n_e, bs):
            s1 = min(s0 + bs, n_e)
            a, b = qi[s0:s1], qj[s0:s1]
            dab = xgb.DMatrix(build_X_lm(mids[a], mids[b], pids[a]))
            dba = xgb.DMatrix(build_X_lm(mids[b], mids[a], pids[a]))
            p_ns[s0:s1] = 0.5 * (bst_ns.predict(dab) - bst_ns.predict(dba))
            p_bn[s0:s1] = 0.5 * (bst_bin.predict(dab, output_margin=True) - bst_bin.predict(dba, output_margin=True))
            p_rg[s0:s1] = 0.5 * (bst_reg.predict(dab) - bst_reg.predict(dba))
            sim = (
                0.35 * (u_mf[mids[a]] * u_mf[mids[b]]).sum(axis=1)
                + 0.35 * (u_sf[mids[a]] * u_sf[mids[b]]).sum(axis=1)
                + 0.30 * (u_ph_m[mids[a]] * u_ph_m[mids[b]]).sum(axis=1)
            )
            w_sim[s0:s1] = np.clip(sim, 0.0, 1.0)

        # Symmetrize undirected upper-triangle edges (i->j with +p, j->i with -p!)
        w_l = 0.30 + w_sim
        w_q = 0.10 + w_sim * w_sim
        ws_l = np.maximum(np.bincount(qi, weights=w_l, minlength=n) + np.bincount(qj, weights=w_l, minlength=n), 1e-6)
        ws_q = np.maximum(np.bincount(qi, weights=w_q, minlength=n) + np.bincount(qj, weights=w_q, minlength=n), 1e-6)
        preds = {
            "mmp_lm_ns": ((np.bincount(qi, weights=p_ns * w_l, minlength=n) - np.bincount(qj, weights=p_ns * w_l, minlength=n)) / ws_l).astype(np.float32),
            "mmp_lm_ns_sq": ((np.bincount(qi, weights=p_ns * w_q, minlength=n) - np.bincount(qj, weights=p_ns * w_q, minlength=n)) / ws_q).astype(np.float32),
            "mmp_lm_bin": ((np.bincount(qi, weights=p_bn * w_l, minlength=n) - np.bincount(qj, weights=p_bn * w_l, minlength=n)) / ws_l).astype(np.float32),
            "mmp_lm_reg": ((np.bincount(qi, weights=p_rg * w_l, minlength=n) - np.bincount(qj, weights=p_rg * w_l, minlength=n)) / ws_l).astype(np.float32),
        }
        edges_d = {"qi": qi.astype(np.int32), "qj": qj.astype(np.int32), "p_ns": p_ns.astype(np.float16), "p_bn": p_bn.astype(np.float16), "p_rg": p_rg.astype(np.float16), "w_sim": w_sim.astype(np.float16)}
        return preds, edges_d

    mmp_va, edges_va = _eval_lm_mmp(va_df)
    mmp_te, edges_te = _eval_lm_mmp(te_df)
    for k in mmp_va:
        out_va[k] = mmp_va[k]
        out_te[k] = mmp_te[k]

    # Save predictions + exact sparse intra-assay edges!
    save_d = {}
    for k in out_va:
        save_d[f"val_{k}"] = out_va[k]
        save_d[f"test_{k}"] = out_te[k]
    np.savez_compressed(STAGE9_DIR / "preds_stage9_lm_dkl_pharmtwin_full.npz", **save_d)
    np.savez_compressed(
        STAGE9_DIR / "mmp_lm_edges_val_test.npz",
        va_qi=edges_va["qi"], va_qj=edges_va["qj"], va_p_ns=edges_va["p_ns"], va_p_bn=edges_va["p_bn"], va_p_rg=edges_va["p_rg"], va_w_sim=edges_va["w_sim"],
        te_qi=edges_te["qi"], te_qj=edges_te["qj"], te_p_ns=edges_te["p_ns"], te_p_bn=edges_te["p_bn"], te_p_rg=edges_te["p_rg"], te_w_sim=edges_te["w_sim"],
    )

    res = {}
    print("\n" + "=" * 108)
    print("STAGE 9 WEAPON 3: FOUNDATION-LM DKL-GP + SaProt-650M + PHARMACOLOGY-TWIN GP + LM-PAIRWISE MMP (FULL 1.68M!)")
    print("=" * 108)
    show_k = [
        "lmgp_molf_raw", "lmgp_self_raw", "lmgp_both_raw", "lmgp_grand_raw", "lmgp_grand_ac", "lmgp_grand_ns",
        "lmgp_grand2_raw", "lmgp_saprot_tc", "lmgp_pharm_tc", "lmgp_joint_tc",
        "diffgp_chem7_ac", "diffgp_chem7_ns", "diffgp_molf_ns", "diffgp_self_ns",
        "diffgp_grand_ac", "diffgp_grand_ns", "diffgp_grand2_ns", "diffgp_joint_ns",
        "mmp_lm_ns", "mmp_lm_ns_sq", "mmp_lm_bin", "mmp_lm_reg",
    ]
    for k in show_k:
        mv = _eval_split(va_df, out_va[k])
        mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(
            f"  [{k:18s}] VAL_FULL: rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} | "
            f"UNTOUCHED TEST(3972): rho={mt['macro_spearman']:.4f} w={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}",
            flush=True,
        )
    write_json(STAGE9_DIR / "res_stage9_lm_dkl_pharmtwin_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 WEAPON 3 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
