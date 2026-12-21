"""Stage 9 Weapon 8: 14-View (Stage 9F MoLFormer-XL + 9F 4-Protein Target-FiLM + 361d 3D Bioisostere + Exact Tanimoto 7-View
+ Pretrained 1.1B MoLFormer + SELFormer + 2D-GINE) Heteroscedastic Precision W-Diff-GP & Full-Capacity Multi-Task GP!

Strictly Zero-Leakage (0.0% Bemis-Murcko scaffold overlap asserted; 100% pointwise; GPU 4 ONLY!):
  1. Extracts & caches Stage 9F's fine-tuned Exact Arc-Cosine `MoLFormer-XL` (`emb_molformer_9f.npy`, [1M, 768])
     and Stage 9F's 4-Protein Target-FiLM `Chem7` base embeddings (`emb_c9f.npy`, [1M, 256]) + `p_ctx_9f.npy` ([7873, 256]).
  2. Also saves `mol_14v_svd_cache.npz` (fit strictly on unique `train_full` molecules) for Weapon 9 & Stage 9G.
  3. Solves FOUR exact RKHS breakthroughs on 14-View + 3D Bioisostere + Exact Tanimoto chemistry:
       A) Full-capacity 14-View Raw/Binary GP + Multi-Task PharmTwin & SaProt Raw/Binary GP (huge binary gAUC boost!) + Epistemic std.
       B) Full-capacity (cap=9,500, SAR-quality prioritized for the 12 giant targets — 100% pointwise!) 14-View Multi-Scale Diff-GP
          + Pharmacophore+3D Bioisostere Diff-GP + Stage 9F Pure Diff-GP.
       C) Heteroscedastic Assay-Precision Weighted W-Diff-GP: (P_ac K P_ac + diag(lam / w_a)) beta = y_ac,
          weighting clean wide-span medicinal chemistry SAR series above noisy 3-compound assays!
       D) Full-capacity (6,500 own + 2,500 twin rows) Tight & Med Multi-Task PharmTwin, SaProt-650M, and Joint-4Prot W-Diff-GP!
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD

from common import OUT_ROOT, SEED, setup_offline_env, write_json
from stage6_full1p68m import FULL_DIR, FlatMolFormerTokenizer, FullESM2Layer26Cache
from stage7_fixed_1p68m import ExactMolFormerLoRAEncoder
from stage8_gp_kernel import _solve_gp_multi
from stage8_prep import assert_stage8_gpu_free
from stage9_esm_and_gp_full import STAGE9_DIR, Stage9KernelStore, _eval_split
from stage9_neural_pairwise_mmp_full import OmniRewardStage9, encode_proteins_stage9
from stage9d_deep_mmp_set_fullbits import FastChem7GPUStore
from stage9f_molformer_mmp_full import Stage9FMolFormerMMPModel, _load_multi_prot_gpu


def _l2_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)).astype(np.float32)


@torch.no_grad()
def ensure_stage9f_embeddings(device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.nn.ModuleList]:
    """Extract & cache Stage 9F fine-tuned Exact Arc-Cosine MoLFormer-XL (1M x 768) + 9F Chem7 (1M x 256) + p_ctx_9f (7873 x 256)."""
    p_mf9f = STAGE9_DIR / "emb_molformer_9f.npy"
    p_c9f = STAGE9_DIR / "emb_c9f.npy"
    p_p9f = STAGE9_DIR / "p_ctx_9f.npy"

    prot_bank = _load_multi_prot_gpu(device)
    ck = torch.load(STAGE9_DIR / "best_stage9_9f_molformer_mmp.pt", map_location="cpu", weights_only=False)
    model_9f = Stage9FMolFormerMMPModel(prot_dim=prot_bank.size(1), hid=256, num_heads=4, dropout=0.20).to(device).eval()
    model_9f.load_state_dict({k: v.to(device) for k, v in ck["snap"]["model"].items()})

    # 1) Pre-encode all 7,873 proteins through Stage 9F's 4-Protein encoder
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p_ctx_9f = model_9f.prot_enc(prot_bank).float().cpu().numpy()
    np.save(p_p9f, p_ctx_9f)
    film_9f = model_9f.chem_tower.film_blocks

    # 2) Extract 9F Chem7 base embeddings (1M x 256) (~15s)
    if p_c9f.exists():
        emb_c9f = np.load(p_c9f)
        print(f"[Stage9F Emb] Loaded cached {p_c9f} {emb_c9f.shape}", flush=True)
    else:
        t0 = time.time()
        store = FastChem7GPUStore(device)
        n_m = store.rdkit_z.size(0)
        emb_c9f = np.zeros((n_m, 256), dtype=np.float16)
        bs = 8192
        for s0 in range(0, n_m, bs):
            s1 = min(s0 + bs, n_m)
            idx_t = torch.arange(s0, s1, device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model_9f.chem_tower.encode_mol(store.gather(idx_t)).float()
            emb_c9f[s0:s1] = h.to(torch.float16).cpu().numpy()
        np.save(p_c9f, emb_c9f)
        del store
        torch.cuda.empty_cache()
        print(f"[Stage9F Emb] Extracted emb_c9f {emb_c9f.shape} in {time.time() - t0:.1f}s!", flush=True)

    # 3) Extract 9F fine-tuned Exact Arc-Cosine MoLFormer-XL (1M x 768) (~200s)
    if p_mf9f.exists():
        emb_mf9f = np.load(p_mf9f)
        print(f"[Stage9F Emb] Loaded cached {p_mf9f} {emb_mf9f.shape}", flush=True)
    else:
        t0 = time.time()
        mols_iso = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet").sort_values("mol_index").reset_index(drop=True)
        assert np.array_equal(mols_iso["mol_index"].to_numpy(), np.arange(len(mols_iso)))
        n_m = len(mols_iso)
        mol_toks = FlatMolFormerTokenizer(mols_iso)

        mol_enc = ExactMolFormerLoRAEncoder(max_content=196, lora_r=16, lora_alpha=32.0, lora_dropout=0.0, chunk_size=512).to(device).eval()
        for k, v in mol_enc.named_parameters():
            if k in ck["snap"]["mol"]:
                v.data.copy_(ck["snap"]["mol"][k].to(v.device))
        mol_enc.eval()

        order = np.argsort(mol_toks.seq_lens, kind="stable")
        emb_mf9f = np.zeros((n_m, 768), dtype=np.float16)
        bs = 512
        for s0 in range(0, n_m, bs):
            ix = order[s0 : s0 + bs]
            ids, attn, cm = mol_toks.collate(ix.tolist(), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tok_h, tok_m = mol_enc(ids, attn, cm)
            m = tok_m.unsqueeze(-1).float()
            mean_v = (tok_h.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            emb_mf9f[ix] = mean_v.to(torch.float16).cpu().numpy()
            if (s0 // bs) % 400 == 0:
                print(f"  [Stage9F MoLFormer-XL] {min(s0 + bs, n_m):,}/{n_m:,} ({time.time() - t0:.1f}s)", flush=True)
        np.save(p_mf9f, emb_mf9f)
        del mol_enc, mol_toks
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Stage9F Emb] Extracted emb_molformer_9f {emb_mf9f.shape} in {time.time() - t0:.1f}s!", flush=True)

    del ck, prot_bank
    # Keep only film_9f on device (drop heavy rest of model_9f)
    film_9f_keep = film_9f.eval()
    del model_9f
    gc.collect()
    torch.cuda.empty_cache()
    return emb_mf9f, emb_c9f, p_ctx_9f, film_9f_keep


def _center_cols_inplace(M: torch.Tensor, g_codes: torch.Tensor, g_inv: torch.Tensor, n_g: int) -> torch.Tensor:
    R = M.size(0)
    g_sum = torch.zeros((R, n_g), device=M.device, dtype=M.dtype)
    g_sum.scatter_add_(1, g_codes.unsqueeze(0).expand(R, -1), M)
    M.sub_((g_sum * g_inv.unsqueeze(0))[:, g_codes])
    return M


def _solve_diff_gp(
    K_tt: torch.Tensor,
    K_qt: torch.Tensor,
    Y_ac: torch.Tensor,
    g_codes: torch.Tensor,
    n_g: int,
    lam: float = 0.20,
    row_prec: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact RKHS Assay-Centered Differential GP (standard or Heteroscedastic Assay-Precision W-Diff-GP)."""
    g_cnt = torch.bincount(g_codes, minlength=n_g).float().clamp_min(1.0)
    g_inv = 1.0 / g_cnt
    Kd = _center_cols_inplace(K_tt.clone(), g_codes, g_inv, n_g)
    Kd = _center_cols_inplace(Kd.T.contiguous(), g_codes, g_inv, n_g).T.contiguous()
    Kd = 0.5 * (Kd + Kd.T)
    if row_prec is None:
        Kd.diagonal().add_(lam)
    else:
        Kd.diagonal().add_(lam / row_prec.clamp_min(0.25))
    try:
        L = torch.linalg.cholesky(Kd)
    except RuntimeError:
        Kd.diagonal().add_(0.05)
        L = torch.linalg.cholesky(Kd)
    beta = torch.cholesky_solve(Y_ac, L)
    alpha = _center_cols_inplace(beta.T.contiguous(), g_codes, g_inv, n_g).T
    return K_qt @ alpha


def _select_sar_assays(
    d: Dict[str, np.ndarray],
    cap: int,
    rng_l: np.random.Generator,
    max_per_assay: int = 500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """100% pointwise & train_full-only assay selection: keeps ALL assays when total <= cap;
    for the 12 giant targets (> cap), prioritizes highest-SAR-information assays (sqrt(n_a) * std_a)!"""
    m, gc, yac, yns, aw = d["mids"], d["gcodes"], d["y_ac"], d["y_ns"], d["a_prec"]
    by_g = pd.Series(np.arange(len(m), dtype=np.int64)).groupby(gc, sort=False).indices
    ug = list(by_g.keys())
    if len(m) <= cap:
        # Check if any single assay exceeds max_per_assay
        idx_l, gc_l, new_g = [], [], 0
        for g_ in ug:
            ix = by_g[g_]
            if len(ix) < 3:
                continue
            if len(ix) > max_per_assay:
                ix = ix[rng_l.choice(len(ix), max_per_assay, replace=False)]
            idx_l.append(ix)
            gc_l.append(np.full(len(ix), new_g, dtype=np.int64))
            new_g += 1
        if not idx_l:
            return m[:0], gc[:0], yac[:0], yns[:0], aw[:0], 0
        sel = np.concatenate(idx_l)
        return m[sel], np.concatenate(gc_l), yac[sel], yns[sel], aw[sel], new_g

    # Prioritize clean high-information SAR assays (strictly train_full!) with light jitter for diversity
    scores = []
    for g_ in ug:
        ix = by_g[g_]
        if len(ix) < 3:
            continue
        scores.append((float(aw[ix[0]]) * (0.85 + 0.30 * float(rng_l.random())), g_))
    scores.sort(reverse=True)
    idx_l, gc_l = [], []
    cnt, new_g = 0, 0
    for _, g_ in scores:
        ix = by_g[g_]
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
        return m[:0], gc[:0], yac[:0], yns[:0], aw[:0], 0
    sel = np.concatenate(idx_l)
    return m[sel], np.concatenate(gc_l), yac[sel], yns[sel], aw[sel], new_g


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

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet").reset_index(drop=True)
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet").reset_index(drop=True)
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet").reset_index(drop=True)
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SCAFFOLD LEAK!"
    print("[Weapon 8 ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    # 1. Extract Stage 9F fine-tuned MoLFormer-XL + 9F 4-Protein Target-FiLM + load all cached LM, GINE & 3D Bioisostere views!
    emb_mf9f, emb_c9f, p_ctx_9f_np, film_9f = ensure_stage9f_embeddings(device)
    p_ctx_9f = torch.from_numpy(p_ctx_9f_np).to(device)

    emb_ptmf = np.load(STAGE9_DIR / "emb_molformer_pt.npy")
    emb_ftmf = np.load(STAGE9_DIR / "emb_molformer_ft.npy")
    emb_sf = np.load(STAGE9_DIR / "emb_selformer_ft.npy")
    emb_g9c = np.load(STAGE9_DIR / "emb_g9c_z.npy")
    emb_c9c = np.load(STAGE9_DIR / "emb_c9c.npy")
    chem3d_z = np.load(STAGE9_DIR / "chem3d_z.npy")       # [1M, 361] float16
    chem3d_ok = np.load(STAGE9_DIR / "chem3d_ok.npy")     # [1M] bool

    # Standardize strictly on unique train_full molecules!
    tr_mids_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    rng = np.random.default_rng(SEED + 888)
    sub_u = rng.choice(tr_mids_u, min(160_000, len(tr_mids_u)), replace=False)

    def _std_unit(arr: np.ndarray, mask_ok: np.ndarray | None = None) -> np.ndarray:
        sub_use = sub_u if mask_ok is None else sub_u[mask_ok[sub_u]]
        mu = arr[sub_use].astype(np.float32).mean(axis=0, keepdims=True)
        sd = np.maximum(arr[sub_use].astype(np.float32).std(axis=0, keepdims=True), 1e-5)
        out = np.zeros(arr.shape, dtype=np.float16)
        for s0 in range(0, len(arr), 100_000):
            s1 = min(s0 + 100_000, len(arr))
            z = np.clip((arr[s0:s1].astype(np.float32) - mu) / sd, -8.0, 8.0)
            z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
            if mask_ok is not None:
                z[~mask_ok[s0:s1]] = 0.0
            out[s0:s1] = z.astype(np.float16)
        return out

    u_9f = _std_unit(emb_mf9f)
    u_ptmf = _std_unit(emb_ptmf)
    u_ftmf = _std_unit(emb_ftmf)
    u_sf = _std_unit(emb_sf)
    u_3d = _std_unit(chem3d_z, mask_ok=chem3d_ok)

    # Save compact train-only SVD cache for Weapon 9 (14-View Global + 14-View Pairwise MMP)!
    svd_cache_p = STAGE9_DIR / "mol_14v_svd_cache.npz"
    if not svd_cache_p.exists():
        t_sv = time.time()
        print("[Weapon 8] Fitting train_full-only SVDs for 9F-MoLFormer, Pretrained-MoLFormer, 9F-Chem7 & 3D Bioisostere...", flush=True)
        n_m = len(u_9f)
        def _fit_tr_svd(arr: np.ndarray, n_c: int, sd_off: int) -> np.ndarray:
            sv = TruncatedSVD(n_components=n_c, random_state=SEED + sd_off).fit(arr[sub_u].astype(np.float32))
            res = np.zeros((n_m, n_c), dtype=np.float16)
            for s0 in range(0, n_m, 60_000):
                s1 = min(s0 + 60_000, n_m)
                res[s0:s1] = sv.transform(arr[s0:s1].astype(np.float32)).astype(np.float16)
            return res

        np.savez_compressed(
            svd_cache_p,
            mol_9f=_fit_tr_svd(u_9f, 64, 801),
            mol_ptmf=_fit_tr_svd(u_ptmf, 64, 802),
            mol_c9f=_fit_tr_svd(emb_c9f, 48, 803),
            mol_3d=_fit_tr_svd(u_3d, 48, 804),
        )
        print(f"[Weapon 8] Saved {svd_cache_p} in {time.time() - t_sv:.1f}s!", flush=True)

    del emb_mf9f, emb_ptmf, emb_ftmf, emb_sf, chem3d_z
    gc.collect()

    # Load Stage 9C Target-FiLM blocks + pre-encode 9C protein contexts
    print("[Weapon 8] Loading Stage 9C Target-FiLM & 4-View Protein representations...", flush=True)
    ck9c = torch.load(STAGE9_DIR / "best_stage9_9c_neural_mmp.pt", map_location="cpu", weights_only=False)
    esm_cache = FullESM2Layer26Cache(device, split_layer=26)
    prot_enc_9c = esm_cache.make_top_module()
    model_9c = OmniRewardStage9(hid=256, num_heads=4, top_k=128, dropout=0.20).to(device).eval()
    prot_enc_9c.load_state_dict({k: v.to(device) for k, v in ck9c["trainable_state"]["prot"].items()})
    model_9c.load_state_dict({k: v.to(device) for k, v in ck9c["trainable_state"]["model"].items()})
    prot_enc_9c.eval()
    n_prot = len(esm_cache.prot_lengths)
    p_ctx_9c = torch.zeros((n_prot, 256), device=device, dtype=torch.float32)
    for s0 in range(0, n_prot, 32):
        sub_p = list(range(s0, min(s0 + 32, n_prot)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pe, _, _ = encode_proteins_stage9(esm_cache, prot_enc_9c, model_9c, sub_p, max_toks=14000)
        p_ctx_9c[s0 : s0 + len(sub_p)] = pe["p_ctx"].float()
    film_9c = model_9c.chem_tower.film_blocks
    del esm_cache, prot_enc_9c, ck9c, model_9c
    gc.collect()
    torch.cuda.empty_cache()

    # 4-View Protein Representations
    u_esm = _l2_np(np.load(STAGE9_DIR / "prot_mean_esm150.npy") - np.load(STAGE9_DIR / "prot_mean_esm150.npy").mean(0, keepdims=True))
    u_sap = _l2_np(np.load(STAGE9_DIR / "prot_mean_saprot650.npy") - np.load(STAGE9_DIR / "prot_mean_saprot650.npy").mean(0, keepdims=True))
    u_t5 = _l2_np(np.load(STAGE9_DIR / "prot_mean_prott5.npy") - np.load(STAGE9_DIR / "prot_mean_prott5.npy").mean(0, keepdims=True))
    S_pharm = np.load(STAGE9_DIR / "prot_pharmtwin_sim.npy").astype(np.float32)
    u_ph_p = _l2_np(np.load(STAGE9_DIR / "prot_pharmtwin_spec.npy"))
    prot_struct = _l2_np(np.concatenate([0.52 * u_sap, 0.30 * u_t5, 0.18 * u_esm], axis=1))
    prot_joint = _l2_np(np.concatenate([0.45 * u_ph_p, 0.32 * u_sap, 0.15 * u_t5, 0.08 * u_esm], axis=1))
    prot_struct_t = torch.from_numpy(prot_struct).to(device)
    u_ph_p_t = torch.from_numpy(u_ph_p).to(device)
    prot_joint_t = torch.from_numpy(prot_joint).to(device)

    # Labels strictly inside train_full + Heteroscedastic Assay-Precision weights w_a!
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig = tr_df[elig_m].copy().reset_index(drop=True)
    tr_elig["y_ac"] = (tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")).astype(np.float32)
    yv_el = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    y_ns = np.zeros(len(tr_elig), dtype=np.float32)
    a_prec = np.ones(len(tr_elig), dtype=np.float32)
    for idx in pd.Series(tr_elig["group_id"].to_numpy()).groupby(tr_elig["group_id"].to_numpy(), sort=False).indices.values():
        n_a = len(idx)
        if n_a >= 3:
            r = rankdata(yv_el[idx])
            y_ns[idx] = ndtri(np.clip((r - 0.5) / n_a, 1e-4, 1.0 - 1e-4)).astype(np.float32)
            sd_a = float(np.std(yv_el[idx]))
            # Clean, wide-span medicinal chemistry SAR series earn higher precision than noisy 3-cmpd flat assays!
            w_a = float(np.clip(sd_a / 0.85, 0.35, 2.2) * min(np.sqrt(n_a / 8.0), 1.85))
            a_prec[idx] = w_a
    tr_elig["y_ns"] = y_ns
    tr_elig["a_prec"] = a_prec

    agg_all: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_df.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(y_raw=("pchembl_value", "mean"), y_bin=("binary_label", "mean"), n_obs=("pchembl_value", "size")).reset_index()
        agg_all[int(pid)] = {"mids": g["mol_index"].to_numpy(np.int64), "y_raw": g["y_raw"].to_numpy(np.float32), "y_bin": g["y_bin"].to_numpy(np.float32), "n_obs": g["n_obs"].to_numpy(np.float32)}

    el_rows_by_p: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        gcodes, _ = pd.factorize(grp["group_id"].to_numpy(), sort=False)
        el_rows_by_p[int(pid)] = {
            "mids": grp["mol_index"].to_numpy(np.int64),
            "gcodes": gcodes.astype(np.int64),
            "y_ac": grp["y_ac"].to_numpy(np.float32),
            "y_ns": grp["y_ns"].to_numpy(np.float32),
            "a_prec": grp["a_prec"].to_numpy(np.float32),
        }

    kstore = Stage9KernelStore(device)
    va_p, va_m = va_df["prot_index"].to_numpy(np.int64), va_df["mol_index"].to_numpy(np.int64)
    te_p, te_m = te_df["prot_index"].to_numpy(np.int64), te_df["mol_index"].to_numpy(np.int64)
    target_pids = sorted(set(va_p.tolist()) | set(te_p.tolist()))
    va_by_p = {int(p): ix for p, ix in pd.Series(va_p).groupby(va_p, sort=False).indices.items()}
    te_by_p = {int(p): ix for p, ix in pd.Series(te_p).groupby(te_p, sort=False).indices.items()}

    el_pool_pids = np.array([p for p, d in el_rows_by_p.items() if len(d["mids"]) >= 12], dtype=np.int64)
    el_pool_struct = prot_struct[el_pool_pids]
    el_pool_joint = prot_joint[el_pool_pids]
    raw_pool_pids = np.array([p for p, d in agg_all.items() if len(d["mids"]) >= 15], dtype=np.int64)
    raw_pool_struct = prot_struct[raw_pool_pids]

    def _sphere_k(a: torch.Tensor, b: torch.Tensor, l_m12: float = 0.88, l_rbf: float = 0.82) -> torch.Tensor:
        d2 = (2.0 - 2.0 * (a @ b.T)).clamp_min(0.0)
        return 0.60 * torch.exp(-torch.sqrt(d2 + 1e-8) / l_m12) + 0.40 * torch.exp(-d2 / (2.0 * l_rbf * l_rbf))

    def _k3d(a: torch.Tensor, oka: torch.Tensor, b: torch.Tensor, okb: torch.Tensor) -> torch.Tensor:
        d2 = (2.0 - 2.0 * (a @ b.T)).clamp_min(0.0)
        k = 0.55 * torch.exp(-torch.sqrt(d2 + 1e-8) / 0.95) + 0.45 * torch.exp(-d2 / (2.0 * 0.88 * 0.88))
        return k * (oka.unsqueeze(1) * okb.unsqueeze(0))

    def _embed_14v(mids: np.ndarray, pid: int):
        f9 = torch.from_numpy(u_9f[mids].astype(np.float32)).to(device)
        pt = torch.from_numpy(u_ptmf[mids].astype(np.float32)).to(device)
        ft = torch.from_numpy(u_ftmf[mids].astype(np.float32)).to(device)
        sf = torch.from_numpy(u_sf[mids].astype(np.float32)).to(device)
        gn = F.normalize(torch.from_numpy(emb_g9c[mids].astype(np.float32)).to(device), dim=-1, eps=1e-6)
        v3 = torch.from_numpy(u_3d[mids].astype(np.float32)).to(device)
        ok3 = torch.from_numpy(chem3d_ok[mids].astype(np.float32)).to(device)

        c9c = torch.from_numpy(emb_c9c[mids].astype(np.float32)).to(device)
        pc9c = p_ctx_9c[pid].unsqueeze(0).expand(len(mids), -1)
        c9f = torch.from_numpy(emb_c9f[mids].astype(np.float32)).to(device)
        pc9f = p_ctx_9f[pid].unsqueeze(0).expand(len(mids), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hc = c9c
            for blk in film_9c:
                hc = blk(hc, pc9c)
            hf = c9f
            for blk in film_9f:
                hf = blk(hf, pc9f)
        fl9c = F.normalize(hc.float(), dim=-1, eps=1e-6)
        fl9f = F.normalize(hf.float(), dim=-1, eps=1e-6)
        return f9, pt, ft, sf, gn, fl9c, fl9f, v3, ok3

    gp_keys = [
        "gp_9f_raw", "gp_9f_bin", "gp_14v_raw", "gp_14v_bin", "gp_14v2_raw", "gp14v_std",
        "gp_14v_pharm_raw", "gp_14v_pharm_bin", "gp_14v_saprot_raw", "gp_14v_saprot_bin",
        "diffgp_9f_ac", "diffgp_9f_ns",
        "diffgp_pharm3d_ac", "diffgp_pharm3d_ns",
        "diffgp_14v_tight_ac", "diffgp_14v_tight_ns",
        "diffgp_14v_med_ac", "diffgp_14v_med_ns",
        "diffgp_14v_wide_ac", "diffgp_14v_wide_ns",
        "wdiffgp_14v_tight_ac", "wdiffgp_14v_tight_ns",
        "wdiffgp_14v_med_ac", "wdiffgp_14v_med_ns",
        "wdiffgp_14v_cube_ac",
        "wdiffgp_14v_pharm_tight_ac", "wdiffgp_14v_pharm_tight_ns", "wdiffgp_14v_pharm_med_ac",
        "wdiffgp_14v_saprot_tight_ac", "wdiffgp_14v_saprot_tight_ns", "wdiffgp_14v_saprot_med_ac",
        "wdiffgp_14v_joint_tight_ac", "wdiffgp_14v_joint_tight_ns",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in gp_keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in gp_keys}
    out_va["gp14v_std"].fill(1.0); out_te["gp14v_std"].fill(1.0)

    t_gp = time.time()
    print(f"[Weapon 8 14-View W-Diff-GP + Multi-Task GP] Solving across {len(target_pids):,} targets...", flush=True)

    for ti, pid in enumerate(target_pids):
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        n_vm = len(vm)
        if n_vm == 0 and len(tm) == 0:
            continue
        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        q_f9, q_pt, q_ft, q_sf, q_gn, q_fl9c, q_fl9f, q_v3, q_ok3 = _embed_14v(q_mids, pid)
        q_ch = kstore.to_gpu(q_mids)

        def _write(key: str, arr: np.ndarray) -> None:
            if n_vm > 0:
                out_va[key][vm] = arr[:n_vm]
            if len(tm) > 0:
                out_te[key][tm] = arr[n_vm:]

        # A) Raw/Binary 14-View GP + Pure 9F GP + Epistemic Std
        if pid in agg_all and len(agg_all[pid]["mids"]) >= 3:
            d = agg_all[pid]
            mids = d["mids"]
            if len(mids) > 16000:
                ord_o = np.argsort(-d["n_obs"])
                sel = np.concatenate([ord_o[:8000], ord_o[8000:][rng.choice(len(ord_o) - 8000, 8000, replace=False)]])
                mids, yr, yb, nobs = mids[sel], d["y_raw"][sel], d["y_bin"][sel], d["n_obs"][sel]
            else:
                yr, yb, nobs = d["y_raw"], d["y_bin"], d["n_obs"]
            mu_r, mu_b = float(yr.mean()), float(yb.mean())
            Y_all = torch.from_numpy(np.stack([yr - mu_r, yb - mu_b], axis=1)).to(device)
            nw = torch.from_numpy(1.0 / np.sqrt(np.maximum(nobs, 1.0))).to(device)

            t_f9, t_pt, t_ft, t_sf, t_gn, t_fl9c, t_fl9f, t_v3, t_ok3 = _embed_14v(mids, pid)
            t_ch = kstore.to_gpu(mids)
            K9f_tt = 0.55 * _sphere_k(t_f9, t_f9) + 0.45 * _sphere_k(t_fl9f, t_fl9f, 0.90, 0.84)
            K9f_qt = 0.55 * _sphere_k(q_f9, t_f9) + 0.45 * _sphere_k(q_fl9f, t_fl9f, 0.90, 0.84)
            Kch_tt, _, _, _ = kstore.compute_kernels(t_ch, t_ch)
            Kch_qt, _, _, _ = kstore.compute_kernels(q_ch, t_ch)
            K3d_tt = _k3d(t_v3, t_ok3, t_v3, t_ok3)
            K3d_qt = _k3d(q_v3, q_ok3, t_v3, t_ok3)

            K14_tt = (
                0.24 * K9f_tt + 0.12 * _sphere_k(t_pt, t_pt) + 0.08 * _sphere_k(t_ft, t_ft)
                + 0.07 * _sphere_k(t_sf, t_sf) + 0.08 * _sphere_k(t_gn, t_gn, 0.92, 0.86)
                + 0.09 * _sphere_k(t_fl9c, t_fl9c, 0.92, 0.86) + 0.25 * Kch_tt + 0.07 * K3d_tt
            )
            K14_qt = (
                0.24 * K9f_qt + 0.12 * _sphere_k(q_pt, t_pt) + 0.08 * _sphere_k(q_ft, t_ft)
                + 0.07 * _sphere_k(q_sf, t_sf) + 0.08 * _sphere_k(q_gn, t_gn, 0.92, 0.86)
                + 0.09 * _sphere_k(q_fl9c, t_fl9c, 0.92, 0.86) + 0.25 * Kch_qt + 0.07 * K3d_qt
            )
            p9f, _ = _solve_gp_multi(K9f_tt, K9f_qt, Y_all, 0.20 * nw)
            p14, std14 = _solve_gp_multi(K14_tt, K14_qt, Y_all, 0.16 * nw, return_std=True)
            p142, _ = _solve_gp_multi(K14_tt * K14_tt, K14_qt * K14_qt, Y_all[:, :1], 0.10 * nw)
            p9f_n, p14_n, p142_n, s14_n = p9f.cpu().numpy(), p14.cpu().numpy(), p142.cpu().numpy()[:, 0], std14.cpu().numpy()
            _write("gp_9f_raw", p9f_n[:, 0] + mu_r); _write("gp_9f_bin", p9f_n[:, 1] + mu_b)
            _write("gp_14v_raw", p14_n[:, 0] + mu_r); _write("gp_14v_bin", p14_n[:, 1] + mu_b)
            _write("gp_14v2_raw", p142_n + mu_r); _write("gp14v_std", s14_n)
            del K9f_tt, K9f_qt, Kch_tt, Kch_qt, K3d_tt, K3d_qt, K14_tt, K14_qt, t_ch

        # A2) Multi-Task Raw/Binary PharmTwin & SaProt-650M 14-View GP (MASSIVE global binary gAUC lift!)
        def _run_mt_raw(nbrs: List[int], p_emb_t: torch.Tensor, sig_p: float):
            m_l, p_l, yr_l, yb_l, no_l = [], [], [], [], []
            if pid in agg_all and len(agg_all[pid]["mids"]) >= 1:
                d0 = agg_all[pid]
                ix0 = np.arange(len(d0["mids"])) if len(d0["mids"]) <= 5000 else np.argsort(-d0["n_obs"])[:5000]
                m_l.append(d0["mids"][ix0]); p_l.append(np.full(len(ix0), pid, np.int64))
                yr_l.append(d0["y_raw"][ix0]); yb_l.append(d0["y_bin"][ix0]); no_l.append(d0["n_obs"][ix0])
            for hp in nbrs:
                dh = agg_all[hp]
                ixh = np.arange(len(dh["mids"])) if len(dh["mids"]) <= 600 else np.argsort(-dh["n_obs"])[:600]
                m_l.append(dh["mids"][ixh]); p_l.append(np.full(len(ixh), hp, np.int64))
                yr_l.append(dh["y_raw"][ixh]); yb_l.append(dh["y_bin"][ixh]); no_l.append(dh["n_obs"][ixh])
            if not m_l:
                return None
            mc, pc, yrc, ybc, noc = np.concatenate(m_l), np.concatenate(p_l), np.concatenate(yr_l), np.concatenate(yb_l), np.concatenate(no_l)
            if len(mc) < 3:
                return None
            mu_r, mu_b = float(yrc.mean()), float(ybc.mean())
            Y_mt = torch.from_numpy(np.stack([yrc - mu_r, ybc - mu_b], axis=1)).to(device)
            nw_mt = torch.from_numpy(1.0 / np.sqrt(np.maximum(noc, 1.0))).to(device)
            t_f9, t_pt, _, _, t_gn, _, t_fl9f, t_v3, t_ok3 = _embed_14v(mc, pid)
            t_ch = kstore.to_gpu(mc)
            Kch_tt, _, _, _ = kstore.compute_kernels(t_ch, t_ch); Kch_qt, _, _, _ = kstore.compute_kernels(q_ch, t_ch)
            Km_tt = 0.24 * _sphere_k(t_f9, t_f9) + 0.16 * _sphere_k(t_fl9f, t_fl9f, 0.90, 0.84) + 0.14 * _sphere_k(t_pt, t_pt) + 0.10 * _sphere_k(t_gn, t_gn, 0.92, 0.86) + 0.28 * Kch_tt + 0.08 * _k3d(t_v3, t_ok3, t_v3, t_ok3)
            Km_qt = 0.24 * _sphere_k(q_f9, t_f9) + 0.16 * _sphere_k(q_fl9f, t_fl9f, 0.90, 0.84) + 0.14 * _sphere_k(q_pt, t_pt) + 0.10 * _sphere_k(q_gn, t_gn, 0.92, 0.86) + 0.28 * Kch_qt + 0.08 * _k3d(q_v3, q_ok3, t_v3, t_ok3)
            pe_cat = p_emb_t[torch.from_numpy(pc).to(device)]; pe_q = p_emb_t[pid].unsqueeze(0)
            Kp_tt = torch.exp(-torch.cdist(pe_cat, pe_cat, p=2.0).pow(2) / (2.0 * sig_p * sig_p))
            Kp_qt = torch.exp(-torch.cdist(pe_q, pe_cat, p=2.0).pow(2) / (2.0 * sig_p * sig_p))
            pred, _ = _solve_gp_multi(Km_tt * Kp_tt, Km_qt * Kp_qt, Y_mt, 0.18 * nw_mt)
            res_n = pred.cpu().numpy()
            res_n[:, 0] += mu_r; res_n[:, 1] += mu_b
            del Kch_tt, Kch_qt, Km_tt, Km_qt, t_ch
            return res_n

        sims_ph_r = S_pharm[pid, raw_pool_pids]
        ph_nbrs_r = [int(raw_pool_pids[j]) for j in np.argsort(-sims_ph_r)[:10] if int(raw_pool_pids[j]) != pid and sims_ph_r[j] >= 0.14][:6]
        r_ph = _run_mt_raw(ph_nbrs_r, u_ph_p_t, sig_p=0.55)
        if r_ph is not None:
            _write("gp_14v_pharm_raw", r_ph[:, 0]); _write("gp_14v_pharm_bin", r_ph[:, 1])

        sims_sp_r = raw_pool_struct @ prot_struct[pid]
        sp_nbrs_r = [int(raw_pool_pids[j]) for j in np.argsort(-sims_sp_r)[:10] if int(raw_pool_pids[j]) != pid and sims_sp_r[j] >= 0.48][:6]
        r_sp = _run_mt_raw(sp_nbrs_r, prot_struct_t, sig_p=0.42)
        if r_sp is not None:
            _write("gp_14v_saprot_raw", r_sp[:, 0]); _write("gp_14v_saprot_bin", r_sp[:, 1])

        # B & C) Full-Capacity 14-View Multi-Scale Diff-GP + Heteroscedastic Assay-Precision W-Diff-GP!
        if pid in el_rows_by_p and len(el_rows_by_p[pid]["mids"]) >= 6:
            md, gcd, yacd, ynsd, awd, ngd = _select_sar_assays(el_rows_by_p[pid], cap=9500, rng_l=rng, max_per_assay=500)
            if len(md) >= 6 and ngd >= 1:
                Yd = torch.from_numpy(np.stack([yacd, ynsd], axis=1)).to(device)
                gcd_t = torch.from_numpy(gcd).to(device)
                awd_t = torch.from_numpy(awd).to(device)

                t_f9, t_pt, t_ft, t_sf, t_gn, t_fl9c, t_fl9f, t_v3, t_ok3 = _embed_14v(md, pid)
                t_ch = kstore.to_gpu(md)
                Kch_tt, _, Kph_tt, _ = kstore.compute_kernels(t_ch, t_ch)
                Kch_qt, _, Kph_qt, _ = kstore.compute_kernels(q_ch, t_ch)
                K3d_tt = _k3d(t_v3, t_ok3, t_v3, t_ok3); K3d_qt = _k3d(q_v3, q_ok3, t_v3, t_ok3)

                Kf9_tt = _sphere_k(t_f9, t_f9, 0.88, 0.82); Kf9_qt = _sphere_k(q_f9, t_f9, 0.88, 0.82)
                Kfl9f_tt = _sphere_k(t_fl9f, t_fl9f, 0.90, 0.84); Kfl9f_qt = _sphere_k(q_fl9f, t_fl9f, 0.90, 0.84)
                Kpt_tt = _sphere_k(t_pt, t_pt, 0.88, 0.82); Kpt_qt = _sphere_k(q_pt, t_pt, 0.88, 0.82)
                Kft_tt = _sphere_k(t_ft, t_ft, 0.88, 0.82); Kft_qt = _sphere_k(q_ft, t_ft, 0.88, 0.82)
                Ksf_tt = _sphere_k(t_sf, t_sf, 0.88, 0.82); Ksf_qt = _sphere_k(q_sf, t_sf, 0.88, 0.82)
                Kgn_tt = _sphere_k(t_gn, t_gn, 0.92, 0.86); Kgn_qt = _sphere_k(q_gn, t_gn, 0.92, 0.86)
                Kfl9c_tt = _sphere_k(t_fl9c, t_fl9c, 0.92, 0.86); Kfl9c_qt = _sphere_k(q_fl9c, t_fl9c, 0.92, 0.86)

                K9f_tt = 0.55 * Kf9_tt + 0.45 * Kfl9f_tt
                K9f_qt = 0.55 * Kf9_qt + 0.45 * Kfl9f_qt

                Kph3d_tt = 0.42 * Kph_tt + 0.16 * K3d_tt + 0.22 * Kf9_tt + 0.20 * Kpt_tt
                Kph3d_qt = 0.42 * Kph_qt + 0.16 * K3d_qt + 0.22 * Kf9_qt + 0.20 * Kpt_qt

                K14_tt = 0.16 * Kf9_tt + 0.12 * Kfl9f_tt + 0.11 * Kpt_tt + 0.08 * Kft_tt + 0.06 * Ksf_tt + 0.08 * Kgn_tt + 0.08 * Kfl9c_tt + 0.24 * Kch_tt + 0.07 * K3d_tt
                K14_qt = 0.16 * Kf9_qt + 0.12 * Kfl9f_qt + 0.11 * Kpt_qt + 0.08 * Kft_qt + 0.06 * Ksf_qt + 0.08 * Kgn_qt + 0.08 * Kfl9c_qt + 0.24 * Kch_qt + 0.07 * K3d_qt

                K14w_tt = 0.25 * _sphere_k(t_f9, t_f9, 1.35, 1.25) + 0.20 * _sphere_k(t_pt, t_pt, 1.35, 1.25) + 0.20 * _sphere_k(t_fl9f, t_fl9f, 1.35, 1.25) + 0.25 * Kph_tt + 0.10 * K3d_tt
                K14w_qt = 0.25 * _sphere_k(q_f9, t_f9, 1.35, 1.25) + 0.20 * _sphere_k(q_pt, t_pt, 1.35, 1.25) + 0.20 * _sphere_k(q_fl9f, t_fl9f, 1.35, 1.25) + 0.25 * Kph_qt + 0.10 * K3d_qt

                K14sq_tt, K14sq_qt = K14_tt * K14_tt, K14_qt * K14_qt
                K14cb_tt, K14cb_qt = K14sq_tt * torch.sqrt(K14_tt.clamp_min(1e-6)), K14sq_qt * torch.sqrt(K14_qt.clamp_min(1e-6))

                d_9f = _solve_diff_gp(K9f_tt, K9f_qt, Yd, gcd_t, ngd, lam=0.18).cpu().numpy()
                d_ph3 = _solve_diff_gp(Kph3d_tt * Kph3d_tt, Kph3d_qt * Kph3d_qt, Yd, gcd_t, ngd, lam=0.11).cpu().numpy()
                d_14t = _solve_diff_gp(K14sq_tt, K14sq_qt, Yd, gcd_t, ngd, lam=0.09).cpu().numpy()
                d_14m = _solve_diff_gp(K14_tt, K14_qt, Yd, gcd_t, ngd, lam=0.18).cpu().numpy()
                d_14w = _solve_diff_gp(K14w_tt, K14w_qt, Yd, gcd_t, ngd, lam=0.40).cpu().numpy()

                # Heteroscedastic Assay-Precision Weighted W-Diff-GP!
                wd_14t = _solve_diff_gp(K14sq_tt, K14sq_qt, Yd, gcd_t, ngd, lam=0.10, row_prec=awd_t).cpu().numpy()
                wd_14m = _solve_diff_gp(K14_tt, K14_qt, Yd, gcd_t, ngd, lam=0.20, row_prec=awd_t).cpu().numpy()
                wd_14c = _solve_diff_gp(K14cb_tt, K14cb_qt, Yd[:, :1], gcd_t, ngd, lam=0.07, row_prec=awd_t).cpu().numpy()[:, 0]

                _write("diffgp_9f_ac", d_9f[:, 0]); _write("diffgp_9f_ns", d_9f[:, 1])
                _write("diffgp_pharm3d_ac", d_ph3[:, 0]); _write("diffgp_pharm3d_ns", d_ph3[:, 1])
                _write("diffgp_14v_tight_ac", d_14t[:, 0]); _write("diffgp_14v_tight_ns", d_14t[:, 1])
                _write("diffgp_14v_med_ac", d_14m[:, 0]); _write("diffgp_14v_med_ns", d_14m[:, 1])
                _write("diffgp_14v_wide_ac", d_14w[:, 0]); _write("diffgp_14v_wide_ns", d_14w[:, 1])
                _write("wdiffgp_14v_tight_ac", wd_14t[:, 0]); _write("wdiffgp_14v_tight_ns", wd_14t[:, 1])
                _write("wdiffgp_14v_med_ac", wd_14m[:, 0]); _write("wdiffgp_14v_med_ns", wd_14m[:, 1])
                _write("wdiffgp_14v_cube_ac", wd_14c)

                del Kch_tt, Kch_qt, Kph_tt, Kph_qt, K3d_tt, K3d_qt, Kf9_tt, Kf9_qt, Kfl9f_tt, Kfl9f_qt
                del Kpt_tt, Kpt_qt, Kft_tt, Kft_qt, Ksf_tt, Ksf_qt, Kgn_tt, Kgn_qt, Kfl9c_tt, Kfl9c_qt
                del K9f_tt, K9f_qt, Kph3d_tt, Kph3d_qt, K14_tt, K14_qt, K14w_tt, K14w_qt, K14sq_tt, K14sq_qt, K14cb_tt, K14cb_qt, t_ch

        # D) Full-Capacity (6,500 own + 2,500 twin rows!) Multi-Task PharmTwin, SaProt-650M & Joint-4Prot 14-View W-Diff-GP!
        def _run_mt_wdiff(nbrs: List[int], p_emb_t: torch.Tensor, sig_p: float, solve_med: bool = True):
            dm_l, dp_l, dgc_l, dyac_l, dyns_l, daw_l, g_off = [], [], [], [], [], [], 0
            if pid in el_rows_by_p and len(el_rows_by_p[pid]["mids"]) >= 3:
                m0, gc0, yac0, yns0, aw0, ng0 = _select_sar_assays(el_rows_by_p[pid], cap=6500, rng_l=rng, max_per_assay=450)
                if len(m0) >= 3 and ng0 >= 1:
                    dm_l.append(m0); dp_l.append(np.full(len(m0), pid, np.int64))
                    dgc_l.append(gc0 + g_off); dyac_l.append(yac0); dyns_l.append(yns0); daw_l.append(aw0); g_off += ng0
            for hp in nbrs:
                mh, gch, yach, ynsh, awh, ngh = _select_sar_assays(el_rows_by_p[hp], cap=450, rng_l=rng, max_per_assay=250)
                if len(mh) >= 3 and ngh >= 1:
                    dm_l.append(mh); dp_l.append(np.full(len(mh), hp, np.int64))
                    dgc_l.append(gch + g_off); dyac_l.append(yach); dyns_l.append(ynsh); daw_l.append(awh); g_off += ngh
            if not dm_l or g_off < 1:
                return None, None
            m_cat, p_cat, gc_cat = np.concatenate(dm_l), np.concatenate(dp_l), np.concatenate(dgc_l)
            Y_dmt = torch.from_numpy(np.stack([np.concatenate(dyac_l), np.concatenate(dyns_l)], axis=1)).to(device)
            gc_t = torch.from_numpy(gc_cat).to(device)
            aw_t = torch.from_numpy(np.concatenate(daw_l)).to(device)

            t_f9, t_pt, _, _, t_gn, _, t_fl9f, t_v3, t_ok3 = _embed_14v(m_cat, pid)
            t_ch = kstore.to_gpu(m_cat)
            Kch_tt, _, _, _ = kstore.compute_kernels(t_ch, t_ch); Kch_qt, _, _, _ = kstore.compute_kernels(q_ch, t_ch)
            Km_tt = (
                0.22 * _sphere_k(t_f9, t_f9) + 0.16 * _sphere_k(t_fl9f, t_fl9f, 0.90, 0.84)
                + 0.14 * _sphere_k(t_pt, t_pt) + 0.10 * _sphere_k(t_gn, t_gn, 0.92, 0.86)
                + 0.30 * Kch_tt + 0.08 * _k3d(t_v3, t_ok3, t_v3, t_ok3)
            )
            Km_qt = (
                0.22 * _sphere_k(q_f9, t_f9) + 0.16 * _sphere_k(q_fl9f, t_fl9f, 0.90, 0.84)
                + 0.14 * _sphere_k(q_pt, t_pt) + 0.10 * _sphere_k(q_gn, t_gn, 0.92, 0.86)
                + 0.30 * Kch_qt + 0.08 * _k3d(q_v3, q_ok3, t_v3, t_ok3)
            )
            pe_cat = p_emb_t[torch.from_numpy(p_cat).to(device)]; pe_q = p_emb_t[pid].unsqueeze(0)
            Kp_tt = torch.exp(-torch.cdist(pe_cat, pe_cat, p=2.0).pow(2) / (2.0 * sig_p * sig_p))
            Kp_qt = torch.exp(-torch.cdist(pe_q, pe_cat, p=2.0).pow(2) / (2.0 * sig_p * sig_p))

            res_t = _solve_diff_gp((Km_tt * Km_tt) * Kp_tt, (Km_qt * Km_qt) * Kp_qt, Y_dmt, gc_t, g_off, lam=0.11, row_prec=aw_t).cpu().numpy()
            res_m = _solve_diff_gp(Km_tt * Kp_tt, Km_qt * Kp_qt, Y_dmt[:, :1], gc_t, g_off, lam=0.20, row_prec=aw_t).cpu().numpy()[:, 0] if solve_med else None
            del Kch_tt, Kch_qt, Km_tt, Km_qt, Kp_tt, Kp_qt, t_ch
            return res_t, res_m

        sims_ph = S_pharm[pid, el_pool_pids]
        ph_nbrs = [int(el_pool_pids[j]) for j in np.argsort(-sims_ph)[:12] if int(el_pool_pids[j]) != pid and sims_ph[j] >= 0.14][:7]
        rt, rm = _run_mt_wdiff(ph_nbrs, u_ph_p_t, sig_p=0.55, solve_med=True)
        if rt is not None:
            _write("wdiffgp_14v_pharm_tight_ac", rt[:, 0]); _write("wdiffgp_14v_pharm_tight_ns", rt[:, 1])
            _write("wdiffgp_14v_pharm_med_ac", rm)

        sims_sp = el_pool_struct @ prot_struct[pid]
        sp_nbrs = [int(el_pool_pids[j]) for j in np.argsort(-sims_sp)[:12] if int(el_pool_pids[j]) != pid and sims_sp[j] >= 0.48][:7]
        rt, rm = _run_mt_wdiff(sp_nbrs, prot_struct_t, sig_p=0.42, solve_med=True)
        if rt is not None:
            _write("wdiffgp_14v_saprot_tight_ac", rt[:, 0]); _write("wdiffgp_14v_saprot_tight_ns", rt[:, 1])
            _write("wdiffgp_14v_saprot_med_ac", rm)

        sims_jt = el_pool_joint @ prot_joint[pid]
        jt_nbrs = [int(el_pool_pids[j]) for j in np.argsort(-sims_jt)[:12] if int(el_pool_pids[j]) != pid and sims_jt[j] >= 0.35][:7]
        rt, _ = _run_mt_wdiff(jt_nbrs, prot_joint_t, sig_p=0.50, solve_med=False)
        if rt is not None:
            _write("wdiffgp_14v_joint_tight_ac", rt[:, 0]); _write("wdiffgp_14v_joint_tight_ns", rt[:, 1])

        del q_ch
        if (ti + 1) % 80 == 0:
            torch.cuda.empty_cache()
        if (ti + 1) % 300 == 0 or (ti + 1) == len(target_pids):
            print(f"  [Weapon 8 14V W-Diff-GP] {ti + 1}/{len(target_pids)} targets solved ({time.time() - t_gp:.1f}s)", flush=True)

    save_d, res = {}, {}
    print("\n" + "=" * 120)
    print("STAGE 9 WEAPON 8: 14-VIEW (9F-MoLFormer + 9F-FiLM + 3D Bioisostere + Tanimoto) HETEROSCEDASTIC W-DIFF-GP!")
    print("=" * 120)
    for k in out_va:
        save_d[f"val_{k}"] = out_va[k]; save_d[f"test_{k}"] = out_te[k]
        if k == "gp14v_std":
            continue
        mv = _eval_split(va_df, out_va[k]); mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(
            f"  [{k:27s}] VAL: {mv['macro_spearman']:.4f}/{mv['weighted_spearman']:.4f} | "
            f"TEST(3972): {mt['macro_spearman']:.4f}/{mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}",
            flush=True,
        )
    np.savez_compressed(STAGE9_DIR / "preds_stage9_weapon8_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_weapon8_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 WEAPON 8 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
