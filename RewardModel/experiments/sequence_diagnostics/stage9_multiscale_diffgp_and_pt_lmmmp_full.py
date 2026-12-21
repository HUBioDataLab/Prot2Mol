"""Stage 9 Weapon 7: Pure Pretrained 1.1B MoLFormer-XL GP/Diff-GP + Target-FiLM (9C/9D) Exact Diff-GP
+ Dedicated PharmTwin & SaProt-650M Diff-GP + Multi-Bandwidth 11-View Diff-GP + Per-Target 10-View LM+GINE Pairwise MMP!

Strictly Zero-Leakage (0.0% Bemis-Murcko scaffold overlap asserted; GPU 4 ONLY!):
  1. Extracts PURE PRETRAINED (1.1B ZINC+PubChem, ZERO ChEMBL fine-tuning -> ZERO train_full memorization!)
     Exact Deterministic Arc-Cosine `MoLFormer-XL` embeddings (`emb_molformer_pt.npy`, [1M, 768])!
  2. Solves Exact Bayesian GP & Nonlinear RKHS Assay-Centered Differential GP (`P_ac K P_ac`) on:
       - Pure Pretrained 1.1B MoLFormer-XL (`ptmf_gp_*`, `ptmf_diffgp_*`)
       - Stage 9C/9D Target-Conditioned FiLM + 2D-GINE + 7-View Hybrid (`dkl_diffgp_film_*`, `dkl_diffgp_hyb_*`, `dkl_diffgp_hyb2_*`)
       - Dedicated Empirical PharmTwin Diff-GP (`diffgp_pharm_*`) & Dedicated SaProt-650M+ProtT5 Diff-GP (`diffgp_saprot_*`)
       - Multi-Bandwidth 11-View Grand Diff-GP (`diffgp_11v_tight_*`, `diffgp_11v_med_*`, `diffgp_11v_wide_*`, `gp_11v_raw/bin`)
  3. Trains Per-Target 10-View (Pretrained+FT MoLFormer + SELFormer + 2D-GINE + Pharm + RDKit210) Normal-Score & Huber
     Antisymmetric Pairwise MMP GBDTs across all dense active eval targets (`mmp_10v_pt_ns`, `mmp_10v_pt_reg`, `mmp_10v_pt_bin`)!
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
import xgboost as xgb
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from transformers import AutoConfig, AutoModel

from common import MODEL_SNAPSHOTS, OUT_ROOT, SEED, setup_offline_env, write_json
from stage6_full1p68m import FULL_DIR, FlatMolFormerTokenizer, FullESM2Layer26Cache
from stage7_fixed_1p68m import patch_molformer_exact_arccos
from stage8_gp_kernel import _solve_gp_multi
from stage8_prep import assert_stage8_gpu_free
from stage9_esm_and_gp_full import STAGE9_DIR, Stage9KernelStore, _eval_split
from stage9_neural_pairwise_mmp_full import OmniRewardStage9, encode_proteins_stage9
from stage9d_deep_mmp_set_fullbits import DeepMMPFullBitsModel


@torch.no_grad()
def ensure_mol_molformer_pretrained(device: torch.device) -> np.ndarray:
    """Extract PURE PRETRAINED (1.1B ZINC+PubChem, ZERO ChEMBL fine-tuning!) Exact Arc-Cosine MoLFormer-XL embeddings!"""
    out_p = STAGE9_DIR / "emb_molformer_pt.npy"
    if out_p.exists():
        arr = np.load(out_p)
        print(f"[MoLFormer-XL PRETRAINED] Loaded cached {out_p} {arr.shape}", flush=True)
        return arr

    t0 = time.time()
    mols_iso = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet").sort_values("mol_index").reset_index(drop=True)
    assert np.array_equal(mols_iso["mol_index"].to_numpy(), np.arange(len(mols_iso)))
    n_m = len(mols_iso)
    mol_toks = FlatMolFormerTokenizer(mols_iso)

    snap = str(MODEL_SNAPSHOTS["molformer_xl"])
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
    cfg.deterministic_eval = True
    cfg.embedding_dropout_prob = 0.0
    backbone = AutoModel.from_pretrained(snap, config=cfg, trust_remote_code=True, local_files_only=True).to(device).eval()
    patch_molformer_exact_arccos(backbone)

    order = np.argsort(mol_toks.seq_lens, kind="stable")
    emb = np.zeros((n_m, 768), dtype=np.float16)
    bs = 512
    for s0 in range(0, n_m, bs):
        ix = order[s0 : s0 + bs]
        ids, attn, cm = mol_toks.collate(ix.tolist(), device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(input_ids=ids, attention_mask=attn).last_hidden_state.float()
        m = cm.unsqueeze(-1).float()
        mean_v = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        emb[ix] = mean_v.to(torch.float16).cpu().numpy()
        if (s0 // bs) % 400 == 0:
            print(f"  [MoLFormer-XL PRETRAINED] {min(s0 + bs, n_m):,}/{n_m:,} ({time.time() - t0:.1f}s)", flush=True)

    np.save(out_p, emb)
    del backbone, mol_toks
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[MoLFormer-XL PRETRAINED] Extracted {emb.shape} in {time.time() - t0:.1f}s!", flush=True)
    return emb


def _l2_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)).astype(np.float32)


def _center_cols_inplace(M: torch.Tensor, g_codes: torch.Tensor, g_inv: torch.Tensor, n_g: int) -> torch.Tensor:
    R = M.size(0)
    g_sum = torch.zeros((R, n_g), device=M.device, dtype=M.dtype)
    g_sum.scatter_add_(1, g_codes.unsqueeze(0).expand(R, -1), M)
    M.sub_((g_sum * g_inv.unsqueeze(0))[:, g_codes])
    return M


def _solve_diff_gp(K_tt: torch.Tensor, K_qt: torch.Tensor, Y_ac: torch.Tensor, g_codes: torch.Tensor, n_g: int, lam: float = 0.22) -> torch.Tensor:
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


def _sample_whole_assays(d: Dict[str, np.ndarray], cap: int, rng_l: np.random.Generator, max_per_assay: int = 450) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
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
    print("[Weapon 7 ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train/val/test!", flush=True)

    # 1. Extract PURE PRETRAINED 1.1B MoLFormer-XL (0% train_full fine-tuning!) + load cached FT MoLFormer, SELFormer, GINE, Chem9C!
    emb_ptmf = ensure_mol_molformer_pretrained(device)
    emb_ftmf = np.load(STAGE9_DIR / "emb_molformer_ft.npy")
    emb_sf = np.load(STAGE9_DIR / "emb_selformer_ft.npy")
    emb_g9c = np.load(STAGE9_DIR / "emb_g9c_z.npy")
    emb_c9c = np.load(STAGE9_DIR / "emb_c9c.npy")

    # Standardize strictly on unique train_full molecules to remove Transformer anisotropy cone!
    tr_mids_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    rng = np.random.default_rng(SEED + 977)
    sub_u = rng.choice(tr_mids_u, min(150_000, len(tr_mids_u)), replace=False)

    def _std_unit(arr: np.ndarray) -> np.ndarray:
        mu = arr[sub_u].astype(np.float32).mean(axis=0, keepdims=True)
        sd = np.maximum(arr[sub_u].astype(np.float32).std(axis=0, keepdims=True), 1e-5)
        out = np.empty(arr.shape, dtype=np.float16)
        for s0 in range(0, len(arr), 100_000):
            s1 = min(s0 + 100_000, len(arr))
            z = np.clip((arr[s0:s1].astype(np.float32) - mu) / sd, -8.0, 8.0)
            z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
            out[s0:s1] = z.astype(np.float16)
        return out

    u_ptmf = _std_unit(emb_ptmf)
    u_ftmf = _std_unit(emb_ftmf)
    u_sf = _std_unit(emb_sf)
    del emb_ptmf, emb_ftmf, emb_sf
    gc.collect()

    # Load lightweight Stage 9C Target-FiLM blocks + pre-encode 7,873 protein contexts for Target-FiLM Diff-GP!
    print("[Weapon 7] Loading Stage 9C Target-FiLM & 4-View Protein representations...", flush=True)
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
    del esm_cache, prot_enc_9c, ck9c
    gc.collect()
    torch.cuda.empty_cache()

    # 4-View Protein representations
    u_esm = _l2_np(np.load(STAGE9_DIR / "prot_mean_esm150.npy") - np.load(STAGE9_DIR / "prot_mean_esm150.npy").mean(0, keepdims=True))
    u_sap = _l2_np(np.load(STAGE9_DIR / "prot_mean_saprot650.npy") - np.load(STAGE9_DIR / "prot_mean_saprot650.npy").mean(0, keepdims=True))
    u_t5 = _l2_np(np.load(STAGE9_DIR / "prot_mean_prott5.npy") - np.load(STAGE9_DIR / "prot_mean_prott5.npy").mean(0, keepdims=True))
    S_pharm = np.load(STAGE9_DIR / "prot_pharmtwin_sim.npy").astype(np.float32)
    u_ph_p = _l2_np(np.load(STAGE9_DIR / "prot_pharmtwin_spec.npy"))
    prot_struct = _l2_np(np.concatenate([0.50 * u_sap, 0.30 * u_t5, 0.20 * u_esm], axis=1))
    prot_struct_t = torch.from_numpy(prot_struct).to(device)
    u_ph_p_t = torch.from_numpy(u_ph_p).to(device)

    # Labels strictly inside train_full!
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)
    tr_elig = tr_df[elig_m].copy().reset_index(drop=True)
    tr_elig["y_ac"] = (tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")).astype(np.float32)
    yv_el = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    y_ns = np.zeros(len(tr_elig), dtype=np.float32)
    for idx in pd.Series(tr_elig["group_id"].to_numpy()).groupby(tr_elig["group_id"].to_numpy(), sort=False).indices.values():
        if len(idx) >= 3:
            r = rankdata(yv_el[idx])
            y_ns[idx] = ndtri(np.clip((r - 0.5) / len(idx), 1e-4, 1.0 - 1e-4)).astype(np.float32)
    tr_elig["y_ns"] = y_ns

    agg_all: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_df.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(y_raw=("pchembl_value", "mean"), y_bin=("binary_label", "mean"), n_obs=("pchembl_value", "size")).reset_index()
        agg_all[int(pid)] = {"mids": g["mol_index"].to_numpy(np.int64), "y_raw": g["y_raw"].to_numpy(np.float32), "y_bin": g["y_bin"].to_numpy(np.float32), "n_obs": g["n_obs"].to_numpy(np.float32)}

    el_rows_by_p: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        gcodes, _ = pd.factorize(grp["group_id"].to_numpy(), sort=False)
        el_rows_by_p[int(pid)] = {"mids": grp["mol_index"].to_numpy(np.int64), "gcodes": gcodes.astype(np.int64), "y_ac": grp["y_ac"].to_numpy(np.float32), "y_ns": grp["y_ns"].to_numpy(np.float32)}

    kstore = Stage9KernelStore(device)
    va_p, va_m = va_df["prot_index"].to_numpy(np.int64), va_df["mol_index"].to_numpy(np.int64)
    te_p, te_m = te_df["prot_index"].to_numpy(np.int64), te_df["mol_index"].to_numpy(np.int64)
    target_pids = sorted(set(va_p.tolist()) | set(te_p.tolist()))
    va_by_p = {int(p): ix for p, ix in pd.Series(va_p).groupby(va_p, sort=False).indices.items()}
    te_by_p = {int(p): ix for p, ix in pd.Series(te_p).groupby(te_p, sort=False).indices.items()}

    el_pool_pids = np.array([p for p, d in el_rows_by_p.items() if len(d["mids"]) >= 12], dtype=np.int64)
    el_pool_struct = prot_struct[el_pool_pids]

    def _sphere_k(a: torch.Tensor, b: torch.Tensor, l_m12: float = 0.88, l_rbf: float = 0.82) -> torch.Tensor:
        d2 = (2.0 - 2.0 * (a @ b.T)).clamp_min(0.0)
        return 0.60 * torch.exp(-torch.sqrt(d2 + 1e-8) / l_m12) + 0.40 * torch.exp(-d2 / (2.0 * l_rbf * l_rbf))

    def _embed_11v(mids: np.ndarray, pid: int):
        pt = torch.from_numpy(u_ptmf[mids].astype(np.float32)).to(device)
        ft = torch.from_numpy(u_ftmf[mids].astype(np.float32)).to(device)
        sf = torch.from_numpy(u_sf[mids].astype(np.float32)).to(device)
        gn = F.normalize(torch.from_numpy(emb_g9c[mids].astype(np.float32)).to(device), dim=-1, eps=1e-6)
        c9 = torch.from_numpy(emb_c9c[mids].astype(np.float32)).to(device)
        pc = p_ctx_9c[pid].unsqueeze(0).expand(len(mids), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hc = c9
            for blk in film_9c:
                hc = blk(hc, pc)
        fl = F.normalize(hc.float(), dim=-1, eps=1e-6)
        return pt, ft, sf, gn, fl

    gp_keys = [
        "ptmf_gp_raw", "ptmf_gp_bin", "ptmf_diffgp_ac", "ptmf_diffgp_ns",
        "gp_11v_raw", "gp_11v_bin", "gp_11v2_raw",
        "dkl_diffgp_film_ac", "dkl_diffgp_film_ns",
        "dkl_diffgp_hyb_ac", "dkl_diffgp_hyb_ns", "dkl_diffgp_hyb2_ns",
        "diffgp_11v_tight_ac", "diffgp_11v_tight_ns",
        "diffgp_11v_med_ac", "diffgp_11v_med_ns",
        "diffgp_11v_wide_ac", "diffgp_11v_wide_ns",
        "diffgp_pharm_ac", "diffgp_pharm_ns",
        "diffgp_saprot_ac", "diffgp_saprot_ns",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in gp_keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in gp_keys}

    t_gp = time.time()
    print(f"[Weapon 7 Multi-Scale 11-View Diff-GP] Solving across {len(target_pids):,} targets...", flush=True)

    for ti, pid in enumerate(target_pids):
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        n_vm = len(vm)
        if n_vm == 0 and len(tm) == 0:
            continue
        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        q_pt, q_ft, q_sf, q_gn, q_fl = _embed_11v(q_mids, pid)
        q_ch = kstore.to_gpu(q_mids)

        # A) Raw 11-View + Pretrained 1.1B MoLFormer GP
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

            t_pt, t_ft, t_sf, t_gn, t_fl = _embed_11v(mids, pid)
            t_ch = kstore.to_gpu(mids)
            Kpt_tt = _sphere_k(t_pt, t_pt); Kpt_qt = _sphere_k(q_pt, t_pt)
            Kft_tt = _sphere_k(t_ft, t_ft); Kft_qt = _sphere_k(q_ft, t_ft)
            Ksf_tt = _sphere_k(t_sf, t_sf); Ksf_qt = _sphere_k(q_sf, t_sf)
            Kgn_tt = _sphere_k(t_gn, t_gn, 0.92, 0.86); Kgn_qt = _sphere_k(q_gn, t_gn, 0.92, 0.86)
            Kfl_tt = _sphere_k(t_fl, t_fl, 0.92, 0.86); Kfl_qt = _sphere_k(q_fl, t_fl, 0.92, 0.86)
            Kch_tt, _, _, _ = kstore.compute_kernels(t_ch, t_ch)
            Kch_qt, _, _, _ = kstore.compute_kernels(q_ch, t_ch)

            K11_tt = 0.16 * Kpt_tt + 0.16 * Kft_tt + 0.10 * Ksf_tt + 0.10 * Kgn_tt + 0.16 * Kfl_tt + 0.32 * Kch_tt
            K11_qt = 0.16 * Kpt_qt + 0.16 * Kft_qt + 0.10 * Ksf_qt + 0.10 * Kgn_qt + 0.16 * Kfl_qt + 0.32 * Kch_qt

            ppt, _ = _solve_gp_multi(Kpt_tt, Kpt_qt, Y_all, 0.22 * nw)
            p11, _ = _solve_gp_multi(K11_tt, K11_qt, Y_all, 0.18 * nw)
            p112, _ = _solve_gp_multi(K11_tt * K11_tt, K11_qt * K11_qt, Y_all[:, :1], 0.12 * nw)
            ppt_n, p11_n, p112_n = ppt.cpu().numpy(), p11.cpu().numpy(), p112.cpu().numpy()[:, 0]
            if n_vm > 0:
                out_va["ptmf_gp_raw"][vm] = ppt_n[:n_vm, 0] + mu_r; out_va["ptmf_gp_bin"][vm] = ppt_n[:n_vm, 1] + mu_b
                out_va["gp_11v_raw"][vm] = p11_n[:n_vm, 0] + mu_r; out_va["gp_11v_bin"][vm] = p11_n[:n_vm, 1] + mu_b
                out_va["gp_11v2_raw"][vm] = p112_n[:n_vm] + mu_r
            if len(tm) > 0:
                out_te["ptmf_gp_raw"][tm] = ppt_n[n_vm:, 0] + mu_r; out_te["ptmf_gp_bin"][tm] = ppt_n[n_vm:, 1] + mu_b
                out_te["gp_11v_raw"][tm] = p11_n[n_vm:, 0] + mu_r; out_te["gp_11v_bin"][tm] = p11_n[n_vm:, 1] + mu_b
                out_te["gp_11v2_raw"][tm] = p112_n[n_vm:] + mu_r
            del Kpt_tt, Kpt_qt, Kft_tt, Kft_qt, Ksf_tt, Ksf_qt, Kgn_tt, Kgn_qt, Kfl_tt, Kfl_qt, Kch_tt, Kch_qt, K11_tt, K11_qt, t_ch

        # B) Multi-Scale Exact RKHS Diff-GP (P_ac K P_ac) on Pretrained MoLFormer, Target-FiLM 9C, DKL Hybrid, and 11-View Tight/Med/Wide!
        if pid in el_rows_by_p and len(el_rows_by_p[pid]["mids"]) >= 6:
            md, gcd, yacd, ynsd, ngd = _sample_whole_assays(el_rows_by_p[pid], cap=10000, rng_l=rng)
            if len(md) >= 6 and ngd >= 1:
                Yd = torch.from_numpy(np.stack([yacd, ynsd], axis=1)).to(device)
                gcd_t = torch.from_numpy(gcd).to(device)
                t_pt, t_ft, t_sf, t_gn, t_fl = _embed_11v(md, pid)
                t_ch = kstore.to_gpu(md)
                Kch_tt, _, _, _ = kstore.compute_kernels(t_ch, t_ch)
                Kch_qt, _, _, _ = kstore.compute_kernels(q_ch, t_ch)

                # Medium bandwidth
                Kpt_tt = _sphere_k(t_pt, t_pt, 0.88, 0.82); Kpt_qt = _sphere_k(q_pt, t_pt, 0.88, 0.82)
                Kft_tt = _sphere_k(t_ft, t_ft, 0.88, 0.82); Kft_qt = _sphere_k(q_ft, t_ft, 0.88, 0.82)
                Ksf_tt = _sphere_k(t_sf, t_sf, 0.88, 0.82); Ksf_qt = _sphere_k(q_sf, t_sf, 0.88, 0.82)
                Kgn_tt = _sphere_k(t_gn, t_gn, 0.92, 0.86); Kgn_qt = _sphere_k(q_gn, t_gn, 0.92, 0.86)
                Kfl_tt = _sphere_k(t_fl, t_fl, 0.92, 0.86); Kfl_qt = _sphere_k(q_fl, t_fl, 0.92, 0.86)

                Kdkl_tt = 0.35 * Kfl_tt + 0.20 * Kgn_tt + 0.45 * Kch_tt
                Kdkl_qt = 0.35 * Kfl_qt + 0.20 * Kgn_qt + 0.45 * Kch_qt
                K11_tt = 0.16 * Kpt_tt + 0.16 * Kft_tt + 0.10 * Ksf_tt + 0.10 * Kgn_tt + 0.16 * Kfl_tt + 0.32 * Kch_tt
                K11_qt = 0.16 * Kpt_qt + 0.16 * Kft_qt + 0.10 * Ksf_qt + 0.10 * Kgn_qt + 0.16 * Kfl_qt + 0.32 * Kch_qt

                # Wide bandwidth (captures far scaffold hops!)
                K11w_tt = 0.25 * _sphere_k(t_pt, t_pt, 1.35, 1.25) + 0.25 * _sphere_k(t_ft, t_ft, 1.35, 1.25) + 0.25 * _sphere_k(t_fl, t_fl, 1.35, 1.25) + 0.25 * Kch_tt
                K11w_qt = 0.25 * _sphere_k(q_pt, t_pt, 1.35, 1.25) + 0.25 * _sphere_k(q_ft, t_ft, 1.35, 1.25) + 0.25 * _sphere_k(q_fl, t_fl, 1.35, 1.25) + 0.25 * Kch_qt

                d_pt = _solve_diff_gp(Kpt_tt, Kpt_qt, Yd, gcd_t, ngd, lam=0.22).cpu().numpy()
                d_fl = _solve_diff_gp(Kfl_tt, Kfl_qt, Yd, gcd_t, ngd, lam=0.22).cpu().numpy()
                d_dh = _solve_diff_gp(Kdkl_tt, Kdkl_qt, Yd, gcd_t, ngd, lam=0.20).cpu().numpy()
                d_dh2 = _solve_diff_gp(Kdkl_tt * Kdkl_tt, Kdkl_qt * Kdkl_qt, Yd[:, 1:2], gcd_t, ngd, lam=0.13).cpu().numpy()[:, 0]
                d_11t = _solve_diff_gp(K11_tt * K11_tt, K11_qt * K11_qt, Yd, gcd_t, ngd, lam=0.10).cpu().numpy()
                d_11m = _solve_diff_gp(K11_tt, K11_qt, Yd, gcd_t, ngd, lam=0.20).cpu().numpy()
                d_11w = _solve_diff_gp(K11w_tt, K11w_qt, Yd, gcd_t, ngd, lam=0.45).cpu().numpy()

                if n_vm > 0:
                    out_va["ptmf_diffgp_ac"][vm] = d_pt[:n_vm, 0]; out_va["ptmf_diffgp_ns"][vm] = d_pt[:n_vm, 1]
                    out_va["dkl_diffgp_film_ac"][vm] = d_fl[:n_vm, 0]; out_va["dkl_diffgp_film_ns"][vm] = d_fl[:n_vm, 1]
                    out_va["dkl_diffgp_hyb_ac"][vm] = d_dh[:n_vm, 0]; out_va["dkl_diffgp_hyb_ns"][vm] = d_dh[:n_vm, 1]
                    out_va["dkl_diffgp_hyb2_ns"][vm] = d_dh2[:n_vm]
                    out_va["diffgp_11v_tight_ac"][vm] = d_11t[:n_vm, 0]; out_va["diffgp_11v_tight_ns"][vm] = d_11t[:n_vm, 1]
                    out_va["diffgp_11v_med_ac"][vm] = d_11m[:n_vm, 0]; out_va["diffgp_11v_med_ns"][vm] = d_11m[:n_vm, 1]
                    out_va["diffgp_11v_wide_ac"][vm] = d_11w[:n_vm, 0]; out_va["diffgp_11v_wide_ns"][vm] = d_11w[:n_vm, 1]
                if len(tm) > 0:
                    out_te["ptmf_diffgp_ac"][tm] = d_pt[n_vm:, 0]; out_te["ptmf_diffgp_ns"][tm] = d_pt[n_vm:, 1]
                    out_te["dkl_diffgp_film_ac"][tm] = d_fl[n_vm:, 0]; out_te["dkl_diffgp_film_ns"][tm] = d_fl[n_vm:, 1]
                    out_te["dkl_diffgp_hyb_ac"][tm] = d_dh[n_vm:, 0]; out_te["dkl_diffgp_hyb_ns"][tm] = d_dh[n_vm:, 1]
                    out_te["dkl_diffgp_hyb2_ns"][tm] = d_dh2[n_vm:]
                    out_te["diffgp_11v_tight_ac"][tm] = d_11t[n_vm:, 0]; out_te["diffgp_11v_tight_ns"][tm] = d_11t[n_vm:, 1]
                    out_te["diffgp_11v_med_ac"][tm] = d_11m[n_vm:, 0]; out_te["diffgp_11v_med_ns"][tm] = d_11m[n_vm:, 1]
                    out_te["diffgp_11v_wide_ac"][tm] = d_11w[n_vm:, 0]; out_te["diffgp_11v_wide_ns"][tm] = d_11w[n_vm:, 1]
                del Kch_tt, Kch_qt, Kpt_tt, Kpt_qt, Kft_tt, Kft_qt, Ksf_tt, Ksf_qt, Kgn_tt, Kgn_qt, Kfl_tt, Kfl_qt, Kdkl_tt, Kdkl_qt, K11_tt, K11_qt, K11w_tt, K11w_qt, t_ch

        # C) Dedicated Empirical PharmTwin Diff-GP AND Dedicated SaProt-650M+ProtT5 Diff-GP!
        def _run_mt_diff(nbrs: List[int], p_emb_t: torch.Tensor, sig_p: float):
            dm_l, dp_l, dgc_l, dyac_l, dyns_l, g_off = [], [], [], [], [], 0
            if pid in el_rows_by_p and len(el_rows_by_p[pid]["mids"]) >= 3:
                m0, gc0, yac0, yns0, ng0 = _sample_whole_assays(el_rows_by_p[pid], cap=3500, rng_l=rng, max_per_assay=350)
                if len(m0) >= 3 and ng0 >= 1:
                    dm_l.append(m0); dp_l.append(np.full(len(m0), pid, np.int64))
                    dgc_l.append(gc0 + g_off); dyac_l.append(yac0); dyns_l.append(yns0); g_off += ng0
            for hp in nbrs:
                mh, gch, yach, ynsh, ngh = _sample_whole_assays(el_rows_by_p[hp], cap=500, rng_l=rng, max_per_assay=250)
                if len(mh) >= 3 and ngh >= 1:
                    dm_l.append(mh); dp_l.append(np.full(len(mh), hp, np.int64))
                    dgc_l.append(gch + g_off); dyac_l.append(yach); dyns_l.append(ynsh); g_off += ngh
            if not dm_l or g_off < 1:
                return None
            m_cat, p_cat, gc_cat = np.concatenate(dm_l), np.concatenate(dp_l), np.concatenate(dgc_l)
            Y_dmt = torch.from_numpy(np.stack([np.concatenate(dyac_l), np.concatenate(dyns_l)], axis=1)).to(device)
            gc_t = torch.from_numpy(gc_cat).to(device)
            t_pt, t_ft, t_sf, t_gn, t_fl = _embed_11v(m_cat, pid)
            t_ch = kstore.to_gpu(m_cat)
            Kch_tt, _, _, _ = kstore.compute_kernels(t_ch, t_ch); Kch_qt, _, _, _ = kstore.compute_kernels(q_ch, t_ch)
            K11_tt = 0.20 * _sphere_k(t_pt, t_pt) + 0.20 * _sphere_k(t_ft, t_ft) + 0.20 * _sphere_k(t_fl, t_fl, 0.92, 0.86) + 0.40 * Kch_tt
            K11_qt = 0.20 * _sphere_k(q_pt, t_pt) + 0.20 * _sphere_k(q_ft, t_ft) + 0.20 * _sphere_k(q_fl, t_fl, 0.92, 0.86) + 0.40 * Kch_qt
            pe_cat = p_emb_t[torch.from_numpy(p_cat).to(device)]; pe_q = p_emb_t[pid].unsqueeze(0)
            Kp_tt = torch.exp(-torch.cdist(pe_cat, pe_cat, p=2.0).pow(2) / (2.0 * sig_p * sig_p))
            Kp_qt = torch.exp(-torch.cdist(pe_q, pe_cat, p=2.0).pow(2) / (2.0 * sig_p * sig_p))
            res_n = _solve_diff_gp(K11_tt * Kp_tt, K11_qt * Kp_qt, Y_dmt, gc_t, g_off, lam=0.20).cpu().numpy()
            del Kch_tt, Kch_qt, K11_tt, K11_qt, t_ch
            return res_n

        sims_ph = S_pharm[pid, el_pool_pids]
        ph_nbrs = [int(el_pool_pids[j]) for j in np.argsort(-sims_ph)[:12] if int(el_pool_pids[j]) != pid and sims_ph[j] >= 0.14][:8]
        d_ph = _run_mt_diff(ph_nbrs, u_ph_p_t, sig_p=0.55)
        if d_ph is not None:
            if n_vm > 0: out_va["diffgp_pharm_ac"][vm] = d_ph[:n_vm, 0]; out_va["diffgp_pharm_ns"][vm] = d_ph[:n_vm, 1]
            if len(tm) > 0: out_te["diffgp_pharm_ac"][tm] = d_ph[n_vm:, 0]; out_te["diffgp_pharm_ns"][tm] = d_ph[n_vm:, 1]

        sims_sp = el_pool_struct @ prot_struct[pid]
        sp_nbrs = [int(el_pool_pids[j]) for j in np.argsort(-sims_sp)[:12] if int(el_pool_pids[j]) != pid and sims_sp[j] >= 0.48][:8]
        d_sp = _run_mt_diff(sp_nbrs, prot_struct_t, sig_p=0.42)
        if d_sp is not None:
            if n_vm > 0: out_va["diffgp_saprot_ac"][vm] = d_sp[:n_vm, 0]; out_va["diffgp_saprot_ns"][vm] = d_sp[:n_vm, 1]
            if len(tm) > 0: out_te["diffgp_saprot_ac"][tm] = d_sp[n_vm:, 0]; out_te["diffgp_saprot_ns"][tm] = d_sp[n_vm:, 1]

        del q_ch
        if (ti + 1) % 100 == 0:
            torch.cuda.empty_cache()
        if (ti + 1) % 300 == 0 or (ti + 1) == len(target_pids):
            print(f"  [Weapon 7 Diff-GP] {ti + 1}/{len(target_pids)} targets solved ({time.time() - t_gp:.1f}s)", flush=True)

    del kstore, model_9c, film_9c, p_ctx_9c, prot_struct_t, u_ph_p_t
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 2: Per-Target 10-View (Pretrained+FT MoLFormer + SELFormer + GINE + Pharm + RDKit) Pairwise MMP GBDTs!
    # -----------------------------------------------------------------------
    t_ptm = time.time()
    print("\n[Weapon 7 Part 2] Training Per-Target 10-View LM+GINE Normal-Score & Huber Pairwise MMP GBDTs...", flush=True)
    z_svd = np.load(STAGE9_DIR / "mol_lm_svd_cache.npz")
    svd_ptmf = TruncatedSVD(n_components=64, random_state=SEED + 71).fit(u_ptmf[sub_u].astype(np.float32))
    n_mol = len(u_ptmf)
    mol_pt64 = np.zeros((n_mol, 64), dtype=np.float32)
    for s0 in range(0, n_mol, 50_000):
        s1 = min(s0 + 50_000, n_mol)
        mol_pt64[s0:s1] = svd_ptmf.transform(u_ptmf[s0:s1].astype(np.float32))

    rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy").astype(np.float32)
    top32_rdk = np.argsort(-rdkit[sub_u].std(axis=0))[:32]
    # Compact 320d 10-view vector per molecule for ultra-fast per-target Pairwise MMP!
    X_10v = np.concatenate([
        mol_pt64,                                    # 64 Pretrained 1.1B MoLFormer
        z_svd["mol_mf"][:, :64].astype(np.float32),  # 64 FT MoLFormer
        z_svd["mol_sf"][:, :48].astype(np.float32),  # 48 FT SELFormer
        z_svd["mol_gn"][:, :48].astype(np.float32),  # 48 2D-GINE
        z_svd["mol_ph"][:, :48].astype(np.float32),  # 48 FCFP4/6+Gobbi2D
        rdkit[:, top32_rdk],                         # 32 top RDKit physchem
    ], axis=1).astype(np.float32)
    u_10v = _l2_np(X_10v)
    del u_ptmf, u_ftmf, u_sf, mol_pt64
    gc.collect()

    # Fallback to global mmp_lm_ns / mmp_lm_reg for sparse targets (< 180 within-assay pairs)!
    z_w3 = np.load(STAGE9_DIR / "preds_stage9_lm_dkl_pharmtwin_full.npz")
    out_va["mmp_10v_pt_ns"] = z_w3["val_mmp_lm_ns"].astype(np.float32).copy()
    out_te["mmp_10v_pt_ns"] = z_w3["test_mmp_lm_ns"].astype(np.float32).copy()
    out_va["mmp_10v_pt_reg"] = z_w3["val_mmp_lm_reg"].astype(np.float32).copy()
    out_te["mmp_10v_pt_reg"] = z_w3["test_mmp_lm_reg"].astype(np.float32).copy()
    out_va["mmp_10v_pt_bin"] = z_w3["val_mmp_lm_bin"].astype(np.float32).copy()
    out_te["mmp_10v_pt_bin"] = z_w3["test_mmp_lm_bin"].astype(np.float32).copy()

    va_g, te_g = va_df["group_id"].to_numpy(), te_df["group_id"].to_numpy()
    va_m_all, te_m_all = va_df["mol_index"].to_numpy(np.int64), te_df["mol_index"].to_numpy(np.int64)
    n_fit_pt = 0

    for ti, pid in enumerate(target_pids):
        if pid not in el_rows_by_p or len(el_rows_by_p[pid]["mids"]) < 20:
            continue
        dp = el_rows_by_p[pid]
        m_p, gc_p, yac_p, yns_p = dp["mids"], dp["gcodes"], dp["y_ac"], dp["y_ns"]
        # Build within-assay pairs strictly inside target pid!
        pi_l, pj_l, dy_l, dns_l = [], [], [], []
        for _, ix in pd.Series(np.arange(len(m_p))).groupby(gc_p, sort=False).indices.items():
            mg = len(ix)
            if mg < 3: continue
            ys = yac_p[ix]
            if mg <= 18:
                ii, jj = np.meshgrid(np.arange(mg), np.arange(mg), indexing="ij")
                ok = (ii != jj) & (np.abs(ys[ii] - ys[jj]) >= 0.25)
                ai, aj = ix[ii[ok]], ix[jj[ok]]
            else:
                nt = min(260, mg * 10)
                ri, rj = rng.integers(0, mg, size=nt), rng.integers(0, mg, size=nt)
                ok = (ri != rj) & (np.abs(ys[ri] - ys[rj]) >= 0.25)
                ai, aj = ix[ri[ok]], ix[rj[ok]]
            if len(ai) == 0: continue
            if len(ai) > 120:
                tk = rng.choice(len(ai), 120, replace=False)
                ai, aj = ai[tk], aj[tk]
            pi_l.append(ai); pj_l.append(aj); dy_l.append(yac_p[ai] - yac_p[aj]); dns_l.append(yns_p[ai] - yns_p[aj])
        if not pi_l:
            continue
        ai, aj = np.concatenate(pi_l), np.concatenate(pj_l)
        dy, dns = np.concatenate(dy_l).astype(np.float32), np.concatenate(dns_l).astype(np.float32)
        if len(ai) < 180:
            continue
        if len(ai) > 20000:
            tk = rng.choice(len(ai), 20000, replace=False)
            ai, aj, dy, dns = ai[tk], aj[tk], dy[tk], dns[tk]

        mi, mj = m_p[ai], m_p[aj]
        sim_ij = (u_10v[mi] * u_10v[mj]).sum(axis=1, keepdims=True)
        X_p = np.concatenate([X_10v[mi] - X_10v[mj], sim_ij], axis=1).astype(np.float32)

        nr = 220 if len(ai) >= 1500 else 150
        p_base = {"tree_method": "hist", "device": "cuda", "max_depth": 5, "learning_rate": 0.055, "subsample": 0.8, "colsample_bytree": 0.45, "min_child_weight": 12, "reg_lambda": 12.0, "seed": SEED + pid}
        b_ns = xgb.train({**p_base, "objective": "reg:squarederror"}, xgb.DMatrix(X_p, label=dns), num_boost_round=nr, verbose_eval=False)
        b_rg = xgb.train({**p_base, "objective": "reg:pseudohubererror"}, xgb.DMatrix(X_p, label=np.clip(dy, -4.0, 4.0)), num_boost_round=nr, verbose_eval=False)
        b_bn = xgb.train({**p_base, "objective": "binary:logistic"}, xgb.DMatrix(X_p, label=(dy > 0).astype(np.float32), weight=np.clip(np.abs(dy), 0.25, 2.5)), num_boost_round=nr, verbose_eval=False)
        n_fit_pt += 1

        def _pred_split(r_rows: np.ndarray, m_src: np.ndarray, g_src: np.ndarray, o_ns: np.ndarray, o_rg: np.ndarray, o_bn: np.ndarray):
            if len(r_rows) == 0:
                return
            for _, g_loc in pd.Series(r_rows).groupby(g_src[r_rows], sort=False).indices.items():
                rix = r_rows[g_loc]
                mg = len(rix)
                if mg < 2: continue
                anc = rix if mg <= 36 else rix[rng.choice(mg, 36, replace=False)]
                ii, jj = np.repeat(rix, len(anc)), np.tile(anc, mg)
                kp = ii != jj
                ii, jj = ii[kp], jj[kp]
                sm = (u_10v[m_src[ii]] * u_10v[m_src[jj]]).sum(axis=1, keepdims=True)
                dab = xgb.DMatrix(np.concatenate([X_10v[m_src[ii]] - X_10v[m_src[jj]], sm], axis=1).astype(np.float32))
                dba = xgb.DMatrix(np.concatenate([X_10v[m_src[jj]] - X_10v[m_src[ii]], sm], axis=1).astype(np.float32))
                pns = 0.5 * (b_ns.predict(dab) - b_ns.predict(dba))
                prg = 0.5 * (b_rg.predict(dab) - b_rg.predict(dba))
                pbn = 0.5 * (b_bn.predict(dab, output_margin=True) - b_bn.predict(dba, output_margin=True))
                w = 0.30 + np.clip(sm[:, 0], 0.0, 1.0)
                loc_i = np.repeat(np.arange(mg), len(anc))[kp]
                ws = np.maximum(np.bincount(loc_i, weights=w, minlength=mg), 1e-6)
                o_ns[rix] = (np.bincount(loc_i, weights=pns * w, minlength=mg) / ws).astype(np.float32)
                o_rg[rix] = (np.bincount(loc_i, weights=prg * w, minlength=mg) / ws).astype(np.float32)
                o_bn[rix] = (np.bincount(loc_i, weights=pbn * w, minlength=mg) / ws).astype(np.float32)

        _pred_split(va_by_p.get(pid, np.empty(0, np.int64)), va_m_all, va_g, out_va["mmp_10v_pt_ns"], out_va["mmp_10v_pt_reg"], out_va["mmp_10v_pt_bin"])
        _pred_split(te_by_p.get(pid, np.empty(0, np.int64)), te_m_all, te_g, out_te["mmp_10v_pt_ns"], out_te["mmp_10v_pt_reg"], out_te["mmp_10v_pt_bin"])

        if (ti + 1) % 400 == 0 or (ti + 1) == len(target_pids):
            print(f"  [Per-Target 10V MMP] {ti + 1}/{len(target_pids)} scanned ({n_fit_pt} fit, {time.time() - t_ptm:.1f}s)", flush=True)

    save_d, res = {}, {}
    print("\n" + "=" * 112)
    print("STAGE 9 WEAPON 7: PRETRAINED 1.1B MoLFormer + TARGET-FiLM & MULTI-SCALE 11-VIEW DIFF-GP + PER-TARGET 10-VIEW MMP!")
    print("=" * 112)
    for k in out_va:
        save_d[f"val_{k}"] = out_va[k]; save_d[f"test_{k}"] = out_te[k]
        mv = _eval_split(va_df, out_va[k]); mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(
            f"  [{k:20s}] VAL_FULL: rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} | "
            f"UNTOUCHED TEST(3972): rho={mt['macro_spearman']:.4f} w={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}",
            flush=True,
        )
    np.savez_compressed(STAGE9_DIR / "preds_stage9_weapon7_full.npz", **save_d)
    write_json(STAGE9_DIR / "res_stage9_weapon7_full.json", {"n_fit_pt_mmp": n_fit_pt, "results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 WEAPON 7 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
