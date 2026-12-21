"""Stage 9 Weapon 1: Deep Kernel Learning (Exact Target-Conditioned FiLM + 2D-Graph GINE Bayesian GP on Full 1.68M!).

Strictly Zero-Leakage:
  - Loads Stage 9C (5-layer 2D Atom-Bond GINE + 7-View Target-FiLM + Pocket-Supervised ESM2) and
    Stage 9D (hid=384 Wide 7-View Target-FiLM), both trained strictly on `train_full` (0% scaffold overlap!).
  - Extracts learned 2D-Graph + 7-View embeddings for all 1,001,148 molecules AND computes per-target
    Target-Conditioned FiLM embeddings `psi_P(m) = TargetFiLM(m | ESM2(P))` in target P's own learned binding space!
  - Solves EXACT GPU Cholesky Bayesian GP Regression across all 2,286 active eval targets on:
      1. Pure Target-Conditioned FiLM Deep Kernel (Laplacian & RBF)
      2. Pure 2D-Graph GINE + 7-View Deep Kernel (Laplacian)
      3. Deep + 7-View Tanimoto/Laplacian Hybrid Kernel (K_hyb & K_hyb^2)
      4. 7,873-Target ESM2-Homolog Schur-Product Deep Kernel GP!
  - Evaluates on `val_full` (3,969 assays), `val_sub_1084` (1,084), and 100% UNTOUCHED `test_full` (3,972 assays)!
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import ndtri
from scipy.stats import rankdata

from common import OUT_ROOT, SEED, setup_offline_env, write_json
from stage6_full1p68m import FULL_DIR, FullESM2Layer26Cache
from stage8_gp_kernel import _rbf_kernel, _solve_gp_multi, _tanimoto_kernel
from stage8_prep import assert_stage8_gpu_free
from stage8_v3_purechem_and_mmp import _laplacian_kernel
from stage9_esm_and_gp_full import STAGE9_DIR, Stage9KernelStore, _eval_split, _z_by_group
from stage9_neural_pairwise_mmp_full import OmniRewardStage9, Stage9NeuralStore, encode_proteins_stage9
from stage9d_deep_mmp_set_fullbits import DeepMMPFullBitsModel, FastChem7GPUStore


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

    va_p = va_df["prot_index"].to_numpy(dtype=np.int64)
    va_m = va_df["mol_index"].to_numpy(dtype=np.int64)
    te_p = te_df["prot_index"].to_numpy(dtype=np.int64)
    te_m = te_df["mol_index"].to_numpy(dtype=np.int64)
    target_pids = sorted(set(va_p.tolist()) | set(te_p.tolist()))

    # 1. Load Stage 9C (5-layer GINE + 7-View Chem + Pocket-Supervised ESM2) & extract learned embeddings!
    print("[DKL-GP] Loading Stage 9C & 9D checkpoints to extract learned 2D-Graph & Target-FiLM embeddings...", flush=True)
    ck9c = torch.load(STAGE9_DIR / "best_stage9_9c_neural_mmp.pt", map_location="cpu", weights_only=False)
    ck9d = torch.load(STAGE9_DIR / "best_stage9_9d_deep_mmp_fullbits.pt", map_location="cpu", weights_only=False)

    esm_cache = FullESM2Layer26Cache(device, split_layer=26)
    prot_enc_9c = esm_cache.make_top_module()
    model_9c = OmniRewardStage9(hid=256, num_heads=4, top_k=128, dropout=0.20).to(device).eval()
    prot_enc_9c.load_state_dict({k: v.to(device) for k, v in ck9c["trainable_state"]["prot"].items()})
    model_9c.load_state_dict({k: v.to(device) for k, v in ck9c["trainable_state"]["model"].items()})
    prot_enc_9c.eval()

    # Pre-encode p_ctx_9c for all 7,873 proteins!
    n_prot = len(esm_cache.prot_lengths)
    p_ctx_9c = torch.zeros((n_prot, 256), device=device, dtype=torch.float32)
    for s0 in range(0, n_prot, 32):
        sub_p = list(range(s0, min(s0 + 32, n_prot)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pe, _, _ = encode_proteins_stage9(esm_cache, prot_enc_9c, model_9c, sub_p, max_toks=14000)
        p_ctx_9c[s0 : s0 + len(sub_p)] = pe["p_ctx"].float()
    del esm_cache, prot_enc_9c
    torch.cuda.empty_cache()

    # Load Stage 9D and pre-encode p_ctx_9d for all 7,873 proteins!
    prot_esm = np.load(STAGE9_DIR / "prot_mean_esm150.npy").astype(np.float32)
    prot_esm = prot_esm / np.maximum(np.linalg.norm(prot_esm, axis=1, keepdims=True), 1e-6)
    prot_esm_t = torch.from_numpy(prot_esm).to(device)

    model_9d = DeepMMPFullBitsModel(hid=384, num_heads=6, dropout=0.20).to(device).eval()
    model_9d.load_state_dict({k: v.to(device) for k, v in ck9d["state_dict"].items()})
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p_ctx_9d = model_9d.prot_enc(prot_esm_t).float()  # [7873, 384]

    # Pre-encode ALL 1,001,148 molecules once through 9C (GINE + Chem7) and 9D (Wide Chem7) -> ~25s!
    nstore = Stage9NeuralStore(device)
    n_mol = nstore.rdkit_z.size(0)
    emb_g9c = np.zeros((n_mol, 256), dtype=np.float16)
    emb_c9c = np.zeros((n_mol, 256), dtype=np.float16)
    emb_c9d = np.zeros((n_mol, 384), dtype=np.float16)

    t_enc = time.time()
    bs_m = 2048
    for s0 in range(0, n_mol, bs_m):
        s1 = min(s0 + bs_m, n_mol)
        mids_np = np.arange(s0, s1, dtype=np.int64)
        mids_t = torch.from_numpy(mids_np).to(device)
        nx, nb, np_, es, ed, ea, max_a = nstore.collate_graphs(mids_np)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, mg = model_9c.graph_enc(nx, nb, np_, es, ed, ea, s1 - s0, max_a)
            ch = nstore.gather_chem7(mids_t)
            mc9c = model_9c.chem_tower.encode_mol(ch)
            mc9d = model_9d.chem_tower.encode_mol(ch)
        emb_g9c[s0:s1] = mg.to(torch.float16).cpu().numpy()
        emb_c9c[s0:s1] = mc9c.to(torch.float16).cpu().numpy()
        emb_c9d[s0:s1] = mc9d.to(torch.float16).cpu().numpy()
    print(f"[DKL-GP] Encoded all {n_mol:,} molecules through 9C (5-layer GINE + Chem7) & 9D (Wide Chem7) in {time.time() - t_enc:.1f}s!", flush=True)

    # Keep only the lightweight Target-FiLM blocks of 9C & 9D on GPU, free heavy raw stores!
    film_9c = model_9c.chem_tower.film_blocks
    film_9d = model_9d.chem_tower.film_blocks
    del nstore
    torch.cuda.empty_cache()

    # Standardize molecule embeddings strictly on unique train_full molecules!
    tr_mids_u = np.unique(tr_df["mol_index"].to_numpy(dtype=np.int64))
    def _std_fit(arr: np.ndarray) -> np.ndarray:
        mu = arr[tr_mids_u].astype(np.float32).mean(axis=0, keepdims=True)
        sd = np.maximum(arr[tr_mids_u].astype(np.float32).std(axis=0, keepdims=True), 1e-5)
        return np.clip((arr.astype(np.float32) - mu) / sd, -8.0, 8.0).astype(np.float16)

    emb_g9c_z = _std_fit(emb_g9c)
    np.save(STAGE9_DIR / "emb_g9c_z.npy", emb_g9c_z)
    np.save(STAGE9_DIR / "emb_c9c.npy", emb_c9c)

    # Labels strictly inside train_full!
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
        g = grp.groupby("mol_index", sort=False).agg(y_raw=("pchembl_value", "mean"), y_tc=("y_tc", "mean"), y_bin=("binary_label", "mean"), n_obs=("pchembl_value", "size")).reset_index()
        agg_all[int(pid)] = {
            "mids": g["mol_index"].to_numpy(np.int64), "y_raw": g["y_raw"].to_numpy(np.float32),
            "y_tc": g["y_tc"].to_numpy(np.float32), "y_bin": g["y_bin"].to_numpy(np.float32), "n_obs": g["n_obs"].to_numpy(np.float32),
        }
    agg_ac: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(y_ac=("y_ac", "mean"), y_ns=("y_ns", "mean"), n_obs=("y_ac", "size")).reset_index()
        agg_ac[int(pid)] = {"mids": g["mol_index"].to_numpy(np.int64), "y_ac": g["y_ac"].to_numpy(np.float32), "y_ns": g["y_ns"].to_numpy(np.float32), "n_obs": g["n_obs"].to_numpy(np.float32)}

    kstore = Stage9KernelStore(device)
    va_by_p = {int(p): ix for p, ix in pd.Series(va_p).groupby(va_p, sort=False).indices.items()}
    te_by_p = {int(p): ix for p, ix in pd.Series(te_p).groupby(te_p, sort=False).indices.items()}
    hom_pool_pids = np.array([p for p, d in agg_all.items() if len(d["mids"]) >= 15], dtype=np.int64)
    hom_pool_esm = prot_esm[hom_pool_pids]

    def _film_embed(mids: np.ndarray, pid: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Target-Conditioned FiLM embeddings psi_P(m) and pure 2D-Graph embeddings on GPU!"""
        c9c = torch.from_numpy(emb_c9c[mids].astype(np.float32)).to(device)
        c9d = torch.from_numpy(emb_c9d[mids].astype(np.float32)).to(device)
        g9c = torch.from_numpy(emb_g9c_z[mids].astype(np.float32)).to(device)
        pc = p_ctx_9c[pid].unsqueeze(0).expand(len(mids), -1)
        pd_ = p_ctx_9d[pid].unsqueeze(0).expand(len(mids), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hc = c9c
            for blk in film_9c:
                hc = blk(hc, pc)
            hd = c9d
            for blk in film_9d:
                hd = blk(hd, pd_)
        # L2-normalize each modality block so scales match cleanly!
        psi = torch.cat([F.normalize(hc.float(), dim=-1, eps=1e-6), F.normalize(hd.float(), dim=-1, eps=1e-6)], dim=-1)  # [N, 640]
        g_n = torch.cat([F.normalize(g9c.float(), dim=-1, eps=1e-6), F.normalize(c9c.float(), dim=-1, eps=1e-6)], dim=-1)  # [N, 512]
        return psi, g_n

    keys = [
        "dkl_film_lap_raw", "dkl_film_lap_ac", "dkl_film_lap_ns", "dkl_film_lap_bin",
        "dkl_film_rbf_raw", "dkl_film_rbf_ac",
        "dkl_graph_raw", "dkl_graph_ac", "dkl_graph_ns",
        "dkl_hyb_raw", "dkl_hyb_ac", "dkl_hyb_ns", "dkl_hyb_bin",
        "dkl_hyb2_raw", "dkl_hyb2_ac",
        "dkl_hom_tc", "dkl_hom_ac", "dkl_hom_ns",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in keys}

    rng = np.random.default_rng(SEED + 990)
    max_cap = 20000
    t_loop = time.time()
    print(f"[DKL-GP] Solving Exact Target-Conditioned FiLM + GINE + Hybrid Bayesian GP across {len(target_pids):,} targets...", flush=True)

    for ti, pid in enumerate(target_pids):
        vm = va_by_p.get(pid, np.empty(0, np.int64))
        tm = te_by_p.get(pid, np.empty(0, np.int64))
        n_vm = len(vm)
        if n_vm == 0 and len(tm) == 0:
            continue
        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        q_psi, q_gn = _film_embed(q_mids, pid)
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

            t_psi, t_gn = _film_embed(mids, pid)
            t_ch = kstore.to_gpu(mids)
            Kch_tt, _, _, _ = kstore.compute_kernels(t_ch, t_ch)
            Kch_qt, _, _, _ = kstore.compute_kernels(q_ch, t_ch)

            # Deep kernels on L2-normalized blocks (scale sigma cleanly to block L1/L2 norms!)
            Kfl_tt = _laplacian_kernel(t_psi, t_psi, sigma=0.055); Kfl_qt = _laplacian_kernel(q_psi, t_psi, sigma=0.055)
            Kfr_tt = _rbf_kernel(t_psi, t_psi, sigma=0.055); Kfr_qt = _rbf_kernel(q_psi, t_psi, sigma=0.055)
            Kgr_tt = _laplacian_kernel(t_gn, t_gn, sigma=0.060); Kgr_qt = _laplacian_kernel(q_gn, t_gn, sigma=0.060)
            Khy_tt = 0.35 * Kfl_tt + 0.20 * Kgr_tt + 0.45 * Kch_tt
            Khy_qt = 0.35 * Kfl_qt + 0.20 * Kgr_qt + 0.45 * Kch_qt
            Kh2_tt = Khy_tt * Khy_tt; Kh2_qt = Khy_qt * Khy_qt

            pfl, _ = _solve_gp_multi(Kfl_tt, Kfl_qt, Y_all, 0.22 * nw)
            pfr, _ = _solve_gp_multi(Kfr_tt, Kfr_qt, Y_all[:, :1], 0.20 * nw)
            pgr, _ = _solve_gp_multi(Kgr_tt, Kgr_qt, Y_all[:, :1], 0.22 * nw)
            phy, _ = _solve_gp_multi(Khy_tt, Khy_qt, Y_all, 0.20 * nw)
            ph2, _ = _solve_gp_multi(Kh2_tt, Kh2_qt, Y_all[:, :1], 0.14 * nw)

            pfl_n, pfr_n, pgr_n, phy_n, ph2_n = pfl.cpu().numpy(), pfr.cpu().numpy()[:, 0], pgr.cpu().numpy()[:, 0], phy.cpu().numpy(), ph2.cpu().numpy()[:, 0]
            if n_vm > 0:
                out_va["dkl_film_lap_raw"][vm] = pfl_n[:n_vm, 0] + mu_r; out_va["dkl_film_lap_bin"][vm] = pfl_n[:n_vm, 1] + mu_b
                out_va["dkl_film_rbf_raw"][vm] = pfr_n[:n_vm] + mu_r; out_va["dkl_graph_raw"][vm] = pgr_n[:n_vm] + mu_r
                out_va["dkl_hyb_raw"][vm] = phy_n[:n_vm, 0] + mu_r; out_va["dkl_hyb_bin"][vm] = phy_n[:n_vm, 1] + mu_b
                out_va["dkl_hyb2_raw"][vm] = ph2_n[:n_vm] + mu_r
            if len(tm) > 0:
                out_te["dkl_film_lap_raw"][tm] = pfl_n[n_vm:, 0] + mu_r; out_te["dkl_film_lap_bin"][tm] = pfl_n[n_vm:, 1] + mu_b
                out_te["dkl_film_rbf_raw"][tm] = pfr_n[n_vm:] + mu_r; out_te["dkl_graph_raw"][tm] = pgr_n[n_vm:] + mu_r
                out_te["dkl_hyb_raw"][tm] = phy_n[n_vm:, 0] + mu_r; out_te["dkl_hyb_bin"][tm] = phy_n[n_vm:, 1] + mu_b
                out_te["dkl_hyb2_raw"][tm] = ph2_n[n_vm:] + mu_r
            del Kch_tt, Kch_qt, Kfl_tt, Kfl_qt, Kfr_tt, Kfr_qt, Kgr_tt, Kgr_qt, Khy_tt, Khy_qt, Kh2_tt, Kh2_qt, t_ch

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

            t_psi, t_gn = _film_embed(ma, pid)
            t_ch = kstore.to_gpu(ma)
            Kch_tt, _, _, _ = kstore.compute_kernels(t_ch, t_ch)
            Kch_qt, _, _, _ = kstore.compute_kernels(q_ch, t_ch)
            Kfl_tt = _laplacian_kernel(t_psi, t_psi, sigma=0.055); Kfl_qt = _laplacian_kernel(q_psi, t_psi, sigma=0.055)
            Kfr_tt = _rbf_kernel(t_psi, t_psi, sigma=0.055); Kfr_qt = _rbf_kernel(q_psi, t_psi, sigma=0.055)
            Kgr_tt = _laplacian_kernel(t_gn, t_gn, sigma=0.060); Kgr_qt = _laplacian_kernel(q_gn, t_gn, sigma=0.060)
            Khy_tt = 0.35 * Kfl_tt + 0.20 * Kgr_tt + 0.45 * Kch_tt
            Khy_qt = 0.35 * Kfl_qt + 0.20 * Kgr_qt + 0.45 * Kch_qt
            Kh2_tt = Khy_tt * Khy_tt; Kh2_qt = Khy_qt * Khy_qt

            pfl, _ = _solve_gp_multi(Kfl_tt, Kfl_qt, Ya, 0.26 * nwa)
            pfr, _ = _solve_gp_multi(Kfr_tt, Kfr_qt, Ya[:, :1], 0.24 * nwa)
            pgr, _ = _solve_gp_multi(Kgr_tt, Kgr_qt, Ya, 0.26 * nwa)
            phy, _ = _solve_gp_multi(Khy_tt, Khy_qt, Ya, 0.24 * nwa)
            ph2, _ = _solve_gp_multi(Kh2_tt, Kh2_qt, Ya[:, :1], 0.16 * nwa)
            pfl_n, pfr_n, pgr_n, phy_n, ph2_n = pfl.cpu().numpy(), pfr.cpu().numpy()[:, 0], pgr.cpu().numpy(), phy.cpu().numpy(), ph2.cpu().numpy()[:, 0]
            if n_vm > 0:
                out_va["dkl_film_lap_ac"][vm] = pfl_n[:n_vm, 0]; out_va["dkl_film_lap_ns"][vm] = pfl_n[:n_vm, 1]
                out_va["dkl_film_rbf_ac"][vm] = pfr_n[:n_vm]
                out_va["dkl_graph_ac"][vm] = pgr_n[:n_vm, 0]; out_va["dkl_graph_ns"][vm] = pgr_n[:n_vm, 1]
                out_va["dkl_hyb_ac"][vm] = phy_n[:n_vm, 0]; out_va["dkl_hyb_ns"][vm] = phy_n[:n_vm, 1]
                out_va["dkl_hyb2_ac"][vm] = ph2_n[:n_vm]
            if len(tm) > 0:
                out_te["dkl_film_lap_ac"][tm] = pfl_n[n_vm:, 0]; out_te["dkl_film_lap_ns"][tm] = pfl_n[n_vm:, 1]
                out_te["dkl_film_rbf_ac"][tm] = pfr_n[n_vm:]
                out_te["dkl_graph_ac"][tm] = pgr_n[n_vm:, 0]; out_te["dkl_graph_ns"][tm] = pgr_n[n_vm:, 1]
                out_te["dkl_hyb_ac"][tm] = phy_n[n_vm:, 0]; out_te["dkl_hyb_ns"][tm] = phy_n[n_vm:, 1]
                out_te["dkl_hyb2_ac"][tm] = ph2_n[n_vm:]
            del Kch_tt, Kch_qt, Kfl_tt, Kfl_qt, Kfr_tt, Kfr_qt, Kgr_tt, Kgr_qt, Khy_tt, Khy_qt, Kh2_tt, Kh2_qt, t_ch

        # Multi-Task ESM2-Homolog Deep Kernel GP!
        sims_p = hom_pool_esm @ prot_esm[pid]
        top_ix = np.argsort(-sims_p)[:12]
        hom_pids = [int(hom_pool_pids[j]) for j in top_ix if int(hom_pool_pids[j]) != pid and sims_p[j] >= 0.55][:8]
        m_l, p_l, ytc_l, yac_l, yns_l, nw_l = [], [], [], [], [], []
        if pid in agg_all:
            d0 = agg_all[pid]
            ac0 = dict(zip(agg_ac[pid]["mids"].tolist(), agg_ac[pid]["y_ac"].tolist())) if pid in agg_ac else {}
            ns0 = dict(zip(agg_ac[pid]["mids"].tolist(), agg_ac[pid]["y_ns"].tolist())) if pid in agg_ac else {}
            tk0 = np.arange(len(d0["mids"])) if len(d0["mids"]) <= 5000 else rng.choice(len(d0["mids"]), 5000, replace=False)
            m0 = d0["mids"][tk0]
            m_l.append(m0); p_l.append(np.full(len(m0), pid, np.int64))
            ytc_l.append(d0["y_tc"][tk0]); yac_l.append(np.asarray([ac0.get(int(x), 0.0) for x in m0], np.float32))
            yns_l.append(np.asarray([ns0.get(int(x), 0.0) for x in m0], np.float32)); nw_l.append(1.0 / np.sqrt(np.maximum(d0["n_obs"][tk0], 1.0)))
        for hp in hom_pids:
            dh = agg_all[hp]
            ach = dict(zip(agg_ac[hp]["mids"].tolist(), agg_ac[hp]["y_ac"].tolist())) if hp in agg_ac else {}
            nsh = dict(zip(agg_ac[hp]["mids"].tolist(), agg_ac[hp]["y_ns"].tolist())) if hp in agg_ac else {}
            tkh = np.arange(len(dh["mids"])) if len(dh["mids"]) <= 650 else rng.choice(len(dh["mids"]), 650, replace=False)
            mh = dh["mids"][tkh]
            m_l.append(mh); p_l.append(np.full(len(mh), hp, np.int64))
            ytc_l.append(dh["y_tc"][tkh]); yac_l.append(np.asarray([ach.get(int(x), 0.0) for x in mh], np.float32))
            yns_l.append(np.asarray([nsh.get(int(x), 0.0) for x in mh], np.float32)); nw_l.append(1.15 / np.sqrt(np.maximum(dh["n_obs"][tkh], 1.0)))
        if m_l:
            m_cat, p_cat = np.concatenate(m_l), np.concatenate(p_l)
            Y_mt = torch.from_numpy(np.stack([np.concatenate(ytc_l), np.concatenate(yac_l), np.concatenate(yns_l)], axis=1)).to(device)
            nw_mt = torch.from_numpy(np.concatenate(nw_l).astype(np.float32)).to(device)
            mt_psi, mt_gn = _film_embed(m_cat, pid)
            Km_tt = 0.6 * _laplacian_kernel(mt_psi, mt_psi, sigma=0.055) + 0.4 * _laplacian_kernel(mt_gn, mt_gn, sigma=0.060)
            Km_qt = 0.6 * _laplacian_kernel(q_psi, mt_psi, sigma=0.055) + 0.4 * _laplacian_kernel(q_gn, mt_gn, sigma=0.060)
            pe_cat = prot_esm_t[torch.from_numpy(p_cat).to(device)]; pe_q = prot_esm_t[pid].unsqueeze(0)
            Kp_tt = torch.exp(-torch.cdist(pe_cat, pe_cat, p=2.0).pow(2) / (2.0 * 0.40 * 0.40))
            Kp_qt = torch.exp(-torch.cdist(pe_q, pe_cat, p=2.0).pow(2) / (2.0 * 0.40 * 0.40))
            pmt, _ = _solve_gp_multi(Km_tt * Kp_tt, Km_qt * Kp_qt, Y_mt, 0.24 * nw_mt)
            pmt_n = pmt.cpu().numpy()
            if n_vm > 0:
                out_va["dkl_hom_tc"][vm] = pmt_n[:n_vm, 0]; out_va["dkl_hom_ac"][vm] = pmt_n[:n_vm, 1]; out_va["dkl_hom_ns"][vm] = pmt_n[:n_vm, 2]
            if len(tm) > 0:
                out_te["dkl_hom_tc"][tm] = pmt_n[n_vm:, 0]; out_te["dkl_hom_ac"][tm] = pmt_n[n_vm:, 1]; out_te["dkl_hom_ns"][tm] = pmt_n[n_vm:, 2]

        del q_ch
        if (ti + 1) % 300 == 0 or (ti + 1) == len(target_pids):
            print(f"  [DKL-GP] {ti + 1}/{len(target_pids)} targets solved ({time.time() - t_loop:.1f}s)", flush=True)

    save_d = {}
    for k in keys:
        save_d[f"val_{k}"] = out_va[k]
        save_d[f"test_{k}"] = out_te[k]
    np.savez_compressed(STAGE9_DIR / "preds_stage9_dkl_gp_full.npz", **save_d)

    res = {}
    print("\n" + "=" * 104)
    print("STAGE 9 WEAPON 1: DEEP KERNEL LEARNING (TARGET-FiLM + 2D-GINE + HYBRID BAYESIAN GP) ON FULL 1.68M!")
    print("=" * 104)
    for k in ("dkl_film_lap_raw", "dkl_film_lap_ac", "dkl_film_lap_ns", "dkl_graph_raw", "dkl_hyb_raw", "dkl_hyb_ac", "dkl_hyb_ns", "dkl_hyb2_raw", "dkl_hom_tc"):
        mv = _eval_split(va_df, out_va[k])
        mt = _eval_split(te_df, out_te[k])
        res[k] = {"val_full": mv, "test_full": mt}
        print(
            f"  [{k:18s}] VAL_FULL: rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} | "
            f"UNTOUCHED TEST(3972): rho={mt['macro_spearman']:.4f} w={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f} gAUC={mt['global_auc']:.4f}",
            flush=True,
        )
    write_json(STAGE9_DIR / "res_stage9_dkl_gp_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9 DKL-GP COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
