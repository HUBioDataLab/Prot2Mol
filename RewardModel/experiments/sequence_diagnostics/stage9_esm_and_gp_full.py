"""Stage 9A Full 1.68M Split B: ESM2-150M 7,873-Protein Embeddings + Exact 7-View Multi-Kernel GP + 7,873-Target Homolog GP.

Strictly Zero-Leakage:
  - Fit 100% on `train_full` (`1,683,487` rows, `274,667` scaffolds, `7,873` proteins).
  - Programmatically asserts 0 Bemis-Murcko scaffold overlap across `train_full`, `val_full`, and `test_full`.
  - Evaluates cleanly on `val_full` (3,969 elig assays), `val_sub_1084` (1,084 elig assays), and
    100% UNTOUCHED `test_full` (3,972 elig assays).
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

from common import MODEL_SNAPSHOTS, OUT_ROOT, SEED, compute_grouped_ranking_metrics, setup_offline_env, write_json
from stage8_gp_kernel import _rbf_kernel, _solve_gp_multi, _tanimoto_kernel
from stage8_prep import assert_stage8_gpu_free
from stage8_v3_purechem_and_mmp import _laplacian_kernel

FULL_DIR = OUT_ROOT / "full1p68m"
STAGE9_DIR = OUT_ROOT / "stage9_full"


def _z_by_group(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr.astype(np.float64))
    mu = s.groupby(gids).transform("mean").to_numpy()
    sd = s.groupby(gids).transform("std").to_numpy()
    return ((arr - mu) / np.where(sd > 1e-6, sd, 1.0)).astype(np.float32)


@torch.no_grad()
def ensure_prot_mean_esm150(device: torch.device) -> np.ndarray:
    out_p = STAGE9_DIR / "prot_mean_esm150.npy"
    if out_p.exists():
        arr = np.load(out_p)
        print(f"[ESM2-7873] Loaded cached {out_p} {arr.shape}", flush=True)
        return arr

    t0 = time.time()
    setup_offline_env()
    prots = pd.read_parquet(FULL_DIR / "proteins_full.parquet").sort_values("prot_index").reset_index(drop=True)
    assert np.array_equal(prots["prot_index"].to_numpy(), np.arange(len(prots)))
    seqs = prots["protein_sequence"].astype(str).tolist()
    n_p = len(seqs)

    tok = AutoTokenizer.from_pretrained(str(MODEL_SNAPSHOTS["esm2_150m"]), local_files_only=True)
    mdl = AutoModel.from_pretrained(str(MODEL_SNAPSHOTS["esm2_150m"]), local_files_only=True).to(device).eval()

    # Build sliding windows (1022 aa, stride 768) for untruncated mean pooling!
    win_seqs, win_owners = [], []
    for pid, seq in enumerate(seqs):
        L = len(seq)
        if L <= 1022:
            win_seqs.append(seq)
            win_owners.append(pid)
        else:
            st = 0
            while st < L:
                end = min(st + 1022, L)
                win_seqs.append(seq[st:end])
                win_owners.append(pid)
                if end == L:
                    break
                st += 768

    # Sort windows by length for minimal padding!
    order = np.argsort([len(s) for s in win_seqs])
    sums = np.zeros((n_p, 640), dtype=np.float64)
    cnts = np.zeros(n_p, dtype=np.float64)

    bs = 64
    for s0 in range(0, len(order), bs):
        idx = order[s0 : s0 + bs]
        b_seqs = [win_seqs[i] for i in idx]
        enc = tok(b_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = mdl(**enc).last_hidden_state  # [B, L, 640]
        # Exclude BOS (idx 0) and EOS/PAD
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
    del mdl
    torch.cuda.empty_cache()
    print(f"[ESM2-7873] Extracted untruncated mean ESM2-150M for {n_p:,} proteins ({len(win_seqs):,} windows) in {time.time() - t0:.1f}s!", flush=True)
    return emb


class Stage9KernelStore:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        t0 = time.time()
        print("[Stage9 GP] Memory-mapping 7-view 1.0M-molecule chemistry arrays...", flush=True)
        self.rdkit = np.load(STAGE9_DIR / "rdkit210_z.npy", mmap_mode="r")
        self.cplus = np.load(STAGE9_DIR / "chem_plus_z.npy", mmap_mode="r")
        self.fcfp4 = np.load(STAGE9_DIR / "fcfp4.npy", mmap_mode="r")
        self.fcfp6 = np.load(STAGE9_DIR / "fcfp6.npy", mmap_mode="r")
        self.ecfp4 = np.load(STAGE9_DIR / "ecfp4.npy", mmap_mode="r")
        self.atm = np.load(STAGE9_DIR / "ap_tt_maccs.npy", mmap_mode="r")
        self.rdkp = np.load(STAGE9_DIR / "rdkpath.npy", mmap_mode="r")
        self.gobbi = np.load(STAGE9_DIR / "gobbi2d.npy", mmap_mode="r")
        print(f"[Stage9 GP] Ready in {time.time() - t0:.1f}s!", flush=True)

    @torch.no_grad()
    def to_gpu(self, mids: np.ndarray) -> Dict[str, torch.Tensor]:
        cont = np.concatenate([self.rdkit[mids].astype(np.float32), self.cplus[mids].astype(np.float32)], axis=1)
        return {
            "cont": torch.from_numpy(cont).to(self.device),
            "f4": torch.log1p(torch.from_numpy(self.fcfp4[mids].astype(np.float32)).to(self.device)),
            "f6": torch.log1p(torch.from_numpy(self.fcfp6[mids].astype(np.float32)).to(self.device)),
            "e4": torch.log1p(torch.from_numpy(self.ecfp4[mids].astype(np.float32)).to(self.device)),
            "at": torch.log1p(torch.from_numpy(self.atm[mids].astype(np.float32)).to(self.device)),
            "rp": torch.log1p(torch.from_numpy(self.rdkp[mids].astype(np.float32)).to(self.device)),
            "gb": torch.log1p(torch.from_numpy(self.gobbi[mids].astype(np.float32)).to(self.device)),
        }

    @torch.no_grad()
    def compute_kernels(self, A: Dict[str, torch.Tensor], B: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kf4 = _tanimoto_kernel(A["f4"], B["f4"])
        kf6 = _tanimoto_kernel(A["f6"], B["f6"])
        ke4 = _tanimoto_kernel(A["e4"], B["e4"])
        kat = _tanimoto_kernel(A["at"], B["at"])
        krp = _tanimoto_kernel(A["rp"], B["rp"])
        kgb = _tanimoto_kernel(A["gb"], B["gb"])
        klap = _laplacian_kernel(A["cont"], B["cont"], sigma=1.1)
        krbf = _rbf_kernel(A["cont"], B["cont"], sigma=1.0)

        k_base = 0.21 * kf4 + 0.11 * kf6 + 0.15 * ke4 + 0.15 * kgb + 0.12 * kat + 0.09 * krp
        k_lap = k_base + 0.17 * klap
        k_rbf = k_base + 0.17 * krbf
        k_pharm = 0.30 * kf4 + 0.15 * kf6 + 0.25 * kgb + 0.10 * kat + 0.20 * klap
        k_sharp = k_lap * k_lap
        return k_lap, k_rbf, k_pharm, k_sharp


def _eval_split(df: pd.DataFrame, score: np.ndarray) -> Dict[str, float]:
    el = df["is_eligible_assay"].to_numpy(dtype=bool)
    g = df.loc[el, "group_id"].to_numpy()
    y = df.loc[el, "pchembl_value"].to_numpy(dtype=np.float32)
    yb = df.loc[el, "binary_label"].to_numpy(dtype=np.int32)
    sc = score[el]
    m = compute_grouped_ranking_metrics(g, y, sc)
    gauc = float(roc_auc_score(df["binary_label"].to_numpy(dtype=np.int32), score))
    waucs = []
    for idx in pd.Series(g).groupby(g, sort=False).indices.values():
        ybg = yb[idx]
        if ybg.min() != ybg.max():
            waucs.append(float(roc_auc_score(ybg, sc[idx])))
    return {
        "macro_spearman": round(float(m["macro_spearman"]), 4),
        "weighted_spearman": round(float(m["weighted_spearman"]), 4),
        "gap_pair_acc": round(float(m["gap_pair_accuracy"]), 4),
        "global_auc": round(gauc, 4),
        "within_assay_auc": round(float(np.mean(waucs)), 4),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    device = torch.device("cuda:0")
    t0 = time.time()

    prot_esm = ensure_prot_mean_esm150(device)
    prot_esm = prot_esm / np.maximum(np.linalg.norm(prot_esm, axis=1, keepdims=True), 1e-6)
    prot_esm_t = torch.from_numpy(prot_esm).to(device)  # [7873, 640]

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet")
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet")
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet")
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    # STRICT ZERO-LEAKAGE ASSERTION!
    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SPLIT B SCAFFOLD LEAK!"
    print(f"[Stage9 GP] Zero-Leakage Verified: 0 overlap across train({len(sc_tr):,}), val({len(sc_va):,}), test({len(sc_te):,})!", flush=True)

    # Compute assay-centered & Van der Waerden within-assay normal scores STRICTLY inside train_full!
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

    # Pre-aggregate ALL 7,873 targets strictly inside train_full!
    print("[Stage9 GP] Aggregating unique training molecules per target across 7,873 targets...", flush=True)
    agg_all: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_df.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(
            y_raw=("pchembl_value", "mean"),
            y_tc=("y_tc", "mean"),
            y_bin=("binary_label", "mean"),
            n_obs=("pchembl_value", "size"),
        ).reset_index()
        agg_all[int(pid)] = {
            "mids": g["mol_index"].to_numpy(dtype=np.int64),
            "y_raw": g["y_raw"].to_numpy(dtype=np.float32),
            "y_tc": g["y_tc"].to_numpy(dtype=np.float32),
            "y_bin": g["y_bin"].to_numpy(dtype=np.float32),
            "n_obs": g["n_obs"].to_numpy(dtype=np.float32),
        }

    agg_ac: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_elig.groupby("prot_index", sort=False):
        g = grp.groupby("mol_index", sort=False).agg(
            y_ac=("y_ac", "mean"),
            y_ns=("y_ns", "mean"),
            n_obs=("y_ac", "size"),
        ).reset_index()
        agg_ac[int(pid)] = {
            "mids": g["mol_index"].to_numpy(dtype=np.int64),
            "y_ac": g["y_ac"].to_numpy(dtype=np.float32),
            "y_ns": g["y_ns"].to_numpy(dtype=np.float32),
            "n_obs": g["n_obs"].to_numpy(dtype=np.float32),
        }

    store = Stage9KernelStore(device)
    va_p = va_df["prot_index"].to_numpy(dtype=np.int64)
    va_m = va_df["mol_index"].to_numpy(dtype=np.int64)
    te_p = te_df["prot_index"].to_numpy(dtype=np.int64)
    te_m = te_df["mol_index"].to_numpy(dtype=np.int64)

    target_pids = sorted(set(va_p.tolist()) | set(te_p.tolist()))
    print(f"[Stage9 GP] Solving Exact Multi-Kernel GP + 7,873-Target Homolog GP for {len(target_pids):,} active eval targets...", flush=True)

    keys = [
        "gp9_lap_raw", "gp9_lap_bin", "gp9_lap_ac", "gp9_lap_ns",
        "gp9_rbf_raw", "gp9_rbf_ac", "gp9_rbf_ns",
        "gp9_pharm_raw", "gp9_pharm_bin", "gp9_pharm_ac", "gp9_pharm_ns",
        "gp9_sharp_raw", "gp9_sharp_ac", "gp9_sharp_ns",
        "gp9_hom_tc", "gp9_hom_ac", "gp9_hom_ns", "gp9_hom_bin",
        "gp9_std",
    ]
    out_va = {k: np.zeros(len(va_df), dtype=np.float32) for k in keys}
    out_te = {k: np.zeros(len(te_df), dtype=np.float32) for k in keys}

    # Pre-index va/te row indices per target
    va_by_p = {int(p): idx for p, idx in pd.Series(va_p).groupby(va_p, sort=False).indices.items()}
    te_by_p = {int(p): idx for p, idx in pd.Series(te_p).groupby(te_p, sort=False).indices.items()}

    # Precompute valid train targets for homolog search (targets with >= 15 unique train mols)
    hom_pool_pids = np.array([p for p, d in agg_all.items() if len(d["mids"]) >= 15], dtype=np.int64)
    hom_pool_esm = prot_esm[hom_pool_pids]  # [M_pool, 640]

    rng = np.random.default_rng(SEED + 900)
    max_cap = 22000
    t_loop = time.time()

    for ti, pid in enumerate(target_pids):
        vm = va_by_p.get(pid, np.empty(0, dtype=np.int64))
        tm = te_by_p.get(pid, np.empty(0, dtype=np.int64))
        n_vm = len(vm)
        if n_vm == 0 and len(tm) == 0:
            continue

        q_mids = np.concatenate([va_m[vm], te_m[tm]])
        q_gpu = store.to_gpu(q_mids)

        mu_r = 6.0
        mu_b = 0.5
        if pid in agg_all and len(agg_all[pid]["mids"]) >= 3:
            d = agg_all[pid]
            mids = d["mids"]
            if len(mids) > max_cap:
                # Prioritize repeated mols + deterministic uniform coverage across target
                ord_o = np.argsort(-d["n_obs"])
                top_rep = ord_o[: max_cap // 2]
                rest = ord_o[max_cap // 2 :]
                pick_r = rest[rng.choice(len(rest), max_cap - len(top_rep), replace=False)]
                sel = np.concatenate([top_rep, pick_r])
                mids, yr, yb, nobs = mids[sel], d["y_raw"][sel], d["y_bin"][sel], d["n_obs"][sel]
            else:
                yr, yb, nobs = d["y_raw"], d["y_bin"], d["n_obs"]
            mu_r, mu_b = float(yr.mean()), float(yb.mean())
            Y_all = torch.from_numpy(np.stack([yr - mu_r, yb - mu_b], axis=1)).to(device)
            nw = torch.from_numpy(1.0 / np.sqrt(np.maximum(nobs, 1.0))).to(device)

            tr_gpu = store.to_gpu(mids)
            Kl_tt, Kr_tt, Kp_tt, Ks_tt = store.compute_kernels(tr_gpu, tr_gpu)
            Kl_qt, Kr_qt, Kp_qt, Ks_qt = store.compute_kernels(q_gpu, tr_gpu)

            pl, stdf = _solve_gp_multi(Kl_tt, Kl_qt, Y_all, 0.24 * nw, return_std=True)
            pr, _ = _solve_gp_multi(Kr_tt, Kr_qt, Y_all[:, :1], 0.25 * nw)
            pp, _ = _solve_gp_multi(Kp_tt, Kp_qt, Y_all, 0.28 * nw)
            ps, _ = _solve_gp_multi(Ks_tt, Ks_qt, Y_all[:, :1], 0.16 * nw)

            pl_n, pr_n, pp_n, ps_n, st_n = pl.cpu().numpy(), pr.cpu().numpy()[:, 0], pp.cpu().numpy(), ps.cpu().numpy()[:, 0], stdf.cpu().numpy()
            if n_vm > 0:
                out_va["gp9_lap_raw"][vm] = pl_n[:n_vm, 0] + mu_r
                out_va["gp9_lap_bin"][vm] = pl_n[:n_vm, 1] + mu_b
                out_va["gp9_rbf_raw"][vm] = pr_n[:n_vm] + mu_r
                out_va["gp9_pharm_raw"][vm] = pp_n[:n_vm, 0] + mu_r
                out_va["gp9_pharm_bin"][vm] = pp_n[:n_vm, 1] + mu_b
                out_va["gp9_sharp_raw"][vm] = ps_n[:n_vm] + mu_r
                out_va["gp9_std"][vm] = st_n[:n_vm]
            if len(tm) > 0:
                out_te["gp9_lap_raw"][tm] = pl_n[n_vm:, 0] + mu_r
                out_te["gp9_lap_bin"][tm] = pl_n[n_vm:, 1] + mu_b
                out_te["gp9_rbf_raw"][tm] = pr_n[n_vm:] + mu_r
                out_te["gp9_pharm_raw"][tm] = pp_n[n_vm:, 0] + mu_r
                out_te["gp9_pharm_bin"][tm] = pp_n[n_vm:, 1] + mu_b
                out_te["gp9_sharp_raw"][tm] = ps_n[n_vm:] + mu_r
                out_te["gp9_std"][tm] = st_n[n_vm:]
            del Kl_tt, Kr_tt, Kp_tt, Ks_tt, Kl_qt, Kr_qt, Kp_qt, Ks_qt, tr_gpu

        if pid in agg_ac and len(agg_ac[pid]["mids"]) >= 5:
            da = agg_ac[pid]
            ma = da["mids"]
            if len(ma) > max_cap:
                ord_o = np.argsort(-da["n_obs"])
                top_rep = ord_o[: max_cap // 2]
                rest = ord_o[max_cap // 2 :]
                sel = np.concatenate([top_rep, rest[rng.choice(len(rest), max_cap - len(top_rep), replace=False)]])
                ma, yac, ynsa, na = ma[sel], da["y_ac"][sel], da["y_ns"][sel], da["n_obs"][sel]
            else:
                yac, ynsa, na = da["y_ac"], da["y_ns"], da["n_obs"]
            Ya = torch.from_numpy(np.stack([yac, ynsa], axis=1)).to(device)
            nwa = torch.from_numpy(1.0 / np.sqrt(np.maximum(na, 1.0))).to(device)
            tra_gpu = store.to_gpu(ma)
            Kl_tt, Kr_tt, Kp_tt, Ks_tt = store.compute_kernels(tra_gpu, tra_gpu)
            Kl_qt, Kr_qt, Kp_qt, Ks_qt = store.compute_kernels(q_gpu, tra_gpu)

            pla, _ = _solve_gp_multi(Kl_tt, Kl_qt, Ya, 0.28 * nwa)
            pra, _ = _solve_gp_multi(Kr_tt, Kr_qt, Ya, 0.30 * nwa)
            ppa, _ = _solve_gp_multi(Kp_tt, Kp_qt, Ya, 0.32 * nwa)
            psa, _ = _solve_gp_multi(Ks_tt, Ks_qt, Ya, 0.20 * nwa)
            pla_n, pra_n, ppa_n, psa_n = pla.cpu().numpy(), pra.cpu().numpy(), ppa.cpu().numpy(), psa.cpu().numpy()
            if n_vm > 0:
                out_va["gp9_lap_ac"][vm] = pla_n[:n_vm, 0]; out_va["gp9_lap_ns"][vm] = pla_n[:n_vm, 1]
                out_va["gp9_rbf_ac"][vm] = pra_n[:n_vm, 0]; out_va["gp9_rbf_ns"][vm] = pra_n[:n_vm, 1]
                out_va["gp9_pharm_ac"][vm] = ppa_n[:n_vm, 0]; out_va["gp9_pharm_ns"][vm] = ppa_n[:n_vm, 1]
                out_va["gp9_sharp_ac"][vm] = psa_n[:n_vm, 0]; out_va["gp9_sharp_ns"][vm] = psa_n[:n_vm, 1]
            if len(tm) > 0:
                out_te["gp9_lap_ac"][tm] = pla_n[n_vm:, 0]; out_te["gp9_lap_ns"][tm] = pla_n[n_vm:, 1]
                out_te["gp9_rbf_ac"][tm] = pra_n[n_vm:, 0]; out_te["gp9_rbf_ns"][tm] = pra_n[n_vm:, 1]
                out_te["gp9_pharm_ac"][tm] = ppa_n[n_vm:, 0]; out_te["gp9_pharm_ns"][tm] = ppa_n[n_vm:, 1]
                out_te["gp9_sharp_ac"][tm] = psa_n[n_vm:, 0]; out_te["gp9_sharp_ns"][tm] = psa_n[n_vm:, 1]
            del Kl_tt, Kr_tt, Kp_tt, Ks_tt, Kl_qt, Kr_qt, Kp_qt, Ks_qt, tra_gpu

        # --- 7,873-TARGET ESM2-HOMOLOG SCHUR-PRODUCT MULTI-TASK GP ---
        # Finds top-8 nearest orthologs/paralogs across ALL 7,873 targets! Massive boost on sparse & dense targets alike!
        sims_p = hom_pool_esm @ prot_esm[pid]
        top_ix = np.argsort(-sims_p)[:12]
        hom_pids = [int(hom_pool_pids[j]) for j in top_ix if int(hom_pool_pids[j]) != pid and sims_p[j] >= 0.55][:8]

        m_l, p_l, ytc_l, yac_l, yns_l, yb_l, nw_l = [], [], [], [], [], [], []
        if pid in agg_all:
            d0 = agg_all[pid]
            ac0 = dict(zip(agg_ac[pid]["mids"].tolist(), agg_ac[pid]["y_ac"].tolist())) if pid in agg_ac else {}
            ns0 = dict(zip(agg_ac[pid]["mids"].tolist(), agg_ac[pid]["y_ns"].tolist())) if pid in agg_ac else {}
            tk0 = np.arange(len(d0["mids"])) if len(d0["mids"]) <= 6000 else rng.choice(len(d0["mids"]), 6000, replace=False)
            m0 = d0["mids"][tk0]
            m_l.append(m0); p_l.append(np.full(len(m0), pid, dtype=np.int64))
            ytc_l.append(d0["y_tc"][tk0])
            yac_l.append(np.asarray([ac0.get(int(x), 0.0) for x in m0], dtype=np.float32))
            yns_l.append(np.asarray([ns0.get(int(x), 0.0) for x in m0], dtype=np.float32))
            yb_l.append(d0["y_bin"][tk0] - float(d0["y_bin"].mean()))
            nw_l.append(1.0 / np.sqrt(np.maximum(d0["n_obs"][tk0], 1.0)))

        for hp in hom_pids:
            dh = agg_all[hp]
            ach = dict(zip(agg_ac[hp]["mids"].tolist(), agg_ac[hp]["y_ac"].tolist())) if hp in agg_ac else {}
            nsh = dict(zip(agg_ac[hp]["mids"].tolist(), agg_ac[hp]["y_ns"].tolist())) if hp in agg_ac else {}
            tkh = np.arange(len(dh["mids"])) if len(dh["mids"]) <= 750 else rng.choice(len(dh["mids"]), 750, replace=False)
            mh = dh["mids"][tkh]
            m_l.append(mh); p_l.append(np.full(len(mh), hp, dtype=np.int64))
            ytc_l.append(dh["y_tc"][tkh])
            yac_l.append(np.asarray([ach.get(int(x), 0.0) for x in mh], dtype=np.float32))
            yns_l.append(np.asarray([nsh.get(int(x), 0.0) for x in mh], dtype=np.float32))
            yb_l.append(dh["y_bin"][tkh] - float(dh["y_bin"].mean()))
            nw_l.append(1.15 / np.sqrt(np.maximum(dh["n_obs"][tkh], 1.0)))

        if m_l:
            m_cat = np.concatenate(m_l)
            p_cat = np.concatenate(p_l)
            Y_mt = torch.from_numpy(np.stack([np.concatenate(ytc_l), np.concatenate(yac_l), np.concatenate(yns_l), np.concatenate(yb_l)], axis=1)).to(device)
            nw_mt = torch.from_numpy(np.concatenate(nw_l).astype(np.float32)).to(device)
            mt_gpu = store.to_gpu(m_cat)
            _, _, Kp_tt, _ = store.compute_kernels(mt_gpu, mt_gpu)
            _, _, Kp_qt, _ = store.compute_kernels(q_gpu, mt_gpu)

            # Schur-product PSD ESM2 protein RBF kernel!
            pe_cat = prot_esm_t[torch.from_numpy(p_cat).to(device)]
            pe_q = prot_esm_t[pid].unsqueeze(0)
            d2_tt = torch.cdist(pe_cat, pe_cat, p=2.0).pow(2)
            d2_qt = torch.cdist(pe_q, pe_cat, p=2.0).pow(2)
            Kp_prot_tt = torch.exp(-d2_tt / (2.0 * 0.40 * 0.40))
            Kp_prot_qt = torch.exp(-d2_qt / (2.0 * 0.40 * 0.40))

            pmt, _ = _solve_gp_multi(Kp_tt * Kp_prot_tt, Kp_qt * Kp_prot_qt, Y_mt, 0.26 * nw_mt)
            pmt_n = pmt.cpu().numpy()
            if n_vm > 0:
                out_va["gp9_hom_tc"][vm] = pmt_n[:n_vm, 0]
                out_va["gp9_hom_ac"][vm] = pmt_n[:n_vm, 1]
                out_va["gp9_hom_ns"][vm] = pmt_n[:n_vm, 2]
                out_va["gp9_hom_bin"][vm] = pmt_n[:n_vm, 3] + mu_b
            if len(tm) > 0:
                out_te["gp9_hom_tc"][tm] = pmt_n[n_vm:, 0]
                out_te["gp9_hom_ac"][tm] = pmt_n[n_vm:, 1]
                out_te["gp9_hom_ns"][tm] = pmt_n[n_vm:, 2]
                out_te["gp9_hom_bin"][tm] = pmt_n[n_vm:, 3] + mu_b
            del Kp_tt, Kp_qt, mt_gpu

        del q_gpu
        if (ti + 1) % 200 == 0 or (ti + 1) == len(target_pids):
            print(f"  [Stage9 GP] {ti + 1}/{len(target_pids)} targets solved ({time.time() - t_loop:.1f}s)", flush=True)

    # Save ALL val_full & UNTOUCHED test_full GP predictions!
    save_d = {}
    for k in keys:
        save_d[f"val_{k}"] = out_va[k]
        save_d[f"test_{k}"] = out_te[k]
    np.savez_compressed(STAGE9_DIR / "preds_stage9_gp_full.npz", **save_d)

    # Evaluate on val_full (3,969), val_sub_1084 (1,084), AND UNTOUCHED test_full (3,972)!
    sub_m = va_df["in_val_sub_1084"].to_numpy(dtype=bool)
    va_sub_df = va_df[sub_m].reset_index(drop=True)
    g_va = va_df["group_id"].to_numpy()
    g_te = te_df["group_id"].to_numpy()

    def _blend_gp(d: Dict[str, np.ndarray], gids: np.ndarray) -> np.ndarray:
        return (
            0.20 * _z_by_group(gids, d["gp9_lap_raw"])
            + 0.18 * _z_by_group(gids, d["gp9_lap_ac"])
            + 0.14 * _z_by_group(gids, d["gp9_lap_ns"])
            + 0.14 * _z_by_group(gids, d["gp9_sharp_ac"])
            + 0.14 * _z_by_group(gids, d["gp9_sharp_raw"])
            + 0.20 * _z_by_group(gids, d["gp9_hom_tc"])
        )

    va_ens = _blend_gp(out_va, g_va)
    te_ens = _blend_gp(out_te, g_te)

    res = {}
    print("\n" + "=" * 100)
    print("STAGE 9 FULL 1.68M EXACT MULTI-KERNEL GP (ZERO LEAKAGE — 0% SCAFFOLD OVERLAP!)")
    print("=" * 100)
    for name, sv, st in (
        ("gp9_lap_raw", out_va["gp9_lap_raw"], out_te["gp9_lap_raw"]),
        ("gp9_lap_ac", out_va["gp9_lap_ac"], out_te["gp9_lap_ac"]),
        ("gp9_lap_ns", out_va["gp9_lap_ns"], out_te["gp9_lap_ns"]),
        ("gp9_sharp_raw", out_va["gp9_sharp_raw"], out_te["gp9_sharp_raw"]),
        ("gp9_sharp_ac", out_va["gp9_sharp_ac"], out_te["gp9_sharp_ac"]),
        ("gp9_hom_tc", out_va["gp9_hom_tc"], out_te["gp9_hom_tc"]),
        ("gp9_hom_ac", out_va["gp9_hom_ac"], out_te["gp9_hom_ac"]),
        ("GP9_ENS_FULL", va_ens, te_ens),
    ):
        mv = _eval_split(va_df, sv)
        ms = _eval_split(va_sub_df, sv[sub_m])
        mt = _eval_split(te_df, st)
        res[name] = {"val_full_3969": mv, "val_sub_1084": ms, "test_full_3972": mt}
        print(
            f"  [{name:15s}] VAL_FULL(3969): rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} wAUC={mv['within_assay_auc']:.4f} | "
            f"VAL_SUB(1084): rho={ms['macro_spearman']:.4f} w={ms['weighted_spearman']:.4f} | "
            f"TEST_FULL(3972): rho={mt['macro_spearman']:.4f} w={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} wAUC={mt['within_assay_auc']:.4f}",
            flush=True,
        )

    write_json(STAGE9_DIR / "res_stage9_gp_full.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"\n[STAGE 9A GP COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
