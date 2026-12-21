"""Stage 8 Wave-2: Exact GPU Multi-Kernel Tanimoto + RBF Gaussian Process (Per-Target + ESM2-Homolog Multi-Task GP).

Zero-leakage Bayesian kernel model strictly fit on `in_tr` ONLY (0.0% Bemis-Murcko scaffold overlap
with BOTH `in_va` and `val_sub_1084`, verified programmatically via assert!).

Combines 7 orthogonal 2D scaffold-hopping views into exact PSD continuous Tanimoto + RBF kernels:
  1. FCFP4 (1024)       - 2D pharmacophore radius-2
  2. FCFP6 (512)        - 2D pharmacophore radius-3
  3. Gobbi2D (1024)     - 2-point & 3-point topological pharmacophore triangles
  4. ECFP4 (1024)       - 2D circular substructure
  5. AP+TT+MACCS (1191) - AtomPair + TopologicalTorsion + MACCS keys
  6. RDKPath (1024)     - Linear conjugated/heterocycle path counts
  7. RDKit210_z + ChemPlus_z (452) - Continuous physchem + AUTOCORR2D + MQN + BCUT2D (RBF kernel)

Produces:
  - Per-target exact GP on 3 kernel families (`K_full`, `K_pharm`, `K_sharp = K_full^2`)
    for `y_raw`, `y_ac` (assay-centered), and `y_bin`, PLUS exact GP epistemic uncertainty `gp_std`.
  - Multi-task ESM2-Homolog product-kernel GP (`K_ESM2 * K_pharm`) sharing SAR across homologous targets!
  - Leak-free OOF predictions on `in_va` AND untouched predictions on `val_sub_1084`.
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

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, write_json
from stage_model import fit_monotonic_platt_calibrator
from stage8_prep import assert_stage8_gpu_free

SCALE_DIR = OUT_ROOT / "scale619k"
STAGE13_DIR = OUT_ROOT / "stage1_3"
STAGE8_DIR = OUT_ROOT / "stage8"


def _tanimoto_kernel(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Exact continuous PSD Tanimoto kernel: <a,b> / (||a||^2 + ||b||^2 - <a,b>)."""
    ab = A @ B.T
    na = (A * A).sum(dim=1, keepdim=True)
    nb = (B * B).sum(dim=1, keepdim=True).T
    denom = (na + nb - ab).clamp_min(1e-8)
    return (ab / denom).clamp(0.0, 1.0)


def _rbf_kernel(A: torch.Tensor, B: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    d = A.shape[1]
    dist2 = torch.cdist(A, B, p=2.0).pow(2)
    return torch.exp(-dist2 / (2.0 * (sigma ** 2) * float(d)))


def _z_by_group(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr)
    mu = s.groupby(gids).transform("mean").to_numpy()
    sd = s.groupby(gids).transform("std").to_numpy()
    return (arr - mu) / np.where(sd > 1e-6, sd, 1.0)


class MultiViewKernelStore:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        print("[GP] Loading 7-view 2D chemistry arrays into CPU RAM...", flush=True)
        rdkit = np.load(STAGE8_DIR / "rdkit210_z.npy").astype(np.float32)
        cplus = np.load(STAGE8_DIR / "chem_plus_z.npy").astype(np.float32)
        self.cont = np.concatenate([rdkit, cplus], axis=1)  # [N, 452]
        self.fcfp4 = np.log1p(np.load(STAGE8_DIR / "fcfp4.npy").astype(np.float32))
        self.fcfp6 = np.log1p(np.load(STAGE8_DIR / "fcfp6.npy").astype(np.float32))
        self.ecfp4 = np.log1p(np.load(STAGE8_DIR / "ecfp4.npy").astype(np.float32))
        self.atm = np.log1p(np.load(STAGE8_DIR / "ap_tt_maccs.npy").astype(np.float32))
        self.rdkp = np.log1p(np.load(STAGE8_DIR / "rdkpath.npy").astype(np.float32))
        self.gobbi = np.log1p(np.load(STAGE8_DIR / "gobbi2d.npy").astype(np.float32))

    def _to_gpu(self, mids: np.ndarray) -> Dict[str, torch.Tensor]:
        return {
            "cont": torch.from_numpy(self.cont[mids]).to(self.device),
            "fcfp4": torch.from_numpy(self.fcfp4[mids]).to(self.device),
            "fcfp6": torch.from_numpy(self.fcfp6[mids]).to(self.device),
            "ecfp4": torch.from_numpy(self.ecfp4[mids]).to(self.device),
            "atm": torch.from_numpy(self.atm[mids]).to(self.device),
            "rdkp": torch.from_numpy(self.rdkp[mids]).to(self.device),
            "gobbi": torch.from_numpy(self.gobbi[mids]).to(self.device),
        }

    @torch.no_grad()
    def compute_kernels(
        self, A: Dict[str, torch.Tensor], B: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_f4 = _tanimoto_kernel(A["fcfp4"], B["fcfp4"])
        k_f6 = _tanimoto_kernel(A["fcfp6"], B["fcfp6"])
        k_e4 = _tanimoto_kernel(A["ecfp4"], B["ecfp4"])
        k_at = _tanimoto_kernel(A["atm"], B["atm"])
        k_rp = _tanimoto_kernel(A["rdkp"], B["rdkp"])
        k_gb = _tanimoto_kernel(A["gobbi"], B["gobbi"])
        k_rb = _rbf_kernel(A["cont"], B["cont"], sigma=1.0)

        k_full = 0.22 * k_f4 + 0.12 * k_f6 + 0.16 * k_e4 + 0.14 * k_gb + 0.14 * k_at + 0.10 * k_rp + 0.12 * k_rb
        k_pharm = 0.30 * k_f4 + 0.16 * k_f6 + 0.24 * k_gb + 0.10 * k_at + 0.20 * k_rb
        k_sharp = k_full * k_full
        return k_full, k_pharm, k_sharp


@torch.no_grad()
def _solve_gp_multi(
    K_tt: torch.Tensor,
    K_qt: torch.Tensor,
    Y: torch.Tensor,
    noise_diag: torch.Tensor,
    return_std: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    n = K_tt.shape[0]
    A = K_tt.clone()
    A.diagonal().add_(noise_diag)
    # Safe Cholesky with progressive jitter fallback
    L = None
    for jit in (1e-5, 1e-4, 1e-3, 1e-2):
        try:
            L = torch.linalg.cholesky(A)
            break
        except RuntimeError:
            A.diagonal().add_(jit)
    assert L is not None
    alpha = torch.cholesky_solve(Y, L)
    pred = K_qt @ alpha
    if not return_std:
        return pred, None
    # Exact posterior std: sqrt(max(0, 1.0 - ||L^{-1} K_qt^T||^2))
    V = torch.linalg.solve_triangular(L, K_qt.T, upper=False)
    var = (1.0 - (V * V).sum(dim=0)).clamp_min(1e-6)
    return pred, torch.sqrt(var)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    device = torch.device("cuda:0")
    t0 = time.time()

    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")
    va_df = pd.read_parquet(SCALE_DIR / "val_619k.parquet")
    mol_scaf_id = np.load(STAGE8_DIR / "mol_scaf_id.npy")
    prot_esm = np.load(STAGE13_DIR / "prot_mean_esm150.npy").astype(np.float32)
    prot_esm = prot_esm / np.maximum(np.linalg.norm(prot_esm, axis=1, keepdims=True), 1e-6)
    # PSD RBF kernel on L2-normalized ESM2 protein embeddings!
    prot_dist2 = np.sum((prot_esm[:, None, :] - prot_esm[None, :, :]) ** 2, axis=-1)
    prot_kern = np.exp(-prot_dist2 / (2.0 * 0.45 * 0.45)).astype(np.float32)

    in_tr_m = (~tr_df["is_inner_val"]).to_numpy(dtype=bool)
    in_va_m = tr_df["is_inner_val"].to_numpy(dtype=bool)
    elig_m = tr_df["is_eligible_assay"].to_numpy(dtype=bool)

    tr_all = tr_df[in_tr_m].copy().reset_index(drop=True)
    tr_elig = tr_df[in_tr_m & elig_m].copy().reset_index(drop=True)
    in_va = tr_df[in_va_m].copy().reset_index(drop=True)

    # STRICT ZERO-LEAKAGE SCAFFOLD ASSERTIONS!
    sc_tr = set(mol_scaf_id[tr_all["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_iv = set(mol_scaf_id[in_va["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_iv) == 0, f"SCAFFOLD LEAK in_tr vs in_va: {len(sc_tr & sc_iv)}!"
    assert len(sc_tr & sc_va) == 0, f"SCAFFOLD LEAK in_tr vs val_sub: {len(sc_tr & sc_va)}!"
    print(f"[GP] Zero-Leakage Verified: 0 scaffold overlap across in_tr ({len(sc_tr):,}), in_va ({len(sc_iv):,}), val_sub ({len(sc_va):,})!", flush=True)

    # Assay-centered, Van der Waerden within-assay normal-score, & target-centered labels strictly inside in_tr
    tr_elig["y_ac"] = tr_elig["pchembl_value"] - tr_elig.groupby("group_id")["pchembl_value"].transform("mean")
    y_ns = np.zeros(len(tr_elig), dtype=np.float32)
    yv_el = tr_elig["pchembl_value"].to_numpy(dtype=np.float32)
    for idx in pd.Series(tr_elig["group_id"].to_numpy()).groupby(tr_elig["group_id"].to_numpy(), sort=False).indices.values():
        if len(idx) >= 3:
            r = rankdata(yv_el[idx])
            y_ns[idx] = ndtri(np.clip((r - 0.5) / len(idx), 1e-4, 1.0 - 1e-4)).astype(np.float32)
    tr_elig["y_ns"] = y_ns
    t_means = tr_all.groupby("prot_index")["pchembl_value"].mean().to_dict()
    tr_all["y_tc"] = tr_all["pchembl_value"] - tr_all["prot_index"].map(t_means)

    store = MultiViewKernelStore(device)

    n_iv, n_va = len(in_va), len(va_df)
    iv_p = in_va["prot_index"].to_numpy(dtype=np.int64)
    iv_m = in_va["mol_index"].to_numpy(dtype=np.int64)
    va_p = va_df["prot_index"].to_numpy(dtype=np.int64)
    va_m = va_df["mol_index"].to_numpy(dtype=np.int64)

    keys = [
        "gp_full_raw", "gp_full_bin", "gp_full_ac", "gp_full_ns",
        "gp_pharm_raw", "gp_pharm_bin", "gp_pharm_ac", "gp_pharm_ns",
        "gp_sharp_raw", "gp_sharp_ac", "gp_sharp_ns",
        "gp_hom_tc", "gp_hom_ac", "gp_hom_bin",
        "gp_std",
    ]
    out_iv = {k: np.zeros(n_iv, dtype=np.float32) for k in keys}
    out_va = {k: np.zeros(n_va, dtype=np.float32) for k in keys}

    # Pre-aggregate per-target unique molecules strictly inside in_tr!
    agg_all: Dict[int, Dict[str, np.ndarray]] = {}
    for pid, grp in tr_all.groupby("prot_index", sort=False):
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

    # 1. Per-target Exact Multi-Kernel GP
    rng = np.random.default_rng(SEED)
    max_cap = 20000
    print("[GP] Solving Exact Per-Target Multi-Kernel GP across 160 targets...", flush=True)
    for pid in range(160):
        im = np.nonzero(iv_p == pid)[0]
        vm = np.nonzero(va_p == pid)[0]
        if pid not in agg_all or (len(im) == 0 and len(vm) == 0):
            continue

        # Combine query unique molecules (both in_va and val_sub) for a single fast kernel matmul
        q_mids = np.concatenate([iv_m[im], va_m[vm]])
        n_im = len(im)
        q_gpu = store._to_gpu(q_mids)

        # --- ALL-ROWS GP (y_raw + y_bin + epistemic std) ---
        d = agg_all[pid]
        mids = d["mids"]
        if len(mids) > max_cap:
            sel = np.argsort(-d["n_obs"])[:max_cap]
            mids, y_raw, y_bin, n_obs = mids[sel], d["y_raw"][sel], d["y_bin"][sel], d["n_obs"][sel]
        else:
            y_raw, y_bin, n_obs = d["y_raw"], d["y_bin"], d["n_obs"]

        mu_r = float(y_raw.mean())
        mu_b = float(y_bin.mean())
        Y_all = torch.from_numpy(np.stack([y_raw - mu_r, y_bin - mu_b], axis=1)).to(device)
        n_w = torch.from_numpy(1.0 / np.sqrt(np.maximum(n_obs, 1.0))).to(device)

        tr_gpu = store._to_gpu(mids)
        Kf_tt, Kp_tt, Ks_tt = store.compute_kernels(tr_gpu, tr_gpu)
        Kf_qt, Kp_qt, Ks_qt = store.compute_kernels(q_gpu, tr_gpu)

        pf, std_f = _solve_gp_multi(Kf_tt, Kf_qt, Y_all, 0.25 * n_w, return_std=True)
        pp, _ = _solve_gp_multi(Kp_tt, Kp_qt, Y_all, 0.28 * n_w, return_std=False)
        ps, _ = _solve_gp_multi(Ks_tt, Ks_qt, Y_all[:, :1], 0.18 * n_w, return_std=False)

        pf_np = pf.cpu().numpy()
        pp_np = pp.cpu().numpy()
        ps_np = ps.cpu().numpy()[:, 0]
        std_np = std_f.cpu().numpy()

        if n_im > 0:
            out_iv["gp_full_raw"][im] = pf_np[:n_im, 0] + mu_r
            out_iv["gp_full_bin"][im] = pf_np[:n_im, 1] + mu_b
            out_iv["gp_pharm_raw"][im] = pp_np[:n_im, 0] + mu_r
            out_iv["gp_pharm_bin"][im] = pp_np[:n_im, 1] + mu_b
            out_iv["gp_sharp_raw"][im] = ps_np[:n_im] + mu_r
            out_iv["gp_std"][im] = std_np[:n_im]
        if len(vm) > 0:
            out_va["gp_full_raw"][vm] = pf_np[n_im:, 0] + mu_r
            out_va["gp_full_bin"][vm] = pf_np[n_im:, 1] + mu_b
            out_va["gp_pharm_raw"][vm] = pp_np[n_im:, 0] + mu_r
            out_va["gp_pharm_bin"][vm] = pp_np[n_im:, 1] + mu_b
            out_va["gp_sharp_raw"][vm] = ps_np[n_im:] + mu_r
            out_va["gp_std"][vm] = std_np[n_im:]

        del Kf_tt, Kp_tt, Ks_tt, Kf_qt, Kp_qt, Ks_qt, tr_gpu

        # --- ASSAY-CENTERED + NORMAL-SCORE GP (y_ac & y_ns strictly from eligible in_tr assays) ---
        if pid in agg_ac and len(agg_ac[pid]["mids"]) >= 10:
            da = agg_ac[pid]
            ma = da["mids"]
            if len(ma) > max_cap:
                sel = np.argsort(-da["n_obs"])[:max_cap]
                ma, y_ac, y_ns_a, na_obs = ma[sel], da["y_ac"][sel], da["y_ns"][sel], da["n_obs"][sel]
            else:
                y_ac, y_ns_a, na_obs = da["y_ac"], da["y_ns"], da["n_obs"]
            Y_ac = torch.from_numpy(np.stack([y_ac, y_ns_a], axis=1)).to(device)
            nw_a = torch.from_numpy(1.0 / np.sqrt(np.maximum(na_obs, 1.0))).to(device)
            tra_gpu = store._to_gpu(ma)
            Kf_tt, Kp_tt, Ks_tt = store.compute_kernels(tra_gpu, tra_gpu)
            Kf_qt, Kp_qt, Ks_qt = store.compute_kernels(q_gpu, tra_gpu)

            pfa, _ = _solve_gp_multi(Kf_tt, Kf_qt, Y_ac, 0.30 * nw_a)
            ppa, _ = _solve_gp_multi(Kp_tt, Kp_qt, Y_ac, 0.32 * nw_a)
            psa, _ = _solve_gp_multi(Ks_tt, Ks_qt, Y_ac, 0.22 * nw_a)
            pfa_np, ppa_np, psa_np = pfa.cpu().numpy(), ppa.cpu().numpy(), psa.cpu().numpy()
            if n_im > 0:
                out_iv["gp_full_ac"][im] = pfa_np[:n_im, 0]
                out_iv["gp_full_ns"][im] = pfa_np[:n_im, 1]
                out_iv["gp_pharm_ac"][im] = ppa_np[:n_im, 0]
                out_iv["gp_pharm_ns"][im] = ppa_np[:n_im, 1]
                out_iv["gp_sharp_ac"][im] = psa_np[:n_im, 0]
                out_iv["gp_sharp_ns"][im] = psa_np[:n_im, 1]
            if len(vm) > 0:
                out_va["gp_full_ac"][vm] = pfa_np[n_im:, 0]
                out_va["gp_full_ns"][vm] = pfa_np[n_im:, 1]
                out_va["gp_pharm_ac"][vm] = ppa_np[n_im:, 0]
                out_va["gp_pharm_ns"][vm] = ppa_np[n_im:, 1]
                out_va["gp_sharp_ac"][vm] = psa_np[n_im:, 0]
                out_va["gp_sharp_ns"][vm] = psa_np[n_im:, 1]
            del Kf_tt, Kp_tt, Ks_tt, Kf_qt, Kp_qt, Ks_qt, tra_gpu

        # --- MULTI-TASK ESM2-HOMOLOG PRODUCT-KERNEL GP (Schur-Product PSD!) ---
        # Pool target pid (up to 7000) + top-6 ESM2 homologs (up to 1000 each with prot_kern >= 0.25)
        pk_row = prot_kern[pid].copy()
        pk_row[pid] = -1.0
        hom_pids = [int(h) for h in np.argsort(-pk_row)[:6] if pk_row[h] >= 0.20 and int(h) in agg_all]

        m_list, p_list, ytc_list, yac_list, ybin_list, nw_list = [], [], [], [], [], []
        # Own target
        d0 = agg_all[pid]
        ac_map0 = dict(zip(agg_ac[pid]["mids"].tolist(), agg_ac[pid]["y_ac"].tolist())) if pid in agg_ac else {}
        take0 = np.arange(len(d0["mids"])) if len(d0["mids"]) <= 7000 else rng.choice(len(d0["mids"]), 7000, replace=False)
        m0 = d0["mids"][take0]
        m_list.append(m0)
        p_list.append(np.full(len(m0), pid, dtype=np.int64))
        ytc_list.append(d0["y_tc"][take0])
        yac_list.append(np.asarray([ac_map0.get(int(x), 0.0) for x in m0], dtype=np.float32))
        ybin_list.append(d0["y_bin"][take0] - float(d0["y_bin"].mean()))
        nw_list.append(1.0 / np.sqrt(np.maximum(d0["n_obs"][take0], 1.0)))

        for hp in hom_pids:
            dh = agg_all[hp]
            ac_maph = dict(zip(agg_ac[hp]["mids"].tolist(), agg_ac[hp]["y_ac"].tolist())) if hp in agg_ac else {}
            takeh = np.arange(len(dh["mids"])) if len(dh["mids"]) <= 1000 else rng.choice(len(dh["mids"]), 1000, replace=False)
            mh = dh["mids"][takeh]
            m_list.append(mh)
            p_list.append(np.full(len(mh), hp, dtype=np.int64))
            ytc_list.append(dh["y_tc"][takeh])
            yac_list.append(np.asarray([ac_maph.get(int(x), 0.0) for x in mh], dtype=np.float32))
            ybin_list.append(dh["y_bin"][takeh] - float(dh["y_bin"].mean()))
            nw_list.append(1.2 / np.sqrt(np.maximum(dh["n_obs"][takeh], 1.0)))

        m_cat = np.concatenate(m_list)
        p_cat = np.concatenate(p_list)
        Y_mt = torch.from_numpy(np.stack([np.concatenate(ytc_list), np.concatenate(yac_list), np.concatenate(ybin_list)], axis=1)).to(device)
        nw_mt = torch.from_numpy(np.concatenate(nw_list).astype(np.float32)).to(device)

        mt_gpu = store._to_gpu(m_cat)
        _, Kp_mt_tt, _ = store.compute_kernels(mt_gpu, mt_gpu)
        _, Kp_mt_qt, _ = store.compute_kernels(q_gpu, mt_gpu)

        pk_t = torch.from_numpy(prot_kern).to(device)
        p_cat_t = torch.from_numpy(p_cat).to(device)
        Kp_prot_tt = pk_t[p_cat_t][:, p_cat_t]
        Kp_prot_qt = pk_t[pid, p_cat_t].unsqueeze(0)

        K_mt_tt = Kp_mt_tt * Kp_prot_tt
        K_mt_qt = Kp_mt_qt * Kp_prot_qt
        pmt, _ = _solve_gp_multi(K_mt_tt, K_mt_qt, Y_mt, 0.28 * nw_mt)
        pmt_np = pmt.cpu().numpy()
        if n_im > 0:
            out_iv["gp_hom_tc"][im] = pmt_np[:n_im, 0]
            out_iv["gp_hom_ac"][im] = pmt_np[:n_im, 1]
            out_iv["gp_hom_bin"][im] = pmt_np[:n_im, 2] + mu_b
        if len(vm) > 0:
            out_va["gp_hom_tc"][vm] = pmt_np[n_im:, 0]
            out_va["gp_hom_ac"][vm] = pmt_np[n_im:, 1]
            out_va["gp_hom_bin"][vm] = pmt_np[n_im:, 2] + mu_b

        del Kp_mt_tt, Kp_mt_qt, K_mt_tt, K_mt_qt, mt_gpu, q_gpu
        if (pid + 1) % 32 == 0 or pid == 159:
            print(f"  [GP] {pid + 1}/160 targets solved ({time.time() - t0:.1f}s)", flush=True)

    # Save all leak-free OOF in_va + untouched val_sub_1084 GP predictions!
    save_dict = {}
    for k in keys:
        save_dict[f"in_va_{k}"] = out_iv[k]
        save_dict[f"val_{k}"] = out_va[k]
    np.savez_compressed(STAGE8_DIR / "preds_gp_kernel_intr.npz", **save_dict)

    # Evaluate individual & blended GP heads on untouched val_sub_1084
    g_va = va_df["group_id"].to_numpy()
    y_va = va_df["pchembl_value"].to_numpy(dtype=np.float32)
    yb_va = va_df["binary_label"].to_numpy(dtype=np.int32)

    gp_ens_rk = (
        0.20 * _z_by_group(g_va, out_va["gp_full_raw"])
        + 0.20 * _z_by_group(g_va, out_va["gp_full_ac"])
        + 0.15 * _z_by_group(g_va, out_va["gp_pharm_raw"])
        + 0.15 * _z_by_group(g_va, out_va["gp_pharm_ac"])
        + 0.15 * _z_by_group(g_va, out_va["gp_sharp_raw"])
        + 0.15 * _z_by_group(g_va, out_va["gp_hom_tc"])
    )
    iv_bin_raw = 0.40 * out_iv["gp_full_bin"] + 0.30 * out_iv["gp_pharm_bin"] + 0.30 * out_iv["gp_hom_bin"]
    va_bin_raw = 0.40 * out_va["gp_full_bin"] + 0.30 * out_va["gp_pharm_bin"] + 0.30 * out_va["gp_hom_bin"]
    a, _, b = fit_monotonic_platt_calibrator(iv_bin_raw, np.zeros_like(iv_bin_raw), in_va["binary_label"].to_numpy())
    va_bin_cal = (a * va_bin_raw + b).astype(np.float32)

    res = {}
    eval_list = [(k, out_va[k]) for k in keys if k != "gp_std"] + [
        ("GP_ENS_rank", gp_ens_rk),
        ("GP_ENS_bin_cal", va_bin_cal),
    ]
    for name, sc in eval_list:
        m = compute_grouped_ranking_metrics(g_va, y_va, sc)
        gauc = float(roc_auc_score(yb_va, sc))
        waucs = []
        for idx in pd.Series(g_va).groupby(g_va, sort=False).indices.values():
            yb = yb_va[idx]
            if yb.min() != yb.max():
                waucs.append(float(roc_auc_score(yb, sc[idx])))
        res[name] = {
            "macro_spearman": round(m["macro_spearman"], 4),
            "weighted_spearman": round(m["weighted_spearman"], 4),
            "gap_pair_acc": round(m["gap_pair_accuracy"], 4),
            "global_auc": round(gauc, 4),
            "within_assay_auc": round(float(np.mean(waucs)), 4),
        }
        print(
            f"  [UNTOUCHED VAL_SUB | {name:16s}] rho={m['macro_spearman']:.4f} w_rho={m['weighted_spearman']:.4f} "
            f"gap={m['gap_pair_accuracy']:.4f} gAUC={gauc:.4f} wAUC={np.mean(waucs):.4f}",
            flush=True,
        )

    write_json(STAGE8_DIR / "res_gp_kernel_intr.json", {"results": res, "seconds": round(time.time() - t0, 1)})
    print(f"[STAGE 8 EXACT MULTI-KERNEL GP COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
