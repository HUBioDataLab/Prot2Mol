"""Diagnostic #2 — Step B: Sequence representation ceiling & Oracle pocket-masking probes.

All hyperparameter selection and early stopping happen strictly inside `train_sub`
(`inner_train` vs scaffold-disjoint `inner_val`). Split B `val_sub` is evaluated ONLY once
per fitted probe (never used for tuning or early stopping).

Probes run:
  0. Anchor: Existing M012 (Controlled B, epoch 6) on the exact same `val_sub` cohort.
  1. Part 2a (Molecule sequence ceiling):
       - Global molecule-only Ridge (pure protein-blind g(m))
       - Independent Per-Target Ridge on assay-centered pChEMBL (zero protein-encoder error!)
       - Paired Interaction PyTorch MLP (assay-centered MSE AND pairwise logistic ranking)
         with ESM2-650M (untrunc) AND Target One-Hot ID
       - GPU XGBoost (`reg:squarederror` on assay-centered pChEMBL) with ESM2-650M (PCA-128)
       All evaluated with TRUE protein AND SWAPPED protein (delta_rho = true - swapped)!
  2. Part 2b (Protein representation ceiling):
       - Holding molecule fixed (SELFormer-mean, MoLFormer-XL, ECFP4+RDKit ruler), compare:
         ESM2-35M (trunc1024 / untrunc), ESM2-650M (trunc1024 / untrunc),
         ProtT5-XL (trunc1024 / untrunc), Target One-Hot ID, Random Protein.
  3. Part 2c (Oracle Pocket-Masking Test on verified UniProt pocket targets):
       - Compare `trunc1024`, `untrunc`, `pocket_exact`, `pocket_win5`, `random_matched` (3 seeds)
         for ESM2-650M, ProtT5-XL, and ESM2-35M under BOTH:
           (i)  Split B (seen targets, unseen scaffolds)
           (ii) Cold-Target + Cold-Scaffold (5-fold target-disjoint CV — unseen proteins AND unseen scaffolds!)
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from common import (
    OUT_ROOT,
    SEED,
    assert_gpu_free,
    compute_grouped_ranking_metrics,
    write_json,
)

DEST = OUT_ROOT / "diag2"
FEAT = DEST / "features"


def _assay_center(df: pd.DataFrame) -> np.ndarray:
    y = df["pchembl_value"].to_numpy(dtype=np.float64)
    gmean = df.groupby("group_id")["pchembl_value"].transform("mean").to_numpy(dtype=np.float64)
    return (y - gmean).astype(np.float32)


def _standardize_fit_transform(X_tr: np.ndarray, X_other: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
    mean = X_tr.mean(axis=0, keepdims=True)
    std = X_tr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return ((X_tr - mean) / std).astype(np.float32), [((x - mean) / std).astype(np.float32) for x in X_other]


def _l2_norm(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(norms, 1e-6)).astype(np.float32)


def _load_molecule_reps(train_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Load all unique-molecule representations and standardize descriptors on train_sub molecules only."""
    sf_cls = np.load(FEAT / "mol_selformer_cls.npy").astype(np.float32)
    sf_mean = np.load(FEAT / "mol_selformer_mean.npy").astype(np.float32)
    mf_mean = np.load(FEAT / "mol_molformer_mean.npy").astype(np.float32)
    ecfp = np.load(FEAT / "mol_ecfp4.npy").astype(np.float32)
    rdkit = np.load(FEAT / "mol_rdkit2d.npy").astype(np.float32)

    tr_mols = np.unique(train_df["mol_index"].to_numpy())
    # Standardize RDKit descriptors strictly on train molecules and clip extreme outliers
    r_mean = rdkit[tr_mols].mean(axis=0, keepdims=True)
    r_std = np.maximum(rdkit[tr_mols].std(axis=0, keepdims=True), 1e-6)
    rdkit_z = np.clip((rdkit - r_mean) / r_std, -8.0, 8.0).astype(np.float32)

    sf_cls_n = _l2_norm(sf_cls)
    sf_mean_n = _l2_norm(sf_mean)
    mf_mean_n = _l2_norm(mf_mean)
    ecfp_n = _l2_norm(ecfp)
    rdkit_n = _l2_norm(rdkit_z)

    return {
        "selformer_cls": sf_cls_n,
        "selformer_mean": sf_mean_n,
        "molformer_mean": mf_mean_n,
        "seq_concat_sf_mf": np.concatenate([sf_mean_n, mf_mean_n], axis=1),
        "ecfp4_ruler": ecfp_n,
        "ecfp4_rdkit_ruler": np.concatenate([ecfp_n, 0.5 * rdkit_n], axis=1),
    }


def _load_protein_reps(n_prot: int) -> Dict[str, np.ndarray]:
    reps: Dict[str, np.ndarray] = {}
    for enc in ("esm2_35m", "esm2_150m", "saprot_650m_seq", "prot_t5_base_mt"):
        z = np.load(FEAT / f"prot_{enc}.npz")
        for key in z.files:
            reps[f"{enc}__{key}"] = _l2_norm(z[key].astype(np.float32))
    reps["target_onehot"] = np.eye(n_prot, dtype=np.float32)
    rng = np.random.default_rng(SEED + 999)
    reps["random_protein"] = _l2_norm(rng.standard_normal((n_prot, 256)).astype(np.float32))
    return reps


def _fixed_swap_indices(prot_idx: np.ndarray, n_prot: int | None = None) -> np.ndarray:
    """Deterministic cyclic permutation strictly among the unique target IDs present in prot_idx."""
    del n_prot
    present = np.sort(np.unique(prot_idx))
    swap_map = {int(t): int(present[(i + 1) % len(present)]) for i, t in enumerate(present)}
    return np.array([swap_map[int(x)] for x in prot_idx], dtype=np.int64)


def _fit_global_ridge(
    X_mol: np.ndarray,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
) -> Dict[str, Any]:
    in_tr = ~tr_df["is_inner_val"].to_numpy()
    in_va = tr_df["is_inner_val"].to_numpy()
    y_tr_all = _assay_center(tr_df)

    m_tr = tr_df["mol_index"].to_numpy()
    m_va = va_df["mol_index"].to_numpy()
    g_inva = tr_df.loc[in_va, "group_id"].to_numpy()
    y_inva_raw = tr_df.loc[in_va, "pchembl_value"].to_numpy()

    best_alpha, best_rho = 10.0, -999.0
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        reg = Ridge(alpha=alpha, solver="auto")
        reg.fit(X_mol[m_tr[in_tr]], y_tr_all[in_tr])
        pred_iv = reg.predict(X_mol[m_tr[in_va]])
        m = compute_grouped_ranking_metrics(g_inva, y_inva_raw, pred_iv)
        if m["macro_spearman"] > best_rho:
            best_rho = m["macro_spearman"]
            best_alpha = alpha

    reg = Ridge(alpha=best_alpha, solver="auto")
    reg.fit(X_mol[m_tr], y_tr_all)
    pred_va = reg.predict(X_mol[m_va])
    res = compute_grouped_ranking_metrics(va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(), pred_va)
    res["selected_alpha"] = best_alpha
    res["inner_val_macro"] = best_rho
    return res


def _fit_per_target_ridge(
    X_mol: np.ndarray,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    n_prot: int,
) -> Dict[str, Any]:
    """Independent per-target Ridge on assay-centered pChEMBL + exact donor-target swap control."""
    y_tr_all = _assay_center(tr_df)
    in_tr = ~tr_df["is_inner_val"].to_numpy()
    in_va = tr_df["is_inner_val"].to_numpy()

    # Select single shared alpha on inner_val across all targets
    best_alpha, best_iv_rho = 10.0, -999.0
    p_tr = tr_df["prot_index"].to_numpy()
    m_tr = tr_df["mol_index"].to_numpy()

    for alpha in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
        pred_iv = np.zeros(in_va.sum(), dtype=np.float64)
        iv_df = tr_df.loc[in_va]
        iv_p = iv_df["prot_index"].to_numpy()
        iv_m = iv_df["mol_index"].to_numpy()
        for pid in range(n_prot):
            mask_t = in_tr & (p_tr == pid)
            mask_v = (iv_p == pid)
            if not mask_v.any() or mask_t.sum() < 5:
                continue
            reg = Ridge(alpha=alpha, solver="auto")
            reg.fit(X_mol[m_tr[mask_t]], y_tr_all[mask_t])
            pred_iv[mask_v] = reg.predict(X_mol[iv_m[mask_v]])
        m = compute_grouped_ranking_metrics(iv_df["group_id"].to_numpy(), iv_df["pchembl_value"].to_numpy(), pred_iv)
        if m["macro_spearman"] > best_iv_rho:
            best_iv_rho = m["macro_spearman"]
            best_alpha = alpha

    # Fit per target on ALL train_sub rows with best_alpha, evaluate true & swapped on val_sub
    models = {}
    for pid in range(n_prot):
        mask_t = (p_tr == pid)
        if mask_t.sum() < 5:
            continue
        reg = Ridge(alpha=best_alpha, solver="auto")
        reg.fit(X_mol[m_tr[mask_t]], y_tr_all[mask_t])
        models[pid] = reg

    p_va = va_df["prot_index"].to_numpy()
    p_va_swap = _fixed_swap_indices(p_va, n_prot)
    m_va = va_df["mol_index"].to_numpy()
    pred_true = np.zeros(len(va_df), dtype=np.float64)
    pred_swap = np.zeros(len(va_df), dtype=np.float64)
    for pid in range(n_prot):
        mask_v = (p_va == pid)
        if not mask_v.any():
            continue
        Xm = X_mol[m_va[mask_v]]
        if pid in models:
            pred_true[mask_v] = models[pid].predict(Xm)
        donor = int((pid + 1) % n_prot)
        if donor in models:
            pred_swap[mask_v] = models[donor].predict(Xm)

    m_true = compute_grouped_ranking_metrics(va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(), pred_true)
    m_swap = compute_grouped_ranking_metrics(va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(), pred_swap)
    return {
        "selected_alpha": best_alpha,
        "inner_val_macro": best_iv_rho,
        "true": m_true,
        "swapped": m_swap,
        "protein_drop": m_true["macro_spearman"] - m_swap["macro_spearman"],
    }


class PairedInteractionMLP(nn.Module):
    """Compact bilinear + concat interaction head over frozen protein & molecule vectors."""

    def __init__(self, d_p: int, d_m: int, hid: int = 256, dropout: float = 0.25):
        super().__init__()
        self.proj_p = nn.Sequential(nn.Linear(d_p, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.proj_m = nn.Sequential(nn.Linear(d_m, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        # Interaction: [z_p, z_m, z_p * z_m, |z_p - z_m|] -> 4 * hid
        self.head = nn.Sequential(
            nn.Linear(hid * 4, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, 1),
        )

    def forward(self, xp: torch.Tensor, xm: torch.Tensor) -> torch.Tensor:
        zp = self.proj_p(xp)
        zm = self.proj_m(xm)
        inter = torch.cat([zp, zm, zp * zm, (zp - zm).abs()], dim=-1)
        return self.head(inter).squeeze(-1)


def _train_eval_paired_mlp(
    X_prot: np.ndarray,
    X_mol: np.ndarray,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    device: torch.device,
    *,
    loss_mode: str = "centered_mse",
    max_epochs: int = 25,
    patience: int = 5,
    batch_size: int = 1024,
    seed: int = SEED,
    eval_swap: bool = True,
) -> Dict[str, Any]:
    """Train paired MLP on inner_train, early-stop on inner_val macro Spearman, evaluate on va_df."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    in_tr = ~tr_df["is_inner_val"].to_numpy()
    in_va = tr_df["is_inner_val"].to_numpy()
    y_tr_c = _assay_center(tr_df)

    Xp_t = torch.from_numpy(X_prot).to(device)
    Xm_t = torch.from_numpy(X_mol).to(device)

    p_tr_all = torch.from_numpy(tr_df["prot_index"].to_numpy(dtype=np.int64)).to(device)
    m_tr_all = torch.from_numpy(tr_df["mol_index"].to_numpy(dtype=np.int64)).to(device)
    y_tr_all_t = torch.from_numpy(y_tr_c).to(device)

    tr_idx = np.nonzero(in_tr)[0]
    iv_idx = np.nonzero(in_va)[0]

    # Pre-group assay indices for pairwise_logistic mode
    if loss_mode == "pairwise_soft":
        tr_sub_only = tr_df.iloc[tr_idx]
        raw_y_tr = tr_df["pchembl_value"].to_numpy(dtype=np.float32)
        group_arrays = []
        for idx_g in tr_sub_only.groupby("group_id", sort=False).indices.values():
            glob_idx = tr_idx[idx_g]
            if len(glob_idx) >= 3:
                group_arrays.append(glob_idx)

    model = PairedInteractionMLP(X_prot.shape[1], X_mol.shape[1], hid=256, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)

    g_inva = tr_df.iloc[iv_idx]["group_id"].to_numpy()
    y_inva_raw = tr_df.iloc[iv_idx]["pchembl_value"].to_numpy()

    @torch.inference_mode()
    def _predict_indices(p_idx_np: np.ndarray, m_idx_np: np.ndarray) -> np.ndarray:
        model.eval()
        preds = np.empty(len(p_idx_np), dtype=np.float32)
        for s in range(0, len(p_idx_np), 4096):
            e = min(s + 4096, len(p_idx_np))
            pi = torch.from_numpy(p_idx_np[s:e]).to(device)
            mi = torch.from_numpy(m_idx_np[s:e]).to(device)
            preds[s:e] = model(Xp_t[pi], Xm_t[mi]).cpu().numpy()
        return preds

    best_iv = -999.0
    best_ep = 0
    best_state = None
    no_improve = 0
    rng = np.random.default_rng(seed)

    for ep in range(1, max_epochs + 1):
        model.train()
        if loss_mode == "centered_mse":
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), batch_size):
                b = perm[s : s + batch_size]
                bi = torch.from_numpy(b).to(device)
                opt.zero_grad(set_to_none=True)
                pred = model(Xp_t[p_tr_all[bi]], Xm_t[m_tr_all[bi]])
                loss = F.huber_loss(pred, y_tr_all_t[bi], delta=1.0)
                loss.backward()
                opt.step()
        elif loss_mode == "pairwise_soft":
            # Sample assay batches, compute noise-calibrated soft pairwise logistic loss (T = 0.77)
            g_perm = rng.permutation(len(group_arrays))
            g_bs = 32
            for s in range(0, len(g_perm), g_bs):
                batch_g = [group_arrays[i] for i in g_perm[s : s + g_bs]]
                # Cap each assay to 16 random items per step
                chunks = [g if len(g) <= 16 else rng.choice(g, size=16, replace=False) for g in batch_g]
                flat = np.concatenate(chunks)
                bi = torch.from_numpy(flat).to(device)
                opt.zero_grad(set_to_none=True)
                scores = model(Xp_t[p_tr_all[bi]], Xm_t[m_tr_all[bi]])
                ys = torch.from_numpy(raw_y_tr[flat]).to(device)
                losses = []
                cur = 0
                for c in chunks:
                    k = len(c)
                    gs = scores[cur : cur + k]
                    gy = ys[cur : cur + k]
                    cur += k
                    iu0, iu1 = torch.triu_indices(k, k, offset=1, device=device)
                    probs = torch.sigmoid((gy[iu0] - gy[iu1]) / 0.77)
                    losses.append(F.binary_cross_entropy_with_logits(gs[iu0] - gs[iu1], probs))
                loss = torch.stack(losses).mean()
                loss.backward()
                opt.step()
        else:
            raise ValueError(loss_mode)

        pred_iv = _predict_indices(
            tr_df.iloc[iv_idx]["prot_index"].to_numpy(dtype=np.int64),
            tr_df.iloc[iv_idx]["mol_index"].to_numpy(dtype=np.int64),
        )
        iv_rho = compute_grouped_ranking_metrics(g_inva, y_inva_raw, pred_iv)["macro_spearman"]
        if iv_rho > best_iv + 1e-4:
            best_iv = iv_rho
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    p_va = va_df["prot_index"].to_numpy(dtype=np.int64)
    m_va = va_df["mol_index"].to_numpy(dtype=np.int64)
    pred_true = _predict_indices(p_va, m_va)
    m_true = compute_grouped_ranking_metrics(va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(), pred_true)

    res: Dict[str, Any] = {
        "loss_mode": loss_mode,
        "best_epoch": best_ep,
        "inner_val_macro": float(best_iv),
        "true": m_true,
    }
    if eval_swap:
        p_va_swap = _fixed_swap_indices(p_va, X_prot.shape[0])
        pred_swap = _predict_indices(p_va_swap, m_va)
        m_swap = compute_grouped_ranking_metrics(va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(), pred_swap)
        res["swapped"] = m_swap
        res["protein_drop"] = m_true["macro_spearman"] - m_swap["macro_spearman"]
    return res


def _fit_xgb_probe(
    X_prot_pca: np.ndarray,
    X_mol: np.ndarray,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    n_prot: int,
) -> Dict[str, Any]:
    import xgboost as xgb

    in_tr = ~tr_df["is_inner_val"].to_numpy()
    in_va = tr_df["is_inner_val"].to_numpy()
    y_tr_c = _assay_center(tr_df)

    def _build_xy(df_sub: pd.DataFrame, p_override: np.ndarray | None = None) -> np.ndarray:
        pi = df_sub["prot_index"].to_numpy() if p_override is None else p_override
        mi = df_sub["mol_index"].to_numpy()
        return np.concatenate([X_prot_pca[pi], X_mol[mi]], axis=1)

    X_itr = _build_xy(tr_df.loc[in_tr])
    X_iva = _build_xy(tr_df.loc[in_va])
    dtr = xgb.QuantileDMatrix(X_itr, label=y_tr_c[in_tr], max_bin=256, nthread=8)
    diva = xgb.QuantileDMatrix(X_iva, label=y_tr_c[in_va], ref=dtr, max_bin=256, nthread=8)

    params = dict(
        objective="reg:squarederror",
        tree_method="hist",
        device="cuda:0",
        max_depth=6,
        eta=0.05,
        reg_lambda=5.0,
        subsample=0.8,
        colsample_bytree=0.5,
        seed=SEED,
        eval_metric="rmse",
    )
    booster = xgb.train(
        params,
        dtr,
        num_boost_round=600,
        evals=[(diva, "val")],
        early_stopping_rounds=40,
        verbose_eval=False,
    )
    best_it = int(booster.best_iteration) + 1
    p_va = va_df["prot_index"].to_numpy()
    X_va_true = _build_xy(va_df)
    X_va_swap = _build_xy(va_df, p_override=_fixed_swap_indices(p_va, n_prot))
    pred_true = booster.predict(xgb.DMatrix(X_va_true), iteration_range=(0, best_it))
    pred_swap = booster.predict(xgb.DMatrix(X_va_swap), iteration_range=(0, best_it))

    m_true = compute_grouped_ranking_metrics(va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(), pred_true)
    m_swap = compute_grouped_ranking_metrics(va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(), pred_swap)
    return {
        "best_round": best_it,
        "true": m_true,
        "swapped": m_swap,
        "protein_drop": m_true["macro_spearman"] - m_swap["macro_spearman"],
    }


def _cold_target_pocket_cv(
    X_prot: np.ndarray,
    X_mol: np.ndarray,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    pocket_prot_indices: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """5-fold target-disjoint CV: train on 80% of targets' train_sub, eval on held-out 20% targets' val_sub!

    Tests TRUE cold-target + cold-scaffold transfer!
    """
    rng = np.random.default_rng(SEED + 55)
    perm_t = rng.permutation(pocket_prot_indices)
    folds = np.array_split(perm_t, 5)

    all_gids, all_y, all_pred_true, all_pred_swap = [], [], [], []
    for fold_i in range(5):
        test_t = set(folds[fold_i].tolist())
        train_t = set(pocket_prot_indices.tolist()) - test_t

        tr_fold = tr_df[tr_df["prot_index"].isin(train_t)].copy().reset_index(drop=True)
        va_fold = va_df[va_df["prot_index"].isin(test_t)].copy().reset_index(drop=True)
        if len(va_fold) == 0 or len(tr_fold) == 0:
            continue

        # Train MLP strictly on tr_fold (using tr_fold's is_inner_val for stopping)
        torch.manual_seed(SEED + fold_i)
        in_tr = ~tr_fold["is_inner_val"].to_numpy()
        in_va = tr_fold["is_inner_val"].to_numpy()
        y_tr_c = _assay_center(tr_fold)

        Xp_t = torch.from_numpy(X_prot).to(device)
        Xm_t = torch.from_numpy(X_mol).to(device)
        p_tr = torch.from_numpy(tr_fold["prot_index"].to_numpy(dtype=np.int64)).to(device)
        m_tr = torch.from_numpy(tr_fold["mol_index"].to_numpy(dtype=np.int64)).to(device)
        y_tr_t = torch.from_numpy(y_tr_c).to(device)

        tr_idx = np.nonzero(in_tr)[0]
        iv_idx = np.nonzero(in_va)[0]

        model = PairedInteractionMLP(X_prot.shape[1], X_mol.shape[1], hid=256, dropout=0.3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-2)
        g_inva = tr_fold.iloc[iv_idx]["group_id"].to_numpy()
        y_inva_raw = tr_fold.iloc[iv_idx]["pchembl_value"].to_numpy()

        @torch.inference_mode()
        def _pred(p_np: np.ndarray, m_np: np.ndarray) -> np.ndarray:
            model.eval()
            out = np.empty(len(p_np), dtype=np.float32)
            for s in range(0, len(p_np), 4096):
                e = min(s + 4096, len(p_np))
                out[s:e] = model(
                    Xp_t[torch.from_numpy(p_np[s:e]).to(device)],
                    Xm_t[torch.from_numpy(m_np[s:e]).to(device)],
                ).cpu().numpy()
            return out

        best_iv, best_state, wait = -999.0, None, 0
        rng_ep = np.random.default_rng(SEED + fold_i)
        for _ep in range(20):
            model.train()
            perm = rng_ep.permutation(tr_idx)
            for s in range(0, len(perm), 1024):
                bi = torch.from_numpy(perm[s : s + 1024]).to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.huber_loss(model(Xp_t[p_tr[bi]], Xm_t[m_tr[bi]]), y_tr_t[bi], delta=1.0)
                loss.backward()
                opt.step()
            iv_p = _pred(
                tr_fold.iloc[iv_idx]["prot_index"].to_numpy(dtype=np.int64),
                tr_fold.iloc[iv_idx]["mol_index"].to_numpy(dtype=np.int64),
            )
            rho = compute_grouped_ranking_metrics(g_inva, y_inva_raw, iv_p)["macro_spearman"]
            if rho > best_iv + 1e-4:
                best_iv = rho
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= 4:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)

        p_va = va_fold["prot_index"].to_numpy(dtype=np.int64)
        m_va = va_fold["mol_index"].to_numpy(dtype=np.int64)
        # Swap strictly within test_t targets!
        test_t_sorted = sorted(test_t)
        swap_map = {t: test_t_sorted[(i + 1) % len(test_t_sorted)] for i, t in enumerate(test_t_sorted)}
        p_va_swap = np.array([swap_map[int(x)] for x in p_va], dtype=np.int64)

        all_gids.append(va_fold["group_id"].to_numpy())
        all_y.append(va_fold["pchembl_value"].to_numpy())
        all_pred_true.append(_pred(p_va, m_va))
        all_pred_swap.append(_pred(p_va_swap, m_va))

    g_cat = np.concatenate(all_gids)
    y_cat = np.concatenate(all_y)
    pt_cat = np.concatenate(all_pred_true)
    ps_cat = np.concatenate(all_pred_swap)
    mt = compute_grouped_ranking_metrics(g_cat, y_cat, pt_cat)
    ms = compute_grouped_ranking_metrics(g_cat, y_cat, ps_cat)
    return {
        "true": mt,
        "swapped": ms,
        "protein_drop": mt["macro_spearman"] - ms["macro_spearman"],
    }


def run_probes(gpu: int) -> None:
    print(f"=== [Diag 2 Probes] Running 2a, 2b, 2c probes on GPU {gpu} ===", flush=True)
    assert_gpu_free(gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu), f"Launch with CUDA_VISIBLE_DEVICES={gpu}"
    device = torch.device("cuda:0")
    t_start = time.time()

    tr_df = pd.read_parquet(DEST / "train_sub.parquet")
    va_df = pd.read_parquet(DEST / "val_sub.parquet")
    proteins = pd.read_parquet(DEST / "proteins.parquet")
    n_prot = len(proteins)
    pocket_prot_idx = proteins.loc[proteins["has_verified_pocket"], "prot_index"].to_numpy(dtype=np.int64)

    mol_reps = _load_molecule_reps(tr_df)
    prot_reps = _load_protein_reps(n_prot)

    results: Dict[str, Any] = {}

    # 0. Existing M012 epoch-6 anchor on the exact same val_sub (all targets + pocket targets)
    m012_all_true = compute_grouped_ranking_metrics(va_df["group_id"], va_df["pchembl_value"], va_df["m012_ranking_score"])
    m012_all_swap = compute_grouped_ranking_metrics(va_df["group_id"], va_df["pchembl_value"], va_df["m012_shuffled_score"])
    m012_all_bce = compute_grouped_ranking_metrics(va_df["group_id"], va_df["pchembl_value"], va_df["m012_activity_logits"])
    m012_all_cos = compute_grouped_ranking_metrics(va_df["group_id"], va_df["pchembl_value"], va_df["m012_cosine_similarity"])

    va_pocket = va_df[va_df["prot_index"].isin(pocket_prot_idx)].reset_index(drop=True)
    tr_pocket = tr_df[tr_df["prot_index"].isin(pocket_prot_idx)].reset_index(drop=True)
    m012_pk_true = compute_grouped_ranking_metrics(va_pocket["group_id"], va_pocket["pchembl_value"], va_pocket["m012_ranking_score"])
    m012_pk_swap = compute_grouped_ranking_metrics(va_pocket["group_id"], va_pocket["pchembl_value"], va_pocket["m012_shuffled_score"])

    results["m012_ep6_anchor"] = {
        "all_cohort": {
            "ranking_true": m012_all_true,
            "ranking_swapped": m012_all_swap,
            "protein_drop": m012_all_true["macro_spearman"] - m012_all_swap["macro_spearman"],
            "activity_logits": m012_all_bce,
            "cosine_similarity": m012_all_cos,
        },
        "pocket_subset": {
            "ranking_true": m012_pk_true,
            "ranking_swapped": m012_pk_swap,
            "protein_drop": m012_pk_true["macro_spearman"] - m012_pk_swap["macro_spearman"],
        },
    }
    print(
        f"[Anchor M012 ep6] all_cohort macro={m012_all_true['macro_spearman']:.4f} "
        f"(swap={m012_all_swap['macro_spearman']:.4f}, drop={m012_all_true['macro_spearman']-m012_all_swap['macro_spearman']:+.4f})",
        flush=True,
    )

    # 1. Part 2a: Molecule representation ceiling
    print("--- [Part 2a] Molecule sequence representations vs ECFP4+RDKit ceiling ruler ---", flush=True)
    p2a: Dict[str, Any] = {}
    Xp_main = prot_reps["esm2_150m__untrunc"]
    Xp_oh = prot_reps["target_onehot"]
    # PCA-64 of ESM2-150M for compact XGBoost features
    pca_p = PCA(n_components=min(64, n_prot - 1), random_state=SEED).fit_transform(Xp_main).astype(np.float32)

    for mname, Xm in mol_reps.items():
        t0 = time.time()
        g_ridge = _fit_global_ridge(Xm, tr_df, va_df)
        pt_ridge = _fit_per_target_ridge(Xm, tr_df, va_df, n_prot)
        mlp_main_mse = _train_eval_paired_mlp(Xp_main, Xm, tr_df, va_df, device, loss_mode="centered_mse")
        mlp_main_pair = _train_eval_paired_mlp(Xp_main, Xm, tr_df, va_df, device, loss_mode="pairwise_soft")
        mlp_oh_mse = _train_eval_paired_mlp(Xp_oh, Xm, tr_df, va_df, device, loss_mode="centered_mse")
        xgb_res = _fit_xgb_probe(pca_p, Xm, tr_df, va_df, n_prot) if mname in (
            "selformer_cls", "selformer_mean", "molformer_mean", "ecfp4_rdkit_ruler"
        ) else None

        p2a[mname] = {
            "dim": int(Xm.shape[1]),
            "global_mol_only_ridge": g_ridge,
            "per_target_ridge": pt_ridge,
            "paired_mlp_esm150_mse": mlp_main_mse,
            "paired_mlp_esm150_pairwise_soft": mlp_main_pair,
            "paired_mlp_target_onehot_mse": mlp_oh_mse,
            "xgb_esm150_centered_mse": xgb_res,
        }
        print(
            f"  [2a {mname:18s}] global={g_ridge['macro_spearman']:.4f} | "
            f"per_tgt={pt_ridge['true']['macro_spearman']:.4f} (Δ={pt_ridge['protein_drop']:+.4f}) | "
            f"MLP150_mse={mlp_main_mse['true']['macro_spearman']:.4f} (Δ={mlp_main_mse['protein_drop']:+.4f}) | "
            f"MLP150_pair={mlp_main_pair['true']['macro_spearman']:.4f} (Δ={mlp_main_pair['protein_drop']:+.4f}) | "
            f"MLP_OH={mlp_oh_mse['true']['macro_spearman']:.4f} | "
            f"XGB={xgb_res['true']['macro_spearman']:.4f} ({time.time()-t0:.1f}s)" if xgb_res else
            f"  [2a {mname:18s}] global={g_ridge['macro_spearman']:.4f} | "
            f"per_tgt={pt_ridge['true']['macro_spearman']:.4f} (Δ={pt_ridge['protein_drop']:+.4f}) | "
            f"MLP150_mse={mlp_main_mse['true']['macro_spearman']:.4f} (Δ={mlp_main_mse['protein_drop']:+.4f}) | "
            f"MLP150_pair={mlp_main_pair['true']['macro_spearman']:.4f} (Δ={mlp_main_pair['protein_drop']:+.4f}) | "
            f"MLP_OH={mlp_oh_mse['true']['macro_spearman']:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    results["part2a_molecule_representations"] = p2a
    write_json(DEST / "diag2_probes_results.json", results)

    # 2. Part 2b: Protein representation ceiling (across 3 molecule backbones)
    print("--- [Part 2b] Protein sequence representations (35M vs 150M vs SaProt-650M-seq vs ProtT5 vs OneHot) ---", flush=True)
    p2b: Dict[str, Any] = {}
    prot_candidates = [
        "esm2_35m__trunc1024",
        "esm2_35m__untrunc",
        "esm2_150m__trunc1024",
        "esm2_150m__untrunc",
        "saprot_650m_seq__trunc1024",
        "saprot_650m_seq__untrunc",
        "prot_t5_base_mt__trunc1024",
        "prot_t5_base_mt__untrunc",
        "target_onehot",
        "random_protein",
    ]
    for mname in ("selformer_mean", "molformer_mean", "ecfp4_rdkit_ruler"):
        p2b[mname] = {}
        Xm = mol_reps[mname]
        for pname in prot_candidates:
            r = _train_eval_paired_mlp(prot_reps[pname], Xm, tr_df, va_df, device, loss_mode="centered_mse")
            p2b[mname][pname] = r
            print(
                f"  [2b mol={mname:17s} prot={pname:26s}] true={r['true']['macro_spearman']:.4f} "
                f"swap={r['swapped']['macro_spearman']:.4f} Δ={r['protein_drop']:+.4f}",
                flush=True,
            )
    results["part2b_protein_representations"] = p2b
    write_json(DEST / "diag2_probes_results.json", results)

    # 3. Part 2c: Oracle Pocket-Masking Test (Seen-Target Split B AND Cold-Target + Cold-Scaffold 5-fold CV!)
    print(f"--- [Part 2c] Oracle Pocket-Masking Test ({len(pocket_prot_idx)} verified UniProt pocket targets) ---", flush=True)
    p2c: Dict[str, Any] = {"n_pocket_targets": int(len(pocket_prot_idx)), "seen_target_splitB": {}, "cold_target_cold_scaffold_5fold": {}}

    for enc in ("esm2_150m", "saprot_650m_seq", "prot_t5_base_mt", "esm2_35m"):
        p2c["seen_target_splitB"][enc] = {}
        p2c["cold_target_cold_scaffold_5fold"][enc] = {}
        for mname in ("molformer_mean", "selformer_mean", "ecfp4_rdkit_ruler"):
            Xm = mol_reps[mname]
            seen_enc = {}
            cold_enc = {}
            for mask_mode in ("trunc1024", "untrunc", "pocket_exact", "pocket_win5"):
                Xp = prot_reps[f"{enc}__{mask_mode}"]
                seen_enc[mask_mode] = _train_eval_paired_mlp(Xp, Xm, tr_pocket, va_pocket, device, loss_mode="centered_mse")
                if mname in ("molformer_mean", "ecfp4_rdkit_ruler"):
                    cold_enc[mask_mode] = _cold_target_pocket_cv(Xp, Xm, tr_df, va_df, pocket_prot_idx, device)

            # Matched random-residue control (average over 3 random masks)
            rand_seen = [
                _train_eval_paired_mlp(prot_reps[f"{enc}__random_matched_{ri}"], Xm, tr_pocket, va_pocket, device, loss_mode="centered_mse")
                for ri in range(3)
            ]
            seen_enc["random_matched_mean"] = {
                "true_macro_mean": float(np.mean([x["true"]["macro_spearman"] for x in rand_seen])),
                "swap_macro_mean": float(np.mean([x["swapped"]["macro_spearman"] for x in rand_seen])),
                "protein_drop_mean": float(np.mean([x["protein_drop"] for x in rand_seen])),
                "per_seed": rand_seen,
            }
            if mname in ("molformer_mean", "ecfp4_rdkit_ruler"):
                rand_cold = [
                    _cold_target_pocket_cv(prot_reps[f"{enc}__random_matched_{ri}"], Xm, tr_df, va_df, pocket_prot_idx, device)
                    for ri in range(3)
                ]
                cold_enc["random_matched_mean"] = {
                    "true_macro_mean": float(np.mean([x["true"]["macro_spearman"] for x in rand_cold])),
                    "swap_macro_mean": float(np.mean([x["swapped"]["macro_spearman"] for x in rand_cold])),
                    "protein_drop_mean": float(np.mean([x["protein_drop"] for x in rand_cold])),
                    "per_seed": rand_cold,
                }

            p2c["seen_target_splitB"][enc][mname] = seen_enc
            if cold_enc:
                p2c["cold_target_cold_scaffold_5fold"][enc][mname] = cold_enc

            print(
                f"  [2c SEEN {enc:10s} + {mname:17s}] trunc={seen_enc['trunc1024']['true']['macro_spearman']:.4f} | "
                f"untrunc={seen_enc['untrunc']['true']['macro_spearman']:.4f} | "
                f"pk_exact={seen_enc['pocket_exact']['true']['macro_spearman']:.4f} | "
                f"pk_win5={seen_enc['pocket_win5']['true']['macro_spearman']:.4f} | "
                f"rand={seen_enc['random_matched_mean']['true_macro_mean']:.4f}",
                flush=True,
            )
            if cold_enc:
                print(
                    f"  [2c COLD {enc:10s} + {mname:17s}] trunc={cold_enc['trunc1024']['true']['macro_spearman']:.4f}(Δ={cold_enc['trunc1024']['protein_drop']:+.4f}) | "
                    f"untrunc={cold_enc['untrunc']['true']['macro_spearman']:.4f}(Δ={cold_enc['untrunc']['protein_drop']:+.4f}) | "
                    f"pk_exact={cold_enc['pocket_exact']['true']['macro_spearman']:.4f}(Δ={cold_enc['pocket_exact']['protein_drop']:+.4f}) | "
                    f"pk_win5={cold_enc['pocket_win5']['true']['macro_spearman']:.4f}(Δ={cold_enc['pocket_win5']['protein_drop']:+.4f}) | "
                    f"rand={cold_enc['random_matched_mean']['true_macro_mean']:.4f}(Δ={cold_enc['random_matched_mean']['protein_drop_mean']:+.4f})",
                    flush=True,
                )

    results["part2c_oracle_pocket_masking"] = p2c
    results["total_elapsed_seconds"] = time.time() - t_start
    write_json(DEST / "diag2_probes_results.json", results)
    print(f"[Diag 2 Probes] ALL COMPLETE in {results['total_elapsed_seconds']:.1f}s!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()
    run_probes(args.gpu)


if __name__ == "__main__":
    main()
