"""Stage 9 Super-Stacker v2: Strictly Target-Disjoint 5-Fold CV Super-Stacker
+ Assay-Graph Meta Set-Transformer (Pillar 3 at the Meta Level!)
+ Multi-Edge Bayesian Uncertainty-Weighted Hodge-Laplacian
+ Supercharged Target-Prior + Rank-Fused Calibrated Binary Meta-Classifier v2!

Strictly Zero-Leakage Protocol:
  1. Asserts 0.0% Bemis-Murcko scaffold overlap across `train_full`, `val_full`, and `test_full`.
  2. Auto-discovers ALL completed Stage 9 streams across ALL 9 distinct paradigms (incl. Weapon 8 14-View W-Diff-GP,
     Weapon 9 14-View Global Anchor-XGB + 4.8M-Pair 14-View MMP, and Stage 9G Unified 14-View Neural OmniReward!).
  3. Uses strictly TARGET-DISJOINT & ASSAY-DISJOINT 5-fold CV inside `val_full` (3,969 assays) — ZERO target-ID leakage!
  4. Prunes noisy weak streams strictly inside each fold-train (`corr` threshold, keeping >= top-3 per paradigm) so weak
     0.08-0.15 clutter streams NEVER dilute linear, tree, or neural meta-learners!
  5. Adds `M3_META_SET_TRANSFORMER` operating over entire candidate assay graphs with exact 14-View + LM pairwise MMP edges
     and multi-view structural similarities, plus `M4D_HISTGBT_META`, `M6_MULTI_EDGE_HODGE`, and nested-OOF verified `M7`!
  6. Upgrades Binary Meta-Classifier v2 with strictly `train_full`-only Bayesian target & PharmTwin/SaProt priors + all
     strong raw/binary streams + nested-OOF Grand-Ranker within-assay signal (LR + XGB + Calibrated Binary MLP)!
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy.special import expit, ndtri
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from common import OUT_ROOT, SEED, compute_grouped_ranking_metrics, write_json
from stage_model import fit_monotonic_platt_calibrator
from stage8_eval_stack import _rank_by_group, _z_by_group

FULL_DIR = OUT_ROOT / "full1p68m"
STAGE9_DIR = OUT_ROOT / "stage9_full"


def _eval_split_full(df: pd.DataFrame, score: np.ndarray, logit_cal: Optional[np.ndarray] = None) -> Dict[str, float]:
    el = df["is_eligible_assay"].to_numpy(dtype=bool)
    g = df.loc[el, "group_id"].to_numpy()
    y = df.loc[el, "pchembl_value"].to_numpy(dtype=np.float32)
    yb_el = df.loc[el, "binary_label"].to_numpy(dtype=np.int32)
    yb_all = df["binary_label"].to_numpy(dtype=np.int32)
    sc_el = score[el]

    m = compute_grouped_ranking_metrics(g, y, sc_el)
    gauc_all = float(roc_auc_score(yb_all, score))
    gauc_el = float(roc_auc_score(yb_el, sc_el))
    waucs = []
    for idx in pd.Series(g).groupby(g, sort=False).indices.values():
        ybg = yb_el[idx]
        if ybg.min() != ybg.max():
            waucs.append(float(roc_auc_score(ybg, sc_el[idx])))
    out = {
        "macro_spearman": round(float(m["macro_spearman"]), 4),
        "weighted_spearman": round(float(m["weighted_spearman"]), 4),
        "gap_pair_acc": round(float(m["gap_pair_accuracy"]), 4),
        "within_assay_auc": round(float(np.mean(waucs)), 4),
        "global_auc_all": round(gauc_all, 4),
        "global_auc_elig": round(gauc_el, 4),
    }
    if logit_cal is not None:
        p = np.clip(expit(logit_cal), 1e-6, 1.0 - 1e-6)
        out["cal_gAUC_all"] = round(float(roc_auc_score(yb_all, p)), 4)
        out["cal_LL_all"] = round(float(log_loss(yb_all, p)), 4)
        out["cal_Br_all"] = round(float(brier_score_loss(yb_all, p)), 4)
        # Also compute within-assay AUC of calibrated probabilities!
        p_el = p[el]
        cw = []
        for idx in pd.Series(g).groupby(g, sort=False).indices.values():
            ybg = yb_el[idx]
            if ybg.min() != ybg.max():
                cw.append(float(roc_auc_score(ybg, p_el[idx])))
        out["cal_wAUC"] = round(float(np.mean(cw)), 4)
    return out


def _compute_normal_scores(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    y = df["pchembl_value"].to_numpy(dtype=np.float32)
    g = df["group_id"].to_numpy()
    el = df["is_eligible_assay"].to_numpy(dtype=bool)
    y_ac = (y - pd.Series(y).groupby(g).transform("mean").to_numpy()).astype(np.float32)
    y_ns = np.zeros(len(df), dtype=np.float32)
    for idx in pd.Series(g[el]).groupby(g[el], sort=False).indices.values():
        loc = np.nonzero(el)[0][idx]
        if len(loc) >= 3:
            r = rankdata(y[loc])
            y_ns[loc] = ndtri(np.clip((r - 0.5) / len(loc), 1e-4, 1.0 - 1e-4)).astype(np.float32)
    return y_ac, y_ns


def _rank_ns_by_group(gids: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Within-assay Van der Waerden normal-score rank transform (robust outlier-free scale matching!)."""
    out = np.zeros(len(x), dtype=np.float32)
    for idx in pd.Series(np.arange(len(x), dtype=np.int64)).groupby(gids, sort=False).indices.values():
        m = len(idx)
        if m >= 2:
            r = rankdata(x[idx])
            out[idx] = ndtri(np.clip((r - 0.5) / m, 1e-3, 1.0 - 1e-3)).astype(np.float32)
    return out


def _make_target_disjoint_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = SEED) -> np.ndarray:
    pids = df["prot_index"].to_numpy(dtype=np.int64)
    p_cnts = pd.Series(pids).value_counts()
    rng = np.random.default_rng(seed + 77)
    order_p = sorted(p_cnts.index.tolist(), key=lambda p: (-int(p_cnts[p]), float(rng.random())))
    fold_loads = np.zeros(n_splits, dtype=np.int64)
    p_to_fold: Dict[int, int] = {}
    for p in order_p:
        fk = int(np.argmin(fold_loads))
        p_to_fold[int(p)] = fk
        fold_loads[fk] += int(p_cnts[p])
    return np.array([p_to_fold[int(p)] for p in pids], dtype=np.int32)


def _solve_bayesian_hodge_laplacian(
    gids: np.ndarray,
    s_prior: np.ndarray,
    unc_std: np.ndarray,
    qi: np.ndarray,
    qj: np.ndarray,
    edge_delta: np.ndarray,
    edge_wsim: np.ndarray,
    *,
    lam: float = 0.80,
    gamma: float = 1.0,
    delta_scale: float = 1.0,
    w_pow: float = 2.0,
) -> np.ndarray:
    n = len(gids)
    s_z = _z_by_group(gids, s_prior).astype(np.float64)
    out = s_z.copy()
    g_codes, _ = pd.factorize(gids, sort=False)
    e_g = g_codes[qi]

    ord_e = np.argsort(e_g, kind="stable")
    eg_s = e_g[ord_e]
    qi_s, qj_s = qi[ord_e], qj[ord_e]
    ed_s = edge_delta[ord_e].astype(np.float64) * delta_scale
    ew_s = np.power(np.clip(0.15 + edge_wsim[ord_e].astype(np.float64), 0.05, 1.3), w_pow)

    uniq_eg, starts, counts = np.unique(eg_s, return_index=True, return_counts=True)
    e_span = {int(g): (int(s), int(s + c)) for g, s, c in zip(uniq_eg, starts, counts)}
    rows_by_g = pd.Series(np.arange(n, dtype=np.int64)).groupby(g_codes, sort=False).indices
    for gc_id, r_ix in rows_by_g.items():
        m = len(r_ix)
        if m < 2 or int(gc_id) not in e_span:
            continue
        es, ee = e_span[int(gc_id)]
        if ee <= es:
            continue
        loc_map = {int(r): i for i, r in enumerate(r_ix)}
        li = np.array([loc_map[int(x)] for x in qi_s[es:ee]], dtype=np.int64)
        lj = np.array([loc_map[int(x)] for x in qj_s[es:ee]], dtype=np.int64)
        w, d = ew_s[es:ee], ed_s[es:ee]

        u = np.clip(unc_std[r_ix].astype(np.float64), 0.15, 2.0)
        tau = np.power(u * u + 0.10, -gamma)
        tau = tau / np.maximum(tau.mean(), 1e-6)

        deg = np.bincount(li, weights=w, minlength=m) + np.bincount(lj, weights=w, minlength=m)
        wn = w / max(float(deg.mean()), 1e-6)
        b_del = np.bincount(li, weights=wn * d, minlength=m) - np.bincount(lj, weights=wn * d, minlength=m)
        rhs = tau * s_z[r_ix] + lam * b_del

        if m <= 300:
            A = np.zeros((m, m), dtype=np.float64)
            np.add.at(A, (li, lj), -lam * wn)
            np.add.at(A, (lj, li), -lam * wn)
            deg_n = np.bincount(li, weights=wn, minlength=m) + np.bincount(lj, weights=wn, minlength=m)
            A[np.arange(m), np.arange(m)] += tau + lam * deg_n
            x = np.linalg.solve(A, rhs)
        else:
            deg_n = np.bincount(li, weights=wn, minlength=m) + np.bincount(lj, weights=wn, minlength=m)
            rows = np.concatenate([li, lj, np.arange(m)])
            cols = np.concatenate([lj, li, np.arange(m)])
            vals = np.concatenate([-lam * wn, -lam * wn, tau + lam * deg_n])
            x = sp.linalg.spsolve(sp.csc_matrix((vals, (rows, cols)), shape=(m, m)), rhs)
        out[r_ix] = x
    return out.astype(np.float32)


def _prepack_group_tensors(y: np.ndarray, g: np.ndarray, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_codes, _ = pd.factorize(g, sort=False)
    n_g = int(g_codes.max()) + 1
    counts = np.bincount(g_codes, minlength=n_g).astype(np.float32)
    yr_np = np.zeros(len(y), dtype=np.float32)
    valid_g = np.zeros(n_g, dtype=bool)
    for gc, ix in pd.Series(np.arange(len(y))).groupby(g_codes, sort=False).indices.items():
        if len(ix) >= 3 and (y[ix].max() - y[ix].min()) >= 0.5:
            valid_g[int(gc)] = True
            r = rankdata(y[ix]).astype(np.float32)
            rc = r - r.mean()
            yr_np[ix] = rc / max(float(np.linalg.norm(rc)), 1e-6)
    return (
        torch.from_numpy(g_codes.astype(np.int64)).to(device),
        torch.from_numpy(np.maximum(counts, 1.0)).to(device),
        torch.from_numpy(yr_np).to(device),
        torch.from_numpy(valid_g).to(device),
    )


def _vectorized_spearman_loss(
    sc: torch.Tensor, g_codes: torch.Tensor, g_counts: torch.Tensor, yr_norm: torch.Tensor, valid_g: torch.Tensor, weight_pow: float = 0.35,
) -> torch.Tensor:
    n_g = g_counts.size(0)
    sum_s = torch.zeros(n_g, device=sc.device, dtype=sc.dtype).scatter_add_(0, g_codes, sc)
    sc_c = sc - (sum_s / g_counts)[g_codes]
    var_s = torch.zeros(n_g, device=sc.device, dtype=sc.dtype).scatter_add_(0, g_codes, sc_c * sc_c)
    sc_u = sc_c / torch.sqrt(var_s + 1e-6)[g_codes]
    rho_g = torch.zeros(n_g, device=sc.device, dtype=sc.dtype).scatter_add_(0, g_codes, sc_u * yr_norm)
    w_g = torch.where(valid_g, torch.pow(g_counts, weight_pow), torch.zeros_like(g_counts))
    return -(rho_g * w_g).sum() / w_g.sum().clamp_min(1.0)


class ContextGatedAssayRouter(nn.Module):
    def __init__(self, n_streams: int, d_ctx: int):
        super().__init__()
        self.base_logits = nn.Parameter(torch.zeros(n_streams))
        self.ctx_gate = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 24), nn.GELU(), nn.Dropout(0.35), nn.Linear(24, n_streams))
        nn.init.zeros_(self.ctx_gate[-1].weight); nn.init.zeros_(self.ctx_gate[-1].bias)

    def forward(self, S_mat: torch.Tensor, C_ctx: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.base_logits.unsqueeze(0) + 0.40 * self.ctx_gate(C_ctx), dim=-1)
        return (S_mat * w).sum(dim=-1)


def _train_context_router(S_tr, C_tr, y_tr, g_tr, S_ev1, C_ev1, S_ev2, C_ev2, device, seed):
    torch.manual_seed(seed)
    S_t, C_t = torch.from_numpy(S_tr.astype(np.float32)).to(device), torch.from_numpy(C_tr.astype(np.float32)).to(device)
    gc_t, gcnt_t, yr_t, vg_t = _prepack_group_tensors(y_tr, g_tr, device)
    net = ContextGatedAssayRouter(S_tr.shape[1], C_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.18)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160)
    for _ in range(160):
        net.train()
        loss = _vectorized_spearman_loss(net(S_t, C_t), gc_t, gcnt_t, yr_t, vg_t, weight_pow=0.35)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        p1 = net(torch.from_numpy(S_ev1.astype(np.float32)).to(device), torch.from_numpy(C_ev1.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)
        p2 = net(torch.from_numpy(S_ev2.astype(np.float32)).to(device), torch.from_numpy(C_ev2.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)
    return p1, p2


class MetaResidualMLP(nn.Module):
    def __init__(self, d_in: int, hid: int = 96, dropout: float = 0.45):
        super().__init__()
        self.lin = nn.Linear(d_in, 1)
        self.net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Dropout(dropout),
            nn.Linear(d_in, hid), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hid, hid // 2), nn.GELU(), nn.Dropout(dropout * 0.7),
            nn.Linear(hid // 2, 1),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.lin(x) + self.res_scale * self.net(x)).squeeze(-1)


def _train_meta_mlp(X_tr, y_tr, yns_tr, g_tr, X_ev1, X_ev2, device, seed):
    torch.manual_seed(seed)
    X_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    yns_t = torch.from_numpy(yns_tr.astype(np.float32)).to(device)
    gc_t, gcnt_t, yr_t, vg_t = _prepack_group_tensors(y_tr, g_tr, device)
    net = MetaResidualMLP(X_tr.shape[1], hid=96, dropout=0.45).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=0.14)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180)
    for _ in range(180):
        net.train()
        sc = net(X_t)
        loss = 0.70 * _vectorized_spearman_loss(sc, gc_t, gcnt_t, yr_t, vg_t, weight_pow=0.35) + 0.30 * F.smooth_l1_loss(sc, yns_t)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        p1 = net(torch.from_numpy(X_ev1.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)
        p2 = net(torch.from_numpy(X_ev2.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)
    return p1, p2


class AssayGraphMetaSetTransformer(nn.Module):
    """Pillar 3 at the Meta Level! Operates over the ENTIRE assay candidate graph simultaneously:
      - Node inputs: clean pruned paradigm & top-stream predictions + cross-paradigm uncertainty + context
      - Edge inputs: exact 14-View + LM antisymmetric pairwise MMP edge deltas & multi-view chemical similarities!
      - 2 layers of Edge-Conditioned Message-Passing Set-Attention (O(E) sparse vectorized over all assays!)"""

    def __init__(self, d_node: int, d_edge: int, hid: int = 64, dropout: float = 0.40):
        super().__init__()
        self.base_lin = nn.Linear(d_node, 1)
        self.node_in = nn.Sequential(nn.LayerNorm(d_node), nn.Dropout(dropout), nn.Linear(d_node, hid), nn.GELU())
        self.edge_enc = nn.Sequential(nn.Linear(d_edge, hid), nn.LayerNorm(hid), nn.GELU())
        # Two sparse message-passing graph-attention layers across intra-assay candidate edges!
        self.q1, self.k1, self.v1 = nn.Linear(hid, hid, bias=False), nn.Linear(hid, hid, bias=False), nn.Linear(hid, hid, bias=False)
        self.eb1 = nn.Linear(hid, 1)
        self.em1 = nn.Linear(hid, hid)
        self.ff1 = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(dropout), nn.Linear(hid, hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, hid))

        self.q2, self.k2, self.v2 = nn.Linear(hid, hid, bias=False), nn.Linear(hid, hid, bias=False), nn.Linear(hid, hid, bias=False)
        self.eb2 = nn.Linear(hid, 1)
        self.em2 = nn.Linear(hid, hid)
        self.ff2 = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(dropout), nn.Linear(hid, hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, hid))

        self.head = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(dropout * 0.7), nn.Linear(hid, 1))
        self.graph_scale = nn.Parameter(torch.tensor(0.25))

    def _mp_layer(self, h: torch.Tensor, e_h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, q_fn, k_fn, v_fn, eb_fn, em_fn, ff_fn) -> torch.Tensor:
        if src.numel() == 0:
            return h + ff_fn(h)
        N, D = h.shape
        q, k, v = q_fn(h), k_fn(h), v_fn(h)
        att_logit = ((q[dst] * k[src]).sum(dim=-1) / (D ** 0.5)) + eb_fn(e_h).squeeze(-1)
        # Stabilized per-dst softmax via scatter max
        max_l = torch.full((N,), -1e9, device=h.device, dtype=att_logit.dtype)
        max_l.scatter_reduce_(0, dst, att_logit, reduce="amax", include_self=True)
        ex = torch.exp((att_logit - max_l[dst]).clamp(-20.0, 20.0))
        den = torch.zeros(N, device=h.device, dtype=ex.dtype).scatter_add_(0, dst, ex).clamp_min(1e-6)
        w = (ex / den[dst]).unsqueeze(-1)
        msg = v[src] + em_fn(e_h)
        agg = torch.zeros_like(h).scatter_add_(0, dst.unsqueeze(-1).expand_as(msg), w * msg)
        h2 = h + agg
        return h2 + ff_fn(h2)

    def forward(self, X_node: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, E_feat: torch.Tensor) -> torch.Tensor:
        base = self.base_lin(X_node).squeeze(-1)
        h = self.node_in(X_node)
        e_h = self.edge_enc(E_feat) if src.numel() > 0 else torch.zeros((0, h.size(1)), device=h.device, dtype=h.dtype)
        h = self._mp_layer(h, e_h, src, dst, self.q1, self.k1, self.v1, self.eb1, self.em1, self.ff1)
        h = self._mp_layer(h, e_h, src, dst, self.q2, self.k2, self.v2, self.eb2, self.em2, self.ff2)
        return base + self.graph_scale * self.head(h).squeeze(-1)


def _build_directed_edges_for_subset(
    n_total: int,
    mask: np.ndarray,
    qi: np.ndarray,
    qj: np.ndarray,
    e_sym: np.ndarray,   # symmetric edge features [E, Ds] (similarities)
    e_anti: np.ndarray,  # antisymmetric edge features [E, Da] (MMP deltas i - j)
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice undirected assay edges strictly inside `mask` and expand into directed (src->dst) edges with exact antisymmetry!"""
    loc_id = np.full(n_total, -1, dtype=np.int64)
    loc_id[mask] = np.arange(int(mask.sum()), dtype=np.int64)
    li, lj = loc_id[qi], loc_id[qj]
    ok = (li >= 0) & (lj >= 0)
    if not ok.any():
        return torch.zeros(0, dtype=torch.long, device=device), torch.zeros(0, dtype=torch.long, device=device), torch.zeros((0, e_sym.shape[1] + e_anti.shape[1]), dtype=torch.float32, device=device)
    li, lj = li[ok], lj[ok]
    es, ea = e_sym[ok].astype(np.float32), e_anti[ok].astype(np.float32)
    # Directed edges: (j -> i) carries delta (i - j) = +ea; (i -> j) carries delta (j - i) = -ea!
    src = np.concatenate([lj, li])
    dst = np.concatenate([li, lj])
    ef = np.concatenate([np.concatenate([es, ea], axis=1), np.concatenate([es, -ea], axis=1)], axis=0)
    return torch.from_numpy(src).to(device), torch.from_numpy(dst).to(device), torch.from_numpy(ef).to(device)


def _train_assay_graph_meta(
    X_tr, y_tr, yns_tr, g_tr, src_tr, dst_tr, ef_tr,
    X_ev, src_ev, dst_ev, ef_ev,
    X_te, src_te, dst_te, ef_te,
    device: torch.device, seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    X_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    yns_t = torch.from_numpy(yns_tr.astype(np.float32)).to(device)
    gc_t, gcnt_t, yr_t, vg_t = _prepack_group_tensors(y_tr, g_tr, device)

    net = AssayGraphMetaSetTransformer(X_tr.shape[1], ef_tr.shape[1], hid=64, dropout=0.40).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=0.15)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150)
    for _ in range(150):
        net.train()
        sc = net(X_t, src_tr, dst_tr, ef_tr)
        loss = 0.72 * _vectorized_spearman_loss(sc, gc_t, gcnt_t, yr_t, vg_t, weight_pow=0.35) + 0.28 * F.smooth_l1_loss(sc, yns_t)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        p_ev = net(torch.from_numpy(X_ev.astype(np.float32)).to(device), src_ev, dst_ev, ef_ev).cpu().numpy().astype(np.float32)
        p_te = net(torch.from_numpy(X_te.astype(np.float32)).to(device), src_te, dst_te, ef_te).cpu().numpy().astype(np.float32)
    return p_ev, p_te


def _train_binary_meta_mlp(X_tr: np.ndarray, yb_tr: np.ndarray, X_ev: np.ndarray, X_te: np.ndarray, device: torch.device, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    X_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    y_t = torch.from_numpy(yb_tr.astype(np.float32)).to(device)
    net = MetaResidualMLP(X_tr.shape[1], hid=64, dropout=0.40).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=0.12)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
    for _ in range(200):
        net.train()
        loss = F.binary_cross_entropy_with_logits(net(X_t), y_t)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        p_ev = net(torch.from_numpy(X_ev.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)
        p_te = net(torch.from_numpy(X_te.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)
    return p_ev, p_te


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    use_cuda = torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES", "") != ""
    device = torch.device("cuda:0" if use_cuda else "cpu")

    tr_df = pd.read_parquet(FULL_DIR / "train_full.parquet")
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet")
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet")
    mol_scaf_id = np.load(STAGE9_DIR / "mol_scaf_id.npy")

    sc_tr = set(mol_scaf_id[tr_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_va = set(mol_scaf_id[va_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    sc_te = set(mol_scaf_id[te_df["mol_index"].to_numpy(dtype=np.int64)].tolist())
    assert len(sc_tr & sc_va) == 0 and len(sc_tr & sc_te) == 0 and len(sc_va & sc_te) == 0, "SPLIT B SCAFFOLD LEAK!"
    print(f"[SUPER-STACKER v2 ZERO-LEAKAGE VERIFIED] 0 scaffold overlap across train({len(sc_tr):,}), val({len(sc_va):,}), test({len(sc_te):,}) | dev={device}\n", flush=True)

    va_el = va_df["is_eligible_assay"].to_numpy(dtype=bool)
    te_el = te_df["is_eligible_assay"].to_numpy(dtype=bool)
    g_va, y_va, yb_va = va_df["group_id"].to_numpy(), va_df["pchembl_value"].to_numpy(np.float32), va_df["binary_label"].to_numpy(np.int32)
    g_te, y_te, yb_te = te_df["group_id"].to_numpy(), te_df["pchembl_value"].to_numpy(np.float32), te_df["binary_label"].to_numpy(np.int32)
    y_va_ac, y_va_ns = _compute_normal_scores(va_df)

    # -----------------------------------------------------------------------
    # 1. Auto-discover ALL Stage 9 Ranking & Binary Streams (incl. Weapon 8, Weapon 9, Stage 9G!)
    # -----------------------------------------------------------------------
    rank_streams: List[Tuple[str, str, bool, np.ndarray, np.ndarray]] = []
    bin_streams: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
    seen_r, seen_b = set(), set()

    def _add_r(name: str, fam: str, pw: bool, va_a: np.ndarray, te_a: np.ndarray) -> None:
        if name not in seen_r and len(va_a) == len(va_df) and len(te_a) == len(te_df):
            seen_r.add(name)
            rank_streams.append((name, fam, pw, np.nan_to_num(va_a).astype(np.float32), np.nan_to_num(te_a).astype(np.float32)))

    def _add_b(name: str, fam: str, va_a: np.ndarray, te_a: np.ndarray) -> None:
        if name not in seen_b and len(va_a) == len(va_df) and len(te_a) == len(te_df):
            seen_b.add(name)
            bin_streams.append((name, fam, np.nan_to_num(va_a).astype(np.float32), np.nan_to_num(te_a).astype(np.float32)))

    gp_std_va, gp_std_te = np.ones(len(va_df), np.float32), np.ones(len(te_df), np.float32)
    lmgp_std_va, lmgp_std_te = np.ones(len(va_df), np.float32), np.ones(len(te_df), np.float32)
    gp14_std_va, gp14_std_te = np.ones(len(va_df), np.float32), np.ones(len(te_df), np.float32)

    # 1A. Stage 9A Exact Multi-Kernel GP
    p = STAGE9_DIR / "preds_stage9_gp_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("gp9_lap_raw", "gp9_lap_ac", "gp9_lap_ns", "gp9_rbf_raw", "gp9_rbf_ac", "gp9_rbf_ns",
                  "gp9_pharm_raw", "gp9_pharm_ac", "gp9_pharm_ns", "gp9_sharp_raw", "gp9_sharp_ac", "gp9_sharp_ns",
                  "gp9_hom_tc", "gp9_hom_ac", "gp9_hom_ns"):
            if f"val_{k}" in z: _add_r(k, "gp", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("gp9_lap_bin", "gp9_pharm_bin", "gp9_hom_bin", "gp9_lap_raw", "gp9_rbf_raw", "gp9_pharm_raw", "gp9_sharp_raw"):
            if f"val_{k}" in z: _add_b(k, "gp", z[f"val_{k}"], z[f"test_{k}"])
        if "val_gp9_std" in z: gp_std_va, gp_std_te = z["val_gp9_std"].astype(np.float32), z["test_gp9_std"].astype(np.float32)

    # 1B. Weapon 1: Target-FiLM & 2D-GINE DKL-GP
    p = STAGE9_DIR / "preds_stage9_dkl_gp_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("dkl_film_lap_raw", "dkl_film_lap_ac", "dkl_film_lap_ns", "dkl_film_rbf_raw", "dkl_film_rbf_ac",
                  "dkl_graph_raw", "dkl_graph_ac", "dkl_graph_ns", "dkl_hyb_raw", "dkl_hyb_ac", "dkl_hyb_ns",
                  "dkl_hyb2_raw", "dkl_hyb2_ac", "dkl_hom_tc", "dkl_hom_ac", "dkl_hom_ns"):
            if f"val_{k}" in z: _add_r(k, "dkl_gp", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("dkl_film_lap_bin", "dkl_hyb_bin", "dkl_hyb_raw", "dkl_hyb2_raw"):
            if f"val_{k}" in z: _add_b(k, "dkl_gp", z[f"val_{k}"], z[f"test_{k}"])

    # 1C. Weapon 3: Foundation-LM DKL-GP + SaProt-650M + PharmTwin GP + LM-Pairwise MMP!
    p = STAGE9_DIR / "preds_stage9_lm_dkl_pharmtwin_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("lmgp_molf_raw", "lmgp_molf_ac", "lmgp_molf_ns", "lmgp_self_raw", "lmgp_self_ac", "lmgp_self_ns",
                  "lmgp_both_raw", "lmgp_both_ac", "lmgp_both_ns",
                  "lmgp_grand_raw", "lmgp_grand_ac", "lmgp_grand_ns", "lmgp_grand2_raw", "lmgp_grand2_ac", "lmgp_grand2_ns",
                  "lmgp_saprot_tc", "lmgp_saprot_ac", "lmgp_saprot_ns",
                  "lmgp_pharm_tc", "lmgp_pharm_ac", "lmgp_pharm_ns",
                  "lmgp_joint_tc", "lmgp_joint_ac", "lmgp_joint_ns",
                  "diffgp_chem7_ac", "diffgp_chem7_ns", "diffgp_molf_ac", "diffgp_molf_ns",
                  "diffgp_self_ac", "diffgp_self_ns", "diffgp_grand_ac", "diffgp_grand_ns",
                  "diffgp_grand2_ac", "diffgp_grand2_ns", "diffgp_joint_ac", "diffgp_joint_ns"):
            if f"val_{k}" in z: _add_r(k, "lm_gp", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("lmgp_molf_bin", "lmgp_self_bin", "lmgp_grand_bin", "lmgp_saprot_bin", "lmgp_pharm_bin",
                  "lmgp_grand_raw", "lmgp_grand2_raw", "lmgp_molf_raw", "lmgp_both_raw"):
            if f"val_{k}" in z: _add_b(k, "lm_gp", z[f"val_{k}"], z[f"test_{k}"])
        for k in ("mmp_lm_ns", "mmp_lm_ns_sq", "mmp_lm_bin", "mmp_lm_reg"):
            if f"val_{k}" in z: _add_r(k, "mmp_gbdt", False, z[f"val_{k}"], z[f"test_{k}"])
        if "val_lmgp_grand_std" in z:
            lmgp_std_va, lmgp_std_te = z["val_lmgp_grand_std"].astype(np.float32), z["test_lmgp_grand_std"].astype(np.float32)

    # 1D. Weapon 7: Pure Pretrained 1.1B MoLFormer + Multi-Scale 11-View Diff-GP + Per-Target 10V MMP!
    p = STAGE9_DIR / "preds_stage9_weapon7_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("ptmf_gp_raw", "ptmf_diffgp_ac", "ptmf_diffgp_ns", "gp_11v_raw", "gp_11v2_raw",
                  "dkl_diffgp_film_ac", "dkl_diffgp_film_ns", "dkl_diffgp_hyb_ac", "dkl_diffgp_hyb_ns", "dkl_diffgp_hyb2_ns",
                  "diffgp_11v_tight_ac", "diffgp_11v_tight_ns", "diffgp_11v_med_ac", "diffgp_11v_med_ns",
                  "diffgp_11v_wide_ac", "diffgp_11v_wide_ns", "diffgp_pharm_ac", "diffgp_pharm_ns",
                  "diffgp_saprot_ac", "diffgp_saprot_ns"):
            if f"val_{k}" in z: _add_r(k, "lm_gp", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("ptmf_gp_bin", "ptmf_gp_raw", "gp_11v_bin", "gp_11v_raw", "gp_11v2_raw"):
            if f"val_{k}" in z: _add_b(k, "lm_gp", z[f"val_{k}"], z[f"test_{k}"])
        for k in ("mmp_10v_pt_ns", "mmp_10v_pt_reg", "mmp_10v_pt_bin"):
            if f"val_{k}" in z: _add_r(k, "mmp_gbdt", False, z[f"val_{k}"], z[f"test_{k}"])

    # 1E. Weapon 8: 14-View (Stage 9F + 3D Bioisostere + Tanimoto) Heteroscedastic W-Diff-GP & Multi-Task GP!
    p = STAGE9_DIR / "preds_stage9_weapon8_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("gp_9f_raw", "gp_14v_raw", "gp_14v2_raw", "gp_14v_pharm_raw", "gp_14v_saprot_raw",
                  "diffgp_9f_ac", "diffgp_9f_ns", "diffgp_pharm3d_ac", "diffgp_pharm3d_ns",
                  "diffgp_14v_tight_ac", "diffgp_14v_tight_ns", "diffgp_14v_med_ac", "diffgp_14v_med_ns",
                  "diffgp_14v_wide_ac", "diffgp_14v_wide_ns",
                  "wdiffgp_14v_tight_ac", "wdiffgp_14v_tight_ns", "wdiffgp_14v_med_ac", "wdiffgp_14v_med_ns", "wdiffgp_14v_cube_ac",
                  "wdiffgp_14v_pharm_tight_ac", "wdiffgp_14v_pharm_tight_ns", "wdiffgp_14v_pharm_med_ac",
                  "wdiffgp_14v_saprot_tight_ac", "wdiffgp_14v_saprot_tight_ns", "wdiffgp_14v_saprot_med_ac",
                  "wdiffgp_14v_joint_tight_ac", "wdiffgp_14v_joint_tight_ns"):
            if f"val_{k}" in z: _add_r(k, "lm_gp", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("gp_9f_raw", "gp_9f_bin", "gp_14v_raw", "gp_14v_bin", "gp_14v2_raw",
                  "gp_14v_pharm_raw", "gp_14v_pharm_bin", "gp_14v_saprot_raw", "gp_14v_saprot_bin"):
            if f"val_{k}" in z: _add_b(k, "lm_gp", z[f"val_{k}"], z[f"test_{k}"])
        if "val_gp14v_std" in z:
            gp14_std_va, gp14_std_te = z["val_gp14v_std"].astype(np.float32), z["test_gp14v_std"].astype(np.float32)

    # 2A. Stage 9B GBDT + Pairwise MMP
    p = STAGE9_DIR / "preds_stage9_gbdt_mmp_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("g9_glob_rnk", "g9_glob_ac", "g9_glob_ns", "g9_pt_reg", "g9_pt_ac", "g9_pt_ns", "g9_pt_rnk"):
            if f"val_{k}" in z: _add_r(k, "gbdt", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("g9_mmp_glob_bin", "g9_mmp_glob_reg", "g9_mmp_pt_bin", "g9_mmp_pt_reg"):
            if f"val_{k}" in z: _add_r(k, "mmp_gbdt", False, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("g9_glob_bin", "g9_pt_bin", "g9_pt_reg"):
            if f"val_{k}" in z: _add_b(k, "gbdt", z[f"val_{k}"], z[f"test_{k}"])

    # 2B. Weapon 2: Normal-Score + Close-Analog + 2D-GINE Pairwise MMP
    p = STAGE9_DIR / "preds_stage9_mmp_v2_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("mmp2_ns_reg", "mmp2_analog_bin", "mmp2_analog_reg", "mmp2_dkl_bin", "mmp2_dkl_reg"):
            if f"val_{k}" in z: _add_r(k, "mmp_gbdt", False, z[f"val_{k}"], z[f"test_{k}"])

    # 2B-2. Weapon 9: 14-View Anchor-Augmented Global 1.68M XGBoost + 4.8M-Pair 14-View Grand MMP!
    p = STAGE9_DIR / "preds_stage9_weapon9_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("g14_glob_ns", "g14_glob_ac", "g14_glob_rank", "g14_glob_bin"):
            if f"val_{k}" in z: _add_r(k, "gbdt", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("mmp_14v_ns", "mmp_14v_ns_sq", "mmp_14v_reg", "mmp_14v_bin", "mmp_14v_analog"):
            if f"val_{k}" in z: _add_r(k, "mmp_gbdt", False, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("g14_glob_bin",):
            if f"val_{k}" in z: _add_b(k, "gbdt", z[f"val_{k}"], z[f"test_{k}"])

    # 2C. Stage 9 CPU Weapons: Uncompressed 6,251-Bit, 8,043-Dim 10-View & 10,196-Dim 14-View+3D R-Group + ExtraTrees!
    p = STAGE9_DIR / "preds_stage9_cpu_rgroup_et_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("rgrp_glob_ac", "rgrp_glob_ns", "rgrp_pt_ac", "rgrp_pt_ns", "rgrp_pt_enet_ac", "rgrp_pt_enet_ns",
                  "lin_pt_raw", "et_pt_raw", "et_pt_ac", "et_pt_ns"):
            if f"val_{k}" in z: _add_r(k, "lin_et", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("lin_pt_bin", "lin_pt_raw", "et_pt_bin"):
            if f"val_{k}" in z: _add_b(k, "lin_et", z[f"val_{k}"], z[f"test_{k}"])

    p = STAGE9_DIR / "preds_stage9_cpu_10view_rgroup_et_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("rg10v_pt_raw", "rg10v_pt_ac", "rg10v_pt_ns", "rg10v_mt_ac", "rg10v_mt_ns",
                  "et10v_pt_raw", "et10v_pt_ac", "et10v_pt_ns"):
            if f"val_{k}" in z: _add_r(k, "lin_et", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("rg10v_pt_bin", "rg10v_pt_raw", "et10v_pt_bin", "et10v_pt_raw"):
            if f"val_{k}" in z: _add_b(k, "lin_et", z[f"val_{k}"], z[f"test_{k}"])

    p = STAGE9_DIR / "preds_stage9_cpu_14v_rgroup_et_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("rg14v_pt_raw", "rg14v_pt_ac", "rg14v_pt_ns", "rg14v_huber_ac", "rg14v_mt_ac", "rg14v_mt_ns",
                  "et14v_pt_raw", "et14v_pt_ac", "et14v_pt_ns"):
            if f"val_{k}" in z: _add_r(k, "lin_et", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("rg14v_pt_bin", "rg14v_pt_raw", "et14v_pt_bin", "et14v_pt_raw"):
            if f"val_{k}" in z: _add_b(k, "lin_et", z[f"val_{k}"], z[f"test_{k}"])

    # 2C-2. Stage 9 CPU Weapons 5 & 6: Exact RKHS Diff-SVR + Exact Nonlinear 14-View RKHS Pairwise Bradley-Terry & RankSVM!
    p = STAGE9_DIR / "preds_stage9_cpu_diffsvr_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("svr14v_raw", "diffsvr_14v_ac", "diffsvr_14v_ns", "diffsvr_14v_tight_ac", "diffsvr_mt_ac", "diffsvr_mt_ns"):
            if f"val_{k}" in z: _add_r(k, "diffsvr", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("svr14v_raw", "svc14v_bin"):
            if f"val_{k}" in z: _add_b(k, "diffsvr", z[f"val_{k}"], z[f"test_{k}"])

    p = STAGE9_DIR / "preds_stage9_cpu_rkhs_ranksvm_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("rkhs_bt_med", "rkhs_svm_med", "rkhs_bt_tight", "rkhs_svm_tight", "rkhs_bt_mt_tight", "rkhs_svm_mt_tight"):
            if f"val_{k}" in z: _add_r(k, "diffsvr", True, z[f"val_{k}"], z[f"test_{k}"])

    # 2D. Stage 9 CPU Weapon 3: Explicit 3D Bioisostere
    p = STAGE9_DIR / "preds_stage9_cpu_3d_bioisostere_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("gp3d_raw", "diffgp3d_ac", "diffgp3d_ns"):
            if f"val_{k}" in z: _add_r(k, "chem3d", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("mmp_3d_ns", "mmp_3d_reg", "mmp_3d_bin"):
            if f"val_{k}" in z: _add_r(k, "chem3d", False, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("gp3d_bin", "gp3d_raw"):
            if f"val_{k}" in z: _add_b(k, "chem3d", z[f"val_{k}"], z[f"test_{k}"])

    # 3. Weapon 4 & Weapon 10: Cross-Set Out-of-Scaffold Anchored Directional Delta-QSAR (10V & 14V+3D!) + Global Raw!
    p = STAGE9_DIR / "preds_stage9_adq_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("adq_gbdt_raw", "adq_gbdt_raw_own", "adq_gbdt_tc", "adq_gbdt_win", "adq_nn_pair"):
            if f"val_{k}" in z: _add_r(k, "adq", True, z[f"val_{k}"], z[f"test_{k}"])
        if "val_adq_nn_set" in z:
            _add_r("adq_nn_set", "adq", False, z["val_adq_nn_set"], z["test_adq_nn_set"])
        for k in ("adq_gbdt_act", "adq_gbdt_raw", "adq_gbdt_raw_own", "adq_nn_bin"):
            if f"val_{k}" in z: _add_b(k, "adq", z[f"val_{k}"], z[f"test_{k}"])

    p = STAGE9_DIR / "preds_stage9_weapon10_full.npz"
    if p.exists():
        z = np.load(p)
        for k in ("adq14_raw", "adq14_raw_own", "adq14_huber", "adq14_tc", "adq14_act"):
            if f"val_{k}" in z: _add_r(k, "adq", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("g14_glob_raw_mse", "g14_glob_raw_hub"):
            if f"val_{k}" in z: _add_r(k, "gbdt", True, z[f"val_{k}"], z[f"test_{k}"])
        for k in ("adq14_raw", "adq14_raw_own", "adq14_huber", "adq14_act", "g14_glob_raw_mse", "g14_glob_raw_hub"):
            if f"val_{k}" in z: _add_b(k, "adq", z[f"val_{k}"], z[f"test_{k}"])

    # 4. Full 1.68M 4-Pillar Neural Models (incl. Stage 9F & Unified Stage 9G!)
    for tag, fn in (
        ("9c_neural_mmp", "preds_stage9_9c_neural_mmp.npz"),
        ("9d_deep_mmp", "preds_stage9_9d_deep_mmp_fullbits.npz"),
        ("9e_selformer_mmp", "preds_stage9_9e_selformer_mmp.npz"),
        ("9f_molformer_mmp", "preds_stage9_9f_molformer_mmp.npz"),
        ("9g_omni14v_mmp", "preds_stage9_9g_omni14v_mmp.npz"),
        ("7a_molformer", "preds_7a_fixed.npz"),
    ):
        p = STAGE9_DIR / fn
        if not p.exists():
            continue
        z = np.load(p)
        if "val_s_set" in z: _add_r(f"{tag}_set", "neural", False, z["val_s_set"], z["test_s_set"])
        if "val_s_pair" in z: _add_r(f"{tag}_pair", "neural", True, z["val_s_pair"], z["test_s_pair"])
        if "val_s_mmp_set" in z: _add_r(f"{tag}_mset", "neural", False, z["val_s_mmp_set"], z["test_s_mmp_set"])
        if "val_s_mmp_edge" in z: _add_r(f"{tag}_medge", "neural", False, z["val_s_mmp_edge"], z["test_s_mmp_edge"])
        if "val_s_raw" in z:
            _add_r(f"{tag}_raw", "neural", True, z["val_s_raw"], z["test_s_raw"])
            _add_b(f"{tag}_raw", "neural", z["val_s_raw"], z["test_s_raw"])
        if "val_z_act" in z: _add_b(f"{tag}_bin", "neural", z["val_z_act"], z["test_z_act"])
        if "val_s_set" in z and tag in ("9f_molformer_mmp", "9g_omni14v_mmp", "9e_selformer_mmp"):
            _add_b(f"{tag}_set", "neural", z["val_s_set"], z["test_s_set"])

    n_st = len(rank_streams)
    names_all = [x[0] for x in rank_streams]
    fams_all = [x[1] for x in rank_streams]
    pw_all = [x[2] for x in rank_streams]
    print(f"Auto-discovered {n_st} ranking streams and {len(bin_streams)} binary streams across ALL Stage 9 families!\n", flush=True)

    va_z = np.stack([_z_by_group(g_va, x[3]) for x in rank_streams], axis=1)
    te_z = np.stack([_z_by_group(g_te, x[4]) for x in rank_streams], axis=1)
    va_r = np.stack([_rank_by_group(g_va, x[3]) for x in rank_streams], axis=1) * 3.464
    te_r = np.stack([_rank_by_group(g_te, x[4]) for x in rank_streams], axis=1) * 3.464

    # Zero-label context features (strictly known at inference!)
    tr_cnt = tr_df.groupby("prot_index").size()
    va_cnt = va_df["prot_index"].map(tr_cnt).fillna(0).to_numpy(np.float32)
    te_cnt = te_df["prot_index"].map(tr_cnt).fillna(0).to_numpy(np.float32)
    va_asize = pd.Series(g_va).groupby(g_va).transform("size").to_numpy(np.float32)
    te_asize = pd.Series(g_te).groupby(g_te).transform("size").to_numpy(np.float32)

    va_mt = np.load(STAGE9_DIR / "s9_va_sup_meta.npy")
    te_mt = np.load(STAGE9_DIR / "s9_te_sup_meta.npy")
    va_msim = np.clip(va_mt[:, 0, 0].astype(np.float32), 0.0, 1.0)
    te_msim = np.clip(te_mt[:, 0, 0].astype(np.float32), 0.0, 1.0)
    del va_mt, te_mt
    va_amsim = pd.Series(va_msim).groupby(g_va).transform("mean").to_numpy(np.float32)
    te_amsim = pd.Series(te_msim).groupby(g_te).transform("mean").to_numpy(np.float32)

    def _assay_scaf_ratio(df: pd.DataFrame, gids: np.ndarray) -> np.ndarray:
        sc = mol_scaf_id[df["mol_index"].to_numpy(np.int64)]
        return (pd.Series(sc).groupby(gids).transform("nunique").to_numpy(np.float32) / np.maximum(pd.Series(sc).groupby(gids).transform("size").to_numpy(np.float32), 1.0)).astype(np.float32)

    va_srat, te_srat = _assay_scaf_ratio(va_df, g_va), _assay_scaf_ratio(te_df, g_te)

    def _std_pair(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu, sd = float(a.mean()), max(float(a.std()), 1e-6)
        return np.clip((a - mu) / sd, -3.5, 3.5)[:, None].astype(np.float32), np.clip((b - mu) / sd, -3.5, 3.5)[:, None].astype(np.float32)

    dz_va, dz_te = _std_pair(np.round(np.log1p(va_cnt) * 2.0) / 2.0, np.round(np.log1p(te_cnt) * 2.0) / 2.0)
    uz_va, uz_te = _std_pair(gp_std_va, gp_std_te)
    ul_va, ul_te = _std_pair(lmgp_std_va, lmgp_std_te)
    u14_va, u14_te = _std_pair(gp14_std_va, gp14_std_te)
    ms_va, ms_te = _std_pair(va_msim, te_msim)
    ams_va, ams_te = _std_pair(va_amsim, te_amsim)
    sr_va, sr_te = _std_pair(va_srat, te_srat)
    az_va, az_te = _std_pair(np.log1p(va_asize), np.log1p(te_asize))

    # Strictly train_full-only Target Empirical Priors (ZERO leakage: 0 scaffold overlap!)
    va_p_ix = va_df["prot_index"].to_numpy(np.int64)
    te_p_ix = te_df["prot_index"].to_numpy(np.int64)
    pri_p = STAGE9_DIR / "prot_train_priors.npz"
    if pri_p.exists():
        pz = np.load(pri_p)
        pri_cols_va = [pz[k][va_p_ix].astype(np.float32) for k in ("p_mu_y", "p_mu_b", "p_sd_y", "twin_ph_y", "twin_ph_b", "twin_sp_y", "twin_sp_b")]
        pri_cols_te = [pz[k][te_p_ix].astype(np.float32) for k in ("p_mu_y", "p_mu_b", "p_sd_y", "twin_ph_y", "twin_ph_b", "twin_sp_y", "twin_sp_b")]
    else:
        # Compute directly from train_full if prot_train_priors.npz doesn't exist yet!
        n_prot = int(max(tr_df["prot_index"].max(), va_p_ix.max(), te_p_ix.max())) + 1
        tr_p_ix = tr_df["prot_index"].to_numpy(np.int64)
        tr_y_v, tr_b_v = tr_df["pchembl_value"].to_numpy(np.float64), tr_df["binary_label"].to_numpy(np.float64)
        pc = np.bincount(tr_p_ix, minlength=n_prot).astype(np.float64)
        pm_y = (np.bincount(tr_p_ix, weights=tr_y_v, minlength=n_prot) + 6.0 * tr_y_v.mean()) / (pc + 6.0)
        pm_b = (np.bincount(tr_p_ix, weights=tr_b_v, minlength=n_prot) + 6.0 * tr_b_v.mean()) / (pc + 6.0)
        pri_cols_va = [pm_y[va_p_ix].astype(np.float32), pm_b[va_p_ix].astype(np.float32)]
        pri_cols_te = [pm_y[te_p_ix].astype(np.float32), pm_b[te_p_ix].astype(np.float32)]

    pri_z_va_l, pri_z_te_l = [], []
    for a_, b_ in zip(pri_cols_va, pri_cols_te):
        za_, zb_ = _std_pair(a_, b_)
        pri_z_va_l.append(za_); pri_z_te_l.append(zb_)
    P_pri_va = np.concatenate(pri_z_va_l, axis=1)
    P_pri_te = np.concatenate(pri_z_te_l, axis=1)

    fam_groups = {
        "neural": [i for i, f in enumerate(fams_all) if f == "neural"],
        "gp_all": [i for i, f in enumerate(fams_all) if f in ("gp", "dkl_gp", "lm_gp")],
        "lm_gp": [i for i, f in enumerate(fams_all) if f == "lm_gp"],
        "adq": [i for i, f in enumerate(fams_all) if f == "adq"],
        "lin_et": [i for i, f in enumerate(fams_all) if f == "lin_et"],
        "chem3d": [i for i, f in enumerate(fams_all) if f == "chem3d"],
        "mmp_gbdt": [i for i, f in enumerate(fams_all) if f == "mmp_gbdt"],
        "gbdt": [i for i, f in enumerate(fams_all) if f == "gbdt"],
        "pw": [i for i, p_ in enumerate(pw_all) if p_],
    }

    paradigm_defs = {
        "P1_NEURAL": [i for i, n in enumerate(names_all) if fams_all[i] == "neural" or n.startswith("adq_nn")],
        "P2_GP_STD": [i for i, n in enumerate(names_all) if (fams_all[i] in ("gp", "dkl_gp", "lm_gp")) and ("diffgp" not in n) and ("hom" not in n) and ("saprot" not in n) and ("pharm" not in n) and ("joint" not in n)],
        "P3_DIFFGP_RKHS": [i for i, n in enumerate(names_all) if "diffgp" in n and ("pharm" not in n or "pharm3d" in n) and ("saprot" not in n) and ("joint" not in n) and ("3d_" not in n) and (n != "diffgp3d_ac") and (n != "diffgp3d_ns")],
        "P4_MULTITASK_BIO": [i for i, n in enumerate(names_all) if any(tok in n for tok in ("_hom_", "saprot", "pharm_ac", "pharm_ns", "pharm_tc", "pharm_tight", "pharm_med", "pharm_raw", "joint", "rg10v_mt"))],
        "P5_ADQ_ANCHORED": [i for i, n in enumerate(names_all) if fams_all[i] == "adq"],
        "P6_RGROUP_LIN_ET": [i for i, n in enumerate(names_all) if fams_all[i] == "lin_et"],
        "P7_CHEM3D": [i for i, n in enumerate(names_all) if fams_all[i] == "chem3d" or "pharm3d" in n],
        "P8_INTRA_MMP": [i for i, n in enumerate(names_all) if fams_all[i] == "mmp_gbdt"],
        "P9_GLOBAL_GBDT": [i for i, n in enumerate(names_all) if fams_all[i] == "gbdt"],
        "P10_DIFFSVR_L1": [i for i, n in enumerate(names_all) if fams_all[i] == "diffsvr"],
    }
    p_names_active = [k for k, v in paradigm_defs.items() if len(v) > 0]

    # Strictly TARGET-DISJOINT & ASSAY-DISJOINT 5-Fold CV inside val_full (3,969 assays)!
    folds = _make_target_disjoint_folds(va_df, n_splits=5, seed=SEED)
    print(f"[5-Fold TARGET-DISJOINT & ASSAY-DISJOINT CV inside VAL_FULL (3,969 assays)] {len(p_names_active)} orthogonal paradigms | Zero target-ID leakage!\n", flush=True)

    # Helper to build fold-pruned clean feature matrix strictly using fold-train correlations!
    def _select_clean_streams(tr_mask: np.ndarray) -> np.ndarray:
        corrs = np.array([float(np.corrcoef(va_z[tr_mask, j], y_va_ns[tr_mask])[0, 1]) for j in range(n_st)])
        corrs = np.nan_to_num(corrs, nan=-1.0)
        keep = set(np.nonzero(corrs >= 0.160)[0].tolist())
        # Guarantee every paradigm keeps at least its top-3 cleanest streams (e.g. 3D Bioisostere MMP!)
        for pk in p_names_active:
            ix = paradigm_defs[pk]
            top_p = sorted(ix, key=lambda j: -corrs[j])[: min(3, len(ix))]
            keep.update(top_p)
        return np.array(sorted(keep), dtype=np.int64)

    def _build_fold_rich(keep_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        extra_va_l, extra_te_l, fm_va, fm_te = [], [], [], []
        kset = set(keep_idx.tolist())
        for pk in p_names_active:
            ix = [j for j in paradigm_defs[pk] if j in kset]
            if not ix:
                continue
            mv = va_z[:, ix].mean(axis=1, keepdims=True)
            mt = te_z[:, ix].mean(axis=1, keepdims=True)
            sv = va_z[:, ix].std(axis=1, keepdims=True)
            st = te_z[:, ix].std(axis=1, keepdims=True)
            fm_va.append(mv); fm_te.append(mt)
            extra_va_l.extend([mv, sv, mv * dz_va, mv * u14_va, mv * ams_va, mv * sr_va, mv * az_va])
            extra_te_l.extend([mt, st, mt * dz_te, mt * u14_te, mt * ams_te, mt * sr_te, mt * az_te])
        fstd_va = np.concatenate(fm_va, axis=1).std(axis=1, keepdims=True)
        fstd_te = np.concatenate(fm_te, axis=1).std(axis=1, keepdims=True)
        C_va = np.concatenate([dz_va, uz_va, ul_va, u14_va, ms_va, ams_va, sr_va, az_va, fstd_va], axis=1).astype(np.float32)
        C_te = np.concatenate([dz_te, uz_te, ul_te, u14_te, ms_te, ams_te, sr_te, az_te, fstd_te], axis=1).astype(np.float32)
        Xva = np.concatenate([va_z[:, keep_idx], va_r[:, keep_idx]] + extra_va_l + [C_va], axis=1).astype(np.float32)
        Xte = np.concatenate([te_z[:, keep_idx], te_r[:, keep_idx]] + extra_te_l + [C_te], axis=1).astype(np.float32)
        return Xva, Xte, C_va, C_te

    # Pre-build per-fold pruned feature views once (fast & 100% leak-free!)
    fold_keep = [_select_clean_streams((folds != fk) & va_el) for fk in range(5)]
    print(f"[Within-Fold Weak-Stream Pruning] Kept {[len(k) for k in fold_keep]} / {n_st} clean streams across the 5 target-disjoint folds!\n", flush=True)

    # Initial Stage-1 Binary Meta-Classifier (used for intermediate reporting; upgraded to Binary Meta v2 with Grand-Ranker OOF at Step 5!)
    b_va_raw = np.stack([x[2] for x in bin_streams], axis=1)
    b_te_raw = np.stack([x[3] for x in bin_streams], axis=1)
    b_mu, b_sd = b_va_raw.mean(0, keepdims=True), np.maximum(b_va_raw.std(0, keepdims=True), 1e-6)
    b_va_z = np.clip((b_va_raw - b_mu) / b_sd, -6.0, 6.0).astype(np.float32)
    b_te_z = np.clip((b_te_raw - b_mu) / b_sd, -6.0, 6.0).astype(np.float32)

    def _fit_binary_meta_suite(extra_rank_va: Optional[np.ndarray] = None, extra_rank_te: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        oof_lr, te_lr = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
        oof_xg, te_xg = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
        oof_ml, te_ml = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
        for fk in range(5):
            tr_m, ev_m = folds != fk, folds == fk
            keep_b = [j for j in range(b_va_z.shape[1]) if roc_auc_score(yb_va[tr_m], b_va_z[tr_m, j]) >= 0.745]
            if len(keep_b) < 6:
                keep_b = [j for j in range(b_va_z.shape[1]) if roc_auc_score(yb_va[tr_m], b_va_z[tr_m, j]) >= 0.71]
            c_tr = [b_va_z[tr_m][:, keep_b], P_pri_va[tr_m], dz_va[tr_m], uz_va[tr_m], ul_va[tr_m], u14_va[tr_m], ms_va[tr_m]]
            c_ev = [b_va_z[ev_m][:, keep_b], P_pri_va[ev_m], dz_va[ev_m], uz_va[ev_m], ul_va[ev_m], u14_va[ev_m], ms_va[ev_m]]
            c_te = [b_te_z[:, keep_b], P_pri_te, dz_te, uz_te, ul_te, u14_te, ms_te]
            if extra_rank_va is not None and extra_rank_te is not None:
                c_tr.append(extra_rank_va[tr_m]); c_ev.append(extra_rank_va[ev_m]); c_te.append(extra_rank_te)
            Xb_tr = np.concatenate(c_tr, axis=1).astype(np.float32)
            Xb_ev = np.concatenate(c_ev, axis=1).astype(np.float32)
            Xb_te = np.concatenate(c_te, axis=1).astype(np.float32)

            lr = LogisticRegression(C=0.06, max_iter=500).fit(Xb_tr, yb_va[tr_m])
            oof_lr[ev_m] = lr.decision_function(Xb_ev); te_lr += lr.decision_function(Xb_te) / 5.0

            dtr = xgb.DMatrix(Xb_tr, label=yb_va[tr_m].astype(np.float32))
            dev = xgb.DMatrix(Xb_ev, label=yb_va[ev_m].astype(np.float32))
            bst = xgb.train(
                {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
                 "device": "cuda" if use_cuda else "cpu", "max_depth": 3, "learning_rate": 0.025,
                 "subsample": 0.75, "colsample_bytree": 0.60, "min_child_weight": 40, "reg_lambda": 40.0, "seed": SEED + 80 + fk},
                dtr, num_boost_round=650, evals=[(dev, "ev")], early_stopping_rounds=40, verbose_eval=False,
            )
            oof_xg[ev_m] = bst.predict(dev, output_margin=True)
            te_xg += bst.predict(xgb.DMatrix(Xb_te), output_margin=True) / 5.0

            p_m_ev, p_m_te = _train_binary_meta_mlp(Xb_tr, yb_va[tr_m], Xb_ev, Xb_te, device, seed=SEED + 90 + fk)
            oof_ml[ev_m] = p_m_ev; te_ml += p_m_te / 5.0
        return (0.35 * oof_lr + 0.40 * oof_xg + 0.25 * oof_ml).astype(np.float32), (0.35 * te_lr + 0.40 * te_xg + 0.25 * te_ml).astype(np.float32)

    va_bin_meta, te_bin_meta = _fit_binary_meta_suite()

    results_meta: Dict[str, Any] = {}
    meta_oof: Dict[str, np.ndarray] = {}
    meta_te: Dict[str, np.ndarray] = {}

    def _report(label: str, oof_v: np.ndarray, te_v: np.ndarray, save_for_blend: bool = True, bin_va: Optional[np.ndarray] = None, bin_te: Optional[np.ndarray] = None) -> None:
        bv = va_bin_meta if bin_va is None else bin_va
        bt = te_bin_meta if bin_te is None else bin_te
        ac, cc, bc = fit_monotonic_platt_calibrator(oof_v, bv, yb_va)
        cal_te = (ac * te_v + cc * bt + bc).astype(np.float32)
        mv = _eval_split_full(va_df, oof_v)
        mt = _eval_split_full(te_df, te_v, logit_cal=cal_te)
        results_meta[label] = {"val_oof_3969": mv, "test_full_3972": mt}
        if save_for_blend:
            meta_oof[label] = oof_v.astype(np.float32)
            meta_te[label] = te_v.astype(np.float32)
        print(
            f"  [{label:26s}] OOF-VAL(3969): rho={mv['macro_spearman']:.4f} w={mv['weighted_spearman']:.4f} | "
            f"UNTOUCHED TEST(3972): rho={mt['macro_spearman']:.4f} w_rho={mt['weighted_spearman']:.4f} gap={mt['gap_pair_acc']:.4f} "
            f"wAUC={mt['within_assay_auc']:.4f} | cal_gAUC={mt['cal_gAUC_all']:.4f} LL={mt['cal_LL_all']:.4f} Br={mt['cal_Br_all']:.4f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 2. Family-Only OOF Ablations
    # -----------------------------------------------------------------------
    print("=" * 126)
    print("FAMILY-BY-FAMILY 5-FOLD TARGET-DISJOINT OOF ABLATIONS (FIT ON VAL_FULL -> UNTOUCHED TEST_FULL 3,972 ASSAYS)")
    print("=" * 126)
    pw_oof, pw_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    for fam_lbl, fk in (
        ("FAM_NEURAL_ONLY", "neural"),
        ("FAM_GP_DKL_LM_ONLY", "gp_all"),
        ("FAM_LM_PHARMTWIN_GP_ONLY", "lm_gp"),
        ("FAM_ANCHORED_DELTA_ONLY", "adq"),
        ("FAM_RGROUP_LIN_ET_ONLY", "lin_et"),
        ("FAM_3D_BIOISOSTERE_ONLY", "chem3d"),
        ("FAM_GLOBAL_GBDT_ONLY", "gbdt"),
        ("FAM_GBDT_MMP_ONLY", "mmp_gbdt"),
        ("FAM_POINTWISE_ALL", "pw"),
    ):
        ix = fam_groups[fk]
        if not ix:
            continue
        Xf_va = np.concatenate([va_z[:, ix], va_r[:, ix]], axis=1)
        Xf_te = np.concatenate([te_z[:, ix], te_r[:, ix]], axis=1)
        best_f_sc, oof, pred_t = -1e9, np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
        for al_f in (3000.0, 12000.0, 28000.0):
            o_c, pt_c = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
            for fk_i in range(5):
                tr_m, ev_m = (folds != fk_i) & va_el, folds == fk_i
                rg = Ridge(alpha=al_f).fit(Xf_va[tr_m], y_va_ns[tr_m])
                o_c[ev_m] = rg.predict(Xf_va[ev_m]); pt_c += rg.predict(Xf_te) / 5.0
            mf = compute_grouped_ranking_metrics(g_va[va_el], y_va[va_el], o_c[va_el])
            sf = 0.5 * (mf["macro_spearman"] + mf["weighted_spearman"])
            if sf > best_f_sc:
                best_f_sc, oof, pred_t = sf, o_c, pt_c
        _report(fam_lbl, oof, pred_t, save_for_blend=False)
        if fk == "pw":
            pw_oof, pw_te = oof.copy(), pred_t.copy()

    # -----------------------------------------------------------------------
    # 3. Load Multi-Edge Pairwise Assay Graphs (14-View MMP Edges + LM MMP Edges!)
    # -----------------------------------------------------------------------
    edges_14_p = STAGE9_DIR / "mmp_14v_edges_val_test.npz"
    edges_lm_p = STAGE9_DIR / "mmp_lm_edges_val_test.npz"
    has_edges = edges_14_p.exists() or edges_lm_p.exists()
    if edges_14_p.exists():
        ez = np.load(edges_14_p)
        va_qi, va_qj, va_wsim = ez["va_qi"].astype(np.int64), ez["va_qj"].astype(np.int64), ez["va_w_sim"].astype(np.float32)
        te_qi, te_qj, te_wsim = ez["te_qi"].astype(np.int64), ez["te_qj"].astype(np.int64), ez["te_w_sim"].astype(np.float32)
        va_ed = (0.38 * ez["va_p_ns"].astype(np.float32) + 0.22 * ez["va_p_rg"].astype(np.float32) + 0.20 * (ez["va_p_bn"].astype(np.float32) / 1.5) + 0.20 * ez["va_p_an"].astype(np.float32))
        te_ed = (0.38 * ez["te_p_ns"].astype(np.float32) + 0.22 * ez["te_p_rg"].astype(np.float32) + 0.20 * (ez["te_p_bn"].astype(np.float32) / 1.5) + 0.20 * ez["te_p_an"].astype(np.float32))
        va_esym = np.stack([va_wsim, ez["va_s_9f"].astype(np.float32), ez["va_s_3d"].astype(np.float32), ez["va_s_gn"].astype(np.float32)], axis=1)
        te_esym = np.stack([te_wsim, ez["te_s_9f"].astype(np.float32), ez["te_s_3d"].astype(np.float32), ez["te_s_gn"].astype(np.float32)], axis=1)
        va_eanti = np.stack([ez["va_p_ns"].astype(np.float32), ez["va_p_rg"].astype(np.float32), ez["va_p_bn"].astype(np.float32) / 1.5, ez["va_p_an"].astype(np.float32)], axis=1)
        te_eanti = np.stack([ez["te_p_ns"].astype(np.float32), ez["te_p_rg"].astype(np.float32), ez["te_p_bn"].astype(np.float32) / 1.5, ez["te_p_an"].astype(np.float32)], axis=1)
        print(f"\n[Multi-Edge Graph] Loaded 14-View MMP Edges (VAL={len(va_qi):,}, TEST={len(te_qi):,})!", flush=True)
    elif edges_lm_p.exists():
        ez = np.load(edges_lm_p)
        va_qi, va_qj, va_wsim = ez["va_qi"].astype(np.int64), ez["va_qj"].astype(np.int64), ez["va_w_sim"].astype(np.float32)
        te_qi, te_qj, te_wsim = ez["te_qi"].astype(np.int64), ez["te_qj"].astype(np.int64), ez["te_w_sim"].astype(np.float32)
        va_ed = (0.50 * ez["va_p_ns"].astype(np.float32) + 0.25 * (ez["va_p_bn"].astype(np.float32) / 1.5) + 0.25 * ez["va_p_rg"].astype(np.float32))
        te_ed = (0.50 * ez["te_p_ns"].astype(np.float32) + 0.25 * (ez["te_p_bn"].astype(np.float32) / 1.5) + 0.25 * ez["te_p_rg"].astype(np.float32))
        va_esym = va_wsim[:, None]; te_esym = te_wsim[:, None]
        va_eanti = np.stack([ez["va_p_ns"].astype(np.float32), ez["va_p_rg"].astype(np.float32), ez["va_p_bn"].astype(np.float32) / 1.5], axis=1)
        te_eanti = np.stack([ez["te_p_ns"].astype(np.float32), ez["te_p_rg"].astype(np.float32), ez["te_p_bn"].astype(np.float32) / 1.5], axis=1)

    # -----------------------------------------------------------------------
    # 4. PRUNED ORTHOGONAL META-LEARNERS + ASSAY-GRAPH META SET-TRANSFORMER!
    # -----------------------------------------------------------------------
    print("\n" + "=" * 126)
    print("STAGE 9 SUPER-STACKER v2: PRUNED ORTHOGONAL META-LEARNERS + ASSAY-GRAPH SET-TRANSFORMER + BAYESIAN HODGE")
    print("=" * 126)

    # Pre-cache clean fold rich matrices
    fold_rich = [_build_fold_rich(fold_keep[fk]) for fk in range(5)]

    # M1: Pruned Normal-Score Ridge
    best_a1, best_s1, m1_oof, m1_te = 12000.0, -1e9, None, None
    for alpha in (6000.0, 12000.0, 24000.0, 40000.0):
        oof, pt = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
        for fk in range(5):
            tr_m, ev_m = (folds != fk) & va_el, folds == fk
            Xva, Xte, _, _ = fold_rich[fk]
            rg = Ridge(alpha=alpha).fit(Xva[tr_m], y_va_ns[tr_m])
            oof[ev_m] = rg.predict(Xva[ev_m]); pt += rg.predict(Xte) / 5.0
        mv = compute_grouped_ranking_metrics(g_va[va_el], y_va[va_el], oof[va_el])
        sc = 0.5 * (mv["macro_spearman"] + mv["weighted_spearman"])
        if sc > best_s1:
            best_s1, best_a1, m1_oof, m1_te = sc, alpha, oof, pt
    _report(f"M1_PRUNED_RIDGE_a{int(best_a1)}", m1_oof, m1_te)

    # M2: Target-Density-Stratified Shrinkage Ridge on Assay-Centered y_ac
    m2_oof, m2_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    for fk in range(5):
        tr_m, ev_m = (folds != fk) & va_el, folds == fk
        Xva, Xte, _, _ = fold_rich[fk]
        rg_g = Ridge(alpha=12000.0).fit(Xva[tr_m], y_va_ac[tr_m])
        res_tr = y_va_ac[tr_m] - rg_g.predict(Xva[tr_m])
        p_ev, p_te = rg_g.predict(Xva[ev_m]).astype(np.float32), rg_g.predict(Xte).astype(np.float32)
        for lo, hi, al_b in ((200.0, 1e9, 24000.0), (50.0, 200.0, 28000.0), (-1.0, 50.0, 32000.0)):
            bm_tr = (va_cnt[tr_m] >= lo) & (va_cnt[tr_m] < hi)
            if bm_tr.sum() < 200:
                continue
            rg_b = Ridge(alpha=al_b).fit(Xva[tr_m][bm_tr], res_tr[bm_tr])
            bm_ev, bm_te = (va_cnt[ev_m] >= lo) & (va_cnt[ev_m] < hi), (te_cnt >= lo) & (te_cnt < hi)
            if bm_ev.any(): p_ev[bm_ev] += 0.60 * rg_b.predict(Xva[ev_m][bm_ev])
            if bm_te.any(): p_te[bm_te] += 0.60 * rg_b.predict(Xte[bm_te])
        m2_oof[ev_m] = p_ev; m2_te += p_te / 5.0
    _report("M2_PRUNED_STRAT_RIDGE_AC", m2_oof, m2_te)

    # M3B: Pruned Per-Assay Context-Gated Softmax MoE Router
    m3b_oof, m3b_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    for fk in range(5):
        tr_m, ev_m = (folds != fk) & va_el, folds == fk
        k_ix = fold_keep[fk]
        _, _, Cva, Cte = fold_rich[fk]
        p_ev, p_te = _train_context_router(va_z[tr_m][:, k_ix], Cva[tr_m], y_va[tr_m], g_va[tr_m], va_z[ev_m][:, k_ix], Cva[ev_m], te_z[:, k_ix], Cte, device, seed=SEED + 35 + fk)
        m3b_oof[ev_m] = p_ev; m3b_te += p_te / 5.0
    _report("M3B_PRUNED_CTX_ROUTER", m3b_oof, m3b_te)

    # M4, M4B, M4C, M4D: Pruned XGBRanker + XGB-NScore + XGB-Huber-D4 + Sklearn HistGBT!
    m4_oof, m4_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    m4b_oof, m4b_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    m4c_oof, m4c_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    m4d_oof, m4d_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    for fk in range(5):
        tr_m, ev_m = (folds != fk) & va_el, folds == fk
        Xva, Xte, _, _ = fold_rich[fk]
        tr_ix, ev_ix = np.nonzero(tr_m)[0], np.nonzero(ev_m & va_el)[0]
        tr_ord = tr_ix[np.argsort(g_va[tr_ix], kind="mergesort")]
        ev_ord = ev_ix[np.argsort(g_va[ev_ix], kind="mergesort")]
        _, tr_gs = np.unique(g_va[tr_ord], return_counts=True)
        _, ev_gs = np.unique(g_va[ev_ord], return_counts=True)
        y_rel_tr = np.round(np.clip((y_va_ns[tr_ord] + 3.0) * 2.5, 0.0, 15.0)).astype(np.float32)
        y_rel_ev = np.round(np.clip((y_va_ns[ev_ord] + 3.0) * 2.5, 0.0, 15.0)).astype(np.float32)
        dtr = xgb.DMatrix(Xva[tr_ord], label=y_rel_tr); dtr.set_group(tr_gs)
        dev = xgb.DMatrix(Xva[ev_ord], label=y_rel_ev); dev.set_group(ev_gs)
        bst_r = xgb.train(
            {"objective": "rank:pairwise", "eval_metric": "ndcg@10", "tree_method": "hist", "device": "cuda" if use_cuda else "cpu",
             "max_depth": 3, "learning_rate": 0.024, "subsample": 0.75, "colsample_bytree": 0.45,
             "min_child_weight": 45, "reg_lambda": 140.0, "reg_alpha": 10.0, "seed": SEED + 40 + fk},
            dtr, num_boost_round=700, evals=[(dev, "ev")], early_stopping_rounds=45, verbose_eval=False,
        )
        m4_oof[ev_m] = bst_r.predict(xgb.DMatrix(Xva[ev_m])); m4_te += bst_r.predict(xgb.DMatrix(Xte)) / 5.0

        bst_n = xgb.train(
            {"objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "device": "cuda" if use_cuda else "cpu",
             "max_depth": 3, "learning_rate": 0.024, "subsample": 0.75, "colsample_bytree": 0.45,
             "min_child_weight": 45, "reg_lambda": 140.0, "reg_alpha": 10.0, "seed": SEED + 45 + fk},
            xgb.DMatrix(Xva[tr_m], label=y_va_ns[tr_m]), num_boost_round=700,
            evals=[(xgb.DMatrix(Xva[ev_m & va_el], label=y_va_ns[ev_m & va_el]), "ev")], early_stopping_rounds=45, verbose_eval=False,
        )
        m4b_oof[ev_m] = bst_n.predict(xgb.DMatrix(Xva[ev_m])); m4b_te += bst_n.predict(xgb.DMatrix(Xte)) / 5.0

        bst_h = xgb.train(
            {"objective": "reg:pseudohubererror", "eval_metric": "rmse", "tree_method": "hist", "device": "cuda" if use_cuda else "cpu",
             "max_depth": 4, "learning_rate": 0.020, "subsample": 0.72, "colsample_bytree": 0.35,
             "min_child_weight": 60, "reg_lambda": 200.0, "reg_alpha": 12.0, "seed": SEED + 49 + fk},
            xgb.DMatrix(Xva[tr_m], label=np.clip(y_va_ac[tr_m], -3.5, 3.5)), num_boost_round=750,
            evals=[(xgb.DMatrix(Xva[ev_m & va_el], label=np.clip(y_va_ac[ev_m & va_el], -3.5, 3.5)), "ev")], early_stopping_rounds=45, verbose_eval=False,
        )
        m4c_oof[ev_m] = bst_h.predict(xgb.DMatrix(Xva[ev_m])); m4c_te += bst_h.predict(xgb.DMatrix(Xte)) / 5.0

        # Orthogonal leaf-wise HistGradientBoostingRegressor!
        hgbt = HistGradientBoostingRegressor(
            loss="squared_error", max_iter=350, learning_rate=0.03, max_leaf_nodes=15,
            min_samples_leaf=80, l2_regularization=40.0, max_features=0.45, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=20, random_state=SEED + 55 + fk,
        ).fit(Xva[tr_m], y_va_ns[tr_m])
        m4d_oof[ev_m] = hgbt.predict(Xva[ev_m]).astype(np.float32); m4d_te += hgbt.predict(Xte).astype(np.float32) / 5.0

    _report("M4_PRUNED_XGB_RANKER", m4_oof, m4_te)
    _report("M4B_PRUNED_XGB_NSCORE", m4b_oof, m4b_te)
    _report("M4C_PRUNED_XGB_HUBER_D4", m4c_oof, m4c_te)
    _report("M4D_PRUNED_HISTGBT_LEAF", m4d_oof, m4d_te)

    # M5: Pruned Residual Bottleneck Meta-MLP
    m5_oof, m5_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    for fk in range(5):
        tr_m, ev_m = (folds != fk) & va_el, folds == fk
        Xva, Xte, _, _ = fold_rich[fk]
        p_ev, p_te = _train_meta_mlp(Xva[tr_m], y_va[tr_m], y_va_ns[tr_m], g_va[tr_m], Xva[ev_m], Xte, device, seed=SEED + 50 + fk)
        m5_oof[ev_m] = p_ev; m5_te += p_te / 5.0
    _report("M5_PRUNED_RESID_MLP", m5_oof, m5_te)

    # M6: Multi-Edge Bayesian Uncertainty-Weighted Hodge-Laplacian!
    unc_va = (gp_std_va + lmgp_std_va + gp14_std_va) / 3.0
    unc_te = (gp_std_te + lmgp_std_te + gp14_std_te) / 3.0
    if has_edges:
        best_hp, best_h_sc = (0.50, 0.8, 1.0), -1e9
        for lam_ in (0.35, 0.65, 1.10, 1.80):
            for gam_ in (0.0, 0.8, 1.6):
                for dsc_ in (0.8, 1.3):
                    cand = _solve_bayesian_hodge_laplacian(g_va, pw_oof, unc_va, va_qi, va_qj, va_ed, va_wsim, lam=lam_, gamma=gam_, delta_scale=dsc_)
                    mv = compute_grouped_ranking_metrics(g_va[va_el], y_va[va_el], cand[va_el])
                    sc = 0.5 * (mv["macro_spearman"] + mv["weighted_spearman"])
                    if sc > best_h_sc:
                        best_h_sc, best_hp = sc, (lam_, gam_, dsc_)
        m6_oof = _solve_bayesian_hodge_laplacian(g_va, pw_oof, unc_va, va_qi, va_qj, va_ed, va_wsim, lam=best_hp[0], gamma=best_hp[1], delta_scale=best_hp[2])
        m6_te = _solve_bayesian_hodge_laplacian(g_te, pw_te, unc_te, te_qi, te_qj, te_ed, te_wsim, lam=best_hp[0], gamma=best_hp[1], delta_scale=best_hp[2])
        _report(f"M6_BAYES_HODGE_l{best_hp[0]}_g{best_hp[1]}", m6_oof, m6_te)

    # -----------------------------------------------------------------------
    # 4B. TWO-STAGE HIERARCHICAL 9-PARADIGM META-STACKERS + ASSAY-GRAPH META SET-TRANSFORMER!
    # -----------------------------------------------------------------------
    print("\n" + "-" * 126)
    print("TWO-STAGE HIERARCHICAL 9-PARADIGM META-STACKERS + ASSAY-GRAPH META SET-TRANSFORMER (PILLAR 3 AT META LEVEL!)")
    print("-" * 126)
    h1_oof, h1_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    h2_oof, h2_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    h3_oof, h3_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    h4_oof, h4_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)
    h5_oof, h5_te = np.zeros(len(va_df), np.float32), np.zeros(len(te_df), np.float32)

    if has_edges:
        src_te_g, dst_te_g, ef_te_g = _build_directed_edges_for_subset(len(te_df), np.ones(len(te_df), dtype=bool), te_qi, te_qj, te_esym, te_eanti, device)

    for fk in range(5):
        tr_m, ev_m = (folds != fk) & va_el, folds == fk
        inner_f = folds[tr_m]
        p_tr_list, p_ev_list, p_te_list = [], [], []
        for pk in p_names_active:
            ix = paradigm_defs[pk]
            X_p_va = np.concatenate([va_z[:, ix], va_r[:, ix]], axis=1)
            X_p_te = np.concatenate([te_z[:, ix], te_r[:, ix]], axis=1)
            al_p = max(1500.0, 220.0 * len(ix))
            o_in = np.zeros(int(tr_m.sum()), dtype=np.float32)
            for inf in np.unique(inner_f):
                im_tr, im_ev = inner_f != inf, inner_f == inf
                o_in[im_ev] = Ridge(alpha=al_p).fit(X_p_va[tr_m][im_tr], y_va_ns[tr_m][im_tr]).predict(X_p_va[tr_m][im_ev])
            rg_full = Ridge(alpha=al_p).fit(X_p_va[tr_m], y_va_ns[tr_m])
            p_tr_list.append(_z_by_group(g_va[tr_m], o_in)[:, None])
            p_ev_list.append(_z_by_group(g_va[ev_m], rg_full.predict(X_p_va[ev_m]).astype(np.float32))[:, None])
            p_te_list.append(_z_by_group(g_te, rg_full.predict(X_p_te).astype(np.float32))[:, None])

        P_tr, P_ev, P_te = np.concatenate(p_tr_list, axis=1), np.concatenate(p_ev_list, axis=1), np.concatenate(p_te_list, axis=1)
        corrs = np.nan_to_num(np.array([float(np.corrcoef(va_z[tr_m, j], y_va_ns[tr_m])[0, 1]) for j in range(n_st)]), nan=-1.0)
        top36 = np.argsort(-corrs)[: min(36, n_st)]
        _, _, Cva, Cte = fold_rich[fk]

        def _build_xh(P_m, Z_m, R_m, C_m, d_m, u_m, a_m, s_m, az_m):
            inter = []
            for j in range(P_m.shape[1]):
                col = P_m[:, j : j + 1]
                inter.extend([col * d_m, col * u_m, col * a_m, col * s_m, col * az_m])
            p_std = P_m.std(axis=1, keepdims=True)
            return np.concatenate([P_m, Z_m[:, top36], R_m[:, top36] * 0.5] + inter + [p_std, C_m], axis=1).astype(np.float32)

        Xh_tr = _build_xh(P_tr, va_z[tr_m], va_r[tr_m], Cva[tr_m], dz_va[tr_m], u14_va[tr_m], ams_va[tr_m], sr_va[tr_m], az_va[tr_m])
        Xh_ev = _build_xh(P_ev, va_z[ev_m], va_r[ev_m], Cva[ev_m], dz_va[ev_m], u14_va[ev_m], ams_va[ev_m], sr_va[ev_m], az_va[ev_m])
        Xh_te = _build_xh(P_te, te_z, te_r, Cte, dz_te, u14_te, ams_te, sr_te, az_te)

        rg_h = Ridge(alpha=6000.0).fit(Xh_tr, y_va_ns[tr_m])
        h1_oof[ev_m] = rg_h.predict(Xh_ev); h1_te += rg_h.predict(Xh_te) / 5.0

        ev_el_loc = va_el[ev_m]
        bst_h2 = xgb.train(
            {"objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist", "device": "cuda" if use_cuda else "cpu",
             "max_depth": 3, "learning_rate": 0.022, "subsample": 0.75, "colsample_bytree": 0.55,
             "min_child_weight": 45, "reg_lambda": 140.0, "reg_alpha": 8.0, "seed": SEED + 61 + fk},
            xgb.DMatrix(Xh_tr, label=y_va_ns[tr_m]), num_boost_round=650,
            evals=[(xgb.DMatrix(Xh_ev[ev_el_loc], label=y_va_ns[ev_m][ev_el_loc]), "ev")], early_stopping_rounds=45, verbose_eval=False,
        )
        h2_oof[ev_m] = bst_h2.predict(xgb.DMatrix(Xh_ev)); h2_te += bst_h2.predict(xgb.DMatrix(Xh_te)) / 5.0

        bst_h3 = xgb.train(
            {"objective": "reg:pseudohubererror", "eval_metric": "rmse", "tree_method": "hist", "device": "cuda" if use_cuda else "cpu",
             "max_depth": 4, "learning_rate": 0.020, "subsample": 0.72, "colsample_bytree": 0.50,
             "min_child_weight": 55, "reg_lambda": 180.0, "reg_alpha": 10.0, "seed": SEED + 67 + fk},
            xgb.DMatrix(Xh_tr, label=np.clip(y_va_ac[tr_m], -3.5, 3.5)), num_boost_round=700,
            evals=[(xgb.DMatrix(Xh_ev[ev_el_loc], label=np.clip(y_va_ac[ev_m][ev_el_loc], -3.5, 3.5)), "ev")], early_stopping_rounds=45, verbose_eval=False,
        )
        h3_oof[ev_m] = bst_h3.predict(xgb.DMatrix(Xh_ev)); h3_te += bst_h3.predict(xgb.DMatrix(Xh_te)) / 5.0

        p4_ev, p4_te = _train_meta_mlp(Xh_tr, y_va[tr_m], y_va_ns[tr_m], g_va[tr_m], Xh_ev, Xh_te, device, seed=SEED + 73 + fk)
        h4_oof[ev_m] = p4_ev; h4_te += p4_te / 5.0

        # H5: ASSAY-GRAPH META SET-TRANSFORMER (Pillar 3 at the Meta Level with 14-View MMP Edges!)
        if has_edges:
            src_tr_g, dst_tr_g, ef_tr_g = _build_directed_edges_for_subset(len(va_df), tr_m, va_qi, va_qj, va_esym, va_eanti, device)
            src_ev_g, dst_ev_g, ef_ev_g = _build_directed_edges_for_subset(len(va_df), ev_m, va_qi, va_qj, va_esym, va_eanti, device)
            p5_ev, p5_te = _train_assay_graph_meta(
                Xh_tr, y_va[tr_m], y_va_ns[tr_m], g_va[tr_m], src_tr_g, dst_tr_g, ef_tr_g,
                Xh_ev, src_ev_g, dst_ev_g, ef_ev_g,
                Xh_te, src_te_g, dst_te_g, ef_te_g,
                device, seed=SEED + 83 + fk,
            )
            h5_oof[ev_m] = p5_ev; h5_te += p5_te / 5.0

    _report("H1_HIER9_RIDGE_NS", h1_oof, h1_te)
    _report("H2_HIER9_XGB_NSCORE", h2_oof, h2_te)
    _report("H3_HIER9_XGB_HUBER_D4", h3_oof, h3_te)
    _report("H4_HIER9_RESID_MLP", h4_oof, h4_te)
    if has_edges:
        _report("H5_ASSAY_GRAPH_SET_TRANS", h5_oof, h5_te)

    # -----------------------------------------------------------------------
    # 5. PRUNED SCALE-NORMALIZED GRAND CONSENSUS (WITH NESTED 5-FOLD OOF VERIFICATION!)
    # -----------------------------------------------------------------------
    # Filter candidate meta-learners strictly by OOF-VAL score (drop any weak model > 0.014 below best OOF!)
    oof_scores = {}
    for k, v in meta_oof.items():
        mv = compute_grouped_ranking_metrics(g_va[va_el], y_va[va_el], v[va_el])
        oof_scores[k] = 0.5 * (mv["macro_spearman"] + mv["weighted_spearman"])
    best_m_sc = max(oof_scores.values())
    m_keys = [k for k in meta_oof if oof_scores[k] >= best_m_sc - 0.014]
    print(f"\n[Grand Consensus Filter] Keeping {len(m_keys)}/{len(meta_oof)} top meta-learners (OOF >= {best_m_sc - 0.014:.4f}): {m_keys}", flush=True)

    # Scale-normalize EVERY meta-learner via 0.65*WithinAssayZ + 0.35*RankNormalScore (prevents variance-dominated overweighting!)
    def _norm_meta(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
        return (0.65 * _z_by_group(gids, arr) + 0.35 * _rank_ns_by_group(gids, arr)).astype(np.float32)

    Z_oof = np.stack([_norm_meta(g_va, meta_oof[k]) for k in m_keys], axis=1)
    Z_te = np.stack([_norm_meta(g_te, meta_te[k]) for k in m_keys], axis=1)

    def _fit_simplex(Z_m: np.ndarray, g_m: np.ndarray, y_m: np.ndarray, seed: int = SEED + 707, l2_reg: float = 0.004) -> np.ndarray:
        rng_g = np.random.default_rng(seed)
        K_m = Z_m.shape[1]
        cand_ws = [np.ones(K_m, dtype=np.float64) / K_m]
        for i in range(K_m):
            e_i = np.zeros(K_m, dtype=np.float64); e_i[i] = 1.0
            cand_ws.append(e_i)
        for alpha_d in (0.4, 1.2, 3.0):
            for _ in range(70):
                cand_ws.append(rng_g.dirichlet(np.full(K_m, alpha_d)))

        def _ev(w: np.ndarray) -> float:
            m = compute_grouped_ranking_metrics(g_m, y_m, Z_m @ w)
            return 0.5 * (m["macro_spearman"] + m["weighted_spearman"]) - l2_reg * float((w * w).sum())

        best_s, w_b = -1e9, cand_ws[0]
        for wc in cand_ws:
            sc = _ev(wc)
            if sc > best_s:
                best_s, w_b = sc, wc.copy()
        for step in (0.10, 0.04, 0.015):
            imp = True
            while imp:
                imp = False
                for j in range(K_m):
                    for sgn in (1.0, -1.0):
                        wc = w_b.copy(); wc[j] = max(0.0, wc[j] + sgn * step)
                        if wc.sum() <= 1e-6: continue
                        wc /= wc.sum()
                        sc = _ev(wc)
                        if sc > best_s + 1e-5:
                            best_s, w_b, imp = sc, wc, True
        return w_b

    # Nested 5-Fold Target-Disjoint OOF Grand Consensus (100% honest OOF for both verification AND Binary Meta v2!)
    grand_nested_oof = np.zeros(len(va_df), dtype=np.float32)
    w_folds = []
    for fk in range(5):
        tr_m, ev_m = (folds != fk) & va_el, folds == fk
        wf = _fit_simplex(Z_oof[tr_m], g_va[tr_m], y_va[tr_m], seed=SEED + 710 + fk, l2_reg=0.004)
        w_folds.append(wf)
        grand_nested_oof[ev_m] = (Z_oof[ev_m] @ wf).astype(np.float32)
    w_grand = np.mean(w_folds, axis=0)
    w_grand /= w_grand.sum()
    grand_te = (Z_te @ w_grand).astype(np.float32)
    w_dict = {m_keys[i]: round(float(w_grand[i]), 3) for i in range(len(m_keys))}

    # -----------------------------------------------------------------------
    # 5B. SUPERCHARGED CALIBRATED BINARY META-CLASSIFIER v2 (Target Priors + All Streams + Nested-OOF Grand-Ranker!)
    # -----------------------------------------------------------------------
    rank_feat_va = np.stack([_z_by_group(g_va, grand_nested_oof), _rank_ns_by_group(g_va, grand_nested_oof)], axis=1).astype(np.float32)
    rank_feat_te = np.stack([_z_by_group(g_te, grand_te), _rank_ns_by_group(g_te, grand_te)], axis=1).astype(np.float32)
    va_bin_v2, te_bin_v2 = _fit_binary_meta_suite(extra_rank_va=rank_feat_va, extra_rank_te=rank_feat_te)

    print("\n" + "=" * 126)
    _report("M7_GRAND_CONSENSUS_V2", grand_nested_oof, grand_te, save_for_blend=False, bin_va=va_bin_v2, bin_te=te_bin_v2)
    print(f"      Nested-OOF Averaged Consensus Weights: {w_dict}", flush=True)

    # Optional final Multi-Edge Bayesian Hodge-Laplacian polish on top of M7_GRAND_CONSENSUS_V2
    final_oof, final_te, final_name = grand_nested_oof, grand_te, "M7_GRAND_CONSENSUS_V2"
    if has_edges:
        best_p, best_ps = (0.0, 0.0), -1e9
        for lam_p in (0.0, 0.10, 0.22, 0.40):
            for gam_p in (0.0, 1.0):
                cand = grand_nested_oof if lam_p == 0.0 else _solve_bayesian_hodge_laplacian(g_va, grand_nested_oof, unc_va, va_qi, va_qj, va_ed, va_wsim, lam=lam_p, gamma=gam_p, delta_scale=0.8)
                mv = compute_grouped_ranking_metrics(g_va[va_el], y_va[va_el], cand[va_el])
                sc = 0.5 * (mv["macro_spearman"] + mv["weighted_spearman"])
                if sc > best_ps:
                    best_ps, best_p = sc, (lam_p, gam_p)
        if best_p[0] > 0.0:
            m8_oof = _solve_bayesian_hodge_laplacian(g_va, grand_nested_oof, unc_va, va_qi, va_qj, va_ed, va_wsim, lam=best_p[0], gamma=best_p[1], delta_scale=0.8)
            m8_te = _solve_bayesian_hodge_laplacian(g_te, grand_te, unc_te, te_qi, te_qj, te_ed, te_wsim, lam=best_p[0], gamma=best_p[1], delta_scale=0.8)
            _report(f"M8_GRAND_PLUS_HODGE_l{best_p[0]}", m8_oof, m8_te, save_for_blend=False, bin_va=va_bin_v2, bin_te=te_bin_v2)
            final_oof, final_te, final_name = m8_oof, m8_te, f"M8_GRAND_PLUS_HODGE_l{best_p[0]}"

    mt_bin_v2 = _eval_split_full(te_df, te_bin_v2, logit_cal=te_bin_v2)
    mv_bin_v2 = _eval_split_full(va_df, va_bin_v2, logit_cal=va_bin_v2)
    results_meta["S9_BINARY_META_V2"] = {"val_oof_3969": mv_bin_v2, "test_full_3972": mt_bin_v2}
    print(
        f"  [{'S9_BINARY_META_V2':26s}] OOF-VAL: gAUC={mv_bin_v2['cal_gAUC_all']:.4f} wAUC={mv_bin_v2['cal_wAUC']:.4f} LL={mv_bin_v2['cal_LL_all']:.4f} | "
        f"UNTOUCHED TEST(3972): gAUC={mt_bin_v2['cal_gAUC_all']:.4f} wAUC={mt_bin_v2['cal_wAUC']:.4f} LL={mt_bin_v2['cal_LL_all']:.4f} Br={mt_bin_v2['cal_Br_all']:.4f} rho={mt_bin_v2['macro_spearman']:.4f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 6. Stratifications on UNTOUCHED TEST_FULL (3,972 assays) & VAL_SUB_1084!
    # -----------------------------------------------------------------------
    strat_report: Dict[str, Any] = {}
    print(f"\n  [UNTOUCHED TEST_FULL Stratification ({final_name})]")
    for tag, mask in (
        ("dense_200+", te_cnt >= 200),
        ("med_50_199", (te_cnt >= 50) & (te_cnt < 200)),
        ("sparse_<50", te_cnt < 50),
        ("assay_3_9", te_asize < 10),
        ("assay_10_29", (te_asize >= 10) & (te_asize < 30)),
        ("assay_30+", te_asize >= 30),
    ):
        sel = te_el & mask
        if sel.sum() < 20:
            continue
        ms = _eval_split_full(te_df[sel].reset_index(drop=True), final_te[sel])
        n_a = int(te_df.loc[sel, "group_id"].nunique())
        strat_report[tag] = {"n_assays": n_a, **ms}
        print(f"    {tag:14s} ({n_a:4d} assays): rho={ms['macro_spearman']:.4f} w_rho={ms['weighted_spearman']:.4f} gap={ms['gap_pair_acc']:.4f} wAUC={ms['within_assay_auc']:.4f}", flush=True)

    sub_p = OUT_ROOT / "stage8" / "val_sub_1084.parquet"
    if sub_p.exists():
        sub_g = set(pd.read_parquet(sub_p)["group_id"].unique().tolist())
        sm_va = va_df["group_id"].isin(sub_g).to_numpy()
        if sm_va.sum() > 100:
            ms_sub = _eval_split_full(va_df[sm_va].reset_index(drop=True), final_oof[sm_va])
            strat_report["val_sub_1084_oof"] = ms_sub
            print(f"    {'val_sub_1084':14s} ({len(sub_g):4d} assays): OOF rho={ms_sub['macro_spearman']:.4f} w_rho={ms_sub['weighted_spearman']:.4f} gap={ms_sub['gap_pair_acc']:.4f} wAUC={ms_sub['within_assay_auc']:.4f}", flush=True)

    # Individual stream table
    indiv_report = {}
    for name, fam, pw, va_a, te_a in rank_streams:
        indiv_report[name] = {"family": fam, "pointwise": pw, "val_full": _eval_split_full(va_df, va_a), "test_full": _eval_split_full(te_df, te_a)}

    ac_f, cc_f, bc_f = fit_monotonic_platt_calibrator(final_oof, va_bin_v2, yb_va)
    final_cal_va = (ac_f * final_oof + cc_f * va_bin_v2 + bc_f).astype(np.float32)
    final_cal_te = (ac_f * final_te + cc_f * te_bin_v2 + bc_f).astype(np.float32)

    np.savez_compressed(
        STAGE9_DIR / "preds_stage9_super_stacker_final.npz",
        val_final=final_oof, test_final=final_te,
        val_final_cal_logit=final_cal_va, test_final_cal_logit=final_cal_te,
        val_bin_meta=va_bin_v2, test_bin_meta=te_bin_v2,
        val_pointwise=pw_oof, test_pointwise=pw_te,
    )
    write_json(
        STAGE9_DIR / "stage9_super_stacker_report.json",
        {
            "n_rank_streams": n_st, "n_bin_streams": len(bin_streams),
            "final_model": final_name, "grand_weights": w_dict,
            "meta_results": results_meta, "stratification": strat_report,
            "individual": indiv_report, "seconds": round(time.time() - t0, 1),
        },
    )
    print(f"\n[STAGE 9 SUPER-STACKER v2 COMPLETE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
