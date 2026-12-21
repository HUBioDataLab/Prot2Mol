"""Breakthrough Ceiling Probe #2:
  1) Exact `7a_fixed` + `ENS_2D_XGB` blend across ALL 1,084 Split B val assays (`val_sub_1084`)
  2) Zero-Leakage 3D Co-Folding Physics Ceiling (`Boltz-2` `boltz2_aff.ckpt`) on 12 strictly
     post-ChEMBL34 (`min molecule_chembl_id > 5,300,000`, 2024-2025!) Split B val assays!

Compares head-to-head on the EXACT same zero-leakage Split B val assays:
  - Molecular Weight (zero ML)
  - M012 ep6 (1D ESM2-35M + SELFormer)
  - 7a_fixed (1D ESM2-150M + Exact Arc-Cosine MoLFormer-XL + Pocket Aux)
  - ENS_2D_XGB (2D RDKit-210 + FCFP4 + ECFP4 + AP + TT + MACCS Per-Target+Global GBDT)
  - Boltz-2 (3D Co-Folding + PairFormer Affinity Module, zero training leakage!)
  - Multi-Modal Ensembles (Sequence + 2D Chemistry + 3D Co-Folding)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from common import (
    DATA_DIR,
    OUT_ROOT,
    SEED,
    assert_gpu_free,
    compute_grouped_ranking_metrics,
    per_group_spearman_series,
    setup_offline_env,
    write_json,
)
from stage_model import PocketTokenConfig
from stage6_full1p68m import FULL_DIR, FlatMolFormerTokenizer, FullESM2Layer26Cache
from stage7_fixed_1p68m import (
    ExactMolFormerLoRAEncoder,
    PocketTokenInteractionModelV2,
    evaluate_full_split_v2,
)

SCALE_DIR = OUT_ROOT / "scale619k"
PROBE_DIR = OUT_ROOT / "boltz_probe"
BOLTZ_BIN = Path("/home/atabey/boltz-sfft/.venv/bin/boltz")
BOLTZ_CACHE = Path("/media/16TB/archive/atabey/boltz-sfft/cache/boltz")


def _z_by_group(gids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr)
    mu = s.groupby(gids).transform("mean").to_numpy()
    sd = s.groupby(gids).transform("std").to_numpy()
    return (arr - mu) / np.where(sd > 1e-6, sd, 1.0)


def _within_assay_auc(gids: np.ndarray, y_bin: np.ndarray, scores: np.ndarray) -> float:
    aucs = []
    gs = pd.Series(gids)
    for idx in gs.groupby(gs, sort=False).indices.values():
        yb = y_bin[idx]
        if yb.min() == yb.max():
            continue
        aucs.append(float(roc_auc_score(yb, scores[idx])))
    return float(np.mean(aucs)) if aucs else float("nan")


def score_7a_on_val_sub(device: torch.device) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Score best_7a_fixed.pt on val_sub_1084 (~30s on GPU 3)."""
    va_full = pd.read_parquet(FULL_DIR / "val_full.parquet")
    sub_df = va_full[va_full["in_val_sub_1084"] & va_full["is_eligible_assay"]].reset_index(drop=True)
    mols_iso = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet")

    # Only tokenize unique molecules in sub_df (tiny! ~20k mols -> ~2s instead of 80s!)
    esm_cache = FullESM2Layer26Cache(device, split_layer=26)
    # Remap mol_index locally for sub_df so FlatMolFormerTokenizer finishes in 2 seconds!
    need_m = sorted(sub_df["mol_index"].unique().tolist())
    m_map = {m: i for i, m in enumerate(need_m)}
    sub_mols = mols_iso.set_index("mol_index").loc[need_m].reset_index(drop=True)
    sub_eval_df = sub_df.copy()
    sub_eval_df["mol_index"] = sub_eval_df["mol_index"].map(m_map).astype(np.int64)
    mol_toks = FlatMolFormerTokenizer(sub_mols)

    ckpt = torch.load(FULL_DIR / "best_7a_fixed.pt", map_location="cpu", weights_only=False)
    cfg_dict = ckpt["meta"]["cfg"] if "meta" in ckpt else ckpt["cfg"]
    cfg = PocketTokenConfig(**cfg_dict)
    prot_enc = esm_cache.make_top_module()
    mol_enc = ExactMolFormerLoRAEncoder(max_content=200, lora_r=32, lora_alpha=64.0, lora_dropout=0.05).to(device)
    head = PocketTokenInteractionModelV2(cfg).to(device)
    snap = ckpt["trainable_state"]
    for pfx, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", head)):
        for k, v in mod.named_parameters():
            if v.requires_grad:
                v.data.copy_(snap[f"{pfx}.{k}"].to(v.device))

    res = evaluate_full_split_v2(
        prot_enc, mol_enc, head, esm_cache, mol_toks, sub_eval_df, device,
        compute_diagnostics=False, return_raw_arrays=True,
    )
    sr = res["_raw"]["s_rank"].copy()
    hv = res["_raw"]["h"].copy()
    gv = res["_raw"]["g"].copy()

    del prot_enc, mol_enc, head, esm_cache, mol_toks
    torch.cuda.empty_cache()
    return sub_df, sr, hv, gv


def main() -> None:
    t0 = time.time()
    assert_gpu_free(3)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "3", "Run with CUDA_VISIBLE_DEVICES=3"
    device = torch.device("cuda:0")

    # 1. Score 7a_fixed on val_sub_1084 and blend with Breakthrough Probe #1 (2D XGBoost)!
    print("=== STEP 1: Score 7a_fixed on val_sub_1084 & Blend with 2D Pharmacophore XGBoost ===", flush=True)
    sub_df, s7_sr, s7_h, s7_g = score_7a_on_val_sub(device)

    va_619 = pd.read_parquet(SCALE_DIR / "val_619k.parquet")
    p2d = np.load(SCALE_DIR / "breakthrough_probe_2d_preds.npz")
    # Align va_619 -> sub_df by (group_id, compound_id)!
    va_619["key"] = va_619["group_id"].astype(str) + "||" + va_619["compound_id"].astype(str)
    sub_df["key"] = sub_df["group_id"].astype(str) + "||" + sub_df["compound_id"].astype(str)
    k_to_i = {k: i for i, k in enumerate(va_619["key"].tolist())}
    align_ix = np.array([k_to_i[k] for k in sub_df["key"].tolist()], dtype=np.int64)

    s2d_ens = p2d["p_2d_ens"][align_ix]
    s2d_knn = p2d["p_knn_fcfp"][align_ix]
    sm12 = sub_df["m012_ranking_score"].to_numpy(dtype=np.float32)

    gids = sub_df["group_id"].to_numpy()
    y = sub_df["pchembl_value"].to_numpy(dtype=np.float32)
    yb = sub_df["binary_label"].to_numpy(dtype=np.int32)

    val_sub_summary: Dict[str, Any] = {}
    for name, sc in (
        ("M012_ep6", sm12),
        ("7a_fixed_seq_only", s7_sr),
        ("7a_fixed_h_only", s7_h),
        ("2D_XGB_PerTarget+Global", s2d_ens),
        ("Blend_7a_fixed_+_2D_XGB", 0.50 * _z_by_group(gids, s7_sr) + 0.50 * _z_by_group(gids, s2d_ens)),
        ("Blend_7a_h_+_2D_XGB", 0.50 * _z_by_group(gids, s7_h) + 0.50 * _z_by_group(gids, s2d_ens)),
        ("Blend_7a_+_2D_XGB_+_M012", 0.35 * _z_by_group(gids, s7_sr) + 0.40 * _z_by_group(gids, s2d_ens) + 0.25 * _z_by_group(gids, sm12)),
    ):
        m = compute_grouped_ranking_metrics(gids, y, sc)
        wauc = _within_assay_auc(gids, yb, sc)
        val_sub_summary[name] = {
            "macro_spearman": round(m["macro_spearman"], 4),
            "weighted_spearman": round(m["weighted_spearman"], 4),
            "gap_pair_acc": round(m["gap_pair_accuracy"], 4),
            "within_assay_auc": round(wauc, 4),
        }
        print(
            f"  [val_sub_1084 | {name:28s}] rho={m['macro_spearman']:.4f}  w_rho={m['weighted_spearman']:.4f}  "
            f"gap={m['gap_pair_accuracy']:.4f}  wAUC={wauc:.4f}",
            flush=True,
        )

    # 2. Select 12 diverse, strictly post-ChEMBL34 (min_mol > 5,300,000!) assays for Boltz-2 3D probe!
    print("\n=== STEP 2: Preparing Zero-Leakage Post-ChEMBL34 Split B Val Assays for Boltz-2 3D Probe ===", flush=True)
    raw_va = pd.read_parquet(
        DATA_DIR / "val.parquet",
        columns=["assay_id", "target_chembl_id", "molecule_chembl_id", "compound_id", "smiles", "protein_sequence", "protein_length", "pchembl_value", "binary_label"],
    )
    raw_va["group_id"] = raw_va["target_chembl_id"] + "__" + raw_va["assay_id"]
    raw_va["key"] = raw_va["group_id"].astype(str) + "||" + raw_va["compound_id"].astype(str)
    raw_va["mol_num"] = raw_va["molecule_chembl_id"].str.replace("CHEMBL", "", regex=False).astype(int)

    # Merge predictions onto raw_va for val_sub_1084
    pred_map = pd.DataFrame({
        "key": sub_df["key"],
        "s_m12": sm12,
        "s_7a": s7_sr,
        "s_7a_h": s7_h,
        "s_2d": s2d_ens,
    })
    merged = raw_va.merge(pred_map, on="key", how="inner")

    # Filter to strictly post-ChEMBL34 (min_mol > 5,300,000, published 2024-2025 -> ZERO Boltz-2 training overlap!)
    g = merged.groupby("group_id").agg(
        n=("pchembl_value", "size"),
        span=("pchembl_value", lambda s: float(s.max() - s.min())),
        plen=("protein_length", "first"),
        tid=("target_chembl_id", "first"),
        min_mol=("mol_num", "min"),
    ).reset_index()
    cand = g[(g["n"] >= 8) & (g["n"] <= 15) & (g["span"] >= 0.5) & (g["plen"] <= 550) & (g["min_mol"] > 5300000)].copy()
    # Pick 12 assays preferring distinct targets first (maximizes target diversity!)
    cand = cand.sort_values(["tid", "n"]).reset_index(drop=True)
    sel_gids: List[str] = []
    seen_tids = set()
    for row in cand.itertuples(index=False):
        if row.tid not in seen_tids:
            sel_gids.append(row.group_id)
            seen_tids.add(row.tid)
        if len(sel_gids) >= 12:
            break
    if len(sel_gids) < 12:
        for row in cand.itertuples(index=False):
            if row.group_id not in sel_gids:
                sel_gids.append(row.group_id)
            if len(sel_gids) >= 12:
                break

    probe_df = merged[merged["group_id"].isin(sel_gids)].reset_index(drop=True)
    # Compute RDKit MW for baseline comparison
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    probe_df["mw"] = [float(Descriptors.MolWt(Chem.MolFromSmiles(s))) for s in probe_df["smiles"]]

    print(
        f"[Boltz Probe] Selected {len(sel_gids)} strictly post-ChEMBL34 assays "
        f"({probe_df['target_chembl_id'].nunique()} distinct targets, {len(probe_df)} protein-ligand complexes, "
        f"min_mol={probe_df['mol_num'].min():,})",
        flush=True,
    )

    # Write Boltz-2 YAML files (reuse existing processed/msa dir if already generated!)
    in_dir = PROBE_DIR / "inputs"
    out_dir = PROBE_DIR / "outputs"
    reuse_existing = (out_dir / f"boltz_results_{in_dir.name}" / "processed").exists()
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    case_ids = []
    for idx, row in enumerate(probe_df.itertuples(index=False)):
        cid = f"c{idx:03d}_{row.target_chembl_id}_{row.molecule_chembl_id}"
        case_ids.append(cid)
        if not reuse_existing:
            smi_esc = row.smiles.replace("'", "''")
            yaml_txt = (
                "version: 1\n"
                "sequences:\n"
                "- protein:\n"
                "    id: A\n"
                f"    sequence: {row.protein_sequence}\n"
                "- ligand:\n"
                "    id: B\n"
                f"    smiles: '{smi_esc}'\n"
                "properties:\n"
                "- affinity:\n"
                "    binder: B\n"
            )
            (in_dir / f"{cid}.yaml").write_text(yaml_txt)
    probe_df["case_id"] = case_ids

    # 3. Launch Boltz-2 affinity inference on GPU 3 (with CPATH python headers so cuEquivariance/Triton flies!)
    env = dict(os.environ)
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)
    env["CUDA_VISIBLE_DEVICES"] = "3"
    hdr_root = "/media/16TB/archive/atabey/boltz-sfft/setup/python-headers/usr/include"
    env["CPATH"] = f"{hdr_root}/python3.12:{hdr_root}/x86_64-linux-gnu/python3.12:" + env.get("CPATH", "")
    env["C_INCLUDE_PATH"] = env["CPATH"]
    env["TRITON_CACHE_DIR"] = str(PROBE_DIR / "triton_cache")
    (PROBE_DIR / "triton_cache").mkdir(parents=True, exist_ok=True)

    cmd = [
        str(BOLTZ_BIN),
        "predict",
        str(in_dir),
        "--out_dir", str(out_dir),
        "--cache", str(BOLTZ_CACHE),
        "--model", "boltz2",
        "--no_kernels",
        "--use_msa_server",
        "--accelerator", "gpu",
        "--devices", "1",
        "--seed", "42",
        "--recycling_steps", "3",
        "--diffusion_samples", "1",
        "--sampling_steps", "50",
        "--diffusion_samples_affinity", "3",
        "--sampling_steps_affinity", "50",
        "--max_parallel_samples", "1",
        "--max_msa_seqs", "2048",
        "--num_workers", "2",
        "--preprocessing-threads", "4",
    ]
    print(f"[Boltz Probe] Running Boltz-2 on {len(case_ids)} complexes (reuse_existing={reuse_existing})...", flush=True)
    t_b = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=False)
    print(f"[Boltz Probe] Boltz-2 finished (rc={proc.returncode}) in {time.time()-t_b:.1f}s!", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Boltz-2 exited with code {proc.returncode}")

    # 4. Parse affinity predictions & compare head-to-head!
    pred_root = out_dir / f"boltz_results_{in_dir.name}" / "predictions"
    aff_val = np.full(len(probe_df), np.nan, dtype=np.float32)
    aff_prob = np.full(len(probe_df), np.nan, dtype=np.float32)
    aff_val1 = np.full(len(probe_df), np.nan, dtype=np.float32)
    aff_val2 = np.full(len(probe_df), np.nan, dtype=np.float32)
    n_ok = 0
    for i, cid in enumerate(case_ids):
        fp = pred_root / cid / f"affinity_{cid}.json"
        if fp.exists():
            d = json.loads(fp.read_text())
            # Boltz-2 affinity_pred_value is log10(IC50 in uM) -> negate so HIGHER = MORE POTENT (pChEMBL ~ 6 - val)!
            aff_val[i] = -float(d["affinity_pred_value"])
            aff_prob[i] = float(d["affinity_probability_binary"])
            aff_val1[i] = -float(d.get("affinity_pred_value1", d["affinity_pred_value"]))
            aff_val2[i] = -float(d.get("affinity_pred_value2", d["affinity_pred_value"]))
            n_ok += 1

    print(f"[Boltz Probe] Parsed {n_ok}/{len(probe_df)} affinity predictions!", flush=True)
    probe_df["boltz_aff"] = aff_val
    probe_df["boltz_prob"] = aff_prob
    ok_df = probe_df[np.isfinite(probe_df["boltz_aff"])].reset_index(drop=True)

    gp = ok_df["group_id"].to_numpy()
    yp = ok_df["pchembl_value"].to_numpy(dtype=np.float32)
    ybp = ok_df["binary_label"].to_numpy(dtype=np.int32)

    print("\n================ ZERO-LEAKAGE POST-ChEMBL34 SPLIT B HEAD-TO-HEAD ================", flush=True)
    boltz_summary: Dict[str, Any] = {}
    scores_dict = {
        "MW_zero_ML": ok_df["mw"].to_numpy(dtype=np.float32),
        "M012_ep6": ok_df["s_m12"].to_numpy(dtype=np.float32),
        "7a_fixed_seq": ok_df["s_7a"].to_numpy(dtype=np.float32),
        "7a_fixed_h_only": ok_df["s_7a_h"].to_numpy(dtype=np.float32),
        "2D_XGB_MultiFP_RDKit": ok_df["s_2d"].to_numpy(dtype=np.float32),
        "Boltz2_3D_affinity": ok_df["boltz_aff"].to_numpy(dtype=np.float32),
        "Boltz2_3D_bin_prob": ok_df["boltz_prob"].to_numpy(dtype=np.float32),
        "Blend_7a_+_2D_XGB": 0.5 * _z_by_group(gp, ok_df["s_7a"].to_numpy()) + 0.5 * _z_by_group(gp, ok_df["s_2d"].to_numpy()),
        "Blend_Boltz2_+_7a_+_2D": (
            0.50 * _z_by_group(gp, ok_df["boltz_aff"].to_numpy())
            + 0.25 * _z_by_group(gp, ok_df["s_7a"].to_numpy())
            + 0.25 * _z_by_group(gp, ok_df["s_2d"].to_numpy())
        ),
    }
    for name, sc in scores_dict.items():
        m = compute_grouped_ranking_metrics(gp, yp, sc)
        wauc = _within_assay_auc(gp, ybp, sc)
        gauc = float(roc_auc_score(ybp, sc)) if ybp.min() != ybp.max() else float("nan")
        boltz_summary[name] = {
            "n_assays": int(m["defined_groups"]),
            "macro_spearman": round(m["macro_spearman"], 4),
            "weighted_spearman": round(m["weighted_spearman"], 4),
            "pair_acc": round(m["pair_accuracy"], 4),
            "gap_pair_acc": round(m["gap_pair_accuracy"], 4),
            "within_assay_auc": round(wauc, 4) if np.isfinite(wauc) else None,
            "global_auc": round(gauc, 4) if np.isfinite(gauc) else None,
        }
        print(
            f"  [{name:24s}] rho={m['macro_spearman']:+.4f}  w_rho={m['weighted_spearman']:+.4f}  "
            f"pair={m['pair_accuracy']:.4f}  gap={m['gap_pair_accuracy']:.4f}  wAUC={wauc:.4f}  gAUC={gauc:.4f}",
            flush=True,
        )

    # Per-assay breakdown so we see EVERY single one of the 12 assays!
    r_m12 = per_group_spearman_series(gp, yp, scores_dict["M012_ep6"])
    r_7a = per_group_spearman_series(gp, yp, scores_dict["7a_fixed_seq"])
    r_2d = per_group_spearman_series(gp, yp, scores_dict["2D_XGB_MultiFP_RDKit"])
    r_bz = per_group_spearman_series(gp, yp, scores_dict["Boltz2_3D_affinity"])
    r_mw = per_group_spearman_series(gp, yp, scores_dict["MW_zero_ML"])
    per_assay = []
    print("\n--- Per-Assay Breakdown (12 Strictly Post-ChEMBL34 Split B Val Assays) ---", flush=True)
    for gid in sorted(r_bz):
        sub_g = ok_df[ok_df["group_id"] == gid]
        row_d = {
            "group_id": gid,
            "n": int(len(sub_g)),
            "plen": int(sub_g["protein_length"].iloc[0]),
            "span": round(float(sub_g["pchembl_value"].max() - sub_g["pchembl_value"].min()), 2),
            "MW": round(r_mw[gid][0], 3),
            "M012": round(r_m12[gid][0], 3),
            "7a_fixed": round(r_7a[gid][0], 3),
            "2D_XGB": round(r_2d[gid][0], 3),
            "Boltz2_3D": round(r_bz[gid][0], 3),
        }
        per_assay.append(row_d)
        print(
            f"  {gid:30s} (n={row_d['n']:2d}, L={row_d['plen']:3d}, span={row_d['span']:.2f}): "
            f"MW={row_d['MW']:+.3f} | M012={row_d['M012']:+.3f} | 7a={row_d['7a_fixed']:+.3f} | "
            f"2D_XGB={row_d['2D_XGB']:+.3f} | Boltz2_3D={row_d['Boltz2_3D']:+.3f}",
            flush=True,
        )

    out_payload = {
        "val_sub_1084_blends": val_sub_summary,
        "post_chembl34_boltz2_head_to_head": boltz_summary,
        "per_assay_breakdown": per_assay,
        "n_parsed": n_ok,
        "n_requested": len(probe_df),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(OUT_ROOT / "full1p68m/boltz_probe_results.json", out_payload)
    # Clean up bulky structure outputs to keep /home/atabey disk super lean!
    shutil.rmtree(PROBE_DIR, ignore_errors=True)
    print(f"\n[BOLTZ-2 PROBE COMPLETE] Saved JSON & cleaned temp outputs in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
