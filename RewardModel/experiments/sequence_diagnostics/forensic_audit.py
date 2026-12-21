"""Ruthless Forensic Audit of Split B Data, MoLFormer Kernel, ESM2 Cache, and Stage 6 (6b_lora12) vs M012.

Checks EVERYTHING without assuming low Spearman is merely "hard data":
  Part A: Split B data & chemical-class forensics (train vs val vs test, Split A if present,
          assay_group_id vs group_id, stereoisomer collapse from isomericSmiles=False,
          single-scaffold R-group series, peptides/macrocycles, NN Tanimoto to train, RDKit 2D baselines).
  Part B: Exact numerical audit of FullESM2TopUnfrozen vs full ESM2-150M + MolformerFeatureMap
          random orthogonal weight variance (drift across 5 seeds, eval vs train, multi-draw ensemble).
  Part C: best_6b_lora12.pt TRAIN-set Spearman (underfitting vs overfitting!), per-component loss
          magnitudes, per-component gradient norms & gradient cosines (is loss_xprot fighting loss_r?!),
          BAN/gate/score decomposition.
  Part D: Assay-by-assay dissection across ALL 3,969 val_full assays (6b_lora12 vs M012 ep6 vs MW/LogP)
          sliced by target train size, UniProt/MSA aux, assay size, unique scaffolds per assay,
          stereoisomers, pChEMBL span, mixed/all-active, activity_type, MW, protein length, NN Tanimoto.
"""
from __future__ import annotations

import gc
import inspect
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from common import (
    ARCHIVE_REPO,
    DATA_DIR,
    MODEL_SNAPSHOTS,
    OUT_ROOT,
    SEED,
    assert_gpu_free,
    compute_grouped_ranking_metrics,
    per_group_spearman_series,
    setup_offline_env,
    write_json,
)
from run_stages_1_to_3 import (
    _build_known_positive_table,
    _compute_post_fusion_xprot_loss,
    _fixed_swap_ids,
    _prepare_assay_list,
)
from stage_model import (
    PocketTokenConfig,
    PocketTokenInteractionModel,
    anchored_binary_loss,
    evaluate_dual_metrics,
    pocket_auxiliary_losses,
    soft_pairwise_assay_loss,
)
from stage5_scale619k import MolFormerAllTokenEncoder
from stage6_full1p68m import (
    FULL_DIR,
    FlatMolFormerTokenizer,
    FullESM2Layer26Cache,
    _encode_proteins_safe_train,
    evaluate_full_split,
)


def _rdkit_mol_props(smi: str) -> Tuple[str, float, float, float, int, int, bool]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ("", float("nan"), float("nan"), float("nan"), -1, -1, False)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:
        scaf = ""
    mw = float(Descriptors.MolWt(m))
    logp = float(Descriptors.MolLogP(m))
    tpsa = float(Descriptors.TPSA(m))
    ha = int(m.GetNumHeavyAtoms())
    rot = int(Descriptors.NumRotatableBonds(m))
    has_stereo = ("@" in smi) or ("/" in smi) or ("\\" in smi)
    return (scaf, mw, logp, tpsa, ha, rot, has_stereo)


def _compute_ecfp4_batch(smis: List[str]) -> np.ndarray:
    """Return packed uint8 [N, 256] (2048-bit) ECFP4 fingerprints for ultra-fast Tanimoto."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smis), 256), dtype=np.uint8)
    for i, s in enumerate(smis):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = gen.GetFingerprint(m)
        arr = np.zeros(2048, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        out[i] = np.packbits(arr)
    return out


def _popcount_lut() -> np.ndarray:
    return np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _max_tanimoto_to_ref(q_bits: np.ndarray, r_bits: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Exact max Tanimoto from q_bits [Nq, 256] to r_bits [Nr, 256] using uint64 XOR/AND."""
    if len(q_bits) == 0 or len(r_bits) == 0:
        return np.full(len(q_bits), np.nan, dtype=np.float32)
    q_cnt = lut[q_bits].sum(axis=1, dtype=np.int32)
    r_cnt = lut[r_bits].sum(axis=1, dtype=np.int32)
    out = np.zeros(len(q_bits), dtype=np.float32)
    # Chunk r_bits to keep RAM tiny
    for i in range(len(q_bits)):
        if q_cnt[i] == 0:
            continue
        inter = lut[np.bitwise_and(r_bits, q_bits[i])].sum(axis=1, dtype=np.int32)
        union = q_cnt[i] + r_cnt - inter
        tan = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        out[i] = float(tan.max())
    return out


def part_a_data_forensics() -> Tuple[Dict[str, Any], pd.DataFrame]:
    print("\n================ PART A: SPLIT B DATA & CHEMICAL FORENSICS ================", flush=True)
    t0 = time.time()
    out: Dict[str, Any] = {}

    # Check sibling split dirs (e.g., random / Split A) for comparison
    parent_dir = DATA_DIR.parent
    sibling_dirs = sorted(p.name for p in parent_dir.iterdir() if p.is_dir())
    out["available_split_dirs"] = sibling_dirs
    print(f"Available split dirs in {parent_dir}: {sibling_dirs}", flush=True)

    meta_cols = [
        "source", "assay_id", "target_chembl_id", "assay_group_id", "compound_id",
        "smiles", "compound_selfies", "pchembl_value", "binary_label",
        "activity_type", "measurement_count", "confidence_score",
        "assay_type", "target_type", "standard_relation", "chembl_release",
    ]
    raw_tr = pd.read_parquet(DATA_DIR / "train.parquet", columns=meta_cols)
    raw_va = pd.read_parquet(DATA_DIR / "val.parquet", columns=meta_cols)
    raw_te = pd.read_parquet(DATA_DIR / "test.parquet", columns=meta_cols)

    # 1. Check assay_group_id vs target_chembl_id + "__" + assay_id AND exact duplicates!
    gid_checks = {}
    for name, df in (("train", raw_tr), ("val", raw_va), ("test", raw_te)):
        our_gid = df["target_chembl_id"].astype(str) + "__" + df["assay_id"].astype(str)
        agid = df["assay_group_id"].astype(str)
        # Check if 1-to-1 bijection!
        n_our = int(our_gid.nunique())
        n_agid = int(agid.nunique())
        n_pairs = int(pd.DataFrame({"a": our_gid, "b": agid}).drop_duplicates().shape[0])
        dup_gc = int(df.duplicated(subset=["target_chembl_id", "assay_id", "compound_id"]).sum())
        gid_checks[name] = {
            "rows": int(len(df)),
            "n_our_gid": n_our,
            "n_assay_group_id": n_agid,
            "n_unique_pairs": n_pairs,
            "exact_bijection": bool(n_our == n_agid == n_pairs),
            "sample_assay_group_id": agid.iloc[:3].tolist(),
            "dup_group_compound_rows": dup_gc,
        }
    out["group_id_bijection"] = gid_checks
    print("Group ID bijection check:", json.dumps(gid_checks, indent=2), flush=True)

    # 2. Metadata distribution shift across train / val / test
    meta_shift: Dict[str, Any] = {}
    for col in ("source", "activity_type", "assay_type", "target_type", "confidence_score", "standard_relation"):
        d = {}
        for name, df in (("train", raw_tr), ("val", raw_va), ("test", raw_te)):
            vc = df[col].astype(str).value_counts(normalize=True).head(8)
            d[name] = {k: round(float(v), 4) for k, v in vc.items()}
        meta_shift[col] = d
    # chembl_release summary
    rel_d = {}
    for name, df in (("train", raw_tr), ("val", raw_va), ("test", raw_te)):
        s = pd.to_numeric(df["chembl_release"], errors="coerce")
        rel_d[name] = {
            "median": float(s.median()),
            "mean": float(s.mean()),
            "pct_ge_25": float((s >= 25).mean()),
            "pct_ge_30": float((s >= 30).mean()),
            "meas_gt1_frac": float((pd.to_numeric(df["measurement_count"], errors="coerce") > 1).mean()),
        }
    meta_shift["chembl_release_and_meas"] = rel_d
    out["metadata_shift"] = meta_shift
    print("Metadata shift (source / activity_type / confidence / release):", flush=True)
    for k in ("source", "activity_type", "confidence_score", "chembl_release_and_meas"):
        print(f"  {k}: {json.dumps(meta_shift[k])}", flush=True)

    # 3. Check Split A (random_seed42_median or similar) if present!
    split_a_stats = {}
    for sname in sibling_dirs:
        if "scaffold" not in sname.lower():
            p_va = parent_dir / sname / "val.parquet"
            p_tr = parent_dir / sname / "train.parquet"
            if p_va.exists() and p_tr.exists():
                sa_tr = pd.read_parquet(p_tr, columns=["assay_id", "target_chembl_id", "pchembl_value", "binary_label"])
                sa_va = pd.read_parquet(p_va, columns=["assay_id", "target_chembl_id", "pchembl_value", "binary_label"])
                for tag, sdf in (("train", sa_tr), ("val", sa_va)):
                    gid = sdf["target_chembl_id"].astype(str) + "__" + sdf["assay_id"].astype(str)
                    g = sdf.groupby(gid)["pchembl_value"].agg(["size", "min", "max", "std"])
                    el = g[(g["size"] >= 3) & ((g["max"] - g["min"]) >= 0.5)]
                    split_a_stats[f"{sname}_{tag}"] = {
                        "rows": int(len(sdf)),
                        "pos_rate": float(sdf["binary_label"].mean()),
                        "pchembl_mean": float(sdf["pchembl_value"].mean()),
                        "elig_assays": int(len(el)),
                        "elig_std_med": float(el["std"].median()),
                        "elig_span_med": float((el["max"] - el["min"]).median()),
                        "elig_size_ge30_frac": float((el["size"] >= 30).mean()),
                    }
    out["other_splits_comparison"] = split_a_stats
    if split_a_stats:
        print("Other split comparison:", json.dumps(split_a_stats, indent=2), flush=True)

    # 4. Stereoisomer collision audit (isomericSmiles=False vs raw SMILES vs SELFIES!)
    va_full = pd.read_parquet(FULL_DIR / "val_full.parquet")
    mols_full = pd.read_parquet(FULL_DIR / "molecules_full.parquet")
    mid_to_csmi = dict(zip(mols_full["mol_index"], mols_full["canonical_smiles"]))
    va_full["canonical_smiles"] = va_full["mol_index"].map(mid_to_csmi)
    # Align raw_va with va_full (remember va_full was reordered by M012 row_index!)
    cid_to_rawsmi = dict(zip(raw_va["compound_id"], raw_va["smiles"]))
    cid_to_sf = dict(zip(raw_va["compound_id"], raw_va["compound_selfies"]))
    cid_to_act = dict(zip(raw_va["compound_id"].astype(str) + "__" + raw_va["assay_id"].astype(str) + "__" + raw_va["target_chembl_id"].astype(str), raw_va["activity_type"]))
    va_full["raw_smiles"] = va_full["compound_id"].map(cid_to_rawsmi)
    va_full["raw_selfies"] = va_full["compound_id"].map(cid_to_sf)
    # Attach assay metadata from raw_va grouped by (target_chembl_id, assay_id)
    raw_va["group_id"] = raw_va["target_chembl_id"] + "__" + raw_va["assay_id"]
    raw_tr["group_id"] = raw_tr["target_chembl_id"] + "__" + raw_tr["assay_id"]
    gid_meta = raw_va.groupby("group_id").agg(
        activity_type=("activity_type", "first"),
        source=("source", "first"),
        confidence_score=("confidence_score", "first"),
        chembl_release=("chembl_release", "first"),
    )

    # Check stereoisomer collisions in val_full eligible assays!
    va_elig = va_full[va_full["is_eligible_assay"]].copy()
    stereo_assays = 0
    total_elig_assays = 0
    total_comp_pairs = 0
    stereo_coll_pairs = 0
    stereo_coll_selfies_same = 0
    stereo_coll_delta_pchembl = []
    for gid, gdf in va_elig.groupby("group_id", sort=False):
        total_elig_assays += 1
        cs = gdf["canonical_smiles"].to_numpy()
        sf = gdf["raw_selfies"].to_numpy()
        y = gdf["pchembl_value"].to_numpy(dtype=np.float64)
        n = len(y)
        has_coll = len(set(cs)) < n
        if has_coll:
            stereo_assays += 1
        if n <= 512:
            for i in range(n):
                for j in range(i + 1, n):
                    if y[i] == y[j]:
                        continue
                    total_comp_pairs += 1
                    if cs[i] == cs[j]:
                        stereo_coll_pairs += 1
                        stereo_coll_delta_pchembl.append(abs(y[i] - y[j]))
                        if sf[i] == sf[j]:
                            stereo_coll_selfies_same += 1

    # Also check how many raw_va SELFIES keep '@' stereochemistry vs raw SMILES!
    pct_smi_stereo = float(va_elig["raw_smiles"].str.contains(r"@|/|\\", regex=True).mean())
    pct_sf_stereo = float(va_elig["raw_selfies"].str.contains(r"@|/|\\", regex=True).mean())
    stereo_audit = {
        "val_elig_assays": total_elig_assays,
        "assays_with_isomeric_collapse": stereo_assays,
        "frac_assays_with_isomeric_collapse": round(stereo_assays / max(1, total_elig_assays), 4),
        "total_comparable_pairs": total_comp_pairs,
        "pairs_collapsed_by_isomericSmiles_False": stereo_coll_pairs,
        "frac_pairs_collapsed": round(stereo_coll_pairs / max(1, total_comp_pairs), 4),
        "frac_of_collapsed_pairs_also_identical_in_SELFIES": round(
            stereo_coll_selfies_same / max(1, stereo_coll_pairs), 4
        ),
        "median_abs_dpchembl_of_collapsed_pairs": round(float(np.median(stereo_coll_delta_pchembl)), 3)
        if stereo_coll_delta_pchembl else 0.0,
        "val_rows_with_stereo_in_raw_smiles": round(pct_smi_stereo, 4),
        "val_rows_with_stereo_in_selfies": round(pct_sf_stereo, 4),
    }
    out["stereoisomer_audit"] = stereo_audit
    print("Stereoisomer audit:", json.dumps(stereo_audit, indent=2), flush=True)

    # 5. Compute RDKit props + Murcko scaffolds for ALL unique val mols + 50k sampled train mols
    uniq_va_smis = va_full["raw_smiles"].dropna().unique().tolist()
    print(f"[Part A] Computing RDKit props + Murcko scaffolds for {len(uniq_va_smis):,} unique val mols...", flush=True)
    with Pool(16) as pool:
        va_props = pool.map(_rdkit_mol_props, uniq_va_smis, chunksize=1000)
    smi_to_prop = dict(zip(uniq_va_smis, va_props))
    prop_df = pd.DataFrame(
        [smi_to_prop[s] for s in va_full["raw_smiles"]],
        columns=["scaffold", "mw", "logp", "tpsa", "heavy_atoms", "rot_bonds", "has_stereo"],
    )
    for c in prop_df.columns:
        va_full[c] = prop_df[c].to_numpy()

    # Sample 5,000 train eligible assays to compare scaffold-per-assay & MW distribution cleanly!
    tr_full = pd.read_parquet(FULL_DIR / "train_full.parquet")
    tr_elig_gids = tr_full[tr_full["is_eligible_assay"]]["group_id"].unique()
    rng = np.random.default_rng(SEED)
    samp_tr_gids = set(rng.choice(tr_elig_gids, size=min(4000, len(tr_elig_gids)), replace=False))
    raw_tr_sub = raw_tr[raw_tr["group_id"].isin(samp_tr_gids)].copy()
    uniq_tr_smis = raw_tr_sub["smiles"].dropna().unique().tolist()
    print(f"[Part A] Computing RDKit props + Murcko scaffolds for {len(uniq_tr_smis):,} sampled train mols...", flush=True)
    with Pool(16) as pool:
        tr_props = pool.map(_rdkit_mol_props, uniq_tr_smis, chunksize=1000)
    tr_s2p = dict(zip(uniq_tr_smis, tr_props))
    tr_pdf = pd.DataFrame(
        [tr_s2p[s] for s in raw_tr_sub["smiles"]],
        columns=["scaffold", "mw", "logp", "tpsa", "heavy_atoms", "rot_bonds", "has_stereo"],
    )
    for c in tr_pdf.columns:
        raw_tr_sub[c] = tr_pdf[c].to_numpy()

    def _chem_summary(df: pd.DataFrame, label: str) -> Dict[str, Any]:
        g_scaf = df.groupby("group_id")["scaffold"].nunique()
        g_size = df.groupby("group_id").size()
        g_mw = df.groupby("group_id")["mw"].median()
        g_min = df.groupby("group_id")["pchembl_value"].min()
        g_max = df.groupby("group_id")["pchembl_value"].max()
        return {
            "n_assays": int(len(g_scaf)),
            "row_mw_med": round(float(df["mw"].median()), 1),
            "row_mw_p90": round(float(df["mw"].quantile(0.90)), 1),
            "row_mw_gt500_frac": round(float((df["mw"] > 500).mean()), 4),
            "row_mw_gt700_frac": round(float((df["mw"] > 700).mean()), 4),
            "row_mw_gt1000_frac": round(float((df["mw"] > 1000).mean()), 4),
            "row_rot_gt10_frac": round(float((df["rot_bonds"] > 10).mean()), 4),
            "assay_single_scaffold_frac": round(float((g_scaf == 1).mean()), 4),
            "assay_le2_scaffolds_frac": round(float((g_scaf <= 2).mean()), 4),
            "assay_le3_scaffolds_frac": round(float((g_scaf <= 3).mean()), 4),
            "assay_gt10_scaffolds_frac": round(float((g_scaf > 10).mean()), 4),
            "assay_med_scaffolds": round(float(g_scaf.median()), 1),
            "assay_med_scaf_per_mol": round(float((g_scaf / g_size).median()), 3),
            "assay_mw_gt700_frac": round(float((g_mw > 700).mean()), 4),
            "assay_all_active_frac": round(float((g_min >= 6.0).mean()), 4),
            "assay_all_inactive_frac": round(float((g_max < 6.0).mean()), 4),
            "assay_mixed_label_frac": round(float(((g_min < 6.0) & (g_max >= 6.0)).mean()), 4),
        }

    va_elig_full = va_full[va_full["is_eligible_assay"]].copy()
    chem_comp = {
        "train_4k_elig_assays": _chem_summary(raw_tr_sub, "train"),
        "val_all_3969_elig_assays": _chem_summary(va_elig_full, "val"),
    }
    out["chemical_structure_comparison"] = chem_comp
    print("Chemical & scaffold comparison (Train vs Val):", json.dumps(chem_comp, indent=2), flush=True)

    # 6. Compute Nearest-Neighbor Tanimoto of val assays to SAME-TARGET train mols (and intra-assay Tanimoto!)
    print("[Part A] Computing ECFP4 intra-assay Tanimoto & same-target NN Tanimoto to train...", flush=True)
    # Only compute for targets that appear in val_elig_full (1,723 targets)
    val_tids = set(va_elig_full["target_chembl_id"].unique())
    tr_for_val_tids = raw_tr[raw_tr["target_chembl_id"].isin(val_tids)][["target_chembl_id", "smiles"]].drop_duplicates()
    # Cap per-target train mols at 2000 random mols for speed (more than enough for NN Tanimoto)
    tr_by_tid: Dict[str, List[str]] = {}
    for tid, grp in tr_for_val_tids.groupby("target_chembl_id", sort=False):
        smis = grp["smiles"].tolist()
        if len(smis) > 2000:
            smis = rng.choice(smis, size=2000, replace=False).tolist()
        tr_by_tid[tid] = smis

    all_need_smis = sorted(set(va_elig_full["raw_smiles"].tolist()) | {s for lst in tr_by_tid.values() for s in lst})
    print(f"  Encoding ECFP4 for {len(all_need_smis):,} unique SMILES across 16 cores...", flush=True)
    chunks = [all_need_smis[i : i + 8000] for i in range(0, len(all_need_smis), 8000)]
    with Pool(16) as pool:
        fp_chunks = pool.map(_compute_ecfp4_batch, chunks)
    all_fps = np.concatenate(fp_chunks, axis=0)
    smi_to_fp_idx = {s: i for i, s in enumerate(all_need_smis)}
    lut = _popcount_lut()

    # Per-assay intra-assay mean pairwise Tanimoto + mean NN Tanimoto to same-target train!
    assay_nn_tan: Dict[str, float] = {}
    assay_intra_tan: Dict[str, float] = {}
    # Pre-cache train fp index arrays per target
    tr_fp_by_tid = {tid: all_fps[[smi_to_fp_idx[s] for s in lst]] for tid, lst in tr_by_tid.items()}
    for gid, gdf in va_elig_full.groupby("group_id", sort=False):
        tid = gdf["target_chembl_id"].iloc[0]
        g_smis = gdf["raw_smiles"].tolist()
        if len(g_smis) > 40:
            g_smis = rng.choice(g_smis, size=40, replace=False).tolist()
        q_fp = all_fps[[smi_to_fp_idx[s] for s in g_smis]]
        if tid in tr_fp_by_tid:
            nn = _max_tanimoto_to_ref(q_fp, tr_fp_by_tid[tid], lut)
            assay_nn_tan[gid] = float(np.nanmean(nn))
        else:
            assay_nn_tan[gid] = 0.0
        # Intra-assay pairwise mean Tanimoto (excl self)
        m = len(q_fp)
        if m >= 2:
            qc = lut[q_fp].sum(axis=1, dtype=np.int32)
            t_vals = []
            for i in range(m):
                inter = lut[np.bitwise_and(q_fp[i + 1 :], q_fp[i])].sum(axis=1, dtype=np.int32)
                union = qc[i] + qc[i + 1 :] - inter
                t_vals.append(inter / np.maximum(union, 1))
            assay_intra_tan[gid] = float(np.mean(np.concatenate(t_vals)))
        else:
            assay_intra_tan[gid] = float("nan")

    nn_vals = np.array(list(assay_nn_tan.values()))
    in_vals = np.array(list(assay_intra_tan.values()))
    tan_summary = {
        "same_target_nn_tanimoto_p10_p25_p50_p75_p90": [round(float(x), 3) for x in np.nanpercentile(nn_vals, [10, 25, 50, 75, 90])],
        "frac_assays_nn_tan_lt_0p3": round(float((nn_vals < 0.30).mean()), 4),
        "frac_assays_nn_tan_lt_0p4": round(float((nn_vals < 0.40).mean()), 4),
        "frac_assays_nn_tan_ge_0p5": round(float((nn_vals >= 0.50).mean()), 4),
        "intra_assay_mean_tanimoto_p10_p25_p50_p75_p90": [round(float(x), 3) for x in np.nanpercentile(in_vals, [10, 25, 50, 75, 90])],
    }
    out["tanimoto_summary"] = tan_summary
    print("Tanimoto summary:", json.dumps(tan_summary, indent=2), flush=True)

    # 7. Zero-ML RDKit 2D Physicochemical Baselines on val_full (3,969 assays)!
    gids_va = va_full["group_id"].to_numpy()
    y_va = va_full["pchembl_value"].to_numpy(dtype=np.float32)
    physchem = {}
    for col in ("mw", "logp", "tpsa", "heavy_atoms", "rot_bonds"):
        v = np.nan_to_num(va_full[col].to_numpy(dtype=np.float64), nan=0.0)
        m_pos = compute_grouped_ranking_metrics(gids_va, y_va, v)
        physchem[col] = {
            "macro_spearman": round(m_pos["macro_spearman"], 4),
            "weighted_spearman": round(m_pos["weighted_spearman"], 4),
        }
    out["zero_ml_physchem_baselines_val_full"] = physchem
    print("Zero-ML physicochemical baselines on FULL val (3,969 assays):", json.dumps(physchem, indent=2), flush=True)

    # Attach assay-level annotations for Part D
    va_full["assay_nn_tan"] = va_full["group_id"].map(assay_nn_tan)
    va_full["assay_intra_tan"] = va_full["group_id"].map(assay_intra_tan)
    for col in ("activity_type", "source", "confidence_score", "chembl_release"):
        va_full[col] = va_full["group_id"].map(gid_meta[col])

    print(f"[Part A] Finished in {time.time()-t0:.1f}s", flush=True)
    return out, va_full


def part_b_esm_and_molformer_audit(
    esm_cache: FullESM2Layer26Cache,
    mol_toks: FlatMolFormerTokenizer,
    prot_enc,
    mol_enc: MolFormerAllTokenEncoder,
    head: PocketTokenInteractionModel,
    va_df: pd.DataFrame,
    device: torch.device,
) -> Dict[str, Any]:
    print("\n================ PART B: ESM2 CACHE & MOLFORMER KERNEL AUDIT ================", flush=True)
    out: Dict[str, Any] = {}

    # 1. Exact numerical equivalence of FullESM2TopUnfrozen (at INIT!) vs full ESM2-150M!
    from transformers import AutoModel, AutoTokenizer

    p_snap = str(MODEL_SNAPSHOTS["esm2_150m"])
    tok = AutoTokenizer.from_pretrained(p_snap, local_files_only=True)
    full_esm = AutoModel.from_pretrained(p_snap, add_pooling_layer=False, local_files_only=True).eval().to(device)
    init_top = esm_cache.make_top_module().eval()

    # Pick 6 short proteins (different lengths to test padding!) + 2 >1022-aa proteins
    lens = np.array(esm_cache.prot_lengths)
    short_pids = np.where((lens >= 150) & (lens <= 700))[0][:6].tolist()
    long_pids = np.where((lens >= 1200) & (lens <= 1800))[0][:2].tolist()
    test_pids = short_pids + long_pids

    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_cached, m_cached = init_top(esm_cache, short_pids)
        diffs_short = []
        cos_short = []
        for i, pid in enumerate(short_pids):
            seq = esm_cache.proteins["protein_sequence"].iloc[pid]
            enc = tok([seq], add_special_tokens=True, truncation=False, return_tensors="pt")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h_ref = full_esm(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                ).last_hidden_state[0, 1 : 1 + len(seq)].float()
            h_got = h_cached[i, : len(seq)].float()
            diffs_short.append(float((h_got - h_ref).abs().max().item()))
            cos_short.append(float(F.cosine_similarity(h_got, h_ref, dim=-1).mean().item()))

    out["esm2_layer26_cache_equivalence"] = {
        "n_short_tested": len(short_pids),
        "max_abs_diff_across_prots": round(max(diffs_short), 5),
        "mean_max_abs_diff": round(float(np.mean(diffs_short)), 5),
        "mean_token_cosine": round(float(np.mean(cos_short)), 6),
    }
    print("ESM2 Layer-26 equivalence check:", json.dumps(out["esm2_layer26_cache_equivalence"]), flush=True)
    del full_esm, init_top, tok
    gc.collect()
    torch.cuda.empty_cache()

    # 2. MolformerFeatureMap source inspection + random orthogonal matrix variance audit!
    fmaps = []
    for name, mod in mol_enc.backbone.named_modules():
        if hasattr(mod, "orthogonal_random_weights") and hasattr(mod, "weight"):
            fmaps.append((name, mod))
    out["molformer_feature_maps_found"] = len(fmaps)
    if fmaps:
        sample_fm = fmaps[0][1]
        out["feature_map_attrs"] = {
            "class": type(sample_fm).__name__,
            "deterministic": bool(getattr(sample_fm, "deterministic", None)),
            "weight_shape": list(sample_fm.weight.shape),
            "weight_is_param": isinstance(sample_fm.weight, torch.nn.Parameter),
        }
        print(f"Found {len(fmaps)} MolformerFeatureMap modules: {out['feature_map_attrs']}", flush=True)

    # Test embedding drift across 5 fresh random draws of orthogonal_random_weights on 256 val mols
    sub_df = va_df[va_df["in_val_sub_1084"]].reset_index(drop=True)
    sample_mids = sorted(sub_df["mol_index"].unique().tolist())[:256]
    ids, attn, cmask = mol_toks.collate(sample_mids, device)
    mol_enc.eval()
    embs = []
    with torch.no_grad():
        for draw in range(5):
            torch.manual_seed(1000 + draw)
            for _, fm in fmaps:
                fm.orthogonal_random_weights(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mtok, mmsk = mol_enc(ids, attn, cmask)
            # Mean pool valid tokens per molecule
            mf = mmsk.unsqueeze(-1).float()
            mp = (mtok.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            embs.append(mp.cpu())
    pair_cos = []
    pair_rel_l2 = []
    for i in range(len(embs)):
        for j in range(i + 1, len(embs)):
            pair_cos.append(float(F.cosine_similarity(embs[i], embs[j], dim=-1).mean().item()))
            pair_rel_l2.append(float(((embs[i] - embs[j]).norm(dim=-1) / embs[i].norm(dim=-1).clamp_min(1e-6)).mean().item()))

    # Now measure EXACT score & Spearman variance of best_6b_lora12 on val_sub_1084 across 5 random draws!
    draw_scores = []
    draw_rhos = []
    draw_waucs = []
    for draw in range(5):
        torch.manual_seed(2000 + draw)
        for _, fm in fmaps:
            fm.orthogonal_random_weights(device)
        res = evaluate_full_split(
            prot_enc, mol_enc, head, esm_cache, mol_toks, sub_df, device,
            compute_diagnostics=False, return_raw_arrays=True,
        )
        draw_scores.append(res["_raw"]["s_rank"].copy())
        draw_rhos.append(res["ranking"]["true"]["macro_spearman"])
        draw_waucs.append(res["binary"]["within_assay_roc_auc"])
    # Check score correlation across draws + 5-draw ensemble Spearman!
    score_corrs = []
    score_abs_diffs = []
    for i in range(len(draw_scores)):
        for j in range(i + 1, len(draw_scores)):
            score_corrs.append(float(np.corrcoef(draw_scores[i], draw_scores[j])[0, 1]))
            score_abs_diffs.append(float(np.abs(draw_scores[i] - draw_scores[j]).mean()))
    ens_score = np.mean(draw_scores, axis=0)
    ens_m = compute_grouped_ranking_metrics(
        sub_df["group_id"].to_numpy(), sub_df["pchembl_value"].to_numpy(dtype=np.float32), ens_score
    )

    # Also test what happens if we compute exact softmax or check how MolformerSelfAttention works!
    attn_src = ""
    for n, m in mol_enc.backbone.named_modules():
        if n.endswith("encoder.layer.0.attention.self"):
            try:
                attn_src = inspect.getsource(type(m))[:1200]
            except Exception:
                attn_src = str(type(m))
            break

    out["molformer_random_feature_variance"] = {
        "emb_pairwise_cosine_mean": round(float(np.mean(pair_cos)), 5),
        "emb_pairwise_rel_l2_mean": round(float(np.mean(pair_rel_l2)), 5),
        "val_sub_1084_rhos_5_draws": [round(x, 5) for x in draw_rhos],
        "val_sub_1084_rho_mean_std": [round(float(np.mean(draw_rhos)), 5), round(float(np.std(draw_rhos)), 5)],
        "val_sub_1084_waucs_5_draws": [round(x, 5) for x in draw_waucs],
        "score_pairwise_pearson": round(float(np.mean(score_corrs)), 5),
        "score_pairwise_mae": round(float(np.mean(score_abs_diffs)), 5),
        "score_std": round(float(np.std(draw_scores[0])), 5),
        "ensemble_5_draws_macro_spearman": round(float(ens_m["macro_spearman"]), 5),
        "ensemble_5_draws_weighted_spearman": round(float(ens_m["weighted_spearman"]), 5),
    }
    print("Molformer random feature variance:", json.dumps(out["molformer_random_feature_variance"], indent=2), flush=True)
    # Fix a deterministic seed draw for the rest of the audit
    torch.manual_seed(SEED)
    for _, fm in fmaps:
        fm.orthogonal_random_weights(device)
    return out


def part_c_train_fit_and_grad_audit(
    esm_cache: FullESM2Layer26Cache,
    mol_toks: FlatMolFormerTokenizer,
    prot_enc,
    mol_enc: MolFormerAllTokenEncoder,
    head: PocketTokenInteractionModel,
    tr_elig: pd.DataFrame,
    device: torch.device,
) -> Dict[str, Any]:
    print("\n================ PART C: TRAIN-SET SPEARMAN & LOSS/GRADIENT AUDIT ================", flush=True)
    out: Dict[str, Any] = {}
    rng = np.random.default_rng(SEED + 123)

    # 1. Evaluate best_6b_lora12 on 2,000 random TRAIN eligible assays (underfitting vs overfitting!)
    all_tr_gids = tr_elig["group_id"].unique()
    samp_gids = set(rng.choice(all_tr_gids, size=min(2000, len(all_tr_gids)), replace=False))
    tr_sub = tr_elig[tr_elig["group_id"].isin(samp_gids)].reset_index(drop=True)
    # Also evaluate on 1,000 TOP-160 target train assays vs 1,000 TAIL target train assays!
    tid_counts = tr_elig["target_chembl_id"].value_counts()
    top160_tids = set(tid_counts.head(160).index)
    tr_sub["is_top160"] = tr_sub["target_chembl_id"].isin(top160_tids)

    print(f"[Part C] Scoring best_6b_lora12 on {len(samp_gids):,} TRAIN assays ({len(tr_sub):,} rows)...", flush=True)
    tr_eval = evaluate_full_split(
        prot_enc, mol_enc, head, esm_cache, mol_toks, tr_sub, device,
        compute_diagnostics=False, return_raw_arrays=True,
    )
    sr_tr = tr_eval["_raw"]["s_rank"]
    # Also break down train Spearman by top-160 vs tail targets!
    m_top = tr_sub["is_top160"].to_numpy(dtype=bool)
    tr_top_rk = compute_grouped_ranking_metrics(
        tr_sub["group_id"].to_numpy()[m_top], tr_sub["pchembl_value"].to_numpy()[m_top], sr_tr[m_top]
    )
    tr_tail_rk = compute_grouped_ranking_metrics(
        tr_sub["group_id"].to_numpy()[~m_top], tr_sub["pchembl_value"].to_numpy()[~m_top], sr_tr[~m_top]
    )
    out["train_fit_6b_lora12"] = {
        "n_assays": int(len(samp_gids)),
        "n_rows": int(len(tr_sub)),
        "macro_spearman": round(tr_eval["ranking"]["true"]["macro_spearman"], 4),
        "weighted_spearman": round(tr_eval["ranking"]["true"]["weighted_spearman"], 4),
        "swapped_macro_spearman": round(tr_eval["ranking"]["swapped"]["macro_spearman"], 4),
        "protein_drop": round(tr_eval["ranking"]["protein_drop"], 4),
        "h_only_macro": round(tr_eval["ranking"]["h_only_true_macro"], 4),
        "h_only_drop": round(tr_eval["ranking"]["h_only_protein_drop"], 4),
        "global_roc_auc": round(tr_eval["binary"]["global_roc_auc"], 4),
        "within_assay_roc_auc": round(tr_eval["binary"]["within_assay_roc_auc"], 4),
        "within_assay_auc_drop": round(tr_eval["binary"]["within_assay_auc_drop"], 4),
        "top160_train_macro_spearman": round(tr_top_rk["macro_spearman"], 4),
        "top160_train_n_assays": int(tr_top_rk["eligible_groups"]),
        "tail_train_macro_spearman": round(tr_tail_rk["macro_spearman"], 4),
        "tail_train_n_assays": int(tr_tail_rk["eligible_groups"]),
    }
    print("TRAIN-SET FIT of best_6b_lora12:", json.dumps(out["train_fit_6b_lora12"], indent=2), flush=True)

    # 2. Per-component loss magnitudes & gradient norms + gradient cosine conflicts on 8 real training batches!
    assays = _prepare_assay_list(tr_elig)
    known_pos = _build_known_positive_table(tr_elig)
    prot_enc.train()
    mol_enc.train()
    head.train()

    param_groups = {
        "prot_esm_top4": [p for p in prot_enc.parameters() if p.requires_grad],
        "mol_lora12": [p for p in mol_enc.parameters() if p.requires_grad],
        "head_h": [
            p for n, p in head.named_parameters()
            if p.requires_grad and n.startswith(("prot_proj", "mol_proj", "ban_", "ms_"))
        ],
        "head_g": [
            p for n, p in head.named_parameters()
            if p.requires_grad and n.startswith(("g_proj", "g_head", "g_attn", "raw_beta"))
        ],
        "head_pocket": [
            p for n, p in head.named_parameters()
            if p.requires_grad and n.startswith(("pocket_trunk", "site_head", "cons_head", "gate_head"))
        ],
    }

    def _flat_grad(loss_t: torch.Tensor, plist: List[torch.nn.Parameter]) -> torch.Tensor:
        if not loss_t.requires_grad:
            return torch.zeros(sum(p.numel() for p in plist), device=device)
        gs = torch.autograd.grad(loss_t, plist, retain_graph=True, allow_unused=True)
        return torch.cat([(g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=device)) for g, p in zip(gs, plist)])

    loss_vals = defaultdict(list)
    grad_norms = {pg: defaultdict(list) for pg in param_groups}
    grad_cos_r_vs = {pg: defaultdict(list) for pg in ("prot_esm_top4", "mol_lora12", "head_h")}
    score_stats = defaultdict(list)

    order = rng.permutation(len(assays))
    for bi_step in range(8):
        batch = [assays[i] for i in order[bi_step * 32 : (bi_step + 1) * 32]]
        uniq_p = sorted({a["prot_index"] for a in batch})
        p_to_loc = {pid: i for i, pid in enumerate(uniq_p)}
        loc_p_list, mol_id_list, y_list, b_list, lens, assay_owner = [], [], [], [], [], []
        for ai, a in enumerate(batch):
            k = len(a["mol_indices"])
            sel = np.arange(k) if k <= 12 else rng.choice(k, size=12, replace=False)
            loc_p_list.append(np.full(len(sel), p_to_loc[a["prot_index"]], dtype=np.int64))
            mol_id_list.append(a["mol_indices"][sel])
            y_list.append(a["pchembl"][sel])
            b_list.append(a["binary"][sel])
            lens.append(len(sel))
            assay_owner.append(np.full(len(sel), ai, dtype=np.int64))
        loc_p = torch.from_numpy(np.concatenate(loc_p_list)).to(device)
        mol_ids_np = np.concatenate(mol_id_list)
        y_np = np.concatenate(y_list)
        yi = torch.from_numpy(y_np).to(device)
        bi = torch.from_numpy(np.concatenate(b_list)).to(device)
        owner_np = np.concatenate(assay_owner)
        uniq_m, inv_m = np.unique(mol_ids_np, return_inverse=True)
        inv_m_t = torch.from_numpy(inv_m).to(device)
        m_ids_t, m_attn_t, m_cmask_t = mol_toks.collate(uniq_m.tolist(), device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            p_enc, loss_site, loss_cons = _encode_proteins_safe_train(prot_enc, head, esm_cache, uniq_p)
            m_raw, m_msk = mol_enc(m_ids_t, m_attn_t, m_cmask_t)
            m_enc_u = head.encode_molecules_tokens(m_raw, m_msk)
            m_enc = {
                "m_hid": m_enc_u["m_hid"][inv_m_t],
                "m_mask": m_enc_u["m_mask"][inv_m_t],
                "g_m": m_enc_u["g_m"][inv_m_t],
            }
            hv, _ = head.score_interaction(
                p_enc["p_pocket"][loc_p], p_enc["w_sel"][loc_p], p_enc["m_sel"][loc_p],
                m_enc["m_hid"], m_enc["m_mask"],
            )
            out_s = head.combine_scores(
                hv, m_enc["g_m"], p_enc["f_p_detached"][loc_p],
                f_p_soft=p_enc["f_p_soft"][loc_p], detach_bin_anchor=True,
            )
            loss_r = soft_pairwise_assay_loss(out_s["s_rank"].float(), yi, lens, noise_temp=0.77)
            loss_b_soft = anchored_binary_loss(out_s["z_soft"].float(), bi, yi, bce_mode="soft", noise_temp=0.77)
            loss_b_hard = anchored_binary_loss(out_s["z_act"].float(), bi, yi, bce_mode="hard", noise_temp=0.77)
            loss_xprot = _compute_post_fusion_xprot_loss(
                head, p_enc, m_enc, uniq_p, loc_p, mol_ids_np, y_np, owner_np,
                known_pos, rng, device, xprot_temp=0.3, max_m2p_anchors=48, max_p2m_anchors=32,
            )

        terms = {
            "loss_r": loss_r,
            "0.5*loss_b_soft": 0.5 * loss_b_soft,
            "0.5*loss_b_hard": 0.5 * loss_b_hard,
            "0.3*loss_xprot": 0.3 * loss_xprot,
            "0.25*loss_site": 0.25 * loss_site,
            "0.40*loss_cons": 0.40 * loss_cons,
        }
        for tn, tv in terms.items():
            loss_vals[tn].append(float(tv.detach().item()))

        beta = float(F.softplus(head.raw_beta).item())
        score_stats["std_h"].append(float(out_s["h"].float().std().item()))
        score_stats["std_beta_g"].append(float((beta * out_s["g"].float()).std().item()))
        score_stats["std_s_rank"].append(float(out_s["s_rank"].float().std().item()))
        score_stats["std_f_p"].append(float(out_s["f"].float().std().item()))

        for pg, plist in param_groups.items():
            vecs = {}
            for tn, tv in terms.items():
                gvec = _flat_grad(tv, plist)
                grad_norms[pg][tn].append(float(gvec.norm().item()))
                vecs[tn] = gvec
            if pg in grad_cos_r_vs:
                gr = vecs["loss_r"]
                nr = gr.norm().item()
                if nr > 1e-8:
                    for tn in ("0.5*loss_b_soft", "0.3*loss_xprot", "0.25*loss_site", "0.40*loss_cons"):
                        gv = vecs[tn]
                        nv = gv.norm().item()
                        if nv > 1e-8:
                            grad_cos_r_vs[pg][tn].append(float((gr @ gv).item() / (nr * nv)))

        # Free graph cleanly
        del p_enc, m_raw, m_msk, m_enc_u, m_enc, hv, out_s, loss_r, loss_b_soft, loss_b_hard, loss_xprot, loss_site, loss_cons

    out["loss_magnitudes_mean"] = {k: round(float(np.mean(v)), 4) for k, v in loss_vals.items()}
    out["grad_norms_mean"] = {
        pg: {tn: round(float(np.mean(v)), 4) for tn, v in d.items()} for pg, d in grad_norms.items()
    }
    out["grad_cosine_with_loss_r"] = {
        pg: {tn: round(float(np.mean(v)), 4) if v else None for tn, v in d.items()} for pg, d in grad_cos_r_vs.items()
    }
    out["learned_scalars_and_score_stds"] = {
        "beta": round(float(F.softplus(head.raw_beta).item()), 4),
        "alpha": round(float((F.softplus(head.raw_alpha) + 0.1).item()), 4),
        "alpha_soft": round(float((F.softplus(head.raw_alpha_soft) + 0.1).item()), 4),
        "ms_scale": round(float(head.ms_scale.item()), 4) if head.ms_p is not None else None,
        **{k: round(float(np.mean(v)), 4) for k, v in score_stats.items()},
    }
    print("Loss magnitudes:", json.dumps(out["loss_magnitudes_mean"]), flush=True)
    print("Grad norms per param group:", json.dumps(out["grad_norms_mean"], indent=2), flush=True)
    print("Grad cosine vs loss_r:", json.dumps(out["grad_cosine_with_loss_r"], indent=2), flush=True)
    print("Learned scalars & score stds:", json.dumps(out["learned_scalars_and_score_stds"]), flush=True)
    return out


def part_d_val_dissection(
    esm_cache: FullESM2Layer26Cache,
    mol_toks: FlatMolFormerTokenizer,
    prot_enc,
    mol_enc: MolFormerAllTokenEncoder,
    head: PocketTokenInteractionModel,
    tr_full: pd.DataFrame,
    va_df: pd.DataFrame,
    device: torch.device,
) -> Dict[str, Any]:
    print("\n================ PART D: ASSAY-BY-ASSAY DISSECTION (6b vs M012) ================", flush=True)
    out: Dict[str, Any] = {}

    # Score full va_df once, saving s_rank, h_only, g_only, swap!
    prot_enc.eval()
    mol_enc.eval()
    head.eval()

    # Reuse evaluate_full_split logic to also get h_t, g_t, sr_t, sr_s cleanly!
    uniq_p = sorted(va_df["prot_index"].unique().tolist())
    p_to_local = {pid: i for i, pid in enumerate(uniq_p)}
    K, H, U_p = head.cfg.top_k, head.cfg.hid, len(uniq_p)
    p_pocket_all = torch.zeros((U_p, K, H), dtype=torch.bfloat16, device=device)
    w_sel_all = torch.zeros((U_p, K), dtype=torch.bfloat16, device=device)
    m_sel_all = torch.zeros((U_p, K), dtype=torch.bool, device=device)
    f_p_all = torch.zeros(U_p, dtype=torch.float32, device=device)

    p_chunks, cur_c, cur_w = [], [], 0
    for li, pid in enumerate(uniq_p):
        nw = len(esm_cache.prot_windows[pid])
        if cur_c and cur_w + nw > 48:
            p_chunks.append(cur_c)
            cur_c, cur_w = [], 0
        cur_c.append((li, pid))
        cur_w += nw
    if cur_c:
        p_chunks.append(cur_c)

    with torch.no_grad():
        for chunk in p_chunks:
            l_ids = [li for li, _ in chunk]
            pids = [pid for _, pid in chunk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_raw, _ = prot_enc(esm_cache, pids)
                p_msk, _, _, _, _ = esm_cache.gather_aux_targets(pids)
                p_enc = head.encode_proteins_to_pocket_tokens(p_raw, p_msk)
            k_cur = p_enc["p_pocket"].size(1)
            idx_t = torch.tensor(l_ids, dtype=torch.long, device=device)
            p_pocket_all[idx_t, :k_cur] = p_enc["p_pocket"].to(torch.bfloat16)
            w_sel_all[idx_t, :k_cur] = p_enc["w_sel"].to(torch.bfloat16)
            m_sel_all[idx_t, :k_cur] = p_enc["m_sel"]
            f_p_all[idx_t] = p_enc["f_p"].float()

        p_idx = va_df["prot_index"].to_numpy(dtype=np.int64)
        p_swap = _fixed_swap_ids(p_idx)
        m_idx = va_df["mol_index"].to_numpy(dtype=np.int64)
        n = len(va_df)
        row_order = np.argsort(mol_toks.seq_lens[m_idx], kind="stable")
        sr_t, sr_s, h_t, h_s, g_t = [np.empty(n, dtype=np.float32) for _ in range(5)]

        # Also measure within-assay ligand-attention cosine diversity on 200 val assays!
        for s in range(0, n, 512):
            r_ix = row_order[s : s + 512]
            lp = torch.tensor([p_to_local[int(x)] for x in p_idx[r_ix]], dtype=torch.long, device=device)
            lps = torch.tensor([p_to_local[int(x)] for x in p_swap[r_ix]], dtype=torch.long, device=device)
            ids, attn, cmask = mol_toks.collate(m_idx[r_ix].tolist(), device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mtok, mmsk = mol_enc(ids, attn, cmask)
                m_enc = head.encode_molecules_tokens(mtok, mmsk)
                hv_t, _ = head.score_interaction(
                    p_pocket_all[lp], w_sel_all[lp], m_sel_all[lp], m_enc["m_hid"], m_enc["m_mask"]
                )
                hv_s, _ = head.score_interaction(
                    p_pocket_all[lps], w_sel_all[lps], m_sel_all[lps], m_enc["m_hid"], m_enc["m_mask"]
                )
                out_t = head.combine_scores(hv_t, m_enc["g_m"], f_p_all[lp])
                out_s = head.combine_scores(hv_s, m_enc["g_m"], f_p_all[lps])
            sr_t[r_ix] = out_t["s_rank"].float().cpu().numpy()
            sr_s[r_ix] = out_s["s_rank"].float().cpu().numpy()
            h_t[r_ix] = hv_t.float().cpu().numpy()
            h_s[r_ix] = hv_s.float().cpu().numpy()
            g_t[r_ix] = m_enc["g_m"].float().cpu().numpy()

    gids = va_df["group_id"].to_numpy()
    y = va_df["pchembl_value"].to_numpy(dtype=np.float32)
    m012_r = va_df["m012_ranking_score"].to_numpy(dtype=np.float32)
    m012_s = va_df["m012_shuffled_score"].to_numpy(dtype=np.float32)
    m012_z = va_df["m012_activity_logits"].to_numpy(dtype=np.float32)

    # Check decomposition + simple blends!
    def _zscore_per_assay(arr: np.ndarray) -> np.ndarray:
        s = pd.Series(arr)
        mu = s.groupby(gids).transform("mean").to_numpy()
        sd = s.groupby(gids).transform("std").to_numpy()
        return (arr - mu) / np.where(sd > 1e-6, sd, 1.0)

    z6b = _zscore_per_assay(sr_t)
    zm12 = _zscore_per_assay(m012_r)
    z6b_h = _zscore_per_assay(h_t)
    z6b_g = _zscore_per_assay(g_t)
    zmw = _zscore_per_assay(np.nan_to_num(va_df["mw"].to_numpy(dtype=np.float64), nan=0.0))

    comp = {
        "6b_s_rank": compute_grouped_ranking_metrics(gids, y, sr_t)["macro_spearman"],
        "6b_h_only": compute_grouped_ranking_metrics(gids, y, h_t)["macro_spearman"],
        "6b_h_swap": compute_grouped_ranking_metrics(gids, y, h_s)["macro_spearman"],
        "6b_g_only": compute_grouped_ranking_metrics(gids, y, g_t)["macro_spearman"],
        "6b_h_plus_2g": compute_grouped_ranking_metrics(gids, y, h_t + 2.0 * g_t)["macro_spearman"],
        "6b_z_h_plus_z_g": compute_grouped_ranking_metrics(gids, y, z6b_h + z6b_g)["macro_spearman"],
        "M012_rank": compute_grouped_ranking_metrics(gids, y, m012_r)["macro_spearman"],
        "M012_swap": compute_grouped_ranking_metrics(gids, y, m012_s)["macro_spearman"],
        "M012_z_act": compute_grouped_ranking_metrics(gids, y, m012_z)["macro_spearman"],
        "blend_0.5_6b_0.5_M012": compute_grouped_ranking_metrics(gids, y, 0.5 * z6b + 0.5 * zm12)["macro_spearman"],
        "blend_0.5_6b_h_0.5_M012": compute_grouped_ranking_metrics(gids, y, 0.5 * z6b_h + 0.5 * zm12)["macro_spearman"],
        "blend_6b_plus_0.3_MW": compute_grouped_ranking_metrics(gids, y, z6b + 0.3 * zmw)["macro_spearman"],
        "within_assay_corr_6b_vs_MW": float(np.corrcoef(z6b, zmw)[0, 1]),
        "within_assay_corr_M012_vs_MW": float(np.corrcoef(zm12, zmw)[0, 1]),
        "within_assay_corr_6b_vs_M012": float(np.corrcoef(z6b, zm12)[0, 1]),
        "within_assay_corr_6b_g_vs_M012_swap": float(np.corrcoef(z6b_g, _zscore_per_assay(m012_s))[0, 1]),
    }
    out["score_decomposition_and_blends"] = {k: round(float(v), 4) for k, v in comp.items()}
    print("Score decomposition & blends:", json.dumps(out["score_decomposition_and_blends"], indent=2), flush=True)

    # Per-assay table for ALL 3,969 eligible assays!
    r_6b = per_group_spearman_series(gids, y, sr_t)
    r_6b_s = per_group_spearman_series(gids, y, sr_s)
    r_6b_h = per_group_spearman_series(gids, y, h_t)
    r_6b_g = per_group_spearman_series(gids, y, g_t)
    r_m12 = per_group_spearman_series(gids, y, m012_r)
    r_m12_s = per_group_spearman_series(gids, y, m012_s)
    r_mw = per_group_spearman_series(gids, y, np.nan_to_num(va_df["mw"].to_numpy(dtype=np.float64), nan=0.0))

    tr_tid_cnt = tr_full["target_chembl_id"].value_counts().to_dict()
    tr_tid_assays = tr_full[tr_full["is_eligible_assay"]].groupby("target_chembl_id")["group_id"].nunique().to_dict()
    prot_has_site = esm_cache.has_site.cpu().numpy()
    prot_has_msa = esm_cache.has_msa.cpu().numpy()
    prot_lens = esm_cache.prot_lengths

    rows = []
    for gid, gdf in va_df[va_df["is_eligible_assay"]].groupby("group_id", sort=False):
        if gid not in r_6b or gid not in r_m12:
            continue
        pid = int(gdf["prot_index"].iloc[0])
        tid = str(gdf["target_chembl_id"].iloc[0])
        yv = gdf["pchembl_value"].to_numpy(dtype=np.float64)
        cs = gdf["canonical_smiles"].to_numpy()
        n_m = len(yv)
        n_scaf = int(gdf["scaffold"].nunique())
        tie_rate = 1.0 - (len(np.unique(yv)) / max(1, n_m))
        rows.append({
            "group_id": gid,
            "target_chembl_id": tid,
            "n_mols": n_m,
            "tr_target_rows": int(tr_tid_cnt.get(tid, 0)),
            "tr_target_assays": int(tr_tid_assays.get(tid, 0)),
            "has_site_aux": bool(prot_has_site[pid]),
            "has_msa_aux": bool(prot_has_msa[pid]),
            "prot_len": int(prot_lens[pid]),
            "n_scaffolds": n_scaf,
            "has_stereo_coll": bool(len(set(cs)) < n_m),
            "pchembl_span": float(yv.max() - yv.min()),
            "pchembl_std": float(yv.std()),
            "pchembl_min": float(yv.min()),
            "pchembl_max": float(yv.max()),
            "tie_rate": float(tie_rate),
            "mw_med": float(gdf["mw"].median()),
            "activity_type": str(gdf["activity_type"].iloc[0]),
            "source": str(gdf["source"].iloc[0]),
            "nn_tan": float(gdf["assay_nn_tan"].iloc[0]),
            "intra_tan": float(gdf["assay_intra_tan"].iloc[0]),
            "rho_6b": r_6b[gid][0],
            "rho_6b_swap": r_6b_s.get(gid, (float("nan"), 0))[0],
            "rho_6b_h": r_6b_h.get(gid, (float("nan"), 0))[0],
            "rho_6b_g": r_6b_g.get(gid, (float("nan"), 0))[0],
            "rho_m12": r_m12[gid][0],
            "rho_m12_swap": r_m12_s.get(gid, (float("nan"), 0))[0],
            "rho_mw": r_mw.get(gid, (float("nan"), 0))[0],
        })
    adf = pd.DataFrame(rows)
    adf["drop_6b"] = adf["rho_6b"] - adf["rho_6b_swap"]
    adf["drop_m12"] = adf["rho_m12"] - adf["rho_m12_swap"]
    adf["diff_m12_minus_6b"] = adf["rho_m12"] - adf["rho_6b"]

    out["per_assay_corr_6b_vs_M012"] = round(float(adf["rho_6b"].corr(adf["rho_m12"])), 4)
    out["per_assay_corr_6b_vs_MW"] = round(float(adf["rho_6b"].corr(adf["rho_mw"])), 4)
    out["per_assay_corr_M012_vs_MW"] = round(float(adf["rho_m12"].corr(adf["rho_mw"])), 4)
    out["frac_assays_6b_gt_0"] = round(float((adf["rho_6b"] > 0).mean()), 4)
    out["frac_assays_m12_gt_0"] = round(float((adf["rho_m12"] > 0).mean()), 4)
    out["frac_assays_both_lt_0"] = round(float(((adf["rho_6b"] < 0) & (adf["rho_m12"] < 0)).mean()), 4)
    out["frac_assays_6b_gt_m12"] = round(float((adf["rho_6b"] > adf["rho_m12"]).mean()), 4)

    def _slice_table(col_expr: pd.Series, name: str) -> Dict[str, Any]:
        res = {}
        for k, grp in adf.groupby(col_expr, observed=False):
            if len(grp) < 10:
                continue
            res[str(k)] = {
                "n": int(len(grp)),
                "6b": round(float(grp["rho_6b"].mean()), 4),
                "6b_h": round(float(grp["rho_6b_h"].mean()), 4),
                "6b_g": round(float(grp["rho_6b_g"].mean()), 4),
                "6b_Δ": round(float(grp["drop_6b"].mean()), 4),
                "M12": round(float(grp["rho_m12"].mean()), 4),
                "M12_sw": round(float(grp["rho_m12_swap"].mean()), 4),
                "M12_Δ": round(float(grp["drop_m12"].mean()), 4),
                "MW": round(float(grp["rho_mw"].mean()), 4),
            }
        print(f"\n--- Slice: {name} ---", flush=True)
        for k, v in res.items():
            print(
                f"  {k:20s} (n={v['n']:4d}): 6b={v['6b']:+.4f} (h={v['6b_h']:+.4f}, g={v['6b_g']:+.4f}, Δ={v['6b_Δ']:+.4f}) "
                f"| M12={v['M12']:+.4f} (sw={v['M12_sw']:+.4f}, Δ={v['M12_Δ']:+.4f}) | MW={v['MW']:+.4f}",
                flush=True,
            )
        return res

    slices = {}
    slices["target_train_rows"] = _slice_table(
        pd.cut(adf["tr_target_rows"], [-1, 0, 19, 99, 499, 1999, 1000000], labels=["0_cold", "1-19", "20-99", "100-499", "500-1999", ">=2000"]),
        "Target Train Row Count",
    )
    slices["aux_supervision"] = _slice_table(
        np.where(adf["has_msa_aux"], "MSA+UniProt(top160)", np.where(adf["has_site_aux"], "UniProt_only", "No_aux(tail)")),
        "Pocket Aux Supervision Coverage",
    )
    slices["assay_size"] = _slice_table(
        pd.cut(adf["n_mols"], [0, 5, 10, 30, 100, 100000], labels=["3-5", "6-10", "11-30", "31-100", ">100"]),
        "Assay Size (n_mols)",
    )
    slices["unique_scaffolds_in_assay"] = _slice_table(
        pd.cut(adf["n_scaffolds"], [0, 1, 2, 3, 10, 100000], labels=["1_single_scaf", "2_scafs", "3_scafs", "4-10_scafs", ">10_scafs"]),
        "Unique Murcko Scaffolds per Assay",
    )
    slices["stereoisomer_collision"] = _slice_table(adf["has_stereo_coll"].astype(str), "Has Stereoisomer Collision (isomericSmiles=False)")
    slices["pchembl_span"] = _slice_table(
        pd.cut(adf["pchembl_span"], [0, 1.0, 2.0, 3.5, 20.0], labels=["0.5-1.0", "1.0-2.0", "2.0-3.5", ">3.5"]),
        "pChEMBL Span",
    )
    slices["label_regime"] = _slice_table(
        np.where(adf["pchembl_min"] >= 6.0, "all_active(>=6)", np.where(adf["pchembl_max"] < 6.0, "all_inactive(<6)", "mixed")),
        "Assay Label Regime",
    )
    slices["activity_type"] = _slice_table(adf["activity_type"], "Activity Type")
    slices["mw_median"] = _slice_table(
        pd.cut(adf["mw_med"], [0, 400, 550, 750, 100000], labels=["<=400", "400-550", "550-750", ">750_macro/pep"]),
        "Median Assay MW",
    )
    slices["same_target_nn_tanimoto"] = _slice_table(
        pd.cut(adf["nn_tan"], [-0.01, 0.25, 0.35, 0.45, 0.60, 1.01], labels=["<=0.25", "0.25-0.35", "0.35-0.45", "0.45-0.60", ">0.60"]),
        "Mean Same-Target NN Tanimoto to Train",
    )
    slices["protein_length"] = _slice_table(
        pd.cut(adf["prot_len"], [0, 500, 1022, 100000], labels=["<=500", "501-1022", ">1022_trunc_M012"]),
        "Protein Length",
    )
    out["slices"] = slices

    # Top worst failure assays (n>=15) where BOTH fail vs M012 >> 6b vs 6b >> M012
    big = adf[adf["n_mols"] >= 15].copy()
    both_bad = big.assign(avg=0.5 * (big["rho_6b"] + big["rho_m12"])).sort_values("avg").head(8)
    m12_wins = big.sort_values("diff_m12_minus_6b", ascending=False).head(8)
    b6_wins = big.sort_values("diff_m12_minus_6b", ascending=True).head(8)

    cols_show = [
        "group_id", "n_mols", "tr_target_rows", "n_scaffolds", "has_stereo_coll",
        "pchembl_span", "mw_med", "activity_type", "nn_tan", "rho_6b", "rho_m12", "rho_mw",
    ]
    out["examples_both_fail_n15"] = both_bad[cols_show].to_dict(orient="records")
    out["examples_m12_beats_6b_n15"] = m12_wins[cols_show].to_dict(orient="records")
    out["examples_6b_beats_m12_n15"] = b6_wins[cols_show].to_dict(orient="records")
    print("\n--- Examples where BOTH fail (n>=15) ---", flush=True)
    for r in out["examples_both_fail_n15"][:5]:
        print(" ", r, flush=True)
    print("\n--- Examples where M012 >> 6b (n>=15) ---", flush=True)
    for r in out["examples_m12_beats_6b_n15"][:5]:
        print(" ", r, flush=True)
    return out


def main() -> None:
    gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "3"))
    assert_gpu_free(gpu)
    setup_offline_env()
    device = torch.device("cuda:0")
    t_all = time.time()

    part_a, va_annotated = part_a_data_forensics()

    # Load Stage 6 caches + best_6b_lora12.pt
    tr_full = pd.read_parquet(FULL_DIR / "train_full.parquet")
    tr_elig = tr_full[tr_full["is_eligible_assay"]].reset_index(drop=True)
    mols_df = pd.read_parquet(FULL_DIR / "molecules_full.parquet")

    esm_cache = FullESM2Layer26Cache(device, split_layer=26)
    mol_toks = FlatMolFormerTokenizer(mols_df)

    ckpt = torch.load(FULL_DIR / "best_6b_lora12.pt", map_location="cpu", weights_only=False)
    cfg = PocketTokenConfig(**ckpt["meta"]["cfg"])
    prot_enc = esm_cache.make_top_module()
    mol_enc = MolFormerAllTokenEncoder("lora12", max_content=192).to(device)
    head = PocketTokenInteractionModel(cfg).to(device)
    snap = ckpt["trainable_state"]
    for pfx, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", head)):
        for k, v in mod.named_parameters():
            if v.requires_grad:
                v.data.copy_(snap[f"{pfx}.{k}"].to(v.device))
    print(f"[Audit] Loaded best_6b_lora12.pt (best_epoch={ckpt['meta']['best_epoch']})", flush=True)

    part_b = part_b_esm_and_molformer_audit(esm_cache, mol_toks, prot_enc, mol_enc, head, va_annotated, device)
    part_c = part_c_train_fit_and_grad_audit(esm_cache, mol_toks, prot_enc, mol_enc, head, tr_elig, device)
    part_d = part_d_val_dissection(esm_cache, mol_toks, prot_enc, mol_enc, head, tr_full, va_annotated, device)

    report = {
        "part_a_data_forensics": part_a,
        "part_b_esm_and_molformer": part_b,
        "part_c_train_fit_and_grads": part_c,
        "part_d_val_dissection": part_d,
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    write_json(FULL_DIR / "forensic_audit_report.json", report)
    print(f"\n[FORENSIC AUDIT COMPLETE] Saved to {FULL_DIR / 'forensic_audit_report.json'} in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
