"""Diagnostic #1: Zero-training audit of M012 (Controlled B, epoch 6 & 15).

Part 1a (CPU, full Split B val = 136,957 rows / 3,969 eligible groups):
  - Stratify M012 ranking_score, activity_logits, cosine_similarity, and protein_shuffled_score
    by protein length / truncation (> 1022 aa) and SELFIES token length.
  - Quantify how often UniProt Binding/Active-site residues lie beyond the 1,022 truncation cutoff.

Part 1b (GPU inference only, M012/checkpoint-5262, no training):
  - Verify exact reproduction of saved eval_step00005262.npz predictions.
  - Extract exact TokenFusion attention maps (alpha_mp, alpha_pm, alpha_pp, alpha_mm) on 200
    eligible Split B validation assays (prioritizing UniProt binding-site annotated targets).
  - Measure:
      (i)   mol->prot attention entropy & true pocket-residue enrichment ratio (CLS vs non-CLS atoms);
      (ii)  within-assay mol->prot attention stability across different ligands;
      (iii) prot->mol attention entropy & special-token mass;
      (iv)  protein cross-attention vs residual norm ratio;
      (v)   post-fusion molecule CLS vs non-CLS content-token sensitivity to protein swap.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from common import (
    ARCHIVE_REPO,
    DATA_DIR,
    M012_CKPT_EP6,
    M012_NPZ_EP6,
    M012_NPZ_EP15,
    MODEL_SNAPSHOTS,
    OUT_ROOT,
    SEED,
    assert_gpu_free,
    compute_grouped_ranking_metrics,
    fetch_uniprot_binding_sites,
    setup_offline_env,
    write_json,
)

DEST = OUT_ROOT / "diag1"


def run_part1a() -> Dict[str, Any]:
    print("=== [Diag 1a] Full Split B validation truncation, length & readout audit ===", flush=True)
    val_df = pd.read_parquet(
        DATA_DIR / "val.parquet",
        columns=[
            "assay_id",
            "target_chembl_id",
            "protein_accession",
            "protein_sequence",
            "protein_length",
            "compound_id",
            "compound_selfies",
            "pchembl_value",
            "binary_label",
        ],
    ).reset_index(drop=True)
    val_df["group_id"] = val_df["target_chembl_id"] + "__" + val_df["assay_id"]
    val_df["selfies_tokens"] = val_df["compound_selfies"].str.count(r"\[")

    results: Dict[str, Any] = {"val_rows": len(val_df)}

    # Audit both ep 6 (selected best) and ep 15 (final)
    for tag, npz_path in [("ep6", M012_NPZ_EP6), ("ep15", M012_NPZ_EP15)]:
        z = np.load(npz_path)
        row_idx = z["row_index"]
        # Align val_df by row_index
        aligned = val_df.iloc[row_idx].reset_index(drop=True)
        # Sanity check alignment
        assert (aligned["compound_id"].to_numpy() == z["compound_id"]).all(), "Compound alignment mismatch"
        assert (aligned["target_chembl_id"].to_numpy() == z["target_chembl_id"]).all(), "Target alignment mismatch"

        y_true = z["pchembl_value"]
        gids = aligned["group_id"].to_numpy()
        plen = aligned["protein_length"].to_numpy()
        mlen = aligned["selfies_tokens"].to_numpy()

        readouts = {
            "ranking_score": z["ranking_score"],
            "protein_shuffled_score": z["protein_shuffled_score"],
            "activity_logits": z["activity_logits"],
            "cosine_similarity": z["cosine_similarity"],
        }

        ep_res: Dict[str, Any] = {"overall": {}, "by_protein_truncation": {}, "by_protein_length_bin": {}, "by_molecule_length_bin": {}}
        for rname, scores in readouts.items():
            ep_res["overall"][rname] = compute_grouped_ranking_metrics(gids, y_true, scores)
        ep_res["overall"]["protein_shuffle_macro_drop"] = (
            ep_res["overall"]["ranking_score"]["macro_spearman"]
            - ep_res["overall"]["protein_shuffled_score"]["macro_spearman"]
        )

        # Truncation split: <= 1022 vs > 1022 (ESM2 adds BOS+EOS so max_length=1024 keeps 1022 residues)
        for label, mask in [("untruncated_le1022", plen <= 1022), ("truncated_gt1022", plen > 1022)]:
            sub = {}
            for rname, scores in readouts.items():
                sub[rname] = compute_grouped_ranking_metrics(gids[mask], y_true[mask], scores[mask])
            sub["rows"] = int(mask.sum())
            sub["row_fraction"] = float(mask.mean())
            sub["protein_shuffle_macro_drop"] = (
                sub["ranking_score"]["macro_spearman"] - sub["protein_shuffled_score"]["macro_spearman"]
            )
            ep_res["by_protein_truncation"][label] = sub

        # Finer protein length bins
        pbins = [("le_300", plen <= 300), ("301_600", (plen > 300) & (plen <= 600)),
                 ("601_1022", (plen > 600) & (plen <= 1022)), ("1023_1500", (plen > 1022) & (plen <= 1500)),
                 ("gt_1500", plen > 1500)]
        for label, mask in pbins:
            r_true = compute_grouped_ranking_metrics(gids[mask], y_true[mask], readouts["ranking_score"][mask])
            r_shuf = compute_grouped_ranking_metrics(gids[mask], y_true[mask], readouts["protein_shuffled_score"][mask])
            ep_res["by_protein_length_bin"][label] = {
                "rows": int(mask.sum()),
                "ranking_macro": r_true["macro_spearman"],
                "shuffled_macro": r_shuf["macro_spearman"],
                "protein_drop": r_true["macro_spearman"] - r_shuf["macro_spearman"],
                "eligible_groups": r_true["eligible_groups"],
                "pair_accuracy": r_true["pair_accuracy"],
            }

        # Molecule length bins (by assay median SELFIES token count so assays stay intact)
        assay_med_mlen = pd.Series(mlen).groupby(gids).transform("median").to_numpy()
        mbins = [("le_32", assay_med_mlen <= 32), ("33_64", (assay_med_mlen > 32) & (assay_med_mlen <= 64)),
                 ("65_128", (assay_med_mlen > 64) & (assay_med_mlen <= 128)), ("gt_128", assay_med_mlen > 128)]
        for label, mask in mbins:
            r_true = compute_grouped_ranking_metrics(gids[mask], y_true[mask], readouts["ranking_score"][mask])
            r_shuf = compute_grouped_ranking_metrics(gids[mask], y_true[mask], readouts["protein_shuffled_score"][mask])
            ep_res["by_molecule_length_bin"][label] = {
                "rows": int(mask.sum()),
                "ranking_macro": r_true["macro_spearman"],
                "shuffled_macro": r_shuf["macro_spearman"],
                "protein_drop": r_true["macro_spearman"] - r_shuf["macro_spearman"],
                "eligible_groups": r_true["eligible_groups"],
            }
        ep_res["molecules_gt_254_tokens_rows"] = int((mlen > 254).sum())
        results[tag] = ep_res

    # UniProt binding-site truncation audit on truncated val proteins (top 250 by row count)
    trunc_targets = (
        val_df[val_df["protein_length"] > 1022]
        .groupby(["target_chembl_id", "protein_accession", "protein_sequence", "protein_length"], as_index=False)
        .size()
        .sort_values("size", ascending=False)
    )
    top_trunc = trunc_targets.head(200)
    acc_to_seq = dict(zip(top_trunc["protein_accession"], top_trunc["protein_sequence"]))
    uni_trunc = fetch_uniprot_binding_sites(acc_to_seq, DEST / "uniprot_truncated_val.json")

    matched = 0
    with_sites = 0
    any_site_cut = 0
    all_sites_cut = 0
    rows_with_sites = 0
    rows_any_cut = 0
    rows_all_cut = 0
    cut_examples = []
    for row in top_trunc.itertuples(index=False):
        info = uni_trunc.get(row.protein_accession)
        if not info or not info["exact_seq_match"]:
            continue
        matched += 1
        sites = info["site_positions_0idx"]
        if not sites:
            continue
        with_sites += 1
        rows_with_sites += int(row.size)
        cut = [p for p in sites if p >= 1022]
        if cut:
            any_site_cut += 1
            rows_any_cut += int(row.size)
            if len(cut) == len(sites):
                all_sites_cut += 1
                rows_all_cut += int(row.size)
            if len(cut_examples) < 12:
                cut_examples.append({
                    "accession": row.protein_accession,
                    "target_chembl_id": row.target_chembl_id,
                    "protein_length": int(row.protein_length),
                    "val_rows": int(row.size),
                    "total_sites": len(sites),
                    "sites_cut_ge1022": len(cut),
                    "site_range": [min(sites), max(sites)],
                })

    results["uniprot_pocket_truncation_audit"] = {
        "total_truncated_val_targets": int(len(trunc_targets)),
        "audited_top_truncated_targets": int(len(top_trunc)),
        "exact_seq_matched": matched,
        "with_binding_or_active_sites": with_sites,
        "targets_with_any_site_truncated": any_site_cut,
        "targets_with_ALL_sites_truncated": all_sites_cut,
        "fraction_targets_any_site_cut": float(any_site_cut / with_sites) if with_sites else None,
        "fraction_targets_all_sites_cut": float(all_sites_cut / with_sites) if with_sites else None,
        "rows_with_sites": rows_with_sites,
        "rows_any_site_cut": rows_any_cut,
        "rows_all_sites_cut": rows_all_cut,
        "fraction_rows_any_site_cut": float(rows_any_cut / rows_with_sites) if rows_with_sites else None,
        "fraction_rows_all_sites_cut": float(rows_all_cut / rows_with_sites) if rows_with_sites else None,
        "examples": cut_examples,
    }

    write_json(DEST / "part1a_truncation_audit.json", results)
    print(
        f"[Diag 1a] Done! ep6 overall macro={results['ep6']['overall']['ranking_score']['macro_spearman']:.4f} "
        f"(drop={results['ep6']['overall']['protein_shuffle_macro_drop']:.4f}) | "
        f"untrunc={results['ep6']['by_protein_truncation']['untruncated_le1022']['ranking_score']['macro_spearman']:.4f} "
        f"vs trunc={results['ep6']['by_protein_truncation']['truncated_gt1022']['ranking_score']['macro_spearman']:.4f}",
        flush=True,
    )
    print(
        f"[Diag 1a] Truncated UniProt pockets: {any_site_cut}/{with_sites} targets have >=1 pocket site cut off, "
        f"{all_sites_cut}/{with_sites} have ALL pocket sites cut off!",
        flush=True,
    )
    return results


def _manual_attention_weights(fusion, protein_tokens, molecule_tokens, protein_mask, molecule_mask):
    """Run TokenFusion explicitly and return fused tokens + exact attention weights + residual diagnostics."""
    pm = protein_mask.bool()
    mm = molecule_mask.bool()
    pq = fusion._apply_heads(fusion.query_p(protein_tokens))
    pk = fusion._apply_heads(fusion.key_p(protein_tokens))
    pv = fusion._apply_heads(fusion.value_p(protein_tokens))
    mq = fusion._apply_heads(fusion.query_m(molecule_tokens))
    mk = fusion._apply_heads(fusion.key_m(molecule_tokens))
    mv = fusion._apply_heads(fusion.value_m(molecule_tokens))

    scale = math.sqrt(fusion.head_size)
    logits_pp = torch.einsum("blhd,bkhd->blkh", pq, pk) / scale
    logits_pm = torch.einsum("blhd,bkhd->blkh", pq, mk) / scale
    logits_mp = torch.einsum("blhd,bkhd->blkh", mq, pk) / scale
    logits_mm = torch.einsum("blhd,bkhd->blkh", mq, mk) / scale

    alpha_pp = fusion._masked_softmax(logits_pp, pm, pm)  # [B, Lp, Lp, H]
    alpha_pm = fusion._masked_softmax(logits_pm, pm, mm)  # [B, Lp, Lm, H]
    alpha_mp = fusion._masked_softmax(logits_mp, mm, pm)  # [B, Lm, Lp, H]
    alpha_mm = fusion._masked_softmax(logits_mm, mm, mm)  # [B, Lm, Lm, H]

    p_self = torch.einsum("blkh,bkhd->blhd", alpha_pp, pv).flatten(-2)
    p_cross = torch.einsum("blkh,bkhd->blhd", alpha_pm, mv).flatten(-2)
    m_self = torch.einsum("blkh,bkhd->blhd", alpha_mm, mv).flatten(-2)
    m_cross = torch.einsum("blkh,bkhd->blhd", alpha_mp, pv).flatten(-2)

    p_attn = (p_self + p_cross) / 2.0
    m_attn = (m_self + m_cross) / 2.0
    fused_p = fusion.protein_residual_norm(protein_tokens + p_attn) * pm.unsqueeze(-1).to(protein_tokens.dtype)
    fused_m = fusion.molecule_residual_norm(molecule_tokens + m_attn) * mm.unsqueeze(-1).to(molecule_tokens.dtype)

    return {
        "fused_p": fused_p,
        "fused_m": fused_m,
        "alpha_pm": alpha_pm,
        "alpha_mp": alpha_mp,
        "p_self": p_self,
        "p_cross": p_cross,
        "m_self": m_self,
        "m_cross": m_cross,
    }


def run_part1b(gpu: int) -> Dict[str, Any]:
    print(f"=== [Diag 1b] TokenFusion cross-attention & pooling audit on M012 ep6 (GPU {gpu}) ===", flush=True)
    assert_gpu_free(gpu)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu), (
        f"Launch with CUDA_VISIBLE_DEVICES={gpu} in env (got {os.environ.get('CUDA_VISIBLE_DEVICES')!r})"
    )
    sys.path.insert(0, str(ARCHIVE_REPO / "RewardModel"))

    from reward_model.model.config import RewardModelConfig
    from reward_model.model.core import RewardModel
    from reward_model.model.encoders import load_encoder_bundle
    from reward_model.model.fusion import masked_pool

    device = torch.device("cuda:0")
    cfg = RewardModelConfig.load_json(str(M012_CKPT_EP6 / "config.json"))
    cfg.contrastive_loss_weight = 0.0  # unlabeled inference

    # Load encoders strictly from archive snapshots, then load M012 weights
    prot_bundle = load_encoder_bundle(str(MODEL_SNAPSHOTS["esm2_35m"]))
    mol_bundle = load_encoder_bundle(str(MODEL_SNAPSHOTS["selformer"]))
    model = RewardModel(cfg, protein_bundle=prot_bundle, molecule_bundle=mol_bundle)
    state = torch.load(str(M012_CKPT_EP6 / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Diag 1b] Loaded M012 ep6 weights: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"Weight mismatch: {missing[:5]} / {unexpected[:5]}"
    model.eval().to(device)

    # Load val split + saved ep6 predictions for exact self-verification
    val_df = pd.read_parquet(
        DATA_DIR / "val.parquet",
        columns=["assay_id", "target_chembl_id", "protein_accession", "protein_sequence", "protein_length", "compound_id", "compound_selfies", "pchembl_value"],
    ).reset_index(drop=True)
    val_df["group_id"] = val_df["target_chembl_id"] + "__" + val_df["assay_id"]
    z = np.load(M012_NPZ_EP6)
    val_df = val_df.iloc[z["row_index"]].reset_index(drop=True)
    val_df["saved_ranking_score"] = z["ranking_score"]

    # Fetch UniProt binding sites for untruncated eligible val targets
    gstats = val_df.groupby("group_id").agg(
        n=("pchembl_value", "size"),
        span=("pchembl_value", lambda x: float(x.max() - x.min())),
        target=("target_chembl_id", "first"),
        acc=("protein_accession", "first"),
        plen=("protein_length", "first"),
    ).reset_index()
    elig = gstats[(gstats["n"] >= 5) & (gstats["n"] <= 32) & (gstats["span"] >= 0.5) & (gstats["plen"] <= 1022)]
    cand_targets = val_df[val_df["target_chembl_id"].isin(elig["target"])].drop_duplicates("protein_accession")
    acc_to_seq = dict(zip(cand_targets["protein_accession"], cand_targets["protein_sequence"]))
    uni_sites = fetch_uniprot_binding_sites(acc_to_seq, DEST / "uniprot_diag1b_val.json")

    pocket_accs = {
        a for a, info in uni_sites.items()
        if info["exact_seq_match"] and len(info["site_positions_0idx"]) >= 2
    }
    elig_pocket = elig[elig["acc"].isin(pocket_accs)].sort_values(["n", "group_id"], ascending=[False, True])
    # Pick up to 150 distinct pocket-annotated assays (at most 3 per target for diversity)
    selected_groups: List[str] = []
    per_target_cnt: Dict[str, int] = {}
    for row in elig_pocket.itertuples(index=False):
        c = per_target_cnt.get(row.target, 0)
        if c >= 3:
            continue
        selected_groups.append(row.group_id)
        per_target_cnt[row.target] = c + 1
        if len(selected_groups) >= 150:
            break
    print(f"[Diag 1b] Selected {len(selected_groups)} pocket-annotated untruncated val assays across {len(per_target_cnt)} targets.", flush=True)

    # Create deterministic donor protein map (different target) for protein-swap token sensitivity
    unique_selected_targets = sorted(per_target_cnt.keys())
    target_to_seq = val_df.drop_duplicates("target_chembl_id").set_index("target_chembl_id")["protein_sequence"].to_dict()
    donor_map = {t: unique_selected_targets[(i + 1) % len(unique_selected_targets)] for i, t in enumerate(unique_selected_targets)}

    max_abs_err = 0.0
    mp_cls_norm_entropies = []
    mp_atom_norm_entropies = []
    mp_cls_special_mass = []
    mp_atom_special_mass = []
    mp_cls_pocket_enrich = []
    mp_cls_pocket_win5_enrich = []
    mp_atom_pocket_enrich = []
    mp_atom_pocket_win5_enrich = []
    mp_within_assay_cos = []

    pm_norm_entropies = []
    pm_cls_mass = []
    pm_eos_mass = []
    p_cross_vs_res_ratio = []
    m_cross_vs_res_ratio = []
    p_cross_vs_self_ratio = []
    m_cross_vs_self_ratio = []

    # Post-fusion molecule CLS vs content-mean protein-swap perturbation
    mol_cls_swap_rel_diff = []
    mol_mean_swap_rel_diff = []
    mol_cls_swap_cos = []
    mol_mean_swap_cos = []
    prot_mean_mol_variance_ratio = []

    sub_df = val_df[val_df["group_id"].isin(selected_groups)].copy()
    t0 = time.time()
    with torch.inference_mode():
        for gi, gid in enumerate(selected_groups):
            gdf = sub_df[sub_df["group_id"] == gid]
            seq = gdf["protein_sequence"].iloc[0]
            acc = gdf["protein_accession"].iloc[0]
            target = gdf["target_chembl_id"].iloc[0]
            donor_seq = target_to_seq[donor_map[target]]
            mols = gdf["compound_selfies"].tolist()
            n_mols = len(mols)

            p_tok = model.tokenize_proteins([seq], device=device)
            p_tok_swap = model.tokenize_proteins([donor_seq], device=device)
            m_tok = model.tokenize_molecules(mols, device=device)

            # Trim padding to exact lengths in this assay for speed + clean manual attention
            lp = int(p_tok["attention_mask"][0].sum().item())
            lps = int(p_tok_swap["attention_mask"][0].sum().item())
            lm = int(m_tok["attention_mask"].sum(dim=1).max().item())
            p_ids = p_tok["input_ids"][:, :lp]
            p_msk = p_tok["attention_mask"][:, :lp]
            ps_ids = p_tok_swap["input_ids"][:, :lps]
            ps_msk = p_tok_swap["attention_mask"][:, :lps]
            m_ids = m_tok["input_ids"][:, :lm]
            m_msk = m_tok["attention_mask"][:, :lm]

            # Encode protein once, expand across n_mols
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_enc = model.encode_protein(p_ids, p_msk).expand(n_mols, -1, -1)
                ps_enc = model.encode_protein(ps_ids, ps_msk).expand(n_mols, -1, -1)
                m_enc = model.encode_molecule(m_ids, m_msk)

                p_proj, m_proj = model._project_tokens(p_enc, m_enc)
                ps_proj, _ = model._project_tokens(ps_enc, m_enc)

            # Manual attention in float32 for precision
            pm_exp = p_msk.expand(n_mols, -1)
            psm_exp = ps_msk.expand(n_mols, -1)
            out_true = _manual_attention_weights(model.fusion, p_proj.float(), m_proj.float(), pm_exp, m_msk)
            out_swap = _manual_attention_weights(model.fusion, ps_proj.float(), m_proj.float(), psm_exp, m_msk)

            # Verify exact score match vs saved eval_step00005262.npz
            cp = masked_pool(out_true["fused_p"], pm_exp, "mean")
            cm = masked_pool(out_true["fused_m"], m_msk, "cls")
            pred_rank = model.ranking_head(torch.cat([cp, cm], dim=-1)).cpu().numpy()
            err = float(np.max(np.abs(pred_rank - gdf["saved_ranking_score"].to_numpy())))
            max_abs_err = max(max_abs_err, err)

            # 1) Molecule -> Protein attention (alpha_mp: [N, Lm, Lp, H])
            # ESM2 tokens: index 0 = <cls>, indices 1..L_seq = residues 0..L_seq-1, index L_seq+1 = <eos>
            L_seq = len(seq)
            assert lp == L_seq + 2, f"Unexpected ESM2 length {lp} vs {L_seq}+2"
            alpha_mp_mean = out_true["alpha_mp"].mean(dim=-1)  # [N, Lm, Lp]

            # Build pocket masks over token indices 1..L_seq (exclude BOS=0 and EOS=lp-1)
            sites0 = uni_sites[acc]["site_positions_0idx"]
            pocket_tok = torch.zeros(lp, dtype=torch.bool, device=device)
            pocket_win5_tok = torch.zeros(lp, dtype=torch.bool, device=device)
            for pos0 in sites0:
                if 0 <= pos0 < L_seq:
                    pocket_tok[pos0 + 1] = True
                    for d in range(-5, 6):
                        if 0 <= pos0 + d < L_seq:
                            pocket_win5_tok[pos0 + d + 1] = True
            res_mask = torch.zeros(lp, dtype=torch.bool, device=device)
            res_mask[1 : L_seq + 1] = True

            # CLS row (token 0)
            cls_attn = alpha_mp_mean[:, 0, :]  # [N, Lp]
            ent_cls = -(cls_attn.clamp_min(1e-12) * cls_attn.clamp_min(1e-12).log()).sum(dim=-1) / math.log(lp)
            mp_cls_norm_entropies.append(float(ent_cls.mean().item()))
            mp_cls_special_mass.append(float((cls_attn[:, 0] + cls_attn[:, lp - 1]).mean().item()))

            # Renormalize over residues 1..L_seq to test pocket enrichment cleanly
            cls_res = cls_attn[:, res_mask]
            cls_res_norm = cls_res / cls_res.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p_base = float(pocket_tok[res_mask].float().mean().item())
            p5_base = float(pocket_win5_tok[res_mask].float().mean().item())
            if p_base > 0:
                mp_cls_pocket_enrich.append(float(cls_res_norm[:, pocket_tok[res_mask]].sum(dim=-1).mean().item()) / p_base)
            if p5_base > 0:
                mp_cls_pocket_win5_enrich.append(float(cls_res_norm[:, pocket_win5_tok[res_mask]].sum(dim=-1).mean().item()) / p5_base)

            # Non-CLS content atom tokens (exclude token 0 and last valid token=EOS)
            m_lens = m_msk.sum(dim=1)  # [N]
            atom_ent_list, atom_spec_list, atom_p_list, atom_p5_list = [], [], [], []
            for j in range(n_mols):
                lj = int(m_lens[j].item())
                if lj <= 2:
                    continue
                aa = alpha_mp_mean[j, 1 : lj - 1, :]  # [n_atoms, Lp]
                e = -(aa.clamp_min(1e-12) * aa.clamp_min(1e-12).log()).sum(dim=-1) / math.log(lp)
                atom_ent_list.append(float(e.mean().item()))
                atom_spec_list.append(float((aa[:, 0] + aa[:, lp - 1]).mean().item()))
                aa_res = aa[:, res_mask]
                aa_res = aa_res / aa_res.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                if p_base > 0:
                    atom_p_list.append(float(aa_res[:, pocket_tok[res_mask]].sum(dim=-1).mean().item()) / p_base)
                if p5_base > 0:
                    atom_p5_list.append(float(aa_res[:, pocket_win5_tok[res_mask]].sum(dim=-1).mean().item()) / p5_base)
            if atom_ent_list:
                mp_atom_norm_entropies.append(float(np.mean(atom_ent_list)))
                mp_atom_special_mass.append(float(np.mean(atom_spec_list)))
                if atom_p_list:
                    mp_atom_pocket_enrich.append(float(np.mean(atom_p_list)))
                if atom_p5_list:
                    mp_atom_pocket_win5_enrich.append(float(np.mean(atom_p5_list)))

            # Within-assay cosine similarity of CLS->protein attention profiles across distinct molecules
            cls_u = torch.nn.functional.normalize(cls_attn, dim=-1)
            sim_mat = cls_u @ cls_u.T
            iu = torch.triu_indices(n_mols, n_mols, offset=1, device=device)
            mp_within_assay_cos.append(float(sim_mat[iu[0], iu[1]].mean().item()))

            # 2) Protein -> Molecule attention (alpha_pm: [N, Lp, Lm, H])
            alpha_pm_mean = out_true["alpha_pm"].mean(dim=-1)  # [N, Lp, Lm]
            pm_e_list, pm_c_list, pm_eos_list = [], [], []
            for j in range(n_mols):
                lj = int(m_lens[j].item())
                if lj <= 2:
                    continue
                pmj = alpha_pm_mean[j, :, :lj]  # [Lp, lj]
                ej = -(pmj.clamp_min(1e-12) * pmj.clamp_min(1e-12).log()).sum(dim=-1) / math.log(lj)
                pm_e_list.append(float(ej.mean().item()))
                pm_c_list.append(float(pmj[:, 0].mean().item()))
                pm_eos_list.append(float(pmj[:, lj - 1].mean().item()))
            if pm_e_list:
                pm_norm_entropies.append(float(np.mean(pm_e_list)))
                pm_cls_mass.append(float(np.mean(pm_c_list)))
                pm_eos_mass.append(float(np.mean(pm_eos_list)))

            # 3) Cross-attention vs residual & self-attention norm ratios
            p_res_norm = p_proj.float().norm(dim=-1).mean().item()
            p_cross_norm = out_true["p_cross"].norm(dim=-1).mean().item()
            p_self_norm = out_true["p_self"].norm(dim=-1).mean().item()
            m_res_norm = m_proj.float().norm(dim=-1).mean().item()
            m_cross_norm = out_true["m_cross"].norm(dim=-1).mean().item()
            m_self_norm = out_true["m_self"].norm(dim=-1).mean().item()
            p_cross_vs_res_ratio.append(p_cross_norm / max(p_res_norm, 1e-8))
            p_cross_vs_self_ratio.append(p_cross_norm / max(p_self_norm, 1e-8))
            m_cross_vs_res_ratio.append(m_cross_norm / max(m_res_norm, 1e-8))
            m_cross_vs_self_ratio.append(m_cross_norm / max(m_self_norm, 1e-8))

            # How much does mean-pooled fused_protein vary across the assay's different molecules?
            cp_var = float(cp.var(dim=0, unbiased=False).sum().item())
            cp_norm2 = float(cp.norm(dim=-1).pow(2).mean().item())
            prot_mean_mol_variance_ratio.append(cp_var / max(cp_norm2, 1e-8))

            # 4) Post-fusion molecule CLS vs content-mean perturbation under protein swap
            m_content_mask = m_msk.bool().clone()
            m_content_mask[:, 0] = False
            for j in range(n_mols):
                lj = int(m_lens[j].item())
                if lj > 1:
                    m_content_mask[j, lj - 1] = False
            cls_t = out_true["fused_m"][:, 0, :]
            cls_s = out_swap["fused_m"][:, 0, :]
            mean_t = masked_pool(out_true["fused_m"], m_content_mask, "mean")
            mean_s = masked_pool(out_swap["fused_m"], m_content_mask, "mean")

            mol_cls_swap_rel_diff.append(float(((cls_t - cls_s).norm(dim=-1) / cls_t.norm(dim=-1).clamp_min(1e-8)).mean().item()))
            mol_mean_swap_rel_diff.append(float(((mean_t - mean_s).norm(dim=-1) / mean_t.norm(dim=-1).clamp_min(1e-8)).mean().item()))
            mol_cls_swap_cos.append(float(torch.nn.functional.cosine_similarity(cls_t, cls_s, dim=-1).mean().item()))
            mol_mean_swap_cos.append(float(torch.nn.functional.cosine_similarity(mean_t, mean_s, dim=-1).mean().item()))

    def _stats(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
            "n": int(len(arr)),
        }

    summary = {
        "checkpoint": str(M012_CKPT_EP6),
        "assays_audited": len(selected_groups),
        "targets_audited": len(per_target_cnt),
        "pairs_audited": int(len(sub_df)),
        "max_abs_score_diff_vs_saved_npz": max_abs_err,
        "elapsed_seconds": time.time() - t0,
        "mol_to_prot_attention": {
            "cls_normalized_entropy": _stats(mp_cls_norm_entropies),
            "atom_normalized_entropy": _stats(mp_atom_norm_entropies),
            "cls_bos_eos_mass": _stats(mp_cls_special_mass),
            "atom_bos_eos_mass": _stats(mp_atom_special_mass),
            "cls_exact_pocket_enrichment_ratio": _stats(mp_cls_pocket_enrich),
            "cls_pocket_win5_enrichment_ratio": _stats(mp_cls_pocket_win5_enrich),
            "atom_exact_pocket_enrichment_ratio": _stats(mp_atom_pocket_enrich),
            "atom_pocket_win5_enrichment_ratio": _stats(mp_atom_pocket_win5_enrich),
            "cls_within_assay_ligand_cosine": _stats(mp_within_assay_cos),
        },
        "prot_to_mol_attention": {
            "normalized_entropy": _stats(pm_norm_entropies),
            "mol_cls_token_mass": _stats(pm_cls_mass),
            "mol_eos_token_mass": _stats(pm_eos_mass),
        },
        "fusion_norm_ratios": {
            "protein_cross_over_residual": _stats(p_cross_vs_res_ratio),
            "protein_cross_over_self": _stats(p_cross_vs_self_ratio),
            "molecule_cross_over_residual": _stats(m_cross_vs_res_ratio),
            "molecule_cross_over_self": _stats(m_cross_vs_self_ratio),
            "pooled_protein_variance_over_norm2_within_assay": _stats(prot_mean_mol_variance_ratio),
        },
        "molecule_pooling_protein_swap_sensitivity": {
            "cls_relative_l2_change": _stats(mol_cls_swap_rel_diff),
            "content_mean_relative_l2_change": _stats(mol_mean_swap_rel_diff),
            "cls_cosine_true_vs_swap": _stats(mol_cls_swap_cos),
            "content_mean_cosine_true_vs_swap": _stats(mol_mean_swap_cos),
        },
    }
    write_json(DEST / "part1b_attention_pooling_audit.json", summary)
    print(f"[Diag 1b] Done in {summary['elapsed_seconds']:.1f}s! max_abs_err={max_abs_err:.5f}", flush=True)
    print(
        f"[Diag 1b] mol->prot CLS norm_entropy={summary['mol_to_prot_attention']['cls_normalized_entropy']['mean']:.3f}, "
        f"pocket_enrich={summary['mol_to_prot_attention']['cls_exact_pocket_enrichment_ratio']['mean']:.3f}x, "
        f"win5_enrich={summary['mol_to_prot_attention']['cls_pocket_win5_enrichment_ratio']['mean']:.3f}x, "
        f"within_assay_cos={summary['mol_to_prot_attention']['cls_within_assay_ligand_cosine']['mean']:.4f}",
        flush=True,
    )
    print(
        f"[Diag 1b] prot->mol norm_entropy={summary['prot_to_mol_attention']['normalized_entropy']['mean']:.3f}, "
        f"CLS_mass={summary['prot_to_mol_attention']['mol_cls_token_mass']['mean']:.3f}, "
        f"swap_rel_diff CLS={summary['molecule_pooling_protein_swap_sensitivity']['cls_relative_l2_change']['mean']:.3f} "
        f"vs content_mean={summary['molecule_pooling_protein_swap_sensitivity']['content_mean_relative_l2_change']['mean']:.3f}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["1a", "1b", "all"], default="all")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.part in ("1a", "all"):
        run_part1a()
    if args.part in ("1b", "all"):
        run_part1b(args.gpu)


if __name__ == "__main__":
    main()
