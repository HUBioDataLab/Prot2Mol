"""Diagnostic #2 — Step A: Build ~100k-molecule Split B cohort & extract cached sequence features.

Strictly reads from archive read-only; writes compact outputs (< 1 GB) to:
  /home/atabey/prot2mol_diagnostics/diag2/

Actions:
  prepare   - Select deterministic ~100k unique-molecule Split B cohort (assay-intact,
              0% molecule/scaffold overlap) + fetch/verify UniProt binding/active sites.
  molecules - Extract SELFormer (CLS + content mean), MoLFormer-XL (SMILES content mean)
              on GPU, plus ECFP4 (2048b) + 18 RDKit 2D descriptors on CPU (ceiling ruler).
  proteins  - Extract ESM2-35M, ESM2-650M, and ProtT5-XL protein representations on GPU:
              trunc1024, untrunc (sliding window), pocket_exact, pocket_win5, and
              3 matched-size random-residue controls.
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from common import (
    DATA_DIR,
    M012_NPZ_EP6,
    MODEL_SNAPSHOTS,
    OUT_ROOT,
    PROT_T5_MT_PREFIX,
    SEED,
    assert_gpu_free,
    fetch_uniprot_binding_sites,
    format_prot_t5_mt,
    format_saprot_seq_only,
    setup_offline_env,
    write_json,
)

DEST = OUT_ROOT / "diag2"


def _murcko_and_canon(smi: str) -> Tuple[str, str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi, f"@@UNPARSEABLE@@{smi}"
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = f"@@ERR@@{canon}"
    return canon, scaf if scaf else "@@ACYCLIC@@"


def _ecfp_and_desc_worker(smi: str) -> Tuple[np.ndarray, np.ndarray]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smi)
    fp = np.zeros(2048, dtype=np.uint8)
    desc = np.zeros(18, dtype=np.float32)
    if mol is None:
        return fp, desc
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
    vals = [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.NumAromaticRings(mol),
        Descriptors.NumAliphaticRings(mol),
        Descriptors.RingCount(mol),
        Descriptors.FractionCSP3(mol),
        mol.GetNumHeavyAtoms(),
        Descriptors.NumHeteroatoms(mol),
        QED.qed(mol),
        Descriptors.BertzCT(mol),
        Descriptors.MolMR(mol),
        Descriptors.LabuteASA(mol),
        float(Chem.GetFormalCharge(mol)),
        Descriptors.NumValenceElectrons(mol),
    ]
    arr = np.asarray([v if np.isfinite(v) else 0.0 for v in vals], dtype=np.float32)
    return fp, arr


def _eligible_assays(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["target_chembl_id", "assay_id"], sort=False)["pchembl_value"].agg(["size", "min", "max"])
    return g[(g["size"] >= 3) & ((g["max"] - g["min"]) >= 0.5)].reset_index()


def prepare(target_unique_mols: int = 100_000) -> Dict[str, Any]:
    print("=== [Diag 2 Prepare] Building deterministic ~100k-molecule Split B cohort ===", flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    cols = [
        "assay_id",
        "target_chembl_id",
        "protein_accession",
        "protein_sequence",
        "protein_length",
        "compound_id",
        "smiles",
        "compound_selfies",
        "pchembl_value",
        "binary_label",
    ]
    tr = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols)
    va = pd.read_parquet(DATA_DIR / "val.parquet", columns=cols)
    tr["pchembl_value"] = tr["pchembl_value"].astype("float32")
    va["pchembl_value"] = va["pchembl_value"].astype("float32")
    tr["group_id"] = tr["target_chembl_id"] + "__" + tr["assay_id"]
    va["group_id"] = va["target_chembl_id"] + "__" + va["assay_id"]

    # Attach exact M012 epoch-6 saved predictions onto va before subsetting
    z = np.load(M012_NPZ_EP6)
    va = va.iloc[z["row_index"]].reset_index(drop=True)
    assert (va["compound_id"].to_numpy() == z["compound_id"]).all()
    va["m012_ranking_score"] = z["ranking_score"]
    va["m012_shuffled_score"] = z["protein_shuffled_score"]
    va["m012_activity_logits"] = z["activity_logits"]
    va["m012_cosine_similarity"] = z["cosine_similarity"]

    etr = _eligible_assays(tr)
    eva = _eligible_assays(va)
    tr_cnt = etr.groupby("target_chembl_id").size()
    va_cnt = eva.groupby("target_chembl_id").size()
    both = pd.DataFrame({"tr_elig": tr_cnt, "va_elig": va_cnt}).dropna()
    both = both[(both["tr_elig"] >= 5) & (both["va_elig"] >= 2)].sort_values(
        ["va_elig", "tr_elig"], ascending=[False, False]
    )

    # Fetch UniProt binding/active sites for top 260 candidate targets
    cand_ids = both.head(260).index.tolist()
    cand_meta = (
        va[va["target_chembl_id"].isin(cand_ids)]
        .drop_duplicates("target_chembl_id")[["target_chembl_id", "protein_accession", "protein_sequence", "protein_length"]]
        .set_index("target_chembl_id")
    )
    acc_to_seq = dict(zip(cand_meta["protein_accession"], cand_meta["protein_sequence"]))
    uni_sites = fetch_uniprot_binding_sites(acc_to_seq, DEST / "uniprot_cohort.json")

    pocket_targets = []
    other_targets = []
    for tid in cand_ids:
        acc = cand_meta.loc[tid, "protein_accession"]
        info = uni_sites.get(acc, {})
        if info.get("exact_seq_match") and len(info.get("site_positions_0idx", [])) >= 2:
            pocket_targets.append(tid)
        else:
            other_targets.append(tid)

    # Select 160 targets: up to 120 pocket-annotated + fill to 160 with top unannotated
    selected_targets = pocket_targets[:120] + other_targets[: max(0, 160 - min(120, len(pocket_targets)))]
    n_pocket_selected = min(120, len(pocket_targets))
    print(f"[Diag 2 Prepare] Selected {len(selected_targets)} targets ({n_pocket_selected} with verified UniProt binding/active sites).", flush=True)

    # Keep ALL eligible validation assays of the selected 160 targets (cap giant >250-ligand val assays? No, keep intact!)
    va_elig_groups = set(
        eva[eva["target_chembl_id"].isin(selected_targets)]["target_chembl_id"]
        + "__"
        + eva[eva["target_chembl_id"].isin(selected_targets)]["assay_id"]
    )
    val_sub = va[va["group_id"].isin(va_elig_groups)].copy().reset_index(drop=True)
    # If val_sub has > 35k unique mols, keep whole assays in deterministic round-robin per target up to 30k unique val mols
    val_mols = set(val_sub["compound_id"].unique())
    if len(val_mols) > 35_000:
        rng = np.random.default_rng(SEED)
        per_t_va = {
            t: list(rng.permutation(sorted(val_sub[val_sub["target_chembl_id"] == t]["group_id"].unique())))
            for t in selected_targets
        }
        kept_va_groups = []
        seen_va_mols = set()
        g_to_mols = val_sub.groupby("group_id")["compound_id"].apply(set).to_dict()
        # First guarantee >=2 val assays per target, then round-robin to 30k unique mols
        for round_i in range(max(len(v) for v in per_t_va.values())):
            for t in selected_targets:
                if round_i < len(per_t_va[t]):
                    gid = per_t_va[t][round_i]
                    if round_i >= 2 and len(seen_va_mols) >= 30_000:
                        continue
                    kept_va_groups.append(gid)
                    seen_va_mols.update(g_to_mols[gid])
        val_sub = val_sub[val_sub["group_id"].isin(set(kept_va_groups))].copy().reset_index(drop=True)
        val_mols = set(val_sub["compound_id"].unique())

    # Round-robin sample WHOLE eligible training assays across selected_targets until total unique mols ~ target_unique_mols
    tr_elig_groups = set(
        etr[etr["target_chembl_id"].isin(selected_targets)]["target_chembl_id"]
        + "__"
        + etr[etr["target_chembl_id"].isin(selected_targets)]["assay_id"]
    )
    tr_cand = tr[tr["group_id"].isin(tr_elig_groups)].copy()
    # Exclude extreme HTS single assays > 500 compounds from swallowing the 100k budget, keep normal medicinal-chem assays
    g_sizes = tr_cand.groupby("group_id").size()
    normal_tr_groups = set(g_sizes[g_sizes <= 300].index)
    tr_cand = tr_cand[tr_cand["group_id"].isin(normal_tr_groups)]
    g_to_mols_tr = tr_cand.groupby("group_id")["compound_id"].apply(set).to_dict()

    rng = np.random.default_rng(SEED)
    per_t_tr = {
        t: list(rng.permutation(sorted(tr_cand[tr_cand["target_chembl_id"] == t]["group_id"].unique())))
        for t in selected_targets
    }
    tr_mol_budget = max(20_000, target_unique_mols - len(val_mols))
    kept_tr_groups: List[str] = []
    seen_tr_mols: set[str] = set()
    max_rounds = max((len(v) for v in per_t_tr.values()), default=0)
    for round_i in range(max_rounds):
        added_any = False
        for t in selected_targets:
            if len(seen_tr_mols) >= tr_mol_budget:
                break
            if round_i < len(per_t_tr[t]):
                gid = per_t_tr[t][round_i]
                kept_tr_groups.append(gid)
                seen_tr_mols.update(g_to_mols_tr[gid])
                added_any = True
        if not added_any or len(seen_tr_mols) >= tr_mol_budget:
            break

    train_sub = tr_cand[tr_cand["group_id"].isin(set(kept_tr_groups))].copy().reset_index(drop=True)

    # Canonical SMILES + Murcko scaffold verification (strict 0% leakage check!)
    all_mols = (
        pd.concat(
            [
                train_sub[["compound_id", "smiles", "compound_selfies"]],
                val_sub[["compound_id", "smiles", "compound_selfies"]],
            ],
            ignore_index=True,
        )
        .drop_duplicates("compound_id")
        .sort_values("compound_id")
        .reset_index(drop=True)
    )
    print(f"[Diag 2 Prepare] Canonicalizing & computing Murcko scaffolds for {len(all_mols):,} unique molecules...", flush=True)
    with Pool(8) as pool:
        canon_scaf = pool.map(_murcko_and_canon, all_mols["smiles"].tolist(), chunksize=1000)
    all_mols["canonical_smiles"] = [c for c, _ in canon_scaf]
    all_mols["scaffold"] = [s for _, s in canon_scaf]
    all_mols["mol_index"] = np.arange(len(all_mols), dtype=np.int64)

    mol_to_idx = all_mols.set_index("compound_id")["mol_index"]
    mol_to_scaf = all_mols.set_index("compound_id")["scaffold"]
    mol_to_csmi = all_mols.set_index("compound_id")["canonical_smiles"]

    tr_cids = set(train_sub["compound_id"].unique())
    va_cids = set(val_sub["compound_id"].unique())
    tr_scafs = set(train_sub["compound_id"].map(mol_to_scaf).unique())
    va_scafs = set(val_sub["compound_id"].map(mol_to_scaf).unique())
    tr_csmi = set(train_sub["compound_id"].map(mol_to_csmi).unique())
    va_csmi = set(val_sub["compound_id"].map(mol_to_csmi).unique())
    assert len(tr_cids & va_cids) == 0, "Compound overlap!"
    assert len(tr_csmi & va_csmi) == 0, "Canonical SMILES overlap!"
    assert len(tr_scafs & va_scafs) == 0, "Scaffold overlap!"

    # Protein table
    proteins = (
        pd.concat(
            [
                train_sub[["target_chembl_id", "protein_accession", "protein_sequence", "protein_length"]],
                val_sub[["target_chembl_id", "protein_accession", "protein_sequence", "protein_length"]],
            ],
            ignore_index=True,
        )
        .drop_duplicates("target_chembl_id")
        .sort_values("target_chembl_id")
        .reset_index(drop=True)
    )
    proteins["prot_index"] = np.arange(len(proteins), dtype=np.int64)
    has_pocket = []
    site_counts = []
    for row in proteins.itertuples(index=False):
        info = uni_sites.get(row.protein_accession, {})
        ok = bool(info.get("exact_seq_match") and len(info.get("site_positions_0idx", [])) >= 2)
        has_pocket.append(ok)
        site_counts.append(len(info.get("site_positions_0idx", [])) if ok else 0)
    proteins["has_verified_pocket"] = has_pocket
    proteins["pocket_site_count"] = site_counts
    prot_to_idx = proteins.set_index("target_chembl_id")["prot_index"]

    # Create internal train-only validation flag (15% of train_sub assays grouped by primary scaffold -> NO peeking at val_sub!)
    train_sub["mol_index"] = train_sub["compound_id"].map(mol_to_idx).astype(np.int64)
    train_sub["prot_index"] = train_sub["target_chembl_id"].map(prot_to_idx).astype(np.int64)
    train_sub["scaffold"] = train_sub["compound_id"].map(mol_to_scaf)
    val_sub["mol_index"] = val_sub["compound_id"].map(mol_to_idx).astype(np.int64)
    val_sub["prot_index"] = val_sub["target_chembl_id"].map(prot_to_idx).astype(np.int64)
    val_sub["scaffold"] = val_sub["compound_id"].map(mol_to_scaf)

    # Assign each training assay an internal split (inner_train vs inner_val) stratified per target, grouped by modal scaffold
    assay_primary_scaf = train_sub.groupby("group_id")["scaffold"].agg(lambda s: s.value_counts().index[0])
    scaf_list = sorted(assay_primary_scaf.unique())
    rng_in = np.random.default_rng(SEED + 7)
    scaf_perm = list(rng_in.permutation(scaf_list))
    inner_val_scafs = set(scaf_perm[: max(1, int(0.15 * len(scaf_perm)))])
    inner_val_groups = set(assay_primary_scaf[assay_primary_scaf.isin(inner_val_scafs)].index)
    train_sub["is_inner_val"] = train_sub["group_id"].isin(inner_val_groups)

    # Drop raw strings from train_sub/val_sub to keep files tiny on disk
    drop_cols = ["protein_sequence", "smiles", "compound_selfies"]
    train_sub.drop(columns=drop_cols).to_parquet(DEST / "train_sub.parquet", index=False)
    val_sub.drop(columns=drop_cols).to_parquet(DEST / "val_sub.parquet", index=False)
    proteins.to_parquet(DEST / "proteins.parquet", index=False)
    all_mols.to_parquet(DEST / "molecules.parquet", index=False)

    summary = {
        "seed": SEED,
        "targets": int(len(proteins)),
        "targets_with_verified_pocket": int(proteins["has_verified_pocket"].sum()),
        "targets_truncated_gt1022": int((proteins["protein_length"] > 1022).sum()),
        "unique_molecules_total": int(len(all_mols)),
        "train_rows": int(len(train_sub)),
        "train_assays": int(train_sub["group_id"].nunique()),
        "train_unique_molecules": int(len(tr_cids)),
        "train_inner_val_rows": int(train_sub["is_inner_val"].sum()),
        "val_rows": int(len(val_sub)),
        "val_assays": int(val_sub["group_id"].nunique()),
        "val_unique_molecules": int(len(va_cids)),
        "val_pocket_target_assays": int(
            val_sub[val_sub["target_chembl_id"].isin(proteins[proteins["has_verified_pocket"]]["target_chembl_id"])]["group_id"].nunique()
        ),
        "compound_overlap": 0,
        "canonical_smiles_overlap": 0,
        "scaffold_overlap": 0,
    }
    write_json(DEST / "cohort_summary.json", summary)
    print("[Diag 2 Prepare] Complete:", summary, flush=True)
    return summary


def extract_molecules(gpu: int) -> None:
    print(f"=== [Diag 2 Molecules] Extracting SELFormer (CLS+mean), MoLFormer-XL, ECFP4+RDKit (GPU {gpu}) ===", flush=True)
    assert_gpu_free(gpu)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu), f"Launch with CUDA_VISIBLE_DEVICES={gpu}"
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    mols = pd.read_parquet(DEST / "molecules.parquet")
    n = len(mols)
    device = torch.device("cuda:0")
    feat_dir = DEST / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    # 1. SELFormer: extract BOTH CLS and content-mean in ONE forward pass!
    t0 = time.time()
    sf_path = str(MODEL_SNAPSHOTS["selformer"])
    sf_tok = AutoTokenizer.from_pretrained(sf_path, local_files_only=True)
    sf_mod = AutoModel.from_pretrained(sf_path, add_pooling_layer=False, local_files_only=True).eval().to(device)
    texts = mols["compound_selfies"].tolist()
    order = np.argsort([len(t) for t in texts], kind="stable")
    sf_cls = np.empty((n, 768), dtype=np.float16)
    sf_mean = np.empty((n, 768), dtype=np.float16)
    bs = 256
    with torch.inference_mode():
        for start in range(0, n, bs):
            ix = order[start : start + bs]
            enc = sf_tok(
                [texts[i] for i in ix],
                padding=True,
                truncation=True,
                max_length=256,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            spec = enc.pop("special_tokens_mask").to(device).bool()
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            content = mask.bool() & ~spec
            # fallback if empty
            empty = ~content.any(dim=1)
            if empty.any():
                content[empty] = mask[empty].bool()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = sf_mod(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            cls_v = h[:, 0, :]
            mean_v = (h * content.unsqueeze(-1)).sum(dim=1) / content.sum(dim=1, keepdim=True).clamp_min(1.0)
            sf_cls[ix] = cls_v.cpu().numpy().astype(np.float16)
            sf_mean[ix] = mean_v.cpu().numpy().astype(np.float16)
            if (start // bs) % 100 == 0:
                print(f"  [SELFormer] {min(start+bs, n):,}/{n:,} ({time.time()-t0:.1f}s)", flush=True)
    np.save(feat_dir / "mol_selformer_cls.npy", sf_cls)
    np.save(feat_dir / "mol_selformer_mean.npy", sf_mean)
    del sf_mod, sf_tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [SELFormer] Saved CLS + mean in {time.time()-t0:.1f}s", flush=True)

    # 2. MoLFormer-XL (canonical non-isomeric SMILES, content-mean)
    t1 = time.time()
    mf_path = str(MODEL_SNAPSHOTS["molformer_xl"])
    mf_tok = AutoTokenizer.from_pretrained(mf_path, trust_remote_code=True, local_files_only=True)
    mf_cfg = AutoConfig.from_pretrained(mf_path, trust_remote_code=True, local_files_only=True)
    mf_cfg.deterministic_eval = True
    mf_mod = AutoModel.from_pretrained(mf_path, config=mf_cfg, trust_remote_code=True, local_files_only=True).eval().to(device)
    smi_texts = mols["canonical_smiles"].tolist()
    order_m = np.argsort([len(t) for t in smi_texts], kind="stable")
    mf_mean = np.empty((n, 768), dtype=np.float16)
    with torch.inference_mode():
        for start in range(0, n, bs):
            ix = order_m[start : start + bs]
            enc = mf_tok(
                [smi_texts[i] for i in ix],
                padding=True,
                truncation=True,
                max_length=202,
                return_special_tokens_mask=True,
                return_tensors="pt",
            )
            spec = enc.pop("special_tokens_mask").to(device).bool()
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            content = mask.bool() & ~spec
            empty = ~content.any(dim=1)
            if empty.any():
                content[empty] = mask[empty].bool()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = mf_mod(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            mean_v = (h * content.unsqueeze(-1)).sum(dim=1) / content.sum(dim=1, keepdim=True).clamp_min(1.0)
            mf_mean[ix] = mean_v.cpu().numpy().astype(np.float16)
            if (start // bs) % 100 == 0:
                print(f"  [MoLFormer-XL] {min(start+bs, n):,}/{n:,} ({time.time()-t1:.1f}s)", flush=True)
    np.save(feat_dir / "mol_molformer_mean.npy", mf_mean)
    del mf_mod, mf_tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [MoLFormer-XL] Saved mean in {time.time()-t1:.1f}s", flush=True)

    # 3. ECFP4 (2048-bit) + 18 RDKit 2D physicochemical descriptors (CPU ceiling ruler)
    t2 = time.time()
    print(f"  [RDKit CPU] Computing ECFP4 + 18 descriptors for {n:,} molecules...", flush=True)
    with Pool(8) as pool:
        res = pool.map(_ecfp_and_desc_worker, smi_texts, chunksize=500)
    ecfp = np.stack([r[0] for r in res], axis=0)  # uint8 [N, 2048]
    desc = np.stack([r[1] for r in res], axis=0)  # float32 [N, 18]
    np.save(feat_dir / "mol_ecfp4.npy", ecfp)
    np.save(feat_dir / "mol_rdkit2d.npy", desc)
    print(f"  [RDKit CPU] Done in {time.time()-t2:.1f}s", flush=True)
    write_json(feat_dir / "molecules_complete.json", {"n_molecules": n, "seconds": time.time() - t0})


def _encode_residue_embeddings_sliding(
    model,
    tokenizer,
    seq: str,
    *,
    family: str,
    device: torch.device,
    max_res_window: int = 1022,
    stride: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (trunc1024_mean [D], full_per_residue [L_seq, D]) in float32."""
    L = len(seq)
    if family == "esm":
        def _run_chunk(chunk_seq: str) -> torch.Tensor:
            enc = tokenizer([chunk_seq], add_special_tokens=True, truncation=False, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state[0].float()
            # ESM2: [BOS, res_0..res_{k-1}, EOS] -> slice [1 : 1+len(chunk_seq)]
            return h[1 : 1 + len(chunk_seq)]
    elif family == "saprot_seq":
        def _run_chunk(chunk_seq: str) -> torch.Tensor:
            txt = format_saprot_seq_only(chunk_seq)
            enc = tokenizer([txt], add_special_tokens=True, truncation=False, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state[0].float()
            # SaProt: [CLS, res0#, res1#, ..., EOS] -> slice [1 : 1+len(chunk_seq)]
            return h[1 : 1 + len(chunk_seq)]
    elif family == "t5_mt":
        prefix_len = len(tokenizer(PROT_T5_MT_PREFIX, add_special_tokens=False)["input_ids"])
        def _run_chunk(chunk_seq: str) -> torch.Tensor:
            txt = format_prot_t5_mt(chunk_seq)
            enc = tokenizer([txt], add_special_tokens=True, truncation=False, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state[0].float()
            # ProtT5-base-MT: [4 prefix tokens, res_0..res_{k-1}, EOS] -> exact per-residue alignment!
            # Some rare tokens could split, verify length or resample cleanly to len(chunk_seq)
            res_h = h[prefix_len : -1]
            if res_h.shape[0] == len(chunk_seq):
                return res_h
            # Interpolate/align strictly if any AA tokenized into >1 subword
            idx = torch.linspace(0, res_h.shape[0] - 1, steps=len(chunk_seq), device=device).long()
            return res_h[idx]
    else:
        raise ValueError(family)

    # First window gives exact trunc1024 representation!
    first_len = min(L, max_res_window)
    h0 = _run_chunk(seq[:first_len])
    trunc_mean = h0.mean(dim=0).cpu().numpy()
    if L <= max_res_window:
        return trunc_mean, h0.cpu().numpy()

    D = h0.shape[-1]
    acc = torch.zeros((L, D), dtype=torch.float32, device=device)
    cnt = torch.zeros((L, 1), dtype=torch.float32, device=device)
    acc[:first_len] += h0
    cnt[:first_len] += 1.0

    pos = stride
    while pos < L:
        end = min(pos + max_res_window, L)
        hc = _run_chunk(seq[pos:end])
        acc[pos:end] += hc
        cnt[pos:end] += 1.0
        if end == L:
            break
        pos += stride
    full_res = (acc / cnt.clamp_min(1.0)).cpu().numpy()
    return trunc_mean, full_res


def extract_proteins(gpu: int) -> None:
    print(f"=== [Diag 2 Proteins] Extracting ESM2-35M, ESM2-650M, ProtT5-XL + Pocket Masks (GPU {gpu}) ===", flush=True)
    assert_gpu_free(gpu)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu), f"Launch with CUDA_VISIBLE_DEVICES={gpu}"
    import json
    from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer

    proteins = pd.read_parquet(DEST / "proteins.parquet")
    uni_sites = json.loads((DEST / "uniprot_cohort.json").read_text())
    n_prot = len(proteins)
    device = torch.device("cuda:0")
    feat_dir = DEST / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    # Precompute pocket exact, pocket win5, and 3 matched random masks per protein (deterministic!)
    rng = np.random.default_rng(SEED + 101)
    masks_meta: List[Dict[str, Any]] = []
    for row in proteins.itertuples(index=False):
        L = len(row.protein_sequence)
        info = uni_sites.get(row.protein_accession, {})
        ok = bool(info.get("exact_seq_match") and len(info.get("site_positions_0idx", [])) >= 2)
        if ok:
            exact_idx = np.array([p for p in info["site_positions_0idx"] if 0 <= p < L], dtype=np.int64)
            win5_set = set()
            for p in exact_idx:
                for d in range(-5, 6):
                    if 0 <= int(p) + d < L:
                        win5_set.add(int(p) + d)
            win5_idx = np.array(sorted(win5_set), dtype=np.int64)
            k = len(win5_idx)
            rand_masks = [np.sort(rng.choice(L, size=k, replace=False)) for _ in range(3)]
        else:
            exact_idx = np.array([], dtype=np.int64)
            win5_idx = np.array([], dtype=np.int64)
            rand_masks = [np.array([], dtype=np.int64) for _ in range(3)]
        masks_meta.append({"ok": ok, "exact": exact_idx, "win5": win5_idx, "rand": rand_masks, "L": L})

    specs = [
        ("esm2_35m", "esm", MODEL_SNAPSHOTS["esm2_35m"]),
        ("esm2_150m", "esm", MODEL_SNAPSHOTS["esm2_150m"]),
        ("saprot_650m_seq", "saprot_seq", MODEL_SNAPSHOTS["saprot_650m"]),
        ("prot_t5_base_mt", "t5_mt", MODEL_SNAPSHOTS["prot_t5_base_mt"]),
    ]
    for name, family, snap_path in specs:
        t0 = time.time()
        print(f"  [{name}] Loading from {snap_path}...", flush=True)
        if family in ("esm", "saprot_seq"):
            tok = AutoTokenizer.from_pretrained(str(snap_path), local_files_only=True)
            mod = AutoModel.from_pretrained(str(snap_path), add_pooling_layer=False, local_files_only=True).eval().to(device)
            dim = int(mod.config.hidden_size)
        else:
            tok = AutoTokenizer.from_pretrained(str(snap_path), local_files_only=True)
            mod = T5EncoderModel.from_pretrained(str(snap_path), local_files_only=True).eval().to(device)
            dim = int(mod.config.d_model)

        out = {
            "trunc1024": np.zeros((n_prot, dim), dtype=np.float32),
            "untrunc": np.zeros((n_prot, dim), dtype=np.float32),
            "pocket_exact": np.zeros((n_prot, dim), dtype=np.float32),
            "pocket_win5": np.zeros((n_prot, dim), dtype=np.float32),
            "random_matched_0": np.zeros((n_prot, dim), dtype=np.float32),
            "random_matched_1": np.zeros((n_prot, dim), dtype=np.float32),
            "random_matched_2": np.zeros((n_prot, dim), dtype=np.float32),
        }
        with torch.inference_mode():
            for i, row in enumerate(proteins.itertuples(index=False)):
                trunc_v, full_res = _encode_residue_embeddings_sliding(
                    mod, tok, row.protein_sequence, family=family, device=device
                )
                out["trunc1024"][i] = trunc_v
                out["untrunc"][i] = full_res.mean(axis=0)
                m = masks_meta[i]
                if m["ok"] and len(m["exact"]) > 0:
                    out["pocket_exact"][i] = full_res[m["exact"]].mean(axis=0)
                    out["pocket_win5"][i] = full_res[m["win5"]].mean(axis=0)
                    for r_i in range(3):
                        out[f"random_matched_{r_i}"][i] = full_res[m["rand"][r_i]].mean(axis=0)
                else:
                    # Fallback to untrunc for non-pocket-annotated targets (never used in pocket-subset eval)
                    out["pocket_exact"][i] = out["untrunc"][i]
                    out["pocket_win5"][i] = out["untrunc"][i]
                    for r_i in range(3):
                        out[f"random_matched_{r_i}"][i] = out["untrunc"][i]
        np.savez(feat_dir / f"prot_{name}.npz", **out)
        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [{name}] Done {n_prot} proteins (dim={dim}) in {time.time()-t0:.1f}s", flush=True)

    write_json(
        feat_dir / "proteins_complete.json",
        {
            "n_proteins": n_prot,
            "n_pocket_verified": sum(1 for m in masks_meta if m["ok"]),
            "median_exact_sites": float(np.median([len(m["exact"]) for m in masks_meta if m["ok"]])),
            "median_win5_sites": float(np.median([len(m["win5"]) for m in masks_meta if m["ok"]])),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "molecules", "proteins"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--target-mols", type=int, default=100_000)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(target_unique_mols=args.target_mols)
    elif args.action == "molecules":
        extract_molecules(args.gpu)
    elif args.action == "proteins":
        extract_proteins(args.gpu)


if __name__ == "__main__":
    main()
