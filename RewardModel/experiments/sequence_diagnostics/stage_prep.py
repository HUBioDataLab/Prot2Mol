"""Prep for Stages 1-3 on the 100k Split B cohort:
  1. `msa`    - Fetch UniRef30 MSAs via https://api.colabfold.com for the 160 cohort targets,
                compute compact per-residue conservation (JSD, Shannon, non-gap, 20-AA PSSM),
                discard raw a3m tarballs (< 10 MB total), and verify JSD AUROC on UniProt sites.
  2. `tokens` - Cache untruncated ESM2-150M per-residue tokens (~145 MB) and MoLFormer-XL
                all-content-token ragged fp16 tensors (~5-7 GB) on GPU 0/3 for ultra-fast
                Stages 1-3 ablations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
import os
import random
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from sklearn.metrics import roc_auc_score

from common import (
    MODEL_SNAPSHOTS,
    OUT_ROOT,
    assert_gpu_free,
    setup_offline_env,
    write_json,
)

DIAG2_DIR = OUT_ROOT / "diag2"
STAGE_DIR = OUT_ROOT / "stage1_3"

# Standard 20 amino acids + BLOSUM62 background frequencies (for Capra & Singh 2007 JSD)
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA20)}
BLOSUM62_BG = np.array(
    [
        0.074, 0.025, 0.054, 0.054, 0.047,
        0.074, 0.026, 0.068, 0.058, 0.099,
        0.025, 0.045, 0.039, 0.034, 0.052,
        0.057, 0.051, 0.073, 0.013, 0.032,
    ],
    dtype=np.float64,
)
BLOSUM62_BG = BLOSUM62_BG / BLOSUM62_BG.sum()


def _colabfold_mmseqs2_batch(
    seqs: List[str],
    tmp_dir: Path,
    *,
    host_url: str = "https://api.colabfold.com",
    mode: str = "all",
    max_wait_s: float = 180.0,
) -> List[str]:
    """Minimal self-contained ColabFold MMseqs2 API client (UniRef30 mode='all') with timeout guard."""
    headers = {"User-Agent": "boltz"}
    N = 101
    query = "".join(f">{N + i}\n{s}\n" for i, s in enumerate(seqs))

    def _safe_json(r: requests.Response) -> Dict[str, Any]:
        try:
            return r.json()
        except Exception:
            return {"status": "INVALID", "raw": r.text[:160]}

    def _submit() -> Dict[str, Any]:
        for attempt in range(5):
            try:
                r = requests.post(
                    f"{host_url}/ticket/msa",
                    data={"q": query, "mode": mode},
                    timeout=15.0,
                    headers=headers,
                )
                return _safe_json(r)
            except Exception as exc:
                if attempt == 4:
                    raise RuntimeError(f"ColabFold submit failed: {exc}") from exc
                time.sleep(4 + random.randint(0, 3))
        return {"status": "ERROR"}

    def _status(job_id: str) -> Dict[str, Any]:
        for attempt in range(5):
            try:
                r = requests.get(f"{host_url}/ticket/{job_id}", timeout=15.0, headers=headers)
                return _safe_json(r)
            except Exception as exc:
                if attempt == 4:
                    raise RuntimeError(f"ColabFold status failed: {exc}") from exc
                time.sleep(4 + random.randint(0, 3))
        return {"status": "ERROR"}

    t_start = time.time()
    out = _submit()
    rl_retries = 0
    while out.get("status") in ("UNKNOWN", "RATELIMIT"):
        rl_retries += 1
        if rl_retries > 20 or (time.time() - t_start) > max_wait_s:
            raise RuntimeError(f"ColabFold submit timeout/ratelimit: {out}")
        time.sleep(5 + random.randint(0, 5))
        out = _submit()
    if out.get("status") in ("ERROR", "MAINTENANCE", "INVALID") or "id" not in out:
        raise RuntimeError(f"ColabFold API error: {out}")

    job_id = out["id"]
    while out.get("status") in ("UNKNOWN", "RUNNING", "PENDING"):
        if (time.time() - t_start) > max_wait_s:
            raise RuntimeError(f"ColabFold job {job_id} timed out after {max_wait_s:.0f}s (status={out.get('status')})")
        time.sleep(4 + random.randint(0, 3))
        out = _status(job_id)
    if out.get("status") != "COMPLETE":
        raise RuntimeError(f"ColabFold job {job_id} failed: {out}")

    tmp_dir.mkdir(parents=True, exist_ok=True)
    tgz = tmp_dir / "out.tar.gz"
    for attempt in range(5):
        try:
            r = requests.get(f"{host_url}/result/download/{job_id}", timeout=60.0, headers=headers)
            tgz.write_bytes(r.content)
            break
        except Exception as exc:
            if attempt == 4:
                raise RuntimeError(f"ColabFold download failed: {exc}") from exc
            time.sleep(4)

    with tarfile.open(tgz) as tf:
        tf.extract("uniref.a3m", path=tmp_dir)

    a3m_map: Dict[int, List[str]] = {}
    cur_id = None
    expect_header = True
    with (tmp_dir / "uniref.a3m").open("r", errors="ignore") as f:
        for line in f:
            if not line:
                continue
            if "\x00" in line:
                line = line.replace("\x00", "")
                expect_header = True
            if line.startswith(">") and expect_header:
                try:
                    cur_id = int(line[1:].strip().split()[0])
                except ValueError:
                    pass
                expect_header = False
                a3m_map.setdefault(cur_id, [])
            if cur_id is not None:
                a3m_map[cur_id].append(line)

    return ["".join(a3m_map.get(N + i, [])) for i in range(len(seqs))]


def _parse_a3m_conservation(a3m_text: str, query_seq: str, max_seqs: int = 512) -> Tuple[np.ndarray, int]:
    """Return per-residue features [L, 23] = [jsd, shannon, non_gap, pssm_20] and depth."""
    L = len(query_seq)
    if not a3m_text.strip():
        out = np.zeros((L, 23), dtype=np.float32)
        return out, 0

    seqs: List[str] = []
    cur: List[str] = []
    for line in a3m_text.splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
                cur = []
                if len(seqs) >= max_seqs:
                    break
        else:
            # Strip lowercase insertion letters in A3M format -> exact alignment to query length L
            cleaned = "".join(c for c in line.strip() if not c.islower())
            cur.append(cleaned)
    if cur and len(seqs) < max_seqs:
        seqs.append("".join(cur))

    valid = [s for s in seqs if len(s) == L]
    depth = len(valid)
    if depth == 0:
        return np.zeros((L, 23), dtype=np.float32), 0

    # Vectorized ASCII column count over 20 standard AAs + gap
    mat = np.frombuffer("".join(valid).encode("ascii", errors="replace"), dtype=np.uint8).reshape(depth, L)
    counts = np.zeros((L, 20), dtype=np.float64)
    for idx, ch in enumerate(AA20):
        counts[:, idx] = (mat == ord(ch)).sum(axis=0)
    gap_counts = (mat == ord("-")).sum(axis=0).astype(np.float64)
    non_gap = 1.0 - (gap_counts / float(depth))

    # Residue distribution with tiny pseudocount
    aa_total = counts.sum(axis=1, keepdims=True)
    p = (counts + 1e-4 * BLOSUM62_BG[None, :]) / (aa_total + 1e-4)

    # 1) Normalized inverse Shannon entropy weighted by non-gap occupancy
    H = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=1)
    shannon_cons = np.clip(non_gap * (1.0 - H / math.log(20.0)), 0.0, 1.0)

    # 2) Capra & Singh (2007) Jensen-Shannon Divergence against BLOSUM62 background
    m = 0.5 * (p + BLOSUM62_BG[None, :])
    kl_pm = (p * np.log(np.clip(p / np.clip(m, 1e-12, 1.0), 1e-12, None))).sum(axis=1)
    kl_qm = (BLOSUM62_BG[None, :] * np.log(np.clip(BLOSUM62_BG[None, :] / np.clip(m, 1e-12, 1.0), 1e-12, None))).sum(axis=1)
    jsd = 0.5 * (kl_pm + kl_qm) / math.log(2.0)  # normalized in [0, 1]
    jsd_cons = np.clip(non_gap * jsd, 0.0, 1.0)

    feats = np.concatenate(
        [
            jsd_cons[:, None],
            shannon_cons[:, None],
            non_gap[:, None],
            p,
        ],
        axis=1,
    ).astype(np.float32)
    return feats, depth


def _fetch_single_protein_msa(tid: str, seq: str, work_dir: Path) -> Tuple[np.ndarray, int]:
    """Fetch conservation for a single protein, chunking cleanly if L > 1600."""
    L = len(seq)
    if L <= 1600:
        a3m = _colabfold_mmseqs2_batch([seq], work_dir, mode="all", max_wait_s=180.0)[0]
        return _parse_a3m_conservation(a3m, seq, max_seqs=512)

    win, stride = 1200, 1000
    acc = np.zeros((L, 23), dtype=np.float64)
    cnt = np.zeros((L, 1), dtype=np.float64)
    depths: List[int] = []
    pos = 0
    wi = 0
    while pos < L:
        end = min(pos + win, L)
        sub = seq[pos:end]
        wdir = work_dir / f"win_{wi}"
        try:
            a3m = _colabfold_mmseqs2_batch([sub], wdir, mode="all", max_wait_s=180.0)[0]
            f_w, d_w = _parse_a3m_conservation(a3m, sub, max_seqs=512)
        except Exception as exc:
            print(f"  [MSA] Window {wi} ({pos}:{end}) of {tid} failed: {exc}", flush=True)
            f_w, d_w = np.zeros((len(sub), 23), dtype=np.float32), 0
        finally:
            shutil.rmtree(wdir, ignore_errors=True)
        if d_w > 0:
            acc[pos:end] += f_w
            cnt[pos:end] += 1.0
        depths.append(d_w)
        if end == L:
            break
        pos += stride
        wi += 1
    feats = (acc / np.maximum(cnt, 1.0)).astype(np.float32)
    return feats, int(max(depths) if depths else 0)


def run_msa(max_workers: int = 3) -> None:
    print("=== [Stage Prep — MSA] Fetching UniRef30 MSAs & computing per-residue conservation ===", flush=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    proteins = pd.read_parquet(DIAG2_DIR / "proteins.parquet")
    uni_sites = json.loads((DIAG2_DIR / "uniprot_cohort.json").read_text())

    per_prot_dir = STAGE_DIR / "msa_per_protein"
    per_prot_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = STAGE_DIR / "_tmp_a3m"
    t0 = time.time()

    # 1) Reuse exact sequence matches from existing read-only archive .a3m files first!
    seq_to_tids: Dict[str, List[str]] = {}
    for row in proteins.itertuples(index=False):
        if not (per_prot_dir / f"{row.target_chembl_id}.npz").exists():
            seq_to_tids.setdefault(row.protein_sequence, []).append(row.target_chembl_id)

    reused = 0
    arch_msa_root = Path("/media/16TB/archive/atabey/boltz-sfft")
    if seq_to_tids and arch_msa_root.exists():
        for p in arch_msa_root.rglob("*.a3m"):
            try:
                with p.open("r", errors="ignore") as f:
                    _ = f.readline()
                    qseq = f.readline().strip()
                if qseq in seq_to_tids:
                    txt = p.read_text(errors="ignore")
                    feats, depth = _parse_a3m_conservation(txt, qseq, max_seqs=512)
                    if depth >= 5:
                        for tid in seq_to_tids.pop(qseq):
                            np.savez_compressed(
                                per_prot_dir / f"{tid}.npz",
                                feats=feats.astype(np.float16),
                                depth=np.int32(depth),
                            )
                            reused += 1
            except Exception:
                continue
    if reused:
        print(f"[MSA] Reused {reused} exact-match MSAs from read-only archive in {time.time()-t0:.1f}s!", flush=True)

    missing = []
    for row in proteins.itertuples(index=False):
        out_f = per_prot_dir / f"{row.target_chembl_id}.npz"
        if not out_f.exists():
            missing.append((int(row.prot_index), row.target_chembl_id, row.protein_sequence))

    print(f"[MSA] {len(proteins) - len(missing)}/{len(proteins)} cached; fetching {len(missing)} via ColabFold (workers={max_workers})...", flush=True)

    # Pack sequences into residue-capped mini-batches (<= 1100 aa, <= 3 seqs); long seqs (> 1100 aa) go solo!
    batches: List[List[Tuple[int, str, str]]] = []
    cur_batch: List[Tuple[int, str, str]] = []
    cur_res = 0
    for item in sorted(missing, key=lambda x: len(x[2])):
        L = len(item[2])
        if L > 1100:
            if cur_batch:
                batches.append(cur_batch)
                cur_batch, cur_res = [], 0
            batches.append([item])
        else:
            if cur_batch and (cur_res + L > 1100 or len(cur_batch) >= 3):
                batches.append(cur_batch)
                cur_batch, cur_res = [], 0
            cur_batch.append(item)
            cur_res += L
    if cur_batch:
        batches.append(cur_batch)

    def _process_batch(bi: int, batch: List[Tuple[int, str, str]]) -> List[Tuple[str, int]]:
        bdir = tmp_root / f"batch_{bi}"
        done_info: List[Tuple[str, int]] = []
        try:
            if len(batch) == 1 and len(batch[0][2]) > 1600:
                _, tid, seq = batch[0]
                feats, depth = _fetch_single_protein_msa(tid, seq, bdir)
                np.savez_compressed(per_prot_dir / f"{tid}.npz", feats=feats.astype(np.float16), depth=np.int32(depth))
                done_info.append((tid, depth))
            else:
                seqs = [s for _, _, s in batch]
                try:
                    a3ms = _colabfold_mmseqs2_batch(seqs, bdir, mode="all", max_wait_s=180.0)
                    for (_pi, tid, seq), a3m in zip(batch, a3ms):
                        feats, depth = _parse_a3m_conservation(a3m, seq, max_seqs=512)
                        np.savez_compressed(per_prot_dir / f"{tid}.npz", feats=feats.astype(np.float16), depth=np.int32(depth))
                        done_info.append((tid, depth))
                except Exception as exc:
                    print(f"  [MSA] Mini-batch {bi} ({[t for _, t, _ in batch]}) failed ({exc}); solo fallback...", flush=True)
                    for k, (_pi, tid, seq) in enumerate(batch):
                        try:
                            feats, depth = _fetch_single_protein_msa(tid, seq, bdir / f"solo_{k}")
                        except Exception as exc2:
                            print(f"  [MSA] Solo {tid} (L={len(seq)}) failed: {exc2}", flush=True)
                            feats, depth = np.zeros((len(seq), 23), dtype=np.float32), 0
                        np.savez_compressed(per_prot_dir / f"{tid}.npz", feats=feats.astype(np.float16), depth=np.int32(depth))
                        done_info.append((tid, depth))
        finally:
            shutil.rmtree(bdir, ignore_errors=True)
        return done_info

    completed = len(proteins) - len(missing)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_process_batch, bi, b) for bi, b in enumerate(batches)]
        for fut in as_completed(futs):
            res = fut.result()
            completed += len(res)
            if completed % 10 < len(res) or completed == len(proteins):
                depths_str = ", ".join(f"{t}:{d}" for t, d in res)
                print(
                    f"  [MSA] {completed}/{len(proteins)} done ({time.time()-t0:.1f}s) last=[{depths_str}]",
                    flush=True,
                )
    shutil.rmtree(tmp_root, ignore_errors=True)

    # Pack into single contiguous ragged array aligned with proteins.parquet!
    all_feats = []
    offsets = [0]
    depths = []
    has_msa = []
    jsd_aucs = []
    shannon_aucs = []

    for row in proteins.itertuples(index=False):
        z = np.load(per_prot_dir / f"{row.target_chembl_id}.npz")
        f = z["feats"].astype(np.float16)
        d = int(z["depth"])
        assert f.shape == (len(row.protein_sequence), 23), f"Shape mismatch for {row.target_chembl_id}"
        all_feats.append(f)
        offsets.append(offsets[-1] + len(row.protein_sequence))
        depths.append(d)
        has_msa.append(d >= 5)

        # Sanity check: how well does raw MSA conservation alone predict UniProt Binding/Active sites?
        info = uni_sites.get(row.protein_accession, {})
        if d >= 5 and info.get("exact_seq_match") and len(info.get("site_positions_0idx", [])) >= 2:
            y_site = np.zeros(len(row.protein_sequence), dtype=np.int32)
            for p0 in info["site_positions_0idx"]:
                if 0 <= p0 < len(y_site):
                    y_site[p0] = 1
            if 0 < y_site.sum() < len(y_site):
                jsd_aucs.append(float(roc_auc_score(y_site, f[:, 0].astype(np.float32))))
                shannon_aucs.append(float(roc_auc_score(y_site, f[:, 1].astype(np.float32))))

    flat_msa = np.concatenate(all_feats, axis=0)  # [sum(L_p), 23], fp16
    np.save(STAGE_DIR / "prot_msa_feats.npy", flat_msa)
    np.save(STAGE_DIR / "prot_msa_offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(STAGE_DIR / "prot_msa_depths.npy", np.array(depths, dtype=np.int32))
    np.save(STAGE_DIR / "prot_has_msa.npy", np.array(has_msa, dtype=bool))
    shutil.rmtree(per_prot_dir, ignore_errors=True)

    summary = {
        "n_proteins": len(proteins),
        "n_with_msa_depth_ge5": int(sum(has_msa)),
        "median_msa_depth": float(np.median(depths)),
        "min_msa_depth": int(min(depths)),
        "total_residues": int(flat_msa.shape[0]),
        "disk_mb": float(flat_msa.nbytes / 1e6),
        "sanity_uniprot_site_auroc_jsd_mean": float(np.mean(jsd_aucs)) if jsd_aucs else None,
        "sanity_uniprot_site_auroc_jsd_median": float(np.median(jsd_aucs)) if jsd_aucs else None,
        "sanity_uniprot_site_auroc_shannon_mean": float(np.mean(shannon_aucs)) if shannon_aucs else None,
        "sanity_targets_checked": len(jsd_aucs),
        "elapsed_seconds": time.time() - t0,
    }
    write_json(STAGE_DIR / "msa_summary.json", summary)
    print("[MSA] Complete!", json.dumps(summary, indent=2), flush=True)


def run_tokens(gpu: int, max_mol_tokens: int = 128) -> None:
    print(f"=== [Stage Prep — Tokens] Caching ESM2-150M per-residue + MoLFormer-XL all-tokens (GPU {gpu}) ===", flush=True)
    assert_gpu_free(gpu)
    setup_offline_env()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu), f"Launch with CUDA_VISIBLE_DEVICES={gpu}"
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from diag2_extract import _encode_residue_embeddings_sliding

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    # 1. Untruncated ESM2-150M per-residue embeddings + UniProt binding/active-site masks
    t0 = time.time()
    proteins = pd.read_parquet(DIAG2_DIR / "proteins.parquet")
    uni_sites = json.loads((DIAG2_DIR / "uniprot_cohort.json").read_text())

    p_snap = str(MODEL_SNAPSHOTS["esm2_150m"])
    p_tok = AutoTokenizer.from_pretrained(p_snap, local_files_only=True)
    p_mod = AutoModel.from_pretrained(p_snap, add_pooling_layer=False, local_files_only=True).eval().to(device)

    prot_chunks = []
    prot_means = []
    prot_offsets = [0]
    site_masks = []
    has_site = []

    with torch.inference_mode():
        for row in proteins.itertuples(index=False):
            _, full_res = _encode_residue_embeddings_sliding(
                p_mod, p_tok, row.protein_sequence, family="esm", device=device
            )
            L = len(row.protein_sequence)
            assert full_res.shape == (L, 640)
            prot_chunks.append(full_res.astype(np.float16))
            prot_means.append(full_res.mean(axis=0).astype(np.float32))
            prot_offsets.append(prot_offsets[-1] + L)

            info = uni_sites.get(row.protein_accession, {})
            ok = bool(info.get("exact_seq_match") and len(info.get("site_positions_0idx", [])) >= 2)
            sm = np.zeros(L, dtype=np.uint8)
            if ok:
                for p0 in info["site_positions_0idx"]:
                    if 0 <= p0 < L:
                        sm[p0] = 1
            site_masks.append(sm)
            has_site.append(ok and sm.sum() > 0)

    flat_prot = np.concatenate(prot_chunks, axis=0)  # [sum(L_p), 640] fp16
    flat_site = np.concatenate(site_masks, axis=0)   # [sum(L_p)] uint8
    np.save(STAGE_DIR / "prot_tokens_esm150.npy", flat_prot)
    np.save(STAGE_DIR / "prot_mean_esm150.npy", np.stack(prot_means, axis=0))
    np.save(STAGE_DIR / "prot_offsets.npy", np.array(prot_offsets, dtype=np.int64))
    np.save(STAGE_DIR / "prot_site_mask.npy", flat_site)
    np.save(STAGE_DIR / "prot_has_site.npy", np.array(has_site, dtype=bool))
    del p_mod, p_tok
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"  [ESM2-150M] Cached {len(proteins)} proteins ({flat_prot.shape[0]:,} residues, "
        f"{flat_prot.nbytes/1e6:.1f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )

    # 2. MoLFormer-XL ALL non-special content tokens (canonical SMILES, ragged fp16)
    t1 = time.time()
    mols = pd.read_parquet(DIAG2_DIR / "molecules.parquet")
    n_mol = len(mols)
    smi_texts = mols["canonical_smiles"].tolist()

    mf_snap = str(MODEL_SNAPSHOTS["molformer_xl"])
    mf_tok = AutoTokenizer.from_pretrained(mf_snap, trust_remote_code=True, local_files_only=True)
    mf_cfg = AutoConfig.from_pretrained(mf_snap, trust_remote_code=True, local_files_only=True)
    mf_cfg.deterministic_eval = True
    mf_mod = AutoModel.from_pretrained(mf_snap, config=mf_cfg, trust_remote_code=True, local_files_only=True).eval().to(device)

    # First pass: compute exact content token counts (capped at max_mol_tokens) to preallocate contiguous memmap
    print(f"  [MoLFormer-XL] Counting tokens for {n_mol:,} molecules...", flush=True)
    raw_enc = mf_tok(smi_texts, add_special_tokens=True, truncation=True, max_length=202, return_special_tokens_mask=True)
    content_lens = np.empty(n_mol, dtype=np.int32)
    for i, sp in enumerate(raw_enc["special_tokens_mask"]):
        c = sum(1 for x in sp if x == 0)
        content_lens[i] = max(1, min(c, max_mol_tokens))
    mol_offsets = np.zeros(n_mol + 1, dtype=np.int64)
    np.cumsum(content_lens, out=mol_offsets[1:])
    total_toks = int(mol_offsets[-1])
    est_gb = total_toks * 768 * 2 / 1e9
    print(
        f"  [MoLFormer-XL] Total content tokens = {total_toks:,} (mean={content_lens.mean():.1f}, "
        f"p99={np.percentile(content_lens, 99):.0f}, size={est_gb:.2f} GB fp16)",
        flush=True,
    )
    assert est_gb < 15.0, f"Refusing oversized cache: {est_gb:.2f} GB"

    mol_tok_mmap = np.lib.format.open_memmap(
        STAGE_DIR / "mol_tokens_molformer.npy",
        mode="w+",
        dtype=np.float16,
        shape=(total_toks, 768),
    )
    mol_mean_arr = np.empty((n_mol, 768), dtype=np.float32)

    order = np.argsort(content_lens, kind="stable")
    bs = 256
    with torch.inference_mode():
        for start in range(0, n_mol, bs):
            ix = order[start : start + bs]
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
            h_cpu = h.cpu().numpy()
            c_cpu = content.cpu().numpy()
            for bi, mol_i in enumerate(ix):
                toks = h_cpu[bi][c_cpu[bi]][:max_mol_tokens]
                expected_k = int(content_lens[mol_i])
                if len(toks) != expected_k:
                    toks = toks[:expected_k]
                mol_tok_mmap[mol_offsets[mol_i] : mol_offsets[mol_i + 1]] = toks.astype(np.float16)
                mol_mean_arr[mol_i] = toks.mean(axis=0)
            if (start // bs) % 100 == 0:
                print(f"  [MoLFormer-XL] {min(start + bs, n_mol):,}/{n_mol:,} ({time.time()-t1:.1f}s)", flush=True)
    mol_tok_mmap.flush()
    np.save(STAGE_DIR / "mol_offsets_molformer.npy", mol_offsets)
    np.save(STAGE_DIR / "mol_mean_molformer.npy", mol_mean_arr)

    summary = {
        "n_proteins": len(proteins),
        "total_prot_residues": int(flat_prot.shape[0]),
        "prot_mb": float(flat_prot.nbytes / 1e6),
        "n_molecules": n_mol,
        "total_mol_tokens": total_toks,
        "mean_mol_tokens": float(content_lens.mean()),
        "mol_gb": float(est_gb),
        "elapsed_seconds": time.time() - t0,
    }
    write_json(STAGE_DIR / "tokens_summary.json", summary)
    print("[Tokens] Complete!", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["msa", "tokens"])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.action == "msa":
        run_msa()
    else:
        run_tokens(args.gpu)


if __name__ == "__main__":
    main()
