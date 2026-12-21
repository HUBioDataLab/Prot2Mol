"""Shared utilities, paths, GPU guards, UniProt pocket lookup, and native Split B metrics."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# Read-only archive locations on Atum
ARCHIVE_REPO = Path("/media/16TB/archive/atabey/prot2mol-copy-231126/Prot2Mol")
ARCHIVE_STORAGE = Path("/media/16TB/archive/atabey/Prot2Mol/paired-generalization-storage")
DATA_DIR = ARCHIVE_REPO / "dataset/processed/chembl_37/paired_generalization/scaffold_seed42_median"
M012_DIR = ARCHIVE_STORAGE / "RewardModel/outputs/paired_generalization/controlled/runs/full__B__seed42__lr1p0"
M012_CKPT_EP6 = M012_DIR / "checkpoint-5262"
M012_NPZ_EP6 = M012_DIR / "prediction_exports/trajectory/eval_step00005262.npz"
M012_NPZ_EP15 = M012_DIR / "prediction_exports/selected/eval_step00013155.npz"

# Writable diagnostic root on Atum (respecting 150 GB home quota)
OUT_ROOT = Path("/home/atabey/prot2mol_diagnostics")

# Cached HF model snapshot directories (100% offline, zero downloads)
HF_CACHE_MAIN = ARCHIVE_REPO / ".hf_cache/hub"
HF_CACHE_FROZEN = ARCHIVE_REPO / ".cache/frozen_embedding_diagnostics/huggingface/hub"

MODEL_SNAPSHOTS: Dict[str, Path] = {
    "esm2_35m": HF_CACHE_MAIN / "models--facebook--esm2_t12_35M_UR50D/snapshots/6fbf070e65b0b7291e7bbcd451118c216cff79d8",
    "esm2_150m": Path("/home/atabey/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c"),
    "saprot_650m": HF_CACHE_MAIN / "models--westlake-repl--SaProt_650M_AF2/snapshots/d9b9ad00ef61c0990e611b2b43f2231c7de24b38",
    "prot_t5_base_mt": HF_CACHE_FROZEN / "models--Rostlab--prot_t5_base_mt_uniref50/snapshots/3fb12c6025327b105f6f602827a5f66259f334f9",
    "selformer": HF_CACHE_MAIN / "models--HUBioDataLab--SELFormer/snapshots/177d98b158e999a6cb7fc9743dbfe1e8a17c57e5",
    "molformer_xl": HF_CACHE_FROZEN / "models--ibm-research--MoLFormer-XL-both-10pct/snapshots/361063d0ad524ef77cf39b08469f6be770dc550f",
}

PROT_T5_MT_PREFIX = "predict protein ms : "
PROT_T5_MT_SYMBOLS = dict(
    zip(
        "ACDEFGHIKLMNPQRSTVWY",
        ["Ala", "Cys", "Asp", "Glu", "Phe", "Gly", "His", "Ile", "Lys", "Leu", "Met", "Asn", "Pro", "Gln", "Arg", "Ser", "Thr", "Val", "Trp", "Tyr"],
    )
)
PROT_T5_MT_SYMBOLS.update(B="Asx", Z="Glx", U="Sec", O="Pyl", X="Xaa", J="Xaa")


def format_prot_t5_mt(sequence: str) -> str:
    seq = str(sequence).strip().upper()
    return PROT_T5_MT_PREFIX + " ".join(PROT_T5_MT_SYMBOLS.get(c, "Xaa") for c in seq)


def format_saprot_seq_only(sequence: str) -> str:
    """Structure-free single-sequence SaProt input (masked 3Di token '#' per residue)."""
    seq = _NON_STANDARD_AA.sub("X", str(sequence).strip().upper())
    return "".join(f"{c}#" for c in seq)

ALLOWED_GPUS = {0, 3}
SEED = 42
_NON_STANDARD_AA = re.compile(r"[UZOB]")


def setup_offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["HF_HOME"] = str(OUT_ROOT / ".hf_tmp")
    os.environ["HF_MODULES_CACHE"] = str(ARCHIVE_REPO / ".cache/frozen_embedding_diagnostics/huggingface/modules")


def assert_gpu_free(gpu_idx: int, max_used_mib: int = 500) -> None:
    """Strictly verify gpu_idx is in {0, 3} and currently empty before using it."""
    if gpu_idx not in ALLOWED_GPUS:
        raise RuntimeError(f"GPU {gpu_idx} is not in allowed set {sorted(ALLOWED_GPUS)}")
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_idx),
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    mem_s, util_s = [x.strip() for x in out.split(",")]
    mem_mib, util_pct = int(mem_s), int(util_s)
    if mem_mib > max_used_mib or util_pct > 10:
        raise RuntimeError(
            f"Refusing to run on GPU {gpu_idx}: not empty (memory={mem_mib} MiB, util={util_pct}%)"
        )
    print(f"[GPU GUARD] GPU {gpu_idx} verified empty ({mem_mib} MiB, {util_pct}% util).", flush=True)


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def format_prot_t5(sequence: str) -> str:
    cleaned = _NON_STANDARD_AA.sub("X", str(sequence).strip().upper())
    return " ".join(cleaned)


def compute_grouped_ranking_metrics(
    group_ids: Sequence[Any],
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    min_group_size: int = 3,
    min_span: float = 0.5,
    gap_threshold: float = 0.78,
) -> Dict[str, Any]:
    """Native Split B ranking evaluation (float32 label eligibility, exact tie ranks)."""
    y = np.asarray(y_true, dtype=np.float32).astype(np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    g = pd.Series(group_ids)
    indices_by_group = g.groupby(g, sort=False).indices

    rhos: List[float] = []
    weights: List[int] = []
    eligible = 0
    defined = 0
    conc_all = disc_all = ties_all = 0
    conc_gap = disc_gap = ties_gap = 0

    for idx in indices_by_group.values():
        yg = y[idx]
        sg = s[idx]
        n = len(yg)
        if n < min_group_size or (yg.max() - yg.min()) < min_span:
            continue
        eligible += 1
        # Pairwise accuracy (all & gap-filtered)
        if n <= 512:
            dy = yg[:, None] - yg[None, :]
            ds = sg[:, None] - sg[None, :]
            iu = np.triu_indices(n, k=1)
            dy_u = dy[iu]
            ds_u = ds[iu]
            comp = dy_u != 0.0
            if comp.any():
                prod = dy_u[comp] * ds_u[comp]
                conc_all += int((prod > 0).sum())
                disc_all += int((prod < 0).sum())
                ties_all += int((prod == 0).sum())
            gap_mask = np.abs(dy_u) > gap_threshold
            if gap_mask.any():
                prod_g = dy_u[gap_mask] * ds_u[gap_mask]
                conc_gap += int((prod_g > 0).sum())
                disc_gap += int((prod_g < 0).sum())
                ties_gap += int((prod_g == 0).sum())

        if np.ptp(sg) == 0.0 or not np.isfinite(sg).all():
            continue
        ry = rankdata(yg)
        rs = rankdata(sg)
        ry -= ry.mean()
        rs -= rs.mean()
        denom = np.linalg.norm(ry) * np.linalg.norm(rs)
        if denom == 0.0:
            continue
        rhos.append(float((ry @ rs) / denom))
        weights.append(n)
        defined += 1

    total_all = conc_all + disc_all + ties_all
    total_gap = conc_gap + disc_gap + ties_gap
    return {
        "eligible_groups": eligible,
        "defined_groups": defined,
        "macro_spearman": float(np.mean(rhos)) if rhos else float("nan"),
        "weighted_spearman": float(np.average(rhos, weights=weights)) if rhos else float("nan"),
        "pair_accuracy": float((conc_all + 0.5 * ties_all) / total_all) if total_all else float("nan"),
        "gap_pair_accuracy": float((conc_gap + 0.5 * ties_gap) / total_gap) if total_gap else float("nan"),
        "comparable_pairs": total_all,
        "gap_pairs": total_gap,
    }


def per_group_spearman_series(
    group_ids: Sequence[Any],
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    min_group_size: int = 3,
    min_span: float = 0.5,
) -> Dict[Any, Tuple[float, int]]:
    """Return {group_id: (spearman, n)} for every eligible, defined group."""
    y = np.asarray(y_true, dtype=np.float32).astype(np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    g = pd.Series(group_ids)
    out: Dict[Any, Tuple[float, int]] = {}
    for gid, idx in g.groupby(g, sort=False).indices.items():
        yg = y[idx]
        sg = s[idx]
        if len(yg) < min_group_size or (yg.max() - yg.min()) < min_span:
            continue
        if np.ptp(sg) == 0.0 or not np.isfinite(sg).all():
            continue
        ry = rankdata(yg)
        rs = rankdata(sg)
        ry -= ry.mean()
        rs -= rs.mean()
        denom = np.linalg.norm(ry) * np.linalg.norm(rs)
        if denom > 0.0:
            out[gid] = (float((ry @ rs) / denom), int(len(yg)))
    return out


def fetch_uniprot_binding_sites(
    accession_to_seq: Mapping[str, str],
    cache_path: Path,
    batch_size: int = 40,
) -> Dict[str, Dict[str, Any]]:
    """Fetch UniProt Binding site & Active site 0-indexed positions with exact sequence check."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
    else:
        cached = {}

    missing = [a for a in sorted(accession_to_seq) if a not in cached and isinstance(a, str) and len(a) >= 6]
    if missing:
        print(f"[UniProt] Fetching binding/active sites for {len(missing)} accessions...", flush=True)
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            q = " OR ".join(f"accession:{a}" for a in batch)
            url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(
                {
                    "query": q,
                    "fields": "accession,sequence,ft_binding,ft_act_site",
                    "format": "json",
                    "size": len(batch),
                }
            )
            found_in_batch = set()
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"Accept": "application/json"})
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        results = json.loads(resp.read().decode()).get("results", [])
                    break
                except Exception as exc:
                    if attempt == 2:
                        print(f"[UniProt] Batch {start} failed: {exc}", flush=True)
                        results = []
                    else:
                        time.sleep(1.5 * (attempt + 1))

            for entry in results:
                acc = entry.get("primaryAccession")
                if not acc:
                    continue
                found_in_batch.add(acc)
                uni_seq = entry.get("sequence", {}).get("value", "")
                chembl_seq = accession_to_seq.get(acc, "")
                exact_match = (uni_seq == chembl_seq)
                # 0-based inclusive residue indices for Binding site & Active site
                site_positions: set[int] = set()
                active_positions: set[int] = set()
                binding_positions: set[int] = set()
                for feat in entry.get("features", []):
                    ftype = feat.get("type")
                    if ftype not in ("Binding site", "Active site"):
                        continue
                    loc = feat.get("location", {})
                    s_pos = loc.get("start", {}).get("value")
                    e_pos = loc.get("end", {}).get("value")
                    if not isinstance(s_pos, int) or not isinstance(e_pos, int):
                        continue
                    # Cap huge annotated regions (> 40 residues in a single span) to keep true pocket sites
                    if (e_pos - s_pos + 1) > 40:
                        continue
                    for pos0 in range(s_pos - 1, e_pos):
                        if 0 <= pos0 < len(uni_seq):
                            site_positions.add(pos0)
                            if ftype == "Active site":
                                active_positions.add(pos0)
                            else:
                                binding_positions.add(pos0)
                cached[acc] = {
                    "found": True,
                    "exact_seq_match": exact_match,
                    "uniprot_len": len(uni_seq),
                    "chembl_len": len(chembl_seq),
                    "site_positions_0idx": sorted(site_positions),
                    "active_positions_0idx": sorted(active_positions),
                    "binding_positions_0idx": sorted(binding_positions),
                }
            for acc in batch:
                if acc not in found_in_batch and acc not in cached:
                    cached[acc] = {
                        "found": False,
                        "exact_seq_match": False,
                        "uniprot_len": 0,
                        "chembl_len": len(accession_to_seq.get(acc, "")),
                        "site_positions_0idx": [],
                        "active_positions_0idx": [],
                        "binding_positions_0idx": [],
                    }
            time.sleep(0.25)
        write_json(cache_path, cached)
    return cached
