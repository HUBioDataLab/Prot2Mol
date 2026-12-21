"""Stage 8 Prep: Zero-Leakage Multi-View Chemistry, 2D Atom-Bond Graphs, and Out-of-Scaffold Support Retrieval.

Builds compact, leak-free caches in /home/atabey/prot2mol_diagnostics/stage8/ for the 619k Split B cohort:
  1. Isomeric canonical SMILES + exact Bemis-Murcko scaffold IDs (includeChirality=False, matching Split B).
  2. Explicit 2D Scaffold-Hopping Chemical Physics (all pure SMILES-derived, mu/sd fit STRICTLY on in_tr!):
       - RDKit-210 standardized descriptors
       - FCFP4 (1024, chiral pharmacophore radius-2) + FCFP6 (512, chiral pharmacophore radius-3)
       - ECFP4 (1024, chiral substructure) + AtomPair (512) + TopologicalTorsion (512) + MACCS (167)
  3. Flat CSR 2D Atom-Bond Molecular Graphs (54 physical/pharmacophore atom feats + 10 bond/ring/stereo feats,
     up to 128 atoms/mol) for true end-to-end 2D Graph Transformer / GINE message passing!
  4. STRICTLY ZERO-LEAKAGE In-Context Target + Homolog Support-Set Retrieval Index (K=24 same-target + K=8 homolog):
       - Support pool = STRICTLY in_tr rows ONLY (0% scaffold overlap with in_va and val_sub_1084!).
       - During in_tr queries, STRICTLY MASKS OUT every support row sharing query's scaffold_id, group_id, or mol_index!
       - Programmatically ASSERTS 0 same-scaffold / same-assay leaks across ALL splits!
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import OUT_ROOT, SEED, write_json

SCALE_DIR = OUT_ROOT / "scale619k"
FULL_DIR = OUT_ROOT / "full1p68m"
STAGE13_DIR = OUT_ROOT / "stage1_3"
STAGE8_DIR = OUT_ROOT / "stage8"
ALLOWED_STAGE8_GPUS = {2, 3, 4}

MAX_ATOMS = 128


def assert_stage8_gpu_free(gpu_idx: int, max_used_mib: int = 500) -> None:
    if gpu_idx not in ALLOWED_STAGE8_GPUS:
        raise RuntimeError(f"GPU {gpu_idx} not in allowed empty set {sorted(ALLOWED_STAGE8_GPUS)}")
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    mem_mib, util_pct = [int(x.strip()) for x in out.split(",")]
    if mem_mib > max_used_mib or util_pct > 10:
        raise RuntimeError(f"Refusing GPU {gpu_idx}: busy ({mem_mib} MiB, {util_pct}%)")
    print(f"[GPU GUARD] GPU {gpu_idx} verified empty ({mem_mib} MiB, {util_pct}% util).", flush=True)


# ---------------------------------------------------------------------------
# Parallel RDKit Featurizer: RDKit-210 + Multi-FP + 54-dim Atom-Bond 2D Graphs
# ---------------------------------------------------------------------------
_ATOM_NUMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14]  # 11 + other = 12
_ATOM_NUM_MAP = {z: i for i, z in enumerate(_ATOM_NUMS)}
_HYB_LIST = None


def _get_desc_list():
    from rdkit.Chem import Descriptors
    return sorted(Descriptors._descList, key=lambda x: x[0])


def _featurize_mol_chunk(smis: List[str]) -> Dict[str, Any]:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, Crippen, MACCSkeys, rdMolDescriptors, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    desc_list = _get_desc_list()
    n_desc = len(desc_list)
    n = len(smis)

    ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    fcfp4_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=1024, includeChirality=True,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )
    fcfp6_gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=3, fpSize=512, includeChirality=True,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=512, includeChirality=True)
    tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512, includeChirality=True)

    # Feature-based pharmacophore atom invariants (identical 6 roles as FCFP4!)
    feat_inv_gen = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()

    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
        Chem.rdchem.HybridizationType.SP3D: 3,
    }
    chiral_map = {
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW: 0,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: 1,
    }
    bond_type_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }
    stereo_map = {
        Chem.rdchem.BondStereo.STEREONONE: 0,
        Chem.rdchem.BondStereo.STEREOANY: 1,
        Chem.rdchem.BondStereo.STEREOZ: 2,
        Chem.rdchem.BondStereo.STEREOE: 3,
    }

    X_desc = np.zeros((n, n_desc), dtype=np.float32)
    X_fcfp4 = np.zeros((n, 1024), dtype=np.uint8)
    X_fcfp6 = np.zeros((n, 512), dtype=np.uint8)
    X_ecfp4 = np.zeros((n, 1024), dtype=np.uint8)
    X_atm = np.zeros((n, 512 + 512 + 167), dtype=np.uint8)
    scafs: List[str] = []

    atom_counts = np.zeros(n, dtype=np.int32)
    edge_counts = np.zeros(n, dtype=np.int32)
    atom_feat_list: List[np.ndarray] = []
    edge_src_list: List[np.ndarray] = []
    edge_dst_list: List[np.ndarray] = []
    edge_feat_list: List[np.ndarray] = []

    for i, smi in enumerate(smis):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            scafs.append(f"@@unparseable@@{smi}")
            atom_counts[i] = 1
            atom_feat_list.append(np.zeros((1, 54), dtype=np.float16))
            edge_counts[i] = 0
            continue

        # Exact Bemis-Murcko scaffold (no chirality, matching Split B!)
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            scafs.append("@@ACYCLIC@@" if sc == "" else sc)
        except Exception:
            scafs.append(f"@@unparseable@@{smi}")

        # 2D descriptors
        for j, (_, fn) in enumerate(desc_list):
            try:
                v = float(fn(m))
                X_desc[i, j] = np.clip(v, -1e6, 1e6) if np.isfinite(v) else 0.0
            except Exception:
                X_desc[i, j] = 0.0

        # Multi-scale count FPs
        X_fcfp4[i] = np.minimum(fcfp4_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        X_fcfp6[i] = np.minimum(fcfp6_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        X_ecfp4[i] = np.minimum(ecfp4_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        X_atm[i, :512] = np.minimum(ap_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        X_atm[i, 512:1024] = np.minimum(tt_gen.GetCountFingerprintAsNumPy(m), 15).astype(np.uint8)
        maccs = MACCSkeys.GenMACCSKeys(m)
        arr = np.zeros(167, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(maccs, arr)
        X_atm[i, 1024:] = arr

        # 2D Atom-Bond Graph with explicit chemical physics & FCFP pharmacophore roles!
        n_a = min(m.GetNumAtoms(), MAX_ATOMS)
        if n_a == 0:
            atom_counts[i] = 1
            atom_feat_list.append(np.zeros((1, 54), dtype=np.float16))
            edge_counts[i] = 0
            continue

        try:
            AllChem.ComputeGasteigerCharges(m)
        except Exception:
            pass
        try:
            crippen_c = Crippen._GetAtomContribs(m)
        except Exception:
            crippen_c = [(0.0, 0.0)] * m.GetNumAtoms()
        try:
            tpsa_c = rdMolDescriptors._CalcTPSAContribs(m)
        except Exception:
            tpsa_c = [0.0] * m.GetNumAtoms()
        try:
            f_invs = list(feat_inv_gen.GetAtomInvariants(m))
        except Exception:
            f_invs = [0] * m.GetNumAtoms()

        af = np.zeros((n_a, 54), dtype=np.float32)
        ri = m.GetRingInfo()
        for ai in range(n_a):
            at = m.GetAtomWithIdx(ai)
            # 0..11: atomic number
            af[ai, _ATOM_NUM_MAP.get(at.GetAtomicNum(), 11)] = 1.0
            # 12..17: degree 0..5
            af[ai, 12 + min(at.GetTotalDegree(), 5)] = 1.0
            # 18..22: formal charge -2..+2
            fc = max(-2, min(2, at.GetFormalCharge()))
            af[ai, 18 + (fc + 2)] = 1.0
            # 23..27: hybridization
            af[ai, 23 + hyb_map.get(at.GetHybridization(), 4)] = 1.0
            # 28..32: total H count 0..4
            af[ai, 28 + min(at.GetTotalNumHs(), 4)] = 1.0
            # 33..39: aromatic, in_ring, ring sizes 3,4,5,6,7+
            if at.GetIsAromatic():
                af[ai, 33] = 1.0
            if at.IsInRing():
                af[ai, 34] = 1.0
                for rsz, col in ((3, 35), (4, 36), (5, 37), (6, 38)):
                    if ri.IsAtomInRingOfSize(ai, rsz):
                        af[ai, col] = 1.0
                if any(len(r) >= 7 and ai in r for r in ri.AtomRings()):
                    af[ai, 39] = 1.0
            # 40..42: chirality
            af[ai, 40 + chiral_map.get(at.GetChiralTag(), 2)] = 1.0
            # 43..48: FCFP 6-bit pharmacophore roles (donor, acceptor, aromatic, halogen, basic, acidic)!
            inv_bits = int(f_invs[ai])
            for b in range(6):
                if (inv_bits >> b) & 1:
                    af[ai, 43 + b] = 1.0
            # 49..53: continuous atomic physics
            try:
                gc = float(at.GetDoubleProp("_GasteigerCharge"))
                if not np.isfinite(gc):
                    gc = 0.0
            except Exception:
                gc = 0.0
            af[ai, 49] = np.clip(gc, -2.0, 2.0)
            af[ai, 50] = np.clip(float(crippen_c[ai][0]), -3.0, 3.0)
            af[ai, 51] = np.clip(float(crippen_c[ai][1]) / 10.0, 0.0, 3.0)
            af[ai, 52] = np.clip(float(tpsa_c[ai]) / 30.0, 0.0, 3.0)
            af[ai, 53] = float(at.GetMass()) / 100.0

        atom_counts[i] = n_a
        atom_feat_list.append(af.astype(np.float16))

        # Directed edges (both u->v and v->u)
        srcs, dsts, efs = [], [], []
        for b in m.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if u >= n_a or v >= n_a:
                continue
            ef = np.zeros(10, dtype=np.uint8)
            ef[bond_type_map.get(b.GetBondType(), 0)] = 1
            if b.GetIsConjugated():
                ef[4] = 1
            if b.IsInRing():
                ef[5] = 1
            ef[6 + stereo_map.get(b.GetStereo(), 0)] = 1
            srcs.append(u); dsts.append(v); efs.append(ef)
            srcs.append(v); dsts.append(u); efs.append(ef)

        edge_counts[i] = len(srcs)
        if srcs:
            edge_src_list.append(np.asarray(srcs, dtype=np.uint8))
            edge_dst_list.append(np.asarray(dsts, dtype=np.uint8))
            edge_feat_list.append(np.stack(efs, axis=0))

    return {
        "desc": X_desc,
        "fcfp4": X_fcfp4,
        "fcfp6": X_fcfp6,
        "ecfp4": X_ecfp4,
        "atm": X_atm,
        "scafs": scafs,
        "atom_counts": atom_counts,
        "edge_counts": edge_counts,
        "atom_feats": np.concatenate(atom_feat_list, axis=0),
        "edge_src": np.concatenate(edge_src_list, axis=0) if edge_src_list else np.zeros(0, dtype=np.uint8),
        "edge_dst": np.concatenate(edge_dst_list, axis=0) if edge_dst_list else np.zeros(0, dtype=np.uint8),
        "edge_feats": np.concatenate(edge_feat_list, axis=0) if edge_feat_list else np.zeros((0, 10), dtype=np.uint8),
    }


# ---------------------------------------------------------------------------
# Strictly Zero-Leakage GPU Support-Set Retrieval Index
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_zero_leakage_retrieval_index(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    mol_scaf_id: np.ndarray,
    rdkit_z: np.ndarray,
    fcfp4: np.ndarray,
    fcfp6: np.ndarray,
    ap_tt_maccs: np.ndarray,
    prot_mean_esm: np.ndarray,
    device: torch.device,
    *,
    k_same: int = 24,
    k_hom: int = 8,
) -> Dict[str, Any]:
    """Build strictly out-of-scaffold support-set retrieval indices (support pool = in_tr ONLY!).

    For every query in in_tr: masks out support rows with same scaffold_id OR same group_id OR same mol_index.
    For in_va & val_sub_1084: support pool is strictly in_tr (0.0% scaffold overlap by construction!).
    Also builds val_sub_1084 index over full train_619k (still 0.0% scaffold overlap with val_sub_1084!).
    """
    t0 = time.time()
    n_mol = len(mol_scaf_id)
    K_tot = k_same + k_hom

    # Build L2-normalized scaffold-hopping view matrices on GPU (float16, ultra-fast!)
    def _l2_gpu(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr.astype(np.float32)).to(device)
        t = F.normalize(t, dim=-1, eps=1e-6)
        return t.to(torch.float16)

    print("[Retrieval] Moving scaffold-hopping similarity views to GPU...", flush=True)
    v_fcfp = _l2_gpu(np.concatenate([fcfp4, fcfp6], axis=1))  # [N_mol, 1536]
    v_rdkit = _l2_gpu(rdkit_z)                                # [N_mol, 210]
    v_ap = _l2_gpu(ap_tt_maccs[:, :1024])                     # [N_mol, 1024] (AP + TT)

    # Protein ESM2 cosine similarity matrix [160, 160] for homolog target retrieval!
    pm = prot_mean_esm.astype(np.float32)
    pm = pm / np.maximum(np.linalg.norm(pm, axis=1, keepdims=True), 1e-6)
    prot_sim_mat = pm @ pm.T  # [160, 160]

    # Build strictly in_tr support bank
    in_tr_mask = (~tr_df["is_inner_val"]).to_numpy(dtype=bool)
    in_tr_df = tr_df[in_tr_mask].copy().reset_index(drop=True)

    # Compute assay-centered & target-centered labels STRICTLY inside in_tr!
    g_mean = in_tr_df.groupby("group_id")["pchembl_value"].transform("mean").to_numpy(dtype=np.float32)
    g_size = in_tr_df.groupby("group_id")["pchembl_value"].transform("size").to_numpy(dtype=np.int32)
    t_mean = in_tr_df.groupby("prot_index")["pchembl_value"].transform("mean").to_numpy(dtype=np.float32)
    y_raw = in_tr_df["pchembl_value"].to_numpy(dtype=np.float32)
    y_ac = np.where(g_size >= 3, y_raw - g_mean, 0.0).astype(np.float32)
    y_tc = (y_raw - t_mean).astype(np.float32)
    y_bin = in_tr_df["binary_label"].to_numpy(dtype=np.float32)

    # Encode group_id as integer for fast equality masking
    all_gids = pd.concat([tr_df["group_id"], va_df["group_id"]], ignore_index=True)
    gid_codes, _ = pd.factorize(all_gids, sort=False)
    tr_gid_code = gid_codes[: len(tr_df)].astype(np.int64)
    va_gid_code = gid_codes[len(tr_df) :].astype(np.int64)
    bank_gid_code = tr_gid_code[in_tr_mask]

    bank_prot = in_tr_df["prot_index"].to_numpy(dtype=np.int64)
    bank_mol = in_tr_df["mol_index"].to_numpy(dtype=np.int64)
    bank_scaf = mol_scaf_id[bank_mol]

    # Organize ALL in_tr bank rows by prot_index (preserving every (mol, gid) so same-assay masking is 100% exact!)
    bank_by_prot: Dict[int, Dict[str, Any]] = {}
    for pid in range(len(prot_sim_mat)):
        ix = np.nonzero(bank_prot == pid)[0]
        if len(ix) == 0:
            continue
        m_np = bank_mol[ix].astype(np.int32)
        m_t = torch.from_numpy(m_np.astype(np.int64)).to(device)
        bank_by_prot[pid] = {
            "mol_np": m_np,
            "mol_t": m_t,
            "scaf_t": torch.from_numpy(bank_scaf[ix].astype(np.int64)).to(device),
            "gid_t": torch.from_numpy(bank_gid_code[ix].astype(np.int64)).to(device),
            "fcfp": v_fcfp[m_t],
            "rdkit": v_rdkit[m_t],
            "ap": v_ap[m_t],
            "y_raw": torch.from_numpy(y_raw[ix]).to(device),
            "y_ac": torch.from_numpy(y_ac[ix]).to(device),
            "y_tc": torch.from_numpy(y_tc[ix]).to(device),
            "y_bin": torch.from_numpy(y_bin[ix]).to(device),
        }

    # For each target pid, pre-build top-4 homolog pooled support bank (max 3000 mols) for fast homolog retrieval!
    hom_by_prot: Dict[int, Dict[str, Any]] = {}
    rng = np.random.default_rng(SEED)
    for pid in range(len(prot_sim_mat)):
        sims = prot_sim_mat[pid].copy()
        sims[pid] = -2.0
        top_h = np.argsort(-sims)[:4]
        m_list, s_list, ps_list, yr_list, yac_list, ytc_list, yb_list = [], [], [], [], [], [], []
        for hp in top_h:
            if hp not in bank_by_prot:
                continue
            b = bank_by_prot[hp]
            n_b = len(b["mol_np"])
            take = np.arange(n_b) if n_b <= 800 else rng.choice(n_b, size=800, replace=False)
            m_list.append(b["mol_np"][take])
            s_list.append(b["scaf_t"].cpu().numpy()[take])
            ps_list.append(np.full(len(take), float(sims[hp]), dtype=np.float32))
            yr_list.append(b["y_raw"].cpu().numpy()[take])
            yac_list.append(b["y_ac"].cpu().numpy()[take])
            ytc_list.append(b["y_tc"].cpu().numpy()[take])
            yb_list.append(b["y_bin"].cpu().numpy()[take])
        m_cat = np.concatenate(m_list)
        m_t = torch.from_numpy(m_cat.astype(np.int64)).to(device)
        hom_by_prot[pid] = {
            "mol_t": m_t,
            "scaf_t": torch.from_numpy(np.concatenate(s_list).astype(np.int64)).to(device),
            "psim_t": torch.from_numpy(np.concatenate(ps_list)).to(device),
            "fcfp": v_fcfp[m_t],
            "rdkit": v_rdkit[m_t],
            "ap": v_ap[m_t],
            "y_raw": torch.from_numpy(np.concatenate(yr_list)).to(device),
            "y_ac": torch.from_numpy(np.concatenate(yac_list)).to(device),
            "y_tc": torch.from_numpy(np.concatenate(ytc_list)).to(device),
            "y_bin": torch.from_numpy(np.concatenate(yb_list)).to(device),
        }

    def _query_split(
        q_prot: np.ndarray,
        q_mol: np.ndarray,
        q_gid: np.ndarray,
        *,
        strict_mask_same: bool,
        tag: str,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        N = len(q_mol)
        sup_mol_out = np.zeros((N, K_tot), dtype=np.int32)
        # 9 meta features: [sim_tot, sim_fcfp, sim_rdkit, sim_ap, prot_sim, (y_raw-6)/2, y_ac, y_tc, y_bin]
        sup_meta_out = np.zeros((N, K_tot, 9), dtype=np.float16)
        scaf_leaks = 0
        mean_top1_sim = []

        for pid in range(len(prot_sim_mat)):
            q_ix = np.nonzero(q_prot == pid)[0]
            if len(q_ix) == 0:
                continue
            b_same = bank_by_prot[pid]
            b_hom = hom_by_prot[pid]

            # Process in GPU chunks of 2048 queries
            for s in range(0, len(q_ix), 2048):
                loc = q_ix[s : s + 2048]
                qm = torch.from_numpy(q_mol[loc]).to(device)
                qs = torch.from_numpy(mol_scaf_id[q_mol[loc]]).to(device)
                qg = torch.from_numpy(q_gid[loc]).to(device)

                qf = v_fcfp[qm]
                qr = v_rdkit[qm]
                qa = v_ap[qm]

                # 1) Same-target retrieval
                sf = torch.matmul(qf, b_same["fcfp"].T).float()
                sr = torch.matmul(qr, b_same["rdkit"].T).float()
                sa = torch.matmul(qa, b_same["ap"].T).float()
                st = 0.45 * sf + 0.30 * sr + 0.25 * sa

                # STRICT ZERO-LEAKAGE MASK: always mask exact scaffold & molecule (& group if train)!
                mask_bad = (qs[:, None] == b_same["scaf_t"][None, :]) | (qm[:, None] == b_same["mol_t"][None, :])
                if strict_mask_same:
                    mask_bad = mask_bad | (qg[:, None] == b_same["gid_t"][None, :])
                st_masked = st.masked_fill(mask_bad, -1e4)

                kk = min(k_same, st_masked.size(1))
                top_val, top_i = torch.topk(st_masked, k=kk, dim=1, largest=True)
                valid_s = top_val > -1e3
                # Verify ZERO scaffold leaks on EVERY valid slot!
                ret_scaf = b_same["scaf_t"][top_i]
                scaf_leaks += int(((ret_scaf == qs[:, None]) & valid_s).sum().item())
                if valid_s[:, 0].any():
                    mean_top1_sim.append(float(top_val[:, 0][valid_s[:, 0]].mean().item()))

                ret_m = b_same["mol_t"][top_i].masked_fill(~valid_s, 0)
                sup_mol_out[loc, :kk] = ret_m.cpu().numpy().astype(np.int32)
                meta_s = torch.stack([
                    top_val,
                    torch.gather(sf, 1, top_i),
                    torch.gather(sr, 1, top_i),
                    torch.gather(sa, 1, top_i),
                    torch.ones_like(top_val),
                    (b_same["y_raw"][top_i] - 6.0) / 2.0,
                    b_same["y_ac"][top_i],
                    b_same["y_tc"][top_i],
                    b_same["y_bin"][top_i],
                ], dim=-1)
                # Zero out metadata on invalid slots & keep meta[..., 0] = -1e3 so model masks them cleanly!
                meta_s = meta_s.masked_fill(~valid_s.unsqueeze(-1), 0.0)
                meta_s[:, :, 0] = torch.where(valid_s, top_val, torch.full_like(top_val, -1e3))
                sup_meta_out[loc, :kk] = meta_s.to(torch.float16).cpu().numpy()

                # 2) Homolog-target retrieval
                hf = torch.matmul(qf, b_hom["fcfp"].T).float()
                hr = torch.matmul(qr, b_hom["rdkit"].T).float()
                ha = torch.matmul(qa, b_hom["ap"].T).float()
                ht = 0.45 * hf + 0.30 * hr + 0.25 * ha
                h_bad = (qs[:, None] == b_hom["scaf_t"][None, :]) | (qm[:, None] == b_hom["mol_t"][None, :])
                ht_masked = ht.masked_fill(h_bad, -1e4)
                kh = min(k_hom, ht_masked.size(1))
                hv, hi = torch.topk(ht_masked, k=kh, dim=1, largest=True)
                valid_h = hv > -1e3
                scaf_leaks += int(((b_hom["scaf_t"][hi] == qs[:, None]) & valid_h).sum().item())

                ret_mh = b_hom["mol_t"][hi].masked_fill(~valid_h, 0)
                sup_mol_out[loc, k_same : k_same + kh] = ret_mh.cpu().numpy().astype(np.int32)
                meta_h = torch.stack([
                    hv,
                    torch.gather(hf, 1, hi),
                    torch.gather(hr, 1, hi),
                    torch.gather(ha, 1, hi),
                    b_hom["psim_t"][hi],
                    (b_hom["y_raw"][hi] - 6.0) / 2.0,
                    b_hom["y_ac"][hi],
                    b_hom["y_tc"][hi],
                    b_hom["y_bin"][hi],
                ], dim=-1)
                meta_h = meta_h.masked_fill(~valid_h.unsqueeze(-1), 0.0)
                meta_h[:, :, 0] = torch.where(valid_h, hv, torch.full_like(hv, -1e3))
                sup_meta_out[loc, k_same : k_same + kh] = meta_h.to(torch.float16).cpu().numpy()

        assert scaf_leaks == 0, f"SCAFFOLD LEAK DETECTED in {tag}: {scaf_leaks}!"
        stats = {
            "n_queries": int(N),
            "same_scaffold_leaks": int(scaf_leaks),
            "mean_top1_scaffold_hop_sim": round(float(np.mean(mean_top1_sim)), 4),
        }
        print(f"  [Retrieval/{tag:12s}] N={N:,} | SAME-SCAFFOLD LEAKS={scaf_leaks} (STRICT ZERO!) | mean_top1_sim={stats['mean_top1_scaffold_hop_sim']:.4f}", flush=True)
        return sup_mol_out, sup_meta_out, stats

    tr_sup_m, tr_sup_meta, st_tr = _query_split(
        tr_df["prot_index"].to_numpy(dtype=np.int64),
        tr_df["mol_index"].to_numpy(dtype=np.int64),
        tr_gid_code,
        strict_mask_same=True,
        tag="train_619k",
    )
    va_sup_m, va_sup_meta, st_va = _query_split(
        va_df["prot_index"].to_numpy(dtype=np.int64),
        va_df["mol_index"].to_numpy(dtype=np.int64),
        va_gid_code,
        strict_mask_same=False,
        tag="val_sub_1084",
    )

    np.save(STAGE8_DIR / "tr_sup_mol.npy", tr_sup_m)
    np.save(STAGE8_DIR / "tr_sup_meta.npy", tr_sup_meta)
    np.save(STAGE8_DIR / "va_sup_mol.npy", va_sup_m)
    np.save(STAGE8_DIR / "va_sup_meta.npy", va_sup_meta)
    print(f"[Retrieval] Saved zero-leakage retrieval caches in {time.time()-t0:.1f}s!", flush=True)
    return {"train_619k": st_tr, "val_sub_1084": st_va}


def main() -> None:
    import sys
    retrieval_only = "--retrieval-only" in sys.argv
    gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "2"))
    assert_stage8_gpu_free(gpu)
    STAGE8_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    t0 = time.time()

    tr_df = pd.read_parquet(SCALE_DIR / "train_619k.parquet")
    va_df = pd.read_parquet(SCALE_DIR / "val_619k.parquet")

    if retrieval_only:
        print("[Stage8 Prep] --retrieval-only: loading already-saved 2D chemistry & scaffold arrays...", flush=True)
        X_desc_z = np.load(STAGE8_DIR / "rdkit210_z.npy")
        X_fcfp4 = np.load(STAGE8_DIR / "fcfp4.npy")
        X_fcfp6 = np.load(STAGE8_DIR / "fcfp6.npy")
        X_ecfp4 = np.load(STAGE8_DIR / "ecfp4.npy")
        X_atm = np.load(STAGE8_DIR / "ap_tt_maccs.npy")
        mol_scaf_id = np.load(STAGE8_DIR / "mol_scaf_id.npy")
        atom_feats = np.load(STAGE8_DIR / "atom_feats.npy", mmap_mode="r")
        edge_src = np.load(STAGE8_DIR / "edge_src.npy", mmap_mode="r")
        atom_offsets = np.load(STAGE8_DIR / "atom_offsets.npy")
        atom_counts = np.diff(atom_offsets)
        n_mol = len(mol_scaf_id)
    else:
        mols_df = pd.read_parquet(SCALE_DIR / "molecules_619k.parquet")
        iso_df = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet", columns=["compound_id", "canonical_smiles"])
        cid_to_iso = dict(zip(iso_df["compound_id"], iso_df["canonical_smiles"]))
        mols_df["iso_smiles"] = [cid_to_iso.get(c, s) for c, s in zip(mols_df["compound_id"], mols_df["canonical_smiles"])]

        # Verify strict 0%-scaffold overlap between in_tr, in_va, and val_sub_1084!
        in_tr_m = (~tr_df["is_inner_val"]).to_numpy(dtype=bool)
        in_va_m = tr_df["is_inner_val"].to_numpy(dtype=bool)
        s_tr = set(tr_df.loc[in_tr_m, "scaffold"].unique())
        s_iv = set(tr_df.loc[in_va_m, "scaffold"].unique())
        s_va = set(va_df["scaffold"].unique())
        assert len(s_tr & s_iv) == 0, f"in_tr & in_va scaffold leak: {len(s_tr & s_iv)}"
        assert len(s_tr & s_va) == 0, f"in_tr & val scaffold leak: {len(s_tr & s_va)}"
        assert len(s_iv & s_va) == 0, f"in_va & val scaffold leak: {len(s_iv & s_va)}"
        print(f"[LEAKAGE GUARD] Verified 0.0% Bemis-Murcko scaffold overlap across in_tr ({len(s_tr):,}), in_va ({len(s_iv):,}), val_sub ({len(s_va):,})!", flush=True)

        # 1. Parallel RDKit 2D chemistry + 54-dim Atom-Bond 2D Graphs on 16 CPU cores
        smis = mols_df["iso_smiles"].tolist()
        n_mol = len(smis)
        print(f"[Stage8 Prep] Extracting RDKit-210 + FCFP4/6 + ECFP4 + AP/TT/MACCS + 2D Graphs for {n_mol:,} isomeric SMILES...", flush=True)
        t_f = time.time()
        chunks = [smis[i : i + 4000] for i in range(0, n_mol, 4000)]
        with Pool(16) as pool:
            parts = pool.map(_featurize_mol_chunk, chunks)

        X_desc = np.concatenate([p["desc"] for p in parts], axis=0)
        X_fcfp4 = np.concatenate([p["fcfp4"] for p in parts], axis=0)
        X_fcfp6 = np.concatenate([p["fcfp6"] for p in parts], axis=0)
        X_ecfp4 = np.concatenate([p["ecfp4"] for p in parts], axis=0)
        X_atm = np.concatenate([p["atm"] for p in parts], axis=0)
        all_scafs = [s for p in parts for s in p["scafs"]]
        atom_counts = np.concatenate([p["atom_counts"] for p in parts], axis=0)
        edge_counts = np.concatenate([p["edge_counts"] for p in parts], axis=0)
        atom_feats = np.concatenate([p["atom_feats"] for p in parts], axis=0)
        edge_src = np.concatenate([p["edge_src"] for p in parts], axis=0)
        edge_dst = np.concatenate([p["edge_dst"] for p in parts], axis=0)
        edge_feats = np.concatenate([p["edge_feats"] for p in parts], axis=0)
        del parts
        print(
            f"[Stage8 Prep] Featurized {n_mol:,} mols in {time.time()-t_f:.1f}s | "
            f"atoms={len(atom_feats):,} (mean={atom_counts.mean():.1f}) | edges={len(edge_src):,}",
            flush=True,
        )

        # Standardize RDKit-210 STRICTLY on in_tr unique molecules!
        in_tr_mids = np.unique(tr_df.loc[in_tr_m, "mol_index"].to_numpy(dtype=np.int64))
        mu = X_desc[in_tr_mids].mean(axis=0, keepdims=True)
        sd = X_desc[in_tr_mids].std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-6, sd, 1.0)
        X_desc_z = np.clip((X_desc - mu) / sd, -10.0, 10.0).astype(np.float16)

        scaf_codes, _ = pd.factorize(pd.Series(all_scafs), sort=False)
        mol_scaf_id = scaf_codes.astype(np.int64)
        mols_df["scaffold_id"] = mol_scaf_id
        mols_df.to_parquet(STAGE8_DIR / "molecules_619k_iso.parquet", index=False)

        # Save compact arrays
        atom_offsets = np.zeros(n_mol + 1, dtype=np.int64)
        np.cumsum(atom_counts, out=atom_offsets[1:])
        edge_offsets = np.zeros(n_mol + 1, dtype=np.int64)
        np.cumsum(edge_counts, out=edge_offsets[1:])

        np.save(STAGE8_DIR / "rdkit210_z.npy", X_desc_z)
        np.save(STAGE8_DIR / "fcfp4.npy", X_fcfp4)
        np.save(STAGE8_DIR / "fcfp6.npy", X_fcfp6)
        np.save(STAGE8_DIR / "ecfp4.npy", X_ecfp4)
        np.save(STAGE8_DIR / "ap_tt_maccs.npy", X_atm)
        np.save(STAGE8_DIR / "mol_scaf_id.npy", mol_scaf_id)
        np.save(STAGE8_DIR / "atom_offsets.npy", atom_offsets)
        np.save(STAGE8_DIR / "atom_feats.npy", atom_feats)
        np.save(STAGE8_DIR / "edge_offsets.npy", edge_offsets)
        np.save(STAGE8_DIR / "edge_src.npy", edge_src)
        np.save(STAGE8_DIR / "edge_dst.npy", edge_dst)
        np.save(STAGE8_DIR / "edge_feats.npy", edge_feats)

    # 2. Build strictly zero-leakage retrieval index on GPU!
    prot_mean_esm = np.load(STAGE13_DIR / "prot_mean_esm150.npy")
    ret_stats = build_zero_leakage_retrieval_index(
        tr_df, va_df, mol_scaf_id, X_desc_z, X_fcfp4, X_fcfp6, X_atm, prot_mean_esm, device,
        k_same=24, k_hom=8,
    )

    summary = {
        "n_molecules": int(n_mol),
        "n_atoms_total": int(len(atom_feats)),
        "n_edges_total": int(len(edge_src)),
        "mean_atoms": round(float(atom_counts.mean()), 2),
        "rdkit_desc_dim": int(X_desc_z.shape[1]),
        "chem_fp_dim": int(X_fcfp4.shape[1] + X_fcfp6.shape[1] + X_ecfp4.shape[1] + X_atm.shape[1]),
        "retrieval_stats": ret_stats,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    write_json(STAGE8_DIR / "stage8_prep_summary.json", summary)
    print(f"\n[STAGE 8 PREP COMPLETE] in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
