"""Export val_full and test_full predictions from already-trained Stage 7 Exact Arc-Cosine MoLFormer-XL (1.68M)."""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from common import OUT_ROOT, setup_offline_env
from stage_model import PocketTokenConfig
from stage6_full1p68m import FULL_DIR, FlatMolFormerTokenizer, FullESM2Layer26Cache
from stage7_fixed_1p68m import ExactMolFormerLoRAEncoder, PocketTokenInteractionModelV2, evaluate_full_split_v2
from stage8_prep import assert_stage8_gpu_free

STAGE9_DIR = OUT_ROOT / "stage9_full"


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    assert_stage8_gpu_free(args.gpu)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(args.gpu)
    setup_offline_env()
    device = torch.device("cuda:0")
    t0 = time.time()

    ckpt = torch.load(FULL_DIR / "best_7a_fixed.pt", map_location="cpu", weights_only=False)
    va_df = pd.read_parquet(FULL_DIR / "val_full.parquet")
    te_df = pd.read_parquet(FULL_DIR / "test_full.parquet")
    mols_iso = pd.read_parquet(FULL_DIR / "molecules_full_iso.parquet")

    esm_cache = FullESM2Layer26Cache(device, split_layer=26)
    mol_toks = FlatMolFormerTokenizer(mols_iso)
    prot_enc = esm_cache.make_top_module()
    mol_enc = ExactMolFormerLoRAEncoder(max_content=200, lora_r=32, lora_alpha=64.0, lora_dropout=0.05).to(device)
    cfg = PocketTokenConfig(**ckpt["meta"]["cfg"])
    head = PocketTokenInteractionModelV2(cfg).to(device)

    s = ckpt["trainable_state"]
    for pfx, mod in (("prot", prot_enc), ("mol", mol_enc), ("head", head)):
        for k, v in mod.named_parameters():
            if v.requires_grad:
                v.data.copy_(s[f"{pfx}.{k}"].to(v.device))

    vr = evaluate_full_split_v2(prot_enc, mol_enc, head, esm_cache, mol_toks, va_df, device, compute_diagnostics=False, return_raw_arrays=True)
    tr = evaluate_full_split_v2(prot_enc, mol_enc, head, esm_cache, mol_toks, te_df, device, compute_diagnostics=False, return_raw_arrays=True)
    v_raw, t_raw = vr["_raw"], tr["_raw"]

    np.savez_compressed(
        STAGE9_DIR / "preds_7a_fixed.npz",
        val_s_pair=v_raw["s_rank"], val_f_p=v_raw["f_p"], val_z_act=v_raw["z_act"], val_h=v_raw["h"], val_g=v_raw["g"],
        test_s_pair=t_raw["s_rank"], test_f_p=t_raw["f_p"], test_z_act=t_raw["z_act"], test_h=t_raw["h"], test_g=t_raw["g"],
    )
    print(
        f"[Export 7a_fixed COMPLETE] in {time.time() - t0:.1f}s | "
        f"val_full rho={vr['ranking']['true']['macro_spearman']:.4f} | test_full rho={tr['ranking']['true']['macro_spearman']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
