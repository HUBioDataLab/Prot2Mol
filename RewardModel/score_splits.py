"""Score val/test rows of our own ChEMBL splits with a trained reward model.

val/test are identical across all five decontaminated arms, so the parquet is
read once per split and only the checkpoint changes.
Writes one parquet per (arm, split): protein_accession, assay_group_id,
pchembl_value, score.
"""
import argparse, os, time
import numpy as np, pandas as pd, torch
from reward_model.model import load_reward_model, load_reward_model_config, load_tokenizer
from reward_model.data_processing.saprot_structure import load_structure_sequence_map

ap = argparse.ArgumentParser()
ap.add_argument('--parquet', required=True)
ap.add_argument('--checkpoint', required=True)
ap.add_argument('--label', required=True)
ap.add_argument('--structure-map', default=None)
ap.add_argument('--batch-size', type=int, default=64)
ap.add_argument('--limit', type=int, default=0, help='score only the first N rows (timing probe)')
ap.add_argument('--out', required=True)
a = ap.parse_args()

df = pd.read_parquet(a.parquet, columns=['protein_accession', 'protein_sequence', 'assay_group_id',
                                         'pchembl_value', 'compound_selfies', 'smiles',
                                         'protein_length']).reset_index(drop=True)
if a.limit:
    df = df.iloc[:a.limit].copy()

cfg = load_reward_model_config(a.checkpoint)
rep = getattr(cfg, 'protein_input_representation', 'sequence')
print(f"[{a.label}] {cfg.protein_model_name_or_path} ({rep}) + {cfg.molecule_model_name_or_path} "
      f"({cfg.molecule_input_representation})  rows={len(df):,}", flush=True)

if rep == 'structure_aware':
    smap = load_structure_sequence_map(a.structure_map)
    missing = sorted(set(df.protein_accession) - set(smap))
    assert not missing, f"no structure-aware sequence for {len(missing)} accessions, e.g. {missing[:5]}"
    df['protein_text'] = df.protein_accession.map(smap)
else:
    df['protein_text'] = df.protein_sequence

if cfg.molecule_input_representation == 'selfies':
    assert df.compound_selfies.notna().all(), "compound_selfies has nulls"
    df['molecule_text'] = df.compound_selfies
else:
    df['molecule_text'] = df.smiles

ptok = load_tokenizer(cfg.protein_model_name_or_path)
mtok = load_tokenizer(cfg.molecule_model_name_or_path,
                      {'trust_remote_code': True} if getattr(cfg, 'molecule_trust_remote_code', False) else None)
model = load_reward_model(a.checkpoint, strict=True).eval().to('cuda')

# length-sorted batching: far less padding waste, scores are re-ordered back at the end
order = np.argsort(df.protein_text.str.len().values, kind='stable')
scores = np.empty(len(df), dtype=np.float32)
t0 = time.time()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    for i in range(0, len(order), a.batch_size):
        idx = order[i:i + a.batch_size]
        b = df.iloc[idx]
        pe = ptok(list(b.protein_text), add_special_tokens=True, padding=True, truncation=True,
                  max_length=cfg.protein_max_length, return_tensors='pt')
        me = mtok(list(b.molecule_text), add_special_tokens=True, padding=True, truncation=True,
                  max_length=cfg.molecule_max_length, return_tensors='pt')
        out = model(protein_input_ids=pe['input_ids'].cuda(),
                    protein_attention_mask=pe['attention_mask'].cuda(),
                    molecule_input_ids=me['input_ids'].cuda(),
                    molecule_attention_mask=me['attention_mask'].cuda())
        scores[idx] = out.ranking_score.float().reshape(-1).cpu().numpy()
        if i and i % (a.batch_size * 200) == 0:
            el = time.time() - t0
            print(f"  {i:,}/{len(order):,}  {el:.0f}s  eta {el/i*(len(order)-i):.0f}s", flush=True)

df['score'] = scores
os.makedirs(os.path.dirname(a.out), exist_ok=True)
df[['protein_accession', 'assay_group_id', 'pchembl_value', 'score']].to_parquet(a.out, index=False)
print(f"[{a.label}] done in {time.time()-t0:.0f}s -> {a.out}", flush=True)
