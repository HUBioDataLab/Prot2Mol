import argparse, json, math, os
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
import selfies as sf
from rdkit import Chem, RDLogger
from reward_model.model import load_reward_model, load_reward_model_config, load_tokenizer
from reward_model.data_processing.saprot_structure import load_structure_sequence_map
RDLogger.DisableLog('rdApp.*')

ap = argparse.ArgumentParser()
ap.add_argument('--benchmark', required=True)
ap.add_argument('--checkpoint', required=True)
ap.add_argument('--label', required=True)
ap.add_argument('--structure-map', default=None)
ap.add_argument('--batch-size', type=int, default=16)
ap.add_argument('--out', required=True)
ap.add_argument('--random-init', action='store_true')
a = ap.parse_args()

df = pd.read_parquet(a.benchmark).reset_index(drop=True)
cfg = load_reward_model_config(a.checkpoint)
rep = getattr(cfg, 'protein_input_representation', 'sequence')
print(f"[{a.label}] protein={cfg.protein_model_name_or_path} ({rep})  molecule={cfg.molecule_model_name_or_path} ({cfg.molecule_input_representation})")

# protein text
if rep == 'structure_aware':
    smap = load_structure_sequence_map(a.structure_map)
    missing = sorted(set(df.protein_accession) - set(smap))
    assert not missing, f"no structure-aware sequence for {missing}"
    df['protein_text'] = df.protein_accession.map(smap)
else:
    df['protein_text'] = df.protein_sequence

# molecule text
if cfg.molecule_input_representation == 'selfies':
    df['molecule_text'] = [sf.encoder(Chem.MolToSmiles(Chem.MolFromSmiles(s))) for s in df.smiles]
else:
    df['molecule_text'] = df.smiles

ptok = load_tokenizer(cfg.protein_model_name_or_path)
mtok = load_tokenizer(cfg.molecule_model_name_or_path,
                      {'trust_remote_code': True} if getattr(cfg, 'molecule_trust_remote_code', False) else None)
if a.random_init:
    from reward_model.model import RewardModel
    model = RewardModel(cfg).eval().to('cuda')
    print('  [CONTROL] randomly-initialized fusion+heads, pretrained encoders only')
else:
    model = load_reward_model(a.checkpoint, strict=True).eval().to('cuda')

scores = []
with torch.no_grad():
    for i in range(0, len(df), a.batch_size):
        b = df.iloc[i:i+a.batch_size]
        pe = ptok(list(b.protein_text), add_special_tokens=True, padding=True, truncation=True,
                  max_length=cfg.protein_max_length, return_tensors='pt')
        me = mtok(list(b.molecule_text), add_special_tokens=True, padding=True, truncation=True,
                  max_length=cfg.molecule_max_length, return_tensors='pt')
        out = model(protein_input_ids=pe['input_ids'].cuda(),
                    protein_attention_mask=pe['attention_mask'].cuda(),
                    molecule_input_ids=me['input_ids'].cuda(),
                    molecule_attention_mask=me['attention_mask'].cuda())
        scores.extend(out.ranking_score.float().reshape(-1).cpu().tolist())
df['score'] = scores

def groupwise(sub, min_group_size=3, min_span=0.0):
    recs = []
    for g, s in sub.groupby('target'):
        sc, p = s.score.tolist(), s.p.tolist()
        if len(sc) < min_group_size or len(set(p)) == 1 or max(p)-min(p) < min_span:
            continue
        rho = float('nan') if len(set(sc)) == 1 else float(spearmanr(sc, p).statistic)
        recs.append(dict(target=g, n=len(sc), rho=rho))
    d = [r for r in recs if math.isfinite(r['rho'])]
    if not d:
        return float('nan'), float('nan'), recs
    w = sum(r['rho']*r['n'] for r in d)/sum(r['n'] for r in d)
    return w, float(np.mean([r['rho'] for r in d])), recs

res = {'label': a.label, 'checkpoint': a.checkpoint,
       'protein_model': cfg.protein_model_name_or_path, 'protein_representation': rep,
       'molecule_model': cfg.molecule_model_name_or_path, 'benchmarks': {}}
for bench in ['JACS', 'Merck']:
    sub = df[df.bench == bench]
    w, m, recs = groupwise(sub)
    pooled = float(spearmanr(sub.score, sub.p).statistic)
    res['benchmarks'][bench] = dict(n_ligands=len(sub), n_targets=len(recs),
                                    weighted=w, macro=m, pooled=pooled, per_target=recs)
    print(f"  {bench:6s} n={len(sub):4d} targets={len(recs)}  weighted={w:.4f}  macro={m:.4f}  pooled={pooled:.4f}")
w, m, recs = groupwise(df)
res['benchmarks']['ALL'] = dict(n_ligands=len(df), n_targets=len(recs), weighted=w, macro=m,
                                pooled=float(spearmanr(df.score, df.p).statistic), per_target=recs)
print(f"  {'ALL':6s} n={len(df):4d} targets={len(recs)}  weighted={w:.4f}  macro={m:.4f}  pooled={res['benchmarks']['ALL']['pooled']:.4f}")
json.dump(res, open(a.out, 'w'), indent=2)
df[['bench','target','name','p','score','in_chembl_train']].to_csv(a.out.replace('.json','_scores.csv'), index=False)
