"""Per-protein ranking quality on our own val/test splits.

Affinities are comparable only inside an assay, so Spearman is computed per
assay and then aggregated to the protein:
    macro    = unweighted mean of the assay rhos
    weighted = mean weighted by the number of ligands in each assay
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ARMS = ['control', '1_no_same_ligands', '2_no_similar_ligands',
        '3_no_similar_proteins', '4_no_similar_ligands_and_proteins']
SPLITS = ['val', 'test']

ap = argparse.ArgumentParser()
ap.add_argument('--scores-dir', default='reward_model/data/split_scores')
ap.add_argument('--out-dir', default='reward_model/data/per_protein')
ap.add_argument('--names', default=None, help='optional parquet: protein_accession -> gene')
ap.add_argument('--min-assay-ligands', type=int, default=5,
                help='an assay needs at least this many ligands to contribute a rho')
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

names = {}
if a.names and os.path.exists(a.names):
    n = pd.read_parquet(a.names)
    names = dict(zip(n.protein_accession, n.gene))


def per_protein(df):
    out = []
    for acc, g in df.groupby('protein_accession'):
        sizes, rhos = [], []
        for _, ag in g.groupby('assay_group_id'):
            if len(ag) < a.min_assay_ligands or ag.pchembl_value.nunique() == 1 or ag.score.nunique() == 1:
                continue
            r = spearmanr(ag.score, ag.pchembl_value).statistic
            if np.isfinite(r):
                rhos.append((r, len(ag)))
                sizes.append(len(ag))
        if not rhos:
            continue
        rv = np.array([r for r, _ in rhos]); nv = np.array([n for _, n in rhos])
        out.append(dict(
            protein_accession=acc,
            gene=names.get(acc, ''),
            n_ligands=int(sum(sizes)),
            n_assays=g.assay_group_id.nunique(),
            n_assays_scored=len(rhos),
            median_assay_len=float(np.median(sizes)),
            macro_rho=float(rv.mean()),
            weighted_rho=float((rv * nv).sum() / nv.sum()),
        ))
    return (pd.DataFrame(out).sort_values('weighted_rho', ascending=False)
            .reset_index(drop=True))


def md_table(d, cols=None):
    cols = cols or ['protein_accession', 'gene', 'n_ligands', 'n_assays',
                    'median_assay_len', 'macro_rho', 'weighted_rho']
    hdr = {'protein_accession': 'accession', 'gene': 'gene', 'n_ligands': 'ligands',
           'n_assays': 'assays', 'median_assay_len': 'median assay',
           'macro_rho': 'macro ρ', 'weighted_rho': 'weighted ρ'}
    lines = ['| ' + ' | '.join(hdr[c] for c in cols) + ' |',
             '|' + '|'.join('---' for _ in cols) + '|']
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.3f}" if c.endswith('rho') else
                         (f"{v:.0f}" if c == 'median_assay_len' else
                          (f"{int(v):,}" if c in ('n_ligands', 'n_assays') else str(v))))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


summary = []
tables = {}
for arm in ARMS:
    for split in SPLITS:
        p = f'{a.scores_dir}/{arm}_{split}.parquet'
        if not os.path.exists(p):
            print(f'missing {p}'); continue
        d = per_protein(pd.read_parquet(p))
        tables[(arm, split)] = d
        d.to_csv(f'{a.out_dir}/{arm}_{split}.csv', index=False)
        with open(f'{a.out_dir}/{arm}_{split}.md', 'w') as f:
            f.write(f"# Per-protein ranking — {arm} / {split}\n\n"
                    f"{len(d):,} proteins. An assay contributes a rho only if it has at least "
                    f"{a.min_assay_ligands} ligands and more than one distinct pchembl value; "
                    f"`ligands` counts only those scored assays.\n"
                    f"Sorted by weighted Spearman.\n\n"
                    f"Overall: macro ρ {d.macro_rho.mean():.4f} · "
                    f"weighted ρ {(d.weighted_rho*d.n_ligands).sum()/d.n_ligands.sum():.4f}\n\n"
                    f"## Top 30\n\n{md_table(d.head(30))}\n\n"
                    f"## Bottom 15\n\n{md_table(d.tail(15))}\n")
        summary.append(dict(arm=arm, split=split, n_proteins=len(d),
                            n_ligands=int(d.n_ligands.sum()), n_assays=int(d.n_assays.sum()),
                            mean_macro=d.macro_rho.mean(),
                            lig_weighted=(d.weighted_rho*d.n_ligands).sum()/d.n_ligands.sum(),
                            frac_pos=float((d.weighted_rho > 0).mean()),
                            frac_above_05=float((d.weighted_rho > 0.5).mean())))
        print(f"{arm:38s} {split:5s} proteins={len(d):>5,}  macro={d.macro_rho.mean():.4f}  "
              f"weighted={(d.weighted_rho*d.n_ligands).sum()/d.n_ligands.sum():.4f}")

pd.DataFrame(summary).to_csv(f'{a.out_dir}/summary.csv', index=False)
import pickle
pickle.dump(tables, open(f'{a.out_dir}/tables.pkl', 'wb'))
print(f"\nwrote {len(tables)*2} files + summary.csv to {a.out_dir}/")
