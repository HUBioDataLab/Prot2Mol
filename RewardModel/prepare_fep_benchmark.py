import sys, os, glob, math, yaml, pandas as pd, numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
RAW, CHEMBL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
RT_LN10 = 1.987204e-3*298.15*math.log(10)
ACC={'bace':'P56817','cdk2':'P24941','jnk1':'P45983','mcl1':'Q07820','p38':'Q16539','ptp1b':'P18031',
     'thrombin':'P00734','tyk2':'P29597','cdk8':'P49336','cmet':'P08581','eg5':'P52732','hif2a':'Q99814',
     'pfkfb3':'Q16875','shp2':'Q06124','syk':'P43405','tnks2':'Q9H2K2'}
NORM={'jnk1_manual_flips':'jnk1','mcl1_extra_flips':'mcl1','thrombin_core':'thrombin'}
rows=[]
# ---- JACS (Schrodinger public benchmark, dG kcal/mol) ----
for sdf in sorted(glob.glob(os.path.join(RAW,'jacs','*_ligands.sdf'))):
    t=NORM.get(os.path.basename(sdf).replace('_ligands.sdf',''), os.path.basename(sdf).replace('_ligands.sdf',''))
    for m in Chem.SDMolSupplier(sdf, removeHs=True):
        if m is None: continue
        dg=m.GetPropsAsDict().get('r_exp_dg')
        rows.append(dict(bench='JACS',target=t,name=m.GetProp('_Name'),smiles=Chem.MolToSmiles(m),
                         ik=Chem.MolToInchiKey(m),p=-float(dg)/RT_LN10,raw=float(dg),unit='kcal/mol',type='dg'))
# ---- Merck (MCompChem, IC50) ----
for d in sorted(glob.glob(os.path.join(RAW,'merck','*'))):
    t=os.path.basename(d)
    if t in ('eg5_alternativeloop','hif2a-jmc2023') or not os.path.isdir(d): continue
    sdf=os.path.join(d,'ligands.sdf')
    if not os.path.exists(sdf): continue
    for m in Chem.SDMolSupplier(sdf, removeHs=True):
        if m is None: continue
        pr=m.GetPropsAsDict(); k=next((x for x in pr if 'IC50' in x.upper()),None)
        if k is None: continue
        try: v=float(pr[k])
        except (TypeError,ValueError): continue
        f=1e-9 if 'nM' in k else 1e-6
        if v<=0: continue
        rows.append(dict(bench='Merck',target=t,name=m.GetProp('_Name') if m.HasProp('_Name') else '',
                         smiles=Chem.MolToSmiles(m),ik=Chem.MolToInchiKey(m),p=-math.log10(v*f),
                         raw=v,unit=k,type='ic50'))
df=pd.DataFrame(rows)
# dedupe tautomer/protomer states by (target, InChIKey); check label consistency first
g=df.groupby(['bench','target','ik']).p.agg(['nunique','min','max','count'])
incons=g[(g['max']-g['min'])>0.01]
print(f"duplicate states collapsed: {len(df)-len(g)}   with inconsistent affinity: {len(incons)}")
df=df.sort_values('name').drop_duplicates(['bench','target','ik']).reset_index(drop=True)
df['protein_accession']=df.target.map(ACC)
assert df.protein_accession.notna().all(), df[df.protein_accession.isna()].target.unique()
# ---- ChEMBL protein sequences + overlap ----
ch=[]
for s in ['train','val','test']:
    d=pd.read_parquet(f'{CHEMBL}/{s}.parquet',columns=['protein_accession','protein_sequence','smiles'])
    d=d[d.protein_accession.isin(set(ACC.values()))].copy(); d['split']=s; ch.append(d)
ch=pd.concat(ch,ignore_index=True)
seq=ch.drop_duplicates('protein_accession').set_index('protein_accession').protein_sequence.to_dict()
df['protein_sequence']=df.protein_accession.map(seq)
u=ch.drop_duplicates('smiles').copy(); u['ik']=[Chem.MolToInchiKey(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else None for s in u.smiles]
ch=ch.merge(u[['smiles','ik']],on='smiles',how='left')
tr=set(ch[ch.split=='train'].ik.dropna())
df['in_chembl_train']=df.ik.isin(tr)
df.to_parquet(OUT,index=False)
print(f"\nBENCHMARK TABLE -> {OUT}")
print(f"{'bench':6s} {'target':9s} {'acc':8s} {'ligs':>5s} {'pAff range':>13s} {'span':>5s} {'in train':>9s}")
for (b,t),gg in df.groupby(['bench','target']):
    print(f"{b:6s} {t:9s} {gg.protein_accession.iloc[0]:8s} {len(gg):5d} {gg.p.min():6.2f}-{gg.p.max():<6.2f} {gg.p.max()-gg.p.min():5.2f} {gg.in_chembl_train.sum():5d}/{len(gg):<4d}")
print(f"\nTOTAL  JACS {(df.bench=='JACS').sum()}  Merck {(df.bench=='Merck').sum()}  ALL {len(df)}")
print(f"in ChEMBL-37 train: {df.in_chembl_train.sum()}/{len(df)} ({100*df.in_chembl_train.mean():.1f}%)")
print(f"protein sequences resolved: {df.protein_sequence.notna().sum()}/{len(df)}")
