import pandas as pd, numpy as np, json, sys, time, importlib.util
from pathlib import Path
(Path(__file__).resolve().parent/'recomputed').mkdir(exist_ok=True)
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('scaffold_component_split', ROOT/'RewardModel/reward_model/training/scaffold_component_split.py')
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
if __name__=='__main__':
 t=time.time()
 cols=['assay_id','target_chembl_id','compound_id','smiles','binary_label','pchembl_value','activity_type','protein_length']
 frame=pd.read_parquet(ROOT/'dataset/processed/chembl_37/protein_cluster_50_activity_balanced/all.parquet',columns=cols)
 print('source',len(frame),'unique_smiles',frame.smiles.nunique(),flush=True)
 mapping,counts=mod.compute_scaffold_nodes(frame.smiles,num_proc=4)
 print('scaffold_secs',time.time()-t,counts,flush=True)
 mod.compute_scaffold_nodes=lambda *args,**kwargs:(mapping,counts)
 a,b,c,s=mod.split_scaffold_components(frame,num_proc=1,seed=42,balance_restarts=64)
 for name,f in [('train',a),('val',b),('test',c)]:
  p=f.groupby('assay_id').pchembl_value.agg(['size','min','max'])
  s['split_stats'][name]['activity_type_counts']=f.activity_type.value_counts().to_dict()
  s['split_stats'][name]['overlength_rows']=int((f.protein_length>1022).sum())
  s['split_stats'][name]['assay_size_median']=float(p['size'].median())
  s['split_stats'][name]['assay_size_mean']=float(p['size'].mean())
  s['split_stats'][name]['ranking_eligible']=int(((p['size']>=3)&((p['max']-p['min'])>=.5)).sum())
  s['split_stats'][name]['acyclic_rows']=int((f.smiles.map(mapping)==mod.ACYCLIC_NODE).sum())
  s['split_stats'][name]['pchembl_mean']=float(f.pchembl_value.mean())
 from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score
 s['lookup_baselines']=[]
 for label_mode in ['raw','median_within_split']:
  frames={name:f.copy() for name,f in [('train',a),('val',b),('test',c)]}
  if label_mode=='median_within_split':
   for f in frames.values():f.binary_label=(f.groupby(['target_chembl_id','compound_id']).pchembl_value.transform('median')>=6).astype(int)
  tr=frames['train'];prior=float(tr.binary_label.mean());tp=tr.groupby('target_chembl_id').binary_label.mean();mp=tr.groupby('compound_id').binary_label.mean()
  for name in ['val','test']:
   f=frames[name]
   for base,pr in [('target_prior',f.target_chembl_id.map(tp).fillna(prior)),('molecule_prior',f.compound_id.map(mp).fillna(prior))]:
    s['lookup_baselines'].append({'label_mode':label_mode,'split':name,'baseline':base,'auroc':roc_auc_score(f.binary_label,pr),'auprc':average_precision_score(f.binary_label,pr),'accuracy':accuracy_score(f.binary_label,pr>=.5)})
 s['elapsed_seconds']=time.time()-t
 (Path(__file__).resolve().parent/'recomputed'/'scaffold_reconstruction_summary.json').write_text(json.dumps(s,indent=2))
 print(json.dumps(s,indent=2),flush=True)
