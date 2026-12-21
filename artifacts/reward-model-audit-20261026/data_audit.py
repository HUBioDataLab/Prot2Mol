from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,accuracy_score
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'recomputed';OUT.mkdir(exist_ok=True);BASE=ROOT/'dataset/processed/chembl_37/target_aware_random_assay_activity_balanced'
cols=['target_chembl_id','compound_id','pchembl_value','binary_label','assay_id','activity_type','protein_length']
frames={s:pd.read_parquet(BASE/f'{s}.parquet',columns=cols) for s in ['train','val','test']}; key=['target_chembl_id','compound_id']; train=frames['train']
tm=train.groupby(key).pchembl_value.median(); pooled=pd.concat(frames.values(),ignore_index=True).groupby(key).pchembl_value.median()
changed=((tm>=6).astype(int)!=(pooled.reindex(tm.index)>=6).astype(int));result={'source_dir':str(BASE),'label_leakage':{'train_pairs_changed_by_heldout':int(changed.sum()),'train_rows_changed_by_heldout':int(pd.MultiIndex.from_frame(train[key]).isin(changed[changed].index).sum())},'splits':{},'baselines':[]}
pri=float(train.binary_label.mean());t=train.groupby('target_chembl_id').binary_label.mean();m=train.groupby('compound_id').binary_label.mean();p=train.groupby(key).binary_label.mean()
for s,f in frames.items():
 idx=pd.MultiIndex.from_frame(f[key]); own=f.groupby(key).pchembl_value.median();change=(own>=6).astype(int)!=(pooled.reindex(own.index)>=6).astype(int)
 result['splits'][s]={'rows':len(f),'positive_rate':float(f.binary_label.mean()),'unique_pairs':len(own),'rows_pair_seen_train':int(idx.isin(tm.index).sum()),'pairs_seen_train':int(own.index.isin(tm.index).sum()),'rows_compound_seen_train':int(f.compound_id.isin(set(train.compound_id)).sum()),'labels_changed_by_other_splits_rows':int(idx.isin(change[change].index).sum()),'labels_changed_by_pooling_any_rows':int(((pooled.reindex(idx).values>=6).astype(int)!=f.binary_label.values).sum()),'long_protein_rows':int((f.protein_length>1022).sum()),'mixed_type_rows':int(f.activity_type.str.contains('|',regex=False).sum()),'sha256':hashlib.sha256((BASE/f'{s}.parquet').read_bytes()).hexdigest()}
 if s!='train':
  predt=f.target_chembl_id.map(t).fillna(pri).to_numpy();predm=f.compound_id.map(m).fillna(pri).to_numpy();predp=p.reindex(idx).to_numpy();predp=np.where(np.isnan(predp),predt,predp)
  for n,pr in [('target_prior',predt),('molecule_prior',predm),('pair_prior_else_target',predp)]: result['baselines'].append({'split':s,'baseline':n,'auroc':roc_auc_score(f.binary_label,pr),'auprc':average_precision_score(f.binary_label,pr),'accuracy':accuracy_score(f.binary_label,pr>=.5)})
semantic_frame=pd.concat([v.assign(split=k) for k,v in frames.items()],ignore_index=True)
semantic_frame['median_label']=(semantic_frame.groupby(key).pchembl_value.transform('median')>=6).astype(int)
result['threshold_and_harmonization_semantics']={}
for name,g in [('all',semantic_frame),*list(semantic_frame.groupby('split'))]:
 result['threshold_and_harmonization_semantics'][name]={'rows':len(g),'raw_pchembl_exactly_6':int((g.pchembl_value==6).sum()),'median_label0_raw_gt6':int(((g.median_label==0)&(g.pchembl_value>6)).sum()),'median_label1_raw_lt6':int(((g.median_label==1)&(g.pchembl_value<6)).sum()),'median_label0_raw_ge6':int(((g.median_label==0)&(g.pchembl_value>=6)).sum()),'median_label1_raw_le6':int(((g.median_label==1)&(g.pchembl_value<=6)).sum())}
(OUT/'data_audit_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
