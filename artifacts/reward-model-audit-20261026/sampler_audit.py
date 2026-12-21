import sys,time,json,os
from pathlib import Path
(Path(__file__).resolve().parent/'recomputed').mkdir(exist_ok=True)
import numpy as np,pandas as pd,torch
from datasets import Dataset
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'RewardModel'))
from reward_model.training.data import RewardAssayListDataset
from reward_model.training.trainer import AssayListEpochSampler
start=time.time()
f=pd.read_parquet(ROOT/'dataset/processed/chembl_37/target_aware_random_assay_activity_balanced/train.parquet',columns=['assay_id','target_chembl_id','compound_selfies','pchembl_value','binary_label','protein_length'])
tokpath=next((ROOT/'dataset/cache/huggingface/models--HUBioDataLab--SELFormer/snapshots').glob('*/tokenizer.json'));tok=Tokenizer.from_file(str(tokpath));tok.no_padding();tok.no_truncation()
u=f.compound_selfies.unique(); lens={}
for i in range(0,len(u),4096):
 arr=tok.encode_batch(u[i:i+4096].tolist());lens.update((s,len(v.ids)) for s,v in zip(u[i:i+4096],arr))
f['molecule_length']=f.compound_selfies.map(lens);print('tokenized',len(u),'seconds',time.time()-start,'molecule_truncated_rows',int((f.molecule_length>256).sum()),flush=True)
f.molecule_length=np.minimum(f.molecule_length,256);f.protein_length=np.minimum(f.protein_length+2,1024);f['group_id']=f.target_chembl_id+'__'+f.assay_id
f=f.drop(columns=['assay_id','compound_selfies'])
for c in ['protein_input_ids','protein_attention_mask','molecule_input_ids','molecule_attention_mask']:f[c]=[[1]]*len(f)
ds=Dataset.from_pandas(f,preserve_index=False);s=RewardAssayListDataset(ds,seed=42,max_classification_only_per_item=0,include_all_assays_for_contrastive=True)
targets=f.target_chembl_id.to_numpy();pc=f.pchembl_value.to_numpy();tg=[];ac=[]
for a,c in s._bundles:
 idx=[i for _,indices,_ in a for i in indices];tg.append(targets[idx[0]]);ac.append(bool((pc[idx]>6).any()))
result={}
for bucket in [False,True]:
 sam=AssayListEpochSampler(s,seed=42,length_bucketing=bucket,batch_size=12,bucket_size_multiplier=50);order=[i for e,i in sam]; b=[order[j:j+12] for j in range(0,len(order),12)]
 unique=np.array([len(set(tg[i] for i in batch)) for batch in b]); active=np.array([sum(ac[i] for i in batch) for batch in b]);same_target_frac=[]
 for batch in b:
  tids=[tg[i] for i in batch];n=len(tids);same_target_frac.append(sum(x==y for j,x in enumerate(tids) for k,y in enumerate(tids) if j!=k)/(n*(n-1)) if n>1 else 0)
 result['bucket' if bucket else 'random']={'batches':len(b),'unique_targets_mean':float(unique.mean()),'unique_targets_q05':float(np.quantile(unique,.05)),'one_target_batches':int((unique==1).sum()),'same_target_offdiagonal_fraction_mean':float(np.mean(same_target_frac)),'zero_active_batch_count':int((active==0).sum()),'active_groups_mean':float(active.mean())}
result['seconds']=time.time()-start
(Path(__file__).resolve().parent/'recomputed'/'sampler_audit_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
