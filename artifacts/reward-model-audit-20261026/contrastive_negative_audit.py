from pathlib import Path
import runpy,json,time
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent/'recomputed';OUT.mkdir(exist_ok=True)
start=time.time()
ctx=runpy.run_path(str(Path(__file__).resolve().parent/'sampler_audit.py'))
ds=ctx['s'];Sampler=ctx['AssayListEpochSampler']
f=pd.read_parquet(ROOT/'dataset/processed/chembl_37/target_aware_random_assay_activity_balanced/train.parquet',columns=['target_chembl_id','compound_id','protein_sequence','pchembl_value'])
target,_=pd.factorize(f.target_chembl_id,sort=True);mol,molunique=pd.factorize(f.compound_id,sort=True);seq,_=pd.factorize(f.protein_sequence,sort=True);pc=f.pchembl_value.to_numpy();n_mol=len(molunique)
pair=target.astype(np.int64)*n_mol+mol;pair_df=pd.DataFrame({'pair':pair,'pc':pc}).groupby('pair').pc.agg(['min','max'])
positives={'any_measurement_gt6':pair_df.index.to_numpy()[pair_df['max'].to_numpy()>6],'all_measurements_gt6':pair_df.index.to_numpy()[pair_df['min'].to_numpy()>6]}
print('global positive indexes', {k:len(v) for k,v in positives.items()},flush=True)
result={'dataset':'current local raw random-assay training parquet only','epoch':0,'batch_size_assay_lists':12,'source_rows':len(f),'known_positive_definition':'Target-compound edge; any or all training measurements >6. No heldout labels. Endpoint types pooled as current target-only identity.','source_active_pairs':{k:len(v) for k,v in positives.items()},'orders':{}}
for bucketing in [False,True]:
 sampler=Sampler(ds,seed=42,length_bucketing=bucketing,batch_size=12,bucket_size_multiplier=50);order=[i for e,i in sampler]
 stats={'batches':0,'assay_query_rows':0,'active_assay_query_rows':0,'sampled_ligand_occurrences':0,'active_ligand_occurrences':0,'unmasked_cross_assay_cells':0,'protein_to_molecule_negative_slots':0,'molecule_to_protein_negative_slots':0,'alias_query_pairs':0,'alias_unmasked_cells':0,'alias_unmasked_active_ligand_cells':0,'batches_with_alias_contradiction':0,'known_positives':{k:{'unmasked_cells':0,'query_rows_with_known_positive':0,'active_query_rows_with_known_positive':0,'protein_to_molecule_negative_slots':0,'molecule_to_protein_negative_slots':0,'active_ligands_with_known_positive_negative_target':0,'batches_affected':0} for k in positives}}
 for batch_start in range(0,len(order),12):
  batch=order[batch_start:batch_start+12];lists=[np.asarray(indices,dtype=np.int64) for item in batch for _,indices,_ in ds._bundles[item][0]];qids=np.array([idx[0] for idx in lists]);inds=np.concatenate(lists);owners=np.concatenate([np.full(len(v),i) for i,v in enumerate(lists)]);qtarget=target[qids];qseq=seq[qids];cmol=mol[inds];ctarget=target[inds];cactive=pc[inds]>6;n=len(lists)
  membership=np.arange(n)[:,None]==owners[None,:];same_target=qtarget[:,None]==ctarget[None,:];duplicate_mol=np.stack([np.isin(cmol,mol[v]) for v in lists]);eligible=(~membership)&(~same_target)&(~duplicate_mol);active_per_q=np.array([int((pc[v]>6).sum()) for v in lists]);active_q=active_per_q>0
  code=qtarget[:,None].astype(np.int64)*n_mol+cmol[None,:]
  alias=(qseq[:,None]==seq[inds][None,:])&(qtarget[:,None]!=ctarget[None,:]);alias_unmasked=alias&eligible;alias_active=alias_unmasked&cactive[None,:]
  stats['batches']+=1;stats['assay_query_rows']+=n;stats['active_assay_query_rows']+=int(active_q.sum());stats['sampled_ligand_occurrences']+=len(inds);stats['active_ligand_occurrences']+=int(cactive.sum());stats['unmasked_cross_assay_cells']+=int(eligible.sum());stats['protein_to_molecule_negative_slots']+=int((eligible.sum(1)*active_per_q).sum());stats['molecule_to_protein_negative_slots']+=int((eligible&cactive[None,:]).sum());stats['alias_query_pairs']+=int(((qseq[:,None]==qseq[None,:])&(qtarget[:,None]!=qtarget[None,:])).sum());stats['alias_unmasked_cells']+=int(alias_unmasked.sum());stats['alias_unmasked_active_ligand_cells']+=int(alias_active.sum());stats['batches_with_alias_contradiction']+=int(alias_active.any())
  for key,pos in positives.items():
   ix=np.searchsorted(pos,code);known=(ix<len(pos))&(pos[np.minimum(ix,len(pos)-1)]==code);bad=known&eligible;badactive=bad&cactive[None,:];out=stats['known_positives'][key];out['unmasked_cells']+=int(bad.sum());out['query_rows_with_known_positive']+=int(bad.any(1).sum());out['active_query_rows_with_known_positive']+=int((bad.any(1)&active_q).sum());out['protein_to_molecule_negative_slots']+=int((bad.sum(1)*active_per_q).sum());out['molecule_to_protein_negative_slots']+=int(badactive.sum());out['active_ligands_with_known_positive_negative_target']+=int(badactive.any(0).sum());out['batches_affected']+=int(bad.any())
 for out in stats['known_positives'].values():
  out['matrix_cell_fraction']=out['unmasked_cells']/stats['unmasked_cross_assay_cells'];out['protein_to_molecule_negative_fraction']=out['protein_to_molecule_negative_slots']/stats['protein_to_molecule_negative_slots'];out['molecule_to_protein_negative_fraction']=out['molecule_to_protein_negative_slots']/stats['molecule_to_protein_negative_slots'];out['active_query_fraction']=out['active_query_rows_with_known_positive']/stats['active_assay_query_rows'];out['active_ligand_fraction']=out['active_ligands_with_known_positive_negative_target']/stats['active_ligand_occurrences']
 result['orders']['length_bucket' if bucketing else 'random']=stats;print(json.dumps({'order':'length_bucket' if bucketing else 'random',**stats},indent=2),flush=True)
result['elapsed_seconds']=time.time()-start
(OUT/'contrastive_negative_audit_summary.json').write_text(json.dumps(result,indent=2));print('saved',time.time()-start,flush=True)
