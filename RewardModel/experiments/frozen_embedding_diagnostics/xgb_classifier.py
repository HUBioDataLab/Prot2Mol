"""One classification-only tree fit on fixed full-B encoder features."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score

from .study import (ROOT,OUT,DATA,PREVIOUS,MODELS,GPUS,SEED,runtime,read_json,
                    write_json,digest,format_query_input,QUERY_PREFIX,token_audit,parameter_digest)
from .analysis import Evaluation
from ..paired_generalization.baseline_common import RankingSelection

DEST=OUT/'full_b_binary_classifier'
MAX_ROUNDS=1000
PATIENCE=50
VERSION='3.4.1'


def parameters(device='cuda:0'):
    return dict(objective='binary:logistic',tree_method='hist',device=device,
        max_depth=6,eta=.05,max_bin=256,min_child_weight=1.,reg_lambda=1.,reg_alpha=0.,
        subsample=1.,colsample_bytree=1.,scale_pos_weight=1.,seed=SEED,nthread=8,
        eval_metric=['auc','aucpr','logloss'],validate_parameters=True)


def pair_features(frame,query,candidate):
    xi=frame.x_index.to_numpy(dtype=np.int64);yi=frame.y_index.to_numpy(dtype=np.int64)
    if len(xi) and (xi.min()<0 or yi.min()<0 or xi.max()>=len(query) or yi.max()>=len(candidate)):
        raise ValueError('Missing or invalid entity feature index')
    out=np.empty((len(frame),1536),dtype=np.float32)
    for start in range(0,len(frame),32768):
        stop=min(start+32768,len(frame))
        out[start:stop,:768]=query[xi[start:stop]]
        out[start:stop,768:]=candidate[yi[start:stop]]
    if not np.isfinite(out).all():raise ValueError('Nonfinite classifier features')
    return out


def classification_metrics(labels,margin):
    y=np.asarray(labels,dtype=np.int32);z=np.asarray(margin,dtype=np.float64)
    if set(np.unique(y))!={0,1} or not np.isfinite(z).all():raise ValueError('Invalid binary classification inputs')
    p=expit(z)
    return dict(rows=len(y),positive_fraction=float(y.mean()),
        log_loss=float(np.mean(np.logaddexp(0,z)-y*z)),roc_auc=float(roc_auc_score(y,z)),
        average_precision=float(average_precision_score(y,z)),brier_score=float(np.mean((p-y)**2)),
        accuracy_at_half=float(np.mean((z>=0)==y)))


def prepare():
    runtime()
    if (DEST/'prepared.json').exists():verify();return
    if DEST.exists() and any(p.is_file() for p in DEST.rglob('*')):raise RuntimeError('Inspect partial classifier preparation before reuse')
    (DEST/'private').mkdir(parents=True,exist_ok=True)
    original=read_json(OUT/'private/protocol.json')
    for name,sha in original['source_sha256'].items():
        if digest(ROOT/name)!=sha:raise ValueError('Original B data changed')
    classes=pd.read_parquet(PREVIOUS/'molecule_scaffolds.parquet').set_index('compound_id').scaffold
    units=pd.read_parquet(PREVIOUS/'assay_units.parquet').set_index('assay_id').component
    frames={};entities={'query':[],'candidate':[]}
    for partition in ('train','val'):
        cols=['target_chembl_id','assay_id','compound_id','protein_sequence','smiles','binary_label','pchembl_value']
        f=pd.read_parquet(DATA/(partition+'.parquet'),columns=cols)
        if not f.binary_label.isin([0,1]).all():raise ValueError('Stored targets are not binary')
        for side,idcol,textcol in [('query','target_chembl_id','protein_sequence'),('candidate','compound_id','smiles')]:
            entities[side].append(f[[idcol,textcol]].drop_duplicates().rename(columns={idcol:'source_id',textcol:'text'}))
        f['source_row']=np.arange(len(f));f['partition']=partition
        f['unit_source']=f.assay_id.map(units);f['category_source']=f.compound_id.map(classes)
        if f[['unit_source','category_source']].isna().any().any():raise ValueError('Missing category/unit mapping')
        f['s']=f.pchembl_value.astype('float32').astype('float64');f['label']=f.binary_label.astype('int8')
        frames[partition]=f.drop(columns=['protein_sequence','smiles','pchembl_value','binary_label'])
    tables={}
    for side in entities:
        table=pd.concat(entities[side],ignore_index=True).drop_duplicates().sort_values('source_id').reset_index(drop=True)
        if table.source_id.duplicated().any() or table.text.isna().any():raise ValueError('Inconsistent entity input')
        table.to_parquet(DEST/'private'/f'{side}_entities.parquet',index=False);tables[side]=pd.Index(table.source_id)
    combined=pd.concat(frames.values(),ignore_index=True)
    for source,alias in [('assay_id','g'),('target_chembl_id','x'),('compound_id','y'),('category_source','category'),('unit_source','unit')]:
        ids=sorted(combined[source].unique(),key=str);mapping={v:i for i,v in enumerate(ids)}
        for f in frames.values():f[alias]=f[source].map(mapping).astype('int64')
    if set(frames['train'].x)!=set(combined.x if 'x' in combined else frames['train'].x):pass
    summaries={}
    for partition,f in frames.items():
        f['x_index']=tables['query'].get_indexer(f.target_chembl_id)
        f['y_index']=tables['candidate'].get_indexer(f.compound_id)
        cols=['source_row','partition','g','x','y','category','unit','s','label','x_index','y_index']
        f[cols].to_parquet(DEST/(partition+'.parquet'),index=False)
        summaries[partition]=dict(rows=len(f),queries=int(f.x.nunique()),candidates=int(f.y.nunique()),groups=int(f.g.nunique()),
            class_counts={str(k):int(v) for k,v in f.label.value_counts().sort_index().items()})
    for col in ('g','y','category','unit'):
        if set(frames['train'][col])&set(frames['val'][col]):raise ValueError('B partition overlap')
    if not set(frames['val'].x)<=set(frames['train'].x):raise ValueError('Unexpected unseen validation queries')
    # The original pilot remains a matched-cohort diagnostic, never a selection set of its own.
    pilot=pd.read_parquet(OUT/'private/source_rows.parquet');pilot=pilot[pilot.partition=='val'].reset_index(drop=True)
    source=frames['val'].iloc[pilot.source_row.to_numpy()]
    if source.compound_id.tolist()!=pilot.y_source.tolist() or source.target_chembl_id.tolist()!=pilot.x_source.tolist():
        raise ValueError('Pilot source indexing changed')
    pd.DataFrame(dict(validation_row=pilot.source_row)).to_parquet(DEST/'pilot_rows.parquet',index=False)
    summary=dict(partitions=summaries,unique_queries=len(tables['query']),unique_candidates=len(tables['candidate']),
        feature_width=1536,query_width=768,candidate_width=768,encoder_training=False,test_data_read=False)
    write_json(DEST/'sample_summary.json',summary)
    write_json(DEST/'private/protocol.json',dict(models=MODELS,source_sha256=original['source_sha256'],
        target='Existing stored binary_label; no new thresholding or relabeling; all source rows retained',
        features='Concatenated pretrained final-layer content means, no learned projection, fusion or coordinate alignment',
        pooling='Exclude special tokens/padding and the query fixed prefix',parameters=parameters(),
        max_rounds=MAX_ROUNDS,early_stopping_rounds=PATIENCE,selection='Minimum validation binary log loss only',
        seed=SEED,scientific_fits=1,hyperparameter_search=False,encoder_updates=0,
        classification_only=True,test_data_read=False,
        api_reference='https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.callback.EarlyStopping',
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    names=['train.parquet','val.parquet','pilot_rows.parquet','sample_summary.json','private/protocol.json','private/query_entities.parquet','private/candidate_entities.parquet']
    write_json(DEST/'prepared.json',dict(files={n:digest(DEST/n) for n in names}))
    print('Prepared full B classifier',json.dumps(summary),flush=True)


def verify():
    for name,sha in read_json(DEST/'prepared.json')['files'].items():
        if digest(DEST/name)!=sha:raise ValueError('Frozen classifier contract changed: '+name)


def gpu_guard(gpu):
    runtime();verify()
    if gpu not in GPUS or os.environ.get('CUDA_VISIBLE_DEVICES')!=GPUS[gpu]:raise ValueError('Unauthorized GPU')


def extract(side,shard,shards,gpu):
    gpu_guard(gpu)
    output=DEST/'features'/f'{side}_{shard}';output.mkdir(parents=True,exist_ok=True)
    if (output/'complete.json').exists():
        for n,sha in read_json(output/'complete.json')['files'].items():
            if digest(output/n)!=sha:raise ValueError('Completed feature shard changed')
        return
    if any(output.iterdir()):raise RuntimeError('Inspect incomplete feature shard')
    import torch
    from transformers import AutoConfig,AutoTokenizer,AutoModel,T5EncoderModel
    torch.set_num_threads(4);torch.manual_seed(SEED)
    spec=MODELS[side];common=dict(revision=spec['revision'],local_files_only=True)
    tokenizer=AutoTokenizer.from_pretrained(spec['id'],**common)
    config=AutoConfig.from_pretrained(spec['id'],trust_remote_code=side=='candidate',**common)
    if side=='query':model=T5EncoderModel.from_pretrained(spec['id'],config=config,**common)
    else:
        config.deterministic_eval=True
        model=AutoModel.from_pretrained(spec['id'],config=config,trust_remote_code=True,**common)
    model.eval().requires_grad_(False);before=parameter_digest(model)
    if before!=read_json(OUT/'embeddings'/(side+'_pretrained')/'complete.json')['parameter_sha256']:
        raise ValueError('Encoder differs from the fixed pilot checkpoint')
    model.to('cuda:0')
    table=pd.read_parquet(DEST/'private'/f'{side}_entities.parquet')
    positions=np.arange(shard,len(table),shards,dtype=np.int64);records=table.iloc[positions]
    if side=='query':texts=[format_query_input(t) for t in records.text]
    else:
        from rdkit import Chem,RDLogger
        RDLogger.DisableLog('rdApp.*')
        def canonical(t):
            m=Chem.MolFromSmiles(t)
            if m is None:raise ValueError('Unparseable candidate input')
            return Chem.MolToSmiles(m,canonical=True,isomericSmiles=False)
        texts=[canonical(t) for t in records.text]
    lengths,audit=token_audit(tokenizer,texts)
    if (side=='query' and audit['unknown_tokens']) or audit['unknown_tokens']/max(1,audit['total_tokens'])>.01:
        raise ValueError('Encoder input contract failed')
    prefix=len(tokenizer(QUERY_PREFIX,add_special_tokens=False)['input_ids']) if side=='query' else 0
    if side=='query' and prefix!=4:raise ValueError('Unexpected query prefix tokenization')
    values=np.lib.format.open_memmap(output/'features.npy',mode='w+',dtype='float32',shape=(len(records),768))
    order=np.argsort(lengths,kind='stable');size=16 if side=='query' else 64;repeat_error=None;start=time.time()
    for begin in range(0,len(order),size):
        ix=order[begin:begin+size]
        tokens=tokenizer([texts[i] for i in ix],padding=True,truncation=True,max_length=spec['max_length'],return_special_tokens_mask=True,return_tensors='pt')
        special=tokens.pop('special_tokens_mask').to('cuda:0').bool()
        tokens={k:v.to('cuda:0') for k,v in tokens.items() if k in ('input_ids','attention_mask')}
        mask=tokens['attention_mask'].bool()&~special
        if prefix:mask[:,:prefix]=False
        if not mask.any(1).all():raise ValueError('Empty content input')
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            hidden=model(**tokens).last_hidden_state
            pooled=(hidden.float()*mask[...,None]).sum(1)/mask.sum(1)[:,None]
            if repeat_error is None:
                repeat_error=float((hidden.float()-model(**tokens).last_hidden_state.float()).abs().max())
                if repeat_error>1e-5:raise ValueError('Nondeterministic encoder')
        arr=pooled.cpu().numpy()
        if not np.isfinite(arr).all():raise ValueError('Nonfinite features')
        values[ix]=arr
        if begin%(size*100)==0:write_json(output/'progress.json',dict(completed=min(begin+size,len(order)),total=len(order),seconds=time.time()-start))
    values.flush();np.save(output/'positions.npy',positions)
    if parameter_digest(model)!=before:raise ValueError('Encoder weights changed')
    write_json(output/'complete.json',dict(side=side,shard=shard,shards=shards,rows=len(records),input_audit=audit,
        truncated_inputs=int((lengths>spec['max_length']).sum()),parameters_unchanged=True,optimizer_created=False,
        prefix_tokens=prefix,parameter_sha256=before,repeat_forward_max_abs_difference=repeat_error,
        files={n:digest(output/n) for n in ('features.npy','positions.npy')},seconds=time.time()-start))
    print(side,shard,'feature extraction complete',flush=True)


def merge():
    verify();manifest={}
    for side,shards in [('query',1),('candidate',3)]:
        n=len(pd.read_parquet(DEST/'private'/f'{side}_entities.parquet',columns=['source_id']))
        path=DEST/'features'/f'{side}.npy'
        values=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(n,768));seen=np.zeros(n,bool)
        records=[]
        for shard in range(shards):
            folder=DEST/'features'/f'{side}_{shard}';record=read_json(folder/'complete.json')
            for name,sha in record['files'].items():
                if digest(folder/name)!=sha:raise ValueError('Feature shard mismatch')
            ix=np.load(folder/'positions.npy');part=np.load(folder/'features.npy',mmap_mode='r')
            if seen[ix].any() or part.shape!=(len(ix),768):raise ValueError('Invalid shard coverage')
            values[ix]=part;seen[ix]=True;records.append(record)
        if not seen.all():raise ValueError('Missing feature rows')
        values.flush();manifest[side]=dict(rows=n,sha256=digest(path),shards=records)
    write_json(DEST/'features/complete.json',manifest)


def fit(gpu):
    gpu_guard(gpu)
    import xgboost as xgb
    if xgb.__version__!=VERSION:raise ValueError('Unexpected tree implementation version')
    if (DEST/'model.ubj').exists():raise RuntimeError('Refusing an additional scientific fit')
    manifest=read_json(DEST/'features/complete.json');vectors={}
    for side in ('query','candidate'):
        path=DEST/'features'/f'{side}.npy'
        if digest(path)!=manifest[side]['sha256']:raise ValueError('Features changed')
        vectors[side]=np.load(path,mmap_mode='r')
    frames={s:pd.read_parquet(DEST/(s+'.parquet')) for s in ('train','val')}
    matrices={}
    for part in ('train','val'):
        data=pair_features(frames[part],vectors['query'],vectors['candidate'])
        matrices[part]=xgb.QuantileDMatrix(data,label=frames[part].label.to_numpy(),max_bin=256,nthread=8,
            ref=matrices.get('train') if part=='val' else None)
        del data;gc.collect();print(part,'quantile matrix ready',flush=True)
    selector=RankingSelection(pd.DataFrame(dict(group_id=frames['val'].g,pchembl_value=frames['val'].s)))
    history={};diagnostics=[];started=time.time()
    class Record(xgb.callback.TrainingCallback):
        def after_iteration(self,model,epoch,evals_log):
            if (epoch+1)%25==0:
                diagnostics.append(dict(round=epoch+1,**selector(model.predict(matrices['val'],output_margin=True))))
            if epoch==0 or (epoch+1)%10==0:
                write_json(DEST/'progress.json',dict(round=epoch+1,seconds=time.time()-started,
                    latest={s:{m:float(v[-1]) for m,v in metrics.items()} for s,metrics in evals_log.items()}))
                write_json(DEST/'training_history.json',evals_log)
            return False
    stop=xgb.callback.EarlyStopping(rounds=PATIENCE,metric_name='logloss',data_name='val',maximize=False,save_best=True)
    model=xgb.train(parameters(),matrices['train'],num_boost_round=MAX_ROUNDS,
        evals=[(matrices['train'],'train'),(matrices['val'],'val')],evals_result=history,
        callbacks=[Record(),stop],verbose_eval=25)
    model.save_model(DEST/'model.ubj')
    (DEST/'private/model_config.json').write_text(model.save_config())
    write_json(DEST/'training_history.json',history);write_json(DEST/'ranking_trajectory.json',diagnostics)
    best=int(model.best_iteration)+1
    if model.num_boosted_rounds()!=best:raise ValueError('Best classification checkpoint not retained')
    if abs(float(model.best_score)-min(history['val']['logloss']))>1e-9:raise ValueError('Selection rule mismatch')
    results={};predictions={}
    for part in ('train','val'):
        margin=model.predict(matrices[part],output_margin=True).astype(np.float32)
        np.save(DEST/(part+'_margin.npy'),margin);predictions[part]=margin
        results[part]=classification_metrics(frames[part].label,margin)
        results[part]['native_interpolated_pr_auc']=float(history[part]['aucpr'][best-1])
        ranker=RankingSelection(pd.DataFrame(dict(group_id=frames[part].g,pchembl_value=frames[part].s)))
        results[part]['ranking']=ranker(margin)
    # Independently reload on CPU and compare native raw-feature predictions.
    check=xgb.Booster();check.load_model(DEST/'model.ubj');check.set_param({'device':'cpu','nthread':4})
    indices=np.arange(0,len(frames['val']),max(1,len(frames['val'])//1000))
    raw=pair_features(frames['val'].iloc[indices],vectors['query'],vectors['candidate'])
    other=check.predict(xgb.DMatrix(raw),output_margin=True)
    error=float(np.max(np.abs(other-predictions['val'][indices])))
    if error>1e-5:raise ValueError('Saved model raw-feature CPU predictions disagree')
    pilot=pd.read_parquet(OUT/'sample.parquet');pilot=pilot[pilot.partition=='val'].reset_index(drop=True)
    rows=pd.read_parquet(DEST/'pilot_rows.parquet').validation_row.to_numpy()
    pe=Evaluation(pilot);pm=predictions['val'][rows];pilot_metrics=pe.summarize(pm)
    independent=[]
    for _,ix in pilot.groupby('g',sort=True).indices.items():
        y=pilot.iloc[ix].s.to_numpy();z=pm[ix]
        if np.ptp(y)>=.5 and np.ptp(z)>0:independent.append(float(spearmanr(y,z).statistic))
    if len(independent)!=pilot_metrics['defined_groups'] or abs(np.mean(independent)-pilot_metrics['macro_spearman'])>1e-12:
        raise ValueError('Independent pilot metric differs')
    anchor=pd.read_parquet(OUT/'decision_followup/shareable/anchor_predictions.parquet')
    comparisons={name:pe.difference(pm,anchor[name].to_numpy()) for name in ('true','swapped','frozen_global')}
    predictions_frame=frames['val'].copy();predictions_frame['margin']=predictions['val'];predictions_frame['probability']=expit(predictions['val'].astype(float))
    predictions_frame.to_parquet(DEST/'validation_predictions.parquet',index=False)
    pilot_out=pilot.copy();pilot_out['margin']=pm;pilot_out.to_parquet(DEST/'pilot_predictions.parquet',index=False)
    prior=float(frames['train'].label.mean());baseline=classification_metrics(frames['val'].label,np.full(len(frames['val']),np.log(prior/(1-prior))))
    result=dict(metrics=results,training_prior_validation_baseline=baseline,pilot_metrics=pilot_metrics,pilot_comparisons=comparisons,
        best_round=best,completed_rounds=len(history['val']['logloss']),best_validation_log_loss=float(model.best_score),
        selection='minimum validation classification log loss',scientific_fits=1,encoder_updates=0,
        xgboost_version=xgb.__version__,cpu_prediction_max_abs_difference=error,cpu_prediction_rows=len(indices),
        model_sha256=digest(DEST/'model.ubj'),feature_sha256={s:manifest[s]['sha256'] for s in manifest},
        seconds=time.time()-started)
    write_json(DEST/'fit_complete.json',result);print('One binary classifier fit complete',json.dumps(result),flush=True)


def report():
    runtime();verify();result=read_json(DEST/'fit_complete.json');summary=read_json(DEST/'sample_summary.json')
    if digest(DEST/'model.ubj')!=result['model_sha256']:raise ValueError('Saved tree model changed')
    share=DEST/'shareable';share.mkdir(exist_ok=True);history=read_json(DEST/'training_history.json')
    manifest=read_json(DEST/'features/complete.json')
    extraction={side:[{k:r[k] for k in ('shard','rows','input_audit','truncated_inputs','parameters_unchanged','optimizer_created','prefix_tokens','repeat_forward_max_abs_difference')} for r in value['shards']] for side,value in manifest.items()}
    write_json(share/'extraction_checks.json',extraction)
    for n in ('sample_summary.json','fit_complete.json','training_history.json','ranking_trajectory.json','validation_predictions.parquet','pilot_predictions.parquet'):
        (share/n).write_bytes((DEST/n).read_bytes())
    rows=[]
    for p,m in result['metrics'].items():
        rows.append(f'| {p} | {m["log_loss"]:.4f} | {m["roc_auc"]:.4f} | {m["native_interpolated_pr_auc"]:.4f} | {m["average_precision"]:.4f} | {m["ranking"]["macro_spearman"]:.4f} |')
    pilot=result['pilot_metrics'];ci=pilot['interval95'];best=result['best_round'];prior=result['training_prior_validation_baseline']
    text=f'''# Frozen-feature binary classifier

One tree classifier was trained on the full existing B training partition: {summary['partitions']['train']['rows']:,} rows, with {summary['partitions']['val']['rows']:,} validation rows. Both encoders remained frozen. No ranking loss, contrastive loss, encoder training, layer search or hyperparameter sweep was used. Test data were not read.

The input is a concatenation of final-layer content-mean vectors from two independent pretrained encoders: 768 + 768 = 1,536 features. Their native coordinates are not aligned or multiplied. The exported vocabulary/pooling contract matches the preceding frozen pilot. All original rows and stored binary labels are retained; scalar ranking outcomes are used only for evaluation. Training has {summary['partitions']['train']['class_counts']['0']:,} class-0 and {summary['partitions']['train']['class_counts']['1']:,} class-1 rows; validation has {summary['partitions']['val']['class_counts']['0']:,} and {summary['partitions']['val']['class_counts']['1']:,}, respectively. Candidate identities, categories and groups do not cross partitions.

The single fixed configuration uses binary logistic loss, depth 6, learning rate 0.05, histogram bins 256, minimum child weight 1, L2 penalty 1, full row/column sampling, and no class reweighting. The maximum is 1,000 rounds, with 50-round early stopping on validation log loss. The retained model has **{best} rounds**; the run evaluated {result['completed_rounds']} rounds. Selection did not use ranking results.

| Partition | Log loss | ROC AUC | Interpolated PR AUC | Average precision | Macro Spearman |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

The constant training-prevalence predictor has validation log loss **{prior['log_loss']:.4f}**, ROC AUC **{prior['roc_auc']:.4f}**, and average precision **{prior['average_precision']:.4f}**. The two PR summaries use different integration conventions and are reported separately. Classification metrics are row-weighted; macro Spearman is group-weighted and uses the original group eligibility rule (at least three rows and scalar range at least 0.5). Constant predictions remain undefined and coverage is recorded in `fit_complete.json`.

On the original pilot's 955 eligible groups, the classifier has macro Spearman **{pilot['macro_spearman']:.4f}**, interval **[{ci[0]:.4f}, {ci[1]:.4f}]**, with **{pilot['defined_groups']} defined groups**. The earlier model on these same observations scored 0.1794 with true queries, 0.1216 with swapped queries, and the frozen global direction scored 0.0997. Paired differences and coverage are in `fit_complete.json`. The classifier uses the full training partition, whereas the frozen global direction used 10,000 training references; this is an anchoring comparison, not an isolated algorithm comparison.

![Classification training curves](training_curves.png)

Learning curves retain every evaluated round. Validation ranking diagnostics are recorded every 25 rounds without affecting stopping or selection. Training metrics describe in-sample behavior. These validation results are selection-exposed and do not constitute a new test result.

Encoder parameter hashes were unchanged and match the earlier pilot. Input audits, truncation counts and repeated-forward checks are included. Reloading the saved classifier on CPU reproduced raw-feature validation predictions within {result['cpu_prediction_max_abs_difference']:.3g}; the pilot macro was independently recalculated. All model inputs and source identity mappings remain private; anonymous validation predictions, metrics and curves are included. Exact numerical values may remain matchable to other copies.
'''
    (share/'report.md').write_text(text)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for ax,key,label in zip(axes,['logloss','auc','aucpr'],['Binary log loss','ROC AUC','Interpolated PR AUC']):
        for split in ('train','val'):ax.plot(np.arange(1,len(history[split][key])+1),history[split][key],label=split)
        ax.axvline(best,color='gray',ls='--',label='selected round');ax.set(xlabel='Boosting round',ylabel=label);ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=8);fig.savefig(share/'training_curves.png',dpi=180,metadata={'Software':'plot'});plt.close(fig)
    forbidden=re.compile(r'prot2mol|prott5|molformer|chembl|smiles|selfies|scaffold|protein|molecule|atum|atabey|Rostlab|HUBioDataLab|/home/|/Users/',re.I)
    for p in share.iterdir():
        if p.suffix in ('.json','.md') and forbidden.search(p.read_text()):raise ValueError('Non-neutral public text: '+p.name)
        if p.suffix=='.parquet':
            f=pd.read_parquet(p)
            if forbidden.search(' '.join(f.columns)):raise ValueError('Non-neutral public schema')
            for c in f.select_dtypes(include=['object','string']):
                if any(forbidden.search(str(v)) for v in f[c].unique()):raise ValueError('Non-neutral public value')
    write_json(share/'checksums.json',{p.name:digest(p) for p in sorted(share.iterdir()) if p.name!='checksums.json'})
    archive=DEST/'frozen_binary_classifier.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(share.iterdir()):
            entry=zipfile.ZipInfo('frozen_binary_classifier/'+p.name,date_time=(1980,1,1,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED;z.writestr(entry,p.read_bytes())
    write_json(DEST/'complete.json',dict(archive_sha256=digest(archive),scientific_fits=1,encoder_updates=0,completed=time.time()))
    print('Classifier report and archive complete',flush=True)


def run():
    prepare();(DEST/'logs').mkdir(exist_ok=True)
    jobs=[]
    for side,shard,shards,gpu in [('query',0,1,0),('candidate',0,3,2),('candidate',1,3,5),('candidate',2,3,6)]:
        name=f'{side}_{shard}';log=(DEST/'logs'/(name+'.log')).open('a')
        env={**os.environ,'CUDA_VISIBLE_DEVICES':GPUS[gpu],'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'}
        p=subprocess.Popen([sys.executable,'-m','experiments.frozen_embedding_diagnostics.xgb_classifier','extract','--side',side,'--shard',str(shard),'--shards',str(shards),'--gpu',str(gpu)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        jobs.append((name,p,log))
    write_json(DEST/'workers.json',[dict(name=n,pid=p.pid) for n,p,_ in jobs])
    exits=[]
    for name,p,log in jobs:exits.append(dict(name=name,exit_code=p.wait()));log.close()
    write_json(DEST/'extraction_exit.json',exits)
    if any(e['exit_code'] for e in exits):raise RuntimeError('Frozen extraction worker failed')
    merge()
    env={**os.environ,'CUDA_VISIBLE_DEVICES':GPUS[0],'OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8'}
    with (DEST/'logs/classifier.log').open('a') as log:
        subprocess.run([sys.executable,'-m','experiments.frozen_embedding_diagnostics.xgb_classifier','fit','--gpu','0'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    report()


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','extract','fit','report','run']);p.add_argument('--side',choices=['query','candidate']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--gpu',type=int)
    args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='extract':extract(args.side,args.shard,args.shards,args.gpu)
    elif args.action=='fit':fit(args.gpu)
    elif args.action=='report':report()
    else:run()


if __name__=='__main__':main()
