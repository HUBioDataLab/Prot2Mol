"""Q30/E38: seven loss systems and auxiliary-loss contrasts with R present."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

if __package__:
    from . import loss_subset_analysis as legacy
    from .run import ROOT,WORK,sha256
    from . import two_seed_summary as controlled_summary,control_plan,two_seed_policy,similarity_composition
else:
    import loss_subset_analysis as legacy
    from run import ROOT,WORK,sha256
    import two_seed_summary as controlled_summary,control_plan,two_seed_policy,similarity_composition

read=controlled_summary.read
immutable=controlled_summary.immutable
finite=controlled_summary.selected_analysis.finite_json
SUBSETS={s:('full' if s=='RBC' else 'loss_'+s) for s in ('R','B','C','RB','RC','BC','RBC')}
READOUTS={s:('ranking_head' if 'R' in s else 'activity_logit' if 'B' in s else 'cosine') for s in SUBSETS}
ANCHORED=('R','RB','RC','RBC')
CONTRASTS={
    'B_given_R':dict(RB=1,R=-1),
    'B_given_RC':dict(RBC=1,RC=-1),
    'C_given_R':dict(RC=1,R=-1),
    'C_given_RB':dict(RBC=1,RB=-1),
    'B_by_C_given_R':dict(RBC=1,RB=-1,RC=-1,R=1),
}


def software():
    result=controlled_summary.software()
    result['source_sha256'][str(Path(__file__).relative_to(ROOT))]=sha256(Path(__file__))
    legacy_path = Path(legacy.__file__)
    result['source_sha256'][str(legacy_path.relative_to(ROOT))] = sha256(legacy_path)
    return result


validate_grid=legacy.validate_grid
paired_effects=legacy.paired_effects


def summarize_effects(effects):
    expected={(rule,split,regime,seed) for rule in controlled_summary.RULES for split in ('val','test') for regime in ('A','B') for seed in controlled_summary.SEEDS}
    if set(effects)!=expected:raise ValueError('Need every rule, partition, regime and seed')
    result={}
    for rule in controlled_summary.RULES:
        result[rule]={}
        for split in ('val','test'):
            values={r:{str(s):{k:effects[rule,split,r,s]['contrasts'][k]['score'] for k in CONTRASTS}
                for s in controlled_summary.SEEDS} for r in ('A','B')}
            result[rule][split]={r:controlled_summary.seed_spread(v) for r,v in values.items()}
            result[rule][split]['A_minus_B']=controlled_summary.seed_spread({str(s):controlled_summary.subtract(values['A'][str(s)],values['B'][str(s)]) for s in controlled_summary.SEEDS})
    return result


def verify_summary(path):
    path=Path(path);result=read(path);arm=result['summary']['arm']
    if arm not in SUBSETS.values():raise ValueError('Unregistered loss arm')
    analyses=result['source']['analysis_sha256']
    for name,digest in analyses.items():
        if sha256(Path(name))!=digest:raise ValueError('Primary analysis changed')
    verified=controlled_summary.summarize(arm,sorted(analyses))
    if verified.resolve()!=path.resolve() or read(verified)!=result:
        raise ValueError('Loss comparison must use the verified canonical primary summary')
    records=[(Path(p),read(Path(p))) for p in analyses]
    return result,{record['job']['id']:(path,record) for path,record in records}


def analyze(paths):
    two_seed_policy.verify()
    primary_path=WORK/'controlled/plan.json';primary=read(primary_path);validate_grid(primary)
    paths=[Path(p) for p in paths]
    if len(paths)!=7 or {read(p)['summary']['arm'] for p in paths}!=set(SUBSETS.values()):
        raise ValueError('Need exactly seven complete primary-arm summaries')
    summaries={};analyses={};qualification=None;protocols=set();runtime_evidence={}
    for path in paths:
        summary,records=verify_summary(path);arm=summary['summary']['arm']
        if summary['source']['primary_plan_sha256']!=sha256(primary_path) or summary['source']['software']!=controlled_summary.software():
            raise ValueError('Primary plan or reporting implementation differs across losses')
        subset=next(s for s,a in SUBSETS.items() if a==arm)
        if summary['summary']['ranking_readout']!=READOUTS[subset]:raise ValueError('Loss readout changed')
        summaries[subset]=summary;analyses[subset]=records
        for _,record in records.values():
            protocols.add(control_plan.digest_json({k:record['source'][k] for k in ('software','design_sha256','noise_summary_sha256')}))
            runtime_path=Path(record['job']['output_dir'])/'runtime_qualification.json';runtime=read(runtime_path)
            if runtime['world_size']!=4 or runtime['signature']!=control_plan.digest_json(dict(sources=runtime['sources'],plan_sha256=sha256(primary_path))):
                raise ValueError('Invalid training qualification')
            if qualification is None:
                qualification=runtime
                for name,digest in runtime['sources'].items():
                    if not (ROOT/name).resolve().is_relative_to(ROOT.resolve()) or sha256(ROOT/name)!=digest:
                        raise ValueError('Qualified training source changed')
            elif runtime!=qualification:raise ValueError('Training implementations differ across losses')
            runtime_evidence[str(runtime_path)]=sha256(runtime_path)
    if len(protocols)!=1:raise ValueError('Metric, composition or noise protocols differ across losses')
    source=dict(seed_policy_sha256=sha256(two_seed_policy.destination()/'policy.json'),primary_plan_sha256=sha256(primary_path),summary_sha256={str(p):sha256(p) for p in paths},
        runtime_qualification_sha256=runtime_evidence,software=software())
    target=WORK/'loss_subset_analysis_two_seed'/control_plan.digest_json(source)[:16]/'complete.json'
    if target.exists():
        cached=read(target);payload={k:v for k,v in cached.items() if k not in ('source','payload_sha256')}
        if cached['source']!=source or cached['payload_sha256']!=control_plan.digest_json(payload):raise ValueError('Completed loss report changed')
        for path,digest in payload['group_tables_sha256'].items():
            if sha256(Path(path))!=digest:raise ValueError('Compared group table changed')
        return target
    overview={s:dict(arm=SUBSETS[s],readout=READOUTS[s],learning_rate_multiplier=r['summary']['selected_learning_rate_multiplier'],
        results={rule:{split:r['summary']['selected'][rule][split]['ranking_score'] for split in ('val','test')} for rule in controlled_summary.RULES}) for s,r in summaries.items()}
    effects={};nested={};cache={};table_hashes={}
    for rule in controlled_summary.RULES:
        nested[rule]={}
        for split in ('val','test'):
            nested[rule][split]={}
            for regime in ('A','B'):
                nested[rule][split][regime]={}
                for seed in controlled_summary.SEEDS:
                    selected={};inputs={}
                    for subset in ANCHORED:
                        lr=overview[subset]['learning_rate_multiplier'];identity=control_plan.job_id(SUBSETS[subset],regime,seed,lr)
                        path,record=analyses[subset][identity];checkpoint=record['rules'][rule]['checkpoint']
                        table=path.parent/checkpoint/split/'groups_ranking_score.parquet'
                        selected[subset]=table;table_hashes[str(table)]=sha256(table)
                        inputs[subset]=dict(job_id=identity,checkpoint=checkpoint,learning_rate_multiplier=lr)
                    key=tuple(str(selected[s]) for s in ANCHORED)
                    if key not in cache:cache[key]=paired_effects({s:pd.read_parquet(p) for s,p in selected.items()})
                    value=dict(inputs=inputs,**cache[key]);effects[rule,split,regime,seed]=value
                    nested[rule][split][regime][str(seed)]=value
    payload=dict(scoring_systems=overview,conditional_auxiliary_effects=nested,seed_spread=summarize_effects(effects),
        group_tables_sha256=table_hashes,study_complete=False,new_fits_created=0,test_used_for_selection=False,
        accounting=dict(settings=7,tuning_fits_per_setting=6,confirmation_fits_per_setting=2,
            unique_tuning_fits=42,unique_confirmation_fits=14,unique_total_fits=56,
            shared_full_reference_fits=8,additional_loss_subset_fits=48),
        interpretation='Seven complete scoring systems use their declared readouts and equal per-setting LR budgets. Conditional auxiliary effects keep R and its ranking-head readout. The full three-factor interaction would require an empty-loss cell, which the MD does not request. Individual seed42 results have tuning exposure; the single seed43 confirmation and conditional unit intervals remain distinct; confirmation-seed variance is unavailable. A-minus-B effects compare different held-out populations and have no cross-split confidence interval. No reported test result chooses a setting or budget; gradient conflict remains a separate question.')
    for path,digest in {str(two_seed_policy.destination()/'policy.json'):source['seed_policy_sha256'],str(primary_path):source['primary_plan_sha256'],**source['summary_sha256'],**runtime_evidence,**table_hashes}.items():
        if sha256(Path(path))!=digest:raise ValueError('Loss-comparison evidence changed during analysis')
    immutable(target,dict(source=source,payload_sha256=control_plan.digest_json(payload),**payload));return target


def preflight():
    two_seed_policy.verify()
    primary=read(WORK/'controlled/plan.json');validate_grid(primary)
    return dict(arms=SUBSETS,readouts=READOUTS,summary_candidates={s:[str(p) for p in sorted((WORK/'controlled_summaries_two_seed'/a).glob('*/complete.json'))] for s,a in SUBSETS.items()},
        new_fits_created=0,scientific_comparison_created=False,
        interpretation='Read-only inventory of the seven existing primary-arm reports. Paths alone are not verified scientific completion.')


if __name__=='__main__':
    if ROOT!=Path('/home/atabey/Prot2Mol') or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('Use CPU-only Atum Prot2Mol')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('analyze','preflight'));parser.add_argument('--summaries',nargs='+',type=Path)
    args=parser.parse_args()
    print(json.dumps(preflight(),indent=2) if args.action=='preflight' else analyze(args.summaries))
