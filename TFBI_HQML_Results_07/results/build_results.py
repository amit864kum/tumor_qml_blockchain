#!/usr/bin/env python3
"""TFBI-HQML results collector; derives plots only from verified, measured predictions.

Research-only. This script does not train or evaluate a model; it verifies predictions
exported by the source package, checks their provenance, and reports reproducible
statistics. Actual BRISC audit approval and same-patient independence require manual review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             balanced_accuracy_score, roc_auc_score)

CLASSES = ('glioma', 'meningioma', 'pituitary', 'no_tumor')
RUN_RE = re.compile(r'^(resnet50|efficientnet_b0|mobilenet_v2)_(M[1-8])_seed(17|29|53)$')
INDIVIDUAL = ('run_id', 'split', 'backbone', 'variant', 'seed', 'n_samples', 'n_groups',
              'accuracy', 'macro_precision', 'macro_recall', 'macro_f1',
              'balanced_accuracy', 'brier', 'ece_15_bins', 'macro_roc_auc_ovr',
              'manifest_sha256', 'checkpoint_sha256', 'predictions_sha256',
              'metrics_sha256', 'reviewer', 'ingested_utc')
CLASSWISE = ('run_id','split','class','support','precision','recall','f1','specificity')
SUMMARY = ('split','backbone','variant','n_runs','seeds_observed','status',
           'macro_f1_mean','macro_f1_std','accuracy_mean','accuracy_std',
           'macro_precision_mean','macro_recall_mean','n_samples_each_run')
PAIRED = ('split','quantum_run_id','classical_run_id','n_samples','n_groups',
          'delta_macro_f1','ci95_lower','ci95_upper','bootstrap_repetitions',
          'bootstrap_seed','inference_unit','patient_independence_verified')
LABELS = list(range(4))


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def json_read(path: Path) -> dict:
    obj=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj,dict): raise ValueError(f'Expected JSON object: {path}')
    return obj


def read_csv(path: Path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        r=csv.DictReader(f)
        return r.fieldnames or [],list(r)


def write_csv(path:Path, rows:list[dict], fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.writing')
    with temp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    os.replace(temp,path)


def write_json(path:Path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.writing')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def must_unique(records, key):
    values=[r[key] for r in records]
    if len(values)!=len(set(values)):
        raise ValueError(f'Duplicate {key} in input')


def validate_manifest(manifest:Path):
    fields, rows=read_csv(manifest)
    required={'sample_id','relative_path','class_label','final_split','leakage_group_id',
              'audit_review_status'}
    if not required.issubset(set(fields)):
        # Source loader supports sample_id fallback to relative path.
        if (required-{'sample_id'}).issubset(fields):
            for r in rows: r['sample_id']=r['relative_path']
        else:
            raise ValueError('Missing split manifest columns: '+str(sorted(required-set(fields))))
    if not rows: raise ValueError('EMPTY SPLIT TEMPLATE: Real reviewed dataset needed')
    must_unique(rows,'sample_id')
    grouping={}
    for row in rows:
        if row['audit_review_status'].strip().upper()!='APPROVED':
            raise ValueError('Unapproved manifest row: '+row['sample_id'])
        split=row['final_split'].strip().lower()
        if split not in ('train','validation','test'): raise ValueError('Invalid partition')
        if row['class_label'].strip().lower() not in CLASSES: raise ValueError('Unknown class label')
        if not row['leakage_group_id'].strip(): raise ValueError('Missing leakage group')
        for key in ('leakage_group_id','duplicate_group_id','source_patient_id','file_sha256','decoded_pixel_sha256'):
            value=row.get(key,'').strip()
            if value:
                marker=(key,value)
                if marker in grouping and grouping[marker]!=split:
                    raise ValueError('CROSS-SPLIT GROUP LEAKAGE: '+key)
                grouping[marker]=split
    return rows


def load_prediction_table(path:Path):
    fields,rows=read_csv(path)
    required={'sample_id','group_id','y_true','y_pred','p_glioma','p_meningioma','p_pituitary','p_no_tumor'}
    if not rows or not required.issubset(fields):
        raise ValueError('Empty/incomplete prediction CSV')
    must_unique(rows,'sample_id')
    labels=[]; probs=[]
    for r in rows:
        y=int(r['y_true']); p=int(r['y_pred'])
        if y not in LABELS or p not in LABELS: raise ValueError('Invalid class code')
        vector=[float(r['p_'+name]) for name in CLASSES]
        if not np.isfinite(vector).all() or any(not 0<=v<=1 for v in vector):
            raise ValueError('Probabilities must be finite in [0,1]')
        if not math.isclose(sum(vector),1.0,rel_tol=0,abs_tol=1e-4):
            raise ValueError('Probability row does not sum to 1')
        if int(np.argmax(vector))!=p: raise ValueError('y_pred differs from argmax probability')
        labels.append(y); probs.append(vector)
    return rows,np.asarray(labels,dtype=int),np.asarray(probs,dtype=float)


def probabilities_metrics(y:np.ndarray,prob:np.ndarray)->dict:
    pred=prob.argmax(1)
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=LABELS,zero_division=0)
    cm=confusion_matrix(y,pred,labels=LABELS)
    classes={}
    for i,c in enumerate(CLASSES):
        fp=int(cm[:,i].sum()-cm[i,i]); tn=int(cm.sum()-cm[i,:].sum()-fp)
        classes[c]={'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),
                    'specificity':float(tn/(tn+fp)) if (tn+fp)>0 else None,'support':int(s[i])}
    conf=prob.max(1); actual=(pred==y).astype(float)
    ece=0.
    for i in range(15):
        mask=(conf>=i/15)&((conf<((i+1)/15)) if i<14 else (conf<=1))
        if mask.any(): ece+=float(mask.mean()*abs(actual[mask].mean()-conf[mask].mean()))
    try: auc=float(roc_auc_score(y,prob,labels=LABELS,multi_class='ovr',average='macro'))
    except ValueError: auc=None
    return {'n':int(len(y)),'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'macro_precision':float(np.mean(p)),'macro_recall':float(np.mean(r)),
            'macro_f1':float(np.mean(f)),
            'brier':float(((np.eye(4)[y]-prob)**2).sum(axis=1).mean()),
            'ece_15_bins':ece,'macro_roc_auc_ovr':auc,'confusion_matrix':cm.tolist(),
            'classes':classes}


def evidence_equal(calculated:dict, reported:dict):
    for key in ('n','accuracy','balanced_accuracy','macro_precision','macro_recall',
                'macro_f1','brier','ece_15_bins','macro_roc_auc_ovr'):
        x,y=calculated.get(key),reported.get(key)
        if x is None or y is None:
            if x is not None or y is not None: raise ValueError('Metric mismatch: '+key)
        elif not math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-5):
            raise ValueError(f'Metric mismatch {key}: recalculated {x}, submitted {y}')
    if calculated['confusion_matrix']!=reported.get('confusion_matrix'):
        raise ValueError('Reported confusion matrix does not match predictions')


def validate_rows_against_manifest(rows,manifest_rows,split):
    expected={r['sample_id']:r for r in manifest_rows if r['final_split'].strip().lower()==split}
    if not expected: raise ValueError('No approved samples in specified split')
    actual={r['sample_id']:r for r in rows}
    if set(actual)!=set(expected):
        raise ValueError('SAMPLE COVERAGE MISMATCH: unexpected, missing, or wrong-partition samples')
    for sid,r in actual.items():
        e=expected[sid]
        if r['group_id']!=e['leakage_group_id'] or int(r['y_true'])!=CLASSES.index(e['class_label'].strip().lower()):
            raise ValueError('MANIFEST MISMATCH: sample/group/label '+sid)


def parse_identity(run_id):
    match=RUN_RE.fullmatch(run_id)
    if not match: raise ValueError('Invalid version-1 run_id: '+run_id)
    return match.group(1),match.group(2),int(match.group(3))


def confirm_provenance(args,man_hash,pred_rows):
    backbone,variant,seed=parse_identity(args.run_id)
    spec=json_read(args.run_spec)
    if spec.get('run_id')!=args.run_id or spec.get('backbone')!=backbone or spec.get('variant')!=variant or spec.get('seed')!=seed:
        raise ValueError('Run spec identity mismatch')
    if spec.get('manifest_sha256')!=man_hash:
        raise ValueError('Run spec manifest mismatch')
    import torch
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if ckpt.get('manifest_sha256')!=man_hash:
        raise ValueError('Checkpoint manifest mismatch')
    if (ckpt.get('backbone')!=backbone or ckpt.get('variant')!=variant or ckpt.get('seed')!=seed or
        ckpt.get('config_sha256')!=spec.get('config_sha256')):
        raise ValueError('Checkpoint configuration or run identity mismatch')
    if args.split=='validation':
        if not args.registry: raise ValueError('Validation import requires approved experiment registry')
        _,registry=read_csv(args.registry)
        record=[r for r in registry if r.get('run_id')==args.run_id]
        if len(record)!=1 or record[0].get('status')!='APPROVED_REAL_VALIDATION':
            raise ValueError('Registry must show human-approved real validation result')
        if record[0].get('manifest_sha256')!=man_hash:
            raise ValueError('Registry manifest mismatch')
    else:
        if not args.test_authorization: raise ValueError('TEST LOCKED: Require reviewed test-selection record')
        auth=json_read(args.test_authorization)
        if (auth.get('manifest_sha256')!=man_hash or auth.get('config_sha256')!=spec.get('config_sha256') or
            args.run_id not in auth.get('preselected_run_ids',[]) or
            auth.get('locked_before_test') is not True or not auth.get('reviewer') or not auth.get('signed_utc')):
            raise ValueError('Test selection authorization invalid or run not preselected')
        # Time ordering cannot be verified automatically; human reviewer must ensure approval predates test evaluation.
    return backbone,variant,seed,spec


def save_figures(out:Path,run_id,split,metrics,y,prob):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    cm = np.asarray(metrics["confusion_matrix"], dtype=int)
    support = cm.sum(axis=1)
    fractions = np.divide(
        cm, support[:, None], out=np.zeros_like(cm, dtype=float),
        where=support[:, None] != 0,
    )
    labels = ("Glioma", "Meningioma", "Pituitary", "No tumor")
    display_run = run_id.replace("resnet50_", "ResNet-50 · ")
    display_run = display_run.replace("M8_aug_ce_only", "M8 augmentation-only")
    display_run = display_run.replace("_seed", " · seed ")
    fig, ax = plt.subplots(figsize=(8.4, 7.4), layout="constrained")
    im = ax.imshow(fractions, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(4), labels, fontsize=11)
    ax.set_yticks(
        range(4), [f"{label} (n = {n})" for label, n in zip(labels, support)],
        fontsize=11,
    )
    ax.set_xlabel("Predicted label", fontsize=12, labelpad=12)
    ax.set_ylabel("Reference label", fontsize=12, labelpad=12)
    ax.set_title(
        f"Brain MRI confusion matrix\n{display_run}\n"
        f"{split.title()} · n = {int(support.sum())}",
        fontsize=13, pad=18,
    )
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.35)
    ax.tick_params(which="both", length=0)
    for i in range(4):
        for j in range(4):
            color = "#181818" if fractions[i, j] > 0.60 else "white"
            percentage = f"{fractions[i, j]:.1%}" if support[i] else "N/A"
            ax.text(j, i - 0.10, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=16, fontweight="bold")
            ax.text(j, i + 0.17, percentage, ha="center", va="center",
                    color=color, fontsize=11)
    colorbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Share of reference class", fontsize=11, labelpad=10)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.supxlabel("Cells show image count and percentage within each reference row.",
                  fontsize=10)
    fig.savefig(out / f"{run_id}_confusion.png", dpi=220)
    plt.close(fig)
    conf=prob.max(1); correct=(prob.argmax(1)==y).astype(float)
    xs=[]; ys=[]; ss=[]
    for j in range(15):
        idx=(conf>=j/15)&((conf<(j+1)/15) if j<14 else (conf<=1))
        if idx.any(): xs.append(float(conf[idx].mean()));ys.append(float(correct[idx].mean()));ss.append(int(idx.sum()))
    fig,ax=plt.subplots(figsize=(6,5));ax.plot([0,1],[0,1],'--',label='Perfect calibration');ax.scatter(xs,ys,s=np.array(ss)*2+20,label='Observed bins')
    ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1),title=f'Reliability diagram — {run_id}')
    ax.legend();fig.tight_layout();fig.savefig(out/f'{run_id}_calibration.png',dpi=180);plt.close(fig)
    sorted_index=np.argsort(-conf,kind='stable'); k=np.arange(1,len(y)+1)
    running_errors=np.cumsum((prob.argmax(1)[sorted_index]!=y[sorted_index]).astype(float))/k
    fig,ax=plt.subplots(figsize=(6,5));ax.plot(k/len(y),running_errors)
    ax.set(xlabel='Coverage (fraction classified)',ylabel='Selective error rate',xlim=(0,1),ylim=(0,1),title=f'Risk–coverage — {run_id}')
    fig.tight_layout();fig.savefig(out/f'{run_id}_risk_coverage.png',dpi=180);plt.close(fig)


def cmd_import(args):
    manifest_rows=validate_manifest(args.manifest)
    man_hash=sha(args.manifest)
    rows,y,probs=load_prediction_table(args.predictions)
    validate_rows_against_manifest(rows,manifest_rows,args.split)
    b,v,seed,spec=confirm_provenance(args,man_hash,rows)
    calculated=probabilities_metrics(y,probs)
    reported=json_read(args.metrics)
    evidence_equal(calculated,reported)
    if not args.reviewer.strip(): raise ValueError('Human reviewer required for this report')
    out=args.results_root.resolve()
    metrics_dir=out/'metrics'/args.split
    metrics_path=metrics_dir/(args.run_id+'.json')
    if metrics_path.exists(): raise FileExistsError('Refuse to overwrite previously imported research result: '+str(metrics_path))
    # Build an artifact only after checks pass.
    meta={'run_id':args.run_id,'backbone':b,'variant':v,'seed':seed,'split':args.split,
          'manifest_sha256':man_hash,'config_sha256':spec['config_sha256'],
          'checkpoint_sha256':sha(args.checkpoint),'predictions_sha256':sha(args.predictions),
          'metrics_sha256':sha(args.metrics),'reviewer':args.reviewer.strip(),
          'ingested_utc':datetime.now(timezone.utc).isoformat(),
          'source_independence':'UNVERIFIED_IF_PATIENT_IDENTIFIERS_UNAVAILABLE',
          'clinical_use':'PROHIBITED','actual_data_attestation':'HUMAN_REVIEW_REQUIRED'}
    report={'provenance':meta,'metrics':calculated}
    write_json(metrics_path,report)
    (out/'predictions'/args.split).mkdir(parents=True,exist_ok=True)
    shutil.copy2(args.predictions,out/'predictions'/args.split/(args.run_id+'.csv'))
    cm=np.array(calculated['confusion_matrix']); confusion_dir=out/'confusion_matrices'/args.split
    write_csv(confusion_dir/(args.run_id+'.csv'),[{'actual_class':cls,**{f'pred_{CLASSES[j]}':int(cm[i,j]) for j in LABELS}} for i,cls in enumerate(CLASSES)],['actual_class']+[f'pred_{name}' for name in CLASSES])
    figs=out/'figures'/args.split;figs.mkdir(parents=True,exist_ok=True)
    save_figures(figs,args.run_id,args.split,calculated,y,probs)
    individual=out/'metrics'/'individual_runs.csv'
    fields,existing=read_csv(individual)
    if fields!=list(INDIVIDUAL):raise ValueError('Individual summary schema mismatch')
    record={**meta,'n_samples':calculated['n'],'n_groups':len(set(r['group_id'] for r in rows)),
            **{k:calculated[k] for k in ('accuracy','macro_precision','macro_recall','macro_f1','balanced_accuracy','brier','ece_15_bins','macro_roc_auc_ovr')}}
    write_csv(individual,existing+[record],INDIVIDUAL)
    classwise=out/'metrics'/'classwise.csv'; fields,old=read_csv(classwise)
    if fields!=list(CLASSWISE):raise ValueError('Classwise schema mismatch')
    write_csv(classwise,old+[{'run_id':args.run_id,'split':args.split,'class':name,**calculated['classes'][name]} for name in CLASSES],CLASSWISE)
    print('Imported REAL reviewed',args.split,'run',args.run_id,'n=',len(rows),'macro-F1=',round(calculated['macro_f1'],5))
    print('Figures, metric JSON, confusion matrix, source predictions, provenance saved under',out)


def cmd_summary(args):
    out=args.results_root.resolve()
    fields,rows=read_csv(out/'metrics'/'individual_runs.csv')
    relevant=[r for r in rows if r['split']==args.split]
    grouped=defaultdict(list)
    for r in relevant:grouped[(r['backbone'],r['variant'])].append(r)
    summary=[]
    for (b,v),sample in sorted(grouped.items()):
        seeds=sorted({int(r['seed']) for r in sample})
        if len(seeds)!=len(sample):raise ValueError('Duplicate run seed in aggregated results')
        if len({r['manifest_sha256'] for r in sample})!=1:
            raise ValueError('Cannot combine runs from different split manifests')
        result={'split':args.split,'backbone':b,'variant':v,'n_runs':len(sample),
                'seeds_observed':';'.join(map(str,seeds)),
                'status':'COMPLETE_THREE_SEEDS' if seeds==[17,29,53] else 'INCOMPLETE_DO_NOT_CLAIM_FINAL',
                'n_samples_each_run':';'.join(sorted(set(r['n_samples'] for r in sample)))}
        for metric in ('macro_f1','accuracy'):
            x=np.asarray([float(r[metric]) for r in sample])
            result[metric+'_mean']=float(x.mean());result[metric+'_std']=float(x.std(ddof=1)) if len(x)>1 else None
        for metric in ('macro_precision','macro_recall'):
            result[metric+'_mean']=float(np.mean([float(r[metric]) for r in sample]))
        summary.append(result)
    path=out/'metrics'/f'{args.split}_group_summary.csv'
    write_csv(path,summary,SUMMARY)
    print('Aggregated',len(summary),'groups across',len(relevant),'measured runs ->',path)
    if not summary:print('NO REAL MEASUREMENTS: no plots or statistics generated')


def macro_f1(y,prob):
    return float(precision_recall_fscore_support(y,prob.argmax(1),labels=LABELS,average='macro',zero_division=0)[2])


def paired_bootstrap(left,y_left,right,y_right,groups,iterations,seed):
    if len(y_left)!=len(y_right):raise ValueError('Unpaired data')
    baseline=macro_f1(y_left,left)-macro_f1(y_right,right)
    group_keys=np.asarray(sorted(set(groups)))
    lookup={g:np.where(np.asarray(groups)==g)[0] for g in group_keys}
    rng=np.random.default_rng(seed); diffs=[]
    for _ in range(iterations):
        sampled=rng.choice(group_keys,size=len(group_keys),replace=True)
        idx=np.concatenate([lookup[g] for g in sampled])
        diffs.append(macro_f1(y_left[idx],left[idx])-macro_f1(y_right[idx],right[idx]))
    return baseline,float(np.quantile(diffs,.025)),float(np.quantile(diffs,.975))


def cmd_compare(args):
    if args.iterations<200:raise ValueError('Use at least 200 bootstrap repetitions')
    out=args.results_root.resolve()
    a=args.quantum_run_id;b=args.classical_run_id
    a_b,a_v,a_s=parse_identity(a);b_b,b_v,b_s=parse_identity(b)
    if (a_b,a_v)!=(b_b,'M8') or b_v!='M7' or a_s!=b_s:
        raise ValueError('Primary comparison MUST be same-backbone same-seed M8 (quantum) vs M7 (classical)')
    reports=[json_read(out/'metrics'/args.split/(r+'.json')) for r in (a,b)]
    if reports[0]['provenance']['manifest_sha256']!=reports[1]['provenance']['manifest_sha256']:
        raise ValueError('Different manifest hashes: invalid paired comparison')
    if reports[0]['provenance']['config_sha256']!=reports[1]['provenance']['config_sha256']:
        raise ValueError('Different configurations: invalid paired comparison')
    records=[]
    for r in (a,b):
        rs,y,p=load_prediction_table(out/'predictions'/args.split/(r+'.csv'))
        records.append((rs,y,p))
    l,yl,pl=records[0];r,yr,pr=records[1]
    groupmap={row['sample_id']:(row['group_id'],int(row['y_true'])) for row in l}
    rmap={row['sample_id']:(row['group_id'],int(row['y_true'])) for row in r}
    if groupmap!=rmap:raise ValueError('Predictions not aligned on samples, reference labels, or groups')
    predmapl={row['sample_id']:np.asarray([float(row['p_'+c]) for c in CLASSES]) for row in l}
    predmapr={row['sample_id']:np.asarray([float(row['p_'+c]) for c in CLASSES]) for row in r}
    samples=sorted(groupmap)
    group=[groupmap[s][0] for s in samples]
    labels=np.asarray([groupmap[s][1] for s in samples])
    pa=np.stack([predmapl[s] for s in samples]); pb=np.stack([predmapr[s] for s in samples])
    diff,lo,hi=paired_bootstrap(pa,labels,pb,labels,group,args.iterations,args.seed)
    analysis={'split':args.split,'quantum_run_id':a,'classical_run_id':b,'n_samples':len(samples),
              'n_groups':len(set(group)),'delta_macro_f1':diff,'ci95_lower':lo,'ci95_upper':hi,
              'bootstrap_repetitions':args.iterations,'bootstrap_seed':args.seed,
              'inference_unit':'audited leakage group (patient grouping only if source proven)',
              'patient_independence_verified':'NO unless external records establish it',
              'interpretation':'CI is conditional on dataset and grouping; do not call quantum advantage',
              'provenance':{'manifest_sha256':reports[0]['provenance']['manifest_sha256'],
                            'run_a_predictions_sha256':reports[0]['provenance']['predictions_sha256'],
                            'run_b_predictions_sha256':reports[1]['provenance']['predictions_sha256']}}
    dst=out/'statistics'/args.split/f'{a}_vs_{b}.json'
    if dst.exists(): raise FileExistsError('Comparison already exists; refuse overwrite')
    write_json(dst,analysis)
    table=out/'statistics'/'paired_comparisons.csv';fields,old=read_csv(table)
    if fields!=list(PAIRED):raise ValueError('Comparison schema mismatch')
    write_csv(table,old+[analysis],PAIRED)
    print(f'Paired GROUP-BOOTSTRAP delta macro-F1 {diff:.4f} [95% CI {lo:.4f},{hi:.4f}] n={len(samples)} groups={len(set(group))}')
    print('Human review required before publication; not automatically statistically significant')


def cmd_status(args):
    out=args.results_root.resolve(); fields,rows=read_csv(out/'metrics'/'individual_runs.csv')
    print('TFBI-HQML results status')
    print('Real audited entries currently ingested:',len(rows))
    print('Validation:',sum(r['split']=='validation' for r in rows),'Test:',sum(r['split']=='test' for r in rows))
    if not rows: print('NO RESULTS YET. BRISC model training not completed. Empty templates only.')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-root',type=Path,default=Path(__file__).resolve().parent)
    sub=ap.add_subparsers(dest='action',required=True)
    s=sub.add_parser('status')
    s=sub.add_parser('import',help='Verify actual source-package predictions then derive figures and metrics')
    for flag in ('run-id','predictions','metrics','run-spec','checkpoint','manifest','reviewer'):
        s.add_argument('--'+flag,required=True,type=Path if flag not in ('run-id','reviewer') else str)
    s.add_argument('--split',choices=['validation','test'],required=True)
    s.add_argument('--registry',type=Path,help='Required to import human-approved VALIDATION results')
    s.add_argument('--test-authorization',type=Path,help='Required to import one-time locked TEST results')
    s=sub.add_parser('summary'); s.add_argument('--split',choices=['validation','test'],required=True)
    s=sub.add_parser('compare')
    s.add_argument('--quantum-run-id',required=True)
    s.add_argument('--classical-run-id',required=True)
    s.add_argument('--split',choices=['validation','test'],required=True)
    s.add_argument('--iterations',type=int,default=1000)
    s.add_argument('--seed',type=int,default=20261105)
    args=ap.parse_args(argv)
    return {'status':cmd_status,'import':cmd_import,'summary':cmd_summary,'compare':cmd_compare}[args.action](args)


if __name__=='__main__':
    main()
