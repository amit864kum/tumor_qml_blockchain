#!/usr/bin/env python3
"""Fail-closed local experiment tracker for TFBI-HQML supporting component 06.

Only tracks actual validation artifacts produced by supporting component 05.
Never fabricates model results or unlocks final-test evaluation.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml
except ImportError:
    raise SystemExit("PyYAML required; install requirements.txt from supporting file 01")

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'experiment_plan.csv'
REGISTRY = ROOT / 'experiment_registry.csv'
RUNS = ROOT / 'runs'
BACKBONES = ('resnet50', 'efficientnet_b0', 'mobilenet_v2')
VARIANTS = tuple(f'M{i}' for i in range(1, 9))
METRIC_FIELDS = ('macro_f1','accuracy','macro_precision','macro_recall','brier','ece_15_bins')
PLAN_FIELDS = ('run_id', 'backbone', 'variant', 'seed', 'head', 'mask_supervision',
               'background_consistency', 'phase', 'run_dir', 'purpose')
REG_FIELDS = list(PLAN_FIELDS) + ['status','reviewer','reviewed_utc','review_notes',
    'manifest_sha256','config_sha256','history_sha256','metrics_sha256',
    'checkpoint_sha256','best_val_macro_f1','best_val_accuracy',
    'best_val_macro_precision','best_val_macro_recall','best_val_brier',
    'best_val_ece_15_bins','epoch_count','elapsed_seconds']


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def load_cfg(path: Path) -> dict:
    with path.open(encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError('Configuration must be a YAML mapping')
    for key in ('training','ablation','model'):
        if key not in cfg:
            raise ValueError(f'Configuration missing {key}')
    return cfg


def read_csv(path: Path) -> list[dict]:
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def atomic_csv(path: Path, rows: list[dict], fields: list | tuple) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp,path)


def make_plan(cfg: dict) -> list[dict]:
    seeds = cfg['training']['seeds']
    variants = cfg['ablation']['eight_variants']
    backbones = cfg['model']['cnn_backbones']
    if list(seeds) != [17,29,53] or set(variants) != set(VARIANTS) or set(backbones) != set(BACKBONES):
        raise ValueError('Configuration differs from the version 1 frozen 3×8×3 experiment design')
    plan = []
    for backbone in backbones:
        for variant in VARIANTS:
            v = variants[variant]
            for seed in seeds:
                run_id = f'{backbone}_{variant}_seed{seed}'
                phase = 'PRIMARY_PAIRED' if (backbone == 'resnet50' and variant in ('M7','M8')) else 'CORE_ABLATION'
                plan.append(dict(run_id=run_id,backbone=backbone,variant=variant,seed=seed,
                    head=v['head'],mask_supervision=str(v['mask_supervision']).lower(),
                    background_consistency=str(v['background_consistency']).lower(),
                    phase=phase,run_dir=f'experiments/runs/{run_id}',
                    purpose='VALIDATION_ONLY; never automatically evaluates held-out test'))
    if len(plan) != 72 or len({p['run_id'] for p in plan}) != 72:
        raise AssertionError('Expected exactly 72 distinct runs')
    return plan


def init_files(config: Path, plan_file: Path = PLAN, registry_file: Path = REGISTRY) -> None:
    cfg = load_cfg(config)
    plan = make_plan(cfg)
    for p in (plan_file,registry_file):
        if p.exists():
            raise FileExistsError(f'Will not overwrite existing experiment records: {p}')
    atomic_csv(plan_file,plan,PLAN_FIELDS)
    atomic_csv(registry_file,[{**r,'status':'PLANNED'} for r in plan],REG_FIELDS)
    RUNS.mkdir(exist_ok=True)
    print(f'CREATED: {len(plan)} planned configurations; zero measured results. Registry: {registry_file}')


def preflight(manifest: Path, data_root: Path, require_images: bool=True, verify_hashes: bool=False) -> dict:
    if not manifest.is_file():
        raise FileNotFoundError('Missing APPROVED split manifest: '+str(manifest))
    with manifest.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        required={'relative_path','class_label','final_split','leakage_group_id','audit_review_status',
                  'file_sha256','decoded_pixel_sha256','mask_supervision_eligible','cross_task_mask_linkage_status','verified_mask_path'}
        missing=required-set(reader.fieldnames or [])
        if missing:
            raise ValueError('Missing manifest columns: '+str(sorted(missing)))
        rows=list(reader)
    if not rows:
        raise ValueError('Manifest is an empty template; run the real BRISC audit first')
    class_names={'glioma','meningioma','pituitary','no_tumor'}
    split_counts=Counter()
    groups={}
    paths=set()
    mask_count=0
    for i,r in enumerate(rows,start=2):
        split=r['final_split'].strip().lower()
        if split not in ('train','validation','test'):
            raise ValueError(f'Unrecognized split at row {i}: {split}')
        if r['audit_review_status'].strip().upper()!='APPROVED':
            raise ValueError(f'Row {i} is not audit APPROVED')
        if r['class_label'].strip().lower() not in class_names:
            raise ValueError(f'Unknown class at row {i}')
        rel=Path(r['relative_path'].strip())
        if not str(rel) or rel.is_absolute() or '..' in rel.parts or str(rel)=='.':
            raise ValueError(f'Unsafe image path at row {i}')
        if str(rel) in paths:
            raise ValueError(f'Repeated image path {rel}')
        paths.add(str(rel))
        if require_images:
            p=data_root/rel
            if not p.is_file():
                raise FileNotFoundError(f'Image missing: {p}')
            if verify_hashes and sha256(p)!=r['file_sha256'].strip():
                raise ValueError(f'Hash mismatch: {p}')
        for field in ('leakage_group_id','duplicate_group_id','source_patient_id','file_sha256','decoded_pixel_sha256'):
            val=r.get(field,'').strip()
            if field=='leakage_group_id' and not val:
                raise ValueError(f'No leakage group at row {i}')
            if val:
                key=(field,val)
                if key in groups and groups[key]!=split:
                    raise ValueError(f'Cross-split LEAKAGE {field}={val[:25]}')
                groups[key]=split
        masked=str(r['mask_supervision_eligible']).strip().lower() in ('true','yes','1')
        if masked:
            if r['class_label'].strip().lower()=='no_tumor' or r['cross_task_mask_linkage_status'].strip()!='VERIFIED_SAME_SCAN':
                raise ValueError(f'Invalid tumor-mask eligibility at row {i}')
            mask_rel=Path(r['verified_mask_path'].strip())
            if mask_rel.is_absolute() or '..' in mask_rel.parts or str(mask_rel)=='.':
                raise ValueError(f'Unsafe mask path at row {i}')
            if require_images and not (data_root/mask_rel).is_file():
                raise FileNotFoundError(f'Verified mask missing: {mask_rel}')
            if split=='train':
                mask_count+=1
        split_counts[split]+=1
    if not all(split_counts[x]>0 for x in ('train','validation','test')):
        raise ValueError('Expected nonempty train, validation AND test partitions')
    info={'manifest_sha256':sha256(manifest),'sample_count':len(rows),'counts':dict(split_counts),
          'verified_train_masks':mask_count,'patient_independence':'NOT_CERTIFIED_BY_AUTOMATED_AUDIT'}
    return info


def find_row(registry: Path, run_id: str) -> tuple[list[dict],dict]:
    rows=read_csv(registry)
    found=[r for r in rows if r.get('run_id')==run_id]
    if len(found)!=1:
        raise ValueError(f'Run {run_id} is not uniquely registered')
    return rows,found[0]


def update_row(registry: Path, rows: list[dict]):
    atomic_csv(registry,rows,REG_FIELDS)


def run_dir_for(r:dict) -> Path:
    return ROOT/'runs'/r['run_id']


def prepare(run_id:str, config:Path, manifest:Path, data_root:Path, registry:Path=REGISTRY,
            verify_hashes:bool=False, *, show_command:bool=True):
    rows,r=find_row(registry,run_id)
    if r['status'] not in ('PLANNED','PREPARED'):
        raise ValueError('Run not PLANNED/PREPARED, cannot replace artifacts')
    info=preflight(manifest,data_root,verify_hashes=verify_hashes)
    if (r['mask_supervision']=='true' or r['background_consistency']=='true') and info['verified_train_masks']==0:
        raise ValueError('Mask/background run requires VERIFIED_SAME_SCAN training masks')
    dr=run_dir_for(r)
    dr.mkdir(parents=True,exist_ok=True)
    if (dr/'best.pt').exists():
        raise FileExistsError('Refuse to prepare over a trained checkpoint')
    spec={'run_id':run_id,'backbone':r['backbone'],'variant':r['variant'],'seed':int(r['seed']),
          'training_split':'train','evaluation_split':'validation',
          'config_sha256':sha256(config),'manifest_sha256':info['manifest_sha256'],
          'approved_manifest_path':str(manifest.resolve()),'data_root':str(data_root.resolve()),
          'snapshot_created_utc':utc_now(),'python':platform.python_version(),
          'model_usage':'research_only','clinical_use':'prohibited',
          'source_data':'BRISC_PLEASE_VERIFY_PROVENANCE','patient_independence':'UNVERIFIED_UNLESS_SOURCE_PROVEN'}
    spec_path=dr/'run_spec.json'
    if spec_path.exists():
        old=json.loads(spec_path.read_text())
        for k in ('run_id','config_sha256','manifest_sha256'):
            if old[k]!=spec[k]:
                raise ValueError('Existing run spec conflicts with frozen configuration/data')
    else:
        spec_path.write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8')
    r['status']='PREPARED'
    r['manifest_sha256']=info['manifest_sha256']
    r['config_sha256']=sha256(config)
    update_row(registry,rows)
    command=['python','-m','tfbi_hqml.train','--config',str(config.resolve()),
             '--manifest',str(manifest.resolve()),'--data-root',str(data_root.resolve()),
             '--backbone',r['backbone'],'--variant',r['variant'],'--seed',str(r['seed']),
             '--run-dir',str(dr.resolve()),'--verify-hashes']
    if show_command:
        print('SAFE TRAINING COMMAND (execute manually after reviewing provenance):')
        print(' '.join(shlex.quote(str(x)) for x in command))
    return spec


def sync(run_id:str, config:Path, manifest:Path, registry:Path=REGISTRY, *, show_status:bool=True):
    rows,r=find_row(registry,run_id)
    if r['status'] not in ('PREPARED','ARTIFACTS_PRESENT_UNREVIEWED'):
        raise ValueError('Run not prepared or already finalized')
    dr=run_dir_for(r)
    paths={'spec':dr/'run_spec.json','checkpoint':dr/'best.pt',
           'history':dr/'history.json','metrics':dr/'best_validation_metrics.json',
           'predictions':dr/'best_validation_predictions.csv'}
    for k,p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f'Cannot sync: {k} is missing ({p})')
    spec=json.loads(paths['spec'].read_text(encoding='utf-8'))
    history=json.loads(paths['history'].read_text(encoding='utf-8'))
    metrics=json.loads(paths['metrics'].read_text(encoding='utf-8'))
    for k,actual in (('config_sha256',sha256(config)),('manifest_sha256',sha256(manifest))):
        if spec.get(k)!=actual or (k=='manifest_sha256' and history.get(k)!=actual):
            raise ValueError(f'Run artifacts do not match frozen {k}')
    for k in ('variant','backbone'):
        if history.get(k)!=r[k] or spec.get(k)!=r[k]:
            raise ValueError(f'{k} does not match registered run')
    if int(history['training_seed'])!=int(r['seed']) or int(spec['seed'])!=int(r['seed']):
        raise ValueError('Training seed does not match registered run')
    if spec.get('evaluation_split')!='validation':
        raise ValueError('Only validation metrics may enter registry before final test selection')
    epochs=history.get('epochs')
    if not isinstance(epochs,list) or not epochs:
        raise ValueError('Missing training epoch history')
    n=metrics.get('n')
    if not isinstance(n,int) or n<1:
        raise ValueError('Metrics missing real number of evaluated samples')
    predictions=read_csv(paths['predictions'])
    if len(predictions)!=n:
        raise ValueError('Validation predictions do not match metric n')
    if len({q['sample_id'] for q in predictions})!=len(predictions):
        raise ValueError('Repeated sample IDs in predictions')
    for field in METRIC_FIELDS:
        val=metrics.get(field)
        upper=2.0 if field=='brier' else 1.0  # four-class multiclass Brier can approach 2
        if not isinstance(val,(float,int)) or not math.isfinite(val) or not 0<=val<=upper+0.000001:
            raise ValueError(f'Invalid validation metric: {field}={val!r}')
    with manifest.open(newline='',encoding='utf-8-sig') as fp:
        manifest_rows=list(csv.DictReader(fp))
    expected={x.get('sample_id') or x['relative_path']:x for x in manifest_rows
              if x.get('final_split','').strip().lower()=='validation'}
    observed={q['sample_id']:q for q in predictions}
    if set(observed)!=set(expected):
        raise ValueError('Validation prediction sample IDs do not match the approved manifest')
    label_map={'glioma':0,'meningioma':1,'pituitary':2,'no_tumor':3}
    for sample_id,q in observed.items():
        expected_row=expected[sample_id]
        if q['group_id']!=expected_row['leakage_group_id'] or int(q['y_true'])!=label_map[expected_row['class_label'].strip().lower()]:
            raise ValueError(f'Prediction labels/groups conflict with manifest for {sample_id}')
    # Verify the binary checkpoint is from the same split/config and requested model.
    try:
        import torch
    except ImportError as e:
        raise RuntimeError('Install PyTorch to validate checkpoint provenance') from e
    checkpoint=torch.load(paths['checkpoint'],map_location='cpu',weights_only=True)
    for key,value in (('manifest_sha256',sha256(manifest)),('config_sha256',sha256(config)),
                      ('backbone',r['backbone']),('variant',r['variant'])):
        if checkpoint.get(key)!=value:
            raise ValueError(f'Checkpoint {key} does not match run provenance')
    if int(checkpoint.get('seed',-1)) != int(r['seed']):
        raise ValueError('Checkpoint seed differs from planned seed')
    r.update(status='ARTIFACTS_PRESENT_UNREVIEWED',
             manifest_sha256=spec['manifest_sha256'],config_sha256=spec['config_sha256'],
             history_sha256=sha256(paths['history']),metrics_sha256=sha256(paths['metrics']),
             checkpoint_sha256=sha256(paths['checkpoint']),
             epoch_count=len(epochs),elapsed_seconds=history.get('total_train_time_seconds',''))
    for field in METRIC_FIELDS:
        r['best_val_'+field]=metrics[field]
    update_row(registry,rows)
    if show_status:
        print('VALIDATION ARTIFACTS INDEXED, NOT APPROVED AS REAL STUDY RESULTS:',run_id)


def approve(run_id:str,reviewer:str,registry:Path=REGISTRY, attested:bool=False):
    if not attested or not reviewer.strip():
        raise ValueError('A named human reviewer and explicit review attestation are required')
    rows,r=find_row(registry,run_id)
    if r['status']!='ARTIFACTS_PRESENT_UNREVIEWED':
        raise ValueError('Only artifact-verified, unreviewed runs may be approved')
    r.update(status='APPROVED_REAL_VALIDATION',reviewer=reviewer.strip(),reviewed_utc=utc_now(),
             review_notes='Human attested: BRISC genuine data, approved partitions, pretrained weights, no smoke-only flags, validation-only metrics, provenance documented.')
    update_row(registry,rows)
    print('HUMAN-ATTESTED VALIDATION RUN:',run_id,'; no held-out test accessed.')


def summary(registry:Path=REGISTRY, out:Path|None=None):
    rows=read_csv(registry)
    print('Registry statuses:',dict(Counter(r['status'] for r in rows)))
    approved=[r for r in rows if r['status']=='APPROVED_REAL_VALIDATION']
    if out:
        atomic_csv(out, approved, REG_FIELDS)
        print('Approved validation-only summary:',out,'rows=',len(approved))


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='cmd',required=True)
    def config_arg(p): p.add_argument('--config',type=Path,required=True)
    def manifest_args(p):
        p.add_argument('--manifest',type=Path,required=True)
        p.add_argument('--data-root',type=Path,required=True)
        p.add_argument('--verify-hashes',action='store_true')
    p=sub.add_parser('init',help='Create 72 planned runs, no results'); config_arg(p)
    p=sub.add_parser('preflight',help='Reject unapproved or leakage-crossing split manifest'); manifest_args(p)
    p=sub.add_parser('prepare',help='Create run provenance snapshot and show manual training command')
    config_arg(p); manifest_args(p);p.add_argument('--run-id',required=True)
    p=sub.add_parser('sync',help='Import validation artifacts as UNREVIEWED, not results')
    config_arg(p);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run-id',required=True)
    p=sub.add_parser('approve',help='Human review ONLY: attest genuine training conditions')
    p.add_argument('--run-id',required=True);p.add_argument('--reviewer',required=True)
    p.add_argument('--attest-real-approved-validation',action='store_true')
    p=sub.add_parser('summary',help='Display status counts; optionally export approved validation runs')
    p.add_argument('--export-approved',type=Path)
    args=ap.parse_args(argv)
    if args.cmd=='init': init_files(args.config)
    elif args.cmd=='preflight': print(json.dumps(preflight(args.manifest,args.data_root,verify_hashes=args.verify_hashes),indent=2))
    elif args.cmd=='prepare': prepare(args.run_id,args.config,args.manifest,args.data_root,verify_hashes=args.verify_hashes)
    elif args.cmd=='sync': sync(args.run_id,args.config,args.manifest)
    elif args.cmd=='approve': approve(args.run_id,args.reviewer,attested=args.attest_real_approved_validation)
    elif args.cmd=='summary': summary(out=args.export_approved)

if __name__=='__main__':
    main()
