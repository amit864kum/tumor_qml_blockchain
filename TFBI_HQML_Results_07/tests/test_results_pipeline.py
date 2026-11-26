"""All tests use synthetic labels/probabilities in pytest temporary folders. No BRISC results."""
import csv
import importlib.util
import json
import math
from pathlib import Path
import numpy as np
import pytest

CODE=Path(__file__).resolve().parents[1]/'results'/'build_results.py'
spec=importlib.util.spec_from_file_location('tfbi_results',CODE)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def test_blank_file_is_never_real_data():
    with pytest.raises(ValueError,match='EMPTY SPLIT TEMPLATE'):
        with pytest.MonkeyPatch.context():
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                file=Path(d)/'splits.csv'
                mod.write_csv(file,[],('sample_id','relative_path','class_label','final_split','leakage_group_id','audit_review_status'))
                mod.validate_manifest(file)


def test_cross_split_group_rejected(tmp_path):
    p=tmp_path/'m.csv'
    mod.write_csv(p,[
       {'sample_id':'a','relative_path':'a.png','class_label':'glioma','final_split':'train','leakage_group_id':'g1','audit_review_status':'APPROVED'},
       {'sample_id':'b','relative_path':'b.png','class_label':'glioma','final_split':'test','leakage_group_id':'g1','audit_review_status':'APPROVED'},
    ],('sample_id','relative_path','class_label','final_split','leakage_group_id','audit_review_status'))
    with pytest.raises(ValueError,match='LEAKAGE'):
        mod.validate_manifest(p)


def test_probability_checks(tmp_path):
    file=tmp_path/'pred.csv'
    fields=('sample_id','group_id','y_true','y_pred','p_glioma','p_meningioma','p_pituitary','p_no_tumor')
    rows=[{'sample_id':'a','group_id':'g1','y_true':'0','y_pred':'0','p_glioma':'.70','p_meningioma':'.2','p_pituitary':'.09','p_no_tumor':'.01'}]
    mod.write_csv(file,rows,fields)
    _,y,p=mod.load_prediction_table(file)
    assert y.tolist()==[0]
    rows[0]['p_no_tumor']='.11'
    mod.write_csv(file,rows,fields)
    with pytest.raises(ValueError,match='sum to 1'):
        mod.load_prediction_table(file)


def test_class_metrics_and_recalculation():
    y=np.array([0,1,2,3,0,1,2,3])
    p=np.eye(4)[y]*.8+.05
    result=mod.probabilities_metrics(y,p)
    assert result['macro_f1']==1
    assert result['confusion_matrix']==[[2,0,0,0],[0,2,0,0],[0,0,2,0],[0,0,0,2]]
    mod.evidence_equal(result,result)
    wrong={**result,'macro_f1':0}
    with pytest.raises(ValueError,match='Metric mismatch'):
        mod.evidence_equal(result,wrong)


def test_bootstrap_reproducible():
    y=np.array([0,0,1,1,2,2,3,3]); a=np.eye(4)[y]*.85+.0375
    b=np.eye(4)[np.array([0,1,1,1,2,0,3,3])]*.85+.0375
    groups=['g1','g1','g2','g2','g3','g3','g4','g4']
    res1=mod.paired_bootstrap(a,y,b,y,groups,300,17)
    res2=mod.paired_bootstrap(a,y,b,y,groups,300,17)
    assert res1==res2
    assert res1[0]>0


def test_primary_comparison_rejects_wrong_identity(tmp_path):
    from types import SimpleNamespace
    root=tmp_path/'results';mod.write_csv(root/'metrics'/'individual_runs.csv',[],mod.INDIVIDUAL)
    with pytest.raises(ValueError,match='Primary comparison MUST'):
        mod.cmd_compare(SimpleNamespace(results_root=root,quantum_run_id='resnet50_M8_seed17',classical_run_id='resnet50_M1_seed17',split='test',iterations=200,seed=7))


def test_empty_template_aggregate_stays_empty(tmp_path):
    from types import SimpleNamespace
    root=tmp_path/'results';mod.write_csv(root/'metrics'/'individual_runs.csv',[],mod.INDIVIDUAL)
    mod.cmd_summary(SimpleNamespace(results_root=root,split='test'))
    cols,rows=mod.read_csv(root/'metrics'/'test_group_summary.csv')
    assert rows==[]


def test_end_to_end_synthetic_import_and_reject_repeat(tmp_path):
    import torch
    from types import SimpleNamespace
    root=tmp_path/'results'; (root/'metrics').mkdir(parents=True)
    mod.write_csv(root/'metrics'/'individual_runs.csv',[],mod.INDIVIDUAL)
    mod.write_csv(root/'metrics'/'classwise.csv',[],mod.CLASSWISE)
    runid='resnet50_M7_seed17'; n=8
    manifest_rows=[];preds=[]
    for i in range(n):
        cls=i%4; sid=f's{i}'
        manifest_rows.append(dict(sample_id=sid,relative_path=f'fake{i}.png',class_label=mod.CLASSES[cls],final_split='validation',leakage_group_id=f'g{i//2}',audit_review_status='APPROVED'))
        prob=np.eye(4)[cls]*.8+.05
        preds.append(dict(sample_id=sid,group_id=f'g{i//2}',y_true=cls,y_pred=cls,**{'p_'+c:float(prob[j]) for j,c in enumerate(mod.CLASSES)}))
    # Include a different train group and another test group for cross-split safety check
    for split,i in [('train',10),('test',11)]:
        manifest_rows.append(dict(sample_id=f's{i}',relative_path=f'fake{i}.png',class_label='glioma',final_split=split,leakage_group_id=f'g{i}',audit_review_status='APPROVED'))
    manifest=tmp_path/'approved.csv';mod.write_csv(manifest,manifest_rows,list(manifest_rows[0]))
    pred=tmp_path/'pred.csv';mod.write_csv(pred,preds,('sample_id','group_id','y_true','y_pred')+tuple('p_'+c for c in mod.CLASSES))
    y=np.array([int(p['y_true']) for p in preds]);p=np.array([[p['p_'+c] for c in mod.CLASSES] for p in preds])
    metrics=tmp_path/'metrics.json';metrics.write_text(json.dumps(mod.probabilities_metrics(y,p)))
    spec=tmp_path/'run_spec.json';spec.write_text(json.dumps(dict(run_id=runid,backbone='resnet50',variant='M7',seed=17,manifest_sha256=mod.sha(manifest),config_sha256='configsha')))
    chk=tmp_path/'best.pt';torch.save(dict(backbone='resnet50',variant='M7',seed=17,manifest_sha256=mod.sha(manifest),config_sha256='configsha'),chk)
    registry=tmp_path/'registry.csv';mod.write_csv(registry,[dict(run_id=runid,status='APPROVED_REAL_VALIDATION',manifest_sha256=mod.sha(manifest))],('run_id','status','manifest_sha256'))
    args=SimpleNamespace(results_root=root,run_id=runid,split='validation',predictions=pred,metrics=metrics,run_spec=spec,checkpoint=chk,manifest=manifest,registry=registry,test_authorization=None,reviewer='Synthetic test only')
    mod.cmd_import(args)
    assert (root/'figures'/'validation'/f'{runid}_confusion.png').is_file()
    _,rows=mod.read_csv(root/'metrics'/'individual_runs.csv');assert len(rows)==1
    with pytest.raises(FileExistsError):mod.cmd_import(args)
    args.split='test'
    with pytest.raises(ValueError):mod.cmd_import(args)
