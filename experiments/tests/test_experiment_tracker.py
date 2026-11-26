"""Isolated synthetic tracker tests. No BRISC images and no research results."""
import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('exptracker',BASE/'manage_experiments.py')
tracker=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracker)
CONFIG=BASE.parent/'config.yaml'

class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.root=Path(self.t.name)
        self.old_root=tracker.ROOT
        tracker.ROOT=self.root
        self.addCleanup(setattr,tracker,'ROOT',self.old_root)
        self.manifest=self.root/'approved.csv'
        self.registry=self.root/'experiment_registry.csv'
        self.plan=self.root/'experiment_plan.csv'
        tracker.init_files(CONFIG,self.plan,self.registry)
        self.data_root=self.root/'images'
        self.data_root.mkdir()
        rows=[]
        self.files=[]
        for i,split in enumerate(('train','validation','test')):
            name=f'image_{split}.png'
            p=self.data_root/name
            p.write_bytes(f'synthetic-data-{i}'.encode())
            self.files.append(p)
            rows.append(dict(sample_id=f'S{i}',relative_path=name,class_label='glioma',
                final_split=split,leakage_group_id=f'group{i}',duplicate_group_id='',
                source_patient_id='',file_sha256=tracker.sha256(p),
                decoded_pixel_sha256=hashlib.sha256(f'pixels-{i}'.encode()).hexdigest(),
                audit_review_status='APPROVED',mask_supervision_eligible='false',
                cross_task_mask_linkage_status='',verified_mask_path=''))
        self.rows=rows
        self.write_manifest()

    def write_manifest(self):
        with self.manifest.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=self.rows[0].keys())
            w.writeheader()
            w.writerows(self.rows)

    def test_72_planned_rows_have_no_results(self):
        self.assertEqual(len(tracker.read_csv(self.plan)),72)
        rows=tracker.read_csv(self.registry)
        self.assertEqual(len(rows),72)
        self.assertEqual({r['status'] for r in rows},{'PLANNED'})
        self.assertEqual({r['best_val_macro_f1'] for r in rows},{''})

    def test_rejects_empty_manifest_template(self):
        self.manifest.write_text(','.join(self.rows[0].keys())+'\n')
        with self.assertRaisesRegex(ValueError,'empty template'):
            tracker.preflight(self.manifest,self.data_root)

    def test_passes_approved_synthetic_manifest(self):
        out=tracker.preflight(self.manifest,self.data_root,verify_hashes=True)
        self.assertEqual(out['sample_count'],3)
        self.assertEqual(out['verified_train_masks'],0)

    def test_rejects_unapproved_row(self):
        self.rows[0]['audit_review_status']='PENDING'
        self.write_manifest()
        with self.assertRaisesRegex(ValueError,'not audit APPROVED'):
            tracker.preflight(self.manifest,self.data_root)

    def test_rejects_cross_split_group_leakage(self):
        self.rows[1]['leakage_group_id']=self.rows[0]['leakage_group_id']
        self.write_manifest()
        with self.assertRaisesRegex(ValueError,'LEAKAGE'):
            tracker.preflight(self.manifest,self.data_root)

    def test_rejects_mask_model_without_verified_masks(self):
        with self.assertRaisesRegex(ValueError,'training masks'):
            tracker.prepare('resnet50_M8_seed17',CONFIG,self.manifest,self.data_root,registry=self.registry)

    def _mock_actual_run_artifacts_only_for_tracker_test(self):
        tracker.prepare('resnet50_M1_seed17',CONFIG,self.manifest,self.data_root,
                        registry=self.registry,verify_hashes=True)
        dr=self.root/'runs'/'resnet50_M1_seed17'
        history={'epochs':[{'epoch':1,'train_loss':1.2,'val_macro_f1':0.0}],
                 'best_val_macro_f1':0.0,'variant':'M1','backbone':'resnet50',
                 'training_seed':17,'manifest_sha256':tracker.sha256(self.manifest),
                 'total_train_time_seconds':1.0}
        metrics={'n':1,'macro_f1':0.0,'accuracy':0.0,'macro_precision':0.0,
                 'macro_recall':0.0,'brier':1.4,'ece_15_bins':0.9}
        (dr/'history.json').write_text(json.dumps(history))
        (dr/'best_validation_metrics.json').write_text(json.dumps(metrics))
        with (dr/'best_validation_predictions.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['sample_id','group_id','y_true','y_pred'])
            w.writeheader();w.writerow({'sample_id':'S1','group_id':'group1','y_true':'0','y_pred':'1'})
        import torch
        torch.save({'state_dict':{},'backbone':'resnet50','head':'matched_classical',
                    'variant':'M1','seed':17,
                    'manifest_sha256':tracker.sha256(self.manifest),
                    'config_sha256':tracker.sha256(CONFIG)},dr/'best.pt')
        return dr

    def test_sync_and_attestation_are_separate(self):
        self._mock_actual_run_artifacts_only_for_tracker_test()
        tracker.sync('resnet50_M1_seed17',CONFIG,self.manifest,registry=self.registry)
        _,row=tracker.find_row(self.registry,'resnet50_M1_seed17')
        self.assertEqual(row['status'],'ARTIFACTS_PRESENT_UNREVIEWED')
        self.assertEqual(float(row['best_val_brier']),1.4)
        with self.assertRaisesRegex(ValueError,'attestation'):
            tracker.approve('resnet50_M1_seed17','Test',registry=self.registry,attested=False)
        tracker.approve('resnet50_M1_seed17','Synthetic unit test reviewer',registry=self.registry,attested=True)
        _,row=tracker.find_row(self.registry,'resnet50_M1_seed17')
        self.assertEqual(row['status'],'APPROVED_REAL_VALIDATION')
        # The synthetic test never writes into the deliverable registry; this is temporary.

    def test_sync_rejects_changed_manifest(self):
        self._mock_actual_run_artifacts_only_for_tracker_test()
        self.rows[0]['sample_id']='CHANGED'
        self.write_manifest()
        with self.assertRaisesRegex(ValueError,'manifest_sha256'):
            tracker.sync('resnet50_M1_seed17',CONFIG,self.manifest,registry=self.registry)

if __name__=='__main__': unittest.main(verbosity=2)
