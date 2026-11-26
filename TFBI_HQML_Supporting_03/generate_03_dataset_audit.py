#!/usr/bin/env python3
"""Build a per-image BRISC audit ledger from BRISC_Audit_Starter outputs.

Important: This creates an AUTOMATED DRAFT, NOT a certified leakage-free dataset.
Cross-task segmentation filename matches and duplicate-screening outputs require review.
No patient identifiers or final split approvals are inferred.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

COLUMNS = [
    'relative_path','dataset','dataset_version','original_split','class_label','mri_plane',
    'image_width','image_height','file_sha256','decoded_pixel_sha256',
    'image_integrity_status','original_filename_integrity_flags',
    'mask_candidate_path','mask_file_sanity_status','cross_task_mask_linkage_status',
    'mask_issue_flags','mask_foreground_fraction',
    'duplicate_group_id','duplicate_group_size','duplicate_group_crosses_original_splits',
    'duplicate_candidate_pairs','duplicate_candidates_needing_review','cross_original_split_candidate_pairs',
    'conflicting_class_labels_in_group','source_patient_id','patient_identity_status',
    'provisional_split','final_split','final_split_approved','audit_review_status',
    'required_manual_actions','reviewer','review_date','review_notes'
]


def read_rows(path):
    if not path.exists():
        return []
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def make(audit_dir, destination, version):
    inventory_path = audit_dir / 'inventory_with_groups.csv'
    if not inventory_path.exists():
        raise FileNotFoundError(f'Missing {inventory_path}. Run audit_brisc.py first.')
    items = read_rows(inventory_path)
    if not items:
        raise ValueError('Audit inventory is empty. No fabricated rows will be created.')
    issues = defaultdict(list)
    for r in read_rows(audit_dir / 'mask_issues.csv'):
        issues[r.get('relative_path','')].append(r.get('issue','unknown_issue'))
    invalid = defaultdict(list)
    for r in read_rows(audit_dir / 'invalid_files.csv'):
        invalid[r.get('relative_path','')].append(r.get('reason','invalid_file'))
    split = {r.get('relative_path',''):r.get('proposed_split','') for r in read_rows(audit_dir / 'PROVISIONAL_splits.csv')}

    group_size = Counter(r.get('audit_group_id','') for r in items)
    group_orig = defaultdict(set)
    group_labels = defaultdict(set)
    for r in items:
        g=r.get('audit_group_id','')
        group_orig[g].add(r.get('original_split',''))
        group_labels[g].add(r.get('label',''))

    pairs = Counter()
    review_pairs = Counter()
    cross_pairs = Counter()
    for p in read_rows(audit_dir/'duplicate_candidates.csv'):
        # Original script writes paths on candidate rows; no paths when there are no pairs.
        sides = [p.get('path1',''),p.get('path2','')]
        for relative in sides:
            if relative:
                pairs[relative]+=1
                if p.get('action') == 'review':
                    review_pairs[relative]+=1
                if p.get('cross_original_split','').lower() == 'true':
                    cross_pairs[relative]+=1

    rows=[]
    for src in items:
        rel=src.get('relative_path','')
        g=src.get('audit_group_id','')
        label=src.get('label','')
        has_candidate=bool(src.get('mask_path',''))
        mask_issue=issues.get(rel,[])
        image_issue=invalid.get(rel,[])
        conflicts=len(group_labels[g])>1 or str(src.get('quarantined_conflicting_labels','')).lower()=='true'
        overlap=len(group_orig[g])>1
        actionable=[]
        if image_issue:
            actionable.append('Investigate image/filename integrity flags')
        if conflicts:
            actionable.append('Quarantine and resolve conflicting class labels')
        if overlap or cross_pairs[rel]:
            actionable.append('Review original train-test duplicate or patient overlap')
        if review_pairs[rel]:
            actionable.append('Manually review perceptual duplicate candidates')
        if label != 'no_tumor':
            actionable.append('Verify whether any segmentation mask represents this exact MRI')
            if mask_issue:
                actionable.append('Investigate segmentation mask flags')
        actionable.append('Verify source/patient provenance if available')
        actionable.append('Approve final group-aware split only after audit review')
        if label == 'no_tumor':
            mask_status='NOT_APPLICABLE_NO_TUMOR'
            linkage='NOT_APPLICABLE_NO_TUMOR'
        elif has_candidate:
            mask_status='AUTO_SANITY_PASS' if str(src.get('valid_mask','')).lower()=='true' else 'AUTO_SANITY_FLAGGED'
            linkage='UNVERIFIED_SAME_SCAN'  # filename is not sufficient evidence
        else:
            mask_status='NO_CANDIDATE_IN_SCRIPT_PATH'
            linkage='NO_VERIFIED_LINK'
        rows.append({
            'relative_path': rel,
            'dataset':'BRISC 2025', 'dataset_version':version,
            'original_split':src.get('original_split',''), 'class_label':label,
            'mri_plane':src.get('plane',''), 'image_width':src.get('width',''),
            'image_height':src.get('height',''), 'file_sha256':src.get('file_sha256',''),
            'decoded_pixel_sha256':src.get('pixel_sha256',''),
            'image_integrity_status':'AUTO_FLAGGED' if image_issue else 'AUTO_READABLE',
            'original_filename_integrity_flags':' | '.join(image_issue),
            'mask_candidate_path':src.get('mask_path',''),
            'mask_file_sanity_status':mask_status,
            'cross_task_mask_linkage_status':linkage,
            'mask_issue_flags':' | '.join(mask_issue),
            'mask_foreground_fraction':src.get('mask_foreground_fraction',''),
            'duplicate_group_id':g, 'duplicate_group_size':group_size[g],
            'duplicate_group_crosses_original_splits':str(overlap).lower(),
            'duplicate_candidate_pairs':pairs[rel],
            'duplicate_candidates_needing_review':review_pairs[rel],
            'cross_original_split_candidate_pairs':cross_pairs[rel],
            'conflicting_class_labels_in_group':str(conflicts).lower(),
            'source_patient_id':'', 'patient_identity_status':'NOT_VERIFIED',
            'provisional_split':split.get(rel,''), 'final_split':'',
            'final_split_approved':'false', 'audit_review_status':'PENDING_MANUAL_REVIEW',
            'required_manual_actions':' | '.join(actionable),
            'reviewer':'','review_date':'','review_notes':''
        })
    # Include images unreadable by the first-stage audit in the same ledger.
    indexed = {r['relative_path'] for r in rows}
    for rel, flags in invalid.items():
        if rel and rel not in indexed:
            rows.append({
                'relative_path':rel,'dataset':'BRISC 2025','dataset_version':version,
                'image_integrity_status':'UNREADABLE_OR_NOT_IN_INVENTORY',
                'original_filename_integrity_flags':' | '.join(flags),
                'patient_identity_status':'NOT_VERIFIED','final_split_approved':'false',
                'audit_review_status':'EXCLUDED_PENDING_REVIEW',
                'required_manual_actions':'Investigate unreadable/uninventoried file before deciding exclusion'
            })
    write_rows(destination,rows)
    counts = Counter(r['audit_review_status'] for r in rows)
    print(f'Wrote {len(rows)} audit records to {destination}')
    print('Statuses:',dict(counts))
    print('WARNING: No final splits or mask pairings have been approved by this program.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir',required=True, type=Path, help='Output folder created by audit_brisc.py')
    parser.add_argument('--out',default='03_dataset_audit.csv',type=Path)
    parser.add_argument('--version',required=True,help='Actual downloaded dataset version or release ID')
    args=parser.parse_args()
    make(args.audit_dir,args.out,args.version)
