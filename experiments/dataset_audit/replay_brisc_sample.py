"""Replay a class-stratified historical BRISC sample through the local app."""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'output/mri_final_working'
OUT = ROOT / 'output/brisc_seed53_random_replay'
MANIFEST = 'data/splits/brisc_grouped_v3_e02_masks.csv'
ARCHIVED = 'data/e03/evaluations/resnet50_M8_seed53/clean/predictions.csv'
CLASSES = ('glioma', 'meningioma', 'pituitary', 'no_tumor')
SEED = 20261129
TOL = 2e-6


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_csv(name, table):
    with (OUT / name).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def freeze():
    record = json.loads((WORK / 'reproducibility/mri_research_freeze.json').read_text())
    assert digest(WORK / MANIFEST) == record['file_sha256'][MANIFEST]
    return record


def select():
    frozen = freeze()
    test = [r for r in rows(WORK / MANIFEST) if r['final_split'] == 'test']
    rng = random.Random(SEED)
    selected, pools = [], {}
    for label in CLASSES:
        pool = sorted((r for r in test if r['class_label'] == label), key=lambda r: r['relative_path'])
        pools[label] = len(pool)
        for row in rng.sample(pool, 10):
            selected.append({'order': len(selected)+1, 'sample_id': row['sample_id'],
                             'filename': Path(row['relative_path']).name, 'reference_label': label,
                             'final_split': row['final_split'], 'publisher_split': row['original_split'],
                             'relative_path': row['relative_path'], 'file_sha256': row['file_sha256']})
    OUT.mkdir(parents=True, exist_ok=False)
    save_csv('sample_manifest.csv', selected)
    record = dict(seed=SEED, population=pools, count=len(selected), python=sys.version.split()[0],
                  method='random.Random(seed).sample(sorted_by_relative_path, 10) in fixed class order, without replacement',
                  split_sha256=frozen['file_sha256'][MANIFEST], sample_sha256=digest(OUT / 'sample_manifest.csv'))
    (OUT / 'selection.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(record)


def request(base, route, data=None):
    headers = {'Content-Type': 'application/octet-stream'} if data is not None else {}
    with urlopen(Request(base + route, data=data, headers=headers), timeout=20) as f:
        return json.load(f)


def replay(port):
    f = freeze()
    baseline = f['installed_application']
    expected_hash = f['file_sha256'][baseline['checkpoint']]
    threshold = baseline['threshold']
    assert list(CLASSES) == baseline['class_order']
    assert digest(WORK / ARCHIVED) == f['file_sha256'][ARCHIVED]
    assert digest(WORK / baseline['policy_file']) == f['file_sha256'][baseline['policy_file']]
    sample = json.loads((OUT / 'selection.json').read_text())
    assert digest(OUT / 'sample_manifest.csv') == sample['sample_sha256']
    archived = {r['sample_id']: r for r in rows(WORK / ARCHIVED)}
    base = f'http://127.0.0.1:{port}'
    status = request(base, '/status')
    assert status['matches_frozen_checkpoint'] and status['run_id'] == baseline['run_id']
    assert status['checkpoint_sha256'] == expected_hash
    top = [[0]*4 for _ in CLASSES]
    decisions = [[0]*6 for _ in CLASSES]
    records = []
    for row in rows(OUT / 'sample_manifest.csv'):
        raw = (ROOT / 'data/raw/brisc2025/brisc2025' / row['relative_path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row['file_sha256']
        a = archived[row['sample_id']]
        ref = CLASSES.index(row['reference_label'])
        assert int(a['y_true']) == ref
        raw_scores = {c: float(a['p_'+c]) for c in CLASSES}
        powered = {c: p**(1/baseline['temperature']) for c, p in raw_scores.items()}
        reference = {c: p/sum(powered.values()) for c, p in powered.items()}
        archived_top = CLASSES[int(a['y_pred'])]
        assert archived_top == max(reference, key=reference.__getitem__)
        record = {**row, 'archived_top': archived_top, 'archived_withheld': max(reference.values()) < threshold,
                  **{f'archived_scaled_{c}': reference[c] for c in CLASSES},
                  'live_top': '', 'live_withheld': '', 'top_correct': '', 'max_score_difference': '',
                  'parity': False, 'input_hash_verified': False, 'http_error': '',
                  **{f'live_scaled_{c}': '' for c in CLASSES}}
        try:
            live = request(base, '/predict', raw)
        except HTTPError as error:
            record['http_error'] = f'{error.code}: {json.load(error).get("error", "")}'
            decisions[ref][5] += 1
        else:
            assert live['checkpoint_sha256'] == expected_hash and live['matches_frozen_checkpoint']
            assert live['input_sha256'] == row['file_sha256'] and live['calibrated']
            assert live['score_threshold'] == threshold
            scores = live['scores']
            winner = max(CLASSES, key=scores.__getitem__)
            withheld = live['abstained']
            assert withheld == (scores[winner] < threshold)
            diff = max(abs(scores[c] - reference[c]) for c in CLASSES)
            pred = CLASSES.index(winner)
            top[ref][pred] += 1
            decisions[ref][4 if withheld else pred] += 1
            record.update(live_top=winner, live_withheld=withheld, top_correct=pred == ref,
                          max_score_difference=diff, parity=diff <= TOL and winner == archived_top and
                          withheld == record['archived_withheld'], input_hash_verified=True,
                          **{f'live_scaled_{c}': scores[c] for c in CLASSES})
        records.append(record)
    save_csv('live_and_archived_predictions.csv', records)
    scored = [r for r in records if r['input_hash_verified']]
    accepted = [r for r in scored if not r['live_withheld']]
    withheld = [r for r in scored if r['live_withheld']]
    correct = sum(r['top_correct'] for r in scored)
    accepted_correct = sum(r['top_correct'] for r in accepted)
    summary = dict(sampled=len(records), scored=len(scored), correct_top=correct, incorrect_top=len(scored)-correct,
                   accepted=len(accepted), accepted_correct=accepted_correct,
                   accepted_incorrect=len(accepted)-accepted_correct, withheld=len(withheld),
                   withheld_correct_top=sum(r['top_correct'] for r in withheld),
                   withheld_incorrect_top=sum(not r['top_correct'] for r in withheld),
                   rejected=len(records)-len(scored), accuracy_all_sampled=correct/len(records),
                   accepted_accuracy=accepted_correct/len(accepted) if accepted else None,
                   classes=CLASSES, top_rank_confusion=top, decision_confusion=decisions,
                   decision_columns=[*CLASSES, 'withheld', 'input_rejected'], checkpoint=status['run_id'],
                   checkpoint_sha256=expected_hash, temperature=baseline['temperature'], threshold=threshold,
                   score_tolerance=TOL, parity_count=sum(r['parity'] for r in records),
                   max_score_difference=max((r['max_score_difference'] for r in scored), default=None))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('select', 'replay'))
    cli.add_argument('--port', type=int, default=8503)
    args = cli.parse_args()
    if args.phase == 'select':
        select()
    else:
        replay(args.port)
