"""Analyze archived M7/M8 predictions on the full BRISC test and replay sample."""
import json
from collections import Counter
from math import comb, sqrt

from replay_brisc_sample import ARCHIVED, CLASSES, MANIFEST, OUT, WORK, digest, freeze, rows, save_csv


def score(row, temperature, cutoff):
    raw = [float(row['p_' + c]) for c in CLASSES]
    powered = [p ** (1 / temperature) for p in raw]
    scaled = [p / sum(powered) for p in powered]
    pred = int(row['y_pred'])
    assert max(range(4), key=scaled.__getitem__) == pred
    return int(row['y_true']), pred, scaled[pred] >= cutoff, scaled


def metrics(records):
    matrix = [[0] * 4 for _ in CLASSES]
    decision = [[0] * 5 for _ in CLASSES]
    for y, pred, accept, _ in records:
        matrix[y][pred] += 1
        decision[y][pred if accept else 4] += 1
    result = {}
    for i, label in enumerate(CLASSES):
        tp, n, called = matrix[i][i], sum(matrix[i]), sum(row[i] for row in matrix)
        result[label] = dict(support=n, precision=tp / called if called else 0, recall=tp / n,
                             f1=2 * tp / (n + called))
    outcomes = Counter(('accepted' if a else 'withheld', p == y) for y, p, a, _ in records)
    accepted, withheld = (sum(outcomes[k, c] for c in (False, True)) for k in ('accepted', 'withheld'))
    return dict(n=len(records), correct=sum(matrix[i][i] for i in range(4)),
                accuracy=sum(matrix[i][i] for i in range(4)) / len(records),
                balanced_accuracy=sum(v['recall'] for v in result.values()) / 4,
                macro_f1=sum(v['f1'] for v in result.values()) / 4, classes=result,
                confusion=matrix, decision_confusion=decision, accepted=accepted, coverage=accepted / len(records),
                accepted_correct=outcomes['accepted', True], accepted_wrong=outcomes['accepted', False],
                accepted_accuracy=outcomes['accepted', True] / accepted, withheld=withheld,
                withheld_correct=outcomes['withheld', True], withheld_wrong=outcomes['withheld', False])


def sample_uncertainty(full, observed):
    distribution = {0: 1.0}
    for i, row in enumerate(full['confusion']):
        n, correct = sum(row), row[i]
        pmf = {k: comb(correct, k) * comb(n-correct, 10-k) / comb(n, 10)
               for k in range(max(0, 10-n+correct), min(10, correct)+1)}
        result = Counter()
        for j, p in distribution.items():
            for k, q in pmf.items():
                result[j+k] += p*q
        distribution = dict(result)
    mean = sum(k*p for k, p in distribution.items())
    cdf, quantiles = 0.0, {}
    for k, p in sorted(distribution.items()):
        cdf += p
        for q in (.025, .975):
            if cdf >= q and q not in quantiles:
                quantiles[q] = k
    return dict(expected_correct=mean, expected_accuracy=mean/40,
                sd_accuracy=sqrt(sum((k-mean)**2*p for k,p in distribution.items()))/40,
                equal_tail_95_count=[quantiles[.025], quantiles[.975]],
                probability_at_or_below_observed=sum(p for k,p in distribution.items() if k <= observed))


def main():
    frozen = freeze()
    policy = frozen['installed_application']
    selected = rows(OUT / 'sample_manifest.csv')
    assert digest(OUT / 'sample_manifest.csv') == json.loads((OUT / 'selection.json').read_text())['sample_sha256']
    assert len(selected) == len({r['sample_id'] for r in selected}) == 40
    split = {r['sample_id']: r for r in rows(WORK / MANIFEST) if r['final_split'] == 'test'}
    indexed = {}
    for arm in ('M7', 'M8'):
        path = ARCHIVED.replace('M8', arm)
        assert digest(WORK / path) == frozen['file_sha256'][path]
        a = {r['sample_id']: score(r, policy['temperature'], policy['threshold']) for r in rows(WORK / path)}
        assert len(a) == 383 and a.keys() == split.keys()
        assert all(CLASSES[r[0]] == split[i]['class_label'] for i, r in a.items())
        indexed[arm] = a
    subsets = {'historical_383': list(split), 'sample_40': [r['sample_id'] for r in selected]}
    comparison = {}
    for name, ids in subsets.items():
        comparison[name] = {arm: metrics([a[i] for i in ids]) for arm,a in indexed.items()}
        correctness = Counter((indexed['M7'][i][0] == indexed['M7'][i][1],
                               indexed['M8'][i][0] == indexed['M8'][i][1]) for i in ids)
        comparison[name]['paired_correctness'] = {label: correctness[key] for key, label in
                                                   (((True, True), 'both_correct'), ((True, False), 'M7_only'),
                                                    ((False, True), 'M8_only'), ((False, False), 'neither'))}
    live = json.loads((OUT / 'summary.json').read_text())
    sample_hybrid = comparison['sample_40']['M8']
    assert live['parity_count'] == 40 and live['top_rank_confusion'] == sample_hybrid['confusion']
    assert live['accepted_incorrect'] == sample_hybrid['accepted_wrong']
    per_sample = []
    for item in selected:
        r = {**item}
        for arm, a in indexed.items():
            _, pred, accept, scores = a[item['sample_id']]
            r.update({f'{arm}_top': CLASSES[pred], f'{arm}_accepted': accept,
                      **{f'{arm}_scaled_{c}': p for c, p in zip(CLASSES, scores, strict=True)}})
        per_sample.append(r)
    save_csv('matched_classical_hybrid_40.csv', per_sample)
    comparison['sampling'] = sample_uncertainty(comparison['historical_383']['M8'], sample_hybrid['correct'])
    comparison['class_order'] = CLASSES
    comparison['policy_note'] = 'M8 frozen policy applied to both arms for comparison. M7 has not been calibrated by this policy.'
    with (OUT / 'retrospective_comparison.json').open('x', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
