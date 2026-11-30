"""Exploratory BRISC-only, fixed-step refit of the matched seed-53 readouts."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from tfbi_hqml.data import BRISCDataset, CLASS_IDS
from tfbi_hqml.research_io import digest, load_selected_model, read_csv, write_json


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'output/mri_final_working'
MANIFEST = WORK / 'data/splits/brisc_grouped_v3_e02_masks.csv'
SELECTION = WORK / 'data/manifests/test_selection_record.json'
EXTERNAL = WORK / 'data/extensions/external_audit/audit.csv'
CLASSES = list(CLASS_IDS)
STEPS = 30
LR = .01


def metrics(logits, y, temperature, cutoff):
    actual = logits.argmax(1)
    accepted = (logits.double() / temperature).softmax(1).amax(1) >= cutoff
    correct = actual == y
    matrix = torch.bincount(y * 4 + actual, minlength=16).reshape(4, 4)
    class_metrics = {}
    for i, label in enumerate(CLASSES):
        tp, n, calls = map(int, (matrix[i, i], matrix[i].sum(), matrix[:, i].sum()))
        m = y == i
        class_metrics[label] = dict(n=n, precision=tp / calls if calls else 0, recall=tp / n,
                                    f1=2 * tp / (n + calls), accepted=int((m & accepted).sum()),
                                    accepted_errors=int((m & accepted & ~correct).sum()))
    return dict(n=len(y), accuracy=int(correct.sum()) / len(y),
                macro_f1=sum(v['f1'] for v in class_metrics.values()) / 4,
                confusion=matrix.tolist(), classes=class_metrics,
                no_tumor_called_tumor=matrix[3, :3].tolist(),
                accepted=int(accepted.sum()), coverage=int(accepted.sum()) / len(y),
                accepted_errors=int((accepted & ~correct).sum()))


def build_datasets():
    audit = read_csv(EXTERNAL)
    reported_failure = 'train/meningioma/meningioma_train_00015.jpg'
    protected = [r for r in audit if r['publisher_split'] == 'test' or r['relative_path'] == reported_failure]
    assert sum(r['publisher_split'] == 'test' for r in protected) == 889
    assert any(r['relative_path'] == reported_failure for r in protected)
    slices = read_csv(MANIFEST)
    brisc_test = [r for r in slices if r['final_split'] == 'test']
    file_hashes = {r['file_sha256'] for r in protected + brisc_test}
    pixel_hashes = {r['pixel_sha256'] for r in protected} | {r['decoded_pixel_sha256'] for r in brisc_test}
    blocked = {r['leakage_group_id'] for r in slices if r['file_sha256'] in file_hashes or
               r['decoded_pixel_sha256'] in pixel_hashes}
    result, excluded = {}, {}
    for split in ('train', 'validation'):
        data = BRISCDataset(MANIFEST, ROOT / 'data/raw/brisc2025/brisc2025', split, load_masks=False)
        excluded[split] = dict(Counter(row['class_label'] for row, _, _ in data.records if
                                       row['leakage_group_id'] in blocked))
        data.records = [item for item in data.records if item[0]['leakage_group_id'] not in blocked]
        result[split] = data
    a, b = (data.records for data in result.values())
    for field in ('sample_id', 'file_sha256', 'decoded_pixel_sha256', 'leakage_group_id'):
        assert not ({r[field] for r, _, _ in a} & {r[field] for r, _, _ in b}), field
    return result, excluded


def features(model, data):
    feats, labels, ids = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(DataLoader(data, batch_size=16, num_workers=0)):
            _, _, x = model.forward_with_attention(batch['image'])
            feats.append(x)
            labels.append(batch['label'])
            ids.extend(batch['sample_id'])
            if (i + 1) % 25 == 0:
                print(f'  {len(ids)}/{len(data)} slices encoded', flush=True)
    return torch.cat(feats), torch.cat(labels), ids


def refit(classifier, x, y, weights):
    candidate = deepcopy(classifier).train()
    optimizer = torch.optim.Adam(candidate.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    start = perf_counter()
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss_fn(candidate(x), y).backward()
        optimizer.step()
    return candidate.eval(), perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(53)
    torch.use_deterministic_algorithms(True)
    import json
    import pennylane
    freeze = json.loads((WORK / 'reproducibility/mri_research_freeze.json').read_text())
    for file in (MANIFEST, EXTERNAL):
        assert digest(file) == freeze['file_sha256'][file.relative_to(WORK).as_posix()]
    args.output.mkdir(parents=True, exist_ok=False)
    datasets, excluded = build_datasets()
    train_counts = torch.tensor([sum(r['class_label'] == label for r, _, _ in datasets['train'].records)
                                 for label in CLASSES], dtype=torch.float32)
    weights = train_counts.rsqrt()
    weights /= weights.mean()
    app = freeze['installed_application']
    temperature, cutoff = app['temperature'], app['threshold']
    result = dict(scope='Exploratory BRISC slice development. No test inference or patient-level claim.',
                  class_order=CLASSES, excluded=excluded, train_weights=weights.tolist(),
                  settings=dict(optimizer='full-batch Adam', steps=STEPS, lr=LR, threads=4,
                                torch=torch.__version__, pennylane=pennylane.__version__,
                                temperature=temperature, cutoff=cutoff, policy_refit=False), models={})
    write_json(args.output / 'preflight.json', result)
    started = perf_counter()
    for arm in ('M7', 'M8'):
        name = f'resnet50_{arm}_seed53'
        print(f'Encoding {name}', flush=True)
        start = perf_counter()
        path = WORK / f'experiments/runs/{name}/best.pt'
        model, _, sha = load_selected_model(path, SELECTION, MANIFEST, include_digest=True)
        assert sha == freeze['file_sha256'][path.relative_to(WORK).as_posix()]
        data = {split: features(model, d) for split, d in datasets.items()}
        encoding_seconds = perf_counter() - start
        x, y, _ = data['train']
        control, control_time = refit(model.classifier, x, y, None)
        weighted, weighted_time = refit(model.classifier, x, y, weights)
        variants = dict(original=(model.classifier, 0), unweighted=(control, control_time),
                        weighted=(weighted, weighted_time))
        record = dict(source_sha256=sha, extraction_seconds=encoding_seconds, variants={})
        for variant, (head, seconds) in variants.items():
            with torch.no_grad():
                logits = {split: head(x) for split, (x, _, _) in data.items()}
            if variant == 'original':
                archived = {r['sample_id']: int(r['y_pred']) for r in read_csv(
                    WORK / f'experiments/runs/{name}/best_validation_predictions.csv')}
                assert logits['validation'].argmax(1).tolist() == [archived[i] for i in data['validation'][2]]
            metrics_by_split = {split: metrics(logits[split], y, temperature, cutoff)
                                for split, (_, y, _) in data.items()}
            record['variants'][variant] = dict(fit_seconds=seconds, **metrics_by_split)
            if variant != 'original':
                torch.save({'source_checkpoint_sha256': sha, 'readout_state_dict': head.state_dict()},
                           args.output / f'{arm}_{variant}_experimental_readout.pt')
            print(arm, variant, [(s, round(m['accuracy'], 4), round(m['macro_f1'], 4))
                                 for s, m in metrics_by_split.items()], flush=True)
        result['models'][arm] = record
        result['elapsed_seconds'] = perf_counter() - started
        write_json(args.output / 'results.json', result)


if __name__ == '__main__':
    main()
