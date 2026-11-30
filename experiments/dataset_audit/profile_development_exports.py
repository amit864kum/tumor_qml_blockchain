"""Describe native JPEG exports on development partitions only."""
import csv
import hashlib
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'output/mri_final_working'


def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def profile(images, base, label_field):
    dimensions, modes, labels, planes = Counter(), Counter(), Counter(), Counter()
    samples = defaultdict(list)
    for row in images:
        content = (base / row['relative_path']).read_bytes()
        assert hashlib.sha256(content).hexdigest() == row['file_sha256']
        with Image.open(BytesIO(content)) as image:
            dimensions[f'{image.width}x{image.height}'] += 1
            modes[image.mode] += 1
            gray = np.array(image.convert('L'))
        fg = gray[gray > 12]
        p10, p50, p90 = np.percentile(fg, [10, 50, 90])
        values = [float(np.mean(gray <= 12)), float(p50), float(p90 - p10)]
        label = row[label_field]
        labels[label] += 1
        if row.get('mri_plane'):
            planes[row['mri_plane']] += 1
        samples[label].append(values)
        samples['all'].append(values)
    names = ('dark_pixel_fraction', 'median_intensity_above_12', 'p90_minus_p10_above_12')
    return dict(n=len(images), dimensions=dict(dimensions.most_common()), encoded_modes=dict(modes),
                labels=dict(labels), recorded_planes=dict(planes),
                medians={group: dict(zip(names, np.median(features, axis=0).tolist(), strict=True))
                         for group, features in samples.items()})


def main():
    external = rows(WORK / 'data/extensions/external_audit/audit.csv')
    manifest = rows(WORK / 'data/splits/brisc_grouped_v3_e02_masks.csv')
    pairs = rows(ROOT / 'output/mri_public_dataset_audit/bdneuro_pair_adjudication/native_screen.csv')
    linked = {row['left'] for row in pairs if row['comparison'] in ('train-test', 'val-test')}
    failure = 'train/meningioma/meningioma_train_00015.jpg'
    protected = [r for r in external if r['publisher_split'] == 'test' or r['relative_path'] == failure]
    blocked_file = {r['file_sha256'] for r in protected}
    blocked_pixels = {r['pixel_sha256'] for r in protected}
    groups = {r['leakage_group_id'] for r in manifest if r['file_sha256'] in blocked_file or
              r['decoded_pixel_sha256'] in blocked_pixels or r['final_split'] == 'test'}
    brisc = [row for row in manifest if row['final_split'] in ('train', 'validation') and
             row['leakage_group_id'] not in groups]
    bd = [row for row in external if row['publisher_split'] in ('train', 'val') and row['eligible'] == 'True'
          and row['relative_path'] not in linked | {failure}]
    out = {'scope': 'Descriptive development exports only. Brightness is on native 8-bit grayscale, excluding values <=12 for foreground summaries.',
           'brisc': profile(brisc, ROOT / 'data/raw/brisc2025/brisc2025', 'class_label'),
           'bdneuro': profile(bd, ROOT / 'data/raw/bdneuro_mri_v9', 'class_label')}
    path = ROOT / 'output/mri_weighted_readout_development/development_export_profile.json'
    path.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    for source in ('brisc', 'bdneuro'):
        item = out[source]
        print(source, item['n'], list(item['dimensions'].items())[:4], item['encoded_modes'],
              item['recorded_planes'], item['labels'], item['medians']['all'])


if __name__ == '__main__':
    main()
