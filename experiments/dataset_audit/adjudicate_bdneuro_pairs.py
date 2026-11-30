"""Audit candidate links. Uses test pixels solely for duplicate screening."""

import csv
import json
from collections import Counter
from functools import lru_cache
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.optimize import isotonic_regression

from verify_bdneuro_development import RAW, ROOT, WORK, digest, fingerprints, rows


OUT = ROOT / "output/mri_public_dataset_audit/bdneuro_pair_adjudication"


def candidates(left, right, features):
    right_hashes = np.array([features[row['relative_path']][0][0] for row in right])
    right_vectors = np.array([features[row['relative_path']][1][0] for row in right])
    right_files = {row['file_sha256'] for row in right}
    right_pixels = {row['pixel_sha256'] for row in right}
    for a in left:
        assert a['file_sha256'] not in right_files and a['pixel_sha256'] not in right_pixels
        hashes, vectors = features[a['relative_path']]
        best = {}
        for transform, (code, vector) in enumerate(zip(hashes, vectors, strict=True)):
            indices = np.flatnonzero(np.bitwise_count(right_hashes ^ code) <= 6)
            scores = right_vectors[indices] @ vector
            for j, score in zip(indices[scores >= .97], scores[scores >= .97], strict=True):
                if float(score) > best.get(j, (0, 0))[0]:
                    best[j] = (float(score), transform)
        for j in sorted(best):
            yield a, right[j], *best[j]


@lru_cache(maxsize=64)
def native(path):
    with Image.open(RAW / path) as im:
        return np.asarray(im.convert('L'))


def aligned(left, right, transform):
    a = np.rot90(native(left), transform // 2)
    if transform % 2:
        a = np.fliplr(a)
    return a, native(right)


def compare(a, b):
    """Fit a global intensity scale and check residuals on a common grid."""
    same_grid = a.shape == b.shape
    if not same_grid:
        if abs(a.shape[1] / a.shape[0] - b.shape[1] / b.shape[0]) > .01:
            return {'comparison_grid': 'different_aspect_ratio', 'foreground_ncc': '', 'detail_ncc': '',
                    'residual_p95_gray': '', 'residual_gt_10_gray_fraction': '', 'tone_holdout_p95_gray': '',
                    'tone_holdout_gt_10_fraction': '', 'tone_detail_ncc': '', 'assessment': 'unresolved',
                    'confirmation_method': ''}
        if a.size > b.size:
            a = np.asarray(Image.fromarray(a).resize(b.shape[::-1], Image.Resampling.LANCZOS))
        else:
            b = np.asarray(Image.fromarray(b).resize(a.shape[::-1], Image.Resampling.LANCZOS))
    a, b = a.astype(np.float64), b.astype(np.float64)
    keep = (a >= 12) | (b >= 12)
    x, y = a[keep], b[keep]
    dx, dy = x - x.mean(), y - y.mean()
    slope = np.dot(dx, dy) / np.dot(dx, dx)
    prediction = slope * dx + y.mean()
    residual = np.abs(prediction - y)
    ncc = float(np.corrcoef(x, y)[0, 1])
    detail = keep[:, :-1] & keep[:, 1:]
    x_detail, y_detail = np.diff(a, axis=1)[detail], np.diff(b, axis=1)[detail]
    detail_ncc = float(np.corrcoef(x_detail, y_detail)[0, 1])
    p95 = float(np.percentile(residual, 95))
    tail = float(np.mean(residual > 10))
    calibration = keep.copy()
    calibration[1::2, :] = False
    training = a[calibration].astype(int)
    counts = np.bincount(training, minlength=256)
    totals = np.bincount(training, weights=b[calibration], minlength=256)
    observed = counts > 0
    fit = isotonic_regression(totals[observed] / counts[observed], weights=counts[observed]).x
    lookup = np.interp(np.arange(256), np.flatnonzero(observed), fit)
    mapped = lookup[a.astype(np.uint8)]
    holdout = keep & ~calibration
    tone_residuals = np.abs(mapped[holdout] - b[holdout])
    tone_p95 = float(np.percentile(tone_residuals, 95))
    tone_tail = float(np.mean(tone_residuals > 10))
    holdout_detail = holdout[:, :-1] & holdout[:, 1:]
    tone_detail = float(np.corrcoef(np.diff(mapped, axis=1)[holdout_detail],
                                    np.diff(b, axis=1)[holdout_detail])[0, 1])
    method = ''
    if ncc >= .9995 and detail_ncc >= .98 and p95 <= 3 and tail <= .001:
        method = 'linear'
    elif ncc >= .99 and tone_detail >= .98 and tone_p95 <= 3 and tone_tail <= .001:
        method = 'monotone_tone_held_out_rows'
    return {'comparison_grid': 'native' if same_grid else 'smaller_export',
            'foreground_ncc': round(ncc, 7), 'detail_ncc': round(detail_ncc, 7),
            'residual_p95_gray': round(p95, 4), 'residual_gt_10_gray_fraction': round(tail, 7),
            'tone_holdout_p95_gray': round(tone_p95, 4), 'tone_holdout_gt_10_fraction': round(tone_tail, 7),
            'tone_detail_ncc': round(tone_detail, 7), 'assessment': 'same_slice_reexport' if method else 'unresolved',
            'confirmation_method': method}


def contact_sheets(pairs):
    cards_per_page = 16
    size = 115
    for start in range(0, len(pairs), cards_per_page):
        sheet = Image.new('L', (4 * (2 * size + 9), 4 * (size + 25)), 35)
        draw = ImageDraw.Draw(sheet)
        for pos, pair in enumerate(pairs[start:start + cards_per_page]):
            a, b = aligned(pair['left'], pair['right'], pair['left_transform'])
            x = pos % 4 * (size * 2 + 9)
            y = pos // 4 * (size + 25)
            for offset, array in enumerate((a, b)):
                tile = ImageOps.pad(Image.fromarray(array), (size, size), Image.Resampling.LANCZOS)
                sheet.paste(tile, (x + offset * size, y + 19))
            label = f"{pair['pair_id']} {pair['left'].split('/')[1]}"
            draw.text((x + 2, y + 2), label, fill=255)
        sheet.save(OUT / f'contact_{start // cards_per_page + 1:02}.png')


def main():
    path = WORK / 'data/extensions/external_audit/audit.csv'
    freeze = json.loads((WORK / 'reproducibility/mri_research_freeze.json').read_text(encoding='utf-8'))
    assert digest(path) == freeze['file_sha256'][path.relative_to(WORK).as_posix()]
    data = [row for row in rows(path) if row['eligible'] == 'True']
    groups = {split: [row for row in data if row['publisher_split'] == split] for split in ('train', 'val', 'test')}
    assert [len(group) for group in groups.values()] == [1032, 205, 221]
    features = {row['relative_path']: fingerprints(row) for row in data}
    pairs = []
    for (l_split, r_split), expected in zip(combinations(groups, 2), (138, 121, 29), strict=True):
        start = len(pairs)
        for a, b, score, transform in candidates(groups[l_split], groups[r_split], features):
            l_path, r_path = a['relative_path'], b['relative_path']
            left, right = aligned(l_path, r_path, transform)
            pairs.append({'pair_id': f'{len(pairs) + 1:03}', 'comparison': f'{l_split}-{r_split}', 'left': l_path,
                          'right': r_path, 'left_label': a['class_label'], 'right_label': b['class_label'],
                          'thumbnail_ncc': round(score, 7), 'left_transform': transform,
                          'left_aligned_shape': 'x'.join(map(str, left.shape)),
                          'right_shape': 'x'.join(map(str, right.shape)), **compare(left, right)})
        assert len(pairs) - start == expected
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'native_screen.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    contact_sheets(pairs)
    counts = {}
    for comparison in ('train-val', 'train-test', 'val-test'):
        group = [pair for pair in pairs if pair['comparison'] == comparison]
        confirmed = [pair for pair in group if pair['assessment'] == 'same_slice_reexport']
        counts[comparison] = {
            'candidates': len(group), 'confirmed_reexports': len(confirmed), 'confirmed_distinct': 0,
            'unresolved': len(group) - len(confirmed),
            'confirmed_on_native_grids': sum(pair['comparison_grid'] == 'native' for pair in confirmed),
            'confirmed_pair_ids': [pair['pair_id'] for pair in confirmed],
            'confirmed_left_slice_count': len({pair['left'] for pair in confirmed}),
            'confirmed_right_slice_count': len({pair['right'] for pair in confirmed}),
            'class_candidate_counts': dict(Counter(pair['left_label'] for pair in group)),
        }
    (OUT / 'bdneuro-pair-counts.json').write_text(json.dumps(counts, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
