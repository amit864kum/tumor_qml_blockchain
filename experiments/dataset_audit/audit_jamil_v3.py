"""Inspect the versioned public archive and check exact image overlap with local inventories."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

from PIL import Image

from adjudicate_bdneuro_pairs import OUT
from verify_bdneuro_development import ROOT, WORK, digest, rows


def main():
    archive = ROOT / 'tmp/mri_public_dataset_audit/jamil-mendeley-v3.zip'
    expected = '3179d61169ed3e23717bfe78838a7feaeb6fb8e259546fbb45cf297feee98106'
    assert digest(archive) == expected
    split = WORK / 'data/splits/brisc_grouped_v3_e02_masks.csv'
    bd = WORK / 'data/extensions/external_audit/audit.csv'
    manifest = json.loads((WORK / 'reproducibility/mri_research_freeze.json').read_text(encoding='utf-8'))
    for path in (split, bd):
        assert digest(path) == manifest['file_sha256'][path.relative_to(WORK).as_posix()]
    sources = {
        'brisc_classification_inventory': (rows(ROOT / 'data/audit_output/inventory_with_groups.csv'),
                                           'pixel_sha256', 'original_split'),
        'frozen_brisc': (rows(split), 'decoded_pixel_sha256', 'final_split'),
        'bdneuro_v9': (rows(bd), 'pixel_sha256', 'publisher_split'),
        'historical_screened_bdneuro': ([row for row in rows(bd) if row['eligible'] == 'True' and
                                         row['publisher_split'] == 'test'], 'pixel_sha256', 'publisher_split'),
    }
    references = {}
    for name, (table, pixel_field, split_field) in sources.items():
        index = defaultdict(set)
        for row in table:
            identity = (row['relative_path'], row[split_field])
            index['bytes', row['file_sha256']].add(identity)
            index['pixels', row[pixel_field]].add(identity)
        references[name] = index
    counts = Counter()
    metadata = Counter()
    comments = Counter()
    formats = Counter()
    exact = {name: [] for name in sources}
    within_bytes, within_pixels = defaultdict(list), defaultdict(list)
    with ZipFile(archive) as zip_file:
        members = [name for name in zip_file.namelist() if not name.endswith('/')]
        other = []
        for member in members:
            path = PurePosixPath(member)
            if path.suffix.lower() != '.jpg':
                other.append(member)
                if path.suffix.lower() == '.pdf':
                    (OUT / 'jamil_certificate_inspection.pdf').write_bytes(zip_file.read(member))
                continue
            counts[path.parent.name] += 1
            assert re.fullmatch(r'\d+\.jpg', path.name), member
            content = zip_file.read(member)
            file_hash = hashlib.sha256(content).hexdigest()
            with Image.open(BytesIO(content)) as image:
                formats[image.format] += 1
                for field in ('exif', 'xmp', 'comment'):
                    if image.info.get(field):
                        metadata[field] += 1
                if image.info.get('comment'):
                    comments[image.info['comment']] += 1
                gray = image.convert('L')
                pixel_hash = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
            within_bytes[file_hash].append(member)
            within_pixels[pixel_hash].append(member)
            for source, index in references.items():
                byte_hits, pixel_hits = index['bytes', file_hash], index['pixels', pixel_hash]
                if byte_hits or pixel_hits:
                    exact[source].append({'member': member, 'byte_hits': sorted(byte_hits),
                                          'decoded_grayscale_hits': sorted(pixel_hits)})
    result = {'archive_sha256': expected, 'class_image_counts': dict(counts), 'formats': dict(formats),
              'metadata_fields_present': dict(metadata), 'unique_jpeg_comments': len(comments),
              'non_image_members': other,
              'reference_image_counts': {name: len(source[0]) for name, source in sources.items()},
              'overlap_counts': {name: len(matches) for name, matches in exact.items()}, 'exact_matches': exact,
              'within_exact_byte_groups': [group for group in within_bytes.values() if len(group) > 1],
              'within_exact_pixel_groups': [group for group in within_pixels.values() if len(group) > 1]}
    (OUT / 'jamil-v3-archive-audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print({key: result[key] for key in ('class_image_counts', 'formats', 'metadata_fields_present',
                                        'reference_image_counts', 'overlap_counts')})


if __name__ == '__main__':
    main()
