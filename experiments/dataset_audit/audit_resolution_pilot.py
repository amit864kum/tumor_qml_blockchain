"""Verify the BRISC development membership and inventory source image sizes."""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, __version__ as pillow_version

from experiments.dataset_audit.overlap_screen import protected_development_groups


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/splits/brisc_grouped_v3_e02_masks.csv"
SELECTION = ROOT / "data/manifests/test_selection_record.json"
EXTERNAL = ROOT / "data/extensions/external_audit/audit.csv"
PRIOR = ROOT / "output/spatial_pooling_exploratory_20261201"
DATA_ROOT = ROOT / "data/raw/brisc2025/brisc2025"
PROTECTED_EXAMPLE = "train/meningioma/meningioma_train_00015.jpg"
DEVELOPMENT = ("train", "validation")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(output):
    sources = (MANIFEST, EXTERNAL, SELECTION, PRIOR / "membership.csv", PRIOR / "protocol.json")
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    prior_protocol = json.loads((PRIOR / "protocol.json").read_text(encoding="utf-8"))
    if digest(MANIFEST) != selection["manifest_sha256"]:
        raise ValueError("BRISC manifest differs from the frozen selection record")
    for source in (MANIFEST, EXTERNAL):
        name = source.relative_to(ROOT).as_posix()
        if hashes[name] != prior_protocol["verified_sources"][name]:
            raise ValueError(f"Audited source changed: {name}")

    manifest = read_csv(MANIFEST)
    candidates = [r for r in manifest if r["final_split"] in DEVELOPMENT]
    protected = [r for r in read_csv(EXTERNAL)
                 if r["publisher_split"] == "test" or r["relative_path"] == PROTECTED_EXAMPLE]
    if Counter(r["publisher_split"] for r in protected) != {"test": 889, "train": 1}:
        raise ValueError("Unexpected protected BDNeuro row counts")
    blocked = protected_development_groups(manifest, protected, DATA_ROOT)
    kept = [r for r in candidates if r["leakage_group_id"] not in blocked]
    current = Counter((r["final_split"], r["sample_id"], r["class_label"]) for r in kept)
    archived = Counter((r["split"], r["sample_id"], r["label"])
                       for r in read_csv(PRIOR / "membership.csv"))
    if current != archived or len(current) != len(kept):
        raise ValueError("Re-screened development rows differ from the archived membership")

    partitions = {name: [r for r in kept if r["final_split"] == name] for name in DEVELOPMENT}
    partitions["test"] = [r for r in manifest if r["final_split"] == "test"]
    for field in ("sample_id", "file_sha256", "decoded_pixel_sha256", "leakage_group_id",
                  "duplicate_group_id", "source_patient_id"):
        keys = [{r[field] for r in rows if r[field]} for rows in partitions.values()]
        if any(keys[i] & keys[j] for i in range(len(keys)) for j in range(i)):
            raise ValueError(f"Cross-partition collision in {field}")

    census = []
    data_root = DATA_ROOT.resolve()
    for row in candidates:
        path = (data_root / row["relative_path"]).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"Image escapes the dataset root: {path}")
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["file_sha256"]:
            raise ValueError(f"Image bytes differ from the manifest: {path}")
        if row["leakage_group_id"] in blocked:
            continue
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            image.load()
            image_format, mode = image.format, image.mode
        census.append(dict(split=row["final_split"], sample_id=row["sample_id"],
                           label=row["class_label"], plane=row["mri_plane"], width=width,
                           height=height, format=image_format, mode=mode))

    def grouped(rows, *fields):
        counts = Counter(tuple(r[field] for field in fields) for r in rows)
        return [dict(zip(fields, key), n=n) for key, n in sorted(counts.items())]

    excluded = [r for r in candidates if r["leakage_group_id"] in blocked]
    summary = dict(
        pillow_version=pillow_version,
        input_sha256=hashes,
        audit_script_sha256=digest(Path(__file__)),
        overlap_screen_sha256=digest(Path(__file__).with_name("overlap_screen.py")),
        candidate_file_hashes_verified=len(candidates),
        protected_brisc_rows=len(partitions["test"]),
        protected_bdneuro_rows=len(protected),
        patient_id_count={name: len({r["source_patient_id"] for r in rows if r["source_patient_id"]})
                          for name, rows in partitions.items()},
        retained=grouped(census, "split", "label"),
        dimensions=grouped(census, "split", "width", "height"),
        dimensions_by_class_plane=grouped(census, "split", "label", "plane", "width", "height"),
        format_mode=grouped(census, "format", "mode"),
        both_axes_at_least_384=grouped([r for r in census if min(r["width"], r["height"]) >= 384],
                                     "split", "label"),
        long_axis_at_least_384=grouped([r for r in census if max(r["width"], r["height"]) >= 384],
                                     "split", "label"),
        excluded=grouped(excluded, "final_split", "class_label"),
        excluded_development_ids=[r["sample_id"] for r in excluded],
    )
    output.mkdir(parents=True, exist_ok=False)
    with (output / "native_dimensions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(census[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(census)
    summary["native_dimensions_sha256"] = digest(output / "native_dimensions.csv")
    (output / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(candidates)} development files, retained {len(census)}, excluded {len(excluded)}")
    print(f"Saved audit to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for audit evidence")
    audit(parser.parse_args().output)
