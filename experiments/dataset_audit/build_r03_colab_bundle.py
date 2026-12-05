"""Stage only the hash-verified, screened R03 development inputs for Colab."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "data/splits/brisc_grouped_v3_e02_masks.csv"
MEMBERSHIP = "output/spatial_pooling_exploratory_20261201/membership.csv"
RAW = PurePosixPath("data/raw/brisc2025/brisc2025")
FILES = (
    MANIFEST, MANIFEST + ".sha256", MEMBERSHIP,
    "output/mri_resolution_pilot_r01_20261202/native_dimensions.csv",
    "output/mri_final_working/src/tfbi_hqml/data.py", "research_release/final_v1/release.json",
    "experiments/dataset_audit/audit_resolution_pilot.py", "experiments/dataset_audit/overlap_screen.py",
    "experiments/dataset_audit/resolution_pilot_preflight.py",
    "experiments/dataset_audit/run_resolution_pilot.py", "experiments/dataset_audit/run_resolution_colab.py",
    "src/tfbi_hqml/__init__.py", "src/tfbi_hqml/data.py", "src/tfbi_hqml/losses.py",
    "src/tfbi_hqml/models.py", "src/tfbi_hqml/train.py",
    "docs/mri_resolution_pilot_protocol.md", "docs/r03_colab_instructions.md",
)
MANIFEST_SHA256 = "cee6b644749a0431a79fdfb29cb92bc76d885906307dc33df3d14df5b482e4af"
MEMBERSHIP_SHA256 = "1e9615b6c21b725b7fd40185170d877aee3481f3e7009e49e1385d581dadeff5"


def read_csv(name, expected_sha):
    data = (ROOT / name).read_bytes()
    if sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"Recorded input changed: {name}")
    return list(csv.DictReader(data.decode("utf-8-sig").splitlines()))


def build(output):
    manifest = {row["sample_id"]: row for row in read_csv(MANIFEST, MANIFEST_SHA256)}
    membership = read_csv(MEMBERSHIP, MEMBERSHIP_SHA256)
    if Counter(row["split"] for row in membership) != {"train": 1683, "validation": 362}:
        raise ValueError("Unexpected screened membership counts")
    if len({row["sample_id"] for row in membership}) != len(membership):
        raise ValueError("Duplicate screened sample IDs")
    with ZipFile(output, "x", ZIP_DEFLATED, compresslevel=1) as archive:
        for name in FILES:
            archive.write(ROOT / name, name)
        for member in membership:
            row = manifest[member["sample_id"]]
            if (row["final_split"], row["class_label"]) != (member["split"], member["label"]):
                raise ValueError("Screened member does not match the frozen manifest")
            name = RAW / row["relative_path"]
            path = (ROOT / name).resolve()
            if not path.is_relative_to((ROOT / RAW).resolve()):
                raise ValueError(f"Unsafe source path: {name}")
            data = path.read_bytes()
            if sha256(data).hexdigest() != row["file_sha256"]:
                raise ValueError(f"MRI image bytes differ from the manifest: {name}")
            archive.writestr(name.as_posix(), data)
    print(f"Packaged {len(membership)} screened BRISC slices in {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
