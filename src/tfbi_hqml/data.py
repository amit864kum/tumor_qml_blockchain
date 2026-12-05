"""Validate an approved BRISC manifest and load aligned MRI/mask tensors."""

import csv
import hashlib
import io
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


CLASS_IDS = {"glioma": 0, "meningioma": 1, "pituitary": 2, "no_tumor": 3}
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
SLICE_INPUT_SIZES = (224, 384)
SPLITS = ("train", "validation", "test")
IDENTITY_FIELDS = (
    "leakage_group_id",
    "duplicate_group_id",
    "source_patient_id",
    "file_sha256",
    "decoded_pixel_sha256",
)
REQUIRED_FIELDS = {
    *IDENTITY_FIELDS, "sample_id", "relative_path", "class_label", "final_split",
    "audit_review_status", "reviewer", "review_date", "dataset_version",
    "verified_mask_path", "mask_supervision_eligible", "cross_task_mask_linkage_status",
}


def _read_manifest(path: Path) -> tuple[list[dict[str, str]], str]:
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    sidecar = path.with_suffix(path.suffix + ".sha256")
    checksums = sidecar.read_text(encoding="utf-8-sig").split()
    if not checksums or checksums[0].lower() != digest:
        raise ValueError("Manifest SHA-256 does not match the frozen checksum")

    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")

    rows = []
    sample_ids = set()
    image_paths = set()
    group_splits = {}
    classes_by_split = {split: set() for split in SPLITS}
    for number, row in enumerate(reader, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV row {number}")
        row = {key: value.strip() for key, value in row.items()}
        split, label = row["final_split"], row["class_label"]
        if split not in SPLITS or label not in CLASS_IDS:
            raise ValueError(f"Unknown split or class at row {number}")
        if row["audit_review_status"].upper() != "APPROVED" or not (
            row["reviewer"] and row["review_date"] and row["dataset_version"]
        ):
            raise ValueError(f"Missing audit approval or release metadata at row {number}")
        sample_id = row["sample_id"]
        image_path = row["relative_path"].replace("\\", "/")
        if not sample_id or sample_id in sample_ids or image_path in image_paths:
            raise ValueError(f"Missing or duplicate sample identity at row {number}")
        sample_ids.add(sample_id)
        image_paths.add(image_path)
        for field in IDENTITY_FIELDS:
            value = row[field]
            if field == "source_patient_id" and not value:
                continue
            if not value:
                raise ValueError(f"Missing {field} at row {number}")
            if field.endswith("_sha256"):
                value = value.lower()
                if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                    raise ValueError(f"Invalid {field} at row {number}")
            if group_splits.setdefault((field, value), split) != split:
                raise ValueError(f"Cross-split leakage through {field} at row {number}")

        mask_flag = row["mask_supervision_eligible"].lower()
        if mask_flag not in {"true", "false"}:
            raise ValueError(f"Invalid mask eligibility at row {number}")
        if mask_flag == "true" and (
            label == "no_tumor"
            or row["cross_task_mask_linkage_status"] != "VERIFIED_SAME_SCAN"
            or not row["verified_mask_path"]
        ):
            raise ValueError(f"Unverified or ineligible tumor mask at row {number}")
        if mask_flag == "false" and row["verified_mask_path"]:
            raise ValueError(f"Ineligible row supplies a verified mask path at row {number}")
        classes_by_split[split].add(label)
        rows.append(row)

    if not rows:
        raise ValueError("The manifest is a header-only template")
    if len({row["dataset_version"] for row in rows}) != 1:
        raise ValueError("The manifest mixes dataset releases")
    for split, labels in classes_by_split.items():
        if labels != CLASS_IDS.keys():
            raise ValueError(f"Missing class coverage in {split}")
    return rows, digest


def _data_path(root: Path, relative: str) -> Path:
    path = Path(relative.replace("\\", "/"))
    if path == Path(".") or path.is_absolute() or PureWindowsPath(relative).drive:
        raise ValueError(f"Expected a path relative to the BRISC root: {relative!r}")
    resolved = (root / path).resolve()
    if ".." in path.parts or not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes the BRISC root: {relative!r}")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def prepare_slice(source, *, input_size: int = 224):
    """Apply the study's grayscale, letterbox, and normalization steps."""
    if type(input_size) is not int or input_size not in SLICE_INPUT_SIZES:
        raise ValueError(f"Input size must be one of {SLICE_INPUT_SIZES}")
    image = source.convert("L")
    scale = input_size / max(image.size)
    size = tuple(max(1, round(dimension * scale)) for dimension in image.size)
    offset = tuple((input_size - dimension) // 2 for dimension in size)
    canvas = Image.new("L", (input_size, input_size))
    canvas.paste(image.resize(size, Image.Resampling.BILINEAR), offset)
    intensity = torch.from_numpy(np.array(canvas)).float().div_(255).repeat(3, 1, 1)
    return (intensity - IMAGE_MEAN) / IMAGE_STD, offset, size


class BRISCDataset(Dataset):
    """Deterministic base preprocessing for one frozen partition."""

    def __init__(
        self,
        manifest: Path,
        data_root: Path,
        split: str,
        *,
        verify_hashes: bool = True,
        unlock_final_test: bool = False,
        load_masks: bool = True,
        expected_manifest_sha256: str | None = None,
        input_size: int = 224,
    ):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split!r}")
        if split == "test" and not unlock_final_test:
            raise ValueError("The final test split is locked")
        rows, self.manifest_sha256 = _read_manifest(Path(manifest))
        if expected_manifest_sha256 is not None and self.manifest_sha256 != expected_manifest_sha256:
            raise ValueError("Manifest does not match the authorized digest")
        root = Path(data_root).resolve()
        self.records = []
        self.verify_hashes = verify_hashes
        self.input_size = input_size
        for row in rows:
            if row["final_split"] == split:
                image = _data_path(root, row["relative_path"])
                mask_path = row["verified_mask_path"]
                mask = _data_path(root, mask_path) if load_masks and mask_path else None
                self.records.append((row, image, mask))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        row, image_path, mask_path = self.records[index]
        content = image_path.read_bytes()
        if self.verify_hashes and hashlib.sha256(content).hexdigest() != row["file_sha256"].lower():
            raise ValueError(f"Image SHA-256 differs from the manifest: {image_path}")
        with Image.open(io.BytesIO(content)) as source:
            image_size = source.size
            image, offset, size = prepare_slice(source, input_size=self.input_size)

        # The placeholder supports default DataLoader collation. Consumers must
        # gate mask-dependent operations on mask_available.
        mask = torch.zeros((1, self.input_size, self.input_size), dtype=torch.bool)
        if mask_path is not None:
            with Image.open(mask_path) as source:
                if source.size != image_size:
                    raise ValueError(f"Verified mask dimensions differ from image: {mask_path}")
                grayscale = source.convert("L")
                pixels = np.array(grayscale)
            # BRISC masks can encode foreground as either 1 or 255.
            binary = pixels > (0 if pixels.max() <= 1 else 127)
            target = Image.new("1", (self.input_size, self.input_size))
            target.paste(Image.fromarray(binary).resize(size, Image.Resampling.NEAREST), offset)
            mask = torch.from_numpy(np.array(target)).unsqueeze(0)
            if not mask.any():
                raise ValueError(f"Verified tumor mask is empty after input resizing: {mask_path}")
        return {
            "image": image,
            "content_box": torch.tensor((*offset, *size)),
            "label": CLASS_IDS[row["class_label"]],
            "mask": mask,
            "mask_available": mask_path is not None,
            "sample_id": row["sample_id"],
            "leakage_group_id": row["leakage_group_id"],
        }
