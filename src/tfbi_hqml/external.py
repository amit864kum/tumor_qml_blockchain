"""Conservative cross-source image screening and frozen-model external testing."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

from .data import CLASS_IDS, _data_path
from .research_io import digest, load_selected_model, read_csv, write_csv, write_json


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def image_fingerprint(path):
    content = path.read_bytes()
    with Image.open(path) as image:
        gray = image.convert("L")
        pixels = np.asarray(gray)
        pixel_hash = hashlib.sha256(str(gray.size).encode() + pixels.tobytes()).hexdigest()
        thumb = np.asarray(ImageOps.pad(gray, (128, 128), method=Image.Resampling.BILINEAR))
    hashes = []
    for k in range(4):
        rotated = np.rot90(thumb, k)
        for oriented in (rotated, np.fliplr(rotated)):
            small = np.asarray(Image.fromarray(oriented).resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
            frequencies = dctn(small, norm="ortho")[:8, :8]
            value = 0
            for bit in (frequencies > np.median(frequencies)).flat:
                value = (value << 1) | int(bit)
            hashes.append(value)
    return hashlib.sha256(content).hexdigest(), pixel_hash, hashes


def screen_fingerprints(external, reference, radius=6):
    """Quarantine every exact or perceptual candidate; no identity claim follows."""
    source_files = {r["file_sha256"] for r in reference}
    source_pixels = {r["pixel_sha256"] for r in reference}
    source_hashes = np.array([r["phashes"] for r in reference], dtype=np.uint64).reshape(-1)
    decisions = []
    conflicting = set()
    labels_by_identity = {}
    for row in external:
        for field in ("file_sha256", "pixel_sha256"):
            labels_by_identity.setdefault((field, row[field]), set()).add(row.get("class_label", ""))
    conflicting = {key for key, labels in labels_by_identity.items() if len(labels) > 1}
    seen_files, seen_pixels = set(), set()
    for row in external:
        reasons = []
        if any((field, row[field]) in conflicting for field in ("file_sha256", "pixel_sha256")):
            reasons.append("CONFLICTING_EXTERNAL_LABELS")
        if row["file_sha256"] in source_files or row["pixel_sha256"] in source_pixels:
            reasons.append("EXACT_CROSS_SOURCE_OVERLAP")
        distance = int(np.bitwise_count(source_hashes ^ np.uint64(row["phashes"][0])).min())
        if distance <= radius:
            reasons.append("CROSS_SOURCE_PERCEPTUAL_CANDIDATE")
        if row["file_sha256"] in seen_files or row["pixel_sha256"] in seen_pixels:
            reasons.append("WITHIN_EXTERNAL_EXACT_DUPLICATE")
        seen_files.add(row["file_sha256"])
        seen_pixels.add(row["pixel_sha256"])
        decisions.append({**{k: v for k, v in row.items() if k != "phashes"},
                          "nearest_primary_phash_distance": distance,
                          "eligible": not reasons, "quarantine_reasons": ";".join(reasons)})
    return decisions


def audit(primary_root, external_root, output, publisher_split="test"):
    output.mkdir(parents=True, exist_ok=False)
    metadata = external_root / "publisher_metadata.json"
    if not metadata.is_file():
        raise ValueError("Publisher release metadata is required")
    primary = []
    for path in sorted((primary_root / "classification_task").rglob("*")):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            file_hash, pixel_hash, hashes = image_fingerprint(path)
            primary.append(dict(file_sha256=file_hash, pixel_sha256=pixel_hash, phashes=hashes))
    if not primary:
        raise ValueError("No primary images found")
    external = []
    for path in sorted(external_root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or path.parent.name not in CLASS_IDS:
            continue
        if path.parent.parent.name not in {"train", "val", "test"}:
            raise ValueError("Unrecognized external publisher split")
        file_hash, pixel_hash, hashes = image_fingerprint(path)
        external.append(dict(sample_id="BD_" + hashlib.sha256(path.relative_to(external_root).as_posix().encode()).hexdigest()[:20],
                             relative_path=path.relative_to(external_root).as_posix(),
                             class_label=path.parent.name, publisher_split=path.parent.parent.name,
                             file_sha256=file_hash, pixel_sha256=pixel_hash, phashes=hashes))
    if not external:
        raise ValueError("No external class images found")
    # Full-source screening precedes retaining the prespecified publisher test split.
    decisions = screen_fingerprints(external, primary)
    write_csv(output / "audit.csv", decisions)
    retained = [r for r in decisions if r["eligible"] and r["publisher_split"] == publisher_split]
    if {r["class_label"] for r in retained} != set(CLASS_IDS):
        raise ValueError("Screened external test lacks four-class coverage")
    write_csv(output / "external_test.csv", retained)
    write_json(output / "audit.json", {
        "status": "IMAGE_SCREENING_COMPLETE_PATIENT_INDEPENDENCE_UNVERIFIED",
        "dataset": "BDNeuro-MRI", "version": 9, "doi": "10.17632/zwr4ntf94j.9",
        "publisher_metadata_sha256": digest(metadata),
        "external_archive_sha256": digest(external_root / "Brain_Tumor_MRI_Dataset_Final.zip"),
        "primary_images_screened": len(primary), "external_images_screened": len(external),
        "publisher_split_selected_before_model_evaluation": publisher_split,
        "test_images_retained": len(retained), "class_counts": dict(Counter(r["class_label"] for r in retained)),
        "quarantined_images_all_splits": sum(not r["eligible"] for r in decisions),
        "test_manifest_sha256": digest(output / "external_test.csv"),
        "audit_csv_sha256": digest(output / "audit.csv"),
        "perceptual_hamming_radius": 6, "primary_orientations_per_image": 8,
        "patient_independence_verified": False, "label_review": "Publisher classes mapped by folder; clinical labels unadjudicated",
        "limitations": "Conservative candidate exclusion cannot establish source or patient independence. No external training or tuning. Only publisher test images are evaluated.",
    })


def evaluate_external(checkpoint, selection, manifest, external_root, audit_dir, output):
    import torch
    from .train import validation_metrics

    audit_record = json.loads((audit_dir / "audit.json").read_text())
    test_csv = audit_dir / "external_test.csv"
    if (digest(test_csv) != audit_record["test_manifest_sha256"]
            or digest(audit_dir / "audit.csv") != audit_record["audit_csv_sha256"]):
        raise ValueError("External audit changed")
    if output.exists():
        raise FileExistsError(output)
    model, run_id = load_selected_model(checkpoint, selection, manifest)
    rows, probabilities, truth = [], [], []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    with torch.inference_mode():
        records = read_csv(test_csv)
        for start in range(0, len(records), 4):
            batch = records[start:start+4]
            tensors = []
            for row in batch:
                path = _data_path(external_root.resolve(), row["relative_path"])
                if digest(path) != row["file_sha256"]:
                    raise ValueError("External image changed")
                with Image.open(path) as source:
                    gray = source.convert("L")
                    scale = 224 / max(gray.size)
                    size = tuple(max(1, round(v * scale)) for v in gray.size)
                    canvas = Image.new("L", (224, 224))
                    canvas.paste(gray.resize(size, Image.Resampling.BILINEAR), tuple((224-v)//2 for v in size))
                    tensor = torch.from_numpy(np.asarray(canvas).copy()).float().div(255).repeat(3, 1, 1)
                    tensors.append((tensor-mean)/std)
            values = model(torch.stack(tensors)).softmax(1).double().numpy()
            for row, prob in zip(batch, values):
                label = CLASS_IDS[row["class_label"]]
                truth.append(label)
                probabilities.append(prob)
                rows.append({"sample_id": row["sample_id"], "y_true": label, "y_pred": int(prob.argmax()),
                             **{f"p_{k}": float(prob[v]) for k,v in CLASS_IDS.items()}})
    output.mkdir(parents=True)
    write_csv(output / "predictions.csv", rows)
    write_json(output / "metrics.json", validation_metrics(np.array(truth), np.array(probabilities)))
    write_json(output / "evaluation.json", {"run_id": run_id, "checkpoint_sha256": digest(checkpoint),
               "external_audit_sha256": digest(audit_dir / "audit.json"),
               "predictions_sha256": digest(output / "predictions.csv"),
               "scope": "Post-study external image-level transportability; patient independence unverified",
               "external_training_or_tuning": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit")
    for name in ("primary-root", "external-root", "output"):
        audit_parser.add_argument("--" + name, type=Path, required=True)
    evaluation = commands.add_parser("evaluate")
    for name in ("checkpoint", "selection", "manifest", "external-root", "audit-dir", "output"):
        evaluation.add_argument("--" + name, type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    (audit if command == "audit" else evaluate_external)(**args)


if __name__ == "__main__":
    main()
