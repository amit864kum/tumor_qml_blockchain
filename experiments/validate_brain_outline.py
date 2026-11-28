"""Compare the slice-area pipeline against reviewer-supplied brain masks."""

import argparse
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_slice_segmentation import MANIFEST, OUTPUT, audited_dataset
from tfbi_hqml.research_io import digest, read_csv, write_csv, write_json
from tfbi_hqml.segmentation import TumorSegmenter, area_percentage, slice_outlines
from tfbi_hqml import segmentation


MEDICINE_SOURCE = MANIFEST.parents[1] / "clinical_knowledge_base/medicine_reference.json"


def prepare_review(output, dataset):
    """Publish a packet with source images and blank reviewer fields."""
    if output.exists():
        raise FileExistsError(f"Preserve the existing review packet: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="brain-review-", dir=output.parent) as staging:
        packet = Path(staging) / "packet"
        (packet / "images").mkdir(parents=True)
        (packet / "masks").mkdir()
        rows = []
        for row, source, _ in dataset.records:
            sample_id = row["sample_id"]
            image_name = f"images/{sample_id}{source.suffix.lower()}"
            shutil.copyfile(source, packet / image_name)
            if digest(packet / image_name) != row["file_sha256"]:
                raise ValueError(f"Audit image changed: {sample_id}")
            rows.append({
                "sample_id": sample_id, "image_path": image_name, "image_sha256": row["file_sha256"],
                "plane": row["mri_plane"], "mask_path": f"masks/{sample_id}.png", "mask_sha256": "",
                "decision": "", "reviewer": "", "qualification": "", "review_notes": "",
            })
        reference_csv = packet / "brain_references.csv"
        write_csv(reference_csv, rows)
        medicine = json.loads(MEDICINE_SOURCE.read_text(encoding="utf-8"))["records"]
        write_csv(packet / "medicine_reference_review.csv", [{
            "record_id": entry["record_id"], "scope": entry["scope_or_subtype"],
            "claim": entry["clinical_claim"], "caveats": entry["source_stated_caveats"],
            "source_url": entry["source_url_or_doi"], "supporting_location": entry["supporting_location"],
            "decision": "", "reviewer": "", "qualification": "", "review_notes": "",
        } for entry in medicine])
        write_json(packet / "packet_manifest.json", {
            "status": "AWAITING_QUALIFIED_REVIEW",
            "study_manifest_sha256": dataset.manifest_sha256,
            "slices_by_plane": {plane: sum(row["plane"] == plane for row in rows)
                                for plane in sorted({row["plane"] for row in rows})},
            "brain_reference_csv_sha256_before_review": digest(reference_csv),
            "medicine_reference_sha256": digest(MEDICINE_SOURCE),
        })
        (packet / "README.md").write_text(
            "# Slice-area review packet\n\n"
            "Draw a brain-region mask on each source slice you can assess. Save a same-size binary PNG "
            "under the path in the worksheet. Mark the region counted in the denominator for this slice "
            "and use the same anatomical definition throughout the review. Document that definition "
            "and any ambiguous boundaries in the review notes. Leave unreviewed slices blank. "
            "Enter APPROVED, your name, and qualification for each reference you accept. "
            "The validation report records the actual mask hashes.\n\n"
            "Review the medicine claims and their linked evidence separately in the medicine worksheet. "
            "This worksheet records evidence review and does not grant authority to prescribe.\n",
            encoding="utf-8",
        )
        packet.rename(output)
    return len(rows)


def compare(references, checkpoint):
    dataset = audited_dataset("validation")
    indices = {row["sample_id"]: index for index, (row, _, _) in enumerate(dataset.records)}
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state["schema_version"] != 1 or state["manifest_sha256"] != dataset.manifest_sha256:
        raise ValueError("Segmenter and validation manifest differ")
    model = TumorSegmenter()
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    by_plane = defaultdict(list)
    seen = set()
    for reference in read_csv(references):
        identifier = reference["sample_id"]
        if identifier in seen or identifier not in indices:
            raise ValueError(f"Unknown or duplicate audited validation ID: {identifier}")
        seen.add(identifier)
        if reference["decision"] != "APPROVED":
            continue
        if not reference["reviewer"].strip() or not reference["qualification"].strip():
            raise ValueError(f"Brain outline requires qualified review: {identifier}")
        index = indices[identifier]
        row, image_path, _ = dataset.records[index]
        path = (references.parent / reference["mask_path"]).resolve()
        if not path.is_relative_to(references.parent.resolve()):
            raise ValueError(f"Mask path escapes review packet: {identifier}")
        mask_hash = digest(path)
        if ((reference.get("mask_sha256") and mask_hash != reference["mask_sha256"]) or
                row["file_sha256"] != reference["image_sha256"]):
            raise ValueError(f"Reviewed slice or brain mask identity differs: {identifier}")
        sample = dataset[index]
        x, y, width, height = sample["content_box"].tolist()
        _, tumor, brain = slice_outlines(model, sample["image"], (x, y), (width, height), extract_brain=True)
        with Image.open(image_path) as source, Image.open(path) as outline:
            values = np.asarray(outline.convert("L"))
            if (outline.size != source.size or not set(np.unique(values)).issubset({0, 1, 255})
                    or not np.any(values) or np.all(values)):
                raise ValueError(f"Invalid native-resolution binary brain mask: {identifier}")
            target = np.asarray(outline.convert("L").resize((width, height), Image.Resampling.NEAREST)) > 0
        target_tumor = sample["mask"][0, y:y+height, x:x+width].numpy()
        expected = area_percentage(target_tumor, target)
        if expected is None:
            raise ValueError(f"The reference brain outline does not contain the reference tumor: {identifier}")
        actual = area_percentage(tumor, brain)
        by_plane[row["mri_plane"]].append({
            "sample_id": identifier,
            "mask_sha256": mask_hash,
            "brain_dice": 2 * int((brain & target).sum()) / int(brain.sum() + target.sum()),
            "tumor_dice": 2 * int((tumor & target_tumor).sum()) / int(tumor.sum() + target_tumor.sum()),
            "reference_percentage": expected,
            "estimated_percentage": actual,
            "absolute_error_percentage_points": None if actual is None else abs(expected - actual),
        })
    if not by_plane:
        raise ValueError("No approved brain reference masks supplied")
    return dict(by_plane)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--references", type=Path)
    inputs.add_argument("--prepare-review", type=Path, help="Export audited slices and blank review worksheets")
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "tumor_segmenter.pt")
    parser.add_argument("--output", type=Path, default=OUTPUT / "brain_validation.json")
    args = parser.parse_args()
    if args.prepare_review:
        count = prepare_review(args.prepare_review.resolve(), audited_dataset("validation"))
        print(f"Prepared review packet for {count} audited slices: {args.prepare_review}")
        return
    torch.set_num_threads(2)
    by_plane = compare(args.references, args.checkpoint)
    summary = {}
    for plane, cases in by_plane.items():
        errors = [case["absolute_error_percentage_points"] for case in cases
                  if case["absolute_error_percentage_points"] is not None]
        summary[plane] = {
            "cases": len(cases), "estimates": len(errors),
            "mean_brain_dice": float(np.mean([case["brain_dice"] for case in cases])),
            "mean_tumor_dice": float(np.mean([case["tumor_dice"] for case in cases])),
            "mean_absolute_area_error_percentage_points": float(np.mean(errors)) if errors else None,
        }
    write_json(args.output, {
        "status": "REQUIRES_QUALIFIED_REVIEW",
        "manifest_sha256": digest(MANIFEST),
        "checkpoint_sha256": digest(args.checkpoint),
        "method_sha256": digest(segmentation.__file__),
        "references_sha256": digest(args.references),
        "summary": summary, "cases": by_plane,
    })
    print(f"Validation recorded for {sum(map(len, by_plane.values()))} slices: {args.output}")


if __name__ == "__main__":
    main()
