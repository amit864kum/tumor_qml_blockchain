"""Post-study validation attention alignment and matched deletion diagnostics."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import BRISCDataset, _data_path
from .research_io import digest, load_selected_model, read_csv, write_csv, write_json


def binary_mask(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"))
    return pixels > (0 if pixels.max() <= 1 else 127)


def prepare_links(manifest, root, candidates, output):
    """Exact-byte source pairs only; withhold conflicting masks without adjudication."""
    if output.exists():
        raise FileExistsError(output)
    links = defaultdict(list)
    for row in read_csv(candidates):
        links[row["shared_image_sha256"]].append(row)
    rows = []
    for row in read_csv(manifest):
        if row["final_split"] != "validation" or row["class_label"] == "no_tumor":
            continue
        matches = links[row["file_sha256"]]
        masks, issue = [], "NO_EXACT_MASK_LINK"
        for match in matches:
            image_path = _data_path(root.resolve(), match["segmentation_image_relative_path"])
            mask_path = _data_path(root.resolve(), match["mask_relative_path"])
            if digest(image_path) != row["file_sha256"] or digest(mask_path) != match["mask_sha256"]:
                raise ValueError("Exact-link source hash changed")
            binary = binary_mask(mask_path)
            with Image.open(image_path) as image:
                expected_shape = (image.height, image.width)
            if binary.shape != expected_shape or not binary.any() or binary.mean() >= .8:
                issue = "INVALID_MASK_GEOMETRY_OR_FOREGROUND"
                masks = []
                break
            masks.append((match["mask_relative_path"], binary))
        accepted = bool(masks) and all(np.array_equal(masks[0][1], mask) for _, mask in masks)
        if masks and not accepted:
            issue = "CONFLICTING_BINARY_ANNOTATIONS"
        rows.append({"sample_id": row["sample_id"], "class_label": row["class_label"],
                     "image_sha256": row["file_sha256"], "eligible": accepted,
                     "mask_path": masks[0][0] if accepted else "",
                     "mask_sha256": digest(root / masks[0][0]) if accepted else "",
                     "decision": "EXACT_LINK_TECHNICAL_CHECKS_PASSED" if accepted else issue})
    output.mkdir(parents=True)
    write_csv(output / "validation_mask_links.csv", rows)
    write_json(output / "mask_review.json", {
        "manifest_sha256": digest(manifest), "candidate_table_sha256": digest(candidates),
        "links_sha256": digest(output / "validation_mask_links.csv"),
        "validation_tumor_images": len(rows), "technically_eligible": sum(r["eligible"] for r in rows),
        "clinical_adjudication_performed": False, "patient_identity_verified": False,
        "analysis_status": "POST_STUDY_EXPLORATORY_VALIDATION_ONLY",
        "attention_threshold": .5, "deletion_content_fraction": .20,
        "deletion_replacement": "Per-image mean grayscale within content rectangle",
        "rules": "Exact segmentation-image bytes, recorded mask hash, nonempty aligned binary masks; all linked binary annotations must agree. No training manifests changed.",
    })


def alignment_metrics(attention, target, content):
    """Attention is a gate, so overlap is descriptive rather than a segmentation claim."""
    hard = (attention >= .5) & content
    target = target & content
    intersection = (hard & target).sum().item()
    union = (hard | target).sum().item()
    peak = attention.masked_fill(~content, -1).flatten().argmax().item()
    return {
        "dice_at_0_5": 2 * intersection / max(1, hard.sum().item() + target.sum().item()),
        "iou_at_0_5": intersection / max(1, union),
        "pointing_hit": bool(target.flatten()[peak]),
        "attention_mass_in_mask": float((attention * target).sum() / (attention * content).sum().clamp_min(1e-12)),
        "mask_content_area_fraction": float(target.sum() / content.sum()),
    }


def deletion_views(images, attention, content, fraction=.2):
    top, bottom = images.clone(), images.clone()
    mean = images.new_tensor([.485, .456, .406]).view(3, 1)
    std = images.new_tensor([.229, .224, .225]).view(3, 1)
    for i in range(len(images)):
        indices = content[i].flatten().nonzero().flatten()
        count = max(1, int(len(indices) * fraction))
        order = attention[i].flatten()[indices].argsort(stable=True)
        raw_gray = images[i, 0].flatten()[indices] * .229 + .485
        replacement = (raw_gray.mean() - mean) / std
        top[i].view(3, -1)[:, indices[order[-count:]]] = replacement
        bottom[i].view(3, -1)[:, indices[order[:count]]] = replacement
    return top, bottom


def evaluate_attention(checkpoint, selection, manifest, data_root, links_dir, output):
    if output.exists():
        raise FileExistsError(output)
    review = json.loads((links_dir / "mask_review.json").read_text())
    links_path = links_dir / "validation_mask_links.csv"
    if digest(links_path) != review["links_sha256"] or digest(manifest) != review["manifest_sha256"]:
        raise ValueError("Validation mask review changed")
    links = {r["sample_id"]: r for r in read_csv(links_path) if r["eligible"] == "True"}
    dataset = BRISCDataset(manifest, data_root, "validation", load_masks=False)
    records = []
    for row, image, _ in dataset.records:
        if row["sample_id"] in links:
            link = links[row["sample_id"]]
            mask = _data_path(data_root.resolve(), link["mask_path"])
            if digest(mask) != link["mask_sha256"]:
                raise ValueError("Held-out mask changed")
            records.append((row, image, mask))
    dataset.records = records
    if not records:
        raise ValueError("No technically eligible validation masks")
    model, run_id = load_selected_model(checkpoint, selection, manifest)
    rows = []
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=4):
            images, masks = batch["image"], batch["mask"]
            logits, grid, _ = model.forward_with_attention(images)
            attention = F.interpolate(grid.sigmoid(), (224, 224), mode="bilinear", align_corners=False)[:, 0]
            content = torch.zeros_like(attention, dtype=torch.bool)
            for i, (x,y,w,h) in enumerate(batch["content_box"].tolist()):
                content[i, y:y+h, x:x+w] = True
            top, bottom = deletion_views(images, attention, content)
            label = batch["label"].view(-1,1)
            original = logits.softmax(1).gather(1,label).flatten()
            top_score = model(top).softmax(1).gather(1,label).flatten()
            bottom_score = model(bottom).softmax(1).gather(1,label).flatten()
            grid_masks = F.interpolate(masks.float(), grid.shape[-2:], mode="nearest").bool()
            for i, sample in enumerate(batch["sample_id"]):
                rows.append({"sample_id": sample, "group_id": batch["leakage_group_id"][i],
                    "class_id": int(batch["label"][i]), **alignment_metrics(attention[i], masks[i,0], content[i]),
                    "mask_survives_7x7": bool(grid_masks[i].any()),
                    "top_attention_deletion_probability_drop": float(original[i]-top_score[i]),
                    "bottom_attention_deletion_probability_drop": float(original[i]-bottom_score[i]),
                    "top_minus_bottom_drop": float(bottom_score[i]-top_score[i])})
    output.mkdir(parents=True)
    write_csv(output / "per_image.csv", rows)
    keys = [k for k in rows[0] if k not in {"sample_id", "group_id", "class_id"}]
    write_json(output / "summary.json", {"run_id": run_id, "n": len(rows),
        "checkpoint_sha256": digest(checkpoint), "mask_review_sha256": digest(links_dir / "mask_review.json"),
        "per_image_sha256": digest(output / "per_image.csv"),
        "means": {k: float(np.mean([r[k] for r in rows])) for k in keys},
        "scope": "Exploratory image-level validation diagnostics; publisher masks technically screened, clinically unadjudicated. Mean-fill deletion is an artificial intervention and does not establish causal explanation fidelity."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("manifest", "root", "candidates", "output"):
        prep.add_argument("--" + name, type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    for name in ("checkpoint", "selection", "manifest", "data-root", "links-dir", "output"):
        evaluate.add_argument("--" + name, type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    (prepare_links if command == "prepare" else evaluate_attention)(**args)


if __name__ == "__main__":
    main()
