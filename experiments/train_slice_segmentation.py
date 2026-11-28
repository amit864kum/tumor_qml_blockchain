"""Train and evaluate the slice segmenter on audited BRISC pairs."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from tfbi_hqml.data import BRISCDataset, _data_path
from tfbi_hqml.research_io import digest, read_csv, write_json
from tfbi_hqml.segmentation import SIZE, TumorSegmenter, segmentation_input


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/splits/brisc_grouped_v3_e02_masks.csv"
DATA = ROOT / "data/raw/brisc2025/brisc2025"
OUTPUT = ROOT / "data/slice_segmentation"


def audited_dataset(split):
    dataset = BRISCDataset(MANIFEST, DATA, split)
    if split == "validation":
        audit = ROOT / "data/extensions/attention"
        links_path = audit / "validation_mask_links.csv"
        review = json.loads((audit / "mask_review.json").read_text())
        if (review["manifest_sha256"] != dataset.manifest_sha256
                or review["links_sha256"] != digest(links_path)):
            raise ValueError("Validation mask audit differs from its recorded provenance")
        links = {row["sample_id"]: row for row in read_csv(links_path) if row["eligible"] == "True"}
        audited = []
        for row, image, _ in dataset.records:
            link = links.get(row["sample_id"])
            if link is None:
                continue
            mask = _data_path(DATA.resolve(), link["mask_path"])
            if row["file_sha256"] != link["image_sha256"] or digest(mask) != link["mask_sha256"]:
                raise ValueError(f"Validation mask link changed: {row['sample_id']}")
            audited.append((row, image, mask))
        if len(audited) != len(links) or len(links) != review["technically_eligible"]:
            raise ValueError("Validation mask membership differs from the audit")
        dataset.records = audited
    else:
        dataset.records = [record for record in dataset.records if record[2] is not None]
    return dataset


def load_pairs(split):
    dataset = audited_dataset(split)
    images, masks, boxes = [], [], []
    for sample in dataset:
        images.append((segmentation_input(sample["image"])[0].clamp(0, 1) * 255).round().byte())
        masks.append(sample["mask"])
        boxes.append(sample["content_box"])
    if not images:
        raise ValueError(f"No audited masks in split {split}")
    return TensorDataset(torch.stack(images), torch.stack(masks), torch.stack(boxes)), dataset.manifest_sha256


@torch.inference_mode()
def evaluate(model, loader):
    sums = dict(dice=0.0, iou=0.0, absolute_mask_area_error_pixels=0.0,
                absolute_content_area_error_percentage_points=0.0)
    count = 0
    empty = 0
    for images, masks, boxes in loader:
        logits = model(images.float() / 255)
        predictions = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False) > 0
        for predicted, target, (x, y, width, height) in zip(predictions, masks, boxes):
            predicted = predicted[:, y:y+height, x:x+width]
            target = target[:, y:y+height, x:x+width]
            intersection = int((predicted & target).sum())
            predicted_area = int(predicted.sum())
            target_area = int(target.sum())
            error = abs(predicted_area - target_area)
            sums["dice"] += 2 * intersection / (predicted_area + target_area)
            sums["iou"] += intersection / (predicted_area + target_area - intersection)
            sums["absolute_mask_area_error_pixels"] += error
            sums["absolute_content_area_error_percentage_points"] += 100 * error / int(width * height)
            empty += predicted_area == 0
            count += 1
    return {"samples": count, "empty_predictions": empty,
            **{name: value / count for name, value in sums.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(17)
    train, manifest_hash = load_pairs("train")
    validation, _ = load_pairs("validation")
    print(f"Audited pairs: {len(train)} training, {len(validation)} validation", flush=True)
    model = TumorSegmenter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(1, args.epochs + 1):
        loss_sum = 0.0
        for images, masks, _ in DataLoader(train, batch_size=8, shuffle=True):
            logits = model(images.float() / 255)
            target = F.adaptive_avg_pool2d(masks.float(), (SIZE, SIZE))
            scores = logits.sigmoid()
            dice = (2 * (scores * target).sum((1, 2, 3)) + 1) / (
                (scores + target).sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(images)
        print(f"Epoch {epoch}: training loss {loss_sum / len(train):.4f}", flush=True)
    metrics = evaluate(model.eval(), DataLoader(validation, batch_size=8))
    report = {
        "scope": "Positive audited slices, frozen validation split, 224-pixel content coordinates",
        "manifest_sha256": manifest_hash, "epochs": args.epochs, "train_samples": len(train),
        "validation": metrics,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "tumor_segmenter.pt"
    temporary = checkpoint.with_suffix(".tmp")
    torch.save({"schema_version": 1, "model_state_dict": model.state_dict(), **report}, temporary)
    temporary.replace(checkpoint)
    write_json(args.output / "validation.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
