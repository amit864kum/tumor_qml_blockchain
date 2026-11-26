"""Render training-only examples of the proposed mask-free test stressors."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import default_collate

from tfbi_hqml.data import BRISCDataset
from tfbi_hqml.evaluate import STRESS_SETTINGS, StressTransform


def main():
    dataset = BRISCDataset(
        Path("data/splits/brisc_grouped_v3_e02_masks.csv"),
        Path("data/raw/brisc2025/brisc2025"), "train",
    )
    selected = []
    for label in ("glioma", "meningioma", "pituitary", "no_tumor"):
        candidates = [i for i, (row, _, _) in enumerate(dataset.records)
                      if row["class_label"] == label]
        selected.extend(candidates[:2])
    batch = default_collate([dataset[i] for i in selected])
    settings = ("clean", *STRESS_SETTINGS)
    fig, axes = plt.subplots(len(selected), len(settings), figsize=(12, 18))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    clipping = {}
    for column, setting in enumerate(settings):
        transform = None if setting == "clean" else StressTransform(setting)
        images = batch["image"] if transform is None else transform(batch)
        for row, index in enumerate(selected):
            axes[row, column].imshow((images[row] * std + mean)[0].clamp(0, 1),
                                    cmap="gray", vmin=0, vmax=1)
            if batch["mask_available"][row]:
                axes[row, column].contour(batch["mask"][row, 0], levels=[0.5],
                                          colors=["cyan"], linewidths=0.5)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            if column == 0:
                axes[row, column].set_ylabel(dataset.records[index][0]["class_label"])
            if row == 0:
                axes[row, column].set_title(setting)
        if transform:
            clipping[setting] = transform.clipped_pixels / transform.content_pixels
    fig.suptitle("Training-only review of candidate test stressors", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output = Path("data/e03")
    output.mkdir(exist_ok=True)
    fig.savefig(output / "development_stress_review.png", dpi=130)
    plt.close(fig)
    (output / "development_stress_samples.json").write_text(json.dumps({
        "split": "train", "sample_ids": batch["sample_id"], "clipping_rates": clipping,
        "settings": list(settings), "manifest_sha256": dataset.manifest_sha256,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
