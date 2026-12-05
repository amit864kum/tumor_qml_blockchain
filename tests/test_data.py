"""Synthetic checks for the frozen-manifest data loader."""

import csv
import hashlib
import random

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from tfbi_hqml.data import BRISCDataset, CLASS_IDS, IMAGE_MEAN, IMAGE_STD, REQUIRED_FIELDS, SPLITS, prepare_slice
from tfbi_hqml.train import augment


@pytest.fixture
def frozen_data(tmp_path):
    rows = []
    for split in SPLITS:
        for label, class_id in CLASS_IDS.items():
            sample = f"{split}_{label}"
            filename = f"{sample}.png"
            Image.new("L", (32, 16), 30 + len(rows)).save(tmp_path / filename)
            digest = hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest()
            row = dict.fromkeys(REQUIRED_FIELDS, "")
            row.update(
                sample_id=sample, relative_path=filename, class_label=label, final_split=split,
                audit_review_status="APPROVED", reviewer="synthetic", review_date="2026-11-09",
                dataset_version="synthetic", duplicate_group_id=sample, leakage_group_id=sample,
                file_sha256=digest, decoded_pixel_sha256=digest, mask_supervision_eligible="false",
            )
            if split == "train" and class_id == 0:
                mask = Image.new("L", (32, 16))
                mask.paste(1, (8, 4, 24, 12))
                mask.save(tmp_path / "mask.png")
                row.update(
                    verified_mask_path="mask.png", mask_supervision_eligible="true",
                    cross_task_mask_linkage_status="VERIFIED_SAME_SCAN",
                )
            rows.append(row)

    manifest = tmp_path / "frozen.csv"

    def freeze():
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(REQUIRED_FIELDS))
            writer.writeheader()
            writer.writerows(rows)
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        manifest.with_suffix(".csv.sha256").write_text(digest, encoding="utf-8")

    freeze()
    return manifest, rows, freeze


def test_loads_aligned_masks_and_batches_without_accessing_test_files(frozen_data):
    manifest, _, _ = frozen_data
    root = manifest.parent
    (root / "test_glioma.png").unlink()
    dataset = BRISCDataset(manifest, root, "train")
    batch = next(iter(DataLoader(dataset, batch_size=4)))
    assert batch["image"].shape == (4, 3, 224, 224)
    assert batch["image"].dtype == torch.float32
    assert batch["label"].tolist() == [0, 1, 2, 3]
    assert batch["mask_available"].tolist() == [True, False, False, False]
    expected = torch.zeros((224, 224), dtype=torch.bool)
    expected[84:140, 56:168] = True
    assert torch.equal(batch["mask"][0, 0], expected)


def test_experimental_384_preserves_geometry_normalization_and_mask_alignment(frozen_data):
    manifest, _, _ = frozen_data
    dataset = BRISCDataset(manifest, manifest.parent, "train", input_size=384)
    item = dataset[0]
    assert item["image"].shape == (3, 384, 384)
    assert item["content_box"].tolist() == [0, 96, 384, 192]
    intensity = torch.zeros((1, 384, 384))
    intensity[:, 96:288] = 30 / 255
    expected = (intensity - IMAGE_MEAN) / IMAGE_STD
    assert torch.equal(item["image"], expected)
    assert torch.equal(dataset[0]["image"], expected)
    mask = torch.zeros((1, 384, 384), dtype=torch.bool)
    mask[:, 144:240, 96:288] = True
    assert torch.equal(item["mask"], mask)
    assert dataset[1]["mask"].shape == mask.shape
    assert not dataset[1]["mask"].any()
    with pytest.raises(ValueError, match="Input size"):
        prepare_slice(Image.new("L", (32, 16)), input_size=320)
    with pytest.raises(ValueError, match="test split is locked"):
        BRISCDataset(manifest, manifest.parent, "test", input_size=384)


def test_refuses_test_access_and_manifest_tampering(frozen_data):
    manifest, _, _ = frozen_data
    with pytest.raises(ValueError, match="test split is locked"):
        BRISCDataset(manifest, manifest.parent, "test")
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Manifest SHA-256"):
        BRISCDataset(manifest, manifest.parent, "train")


def test_worker_override_preserves_epoch_order_augmentation_and_rng(frozen_data):
    manifest, _, _ = frozen_data
    dataset = BRISCDataset(manifest, manifest.parent, "train")
    settings = {
        "enabled": True, "rotation_degrees": 5, "translation_fraction": 0.03,
        "random_brightness_or_contrast_limit": 0.10,
        "gaussian_noise_sigma_on_01_scale_max": 0.01,
    }
    outcomes = []
    for workers in (2, 0):
        random.seed(29)
        torch.manual_seed(29)
        generator = torch.Generator().manual_seed(29)
        transforms = torch.Generator().manual_seed(29)
        loader = DataLoader(dataset, batch_size=2, shuffle=True,
                            num_workers=workers, generator=generator)
        batches = []
        for _ in range(2):
            for batch in loader:
                images, masks = augment(batch["image"], settings, batch["mask"],
                                        generator=transforms)
                batches.append((batch["sample_id"], images, masks, batch["label"]))
        outcomes.append((batches, generator.get_state(), transforms.get_state(),
                         random.getstate(), torch.get_rng_state()))
    left, right = outcomes
    for a, b in zip(left[0], right[0], strict=True):
        assert a[0] == b[0]
        assert all(torch.equal(x, y) for x, y in zip(a[1:], b[1:], strict=True))
    assert torch.equal(left[1], right[1])
    assert torch.equal(left[2], right[2])
    assert left[3] == right[3]
    assert torch.equal(left[4], right[4])


@pytest.mark.parametrize("backbone,variant", (
    ("resnet50", "M2"), ("resnet50", "M3"), ("resnet50", "M5"),
    ("efficientnet_b0", "M4"), ("mobilenet_v2", "M6"),
))
def test_new_arms_train_resume_and_evaluate(frozen_data, tmp_path, backbone, variant, monkeypatch):
    from argparse import Namespace
    import json
    from pathlib import Path
    import yaml
    from tfbi_hqml.train import train
    import tfbi_hqml.train as training
    from tfbi_hqml.evaluate import evaluate

    manifest, _, _ = frozen_data
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    config["training"].update(maximum_total_epochs=2, num_dataloader_workers_initial=0,
                              microbatch_size=1, gradient_accumulation_steps=2,
                              frozen_backbone_warmup_epochs_initial=1)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps({
        "approved": True, "reviewer": "Synthetic test",
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }))
    run = tmp_path / "run"
    args = Namespace(config=config_path, manifest=manifest, data_root=tmp_path, run_dir=run,
                     backbone=backbone, variant=variant, seed=17, epochs=2,
                     verify_hashes=True, no_pretrained=True, perturbation_review=review_path,
                     resume=False, save_last_epoch=True, dataloader_workers=0)
    original_save = training.save_checkpoint

    def interrupt_after_first_epoch(path, state):
        original_save(path, state)
        if path.name == "last_epoch.pt" and state["epoch"] == 1:
            raise InterruptedError("Synthetic interruption after epoch checkpoint")

    monkeypatch.setattr(training, "save_checkpoint", interrupt_after_first_epoch)
    with pytest.raises(InterruptedError, match="Synthetic interruption"):
        train(args)
    monkeypatch.setattr(training, "save_checkpoint", original_save)
    args.resume = True
    train(args)
    history = json.loads((run / "history.json").read_text())
    assert history["backbone"] == backbone and history["variant"] == variant
    assert history["weights"] is None
    assert len(history["epochs"]) == 2
    output = tmp_path / "evaluated"
    evaluate(Namespace(config=config_path, manifest=manifest, data_root=tmp_path,
                       checkpoint=run / "best.pt", out_dir=output, split="validation",
                       stress="clean", unlock_final_test=False, test_authorization=None))
    metadata = json.loads((output / "evaluation.json").read_text())
    assert metadata["run_id"] == f"{backbone}_{variant}_seed17"
    assert json.loads((output / "metrics.json").read_text())["n"] == 4


def test_rejects_patient_overlap_even_with_distinct_group_ids(frozen_data):
    manifest, rows, freeze = frozen_data
    rows[0]["source_patient_id"] = rows[4]["source_patient_id"] = "source:123"
    freeze()
    with pytest.raises(ValueError, match="Cross-split leakage through source_patient_id"):
        BRISCDataset(manifest, manifest.parent, "train")


@pytest.mark.parametrize("variant", ("M7", "M8"))
def test_protected_variants_train_with_experimental_window_loss(frozen_data, tmp_path, variant, monkeypatch):
    from argparse import Namespace
    import json
    from pathlib import Path
    import yaml
    import tfbi_hqml.train as training

    manifest, _, _ = frozen_data
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    config["training"].update(microbatch_size=3, gradient_accumulation_steps=2)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps({
        "approved": True, "reviewer": "Synthetic test",
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }))
    (tmp_path / "test_glioma.png").unlink()
    monkeypatch.setattr(training, "__file__", str(tmp_path / "src/tfbi_hqml/train.py"))
    run = tmp_path / "experiments/future_runs" / variant
    training.train(Namespace(
        config=config_path, manifest=manifest, data_root=tmp_path, run_dir=run,
        backbone="resnet50", variant=variant, seed=53, epochs=1, verify_hashes=True,
        no_pretrained=True, perturbation_review=review_path, dataloader_workers=0,
        experimental_window_loss=True,
    ))

    history = json.loads((run / "history.json").read_text())
    assert history["loss_aggregation"] == "eligible_image_window_v1"
    assert history["variant"] == variant
    assert len(history["epochs"]) == 1
    assert (run / "best.pt").is_file()
    assert json.loads((run / "best_validation_metrics.json").read_text())["n"] == 4
