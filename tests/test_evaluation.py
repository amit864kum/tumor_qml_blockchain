"""Synthetic authorization, stress, and pairing checks."""

from argparse import Namespace
import hashlib
import json

import pytest
import torch

from tfbi_hqml.evaluate import StressTransform, evaluate
from tfbi_hqml.robustness import compare
from tfbi_hqml.train import AUGMENTATION_CONTROL, write_predictions


def test_test_authorization_checks_checkpoint_before_accessing_images(tmp_path):
    cfg, manifest, checkpoint, auth = [
        tmp_path / name for name in ("config.yaml", "manifest.csv", "best.pt", "auth.json")
    ]
    cfg.write_text("training: {}")
    manifest.write_text("synthetic manifest content")
    identity = {
        "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    torch.save({**identity, "backbone": "resnet50", "variant": "M7", "seed": 17}, checkpoint)
    record = {
        **identity, "preselected_run_ids": ["resnet50_M7_seed17"],
        "checkpoint_sha256_by_run": {"resnet50_M7_seed17": "wrong"},
        "locked_before_test": True, "reviewer": "Synthetic fixture",
        "signed_utc": "2025-01-01T00:00:00+00:00", "stress_settings": [],
    }
    auth.write_text(json.dumps(record))
    args = Namespace(
        config=cfg, manifest=manifest, checkpoint=checkpoint, test_authorization=auth,
        split="test", unlock_final_test=True, out_dir=tmp_path / "output", stress="clean",
    )
    with pytest.raises(ValueError, match="authorization does not match"):
        evaluate(args)
    record["checkpoint_sha256_by_run"]["resnet50_M7_seed17"] = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()
    auth.write_text(json.dumps(record))
    args.stress = "noise-0.01"
    with pytest.raises(ValueError, match="not frozen"):
        evaluate(args)
    assert not args.out_dir.exists()


def test_stress_is_sample_seeded_and_preserves_padding():
    image = torch.zeros(1, 3, 8, 8)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    image[:, :, 2:6, :] = 0.5
    normalized = (image - mean) / std
    batch = {"image": normalized, "sample_id": ["sample"], "content_box": torch.tensor([[0, 2, 8, 4]])}
    result = StressTransform("noise-0.01")(batch)
    assert torch.equal(result, StressTransform("noise-0.01")(batch))
    assert torch.equal(result[:, :, :2], normalized[:, :, :2])
    assert torch.equal(result[:, :, 6:], normalized[:, :, 6:])
    assert not torch.equal(result[:, :, 2:6], normalized[:, :, 2:6])
    restored = result * std + mean
    assert torch.allclose(restored[:, :1].expand_as(restored), restored, atol=1e-7)


def test_robustness_joins_by_id_and_detects_group_mismatch(tmp_path):
    paths = []
    for index, (variant, stress) in enumerate((
        ("M8", "clean"), ("M8", "noise-0.01"),
        (AUGMENTATION_CONTROL, "clean"), (AUGMENTATION_CONTROL, "noise-0.01"),
    )):
        path = tmp_path / str(index)
        path.mkdir()
        rows = []
        for label in (range(4) if index == 0 else reversed(range(4))):
            pred = (label + 1) % 4 if index == 3 else label
            rows.append({
                "sample_id": str(label), "group_id": str(label // 2),
                "y_true": label, "y_pred": pred,
                **{f"p_{name}": int(pred == k)
                   for k, name in enumerate(("glioma", "meningioma", "pituitary", "no_tumor"))},
            })
        write_predictions(path / "predictions.csv", rows)
        meta = {
            "variant": variant, "stress": stress, "seed": 17, "split": "test",
            "config_sha256": "cfg", "manifest_sha256": "manifest", "authorization_sha256": "approved",
            "checkpoint_sha256": variant, "run_id": variant,
            "predictions_sha256": hashlib.sha256((path / "predictions.csv").read_bytes()).hexdigest(),
        }
        (path / "evaluation.json").write_text(json.dumps(meta))
        paths.append(path)
    result = compare(paths, iterations=200)
    assert result["control_drop_minus_m8_drop"] == 1
    assert result["n_leakage_groups"] == 2
    assert result == compare(paths, iterations=200)
    rows[0]["group_id"] = "wrong"
    write_predictions(paths[-1] / "predictions.csv", rows)
    meta["predictions_sha256"] = hashlib.sha256((paths[-1] / "predictions.csv").read_bytes()).hexdigest()
    (paths[-1] / "evaluation.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Group or reference label mismatch"):
        compare(paths, iterations=200)
