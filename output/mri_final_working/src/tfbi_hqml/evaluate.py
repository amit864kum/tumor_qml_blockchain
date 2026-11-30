"""Evaluate a frozen checkpoint on validation or an explicitly authorized test split."""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .data import BRISCDataset
from .models import BACKBONES, ResNetM1
from .train import AUGMENTATION_CONTROL, QUANTUM_VARIANTS, VARIANTS, validate, write_json, write_predictions


STRESS_SETTINGS = {
    "contrast-0.95": ("contrast", 0.95),
    "contrast-1.05": ("contrast", 1.05),
    "noise-0.005": ("noise", 0.005),
    "noise-0.01": ("noise", 0.01),
}


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def authorize(path, identity, run_id, checkpoint_digest, stress):
    content = path.read_bytes()
    record = json.loads(content)
    reviewer = record.get("reviewer")
    if (
        record.get("locked_before_test") is not True
        or not isinstance(reviewer, str) or not reviewer.strip()
        or run_id not in record.get("preselected_run_ids", [])
        or record.get("checkpoint_sha256_by_run", {}).get(run_id) != checkpoint_digest
        or any(record.get(key) != identity[key] for key in ("manifest_sha256", "config_sha256"))
    ):
        raise ValueError("Test authorization does not match this run, checkpoint, config, and manifest")
    try:
        signed = datetime.fromisoformat(record["signed_utc"])
        if signed.utcoffset() is None or signed > datetime.now(timezone.utc):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Test authorization needs a valid past signed_utc timestamp") from exc
    if stress != "clean" and stress not in record.get("stress_settings", []):
        raise ValueError("This stress setting is not frozen in the test authorization")
    return sha256(content)


class StressTransform:
    """Apply a sample-seeded perturbation to the content rectangle only."""

    def __init__(self, setting):
        self.setting = setting
        self.kind, self.strength = STRESS_SETTINGS[setting]
        self.clipped_pixels = 0
        self.content_pixels = 0

    def __call__(self, batch):
        images = batch["image"].clone()
        mean = images.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = images.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        for image, sample, (x, y, w, h) in zip(images, batch["sample_id"], batch["content_box"].tolist()):
            content = image[:, y:y+h, x:x+w]
            gray = (content[:1] * std[:1] + mean[:1]).clamp(0, 1)
            if self.kind == "contrast":
                center = gray.mean()
                changed = (gray - center) * self.strength + center
            else:
                seed_bytes = hashlib.sha256(f"{sample}\0{self.setting}".encode()).digest()[:8]
                generator = torch.Generator().manual_seed(int.from_bytes(seed_bytes, "big"))
                changed = gray + self.strength * torch.randn(gray.shape, generator=generator)
            self.clipped_pixels += int(((changed < 0) | (changed > 1)).sum())
            self.content_pixels += gray.numel()
            content.copy_((changed.clamp(0, 1) - mean) / std)
        return images


def evaluate(args):
    if args.split == "test" and not (args.unlock_final_test and args.test_authorization):
        raise ValueError("Final test requires --unlock-final-test and --test-authorization")
    if args.out_dir.exists():
        raise FileExistsError("Use a fresh output directory for each run and evaluation condition")
    config = args.config.read_bytes()
    cfg = yaml.safe_load(config)
    identity = {
        "config_sha256": sha256(config),
        "manifest_sha256": sha256(args.manifest.read_bytes()),
    }
    with args.checkpoint.open("rb") as stream:
        checkpoint_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True, map_location="cpu")
    if any(checkpoint.get(key) != value for key, value in identity.items()):
        raise ValueError("Checkpoint does not match the config and manifest")
    variant = checkpoint.get("variant")
    seed = checkpoint.get("seed")
    backbone = checkpoint.get("backbone")
    model_spec = checkpoint.get("model_spec")
    if backbone not in BACKBONES or variant not in VARIANTS or type(seed) is not int:
        raise ValueError("Unsupported checkpoint identity")
    run_id = f"{backbone}_{variant}_seed{seed}"
    if model_spec is not None:
        from .extended_models import ModelSpec
        spec = ModelSpec(**model_spec)
        expected_id = f"{spec.tag}_{variant}_seed{seed}"
        if (checkpoint.get("extension_schema") != 1 or spec.backbone != backbone
                or checkpoint.get("run_id") != expected_id
                or (spec.head == "quantum") != (variant in QUANTUM_VARIANTS)
                or (spec.head == "global_linear" and variant != "M1")):
            raise ValueError("Invalid supplementary checkpoint identity")
        run_id = expected_id
    if variant == AUGMENTATION_CONTROL:
        run_id = f"{backbone}_M8_aug_ce_only_seed{seed}"
    authorization_digest = None
    if args.split == "test":
        authorization_digest = authorize(
            args.test_authorization, identity, run_id, checkpoint_digest, args.stress,
        )

    dataset = BRISCDataset(
        args.manifest, args.data_root, args.split, unlock_final_test=args.unlock_final_test,
        load_masks=False, expected_manifest_sha256=identity["manifest_sha256"],
    )
    loader = DataLoader(dataset, batch_size=cfg["training"]["microbatch_size"])
    if model_spec is not None:
        from .extended_models import build_model
        model = build_model(model_spec, pretrained=False)
    else:
        model = ResNetM1(pretrained=False, quantum=variant in QUANTUM_VARIANTS, backbone=backbone)
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = None if args.stress == "clean" else StressTransform(args.stress)
    started = time.perf_counter()
    metrics, predictions = validate(model.to(device), loader, device, transform=transform,
                                     include_logits=getattr(args, "export_logits", False))
    evaluation_seconds = time.perf_counter() - started

    args.out_dir.mkdir(parents=True, exist_ok=False)
    output = args.out_dir / "predictions.csv"
    write_predictions(output, predictions)
    write_json(args.out_dir / "metrics.json", metrics)
    write_json(args.out_dir / "evaluation.json", {
        **identity, "run_id": run_id, "variant": variant, "seed": seed,
        "split": args.split, "stress": args.stress, "checkpoint_sha256": checkpoint_digest,
        "authorization_sha256": authorization_digest,
        "predictions_sha256": sha256(output.read_bytes()),
        "clipping_rate": transform.clipped_pixels / transform.content_pixels if transform else None,
        "evaluation_wall_time_seconds": evaluation_seconds,
        "seconds_per_image_including_loading": evaluation_seconds / len(dataset),
        "model_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device), "torch_version": str(torch.__version__),
        "logits_exported": getattr(args, "export_logits", False),
        "model_spec": model_spec,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "data-root", "checkpoint", "out-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--stress", choices=("clean", *STRESS_SETTINGS), default="clean")
    parser.add_argument("--unlock-final-test", action="store_true")
    parser.add_argument("--test-authorization", type=Path)
    parser.add_argument("--export-logits", action="store_true")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
