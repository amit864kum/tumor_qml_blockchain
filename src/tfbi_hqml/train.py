"""Train CNN ablations with matched classical and simulated quantum heads."""

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as vision

from .data import BRISCDataset, CLASS_IDS
from .losses import eligible_window_loss, m7_loss, m7_loss_terms
from .models import BACKBONES, ResNetM1


AUGMENTATION_CONTROL = "M8-aug-ce-only"
VARIANTS = tuple(f"M{index}" for index in range(1, 9)) + (AUGMENTATION_CONTROL,)
QUANTUM_VARIANTS = ("M2", "M4", "M6", "M8", AUGMENTATION_CONTROL)
MASK_VARIANTS = ("M3", "M4", "M7", "M8", AUGMENTATION_CONTROL)
BACKGROUND_VARIANTS = ("M5", "M6", "M7", "M8", AUGMENTATION_CONTROL)


def augment(images, settings, masks=None, *, generator=None):
    """Apply the configured train-only transforms in intensity space."""
    if not settings["enabled"]:
        return images, masks
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    result = []
    transformed_masks = []
    for index, image in enumerate(images):
        raw = image * std + mean
        angle = settings["rotation_degrees"]
        shift = round(settings["translation_fraction"] * raw.shape[-1])
        rotation = random.uniform(-angle, angle)
        translation = [random.randint(-shift, shift), random.randint(-shift, shift)]
        raw = vision.affine(raw, rotation, translation, 1, [0, 0],
                            interpolation=InterpolationMode.BILINEAR)
        if masks is not None:
            transformed_masks.append(vision.affine(
                masks[index].float(), rotation, translation, 1, [0, 0],
                interpolation=InterpolationMode.NEAREST,
            ).bool())
        limit = settings["random_brightness_or_contrast_limit"]
        adjustment = random.choice((vision.adjust_brightness, vision.adjust_contrast))
        raw = adjustment(raw, random.uniform(1 - limit, 1 + limit))
        sigma = random.uniform(0, settings["gaussian_noise_sigma_on_01_scale_max"])
        noise = torch.randn(raw[:1].shape, dtype=raw.dtype, device=raw.device, generator=generator)
        raw = (raw + sigma * noise).clamp(0, 1)
        result.append((raw - mean) / std)
    return torch.stack(result), torch.stack(transformed_masks) if masks is not None else None


def train_epoch(model, loader, optimizer, device, settings, accumulation,
                *, protected_loss_settings=None, include_consistency=True,
                generator=None, protected_generator=None, include_mask=True,
                include_background=True, experimental_window_loss=False):
    if experimental_window_loss and protected_loss_settings is None:
        raise ValueError("Experimental window aggregation requires the protected loss")
    batches = iter(loader)
    total_loss = 0.0
    sample_count = 0
    eligibility = Counter()
    while window := list(islice(batches, accumulation)):
        count = sum(len(batch["label"]) for batch in window)
        optimizer.zero_grad(set_to_none=True)
        window_terms = []
        for batch in window:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            if protected_loss_settings is None:
                images, _ = augment(images, settings, generator=generator)
                loss = F.cross_entropy(model(images), labels, reduction="sum")
                objective = loss / count
            else:
                images, masks = augment(images, settings, batch["mask"].to(device),
                                        generator=generator)
                compute_loss = m7_loss_terms if experimental_window_loss else m7_loss
                mean_loss, counts = compute_loss(
                    model, images, masks, batch["mask_available"].to(device),
                    labels, protected_loss_settings, settings, generator=protected_generator,
                    include_consistency=include_consistency,
                    include_mask=include_mask, include_background=include_background,
                )
                eligibility.update(counts)
                if experimental_window_loss:
                    window_terms.append(mean_loss)
                    continue
                loss = mean_loss * len(labels)
                objective = mean_loss / len(window)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            objective.backward()
            total_loss += loss.item()
        if experimental_window_loss:
            objective = eligible_window_loss(window_terms)
            if not torch.isfinite(objective):
                raise ValueError("Nonfinite experimental window loss")
            objective.backward()
            total_loss += objective.item() * count
        optimizer.step()
        sample_count += count
    if (protected_loss_settings is not None and include_mask
            and not eligibility["mask_supervised_samples"]):
        raise ValueError("No masks survived to the attention grid in this training epoch")
    return total_loss / sample_count, dict(eligibility)


def validation_metrics(labels, probabilities):
    classes = list(CLASS_IDS.values())
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, labels=classes, zero_division=0
    )
    correct = predictions == labels
    confidence = probabilities.max(axis=1)
    ece = 0.0
    for index in range(15):
        upper = confidence < (index + 1) / 15 if index < 14 else confidence <= 1
        mask = (confidence >= index / 15) & upper
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return {
        "n": len(labels),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(recall.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "brier": float(((np.eye(4)[labels] - probabilities) ** 2).sum(axis=1).mean()),
        "ece_15_bins": float(ece),
        "macro_roc_auc_ovr": float(roc_auc_score(labels, probabilities, multi_class="ovr")),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes).tolist(),
    }


@torch.inference_mode()
def validate(model, loader, device, *, transform=None, include_logits=False):
    model.eval()
    rows = []
    for batch in loader:
        images = batch["image"] if transform is None else transform(batch)
        logits = model(images.to(device))
        probabilities = logits.softmax(dim=1).cpu().double().numpy()
        for sample, group, label, prob, raw in zip(
            batch["sample_id"], batch["leakage_group_id"], batch["label"].tolist(), probabilities,
            logits.detach().cpu().double().tolist(),
        ):
            rows.append({
                "sample_id": sample, "group_id": group, "y_true": label,
                "y_pred": int(prob.argmax()),
                **{f"p_{name}": float(prob[index]) for name, index in CLASS_IDS.items()},
                **({f"logit_{name}": raw[index] for name, index in CLASS_IDS.items()} if include_logits else {}),
            })
    metrics = validation_metrics(
        np.array([row["y_true"] for row in rows]),
        np.array([[row[f"p_{name}"] for name in CLASS_IDS] for row in rows]),
    )
    return metrics, rows


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_predictions(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, state):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(args, *, model_factory=None, extension_identity=None):
    if (model_factory is None) != (extension_identity is None):
        raise ValueError("Custom models require an explicit factory and supplementary identity")
    if args.variant not in VARIANTS:
        raise ValueError(f"Unsupported variant: {args.variant}")
    config_bytes = args.config.read_bytes()
    cfg = yaml.safe_load(config_bytes)
    settings = cfg["training"]
    if settings["gradient_accumulation_steps"] < 1:
        raise ValueError("Gradient accumulation requires at least one microbatch")
    epochs = settings["maximum_total_epochs"] if args.epochs is None else args.epochs
    if not 1 <= epochs <= settings["maximum_total_epochs"]:
        raise ValueError("Epochs must be between 1 and the configured maximum")
    run_dir = args.run_dir.resolve()
    spec_path = run_dir / "run_spec.json"
    recovery_path = run_dir / "last_epoch.pt"
    resume = getattr(args, "resume", False)
    recoverable = resume or getattr(args, "save_last_epoch", False)
    experimental_window_loss = getattr(args, "experimental_window_loss", False)
    if experimental_window_loss:
        future_root = (Path(__file__).resolve().parents[2] / "experiments/future_runs").resolve()
        if run_dir == future_root or not run_dir.is_relative_to(future_root) or run_dir.exists():
            raise ValueError("Experimental window loss requires a new directory under experiments/future_runs")
        if recoverable or args.variant not in MASK_VARIANTS | BACKGROUND_VARIANTS:
            raise ValueError("Experimental window loss requires a fresh mask or background variant without recovery")
    artifacts = ("best.pt", "history.json", "best_validation_predictions.csv",
                 "best_validation_metrics.json", "last_epoch.pt")
    if resume and not recovery_path.is_file():
        raise FileNotFoundError("Resume requires last_epoch.pt")
    if not resume and any((run_dir / name).exists() for name in artifacts):
        raise FileExistsError("Run directory already contains training artifacts")
    registry_path = Path("experiments/runs").resolve()
    if extension_identity is not None and run_dir.is_relative_to(registry_path):
        raise ValueError("Supplementary models must stay outside the frozen core registry")
    control = args.variant == AUGMENTATION_CONTROL
    if control and ((spec_path.exists() and not resume) or run_dir.is_relative_to(registry_path)):
        raise ValueError("Keep augmentation-only controls outside the core run registry")
    if args.no_pretrained or epochs < settings["maximum_total_epochs"]:
        if spec_path.exists() or run_dir.is_relative_to(registry_path):
            raise ValueError("Keep shortened or non-pretrained runs outside the formal registry")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform_generator = torch.Generator(device=device).manual_seed(args.seed)
    protected_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    datasets = {
        split: BRISCDataset(args.manifest, args.data_root, split, verify_hashes=args.verify_hashes)
        for split in ("train", "validation")
    }
    manifest_hash = datasets["train"].manifest_sha256
    if datasets["validation"].manifest_sha256 != manifest_hash:
        raise ValueError("Manifest changed between training and validation setup")
    identity = {
        "backbone": args.backbone, "variant": args.variant, "seed": args.seed,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "manifest_sha256": manifest_hash,
    }
    if extension_identity is not None:
        if set(extension_identity) & set(identity):
            raise ValueError("Supplementary metadata cannot override core provenance")
        identity.update(extension_identity)
    review_hash = None
    include_mask = args.variant in MASK_VARIANTS
    include_background = args.variant in BACKGROUND_VARIANTS
    uses_protected_loss = include_mask or include_background
    include_consistency = include_background and not control
    if uses_protected_loss:
        if not any(mask is not None for _, _, mask in datasets["train"].records):
            raise ValueError(f"{args.variant} requires verified same-scan training masks")
        if args.perturbation_review is None:
            raise ValueError(f"{args.variant} requires --perturbation-review for the selected data and config")
        review_bytes = args.perturbation_review.read_bytes()
        review = json.loads(review_bytes)
        if (
            review.get("approved") is not True
            or not isinstance(review.get("reviewer"), str)
            or not review["reviewer"].strip()
            or any(review.get(k) != identity[k] for k in ("config_sha256", "manifest_sha256"))
        ):
            raise ValueError("Perturbation review does not approve this manifest and config")
        review_hash = hashlib.sha256(review_bytes).hexdigest()
    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if any(spec.get(key) != value for key, value in identity.items()):
            raise ValueError("Prepared run spec does not match inputs")
        if spec.get("training_split") != "train" or spec.get("evaluation_split") != "validation":
            raise ValueError("Prepared run spec must use train and validation only")
    workers = getattr(args, "dataloader_workers", None)
    if workers is None:
        workers = settings["num_dataloader_workers_initial"]
    if workers < 0:
        raise ValueError("Data-loader workers must be nonnegative")
    loaders = {
        split: DataLoader(
            dataset, batch_size=settings["microbatch_size"], shuffle=split == "train",
            num_workers=workers,
            generator=torch.Generator().manual_seed(args.seed),
        )
        for split, dataset in datasets.items()
    }
    model = (model_factory(pretrained=not args.no_pretrained) if model_factory is not None
             else ResNetM1(pretrained=not args.no_pretrained,
                           quantum=args.variant in QUANTUM_VARIANTS, backbone=args.backbone)).to(device)
    run_metadata = {
        "perturbation_review_sha256": review_hash,
        "include_consistency": include_consistency,
    }
    if experimental_window_loss:
        run_metadata["loss_aggregation"] = "eligible_image_window_v1"
        run_metadata["run_scope"] = "future_experiment_only"
    if model.quantum:
        run_metadata.update(
            pennylane_version=model.representation.version,
            quantum_backend="default.qubit", quantum_device="cpu",
            quantum_diff_method="backprop", quantum_shots=None,
        )
    if control:
        run_metadata.update(
            run_id=f"{args.backbone}_M8_aug_ce_only_seed{args.seed}",
            paired_core_run_id=f"{args.backbone}_M8_seed{args.seed}",
        )
    optimizer = torch.optim.AdamW(
        [
            {"params": (p for name, p in model.named_parameters()
                        if not name.startswith("encoder.")), "lr": settings["head_learning_rate_initial"]},
            {"params": model.encoder[-1].parameters(),
             "lr": settings["fine_tune_backbone_learning_rate_initial"]},
        ],
        weight_decay=settings["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
    history = []
    best_score = -1.0
    best_epoch = 0
    elapsed = 0.0
    first_epoch = 1
    recovery_identity = {
        **identity, **run_metadata, "pretrained": not args.no_pretrained,
        "device": str(device), "torch_version": str(torch.__version__), "epoch_limit": epochs,
        "verify_hashes": args.verify_hashes,
    }
    if resume:
        recovered = torch.load(recovery_path, weights_only=True, map_location="cpu")
        if any(recovered.get(key) != value for key, value in recovery_identity.items()):
            raise ValueError("Recovery checkpoint does not match this run or runtime")
        model.load_state_dict(recovered["model_state_dict"])
        optimizer.load_state_dict(recovered["optimizer_state_dict"])
        scheduler.load_state_dict(recovered["scheduler_state_dict"])
        history = recovered["history"]
        best_score, best_epoch = recovered["best_score"], recovered["best_epoch"]
        elapsed = recovered["elapsed"]
        first_epoch = recovered["epoch"] + 1
        if recovered["epoch"] == best_epoch:
            # Recovery is published before the best checkpoint for this epoch.
            save_checkpoint(run_dir / "best.pt", {
                key: recovered[key] for key in (
                    *identity, *run_metadata, "epoch", "model_state_dict",
                    "optimizer_state_dict", "scheduler_state_dict", "pretrained",
                )
            })
        random.setstate(recovered["python_rng"])
        torch.set_rng_state(recovered["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(recovered["cuda_rng"])
        transform_generator.set_state(recovered["transform_rng"])
        protected_generator.set_state(recovered["protected_rng"])
        for split, loader in loaders.items():
            loader.generator.set_state(recovered["loader_rng"][split])
    started = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    early_stop = settings["early_stopping"]
    for epoch in range(first_epoch, epochs + 1):
        if history and early_stop["enabled"] and epoch - 1 - best_epoch >= early_stop["patience_epochs"]:
            break
        model.train_stage(fine_tune=epoch > settings["frozen_backbone_warmup_epochs_initial"])
        loss, eligibility = train_epoch(model, loaders["train"], optimizer, device,
                           cfg["preprocessing"]["train_augmentation"],
                           settings["gradient_accumulation_steps"],
                           protected_loss_settings=cfg["loss"] if uses_protected_loss else None,
                           include_consistency=include_consistency,
                           include_mask=include_mask, include_background=include_background,
                           generator=transform_generator, protected_generator=protected_generator,
                           experimental_window_loss=experimental_window_loss)
        metrics, _ = validate(model, loaders["validation"], device)
        score = metrics["macro_f1"]
        scheduler.step(score)
        history.append({"epoch": epoch, "train_loss": loss, "validation_macro_f1": score,
                        **eligibility})
        print(f"Epoch {epoch}: train loss {loss:.4f}, validation macro-F1 {score:.4f}", flush=True)
        improved = score > best_score
        if improved:
            best_score, best_epoch = score, epoch
        if improved or recoverable:
            state = {
                **identity, "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "pretrained": not args.no_pretrained,
                **run_metadata,
            }
            if recoverable:
                save_checkpoint(recovery_path, {
                    **state, **recovery_identity, "history": history,
                    "best_score": best_score, "best_epoch": best_epoch,
                    "elapsed": elapsed + time.perf_counter() - started,
                    "dataloader_workers": workers,
                    "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    "transform_rng": transform_generator.get_state(),
                    "protected_rng": protected_generator.get_state(),
                    "loader_rng": {split: loader.generator.get_state() for split, loader in loaders.items()},
                })
            if improved:
                save_checkpoint(run_dir / "best.pt", state)
        if early_stop["enabled"] and epoch - best_epoch >= early_stop["patience_epochs"]:
            break

    checkpoint = torch.load(run_dir / "best.pt", weights_only=True, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, rows = validate(model, loaders["validation"], device,
                             include_logits=extension_identity is not None)
    write_json(run_dir / "best_validation_metrics.json", metrics)
    write_predictions(run_dir / "best_validation_predictions.csv", rows)
    write_json(run_dir / "history.json", {
        **identity, "training_seed": args.seed, "best_epoch": best_epoch,
        "epochs": history, "total_train_time_seconds": elapsed + time.perf_counter() - started,
        "dataloader_workers": workers,
        "device": str(device), "torch_version": str(torch.__version__),
        **run_metadata,
        "weights": model.pretrained_weights,
    })
    if control:
        write_json(spec_path, {
            **identity, **run_metadata,
            "training_split": "train", "evaluation_split": "validation",
            "approved_manifest_path": str(args.manifest.resolve()),
            "data_root": str(args.data_root.resolve()),
            "source_data": "VERIFY_PROVENANCE",
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "manifest", "data-root", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="resnet50")
    parser.add_argument("--variant", choices=VARIANTS, default="M1")
    parser.add_argument("--perturbation-review", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--save-last-epoch", action="store_true",
                        help="Persist an atomic epoch-boundary recovery checkpoint")
    parser.add_argument("--resume", action="store_true", help="Resume from last_epoch.pt")
    parser.add_argument("--experimental-window-loss", action="store_true",
                        help="Normalize each loss term over eligible images in a fresh experimental run")
    parser.add_argument("--dataloader-workers", type=int,
                        help="Override data-loading concurrency for available host memory")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
