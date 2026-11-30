"""Bounded Phase 7 comparison on filtered BRISC development slices only."""

import argparse
from collections import Counter
from hashlib import file_digest
import importlib
import json
import math
from pathlib import Path
from shutil import copyfile
from time import perf_counter, process_time
import platform

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "output/mri_final_working"
SEEDS = (17, 29, 53)
CLASS_ORDER = ("glioma", "meningioma", "pituitary", "no_tumor")
PARAMETERS = {"Q4": 112, "C4": 112, "MLP4": 180, "MLP8": 172, "Fourier4": 104}
DIMENSIONS = 16
STEPS = 220
LR = 0.02
THREADS = 4
BATCH_SIZE = 16
LIMIT_SECONDS = 3600
WEIGHTS_SHA256 = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"
EXPECTED_SUPPORT = {"train": (524, 130, 297, 732), "validation": (138, 31, 13, 180)}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_source():
    freeze = json.loads((WORK / "reproducibility/mri_research_freeze.json").read_text())
    current = json.loads((ROOT / "research_staging/mri_input_v1/frozen_sources.json").read_text())
    for name in ("data", "models", "research_io"):
        path = f"src/tfbi_hqml/{name}.py"
        module = importlib.import_module(f"tfbi_hqml.{name}")
        resolved = WORK / path
        if Path(module.__file__).resolve() != resolved.resolve() or sha256(resolved) != current[path]:
            raise RuntimeError(f"Use the verified frozen source for {name}")
    dataset_files = ("data/splits/brisc_grouped_v3_e02_masks.csv",
                     "data/extensions/external_audit/audit.csv")
    for path in dataset_files:
        if sha256(WORK / path) != freeze["file_sha256"][path]:
            raise RuntimeError(f"Unexpected dataset ledger digest: {path}")
    return {path: freeze["file_sha256"][path] for path in dataset_files} | {
        f"src/tfbi_hqml/{name}.py": current[f"src/tfbi_hqml/{name}.py"]
        for name in ("data", "models", "research_io")
    }


class AngleProjection(nn.Linear):
    def __init__(self):
        super().__init__(DIMENSIONS, 4)

    def forward(self, data):
        return math.pi * super().forward(data).tanh()


class HistoricalStyleHead(nn.Module):
    def __init__(self, *, quantum):
        super().__init__()
        self.project = AngleProjection()
        # Identical projected and readout initializations for a paired seed.
        self.classifier = nn.Linear(4, 4)
        self.quantum = quantum
        if quantum:
            from tfbi_hqml.models import QuantumRepresentation

            self.representation = QuantumRepresentation()
        else:
            self.representation = nn.Linear(4, 4)
            self.diagonal = nn.Parameter(torch.zeros(4))

    def forward(self, data):
        angles = self.project(data)
        representation = self.representation(angles)
        if not self.quantum:
            representation = (representation + self.diagonal * angles).tanh()
        return self.classifier(representation)


class FourierFeatures(nn.Module):
    def forward(self, angles):
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


def make_head(variant, seed):
    torch.manual_seed(seed)
    if variant in ("Q4", "C4"):
        return HistoricalStyleHead(quantum=variant == "Q4")
    if variant == "MLP4":
        return nn.Sequential(AngleProjection(), nn.Linear(4, 12), nn.Tanh(), nn.Linear(12, 4))
    if variant == "MLP8":
        return nn.Sequential(nn.Linear(DIMENSIONS, 8), nn.Tanh(), nn.Linear(8, 4))
    if variant == "Fourier4":
        return nn.Sequential(AngleProjection(), FourierFeatures(), nn.Linear(8, 4))
    raise ValueError(f"Unknown Phase 7 head: {variant}")


def pca(train):
    train = train.double()
    center = train.mean(0)
    _, values, axes = torch.linalg.svd(train - center, full_matrices=False)
    basis = axes[:DIMENSIONS].T
    # Choose a stable sign convention for the train-derived axes.
    axis_indices = basis.abs().argmax(0)
    basis = basis * basis[axis_indices, torch.arange(DIMENSIONS)].sign()
    scale = values[:DIMENSIONS] / math.sqrt(len(train) - 1)
    if (scale <= 0).any() or not torch.isfinite(scale).all():
        raise ValueError("The train PCA has degenerate components")
    return center, basis, scale, float(values[:DIMENSIONS].square().sum() / values.square().sum())


@torch.no_grad()
def extract_features(dataset, encoder, check_budget, name):
    vectors, labels, ids = [], [], []
    for index, batch in enumerate(DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=0)):
        check_budget()
        vectors.append(encoder(batch["image"]).flatten(1))
        labels.append(batch["label"])
        ids.extend(batch["sample_id"])
        if index == 1 or (index + 1) % 25 == 0:
            print(f"{name}: {len(ids)}/{len(dataset)} slices encoded", flush=True)
    return {"embeddings": torch.cat(vectors), "target": torch.cat(labels), "sample_ids": ids}


def all_metrics(target, prediction):
    n_classes = len(CLASS_ORDER)
    matrix = torch.bincount(target * n_classes + prediction, minlength=n_classes ** 2)
    matrix = matrix.reshape(n_classes, n_classes)
    classes = {}
    for index, label in enumerate(CLASS_ORDER):
        tp, n, calls = map(int, (matrix[index, index], matrix[index].sum(), matrix[:, index].sum()))
        classes[label] = {"support": n, "predicted": calls, "true_positive": tp,
                          "precision": tp / calls if calls else 0.0,
                          "recall": tp / n if n else 0.0,
                          "f1": 2 * tp / (n + calls) if n + calls else 0.0}
    return {
        "n": len(target), "accuracy": float((prediction == target).double().mean()),
        "balanced_accuracy": sum(row["recall"] for row in classes.values()) / n_classes,
        "macro_f1": sum(row["f1"] for row in classes.values()) / n_classes,
        "class_metrics": classes, "confusion": matrix.tolist(),
        "no_tumor_ranked_tumor": int(matrix[-1, :-1].sum()),
    }


def fit(head, train, check_budget):
    optimizer = torch.optim.Adam(head.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    head.train()
    start, cpu = perf_counter(), process_time()
    for _ in range(STEPS):
        check_budget()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(head(train["features"]), train["target"])
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    return {"fit_wall_seconds": perf_counter() - start,
            "fit_cpu_seconds": process_time() - cpu, "last_step_loss": loss.item()}


def write_predictions(path, batch, logits, write_csv):
    ranks = logits.argmax(1)
    rows = []
    for sample_id, target, predicted, scores in zip(batch["sample_ids"], batch["target"].tolist(),
                                                   ranks.tolist(), logits.tolist()):
        rows.append({"sample_id": sample_id, "reference": CLASS_ORDER[target],
                     "top_rank": CLASS_ORDER[predicted],
                     **{f"logit_{label}": score for label, score in zip(CLASS_ORDER, scores)}})
    write_csv(path, rows)


def build_cache(datasets, weights, config, check_budget):
    encode_wall, encode_cpu = perf_counter(), process_time()
    resnet = models.resnet50(weights=None)
    resnet.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    encoder = nn.Sequential(*list(resnet.children())[:-1]).eval().requires_grad_(False)
    data = {split: extract_features(dataset, encoder, check_budget, split) for split, dataset in datasets.items()}
    elapsed = {"extraction_wall_seconds": perf_counter() - encode_wall,
               "extraction_cpu_seconds": process_time() - encode_cpu}
    del encoder, resnet
    check_budget()
    pca_wall, pca_cpu = perf_counter(), process_time()
    center, basis, scale, variance = pca(data["train"]["embeddings"])
    for batch in data.values():
        batch["features"] = (((batch["embeddings"].double() - center) @ basis) / scale).float()
    elapsed.update(pca_wall_seconds=perf_counter() - pca_wall, pca_cpu_seconds=process_time() - pca_cpu)
    return {"data": data, "pca_center": center, "pca_basis": basis, "pca_scale": scale,
            "train_explained_variance_ratio": variance, "config": config}, elapsed


def load_cache(path, datasets, config):
    cache = torch.load(path, weights_only=True, map_location="cpu")
    if any(cache["config"].get(name) != value for name, value in config.items() if name != "runner_sha256"):
        raise ValueError("Cached features differ from the pinned experiment configuration")
    if set(cache["data"]) != set(datasets):
        raise ValueError("Cache contains unsupported partitions")
    for split, dataset in datasets.items():
        rows = [row for row, _, _ in dataset.records]
        batch = cache["data"][split]
        if (batch["sample_ids"] != [row["sample_id"] for row in rows]
                or batch["target"].tolist() != [CLASS_ORDER.index(row["class_label"]) for row in rows]
                or batch["features"].shape != (len(rows), DIMENSIONS)
                or not torch.isfinite(batch["features"]).all()):
            raise ValueError(f"Invalid feature cache membership or values in {split}")
    return cache


def run(output, weights, feature_cache=None):
    verified = verify_source()
    from experiments.dataset_audit.compare_weighted_readouts import build_datasets
    from tfbi_hqml.research_io import write_csv, write_json
    import pennylane
    import PIL
    import torchvision

    if sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("Expected a verified local ResNet-50 IMAGENET1K_V2 weight file")
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    wall_start, cpu_start = perf_counter(), process_time()

    def check_budget():
        if max(perf_counter() - wall_start, process_time() - cpu_start) >= LIMIT_SECONDS:
            raise TimeoutError("Phase 7 elapsed or process CPU budget exhausted")

    datasets, exclusions = build_datasets()
    for split, dataset in datasets.items():
        counts = Counter(row["class_label"] for row, _, _ in dataset.records)
        if tuple(counts[name] for name in CLASS_ORDER) != EXPECTED_SUPPORT[split]:
            raise ValueError(f"Unexpected filtered class support in {split}")
    config = {
        "scope": "exploratory_development_only", "seeds": SEEDS, "head_parameters": PARAMETERS,
        "epochs_full_batch": STEPS, "lr": LR, "threads": THREADS, "optimizer": "Adam defaults",
        "selection": "fixed final step", "loss": "unweighted cross-entropy", "batch_size_encoder": BATCH_SIZE,
        "budget_seconds_wall_and_process_cpu": LIMIT_SECONDS, "training_and_validation_support": EXPECTED_SUPPORT,
        "class_order": CLASS_ORDER, "excluded_by_split_and_class": exclusions,
        "feature_extractor": "ResNet50 IMAGENET1K_V2 fixed global average pooling",
        "extractor_sha256": WEIGHTS_SHA256, "pca": "train-only SVD, sample-variance unit scaling",
        "pca_dimensions": DIMENSIONS, "verified_sha256": verified, "runner_sha256": sha256(Path(__file__)),
        "data_preprocessing": "verified frozen prepare_slice",
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "torchvision": torchvision.__version__, "pennylane": pennylane.__version__,
                        "pillow": PIL.__version__, "platform": platform.platform()},
    }
    if feature_cache:
        cache = load_cache(feature_cache, datasets, config)
        config["reused_feature_cache_sha256"] = sha256(feature_cache)
        config["feature_cache_producer_sha256"] = cache["config"]["runner_sha256"]
        copyfile(feature_cache, output / "cached_features.pt")
        elapsed = {"extraction_wall_seconds": None, "extraction_cpu_seconds": None,
                   "pca_wall_seconds": None, "pca_cpu_seconds": None}
    else:
        write_json(output / "config.json", config)
        cache, elapsed = build_cache(datasets, weights, config, check_budget)
        torch.save(cache, output / "cached_features.pt")
    data = cache["data"]
    variance = cache["train_explained_variance_ratio"]
    write_json(output / "config.json", config)
    metadata = [{"sample_id": row["sample_id"], "split": split, "reference": row["class_label"],
                 "recorded_group": row["leakage_group_id"], "plane": row["mri_plane"]}
                for split, dataset in datasets.items() for row, _, _ in dataset.records]
    write_csv(output / "development_membership.csv", metadata)
    print(f"Shared features ready, PCA retained {variance:.3%} of training variance", flush=True)

    results = []
    for seed in SEEDS:
        for variant, expected in PARAMETERS.items():
            check_budget()
            head = make_head(variant, seed)
            trainable = sum(parameter.numel() for parameter in head.parameters())
            if trainable != expected:
                raise RuntimeError(f"Unexpected parameter count for {variant}")
            fit_time = fit(head, data["train"], check_budget)
            model_path = output / f"{variant}_seed{seed}"
            model_path.mkdir()
            head.eval()
            with torch.no_grad():
                logits = {split: head(batch["features"]) for split, batch in data.items()}
            for split in data:
                write_predictions(model_path / f"{split}_predictions.csv", data[split], logits[split], write_csv)
            metrics = {split: all_metrics(data[split]["target"], values.argmax(1)) for split, values in logits.items()}
            torch.save({"variant": variant, "seed": seed, "state_dict": head.state_dict()}, model_path / "head.pt")
            result = {"variant": variant, "seed": seed, "trainable_parameters": trainable,
                      **fit_time, **metrics}
            write_json(model_path / "metrics.json", result)
            results.append(result)
            print(f"{variant} seed {seed}: validation macro F1 {metrics['validation']['macro_f1']:.2%}, "
                  f"fit {fit_time['fit_wall_seconds']:.2f}s wall", flush=True)
    check_budget()
    write_json(output / "results.json", {"config": config, "runs": results,
               "train_explained_variance_ratio": variance, **elapsed,
               "total_wall_seconds": perf_counter() - wall_start,
               "total_cpu_seconds": process_time() - cpu_start})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path)
    args = parser.parse_args()
    run(args.output, args.weights, args.feature_cache)


if __name__ == "__main__":
    main()
