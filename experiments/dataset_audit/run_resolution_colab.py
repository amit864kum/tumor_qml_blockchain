"""Run a fresh, checkpointed Colab replication of both R03 resolution arms."""

import argparse
import os
import platform
import shutil
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torchvision
from PIL import __version__ as pillow_version
from torch.utils.data import DataLoader

from tfbi_hqml.data import CLASS_IDS
from tfbi_hqml.models import ResNetM1
from tfbi_hqml.train import save_checkpoint, train_epoch, validate, write_json, write_predictions

from .audit_resolution_pilot import read_csv
from .resolution_pilot_preflight import (
    CPU_THREADS, MANIFEST_SHA256, MEMBERSHIP_SHA256, MICROBATCH, TRAIN_ORDER_SEED, WEIGHTS_SHA256,
    WINDOW, initialized_pilot, screened_datasets, synthetic_item, verify_inputs,
)
from .run_resolution_pilot import (
    ARTIFACT_BUDGET, CENSUS, CENSUS_SHA256, EPOCHS, ROOT, SIZES, TIME_LIMIT,
    compare, file_hash, read_json, state_hash,
)


def runtime_identity(device):
    hardware = platform.processor() or platform.machine()
    if device.type == "cuda":
        hardware = torch.cuda.get_device_name(device)
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                hardware = line.split(":", 1)[1].strip()
                break
    sources = (Path(__file__), ROOT / "src/tfbi_hqml/data.py", ROOT / "src/tfbi_hqml/models.py",
               ROOT / "src/tfbi_hqml/train.py", Path(__file__).with_name("resolution_pilot_preflight.py"),
               Path(__file__).with_name("run_resolution_pilot.py"))
    return {
        "scope": "Colab development-only R03 replication, both arms on the same backend",
        "device": device.type, "hardware": hardware, "system": platform.system(),
        "python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
        "pillow": pillow_version, "numpy": np.__version__, "cuda": torch.version.cuda if device.type == "cuda" else None,
        "manifest_sha256": MANIFEST_SHA256, "membership_sha256": MEMBERSHIP_SHA256,
        "initial_weights_sha256": WEIGHTS_SHA256, "seed": TRAIN_ORDER_SEED,
        "sources_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in sources},
    }


def set_device(choice):
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU in Colab or select cpu and a separate output folder")
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if choice == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return torch.device(choice)


def benchmark_pair(device):
    """Time two training stages and inference at each size with synthetic data."""
    timings = {}
    for size in SIZES:
        model, optimizer = initialized_pilot(device)
        items = [synthetic_item(size, label) for label in CLASS_IDS.values()]
        loader = DataLoader(items * WINDOW, batch_size=MICROBATCH, num_workers=0)
        values = []
        for fine_tune in (False, True):
            model.train_stage(fine_tune=fine_tune)
            train_epoch(model, loader, optimizer, device, {"enabled": False}, WINDOW)
            start = perf_counter()
            train_epoch(model, loader, optimizer, device, {"enabled": False}, WINDOW)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            values.append(perf_counter() - start)
        model.eval()
        image = next(iter(loader))["image"].to(device)
        with torch.inference_mode():
            model(image)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            scores = model(image)
            if not torch.isfinite(scores).all().item():
                raise ValueError("Nonfinite scores in the Colab preflight")
            inference = perf_counter() - start
        timings[size] = {"warmup_window_seconds": values[0], "fine_tune_window_seconds": values[1],
                         "inference_batch_seconds": inference,
                         "estimated_compute_seconds": 106 * (2 * values[0] + 4 * values[1]) + 91 * inference}
        del model, optimizer, image, scores
    return timings


def bounded_batches(loader, deadline):
    for batch in loader:
        if perf_counter() >= deadline:
            raise TimeoutError("The Colab training execution reached the three-hour limit")
        yield batch


def save_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    write_json(temporary, data)
    temporary.replace(path)


def fit_arm(size, dataset, device, directory, deadline):
    directory.mkdir(exist_ok=True)
    model, optimizer = initialized_pilot(device)
    initial_sha = state_hash(model)
    generator = torch.Generator().manual_seed(TRAIN_ORDER_SEED)
    loader = DataLoader(dataset, shuffle=True, generator=generator, batch_size=MICROBATCH, num_workers=0)
    recovery = directory / "last_epoch.pt"
    history = []
    if recovery.exists():
        state = torch.load(recovery, map_location="cpu", weights_only=True)
        if state["initial_sha256"] != initial_sha or state["input_size"] != size:
            raise ValueError(f"Recovery checkpoint identity changed at {size}")
        history = state["history"]
        if [row["epoch"] for row in history] != list(range(1, len(history) + 1)) or len(history) > EPOCHS:
            raise ValueError(f"Invalid epoch history in {recovery}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["loader_rng"])
        del state
    for epoch in range(len(history) + 1, EPOCHS + 1):
        start = perf_counter()
        model.train_stage(fine_tune=epoch > 2)
        loss, _ = train_epoch(model, bounded_batches(loader, deadline), optimizer, device, {"enabled": False}, WINDOW)
        history.append({"epoch": epoch, "train_cross_entropy": loss, "seconds": perf_counter() - start})
        save_checkpoint(recovery, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "loader_rng": generator.get_state(), "input_size": size,
                                   "initial_sha256": initial_sha, "history": history})
        print(f"{size} epoch {epoch}/{EPOCHS}, loss {loss:.5f}, checkpoint saved", flush=True)
    final = directory / "epoch_6.pt"
    if not final.exists():
        save_checkpoint(final, model.state_dict())
    elif state_hash(model) != state_hash_from_checkpoint(final):
        raise ValueError(f"Final checkpoint disagrees with the epoch checkpoint at {size}")
    return {"initial_state_sha256": initial_sha, "checkpoint_sha256": file_hash(final),
            "training_count": len(dataset), "history": history}


def state_hash_from_checkpoint(path):
    model = ResNetM1(pretrained=False, quantum=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return state_hash(model)


def run_pair(output, device, identities):
    if shutil.disk_usage(output).free < ARTIFACT_BUDGET:
        raise RuntimeError("The results directory needs at least 1 GiB free for checkpoints")
    preflight = output / "preflight.json"
    if not preflight.exists():
        timings = benchmark_pair(device)
        save_json(preflight, {"timings": timings,
                              "estimated_compute_seconds": sum(row["estimated_compute_seconds"] for row in timings.values())})
    estimated = read_json(preflight)["estimated_compute_seconds"]
    if estimated > TIME_LIMIT:
        raise TimeoutError("Synthetic compute estimate exceeds three hours. Choose a faster Colab runtime.")
    print(f"Synthetic pair estimate {estimated / 60:.1f} min, plus image loading and Drive I/O", flush=True)
    deadline = perf_counter() + TIME_LIMIT
    fits = {}
    for size in SIZES:
        directory = output / str(size)
        receipt = directory / "fit.json"
        if receipt.exists():
            fit = read_json(receipt)
            if file_hash(directory / "epoch_6.pt") != fit["checkpoint_sha256"]:
                raise ValueError(f"Final checkpoint checksum mismatch at {size}")
        else:
            fit = fit_arm(size, screened_datasets(size)["train"], device, directory, deadline)
            save_json(receipt, fit)
        fits[size] = fit
    if len({fit["initial_state_sha256"] for fit in fits.values()}) != 1:
        raise ValueError("The two trained arms have different initial states")

    if file_hash(CENSUS) != CENSUS_SHA256:
        raise ValueError("The R01 source-dimensions record changed")
    dimensions = {row["sample_id"]: max(int(row["width"]), int(row["height"]))
                  for row in read_csv(CENSUS) if row["split"] == "validation"}
    for size in SIZES:
        directory = output / str(size)
        model = ResNetM1(pretrained=False, quantum=False).to(device)
        model.load_state_dict(torch.load(directory / "epoch_6.pt", map_location="cpu", weights_only=True))
        loader = DataLoader(screened_datasets(size)["validation"], batch_size=MICROBATCH, num_workers=0)
        _, rows = validate(model, bounded_batches(loader, deadline), device, include_logits=True)
        for row in rows:
            row["source_long_axis_px"] = dimensions[row["sample_id"]]
        write_predictions(directory / "validation_predictions.csv", rows)
        save_json(directory / "validation.json", {"rows": rows, "class_order": list(CLASS_IDS)})
        del model
    comparison = compare(output)
    comparison["runtime"] = identities
    comparison["fitting_seconds"] = {size: sum(row["seconds"] for row in fit["history"])
                                     for size, fit in fits.items()}
    save_json(output / "comparison.json", comparison)
    print(f"Completed paired validation: {output / 'comparison.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Set a persistent Colab output directory outside the extracted project")
    output.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        torch.set_num_threads(1)
        save_json(output / "verified_inputs.json", verify_inputs())
        print("Verified both input sizes and all screened development images", flush=True)
        return
    device = set_device(args.device)
    identities = runtime_identity(device)
    metadata = output / "runtime.json"
    if metadata.exists() and read_json(metadata) != identities:
        raise ValueError("Runtime or code changed. Reconnect with matching versions or start a new paired run folder.")
    if not (output / "verified_inputs.json").exists():
        raise ValueError("Run the notebook input verification cell before training")
    if not metadata.exists():
        save_json(metadata, identities)
    if (output / "comparison.json").exists():
        print(f"The paired validation is already complete in {output}", flush=True)
        return
    run_pair(output, device, identities)


if __name__ == "__main__":
    main()
