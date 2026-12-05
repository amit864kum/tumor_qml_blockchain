"""Run the fixed R03 comparison on screened BRISC development slices."""

import argparse
import ctypes
import hashlib
import json
import multiprocessing
import shutil
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
FUTURE_RUNS = ROOT / "experiments/future_runs"
PREFLIGHT = ROOT / "output/mri_resolution_pilot_r02_20261202/feasibility.json"
CENSUS = ROOT / "output/mri_resolution_pilot_r01_20261202/native_dimensions.csv"
CENSUS_SHA256 = "77d74ed3933b4b336c26ec0d646f456c3f5ee74f5d96f4748f7d78450aadb4d0"
SIZES = (224, 384)
EPOCHS = 6
RAM_HEADROOM = 2**30
ARTIFACT_BUDGET = 2**30
TIME_LIMIT = 3 * 60 * 60


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in ("total_phys", "available_phys", "total_page", "available_page",
                                            "total_virtual", "available_virtual", "available_extended")
    ]


def available_ram():
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    probe = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    if not probe(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return status.available_phys


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def launch_check():
    receipt = read_json(PREFLIGHT)
    max_peak = max(max(arm["peak_private_commit_bytes"], arm["peak_working_set_bytes"])
                   for arm in receipt["arms"])
    limits = {
        "available_ram_bytes": available_ram(),
        "required_ram_bytes": max_peak + RAM_HEADROOM,
        "free_disk_bytes": shutil.disk_usage(FUTURE_RUNS.parent).free,
        "required_disk_bytes": ARTIFACT_BUDGET,
        "estimated_seconds": receipt["total_estimated_seconds"],
        "time_limit_seconds": TIME_LIMIT,
        "checked_at": datetime.now().astimezone().isoformat(),
    }
    limits["checks"] = {
        "ram": limits["available_ram_bytes"] >= limits["required_ram_bytes"],
        "disk": limits["free_disk_bytes"] >= ARTIFACT_BUDGET,
        "time_estimate": 0 < limits["estimated_seconds"] <= TIME_LIMIT,
    }
    return limits


def guarded_batches(loader):
    for batch in loader:
        if available_ram() < RAM_HEADROOM:
            raise RuntimeError("Available physical memory fell below the 1 GiB runtime headroom")
        yield batch


def state_hash(model):
    fingerprint = hashlib.sha256()
    for name, value in model.state_dict().items():
        fingerprint.update(name.encode("utf-8") + b"\0")
        fingerprint.update(memoryview(value.cpu().numpy()).cast("B"))
    return fingerprint.hexdigest()


def run_arm(stage, size, output):
    import torch
    import torchvision
    from PIL import __version__ as pillow_version
    from torch.utils.data import DataLoader

    import tfbi_hqml.data
    from tfbi_hqml.data import CLASS_IDS
    from tfbi_hqml.models import ResNetM1
    from tfbi_hqml.train import save_checkpoint, train_epoch, validate, write_json, write_predictions

    from .audit_resolution_pilot import read_csv
    from .resolution_pilot_preflight import (
        CPU_THREADS, MANIFEST_SHA256, MEMBERSHIP_SHA256, MICROBATCH, TRAIN_ORDER_SEED,
        WEIGHTS_SHA256, WINDOW, initialized_pilot, peak_process_memory, screened_datasets,
    )

    data_source = ROOT / "src/tfbi_hqml/data.py"
    if Path(tfbi_hqml.data.__file__).resolve() != data_source.resolve():
        raise RuntimeError("The pilot requires the working source under src/tfbi_hqml")
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    datasets = screened_datasets(size)
    device = torch.device("cpu")
    directory = output / str(size)
    checkpoint = directory / "epoch_6.pt"
    start = perf_counter()
    if stage == "fit":
        directory.mkdir(exist_ok=True)
        model, optimizer = initialized_pilot()
        initial_hash = state_hash(model)
        generator = torch.Generator().manual_seed(TRAIN_ORDER_SEED)
        loader = DataLoader(datasets["train"], shuffle=True, generator=generator,
                            batch_size=MICROBATCH, num_workers=0)
        history = []
        for epoch in range(1, EPOCHS + 1):
            epoch_start = perf_counter()
            model.train_stage(fine_tune=epoch > 2)
            loss, _ = train_epoch(model, guarded_batches(loader), optimizer, device,
                                  {"enabled": False}, WINDOW)
            history.append({"epoch": epoch, "train_cross_entropy": loss,
                            "seconds": perf_counter() - epoch_start})
            print(f"{size} epoch {epoch}/{EPOCHS}, training loss {loss:.5f}", flush=True)
        save_checkpoint(checkpoint, model.state_dict())
        write_json(directory / "fit.json", {
            "training_count": len(datasets["train"]), "history": history,
            "initial_state_sha256": initial_hash, "checkpoint_sha256": file_hash(checkpoint),
            "manifest_sha256": MANIFEST_SHA256, "membership_sha256": MEMBERSHIP_SHA256,
            "imagenet_source_sha256": WEIGHTS_SHA256, "data_source_sha256": file_hash(data_source),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "pillow": pillow_version,
            "seed": TRAIN_ORDER_SEED, "fit_seconds": perf_counter() - start, **peak_process_memory(),
        })
        return

    fit = read_json(directory / "fit.json")
    if file_hash(checkpoint) != fit["checkpoint_sha256"]:
        raise ValueError(f"Final checkpoint digest mismatch at {size}")
    if file_hash(data_source) != fit["data_source_sha256"]:
        raise ValueError("Experimental preprocessing changed after fitting")
    if file_hash(CENSUS) != CENSUS_SHA256:
        raise ValueError("R01 source dimensions changed")
    dimensions = {row["sample_id"]: max(int(row["width"]), int(row["height"]))
                  for row in read_csv(CENSUS) if row["split"] == "validation"}
    loader = DataLoader(datasets["validation"], batch_size=MICROBATCH, num_workers=0)
    model = ResNetM1(pretrained=False, quantum=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    _, rows = validate(model, guarded_batches(loader), device, include_logits=True)
    for row in rows:
        row["source_long_axis_px"] = dimensions[row["sample_id"]]
    predictions = directory / "validation_predictions.csv"
    write_predictions(predictions, rows)
    write_json(directory / "validation.json", {
        "rows": rows, "class_order": list(CLASS_IDS), "validation_seconds": perf_counter() - start,
        "predictions_sha256": file_hash(predictions),
        **peak_process_memory(),
    })


def classification_metrics(rows, classes):
    matrix = [[0 for _ in classes] for _ in classes]
    for row in rows:
        matrix[row["y_true"]][row["y_pred"]] += 1
    metrics = {}
    for index, label in enumerate(classes):
        support = sum(matrix[index])
        called = sum(row[index] for row in matrix)
        correct = matrix[index][index]
        metrics[label] = {
            "correct": correct, "support": support,
            "precision": correct / called if called else 0.0,
            "recall": correct / support if support else None,
            "f1": 2 * correct / (support + called) if support + called else 0.0,
        }
    return {
        "count": len(rows), "confusion_matrix": matrix, "classes": metrics,
        "accuracy": sum(cell["correct"] for cell in metrics.values()) / len(rows),
        "macro_f1": (sum(cell["f1"] for cell in metrics.values()) / len(classes)
                     if all(cell["support"] for cell in metrics.values()) else None),
    }


def progression(control, candidate, classes):
    small, large = (arm["classes"] for arm in (control, candidate))
    no_tumor, pituitary = (classes.index(label) for label in ("no_tumor", "pituitary"))
    old, new = (arm["confusion_matrix"][no_tumor] for arm in (control, candidate))
    delta = candidate["macro_f1"] - control["macro_f1"]
    checks = {
        "macro_f1_gain_at_least_0_02": round(delta, 12) >= 0.02,
        "two_additional_meningiomas_correct": large["meningioma"]["correct"] - small["meningioma"]["correct"] >= 2,
        "pituitary_precision_held": large["pituitary"]["precision"] >= small["pituitary"]["precision"],
        "pituitary_recall_held_with_a_correct_slice": (
            large["pituitary"]["correct"] > 0 and large["pituitary"]["recall"] >= small["pituitary"]["recall"]),
        "no_tumor_to_any_tumor_held": sum(new) - new[no_tumor] <= sum(old) - old[no_tumor],
        "no_tumor_to_pituitary_held": new[pituitary] <= old[pituitary],
    }
    return {"advance_384": all(checks.values()), "macro_f1_delta": delta, "checks": checks}


def compare(output):
    control, candidate = (read_json(output / str(size) / "validation.json") for size in SIZES)
    classes = control["class_order"]
    def metadata(row):
        return row["sample_id"], row["y_true"], row["source_long_axis_px"]

    if candidate["class_order"] != classes or [metadata(r) for r in control["rows"]] != [
            metadata(r) for r in candidate["rows"]]:
        raise ValueError("Validation IDs, labels, source dimensions or class order differ between arms")
    reports = {}
    for size, arm in zip(SIZES, (control, candidate), strict=True):
        results = classification_metrics(arm["rows"], classes)
        if [results["classes"][name]["support"] for name in classes] != [138, 31, 13, 180]:
            raise ValueError("Unexpected R01 validation class support")
        results["source_size_strata"] = {
            label: classification_metrics([r for r in arm["rows"] if (r["source_long_axis_px"] >= 384) == big], classes)
            for label, big in (("lt384", False), ("ge384", True))
        }
        reports[size] = results
    return {"scope": "Previously used BRISC development validation, patient independence unverified",
            "class_order": classes, "arms": reports, **progression(reports[224], reports[384], classes)}


def completed_fit(directory):
    fit = read_json(directory / "fit.json")
    if ([row["epoch"] for row in fit["history"]] != list(range(1, EPOCHS + 1))
            or file_hash(directory / "epoch_6.pt") != fit["checkpoint_sha256"]
            or file_hash(ROOT / "src/tfbi_hqml/data.py") != fit["data_source_sha256"]):
        raise ValueError(f"Cannot verify the completed fit in {directory}")
    return fit


def execute_pair(output, *, elapsed_before=0, resume=False):
    start = perf_counter()
    context = multiprocessing.get_context("spawn")
    for stage in ("fit", "evaluate"):
        for size in SIZES:
            directory = output / str(size)
            if resume and stage == "fit" and (directory / "fit.json").is_file():
                completed_fit(directory)
                print(f"Reusing the verified final checkpoint at {size}", flush=True)
                continue
            if resume and stage == "evaluate" and (directory / "validation.json").is_file():
                evaluation = read_json(directory / "validation.json")
                if file_hash(directory / "validation_predictions.csv") != evaluation["predictions_sha256"]:
                    raise ValueError(f"Saved validation predictions failed verification at {size}")
                continue
            limits = launch_check()
            if not all(limits["checks"].values()):
                raise RuntimeError(f"Resource gate failed before {stage} at {size}: {limits['checks']}")
            remaining = TIME_LIMIT - elapsed_before - (perf_counter() - start)
            if remaining <= 0:
                raise TimeoutError("The paired pilot reached the three-hour ceiling")
            worker = context.Process(target=run_arm, args=(stage, size, output))
            worker.start()
            try:
                worker.join(remaining)
                if worker.is_alive():
                    raise TimeoutError("The paired pilot reached the three-hour ceiling")
            finally:
                if worker.is_alive():
                    worker.kill()
                    worker.join()
            if worker.exitcode:
                raise RuntimeError(f"{stage} at {size} exited with code {worker.exitcode}")
            if sum(file.stat().st_size for file in output.rglob("*") if file.is_file()) > ARTIFACT_BUDGET:
                raise RuntimeError("The paired pilot exceeded its storage budget")
        if stage == "fit":
            starts = {read_json(output / str(size) / "fit.json")["initial_state_sha256"] for size in SIZES}
            if len(starts) != 1:
                raise ValueError("The two fitted models started from different states")
    report = compare(output)
    report["elapsed_seconds"] = elapsed_before + perf_counter() - start
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Completed comparison: {output / 'comparison.json'}", flush=True)


def interrupted_run(path):
    output = path.resolve()
    if output.parent != FUTURE_RUNS.resolve() or not output.name.startswith("resolution_r03_"):
        raise ValueError("Resume requires an existing R03 directory under experiments/future_runs")
    stop = output / "stopped.json"
    if not stop.is_file() or (output / "comparison.json").exists():
        raise ValueError("Only a stopped, unfinished R03 run can be resumed")
    launch = read_json(output / "launch.json")
    if launch["protocol_sha256"] != file_hash(ROOT / "docs/mri_resolution_pilot_protocol.md"):
        raise ValueError("The R01 protocol changed after the original launch")
    elapsed = read_json(stop).get("elapsed_seconds")
    if elapsed is None:
        elapsed = stop.stat().st_mtime - datetime.fromisoformat(launch["checked_at"]).timestamp()
    return output, elapsed + sum(read_json(p)["elapsed_seconds"] for p in output.glob("resume_*_stopped.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check resources without importing Torch")
    parser.add_argument("--resume", type=Path, help="Reuse completed stages of a stopped R03 run")
    args = parser.parse_args()
    limits = launch_check()
    print(json.dumps(limits, indent=2), flush=True)
    if not all(limits["checks"].values()):
        return 2
    if args.check_only:
        return 0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.resume:
        output, _ = interrupted_run(args.resume)
        record_name = f"resume_{stamp}"
    else:
        output = FUTURE_RUNS / f"resolution_r03_{stamp}"
        output.mkdir(parents=True, exist_ok=False)
        elapsed_before, record_name = 0, "launch"
    lock = output / "running.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(record_name + "\n")
    started = perf_counter()
    try:
        if args.resume:
            _, elapsed_before = interrupted_run(output)
        launch = {**limits, "python": sys.version,
                  "preflight_sha256": file_hash(PREFLIGHT),
                  "protocol_sha256": file_hash(ROOT / "docs/mri_resolution_pilot_protocol.md"),
                  "runner_sha256": file_hash(Path(__file__)), "prior_elapsed_seconds": elapsed_before}
        (output / f"{record_name}.json").write_text(json.dumps(launch, indent=2) + "\n", encoding="utf-8")
        execute_pair(output, elapsed_before=elapsed_before, resume=bool(args.resume))
    except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
        stop = output / (f"{record_name}_stopped.json" if args.resume else "stopped.json")
        event = {"reason": str(error) or type(error).__name__, "elapsed_seconds": perf_counter() - started}
        stop.write_text(json.dumps(event, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        lock.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
