"""Run and verify the nine E02 development runs sequentially from the workspace root."""

import importlib.util
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


def load_local(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_status(path, status):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-queue", action="store_true")
    parser.add_argument("--dataloader-workers", type=int)
    args = parser.parse_args()
    if args.dataloader_workers is not None and args.dataloader_workers < 0:
        parser.error("--dataloader-workers must be nonnegative")
    config = Path("config.yaml")
    manifest = Path("data/splits/brisc_grouped_v3_e02_masks.csv")
    data_root = Path("data/raw/brisc2025/brisc2025")
    approval_path = Path("data/manifests/perturbation_review.json")
    tracker = load_local("tracker", "experiments/manage_experiments.py")
    results = load_local("results", "TFBI_HQML_Results_07/results/build_results.py")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if approval.get("approved") is not True or approval["manifest_sha256"] != tracker.sha256(manifest):
        raise ValueError("The E02 manifest and perturbation approval must match")
    if approval["config_sha256"] != tracker.sha256(config):
        raise ValueError("The E02 config and perturbation approval must match")
    manifest_rows = results.validate_manifest(manifest)
    output = Path("data/e02")
    state_path = output / "queue_status.json"
    if state_path.exists() and not args.resume_queue:
        raise FileExistsError("An E02 queue already exists. Review its state before retrying.")

    runs = []
    for seed in (17, 29, 53):
        for variant in ("M7", "M8", "M8-aug-ce-only"):
            tag = variant if variant != "M8-aug-ce-only" else "M8_aug_ce_only"
            run_id = f"resnet50_{tag}_seed{seed}"
            base = Path("data/controls") if variant == "M8-aug-ce-only" else Path("experiments/runs")
            runs.append({
                "run_id": run_id, "seed": seed, "variant": variant,
                "path": (base / run_id).as_posix(), "status": "QUEUED",
            })
    identity = {key: approval[key] for key in ("manifest_sha256", "config_sha256")}
    if args.resume_queue:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if any(state[key] != value for key, value in identity.items()):
            raise ValueError("Queue provenance changed")
        keys = ("run_id", "seed", "variant", "path")
        if [{key: r[key] for key in keys} for r in state["runs"]] != [
            {key: r[key] for key in keys} for r in runs
        ]:
            raise ValueError("Queue run matrix changed")
        runs = state["runs"]
        if state["status"] == "ALL_NINE_VALIDATION_RUNS_VERIFIED":
            raise ValueError("E02 queue is already complete")
        state.update(status="RUNNING", resumed_utc=utc_now())
    else:
        if any(Path(r["path"]).exists() for r in runs):
            raise FileExistsError("An E02 run directory already exists")
        state = {"status": "RUNNING", "started_utc": utc_now(), **identity, "runs": runs}
    write_status(state_path, state)

    for run in runs:
        if run["status"] == "VERIFIED_VALIDATION":
            continue
        directory = Path(run["path"])
        is_control = run["variant"] == "M8-aug-ce-only"
        run.update(status="RUNNING", started_utc=utc_now())
        if args.dataloader_workers is not None:
            run["dataloader_workers"] = args.dataloader_workers
        write_status(state_path, state)
        try:
            complete = all((directory / name).is_file() for name in (
                "history.json", "best_validation_predictions.csv", "best_validation_metrics.json",
                "best.pt", "run_spec.json",
            ))
            if not complete:
                resume = (directory / "last_epoch.pt").is_file()
                if (directory / "best.pt").exists() and not resume:
                    raise ValueError("Archive the interrupted run before retrying without recovery state")
                if is_control:
                    directory.mkdir(parents=True, exist_ok=True)
                elif not resume:
                    tracker.prepare(run["run_id"], config, manifest, data_root)
                command = [
                    sys.executable, "-u", "-m", "tfbi_hqml.train", "--config", str(config),
                    "--manifest", str(manifest), "--data-root", str(data_root),
                    "--backbone", "resnet50", "--variant", run["variant"],
                    "--seed", str(run["seed"]), "--verify-hashes", "--run-dir", str(directory),
                    "--perturbation-review", str(approval_path), "--save-last-epoch",
                ]
                if resume:
                    command.append("--resume")
                if args.dataloader_workers is not None:
                    command.extend(("--dataloader-workers", str(args.dataloader_workers)))
                with (directory / "training.log").open("a", encoding="utf-8") as log:
                    log.write(f"\n{utc_now()} {'Resuming' if resume else 'Starting'} training\n")
                    log.flush()
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not is_control:
                tracker.sync(run["run_id"], config, manifest)
            history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
            checkpoint = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
            for key, expected in (
                ("manifest_sha256", state["manifest_sha256"]), ("config_sha256", state["config_sha256"]),
                ("variant", run["variant"]), ("seed", run["seed"]), ("epoch", history["best_epoch"]),
                ("include_consistency", not is_control),
                ("perturbation_review_sha256", tracker.sha256(approval_path)),
            ):
                if checkpoint.get(key) != expected:
                    raise ValueError(f"Checkpoint provenance mismatch: {key}")
            rows, y, probabilities = results.load_prediction_table(directory / "best_validation_predictions.csv")
            results.validate_rows_against_manifest(rows, manifest_rows, "validation")
            metrics = results.probabilities_metrics(y, probabilities)
            results.evidence_equal(metrics, json.loads(
                (directory / "best_validation_metrics.json").read_text(encoding="utf-8")
            ))
            run.update(status="VERIFIED_VALIDATION", finished_utc=utc_now(),
                       epochs=len(history["epochs"]), best_epoch=history["best_epoch"],
                       macro_f1=metrics["macro_f1"], accuracy=metrics["accuracy"],
                       pituitary_recall=metrics["classes"]["pituitary"]["recall"],
                       checkpoint_sha256=tracker.sha256(directory / "best.pt"))
            run.pop("error", None)
            print(f'{run["run_id"]} verified: validation macro-F1 {run["macro_f1"]:.4f}', flush=True)
        except Exception as exc:
            run.update(status="FAILED", finished_utc=utc_now(), error=str(exc))
            state["status"] = "FAILED"
            write_status(state_path, state)
            raise
        write_status(state_path, state)
    state.update(status="ALL_NINE_VALIDATION_RUNS_VERIFIED", finished_utc=utc_now())
    comparison = load_local("comparison", "data/e02/compare_validation.py")
    write_status(output / "validation_comparison.json", comparison.compare(state, manifest))
    write_status(state_path, state)


if __name__ == "__main__":
    main()
