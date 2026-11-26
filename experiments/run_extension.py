"""Resumable 72-cell validation-only extension, explicitly exploratory after test exposure."""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tfbi_hqml.research_io import digest, exclusive_lock, write_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/extensions"
CONFIG = ROOT / "config.yaml"
MANIFEST = ROOT / "data/splits/brisc_grouped_v3_e02_masks.csv"
DATA = ROOT / "data/raw/brisc2025/brisc2025"
REVIEW = ROOT / "data/manifests/perturbation_review.json"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def local_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_run(run, state):
    import torch
    tracker = local_module("extension_tracker", ROOT / "experiments/manage_experiments.py")
    tracker.sync(run["run_id"], CONFIG, MANIFEST, show_status=False)
    directory = ROOT / run["path"]
    history = json.loads((directory / "history.json").read_text())
    checkpoint = torch.load(directory / "best.pt", weights_only=True, map_location="cpu")
    for key, expected in (("backbone", run["backbone"]), ("variant", run["variant"]),
                          ("seed", run["seed"]), ("config_sha256", state["config_sha256"]),
                          ("manifest_sha256", state["manifest_sha256"]), ("pretrained", True)):
        if checkpoint.get(key) != expected:
            raise ValueError("Checkpoint mismatch: " + key)
    metrics = json.loads((directory / "best_validation_metrics.json").read_text())
    if history["epochs"][-1]["epoch"] < 50 and history["epochs"][-1]["epoch"] - history["best_epoch"] < 7:
        raise ValueError("Run did not finish its full stopping rule")
    return {"status": "VERIFIED_VALIDATION", "checkpoint_sha256": digest(directory / "best.pt"),
            "best_epoch": history["best_epoch"], "epochs": len(history["epochs"]),
            "validation_macro_f1": metrics["macro_f1"], "verified_utc": now()}


def initialize():
    if (OUTPUT / "queue_status.json").exists():
        raise FileExistsError("Extension already initialized; use --run or --status")
    review = json.loads(REVIEW.read_text())
    identity = {"config_sha256": digest(CONFIG), "manifest_sha256": digest(MANIFEST)}
    if review.get("approved") is not True or any(review[k] != v for k,v in identity.items()):
        raise ValueError("Original training review must match")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    snapshot = OUTPUT / "source_snapshot/tfbi_hqml"
    snapshot.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for source in sorted((ROOT / "src/tfbi_hqml").glob("*.py")):
        target = snapshot / source.name
        shutil.copyfile(source, target)
        hashes[str(target.relative_to(ROOT))] = digest(target)
    state = {"status": "READY", "created_utc": now(), **identity,
             "perturbation_review_sha256": digest(REVIEW), "source_snapshot_sha256": hashes,
             "scope": "Exploratory extension after internal test exposure; validation-only training and selection",
             "test_access_enabled": False, "human_review_performed": False, "runs": []}
    for backbone in ("efficientnet_b0", "mobilenet_v2", "resnet50"):
        for seed in (17, 29, 53):
            for variant in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8"):
                run_id = f"{backbone}_{variant}_seed{seed}"
                run = {"run_id": run_id, "backbone": backbone, "seed": seed, "variant": variant,
                       "path": f"experiments/runs/{run_id}", "status": "QUEUED"}
                if (ROOT / run["path"] / "history.json").exists():
                    run.update(verify_run(run, state), reused_from_minimum_study=True)
                state["runs"].append(run)
    write_json(OUTPUT / "queue_status.json", state)
    return state


def execute(state):
    tracker = local_module("extension_tracker", ROOT / "experiments/manage_experiments.py")
    state.update(status="RUNNING", resumed_utc=now(), runner_pid=os.getpid())
    write_json(OUTPUT / "queue_status.json", state)
    try:
        for run in state["runs"]:
            for path, expected in state["source_snapshot_sha256"].items():
                if digest(ROOT / path) != expected:
                    raise ValueError("Frozen extension source changed")
            if (digest(CONFIG) != state["config_sha256"] or digest(MANIFEST) != state["manifest_sha256"]
                    or digest(REVIEW) != state["perturbation_review_sha256"]):
                raise ValueError("Extension inputs changed")
            if run["status"] == "VERIFIED_VALIDATION":
                if digest(ROOT / run["path"] / "best.pt") != run["checkpoint_sha256"]:
                    raise ValueError("Verified checkpoint changed")
                continue
            directory = ROOT / run["path"]
            if not (directory / "run_spec.json").exists():
                tracker.prepare(run["run_id"], CONFIG, MANIFEST, DATA, show_command=False)
            for attempt in range(2):
                run.update(status="RUNNING", started_utc=now(), attempt=attempt+1)
                state["current_run"] = run["run_id"]
                write_json(OUTPUT / "queue_status.json", state)
                complete = all((directory / name).exists() for name in (
                    "best.pt", "history.json", "best_validation_predictions.csv", "best_validation_metrics.json"))
                if not complete:
                    command = [sys.executable, "-u", "-m", "tfbi_hqml.train", "--config", str(CONFIG),
                        "--manifest", str(MANIFEST), "--data-root", str(DATA), "--run-dir", str(directory),
                        "--backbone", run["backbone"], "--variant", run["variant"], "--seed", str(run["seed"]),
                        "--perturbation-review", str(REVIEW), "--verify-hashes", "--save-last-epoch", "--dataloader-workers", "0"]
                    resume = (directory / "last_epoch.pt").is_file()
                    if resume:
                        command.append("--resume")
                    log_path = directory / "training.log"
                    action = "Resuming from checkpoint" if resume else "Starting training"
                    print(f"{action}: {run['run_id']} (attempt {attempt + 1}/2). Log: {log_path}", flush=True)
                    environment = dict(os.environ, PYTHONPATH=str(OUTPUT / "source_snapshot"),
                                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
                    with log_path.open("a", encoding="utf-8") as log:
                        completed = subprocess.run(command, cwd=ROOT, env=environment,
                                                   stdout=log, stderr=subprocess.STDOUT)
                    if completed.returncode:
                        run["last_exit_code"] = completed.returncode
                        if attempt == 0:
                            continue
                        raise RuntimeError(f"Training failed twice for {run['run_id']} (exit code {completed.returncode}). See {log_path}")
                run.update(verify_run(run, state))
                break
            write_json(OUTPUT / "queue_status.json", state)
            verified = sum(item["status"] == "VERIFIED_VALIDATION" for item in state["runs"])
            print(f"Verified {verified}/{len(state['runs'])}: {run['run_id']} (validation macro-F1 {run['validation_macro_f1']:.4f})", flush=True)
        state.update(status="ALL_72_VALIDATION_RUNS_VERIFIED", finished_utc=now())
        state.pop("current_run", None)
    except BaseException as exc:
        state.update(status="INTERRUPTED_OR_FAILED", error=str(exc), stopped_utc=now())
        raise
    finally:
        state["verified_runs"] = sum(r["status"] == "VERIFIED_VALIDATION" for r in state["runs"])
        write_json(OUTPUT / "queue_status.json", state)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    for option in ("init", "run", "status"):
        commands.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    if args.init or args.run:
        with exclusive_lock(OUTPUT / "training_queue.lock"):
            state = initialize() if args.init else json.loads((OUTPUT / "queue_status.json").read_text())
            if args.run:
                execute(state)
    else:
        state = json.loads((OUTPUT / "queue_status.json").read_text())
    display = {"status": state["status"], "total_runs": len(state["runs"]),
               "verified": sum(r["status"] == "VERIFIED_VALIDATION" for r in state["runs"]),
               "current_run": state.get("current_run")}
    if args.status:
        live = local_module("live_project_status", ROOT / "experiments/project_status.py").collect(ROOT)
        display.update(status=live["training_status"], recorded_status=state["status"],
                       queue_lock_held=live["queue_lock_held"])
    print(json.dumps(display, indent=2))


if __name__ == "__main__":
    main()
