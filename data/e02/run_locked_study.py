"""Evaluate the nine verified minimum-study runs under a frozen test record."""

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

from tfbi_hqml.evaluate import STRESS_SETTINGS
from tfbi_hqml.robustness import compare as compare_robustness


def load_local(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    root = Path("data/e03")
    root.mkdir(exist_ok=True)
    results = load_local("results", "TFBI_HQML_Results_07/results/build_results.py")
    development = load_local("development", "data/e02/compare_validation.py")
    manifest = Path("data/splits/brisc_grouped_v3_e02_masks.csv")
    queue = json.loads(Path("data/e02/queue_status.json").read_text())
    comparison = development.compare(queue, manifest)
    if results.sha(Path("config.yaml")) != queue["config_sha256"]:
        raise ValueError("Configuration changed since development")
    review = json.loads((root / "stress_review.json").read_text())
    if (review.get("approved") is not True
            or review["manifest_sha256"] != queue["manifest_sha256"]
            or review["settings"] != list(STRESS_SETTINGS)):
        raise ValueError("Stress review does not match this evaluation")
    authorization = Path("data/manifests/test_selection_record.json")
    evaluator_source = Path("src/tfbi_hqml/evaluate.py")
    evaluator_command = [sys.executable, "-u", "-m", "tfbi_hqml.evaluate"]
    if authorization.exists():
        prior = json.loads(authorization.read_text())
        if results.sha(evaluator_source) != prior["evaluator_sha256"]:
            evaluator_source = Path("data/e03/frozen_evaluate.py")
            evaluator_command = [sys.executable, "-u", "data/e02/run_frozen_evaluation.py"]
            if results.sha(evaluator_source) != prior["evaluator_sha256"]:
                raise ValueError("Frozen evaluator source changed")
    record = {
        "manifest_sha256": queue["manifest_sha256"], "config_sha256": queue["config_sha256"],
        "preselected_run_ids": [run["run_id"] for run in queue["runs"]],
        "checkpoint_sha256_by_run": {run["run_id"]: run["checkpoint_sha256"]
                                     for run in queue["runs"]},
        "stress_settings": list(STRESS_SETTINGS), "locked_before_test": True,
        "reviewer": "Codex, automated technical review delegated by the user",
        "human_review_performed": False,
        "signed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "authorization_basis": "User requested completion of the project on 2026-11-19.",
        "study_scope": "Nine ResNet-50 runs, seeds 17, 29, 53, M7/M8/control.",
        "scope_decision": (
            "Complete the protocol's minimum first study. Defer expansion to 72 runs "
            "given CPU runtime, repeated interruptions, unverified patient identities, "
            "and negative M8-minus-M7 validation differences at all three seeds."
        ),
        "primary": "Clean internal-test M8 minus M7 macro-F1 per seed and mean difference.",
        "secondary": "Control drop minus M8 drop for every frozen stressor and seed.",
        "bootstrap": {"unit": "audited leakage group", "replicates": 2000, "seed": 20261105,
                      "interval": "95% percentile, descriptive, unadjusted secondary intervals"},
        "development_evidence": comparison,
        "stress_review_sha256": results.sha(root / "stress_review.json"),
        "evaluator_sha256": results.sha(evaluator_source),
        "limitations": [
            "Patient independence remains unverified.",
            "Technical review is automated and has no clinical expert attestation.",
            "External validation, held-out attention-mask evaluation, clinical information "
            "retrieval, other backbones and factorial ablations are outside this minimum study.",
        ],
    }
    if authorization.exists():
        prior = json.loads(authorization.read_text())
        for key in ("manifest_sha256", "config_sha256", "preselected_run_ids",
                    "checkpoint_sha256_by_run", "stress_settings", "stress_review_sha256",
                    "evaluator_sha256"):
            if record[key] != prior[key]:
                raise ValueError(f"Frozen evaluation selection changed: {key}")
        record = prior
    else:
        with authorization.open("x") as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
    rows = results.validate_manifest(manifest)
    status_path = root / "queue_status.json"
    status = {"status": "RUNNING", "authorization_sha256": results.sha(authorization),
              "evaluations": []}
    scores = {}
    for run in queue["runs"]:
        conditions = ("clean",) if run["variant"] == "M7" else ("clean", *STRESS_SETTINGS)
        for condition in conditions:
            directory = root / "evaluations" / run["run_id"] / condition
            metadata = directory / "evaluation.json"
            if directory.exists() and not metadata.is_file():
                raise ValueError(f"Partial evaluation needs inspection: {directory}")
            if not metadata.is_file():
                command = [
                    *evaluator_command,
                    "--config", "config.yaml", "--manifest", str(manifest),
                    "--data-root", "data/raw/brisc2025/brisc2025",
                    "--checkpoint", str(Path(run["path"]) / "best.pt"),
                    "--out-dir", str(directory), "--split", "test", "--stress", condition,
                    "--unlock-final-test", "--test-authorization", str(authorization),
                ]
                subprocess.run(command, check=True)
            meta = json.loads(metadata.read_text())
            expected = {
                "run_id": run["run_id"], "variant": run["variant"], "seed": run["seed"],
                "split": "test", "stress": condition,
                "manifest_sha256": queue["manifest_sha256"],
                "config_sha256": queue["config_sha256"],
                "checkpoint_sha256": run["checkpoint_sha256"],
                "authorization_sha256": status["authorization_sha256"],
                "predictions_sha256": results.sha(directory / "predictions.csv"),
            }
            if any(meta.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Evaluation provenance mismatch: {directory}")
            prediction_rows, truth, probabilities = results.load_prediction_table(
                directory / "predictions.csv"
            )
            results.validate_rows_against_manifest(prediction_rows, rows, "test")
            metrics = results.probabilities_metrics(truth, probabilities)
            results.evidence_equal(metrics, json.loads((directory / "metrics.json").read_text()))
            scores[run["seed"], run["variant"], condition] = (
                prediction_rows, truth, probabilities, metrics
            )
            status["evaluations"].append({
                **expected, "macro_f1": metrics["macro_f1"], "n": metrics["n"],
                "clipping_rate": meta["clipping_rate"],
                "evaluation_wall_time_seconds": meta["evaluation_wall_time_seconds"],
                "model_parameter_count": meta["model_parameter_count"],
            })
            write_json(status_path, status)
            print(f"Verified {run['run_id']} {condition}: {metrics['macro_f1']:.4f}", flush=True)
    primary = []
    secondary = []
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    for run in queue["runs"]:
        predicted, truth, probabilities, metrics = scores[run["seed"], run["variant"], "clean"]
        results.save_figures(figures, run["run_id"], "test", metrics, truth, probabilities)
    for seed in (17, 29, 53):
        left, y_left, p_left, _ = scores[seed, "M8", "clean"]
        right, y_right, p_right, _ = scores[seed, "M7", "clean"]
        if [(r["sample_id"], r["group_id"], r["y_true"]) for r in left] != [
                (r["sample_id"], r["group_id"], r["y_true"]) for r in right]:
            raise ValueError("Primary comparison prediction pairing differs")
        delta, lower, upper = results.paired_bootstrap(
            p_left, y_left, p_right, y_right, [r["group_id"] for r in left], 2000, 20261105
        )
        primary.append({"seed": seed, "M8_minus_M7": delta, "paired_ci95": [lower, upper]})
        for condition in STRESS_SETTINGS:
            base = root / "evaluations"
            paths = (
                base / f"resnet50_M8_seed{seed}" / "clean",
                base / f"resnet50_M8_seed{seed}" / condition,
                base / f"resnet50_M8_aug_ce_only_seed{seed}" / "clean",
                base / f"resnet50_M8_aug_ce_only_seed{seed}" / condition,
            )
            secondary.append(compare_robustness(paths))
    report = {
        "status": "ALL_33_TEST_EVALUATIONS_VERIFIED",
        "authorization_sha256": status["authorization_sha256"],
        "primary_per_seed": primary,
        "primary_mean_delta": mean(row["M8_minus_M7"] for row in primary),
        "primary_delta_sample_sd": stdev(row["M8_minus_M7"] for row in primary),
        "robustness": secondary, "evaluations": status["evaluations"],
        "limitations": record["limitations"],
    }
    write_json(root / "test_comparison.json", report)
    status["status"] = report["status"]
    write_json(status_path, status)
    print("All locked evaluations and comparisons verified.", flush=True)


if __name__ == "__main__":
    main()
