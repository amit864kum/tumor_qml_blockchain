"""Export validation figures from completed, verified E02 runs."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    spec = importlib.util.spec_from_file_location(
        "results", "TFBI_HQML_Results_07/results/build_results.py"
    )
    results = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(results)
    queue = json.loads(Path("data/e02/queue_status.json").read_text())
    manifest = Path("data/splits/brisc_grouped_v3_e02_masks.csv")
    if digest(manifest) != queue["manifest_sha256"]:
        raise ValueError("Manifest differs from the study queue")
    manifest_rows = results.validate_manifest(manifest)
    output = Path("data/e02/validation_figures")
    output.mkdir(exist_ok=True)
    verified = [r for r in queue["runs"] if r["status"] == "VERIFIED_VALIDATION"]
    evidence = []
    for run in verified:
        directory = Path(run["path"])
        checkpoint = directory / "best.pt"
        if digest(checkpoint) != run["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed for {run['run_id']}")
        predictions = directory / "best_validation_predictions.csv"
        rows, truth, probabilities = results.load_prediction_table(predictions)
        results.validate_rows_against_manifest(rows, manifest_rows, "validation")
        metrics = results.probabilities_metrics(truth, probabilities)
        results.evidence_equal(
            metrics, json.loads((directory / "best_validation_metrics.json").read_text())
        )
        results.save_figures(output, run["run_id"], "validation", metrics, truth, probabilities)
        history = json.loads((directory / "history.json").read_text())
        if any(history[key] != queue[key] for key in ("manifest_sha256", "config_sha256")):
            raise ValueError("Training history provenance differs")
        epochs = history["epochs"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        axes[0].plot([e["epoch"] for e in epochs], [e["train_loss"] for e in epochs])
        axes[0].set(xlabel="Epoch", ylabel="Training loss")
        axes[1].plot([e["epoch"] for e in epochs], [e["validation_macro_f1"] for e in epochs])
        axes[1].axvline(history["best_epoch"], color="#c45b32", linestyle="--", label="Selected epoch")
        axes[1].set(xlabel="Epoch", ylabel="Validation macro-F1", ylim=(0, 1))
        axes[1].legend()
        fig.suptitle(run["run_id"])
        fig.tight_layout()
        fig.savefig(output / f"{run['run_id']}_learning.png", dpi=180)
        plt.close(fig)
        evidence.append({
            "run_id": run["run_id"], "checkpoint_sha256": run["checkpoint_sha256"],
            "predictions_sha256": digest(predictions), "n_validation": len(rows),
            "macro_f1": metrics["macro_f1"],
        })

    core = {(r["seed"], r["variant"]): r for r in verified}
    seeds = [s for s in (17, 29, 53) if (s, "M7") in core and (s, "M8") in core]
    if seeds:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7))
        positions = np.arange(len(seeds))
        classical = np.array([core[s, "M7"]["macro_f1"] for s in seeds])
        quantum = np.array([core[s, "M8"]["macro_f1"] for s in seeds])
        axes[0].bar(positions - 0.18, classical, width=0.36, label="M7 classical", color="#287891")
        axes[0].bar(positions + 0.18, quantum, width=0.36, label="M8 quantum", color="#cd7046")
        axes[0].set(xticks=positions, xticklabels=seeds, xlabel="Training seed",
                    ylabel="Validation macro-F1", ylim=(0, 1))
        axes[0].legend()
        axes[1].bar(positions, quantum - classical, color="#725b99")
        axes[1].axhline(0, color="#333333", linewidth=0.8)
        axes[1].set(xticks=positions, xticklabels=seeds, xlabel="Training seed",
                    ylabel="M8 minus M7 validation macro-F1")
        fig.suptitle("ResNet-50 development validation · 381 images")
        fig.tight_layout()
        fig.savefig(output / "M7_M8_validation_comparison.png", dpi=180)
        plt.close(fig)
    report = {
        "split": "validation", "manifest_sha256": queue["manifest_sha256"],
        "config_sha256": queue["config_sha256"], "runs": evidence,
        "pending_runs": [r["run_id"] for r in queue["runs"] if r["status"] != "VERIFIED_VALIDATION"],
        "scope": "Development validation. Technical automated verification. Patient independence unverified.",
    }
    (output / "figure_provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.make_archive(str(output), "zip", output)
    print(f"Exported {len(verified)} verified runs to {output} and {output}.zip")


if __name__ == "__main__":
    main()
