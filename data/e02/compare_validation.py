"""Summarize the nine verified E02 runs without opening locked-test data."""

import csv
import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean, stdev


ARMS = ("M7", "M8", "M8-aug-ce-only")
SEEDS = (17, 29, 53)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def compare(queue, manifest):
    if queue["status"] != "ALL_NINE_VALIDATION_RUNS_VERIFIED":
        raise ValueError("E02 comparison requires all nine verified validation runs")
    if digest(manifest) != queue["manifest_sha256"]:
        raise ValueError("The comparison manifest differs from the E02 queue")
    validation = {
        row["sample_id"]: (row["leakage_group_id"], row["class_label"])
        for row in read_csv(manifest) if row["final_split"] == "validation"
    }
    classes = ("glioma", "meningioma", "pituitary", "no_tumor")
    runs = {(run["seed"], run["variant"]): run for run in queue["runs"]}
    if len(queue["runs"]) != 9 or runs.keys() != {(seed, arm) for seed in SEEDS for arm in ARMS}:
        raise ValueError("Unexpected E02 seed or arm coverage")
    for run in runs.values():
        directory = Path(run["path"])
        history = json.loads((directory / "history.json").read_text(encoding="utf-8"))
        if (
            run["status"] != "VERIFIED_VALIDATION"
            or history["variant"] != run["variant"] or history["training_seed"] != run["seed"]
            or history["manifest_sha256"] != queue["manifest_sha256"]
            or history["config_sha256"] != queue["config_sha256"]
            or digest(directory / "best.pt") != run["checkpoint_sha256"]
        ):
            raise ValueError(f'Unverified or mismatched run {run["run_id"]}')
        predictions = read_csv(directory / "best_validation_predictions.csv")
        ids = {row["sample_id"]: (row["group_id"], classes[int(row["y_true"])]) for row in predictions}
        if len(ids) != len(predictions) or ids != validation:
            raise ValueError(f'Validation sample mismatch for {run["run_id"]}')
        truth = Counter(int(row["y_true"]) for row in predictions)
        predicted = Counter(int(row["y_pred"]) for row in predictions)
        correct = Counter(int(row["y_true"]) for row in predictions if row["y_true"] == row["y_pred"])
        score = mean(2 * correct[k] / (truth[k] + predicted[k]) for k in range(len(classes)))
        if not isclose(score, run["macro_f1"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f'Validation metric mismatch for {run["run_id"]}')

    per_seed = []
    for seed in SEEDS:
        classical, quantum, control = (runs[seed, arm]["macro_f1"] for arm in ARMS)
        per_seed.append({
            "seed": seed, "M7": classical, "M8": quantum, "M8_aug_ce_only": control,
            "M8_minus_M7": quantum - classical, "M8_minus_aug_ce_only": quantum - control,
        })
    return {
        "split": "validation",
        "n_samples": len(validation),
        "manifest_sha256": queue["manifest_sha256"],
        "config_sha256": queue["config_sha256"],
        "per_seed_macro_f1": per_seed,
        "summary": {
            key: {"mean": mean(row[key] for row in per_seed),
                  "sample_sd": stdev(row[key] for row in per_seed)}
            for key in ("M7", "M8", "M8_aug_ce_only", "M8_minus_M7", "M8_minus_aug_ce_only")
        },
    }


def main():
    directory = Path("data/e02")
    queue = json.loads((directory / "queue_status.json").read_text(encoding="utf-8"))
    report = compare(queue, Path("data/splits/brisc_grouped_v3_e02_masks.csv"))
    report_path = directory / "validation_comparison.json"
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(report_path)


if __name__ == "__main__":
    main()
