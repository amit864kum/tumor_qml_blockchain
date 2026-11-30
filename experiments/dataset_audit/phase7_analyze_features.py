"""Verify Phase 7 development artifacts and summarize paired head comparisons."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import torch

from .phase7_fixed_features import (
    CLASS_ORDER, PARAMETERS, SEEDS, THREADS, all_metrics, make_head, sha256, verify_source,
)


COMPARISONS = (("Q4", "C4"), ("MLP4", "C4"), ("MLP8", "MLP4"), ("Fourier4", "C4"))


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def paired(target, candidate, reference):
    better = (candidate == target) & (reference != target)
    worse = (candidate != target) & (reference == target)
    return {
        "corrected": int(better.sum()), "new_errors": int(worse.sum()),
        "by_reference_class": {
            label: {"corrected": int(better[target == index].sum()),
                    "new_errors": int(worse[target == index].sum())}
            for index, label in enumerate(CLASS_ORDER)
        },
    }


def average(values):
    return {"mean": mean(values), "sd": stdev(values), "seeds": values}


def verify_run(folder, batch, labels, mode, model, expected):
    path = folder / f"{mode}_predictions.csv"
    predictions = rows(path)
    if len(predictions) != len(labels):
        raise ValueError("Prediction rows do not cover the development partition")
    ids = [row["sample_id"] for row in predictions]
    if ids != batch["sample_ids"] or [row["reference"] for row in predictions] != labels:
        raise ValueError("Prediction IDs or labels differ from the cached cohort")
    saved = torch.tensor([[float(row[f"logit_{label}"]) for label in CLASS_ORDER] for row in predictions])
    ranks = saved.argmax(1)
    if ranks.tolist() != [CLASS_ORDER.index(row["top_rank"]) for row in predictions]:
        raise ValueError("Saved top ranks disagree with logits")
    if not torch.isfinite(saved).all() or all_metrics(batch["target"], ranks) != expected:
        raise ValueError("Invalid logits or mismatched metrics")
    actual = model(batch["features"])
    torch.testing.assert_close(actual, saved, atol=1e-6, rtol=1e-6)
    return ranks, float((actual - saved).abs().max())


@torch.no_grad()
def analyze(directory):
    verify_source()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    run = json.loads((directory / "results.json").read_text())
    cache = torch.load(directory / "cached_features.pt", map_location="cpu", weights_only=True)
    data = cache["data"]
    membership = rows(directory / "development_membership.csv")
    cohorts = {split: [row for row in membership if row["split"] == split] for split in ("train", "validation")}
    if (len(membership) != sum(len(rows) for rows in cohorts.values())
            or len({row["sample_id"] for row in membership}) != len(membership)):
        raise ValueError("Invalid development membership")
    if {row["recorded_group"] for row in cohorts["train"]} & {
        row["recorded_group"] for row in cohorts["validation"]
    }:
        raise ValueError("Recorded group crosses the development partitions")
    for split, batch in data.items():
        if ([row["sample_id"] for row in cohorts[split]] != batch["sample_ids"]
                or [CLASS_ORDER.index(row["reference"]) for row in cohorts[split]] != batch["target"].tolist()):
            raise ValueError("Cache differs from the development membership")

    results = {(row["variant"], row["seed"]): row for row in run["runs"]}
    if set(results) != {(arm, seed) for arm in PARAMETERS for seed in SEEDS} or len(run["runs"]) != len(results):
        raise ValueError("Incomplete or duplicate fits")
    target = data["validation"]["target"]
    scores = {}
    plane_errors = {}
    head_validation_ms = {}
    max_difference = 0.0
    for (arm, seed), result in results.items():
        folder = directory / f"{arm}_seed{seed}"
        model = make_head(arm, seed).eval()
        model.load_state_dict(torch.load(folder / "head.pt", map_location="cpu", weights_only=True)["state_dict"])
        for split, batch in data.items():
            ranks, difference = verify_run(folder, batch, [row["reference"] for row in cohorts[split]],
                                           split, model, result[split])
            max_difference = max(max_difference, difference)
            if split == "validation":
                scores[arm, seed] = ranks
        # Reuse a warmed head on exactly the same cached validation batch.
        durations = []
        for _ in range(7):
            start = perf_counter()
            model(data["validation"]["features"])
            durations.append((perf_counter() - start) * 1000)
        head_validation_ms[arm, seed] = median(durations)
        meningioma = [Counter() for _ in CLASS_ORDER]
        for row, predicted in zip(cohorts["validation"], scores[arm, seed].tolist()):
            if row["reference"] == "meningioma":
                meningioma[predicted][row["plane"]] += 1
        plane_errors[f"{arm}_seed{seed}"] = {
            label: dict(counts) for label, counts in zip(CLASS_ORDER, meningioma)
        }

    summary = {}
    for arm in PARAMETERS:
        values = [results[arm, seed] for seed in SEEDS]
        val = [row["validation"] for row in values]
        summary[arm] = {
            "train_accuracy": average([row["train"]["accuracy"] for row in values]),
            **{name: average([row[name] for row in val])
               for name in ("accuracy", "balanced_accuracy", "macro_f1", "no_tumor_ranked_tumor")},
            "validation_classes": {
                label: {name: average([row["class_metrics"][label][name] for row in val])
                        for name in ("precision", "recall", "f1", "true_positive", "predicted")}
                for label in CLASS_ORDER
            },
            "fit_wall_seconds": average([row["fit_wall_seconds"] for row in values]),
            "fit_cpu_seconds": average([row["fit_cpu_seconds"] for row in values]),
            "validation_head_ms": average([head_validation_ms[arm, key] for key in SEEDS]),
        }
    return {
        "scope": "paired_filtered_BRISC_development_slices_only",
        "verified_prediction_tables": 2 * len(results),
        "max_head_replay_logit_difference": max_difference,
        "cache_sha256": sha256(directory / "cached_features.pt"),
        "results_sha256": sha256(directory / "results.json"),
        "arms": summary,
        "paired_validation": {
            f"{arm}_vs_{control}": {
                str(seed): paired(target, scores[arm, seed], scores[control, seed]) for seed in SEEDS
            }
            for arm, control in COMPARISONS
        },
        "meningioma_validation_rank_by_true_plane": plane_errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    options = parser.parse_args()
    result = analyze(options.directory)
    with (options.directory / "analysis.json").open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write("\n")
    print(f"Verified {result['verified_prediction_tables']} development prediction tables.")


if __name__ == "__main__":
    main()
