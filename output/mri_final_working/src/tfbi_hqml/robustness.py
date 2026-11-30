"""Compare M8 and its augmentation-only control using paired group resampling."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .data import CLASS_IDS
from .evaluate import STRESS_SETTINGS
from .train import AUGMENTATION_CONTROL


def load_evaluation(directory):
    record = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    content = (directory / "predictions.csv").read_bytes()
    if hashlib.sha256(content).hexdigest() != record["predictions_sha256"]:
        raise ValueError(f"Prediction digest mismatch: {directory}")
    rows = {}
    for row in csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline="")):
        sample, group = row["sample_id"], row["group_id"]
        truth, prediction = int(row["y_true"]), int(row["y_pred"])
        probs = np.array([float(row[f"p_{name}"]) for name in CLASS_IDS])
        if (
            not sample or not group or sample in rows
            or truth not in CLASS_IDS.values() or prediction not in CLASS_IDS.values()
            or not np.all(np.isfinite(probs) & (probs >= 0) & (probs <= 1))
            or not np.isclose(probs.sum(), 1.0, atol=1e-4, rtol=0)
            or prediction != probs.argmax()
        ):
            raise ValueError(f"Invalid prediction for {sample!r}: {directory}")
        rows[sample] = (group, truth, prediction)
    if not rows:
        raise ValueError(f"No predictions in {directory}")
    return record, rows


def macro_f1(matrix):
    true_positive = np.diagonal(matrix, axis1=-2, axis2=-1)
    total = matrix.sum(axis=-2) + matrix.sum(axis=-1)
    return np.divide(2 * true_positive, total, out=np.zeros_like(total, dtype=float),
                     where=total != 0).mean(axis=-1)


def compare(paths, *, iterations=2000, bootstrap_seed=20261105):
    if iterations < 200:
        raise ValueError("Use at least 200 bootstrap replicates")
    inputs = [load_evaluation(path) for path in paths]
    (m8_clean, m8_stress, control_clean, control_stress) = [meta for meta, _ in inputs]
    stress = m8_stress["stress"]
    if [meta["variant"] for meta, _ in inputs] != ["M8", "M8", AUGMENTATION_CONTROL, AUGMENTATION_CONTROL]:
        raise ValueError("Expected M8 followed by its augmentation-only control")
    if stress not in STRESS_SETTINGS or [meta["stress"] for meta, _ in inputs] != ["clean", stress, "clean", stress]:
        raise ValueError("Use clean and matching stressed predictions for both arms")
    for key in ("seed", "split", "config_sha256", "manifest_sha256", "authorization_sha256"):
        if any(meta[key] != m8_clean[key] for meta, _ in inputs):
            raise ValueError(f"Evaluation provenance mismatch: {key}")
    if m8_clean["split"] not in ("validation", "test") or (
        m8_clean["split"] == "test" and not m8_clean["authorization_sha256"]
    ):
        raise ValueError("Test comparisons require authorized test exports")
    for clean, stressed in ((m8_clean, m8_stress), (control_clean, control_stress)):
        if any(clean[key] != stressed[key] for key in ("run_id", "checkpoint_sha256")):
            raise ValueError("Clean and stressed evaluations must use the same checkpoint")

    anchor = inputs[0][1]
    groups = {group: index for index, group in enumerate(sorted({row[0] for row in anchor.values()}))}
    matrices = np.zeros((len(groups), 4, 4, 4), dtype=np.int64)
    for condition, (_, rows) in enumerate(inputs):
        if rows.keys() != anchor.keys():
            raise ValueError("All evaluations must contain exactly the same sample IDs")
        for sample, (group, truth, prediction) in rows.items():
            if (group, truth) != anchor[sample][:2]:
                raise ValueError(f"Group or reference label mismatch for {sample}")
            matrices[groups[group], condition, truth, prediction] += 1
    scores = macro_f1(matrices.sum(axis=0))
    m8_drop, control_drop = scores[0] - scores[1], scores[2] - scores[3]
    rng = np.random.default_rng(bootstrap_seed)
    differences = np.empty(iterations)
    for index in range(iterations):
        sampled = rng.integers(len(groups), size=len(groups))
        a, b, c, d = macro_f1(matrices[sampled].sum(axis=0))
        differences[index] = (c - d) - (a - b)
    lower, upper = np.percentile(differences, [2.5, 97.5])
    return {
        "split": m8_clean["split"], "stress": stress, "seed": m8_clean["seed"],
        "n_samples": len(anchor), "n_leakage_groups": len(groups),
        "m8_clean_macro_f1": float(scores[0]), "m8_stressed_macro_f1": float(scores[1]),
        "control_clean_macro_f1": float(scores[2]), "control_stressed_macro_f1": float(scores[3]),
        "m8_drop": float(m8_drop), "control_drop": float(control_drop),
        "control_drop_minus_m8_drop": float(control_drop - m8_drop),
        "paired_ci95": [float(lower), float(upper)],
        "bootstrap_iterations": iterations, "bootstrap_seed": bootstrap_seed,
        "manifest_sha256": m8_clean["manifest_sha256"], "config_sha256": m8_clean["config_sha256"],
        "authorization_sha256": m8_clean["authorization_sha256"],
        "prediction_sha256_by_condition": {
            name: meta["predictions_sha256"] for name, (meta, _) in zip(
                ("m8_clean", "m8_stressed", "control_clean", "control_stressed"), inputs
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("m8-clean", "m8-stressed", "control-clean", "control-stressed", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261105, help="Bootstrap seed")
    args = parser.parse_args()
    report = compare(
        (args.m8_clean, args.m8_stressed, args.control_clean, args.control_stressed),
        iterations=args.iterations, bootstrap_seed=args.seed,
    )
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
