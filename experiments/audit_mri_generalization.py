"""Compare archived MRI outputs and run a bounded validation-only decision-rule study."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold

from tfbi_hqml.calibration import fit_temperature, select_abstention
from tfbi_hqml.data import CLASS_IDS, _read_manifest
from tfbi_hqml.research_io import digest, read_csv, set_workspace_temp, write_csv, write_json


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/splits/brisc_grouped_v3_e02_masks.csv"
EXTERNAL = ROOT / "data/extensions/external_audit"
SEEDS = (17, 29, 53)
LABELS = tuple(CLASS_IDS)
GRID = tuple(product((0, .25, .5, .75, 1), repeat=2))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(truth, predicted):
    matrix = np.bincount(4 * truth + predicted, minlength=16).reshape(4, 4)
    tp, support, predicted_total = matrix.diagonal(), matrix.sum(1), matrix.sum(0)

    def ratio(denominator, numerator=tp):
        return np.divide(numerator, denominator, out=np.zeros(4), where=denominator != 0)

    precision, recall, f1 = ratio(predicted_total), ratio(support), ratio(predicted_total + support, 2 * tp)
    return {"n": len(truth), "accuracy": float(tp.sum() / len(truth)), "macro_f1": float(f1.mean()),
            "confusion_matrix": matrix.tolist(), "classes": {
                name: {"support": int(support[i]), "predicted": int(predicted_total[i]),
                       "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                for i, name in enumerate(LABELS)
            }}


def probabilities(path, cases, expected_digest=None):
    if expected_digest is not None and digest(path) != expected_digest:
        raise ValueError(f"Prediction file changed: {path}")
    rows = read_csv(path)
    indexed = {row["sample_id"]: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != {row["sample_id"] for row in cases}:
        raise ValueError(f"Prediction membership differs: {path}")
    ordered = [indexed[case["sample_id"]] for case in cases]
    truth = np.array([CLASS_IDS[case["class_label"]] for case in cases])
    if any(int(row["y_true"]) != label or
           ("group_id" in row and row["group_id"] != case["leakage_group_id"])
           for case, row, label in zip(cases, ordered, truth, strict=True)):
        raise ValueError(f"Prediction label or group differs: {path}")
    scores = np.array([[float(row[f"p_{label}"]) for label in LABELS] for row in ordered])
    if (not np.isfinite(scores).all() or (scores <= 0).any()
            or not np.allclose(scores.sum(1), 1, rtol=0, atol=2e-6)
            or not np.array_equal(scores.argmax(1), [int(row["y_pred"]) for row in ordered])):
        raise ValueError(f"Invalid saved probabilities: {path}")
    return truth, scores / scores.sum(1, keepdims=True)


def calibration_metrics(truth, scores):
    confidence = scores.max(1)
    correct = scores.argmax(1) == truth
    bins = np.minimum((confidence * 10).astype(int), 9)
    reliability = []
    for index in range(10):
        mask = bins == index
        if mask.any():
            reliability.append({"bin": index, "n": int(mask.sum()),
                                "mean_score": float(confidence[mask].mean()),
                                "accuracy": float(correct[mask].mean())})
    return {"nll": float(-np.log(scores[np.arange(len(truth)), truth]).mean()),
            "brier": float(np.square(scores - np.eye(4)[truth]).sum(1).mean()),
            "ece_10": sum(row["n"] * abs(row["mean_score"] - row["accuracy"]) for row in reliability) / len(truth),
            "bins": reliability}


def offset(scores, choice):
    return scores + [0, choice[0], -choice[1], 0]


def development(truth, scores, groups, folds):
    logits = np.log(scores)
    predicted = np.empty(len(truth), dtype=int)
    calibrated = np.empty_like(scores)
    accepted = np.zeros(len(truth), dtype=bool)
    choices = []
    for train, check in folds:
        if set(groups[train]) & set(groups[check]):
            raise ValueError("A development group crosses a fold")

        def rank(choice):
            result = metrics(truth[train], offset(logits[train], choice).argmax(1))
            return (result["macro_f1"], result["accuracy"], -sum(choice))

        choice = max(GRID, key=rank)
        choices.append(list(choice))
        predicted[check] = offset(logits[check], choice).argmax(1)
        temperature = fit_temperature(logits[train], truth[train])
        fit_scores = softmax(logits[train] / temperature, axis=1)
        rule = select_abstention(fit_scores, truth[train], max_error=.05)
        calibrated[check] = softmax(logits[check] / temperature, axis=1)
        if not rule["accept_none"]:
            accepted[check] = calibrated[check].max(1) >= rule["threshold"]
    changes = (predicted == truth).astype(int) - (scores.argmax(1) == truth).astype(int)
    return {"offset_oof": metrics(truth, predicted), "offset_choices": choices,
            "offset_minus_raw_accuracy_ci95": group_mean_ci(changes, groups),
            "calibration_oof": calibration_metrics(truth, calibrated),
            "oof_accepted": int(accepted.sum()),
            "oof_accepted_correct": int((accepted & (scores.argmax(1) == truth)).sum())}


def group_mean_ci(values, groups):
    _, inverse = np.unique(groups, return_inverse=True)
    sizes = np.bincount(inverse)
    sums = np.bincount(inverse, weights=values)
    rng = np.random.default_rng(20261128)
    sampled = rng.integers(len(sizes), size=(2000, len(sizes)))
    distribution = sums[sampled].sum(1) / sizes[sampled].sum(1)
    return np.quantile(distribution, [.025, .975]).tolist()


def dimensions(cases, root):
    sizes, modes = Counter(), Counter()
    for case in cases:
        path = root / case["relative_path"]
        if digest(path) != case["file_sha256"]:
            raise ValueError(f"Image changed: {path}")
        with Image.open(path) as image:
            sizes[f"{image.width}x{image.height}"] += 1
            modes[image.mode] += 1
    return {"sizes": dict(sizes), "modes": dict(modes)}


def audited_external():
    audit = read_json(EXTERNAL / "audit.json")
    if (digest(EXTERNAL / "audit.csv") != audit["audit_csv_sha256"]
            or digest(EXTERNAL / "external_test.csv") != audit["test_manifest_sha256"]):
        raise ValueError("External screening records changed")
    publisher_test = [row for row in read_csv(EXTERNAL / "audit.csv") if row["publisher_split"] == "test"]
    included = read_csv(EXTERNAL / "external_test.csv")
    excluded = [row for row in publisher_test if row["quarantine_reasons"]]
    if {r["sample_id"] for r in publisher_test if not r["quarantine_reasons"]} != {r["sample_id"] for r in included}:
        raise ValueError("External test membership differs from the screening record")
    stats = {"publisher_test_counts": dict(Counter(row["class_label"] for row in publisher_test)),
             "retained_counts": dict(Counter(row["class_label"] for row in included)),
             "excluded_counts": dict(Counter(row["class_label"] for row in excluded)),
             "excluded_reason_combinations": dict(Counter(row["quarantine_reasons"] for row in excluded))}
    return included, excluded, stats


def run(output, *, archived_only=False):
    manifest, manifest_hash = _read_manifest(MANIFEST)
    cohorts = {split: [row for row in manifest if row["final_split"] == split]
               for split in ("train", "validation", "test")}
    val = cohorts["validation"]
    groups = np.array([case["leakage_group_id"] for case in val])
    val_truth = np.array([CLASS_IDS[case["class_label"]] for case in val])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261128)
                 .split(val_truth, val_truth, groups))
    archived = read_json(ROOT / "data/e03/test_comparison.json")
    authorization = ROOT / "data/manifests/test_selection_record.json"
    if digest(authorization) != archived["authorization_sha256"]:
        raise ValueError("Frozen selection record changed")
    authorization_record = read_json(authorization)
    original = {(row["run_id"], row["stress"]): row for row in archived["evaluations"]}
    external, exclusions, external_stats = audited_external()
    test_groups = np.array([row["leakage_group_id"] for row in cohorts["test"]])
    results, development_scores, held_out, transport = {}, {}, {}, {}
    for variant, seed in product(("M7", "M8"), SEEDS):
        name = f"resnet50_{variant}_seed{seed}"
        evidence = original[name, "clean"]
        run_dir = ROOT / "experiments/runs" / name
        if (evidence["manifest_sha256"] != manifest_hash or
                digest(run_dir / "best.pt") != evidence["checkpoint_sha256"] or
                evidence["checkpoint_sha256"] != authorization_record["checkpoint_sha256_by_run"][name]):
            raise ValueError(f"Frozen checkpoint provenance differs: {name}")
        path = run_dir / "best_validation_predictions.csv"
        truth, scores = probabilities(path, val)
        development_scores[name] = scores
        raw = metrics(truth, scores.argmax(1))
        saved = read_json(run_dir / "best_validation_metrics.json")
        if any(not np.isclose(raw[key], saved[key], atol=1e-12, rtol=0) for key in ("accuracy", "macro_f1")):
            raise ValueError(f"Validation results differ: {name}")
        results[name] = {"checkpoint_sha256": evidence["checkpoint_sha256"],
                         "validation_predictions_sha256": digest(path), "development": raw,
                         "development_raw_calibration": calibration_metrics(truth, scores),
                         **development(truth, scores, groups, folds)}
        path = ROOT / "data/e03/evaluations" / name / "clean/predictions.csv"
        truth, scores = probabilities(path, cohorts["test"], evidence["predictions_sha256"])
        held_out[name] = truth, scores
        results[name]["historical_brisc"] = {
            **metrics(truth, scores.argmax(1)), "predictions_sha256": evidence["predictions_sha256"]}
        results[name]["historical_brisc"]["accuracy_ci95"] = group_mean_ci(scores.argmax(1) == truth, test_groups)
        folder = ROOT / "data/extensions/external" / name
        meta = read_json(folder / "evaluation.json")
        if (meta["checkpoint_sha256"] != evidence["checkpoint_sha256"]
                or meta["external_audit_sha256"] != digest(EXTERNAL / "audit.json")):
            raise ValueError(f"External evaluation provenance differs: {name}")
        truth, scores = probabilities(folder / "predictions.csv", external, meta["predictions_sha256"])
        transport[name] = truth, scores
        results[name]["historical_bdneuro"] = {
            **metrics(truth, scores.argmax(1)), "predictions_sha256": meta["predictions_sha256"]}

    policy = read_json(ROOT / "src/tfbi_hqml/mri_app_policy.json")
    name = policy["run_id"]
    if (policy["manifest_sha256"] != manifest_hash or policy["checkpoint_sha256"] != results[name]["checkpoint_sha256"]
            or policy["historical_test"]["report_sha256"] != digest(ROOT / "data/e03/test_comparison.json")):
        raise ValueError("Application policy provenance differs")
    truth, scores = held_out[name]
    calibrated = softmax(np.log(scores) / policy["temperature"], axis=1)
    abstain = calibrated.max(1) < policy["abstention"]["threshold"]
    if int(abstain.sum()) != policy["historical_test"]["retrospective_policy_abstained"]:
        raise ValueError("Historical application abstention count differs")
    correct = scores.argmax(1) == truth
    abstained_rows = [
        {"sample_id": case["sample_id"], "true_class": LABELS[truth[i]],
         "top_class": LABELS[scores[i].argmax()], "originally_correct": bool(correct[i]),
         "calibrated_top_score": float(calibrated[i].max())}
        for i, case in enumerate(cohorts["test"]) if abstain[i]
    ]
    selective = {"abstained_correct": int((abstain & correct).sum()),
                 "abstained_wrong": int((abstain & ~correct).sum()),
                 "accepted_correct": int((~abstain & correct).sum()),
                 "accepted_wrong": int((~abstain & ~correct).sum()),
                 "by_class": {label: {
                     "abstained_correct": int((abstain & correct & (truth == i)).sum()),
                     "abstained_wrong": int((abstain & ~correct & (truth == i)).sum()),
                     "accepted_wrong": int((~abstain & ~correct & (truth == i)).sum()),
                 } for i, label in enumerate(LABELS)},
                 "raw_calibration": calibration_metrics(truth, scores),
                 "scaled_calibration": calibration_metrics(truth, calibrated)}
    indices = np.arange(len(truth))
    selective["brisc_log_loss_change_ci95"] = group_mean_ci(
        np.log(scores[indices, truth]) - np.log(calibrated[indices, truth]), test_groups)
    other = {}
    for comparator in ("resnet50_M8_seed17", "resnet50_M7_seed53"):
        _, baseline = held_out[comparator]
        change = correct.astype(int) - (baseline.argmax(1) == truth).astype(int)
        other[comparator] = {"accuracy_change": float(change.mean()),
                             "accuracy_change_ci95": group_mean_ci(change, test_groups)}
    external_truth, external_scores = transport[name]
    selective["bdneuro_raw_calibration"] = calibration_metrics(external_truth, external_scores)
    selective["bdneuro_scaled_calibration"] = calibration_metrics(
        external_truth, softmax(np.log(external_scores) / policy["temperature"], axis=1))
    _, previous = transport["resnet50_M8_seed17"]
    old_correct, new_correct = previous.argmax(1) == external_truth, external_scores.argmax(1) == external_truth
    external_stats["changes_by_class"] = {label: {
        "old_correct_new_wrong": int((old_correct & ~new_correct & (external_truth == i)).sum()),
        "old_wrong_new_correct": int((~old_correct & new_correct & (external_truth == i)).sum()),
    } for i, label in enumerate(LABELS)}
    external_stats["accuracy_change_ci95_image_bootstrap"] = group_mean_ci(
        new_correct.astype(int) - old_correct.astype(int), np.arange(len(external)))
    summary = {}
    ensembles = {}
    for variant in ("M7", "M8"):
        members = [f"resnet50_{variant}_seed{seed}" for seed in SEEDS]
        best = max(members, key=lambda run_id: results[run_id]["development"]["macro_f1"])
        predicted = np.mean([development_scores[run_id] for run_id in members], axis=0).argmax(1)
        baseline = development_scores[best].argmax(1)
        changes = (predicted == val_truth).astype(int) - (baseline == val_truth).astype(int)
        ensembles[variant] = {"members": members, "validation_selected_single": best,
                              "metrics": metrics(val_truth, predicted),
                              "accuracy_change_ci95": group_mean_ci(changes, groups)}
        for partition in ("development", "historical_brisc", "historical_bdneuro"):
            for field in ("accuracy", "macro_f1"):
                values = [results[f"resnet50_{variant}_seed{seed}"][partition][field] for seed in SEEDS]
                summary[f"{variant}/{partition}/{field}"] = {"mean": mean(values), "sample_sd": stdev(values)}
    identities = {}
    for field in ("file_sha256", "decoded_pixel_sha256", "duplicate_group_id", "leakage_group_id"):
        by_identity = {}
        for row in manifest:
            by_identity.setdefault(row[field], []).append(row["class_label"])
        repeated = [labels for labels in by_identity.values() if len(labels) > 1]
        identities[field] = {"repeated_groups": len(repeated), "images_in_repeated_groups": sum(map(len, repeated)),
                             "repeated_groups_with_mixed_labels": sum(len(set(labels)) > 1 for labels in repeated)}
    report = {"scope": "Development-only fitting; archived BRISC/BDNeuro outcomes are descriptive",
              "manifest_sha256": manifest_hash, "selection_sha256": digest(authorization),
              "policy_sha256": digest(ROOT / "src/tfbi_hqml/mri_app_policy.json"),
              "class_counts": {split: dict(Counter(row["class_label"] for row in cases))
                               for split, cases in cohorts.items()},
              "known_patient_ids": sum(bool(row["source_patient_id"]) for row in manifest),
              "duplicate_identity_summary": identities,
              "development_planes": dict(Counter(row["mri_plane"] for row in val)),
              "development_planes_by_class": {
                  label: dict(Counter(row["mri_plane"] for row in val if row["class_label"] == label))
                  for label in LABELS},
              "development_fold_groups": [sorted(set(groups[check])) for _, check in folds],
              "runs": results, "seed_summary": summary, "equal_weight_development_ensembles": ensembles,
              "bdneuro_screen": external_stats,
              "paired_brisc_accuracy": other, "app_policy": selective}
    if archived_only:
        report["raw_image_inspection"] = "Skipped. Cohort and prediction evidence was reverified."
    else:
        report["brisc_validation_images"] = dimensions(val, ROOT / "data/raw/brisc2025/brisc2025")
        report["bdneuro_retained_images"] = dimensions(external, ROOT / "data/raw/bdneuro_mri_v9")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "historical_brisc_abstentions.csv", abstained_rows)
    write_csv(output / "bdneuro_excluded_test_images.csv", exclusions)
    write_json(output / "report.json", report)
    print(f"Verified comparison written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--archived-only", action="store_true",
                        help="Reproduce the scores and screening audit from saved evidence without raw images")
    args = parser.parse_args()
    set_workspace_temp(ROOT / "tmp/study-scratch")
    run(args.out_dir, archived_only=args.archived_only)
