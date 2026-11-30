"""Paired, patient-clustered descriptive metrics for synthetic slice predictions."""

from collections import Counter, defaultdict
import math
import random

from .locking import ARMS, IMPLEMENTATION, UNIT, verify_lock
from .schema import CLASSES, NOTICE, SCOPE, enum, envelope, fields, number, require, rows, synthetic_id, utc


UNAVAILABLE_REASONS = ("missing_output", "unsupported_input", "runtime_failure")
COMMON_SCORE_ENDPOINTS = ("accuracy_scored", "balanced_accuracy_scored", "macro_f1_scored")
BOOT_ENDPOINTS = (*COMMON_SCORE_ENDPOINTS, "correct_top_rank_over_eligible", "coverage", "accepted_accuracy")


def ratio(n, d):
    return n / d if d else None


def read_predictions(document, lock, cohort, executed_at):
    envelope(document, "evaluation-predictions/1", "lock_id generated_at evidence arms", "predictions")
    require(document["lock_id"] == lock["lock_id"], "prediction_lock_mismatch", "predictions")
    require(document["evidence"] == "synthetic_probabilities", "synthetic_predictions_required", "predictions")
    produced = utc(document["generated_at"], "predictions")
    require(utc(lock["authorization"]["timestamp"], "authorization") <= produced <= utc(executed_at, "execution"),
            "prediction_time_out_of_order", "predictions")
    fields(document["arms"], " ".join(ARMS), "predictions.arms")
    cfg = lock["proposal"]["protocol"]
    paired = {}
    for arm in ARMS:
        block = document["arms"][arm]
        fields(block, "checkpoint_sha256 preprocessing_version calibration_version uncertainty_policy_version rows", arm)
        require(block["checkpoint_sha256"] == cfg["checkpoints"][arm]
                and all(block[key] == cfg[key] for key in ("preprocessing_version", "calibration_version", "uncertainty_policy_version")),
                "prediction_model_pipeline_mismatch", arm)
        predictions = {}
        for i, row in enumerate(rows(block["rows"], arm)):
            where = f"{arm}.rows[{i}]"
            fields(row, "image_id input_sha256 probabilities unavailable_reason", where)
            key = synthetic_id(row["image_id"], "I", where)
            require(key in cohort and key not in predictions, "duplicate_or_outside_locked_input", where)
            require(row["input_sha256"] == cohort[key]["sha256"], "prediction_input_digest_mismatch", where)
            probabilities = row["probabilities"]
            reason = row["unavailable_reason"]
            if probabilities is None:
                enum(reason, UNAVAILABLE_REASONS, where)
            else:
                fields(probabilities, " ".join(CLASSES), where)
                probabilities = tuple(number(probabilities[name], where) for name in CLASSES)
                require(math.isclose(sum(probabilities), 1, rel_tol=0, abs_tol=1e-8) and reason is None,
                        "invalid_probability_sum_or_reason", where)
            predictions[key] = (probabilities, reason)
        require(predictions.keys() == cohort.keys(), "paired_membership_mismatch", arm)
        paired[arm] = predictions
    return paired


def scores_report(records, threshold):
    # Rows are ordered by the frozen class map. Score ties take the earliest class.
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    decision = [[0] * (len(CLASSES) + 2) for _ in CLASSES]
    confidence_bins = [[0, 0, 0.0] for _ in range(10)]
    losses = []
    brier = []
    unavailable = Counter()
    accepted = accepted_correct = abstained = scored = correct = 0
    for truth, probabilities, reason in records:
        if probabilities is None:
            decision[truth][-1] += 1
            unavailable[reason] += 1
            continue
        prediction = max(range(len(CLASSES)), key=probabilities.__getitem__)
        maximum = probabilities[prediction]
        hit = prediction == truth
        scored += 1
        correct += hit
        matrix[truth][prediction] += 1
        if maximum >= threshold:
            accepted += 1
            accepted_correct += hit
            decision[truth][prediction] += 1
        else:
            abstained += 1
            decision[truth][-2] += 1
        losses.append(-math.log(max(probabilities[truth], 1e-15)))
        brier.append(sum((p - (j == truth)) ** 2 for j, p in enumerate(probabilities)))
        bin_summary = confidence_bins[min(9, int(maximum * 10))]
        bin_summary[0] += 1
        bin_summary[1] += hit
        bin_summary[2] += maximum

    per_class = {}
    for c, name in enumerate(CLASSES):
        tp = matrix[c][c]
        row_n = sum(matrix[c])
        all_n = sum(decision[c])
        pred_n = sum(row[c] for row in matrix)
        fp, fn = pred_n - tp, row_n - tp
        tn = scored - tp - fp - fn
        per_class[name] = {"eligible": all_n, "scored": row_n, "predicted": pred_n, "true_positive": tp,
                           "false_positive": fp, "false_negative": fn, "true_negative": tn,
                           "precision": ratio(tp, pred_n), "recall": ratio(tp, row_n), "sensitivity": ratio(tp, row_n),
                           "specificity": ratio(tn, tn + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
                           "accepted_wrong": sum(decision[c][:len(CLASSES)]) - decision[c][c]}
    all_classes_scored = all(row["scored"] for row in per_class.values())
    total = len(records)
    return {"eligible": total, "scored": scored, "correct_top_rank": correct, "accuracy_scored": ratio(correct, scored),
            "correct_top_rank_over_eligible": ratio(correct, total),
            "balanced_accuracy_scored": sum(row["recall"] for row in per_class.values()) / 4 if all_classes_scored else None,
            "macro_f1_scored": sum(row["f1"] for row in per_class.values()) / 4 if all_classes_scored else None,
            "class_metrics_scored": per_class, "confusion_matrix_scored": matrix, "decision_matrix_eligible": decision,
            "accepted": accepted, "abstained": abstained, "unavailable": sum(unavailable.values()),
            "unavailable_reasons": dict(unavailable), "coverage": ratio(accepted, total),
            "scored_coverage": ratio(scored, total), "abstention_rate_eligible": ratio(abstained, total),
            "accepted_accuracy": ratio(accepted_correct, accepted), "accepted_correct": accepted_correct,
            "incorrect_accepted": accepted - accepted_correct,
            "tumor_binary_counts": {"true_tumor_predicted_tumor": sum(sum(row[:3]) for row in matrix[:3]),
                                    "true_tumor_predicted_no_tumor": sum(row[3] for row in matrix[:3]),
                                    "true_no_tumor_predicted_tumor": sum(matrix[3][:3]),
                                    "true_no_tumor_predicted_no_tumor": matrix[3][3],
                                    "accepted_tumor_as_no_tumor": sum(row[3] for row in decision[:3]),
                                    "accepted_no_tumor_as_tumor": sum(decision[3][:3])},
            "calibration_scored": {"n": scored, "brier_sum_over_classes": ratio(sum(brier), scored),
                                   "negative_log_likelihood": ratio(sum(losses), scored),
                                   "top_label_ece_10_equal_bins": ratio(sum(abs(hits - conf) for _, hits, conf in confidence_bins), scored),
                                   "bins_low_to_high": [{"n": n, "accuracy": ratio(hits, n), "mean_score": ratio(conf, n)}
                                                        for n, hits, conf in confidence_bins]}}


def percentile(values, quantile):
    index = quantile * (len(values) - 1)
    low = math.floor(index)
    high = math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


def compare_paired(cases, arm_reports, threshold):
    common = [(a, b) for a, b in zip(cases["classical"], cases["hybrid"], strict=True)
              if a[1] is not None and b[1] is not None]
    scored = {arm: scores_report([pair[i] for pair in common], threshold) for i, arm in enumerate(ARMS)}
    differences = {}
    for metric in BOOT_ENDPOINTS:
        source = scored if metric in COMMON_SCORE_ENDPOINTS else arm_reports
        classical, hybrid = (source[arm][metric] for arm in ARMS)
        differences[metric] = None if classical is None or hybrid is None else hybrid - classical
    return differences, len(common)


def clustered_intervals(grouped, config, threshold):
    clusters = sorted(grouped[ARMS[0]])
    count = len(clusters)
    result = {"unit": "linked_patient", "clusters": count, "paired_cluster_draws": True,
              "confidence_level": 0.95, "method": "patient_cluster_percentile_bootstrap",
              "seed": config["seed"], "requested_draws": config["replicates"], "intervals": {}}
    if count < config["min_clusters"]:
        return {**result, "status": "insufficient_patient_clusters"}
    rng = random.Random(config["seed"])
    estimates = {arm: defaultdict(list) for arm in (*ARMS, "hybrid_minus_classical")}
    for _ in range(config["replicates"]):
        draw = rng.choices(clusters, k=count)
        sampled = {arm: [case for patient in draw for case in grouped[arm][patient]] for arm in ARMS}
        run = {arm: scores_report(sample, threshold) for arm, sample in sampled.items()}
        paired, _ = compare_paired(sampled, run, threshold)
        for metric in BOOT_ENDPOINTS:
            classical, hybrid = (run[arm][metric] for arm in ARMS)
            for arm, value in zip(ARMS, (classical, hybrid), strict=True):
                if value is not None:
                    estimates[arm][metric].append(value)
            if paired[metric] is not None:
                estimates["hybrid_minus_classical"][metric].append(paired[metric])
    for arm, samples in estimates.items():
        result["intervals"][arm] = {}
        for metric in BOOT_ENDPOINTS:
            values = sorted(samples[metric])
            adequate = len(values) >= math.ceil(config["replicates"] * 0.90)
            result["intervals"][arm][metric] = {"usable_draws": len(values),
                                                "interval": [percentile(values, q) for q in (0.025, 0.975)] if adequate else None}
    return {**result, "status": "descriptive_synthetic_intervals"}


def evaluate(study, lock, predictions, prediction_sha256, executed_at):
    verify_lock(study, lock)
    eligible = study.inventory.eligible(("locked_test",))
    probabilities = read_predictions(predictions, lock, eligible, executed_at)
    grouped = {arm: defaultdict(list) for arm in ARMS}
    counts = defaultdict(list)
    for key, image in sorted(eligible.items()):
        patient = study.inventory.cluster(image)
        study_id = image["study_id"]
        meta = study.inventory.studies[study_id]
        name = study.labels["image", key]["diagnosis"]
        diagnosis = CLASSES.index(name)
        for bucket in ("overall", f"class:{name}", f"source:{meta['dataset_id']}/{meta['institution_id']}"):
            counts[bucket].append((patient, study_id))
        for arm in ARMS:
            grouped[arm][patient].append((diagnosis, *probabilities[arm][key]))
    threshold = study.config["threshold"]
    cases = {arm: [case for cluster in grouped[arm].values() for case in cluster] for arm in ARMS}
    arms = {arm: scores_report(records, threshold) for arm, records in cases.items()}
    paired_effects, common_scored = compare_paired(cases, arms, threshold)
    sample_sizes = {bucket: {"patients": len({x[0] for x in items}), "studies": len({x[1] for x in items}), "images": len(items)}
                    for bucket, items in sorted(counts.items())}
    return {"schema": "evaluation-result/1", "scope": SCOPE, "notice": NOTICE, "clinical_validation": False,
            "unit": UNIT, "patient_diagnostic_accuracy": None, "class_order": list(CLASSES),
            "decision_matrix_columns": [*CLASSES, "abstained", "no_result"], "counts": sample_sizes,
            "eligibility": study.inventory.summary(("locked_test",)),
            "reference_status_locked": dict(Counter(row["status"] for row in study.labels.values())),
            "missing_locked_reference_rows": sum((kind, key) not in study.labels for kind, store in
                                                (("study", study.inventory.studies), ("image", study.inventory.images))
                                                for key, row in store.items() if row["partition"] == "locked_test"),
            "arms": arms, "paired_common_scored": common_scored, "paired_hybrid_minus_classical": paired_effects,
            "intervals": clustered_intervals(grouped, study.config["bootstrap"], threshold),
            "provenance": {"execution_utc": executed_at, "lock_id": lock["lock_id"], "implementation": IMPLEMENTATION,
                           "source_sha256": lock["proposal"]["source_sha256"], "prediction_sha256": prediction_sha256,
                           "approval_mode": lock["authorization"]["approval_mode"], "institutional_approval_verified": False,
                           "input_hashes": study.hashes, "threshold": threshold}}
