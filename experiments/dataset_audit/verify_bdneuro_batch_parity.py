"""Verify a BDNeuro folder replay against the app's single-slice inference rule."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from experiments.dataset_audit.verify_bdneuro_demo_replay import (
    BDNEURO_INPUTS,
    CLASSES,
    FINAL_WORKING_DATA,
    FROZEN_TOLERANCE,
    ranked,
    read_csv,
    read_json,
    score_delta,
)
from research_release.final_v1 import launch


def compare(app_scores, batch_scores, threshold, singleton_reference):
    """Check the batched result first and resolve any disagreement at batch size one."""
    app_rank = ranked(app_scores)
    app_abstained = app_scores[app_rank] < threshold

    def parity(scores):
        rank = ranked(scores)
        delta = score_delta(app_scores, scores)
        abstained = scores[rank] < threshold
        agrees = delta <= FROZEN_TOLERANCE and rank == app_rank and abstained == app_abstained
        return agrees, {"top_class": rank, "abstained": abstained, "max_score_delta": delta}

    agrees, batch = parity(batch_scores)
    evidence = {"app_top_class": app_rank, "app_abstained": app_abstained, "batch": batch}
    if agrees:
        return {"status": "batch_match", **evidence}
    agrees, singleton = parity(singleton_reference())
    return {
        "status": "batch_only_difference" if agrees else "singleton_mismatch",
        **evidence,
        "singleton": singleton,
    }


def csv_scores(row, prefix):
    scores = {label: float(row[prefix + label]) for label in CLASSES}
    if (any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores.values())
            or not math.isclose(sum(scores.values()), 1.0, rel_tol=0, abs_tol=1e-9)):
        raise ValueError(f"Invalid score vector for {row['relative_path']}")
    return scores


def verify(predictions):
    receipt = read_json(predictions.with_name("runtime.json"))["release"]
    guard, model, release, _, policy, _ = launch.load_release()
    for key in ("run_id", "checkpoint_sha256", "policy_sha256", "app_release", "guard_build",
                "temperature", "threshold"):
        if receipt[key] != release[key]:
            raise ValueError(f"Replay and verified release have different {key}")
    threshold = policy["threshold"]
    audit_path = FINAL_WORKING_DATA / "extensions/external_audit/audit.csv"
    if launch.digest(audit_path) != read_json(audit_path.with_suffix(".json"))["audit_csv_sha256"]:
        raise ValueError("BDNeuro audit ledger checksum mismatch")
    expected = {
        row["relative_path"]: (row["file_sha256"], row["class_label"])
        for row in read_csv(audit_path) if row["publisher_split"] == "train"
    }
    rows = read_csv(predictions)
    if len(rows) != len(expected) or {row["relative_path"] for row in rows} != expected.keys():
        raise ValueError("The replay must cover the BDNeuro train folder exactly once")

    def singleton_reference(relative_path, digest):
        content = (BDNEURO_INPUTS / relative_path).read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"File changed before singleton replay: {relative_path}")
        return guard.frozen.predict(model, content, policy=policy)["scores"]

    counts = Counter()
    details = []
    for row in rows:
        relative_path = row["relative_path"]
        digest, label = expected[relative_path]
        if (row["sha256"], row["dataset_label"]) != (digest, label):
            raise ValueError(f"Replay identity differs from the audit ledger: {relative_path}")
        if (row["app_state"] in {"INPUT_REJECTED", "INPUT_REVIEW_REQUIRED"}
                and 400 <= int(row["app_http_status"]) < 500
                and not any(row["app_" + label] for label in CLASSES)):
            counts["guard_withheld"] += 1
            continue
        if row["app_state"] != "scored" or row["app_http_status"] != "200":
            counts["application_error"] += 1
            details.append({"relative_path": relative_path, "status": "application_error"})
            continue
        app = csv_scores(row, "app_")
        app_rank = ranked(app)
        decision = "abstained" if app[app_rank] < threshold else "accepted"
        if (app_rank != row["app_top_class"] or decision != row["app_decision"]
                or row["inference_parity"] in {"identity_mismatch", "class_mapping_mismatch", "policy_mismatch"}):
            raise ValueError(f"Replay app result has inconsistent fields: {relative_path}")
        result = compare(app, csv_scores(row, "reference_scaled_"), threshold,
                         lambda: singleton_reference(relative_path, digest))
        counts[result["status"]] += 1
        if result["status"] != "batch_match":
            details.append({"relative_path": relative_path, "dataset_label": label, **result})

    return {
        "predictions_sha256": launch.digest(predictions),
        "app_release": release["app_release"],
        "checkpoint_sha256": release["checkpoint_sha256"],
        "policy_sha256": release["policy_sha256"],
        "threshold": threshold,
        "score_tolerance": FROZEN_TOLERANCE,
        "files": len(rows),
        "counts": dict(counts),
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.predictions)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["counts"]))
    return int(any(result["counts"].get(key, 0) for key in ("singleton_mismatch", "application_error")))


if __name__ == "__main__":
    raise SystemExit(main())
