"""Replay seven named BDNeuro cases and audit the frozen external cohort."""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from research_release.final_v1 import launch


CASES = (
    "pituitary_test_00207.jpg",
    "pituitary_test_00032.jpg",
    "pituitary_test_00216.jpg",
    "meningioma_test_00209.jpg",
    "meningioma_test_00022.jpg",
    "meningioma_test_00037.jpg",
    "no_tumor_test_00118.jpg",
)
CLASSES = ("glioma", "meningioma", "pituitary", "no_tumor")
FINAL_WORKING_DATA = launch.ROOT / "output/mri_final_working/data"
BDNEURO_INPUTS = launch.ROOT / "data/raw/bdneuro_mri_v9"
FROZEN_TOLERANCE = 2e-6


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def unique_rows(path):
    rows = read_csv(path)
    indexed = {row["sample_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return indexed


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_screened_cohort():
    folder = FINAL_WORKING_DATA / "extensions/external_audit"
    audit_path = folder / "audit.json"
    audit = read_json(audit_path)
    ledger = unique_rows(folder / "audit.csv")
    screened = unique_rows(folder / "external_test.csv")
    expected = {key: row for key, row in ledger.items()
                if row["publisher_split"] == "test" and row["eligible"] == "True"}
    if (launch.digest(folder / "audit.csv") != audit["audit_csv_sha256"]
            or launch.digest(folder / "external_test.csv") != audit["test_manifest_sha256"]
            or screened != expected or len(screened) != 221
            or Counter(row["class_label"] for row in screened.values()) != audit["class_counts"]):
        raise ValueError("Screened BDNeuro cohort differs from the frozen eligibility record")

    archive = {}
    summary = {}
    audit_sha256 = launch.digest(audit_path)
    for arm in ("M7", "M8", "M8_aug_ce_only"):
        for seed in (17, 29, 53):
            name = f"resnet50_{arm}_seed{seed}"
            run = FINAL_WORKING_DATA / "extensions/external" / name
            record = read_json(run / "evaluation.json")
            path = run / "predictions.csv"
            predictions = unique_rows(path)
            if (record["run_id"] != name or record["external_audit_sha256"] != audit_sha256
                    or record["external_training_or_tuning"] is not False
                    or launch.digest(path) != record["predictions_sha256"] or predictions.keys() != screened.keys()
                    or any(CLASSES[int(row["y_true"])] != screened[key]["class_label"]
                           for key, row in predictions.items())):
                raise ValueError(f"Archive integrity or cohort membership mismatch for {name}")
            archive[name] = predictions
            summary[name] = {"scored_rows": len(predictions), "excluded_rows": 0,
                             "predictions_sha256": record["predictions_sha256"]}
    chosen = {Path(row["relative_path"]).name: row for row in ledger.values()
              if row["publisher_split"] == "test" and Path(row["relative_path"]).name in CASES}
    if set(chosen) != set(CASES):
        raise ValueError("Seven-case source records are incomplete")
    return chosen, archive["resnet50_M8_seed53"], summary


def predict(base, content):
    request = Request(base + "/predict", content, {"Content-Type": "application/octet-stream"})
    try:
        with urlopen(request, timeout=20) as response:
            return response.status, json.load(response)
    except HTTPError as response:
        return response.code, json.load(response)


def ranked(scores):
    return max(scores, key=scores.get)


def score_delta(left, right):
    if set(left) != set(right) or set(left) != set(CLASSES):
        raise ValueError("Model classes changed during replay")
    return max(abs(left[label] - right[label]) for label in CLASSES)


def replay_case(name, row, base, loaded, historical):
    guard, model, runtime, _, policy, _ = loaded
    content = (BDNEURO_INPUTS / row["relative_path"]).read_bytes()
    if sha256(content).hexdigest() != row["file_sha256"]:
        raise ValueError(f"Input bytes differ from the archived image for {name}")
    direct = guard.frozen.predict(model, content, policy=policy)
    status, actual = predict(base, content)
    if (status != 200 or actual["input_sha256"] != row["file_sha256"]
            or any(actual[key] != runtime[key] for key in
                   ("run_id", "app_release", "checkpoint_sha256", "policy_sha256"))):
        raise ValueError(f"Unexpected release or input identity for {name}")
    delta = score_delta(direct["scores"], actual["scores"])
    rank = ranked(actual["scores"])
    if (delta > FROZEN_TOLERANCE or ranked(direct["scores"]) != rank
            or direct["abstained"] != actual["abstained"]
            or direct["score_threshold"] != actual["score_threshold"]):
        raise ValueError(f"Live and frozen inference differ for {name}")

    recorded = historical.get(row["sample_id"])
    archived_delta = None
    if recorded:
        powers = {label: float(recorded[f"p_{label}"]) ** (1 / policy["temperature"])
                  for label in CLASSES}
        scores = {label: value / sum(powers.values()) for label, value in powers.items()}
        archived_delta = score_delta(scores, actual["scores"])
        if (archived_delta > FROZEN_TOLERANCE or CLASSES[int(recorded["y_pred"])] != rank
                or (max(scores.values()) < policy["threshold"]) != actual["abstained"]):
            raise ValueError(f"Live and archived results differ for {name}")

    return {
        "file": name, "sample_id": row["sample_id"], "dataset_label": row["class_label"],
        "publisher_split": row["publisher_split"], "sha256": actual["input_sha256"],
        "screened_cohort_eligible": recorded is not None,
        "exclusion_reasons": row["quarantine_reasons"].split(";") if row["quarantine_reasons"] else [],
        "validation_scaled_scores": actual["scores"], "top_rank": rank,
        "correct_top_rank": rank == row["class_label"], "abstained": actual["abstained"],
        "live_vs_frozen_max_absolute_score_difference": delta,
        "live_vs_archived_max_absolute_score_difference": archived_delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    chosen, historical, archive = verify_screened_cohort()
    loaded = launch.load_release()
    from research_staging.mri_input_v1 import fixtures

    with launch.create_server(*loaded, 0) as listener:
        serving = Thread(target=listener.serve_forever, daemon=True)
        serving.start()
        try:
            base = f"http://127.0.0.1:{listener.server_port}"
            with urlopen(base + "/", timeout=10) as response:
                page = response.read().decode("utf-8")
            required_notice = (
                launch.NOTICE, "Validation-scaled model scores for this slice",
                "Reliability on new patients is unverified.", "A clinical diagnosis requires specialist review.",
            )
            if not all(message in page for message in required_notice):
                raise ValueError("Required score and research disclosures are missing")
            results = [replay_case(name, chosen[name], base, loaded, historical) for name in CASES]
            # Use the Phase 3 generated black PNG rather than a clinical image.
            _, blank, _ = next(fixtures.invalid_cases())
            status, body = predict(base, blank)
            if (status != 422 or body.keys() != {"state", "error_code", "error"}
                    or body["state"] != "INPUT_REJECTED" or body["error_code"] != "constant_image"):
                raise ValueError("Blank PNG did not receive a score-free rejection")
        finally:
            listener.shutdown()
            serving.join()

    output = {
        "scope": "Retrospective diagnostic replay of seven user-selected BDNeuro slices.",
        "release": loaded[2], "disclosures_verified": list(required_notice),
        "historical_archives_verified": archive, "cases": results,
        "invalid_input": {"fixture": "synthetic black PNG", "http_status": status, "body": body},
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{len(results)} diagnostic replays and {len(archive)} screened archives verified.")


if __name__ == "__main__":
    main()
