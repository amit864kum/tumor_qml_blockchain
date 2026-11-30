"""Read-only reconstruction of archived metrics and Phase 3 artifact integrity."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

from launch_mri_input_staging_v1 import BUILD, PROJECT, RELEASE, verify_shared_sources


CLASSES = ("glioma", "meningioma", "pituitary", "no_tumor")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_digest(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected.lower():
            raise ValueError(f"Unexpected digest for {path}")


def reconstruct(directory, temperature, cutoff):
    path = directory / "predictions.csv"
    verify_digest(path, read_json(directory / "evaluation.json")["predictions_sha256"])
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    total = correct = accepted = accepted_correct = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            label, rank = int(row["y_true"]), int(row["y_pred"])
            matrix[label][rank] += 1
            total += 1
            correct += label == rank
            scaled = [float(row[f"p_{name}"]) ** (1 / temperature) for name in CLASSES]
            if max(scaled) / sum(scaled) >= cutoff:
                accepted += 1
                accepted_correct += label == rank
    return {"n": total, "correct": correct, "accuracy": correct / total, "matrix": matrix,
            "accepted": accepted, "accepted_correct": accepted_correct,
            "accepted_incorrect": accepted - accepted_correct}


def verify(snapshot):
    verify_shared_sources()
    frozen = read_json(RELEASE / "reproducibility/final_freeze_integrity.json")
    for name, expected in frozen["unchanged_frozen_files"].items():
        verify_digest(RELEASE / name, expected)
    verify_digest(PROJECT / "output/mri_research_2026-11-28.zip", frozen["archive_sha256"])
    selection = read_json(RELEASE / "data/manifests/test_selection_record.json")
    for name, expected in selection["checkpoint_sha256_by_run"].items():
        parent = PROJECT / "data/controls" if "aug_ce_only" in name else RELEASE / "experiments/runs"
        verify_digest(parent / name / "best.pt", expected)
    prior_files = read_json(snapshot) if snapshot else []
    for row in prior_files:
        verify_digest(Path(row["Path"]), row["Hash"])

    audit = read_json(PROJECT / "output/independent_research_audit_20261129/verified_metrics.json")
    policy = read_json(RELEASE / "src/tfbi_hqml/mri_app_policy.json")
    temperature, cutoff = policy["temperature"], policy["abstention"]["threshold"]
    metrics = {}
    for cohort in ("brisc", "bdneuro"):
        for arm in ("M7", "M8"):
            for seed in (17, 29, 53):
                run = f"resnet50_{arm}_seed{seed}"
                directory = (RELEASE / "data/e03/evaluations" / run / "clean" if cohort == "brisc"
                             else RELEASE / "data/extensions/external" / run)
                key = f"{cohort}_{arm}_{seed}"
                result = reconstruct(directory, temperature, cutoff)
                recorded = audit["cohorts"][key]
                if any(result[k] != recorded[k] for k in ("n", "accuracy", "matrix")):
                    raise ValueError(f"Historical reconstruction differs for {key}")
                if arm == "M8" and seed == 53:
                    accepted = (361, 334) if cohort == "brisc" else (200, 144)
                    if (result["accepted"], result["accepted_correct"]) != accepted:
                        raise ValueError(f"Historical policy reconstruction differs for {key}")
                else:
                    # The seed-53 policy does not define an acceptance result for these checkpoints.
                    result = {key: result[key] for key in ("n", "correct", "accuracy", "matrix")}
                metrics[key] = result
    return {"prior_file_hashes_matched": len(prior_files),
            "frozen_reference_digests_matched": len(frozen["unchanged_frozen_files"]) + 1,
            "authorized_checkpoint_digests_matched": len(selection["checkpoint_sha256_by_run"]),
            "shared_source_digests_matched": len(read_json(BUILD / "frozen_sources.json")),
            "temperature": temperature, "cutoff": cutoff, "archived_cohorts": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.prior_snapshot)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"{result['prior_file_hashes_matched']} prior files and {len(result['archived_cohorts'])} historical evaluations verified.")
