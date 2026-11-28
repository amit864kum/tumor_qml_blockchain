"""Report measured completion and live queue ownership without trusting stale PIDs."""

import argparse
import json
from pathlib import Path

from tfbi_hqml.research_io import digest, exclusive_lock, write_json


ROOT = Path(__file__).resolve().parents[1]


def queue_active(directory, name="training_queue.lock"):
    lock = directory / name
    if not lock.exists():
        return False
    try:
        with exclusive_lock(lock):
            return False
    except RuntimeError:
        return True


def collect(root=ROOT):
    output = root / "data/extensions"
    queue = json.loads((output / "queue_status.json").read_text())
    post = json.loads((output / "poststudy_status.json").read_text())
    verified = sum(run["status"] == "VERIFIED_VALIDATION" for run in queue["runs"])
    active = queue_active(output)
    complete = verified == 72 and queue["status"] == "ALL_72_VALIDATION_RUNS_VERIFIED"
    status = "COMPLETE" if complete else ("RUNNING" if active else "STOPPED_REQUIRES_RESUME")
    result = {
        "training_status": status,
        "recorded_training_status": queue["status"],
        "verified_core_runs": verified,
        "total_core_runs": len(queue["runs"]),
        "unfinished_core_runs": len(queue["runs"]) - verified,
        "current_run": queue.get("current_run") if not complete else None,
        "queue_lock_held": active,
        "poststudy_jobs_verified": sum(job["status"] == "VERIFIED" for job in post["jobs"]),
        "technical_batches_complete": complete and post["status"] == "ALL_22_POSTSTUDY_JOBS_VERIFIED",
        "full_project_complete": False,
        "external_requirements": [
            "Qualified clinical review of masks and educational information",
            "Verified patient grouping from source custodians, or explicit unresolved-independence limitation",
            "Author identities, affiliations, contributions, funding/conflict and institutional declarations",
            "Conference selection, venue-specific formatting, and final author review",
        ],
        "resume_command": "python experiments/continue_remaining.py --with-supplementary",
        "note": "Status is a point-in-time snapshot. No expert review, author declaration, or patient identity is inferred from training completion.",
    }
    suite = root / "data/supplementary/suite_v1"
    if (suite / "suite.json").is_file():
        record = json.loads((suite / "suite.json").read_text())
        suite_active = queue_active(suite.parent, suite.name + ".lock")
        suite_status = record["status"]
        if suite_status == "RUNNING" and not suite_active:
            suite_status = "STOPPED_REQUIRES_RESUME"
        reports = record.get("validation_report_sha256", {})
        report_verified = (
            set(reports) == {"verified_validation_runs.csv", "validation_summary.json"}
            and all((suite / name).is_file() and digest(suite / name) == checksum
                    for name, checksum in reports.items())
        )
        result["supplementary"] = {
            "status": suite_status,
            "verified_runs": sum(run["status"] == "ARTIFACTS_VERIFIED" for run in record["runs"]),
            "total_runs": len(record["runs"]),
            "current_run": record.get("current_run"),
            "queue_lock_held": suite_active,
            "validation_report_verified": report_verified,
        }
        result["technical_batches_complete"] = (
            result["technical_batches_complete"]
            and suite_status == "ALL_SUPPLEMENTARY_VALIDATION_RUNS_VERIFIED"
            and result["supplementary"]["verified_runs"] == result["supplementary"]["total_runs"] == 189
            and report_verified
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = collect()
    if args.write:
        write_json(ROOT / "data/extensions/live_status.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
