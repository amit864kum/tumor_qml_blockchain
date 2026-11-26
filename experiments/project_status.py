"""Report measured completion and live queue ownership without trusting stale PIDs."""

import argparse
import json
from pathlib import Path

from tfbi_hqml.research_io import exclusive_lock, write_json


ROOT = Path(__file__).resolve().parents[1]


def queue_active(directory):
    lock = directory / "training_queue.lock"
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
    return {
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
        "resume_command": "python experiments/continue_remaining.py",
        "note": "Status is a point-in-time snapshot. No expert review, author declaration, or patient identity is inferred from training completion.",
    }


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
