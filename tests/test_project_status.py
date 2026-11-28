"""A recorded RUNNING flag must never hide a dead training process."""

import importlib.util
import json
from pathlib import Path

from tfbi_hqml.research_io import exclusive_lock


spec = importlib.util.spec_from_file_location("project_status", Path(__file__).resolve().parents[1] / "experiments/project_status.py")
status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(status)


def fixture(root, complete=False):
    output = root / "data/extensions"
    output.mkdir(parents=True)
    queue = {"status": "ALL_72_VALIDATION_RUNS_VERIFIED" if complete else "RUNNING",
             "runs": [{"status": "VERIFIED_VALIDATION" if complete or i < 8 else "QUEUED"} for i in range(72)],
             "current_run": "synthetic_M3"}
    (output / "queue_status.json").write_text(json.dumps(queue))
    (output / "poststudy_status.json").write_text(json.dumps({
        "status": "ALL_22_POSTSTUDY_JOBS_VERIFIED", "jobs": [{"status": "VERIFIED"}] * 22}))
    return output


def test_stale_running_flag_is_reported_stopped(tmp_path):
    fixture(tmp_path)
    result = status.collect(tmp_path)
    assert result["training_status"] == "STOPPED_REQUIRES_RESUME"
    assert result["unfinished_core_runs"] == 64
    assert result["full_project_complete"] is False


def test_live_queue_lock_is_reported_running(tmp_path):
    output = fixture(tmp_path)
    with exclusive_lock(output / "training_queue.lock"):
        assert status.collect(tmp_path)["training_status"] == "RUNNING"
    assert status.collect(tmp_path)["training_status"] == "STOPPED_REQUIRES_RESUME"


def test_technical_completion_does_not_invent_human_review(tmp_path):
    fixture(tmp_path, complete=True)
    result = status.collect(tmp_path)
    assert result["technical_batches_complete"]
    assert result["training_status"] == "COMPLETE"
    assert not result["full_project_complete"]


def test_supplementary_progress_uses_live_lock_and_verified_artifacts(tmp_path):
    fixture(tmp_path, complete=True)
    suite = tmp_path / "data/supplementary/suite_v1"
    suite.mkdir(parents=True)
    (suite / "suite.json").write_text(json.dumps({
        "status": "RUNNING", "current_run": "second",
        "runs": [{"status": "ARTIFACTS_VERIFIED"}, {"status": "RUNNING"}],
    }))
    with exclusive_lock(suite.parent / "suite_v1.lock"):
        active = status.collect(tmp_path)["supplementary"]
    result = status.collect(tmp_path)
    stopped = result["supplementary"]
    assert active["status"] == "RUNNING"
    assert stopped["status"] == "STOPPED_REQUIRES_RESUME"
    assert stopped["verified_runs"] == 1
    assert stopped["total_runs"] == 2
    assert not result["technical_batches_complete"]


def test_supplementary_completion_requires_intact_report(tmp_path):
    fixture(tmp_path, complete=True)
    suite = tmp_path / "data/supplementary/suite_v1"
    suite.mkdir(parents=True)
    names = ("verified_validation_runs.csv", "validation_summary.json")
    for name in names:
        (suite / name).write_text("verified evidence")
    (suite / "suite.json").write_text(json.dumps({
        "status": "ALL_SUPPLEMENTARY_VALIDATION_RUNS_VERIFIED",
        "runs": [{"status": "ARTIFACTS_VERIFIED"}] * 189,
        "validation_report_sha256": {name: status.digest(suite / name) for name in names},
    }))
    assert status.collect(tmp_path)["technical_batches_complete"]
    (suite / "validation_summary.json").write_text("changed")
    assert not status.collect(tmp_path)["technical_batches_complete"]
