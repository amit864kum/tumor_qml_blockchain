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
