import json
import sys

import pytest

from experiments.dataset_audit import run_resolution_pilot as pilot


CLASSES = ("glioma", "meningioma", "pituitary", "no_tumor")


def from_confusion(matrix):
    rows = [dict(y_true=true, y_pred=pred)
            for true, counts in enumerate(matrix) for pred, n in enumerate(counts) for _ in range(n)]
    return pilot.classification_metrics(rows, CLASSES)


def test_progression_checks_each_prespecified_safeguard():
    baseline = from_confusion([[100, 20, 10, 8], [11, 19, 1, 0], [0, 0, 10, 3], [4, 2, 2, 172]])
    improved = from_confusion([[117, 10, 6, 5], [8, 22, 1, 0], [0, 0, 11, 2], [4, 2, 2, 172]])
    assert pilot.progression(baseline, improved, CLASSES)["advance_384"]
    swapped_errors = from_confusion([[117, 10, 6, 5], [8, 22, 1, 0], [0, 0, 11, 2], [3, 2, 3, 172]])
    verdict = pilot.progression(baseline, swapped_errors, CLASSES)
    assert verdict["checks"]["no_tumor_to_any_tumor_held"]
    assert not verdict["checks"]["no_tumor_to_pituitary_held"]
    assert not verdict["advance_384"]
    assert not pilot.progression(baseline, baseline, CLASSES)["advance_384"]


def test_low_memory_gate_creates_no_run_and_launches_no_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot, "FUTURE_RUNS", tmp_path / "future_runs")
    monkeypatch.setattr(pilot, "launch_check", lambda: {"checks": {"ram": False, "disk": True}})
    monkeypatch.setattr(sys, "argv", ["run_resolution_pilot"])
    assert pilot.main() == 2
    assert not pilot.FUTURE_RUNS.exists()


@pytest.mark.parametrize(("same_initial_state", "resume"), ((True, False), (False, False), (True, True)))
def test_evaluation_waits_for_both_matching_fits(monkeypatch, tmp_path, same_initial_state, resume):
    operations = []

    class Process:
        exitcode = 0

        def __init__(self, target, args):
            self.stage, self.size, self.output = args

        def start(self):
            operations.append((self.stage, self.size))
            if self.stage == "fit":
                folder = self.output / str(self.size)
                folder.mkdir()
                state = "shared" if same_initial_state else str(self.size)
                (folder / "fit.json").write_text(json.dumps({"initial_state_sha256": state}), encoding="utf-8")

        def join(self, timeout):
            assert 0 < timeout <= pilot.TIME_LIMIT

        def is_alive(self):
            return False

    class Context:
        Process = None

    monkeypatch.setattr(Context, "Process", Process)
    monkeypatch.setattr(pilot.multiprocessing, "get_context", lambda method: Context())
    monkeypatch.setattr(pilot, "launch_check", lambda: {"checks": {"ram": True}})
    monkeypatch.setattr(pilot, "compare", lambda output: {"advance_384": False})
    if resume:
        folder = tmp_path / "224"
        folder.mkdir()
        (folder / "fit.json").write_text(json.dumps({"initial_state_sha256": "shared"}), encoding="utf-8")
        monkeypatch.setattr(pilot, "completed_fit", lambda path: pilot.read_json(path / "fit.json"))
    if same_initial_state:
        elapsed_before = 300 if resume else 0
        pilot.execute_pair(tmp_path, elapsed_before=elapsed_before, resume=resume)
        started_fits = [("fit", 384)] if resume else [("fit", 224), ("fit", 384)]
        assert operations == started_fits + [("evaluate", 224), ("evaluate", 384)]
        assert pilot.read_json(tmp_path / "comparison.json")["elapsed_seconds"] >= elapsed_before
    else:
        with pytest.raises(ValueError, match="different states"):
            pilot.execute_pair(tmp_path)
        assert operations == [("fit", 224), ("fit", 384)]
        assert not (tmp_path / "comparison.json").exists()
