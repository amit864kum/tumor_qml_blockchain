"""Check plan coverage and safe publication/recovery of supplementary outputs."""

import importlib.util
from collections import Counter
from pathlib import Path

import pytest


spec=importlib.util.spec_from_file_location("supplementary_suite",Path(__file__).resolve().parents[1]/"experiments/supplementary_suite.py")
suite=importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def test_full_plan_has_unique_paired_cells_and_capacity_baselines():
    rows=suite.recipes(("resnet50","efficientnet_b0","mobilenet_v2"),(17,29,53))
    assert len(rows)==len({row["run_id"] for row in rows})==189
    assert Counter(row["model_spec"]["head"] for row in rows)=={
        "global_linear":9,"larger_mlp":18,"matched_classical":81,"quantum":81}
    for row in rows:
        if row["model_spec"]["head"]=="quantum":
            counterpart={**row["model_spec"],"head":"matched_classical"}
            assert any(r["model_spec"]==counterpart and r["seed"]==row["seed"] and r["variant"]=="M7" for r in rows)


def test_interrupted_export_never_publishes_partial_output(tmp_path):
    target=tmp_path/"validation"
    def interrupted(destination):
        destination.mkdir()
        (destination/"predictions.csv").write_text("partial")
        raise InterruptedError("Synthetic output interruption")
    with pytest.raises(InterruptedError):
        suite.publish_stage(target,"evaluation.json",interrupted)
    assert not target.exists()
    assert list((tmp_path/"_staging").rglob("predictions.csv"))
    def completed(destination):
        destination.mkdir()
        (destination/"evaluation.json").write_text("complete")
    suite.publish_stage(target,"evaluation.json",completed)
    assert (target/"evaluation.json").read_text()=="complete"
    suite.publish_stage(target,"evaluation.json",lambda _:pytest.fail("Completed export repeated"))


def test_existing_partial_published_output_is_preserved(tmp_path):
    target=tmp_path/"calibration"
    target.mkdir()
    (target/"partial.txt").write_text("retain evidence")
    with pytest.raises(FileExistsError,match="requires review"):
        suite.publish_stage(target,"calibration.json",lambda _:None)
    assert (target/"partial.txt").read_text()=="retain evidence"
