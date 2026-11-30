"""Completion must be backed by artifacts, not a saved status string."""

import importlib.util
from pathlib import Path

import pytest

from tfbi_hqml.research_io import digest


spec=importlib.util.spec_from_file_location("finalization",Path(__file__).resolve().parents[1]/"experiments/finalize_extension_docs.py")
finalization=importlib.util.module_from_spec(spec)
spec.loader.exec_module(finalization)


def complete_fixture(root):
    def artifact(relative):
        path=root/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("synthetic completion test fixture")
        return digest(path)
    runs=[]
    for backbone in ("resnet50","efficientnet_b0","mobilenet_v2"):
        for variant in range(1,9):
            for seed in (17,29,53):
                run_id=f"{backbone}_M{variant}_seed{seed}"
                path=f"runs/{run_id}"
                runs.append({"run_id":run_id,"path":path,"status":"VERIFIED_VALIDATION",
                             "checkpoint_sha256":artifact(path+"/best.pt")})
    jobs=[]
    for kind,count in (("attention",9),("circuit",3),("external_audit",1),("external",9)):
        for index in range(count):
            path=f"diagnostics/{kind}/{index}.json"
            jobs.append({"kind":kind,"run_id":str(index),"status":"VERIFIED","output_sha256":{path:artifact(path)}})
    core={"status":"ALL_72_VALIDATION_RUNS_VERIFIED","runs":runs,
          "source_snapshot_sha256":{"snapshot/train.py":artifact("snapshot/train.py")},
          "config_sha256":artifact("config.yaml"),
          "manifest_sha256":artifact("data/splits/brisc_grouped_v3_e02_masks.csv")}
    post={"status":"ALL_22_POSTSTUDY_JOBS_VERIFIED","jobs":jobs}
    for path in ("docs/expanded_core_results.md","docs/submission/expanded_manuscript_appendix.md",
                 "data/extensions/core_validation_runs.csv","data/extensions/core_factorial_effects.json"):
        artifact(path)
    return core,post


def test_status_flags_without_full_matrix_rejected(tmp_path):
    with pytest.raises(ValueError,match="72 distinct"):
        finalization.verify_completion_inputs(tmp_path,{"status":"ALL_72_VALIDATION_RUNS_VERIFIED"},
                                               {"status":"ALL_22_POSTSTUDY_JOBS_VERIFIED"})


def test_changed_evidence_rejected(tmp_path):
    core,post=complete_fixture(tmp_path)
    (tmp_path/core["runs"][0]["path"]/"best.pt").write_text("changed")
    with pytest.raises(ValueError,match="changed completion evidence"):
        finalization.verify_completion_inputs(tmp_path,core,post)


def test_missing_manuscript_rejected_and_valid_reports_hashed(tmp_path):
    core,post=complete_fixture(tmp_path)
    hashes=finalization.verify_completion_inputs(tmp_path,core,post)
    assert len(hashes)==4
    (tmp_path/"docs/submission/expanded_manuscript_appendix.md").unlink()
    with pytest.raises(ValueError,match="Missing generated report"):
        finalization.verify_completion_inputs(tmp_path,core,post)
