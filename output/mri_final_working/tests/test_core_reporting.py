"""Reporting must reject incomplete studies and derive the appendix from all cells."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from test_data import frozen_data
from tfbi_hqml.research_io import digest, write_csv, write_json


spec=importlib.util.spec_from_file_location("core_reporting",Path(__file__).resolve().parents[1]/"experiments/build_core_report.py")
reporting=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reporting)


def test_incomplete_training_cannot_generate_completed_manuscript(tmp_path,monkeypatch):
    output=tmp_path/"data/extensions"
    output.mkdir(parents=True)
    (output/"queue_status.json").write_text(json.dumps({"status":"RUNNING","runs":[]}))
    monkeypatch.setattr(reporting,"ROOT",tmp_path)
    with pytest.raises(ValueError,match="All 72 core runs"):
        reporting.main()
    assert not (tmp_path/"docs/submission/expanded_manuscript_appendix.md").exists()


def test_audit_rejects_score_that_disagrees_with_saved_predictions(frozen_data, tmp_path, monkeypatch):
    source_manifest, rows, _ = frozen_data
    manifest = tmp_path / "data/splits/brisc_grouped_v3_e02_masks.csv"
    manifest.parent.mkdir(parents=True)
    shutil.copyfile(source_manifest, manifest)
    collector = Path("TFBI_HQML_Results_07/results/build_results.py")
    (tmp_path / collector).parent.mkdir(parents=True)
    shutil.copyfile(reporting.ROOT / collector, tmp_path / collector)
    directory = tmp_path / "runs/run"
    directory.mkdir(parents=True)
    checkpoint = directory / "best.pt"
    checkpoint.write_bytes(b"synthetic checkpoint")
    classes = ("glioma", "meningioma", "pituitary", "no_tumor")
    predictions = []
    for row in rows:
        if row["final_split"] != "validation":
            continue
        label = classes.index(row["class_label"])
        predictions.append({"sample_id": row["sample_id"], "group_id": row["leakage_group_id"],
                            "y_true": label, "y_pred": label,
                            **{f"p_{name}": int(index == label) for index, name in enumerate(classes)}})
    write_csv(directory / "best_validation_predictions.csv", predictions)
    write_json(directory / "best_validation_metrics.json", {
        "n": 4, "accuracy": 1, "balanced_accuracy": 1, "macro_precision": 1, "macro_recall": 1,
        "macro_f1": 1, "brier": 0, "ece_15_bins": 0, "macro_roc_auc_ovr": 1,
        "confusion_matrix": [[int(i == j) for j in range(4)] for i in range(4)],
    })
    run = {"run_id": "run", "path": "runs/run", "status": "VERIFIED_VALIDATION",
           "checkpoint_sha256": digest(checkpoint), "validation_macro_f1": 1.}
    state = {"manifest_sha256": digest(manifest), "runs": [run]}
    monkeypatch.setattr(reporting, "ROOT", tmp_path)
    assert reporting.audit_validation_exports(state) == {"run": 1.}
    run["validation_macro_f1"] = .8
    with pytest.raises(ValueError, match="Recomputed macro-F1 differs from the queue"):
        reporting.audit_validation_exports(state)


def test_complete_synthetic_matrix_generates_all_24_mean_sd_rows(tmp_path,monkeypatch):
    output=tmp_path/"data/extensions"
    output.mkdir(parents=True)
    (tmp_path/"docs").mkdir()
    rows=[]
    for backbone in ("resnet50","efficientnet_b0","mobilenet_v2"):
        for variant in range(1,9):
            for seed in (17,29,53):
                run_id=f"{backbone}_M{variant}_seed{seed}"
                directory=tmp_path/"runs"/run_id
                directory.mkdir(parents=True)
                (directory/"best.pt").write_bytes(b"synthetic reporting fixture, not model weights")
                rows.append({"run_id":run_id,"backbone":backbone,"variant":f"M{variant}","seed":seed,
                    "path":f"runs/{run_id}","status":"VERIFIED_VALIDATION","epochs":50,"best_epoch":45,
                    "validation_macro_f1":.2+variant*.01+seed*.001,"checkpoint_sha256":digest(directory/"best.pt")})
    (output/"queue_status.json").write_text(json.dumps({"status":"ALL_72_VALIDATION_RUNS_VERIFIED","runs":rows}))
    monkeypatch.setattr(reporting,"ROOT",tmp_path)
    monkeypatch.setattr(reporting,"audit_validation_exports",lambda state: {
        row["run_id"]:row["validation_macro_f1"] for row in state["runs"]})
    monkeypatch.setattr(reporting.subprocess,"run",lambda *a,**k: None)
    reporting.main()
    text=(tmp_path/"docs/submission/expanded_manuscript_appendix.md").read_text()
    assert sum(line.startswith(("| resnet50 | M","| efficientnet_b0 | M","| mobilenet_v2 | M")) for line in text.splitlines())==24
    effects=json.loads((output/"core_factorial_effects.json").read_text())["effects"]
    assert all(abs(r["mean_validation_macro_f1_difference"]-.01)<1e-12 for r in effects if r["contrast"]=="quantum_minus_classical")
    assert "not a new confirmatory test study" in text
