"""Synthetic train/recovery/logit/calibration flows; no scientific test data."""

import json
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

from test_data import frozen_data
from tfbi_hqml import train as training
from tfbi_hqml.calibration import apply, fit
from tfbi_hqml.evaluate import evaluate
from tfbi_hqml.research_io import digest, read_csv
from tfbi_hqml.supplementary_train import run


@pytest.mark.parametrize("head,variant,wires,layers", (
    ("global_linear","M1",4,2),
    ("larger_mlp","M7",4,2),
    ("matched_classical","M7",2,1),
    ("quantum","M8",2,1),
    ("quantum","M2",6,4),
))
def test_supplementary_recovery_evaluation_and_calibration(frozen_data,tmp_path,monkeypatch,head,variant,wires,layers):
    if head=="quantum":
        pytest.importorskip("pennylane")
    manifest,_,_=frozen_data
    config=yaml.safe_load((Path(__file__).resolve().parents[1]/"config.yaml").read_text())
    config["training"].update(maximum_total_epochs=2,num_dataloader_workers_initial=0,
        microbatch_size=1,gradient_accumulation_steps=2,frozen_backbone_warmup_epochs_initial=1)
    config_path=tmp_path/"config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    review=tmp_path/"review.json"
    review.write_text(json.dumps({"approved":True,"reviewer":"Synthetic fixture",
        "config_sha256":digest(config_path),"manifest_sha256":digest(manifest)}))
    directory=tmp_path/"run"
    args=Namespace(config=config_path,manifest=manifest,data_root=tmp_path,run_dir=directory,
        backbone="mobilenet_v2",variant=variant,head=head,wires=wires,layers=layers,hidden=16,
        seed=17,epochs=2,verify_hashes=True,no_pretrained=True,perturbation_review=review,
        resume=False,save_last_epoch=True,dataloader_workers=0)
    save=training.save_checkpoint
    def interrupt(path,state):
        save(path,state)
        if path.name=="last_epoch.pt" and state["epoch"]==1:
            raise InterruptedError("Synthetic checkpoint interruption")
    monkeypatch.setattr(training,"save_checkpoint",interrupt)
    with pytest.raises(InterruptedError):
        run(args)
    monkeypatch.setattr(training,"save_checkpoint",save)
    args.resume=True
    if head=="quantum" and wires==2:
        args.layers=2
        with pytest.raises(ValueError,match="Recovery checkpoint"):
            run(args)
        args.layers=layers
    run(args)
    history=json.loads((directory/"history.json").read_text())
    assert len(history["epochs"])==2
    assert history["model_spec"]["wires"]==wires
    assert all("logit_glioma" in r for r in read_csv(directory/"best_validation_predictions.csv"))
    validation=tmp_path/"validation"
    evaluation=Namespace(config=config_path,manifest=manifest,data_root=tmp_path,
        checkpoint=directory/"best.pt",out_dir=validation,split="validation",stress="clean",
        unlock_final_test=False,test_authorization=None,export_logits=True)
    evaluate(evaluation)
    metadata=json.loads((validation/"evaluation.json").read_text())
    assert metadata["run_id"]==history["run_id"] and metadata["logits_exported"]
    calibrated=tmp_path/"calibration"
    fit(Namespace(predictions=validation/"predictions.csv",evaluation=validation/"evaluation.json",
        manifest=manifest,out_dir=calibrated,max_error=.2,min_coverage=.5,min_count=1,confidence=.95))
    fitted=json.loads((calibrated/"calibration.json").read_text())
    assert fitted["fit_split"]=="validation" and fitted["fit_samples"]==4
    assert fitted["validation_nll_after"]<=fitted["validation_nll_before"]+1e-10
    selection=tmp_path/"synthetic_test_authorization.json"
    selection.write_text(json.dumps({"locked_before_test":True,"reviewer":"Synthetic only",
        "signed_utc":"2020-01-01T00:00:00+00:00","preselected_run_ids":[history["run_id"]],
        "checkpoint_sha256_by_run":{history["run_id"]:digest(directory/"best.pt")},
        "config_sha256":digest(config_path),"manifest_sha256":digest(manifest),"stress_settings":[]}))
    evaluation.out_dir=tmp_path/"test"
    evaluation.split="test"
    evaluation.unlock_final_test=True
    evaluation.test_authorization=selection
    evaluate(evaluation)
    apply(Namespace(predictions=evaluation.out_dir/"predictions.csv",evaluation=evaluation.out_dir/"evaluation.json",
        manifest=manifest,calibration=calibrated/"calibration.json",out_dir=tmp_path/"calibrated_test"))
    applied=json.loads((tmp_path/"calibrated_test/calibrated_evaluation.json").read_text())
    assert applied["temperature"]==fitted["temperature"]
    assert applied["split"]=="test" and applied["n"]==4
