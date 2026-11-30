"""Deferred tests for validation-only fitting, coverage rules, and model binding."""

import numpy as np
import pytest
from scipy.special import softmax

from tfbi_hqml.calibration import (
    apply_record, fit_temperature, nll, read_evidence, select_abstention, validation_membership_digest,
)
from tfbi_hqml.research_io import digest, write_csv, write_json


def test_temperature_fit_does_not_worsen_validation_nll():
    logits=np.tile([12.,-6.,-6.,-6.],(80,1))
    labels=np.arange(80)%4
    temperature=fit_temperature(logits,labels)
    assert .01<=temperature<=100
    assert nll(logits,labels,temperature)<=nll(logits,labels)
    assert np.array_equal(logits.argmax(1),(logits/temperature).argmax(1))


def test_equal_confidence_ties_cannot_be_split_to_meet_risk_rule():
    probabilities=np.tile([.9,.04,.03,.03],(40,1))
    labels=np.array([0]*20+[1]*20)
    rule=select_abstention(probabilities,labels,max_error=.1,min_coverage=.1,min_count=5)
    assert rule["accept_none"] and rule["threshold"] is None


def test_calibration_application_is_bound_to_model_and_preserves_rule():
    records=[{"sample_id":"val","class_label":"glioma","leakage_group_id":"v","final_split":"validation"}]
    identity={"checkpoint_sha256":"checkpoint","manifest_sha256":"manifest","config_sha256":"config","run_id":"run"}
    record={"schema_version":1,**identity,"fit_split":"validation","fit_stress":"clean", "temperature":2.,
            "validation_membership_sha256":validation_membership_digest(records),
            "abstention":{"accept_none":False,"threshold":.8}}
    logits=np.array([[8.,0.,0.,0.],[0.,0.,0.,0.]])
    probability,accepted=apply_record(record,logits,identity,records)
    assert np.allclose(probability,softmax(logits/2,axis=1))
    assert accepted.tolist()==[True,False]
    with pytest.raises(ValueError,match="does not match"):
        apply_record(record,logits,{**identity,"checkpoint_sha256":"different"},records)


def test_test_evidence_cannot_be_used_for_fitting(tmp_path):
    predictions=tmp_path/"predictions.csv"
    write_csv(predictions,[{"sample_id":"test"}])
    evaluation=tmp_path/"evaluation.json"
    write_json(evaluation,{"split":"test","stress":"clean","predictions_sha256":digest(predictions)})
    with pytest.raises(ValueError,match="clean validation"):
        read_evidence(predictions,evaluation,tmp_path/"unused_manifest.csv",fitting=True)
