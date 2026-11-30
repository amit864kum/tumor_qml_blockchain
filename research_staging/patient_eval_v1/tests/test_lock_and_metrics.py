"""Lock integrity, evaluator provenance and hand-checked statistical denominators."""

from copy import deepcopy
import json
import random

import pytest

from research_staging.patient_eval_v1 import __main__ as cli
from research_staging.patient_eval_v1.fixtures import create_bundle, fixture_approval, fixture_predictions
from research_staging.patient_eval_v1.locking import (amendment_from, freeze_proposal, seal, snapshot, verify_lock,
                                                     verify_lock_envelope)
from research_staging.patient_eval_v1.metrics import clustered_intervals, evaluate, percentile, scores_report
from research_staging.patient_eval_v1.schema import Bundle, Invalid, encode, sha


EXECUTED = "2020-01-02T12:02:00Z"


@pytest.fixture
def locked(bundle):
    study = snapshot(bundle)
    proposal = freeze_proposal(study)
    lock = seal(study, proposal, fixture_approval(proposal))
    return study, lock, fixture_predictions(study, lock)


def test_authorization_is_separate_and_bound_to_exact_proposal(bundle):
    study = snapshot(bundle)
    proposal = freeze_proposal(study)
    auth = fixture_approval(proposal)
    with pytest.raises(Invalid, match="invalid_fields"):
        seal(study, proposal, None)
    with pytest.raises(Invalid, match="authorization_proposal_mismatch"):
        seal(study, proposal, {**auth, "proposal_sha256": "0" * 64})
    with pytest.raises(Invalid, match="unexpected_approver"):
        seal(study, proposal, {**auth, "actor_id": "SYN-AUTH-OTHER"})
    with pytest.raises(Invalid, match="authorization_not_approved"):
        seal(study, proposal, {**auth, "decision": "declined"})
    manual = {**auth, "approval_mode": "recorded_human_research", "approval_id": "SYN-APP-EXTERNAL-RECORD"}
    assert seal(study, proposal, manual)["authorization"] == manual


def test_original_lock_location_is_write_once(bundle, locked):
    _, lock, _ = locked
    bundle.write_lock(lock)
    with pytest.raises(FileExistsError):
        bundle.write_lock(lock)
    saved, _ = bundle.document("restricted/locked_test/lock.json", "lock")
    assert saved == lock


@pytest.mark.parametrize("name", ["manifest.json", "protocol.json", "restricted/locked_test/references.json",
                                  "restricted/locked_test/adjudication.json"])
def test_even_equal_decoded_locked_input_with_different_bytes_fails(bundle, locked, name):
    _, lock, _ = locked
    path = bundle.root / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(Invalid, match="locked_input_drift"):
        verify_lock(snapshot(bundle), lock)


def test_amendment_needs_new_version_and_approval(bundle, locked, tmp_path):
    study, lock, _ = locked
    record = amendment_from(lock, "SYN-CHANGE-001", "corrected_reference")
    with pytest.raises(Invalid, match="amendment_requires_new_dataset_version"):
        freeze_proposal(study, record)
    new_bundle = tmp_path / "v2"
    create_bundle(new_bundle, "SYN-DATA-V2")
    new_study = snapshot(Bundle(new_bundle))
    proposed = freeze_proposal(new_study, record)
    with pytest.raises(Invalid, match="authorization_proposal_mismatch"):
        seal(new_study, proposed, lock["authorization"], amendment=record)
    new_lock = seal(new_study, proposed, fixture_approval(proposed), amendment=record)
    assert new_lock["proposal"]["amendment"]["prior_lock_id"] == lock["lock_id"]
    assert new_lock["lock_id"] != lock["lock_id"]
    verify_lock(new_study, new_lock)


def test_source_and_lock_drift_are_rejected(locked, monkeypatch):
    study, lock, _ = locked
    copy = deepcopy(lock)
    copy["authorization"]["approval_id"] = "SYN-APP-PATCHED"
    with pytest.raises(Invalid, match="lock_digest_mismatch"):
        verify_lock_envelope(copy)
    monkeypatch.setattr("research_staging.patient_eval_v1.locking.source_fingerprint", lambda: "0" * 64)
    with pytest.raises(Invalid, match="locked_input_drift"):
        verify_lock(study, lock)


@pytest.mark.parametrize("problem,code", [
    ("missing row", "paired_membership_mismatch"), ("duplicate row", "duplicate_or_outside_locked_input"),
    ("wrong input", "prediction_input_digest_mismatch"), ("wrong pipeline", "prediction_model_pipeline_mismatch"),
    ("wrong lock", "prediction_lock_mismatch"), ("incorrect score sum", "invalid_probability_sum_or_reason"),
    ("predictions before approval", "prediction_time_out_of_order"), ("probabilities invalid", "invalid_probability"),
])
def test_rejects_bad_paired_predictions(locked, problem, code):
    study, lock, predictions = locked
    arm = predictions["arms"]["classical"]
    records = arm["rows"]
    if problem == "missing row":
        records.pop()
    elif problem == "duplicate row":
        records[0] = records[1]
    elif problem == "wrong input":
        records[0]["input_sha256"] = "0" * 64
    elif problem == "wrong pipeline":
        arm["calibration_version"] = "SYN-CAL-OTHER"
    elif problem == "wrong lock":
        predictions["lock_id"] = "a" * 64
    elif problem == "incorrect score sum":
        records[0]["probabilities"]["glioma"] = 0.3
    elif problem == "probabilities invalid":
        records[0]["probabilities"]["glioma"] = 2
    else:
        predictions["generated_at"] = "2020-01-01T00:00:00Z"
    with pytest.raises(Invalid, match=code):
        evaluate(study, lock, predictions, sha(encode(predictions)), EXECUTED)


def test_hand_checked_metrics_use_scored_accepted_and_eligible_denominators():
    records = [
        (0, (0.7, 0.1, 0.1, 0.1), None),
        (1, (0.15, 0.55, 0.15, 0.15), None),
        (2, (0.1, 0.1, 0.1, 0.7), None),
        (3, (0.1, 0.1, 0.7, 0.1), None),
        (3, (0.1, 0.1, 0.15, 0.65), None),
        (0, None, "missing_output"),
    ]
    row = scores_report(records, 0.65)
    assert row["accuracy_scored"] == 3 / 5
    assert row["correct_top_rank_over_eligible"] == 3 / 6
    assert row["balanced_accuracy_scored"] == 0.625
    assert row["macro_f1_scored"] == 0.625
    assert row["accepted_accuracy"] == 2 / 4 and row["coverage"] == 4 / 6
    assert row["incorrect_accepted"] == 2 and row["abstained"] == row["unavailable"] == 1
    assert row["confusion_matrix_scored"] == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1]]
    assert row["decision_matrix_eligible"][0] == [1, 0, 0, 0, 0, 1]
    assert row["tumor_binary_counts"]["accepted_tumor_as_no_tumor"] == 1
    assert row["tumor_binary_counts"]["accepted_no_tumor_as_tumor"] == 1
    assert row["class_metrics_scored"]["pituitary"]["specificity"] == 0.75
    assert row["class_metrics_scored"]["pituitary"]["sensitivity"] == 0
    assert row["calibration_scored"]["brier_sum_over_classes"] == pytest.approx(0.639)
    assert row["calibration_scored"]["top_label_ece_10_equal_bins"] == pytest.approx(0.38)


def test_many_correlated_slices_cannot_replace_an_adequate_patient_count():
    cases = {str(i): [(0, (0.7, 0.1, 0.1, 0.1), None)] * 100 for i in range(2)}
    result = clustered_intervals({"classical": cases, "hybrid": cases}, {"seed": 7, "replicates": 200, "min_clusters": 10}, 0.65)
    assert result["clusters"] == 2
    assert result["status"] == "insufficient_patient_clusters" and result["intervals"] == {}


def test_cluster_resamples_move_all_slices_from_each_patient_together():
    correct = (0, (1, 0, 0, 0), None)
    wrong = (0, (0, 1, 0, 0), None)
    patient_lengths = [j + 1 for j in range(10)]
    cases = {str(j): [correct if j < 5 else wrong] * n for j, n in enumerate(patient_lengths)}
    config = {"seed": 7, "replicates": 200, "min_clusters": 10}
    result = clustered_intervals({"classical": cases, "hybrid": cases}, config, 0.65)
    rng = random.Random(7)
    values = []
    for _ in range(200):
        draw = rng.choices(range(10), k=10)
        values.append(sum(patient_lengths[j] for j in draw if j < 5) / sum(patient_lengths[j] for j in draw))
    intervals = result["intervals"]
    assert intervals["classical"]["accuracy_scored"]["interval"] == [percentile(sorted(values), q) for q in (0.025, 0.975)]
    assert intervals["hybrid_minus_classical"]["accuracy_scored"]["interval"] == [0, 0]
    assert intervals["classical"]["macro_f1_scored"]["interval"] is None


def test_paired_demo_reproduces_and_retains_explicit_limits(locked):
    study, lock, predictions = locked
    fingerprints = sha(encode(predictions))
    first = evaluate(study, lock, predictions, fingerprints, EXECUTED)
    assert encode(first) == encode(evaluate(study, lock, predictions, fingerprints, EXECUTED))
    assert first["counts"]["overall"] == {"patients": 16, "studies": 20, "images": 40}
    assert first["paired_common_scored"] == 38
    assert first["arms"]["classical"]["eligible"] == first["arms"]["hybrid"]["eligible"] == 40
    assert first["intervals"]["clusters"] == 16 and first["intervals"]["paired_cluster_draws"] is True
    assert first["missing_locked_reference_rows"] == 2
    assert first["clinical_validation"] is False and first["patient_diagnostic_accuracy"] is None
    assert first["provenance"]["institutional_approval_verified"] is False
    assert first["provenance"]["approval_mode"] == "synthetic_fixture"
    assert first["unit"] == "patient_grouped_slice"


def test_cli_missing_lock_stops_before_opening_test_outcomes(bundle, tmp_path, monkeypatch, capsys):
    read = Bundle.read

    def check(self, name, where, **kwargs):
        assert name == "restricted/locked_test/lock.json"
        return read(self, name, where, **kwargs)

    monkeypatch.setattr(Bundle, "read", check)
    monkeypatch.setattr("sys.argv", ["patient-eval", "evaluate", "--bundle", str(bundle.root), "--output", str(tmp_path / "not-created")])
    assert cli.main() == 2
    failure = json.loads(capsys.readouterr().err)
    assert failure["error_code"] == "artifact_unavailable" and failure["location"] == "lock"
