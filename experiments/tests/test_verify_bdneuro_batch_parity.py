"""Regression tests for score and decision parity at the frozen cutoff."""

import pytest

from experiments.dataset_audit.verify_bdneuro_batch_parity import compare, csv_scores


THRESHOLD = 0.6886108776539789
APP = {
    "glioma": 0.28251938695233286, "meningioma": 0.013129245027502836,
    "pituitary": 0.015740321824716092, "no_tumor": 0.6886110461954483,
}
BATCH = {
    "glioma": 0.2825200624140249, "meningioma": 0.01312926659131917,
    "pituitary": 0.015740297610248543, "no_tumor": 0.6886103733844074,
}


def test_same_batch_result_does_not_run_singleton():
    def unexpected_replay():
        pytest.fail("Matching batched result does not need another inference")

    result = compare(APP, APP, THRESHOLD, unexpected_replay)
    assert result["status"] == "batch_match"
    assert result["app_abstained"] is False


@pytest.mark.parametrize(("singleton_scores", "status"), [
    (APP, "batch_only_difference"),
    (BATCH, "singleton_mismatch"),
])
def test_crossing_cutoff_within_score_tolerance_rechecks_singleton(singleton_scores, status):
    result = compare(APP, BATCH, THRESHOLD, lambda: singleton_scores)

    assert result["status"] == status
    assert result["batch"]["abstained"] is True
    assert result["app_abstained"] is False
    assert result["batch"]["top_class"] == result["app_top_class"] == "no_tumor"


def test_large_score_difference_requires_recheck_even_when_decision_matches():
    batch = {**APP, "no_tumor": APP["no_tumor"] + 1e-4, "glioma": APP["glioma"] - 1e-4}

    result = compare(APP, batch, THRESHOLD, lambda: APP)
    assert result["status"] == "batch_only_difference"
    assert result["batch"]["abstained"] == result["app_abstained"]


def test_invalid_scores_fail_before_comparison():
    row = {"relative_path": "slice.jpg", **{f"app_{label}": str(value) for label, value in APP.items()},
           "app_no_tumor": "nan"}
    with pytest.raises(ValueError, match="Invalid score vector"):
        csv_scores(row, "app_")
