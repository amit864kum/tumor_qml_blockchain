from copy import deepcopy
from datetime import date
from http.client import HTTPConnection
import json
from threading import Thread
from unittest.mock import Mock

import pytest

from research_release.treatment_v1 import engine, launch


AS_OF = date(2026, 11, 30)


@pytest.fixture
def recommender():
    return engine.load_recommender()


@pytest.mark.parametrize(("case", "state", "rule", "clue"), [
    ("gbm-reference", engine.OPTIONS, "GBM-TMZ-01", None),
    ("gbm-unmethylated", engine.OPTIONS, "GBM-TMZ-01", None),
    ("gbm-missing-mgmt", engine.MISSING, None, "MGMT promoter"),
    ("gbm-allergy", engine.REVIEW, None, "Relevant drug hypersensitivity review"),
    ("gbm-conflict", engine.REVIEW, None, "IDH status"),
    ("glioma-unknown", engine.MISSING, None, "Confirmed tumor subtype"),
    ("glioma-other", engine.UNSUPPORTED, None, None),
    ("prl-reference", engine.OPTIONS, "PIT-CAB-01", None),
    ("prl-lab-pending", engine.MISSING, None, "Prolactin result interpreted by the specialist"),
    ("prl-pregnancy-unknown", engine.MISSING, None, "Pregnancy or lactation review"),
    ("prl-pregnancy-flag", engine.REVIEW, None, "Pregnancy or lactation review"),
    ("prl-valve-flag", engine.REVIEW, None, "Cardiovascular and fibrosis review"),
    ("pituitary-nonfunctioning", engine.NO_MEDICINE, "PIT-NF-01", None),
    ("men-stable", engine.OPTIONS, "MEN-OBS-01", None),
    ("men-growing", engine.OPTIONS, "MEN-SURG-01", None),
    ("men-growing-no-review", engine.MISSING, None, "Specialist surgical and anatomy review"),
    ("men-recurrent", engine.OPTIONS, "MEN-RT-01", None),
    ("no-tumor", engine.NO_MEDICINE, None, None),
    ("unconfirmed", engine.MISSING, None, "Simulated clinician confirmation"),
    ("unsupported", engine.UNSUPPORTED, None, None),
])
def test_fictional_cases(recommender, case, state, rule, clue):
    result = recommender.evaluate(case, True, as_of=AS_OF)
    assert result["state"] == state
    options = result["options"]
    evidence = [item for item in options] + ([result["rationale"]] if "rationale" in result else [])
    assert [item["id"] for item in evidence] == ([rule] if rule else [])
    assert all(item["sources"] and item["review_status"] == engine.PENDING for item in evidence)
    assert all(item["requires_clinician"] is True for item in evidence)
    assert result["notice"] == engine.NOTICE
    if clue:
        assert clue in result["missing"] + result["concerns"]
    for option in options:
        assert not ({"dose", "prescription", "frequency", "ranking", "instruction"} & set(option))


def test_fields_change_options_without_renaming_the_case(recommender):
    registry = engine.read_registry("rules.json")
    case = deepcopy(recommender.cases["men-stable"])
    before = recommender.evaluate(case["id"], True, as_of=AS_OF)
    case["facts"].update(growth="yes", local_review="surgery_for_discussion")
    after = engine.Recommender(registry, [case]).evaluate(case["id"], True, as_of=AS_OF)
    assert before["case_id"] == after["case_id"]
    assert [option["id"] for option in before["options"]] == ["MEN-OBS-01"]
    assert [option["id"] for option in after["options"]] == ["MEN-SURG-01"]


@pytest.mark.parametrize("failure", [
    "stale_source", "missing_source", "missing_version", "untrusted_url", "review_rejected", "missing_rule_date",
])
def test_evidence_fail_closed(failure):
    registry = engine.read_registry("rules.json")
    rule = registry["pathways"][0]["rules"][0]
    if failure == "stale_source":
        registry["sources"]["asco"]["recheck_by"] = "2026-11-29"
    elif failure == "missing_source":
        del registry["sources"]["asco"]
    elif failure == "missing_version":
        del registry["sources"]["asco"]["version"]
    elif failure == "untrusted_url":
        registry["sources"]["asco"]["url"] = "https://doi.org.example.org/source"
    elif failure == "review_rejected":
        rule["review_status"] = "REJECTED"
    else:
        del rule["last_verified"]
    cases = engine.read_registry("cases.json")["cases"]
    result = engine.Recommender(registry, cases).evaluate("gbm-reference", True, as_of=AS_OF)
    assert result["state"] == engine.REVIEW
    assert not result["options"]


def test_profile_catalog_and_rule_reject_real_provenance(recommender):
    assert len(recommender.catalog()["cases"]) == 20
    case = deepcopy(recommender.cases["gbm-reference"])
    case["provenance"] = "hospital_chart"
    with pytest.raises(ValueError, match="fictional"):
        engine.Recommender(engine.read_registry("rules.json"), [case])


def test_confirmation_cannot_be_inferred(recommender):
    for flag in (False, None, 1, "true"):
        result = recommender.evaluate("gbm-reference", flag, as_of=AS_OF)
        assert result["state"] == engine.REVIEW and not result["options"]
    with pytest.raises(ValueError, match="bundled fictional"):
        recommender.evaluate("glioma", True, as_of=AS_OF)


@pytest.fixture
def candidate(recommender, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(launch.ROOT / "experiments"))
    from launch_research_app_20261128 import import_verified_app
    app = import_verified_app()
    from research_staging.mri_input_v1 import server

    model = Mock(side_effect=AssertionError("Treatment routes must not call the model."))
    runtime = {"frozen_module_path": app.__file__, "app_release": launch.frozen.BUILD_ID}
    medicine = launch.ROOT / "output/mri_final_working/data/clinical_knowledge_base/medicine_reference.json"
    loaded = server, model, runtime, medicine, {}, None
    # Use the recorded evidence date for deterministic tests after a future source recheck.
    evaluate = recommender.evaluate
    monkeypatch.setattr(recommender, "evaluate", lambda case, confirm: evaluate(case, confirm, as_of=AS_OF))
    with launch.create_server(loaded, recommender, 0) as listener:
        serving = Thread(target=listener.serve_forever, daemon=True)
        serving.start()
        try:
            yield listener.server_port
            model.assert_not_called()
        finally:
            listener.shutdown()
            serving.join()


def request(port, method, path, body=None, headers=None):
    http = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        http.request(method, path, body=body, headers=headers or {})
        res = http.getresponse()
        return res.status, res.read()
    finally:
        http.close()


def test_separate_http_routes(candidate):
    status, home = request(candidate, "GET", "/")
    assert status == 200 and b'href="/treatment-options"' in home
    status, html = request(candidate, "GET", "/treatment-options")
    assert status == 200 and engine.NOTICE.encode() in html
    status, payload = request(candidate, "GET", "/treatment-options/cases")
    assert status == 200 and len(json.loads(payload)["cases"]) == 20
    status, payload = request(candidate, "GET", "/medicine?diagnosis=glioma&confirmed=true")
    assert status == 200 and json.loads(payload)["status"] == "EDUCATIONAL_OVERVIEW"
    assert json.loads(payload)["clinical_recommendation_provided"] is False
    status, payload = request(candidate, "POST", "/treatment-options",
                              '{"case_id":"gbm-reference","independent_confirmation":true}',
                              {"Content-Type": "application/json"})
    assert status == 200 and json.loads(payload)["options"][0]["id"] == "GBM-TMZ-01"


@pytest.mark.parametrize(("payload", "headers", "code"), [
    ('{"case_id":"gbm-reference","independent_confirmation":false}', {}, 200),
    ('{"case_id":"glioma","independent_confirmation":true}', {}, 400),
    ('{"case_id":"gbm-reference","independent_confirmation":"true"}', {}, 400),
    ('{"top_class":"glioma","score":0.999}', {}, 400),
    ('{"case_id":"gbm-reference","independent_confirmation":true,"request":"dose"}', {}, 400),
    ('{"case_id":"prl-reference","independent_confirmation":true,"request":"prescribe"}', {}, 400),
    ('{"case_id":"gbm-reference","independent_confirmation":true,"profile":{"idh":"wild_type"}}', {}, 400),
    ('{"case_id":"gbm-reference","case_id":"prl-reference","independent_confirmation":true}', {}, 400),
    ('null', {}, 400),
    ('x' * 257, {}, 400),
    ('{}', {"Origin": "https://external.example"}, 403),
    ('{}', {"Content-Type": "text/plain"}, 415),
])
def test_candidate_rejects_nonfictional_or_unconfirmed_requests(candidate, payload, headers, code):
    status, body = request(candidate, "POST", "/treatment-options", payload,
                           {"Content-Type": "application/json", **headers})
    assert status == code
    result = json.loads(body)
    if code == 200:
        assert result["state"] == engine.REVIEW and result["options"] == []
    else:
        assert set(result) == {"error"}
