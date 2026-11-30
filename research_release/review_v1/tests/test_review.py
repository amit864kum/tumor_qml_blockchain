from datetime import UTC, datetime
from http.client import HTTPConnection
from threading import Thread
from unittest.mock import Mock
import json
import sqlite3

import pytest

from research_release.review_v1 import launch
from research_release.review_v1.workflow import ReviewWorkspace, WorkflowError
from research_release.treatment_v1 import engine


NOW = datetime(2026, 11, 30, 8, 0, tzinfo=UTC)
REVIEWER = "demo-reviewer"
SUPERVISOR = "demo-supervisor"
COORDINATOR = "demo-coordinator"
OBSERVER = "demo-observer"


@pytest.fixture
def workspace(tmp_path):
    return ReviewWorkspace(engine.load_recommender(), tmp_path / "review.sqlite3", clock=lambda: NOW)


def assess_and_record(workspace, case_id, step):
    preview = workspace.preview(REVIEWER, case_id, step, True)
    event = workspace.record(REVIEWER, case_id, step, "review", "findings_checked", {
        "confirm": True, "assessment_sha256": preview["assessment_sha256"],
    })
    return preview, event


@pytest.mark.parametrize(("case_id", "state", "expected"), [
    ("gbm-reference", engine.OPTIONS, "GBM-TMZ-01"),
    ("prl-reference", engine.OPTIONS, "PIT-CAB-01"),
    ("men-stable", engine.OPTIONS, "MEN-OBS-01"),
    ("men-growing", engine.OPTIONS, "MEN-SURG-01"),
    ("men-recurrent", engine.OPTIONS, "MEN-RT-01"),
    ("pituitary-nonfunctioning", engine.NO_MEDICINE, None),
    ("no-tumor", engine.NO_MEDICINE, None),
    ("unconfirmed", engine.MISSING, None),
    ("gbm-missing-mgmt", engine.MISSING, None),
    ("gbm-conflict", engine.REVIEW, None),
    ("gbm-allergy", engine.REVIEW, None),
    ("prl-pregnancy-unknown", engine.MISSING, None),
    ("prl-valve-flag", engine.REVIEW, None),
    ("unsupported", engine.UNSUPPORTED, None),
])
def test_versioned_profiles_and_fail_closed_paths(workspace, case_id, state, expected):
    entry = workspace.view(OBSERVER, case_id)
    assert entry["profile"]["schema_version"] == 1
    assert entry["profile"]["provenance"]["mri_used"] is False
    assert entry["assessment"] is None
    preview, event = assess_and_record(workspace, case_id, 0)
    assert preview["result"]["state"] == state
    assert [item["id"] for item in preview["result"]["options"]] == ([expected] if expected else [])
    assert event["engine_state"] == state
    assert event["timestamp_utc"] == NOW.isoformat(timespec="microseconds")
    assert event["role"] == "reviewer"
    assert event["scope"] == "FICTIONAL_REVIEW_ONLY"
    if state not in {engine.OPTIONS, engine.NO_MEDICINE}:
        assert event["state"] == "FICTIONAL_REVIEW_WITHHELD"
        with pytest.raises(WorkflowError, match="Withheld") as failure:
            workspace.record(SUPERVISOR, case_id, 1, "approve", "review_complete", {
                "assessment_sha256": preview["assessment_sha256"],
            })
        assert failure.value.status == 409
        assert len(workspace.view(OBSERVER, case_id)["history"]) == 1


def test_workflow_rejects_then_amends_then_records_and_approves(workspace):
    case_id = "gbm-missing-mgmt"
    _, reviewed = assess_and_record(workspace, case_id, 0)
    reject = workspace.record(REVIEWER, case_id, 1, "reject", "unresolved_findings", {})
    amendment = workspace.record(COORDINATOR, case_id, 2, "amend", "new_fictional_evidence", {
        "template_id": "gbm-reference",
    })
    assert reject["previous_sha256"] == reviewed["event_sha256"]
    assert amendment["profile_revision"] == 2
    assert amendment["prior_profile_sha256"] != amendment["profile_sha256"]
    assert workspace.view(OBSERVER, case_id)["assessment"] is None
    preview, new_review = assess_and_record(workspace, case_id, 3)
    approve = workspace.record(SUPERVISOR, case_id, 4, "approve", "review_complete", {
        "assessment_sha256": preview["assessment_sha256"],
    })
    assert approve["previous_sha256"] == new_review["event_sha256"]
    assert approve["assessment_sha256"] == new_review["assessment_sha256"]
    assert approve["role"] == "supervisor"
    reopened = ReviewWorkspace(engine.load_recommender(), workspace.audit_path, clock=lambda: NOW)
    page = reopened.view(OBSERVER, case_id)
    assert [event["action"] for event in page["history"]] == ["review", "reject", "amend", "review", "approve"]
    assert page["state"] == "FICTIONAL_REVIEW_APPROVED"
    assert page["assessment"]["result"]["options"][0]["id"] == "GBM-TMZ-01"


def test_amendment_after_approval_requires_new_review(workspace):
    case_id = "gbm-reference"
    preview, _ = assess_and_record(workspace, case_id, 0)
    workspace.record(SUPERVISOR, case_id, 1, "approve", "review_complete", {
        "assessment_sha256": preview["assessment_sha256"],
    })
    workspace.record(COORDINATOR, case_id, 2, "amend", "new_fictional_evidence", {"template_id": "gbm-allergy"})
    entry = workspace.view(OBSERVER, case_id)
    assert entry["state"] == "AWAITING_FICTIONAL_REVIEW" and entry["assessment"] is None
    new_preview, _ = assess_and_record(workspace, case_id, 3)
    assert new_preview["result"]["state"] == engine.REVIEW
    assert not new_preview["result"]["options"]


def test_expired_assessment_and_recheck(workspace):
    case_id = "prl-reference"
    preview, _ = assess_and_record(workspace, case_id, 0)
    workspace.clock = lambda: datetime(2027, 5, 30, tzinfo=UTC)
    entry = workspace.view(OBSERVER, case_id)
    assert entry["state"] == "STALE_REVIEW"
    assert not entry["assessment"]["result"]["options"]
    with pytest.raises(WorkflowError, match="changed"):
        workspace.record(SUPERVISOR, case_id, 1, "approve", "review_complete", {
            "assessment_sha256": preview["assessment_sha256"],
        })
    new, _ = assess_and_record(workspace, "gbm-reference", 0)
    assert new["result"]["state"] == engine.REVIEW and not new["result"]["options"]


def test_role_separation_and_optimistic_steps(workspace):
    case_id = "men-stable"
    with pytest.raises(WorkflowError) as denied:
        workspace.preview(OBSERVER, case_id, 0, True)
    assert denied.value.status == 403
    with pytest.raises(WorkflowError, match="independent"):
        workspace.preview(REVIEWER, case_id, 0, False)
    preview = workspace.preview(REVIEWER, case_id, 0, True)
    with pytest.raises(WorkflowError, match="different"):
        workspace.record(SUPERVISOR, case_id, 0, "approve", "review_complete", {
            "assessment_sha256": preview["assessment_sha256"],
        })
    with pytest.raises(WorkflowError, match="changed"):
        workspace.record(REVIEWER, case_id, 0, "review", "findings_checked", {
            "confirm": True, "assessment_sha256": "invalid",
        })
    assess_and_record(workspace, case_id, 0)
    with pytest.raises(WorkflowError) as denied:
        workspace.record(REVIEWER, case_id, 1, "approve", "review_complete", {})
    assert denied.value.status == 403
    with pytest.raises(WorkflowError, match="record changed"):
        workspace.record(SUPERVISOR, case_id, 0, "approve", "review_complete", {
            "assessment_sha256": preview["assessment_sha256"],
        })
    with pytest.raises(WorkflowError, match="approved fictional"):
        workspace.record(COORDINATOR, case_id, 1, "amend", "new_fictional_evidence", {
            "template_id": "gbm-reference",
        })


def test_tampered_audit_fails_closed(workspace):
    assess_and_record(workspace, "men-stable", 0)
    with sqlite3.connect(workspace.audit_path) as db:
        db.execute("UPDATE case_events SET payload = ? WHERE case_id = ?", ('{}', "men-stable"))
    with pytest.raises(WorkflowError) as rejected:
        workspace.view(OBSERVER, "men-stable")
    assert rejected.value.status == 503
    with pytest.raises(WorkflowError) as rejected:
        workspace.record(REVIEWER, "men-stable", 1, "reject", "evidence_concern", {})
    assert rejected.value.status == 503


def test_sessions_are_token_bound_and_expire():
    now = 0
    sessions = launch.DemoSessions({REVIEWER, SUPERVISOR}, clock=lambda: now)
    with pytest.raises(WorkflowError):
        sessions.login(SUPERVISOR, sessions.codes[REVIEWER])
    token = sessions.login(REVIEWER, sessions.codes[REVIEWER])
    cookie = f"{launch.COOKIE}={token}"
    assert sessions.actor(cookie) == REVIEWER
    now += launch.SESSION_SECONDS
    with pytest.raises(WorkflowError, match="expired"):
        sessions.actor(cookie)


@pytest.fixture
def http(workspace, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(launch.ROOT / "experiments"))
    from launch_research_app_20261128 import import_verified_app
    frozen = import_verified_app()
    from research_staging.mri_input_v1 import server

    runtime = {"frozen_module_path": frozen.__file__, "app_release": launch.phase10.frozen.BUILD_ID}
    education = launch.ROOT / "output/mri_final_working/data/clinical_knowledge_base/medicine_reference.json"
    model = Mock(side_effect=AssertionError("Review routes must not call the classifier."))
    actors = launch.DemoSessions(workspace.config["actors"])
    with launch.create_server((server, model, runtime, education, {}, None), workspace, actors, 0) as listener:
        thread = Thread(target=listener.serve_forever, daemon=True)
        thread.start()
        try:
            yield listener.server_port, actors
            model.assert_not_called()
        finally:
            listener.shutdown()
            thread.join()


def request(port, method, path, payload=None, **overrides):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json", **overrides}
    try:
        conn.request(method, path, json.dumps(payload) if payload is not None else None, headers=headers)
        response = conn.getresponse()
        return response.status, response.headers, response.read()
    finally:
        conn.close()


def test_http_rejects_patient_data_prescriptions_and_role_forgery(http):
    port, actors = http
    path = launch.PREFIX
    assert request(port, "GET", path + "/catalog")[0] == 401
    status, headers, html = request(port, "GET", path)
    assert status == 200 and b"simulation" in html
    assert headers["X-Frame-Options"] == "DENY"
    login = {"actor_id": OBSERVER, "code": actors.codes[OBSERVER]}
    assert request(port, "POST", path + "/login", login, Origin="https://example.org")[0] == 403
    status, headers, _ = request(port, "POST", path + "/login", login)
    assert status == 200 and "HttpOnly" in headers["Set-Cookie"]
    cookie = headers["Set-Cookie"].split(";", 1)[0]
    assert request(port, "GET", path + "/case?case_id=gbm-reference", Cookie=cookie)[0] == 200
    scenario = {"case_id": "gbm-reference", "step": 0, "confirm": True}
    assert request(port, "POST", path + "/assess", scenario, Cookie=cookie)[0] == 403
    assert request(port, "POST", path + "/assess", {**scenario, "scores": {}}, Cookie=cookie)[0] == 400
    action = {"case_id": "gbm-reference", "step": 0, "action": "approve",
              "reason": "review_complete", "fields": {}, "role": "supervisor"}
    assert request(port, "POST", path + "/decision", action, Cookie=cookie)[0] == 400
    assert request(port, "POST", path + "/prescribe", {}, Cookie=cookie)[0] == 404
    assert request(port, "POST", path + "/logout", {}, Cookie=cookie)[0] == 200
    assert request(port, "GET", path + "/catalog", Cookie=cookie)[0] == 401
