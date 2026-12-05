import csv
import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from research_release.demo_v1.reference import FILES, MRI_CLASSES, SCENARIO_COLUMNS, load_reference
from research_release.demo_v1.reference_http import reference_only_server


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def context(diagnosis="Synthetic pediatric diagnosis", *, confirmed=True, **facts):
    return {"confirmed_diagnosis": diagnosis, "fictional_confirmed": confirmed, "facts": facts}


def fictional_age(value, unit="months"):
    return {"value": value, "unit": unit}


@pytest.fixture
def references(tmp_path):
    def scenario(identifier, diagnosis, **changes):
        record = dict.fromkeys(SCENARIO_COLUMNS, "Synthetic fixture text")
        record.update(scenario_id=identifier, tumor_family="Synthetic family", confirmed_diagnosis=diagnosis,
                      source_ids="SYN-SOURCE", research_paper_ids="SYN-PAPER", reviewed_on="2026-01-01",
                      source_urls="https://example.org/reference", research_paper_urls="https://example.org/paper",
                      mri_label_alone_sufficient="No", **changes)
        return record

    scenarios = [
        scenario("SYN-COMBINATION", "Synthetic pediatric diagnosis",
                 medicine_options="Synthetic agent A + B; alternative C; phase 2: synthetic agent D"),
        scenario("SYN-TRIAL", "Synthetic pediatric diagnosis", medicine_role="Investigational treatment"),
        scenario("SYN-OBS", "Synthetic observation diagnosis", medicine_options="No routine systemic medicine"),
        scenario("SYN-PIT", "Synthetic confirmed prolactinoma"),
        scenario("SYN-AMBIGUOUS", "Synthetic uncertain source"),
    ]
    write_csv(tmp_path / FILES[0], SCENARIO_COLUMNS, scenarios)
    write_csv(tmp_path / FILES[1], ["supportive_id", "medicine_role", "source_ids"],
              [{"supportive_id": "SYN-SUPPORT", "medicine_role": "Synthetic supportive reference", "source_ids": "SYN-SOURCE"}])
    for filename, key, identifier, suffix in ((FILES[2], "source_id", "SYN-SOURCE", "reference"),
                                               (FILES[3], "paper_id", "SYN-PAPER", "paper")):
        write_csv(tmp_path / filename, [key, "title", "url"],
                  [{key: identifier, "title": "Synthetic link, for software tests only", "url": f"https://example.org/{suffix}"}])

    def rule(identifier, mode, match, *, required=None, exclude=(), conflicts=()):
        return {"scenario_id": identifier, "mode": mode, "review_status": "provisional", "reviewed_on": "2026-01-01",
                "required_inputs": required or list(match), "match": match, "exclude": list(exclude),
                "conflicts": list(conflicts), "source_ids": ["SYN-SOURCE"],
                "missing_information": "Document the missing fictional findings."}

    fields = {
        "age": {"type": "age", "label": "Age"},
        **{key: {"type": "choice", "label": label, "values": values} for key, (label, values) in {
            "braf": ("BRAF alteration", ["V600E", "other_V600", "fusion", "negative", "not_applicable"]),
            "setting": ("Clinical setting", ["newly_diagnosed", "recurrent"]),
            "prior_treatment": ("Prior therapy", ["positive", "negative"]),
            "subtype": ("Hormone subtype", ["prolactinoma", "nonfunctioning"]),
        }.items()},
    }
    rules = [
        rule("SYN-COMBINATION", "reference", {"age": {"min_months": 6, "max_months_exclusive": 216},
                                               "braf": ["V600E"], "setting": ["recurrent"]},
             required=["age", "braf", "setting", "prior_treatment"], exclude=[{"prior_treatment": ["negative"]}],
             conflicts=[{"setting": ["recurrent"], "prior_treatment": ["negative"]}]),
        rule("SYN-TRIAL", "research_only", {"braf": ["V600E"]}),
        rule("SYN-OBS", "no_routine_systemic_medicine", {"setting": ["newly_diagnosed"]}),
        rule("SYN-PIT", "reference", {"subtype": ["prolactinoma"]}),
    ]
    rules[0]["regimens"] = [
        {"name": "Synthetic primary", "relation": "primary", "phases": [
            {"name": "Fixture phase one", "components": ["A", "B"]}, {"name": "Fixture phase two", "components": ["D"]}]},
        {"name": "Synthetic alternative", "relation": "alternative", "phases": [
            {"name": "Fixture phase one", "components": ["C"]}]},
    ]
    (tmp_path / "clinical_rules.json").write_text(json.dumps({"schema_version": 1, "fields": fields, "rules": rules}))
    return tmp_path


def evaluate(reference, **changes):
    return reference.match(context(**{"age": fictional_age(6), "braf": "V600E", "setting": "recurrent",
                                      "prior_treatment": "positive", **changes}))


def test_missing_files_and_unavailable_prediction(tmp_path):
    reference = load_reference(tmp_path)
    assert reference.missing_files == list(FILES)
    with reference_only_server(reference, 0) as app:
        thread = Thread(target=app.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", app.server_port, timeout=5)
        try:
            connection.request("POST", "/predict", body=b"")
            response = connection.getresponse()
            assert response.status == 503
            assert json.loads(response.read()) == {"state": "PREDICTION_UNAVAILABLE", "error": "Prediction unavailable."}
            connection.request("GET", "/tumor-reference/catalog")
            catalog = json.loads(connection.getresponse().read())
            assert catalog["missing_files"] == list(FILES)
            assert catalog["scenarios"] == []
        finally:
            connection.close()
            app.shutdown()
            thread.join()


@pytest.mark.parametrize("label", ["glioma", "pituitary"])
def test_mri_label_does_not_confirm_diagnosis(references, label):
    reference = load_reference(references)
    assert label in MRI_CLASSES
    assert reference.match(context(label, confirmed=False))["state"] == "insufficient_information"
    assert reference.match(context(label))["state"] == "unsupported_diagnosis"
    with pytest.raises(ValueError, match="structured facts only"):
        reference.match({**context(), "mri_score": 0.999})


def test_hormone_subtype_must_be_supplied(references):
    reference = load_reference(references)
    missing = reference.match(context("Synthetic confirmed prolactinoma"))
    assert missing["missing_fields"] == ["subtype"]
    assert not reference.match(context("Synthetic confirmed prolactinoma", subtype="nonfunctioning"))["matches"]


@pytest.mark.parametrize(("braf", "status"), [
    ("V600E", "reference_scenario_matched"), ("unknown", "insufficient_information"),
    ("negative", "specialist_review_required"), ("fusion", "specialist_review_required"),
    ("other_V600", "specialist_review_required"), ("not_applicable", "specialist_review_required"),
])
def test_biomarker_values_stay_distinct(references, braf, status):
    assert evaluate(load_reference(references), braf=braf)["state"] == status


@pytest.mark.parametrize(("value", "unit", "expected"), [(5, "months", False), (6, "months", True),
                                                        (0.5, "years", True), (18, "years", False)])
def test_synthetic_age_boundaries(references, value, unit, expected):
    assert bool(evaluate(load_reference(references), age=fictional_age(value, unit))["matches"]) is expected


def test_setting_conflict_observation_and_research_separation(references):
    reference = load_reference(references)
    assert evaluate(reference, setting="newly_diagnosed")["state"] == "specialist_review_required"
    conflict = evaluate(reference, prior_treatment="negative")
    assert conflict["state"] == "conflicting_information"
    assert conflict["conflicting_fields"] == ["prior_treatment", "setting"]
    observe = reference.match(context("Synthetic observation diagnosis", setting="newly_diagnosed"))
    assert observe["state"] == "no_routine_systemic_medicine"
    assert evaluate(reference)["matches"] == [{"scenario_id": "SYN-COMBINATION", "mode": "reference"}]
    assert reference.scenarios["SYN-TRIAL"]["research_only"] is True
    assert reference.match(context("Synthetic uncertain source"))["state"] == "specialist_review_required"


def test_preserves_regimens_support_and_linked_provenance(references):
    reference = load_reference(references)
    scenario = reference.scenarios["SYN-COMBINATION"]
    assert scenario["record"]["medicine_options"] == "Synthetic agent A + B; alternative C; phase 2: synthetic agent D"
    assert scenario["sources"][0]["id"] == "SYN-SOURCE"
    assert scenario["papers"][0]["id"] == "SYN-PAPER"
    assert reference.supportive[0]["record"]["supportive_id"] == "SYN-SUPPORT"
    main, alternative = reference.rules["SYN-COMBINATION"]["regimens"]
    assert [phase["components"] for phase in main["phases"]] == [["A", "B"], ["D"]]
    assert alternative["relation"] == "alternative"


def test_selected_scenario_limits_context_and_must_match_diagnosis(references):
    reference = load_reference(references)
    assert reference.match({**context(), "scenario_id": "SYN-OBS"})["state"] == "conflicting_information"
    with pytest.raises(ValueError, match="selected scenario"):
        reference.match({**context("Synthetic observation diagnosis", age=fictional_age(6)), "scenario_id": "SYN-OBS"})


@pytest.mark.parametrize(("column", "value", "error"), [
    ("scenario_id", "SYN-TRIAL", "duplicate"), ("medicine_options", "", "missing required"),
    ("source_ids", "BAD-SOURCE", "source_ids"), ("research_paper_ids", "BAD-PAPER", "research_paper_ids"),
])
def test_rejects_malformed_csv(references, column, value, error):
    path = references / FILES[0]
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    rows[0][column] = value
    write_csv(path, SCENARIO_COLUMNS, rows)
    with pytest.raises(ValueError, match=error):
        load_reference(references)


def test_malformed_rules_fail_closed_and_keep_browsing(references):
    path = references / "clinical_rules.json"
    payload = json.loads(path.read_text())
    payload["rules"][1]["mode"] = "reference"
    path.write_text(json.dumps(payload))
    result = load_reference(references)
    assert result.scenarios and not result.rules
    assert "Research-only scenario" in result.rules_error
    assert result.match(context())["state"] == "specialist_review_required"
