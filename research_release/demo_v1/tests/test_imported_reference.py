from pathlib import Path
from shutil import copyfile

import pytest

from research_release.demo_v1.reference import FILES, MRI_CLASSES, load_reference


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def imported():
    reference = load_reference(ROOT / "data/medical_reference")
    if reference.missing_files:
        pytest.skip("The supplied medical reference CSVs are not in this checkout.")
    assert not reference.rules_error
    return reference


def case(reference, scenario_id, **facts):
    diagnosis = reference.scenarios[scenario_id]["record"]["confirmed_diagnosis"]
    return reference.match({"confirmed_diagnosis": diagnosis, "fictional_confirmed": True,
                            "scenario_id": scenario_id, "facts": facts})


def test_imported_catalog_counts_sources_and_exclusions(imported):
    assert (len(imported.scenarios), len(imported.supportive), len(imported.sources), len(imported.papers)) == (65, 3, 69, 19)
    assert set(MRI_CLASSES) == {"glioma", "meningioma", "pituitary", "no_tumor"}
    assert imported.scenarios["AG01"]["papers"][0]["url"] == "https://pubmed.ncbi.nlm.nih.gov/15758009/"
    assert {item["record"]["support_id"] for item in imported.supportive} == {"SUP01", "SUP02", "SUP03"}
    active = {key for key, rule in imported.rules.items() if rule["mode"] in {"reference", "no_routine_systemic_medicine"}}
    assert active == {"P04", "P05", "N01", "N10"}
    assert imported.scenarios["N05"]["research_only"] is True
    assert case(imported, "N05")["matches"] == []


@pytest.mark.parametrize(("diagnosis", "field"), [("glioma", "Applicable molecular results"),
                                                   ("pituitary", "Pituitary hormone subtype")])
def test_broad_diagnoses_require_clinical_specificity(imported, diagnosis, field):
    result = imported.match({"confirmed_diagnosis": diagnosis, "fictional_confirmed": True, "facts": {}})
    assert result["matches"] == [] and result["state"] == "unsupported_diagnosis"
    assert field in result["missing_fields"] and result["educational_families"]


@pytest.mark.parametrize(("scenario", "age", "unit", "braf", "expected"), [
    ("P04", 11, "months", "V600E", "specialist_review_required"),
    ("P04", 12, "months", "V600E", "reference_scenario_matched"),
    ("P04", 1, "years", "BRAF fusion or rearrangement", "specialist_review_required"),
    ("P04", 1, "years", "other BRAF V600 mutation", "specialist_review_required"),
    ("P04", 1, "years", "unknown", "insufficient_information"),
    ("P04", 1, "years", "negative", "specialist_review_required"),
    ("P05", 5, "months", "BRAF fusion or rearrangement", "specialist_review_required"),
    ("P05", 6, "months", "BRAF fusion or rearrangement", "reference_scenario_matched"),
    ("P05", 0.5, "years", "other BRAF V600 mutation", "reference_scenario_matched"),
])
def test_braf_and_age_boundaries(imported, scenario, age, unit, braf, expected):
    settings = {"systemic_therapy": "yes", "population": "pediatric"} if scenario == "P04" else {
        "disease_setting": "relapsed", "prior_systemic_therapy": "yes", "progression": "yes"}
    result = case(imported, scenario, age={"value": age, "unit": unit}, braf=braf, **settings)
    assert result["state"] == expected
    assert bool(result["matches"]) == (expected == "reference_scenario_matched")


def test_missing_prior_therapy_and_wrong_setting_withhold_match(imported):
    adult = case(imported, "P04", age={"value": 30, "unit": "years"}, braf="V600E",
                 systemic_therapy="yes", population="adult")
    assert not adult["matches"]
    facts = {"age": {"value": 6, "unit": "months"}, "braf": "BRAF fusion or rearrangement", "progression": "yes"}
    missing = case(imported, "P05", disease_setting="relapsed", **facts)
    assert missing["missing_fields"] == ["prior_systemic_therapy"]
    assert missing["reference_ids"] == ["P05"]
    assert not case(imported, "P05", disease_setting="initial", prior_systemic_therapy="yes", **facts)["matches"]


def test_no_routine_medicine_and_missing_pituitary_subtype(imported):
    incomplete = case(imported, "N10", pituitary_evaluation="completed", visual_assessment="not_applicable")
    assert incomplete["missing_fields"] == ["hormone_subtype"] and not incomplete["matches"]
    result = case(imported, "N10", hormone_subtype="nonfunctioning", pituitary_evaluation="completed",
                  visual_assessment="not_applicable")
    assert result["state"] == "no_routine_systemic_medicine"
    assert [match["scenario_id"] for match in result["matches"]] == ["N10"]
    for grade in ("1", "2", "3"):
        assert case(imported, "N01", meningioma_grade=grade, disease_setting="initial",
                    local_assessment="completed")["state"] == "no_routine_systemic_medicine"


def test_disabled_review_preserves_alternatives_roles_and_phases(imported):
    for key in ("AG01", "AG06", "AG10", "AG13", "N06", "N19"):
        result = case(imported, key)
        assert result["state"] == "specialist_review_required" and not result["matches"]
    phase_names = [phase["name"] for phase in imported.rules["AG01"]["regimens"][0]["phases"]]
    assert phase_names == ["Concurrent treatment", "Adjuvant treatment"]
    main, alternative = imported.rules["N19"]["regimens"]
    assert main["phases"][0]["components"] == ["Tucatinib", "Trastuzumab", "Capecitabine"]
    assert alternative["relation"] == "alternative"
    assert imported.rules["N06"]["regimens"][0]["phases"][0]["name"] == "Hormone control"


def test_changed_reference_content_requires_rule_review(imported, tmp_path):
    source = ROOT / "data/medical_reference"
    for name in (*FILES, "clinical_rules.json"):
        copyfile(source / name, tmp_path / name)
    path = tmp_path / FILES[0]
    data = path.read_bytes()
    changed = data.replace(b"Established standard combination approach", b"Updated fixture evidence wording", 1)
    assert changed != data
    path.write_bytes(changed)
    result = load_reference(tmp_path)
    assert len(result.scenarios) == len(imported.scenarios)
    assert not result.rules and "Reference digest changed" in result.rules_error
