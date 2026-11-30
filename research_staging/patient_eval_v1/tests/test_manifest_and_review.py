"""Positive and adverse fixtures for identity, custody and evidence handling."""

from copy import deepcopy
from pathlib import Path
import re

import pytest

from research_staging.patient_eval_v1.adjudication import validate_ledger, review_report
from research_staging.patient_eval_v1.locking import development_export, review_export, snapshot
from research_staging.patient_eval_v1.manifest import load_inventory
from research_staging.patient_eval_v1.schema import Bundle, Invalid, decode, encode, sha


def replace(bundle, name, mutate):
    original, _ = bundle.document(name, "test")
    mutate(original)
    (bundle.root / name).write_bytes(encode(original))


def test_verified_partitions_alias_repeat_studies_and_quarantined_duplicate(bundle):
    study = snapshot(bundle)
    info = study.inventory
    assert info.alias_count == info.duplicate_export_count == 1
    locked = info.eligible(("locked_test",))
    assert len(locked) == 40
    assert len({info.cluster(image) for image in locked.values()}) == 16
    assert len({image["study_id"] for image in locked.values()}) == 20
    assert info.cluster(locked["SYN-I-TE-0-0-0"]) == info.cluster(locked["SYN-I-TE-0-0-R-0"])
    assert "SYN-I-EXCLUDED-REEXPORT" not in locked
    assert info.summary(("locked_test",))["image_exclusions"] == {"duplicate_export": 1, "disputed_reference": 2}


def test_portable_schema_tracks_versioned_manifest_fields(bundle):
    schema = decode((Path(__file__).resolve().parents[1] / "manifest-v1.schema.json").read_bytes(), "schema")
    manifest, _ = bundle.document("manifest.json", "manifest")
    assert manifest["schema"] == schema["properties"]["schema"]["const"]
    assert manifest.keys() == set(schema["required"])
    for collection, spec in (("patients", "patient"), ("studies", "study"), ("series", "series"), ("images", "image")):
        assert all(row.keys() == set(schema["$defs"][spec]["required"]) for row in manifest[collection])


@pytest.mark.parametrize(("collection", "change", "code"), [
    ("patients", {"linkage_state": "unknown", "canonical_id": None, "linkage_evidence": None}, "unverified_patient_linkage"),
    ("patients", {"linkage_state": "ambiguous"}, "unverified_patient_linkage"),
    ("patients", {"canonical_id": "SYN-C-VA-0-0"}, "patient_overlap"),
    ("patients", {"linkage_evidence": "SYN-LINK-VA-0-0"}, "ambiguous_linkage_record"),
    ("studies", {"patient_id": None}, "missing_patient_linkage"),
    ("studies", {"patient_id": "SYN-P-VA-0-0"}, "study_partition_conflict"),
    ("studies", {"study_id": "SYN-ST-VA-0-0"}, "duplicate_study_id"),
    ("series", {"study_id": "SYN-ST-VA-0-0"}, "series_partition_conflict"),
    ("images", {"partition": "locked_test"}, "image_partition_conflict"),
    ("images", {"series_id": "SYN-SE-VA-0-0"}, "series_study_conflict"),
    ("images", {"file_ref": "../other.fixture"}, "unsafe_image_reference"),
    ("images", {"file_ref": "C:/other.fixture"}, "unsafe_image_reference"),
    ("patients", {"name": "EXAMPLE-NONREAL"}, "invalid_fields"),
])
def test_block_invalid_manifest_records(bundle, collection, change, code):
    replace(bundle, "manifest.json", lambda doc: doc[collection][0].update(change))
    with pytest.raises(Invalid, match=f"^{re.escape(code)}$"):
        load_inventory(bundle)


def test_duplicate_enrollment_across_partition(bundle):
    def mutate(doc):
        doc["patients"].append({**doc["patients"][0], "partition": "locked_test"})

    replace(bundle, "manifest.json", mutate)
    with pytest.raises(Invalid, match="duplicate_patient_id"):
        load_inventory(bundle)


def test_exact_same_file_under_different_names_cross_partition(bundle):
    def mutate(doc):
        old, other = doc["images"][0], next(row for row in doc["images"] if row["partition"] == "validation")
        other["sha256"] = old["sha256"]
        (bundle.root / other["file_ref"]).write_bytes((bundle.root / old["file_ref"]).read_bytes())

    replace(bundle, "manifest.json", mutate)
    with pytest.raises(Invalid, match="exact_image_overlap"):
        load_inventory(bundle)


def test_duplicate_same_partition_with_two_eligible_exports_blocks(bundle):
    replace(bundle, "manifest.json", lambda doc: doc["images"][-1].update(eligibility="eligible", exclusion_reason=None))
    with pytest.raises(Invalid, match="exact_duplicate_eligible"):
        load_inventory(bundle)


def test_unexpected_bytes_cannot_be_qualified_by_rehashed_manifest(bundle):
    def mutate(doc):
        img = doc["images"][0]
        data = b"not a Phase 4 synthetic byte fixture"
        img["sha256"] = sha(data)
        (bundle.root / img["file_ref"]).write_bytes(data)

    replace(bundle, "manifest.json", mutate)
    with pytest.raises(Invalid, match="synthetic_image_required"):
        load_inventory(bundle)


@pytest.mark.parametrize(("change", "code"), [({"schema": "patient-manifest/2"}, "unsupported_schema"),
                                            ({"scope": "clinical"}, "synthetic_scope_required")])
def test_strict_versions_and_synthetic_scope(bundle, change, code):
    replace(bundle, "manifest.json", lambda doc: doc.update(change))
    with pytest.raises(Invalid, match=code):
        load_inventory(bundle)


def test_exports_do_not_even_open_locked_outcomes(bundle, monkeypatch):
    original = Bundle.read

    def guarded(self, name, where, **kwargs):
        assert not name.startswith(("restricted/", "images/locked_test/"))
        return original(self, name, where, **kwargs)

    monkeypatch.setattr(Bundle, "read", guarded)
    dev = development_export(bundle, "development")["rows"]
    calibration = development_export(bundle, "calibration")["rows"]
    assert len(dev) == 16 and {r["partition"] for r in dev} == {"training", "validation"}
    assert len(calibration) == 8 and {r["partition"] for r in calibration} == {"calibration"}
    with pytest.raises(Invalid, match="locked_test_export_denied"):
        development_export(bundle, "locked_test")


@pytest.mark.parametrize(("changes", "code"), [
    ({"status": "report_provisional", "evidence_type": "synthetic_report", "reviewer_ref": None, "approval_ref": None},
     "verified_study_reference_required"),
    ({"status": "dataset_unverified", "evidence_type": "synthetic_dataset_label", "reviewer_ref": None, "approval_ref": None},
     "verified_study_reference_required"),
    ({"status": "disputed", "diagnosis": None, "reviewer_ref": None, "approval_ref": None}, "verified_study_reference_required"),
    ({"status": "unknown", "diagnosis": "no_tumor", "reviewer_ref": None, "approval_ref": None}, "unresolved_reference_has_diagnosis"),
    ({"diagnosis": "no_tumor", "full_exam_negative": False}, "negative_exam_evidence_required"),
    ({"diagnosis": "no_tumor", "full_exam_negative": True}, "invalid_negative_control"),
])
def test_inadequate_reference_cannot_enter_eligible_cohort(bundle, changes, code):
    replace(bundle, "development/references.json", lambda doc: doc["references"][0].update(changes))
    with pytest.raises(Invalid, match=code):
        snapshot(bundle)


def test_study_tumor_label_cannot_assign_slice_label_or_negative_control(bundle):
    def missing(doc):
        doc["references"].pop(1)

    replace(bundle, "development/references.json", missing)
    with pytest.raises(Invalid, match="verified_slice_reference_required"):
        snapshot(bundle)


def test_negative_slice_in_positive_study_is_not_a_control(bundle):
    replace(bundle, "development/references.json", lambda doc: doc["references"][1].update(diagnosis="no_tumor", tumor_visible=False))
    with pytest.raises(Invalid, match="study_slice_reference_conflict"):
        snapshot(bundle)


def test_review_disagreement_and_resolved_or_disputed_history(bundle):
    report = review_export(bundle, "locked_test")
    assert report["scope"] == "synthetic_only"
    assert report["qualified_clinical_review_performed"] is False
    assert report["disagreements"] == 2
    assert report["outcomes"] == {"resolved": 1, "disputed": 1}
    assert all("diagnosis" not in entry for entry in report["queue"]["entries"])
    assert {entry["version"] for entry in report["targets"][0]["history"]} == {1, 2, 3}


def test_review_revision_requires_current_resolution_for_reference(bundle):
    path = "restricted/locked_test/adjudication.json"
    ledger, _ = bundle.document(path, "test")
    revision = deepcopy(ledger["events"][0])
    revision.update(event_id="SYN-EV-REVISION", version=4, timestamp="2020-01-01T00:00:03Z",
                    diagnosis="meningioma", supersedes=ledger["events"][0]["event_id"])
    ledger["events"].append(revision)
    state = validate_ledger(ledger, load_inventory(bundle), ("locked_test",))
    assert review_report(state)["outcomes"] == {"pending": 1, "disputed": 1}
    (bundle.root / path).write_bytes(encode(ledger))
    with pytest.raises(Invalid, match="approved_adjudication_required"):
        snapshot(bundle)


def test_adjudicator_must_be_independent(bundle):
    replace(bundle, "restricted/locked_test/adjudication.json",
            lambda doc: doc["events"][2].update(reviewer_id="SYN-REV-ONE"))
    with pytest.raises(Invalid, match="invalid_adjudicator_role"):
        snapshot(bundle)
