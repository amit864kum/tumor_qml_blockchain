"""Exercise the command with project-generated MR-RATE-shaped CSVs only."""

import csv
from hashlib import sha256
import json

import pytest

from research_staging.mrrate_metadata_v1.__main__ import APPROVALS, main


@pytest.fixture
def inputs(tmp_path):
    tables = {
        "splits": [
            ("batch_id", "patient_uid", "study_uid", "split"),
            ("00", "SYN-P-A", "SYN-S-A1", "train"),
            ("00", "SYN-P-A", "SYN-S-A2", "train"),
            ("00", "SYN-P-B", "SYN-S-B", "validation"),
            ("00", "SYN-P-C", "SYN-S-C", "train"),
            ("00", "SYN-P-D", "SYN-S-D", "train"),
            ("00", "SYN-P-E", "SYN-S-E", "train"),
            ("00", "SYN-P-F", "SYN-S-F", "train"),
            ("00", "SYN-P-G", "SYN-S-G", "train"),
            ("00", "SYN-P-T", "SYN-S-T", "test"),
        ],
        "labels": [
            ("study_uid", "Glioma", "Intracranial meningioma", "Pituitary adenoma", "Other pathology"),
            ("SYN-S-A1", "1", "0", "0", "0"),
            ("SYN-S-A2", "1", "0", "0", "0"),
            ("SYN-S-B", "0", "1", "0", "0"),
            ("SYN-S-C", "0", "0", "1", "0"),
            ("SYN-S-D", "0", "0", "0", "1"),
            ("SYN-S-E", "1", "1", "0", "0"),
            ("SYN-S-F", "1", "0", "0", "0"),
            ("SYN-S-G", "0", "0", "1", "0"),
        ],
        "series": [
            ("patient_uid", "study_uid", "series_id", "classified_modality", "acquisition_plane", "SeriesNumber"),
            *(("SYN-P-" + name[0], "SYN-S-" + name, "t1w-raw-axi", "T1w", "AXIAL", "40")
              for name in ("A1", "A2", "B", "C", "D", "E", "F", "G")),
        ],
        "series-evidence": [
            ("study_uid", "series_id", "body_part", "contrast_status", "site_code"),
            *(("SYN-S-" + name, "t1w-raw-axi", "brain", "post_contrast" if name != "G" else "unknown",
               "SITE-SYN") for name in ("A1", "A2", "B", "C", "D", "E", "F", "G")),
        ],
        "exclusions": [("study_uid", "reason"), ("SYN-S-F", "disputed_reference")],
    }
    paths = {name: tmp_path / f"{name}.csv" for name in tables}
    for name, rows in tables.items():
        with paths[name].open("w", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerows(rows)
    return paths


def append(path, row):
    with path.open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(row)


def args(paths, output):
    command = []
    for name, path in paths.items():
        command.extend((f"--{name}", str(path)))
    return [*command, "--output", str(output)]


def report(paths, tmp_path, options=()):
    output = tmp_path / "report.json"
    assert main([*args(paths, output), *options]) == 0
    result = output.read_text(encoding="utf-8")
    assert "SYN-P-" not in result and "SYN-S-" not in result
    assert "t1w-raw-axi" not in result
    return json.loads(result)


def test_joins_repeat_exams_label_conflicts_and_controls(inputs, tmp_path):
    stats = report(inputs, tmp_path)
    assert stats["schema"] == "mrrate-metadata/1"
    assert stats["scope"] == "synthetic_only"
    assert stats["split_verification"]["no_crossings_in_supplied_valid_index"]
    assert stats["split_verification"]["patients_with_known_assignment"] == 8
    assert stats["raw_linked_report_positives"]["glioma"] == {"patients": 3, "studies": 4}
    assert stats["raw_linked_report_positives"]["meningioma"] == {"patients": 2, "studies": 2}
    assert stats["positive_label_pair_study_counts"] == {"glioma+meningioma": 1}
    assert stats["study_flow"] == {
        "held_out": 1, "metadata_compatible_reference_provisional": 4,
        "all_target_flags_zero_reference_unknown": 1, "multiple_target_positive_labels": 1,
        "review_excluded_or_unsupported": 1, "post_contrast_not_documented": 1,
    }
    assert stats["series_sequence_plane_counts"] == {"T1W/AXIAL": 8}
    assert stats["metadata_compatible_reference_provisional"]["glioma"] == {"patients": 1, "studies": 2}
    assert stats["clinically_verified"]["no_tumor"] == {"patients": 0, "studies": 0}
    assert not stats["slice_visibility_assessed"]
    assert stats["site_summary"] == "suppressed"
    assert stats["metadata_compatible_site_totals"] == {}


def test_duplicate_rows_and_conflicting_series_parents(inputs, tmp_path):
    append(inputs["splits"], ("01", "SYN-P-A", "SYN-S-A1", "train"))
    append(inputs["labels"], ("SYN-S-B", "0", "1", "0", "0"))
    append(inputs["series"], ("SYN-P-A", "SYN-S-A1", "t1w-raw-axi", "T1w", "AXIAL", "40"))
    append(inputs["series"], ("SYN-P-B", "SYN-S-A2", "t1w-raw-axi", "T1w", "AXIAL", "1"))
    stats = report(inputs, tmp_path)
    for table in ("splits", "labels", "series"):
        assert stats["input_checks"][table]["duplicate_rows_on_audited_fields"] == 1
    assert stats["input_checks"]["series"]["conflicting_keys"] == 1
    assert stats["study_flow"]["conflicting_series_or_parent"] == 1
    assert stats["metadata_compatible_reference_provisional"]["glioma"]["studies"] == 1


def test_nonunique_patient_study_mapping_and_invalid_ids(inputs, tmp_path):
    append(inputs["splits"], ("01", "", "SYN-S-C", "train"))
    append(inputs["splits"], ("00", "SYN-P-B", "SYN-S-A1", "validation"))
    append(inputs["splits"], ("00", "SYN-P-B", "SYN-S-/INVALID", "validation"))
    append(inputs["labels"], ("", "1", "0", "0", "0"))
    append(inputs["labels"], ("SYN-S-ORPHAN", "0", "1", "0", "0"))
    stats = report(inputs, tmp_path)
    assert not stats["split_verification"]["no_crossings_in_supplied_valid_index"]
    assert stats["split_verification"]["invalid_key_rows"] == 1
    assert stats["study_flow"]["invalid_or_conflicting_split_study"] == 2
    assert stats["input_checks"]["labels"]["invalid_key_rows"] == 1
    assert stats["input_checks"]["labels"]["keys_without_split_study"] == 1
    assert stats["missing_positive_categories"] == []


def test_patient_with_repeat_exam_in_test_is_excluded_from_development(inputs, tmp_path):
    append(inputs["splits"], ("01", "SYN-P-A", "SYN-S-AT", "test"))
    stats = report(inputs, tmp_path)
    assert stats["split_verification"]["cross_partition_patients"] == 1
    assert stats["study_flow"]["patient_crosses_splits"] == 2
    assert stats["study_flow"]["held_out"] == 2
    assert stats["metadata_compatible_reference_provisional"]["glioma"]["studies"] == 0


@pytest.mark.parametrize("table, row", [
    ("labels", ("SYN-S-T", "1", "1", "1", "0")),
    ("series", ("SYN-P-T", "SYN-S-T", "t1w-raw-axi", "T1w", "AXIAL", "40")),
    ("series-evidence", ("SYN-S-T", "t1w-raw-axi", "brain", "post_contrast", "SITE-SYN")),
    ("exclusions", ("SYN-S-T", "disputed_reference")),
])
def test_held_out_records_fail_without_echo(inputs, tmp_path, capsys, table, row):
    append(inputs[table], row)
    output = tmp_path / "report.json"
    assert main(args(inputs, output)) == 2
    assert not output.exists()
    stderr = capsys.readouterr().err
    assert "held_out_study_in_development_inputs" in stderr
    assert "SYN-S-T" not in stderr


def test_missing_invalid_and_conflicting_labels_do_not_become_controls(inputs, tmp_path):
    with inputs["labels"].open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row[0] != "SYN-S-B"]
    with inputs["labels"].open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    append(inputs["labels"], ("SYN-S-C", "0", "0", "uncertain", "0"))
    append(inputs["labels"], ("SYN-S-E", "1", "unknown", "0", "0"))
    stats = report(inputs, tmp_path)
    assert stats["missing_positive_categories"] == ["meningioma"]
    assert stats["study_flow"]["missing_label_row"] == 1
    assert stats["study_flow"]["invalid_or_conflicting_labels"] == 2
    assert stats["clinically_verified"]["no_tumor"]["patients"] == 0


def test_native_fields_and_series_number_do_not_establish_brain_or_contrast(inputs, tmp_path):
    inputs.pop("series-evidence")
    stats = report(inputs, tmp_path)
    assert stats["study_flow"]["brain_not_documented_or_outside_scope"] == 5
    assert stats["series_body_contrast_counts"] == {"unknown/unknown": 8}
    assert stats["site_summary"] == "unavailable"
    assert all(counts["patients"] == 0 for counts in stats["metadata_compatible_reference_provisional"].values())


def test_site_aggregates_use_only_attested_codes_and_unique_patients(inputs, tmp_path):
    for suffix in ("H", "I"):
        append(inputs["splits"], ("01", f"SYN-P-{suffix}", f"SYN-S-{suffix}", "train"))
        append(inputs["labels"], (f"SYN-S-{suffix}", "0", "0", "1", "0"))
        append(inputs["series"], (f"SYN-P-{suffix}", f"SYN-S-{suffix}", "t1w-raw-axi", "T1w", "AXIAL", "1"))
        append(inputs["series-evidence"],
               (f"SYN-S-{suffix}", "t1w-raw-axi", "brain", "post_contrast", "SITE-SYN"))
    stats = report(inputs, tmp_path)
    assert stats["site_summary"] == "available"
    assert stats["metadata_compatible_site_totals"] == {"SITE-SYN": {"patients": 5, "studies": 6}}


def approval(inputs, tmp_path):
    authorization = tmp_path / "authorization.json"
    checksums = {("series_1" if name == "series" else name.replace("-", "_")):
                 sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}
    authorization.write_text(json.dumps({
        "schema": "mrrate-metadata/1", "scope": "approved_metadata",
        "release_revision": "a" * 40, "approvals": dict.fromkeys(APPROVALS, True),
        "files_sha256": checksums,
    }), encoding="utf-8")
    return authorization


def test_authorization_required_before_opening_metadata(inputs, tmp_path, capsys):
    output = tmp_path / "report.json"
    inputs["splits"] = tmp_path / "does-not-exist.csv"
    assert main([*args(inputs, output), "--scope", "approved_metadata"]) == 2
    assert "explicit_metadata_authorization_required" in capsys.readouterr().err
    assert not output.exists()


def test_authorization_scope_and_file_binding_using_synthetic_data(inputs, tmp_path, capsys):
    authorization = approval(inputs, tmp_path)
    options = ("--scope", "approved_metadata", "--confirm-authorized-access",
               "--authorization", str(authorization))
    stats = report(inputs, tmp_path, options)
    assert stats["release_revision"] == "a" * 40
    assert stats["scope"] == "approved_metadata"
    append(inputs["labels"], ("SYN-S-C", "0", "0", "0", "0"))
    second = tmp_path / "second.json"
    assert main([*args(inputs, second), *options]) == 2
    assert "unapproved_input_digest" in capsys.readouterr().err
    assert not second.exists()


def test_incomplete_approval_is_rejected(inputs, tmp_path, capsys):
    authorization = approval(inputs, tmp_path)
    record = json.loads(authorization.read_text(encoding="utf-8"))
    record["approvals"]["ethics_determination_recorded"] = False
    authorization.write_text(json.dumps(record), encoding="utf-8")
    assert main([*args(inputs, tmp_path / "report.json"), "--scope", "approved_metadata",
                 "--confirm-authorized-access", "--authorization", str(authorization)]) == 2
    assert "incomplete_metadata_approvals" in capsys.readouterr().err


def test_synthetic_mode_rejects_nonfixture_identifier_without_echo(inputs, tmp_path, capsys):
    append(inputs["splits"], ("01", "SYN-P-A", "invalid-fixture-marker", "train"))
    assert main(args(inputs, tmp_path / "report.json")) == 2
    stderr = capsys.readouterr().err
    assert "synthetic_identifiers_required" in stderr
    assert "invalid-fixture-marker" not in stderr
