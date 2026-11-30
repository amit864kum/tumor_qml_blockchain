"""Offline MR-RATE CSV feasibility audit. No scan intake or model evaluation."""

import argparse
import csv
from hashlib import file_digest
from io import TextIOWrapper
from pathlib import Path
import re
import sys

from research_staging.patient_eval_v1.schema import (
    Invalid, digest, external_document, fields, require, write_new,
)

from .audit import audit


SCHEMA = "mrrate-metadata/1"
APPROVAL_SCOPE = "approved_metadata"
APPROVALS = ("supervisor_authorized", "ethics_determination_recorded",
             "metadata_use_authorized", "terms_accepted", "workspace_authorized",
             "noncommercial_purpose_agreed")
LABEL_COLUMNS = ("Glioma", "Intracranial meningioma", "Pituitary adenoma")
TABLE_COLUMNS = {
    "splits": ("study_uid", "patient_uid", "split"),
    "labels": ("study_uid", *LABEL_COLUMNS),
    "series": ("study_uid", "patient_uid", "series_id", "classified_modality", "acquisition_plane"),
    "series_evidence": ("study_uid", "series_id", "body_part", "contrast_status", "site_code"),
    "exclusions": ("study_uid", "reason"),
}


def approved_inputs(args, keys):
    if args.scope == "synthetic_only":
        require(not args.authorization and not args.confirm_authorized_access,
                "synthetic_scope_does_not_use_approval", "authorization")
        return "synthetic", {}
    require(args.authorization and args.confirm_authorized_access,
            "explicit_metadata_authorization_required", "authorization")
    record = external_document(args.authorization, "authorization")
    fields(record, "schema scope release_revision approvals files_sha256", "authorization")
    require(record["schema"] == SCHEMA and record["scope"] == APPROVAL_SCOPE,
            "invalid_authorization_scope", "authorization")
    revision = record["release_revision"]
    require(isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision),
            "publisher_commit_required", "authorization")
    fields(record["approvals"], " ".join(APPROVALS), "authorization")
    require(all(record["approvals"][name] is True for name in APPROVALS),
            "incomplete_metadata_approvals", "authorization")
    checksums = record["files_sha256"]
    fields(checksums, " ".join(keys), "authorization")
    for checksum in checksums.values():
        digest(checksum, "authorization")
    return revision, checksums


def csv_rows(path, columns, table, checksum):
    with path.open("rb") as source:
        if checksum is not None:
            require(file_digest(source, "sha256").hexdigest() == checksum,
                    "unapproved_input_digest", table)
            source.seek(0)
        with TextIOWrapper(source, encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            require(len(header) == len(set(header)) and set(columns) <= set(header),
                    "invalid_csv_header", table)
            indexes = [header.index(name) for name in columns]
            for row in reader:
                if row:
                    require(len(row) == len(header), "invalid_csv_row_width", table)
                    yield tuple(row[index].strip() for index in indexes)


def run(args):
    inputs = {"splits": args.splits, "labels": args.labels,
              **{f"series_{index}": path for index, path in enumerate(args.series, 1)}}
    for role in ("series_evidence", "exclusions"):
        if getattr(args, role):
            inputs[role] = getattr(args, role)
    revision, checksums = approved_inputs(args, inputs)

    def rows(key, table):
        if key in inputs:
            yield from csv_rows(inputs[key], TABLE_COLUMNS[table], table, checksums.get(key))

    series = (row for key in inputs if key.startswith("series_") and key != "series_evidence"
              for row in rows(key, "series"))
    report = audit(rows("splits", "splits"), rows("labels", "labels"), series,
                   rows("series_evidence", "series_evidence"), rows("exclusions", "exclusions"),
                   synthetic=args.scope == "synthetic_only")
    write_new(args.output, {"schema": SCHEMA, "scope": args.scope, "release_revision": revision,
                            **report})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("synthetic_only", APPROVAL_SCOPE), default="synthetic_only")
    parser.add_argument("--confirm-authorized-access", action="store_true")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--series", type=Path, action="append", required=True)
    parser.add_argument("--series-evidence", type=Path)
    parser.add_argument("--exclusions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    try:
        run(parser.parse_args(argv))
    except Invalid as error:
        print(f"MR-RATE audit rejected: {error.code} ({error.location})", file=sys.stderr)
        return 2
    except (OSError, csv.Error, UnicodeError):
        print("MR-RATE audit rejected: unreadable input or unavailable new output", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
