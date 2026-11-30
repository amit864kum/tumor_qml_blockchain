"""Versioned CLI for offline, synthetic-only patient evaluation."""

import argparse
from datetime import UTC, datetime
from pathlib import Path
import sys

from .adjudication import make_queue
from .fixtures import create_bundle, fixture_approval, fixture_predictions
from .locking import (GROUPS, amendment_from, development_export, freeze_proposal, review_export, seal,
                      snapshot, verify_lock, verify_lock_envelope)
from .manifest import load_inventory
from .metrics import evaluate
from .schema import Bundle, Invalid, NOTICE, PARTITIONS, SCOPE, encode, external_document, require, synthetic_id, write_new


def parser():
    root = argparse.ArgumentParser(description=NOTICE)
    commands = root.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("make-fixtures", help="Write artificial data declarations and byte fixtures")
    generate.add_argument("--bundle", type=Path, required=True)
    generate.add_argument("--dataset-version", default="SYN-DATA-V1")
    approval = commands.add_parser("fixture-authorization", help="Write a simulated, explicitly non-human approval record")
    approval.add_argument("--proposal", required=True, type=Path)
    approval.add_argument("--output", required=True, type=Path)

    for name in ("validate", "export", "review-queue", "review-report", "propose", "seal", "fixture-predictions", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--bundle", type=Path, required=True)
        if name not in {"validate", "seal"}:
            command.add_argument("--output", required=True, type=Path)
        if name == "export":
            command.add_argument("--purpose", choices=("development", "calibration"), required=True)
        if name in {"review-queue", "review-report"}:
            command.add_argument("--group", choices=tuple(GROUPS), required=True)
        if name in {"propose", "seal"}:
            command.add_argument("--prior-lock", type=Path)
            command.add_argument("--change-ref")
            command.add_argument("--reason")
        if name == "seal":
            command.add_argument("--proposal", required=True, type=Path)
            command.add_argument("--authorization", required=True, type=Path)
    return root


def optional_amendment(args):
    options = (args.prior_lock, args.change_ref, args.reason)
    if any(options):
        require(all(options), "amendment_metadata_required", "amendment")
        return amendment_from(external_document(args.prior_lock, "prior_lock"), args.change_ref, args.reason)
    return None


def execute(args):
    name = args.command
    if name == "make-fixtures":
        create_bundle(args.bundle, synthetic_id(args.dataset_version, "DATA", "dataset_version"))
        return
    if name == "fixture-authorization":
        write_new(args.output, fixture_approval(external_document(args.proposal, "proposal")))
        return

    bundle = Bundle(args.bundle)
    if name == "export":
        output = development_export(bundle, args.purpose)
    elif name == "review-queue":
        parts, _ = GROUPS[args.group]
        output = make_queue(load_inventory(bundle, verify_partitions=parts), parts)
    elif name == "review-report":
        output = review_export(bundle, args.group)
    elif name == "validate":
        study = snapshot(bundle)
        summary = {"scope": SCOPE, "notice": NOTICE, "dataset_version": study.inventory.version,
                   "synthetic_linkage_checks_passed": True, "clinical_patient_independence_verified": False,
                   "linked_alias_records": study.inventory.alias_count, "excluded_duplicate_exports": study.inventory.duplicate_export_count,
                   "partitions": {part: study.inventory.summary((part,)) for part in PARTITIONS}}
        print(encode(summary).decode(), end="")
        return
    elif name == "propose":
        output = freeze_proposal(snapshot(bundle), optional_amendment(args))
    elif name == "seal":
        proposal = external_document(args.proposal, "proposal")
        authorization = external_document(args.authorization, "authorization")
        bundle.write_lock(seal(snapshot(bundle), proposal, authorization, amendment=optional_amendment(args)))
        return
    else:
        lock, _ = bundle.document("restricted/locked_test/lock.json", "lock")
        verify_lock_envelope(lock)
        study = snapshot(bundle)
        verify_lock(study, lock)
        if name == "fixture-predictions":
            fixture = lock["authorization"]["approval_mode"] == "synthetic_fixture"
            output = fixture_predictions(study, lock) if fixture else fixture_predictions(study, lock, utc_now())
        else:
            scores, score_hash = bundle.document("restricted/locked_test/predictions.json", "predictions")
            output = evaluate(study, lock, scores, score_hash, utc_now())
    write_new(args.output, output)


def utc_now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    args = parser().parse_args()
    try:
        execute(args)
    except Invalid as exc:
        print(encode({"scope": SCOPE, "error_code": exc.code, "location": exc.location}).decode(), file=sys.stderr, end="")
        return 2
    except OSError:
        print(encode({"scope": SCOPE, "error_code": "artifact_unavailable_or_output_exists"}).decode(), file=sys.stderr, end="")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
