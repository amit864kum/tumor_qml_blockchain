"""Prepare, authorize and verify a synthetic evaluation freeze."""

from dataclasses import dataclass
from pathlib import Path
import re

from .adjudication import load_partition, make_queue, review_report, validate_ledger
from .manifest import MANIFEST_SCHEMA, load_inventory
from .schema import (CLASSES, NOTICE, PARTITIONS, SCOPE, digest, encode, enum, envelope, fields,
                     number, require, sha, synthetic_id, utc)


UNIT = "patient_grouped_slice"
METRICS = ("confusion_matrix", "accuracy", "balanced_accuracy", "macro_f1", "class_rates", "tumor_binary",
           "accepted_error_coverage", "calibration", "patient_cluster_bootstrap", "paired_comparison")
GROUPS = {"development": (("training", "validation"), "development"),
          "calibration": (("calibration",), "calibration"),
          "locked_test": (("locked_test",), "restricted/locked_test")}
ARMS = ("classical", "hybrid")
IMPLEMENTATION = "patient-eval-v1"
SOURCES = ("schema.py", "manifest.py", "manifest-v1.schema.json", "adjudication.py", "locking.py", "metrics.py", "fixtures.py", "__main__.py")


@dataclass(frozen=True)
class StudySnapshot:
    inventory: object
    config: dict
    hashes: dict
    labels: dict


def read_config(bundle):
    config, checked = bundle.document("protocol.json", "protocol")
    envelope(config, "evaluation-protocol/1", "protocol_id unit metrics eligibility_version preprocessing_version calibration_version uncertainty_policy_version threshold bootstrap approver_id checkpoints", "protocol")
    require(config["unit"] == UNIT, "unsupported_analysis_unit", "protocol.unit")
    require(config["metrics"] == list(METRICS), "metric_contract_mismatch", "protocol.metrics")
    require(config["eligibility_version"] == "synthetic-verified-slice-v1", "unsupported_eligibility_rules", "protocol.eligibility_version")
    synthetic_id(config["protocol_id"], "PROTO", "protocol.protocol_id")
    synthetic_id(config["approver_id"], "AUTH", "protocol.approver_id")
    for field, kind in (("preprocessing_version", "PREP"), ("calibration_version", "CAL"), ("uncertainty_policy_version", "POL")):
        synthetic_id(config[field], kind, f"protocol.{field}")
    number(config["threshold"], "protocol.threshold")
    boot = config["bootstrap"]
    fields(boot, "replicates seed min_clusters", "protocol.bootstrap")
    for name, lower, upper in (("replicates", 200, 10_000), ("seed", 0, 2**32 - 1), ("min_clusters", 10, 10_000)):
        require(type(boot[name]) is int and lower <= boot[name] <= upper, "invalid_bootstrap_setting", f"protocol.bootstrap.{name}")
    fields(config["checkpoints"], " ".join(ARMS), "protocol.checkpoints")
    for arm in ARMS:
        require(type(config["checkpoints"][arm]) is str, "invalid_sha256", "protocol.checkpoints")
        stub = bundle.read(f"models/{arm}.fixture", f"checkpoint.{arm}", max_bytes=128)
        require(re.fullmatch(rb"PHASE4_SYNTHETIC_CHECKPOINT_V1\nSYN-MODEL-[A-Z0-9-]{1,64}\n", stub) is not None,
                "synthetic_checkpoint_required", f"checkpoint.{arm}")
        require(digest(config["checkpoints"][arm], f"checkpoint.{arm}") == sha(stub), "checkpoint_digest_mismatch", f"checkpoint.{arm}")
    return config, checked


def snapshot(bundle):
    inventory = load_inventory(bundle)
    config, checked = read_config(bundle)
    fingerprints = {"manifest": inventory.manifest_sha256, "protocol": checked}
    for group in ("development", "calibration"):
        partitions, area = GROUPS[group]
        _, _, refs = load_partition(bundle, inventory, partitions, area)
        fingerprints[group] = refs
    partitions, area = GROUPS["locked_test"]
    labels, _, fingerprints["locked_test"] = load_partition(bundle, inventory, partitions, area)
    # Keep the test references in this evaluator-only object.
    return StudySnapshot(inventory, config, fingerprints, labels)


def development_export(bundle, purpose):
    require(purpose in {"development", "calibration"}, "locked_test_export_denied", "export")
    partitions, area = GROUPS[purpose]
    inventory = load_inventory(bundle, verify_partitions=partitions)
    labels, _, _ = load_partition(bundle, inventory, partitions, area)
    eligible = inventory.eligible(partitions)
    return {"schema": "development-export/1", "scope": SCOPE, "notice": NOTICE, "purpose": purpose,
            "dataset_version": inventory.version, "rows": [
                {"image_id": key, "partition": row["partition"], "patient_group": inventory.cluster(row),
                 "study_id": row["study_id"], "file_ref": row["file_ref"], "sha256": row["sha256"],
                 "label": labels[("image" if row["kind"] == "slice" else "study", key if row["kind"] == "slice" else row["study_id"])]["diagnosis"]}
                for key, row in sorted(eligible.items())]}


def review_export(bundle, group):
    partitions, area = GROUPS[group]
    inventory = load_inventory(bundle, verify_partitions=partitions)
    ledger, ledger_sha = bundle.document(f"{area}/adjudication.json", "adjudication")
    state = validate_ledger(ledger, inventory, partitions)
    return {**review_report(state), "notice": NOTICE, "dataset_version": inventory.version,
            "queue": make_queue(inventory, partitions), "ledger_sha256": ledger_sha}


def source_fingerprint():
    root = Path(__file__).resolve().parent
    return sha(encode({name: sha((root / name).read_bytes()) for name in SOURCES}))


def freeze_proposal(study, amendment=None):
    inventory, config = study.inventory, study.config
    cohort = inventory.eligible(("locked_test",))
    require(cohort and all(row["kind"] == "slice" for row in cohort.values()), "locked_slice_cohort_required", "lock.cohort")
    require({study.labels["image", image_id]["diagnosis"] for image_id in cohort} == set(CLASSES),
            "locked_cohort_missing_class", "lock.cohort")
    if amendment is not None:
        fields(amendment, "prior_lock_id prior_dataset_version change_ref reason", "amendment")
        digest(amendment["prior_lock_id"], "amendment")
        synthetic_id(amendment["prior_dataset_version"], "DATA", "amendment")
        synthetic_id(amendment["change_ref"], "CHANGE", "amendment")
        enum(amendment["reason"], ("revised_eligibility", "corrected_linkage", "corrected_reference", "updated_protocol"), "amendment")
        require(amendment["prior_dataset_version"] != inventory.version, "amendment_requires_new_dataset_version", "amendment")
    return {"schema": "evaluation-proposal/1", "scope": SCOPE, "notice": NOTICE, "implementation": IMPLEMENTATION,
            "source_sha256": source_fingerprint(), "manifest_schema": MANIFEST_SCHEMA, "dataset_version": inventory.version,
            "input_hashes": study.hashes, "protocol": config, "locked_image_ids": sorted(cohort), "amendment": amendment}


def check_authorization(proposal, authorization):
    envelope(authorization, "evaluation-authorization/1", "decision approval_mode actor_id approval_id timestamp proposal_sha256", "authorization")
    require(authorization["decision"] == "approved", "authorization_not_approved", "authorization")
    enum(authorization["approval_mode"], ("synthetic_fixture", "recorded_human_research"), "authorization")
    require(authorization["actor_id"] == proposal["protocol"]["approver_id"], "unexpected_approver", "authorization")
    synthetic_id(authorization["actor_id"], "AUTH", "authorization")
    synthetic_id(authorization["approval_id"], "APP", "authorization")
    utc(authorization["timestamp"], "authorization")
    require(authorization["proposal_sha256"] == sha(encode(proposal)), "authorization_proposal_mismatch", "authorization")


def seal(study, proposal, authorization, *, amendment=None):
    require(proposal == freeze_proposal(study, amendment), "proposal_drift", "proposal")
    check_authorization(proposal, authorization)
    payload = {"schema": "evaluation-lock/1", "scope": SCOPE, "proposal": proposal, "authorization": authorization}
    return {**payload, "lock_id": sha(encode(payload))}


def verify_lock_envelope(lock):
    envelope(lock, "evaluation-lock/1", "proposal authorization lock_id", "lock")
    payload = {key: value for key, value in lock.items() if key != "lock_id"}
    require(lock["lock_id"] == sha(encode(payload)), "lock_digest_mismatch", "lock")
    proposal = lock["proposal"]
    envelope(proposal, "evaluation-proposal/1", "notice implementation source_sha256 manifest_schema dataset_version input_hashes protocol locked_image_ids amendment", "proposal")
    fields(proposal["protocol"], "schema scope protocol_id unit metrics eligibility_version preprocessing_version calibration_version uncertainty_policy_version threshold bootstrap approver_id checkpoints", "protocol")
    check_authorization(proposal, lock["authorization"])


def verify_lock(study, lock):
    verify_lock_envelope(lock)
    proposal = lock["proposal"]
    require(freeze_proposal(study, proposal["amendment"]) == proposal, "locked_input_drift", "lock")


def amendment_from(lock, change_ref, reason):
    verify_lock_envelope(lock)
    return {"prior_lock_id": lock["lock_id"], "prior_dataset_version": lock["proposal"]["dataset_version"],
            "change_ref": change_ref, "reason": reason}
