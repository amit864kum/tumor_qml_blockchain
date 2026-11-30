"""Offline synthetic review queue, versioned decisions, and reference validation."""

from collections import Counter

from .schema import CLASSES, EVIDENCE, REFERENCE_STATES, SCOPE, VERIFIED, enum, envelope, fields, require, rows, synthetic_id, utc


REFERENCE_SCHEMA = "clinical-reference/1"
ADJUDICATION_SCHEMA = "adjudication-ledger/1"


def targets(inventory, partitions):
    return {**{("study", key): row for key, row in inventory.studies.items() if row["partition"] in partitions},
            **{("image", key): row for key, row in inventory.images.items() if row["partition"] in partitions}}


def make_queue(inventory, partitions):
    entries = []
    for (level, subject), row in sorted(targets(inventory, partitions).items()):
        entries.append({"level": level, "subject_id": subject, "study_id": row["study_id"],
                        "series_id": row.get("series_id"), "partition": row["partition"]})
    return {"schema": "review-queue/1", "scope": SCOPE, "dataset_version": inventory.version, "entries": entries}


def target_key(row, allowed, where):
    level = enum(row["level"], ("study", "image"), where)
    subject = synthetic_id(row["subject_id"], "ST" if level == "study" else "I", where)
    key = (level, subject)
    require(key in allowed, "reference_target_outside_partition", where)
    return key


def validate_ledger(document, inventory, partitions):
    envelope(document, ADJUDICATION_SCHEMA, "dataset_version events", "adjudication")
    require(document["dataset_version"] == inventory.version, "dataset_version_mismatch", "adjudication")
    allowed = targets(inventory, partitions)
    state = {}
    ids = set()
    for i, event in enumerate(rows(document["events"], "events")):
        where = f"events[{i}]"
        fields(event, "event_id level subject_id version action role reviewer_id timestamp diagnosis evidence_type evidence_ref supersedes basis", where)
        key = target_key(event, allowed, where)
        event_id = synthetic_id(event["event_id"], "EV", where)
        require(event_id not in ids, "duplicate_event", where)
        ids.add(event_id)
        reviewer = synthetic_id(event["reviewer_id"], "REV", where)
        enum(event["evidence_type"], EVIDENCE[:-1], where)
        synthetic_id(event["evidence_ref"], "EVID", where)
        if event["diagnosis"] is not None:
            enum(event["diagnosis"], CLASSES, where)
        history = state.setdefault(key, {"reviews": {}, "resolution": None, "current": False, "history": []})
        require(type(event["version"]) is int and event["version"] == len(history["history"]) + 1,
                "review_version_mismatch", where)
        stamp = utc(event["timestamp"], where)
        if history["history"]:
            require(stamp >= utc(history["history"][-1]["timestamp"], where), "review_time_out_of_order", where)
        action = enum(event["action"], ("review", "adjudicate"), where)
        basis = rows(event["basis"], where)
        require(all(type(item) is str for item in basis), "invalid_review_basis", where)
        supersedes = synthetic_id(event["supersedes"], "EV", where, optional=True)
        if action == "review":
            require(event["role"] == "synthetic_reader" and not basis, "invalid_reader_role_or_basis", where)
            require(all(old["reviewer_id"] != reviewer for old in history["history"] if old["action"] == "adjudicate"),
                    "reviewer_role_conflict", where)
            previous = history["reviews"].get(reviewer)
            require(supersedes == (previous["event_id"] if previous else None), "invalid_review_supersession", where)
            history["reviews"][reviewer] = event
            history["current"] = False
        else:
            require(event["role"] == "synthetic_adjudicator" and reviewer not in history["reviews"],
                    "invalid_adjudicator_role", where)
            expected = sorted(item["event_id"] for item in history["reviews"].values())
            require(len(expected) >= 2 and sorted(basis) == expected, "independent_reviews_required", where)
            previous = history["resolution"]
            require(supersedes == (previous["event_id"] if previous else None), "invalid_review_supersession", where)
            history["resolution"] = event
            history["current"] = True
        history["history"].append(event)
    return state


def review_report(state):
    entries = []
    for (level, subject), value in sorted(state.items()):
        reviewers = value["reviews"].values()
        current = value["resolution"] if value["current"] else None
        entries.append({"level": level, "subject_id": subject, "reader_count": len(reviewers),
                        "disagreement": len({r["diagnosis"] for r in reviewers}) > 1,
                        "outcome": "pending" if current is None else "disputed" if current["diagnosis"] is None else "resolved",
                        "current_resolution": current, "history": value["history"]})
    return {"schema": "adjudication-report/1", "scope": SCOPE, "qualified_clinical_review_performed": False,
            "targets": entries, "outcomes": dict(Counter(entry["outcome"] for entry in entries)),
            "disagreements": sum(entry["disagreement"] for entry in entries)}


def validate_references(document, inventory, partitions, adjudication):
    envelope(document, REFERENCE_SCHEMA, "dataset_version references", "references")
    require(document["dataset_version"] == inventory.version, "dataset_version_mismatch", "references")
    allowed = targets(inventory, partitions)
    references = {}
    for i, row in enumerate(rows(document["references"], "references")):
        where = f"references[{i}]"
        fields(row, "level subject_id diagnosis status evidence_type evidence_ref reviewer_ref approval_ref full_exam_negative tumor_visible", where)
        key = target_key(row, allowed, where)
        require(key not in references, "duplicate_reference", where)
        status = enum(row["status"], REFERENCE_STATES, where)
        diagnosis = row["diagnosis"]
        if status in {"unknown", "disputed"}:
            require(diagnosis is None, "unresolved_reference_has_diagnosis", where)
        else:
            enum(diagnosis, CLASSES, where)
        evidence = enum(row["evidence_type"], EVIDENCE, where)
        synthetic_id(row["evidence_ref"], "EVID", where, optional=evidence == "none")
        review = synthetic_id(row["reviewer_ref"], "REV", where, optional=status not in VERIFIED)
        approval = synthetic_id(row["approval_ref"], "EV" if status == "specialist_adjudicated" else "APP", where,
                                optional=status not in VERIFIED)
        negative = row["full_exam_negative"]
        visible = row["tumor_visible"]
        require(type(negative) is bool and (visible is None or type(visible) is bool), "invalid_visibility_metadata", where)
        require(not negative or (key[0] == "study" and status in VERIFIED and diagnosis == "no_tumor"
                                 and evidence == "synthetic_full_exam_negative"), "invalid_negative_control", where)
        require(key[0] != "study" or visible is None, "study_visibility_not_slice_evidence", where)
        if status in VERIFIED:
            if key[0] == "study":
                if diagnosis == "no_tumor":
                    require(negative, "negative_exam_evidence_required", where)
                else:
                    enum(evidence, ("synthetic_pathology", "synthetic_specialist_exam"), where)
            else:
                require(evidence == "synthetic_visible_slice" and visible == (diagnosis != "no_tumor"),
                        "slice_reference_evidence_required", where)
        elif status in {"report_provisional", "dataset_unverified"}:
            expected = "synthetic_report" if status == "report_provisional" else "synthetic_dataset_label"
            require(evidence == expected, "mismatched_reference_provenance", where)
        history = adjudication.get(key)
        if status == "specialist_adjudicated":
            require(history is not None and history["current"], "approved_adjudication_required", where)
            decision = history["resolution"]
            require((approval, review, diagnosis, evidence, row["evidence_ref"]) ==
                    (decision["event_id"], decision["reviewer_id"], decision["diagnosis"], decision["evidence_type"], decision["evidence_ref"]),
                    "adjudication_reference_conflict", where)
        if status in VERIFIED and history is not None:
            require(history["current"] and history["resolution"]["diagnosis"] == diagnosis,
                    "unresolved_adjudication", where)
        references[key] = row

    eligible = inventory.eligible(partitions)
    for image_id, image in sorted(eligible.items()):
        study_label = references.get(("study", image["study_id"]))
        image_label = references.get(("image", image_id))
        require(study_label is not None and study_label["status"] in VERIFIED, "verified_study_reference_required", "eligible_studies")
        if image["kind"] == "volume":
            # A volume can be represented in the manifest, but the slice runner refuses it.
            continue
        require(image_label is not None and image_label["status"] in VERIFIED, "verified_slice_reference_required", "eligible_images")
        require(image_label["diagnosis"] == study_label["diagnosis"], "study_slice_reference_conflict", "eligible_images")
        if image_label["diagnosis"] == "no_tumor":
            require(study_label["full_exam_negative"], "negative_exam_evidence_required", "eligible_images")
    return references


def load_partition(bundle, inventory, partitions, area):
    ledger, ledger_sha = bundle.document(f"{area}/adjudication.json", area)
    labels, labels_sha = bundle.document(f"{area}/references.json", area)
    state = validate_ledger(ledger, inventory, partitions)
    return validate_references(labels, inventory, partitions, state), state, {"references": labels_sha, "adjudication": ledger_sha}
