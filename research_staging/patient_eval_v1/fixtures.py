"""Artificial identifiers, text placeholders and deliberately programmed scores."""

from pathlib import Path

from .locking import ARMS, METRICS, UNIT, verify_lock
from .manifest import FIXTURE_MAGIC, MANIFEST_SCHEMA
from .schema import CLASSES, SCOPE, encode, sha, write_new


APPROVED_AT = "2020-01-02T12:00:00Z"


def create_bundle(root, version="SYN-DATA-V1"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    public = {"schema": MANIFEST_SCHEMA, "scope": SCOPE, "dataset_version": version,
              "linkage_registry_version": "SYN-REGISTRY-V1", "patients": [], "studies": [], "series": [], "images": []}
    groups = {"training": "development", "validation": "development", "calibration": "calibration",
              "locked_test": "restricted/locked_test"}
    labels = {area: [] for area in groups.values()}
    ledgers = {area: [] for area in groups.values()}

    def patient(tag, partition, identity=None):
        key = f"SYN-P-{tag}"
        public["patients"].append({"patient_id": key, "canonical_id": f"SYN-C-{identity or tag}", "partition": partition,
                                   "linkage_state": "verified", "linkage_evidence": f"SYN-LINK-{identity or tag}"})
        return key

    def reference(level, subject, diagnosis, *, status="confirmed_clinical", evidence=None, approver=None):
        verified = status in {"confirmed_clinical", "specialist_adjudicated"}
        evidence = evidence or ("synthetic_visible_slice" if level == "image" else
                                "synthetic_full_exam_negative" if diagnosis == "no_tumor" else "synthetic_pathology")
        return {"level": level, "subject_id": subject, "diagnosis": diagnosis, "status": status,
                "evidence_type": evidence, "evidence_ref": f"SYN-EVID-{subject.removeprefix('SYN-')}" if evidence != "none" else None,
                "reviewer_ref": "SYN-REV-THREE" if approver else "SYN-REV-ONE" if verified else None,
                "approval_ref": approver or ("SYN-APP-SYNTHETIC-SOURCE" if verified else None),
                "full_exam_negative": level == "study" and diagnosis == "no_tumor" and verified,
                "tumor_visible": diagnosis != "no_tumor" if level == "image" and verified else None}

    def add_study(tag, owner, partition, diagnosis, *, site, with_series=True, adjudicated=False, excluded=False):
        study_id = f"SYN-ST-{tag}"
        series_id = f"SYN-SE-{tag}" if with_series else None
        area = groups[partition]
        eligibility = "excluded" if excluded else "eligible"
        exclusion = "disputed_reference" if excluded else None
        public["studies"].append({"study_id": study_id, "patient_id": owner, "partition": partition,
                                  "dataset_id": "SYN-DS-ONE" if site == "A" else "SYN-DS-TWO", "institution_id": f"SYN-SITE-{site}",
                                  "eligibility": eligibility, "exclusion_reason": exclusion})
        if series_id:
            public["series"].append({"series_id": series_id, "study_id": study_id, "partition": partition, "modality": "MR",
                                      "sequence": "T1_POST", "plane": "axial"})
        if adjudicated or excluded:
            ids = [f"SYN-EV-{tag}-{i}" for i in range(1, 4)]
            evidence = "synthetic_specialist_exam"
            alternate = "meningioma" if diagnosis != "meningioma" else "glioma"
            for i, (name, proposed) in enumerate(zip(("ONE", "TWO", "THREE"), (diagnosis, alternate, None if excluded else diagnosis), strict=True)):
                ledgers[area].append({"event_id": ids[i], "level": "study", "subject_id": study_id, "version": i + 1,
                                      "action": "review" if i < 2 else "adjudicate",
                                      "role": "synthetic_reader" if i < 2 else "synthetic_adjudicator",
                                      "reviewer_id": f"SYN-REV-{name}", "timestamp": f"2020-01-01T00:00:0{i}Z",
                                      "diagnosis": proposed, "evidence_type": evidence, "evidence_ref": f"SYN-EVID-ST-{tag}",
                                      "supersedes": None, "basis": [] if i < 2 else ids[:2]})
            labels[area].append(reference("study", study_id, None if excluded else diagnosis,
                                          status="disputed" if excluded else "specialist_adjudicated", evidence=evidence,
                                          approver=None if excluded else ids[2]))
        else:
            labels[area].append(reference("study", study_id, diagnosis))

        for index in range(2):
            image_id = f"SYN-I-{tag}-{index}"
            data = FIXTURE_MAGIC + f"SYN-PAYLOAD-{tag}-{index}\n".encode("ascii")
            file_ref = f"images/{partition}/{image_id}.fixture"
            (root / file_ref).parent.mkdir(parents=True, exist_ok=True)
            (root / file_ref).write_bytes(data)
            public["images"].append({"image_id": image_id, "study_id": study_id, "series_id": series_id, "partition": partition,
                                     "kind": "slice", "position": index, "file_ref": file_ref, "sha256": sha(data),
                                     "eligibility": eligibility, "exclusion_reason": exclusion})
            if not excluded:
                labels[area].append(reference("image", image_id, diagnosis))
            elif index == 0:
                labels[area].append(reference("image", image_id, None, status="unknown", evidence="none"))

    for partition in groups:
        prefix = {"training": "TR", "validation": "VA", "calibration": "CA", "locked_test": "TE"}[partition]
        for c, label in enumerate(CLASSES):
            for repeat in range(4 if partition == "locked_test" else 1):
                tag = f"{prefix}-{c}-{repeat}"
                owner = patient(tag, partition)
                is_test = partition == "locked_test"
                add_study(tag, owner, partition, label, site="A" if repeat % 2 == 0 else "B",
                          with_series=not (is_test and c == 2 and repeat == 2), adjudicated=is_test and c == 0 and repeat == 0)
                if is_test and repeat == 0:
                    linked = patient(f"{tag}-ALIAS", partition, tag) if c == 0 else owner
                    add_study(f"{tag}-R", linked, partition, label, site="B")

    excluded = patient("TE-DISPUTED", "locked_test")
    add_study("TE-DISPUTED", excluded, "locked_test", "glioma", site="B", excluded=True)
    first = next(row for row in public["images"] if row["partition"] == "locked_test")
    duplicate = {**first, "image_id": "SYN-I-EXCLUDED-REEXPORT", "position": 2,
                 "file_ref": "images/locked_test/SYN-I-EXCLUDED-REEXPORT.fixture", "eligibility": "excluded", "exclusion_reason": "duplicate_export"}
    public["images"].append(duplicate)
    (root / duplicate["file_ref"]).write_bytes((root / first["file_ref"]).read_bytes())
    for area, records in labels.items():
        directory = root / area
        directory.mkdir(parents=True)
        write_new(directory / "references.json", {"schema": "clinical-reference/1", "scope": SCOPE, "dataset_version": version,
                                                   "references": records})
        write_new(directory / "adjudication.json", {"schema": "adjudication-ledger/1", "scope": SCOPE, "dataset_version": version,
                                                    "events": ledgers[area]})
    model_dir = root / "models"
    model_dir.mkdir()
    checkpoints = {}
    for arm in ARMS:
        data = f"PHASE4_SYNTHETIC_CHECKPOINT_V1\nSYN-MODEL-{arm.upper()}\n".encode("ascii")
        (model_dir / f"{arm}.fixture").write_bytes(data)
        checkpoints[arm] = sha(data)
    write_new(root / "manifest.json", public)
    write_new(root / "protocol.json", {"schema": "evaluation-protocol/1", "scope": SCOPE, "protocol_id": "SYN-PROTO-V1",
                                       "unit": UNIT, "metrics": METRICS, "eligibility_version": "synthetic-verified-slice-v1",
                                       "preprocessing_version": "SYN-PREP-PROGRAMMED", "calibration_version": "SYN-CAL-IDENTITY",
                                       "uncertainty_policy_version": "SYN-POL-FIXED", "threshold": 0.65,
                                       "bootstrap": {"seed": 20261129, "replicates": 1000, "min_clusters": 10},
                                       "approver_id": "SYN-AUTH-CUSTODIAN", "checkpoints": checkpoints})


def fixture_approval(proposal):
    return {"schema": "evaluation-authorization/1", "scope": SCOPE, "decision": "approved", "approval_mode": "synthetic_fixture",
            "actor_id": "SYN-AUTH-CUSTODIAN", "approval_id": "SYN-APP-FIXTURE", "timestamp": APPROVED_AT,
            "proposal_sha256": sha(encode(proposal))}


def fixture_predictions(study, lock, generated_at="2020-01-02T12:01:00Z"):
    verify_lock(study, lock)
    cohort = study.inventory.eligible(("locked_test",))
    cfg = study.config
    arms = {}
    for arm_i, arm in enumerate(ARMS):
        records = []
        for i, (key, case) in enumerate(sorted(cohort.items())):
            truth = CLASSES.index(study.labels["image", key]["diagnosis"])
            rank = (truth + 1) % 4 if (i + arm_i * 2) % (5 + arm_i) == 0 else truth
            confidence = 0.52 if (i + arm_i) % 4 == 0 else 0.82
            probabilities = {name: confidence if j == rank else (1 - confidence) / 3 for j, name in enumerate(CLASSES)}
            missing = i == 7 + arm_i
            records.append({"image_id": key, "input_sha256": case["sha256"], "unavailable_reason": "missing_output" if missing else None,
                            "probabilities": None if missing else probabilities})
        arms[arm] = {**{key: cfg[key] for key in ("preprocessing_version", "calibration_version", "uncertainty_policy_version")},
                     "checkpoint_sha256": cfg["checkpoints"][arm], "rows": records}
    return {"schema": "evaluation-predictions/1", "scope": SCOPE, "evidence": "synthetic_probabilities",
            "lock_id": lock["lock_id"], "generated_at": generated_at, "arms": arms}
