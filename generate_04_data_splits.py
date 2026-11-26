#!/usr/bin/env python3
"""Freeze an AUDIT-APPROVED BRISC split manifest.

Reads the per-image ledger (03_dataset_audit.csv). Never invents or assigns a
train/validation/test split: a reviewer must populate final_split, approvals,
and identifiers first. This program rejects common cross-partition leakage.

Only Python standard-library modules are required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

ALLOWED_SPLITS = ("train", "validation", "test")
ALLOWED_CLASSES = ("glioma", "meningioma", "pituitary", "no_tumor")
REQUIRED_AUDIT_FIELDS = (
    "relative_path", "dataset", "dataset_version", "original_split", "class_label",
    "file_sha256", "decoded_pixel_sha256", "duplicate_group_id", "source_patient_id",
    "patient_identity_status", "final_split", "final_split_approved",
    "audit_review_status", "reviewer", "review_date", "image_integrity_status",
    "conflicting_class_labels_in_group", "mask_candidate_path",
    "mask_file_sanity_status", "cross_task_mask_linkage_status",
)
MANIFEST_COLUMNS = (
    "sample_id", "relative_path", "dataset", "dataset_version", "class_label",
    "mri_plane", "original_split", "final_split", "leakage_group_id",
    "duplicate_group_id", "source_patient_id", "patient_identity_status",
    "file_sha256", "decoded_pixel_sha256", "verified_mask_path",
    "mask_supervision_eligible", "cross_task_mask_linkage_status",
    "split_seed", "split_version", "audit_review_status", "reviewer", "review_date"
)

class AuditError(ValueError):
    pass


def is_true(v: object) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def read_ledger(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rdr = csv.DictReader(f)
        missing = set(REQUIRED_AUDIT_FIELDS) - set(rdr.fieldnames or [])
        if missing:
            raise AuditError("Audit CSV is missing required columns: " + ", ".join(sorted(missing)))
        return list(rdr)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, x: int, y: int) -> None:
        self.parent[self.find(x)] = self.find(y)


def check_path(path: str) -> bool:
    parts = PurePosixPath(path.replace("\\", "/"))
    return bool(path) and not parts.is_absolute() and ".." not in parts.parts


def generate(audit_path: Path, output_path: Path, version: str, seed: int) -> dict:
    rows = read_ledger(audit_path)
    if not rows:
        raise AuditError("Audit ledger has no rows: download and audit the real BRISC dataset first.")

    problems = []
    seen_paths = set()
    for i, r in enumerate(rows, start=2):
        rel = r["relative_path"].strip()
        if not check_path(rel):
            problems.append(f"row {i}: invalid or unsafe relative_path")
        if rel in seen_paths:
            problems.append(f"row {i}: duplicate relative_path {rel}")
        seen_paths.add(rel)
        if r["class_label"].strip().lower() not in ALLOWED_CLASSES:
            problems.append(f"row {i}: unexpected class_label {r['class_label']!r}")
        if r["final_split"].strip().lower() not in ALLOWED_SPLITS:
            problems.append(f"row {i}: missing/invalid final_split (requires manual assignment)")
        if not is_true(r["final_split_approved"]):
            problems.append(f"row {i}: final_split_approved is not true")
        if r["audit_review_status"].strip().upper() != "APPROVED":
            problems.append(f"row {i}: audit_review_status must be APPROVED")
        if not r["reviewer"].strip() or not r["review_date"].strip():
            problems.append(f"row {i}: reviewer and review_date required")
        if r["image_integrity_status"].strip().upper() not in ("AUTO_READABLE", "VERIFIED_READABLE"):
            problems.append(f"row {i}: unresolved image integrity issue")
        if is_true(r["conflicting_class_labels_in_group"]):
            problems.append(f"row {i}: unresolved conflicting labels in group")
        if not r["duplicate_group_id"].strip():
            problems.append(f"row {i}: duplicate_group_id missing")
        if not r["file_sha256"].strip() or not r["decoded_pixel_sha256"].strip():
            problems.append(f"row {i}: missing image checksums")
        if not r["dataset_version"].strip():
            problems.append(f"row {i}: dataset_version missing")
        if not r["dataset"].strip().lower().startswith("brisc"):
            problems.append(f"row {i}: dataset should be BRISC")
    if problems:
        sample = "\n - ".join(problems[:20])
        raise AuditError(f"Refusing finalization: {len(problems)} approval/integrity issues.\n - {sample}")

    dataset_versions = {r["dataset_version"].strip() for r in rows}
    if len(dataset_versions) != 1:
        raise AuditError(f"Multiple dataset versions mixed in same manifest: {dataset_versions}")

    uf = UnionFind(len(rows))
    link_by: dict[tuple[str, str], int] = {}
    # A patient identifier must refer to a validated subject namespace. Sharing IDs
    # across sources can over-group, which is safer than leaking a same-patient pair.
    for i, r in enumerate(rows):
        identity_keys = (
            ("duplicate_group", r["duplicate_group_id"].strip()),
            ("patient_id", r["source_patient_id"].strip()),
            ("file_sha256", r["file_sha256"].strip().lower()),
            ("pixel_sha256", r["decoded_pixel_sha256"].strip().lower()),
        )
        for kind, value in identity_keys:
            if not value:
                continue
            key = (kind, value)
            if key in link_by:
                uf.union(i, link_by[key])
            else:
                link_by[key] = i

    connected = defaultdict(list)
    for i in range(len(rows)):
        connected[uf.find(i)].append(i)

    group_id_for_row = {}
    for members in connected.values():
        labels = {rows[i]["class_label"].strip().lower() for i in members}
        splits = {rows[i]["final_split"].strip().lower() for i in members}
        if len(splits) != 1:
            examples = [rows[i]["relative_path"] for i in members[:4]]
            raise AuditError(f"LEAKAGE: one linked duplicate/patient/checksum group spans {sorted(splits)}; examples {examples}")
        if len(labels) > 1:
            raise AuditError(f"Class label conflict in accepted linked group: {sorted(labels)}. Review/quarantine before finalization.")
        fingerprint = hashlib.sha256("\n".join(sorted(rows[i]["relative_path"] for i in members)).encode()).hexdigest()[:16]
        for i in members:
            group_id_for_row[i] = "LG_" + fingerprint

    counts = Counter(r["final_split"].strip().lower() for r in rows)
    by_split_class = defaultdict(Counter)
    for r in rows:
        by_split_class[r["final_split"].strip().lower()][r["class_label"].strip().lower()] += 1
    for split in ALLOWED_SPLITS:
        if not counts[split]:
            raise AuditError(f"Split {split} contains zero samples")
        missing_classes = set(ALLOWED_CLASSES) - set(by_split_class[split])
        if missing_classes:
            raise AuditError(f"Split {split} is missing classes: {sorted(missing_classes)}")

    output_rows = []
    mask_eligible = 0
    for i, r in enumerate(rows):
        label = r["class_label"].strip().lower()
        mask_link = r["cross_task_mask_linkage_status"].strip().upper()
        # Cross-task linkage and mask validity are two independent checks.
        can_supervise = bool(
            label != "no_tumor"
            and r["mask_candidate_path"].strip()
            and mask_link == "VERIFIED_SAME_SCAN"
            and r["mask_file_sanity_status"].strip().upper() in ("VERIFIED_VALID", "AUTO_SANITY_PASS")
        )
        if can_supervise and r["final_split"].strip().lower() == "train":
            mask_eligible += 1
        output_rows.append({
            "sample_id": hashlib.sha256(r["relative_path"].encode()).hexdigest()[:20],
            "relative_path": r["relative_path"],
            "dataset": r["dataset"],
            "dataset_version": r["dataset_version"],
            "class_label": label,
            "mri_plane": r.get("mri_plane", ""),
            "original_split": r["original_split"],
            "final_split": r["final_split"].strip().lower(),
            "leakage_group_id": group_id_for_row[i],
            "duplicate_group_id": r["duplicate_group_id"],
            "source_patient_id": r["source_patient_id"],
            "patient_identity_status": r["patient_identity_status"],
            "file_sha256": r["file_sha256"],
            "decoded_pixel_sha256": r["decoded_pixel_sha256"],
            "verified_mask_path": r["mask_candidate_path"].strip() if can_supervise else "",
            "mask_supervision_eligible": str(can_supervise).lower(),
            "cross_task_mask_linkage_status": mask_link,
            "split_seed": seed,
            "split_version": version,
            "audit_review_status": r["audit_review_status"],
            "reviewer": r["reviewer"],
            "review_date": r["review_date"],
        })
    output_rows.sort(key=lambda r: (ALLOWED_SPLITS.index(r["final_split"]), r["class_label"], r["relative_path"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    checksum_file = output_path.with_suffix(output_path.suffix + ".sha256")
    checksum_file.write_text(f"{digest}  {output_path.name}\n", encoding="utf-8")

    unknown_patient = sum(not r["source_patient_id"].strip() for r in rows)
    summary = {
        "status": "MANIFEST_CREATED_FROM_MANUALLY_APPROVED_AUDIT_LEDGER",
        "source_audit": str(audit_path),
        "manifest": str(output_path),
        "manifest_sha256": digest,
        "dataset_version": next(iter(dataset_versions)),
        "split_version": version,
        "split_seed_recorded": seed,
        "rows": len(rows),
        "leakage_groups": len(connected),
        "counts": dict(counts),
        "by_split_class": {k: dict(v) for k,v in by_split_class.items()},
        "train_verified_mask_count": mask_eligible,
        "unknown_patient_id_rows": unknown_patient,
        "patient_independence_certified": False,
        "warning": "No algorithm establishes patient independence without source identifiers. Additional cross-task and external-source provenance checks remain necessary."
    }
    output_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True, help="Fully reviewed and approved 03_dataset_audit.csv")
    p.add_argument("--out", type=Path, default=Path("04_data_splits.csv"))
    p.add_argument("--split-version", default="brisc_grouped_v1")
    p.add_argument("--seed", type=int, default=20261105)
    args=p.parse_args()
    try:
        summary=generate(args.audit, args.out, args.split_version, args.seed)
    except (AuditError, FileNotFoundError, OSError) as e:
        p.exit(2, "SPLIT NOT FINALIZED: " + str(e) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["train_verified_mask_count"] == 0:
        print("WARNING: Zero verified training masks. Mask-supervised N1 cannot run yet.")

if __name__ == "__main__":
    main()
