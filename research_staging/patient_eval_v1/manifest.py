"""Patient, study, series and image manifest v1 and separation checks."""

from collections import Counter
from dataclasses import dataclass
import re

from .schema import EXCLUSIONS, PARTITIONS, digest, enum, envelope, fields, require, rows, sha, synthetic_id


MANIFEST_SCHEMA = "patient-manifest/1"
FIXTURE_MAGIC = b"PHASE4_SYNTHETIC_IMAGE_V1\n"


@dataclass(frozen=True)
class Inventory:
    version: str
    manifest_sha256: str
    patients: dict
    studies: dict
    series: dict
    images: dict
    alias_count: int
    duplicate_export_count: int

    def cluster(self, image):
        return self.patients[self.studies[image["study_id"]]["patient_id"]]["canonical_id"]

    def eligible(self, partitions):
        return {key: row for key, row in self.images.items()
                if row["partition"] in partitions and row["eligibility"] == "eligible"}

    def summary(self, partitions):
        images = [row for row in self.images.values() if row["partition"] in partitions]
        studies = [row for row in self.studies.values() if row["partition"] in partitions]
        exclusions = Counter(row["exclusion_reason"] for row in images if row["eligibility"] == "excluded")
        linked = {self.cluster(row) for row in images}
        eligible_groups = {self.cluster(row) for row in images if row["eligibility"] == "eligible"}
        missing = Counter()
        for image in images:
            series = self.series.get(image["series_id"], {})
            for field in ("series_id", "modality", "sequence", "plane"):
                if (image["series_id"] if field == "series_id" else series.get(field)) is None:
                    missing[field] += 1
        return {"images": len(images), "studies": len(studies), "patients": len(linked), "eligible_patients": len(eligible_groups),
                "eligible_images": len(images) - sum(exclusions.values()),
                "image_exclusions": dict(exclusions), "excluded_studies": sum(r["eligibility"] == "excluded" for r in studies),
                "images_missing_metadata": dict(missing)}


def index_records(document, name, key, kind):
    indexed = {}
    for index, row in enumerate(rows(document[name], name)):
        where = f"{name}[{index}]"
        require(type(row) is dict and key in row, "invalid_fields", where)
        ident = synthetic_id(row[key], kind, where)
        require(ident not in indexed, f"duplicate_{key}", where)
        indexed[ident] = row
    return indexed


def check_eligibility(row, where):
    enum(row["eligibility"], ("eligible", "excluded"), where)
    if row["eligibility"] == "eligible":
        require(row["exclusion_reason"] is None, "eligible_with_exclusion_reason", where)
    else:
        enum(row["exclusion_reason"], EXCLUSIONS, where)


def load_inventory(bundle, *, verify_partitions=PARTITIONS):
    manifest, manifest_sha = bundle.document("manifest.json", "manifest")
    envelope(manifest, MANIFEST_SCHEMA, "dataset_version linkage_registry_version patients studies series images", "manifest")
    version = synthetic_id(manifest["dataset_version"], "DATA", "manifest.dataset_version")
    synthetic_id(manifest["linkage_registry_version"], "REGISTRY", "manifest.linkage_registry_version")
    patients = index_records(manifest, "patients", "patient_id", "P")
    studies = index_records(manifest, "studies", "study_id", "ST")
    series = index_records(manifest, "series", "series_id", "SE")
    images = index_records(manifest, "images", "image_id", "I")

    clusters = {}
    link_records = {}
    for i, row in enumerate(patients.values()):
        where = f"patients[{i}]"
        fields(row, "patient_id canonical_id partition linkage_state linkage_evidence", where)
        partition = enum(row["partition"], PARTITIONS, where)
        enum(row["linkage_state"], ("verified", "unknown", "ambiguous"), where)
        require(row["linkage_state"] == "verified" and row["canonical_id"] is not None
                and row["linkage_evidence"] is not None, "unverified_patient_linkage", where)
        identity = synthetic_id(row["canonical_id"], "C", where)
        evidence = synthetic_id(row["linkage_evidence"], "LINK", where)
        require(link_records.setdefault(evidence, identity) == identity, "ambiguous_linkage_record", where)
        require(clusters.setdefault(identity, partition) == partition, "patient_overlap", where)

    for i, row in enumerate(studies.values()):
        where = f"studies[{i}]"
        fields(row, "study_id patient_id partition dataset_id institution_id eligibility exclusion_reason", where)
        synthetic_id(row["patient_id"], "P", where, optional=True)
        require(row["patient_id"] in patients, "missing_patient_linkage", where)
        require(enum(row["partition"], PARTITIONS, where) == patients[row["patient_id"]]["partition"],
                "study_partition_conflict", where)
        synthetic_id(row["dataset_id"], "DS", where)
        synthetic_id(row["institution_id"], "SITE", where)
        check_eligibility(row, where)

    for i, row in enumerate(series.values()):
        where = f"series[{i}]"
        fields(row, "series_id study_id partition modality sequence plane", where)
        synthetic_id(row["study_id"], "ST", where)
        require(row["study_id"] in studies, "unknown_study", where)
        require(enum(row["partition"], PARTITIONS, where) == studies[row["study_id"]]["partition"],
                "series_partition_conflict", where)
        if row["modality"] is not None:
            enum(row["modality"], ("MR", "other"), where)
        if row["sequence"] is not None:
            enum(row["sequence"], ("T1", "T1_POST", "T2", "FLAIR", "other"), where)
        if row["plane"] is not None:
            enum(row["plane"], ("axial", "coronal", "sagittal", "other"), where)

    duplicate_exports = 0
    fingerprints = {}
    positions = set()
    for i, row in enumerate(images.values()):
        where = f"images[{i}]"
        fields(row, "image_id study_id series_id partition kind position file_ref sha256 eligibility exclusion_reason", where)
        study_id = synthetic_id(row["study_id"], "ST", where)
        series_id = synthetic_id(row["series_id"], "SE", where, optional=True)
        require(study_id in studies, "unknown_study", where)
        study = studies[study_id]
        partition = enum(row["partition"], PARTITIONS, where)
        require(partition == study["partition"], "image_partition_conflict", where)
        if series_id is not None:
            require(series_id in series and series[series_id]["study_id"] == study_id, "series_study_conflict", where)
        kind = enum(row["kind"], ("slice", "volume"), where)
        position = row["position"]
        if kind == "slice":
            require(type(position) is int and 0 <= position <= 100_000, "invalid_slice_position", where)
            slot = (study_id, series_id, position)
            require(slot not in positions, "duplicate_slice_position", where)
            positions.add(slot)
        else:
            require(position is None, "volume_has_slice_position", where)
        check_eligibility(row, where)
        eligible = row["eligibility"] == "eligible"
        require(not eligible or study["eligibility"] == "eligible", "image_in_excluded_study", where)

        checked = digest(row["sha256"], where)
        identity = patients[study["patient_id"]]["canonical_id"]
        if checked in fingerprints:
            old_partition, old_identity, old_eligible = fingerprints[checked]
            require(old_partition == partition, "exact_image_overlap", where)
            require(old_identity == identity, "exact_image_identity_conflict", where)
            require(not (old_eligible and eligible), "exact_duplicate_eligible", where)
            eligible_in_group = old_eligible or eligible
            duplicate_exports += 1
        else:
            eligible_in_group = eligible
        fingerprints[checked] = (partition, identity, eligible_in_group)

        expected_ref = f"images/{partition}/{row['image_id']}.fixture"
        require(row["file_ref"] == expected_ref, "unsafe_image_reference", where)
        if partition in verify_partitions:
            data = bundle.read(expected_ref, where, max_bytes=128)
            require(sha(data) == checked, "image_digest_mismatch", where)
            require(re.fullmatch(re.escape(FIXTURE_MAGIC) + rb"SYN-PAYLOAD-[A-Z0-9-]{1,64}\n", data) is not None,
                    "synthetic_image_required", where)

    eligible_studies = {row["study_id"] for row in images.values() if row["eligibility"] == "eligible"}
    require(eligible_studies == {key for key, row in studies.items() if row["eligibility"] == "eligible"},
            "eligible_study_without_images", "studies")
    return Inventory(version, manifest_sha, patients, studies, series, images, len(patients) - len(clusters), duplicate_exports)
