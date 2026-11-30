"""Patient-grouped study and series feasibility counts without record exports."""

from collections import Counter, defaultdict
from itertools import combinations
import re

from research_staging.patient_eval_v1.schema import PARTITIONS, require


TUMORS = ("glioma", "meningioma", "pituitary_adenoma")
PUBLISHER_SPLITS = dict(zip(("train", "validation", "test"), (PARTITIONS[0], PARTITIONS[1], PARTITIONS[3])))
PUBLISHER_SPLITS["val"] = PARTITIONS[1]
HELD_OUT = PARTITIONS[3]
SEQUENCES = {"T1W", "T2W", "FLAIR", "SWI", "MRA"}
PLANES = {"AXIAL", "CORONAL", "SAGITTAL", "OBLIQUE"}
BODY_PARTS = {"brain", "spine", "other", "unknown"}
CONTRAST_STATES = {"post_contrast", "noncontrast", "unknown"}
EXCLUSION_REASONS = {"ambiguous_reference", "disputed_reference", "unsupported_reference"}
MIN_SITE_PATIENTS = 5


def key(value, kind=None, *, synthetic=False):
    if value.lower() in {"na", "nan", "none", "null", "unknown", "missing"}:
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        return None
    if synthetic and kind:
        require(value.startswith("SYN-"), "synthetic_identifiers_required", "input")
        if not re.fullmatch(rf"SYN-{kind}-[A-Z0-9]+(?:-[A-Z0-9]+)*", value) or len(value) > 64:
            return None
    return value


def index(rows, project, counts, table):
    groups = defaultdict(set)
    meter = counts[table]
    for row in rows:
        meter["rows"] += 1
        identity, attributes = project(row)
        if identity is None or not all(identity):
            meter["invalid_key_rows"] += 1
            continue
        if attributes in groups[identity]:
            meter["duplicate_rows_on_audited_fields"] += 1
        groups[identity].add(attributes)
    meter["conflicting_keys"] = sum(len(options) > 1 for options in groups.values())
    return groups


def sole(options):
    return next(iter(options)) if len(options) == 1 else None


def support(study_ids, patients):
    return {"patients": len({patients[study] for study in study_ids}), "studies": len(study_ids)}


def audit(split_rows, label_rows, series_rows, evidence_rows=(), exclusion_rows=(), *, synthetic=True):
    audit_counts = defaultdict(Counter)

    def study(value):
        return key(value, "S", synthetic=synthetic)

    def patient(value):
        return key(value, "P", synthetic=synthetic)

    def split_row(row):
        study_id, patient_id, split = row
        return (study(study_id),), (patient(patient_id), PUBLISHER_SPLITS.get(split.lower()))

    splits = index(split_rows, split_row, audit_counts, "splits")
    patient_partitions = defaultdict(set)
    held_out_studies = set()
    invalid_split_studies = set()
    for (study_id,), options in splits.items():
        if len(options) != 1 or any(not owner or not partition for owner, partition in options):
            invalid_split_studies.add(study_id)
        for owner, partition in options:
            if owner and partition:
                patient_partitions[owner].add(partition)
            if partition == HELD_OUT:
                held_out_studies.add(study_id)
    crossing_patients = {owner for owner, partitions in patient_partitions.items() if len(partitions) > 1}

    def development_study(value):
        study_id = study(value)
        require(study_id not in held_out_studies, "held_out_study_in_development_inputs", "input")
        return study_id

    def label_row(row):
        study_id, *labels = row
        return (development_study(study_id),), tuple(bit if bit in ("0", "1") else None for bit in labels)

    def series_row(row):
        study_id, patient_id, series_id, sequence, plane = row
        sequence, plane = sequence.upper(), plane.upper()
        return (development_study(study_id), key(series_id)), (
            patient(patient_id), sequence if sequence in SEQUENCES else "UNKNOWN",
            plane if plane in PLANES else "UNKNOWN",
        )

    def evidence_row(row):
        study_id, series_id, body, contrast, site = row
        site = site if re.fullmatch(r"SITE-[A-Z0-9]{1,16}", site) else None
        return (development_study(study_id), key(series_id)), (
            body if body in BODY_PARTS else "unknown",
            contrast if contrast in CONTRAST_STATES else "unknown", site,
        )

    def exclusion_row(row):
        study_id, reason = row
        return (development_study(study_id),), (reason if reason in EXCLUSION_REASONS else None,)

    labels = index(label_rows, label_row, audit_counts, "labels")
    series = index(series_rows, series_row, audit_counts, "series")
    evidence = index(evidence_rows, evidence_row, audit_counts, "series_evidence")
    exclusions = index(exclusion_rows, exclusion_row, audit_counts, "exclusions")
    for table, records in (("labels", labels), ("series", series), ("series_evidence", evidence),
                           ("exclusions", exclusions)):
        audit_counts[table]["keys_without_split_study"] = sum((item[0],) not in splits for item in records)
    audit_counts["series_evidence"]["keys_without_series"] = len(evidence.keys() - series.keys())

    # Use the split table as the study denominator. Enforce consistent parents before counting labels.
    owners = {}
    flow = Counter()
    for (study_id,), options in splits.items():
        if study_id in held_out_studies:
            flow["held_out"] += 1
        elif study_id in invalid_split_studies:
            flow["invalid_or_conflicting_split_study"] += 1
        else:
            owner, _ = sole(options)
            if owner in crossing_patients:
                flow["patient_crosses_splits"] += 1
            else:
                owners[study_id] = owner

    acquisitions = defaultdict(list)
    unsafe_series_studies = set()
    for (study_id, series_id), options in series.items():
        if study_id not in owners:
            continue
        row = sole(options)
        if not row or row[0] != owners[study_id]:
            unsafe_series_studies.add(study_id)
            continue
        _, sequence, plane = row
        documented = evidence.get((study_id, series_id))
        checked = sole(documented) if documented else None
        if documented and checked is None:
            unsafe_series_studies.add(study_id)
            continue
        body, contrast, site = checked or ("unknown", "unknown", None)
        acquisitions[study_id].append((sequence, plane, body, contrast, site))
    audit_counts["series"]["studies_with_conflicting_parent_or_series_evidence"] = len(unsafe_series_studies)

    raw = defaultdict(set)
    provisional = defaultdict(set)
    study_labels = {}
    cooccurrence = Counter()
    sequence_planes = Counter()
    body_contrast = Counter()
    by_site = defaultdict(set)
    for study_id, owner in owners.items():
        available = acquisitions[study_id]
        label_options = labels.get((study_id,))
        bits = sole(label_options) if label_options else None
        if bits and None not in bits:
            study_labels[study_id] = positives = tuple(name for name, bit in zip(TUMORS, bits) if bit == "1")
            for name in positives:
                raw[name].add(study_id)
            cooccurrence.update("+".join(pair) for pair in combinations(positives, 2))
        if study_id in unsafe_series_studies:
            flow["conflicting_series_or_parent"] += 1
            continue
        for sequence, plane, body, contrast, _ in available:
            sequence_planes[f"{sequence}/{plane}"] += 1
            body_contrast[f"{body}/{contrast}"] += 1
        if (study_id,) in exclusions:
            flow["review_excluded_or_unsupported"] += 1
        elif not label_options:
            flow["missing_label_row"] += 1
        elif study_id not in study_labels:
            flow["invalid_or_conflicting_labels"] += 1
        elif not study_labels[study_id]:
            flow["all_target_flags_zero_reference_unknown"] += 1
        elif len(study_labels[study_id]) > 1:
            flow["multiple_target_positive_labels"] += 1
        elif not available:
            flow["no_joined_series"] += 1
        else:
            t1 = [row for row in available if row[0] == "T1W" and row[1] in PLANES - {"OBLIQUE"}]
            brain = [row for row in t1 if row[2] == "brain"]
            compatible = [row for row in brain if row[3] == "post_contrast"]
            if compatible:
                name, = study_labels[study_id]
                provisional[name].add(study_id)
                flow["metadata_compatible_reference_provisional"] += 1
                sites = {row[4] for row in compatible}
                if len(sites) == 1 and None not in sites:
                    by_site[next(iter(sites))].add(study_id)
            elif brain:
                flow["post_contrast_not_documented"] += 1
            elif t1:
                flow["brain_not_documented_or_outside_scope"] += 1
            else:
                flow["no_supported_t1_plane"] += 1

    all_site_cells_large = all(support(studies, owners)["patients"] >= MIN_SITE_PATIENTS
                               for studies in by_site.values())
    site_totals = ({site: support(studies, owners) for site, studies in sorted(by_site.items())}
                   if all_site_cells_large else {})
    invalid_split_keys = audit_counts["splits"]["invalid_key_rows"]
    return {
        "split_verification": {
            "keyed_studies": len(splits),
            "patients_with_known_assignment": len(patient_partitions),
            "cross_partition_patients": len(crossing_patients),
            "invalid_or_conflicting_studies": len(invalid_split_studies),
            "invalid_key_rows": invalid_split_keys,
            "no_crossings_in_supplied_valid_index": bool(splits) and not (
                crossing_patients or invalid_split_studies or invalid_split_keys
            ),
        },
        "input_checks": {table: dict(counts) for table, counts in audit_counts.items()},
        "study_flow": dict(flow),
        "raw_linked_report_positives": {name: support(raw[name], owners) for name in TUMORS},
        "missing_positive_categories": [name for name in TUMORS if not raw[name]],
        "positive_label_cooccurrence_studies": sum(len(names) > 1 for names in study_labels.values()),
        "positive_label_pair_study_counts": dict(cooccurrence),
        "series_sequence_plane_counts": dict(sequence_planes),
        "series_body_contrast_counts": dict(body_contrast),
        "metadata_compatible_reference_provisional": {
            name: support(provisional[name], owners) for name in TUMORS
        },
        "metadata_compatible_site_totals": site_totals,
        "site_summary": ("unavailable" if not by_site else "available" if all_site_cells_large else "suppressed"),
        "clinically_verified": dict.fromkeys((*TUMORS, "no_tumor"), {"patients": 0, "studies": 0}),
        "slice_visibility_assessed": False,
    }
