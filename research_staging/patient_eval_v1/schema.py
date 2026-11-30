"""Strict JSON contracts and confined synthetic bundle I/O."""

from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re


SCOPE = "synthetic_only"
NOTICE = "RESEARCH ONLY — SYNTHETIC DATA — NOT CLINICAL VALIDATION"
CLASSES = ("glioma", "meningioma", "pituitary", "no_tumor")
PARTITIONS = ("training", "validation", "calibration", "locked_test")
REFERENCE_STATES = ("confirmed_clinical", "specialist_adjudicated", "report_provisional",
                    "dataset_unverified", "unknown", "disputed")
VERIFIED = frozenset(REFERENCE_STATES[:2])
EVIDENCE = ("synthetic_pathology", "synthetic_specialist_exam", "synthetic_full_exam_negative",
            "synthetic_visible_slice", "synthetic_report", "synthetic_dataset_label", "none")
EXCLUSIONS = ("outside_protocol", "duplicate_export", "unverified_reference", "disputed_reference",
              "missing_reference", "no_visible_tumor", "unavailable_input")
MAX_JSON_BYTES = 8 * 1024 * 1024


class Invalid(ValueError):
    """Stable error code and schema location. Raw input values are never shown."""

    def __init__(self, code, location):
        super().__init__(code)
        self.code = code
        self.location = location


def require(condition, code, where):
    if not condition:
        raise Invalid(code, where)


def fields(record, names, where):
    require(type(record) is dict and record.keys() == set(names.split()), "invalid_fields", where)


def envelope(record, schema, names, where):
    fields(record, f"schema scope {names}", where)
    require(record["schema"] == schema, "unsupported_schema", where)
    require(record["scope"] == SCOPE, "synthetic_scope_required", where)


def rows(value, where):
    require(type(value) is list, "expected_list", where)
    return value


def enum(value, choices, where):
    require(type(value) is str and value in choices, "invalid_enum", where)
    return value


def synthetic_id(value, kind, where, *, optional=False):
    if value is None and optional:
        return None
    pattern = rf"SYN-{kind}-[A-Z0-9]+(?:-[A-Z0-9]+)*"
    require(type(value) is str and len(value) <= 64 and re.fullmatch(pattern, value) is not None,
            "invalid_synthetic_identifier", where)
    return value


def digest(value, where):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "invalid_sha256", where)
    return value


def utc(value, where):
    require(type(value) is str and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value) is not None,
            "invalid_utc_timestamp", where)
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise Invalid("invalid_utc_timestamp", where) from exc


def number(value, where):
    require(type(value) in (float, int) and 0 <= value <= 1 and math.isfinite(value), "invalid_probability", where)
    return value


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def sha(data):
    return sha256(data).hexdigest()


def write_new(path, record):
    content = encode(record)
    with Path(path).open("xb") as stream:
        stream.write(content)


def decode(data, where):
    def object_hook(pairs):
        output = dict(pairs)
        require(len(output) == len(pairs), "duplicate_json_key", where)
        return output

    def invalid_constant(_):
        raise Invalid("nonfinite_json", where)

    try:
        return json.loads(data, object_pairs_hook=object_hook, parse_constant=invalid_constant)
    except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
        raise Invalid("invalid_json", where) from exc


class Bundle:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        require(self.root.is_dir(), "bundle_must_be_directory", "bundle")

    def read(self, name, where, *, max_bytes=MAX_JSON_BYTES):
        require(type(name) is str, "unsafe_path", where)
        path = PurePosixPath(name)
        require(path.parts and not path.is_absolute() and ".." not in path.parts
                and "\\" not in name and ":" not in name and path.as_posix() == name, "unsafe_path", where)
        candidate = self.root.joinpath(*path.parts)
        try:
            require(candidate.resolve(strict=True) == candidate, "unsafe_path", where)
            require(candidate.is_file(), "artifact_must_be_regular_file", where)
            with candidate.open("rb") as stream:
                data = stream.read(max_bytes + 1)
        except (OSError, RuntimeError) as exc:
            raise Invalid("artifact_unavailable", where) from exc
        require(len(data) <= max_bytes, "artifact_too_large", where)
        return data

    def document(self, name, where):
        data = self.read(name, where)
        return decode(data, where), sha(data)

    def write_lock(self, record):
        custody = self.root / "restricted" / "locked_test"
        require(custody.resolve(strict=True) == custody, "unsafe_path", "lock")
        write_new(custody / "lock.json", record)


def external_document(path, where):
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_JSON_BYTES + 1)
    require(len(data) <= MAX_JSON_BYTES, "artifact_too_large", where)
    return decode(data, where)
