"""Import attributed research references and match explicit fictional case facts."""

import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from hashlib import file_digest
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


FILES = (
    "brain_tumor_types_and_medicines.csv", "brain_tumor_supportive_medicines.csv",
    "brain_tumor_sources.csv", "brain_tumor_research_papers.csv",
)
SCENARIO_COLUMNS = (
    "scenario_id tumor_family confirmed_diagnosis age_group clinical_setting required_tests_and_biomarkers "
    "primary_treatment medicine_options medicine_role evidence_and_approval_status treatment_goal "
    "important_limitations project_display_rule mri_label_alone_sufficient source_ids source_titles source_urls "
    "research_paper_ids research_paper_urls reviewed_on scope_and_use"
).split()
OPTIONAL_COLUMNS = {"research_paper_ids", "research_paper_urls"}
FILTERS = ("tumor_family", "confirmed_diagnosis", "age_group", "clinical_setting", "medicine_role",
           "evidence_and_approval_status")
MRI_CLASSES = {
    "glioma": "Use a separately confirmed diagnosis, grade and applicable molecular findings.",
    "meningioma": "Use the confirmed grade and clinical setting to review local treatment and specialist salvage references.",
    "pituitary": "Use a separately confirmed pituitary diagnosis and hormone subtype.",
    "no_tumor": "This slice label does not rule out disease. Treatment matching requires a separate clinical diagnosis.",
}
BROAD_CONTEXT = {"glioma": ["Exact confirmed diagnosis", "Grade", "Applicable molecular results"],
                 "meningioma": ["Exact confirmed diagnosis", "Grade and clinical setting"],
                 "pituitary": ["Exact confirmed diagnosis", "Pituitary hormone subtype"]}
MRI_FAMILIES = {"glioma": ["Diffuse glioma", "Pediatric low-grade gliomas", "Pediatric-type diffuse high-grade gliomas"],
                "meningioma": ["Meningeal tumors"], "pituitary": ["Sellar tumors / pituitary neuroendocrine tumors"]}
UNKNOWN = "unknown"
NOT_APPLICABLE = "not_applicable"
MODE = {"reference", "no_routine_systemic_medicine", "research_only", "disabled"}
RULE_REVIEW = {"provisional", "clinically_reviewed"}
RESEARCH_ROLES = {"investigational", "investigational treatment", "research only", "trial only"}


def read_csv(path, required=(), aliases=()):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not all(header) or set(required) - set(header):
            missing = sorted(set(required) - set(header))
            raise ValueError(f"{path.name}: invalid header; missing columns: {', '.join(missing)}")
        missing_aliases = [" or ".join(group) for group in aliases if not set(group).intersection(header)]
        if missing_aliases:
            raise ValueError(f"{path.name}: missing columns: {', '.join(missing_aliases)}")
        records = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}:{reader.line_num}: wrong column count")
            if any(not row[key].strip() for key in set(required) - OPTIONAL_COLUMNS):
                raise ValueError(f"{path.name}:{reader.line_num}: missing required value")
            records.append(row)
        return records


def index_records(rows, key, filename):
    index = {}
    for row in rows:
        value = row[key]
        if not value or value != value.strip() or value in index:
            raise ValueError(f"{filename}: blank, padded or duplicate {key}")
        index[value] = row
    return index


def evidence_index(path, aliases):
    rows = read_csv(path, aliases=aliases)
    if not rows:
        return {}
    key, title, url = [next(name for name in names if name in rows[0]) for names in aliases]
    index = {}
    for identifier, row in index_records(rows, key, path.name).items():
        link = urlsplit(row[url].strip())
        if not row[title].strip() or link.scheme != "https" or not link.hostname or link.username or link.password:
            raise ValueError(f"{path.name}: invalid title or HTTPS source URL for {identifier}")
        index[identifier] = {"id": identifier, "title": row[title], "url": row[url].strip(), "record": row}
    return index


def ids(value):
    return list(dict.fromkeys(re.split(r"[\s,;|]+", value.strip()))) if value.strip() else []


def resolve(record, sources, papers, *, require_source):
    linked = {}
    for column, registry, key in (("source_ids", sources, "sources"), ("research_paper_ids", papers, "papers")):
        references = ids(record.get(column, ""))
        if (column == "source_ids" and require_source and not references) or set(references) - set(registry):
            raise ValueError(f"Unresolved or missing {column} for {record.get('scenario_id', 'supportive record')}")
        linked[key] = [registry[identifier] for identifier in references]
        urls = "source_urls" if key == "sources" else "research_paper_urls"
        if urls in record and [item.strip() for item in record[urls].split("|") if item.strip()] != [
                item["url"] for item in linked[key]]:
            raise ValueError(f"{urls} disagree with the linked evidence registry for {record.get('scenario_id', record.get('support_id'))}")
    return {"record": record, **linked}


def is_research_only(record):
    return any(record[key].strip().casefold().replace("-", " ") in RESEARCH_ROLES
               for key in ("medicine_role", "project_display_rule", "evidence_and_approval_status"))


def months(value):
    if not isinstance(value, dict) or set(value) != {"value", "unit"} or value["unit"] not in ("months", "years"):
        raise ValueError("Age must include a numeric value and a unit of months or years.")
    try:
        number = Decimal(str(value["value"]))
    except InvalidOperation as exc:
        raise ValueError("Invalid age value.") from exc
    if not number.is_finite() or not 0 <= number <= 1800:
        raise ValueError("Invalid age value.")
    return number * (12 if value["unit"] == "years" else 1)


def condition(predicate, value):
    if isinstance(predicate, list):
        return value in predicate
    return ("min_months" not in predicate or value >= predicate["min_months"]) and (
        "max_months_exclusive" not in predicate or value < predicate["max_months_exclusive"])


def validate_rules(path, scenarios):
    if not path.is_file():
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data["schema_version"] != 1:
        raise ValueError("Unsupported clinical rules schema")
    if "reference_sha256" in data:
        digests = data["reference_sha256"]
        if set(digests) != set(FILES):
            raise ValueError("The rule binding must identify all four reference CSVs")
        for name in FILES:
            with (path.parent / name).open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != digests[name]:
                    raise ValueError(f"Reference digest changed for {name}. Review the rules again before enabling matches.")
    fields = data["fields"]
    for key, field in fields.items():
        if not field["label"].strip() or field["type"] not in {"choice", "age"}:
            raise ValueError(f"Invalid field {key}")
        if field["type"] == "choice":
            values = field["values"]
            if (not isinstance(values, list) or not values or any(not isinstance(v, str) or not v.strip() for v in values)
                    or UNKNOWN in values or len(values) != len(set(values))):
                raise ValueError(f"Invalid structured values for {key}")
    rules = {}
    for rule in data["rules"]:
        key = rule["scenario_id"]
        if key in rules or key not in scenarios or rule["mode"] not in MODE or rule["review_status"] not in RULE_REVIEW:
            raise ValueError(f"Unknown or duplicate rule scenario: {key}")
        date.fromisoformat(rule["reviewed_on"])
        if not rule["missing_information"].strip():
            raise ValueError(f"Missing-information handling is required for {key}")
        for regimen in rule.get("regimens", []):
            if (not regimen["name"].strip() or regimen["relation"] not in {"primary", "alternative"}
                    or not isinstance(regimen["phases"], list) or not regimen["phases"]):
                raise ValueError(f"Invalid regimen for {key}")
            for phase in regimen["phases"]:
                components = phase["components"]
                if (not phase["name"].strip() or not isinstance(components, list) or not components
                        or any(not isinstance(item, str) or not item.strip() for item in components)):
                    raise ValueError(f"Invalid regimen phase for {key}")
        source_ids = rule["source_ids"]
        if (not isinstance(source_ids, list) or not source_ids
                or set(source_ids) - {source["id"] for source in scenarios[key]["sources"]}):
            raise ValueError(f"Rule {key} must cite source IDs linked to its scenario")
        if scenarios[key]["research_only"] and rule["mode"] in {"reference", "no_routine_systemic_medicine"}:
            raise ValueError(f"Research-only scenario {key} cannot enter ordinary matches")
        required = rule["required_inputs"]
        if not isinstance(required, list) or len(required) != len(set(required)) or set(required) - set(fields):
            raise ValueError(f"Invalid required inputs for {key}")
        if not isinstance(rule["match"], dict) or (not rule["match"] and rule["mode"] in {"reference", "no_routine_systemic_medicine"}):
            raise ValueError(f"An enabled rule must specify a match for {key}")
        for clause in ([rule["match"]] if rule["match"] else []) + [*rule["exclude"], *rule["conflicts"]]:
            if not isinstance(clause, dict) or not clause or set(clause) - set(required):
                raise ValueError(f"Rule {key} must declare every predicate field as required")
            for name, predicate in clause.items():
                if fields[name]["type"] == "choice":
                    valid = isinstance(predicate, list) and predicate and not set(predicate) - set(fields[name]["values"])
                else:
                    valid = (isinstance(predicate, dict) and predicate
                             and not set(predicate) - {"min_months", "max_months_exclusive"}
                             and all(type(v) is int and v >= 0 for v in predicate.values())
                             and predicate.get("min_months", -1) < predicate.get("max_months_exclusive", float("inf")))
                if not valid:
                    raise ValueError(f"Invalid predicate for {key}.{name}")
        rules[key] = rule
    return fields, rules


class Reference:
    def __init__(self, *, scenarios=None, supportive=None, fields=None, rules=None, missing_files=(), error=None,
                 rules_error=None, sources=None, papers=None):
        self.scenarios = scenarios or {}
        self.supportive = supportive or []
        self.fields = fields or {}
        self.rules = rules or {}
        self.missing_files = list(missing_files)
        self.error = error
        self.rules_error = rules_error
        self.sources = sources or {}
        self.papers = papers or {}

    def catalog(self):
        return {"scenarios": list(self.scenarios.values()), "supportive": self.supportive, "filters": FILTERS,
                "fields": self.fields, "rules": self.rules, "missing_files": self.missing_files,
                "validation_error": self.error, "rules_error": self.rules_error, "mri_classes": MRI_CLASSES,
                "mri_families": MRI_FAMILIES, "sources": list(self.sources.values()), "papers": list(self.papers.values())}

    def match(self, submission):
        required = {"confirmed_diagnosis", "fictional_confirmed", "facts"}
        if not isinstance(submission, dict) or set(submission) not in (required, required | {"scenario_id"}):
            raise ValueError("The reference form accepts a fictional diagnosis confirmation and structured facts only.")
        diagnosis = submission["confirmed_diagnosis"]
        facts = submission["facts"]
        selected = submission.get("scenario_id", "")
        if (not isinstance(diagnosis, str) or type(submission["fictional_confirmed"]) is not bool
                or not isinstance(facts, dict) or not isinstance(selected, str)):
            raise ValueError("Invalid fictional context.")
        if set(facts) - set(self.fields):
            raise ValueError("Use only the listed clinical context fields.")
        values = {}
        for name, value in facts.items():
            field = self.fields[name]
            if value == UNKNOWN:
                continue
            if field["type"] == "age":
                if value != NOT_APPLICABLE:
                    values[name] = months(value)
            elif isinstance(value, str) and value in field["values"]:
                values[name] = value
            else:
                raise ValueError(f"Invalid value for {field['label']}.")

        references = [key for key, scenario in self.scenarios.items() if scenario["record"]["confirmed_diagnosis"] == diagnosis]
        result = {"reference_ids": references, "matches": [], "missing_fields": [], "conflicting_fields": [],
                  "context": {"confirmed_diagnosis": diagnosis, "scenario_id": selected, "facts": facts}}

        def outcome(state, reason, **details):
            return {**result, "state": state, "reason": reason, **details}

        if self.missing_files or self.error:
            return outcome("reference_unavailable", "The reference files must pass import validation first.")
        if not diagnosis or not submission["fictional_confirmed"]:
            return outcome("insufficient_information", "Independently confirm the exact diagnosis for the fictional case.",
                           missing_fields=["Clinician-confirmed diagnosis"])
        if not references:
            broad_key = diagnosis.casefold().strip()
            if broad_key == "pituitary tumor":
                broad_key = "pituitary"
            if broad_key in BROAD_CONTEXT:
                families = MRI_FAMILIES[broad_key]
                return outcome("unsupported_diagnosis", "The broad category does not identify an exact confirmed diagnosis.",
                               missing_fields=BROAD_CONTEXT[broad_key], educational_families=families)
            return outcome("unsupported_diagnosis", "The exact diagnosis has no reference record.")
        if selected and selected not in references:
            return outcome("conflicting_information", "The selected scenario belongs to a different diagnosis.",
                           conflicting_fields=["Confirmed diagnosis", "Selected scenario"])
        if selected and set(facts) - set(self.rules.get(selected, {}).get("required_inputs", [])):
            raise ValueError("Use only the clinical context fields for the selected scenario.")

        matched = []
        missing = {}
        conflicts = set()
        eligible_ids = [selected] if selected else references
        for key in eligible_ids:
            rule = self.rules.get(key)
            if (not rule or self.scenarios[key]["research_only"]
                    or rule["mode"] not in {"reference", "no_routine_systemic_medicine"}):
                continue

            def holds(clause):
                return all(name in values and condition(predicate, values[name]) for name, predicate in clause.items())

            for clause in rule["conflicts"]:
                if holds(clause):
                    conflicts.update(clause)
            if any(holds(clause) for clause in rule["exclude"]) or any(
                    name in values and not condition(predicate, values[name]) for name, predicate in rule["match"].items()):
                continue
            absent = [name for name in rule["required_inputs"] if name not in values]
            if absent:
                missing[key] = {"fields": absent, "reason": rule["missing_information"]}
            else:
                matched.append({"scenario_id": key, "mode": rule["mode"]})
        if conflicts:
            return outcome("conflicting_information", "Resolve the conflicting fictional findings before matching.",
                           conflicting_fields=sorted(conflicts))
        if matched:
            modes = {item["mode"] for item in matched}
            if len(modes) > 1:
                return outcome("specialist_review_required", "The matched references give different medicine dispositions.")
            state = "reference_scenario_matched" if modes == {"reference"} else "no_routine_systemic_medicine"
            return outcome(state, "The supplied facts match recorded reference conditions. Clinician interpretation is required.",
                           matches=matched)
        if missing:
            return outcome("insufficient_information", "The possible scenarios require more documented information.",
                           missing_fields=sorted({name for item in missing.values() for name in item["fields"]}),
                           possible_scenarios=missing)
        return outcome("specialist_review_required", "No enabled rule matches these conditions. See the educational references.")


def load_reference(directory: Path):
    paths = [directory / name for name in FILES]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        return Reference(missing_files=missing)
    scenario_path, supportive_path, source_path, paper_path = paths
    sources = evidence_index(source_path, (("source_id",), ("title", "source_title"), ("url", "source_url")))
    papers = evidence_index(paper_path, (("paper_id", "research_paper_id"), ("title", "paper_title", "research_paper_title"),
                                        ("url", "paper_url", "research_paper_url")))
    scenarios = {}
    for key, row in index_records(read_csv(scenario_path, SCENARIO_COLUMNS), "scenario_id", scenario_path.name).items():
        date.fromisoformat(row["reviewed_on"])
        if bool(row["research_paper_ids"].strip()) != bool(row["research_paper_urls"].strip()):
            raise ValueError(f"{key}: provide both paper IDs and URLs when citing research papers")
        scenarios[key] = {**resolve(row, sources, papers, require_source=True), "research_only": is_research_only(row)}
    if not scenarios:
        raise ValueError(f"{scenario_path.name}: at least one scenario is required")
    supportive_rows = read_csv(supportive_path, ("source_ids",), aliases=(("support_id", "supportive_id"),))
    if supportive_rows:
        identifier = "support_id" if "support_id" in supportive_rows[0] else "supportive_id"
        index_records(supportive_rows, identifier, supportive_path.name)
        for row in supportive_rows:
            if "reviewed_on" in row:
                date.fromisoformat(row["reviewed_on"])
    supportive = [resolve(row, sources, papers, require_source=True) for row in supportive_rows]
    try:
        fields, rules = validate_rules(directory / "clinical_rules.json", scenarios)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return Reference(scenarios=scenarios, supportive=supportive, sources=sources, papers=papers, rules_error=str(exc))
    for key, rule in rules.items():
        if rule["mode"] == "research_only":
            scenarios[key]["research_only"] = True
    return Reference(scenarios=scenarios, supportive=supportive, fields=fields, rules=rules, sources=sources, papers=papers)
