"""Versioned option matching for the bundled fictional cases."""

from datetime import date
import json
from pathlib import Path
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
NOTICE = (
    "Research demonstration only. Not validated for real patient treatment decisions. "
    "No medication should be prescribed or taken based on this output."
)
OPTIONS = "OPTIONS_FOR_CLINICIAN_REVIEW"
MISSING = "INSUFFICIENT_CLINICAL_INFORMATION"
NO_MEDICINE = "NO_SUPPORTED_TUMOR_DIRECTED_MEDICATION"
UNSUPPORTED = "UNSUPPORTED_DIAGNOSIS"
REVIEW = "CLINICAL_REVIEW_REQUIRED"
PENDING = "PENDING_QUALIFIED_REVIEW"
SOURCE_HOSTS = {"www.cancer.gov", "doi.org", "dailymed.nlm.nih.gov",
                "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov"}


def read_registry(filename):
    data = json.loads((HERE / filename).read_text(encoding="utf-8"))
    if data["schema_version"] != 1:
        raise ValueError(f"Unsupported schema in {filename}")
    return data


def evidence_for(rule, sources, as_of):
    try:
        if rule["review_status"] != PENDING or not rule["source_ids"]:
            return None
        if date.fromisoformat(rule["last_verified"]) > as_of:
            return None
        cited = []
        for source_id in rule["source_ids"]:
            source = sources[source_id]
            url = urlsplit(source["url"])
            if url.scheme != "https" or url.netloc not in SOURCE_HOSTS:
                return None
            if not date.fromisoformat(source["verified_on"]) <= as_of <= date.fromisoformat(source["recheck_by"]):
                return None
            if not all(source[key] for key in ("title", "version", "location")):
                return None
            cited.append(source)
        return cited
    except (TypeError, ValueError, KeyError):
        return None


class Recommender:
    def __init__(self, registry, cases):
        self.version = registry["version"]
        self.fields = registry["fields"]
        self.sources = registry["sources"]
        self.pathways = {(path["diagnosis"], path["subtype"]): path for path in registry["pathways"]}
        self.cases = {case["id"]: case for case in cases}
        rule_ids = [rule["id"] for path in self.pathways.values() for rule in path["rules"]]
        if (len(self.cases) != len(cases) or len(self.pathways) != len(registry["pathways"])
                or len(set(rule_ids)) != len(rule_ids)):
            raise ValueError("Duplicate case, pathway or rule ID.")
        for case in cases:
            if case["provenance"] != "authored_fictional_scenario":
                raise ValueError("Only authored fictional cases are supported.")
            if any(key not in self.fields or value not in self.fields[key]["values"]
                   for key, value in case["facts"].items()):
                raise ValueError("Invalid case profile field or value.")

    def catalog(self):
        return {"notice": NOTICE, "version": self.version, "cases": [
            {"id": case["id"], "label": case["label"], "diagnosis": case["diagnosis"],
             "subtype": case["subtype"], "confirmation": case["confirmation"],
             "facts": [{"label": self.fields[key]["label"], "value": value}
                       for key, value in case["facts"].items()]}
            for case in self.cases.values()
        ]}

    def evaluate(self, case_id, independent_confirmation, *, as_of=None):
        if type(case_id) is not str or case_id not in self.cases:
            raise ValueError("Select a bundled fictional case.")
        case = self.cases[case_id]
        path = self.pathways.get((case["diagnosis"], case["subtype"]))
        facts = case["facts"]
        result = {
            "notice": NOTICE, "case_id": case_id, "rules_version": self.version,
            "review_status": PENDING, "requires_clinician": True, "options": [],
            "missing": [], "concerns": [], "pathway_id": path["id"] if path else None,
        }

        def outcome(state, reason, **details):
            return {**result, "state": state, "reason": reason, **details}

        if independent_confirmation is not True:
            return outcome(REVIEW, "Confirm that the selected fictional case is independent of the MRI output.")
        if case["confirmation"] != "simulated_clinician_confirmed":
            return outcome(MISSING, "The fictional case lacks documented diagnostic confirmation.",
                           missing=["Simulated clinician confirmation"])
        if case["subtype"] == "unknown":
            return outcome(MISSING, "A broad diagnostic category cannot select a treatment pathway.",
                           missing=["Confirmed tumor subtype"])
        if path is None:
            return outcome(UNSUPPORTED, "This diagnosis and subtype have no implemented pathway.")

        def unknown(key):
            return facts.get(key, "unknown") == "unknown"

        missing = [self.fields[key]["label"] for key in path["required"] if unknown(key)]
        conflicts = [self.fields[key]["label"] for key, values in path["conflicts"].items()
                     if facts.get(key) in values]
        concerns = [self.fields[key]["label"] for key, values in path["concerns"].items()
                    if facts.get(key) in values]
        if conflicts or concerns:
            return outcome(REVIEW, "Resolve inconsistent findings or safety and scope flags before option matching.",
                           concerns=conflicts + concerns, missing=missing)
        if missing:
            return outcome(MISSING, "One or more essential findings are missing or unknown.", missing=missing)
        if not path["rules"]:
            return outcome(NO_MEDICINE, "The independent fictional assessment identifies no tumor-directed indication.")

        options = []
        conditional_missing = set()
        no_medicine_reason = None
        as_of = as_of or date.today()
        for rule in path["rules"]:
            matched = []
            for alternative in rule["match"] or [{}]:
                if any(not unknown(key) and facts[key] not in choices for key, choices in alternative.items()):
                    continue
                absent = {self.fields[key]["label"] for key in alternative if unknown(key)}
                conditional_missing.update(absent)
                if not absent:
                    matched = list(alternative)
                    break
            else:
                continue
            sources = evidence_for(rule, self.sources, as_of)
            if sources is None:
                return outcome(REVIEW, "Applicable evidence is missing, past its recheck date or has invalid metadata.")
            option = {name: rule[name] for name in ("id", "version", "review_status", "last_verified",
                                                   "name", "kind", "role", "reason", "limitations")}
            option.update(
                diagnosis=case["diagnosis"], subtype=case["subtype"], sources=sources,
                required_evidence=[{"label": self.fields[key]["label"], "value": facts[key]}
                                   for key in dict.fromkeys([*path["required"], *matched])],
                requires_clinician=True,
            )
            if rule["kind"] == "no_medicine":
                no_medicine_reason = option
            else:
                options.append(option)
        if options:
            return outcome(OPTIONS, "The fictional profile matched the conditions below. Qualified rule review is pending.",
                           options=options, medicine_option_present=any(o["kind"] == "medicine" for o in options))
        if no_medicine_reason:
            return outcome(NO_MEDICINE, no_medicine_reason["reason"], rationale=no_medicine_reason)
        if conditional_missing:
            return outcome(MISSING, "A conditional pathway needs more documented findings.",
                           missing=sorted(conditional_missing))
        return outcome(REVIEW, "The documented findings fall outside the supported research pathways.")


def load_recommender():
    return Recommender(read_registry("rules.json"), read_registry("cases.json")["cases"])
