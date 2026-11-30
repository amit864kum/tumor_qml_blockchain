"""Deterministic, source-linked educational information with explicit abstention."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlparse

from .data import CLASS_IDS


MISSING_VARIABLES = {
    "glioma": ["confirmed pathology", "grade", "molecular markers", "clinical status", "prior treatment"],
    "meningioma": ["confirmed diagnosis", "grade", "symptoms", "growth over time", "tumor location"],
    "pituitary": ["confirmed diagnosis", "hormone measurements", "visual assessment", "tumor size", "clinical status"],
}
NOTICE = "Educational research output. A dataset prediction cannot diagnose a person or select treatment. Specialist review has not been performed."
OVERVIEW_SCORE_THRESHOLD = 0.8


def retrieve(label, *, request="overview", probabilities=None,
             source_path=Path("data/clinical_knowledge_base/sources.json")):
    if label not in CLASS_IDS:
        raise ValueError("Unknown project label")
    result = {"label": label, "notice": NOTICE, "status": "ABSTAINED",
              "missing_clinical_variables": MISSING_VARIABLES.get(label, []), "citations": []}
    if request != "overview":
        return {**result, "reason": "Only a general overview is supported. Patient-specific diagnosis, drug selection, doses, and treatment decisions are outside this module."}
    if label == "no_tumor":
        return {**result, "reason": "The dataset's no_tumor category cannot establish a healthy scan or exclude disease."}
    if probabilities is not None:
        if (len(probabilities) != 4 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities)
                or not math.isclose(sum(probabilities), 1, abs_tol=1e-5)):
            raise ValueError("Expected four finite class probabilities summing to one")
        if probabilities.index(max(probabilities)) != CLASS_IDS[label]:
            raise ValueError("Label and probability argmax disagree")
        if max(probabilities) < OVERVIEW_SCORE_THRESHOLD:
            return {**result, "reason": "Low model confidence. The fixed 0.8 gate is an unvalidated interface rule, not a clinical threshold."}
    content = Path(source_path).read_bytes()
    knowledge = json.loads(content)
    for source in knowledge["sources"]:
        parsed = urlparse(source["url"])
        if parsed.scheme != "https" or parsed.hostname != "www.cancer.gov":
            raise ValueError("Source must be an explicitly curated NCI HTTPS page")
        if label in source["entries"]:
            if not source.get("version") or not source.get("supporting_passage"):
                raise ValueError("Evidence requires a version and supporting passage")
            return {**result, "status": "EDUCATIONAL_OVERVIEW", "overview": source["entries"][label],
                    "knowledge_base_sha256": hashlib.sha256(content).hexdigest(),
                    "source_review": knowledge["review_type"],
                    "citations": [{k: source[k] for k in ("id", "title", "url", "version", "supporting_passage", "passage_section")}],
                    "clinical_recommendation_provided": False}
    return {**result, "reason": "No curated evidence for this label"}


def medicine_reference(diagnosis, *, clinician_confirmed=False, request="overview", source_path):
    """Look up general references using a separately reported confirmed diagnosis."""
    response = {"status": "ABSTAINED", "clinical_recommendation_provided": False}
    if request != "overview":
        return {**response, "reason": "This reference provides general treatment information only."}
    if clinician_confirmed is not True or not diagnosis:
        return {**response, "reason": "Select a diagnosis that a clinician has confirmed and attest to that confirmation."}
    knowledge = json.loads(Path(source_path).read_text(encoding="utf-8"))
    if knowledge["schema_version"] != 1:
        raise ValueError("Unsupported medicine reference version")
    for record in knowledge["records"]:
        if record["record_id"] != diagnosis:
            continue
        source = urlparse(record["source_url_or_doi"])
        if (source.scheme, source.netloc) != ("https", "www.cancer.gov") or record["requires_clinician"] is not True:
            raise ValueError("Invalid medicine reference record")
        return {**response, "status": "EDUCATIONAL_OVERVIEW", "reference": record}
    return {**response, "reason": "There is no curated reference for the selected diagnosis."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=CLASS_IDS, required=True)
    parser.add_argument("--request", default="overview")
    parser.add_argument("--probabilities", type=float, nargs=4)
    parser.add_argument("--sources", type=Path, default=Path("data/clinical_knowledge_base/sources.json"))
    args = parser.parse_args()
    print(json.dumps(retrieve(args.label, request=args.request, probabilities=args.probabilities,
                              source_path=args.sources), indent=2))


if __name__ == "__main__":
    main()
