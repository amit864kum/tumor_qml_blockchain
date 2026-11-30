"""Validation-only temperature fitting and selective prediction with provenance checks."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from scipy.stats import norm

from .data import CLASS_IDS, _read_manifest
from .research_io import digest, read_csv, write_csv, write_json


IDENTITY = ("checkpoint_sha256", "manifest_sha256", "config_sha256", "run_id")


def validate_arrays(logits, labels):
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    if (logits.ndim != 2 or logits.shape[1] != 4 or len(logits) == 0
            or labels.shape != (len(logits),) or not np.isfinite(logits).all()
            or not np.isin(labels, range(4)).all()):
        raise ValueError("Expected finite N-by-4 logits and N valid class IDs")
    return logits, labels.astype(int)


def nll(logits, labels, temperature=1.):
    logits, labels = validate_arrays(logits, labels)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    scaled = logits / temperature
    return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels):
    logits, labels = validate_arrays(logits, labels)
    result = minimize_scalar(lambda value: nll(logits, labels, math.exp(value)),
                             bounds=(math.log(.01), math.log(100.)), method="bounded")
    if not result.success or not math.isfinite(float(result.fun)):
        raise ValueError("Temperature optimization did not converge")
    candidate = math.exp(float(result.x))
    return candidate if nll(logits, labels, candidate) < nll(logits, labels) else 1.


def select_abstention(probabilities, labels, *, max_error=.1, min_coverage=.5,
                      min_count=20, confidence=.95):
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels)
    validate_arrays(probabilities, labels)
    if ((probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-6)
            or not 0 <= max_error < 1 or not 0 < min_coverage <= 1
            or type(min_count) is not int or min_count < 1 or not .5 < confidence < 1):
        raise ValueError("Invalid selective-prediction settings or probabilities")
    certainty = probabilities.max(1)
    correct = probabilities.argmax(1) == labels
    z = float(norm.ppf(confidence))
    for threshold in np.unique(certainty):
        accepted = certainty >= threshold  # Equal-confidence cases stay together.
        count = int(accepted.sum())
        if count < min_count or count / len(labels) < min_coverage:
            continue
        error = float((~correct[accepted]).mean())
        upper = (error + z*z/(2*count) + z*math.sqrt(error*(1-error)/count + z*z/(4*count*count))) / (1+z*z/count)
        if upper <= max_error:
            return {"threshold": float(threshold), "accept_none": False,
                    "validation_coverage": count / len(labels), "validation_accepted": count,
                    "validation_error": error, "validation_wilson_upper_error": upper}
    return {"threshold": None, "accept_none": True, "validation_coverage": 0.,
            "validation_accepted": 0, "validation_error": None, "validation_wilson_upper_error": None}


def read_evidence(predictions, evaluation, manifest, *, fitting=False):
    meta = json.loads(evaluation.read_text(encoding="utf-8"))
    if meta.get("split") not in ("validation", "test"):
        raise ValueError("Prediction evidence must identify validation or authorized test")
    if fitting and (meta["split"] != "validation" or meta.get("stress") != "clean"):
        raise ValueError("Fit calibration and thresholds on clean validation evidence only")
    if meta["split"] == "test" and not meta.get("authorization_sha256"):
        raise ValueError("Test predictions require recorded authorization")
    if any(not meta.get(key) for key in IDENTITY):
        raise ValueError("Incomplete prediction provenance")
    if meta.get("predictions_sha256") != digest(predictions):
        raise ValueError("Prediction CSV changed")
    records, manifest_digest = _read_manifest(manifest)
    if meta["manifest_sha256"] != manifest_digest:
        raise ValueError("Prediction manifest changed")
    expected = {r["sample_id"]: r for r in records if r["final_split"] == meta["split"]}
    rows = read_csv(predictions)
    if len(rows) != len(expected) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicated prediction cases")
    if {r["sample_id"] for r in rows} != set(expected):
        raise ValueError("Prediction partition membership differs from manifest")
    for row in rows:
        source = expected[row["sample_id"]]
        if int(row["y_true"]) != CLASS_IDS[source["class_label"]] or row["group_id"] != source["leakage_group_id"]:
            raise ValueError("Prediction label or image group differs from manifest")
    try:
        logits = np.array([[float(r["logit_" + name]) for name in CLASS_IDS] for r in rows])
    except KeyError as exc:
        raise ValueError("Export raw logits with evaluate --export-logits; probabilities are not substituted") from exc
    labels = np.array([int(r["y_true"]) for r in rows])
    logits, labels = validate_arrays(logits, labels)
    saved = np.array([[float(r["p_" + name]) for name in CLASS_IDS] for r in rows])
    if not np.allclose(saved, softmax(logits, axis=1), atol=2e-6, rtol=0):
        raise ValueError("Saved probabilities disagree with raw logits")
    if any(int(r["y_pred"]) != int(p.argmax()) for r,p in zip(rows,saved)):
        raise ValueError("Saved predicted class disagrees with probabilities")
    return meta, rows, logits, labels, records


def validation_membership_digest(records):
    triples = sorted((r["sample_id"], r["class_label"], r["leakage_group_id"])
                     for r in records if r["final_split"] == "validation")
    return hashlib.sha256(json.dumps(triples, separators=(",", ":")).encode()).hexdigest()


def fit(args):
    if args.out_dir.exists():
        raise FileExistsError("Use a new calibration directory")
    meta, rows, logits, labels, records = read_evidence(args.predictions, args.evaluation, args.manifest, fitting=True)
    temperature = fit_temperature(logits, labels)
    probabilities = softmax(logits / temperature, axis=1)
    rule = select_abstention(probabilities, labels, max_error=args.max_error,
                             min_coverage=args.min_coverage, min_count=args.min_count,
                             confidence=args.confidence)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.out_dir / "calibration.json", {
        "schema_version": 1, **{key: meta[key] for key in IDENTITY},
        "fit_split": "validation", "fit_stress": "clean", "fit_samples": len(rows),
        "validation_membership_sha256": validation_membership_digest(records),
        "fit_predictions_sha256": digest(args.predictions), "fit_evaluation_sha256": digest(args.evaluation),
        "temperature": temperature, "validation_nll_before": nll(logits, labels),
        "validation_nll_after": nll(logits, labels, temperature), "abstention": rule,
        "selection": {"max_error": args.max_error, "min_coverage": args.min_coverage,
                      "min_count": args.min_count, "confidence": args.confidence},
        "scope": "Exploratory validation-fitted calibration and abstention. Model selection and both fits reuse validation. Wilson bounds searched on this set are descriptive, not simultaneous or clinical guarantees. No test labels used in fitting.",
    })


def apply_record(record, logits, identity, records):
    if (record.get("schema_version") != 1 or record.get("fit_split") != "validation"
            or record.get("fit_stress") != "clean"
            or any(record.get(k) != identity.get(k) for k in IDENTITY)
            or record.get("validation_membership_sha256") != validation_membership_digest(records)):
        raise ValueError("Calibration does not match this model and validation cohort")
    temperature = record["temperature"]
    if not isinstance(temperature, (int,float)) or not math.isfinite(temperature) or not .01 <= temperature <= 100:
        raise ValueError("Invalid stored temperature")
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2 or logits.shape[1] != 4 or not np.isfinite(logits).all():
        raise ValueError("Expected finite N-by-4 inference logits")
    probability = softmax(logits / temperature, axis=1)
    rule = record["abstention"]
    if type(rule.get("accept_none")) is not bool:
        raise ValueError("Invalid stored abstention rule")
    if rule["accept_none"]:
        accepted = np.zeros(len(logits), dtype=bool)
    else:
        threshold = rule.get("threshold")
        if not isinstance(threshold, (int,float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Invalid stored threshold")
        accepted = probability.max(1) >= threshold
    return probability, accepted


def apply(args):
    if args.out_dir.exists():
        raise FileExistsError("Use a fresh calibrated output directory")
    meta, rows, logits, labels, records = read_evidence(args.predictions, args.evaluation, args.manifest)
    record = json.loads(args.calibration.read_text(encoding="utf-8"))
    probability, accepted = apply_record(record, logits, meta, records)
    output = []
    for row, p, keep in zip(rows, probability, accepted):
        output.append({**row, **{f"p_{name}": float(p[index]) for name,index in CLASS_IDS.items()},
                       "y_pred": int(p.argmax()), "accepted": bool(keep),
                       "decision": tuple(CLASS_IDS)[int(p.argmax())] if keep else "ABSTAIN"})
    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.out_dir / "predictions.csv", output)
    write_json(args.out_dir / "calibrated_evaluation.json", {
        **{k: meta[k] for k in IDENTITY}, "split": meta["split"], "stress": meta.get("stress"),
        "calibration_sha256": digest(args.calibration), "source_predictions_sha256": digest(args.predictions),
        "predictions_sha256": digest(args.out_dir / "predictions.csv"), "temperature": record["temperature"],
        "n": len(rows), "nll": nll(logits, labels, record["temperature"]),
        "accuracy": float((probability.argmax(1) == labels).mean()),
        "brier": float(((np.eye(4)[labels]-probability)**2).sum(1).mean()),
        "coverage": float(accepted.mean()), "accepted_images": int(accepted.sum()),
        "selective_error": float((probability.argmax(1)[accepted] != labels[accepted]).mean()) if accepted.any() else None,
        "scope": "Exploratory post-hoc calibration; this output is separate from the original frozen raw-probability study. Threshold and temperature are never refitted by apply.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "apply"):
        sub = commands.add_parser(command)
        for name in ("predictions", "evaluation", "manifest", "out-dir"):
            sub.add_argument("--" + name, type=Path, required=True)
        if command == "fit":
            sub.add_argument("--max-error", type=float, default=.1)
            sub.add_argument("--min-coverage", type=float, default=.5)
            sub.add_argument("--min-count", type=int, default=20)
            sub.add_argument("--confidence", type=float, default=.95)
        else:
            sub.add_argument("--calibration", type=Path, required=True)
    args = parser.parse_args()
    (fit if args.command == "fit" else apply)(args)


if __name__ == "__main__":
    main()
