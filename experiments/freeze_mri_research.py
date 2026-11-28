"""Record, verify, and package the reproducible single-slice MRI research version."""

import argparse
import hashlib
import json
import platform
import tempfile
import zipfile
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECORD = "reproducibility/mri_research_freeze.json"
POLICY = "src/tfbi_hqml/mri_app_policy.json"
RUNTIME = "reproducibility/runtime-win-cpu.txt"
APP_CHECKPOINT = "experiments/runs/resnet50_M8_seed53/best.pt"
AUDIT = "output/mri_generalization_final"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evidence_files():
    paths = {
        "README.md", "pyproject.toml", "requirements.txt", "config.yaml", "references.bib",
        "docs/mri_app_evaluation.md", "docs/mri_generalization_review.md",
        "docs/mri_research_version.md", "docs/independent_mri_evaluation.md",
        "docs/poststudy_results.md", "data/e02/validation_comparison.json",
        "data/e02/queue_status.json", "data/e03/test_comparison.json", "data/e03/study_scope.md",
        "data/e03/frozen_evaluate.py", "data/manifests/test_selection_record.json",
        "data/manifests/perturbation_review.json", "data/splits/brisc_grouped_v3_e02_masks.csv",
        "data/splits/brisc_grouped_v3_e02_masks.csv.sha256",
        "data/extensions/patient_identity_review.json", "data/extensions/external_acquisition_review.json",
        "data/extensions/external_paired_comparison.json",
        "data/raw/brisc2025-v6-provenance.json", "data/raw/bdneuro_mri_v9/publisher_metadata.json",
        "data/raw/bdneuro_mri_v9/README.md", "data/raw/brisc2025/brisc2025/README.md",
        "data/app_validation/resnet50_M8_seed53_policy_05/calibration.json",
        "data/slice_segmentation/tumor_segmenter.pt", "data/slice_segmentation/validation.json",
        "data/runtime_checks/study-py312-cpu.freeze.txt", "output/mri_app_confusion_matrices.png",
        RUNTIME, "reproducibility/software_tests.txt",
    }
    for folder, pattern in (
        ("src/tfbi_hqml", "*"), ("experiments", "*.py"), ("tests", "*.py"),
        ("experiments/tests", "*.py"), ("TFBI_HQML_Results_07/tests", "*.py"),
        ("TFBI_HQML_Results_07/results", "*.py"), ("data/clinical_knowledge_base", "*.json"),
        ("data/extensions/external_audit", "*"), ("data/app_validation/resnet50_M8_seed53", "*"),
        (AUDIT, "*"), ("data/e02", "*.py"), ("data/e03/evaluations", "**/*.csv"), ("data/e03/evaluations", "**/*.json"),
        ("data/extensions/external", "**/*.csv"), ("data/extensions/external", "**/*.json"),
    ):
        paths.update(path.relative_to(ROOT).as_posix() for path in (ROOT / folder).glob(pattern) if path.is_file())
    for variant, seed in product(("M7", "M8"), (17, 29, 53)):
        directory = f"experiments/runs/resnet50_{variant}_seed{seed}"
        paths.update(f"{directory}/{file}" for file in (
            "best.pt", "best_validation_predictions.csv", "best_validation_metrics.json", "history.json", "run_spec.json",
        ))
    return sorted(paths)


def record():
    target = ROOT / RECORD
    if target.exists():
        raise FileExistsError("Preserve the existing research freeze record")
    policy = json.loads((ROOT / POLICY).read_text(encoding="utf-8"))
    report = json.loads((ROOT / f"{AUDIT}/report.json").read_text(encoding="utf-8"))
    frozen = {relative: sha256(ROOT / relative) for relative in evidence_files()}
    if (frozen[APP_CHECKPOINT] != policy["checkpoint_sha256"]
            or frozen[POLICY] != report["policy_sha256"]
            or frozen["config.yaml"] != policy["config_sha256"]
            or frozen["data/splits/brisc_grouped_v3_e02_masks.csv"] != report["manifest_sha256"]
            or frozen["data/manifests/test_selection_record.json"] != report["selection_sha256"]
            or frozen["data/e03/test_comparison.json"] != policy["historical_test"]["report_sha256"]
            or frozen["data/e03/evaluations/resnet50_M8_seed53/clean/predictions.csv"]
            != policy["historical_test"]["predictions_sha256"]
            or frozen["data/app_validation/resnet50_M8_seed53/predictions.csv"] != policy["fit_predictions_sha256"]
            or frozen["data/app_validation/resnet50_M8_seed53/evaluation.json"] != policy["fit_evaluation_sha256"]):
        raise ValueError("The application and saved audit evidence disagree")
    snapshot = {
        "version": "mri-research-2026-11-28",
        "scope": "Reproducible research baseline with historical results. Independent patient evaluation pending.",
        "runtime": {"python": platform.python_version(), "os": platform.system(),
                    "architecture": platform.machine(), "device": "cpu", "dependency_lock": RUNTIME},
        "installed_application": {
            "run_id": policy["run_id"], "checkpoint": APP_CHECKPOINT,
            "class_order": ["glioma", "meningioma", "pituitary", "no_tumor"],
            "preprocessing": "Pillow L grayscale, aspect-preserving bilinear resize to longest side 224, black centered 224 square, three identical channels scaled by 255, ImageNet channel normalization",
            "normalization_mean": [0.485, 0.456, 0.406], "normalization_std": [0.229, 0.224, 0.225],
            "quantum_backend": "PennyLane default.qubit analytic CPU simulator, four wires, two entangling layers",
            "policy_file": POLICY, "temperature": policy["temperature"], "threshold": policy["abstention"]["threshold"],
        },
        "development_candidate": "Equal-weight ensemble of M8 seeds 17, 29, and 53. Not installed.",
        "file_sha256": frozen,
    }
    with target.open("x", encoding="utf-8") as stream:
        json.dump(snapshot, stream, indent=2)
        stream.write("\n")
    print(f"Recorded {len(frozen)} baseline artifacts in {target}")


def verify():
    snapshot = json.loads((ROOT / RECORD).read_text(encoding="utf-8"))
    for relative, expected in snapshot["file_sha256"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or sha256(path) != expected:
            raise ValueError(f"Baseline artifact missing or changed: {relative}")
    print(f'Verified {len(snapshot["file_sha256"])} baseline artifacts')
    return snapshot["file_sha256"]


def package(output):
    if output.exists():
        raise FileExistsError(f"Preserve the existing archive: {output}")
    hashes = {**verify(), RECORD: sha256(ROOT / RECORD)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        temporary = Path(stage) / output.name
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            for relative in sorted(hashes):
                archive.write(ROOT / relative, relative)
            archive.writestr("SHA256SUMS.txt", "".join(f"{h}  {p}\n" for p, h in sorted(hashes.items())))
        with zipfile.ZipFile(temporary) as archive:
            if set(archive.namelist()) != {*hashes, "SHA256SUMS.txt"}:
                raise ValueError("Archive membership differs from the freeze")
            for relative, expected in hashes.items():
                with archive.open(relative) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"Archive bytes changed: {relative}")
        temporary.rename(output)
    print(f"Verified research archive: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--record", action="store_true")
    options.add_argument("--verify", action="store_true")
    options.add_argument("--package", type=Path)
    args = parser.parse_args()
    if args.record:
        record()
    elif args.verify:
        verify()
    else:
        package(args.package.resolve())
