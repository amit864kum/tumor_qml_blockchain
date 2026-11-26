"""Package the completed minimum study and a verified snapshot of ongoing training."""

import argparse
import hashlib
import io
import json
import tempfile
import zipfile
from csv import DictWriter
from datetime import datetime, timezone
from pathlib import Path

from build_core_report import audit_validation_exports
from tfbi_hqml.research_io import digest


ROOT = Path(__file__).resolve().parents[1]


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def verify_study():
    report_path = "data/e03/test_comparison.json"
    report = read_json(report_path)
    if report["status"] != "ALL_33_TEST_EVALUATIONS_VERIFIED" or len(report["evaluations"]) != 33:
        raise ValueError("The completed minimum study must contain all 33 verified evaluations")
    selection = "data/manifests/test_selection_record.json"
    if digest(ROOT / selection) != report["authorization_sha256"]:
        raise ValueError("The test selection record changed")
    for row in report["evaluations"]:
        predictions = ROOT / "data/e03/evaluations" / row["run_id"] / row["stress"] / "predictions.csv"
        if digest(predictions) != row["predictions_sha256"]:
            raise ValueError(f"Saved predictions changed for {row['run_id']} {row['stress']}")
    paper = read_json("docs/submission/visual_review.json")
    build = read_json("docs/submission/build_provenance.json")
    if (digest(ROOT / "output/pdf/paper.pdf") != paper["pdf_sha256"]
            or digest(ROOT / "docs/submission/paper.tex") != build["paper_source_sha256"]
            or digest(ROOT / report_path) != build["test_report_sha256"]):
        raise ValueError("The reviewed paper or its source evidence changed")
    poststudy = read_json("data/extensions/results_summary.json")
    if poststudy["verified_jobs"] != 22 or digest(ROOT / "docs/poststudy_results.md") != poststudy["report_sha256"]:
        raise ValueError("The post-study report does not match its verified summary")
    return report


def package(output):
    if output.exists():
        raise FileExistsError("Use a new archive name to preserve the earlier submission snapshot")
    report = verify_study()
    queue = read_json("data/extensions/queue_status.json")
    scores = audit_validation_exports(queue)
    runs = [row for row in queue["runs"] if row["run_id"] in scores]
    finished, total = len(runs), len(queue["runs"])
    snapshot_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fields = ("run_id", "backbone", "variant", "seed", "epochs", "best_epoch", "validation_macro_f1")
    csv_output = io.StringIO(newline="")
    writer = DictWriter(csv_output, fieldnames=fields)
    writer.writeheader()
    for row in runs:
        writer.writerow({**{key: row[key] for key in fields}, "validation_macro_f1": scores[row["run_id"]]})

    files = {}
    for relative in (
        "config.yaml", "pyproject.toml", "requirements.txt", "references.bib",
        "output/pdf/paper.pdf", "docs/submission/paper.tex", "docs/submission/visual_review.json",
        "docs/submission/build_provenance.json", "docs/submission/author_declarations.json",
        "docs/06_Final_IEEE_Conference_Research_Paper.md", "data/e03/study_scope.md",
        "data/e03/test_comparison.json", "data/manifests/test_selection_record.json",
        "data/e02/validation_comparison.json", "data/e02/queue_status.json", "data/e02/build_study_report.py",
        "data/e02/run_locked_study.py", "data/e02/run_frozen_evaluation.py", "data/e03/frozen_evaluate.py",
        "data/e03/stress_review.json", "data/splits/brisc_grouped_v3_e02_masks.csv",
        "data/splits/brisc_grouped_v3_e02_masks.csv.sha256", "data/manifests/perturbation_review.json",
        "data/extensions/figures/attention_overlap.png", "data/extensions/figures/external_macro_f1.png",
        "data/extensions/external_paired_comparison.json", "data/clinical_knowledge_base/sources.json",
        "data/runtime_checks/study-py312-cpu.freeze.txt", "data/runtime_checks/supplementary_test_report.json",
        "data/runtime_checks/supplementary_validation_check.json",
        "TFBI_HQML_Results_07/results/build_results.py",
    ):
        files[relative] = (ROOT / relative).read_bytes()
    for directory, pattern in (("src/tfbi_hqml", "*.py"), ("data/e03/figures", "*.png"),
                               ("docs/submission/figures", "*.png"), ("experiments", "*.py"),
                               ("tests", "*.py"), ("experiments/tests", "*.py"),
                               ("TFBI_HQML_Results_07/tests", "*.py")):
        for path in sorted((ROOT / directory).glob(pattern)):
            files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for row in report["evaluations"]:
        directory = ROOT / "data/e03/evaluations" / row["run_id"] / row["stress"]
        for name in ("evaluation.json", "metrics.json", "predictions.csv"):
            path = directory / name
            files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for run in read_json("data/e02/queue_status.json")["runs"]:
        path = ROOT / run["path"] / "history.json"
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    poststudy = (ROOT / "docs/poststudy_results.md").read_text(encoding="utf-8")
    packaged_poststudy = "\n".join(
        "The illustrative MRI overlays are retained in the full research workspace."
        if "attention_examples.png" in line else line
        for line in poststudy.splitlines()
    ).encode("utf-8") + b"\n"
    files["docs/poststudy_results.md"] = packaged_poststudy
    poststudy_summary = read_json("data/extensions/results_summary.json")
    poststudy_summary["original_report_sha256"] = poststudy_summary["report_sha256"]
    poststudy_summary["report_sha256"] = hashlib.sha256(packaged_poststudy).hexdigest()
    files["data/extensions/results_summary.json"] = (json.dumps(poststudy_summary, indent=2) + "\n").encode("utf-8")
    files["results/verified_core_validation_progress.csv"] = csv_output.getvalue().encode("utf-8")
    files["START_HERE.md"] = f"""# TFBI-HQML project submission snapshot

Open the [main paper PDF](output/pdf/paper.pdf) first. The [full measured manuscript](docs/06_Final_IEEE_Conference_Research_Paper.md) contains the detailed methods, tables, and aggregate figures.

The completed study covers nine ResNet-50 training runs and 33 frozen internal test evaluations. The mean paired internal-test macro-F1 difference for the simulated quantum head minus the matched classical head is **{report['primary_mean_delta']:+.4f}**. The [post-study report](docs/poststudy_results.md) documents the 22 exploratory follow-up jobs, including the nine models evaluated on 221 screened external images. Patient independence and clinical annotation quality remain unverified.

The expanded factorial study has **{finished}/{total} verified runs** as of {snapshot_at}. The [progress table](results/verified_core_validation_progress.csv) contains recalculated validation scores for those finished cells. The other **{total-finished} runs** were unfinished at packaging time. These validation scores are preliminary and cannot support a completed factorial comparison. The separate supplementary real-data suite has not been launched.

The package contains the paper, aggregate plots, source code, test source, configuration, the split manifest, and saved predictions and metrics. Raw MRI images, example MRI overlays, and model weights are omitted. Run `python -m pip install -r requirements.txt` and `python -m pip install -e .` from the extracted root in a Python 3.12 environment. Regenerate the minimum-study Markdown report and aggregate figures with `python data/e02/build_study_report.py`. The research data and checkpoints are required to rerun model inference or training. Use the full workspace for the running experiments and their logs.

The paper is an anonymous draft. Supply the real author information in the submission system as required. Clinical review, author declarations, and venue-specific approval remain pending. See the [author declarations](docs/submission/author_declarations.json). The `SHA256SUMS.txt` file binds the packaged files to this snapshot.
""".encode("utf-8")
    files["SHA256SUMS.txt"] = "".join(f"{hashlib.sha256(content).hexdigest()}  {name}\n"
                                     for name, content in sorted(files.items())).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        archive = Path(staging) / "snapshot.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name, content in sorted(files.items()):
                zipped.writestr(name, content)
        with zipfile.ZipFile(archive) as zipped:
            if zipped.testzip() is not None or set(zipped.namelist()) != set(files):
                raise ValueError("Submission archive verification failed")
            for name, content in files.items():
                if zipped.read(name) != content:
                    raise ValueError(f"Archive content mismatch: {name}")
        archive.rename(output)
    print(f"Packaged {len(files)} verified files in {output}")
    print(f"Expanded training snapshot: {finished}/{total} verified, {total-finished} unfinished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    package(parser.parse_args().output.resolve())
