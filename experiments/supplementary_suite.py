"""Plan or execute separate baseline/circuit experiments; never auto-open the test split."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

import yaml

from tfbi_hqml.extended_models import ModelSpec
from tfbi_hqml.research_io import digest, exclusive_lock, write_json


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config.yaml"
MANIFEST = ROOT / "data/splits/brisc_grouped_v3_e02_masks.csv"
DATA = ROOT / "data/raw/brisc2025/brisc2025"
REVIEW = ROOT / "data/manifests/perturbation_review.json"


def publish_stage(target, marker, producer):
    """Only publish complete outputs; preserve failed staging directories for review."""
    if (target/marker).is_file():
        return
    if target.exists():
        raise FileExistsError("Partial published output requires review: "+str(target))
    staging=target.parent/"_staging"
    staging.mkdir(parents=True,exist_ok=True)
    attempt=Path(tempfile.mkdtemp(prefix=target.name+"_",dir=staging))
    result=attempt/"result"
    producer(result)
    if not (result/marker).is_file():
        raise ValueError("Stage did not produce its completion marker")
    parent=target.parent.resolve()
    if not result.resolve().is_relative_to(parent) or target.resolve().parent!=parent:
        raise ValueError("Stage publication escaped its run directory")
    result.rename(target)


def recipes(backbones, seeds):
    result = []
    for backbone, seed in product(backbones, seeds):
        entries = [(ModelSpec(backbone, "global_linear"), "M1")]
        entries += [(ModelSpec(backbone, "larger_mlp"), variant) for variant in ("M1", "M7")]
        entries += [(ModelSpec(backbone, head, wires, depth), variant)
                    for wires,depth in product((2,4,6),(1,2,4))
                    for head,variant in (("matched_classical","M7"),("quantum","M8"))]
        for spec,variant in entries:
            result.append({"run_id": f"{spec.tag}_{variant}_seed{seed}", "model_spec": spec.to_dict(),
                           "variant": variant, "seed": seed, "status": "QUEUED"})
    return result


def prepare(output, backbones, seeds, calibrate=False):
    if output.exists():
        raise FileExistsError("Use --resume for an existing suite")
    # Do not mutate or rebind the running 72-cell study's source snapshot.
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "source_snapshot/tfbi_hqml"
    snapshot.mkdir(parents=True)
    sources = {}
    for source in sorted((ROOT / "src/tfbi_hqml").glob("*.py")):
        target = snapshot / source.name
        shutil.copyfile(source, target)
        sources[target.relative_to(output).as_posix()] = digest(target)
    state = {"status": "PLANNED_UNTESTED", "config_sha256": digest(CONFIG),
             "manifest_sha256": digest(MANIFEST), "review_sha256": digest(REVIEW),
             "source_snapshot_sha256": sources, "fit_calibration": calibrate,
             "scope": "Exploratory supplementary studies; validation-only selection. Code requires testing before execution.",
             "runs": recipes(backbones, seeds)}
    write_json(output / "suite.json", state)
    return state


def execute(output, state):
    if any(digest(path) != state[key] for path,key in ((CONFIG,"config_sha256"),
            (MANIFEST,"manifest_sha256"),(REVIEW,"review_sha256"))):
        raise ValueError("Supplementary suite inputs changed")
    for path,expected in state["source_snapshot_sha256"].items():
        if digest(output / path) != expected:
            raise ValueError("Supplementary source snapshot changed")
    environment = dict(os.environ, PYTHONPATH=str(output / "source_snapshot"),
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    state.update(status="RUNNING", runner_pid=os.getpid())
    try:
        for run in state["runs"]:
            if run["status"] == "ARTIFACTS_VERIFIED":
                for path,expected in run["artifact_sha256"].items():
                    if digest(output / path) != expected:
                        raise ValueError("Completed supplementary evidence changed")
                continue
            spec = ModelSpec(**run["model_spec"])
            directory = output / "runs" / run["run_id"]
            directory.mkdir(parents=True, exist_ok=True)
            state["current_run"] = run["run_id"]
            run["status"] = "RUNNING"
            write_json(output / "suite.json", state)
            command = [sys.executable, "-u", "-m", "tfbi_hqml.supplementary_train",
                "--config", str(CONFIG), "--manifest", str(MANIFEST), "--data-root", str(DATA),
                "--perturbation-review", str(REVIEW), "--run-dir", str(directory),
                "--backbone", spec.backbone, "--head", spec.head, "--wires", str(spec.wires),
                "--layers", str(spec.layers), "--hidden", str(spec.hidden), "--variant", run["variant"],
                "--seed", str(run["seed"]), "--verify-hashes", "--save-last-epoch", "--dataloader-workers", "0"]
            complete = all((directory/name).exists() for name in ("history.json","best.pt","best_validation_predictions.csv","best_validation_metrics.json","run_spec.json"))
            with (directory / "suite.log").open("a", encoding="utf-8") as log:
                if not complete:
                    if (directory / "last_epoch.pt").exists():
                        command.append("--resume")
                    subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
                validation = directory / "validation"
                def export_validation(destination):
                    subprocess.run([sys.executable,"-m","tfbi_hqml.evaluate","--config",str(CONFIG),
                        "--manifest",str(MANIFEST),"--data-root",str(DATA),"--checkpoint",str(directory/"best.pt"),
                        "--out-dir",str(destination),"--split","validation","--export-logits"],
                        cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
                publish_stage(validation,"evaluation.json",export_validation)
                def fit_validation(destination):
                    subprocess.run([sys.executable,"-m","tfbi_hqml.calibration","fit",
                        "--predictions",str(validation/"predictions.csv"),"--evaluation",str(validation/"evaluation.json"),
                        "--manifest",str(MANIFEST),"--out-dir",str(destination)],
                        cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
                if state["fit_calibration"]:
                    publish_stage(directory/"calibration","calibration.json",fit_validation)
            # Validate checkpoint, stopping rule, cohort membership, and recomputed metrics.
            import torch
            import numpy as np
            from tfbi_hqml.calibration import apply_record, read_evidence
            from tfbi_hqml.train import validation_metrics
            checkpoint = torch.load(directory/"best.pt", map_location="cpu", weights_only=True)
            history = json.loads((directory/"history.json").read_text())
            if (checkpoint.get("model_spec") != run["model_spec"] or checkpoint.get("run_id") != run["run_id"]
                    or checkpoint.get("seed") != run["seed"] or checkpoint.get("variant") != run["variant"]
                    or checkpoint.get("config_sha256") != state["config_sha256"]
                    or checkpoint.get("manifest_sha256") != state["manifest_sha256"]
                    or checkpoint.get("pretrained") is not True):
                raise ValueError("Supplementary checkpoint provenance mismatch")
            cfg = yaml.safe_load(CONFIG.read_text())
            settings = cfg["training"]
            last = history["epochs"][-1]["epoch"]
            if last < settings["maximum_total_epochs"] and (
                    not settings["early_stopping"]["enabled"]
                    or last-history["best_epoch"] < settings["early_stopping"]["patience_epochs"]):
                raise ValueError("Supplementary run did not complete its stopping rule")
            meta,rows,logits,labels,records = read_evidence(validation/"predictions.csv",validation/"evaluation.json",MANIFEST,fitting=True)
            if meta["checkpoint_sha256"] != digest(directory/"best.pt"):
                raise ValueError("Validation checkpoint mismatch")
            probabilities = np.array([[float(row["p_"+name]) for name in ("glioma","meningioma","pituitary","no_tumor")] for row in rows])
            recalculated = validation_metrics(labels, probabilities)
            saved = json.loads((validation/"metrics.json").read_text())
            if not np.isclose(recalculated["macro_f1"], saved["macro_f1"], atol=1e-12,rtol=0):
                raise ValueError("Validation metric mismatch")
            if state["fit_calibration"]:
                fitted=json.loads((directory/"calibration/calibration.json").read_text())
                if (fitted.get("fit_predictions_sha256")!=digest(validation/"predictions.csv")
                        or fitted.get("fit_evaluation_sha256")!=digest(validation/"evaluation.json")):
                    raise ValueError("Calibration fitting evidence changed")
                apply_record(fitted,logits,meta,records)
            artifacts = [p for p in directory.rglob("*") if p.is_file() and "_staging" not in p.relative_to(directory).parts
                         and p.suffix in (".pt",".json",".csv")]
            run.update(status="ARTIFACTS_VERIFIED", validation_macro_f1=recalculated["macro_f1"],
                       artifact_sha256={p.relative_to(output).as_posix():digest(p) for p in artifacts})
            write_json(output/"suite.json",state)
        state.update(status="ALL_SUPPLEMENTARY_VALIDATION_RUNS_VERIFIED")
        state.pop("current_run",None)
    except BaseException as exc:
        state.update(status="INTERRUPTED_OR_FAILED",error=str(exc))
        raise
    finally:
        write_json(output/"suite.json",state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan","run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbones", nargs="+", choices=("resnet50","efficientnet_b0","mobilenet_v2"), default=["resnet50"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17,29,53])
    parser.add_argument("--fit-calibration", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if (output == ROOT or output.is_relative_to(ROOT/"data/extensions")
            or output.is_relative_to(ROOT/"experiments/runs") or output.is_relative_to(ROOT/"data/raw")):
        parser.error("Use a separate supplementary output directory")
    if len(set(args.backbones)) != len(args.backbones) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Backbones and seeds must be distinct")
    with exclusive_lock(output.parent / (output.name+".lock")):
        state = json.loads((output/"suite.json").read_text()) if args.resume else prepare(output,args.backbones,args.seeds,args.fit_calibration)
        if args.command == "run":
            execute(output,state)
        print(json.dumps({"status":state["status"],"runs":len(state["runs"])}))


if __name__ == "__main__":
    main()
