"""Run the fixed post-study attention, circuit, and external evaluation matrix."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from tfbi_hqml.research_io import digest, write_json


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/extensions"
SELECTION=ROOT/"data/manifests/test_selection_record.json"
MANIFEST=ROOT/"data/splits/brisc_grouped_v3_e02_masks.csv"
PRIMARY=ROOT/"data/raw/brisc2025/brisc2025"
EXTERNAL=ROOT/"data/raw/bdneuro_mri_v9"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def initialize():
    target=OUT/"poststudy_status.json"
    if target.exists():
        return json.loads(target.read_text())
    selection=json.loads(SELECTION.read_text())
    runs=[]
    for run_id in selection["preselected_run_ids"]:
        base="data/controls" if "aug_ce_only" in run_id else "experiments/runs"
        checkpoint=ROOT/base/run_id/"best.pt"
        if digest(checkpoint)!=selection["checkpoint_sha256_by_run"][run_id]:
            raise ValueError("Selected checkpoint changed")
        runs.append({"run_id":run_id,"checkpoint":str(checkpoint),"checkpoint_sha256":digest(checkpoint)})
    state={"status":"READY","created_utc":now(),"manifest_sha256":digest(MANIFEST),
           "selection_sha256":digest(SELECTION),"runs":runs,"jobs":[],
           "scope":"Exploratory post-study analyses; all nine frozen models, no new training or selection on external images",
           "external_publisher_split":"test","human_or_clinical_review_performed":False,
           "attention_split":"validation","attention_mask_review_sha256":digest(OUT/"attention/mask_review.json")}
    for run in runs:
        state["jobs"].append({"kind":"attention","run_id":run["run_id"],"status":"QUEUED"})
    for run in runs:
        if "_M8_seed" in run["run_id"]:
            state["jobs"].append({"kind":"circuit","run_id":run["run_id"],"status":"QUEUED"})
    state["jobs"].append({"kind":"external_audit","run_id":"BDNeuro_v9","status":"QUEUED"})
    for run in runs:
        state["jobs"].append({"kind":"external","run_id":run["run_id"],"status":"QUEUED"})
    write_json(target,state)
    return state


def execute(state):
    if digest(MANIFEST)!=state["manifest_sha256"] or digest(SELECTION)!=state["selection_sha256"]:
        raise ValueError("Post-study input identities changed")
    state.update(status="RUNNING",runner_pid=os.getpid(),resumed_utc=now())
    runs={r["run_id"]:r for r in state["runs"]}
    try:
        for job in state["jobs"]:
            if job["status"]=="VERIFIED":
                for path,expected in job["output_sha256"].items():
                    if digest(ROOT/path)!=expected:
                        raise ValueError("Completed post-study output changed")
                continue
            kind=job["kind"]
            output=OUT/kind/job["run_id"] if kind!="external_audit" else OUT/"external_audit"
            environment=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
            if kind=="external_audit":
                command=[sys.executable,"-m","tfbi_hqml.external","audit","--primary-root",str(PRIMARY),
                         "--external-root",str(EXTERNAL),"--output",str(output)]
                marker="audit.json"
            else:
                run=runs[job["run_id"]]
                if digest(Path(run["checkpoint"]))!=run["checkpoint_sha256"]:
                    raise ValueError("Frozen checkpoint changed")
                module={"attention":"attention_audit","circuit":"circuit_audit","external":"external"}[kind]
                command=[sys.executable,"-m","tfbi_hqml."+module]
                if kind!="circuit":
                    command.append("evaluate")
                command.extend(["--checkpoint",run["checkpoint"],"--selection",str(SELECTION),
                                "--manifest",str(MANIFEST),"--output",str(output)])
                if kind=="external":
                    command.extend(["--external-root",str(EXTERNAL),"--audit-dir",str(OUT/"external_audit")])
                else:
                    command.extend(["--data-root",str(PRIMARY)])
                if kind=="attention":
                    command.extend(["--links-dir",str(OUT/"attention")])
                marker="evaluation.json" if kind=="external" else "summary.json"
            job.update(status="RUNNING",started_utc=now())
            state["current_job"]=kind+":"+job["run_id"]
            write_json(OUT/"poststudy_status.json",state)
            if not (output/marker).exists():
                log=OUT/(kind+"_"+job["run_id"]+".log")
                with log.open("a",encoding="utf-8") as stream:
                    subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT,check=True)
            job.update(status="VERIFIED",finished_utc=now(),
                       output_sha256={str(p.relative_to(ROOT)):digest(p) for p in output.iterdir() if p.is_file()})
            write_json(OUT/"poststudy_status.json",state)
        state.update(status="ALL_22_POSTSTUDY_JOBS_VERIFIED",finished_utc=now())
        state.pop("current_job",None)
    except BaseException as exc:
        state.update(status="INTERRUPTED_OR_FAILED",error=str(exc),stopped_utc=now())
        raise
    finally:
        write_json(OUT/"poststudy_status.json",state)


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-only",action="store_true")
    args=parser.parse_args()
    state=initialize()
    if not args.init_only:
        execute(state)
    print(state["status"])


if __name__=="__main__":
    main()
