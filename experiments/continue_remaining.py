"""Continue the authorized long-running work sequentially on the local CPU."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tfbi_hqml.research_io import exclusive_lock, set_workspace_temp, write_json


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/extensions"


def process_alive(pid):
    if os.name=="nt":
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:
            return False
        code=wintypes.DWORD()
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        try:
            return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid,0)
        return True
    except ProcessLookupError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-supplementary", action="store_true",
                        help="After core verification, verify a supplementary pilot and continue all 189 runs")
    args = parser.parse_args()
    os.chdir(ROOT)
    set_workspace_temp(ROOT / "tmp/study-scratch")
    state={"status":"WAITING_FOR_POSTSTUDY","pid":os.getpid(),
           "scope":"Authorized local diagnostics followed by all remaining core training; no submission or fabricated approvals"}
    with exclusive_lock(OUT/"remaining_work.lock"):
        try:
            write_json(OUT/"remaining_work_status.json",state)
            while True:
                post=json.loads((OUT/"poststudy_status.json").read_text())
                if post["status"]=="ALL_22_POSTSTUDY_JOBS_VERIFIED":
                    break
                if post["status"] in {"INTERRUPTED_OR_FAILED","FAILED"}:
                    raise RuntimeError("Post-study runner needs recovery: "+post.get("error","unknown error"))
                if not process_alive(post["runner_pid"]):
                    raise RuntimeError("Post-study process exited without completing its recorded batch")
                time.sleep(15)
            state["status"]="BUILDING_POSTSTUDY_REPORT"
            write_json(OUT/"remaining_work_status.json",state)
            subprocess.run([sys.executable,"experiments/build_extension_report.py"],check=True)
            print(f"Saved figures are available in {OUT / 'figures'} and {ROOT / 'data/e03/figures'}", flush=True)
            state["status"]="RUNNING_REMAINING_CORE_TRAINING"
            write_json(OUT/"remaining_work_status.json",state)
            subprocess.run([sys.executable,"-u","experiments/run_extension.py","--run"],check=True)
            subprocess.run([sys.executable,"experiments/build_core_report.py"],check=True)
            print(f"Full training matrix figure: {OUT / 'figures/core_validation_matrix.png'}", flush=True)
            if args.with_supplementary:
                suite = ROOT / "data/supplementary/suite_v1"
                runner = [sys.executable, "-u", "experiments/supplementary_suite.py"]
                if not (suite / "suite.json").exists():
                    subprocess.run([*runner, "plan", "--output", str(suite),
                                    "--backbones", "resnet50", "efficientnet_b0", "mobilenet_v2",
                                    "--fit-calibration"], check=True)
                supplementary = json.loads((suite / "suite.json").read_text())
                if len(supplementary["runs"]) != 189 or not supplementary["fit_calibration"]:
                    raise ValueError("Supplementary suite does not match the 189-run plan")
                state["status"] = "RUNNING_SUPPLEMENTARY_VALIDATION"
                write_json(OUT / "remaining_work_status.json", state)
                command = [*runner, "run", "--output", str(suite), "--resume"]
                if not any(run["status"] == "ARTIFACTS_VERIFIED" for run in supplementary["runs"]):
                    subprocess.run([*command, "--max-new-runs", "1"], check=True)
                subprocess.run(command, check=True)
            state["status"]="TECHNICAL_BATCH_COMPLETE_AUTHOR_AND_CLINICAL_EVIDENCE_PENDING"
        except BaseException as exc:
            state.update(status="INTERRUPTED_OR_FAILED",error=str(exc))
            raise
        finally:
            write_json(OUT/"remaining_work_status.json",state)


if __name__=="__main__":
    main()
