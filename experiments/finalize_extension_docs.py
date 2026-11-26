"""Update completion markers only after both measured extension batches finish."""

import json
import re
from pathlib import Path

from tfbi_hqml.research_io import digest, write_json


ROOT=Path(__file__).resolve().parents[1]


def verify_completion_inputs(root, core, post):
    if core.get("status")!="ALL_72_VALIDATION_RUNS_VERIFIED" or post.get("status")!="ALL_22_POSTSTUDY_JOBS_VERIFIED":
        raise ValueError("Unfinished experiments must not be marked complete")
    expected={f"{backbone}_M{variant}_seed{seed}" for backbone in ("resnet50","efficientnet_b0","mobilenet_v2")
              for variant in range(1,9) for seed in (17,29,53)}
    runs=core.get("runs",[])
    if len(runs)!=72 or {run.get("run_id") for run in runs}!=expected:
        raise ValueError("Completion requires all 72 distinct factorial cells")
    jobs=post.get("jobs",[])
    kinds={kind:sum(job.get("kind")==kind for job in jobs) for kind in ("attention","circuit","external_audit","external")}
    if len(jobs)!=22 or kinds!={"attention":9,"circuit":3,"external_audit":1,"external":9}:
        raise ValueError("Completion requires the full 22-job diagnostic matrix")
    if len({(job.get("kind"),job.get("run_id")) for job in jobs})!=22:
        raise ValueError("Duplicate post-study completion entries")
    def check(relative, expected_hash):
        path=(root/relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or digest(path)!=expected_hash:
            raise ValueError("Missing or changed completion evidence: "+str(relative))
    for run in runs:
        if run.get("status")!="VERIFIED_VALIDATION":
            raise ValueError("Unverified core cell")
        check(Path(run["path"])/"best.pt",run["checkpoint_sha256"])
    for job in jobs:
        if job.get("status")!="VERIFIED" or not job.get("output_sha256"):
            raise ValueError("Unverified post-study job")
        for path, expected_hash in job["output_sha256"].items():
            check(path,expected_hash)
    if not core.get("source_snapshot_sha256"):
        raise ValueError("Missing immutable training source record")
    for path, expected_hash in core["source_snapshot_sha256"].items():
        check(path,expected_hash)
    check("config.yaml",core["config_sha256"])
    check("data/splits/brisc_grouped_v3_e02_masks.csv",core["manifest_sha256"])
    required=("docs/expanded_core_results.md","docs/submission/expanded_manuscript_appendix.md",
              "data/extensions/core_validation_runs.csv","data/extensions/core_factorial_effects.json")
    for relative in required:
        if not (root/relative).is_file():
            raise ValueError("Missing generated report: "+relative)
    return {path:digest(root/path) for path in required}


def main():
    output=ROOT/"data/extensions"
    core=json.loads((output/"queue_status.json").read_text())
    post=json.loads((output/"poststudy_status.json").read_text())
    evidence_hashes=verify_completion_inputs(ROOT,core,post)
    readme=ROOT/"README.md"
    text=readme.read_text(encoding="utf-8")
    replacement="The broader extension is tracked in the [completion record](docs/extension_completion.md). All 72 core validation runs and 22 post-study diagnostic jobs are technically verified. The educational information module is implemented. Clinical adjudication, verified patient independence, author declarations, and venue-specific submission remain unresolved. These post-study experiments are exploratory."
    text,count=re.subn(r"^The broader extension is tracked.*$",replacement,text,count=1,flags=re.M)
    if count!=1:
        raise ValueError("README status marker changed; preserve manual edits")
    readme.write_text(text,encoding="utf-8")
    plan=ROOT/"docs/implementation_plan.md"
    text=plan.read_text(encoding="utf-8")
    for key,label,evidence in (
        ("X01","Run remaining 72-cell core matrix","All 72 validation cells verified; see `docs/expanded_core_results.md`."),
        ("X02","External image-level testing","All nine frozen models evaluated after conservative cross-source screening; patient independence unverified."),
        ("X04","Circuit sensitivity","Three M8 checkpoints evaluated for finite shots and parameter perturbations; architecture gradient grid is initialization-only.")):
        text,count=re.subn(r"^\| "+key+r" \|.*$",f"| {key} | {label} | Done for recorded technical scope | Frozen inputs | {evidence} |",text,count=1,flags=re.M)
        if count!=1:
            raise ValueError("Tracker marker changed: "+key)
    plan.write_text(text,encoding="utf-8")
    completion=ROOT/"docs/extension_completion.md"
    text=completion.read_text(encoding="utf-8")
    text=re.sub(r"^\| Additional backbone and ablation training \|.*$",
        "| Additional backbone and ablation training | All 72 core validation cells technically verified; see `docs/expanded_core_results.md` | Exploratory image-level results; author review and clinical confirmation remain separate |",
        text,count=1,flags=re.M)
    completion.write_text(text,encoding="utf-8")
    supplement=ROOT/"docs/submission/SUPPLEMENT.md"
    text=supplement.read_text(encoding="utf-8")
    text=text.replace("The 72-cell core extension remains running. Its eventual validation-selected factorial results belong in a separate exploratory report.",
        "The 72-cell core extension is technically verified. Its validation-selected factorial results are in the [separate exploratory report](../expanded_core_results.md).")
    supplement.write_text(text,encoding="utf-8")
    write_json(output/"technical_completion.json",{
        "technical_batches_complete":True,"core_validation_cells":72,"poststudy_jobs":22,
        "patient_independence_verified":False,"clinical_adjudication_performed":False,
        "author_declarations_confirmed":False,"venue_selected":False,"paper_submitted":False,
        "generated_report_sha256":evidence_hashes,
        "evidence":"docs/expanded_core_results.md; docs/poststudy_results.md; recorded queue hashes"})


if __name__=="__main__":
    main()
