"""Summarize a fully verified 72-cell exploratory validation factorial study."""

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tfbi_hqml.research_io import digest, write_csv, write_json


ROOT=Path(__file__).resolve().parents[1]


def audit_validation_exports(state):
    """Recompute completed runs' scores from the frozen validation cohort."""
    manifest = ROOT / "data/splits/brisc_grouped_v3_e02_masks.csv"
    if digest(manifest) != state["manifest_sha256"]:
        raise ValueError("The validation manifest does not match the queue")
    module_spec = importlib.util.spec_from_file_location(
        "core_validation_results", ROOT / "TFBI_HQML_Results_07/results/build_results.py"
    )
    results = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(results)
    manifest_rows = results.validate_manifest(manifest)
    scores = {}
    for run in state["runs"]:
        if run["status"] != "VERIFIED_VALIDATION":
            continue
        directory = ROOT / run["path"]
        try:
            if digest(directory / "best.pt") != run["checkpoint_sha256"]:
                raise ValueError("Selected checkpoint changed")
            predictions, labels, probabilities = results.load_prediction_table(directory / "best_validation_predictions.csv")
            results.validate_rows_against_manifest(predictions, manifest_rows, "validation")
            calculated = results.probabilities_metrics(labels, probabilities)
            metrics = json.loads((directory / "best_validation_metrics.json").read_text(encoding="utf-8"))
            results.evidence_equal(calculated, metrics)
            score = calculated["macro_f1"]
            if not math.isclose(score, run["validation_macro_f1"], rel_tol=0, abs_tol=1e-12):
                raise ValueError("Recomputed macro-F1 differs from the queue")
            scores[run["run_id"]] = score
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"{run['run_id']}: {error}") from error
    return scores


def main(*, check_completed=False):
    output=ROOT/"data/extensions"
    state=json.loads((output/"queue_status.json").read_text())
    if check_completed:
        scores = audit_validation_exports(state)
        print(json.dumps({"validation_exports_verified": len(scores), "training_cells": len(state["runs"])}, indent=2))
        return
    if state["status"]!="ALL_72_VALIDATION_RUNS_VERIFIED" or len(state["runs"])!=72:
        raise ValueError("All 72 core runs must be verified before reporting the full factorial")
    scores = audit_validation_exports(state)
    values={}
    individual=[]
    for row in state["runs"]:
        if row["run_id"] not in scores:
            raise ValueError("Core run is missing verified validation evidence")
        key=(row["backbone"],row["variant"],row["seed"])
        if key in values:
            raise ValueError("Duplicate factorial cell")
        values[key]=scores[row["run_id"]]
        individual.append({k:row[k] for k in ("run_id","backbone","variant","seed","epochs","best_epoch","validation_macro_f1","checkpoint_sha256")})
        individual[-1]["validation_macro_f1"] = values[key]
    backbones=("resnet50","efficientnet_b0","mobilenet_v2")
    variants=tuple("M"+str(i) for i in range(1,9))
    seeds=(17,29,53)
    if set(values)!={(b,v,s) for b in backbones for v in variants for s in seeds}:
        raise ValueError("Missing factorial combinations")
    contrasts={"quantum_minus_classical":((2,1),(4,3),(6,5),(8,7)),
               "mask_on_minus_off":((3,1),(4,2),(7,5),(8,6)),
               "background_on_minus_off":((5,1),(6,2),(7,3),(8,4))}
    effects=[]
    for b in backbones:
        for name,pairs in contrasts.items():
            per_seed=[mean(values[b,"M"+str(a),s]-values[b,"M"+str(c),s] for a,c in pairs) for s in seeds]
            effects.append({"backbone":b,"contrast":name,"mean_validation_macro_f1_difference":mean(per_seed),
                            "sample_sd_across_seeds":stdev(per_seed)})
    write_csv(output/"core_validation_runs.csv",individual)
    write_json(output/"core_factorial_effects.json",{"scope":"Exploratory validation effects; validation selected the checkpoints. No new confirmatory internal-test claim.","effects":effects})
    matrix=np.array([[mean(values[b,v,s] for s in seeds) for v in variants] for b in backbones])
    fig,ax=plt.subplots(figsize=(9,3))
    image=ax.imshow(matrix,vmin=0,vmax=1,cmap="viridis")
    ax.set(xticks=range(8),xticklabels=variants,yticks=range(3),yticklabels=backbones,
           title="Exploratory validation macro-F1: mean of three seeds")
    for i in range(3):
        for j in range(8):
            ax.text(j,i,f"{matrix[i,j]:.3f}",ha="center",va="center",color="white" if matrix[i,j]<.6 else "black")
    fig.colorbar(image,ax=ax,label="Macro-F1");fig.tight_layout()
    (output/"figures").mkdir(exist_ok=True)
    fig.savefig(output/"figures/core_validation_matrix.png",dpi=180);plt.close(fig)
    lines=["# Expanded core validation study","","All 72 cells passed technical validation-artifact verification. These are exploratory, validation-selected results after internal-test exposure. No independent patient-level confirmation is asserted.","","| Backbone | Contrast | Mean difference | Seed SD |","|---|---|---|---|"]
    lines += [f'| {r["backbone"]} | {r["contrast"]} | {r["mean_validation_macro_f1_difference"]:+.4f} | {r["sample_sd_across_seeds"]:.4f} |' for r in effects]
    lines += ["","![Validation matrix](../data/extensions/figures/core_validation_matrix.png)","","Each factor contrast averages its four matched variant differences within seed, then summarizes the three seed averages. Factor interactions and validation-selection bias limit interpretation."]
    (ROOT/"docs/expanded_core_results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    appendix=["# Exploratory expanded-study manuscript appendix", "",
        "This appendix was generated only after all 72 validation cells were technically verified. The original frozen nine-run internal-test study remains separate. These additional results use validation-selected checkpoints after internal-test exposure; they are not a new confirmatory test study.", "",
        "## Backbone and variant results", "",
        "| Backbone | Variant | Mean validation macro-F1 | Sample SD across three seeds |", "|---|---|---|---|"]
    for backbone in backbones:
        for variant in variants:
            scores=[values[backbone,variant,seed] for seed in seeds]
            appendix.append(f"| {backbone} | {variant} | {mean(scores):.4f} | {stdev(scores):.4f} |")
    appendix += ["", "## Factor contrasts", ""] + lines[4:15]
    appendix += ["", "## Interpretation boundaries", "",
        "Each cell is selected on validation macro-F1. Factor contrasts are descriptive averages of matched differences; validation-selection bias, factor interactions, three-seed uncertainty, and unknown patient grouping limit inference. No automatic claim of quantum superiority or clinical validity follows from these results.", "",
        "See [full exploratory results](../expanded_core_results.md) and [post-study diagnostics](../poststudy_results.md). Author declarations, qualified clinical review, patient-level provenance, venue selection, and final submission approval remain separate requirements."]
    submission=ROOT/"docs/submission"
    submission.mkdir(parents=True,exist_ok=True)
    (submission/"expanded_manuscript_appendix.md").write_text("\n".join(appendix)+"\n",encoding="utf-8")
    subprocess.run([sys.executable,str(ROOT/"experiments/finalize_extension_docs.py")],check=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-completed", action="store_true", help="Audit finished cells without generating a final report")
    main(check_completed=parser.parse_args().check_completed)
