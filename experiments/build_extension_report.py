"""Summarize only completed, hash-verified exploratory extension outputs."""

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tfbi_hqml.research_io import digest, read_csv, write_json


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"data/extensions"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args()
    state=json.loads((OUT/"poststudy_status.json").read_text())
    if state["status"]!="ALL_22_POSTSTUDY_JOBS_VERIFIED" and not args.allow_partial:
        raise ValueError("Finish the post-study jobs, or explicitly request a partial progress report")
    done=[j for j in state["jobs"] if j["status"]=="VERIFIED"]
    for job in done:
        for path,expected in job["output_sha256"].items():
            if digest(ROOT/path)!=expected:
                raise ValueError("Verified extension output changed")
    figures=OUT/"figures"
    figures.mkdir(exist_ok=True)
    text=["# Post-study extension results", "", "All analyses below are exploratory and distinct from the frozen minimum study.",
          f'Completed jobs: {len(done)}/22. Runner status: `{state["status"]}`.', "",
          "Patient independence and clinical annotation accuracy remain unverified.", ""]
    attention=[]
    external=[]
    circuits=[]
    spec=importlib.util.spec_from_file_location("extension_figures",ROOT/"TFBI_HQML_Results_07/results/build_results.py")
    results=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(results)
    external_predictions={}
    for job in done:
        if job["kind"]=="attention":
            summary=json.loads((OUT/"attention"/job["run_id"]/"summary.json").read_text())
            attention.append(summary)
        elif job["kind"]=="external":
            metrics=json.loads((OUT/"external"/job["run_id"]/"metrics.json").read_text())
            predictions=read_csv(OUT/"external"/job["run_id"]/"predictions.csv")
            predictions.sort(key=lambda row:row["sample_id"])
            if len({r["sample_id"] for r in predictions})!=len(predictions):
                raise ValueError("Duplicate external prediction ID")
            truth=np.array([int(r["y_true"]) for r in predictions])
            probabilities=np.array([[float(r["p_"+label]) for label in ("glioma","meningioma","pituitary","no_tumor")] for r in predictions])
            calculated=results.probabilities_metrics(truth,probabilities)
            results.evidence_equal(calculated,metrics)
            results.save_figures(figures,job["run_id"],"external publisher test",calculated,truth,probabilities)
            external_predictions[job["run_id"]]=(predictions,truth,probabilities.argmax(1))
            external.append({"run_id":job["run_id"],**metrics})
        elif job["kind"]=="circuit":
            for row in read_csv(OUT/"circuit"/job["run_id"]/"sensitivity.csv"):
                circuits.append({"run_id":job["run_id"],**row})
    if attention:
        text += ["## Held-out validation attention", "", "Threshold 0.5; 199 technically screened publisher masks, two withheld. Deletion replaces 20% of content with mean grayscale. The intervention is artificial and does not establish causal explanation fidelity.", "",
                 "| Run | Dice | Pointing hit | Mask attention mass | Top-minus-bottom deletion drop |", "|---|---|---|---|---|"]
        for row in attention:
            m=row["means"]
            text.append(f'| {row["run_id"]} | {m["dice_at_0_5"]:.4f} | {m["pointing_hit"]:.4f} | {m["attention_mass_in_mask"]:.4f} | {m["top_minus_bottom_drop"]:+.4f} |')
        fig,ax=plt.subplots(figsize=(10,5))
        ax.barh([r["run_id"] for r in attention],[r["means"]["dice_at_0_5"] for r in attention])
        ax.set(xlabel="Mean Dice at gate threshold 0.5",xlim=(0,1),title="Exploratory validation attention overlap")
        fig.tight_layout(); fig.savefig(figures/"attention_overlap.png",dpi=180); plt.close(fig)
        text += ["", "![Attention overlap](../data/extensions/figures/attention_overlap.png)", ""]
        if (figures/"attention_examples.png").exists():
            text += ["![Prespecified validation examples](../data/extensions/figures/attention_examples.png)", ""]
    if circuits:
        text += ["## Fixed-checkpoint circuit sensitivity", "", "Joint computational-basis samples simulate 128, 1,024, and 8,192 shots. Parameter perturbations use standard deviations 0.01, 0.05, and 0.1. No model is retrained for these diagnostics. Qubit/depth gradient outputs are initialization checks, not architecture-performance ablations.", "",
                 "| Run | Condition | Mean macro-F1 change |", "|---|---|---|"]
        for run_id in sorted({r["run_id"] for r in circuits}):
            for condition in sorted({r["condition"] for r in circuits}):
                values=[float(r["macro_f1_minus_analytic"]) for r in circuits if r["run_id"]==run_id and r["condition"]==condition]
                if values:
                    text.append(f'| {run_id} | {condition} | {np.mean(values):+.4f} |')
    if external:
        audit=json.loads((OUT/"external_audit/audit.json").read_text())
        text += ["", "## External publisher-test images", "", f'{audit["test_images_retained"]} images retained after conservative cross-source screening. Of {audit["external_images_screened"]} external images across all publisher splits, {audit["quarantined_images_all_splits"]} were conservatively quarantined as overlap candidates, duplicates, or label conflicts; candidate status does not prove duplication. No external training, threshold tuning, or model selection was performed. Publisher label equivalence and patient independence have not been clinically verified. The embedded README retains consent/attribution and license placeholders; hosting metadata lists CC BY 4.0. See the acquisition review JSON for provenance limits.', "",
                 "| Run | N | Accuracy | Macro-F1 |", "|---|---|---|---|"]
        for row in external:
            text.append(f'| {row["run_id"]} | {row["n"]} | {row["accuracy"]:.4f} | {row["macro_f1"]:.4f} |')
        fig,ax=plt.subplots(figsize=(10,5))
        ax.barh([r["run_id"] for r in external],[r["macro_f1"] for r in external])
        ax.set(xlabel="External image-level macro-F1",xlim=(0,1),title="Post-study BDNeuro-MRI v9 publisher-test evaluation")
        fig.tight_layout(); fig.savefig(figures/"external_macro_f1.png",dpi=180); plt.close(fig)
        text += ["", "![External performance](../data/extensions/figures/external_macro_f1.png)", ""]
        if len(external)==9:
            paired=[]
            def f1(truth,predicted):
                cm=np.bincount(truth*4+predicted,minlength=16).reshape(4,4)
                denominator=cm.sum(0)+cm.sum(1)
                return np.divide(2*cm.diagonal(),denominator,out=np.zeros(4),where=denominator!=0).mean()
            for seed in (17,29,53):
                a,truth,classical=external_predictions[f"resnet50_M7_seed{seed}"]
                b,other_truth,quantum=external_predictions[f"resnet50_M8_seed{seed}"]
                if [r["sample_id"] for r in a]!=[r["sample_id"] for r in b] or not np.array_equal(truth,other_truth):
                    raise ValueError("External paired samples differ")
                rng=np.random.default_rng(20261120)
                effects=[]
                for _ in range(2000):
                    indices=rng.integers(len(truth),size=len(truth))
                    effects.append(f1(truth[indices],quantum[indices])-f1(truth[indices],classical[indices]))
                low,high=np.quantile(effects,[.025,.975])
                paired.append({"seed":seed,"M8_minus_M7":float(f1(truth,quantum)-f1(truth,classical)),
                               "paired_image_bootstrap_ci95":[float(low),float(high)]})
            write_json(OUT/"external_paired_comparison.json",{"per_seed":paired,"bootstrap_replicates":2000,
                "bootstrap_seed":20261120,"scope":"Post-study descriptive paired image-level bootstrap. Patient-level correlation is unaccounted for; intervals are not clinical or patient-level confirmation."})
            text += ["### Paired external image-level comparison","","| Seed | M8 minus M7 | Descriptive 95% interval |","|---|---|---|"]
            for row in paired:
                low,high=row["paired_image_bootstrap_ci95"]
                text.append(f'| {row["seed"]} | {row["M8_minus_M7"]:+.4f} | [{low:+.4f}, {high:+.4f}] |')
            text += ["","Intervals use 2,000 paired image resamples with seed 20261120. Patient correlation is unaccounted for; these are descriptive image-level intervals, with no multiplicity correction or clinical confirmation."]
    text += ["", "## Remaining evidence", "", "The 72-cell training queue is tracked separately. A complete post-study diagnostic batch does not mean all expanded training has finished. Clinical expert review, recoverable patient identities, and author/institutional declarations cannot be inferred from model files."]
    (ROOT/"docs/poststudy_results.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    write_json(OUT/"results_summary.json",{"poststudy_status":state["status"],"verified_jobs":len(done),
        "attention_models":len(attention),"circuit_models":len({r["run_id"] for r in circuits}),
        "external_models":len(external),"report_sha256":digest(ROOT/"docs/poststudy_results.md")})
    shutil.make_archive(str(OUT/"extension_figures"),"zip",figures)


if __name__=="__main__":
    main()
