"""Build the minimum-study manuscript and figures from verified test exports."""

import csv
import importlib.util
import json
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ])


def main():
    root = Path("data/e03")
    report = json.loads((root / "test_comparison.json").read_text())
    if report["status"] != "ALL_33_TEST_EVALUATIONS_VERIFIED":
        raise ValueError("Measured report requires the full verified evaluation matrix")
    queue = json.loads(Path("data/e02/queue_status.json").read_text())
    development = json.loads(Path("data/e02/validation_comparison.json").read_text())
    selection = json.loads(Path("data/manifests/test_selection_record.json").read_text())
    spec = importlib.util.spec_from_file_location(
        "results", "TFBI_HQML_Results_07/results/build_results.py"
    )
    results = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(results)
    if results.sha(Path("data/manifests/test_selection_record.json")) != report["authorization_sha256"]:
        raise ValueError("Test selection differs from the evaluated selection")
    with Path("data/splits/brisc_grouped_v3_e02_masks.csv").open(newline="") as handle:
        manifest = list(csv.DictReader(handle))
    clean = [row for row in report["evaluations"] if row["stress"] == "clean"]
    if len(clean) != 9:
        raise ValueError("Nine clean test runs are required")
    metrics = {}
    for row in report["evaluations"]:
        directory = root / "evaluations" / row["run_id"] / row["stress"]
        if results.sha(directory / "predictions.csv") != row["predictions_sha256"]:
            raise ValueError("Prediction file changed after verification")
        prediction_rows, truth, probabilities = results.load_prediction_table(
            directory / "predictions.csv"
        )
        results.validate_rows_against_manifest(prediction_rows, manifest, "test")
        calculated = results.probabilities_metrics(truth, probabilities)
        results.evidence_equal(calculated, json.loads((directory / "metrics.json").read_text()))
        if not np.isclose(calculated["macro_f1"], row["macro_f1"], atol=1e-12, rtol=0):
            raise ValueError("Comparison score differs from predictions")
        if row["stress"] == "clean":
            metrics[row["run_id"]] = calculated
    arms = ("M7", "M8", "M8-aug-ce-only")
    names = ("M7 classical", "M8 quantum", "M8 augmentation-only")
    seeds = (17, 29, 53)
    by_arm = {arm: [row for row in clean if row["variant"] == arm] for arm in arms}
    fig, ax = plt.subplots(figsize=(8, 5))
    for position, (arm, label) in enumerate(zip(arms, names)):
        values = [row["macro_f1"] for row in by_arm[arm]]
        ax.errorbar(position, mean(values), yerr=stdev(values), fmt="o",
                    capsize=5, markersize=8, color=("#287891", "#cd7046", "#725b99")[position],
                    label="Mean ± sample SD" if position == 0 else None)
        for seed_index, row in enumerate(by_arm[arm]):
            ax.scatter(position + (seed_index - 1) * 0.12, row["macro_f1"],
                       s=30, color="#444444", marker=("o", "^", "s")[seed_index],
                       label=f"Seed {row['seed']}" if position == 0 else None)
    ax.set(xticks=range(3), xticklabels=names, ylabel="Internal-test macro-F1",
           ylim=(0, 1), xlim=(-0.5, 2.7),
           title="ResNet-50 · 383 locked-test images\nMean and sample SD across three training seeds")
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(root / "figures" / "test_macro_f1_by_arm.png", dpi=220)
    plt.close(fig)
    robustness = report["robustness"]
    fig, ax = plt.subplots(figsize=(9, 6))
    for index, row in enumerate(robustness):
        point = row["control_drop_minus_m8_drop"]
        low, high = row["paired_ci95"]
        ax.plot((low, high), (index, index), color="#287891")
        ax.scatter(point, index, color="#287891", s=30)
    ax.axvline(0, color="#555555", linestyle="--")
    ax.set(yticks=range(len(robustness)),
           yticklabels=[f"{r['stress']} · seed {r['seed']}" for r in robustness],
           xlabel="Control drop minus M8 drop in macro-F1",
           title="Internal-test robustness\nPaired 95% group-bootstrap intervals, unadjusted")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(root / "figures" / "robustness_comparison.png", dpi=220)
    plt.close(fig)
    split_counts = Counter(row["final_split"] for row in manifest)
    test_counts = Counter(row["class_label"] for row in manifest if row["final_split"] == "test")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].bar(("Train", "Validation", "Locked test"),
                [split_counts[s] for s in ("train", "validation", "test")],
                color=("#287891", "#cd7046", "#725b99"))
    for index, split in enumerate(("train", "validation", "test")):
        axes[0].text(index, split_counts[split], str(split_counts[split]),
                     ha="center", va="bottom")
    axes[0].set(ylabel="Images", ylim=(0, max(split_counts.values()) * 1.15),
                title="Frozen classification cohort")
    mask_counts = Counter(row["class_label"] for row in manifest
                          if row["final_split"] == "train"
                          and row["mask_supervision_eligible"].lower() == "true")
    axes[1].bar(("Glioma", "Meningioma", "Pituitary"),
                [mask_counts[c] for c in ("glioma", "meningioma", "pituitary")],
                color="#287891")
    axes[1].set(ylabel="Training images with approved masks",
                title="Technical mask eligibility")
    fig.suptitle("Audited BRISC study cohort · patient independence unverified")
    fig.tight_layout()
    fig.savefig(root / "figures" / "study_cohort.png", dpi=220)
    plt.close(fig)
    mean_delta = report["primary_mean_delta"]
    primary = report["primary_per_seed"]
    hours = sum(json.loads((Path(r["path"]) / "history.json").read_text())[
        "total_train_time_seconds"] for r in queue["runs"]) / 3600
    selection_note = (
        "Before test access, the study scope was fixed to the protocol's minimum first "
        "study. Expansion to 72 runs was deferred given CPU runtime, repeated interruptions, "
        "unverified patient identities, and negative M8-minus-M7 validation differences at "
        "all three seeds."
    )
    text = [
        "# Matched Classical and Simulated Quantum Heads for Tumor-Focused Brain MRI Classification",
        "",
        "## Abstract",
        "",
        "We evaluated the minimum TFBI-HQML study using one ResNet-50 backbone, a matched "
        "classical head (M7), a four-qubit simulated quantum head (M8), and an M8 augmentation-only "
        "control. Three training seeds were retained for every arm. The amended BRISC cohort "
        f"contained {split_counts['train']} training, {split_counts['validation']} validation, and "
        f"{split_counts['test']} locked-test images. Training used 1,057 technically approved "
        "same-scan mask links, with patient independence unverified. All nine validation "
        "checkpoints were frozen before test access. The mean paired internal-test macro-F1 "
        f"difference, M8 minus M7, was {mean_delta:+.4f}, with sample SD "
        f"{report['primary_delta_sample_sd']:.4f} across three seeds. Four prespecified "
        "mask-free photometric stressors were applied to M8 and its control. The results describe "
        "this public-image cohort and analytic simulator. They do not establish clinical validity.",
        "",
        "## 1. Study question and scope",
        "",
        "The primary question was whether a four-qubit representation improved macro-F1 over "
        "a parameter-matched classical representation under the same attention, mask, protected-view, "
        "and optimization procedures. The secondary comparison removed both consistency terms "
        "from M8 while retaining mask loss and perturbed-view cross-entropy.",
        "",
        selection_note,
        "",
        "The original wider proposal remains documented in the proposal and methodology files. "
        "This report covers the completed minimum study. Individual mask, prediction-consistency, "
        "and feature-consistency effects cannot be isolated by these three arms.",
        "",
        "## 2. Data and development decisions",
        "",
        "The local audit acquired the official BRISC release [1] and screened classification and "
        "segmentation records jointly. A conservative classification cohort was frozen first. "
        "After the M1 pilot missed all 14 pituitary validation cases, a recorded training-only "
        "amendment added 260 pituitary representatives from publisher-training groups. Validation "
        "and test membership were preserved. The five-epoch M1 rerun improved validation macro-F1 "
        "from 0.6121 to 0.8160. This development decision preceded the nine-run study.",
        "",
        "The final v3 manifest admitted 1,057 technically approved tumor masks for training, "
        "comprising 588 glioma, 151 meningioma, and 318 pituitary records. Five disputed "
        "meningioma annotations were withheld. At base geometry, 630 masks survived the 7 by 7 "
        "attention grid. Per-epoch supervision availability was logged. The manifest contains "
        "741 no-tumor training images. Technical delegated review did not establish clinical "
        "mask accuracy or patient-level identity.",
        "",
        table(("Partition", "Images"), split_counts.items()),
        "",
        table(("Internal-test reference class", "Images"), sorted(test_counts.items())),
        "",
        "![Study cohort and mask coverage](../data/e03/figures/study_cohort.png)",
        "",
        "## 3. Implemented methods",
        "",
        "Images were converted to grayscale, resized with preserved aspect ratio and zero padding "
        "to 224 by 224, repeated across RGB channels, and normalized with ImageNet statistics. "
        "Training included rotations up to 5 degrees, translations up to 3%, brightness or "
        "contrast changes up to 10%, and Gaussian noise up to standard deviation 0.01. "
        "Masks followed image geometry with nearest-neighbor interpolation.",
        "",
        "ResNet-50 [2] used TorchVision IMAGENET1K_V2 pretrained weights. Its 2048-channel "
        "feature map fed a learned 1 by 1 spatial attention gate. Global average features, "
        "normalized attention-weighted features, and mean attention were concatenated into "
        "4097 dimensions, projected to four angles with pi times tanh, and classified into "
        "four dataset labels. M7 used a 24-parameter nonlinear representation. M8 used "
        "four RY-encoded qubits, two layers of Rot gates with a CNOT ring, and four Pauli-Z "
        "expectations. Both representations fed a four-output linear classifier.",
        "",
        "PennyLane [3] simulated analytic expectations with default.qubit and backpropagation. "
        "All real study runs used CPU execution. The circuit contains 24 trainable rotation "
        "parameters and eight CNOT gates. The final phase rotations can have zero gradients "
        "under the measurement pattern, as checked during implementation.",
        "",
        "The classification objective used original-image cross-entropy plus perturbed-view "
        "cross-entropy weighted by 0.5 for eligible records. Mask supervision combined binary "
        "cross-entropy and soft Dice with weight 0.5. M7 and M8 added JS prediction divergence "
        "plus feature MSE weighted internally by 0.1, with overall consistency weight 0.2. "
        "Protected views preserved the mask dilated by 12 pixels and tapered the outer boundary. "
        "Missing or vanished masks were gated by the logged eligibility rules.",
        "",
        "AdamW used head learning rate 0.001, terminal-backbone learning rate 0.00001, and "
        "weight decay 0.0001. Microbatches of four accumulated over four steps. The first five "
        "epochs froze the encoder. Subsequent epochs trained its terminal stage. Maximum "
        "duration was 50 epochs with patience seven on validation macro-F1. Seeds were "
        "17, 29, and 53. Recovery retained optimizer, scheduler, history, and random-generator "
        "states. CPU memory failures motivated zero data-loader workers for later runs. "
        "A regression check confirmed sample order, augmentation, and RNG equivalence for "
        "two versus zero workers.",
        "",
        "## 4. Frozen evaluation and analysis",
        "",
        "All nine selected checkpoints, the configuration, manifest, and stress review were "
        "bound by hashes before locked-test access. The record identifies automated technical "
        "review delegated by the user and records that human review was not performed. "
        "No seed or arm was removed based on its score.",
        "Probabilities were used without post-hoc temperature scaling. Brier score and "
        "15-bin ECE describe these raw probabilities. Risk–coverage curves sort by "
        "maximum probability. A deployment abstention threshold was not fitted.",
        "",
        "The primary endpoint was clean macro-F1 for M8 minus M7 at each seed. Paired 95% "
        "percentile intervals used 2,000 resamples of the recorded leakage groups with seed "
        "20261105. The mean and sample SD of the three paired seed differences were reported. "
        "Group bootstrap intervals are conditional on the audited grouping and do not establish "
        "patient independence.",
        "",
        "Four stressors were frozen after inspecting eight training images and available mask "
        "contours. Contrast factors were 0.95 and 1.05, and noise standard deviations were "
        "0.005 and 0.01 on the [0,1] grayscale scale. Transformations preserved geometry and "
        "padding, used the same noise field across RGB channels, and clipped to [0,1]. "
        "Sample IDs and stress IDs deterministically seeded the noise. Test masks were not "
        "loaded. Clipping fractions are reported per export. The training sample clipped "
        "16.7% of content pixels for contrast 1.05, including dark background.",
        "",
        "Secondary robustness compared the control's clean-to-stressed drop minus M8's drop "
        "using paired resampling across all four conditions. Positive values favor M8. "
        "The twelve individual intervals are descriptive and unadjusted for multiplicity.",
        "This prospective scope amendment departs from the configuration's suggested "
        "multiplicity adjustment. Secondary interval exclusions of zero are exploratory.",
        "",
        "## 5. Results",
        "",
        "### 5.1 Development validation",
        "",
        table(("Seed", "M7 macro-F1", "M8 macro-F1", "Control macro-F1"), [
            (r["seed"], f"{r['M7']:.4f}", f"{r['M8']:.4f}", f"{r['M8_aug_ce_only']:.4f}")
            for r in development["per_seed_macro_f1"]
        ]),
        "",
        "### 5.2 Locked internal test",
        "",
        table(("Run", "Best epoch", "Macro-F1", "Accuracy", "Brier", "ECE"), [
            (r["run_id"], next(q["best_epoch"] for q in queue["runs"] if q["run_id"] == r["run_id"]),
             f"{metrics[r['run_id']]['macro_f1']:.4f}", f"{metrics[r['run_id']]['accuracy']:.4f}",
             f"{metrics[r['run_id']]['brier']:.4f}", f"{metrics[r['run_id']]['ece_15_bins']:.4f}")
            for r in clean
        ]),
        "",
        table(("Seed", "M8 minus M7", "Paired 95% interval"), [
            (r["seed"], f"{r['M8_minus_M7']:+.4f}",
             f"[{r['paired_ci95'][0]:+.4f}, {r['paired_ci95'][1]:+.4f}]") for r in primary
        ]),
        "",
        f"The mean paired difference was {mean_delta:+.4f}, with sample SD "
        f"{report['primary_delta_sample_sd']:.4f}.",
        "",
        "![Internal-test macro-F1](../data/e03/figures/test_macro_f1_by_arm.png)",
        "",
        table(("Run", "Glioma recall", "Meningioma recall", "Pituitary recall", "No-tumor recall"), [
            (r["run_id"], *(f"{metrics[r['run_id']]['classes'][c]['recall']:.4f}"
                           for c in ("glioma", "meningioma", "pituitary", "no_tumor")))
            for r in clean
        ]),
        "",
        "Confusion matrices, reliability diagrams, and risk–coverage curves for all nine "
        "clean test runs are in [the figure directory](../data/e03/figures/).",
        "",
        "### 5.3 Photometric robustness",
        "",
        table(("Seed", "Stress", "M8 clean", "M8 stressed", "Control clean", "Control stressed",
               "Difference in drops", "Paired 95% interval"), [
            (r["seed"], r["stress"], f"{r['m8_clean_macro_f1']:.4f}",
             f"{r['m8_stressed_macro_f1']:.4f}", f"{r['control_clean_macro_f1']:.4f}",
             f"{r['control_stressed_macro_f1']:.4f}", f"{r['control_drop_minus_m8_drop']:+.4f}",
             f"[{r['paired_ci95'][0]:+.4f}, {r['paired_ci95'][1]:+.4f}]")
            for r in robustness
        ]),
        "",
        "![Robustness comparison](../data/e03/figures/robustness_comparison.png)",
        "",
        "### 5.4 Computational cost",
        "",
        f"The nine accepted training histories record {hours:.2f} total hours. This sum includes "
        "accepted epoch history and timing retained by recovery checkpoints. It excludes "
        "lost partial epochs and the archived first M7 attempt, so it understates overall "
        "machine use. The host used an Intel Core i5-1135G7 CPU, four cores and eight logical "
        "processors. PyTorch 2.10.0 CPU, TorchVision 0.25.0 CPU, and PennyLane 0.45.1 were used.",
        "",
        table(("Arm", "Total model parameters", "Mean clean evaluation seconds"), [
            (label, by_arm[arm][0]["model_parameter_count"],
             f"{mean(row['evaluation_wall_time_seconds'] for row in by_arm[arm]):.2f}")
            for arm, label in zip(arms, names)
        ]),
        "",
        "Evaluation wall time includes image loading, preprocessing, hash checks, and metric "
        "calculation in the timed validation loop. Checkpoint loading and model initialization "
        "precede that timer. It is a CPU workflow measurement. Hardware quantum execution and "
        "quantum speedup were not measured. Peak process memory was not captured reliably.",
        "",
        "## 6. Interpretation and limitations",
        "",
        "The primary mean difference is " + ("positive" if mean_delta > 0 else "negative")
        + " for M8 relative to M7 on this locked cohort. Its magnitude and per-seed intervals "
        "should guide interpretation. The three-seed variation and shared test cohort limit "
        "inference. Secondary robustness intervals describe the selected stress battery, "
        "and consistent advantages across conditions should not be assumed from an isolated "
        "positive interval.",
        "",
        "Patient identifiers were unavailable for establishing independence. Recorded image "
        "groups can miss multiple slices from one patient. The four-class dataset labels and "
        "JPEG images do not establish tumor grade, pathology, molecular subtype, or clinical "
        "diagnosis. Pituitary and meningioma held-out samples are comparatively small. "
        "Publisher-linked masks and the sampled stress review have automated technical "
        "approval without clinical expert adjudication.",
        "",
        "The test study covers one backbone, three arms, three seeds, and one internal "
        "collection. Other backbones, factorial ablations, an independent external cohort, "
        "held-out attention-mask quality, and a clinical-information retrieval module were "
        "not evaluated. The prospective scope decision was recorded before test access. "
        "The wider proposal remains future work.",
        "",
        "## 7. Conclusion",
        "",
        f"The completed nine-run minimum study measured an average M8-minus-M7 internal-test "
        f"macro-F1 difference of {mean_delta:+.4f}. The paired seed results and four-condition "
        "robustness battery provide evidence for this specific simulated-head comparison. "
        "Unverified patient independence, limited held-out class counts, and a single "
        "backbone constrain generalization.",
        "",
        "## Reproducibility and submission status",
        "",
        "The [test-selection record](../data/manifests/test_selection_record.json), "
        "[evaluation report](../data/e03/test_comparison.json), "
        "[scope decision](../data/e03/study_scope.md), and per-run exports identify all "
        "data and checkpoint hashes. Reproduce reports with "
        "`python data/e02/build_study_report.py`. The code and results are research artifacts.",
        "",
        "This measured manuscript requires the authors' scientific review, confirmed "
        "authorship and affiliations, funding and conflict declarations, institutional "
        "requirements where applicable, conference selection, and conversion to that "
        "conference's template before submission. Those declarations cannot be inferred "
        "from experiment files. Code and drafting used AI assistance and require the "
        "venue's applicable disclosure.",
        "",
        "## References",
        "",
        "[1] A. Fateh et al., “BRISC: Annotated Dataset for Brain Tumor Segmentation and "
        "Classification,” Scientific Data, vol. 13, art. 361, 2026. "
        "[Dataset publication](https://doi.org/10.1038/s41597-026-06753-y).",
        "",
        "[2] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image "
        "Recognition,” CVPR, 2016, pp. 770–778. "
        "[Author manuscript](https://arxiv.org/abs/1512.03385).",
        "",
        "[3] V. Bergholm et al., “PennyLane: Automatic differentiation of hybrid "
        "quantum-classical computations,” arXiv:1811.04968. "
        "[Author manuscript](https://arxiv.org/abs/1811.04968).",
    ]
    manuscript = Path("docs/06_Final_IEEE_Conference_Research_Paper.md")
    archive = Path("docs/archive/06_Proposed_Manuscript_Pre_Results.md")
    if manuscript.exists() and not archive.exists():
        archive.parent.mkdir(exist_ok=True)
        shutil.copy2(manuscript, archive)
    manuscript.write_text(
        "\n".join(text) + "\n", encoding="utf-8"
    )
    shutil.make_archive(str(root / "study_figures"), "zip", root / "figures")
    print("Measured manuscript and study figures exported.")


if __name__ == "__main__":
    main()
