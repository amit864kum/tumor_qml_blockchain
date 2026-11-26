# Supporting Component 07 — Results & Statistics (TFBI-HQML)

**Current status (2026-11-20):** Real minimum-study results and figures are stored in `data/e02/` and `data/e03/`. This component's original approval-gated tables may remain empty until their separate import/review workflow is completed. Empty collector templates do not erase the measured study. The matched quantum comparison was negative; see the [measured manuscript](../docs/06_Final_IEEE_Conference_Research_Paper.md). The instructions below describe this component's import interface.

This package connects **Component 05 (`src/tfbi_hqml/`)** and **Component 06 (`experiments/`)** to measured result tables and publication figures. It does not run image classification or certify that a dataset is patient-independent.

## 1. Folder contents

```text
results/
├── build_results.py              # Measured-result verification + reporting CLI
├── RESULTS_STATUS.json           # Explicitly states NO REAL EXPERIMENTS
├── metrics/
│   ├── individual_runs.csv        # Blank; one row per approved real run/split
│   ├── classwise.csv              # Blank; class-wise performance
│   ├── validation_group_summary.csv  # Blank; generated only after runs
│   └── test_group_summary.csv     # Blank; generated only after locked test
├── predictions/                  # Saved measured per-image probabilities
├── confusion_matrices/           # Measured confusion matrices as CSV
├── figures/                      # Real plots produced from verified predictions
├── statistics/
│   └── paired_comparisons.csv     # Blank; M8−M7 bootstrap comparisons
├── review_logs/
│   └── review_decisions.csv       # Human review/approvals; blank
└── templates/
    └── test_selection_record.template.json  # Not a usable approval

tests/
└── test_results_pipeline.py      # ONLY synthetic unit tests, not medical data
```

## 2. Requirements and placement

The collector uses NumPy and scikit-learn, plus Matplotlib and PyTorch during import. The examples assume `results/` is beside `experiments/` in the assembled project. In this workspace, run from the root and use `python TFBI_HQML_Results_07/results/build_results.py …`. Both layouts use the results directory containing the script by default. Import results only after Component 06 run tracking reports `APPROVED_REAL_VALIDATION`, backed by a human provenance review.

**Do not use the earlier empty `03_dataset_audit.csv` or `04_data_splits.csv` templates as experimental data.** Complete the BRISC audit and split approval first. Mask-dependent runs also need verified same-scan masks.

## 3. Workflow

### A. Before actual experiments

```bash
python results/build_results.py status
```

Expected result: zero measured runs. Do not fabricate numbers for paper tables.

### B. Run and review a real validation experiment

Follow `experiments/manage_experiments.py prepare`, run the printed `python -m tfbi_hqml.train ...` command, then `sync` and **human approve** the run. The trained model must generate:

- `experiments/runs/resnet50_M7_seed17/run_spec.json`
- `experiments/runs/resnet50_M7_seed17/best.pt`
- `experiments/runs/resnet50_M7_seed17/best_validation_metrics.json`
- `experiments/runs/resnet50_M7_seed17/best_validation_predictions.csv`

### C. Import only human-approved real validation results

```bash
python results/build_results.py import \
  --run-id resnet50_M7_seed17 --split validation \
  --predictions experiments/runs/resnet50_M7_seed17/best_validation_predictions.csv \
  --metrics experiments/runs/resnet50_M7_seed17/best_validation_metrics.json \
  --run-spec experiments/runs/resnet50_M7_seed17/run_spec.json \
  --checkpoint experiments/runs/resnet50_M7_seed17/best.pt \
  --manifest data/splits/brisc_grouped_v1.csv \
  --registry experiments/experiment_registry.csv \
  --reviewer "Researcher Name"
```

The import checks that the manifest is nonempty and audited, there are no recorded duplicate or patient groups across partitions, the prediction IDs/labels/groups match **all** records in the intended split, probabilities are valid, and the calculated metrics match the supplied JSON. It matches checkpoint metadata to the run specification and manifest, and checks validation approval status and manifest hash in the registry. For validation imports, independently compare the checkpoint and metrics file hashes to the approved registry and preserve the exact reviewed predictions. It refuses to overwrite a result that has already been imported.

The tool produces `metrics/<split>/<run_id>.json`, `predictions/<split>/<run_id>.csv`, `confusion_matrices/<split>/<run_id>.csv`, and three figures under `figures/<split>/`. It appends observed values to `metrics/individual_runs.csv` and `metrics/classwise.csv`. The report JSON includes config and artifact hashes. Keep human review notes in `review_logs/review_decisions.csv`, which the collector does not populate.

**Import approval is an audit trail, not proof of medical relevance.** Verify the pretrained weights, original image origin, study code, and evaluation split independently.

Import serially and keep a copy of the results directory before each import batch. An interrupted import can leave some artifacts written, and a retry can be refused when the run JSON already exists. If interrupted, restore the pre-import copy to a separate results directory and rerun the failed import there. Pass `--results-root` before the subcommand and use a copy containing the CSV headers and output structure.

### D. Aggregate only measured runs (no placeholder scores)

```bash
python results/build_results.py summary --split validation
```

This averages across available seeds for each architecture × variant and marks rows `INCOMPLETE_DO_NOT_CLAIM_FINAL` until all three seeds are present. Review config hashes before aggregating since the summary checks manifest consistency only. Run summaries and standard deviations are *not* patient-level statistical confidence intervals.

### E. Compare M8 and M7 on identical images (same seed)

After both measured and reviewed runs exist:

```bash
python results/build_results.py compare \
  --quantum-run-id resnet50_M8_seed17 \
  --classical-run-id resnet50_M7_seed17 \
  --split validation --iterations 2000 --seed 20261105
```

Use `--iterations 2000` to match `config.yaml` (`evaluation.statistical_analysis.bootstrap_replicates_initial`); the tool default is 1000. Repeat once per seed (17, 29, 53). Compute the primary point estimate as the arithmetic mean of the three locked-test differences. Report the per-seed intervals separately.

Checks identity, backbone, seed, config hash, manifest hash, and exact sample/label/group alignment. Performs paired bootstrap resampling at the audited **leakage-group** level. It reports the M8-minus-M7 difference in macro-F1, with a percentile 95% interval. Patient independence is NOT certified without true subject IDs. This interval is conditional on dataset and evaluation protocol; avoid automatic claims of quantum advantage or clinical superiority.

### F. Locked test: deliberately separate from validation

Before test access, copy the selection template to a new approval record and include both ResNet-50 variants (M7/M8) for seeds 17, 29, and 53. Record any preselected secondary runs in the same plan. Once approved, evaluate each run with `--split test --unlock-final-test` into its own directory. For each import, use the matching run spec and checkpoint, replace both validation artifact paths with the actual test predictions and metrics, switch to `--split test`, and replace `--registry` with `--test-authorization PATH`. Run `compare --split test` once per primary seed after both corresponding imports. A valid authorization JSON must be filled, dated, signed, and saved **before** the locked test is evaluated; it must contain matching manifest/config hashes and the actual preselected run IDs. `test_selection_record.template.json` is intentionally unusable until reviewed and completed.

`results/build_results.py` verifies presence and contents of this authorization; it cannot independently verify when the researcher first viewed the test data. Preserve the signed approval timestamp and human review log.

Before evaluation, archive each approved checkpoint SHA-256, the config and manifest digests, and the frozen calibration, abstention, and analysis settings with the signed record. The current importer checks the selected run ID and config/manifest hashes. Verify checkpoint hashes against that archive during human review.

### G. Optional external validation

BDNeuro-MRI remains conditional on verified provenance and no image/source contamination. **This version of the collector supports the approved BRISC `validation` and `test` partitions only.** External experiments require a documented, versioned schema extension and separate audited source manifest; do not mislabel external metrics as BRISC test scores.

## 4. What the metrics mean

- **Primary metric:** 4-class macro-F1 on the final audited held-out test set.
- **Secondary classification:** accuracy, macro precision, macro recall, balanced accuracy, per-class precision/recall/F1/specificity, 4×4 confusion matrix and one-vs-rest macro ROC-AUC (where estimable).
- **Calibration:** multiclass Brier score (range 0 to 2) and 15-bin ECE (calibration approximation), plus a reliability diagram.
- **Selective prediction:** risk versus retained coverage, with any clinically relevant abstention threshold chosen on validation, not on the locked test.
- **Statistics:** paired, group-aware bootstrap intervals; if true patient IDs are unavailable, explicitly disclose risk of same-patient dependence.
- **Efficiency:** runtime, model parameter counts, inference latency, circuit resource estimates and memory usage must be captured separately. The collector does **not** invent or automatically measure these.
- **Robustness & explainability:** background perturbation performance and saliency-to-tumor-mask metrics require their own actual experiment files. Do not claim they were evaluated because a classification plot exists.
- **Treatment information:** clinical source traceability and abstention evaluation are a separate review process; nothing in this folder predicts or prescribes a drug.

The output does **not** compute multiple-comparison adjusted p-values, perform prospective clinical validation, or prove quantum speedup. The primary contrast uses three same-seed ResNet-50 M8/M7 pairs. Other backbones are secondary replications.

The collector scores the supplied probabilities and their argmax decisions. It does not fit a temperature, apply an abstention policy, or read logits. Preserve the validation-fitted temperature, threshold, and calibration analysis separately. Any imported calibrated probabilities need matching metrics and clear provenance.

## 5. Reproducibility and publication checklist

- [ ] BRISC files acquired, integrity checked, and provenance recorded.
- [ ] Original classification and segmentation images are paired **only** when same scan is verified.
- [ ] Patient/duplicate grouping is reviewed; unknown patient overlap is disclosed.
- [ ] Manifest has approved groups and recorded SHA-256; raw source files are immutable.
- [ ] Validation results come from frozen run specification and genuine saved checkpoint.
- [ ] Three seeds completed for each claimed configuration; deviations are documented.
- [ ] All preselected runs evaluated in one locked phase after model/threshold selection is frozen.
- [ ] Confusion matrices and classwise metrics are computed from real predictions.
- [ ] Paired differences and uncertainty intervals use the correct unit of analysis.
- [ ] Computational overhead and missing-data limitations are reported.
- [ ] No unmeasured performance values are written into Documents 05 or 06.

## 6. Unit test instruction

From inside `TFBI_HQML_Results_07/` (or with the full path `TFBI_HQML_Results_07/tests/test_results_pipeline.py` from the project root):

```bash
pytest -q tests/test_results_pipeline.py
```

Tests create tiny **synthetic** arrays only in temporary folders. Their results are never added to the research CSVs, and test images are not included in this ZIP.

## 7. Safety and academic integrity

This code is research support, not a clinical diagnostic device. Four-category MRI classification is insufficient for tumor grading, molecular diagnosis, drug selection, or individualized prescriptions. Do not describe planned experiments as completed or use figures from synthetic tests in a research paper.
