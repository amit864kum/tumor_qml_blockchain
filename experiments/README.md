# Supporting Component 06 — Reproducible Experiment Tracking

**TFBI-HQML | protocol v1 | planned as of 2026-11-05**

> Current status (2026-11-20): the nine-run minimum study and 33 internal evaluations are complete. Six core M7/M8 runs and three separately tracked controls have real artifacts. The 72-cell registry also contains unexecuted plans. The [extension runner](run_extension.py) completes remaining core cells with validation-only selection; its results are exploratory after internal-test exposure. See the [current tracker](../docs/implementation_plan.md). The workflow below preserves the original tracker instructions and human approval semantics.

## 1. Purpose

This folder supports **Component 05** (`src/tfbi_hqml/`). It holds the plan, run provenance, progress registry, per-run training outputs, approval status, and an export of human-reviewed **validation** results. It does *not* unlock final test results or generate figures from unapproved runs.

Each result must be reproducible from an approved dataset manifest, a matching config, the training code, a particular backbone–variant–seed combination, and a saved checkpoint. The tracker refuses to silently accept test metrics or data partitions with known overlap.

## 2. Files

| File or directory | Contents / role |
| --- | --- |
| `experiment_plan.csv` | 72 **planned** model/seed combinations; configuration only. |
| `experiment_registry.csv` | 72 planned records with **empty metric cells**. Never fill with imagined metrics. |
| `manage_experiments.py` | `init --config config.yaml` (creates the 72-row plan and registry; refuses to run if either file already exists), `preflight`, `prepare`, `sync`, `approve`, and `summary` commands. |
| `runs/` | Empty initially. Each real run eventually stores checkpoints, validation metrics/predictions, history, and a run spec. |
| `templates/experiment_notes.md` | A paper-trail checklist for all important modeling and data decisions. |
| `templates/epoch_metrics_template.csv` | Empty schema for recording loss and validation metrics over epochs. |
| `templates/decision_log.csv` | Header-only log for deviations and protocol amendments. |
| `tests/test_experiment_tracker.py` | Synthetic, isolated software tests; not medical data. |
| `protocol_scope.json` | Primary comparisons, data policy, metrics, and restrictions. |

## 3. Prerequisites

Use the project layout below, placing these `experiments/` files alongside Source Code 05. Install the existing Source Code 05 package and its requirements in Python 3.11 or 3.12. The tracking utility uses PyYAML and PyTorch (to inspect checkpoint provenance). Never pass a blank template to the training script.

```text
TFBI-HQML/
├── config.yaml                         # Supporting file 02
├── requirements.txt                    # Supporting file 01
├── src/tfbi_hqml/                      # Supporting component 05
├── data/
│   ├── raw/brisc2025/                  # Actual downloaded BRISC (not supplied)
│   └── splits/brisc_grouped_v1.csv     # Approved real audit, not supplied
└── experiments/                        # THIS component
    ├── experiment_plan.csv
    ├── experiment_registry.csv
    ├── manage_experiments.py
    └── runs/                            # empty until approved experiments
```

## 4. First: audit BRISC and freeze a real split

Before recording any model results, complete Supporting Files 03/04 and confirm:

1. The original BRISC classification and segmentation records are documented and verified separately; masks are linked only with evidence of the **same scan**.
2. No confirmed duplicate/hash/recovered-patient group crosses train/validation/test.
3. Every manifest row is reviewed and `audit_review_status=APPROVED`; unreviewed candidates are quarantined.
4. Training, validation, and final test partitions are nonempty; original files exist and hashes match.
5. Unknown patient identity remains disclosed; an automated audit **does not** establish patient-level independence.
6. The test split is **locked**. Do not run model selection or tune thresholds using test images.

The `preflight` command checks manifest fields, approvals, groups, image paths, and optionally file hashes. It is a secondary guardrail; it **does not replace** the full human-reviewed duplicate audit or the Source Code 05 manifest validator.

## 5. Commands, step by step

Run from the workspace root. The tracker’s `summary` and `preflight` commands need PyYAML. Training requires the recovered [model package](../docs/SOURCE_CODE_README.md), and `sync` requires PyTorch. These examples use Bash continuations. In PowerShell, run each command on one line or use backticks.

```bash
# A. See the 72 planned runs; no data or model training required.
python experiments/manage_experiments.py summary

# B. Check a reviewed manifest and the actual image paths, with hashes.
python experiments/manage_experiments.py preflight \
    --manifest data/splits/brisc_grouped_v1.csv \
    --data-root data/raw/brisc2025 --verify-hashes

# C. Prepare a formal run. Prints a Bash-quoted training command.
python experiments/manage_experiments.py prepare \
    --run-id resnet50_M1_seed17 --config config.yaml \
    --manifest data/splits/brisc_grouped_v1.csv \
    --data-root data/raw/brisc2025 --verify-hashes

# D. After checking provenance, run the printed training command manually.
# The Source Code 05 trainer outputs:
# best.pt, history.json, best_validation_metrics.json,
# best_validation_predictions.csv

# E. Sync only the saved validation artifacts (still unreviewed).
python experiments/manage_experiments.py sync \
    --run-id resnet50_M1_seed17 --config config.yaml \
    --manifest data/splits/brisc_grouped_v1.csv

# F. After a HUMAN verifies that the run used genuine approved BRISC,
# ImageNet pretrained weights, the stated config, and validation-only data:
python experiments/manage_experiments.py approve \
    --run-id resnet50_M1_seed17 --reviewer "YOUR_REVIEWER_NAME" \
    --attest-real-approved-validation

# G. Export human-approved VALIDATION metrics only.
python experiments/manage_experiments.py summary \
    --export-approved experiments/approved_validation_summary.csv
```

The `prepare` command generates `experiments/runs/<id>/run_spec.json` with split and config SHA-256 hashes. The Source Code 05 trainer writes the best validation checkpoint and metrics. The `sync` command checks the recorded run identity, input hashes, checkpoint metadata, prediction sample IDs/labels/groups, and plausible metric ranges. **`sync` does not certify the images were clinical data or that pretrained weights were used**; those require a human review.

Keep synthetic runs, offline smoke tests, and the shortened five-epoch M1 pilot in separate directories outside the research registry. The formal M1 run uses the full configured schedule.

## 6. Experiment matrix and ordering

- Three fixed backbones: `resnet50`, `efficientnet_b0`, `mobilenet_v2`.
- Eight variants M1–M8 as defined in `config.yaml` (`ablation.eight_variants`, Supporting File 02) and Document 04 §11. Classifier heads, mask supervision, and background consistency are crossed factorially.
- Three seeds: 17, 29, 53.
- Total **72 configurations** (3 × 8 × 3); any tuning, conventional global-pooling baseline, or circuit-depth changes are *additional* predeclared experiments.
- Primary inference: **ResNet-50 M8 vs M7**, where the quantum model and a matched classical model receive the same mask and consistency supervision.
- Recommended sequence: software smoke tests → audited ResNet M1 pilot → audited ResNet M7/M8 → remaining ablations/backbones/seeds → independent-source testing if proven valid.

**Design caution:** The background-consistency implementation also applies supervised cross-entropy to the perturbed sample. Add a separate *augmentation-CE-only* control to distinguish representation regularization from the extra augmentation, as already noted in Source Code 05.

Use separate versioned run specifications and output directories for the conventional CNN, augmentation-CE-only control, and optional sensitivity runs. The tracker and collector accept the v1 core run IDs, so these controls require separately reviewed artifacts and analysis. For the augmentation-CE-only control, retain the matched arm’s mask-loss setting, protected views, and perturbed-view CE while setting the JS and feature-consistency contribution to zero.

## 7. How metrics must be reported

Primary metric: audited held-out **macro-F1**. Development and hyperparameter tuning use **validation** macro-F1, not the locked test. Also report accuracy, macro precision, macro recall, class-level scores, confusion matrices, calibration, paired uncertainty intervals, computing cost, and runtime. A 4-class multiclass Brier score can be as high as 2, not 1.

- The tracker registers **best validation** metrics only; these are explicitly *not* held-out test results.
- Once the model-selection protocol is frozen, evaluate the locked test through the separate `tfbi_hqml.evaluate` command, intentionally using `--unlock-final-test`. Write each preselected run to a separate `data/locked_test/<run_id>/` directory and import it with the signed selection record. See the [results guide](../TFBI_HQML_Results_07/README.md#f-locked-test-deliberately-separate-from-validation).
- For the primary contrast, report all three matched seeds and use the manifest’s leakage groups for each paired interval. Disclose residual patient overlap where source identity is incomplete.
- Do not claim quantum advantage or clinical treatment efficacy unless supported by actual measurements and suitable validation.

## 8. Status meanings

| Status | Meaning |
| --- | --- |
| `PLANNED` | Run enumerated; no dataset or model result exists. |
| `PREPARED` | Approved manifest passed checks and provenance spec was written; training may not have occurred. |
| `ARTIFACTS_PRESENT_UNREVIEWED` | Matching checkpoint + **validation** artifacts found, but not yet accepted as real-study results. |
| `APPROVED_REAL_VALIDATION` | Human attested provenance and experimental controls. Still **validation**, not locked test. |

A human approval step records the reviewer name, timestamp, and attestation. A program alone cannot certify clinical data provenance or scientific validity. Keep an immutable backup before editing a completed registry.

## 9. Required paper-quality logs beyond this tracker

For all accepted runs, preserve source Git commit, exact pip environment, CPU/GPU and CUDA details, pretrained-weight identity, optimization settings, mask coverage, skipped masks, class/group counts, training time, inference latency, parameter counts, and the config/manifest/checkpoint hashes. The existing trainer records *some but not all* of these; missing information must be captured in an experiment note or implemented as additional logging **before formal study runs**.

This package does not itself measure inference latency, quantum circuit operation counts, GPU memory, cross-source generalization, confidence intervals, Grad-CAM fidelity, or clinical-information accuracy. Those are scheduled separate evaluations—not completed findings.

## 10. No treatment prescriptions

This experiments package is for research classification only. The evidence-grounded treatment-information module must remain separate and non-prescriptive; no image class is sufficient to prescribe a drug.
