# Supporting Component 05 — TFBI-HQML source code

## Current implemented study

The [supplementary code guide](supplementary_code.md) documents the added baselines, architecture training, calibration, abstention, and isolated runner. All 99 regression tests passed, including five synthetic train/recovery/evaluation/calibration flows. Four CLIs were checked and an existing checkpoint reproduced all 381 validation predictions exactly. Full supplementary real-data experiments remain unperformed.

Post-study tools are `tfbi_hqml.attention_audit`, `tfbi_hqml.circuit_audit`, `tfbi_hqml.external`, and `tfbi_hqml.clinical_information`. The [extension completion record](extension_completion.md) documents their scope and execution. Diagnostics use validation masks and frozen models; the clinical module is an educational overview with abstention. Clinical adjudication and patient independence remain unverified.

The implemented backbones are ResNet-50, EfficientNet-B0, and MobileNetV2. Supported training variants are M1–M8 and the matched augmentation-only control. The completed real-data study used ResNet-50 M7, M8, and its control. See the [extension implementation](extension_implementation.md) for model support and the evidence boundary. The active cohort is `data/splits/brisc_grouped_v3_e02_masks.csv`, and the extracted data root is `data/raw/brisc2025/brisc2025`. The examples later in this file describe the original proposed workflow. Use the commands below for the current study.

```powershell
python -m pytest tests experiments/tests TFBI_HQML_Results_07/tests -q
python data/e02/run_queue.py --resume-queue --dataloader-workers 0
python data/e02/generate_validation_figures.py
```

Resume the queue only when its previous process has stopped. It verifies all nine runs and writes `data/e02/validation_comparison.json` after completion.

The authorized completion pass records its [scope decision](../data/e03/study_scope.md) and [training-only stress review](../data/e03/stress_review.json). After all nine runs are verified, the following runner freezes the selection record before test access, evaluates the clean and stressed conditions, and verifies provenance and all test predictions.

```powershell
python data/e02/run_locked_study.py
python data/e02/build_study_report.py
```

The locked runner resumes existing complete exports after verifying their hashes and selected identities. The report builder requires all 33 verified evaluation conditions. It generates the measured manuscript and study figures from those exports. The clinical-information module and real-data training of the additional backbones and ablations remain unperformed extensions.

## Original proposal and workflow examples

**Research-only prototype. Not a diagnostic device or medicine-prescribing system.**

> The workspace contains the BRISC loader and ResNet-50 M1, M7, M8, and M8 augmentation-only training paths. The locked evaluator and paired robustness analysis are also available. Use the [implementation plan](implementation_plan.md) to track availability and verification.

The expected source package implements the *planned* TFBI-HQML architecture and is intended to work with:

- Supporting 01 — `requirements.txt`
- Supporting 02 — `config.yaml`
- Supporting 03 — a completed, human-reviewed BRISC audit ledger
- Supporting 04 — its subsequently approved `04_data_splits.csv` manifest

The package contains **no BRISC MRI images, no model checkpoints, no research results, and no clinically reviewed treatment knowledge base**.

## Contents

```text
src/tfbi_hqml/
  settings.py          YAML config, seeds, environment, checksums
  data.py              approved manifest validation; image+mask data loading
  models.py            ResNet-50, EfficientNet-B0, MobileNetV2; attention; classical/VQC heads
  losses.py            cross-entropy; BCE+Dice; protected background JS+feature loss
  metrics.py           macro-F1, precision, recall, confusion matrix, calibration
  train.py             baseline and eight ablation model training CLI
  evaluate.py          locked evaluation, manifest checksum verification
  clinical_info.py     non-prescriptive information guardrails; no content provided

tests/test_pipeline.py
config.yaml            copy of earlier supporting file 02
requirements.txt       copy of earlier supporting file 01
pyproject.toml
```

## Install (Python 3.11–3.12 recommended)

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
```

For CUDA-equipped machines, use the matching PyTorch and TorchVision wheels from the official PyTorch instructions; inspect the pinned versions before installation.

**Quantum integration verification is pending.** Run the recovered package’s tests with PennyLane installed and record a successful forward/backward check.

## First: obtain an approved dataset manifest

Before training, run the BRISC audit with supporting file 03 and approve a partition using supporting file 04. The manifest must include the exact column names produced by `generate_04_data_splits.py`. All samples must have `audit_review_status=APPROVED`, and any tumor mask must be explicitly certified `VERIFIED_SAME_SCAN`.

**Never assign arbitrary IDs to the same patient's multiple slices or promote an unreviewed near-duplicate candidate to an independent test image.** This software cannot establish unknown patient independence automatically.

Point `--data-root` at the actual extracted dataset. Each `relative_path` and `verified_mask_path` in the approved manifest must be relative to this root.

## Train a safe classical pilot

```bash
python -m tfbi_hqml.train \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root /PATH/TO/EXTRACTED/BRISC \
  --backbone resnet50 --variant M1 --seed 17 \
  --epochs 5 --verify-hashes \
  --run-dir data/pilots/resnet50_M1_seed17
```

Keep the shortened pilot outside the planned registry. For the formal M1 run, use the tracker’s `prepare` command and run its full configured schedule in `experiments/runs/resnet50_M1_seed17/`.

Model weights are ImageNet-pretrained by default. When offline, `--no-pretrained` may be used *only for smoke tests*, not for the study's primary protocol.

## Run proposed N1 against the matching classical control

First train **M7** (mask supervision + background consistency + classical head), then **M8** (same objective + four-qubit VQC).

```bash
python -m tfbi_hqml.train --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root /PATH/TO/EXTRACTED/BRISC \
  --backbone resnet50 --variant M7 --seed 17 --verify-hashes \
  --perturbation-review data/manifests/perturbation_review.json \
  --run-dir experiments/runs/resnet50_M7_seed17

python -m tfbi_hqml.train --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root /PATH/TO/EXTRACTED/BRISC \
  --backbone resnet50 --variant M8 --seed 17 --verify-hashes \
  --perturbation-review data/manifests/perturbation_review.json \
  --run-dir experiments/runs/resnet50_M8_seed17
```

The available tracker requires verified training masks for M3–M8. M5/M6 use them to protect the tumor during perturbation. M3/M4/M7/M8 also use them for the mask loss.

M7, M8, and the augmentation-only control require a reviewed perturbation JSON with `approved: true`, a named `reviewer`, and `config_sha256` and `manifest_sha256` matching the selected files. Append `--perturbation-review` to the tracker's printed M7 or M8 command. Review real development overlays before recording approval. The trainer saves the approval file digest and per-epoch mask and protected-view eligibility counts.

The initial M7 implementation applies paired geometry to images and masks, uses the configured contrast and noise bounds for protected views, and tapers protection over up to three pixels outside the dilated core. M7 averages the microbatch objectives within each accumulation window. Each mask and paired term is normalized by its eligible samples within that microbatch.

The quantum representation uses PennyLane `default.qubit` on CPU with analytic expectations, PyTorch backpropagation, and two CNOT-ring layers. Install the quantum extra with `python -m pip install -e ".[quantum]"` if PennyLane is unavailable.

For the matched control, use the M8 command with `--variant M8-aug-ce-only` and a separate output directory such as `data/controls/resnet50_M8_aug_ce_only_seed17`. Use the same config, seed, and perturbation review as M8. This control retains mask supervision and perturbed-view CE. Its results need separate review and analysis because the core registry and collector only support the core variant IDs.

## Evaluate only after model selection

Training produces validation predictions and the best validation checkpoint, and never evaluates the locked test set by default. After the evaluation plan is frozen and the reviewer signs the test selection record for all six primary runs, evaluate each preselected run into a separate directory. This example shows one run.

```bash
python -m tfbi_hqml.evaluate --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root /PATH/TO/EXTRACTED/BRISC \
  --checkpoint experiments/runs/resnet50_M7_seed17/best.pt \
  --split test --unlock-final-test \
  --test-authorization data/manifests/test_selection_record.json \
  --out-dir data/locked_test/resnet50_M7_seed17
```

Use the [test selection template](../TFBI_HQML_Results_07/results/templates/test_selection_record.template.json) to record the exact checkpoint SHA-256 per selected run, the config and manifest digests, and the accepted stress IDs before locked-test access. For the matched control, use the run ID `resnet50_M8_aug_ce_only_seed17` for seed 17. The evaluator exports `predictions.csv`, `metrics.json`, and `evaluation.json` in a fresh output directory. The metadata records the digests and clipping rate. The evaluator uses the classification images and does not open mask files.

On validation, review the candidate stress settings from [Document 04](04_Mathematical_Methodology_and_System_Architecture.md#166-robustness-and-external-generalization). For locked testing, use `--stress clean` or a setting frozen in the signed record. Supported stress IDs are `contrast-0.95`, `contrast-1.05`, `noise-0.005`, and `noise-0.01`.

For each seed and stress setting, run the paired comparison on the four evaluation directories:

```bash
python -m tfbi_hqml.robustness \
  --m8-clean data/locked_test/m8_seed17_clean \
  --m8-stressed data/locked_test/m8_seed17_noise_001 \
  --control-clean data/locked_test/control_seed17_clean \
  --control-stressed data/locked_test/control_seed17_noise_001 \
  --out data/locked_test/robustness_seed17_noise_001.json
```

The comparison uses 2,000 leakage-group resamples by default and reports a 95% interval for the control's macro-F1 drop minus M8's drop. Clean M8 versus M7 remains the primary comparison in the results collector.

## Important methodological qualifications

1. The dataset's supplied classification and segmentation folders are **not guaranteed to contain corresponding images**. Only manually verified same-scan masks can supervise the classifier.
2. Attention is predicted *by the model*, never provided as a manual mask at inference.
3. Some small lesions vanish when a ground-truth mask is resized to a coarse feature grid. Those particular masks are skipped for the loss and must be counted and reported. A higher-resolution attention module may be a later protocol amendment.
4. The `M5/M6/M7/M8` background branch includes **perturbed-image cross-entropy** as well as consistency. An augmentation-only control is therefore important for isolating the regularizer's effect.
5. `M8` is not automatically better than `M7`; both must be compared empirically with paired uncertainty intervals and identical dataset partitions.
6. Only a single GPU or CPU device is assumed. Quantum simulation can be slow. For the VQC, `auto` selects CPU for reproducibility.
7. Initial attention and protected-background training require human inspection of overlays; mask quality and MRI plausibility cannot be verified by this code alone.
8. The clinical component is educational. The MRI application can display named medicines from curated NCI references for supported, independently selected diagnoses. It abstains from individualized drug selection and dosing.
9. Existing `config.yaml` contains **proposed settings**, not proof that those settings are optimal. Validate them without touching the final test set.
10. The package intentionally excludes a full external BDNeuro-MRI testing loader until cross-source independence has been audited.

## Testing status

Unit tests cover classical backbone outputs, shape and gradient checks, manifest leakage rejection, mask policy, loss computation, and non-prescriptive clinical guardrails. A PennyLane gradient test runs if PennyLane is installed. The tests use **synthetic images only**; these are not tumor-detection results.
