# TFBI-HQML: Brain Tumor MRI Classification with Tumor-Focused Hybrid Quantum–Classical Learning

**Project status:** Research protocol and preliminary software scaffold prepared; **real-data dataset audit, approved BRISC splits, quantum execution, full training, and experimental results are not yet complete**.  
**Research use only.** Not a clinical diagnostic system. It does **not** prescribe medicines or determine a patient's treatment.

> This is the **assembled-project operational guide** (Supporting Component 09). Start with the workspace `README.md` and use `docs/master.md` §4 for current paths and precedence. These examples use Bash continuations. In PowerShell, use a single line or replace trailing backslashes with backticks. It explains how to assemble and use Supporting Components 01–08, how to prevent dataset leakage, and how to proceed from a validated baseline to the proposed method. The accompanying six research documents give the full scientific rationale; this README is the practical starting point.

## Contents

1. [Start here: project and status](#1-start-here-project-and-status)
2. [Research question and experimental design](#2-research-question-and-experimental-design)
3. [Requirements and computing resources](#3-requirements-and-computing-resources)
4. [Assemble the project from the downloadable packages](#4-assemble-the-project-from-the-downloadable-packages)
5. [Install and test the environment](#5-install-and-test-the-environment)
6. [Obtain and audit BRISC](#6-obtain-and-audit-brisc)
7. [Review and freeze train/validation/test splits](#7-review-and-freeze-trainvalidationtest-splits)
8. [Train the first CNN baseline](#8-train-the-first-cnn-baseline)
9. [Train the classical N1 and quantum N1 variants](#9-train-the-classical-n1-and-quantum-n1-variants)
10. [Track, review, and analyze experiments](#10-track-review-and-analyze-experiments)
11. [Evaluate the final locked test set](#11-evaluate-the-final-locked-test-set)
12. [External validation and clinical-information module](#12-external-validation-and-clinical-information-module)
13. [Scientific reporting and IEEE manuscript](#13-scientific-reporting-and-ieee-manuscript)
14. [Troubleshooting](#14-troubleshooting)
15. [Completion checklist and next action](#15-completion-checklist-and-next-action)

---

## 1. Start here: project and status

**Working title:** *TFBI-HQML: Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Leakage-Audited Brain MRI Classification* (`master.md` §13.4).

The classifier investigates four **dataset labels**:

- Glioma
- Meningioma
- Pituitary tumor
- Non-tumorous (`no_tumor` in the code)

`no_tumor` is a label in a research dataset; it does **not** certify a healthy patient or exclude other brain abnormalities.

### What exists today

| Component | Current state | What it means |
|---|---|---|
| Six scientific documents (01–06) | Drafts prepared | Literature, methodology, and conference-paper templates; paper is not submission ready |
| `requirements.txt` (01) | Prepared | Dependency specifications; complete installation has not been verified everywhere |
| `config.yaml` (02) | Prepared | Proposed starting settings, not optimized hyperparameters |
| BRISC audit (03) | Scripts + **empty** ledger | The actual downloaded BRISC files have not been audited in this project |
| Approved splits (04) | Validator + **empty** manifest | No held-out test set is yet approved |
| Source code (05) | Prototype reported; **package not present in this workspace** (see `SOURCE_CODE_README.md`) | Classical tests were reported as passing on synthetic examples; quantum integration still requires execution with PennyLane |
| `experiments/` (06) | 72 planned runs | Registry contains **no real research scores** |
| `results/` (07) | Processor + empty tables | No genuine confusion matrices or quantum/classical comparisons yet |
| `references.bib` (08) | Prepared bibliography | Verify citations against the eventual paper and selected IEEE venue |
| Operational guide (09) | **This file** | Project assembly and execution instructions |
| `paper.tex` (10) | **Reported as drafted and compiling** (`master.md` §3); **not present in this workspace** | Recover the package; move to the selected IEEE conference's template; not submission-ready |

**Do not cite synthetic unit-test accuracy as a scientific result.** The `BRISC` classification and segmentation sets require special provenance checks before mask-supervised experiments can start.

## 2. Research question and experimental design

Our **primary scientific question** is:

> Does a four-qubit variational quantum classifier provide a reliable improvement over a comparable classical representation head when both are trained with the same tumor-mask supervision and controlled background-consistency objective?

**Three CNN feature extractors:** `resnet50`, `efficientnet_b0`, and `mobilenet_v2` (ImageNet-pretrained variants).

**Two primary heads:** a classical four-dimensional representation head and a four-qubit PennyLane variational quantum circuit (VQC). Both have the same downstream four-class classification task. The VQC uses RY encoding, two layers of `Rot` gates with a CNOT ring and Pauli-Z readout (24 trainable angles); the classical control `tanh(W·a + b + d⊙a)` also has 24 trainable parameters (nominal counts; see `master.md` §7.2).

**N1 objective (proposed, not demonstrated):**

\[
\mathcal{L}_{N1}=\mathcal{L}_{\mathrm{classification}} +
\lambda_{m}\mathcal{L}_{\mathrm{mask}}+
\lambda_{b}\mathcal{L}_{\mathrm{background}}.
\]

- Classification: cross-entropy on trusted tumor class labels.
- Mask loss: BCE plus Dice, **only** when a same-scan lesion mask is verified.
- Background loss: prediction Jensen–Shannon consistency plus four-dimensional feature consistency under controlled, medically plausible **non-lesion** perturbations. The tissue surrounding a lesion may still be clinically relevant; transformations must preserve the lesion **and** a protective margin (~12 px).
- Starting weights (validation-tuned only): λ_m = 0.5, λ_b = 0.2, η = 0.1, perturbed-image CE weight γ = 0.5.

The eight planned model variants per backbone are:

| Variant | Head | Verified tumor-mask supervision | Controlled background consistency |
|---|---|---|---|
| M1 | Classical | No | No |
| M2 | Quantum | No | No |
| M3 | Classical | Yes | No |
| M4 | Quantum | Yes | No |
| M5 | Classical | No | Yes* |
| M6 | Quantum | No | Yes* |
| M7 | Classical | Yes | Yes |
| M8 | Quantum | Yes | Yes |

\* **Mask supervision off does not mean mask information is absent.** The current protected perturbation method **still needs verified masks to identify safe background regions**. Therefore M3–M8 require verified image–mask eligibility in the training loader. Report this distinction accurately.

**Primary prespecified comparison:** ResNet-50 **M8 versus M7**. Repeat the comparison with EfficientNet-B0 and MobileNetV2, and across seeds `17`, `29`, `53`. There are **72 planned core runs** (3 backbones × 8 variants × 3 seeds), *excluding* additional baselines, hyperparameter search, and circuit ablations. Positive quantum improvement is **not** assumed.

## 3. Requirements and computing resources

**Recommended for beginners:** Google Colab with a GPU runtime when available, or a local Linux/Windows/macOS environment with Python **3.11 or 3.12**. The project is not designed for Python 3.13 at present (`pyproject.toml` specifies `<3.13`).

Core technologies: PyTorch, TorchVision, PennyLane, NumPy, pandas, scikit-learn, ImageHash, OpenCV, Pillow, PyYAML, and Matplotlib.

Requirements are specified in Supporting File 01: `requirements.txt`. The pinned PyTorch / TorchVision pair may require an OS/CUDA-specific installation procedure. Free Colab sessions may have limited run time and memory; **do not launch all 72 runs at once**. Four-qubit quantum simulations can be substantially slower than ordinary CNN heads.

You also need:

- Sufficient storage for raw datasets, logs, saved predictions, and checkpoints.
- Access to the official BRISC download and permission to use it under its applicable terms.
- A reviewer (ideally a domain expert) for flagged duplicate clusters, mask correspondence, and clinically plausible perturbations.
- A way to preserve experiments across Colab runtime resets, such as mounted Drive storage or another versioned destination. Do not place raw patient-sensitive data in a public repository.

## 4. Assemble the project from the downloadable packages

Previous components were distributed in **different folder wrappers**. Extract them into a working folder and **merge their inner contents** as shown below. Do not nest `TFBI_HQML_Source_05/TFBI_HQML_Experiments_06/...` inside each other. Keep their original archives as a backup.

| Supporting component | Existing ZIP/package | Copy into the assembled project |
|---|---|---|
| 01 | `TFBI_HQML_Requirements.zip` | `requirements.txt` |
| 02 | `TFBI_HQML_Config.zip` | `config.yaml` |
| 03 | `TFBI_HQML_Dataset_Audit_03.zip` | `brisc_audit_starter/`, `generate_03_dataset_audit.py`, audit docs/templates |
| 04 | `TFBI_HQML_Data_Splits_04.zip` | `generate_04_data_splits.py`, `04_DATA_SPLITS_README.md` |
| 05 | `05_TFBI_HQML_Source_Code.zip` | **Contents of** `TFBI_HQML_Source_05/`: `src/`, `tests/`, `pyproject.toml` (also contains copies of 01/02) |
| 06 | `06_TFBI_HQML_Experiments.zip` | `experiments/` (ZIP already has this at its root) |
| 07 | `07_TFBI_HQML_Results.zip` | `results/` from **inside** `TFBI_HQML_Results_07/` |
| 08 | `08_TFBI_HQML_References.zip` | `references.bib` plus citation guide/index |
| 09 | This document | `docs/09_TFBI_HQML_README.txt` |

**Do not overwrite the root `README.md` with the component-specific `TFBI_HQML_Source_05/README.md`.** Keep the existing `SOURCE_CODE_README.md` and compare it with the recovered package instructions. Similarly, keep experiment- and results-specific READMEs inside their own folders.

Suggested assembled structure (some directories are created only after execution):

```text
TFBI-HQML/
├── README.md                         # workspace entry point
├── requirements.txt                  # 01
├── config.yaml                       # 02
├── pyproject.toml                    # from 05
├── references.bib                    # 08
├── brisc_audit_starter/              # from 03
│   ├── audit_brisc.py
│   ├── BRISC_Audit_Colab.ipynb
│   └── requirements.txt
├── generate_03_dataset_audit.py     # 03
├── generate_04_data_splits.py       # 04
├── src/tfbi_hqml/                   # 05: models, training, evaluation
├── tests/                           # 05
├── experiments/                     # 06: planned runs, logs, registry
├── results/                         # 07: metric collector and templates
├── docs/                            # research documents and operational guide
├── data/
│   ├── raw/brisc2025/              # downloaded by the researcher
│   ├── raw/bdneuro_mri_v9/         # optional, after source review
│   ├── audit_output/               # generated, pending
│   ├── manifests/                  # generated, pending
│   └── splits/
│       └── brisc_grouped_v1.csv    # approved manifest, NOT supplied yet
└── paper.tex                       # Supporting component 10 (reported; recover package)
```

If using Colab, place the assembled project at a stable directory (for example `/content/TFBI-HQML`), change directory there, and save critical files outside the ephemeral runtime after each milestone.

## 5. Install and test the environment

From the assembled project root:

```bash
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q tests/test_pipeline.py
```

For Colab, use notebook `%pip` instead of shell `pip` where appropriate, and restart the kernel after dependency changes if prompted. For a GPU installation, consult the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) and use wheels compatible with the actual hardware, CUDA runtime, and selected version. Do not mix arbitrary Torch and TorchVision releases.

A simple environment check:

```bash
python -c "import torch, torchvision, pennylane as qml; print('torch:', torch.__version__, 'torchvision:', torchvision.__version__, 'pennylane:', qml.__version__, 'CUDA:', torch.cuda.is_available())"
```

The existing project code was smoke-tested on **synthetic** data; PennyLane could not be installed in the earlier authoring environment. Therefore, **run the PennyLane quantum gradient test locally or in Colab before using M2/M4/M6/M8**. A skipped quantum test is **not** a pass.

Also run the synthetic tracker/results tests:

```bash
python -m pytest -q experiments/tests/test_experiment_tracker.py
python -m pytest -q tests/test_results_pipeline.py
```

The second command assumes that the `tests/test_results_pipeline.py` file from Component 07 has been kept at the root alongside the tests from Component 05. If it was placed elsewhere, use its real path (for example `TFBI_HQML_Results_07/tests/test_results_pipeline.py`) or move the file into `tests/` without overwriting existing tests.

**Unit-test success only checks software behavior. It is not evidence of medical accuracy, dataset integrity, or quantum advantage.**

## 6. Obtain and audit BRISC

**Official public dataset:** [BRISC 2025 (Kaggle)](https://www.kaggle.com/datasets/briscdataset/brisc2025).  
**Dataset publication:** Fateh et al., *Scientific Data* (2026), [DOI: 10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y).

The paper describes **6,000 classification images** and **4,793 segmentation image–mask pairs**. These are **separately organized tasks**. Do **not** assume that all segmentation masks match the classification images, or that matched names prove the same scan. BRISC is drawn from reused public sources and lacks complete patient IDs, so independent patient-level testing cannot be assumed.

### A. Download without changing source images

Download BRISC from the official page into `data/raw/brisc2025/`, preserve its folder layout, and record the download date, source URL, dataset version, and original checksum/manifest if supplied. Check the extracted folder because it may contain another inner `brisc2025/` directory.

### B. Run the screening audit

Use the provided first-stage script (install its local audit requirements if needed):

```bash
python brisc_audit_starter/audit_brisc.py \
  --root data/raw/brisc2025 \
  --out data/audit_output \
  --phash-radius 6
```

`--phash-radius 6` applies the protocol threshold from `config.yaml`; the script's default is 8.

This **screens** for unreadable files, checksum issues, exact pixel duplicates, pHash near-duplicate candidates, flips/rotations, suspicious image–mask associations, and conflicts. It cannot independently identify unknown patients. Candidate pairs need human review.

### C. Create the audit ledger (unapproved at first)

```bash
python generate_03_dataset_audit.py \
  --audit-dir data/audit_output \
  --out data/manifests/03_dataset_audit.draft.csv \
  --version YOUR_DOWNLOADED_RELEASE_ID
```

Replace `YOUR_DOWNLOADED_RELEASE_ID` with the version of the dataset actually retrieved. The ledger is **not** automatically approved. Inspect and document:

- Exact and near-duplicate groups, including transformations and cross-original-split candidates.
- Source provenance; recovered patient IDs only if verifiably linked to the original source.
- Class labels, image integrity, masks, and suspicious foreground fractions.
- Whether each proposed segmentation mask belongs to **the same scan** as a classification image.
- Border, text, or scanner artifacts possibly correlated with class.
- Reviewed exclusions and unresolved ambiguous matches.

If mask provenance cannot be established, classification-only M1/M2 remains a possible pilot, **but do not claim that the mask-guided N1 experiment has been run**. A separately planned segmentation-training dataset would require its own approved provenance and grouping protocol.

## 7. Review and freeze train/validation/test splits

The initial split CSVs from Component 04 are **header-only**. The split generator **does not allocate final splits automatically** and rejects an unapproved ledger.

1. Review all duplicate clusters, mask links, and patient-identity evidence.
2. Choose group-aware partitions targeting approximately **66.6% train / 16.7% validation / 16.7% test**. Real proportions may differ when groups must stay together.
3. Manually populate each accepted audit row with its final partition, reviewer, review date, and approval status, following `04_DATA_SPLITS_README.md`.
4. Preserve the generated draft, save accepted rows to `data/manifests/03_dataset_audit.csv`, and retain a separate exclusions ledger with each decision.
5. Generate the approved split and retain its `.sha256` and `.summary.json` companions:

```bash
python generate_04_data_splits.py \
  --audit data/manifests/03_dataset_audit.csv \
  --out data/splits/brisc_grouped_v1.csv \
  --split-version brisc_grouped_v1 \
  --seed 20261105
```

**Training gate:** `data/splits/brisc_grouped_v1.csv` must contain real, approved samples, and no confirmed duplicate group or recovered patient may cross partitions. Missing patient IDs leave residual same-patient-overlap risk; disclose that limitation honestly.

**Never** tune hyperparameters, revise augmentation, select an abstention threshold, or choose the best architecture on the frozen **test** split. Keep the test set locked until the development protocol is finalized.

## 8. Train the first CNN baseline

Start with the **ResNet-50 M1** (classical, no mask loss, no background loss) pilot. Do not move to a full study until the audit and approved manifest pass.

### A. Inspect the registry

```bash
python experiments/manage_experiments.py summary
```

It should report **planned** runs, not trained models.

### B. Preflight the approved data

```bash
python experiments/manage_experiments.py preflight \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --verify-hashes
```

### C. Run a short feasibility pilot outside the registry

```bash
python -m tfbi_hqml.train \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --backbone resnet50 --variant M1 --seed 17 \
  --epochs 5 --verify-hashes \
  --run-dir data/pilots/resnet50_M1_seed17
```

Keep this five-epoch pilot in `data/pilots/`. Use the full configured schedule for the formal M1 run prepared in the tracker. The trainer normally uses ImageNet-pretrained weights. `--no-pretrained` is acceptable only for an **offline smoke test**, not a reported main result.

A successful real pilot should produce files such as `best.pt`, `history.json`, `best_validation_metrics.json`, and `best_validation_predictions.csv` in its run directory. Inspect losses and prediction class distributions; do not judge performance from a single lucky epoch.

## 9. Train the classical N1 and quantum N1 variants

After verifying genuinely linked training masks, run **M7 first** (the classical head with the full N1 objective), then **M8** (same objective, quantum head):

```bash
python -m tfbi_hqml.train \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --backbone resnet50 --variant M7 --seed 17 --verify-hashes \
  --perturbation-review data/manifests/perturbation_review.json \
  --run-dir experiments/runs/resnet50_M7_seed17

python -m tfbi_hqml.train \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --backbone resnet50 --variant M8 --seed 17 --verify-hashes \
  --perturbation-review data/manifests/perturbation_review.json \
  --run-dir experiments/runs/resnet50_M8_seed17
```

**Important:** Run `experiments/manage_experiments.py prepare` for these run IDs first, so run-spec hashes exist before synchronization. The tracker blocks M3–M8 when there are no eligible, verified training masks. M5/M6 need masks for lesion protection even with the mask loss disabled. Because this is a four-qubit simulated VQC, quantum runs may be slow; first verify a small gradient and end-to-end forward/backward step in the actual environment.

Initial settings from `config.yaml`: 224×224 images; AdamW with head LR 1e-3, backbone LR 1e-5 and weight decay 1e-4; ReduceLROnPlateau; maximum 50 epochs; effective batch size 16 (microbatch 4 × accumulation 4); a 5-epoch frozen-CNN warm-up then fine-tuning of the same terminal blocks for both heads; seeds 17/29/53; early stopping on validation macro-F1 with patience 7. These are **starting hyperparameters**, not validated optimal values. Keep matched classical and quantum experiments comparable.

**Research-critical additional control:** Background-consistency variants also receive supervised cross-entropy on perturbed images. A separate **augmentation-CE-only** control is needed to isolate the consistency term from this extra training signal.

## 10. Track, review, and analyze experiments

### A. Register genuine validation artifacts

After a real training run:

```bash
python experiments/manage_experiments.py sync \
  --run-id resnet50_M7_seed17 --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv
```

`sync` marks matching outputs as **unreviewed**. It cannot verify clinical data provenance on its own. After a human checks the actual dataset release, pretrained weights, data partition, checkpoint, and experiment settings:

```bash
python experiments/manage_experiments.py approve \
  --run-id resnet50_M7_seed17 \
  --reviewer "RESEARCHER_OR_REVIEWER_NAME" \
  --attest-real-approved-validation
```

Repeat separately for each real run. Do **not** approve synthetic tests as medical experiments.

### B. Import reviewed predictions into the results processor

Check current result status:

```bash
python results/build_results.py status
```

An example of importing an approved validation run:

```bash
python results/build_results.py import \
  --run-id resnet50_M7_seed17 --split validation \
  --predictions experiments/runs/resnet50_M7_seed17/best_validation_predictions.csv \
  --metrics experiments/runs/resnet50_M7_seed17/best_validation_metrics.json \
  --run-spec experiments/runs/resnet50_M7_seed17/run_spec.json \
  --checkpoint experiments/runs/resnet50_M7_seed17/best.pt \
  --manifest data/splits/brisc_grouped_v1.csv \
  --registry experiments/experiment_registry.csv \
  --reviewer "RESEARCHER_OR_REVIEWER_NAME"
```

The result processor checks prediction IDs, labels, groups, probability distributions, measured-vs-recomputed metrics, manifest/checkpoint hashes, and recorded approvals. Refer to `results/METRICS_DICTIONARY.md` for metric definitions.

### C. Summarize and compare only actual measurements

```bash
python results/build_results.py summary --split validation

python results/build_results.py compare \
  --quantum-run-id resnet50_M8_seed17 \
  --classical-run-id resnet50_M7_seed17 \
  --split validation --iterations 2000 --seed 20261105
```

`--iterations 2000` matches `config.yaml`; the tool default is 1000. Run the comparison once per seed. These commands require the corresponding genuine, approved runs. The comparison uses grouped paired bootstrap intervals. **Grouping by confirmed duplicate cluster is not proof of patient independence.**

Report: macro-F1 (primary), accuracy, macro precision/recall, per-class metrics, confusion matrices, calibration (multiclass Brier score, range 0–2, and 15-bin ECE), error versus coverage, and training/inference costs. Add robustness and saliency-mask analyses only after implementing and genuinely running those separate evaluations.

## 11. Evaluate the final locked test set

**Do not perform this step during initial development.** First freeze the model/seed selection, hyperparameters, abstention threshold, analysis protocol, and dataset manifest. Have a reviewer copy `results/templates/test_selection_record.template.json` to a separate approval record, then complete and date it with both primary variants for all three seeds **before** evaluating test images; the template is intentionally not a valid authorization by itself.

The expected Source Code 05 interface uses an explicit unlock flag. The example covers one of the six primary runs. Use separate output directories for all preselected runs.

```bash
python -m tfbi_hqml.evaluate \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --checkpoint experiments/runs/resnet50_M7_seed17/best.pt \
  --split test --unlock-final-test \
  --test-authorization data/manifests/test_selection_record.json \
  --out-dir data/locked_test/resnet50_M7_seed17
```

This is an **example command**, not permission to evaluate today. The results collector separately requires a matching pre-authorized test record before importing final-test results: use the validation import example with `--split test`, actual test predictions and metrics, and `--test-authorization PATH/TO/SIGNED_RECORD.json` in place of `--registry`. A CLI flag cannot replace actual preregistration and human review.

## 12. External validation and clinical-information module

### External data

**Candidate:** BDNeuro-MRI version 9. Its provenance, classes, acquisition conditions, overlap with the BRISC/source collections, and patient-identity limitations must be evaluated first. Do not assume that a different download website guarantees independent testing. The current results importer supports approved **BRISC validation/test** manifests only; external evaluation needs a new audited manifest and a documented pipeline extension.

### Treatment-related information

MRI category labels are insufficient for drug selection. The planned clinical component may provide **educational, source-linked context** about typical evaluation, possible management categories, and missing information (for example pathology, tumor grade, molecular tests, endocrine tests, patient history). It must not provide patient-specific prescriptions or dosages.

The existing `src/tfbi_hqml/clinical_info.py` includes conservative interface guardrails but **does not include a clinician-reviewed treatment knowledge base**. Building and evaluating such a knowledge base is a separate future task. Relevant guidance can be sourced from authoritative EANO and pituitary specialty publications, with publication/version dates retained.

## 13. Scientific reporting and IEEE manuscript

**Manuscript status:** Documents 01–06 are research drafts; experimental result sections remain blank or provisional. `references.bib` contains candidate verified entries but must be reconciled with every citation in the eventual final manuscript. Supporting Component 10, `paper.tex`, is reported in `master.md` as a compiling draft but is **not present in this workspace**; recover it and move it to the target conference's official IEEE template.

A defensible final paper should include:

- Clear comparison to the closest 2026 quantum/classical MRI and lesion-guided learning work; do not claim the individual components are new.
- Exact dataset version, license, count audit, all exclusions, verified mask coverage, grouping unit, and residual risk of patient overlap.
- Reproducible training settings, pretrained weights, circuit definitions, loss equations, run seeds, parameter counts, and compute costs.
- Three CNN backbones and eight main ablations, plus the augmentation-only control when interpreting consistency benefits.
- Audited held-out macro-F1 with uncertainty intervals, per-class metrics, confusion matrices, calibration, and evaluation of shortcut/robustness behavior.
- Distinct reporting of **validation**, **locked internal test**, and **external** results (if independently sourced).
- Honest limitations: no patient-independent guarantee without IDs, simulator-only quantum work unless actual hardware is used, and no validated automatic medical prescription.

See [CLAIM medical-imaging reporting guidance](https://pubs.rsna.org/page/ai/claim) and the chosen IEEE conference's current author instructions. Do not submit until real experiments and bibliography verification are complete.

## 14. Troubleshooting

| Problem | Likely reason | Recommended action |
|---|---|---|
| `ModuleNotFoundError: tfbi_hqml` | Project not installed or wrong working directory | From root run `python -m pip install -e .` and verify `src/tfbi_hqml/` exists |
| `No module named pennylane` | Quantum dependency not installed | Install the compatible `requirements.txt` into Python 3.11/3.12; verify import and gradient test |
| PyTorch/TorchVision import error | Incompatible CPU/GPU wheels or versions | Reinstall a compatible pair from official PyTorch instructions; avoid mixed installations |
| CUDA out-of-memory | CNN/VQC plus batch exceeds GPU memory | Reduce **microbatch** size, use gradient accumulation, then document the effective batch size |
| BRISC path not found | ZIP contains nested `brisc2025/` folder | Inspect extracted directory and supply the actual folder holding `classification_task/` |
| Hash or manifest validation error | Raw file changed, wrong data root, or unapproved rows | Investigate; restore original data and review ledger; never bypass silently |
| Image–mask pairs rejected | Same-scan identity not established | Prove the pairing or keep mask-dependent experiments blocked |
| Duplicate/patient overlap detected | Group crosses partitions | Reassign the complete verified group and regenerate/rehash the manifest before training |
| Quantum run extremely slow | CPU state-vector gradient simulation | Pilot with small verified runs; report total runtime; optimize only after correct implementation |
| Metrics importer refuses a run | Mismatched checkpoint, run ID, split, predictions, or approval | Use the matching run spec and review checklist; do not hand-edit metrics |
| Downloaded manuscript links will not open | Platform file-link behavior | Keep local copies of ZIP and Markdown; use the included plain-text backup if needed |

**Academic integrity:** Never add invented BRISC classification scores, drug recommendations, patient-level independence claims, or quantum advantage statements to a paper.

## 15. Completion checklist and next action

| Milestone | Current status |
|---|---|
| Research concept, architecture, and protocol documents | Prepared |
| Project source, experiment plan, and result-processing scaffold | Prepared; synthetic checks only |
| Actual BRISC files downloaded and integrity audited | **Pending** |
| Mask correspondence, duplicate groups, and patient provenance reviewed | **Pending** |
| Approved frozen train/validation/test manifest | **Pending** |
| Classical ResNet-50 pilot on actual BRISC | **Pending** |
| Classical N1 and four-qubit quantum N1 training | **Pending** |
| Three-backbone ablations and uncertainty analysis | **Pending** |
| Clinical educational information evaluation | **Pending** |
| Final IEEE `paper.tex` with real-data results | **Pending** (draft reported; not in this workspace) |

### The next concrete action

**Run the BRISC audit before any training.** Assemble Components 01–05, download the official BRISC files, execute the audit commands in Section 6, inspect the real duplicate/mask reports, and approve the grouped split as described in Section 7. Once a genuine `brisc_grouped_v1.csv` exists, start the ResNet-50 M1 pilot in Section 8.

---

**Document ID:** Supporting Component 09 · **Protocol:** TFBI-HQML v1.0 · **Prepared:** 2026-11-05  
**Maintainer:** Project researcher (fill in your name and affiliation before publication)  
**Scientific status:** Reproducible research scaffold; **not a completed empirical study**.
