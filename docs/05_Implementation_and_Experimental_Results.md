# 05 — Implementation and Experimental Results

**Project:** Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning (TFBI-HQML) for Brain Tumor MRI Classification and Evidence-Grounded Clinical Information  
**Document ID:** TFBI-HQML-D05  
**Version:** 1.1 — implementation-ready protocol; experiment-result fields pending (reconciled with `master.md`, `config.yaml` and the actual tooling on 2026-11-05)  
**Prepared:** 5 November 2026  
**Companion documents:** `01_Research_Proposal_and_Problem_Statement.md`, `02_Literature_Review_and_Research_Gap_Analysis.md`, `03_Dataset_and_Preprocessing_Documentation.md`, `04_Mathematical_Methodology_and_System_Architecture.md`, `master.md` (precedence and commands), `config.yaml` (protocol values)  
**Tooling referenced:** `experiments/manage_experiments.py`, `TFBI_HQML_Results_07/results/build_results.py` (`results/` after assembly), `generate_04_data_splits.py`, `TFBI_HQML_Supporting_03/`  
**Intended readers:** student implementer, academic supervisor, technical reviewer, IEEE conference co-authors  
**Research status:** **NO REAL BRISC TRAINING, LOCKED TEST EVALUATION, OR TFBI-HQML RESULTS ARE CLAIMED IN THIS DOCUMENT.**

> **Research-integrity rule:** This is a complete implementation and results-*reporting* manual, not an account of completed experiments. Every cell labeled `PENDING`, `TBD`, or `NOT RUN` must be populated only from verifiable experiment outputs. Never convert planned configurations into published results or invent model accuracies, F1 scores, p-values, figures, dataset audit counts, or clinical evaluations.

---

## Executive summary

This document describes exactly how to implement and evaluate the TFBI-HQML project. The central experiment compares three ImageNet-pretrained convolutional encoders—**ResNet-50, EfficientNet-B0, and MobileNetV2**—with **matched classical** and **four-qubit variational quantum** heads. Each encoder is trained under eight predeclared combinations of supervised tumor-mask attention and background-consistency regularization (M1–M8). **Primary comparison:** ResNet-50 **M8 (full N1, VQC)** versus **M7 (full N1, classical)** on the same audited, locked internal test set, using **macro-F1** and a group-aware paired confidence interval.

The primary dataset is **BRISC**, whose published descriptor reports 6,000 four-class classification MRI images and 4,793 image–mask segmentation examples in **separately organized tasks**. Their cross-task identities must be established from the actual release before using masks as supervision for classification samples. **BDNeuro-MRI v9** is a **conditional** independent-source test candidate, not automatically independent simply because it has a separate download page. BRISC is derived from related public MRI sources and lacks comprehensive patient identifiers, so accurate image deduplication does not prove patient independence [1].

The clinical-information component is a **separate, source-grounded educational module**. It does not prescribe medicine, infer treatment response, determine tumor grade, or use an MRI class label as a sufficient clinical treatment indication. An uncertain prediction may trigger abstention; even a confident one is not a diagnosis.

### Success criteria for this document

- Every retained training sample has a documented origin, split and label; every mask has a verified, traceable association.
- No confirmed duplicate group or identified patient crosses partitions.
- Every model comparison uses a recorded dataset cohort, matched training policy and auditable run configuration.
- The CNN and VQC layers have passing shape, gradient, numerical stability, checkpoint and inference tests.
- All reported metrics can be regenerated from archived **per-image predictions** and the frozen test manifest.
- The primary quantum-versus-classical effect is reported **whether positive, neutral or negative**.
- All clinical-information outputs have sources, clinical limits and an explicit non-prescribing policy.

## 1. Precise objectives and scope

### 1.1 Main scientific question

Does mask-supervised tumor attention combined with protected background-consistency training improve four-class brain MRI classification, and does a **quantum representation** yield an incremental benefit beyond an **equivalently trained classical representation**?

### 1.2 Primary task and labels

Single-image, **four-class, 2D contrast-enhanced T1-weighted MRI classification** (`config.yaml` `image_modality`; to be verified per source during the audit) with canonical class IDs:

| ID | Canonical label | Meaning in this project |
|---:|---|---|
| 0 | `glioma` | Public dataset's glioma image class; **not** grade or molecular subtype |
| 1 | `meningioma` | Public dataset's meningioma class |
| 2 | `pituitary` | Public dataset's pituitary tumor class |
| 3 | `no_tumor` | Dataset's non-tumorous class; **not** a guarantee of normality |

**Do not** silently remap class IDs between train and test, or interpret image-level labels as pathology-confirmed diagnoses. Save the mapping in one versioned configuration file and use it everywhere.

### 1.3 Out of scope

Automatic drug prescriptions, drug dosing, personalized cancer therapy, survival prediction, MRI-based tumor grading, clinician replacement, claims of real quantum-hardware speedup, clinical deployment, or guaranteed publication acceptance. If new clinical outcomes or molecular labels are introduced, that becomes a separately designed and validated study.

### 1.4 Primary and secondary endpoints

**Primary endpoint:** difference in held-out macro-F1, **M8 minus M7 using ResNet-50**, computed separately for each predeclared training seed (17, 29, 53) with a paired group-bootstrap 95% interval, and summarized by the mean of the three differences (`master.md` §8.3). The actual inferential unit must reflect the best recoverable patient or identity grouping. **Secondary:** per-class recall/precision, accuracy, confusion matrices, calibration, error-versus-coverage, perturbation robustness, saliency/mask alignment, external dataset performance if defensible, training/inference cost and simulator resources.

## 2. What is finalized, conditional, and still unknown?

| Item | Status | Interpretation |
|---|---|---|
| Three CNN backbones | **Design fixed** | ResNet-50, EfficientNet-B0, MobileNetV2 |
| Four-qubit VQC | **Design fixed** | RY encoding, 2 layers of `Rot` + CNOT ring (24 angles), Pauli-Z outputs |
| N1 losses | **Design fixed, weights tunable on validation** | CE + mask BCE/Dice + JS/representation consistency |
| Eight ablations M1–M8 | **Design fixed** | Same structural encoder within each backbone |
| BRISC image counts and release structure | **Published facts** | Must verify actual download and checksums |
| Exact classification-to-mask mapping | **Unknown until audit** | Do not presume same sample across tasks |
| Confirmed duplicate and patient-group counts | **Unknown** | Run audit; patient IDs may be missing |
| Frozen split manifest and checksum | **Not created** | Required before any reportable run |
| Quantitative experiment results | **Not measured** | All tables remain `PENDING` |
| Distinctiveness of full N1 method | **Proposed, not demonstrated** | Literature overlap and controlled evidence required |
| External-set independence | **Conditional** | Requires cross-source audit and label/mode compatibility |
| Clinical-information correctness | **Not evaluated** | Requires separate source audit and, ideally, experts |

## 3. Phase-gate workflow: do not skip steps

| Gate | Task | Pass criterion | Output |
|---|---|---|---|
| G0 | Data provenance and integrity | Raw release checks; identity grouping; correct mask links; no confirmed cross-split group overlap | `data/audit_output/audit_report.json`, reviewed `03_dataset_audit.csv`, `data/splits/brisc_grouped_v1.csv` + `.sha256` + `.summary.json`, exclusion ledger |
| G1 | Baseline pipeline | ResNet-50 conventional head: tensors, gradients, mini-batch overfit and reporting code pass | Run log and baseline checkpoint |
| G2 | Mask-supervised attention | Valid transforms and masks; attention gradients and finite BCE/Dice; no manual inference mask | M3 pilot and QA report |
| G3 | Protected perturbation | Expert/reviewer-approved examples; unchanged protected tumor region; eligibility ledger | `perturbation_review.csv`, paired-transform test |
| G4 | Quantum integration | 4D output, finite gradients with active rotations and expected zero gradients with final phase rotations, checkpoint reload, runtime documented | M2 pilot with matching classical comparison |
| G5 | Primary N1 comparison | M7/M8 complete for ResNet-50, seeds 17/29/53, frozen configs | Validation-selected checkpoint bundle |
| G6 | Final test + replications | One planned locked test; complete feasible additional variants/backbones | Metrics, CIs, predictions, figures |
| G7 | Responsible clinical layer + paper handoff | Clinical citations audited; claims matched to results; limitations present | Document 05 final results + Document 06 manuscript |

These G0–G7 labels are this document's implementation gates; §23 uses the same labels. The project-level quality gates in `master.md` §12 are also named G0–G9 but have different scopes (for example, master G0 is the software environment), so always cite them as "master G…". The pilot runs inside G1–G4 are development checks; reportable runs follow the sequence in `master.md` §11 (ResNet-50 M1 pilot, then paired M7/M8).

**Do not label G0–G7 as complete merely because the corresponding scripts or instructions exist.** Save gate sign-offs with timestamp, person, commit and evidence filenames.

## 4. Computing environment and dependency management

### 4.1 Recommended environment

Start in **Google Colab with GPU access when available**, but treat the runtime as ephemeral. Save all checkpoints, logs and cleaned manifests to durable user-controlled storage. The CPU/GPU model, VRAM, runtime quota, Python version and exact library builds must be recorded for every reportable run. A four-qubit quantum simulator may be CPU-bound even if CNN extraction uses a GPU; measure this empirically and record device transfers.

Recommended software: **Python, PyTorch, TorchVision, PennyLane, NumPy, Pandas, Pillow, OpenCV, Albumentations, scikit-learn, SciPy, Matplotlib, tqdm, PyYAML, imagehash and pytest**. Use the tested version set in `requirements.txt` (Python 3.11/3.12; `torch==2.10.0`, `torchvision==0.25.0`, `pennylane==0.45.1`, plus scikit-image and kagglehub) instead of blindly installing the latest of everything. After the environment passes testing, save `pip freeze` output and `python --version` with every run.

### 4.2 Minimal environment-check cell (illustrative executable Python)

```python
import sys, platform, torch
import torchvision
import pennylane as qml
import sklearn
print("Python", sys.version)
print("OS", platform.platform())
print("torch", torch.__version__, "torchvision", torchvision.__version__)
print("PennyLane", qml.__version__, "scikit-learn", sklearn.__version__)
print("CUDA available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU", torch.cuda.get_device_name(0))
    print("GPU count", torch.cuda.device_count())
```

**Verification:** All imports succeed, model weights can be loaded, a four-qubit circuit can be evaluated and differentiated, and a tiny data batch can be passed through the pipeline. Archive output as `environment_report.txt`.

### 4.3 Version-control discipline

Create a Git repository. Archive each run's Git commit, working-tree status, config, dataset/split checksums, dependency lockfile and environmental metadata. Never commit confidential patient data; respect all dataset licenses and redistribution rules. Public data need not be re-uploaded with the repository when release links and checksums suffice.

## 5. Canonical project folder structure

The canonical tree is defined once, in `master.md` §10.2, and `master.md` §4.3 maps the current unassembled workspace onto it. The paths this document relies on are:

```text
TFBI-HQML/
├── config.yaml                     # all protocol values (Supporting File 02)
├── requirements.txt                # pinned environment (Supporting File 01)
├── src/tfbi_hqml/                  # Component 05: settings, data, models, losses,
│                                   #   metrics, train, evaluate, clinical_info
├── tests/                          # Component 05 tests
├── data/
│   ├── raw/brisc2025/              # pristine release, never modified
│   ├── audit_output/               # audit_brisc.py screening outputs
│   ├── manifests/03_dataset_audit.csv
│   └── splits/brisc_grouped_v1.csv # + .csv.sha256 + .summary.json
├── experiments/
│   ├── manage_experiments.py       # init/preflight/prepare/sync/approve/summary
│   ├── experiment_plan.csv, experiment_registry.csv
│   └── runs/<run_id>/              # one directory per run (§18)
├── results/                        # build_results.py, metrics/, predictions/,
│                                   #   confusion_matrices/, figures/, statistics/
└── docs/                           # Documents 01–06
```

Use relative paths in the repository. A notebook may call the command-line training script; the definitive training logic must not exist only in notebook cells that can be executed out of order.

## 6. BRISC acquisition, inventory and mask verification

### 6.1 Acquire BRISC responsibly

1. Obtain the official BRISC release from the documented dataset publisher and retain its release/version information [1].
2. Preserve original files and the `manifest.csv` / JSON metadata if provided; do not overwrite JPEG images during cleaning.
3. Record hashes of downloaded archives and extracted images.
4. Confirm published classification counts and segmentation image–mask pair counts against local inventory. Differences are **audit findings**, not reasons to change counts in the manuscript without explanation.
5. Make class and imaging-plane frequency tables **from actual local inventory**.

**Critical distinction:** BRISC's **6,000 classification images** and **4,793 segmentation image–mask examples** are presented as separately organized tasks. Match a segmentation image to its own mask using the official manifest's `linked_image` and verified image geometry. A segmentation image must **not** be assumed identical to a classification image based only on a similar name or class label. If cross-task identities are uncertain, require additional trustworthy evidence or keep the cohorts separate [1].

### 6.2 Required image inventory schema

The inventory is the 34-column audit ledger `03_dataset_audit.csv` written by `generate_03_dataset_audit.py`; Document 03 §5.2 lists its columns by group. The fields this document depends on are:

| Field (actual column) | Description |
|---|---|
| `relative_path` | Stable path within the recorded release; becomes `sample_id` in the split manifest |
| `dataset`, `dataset_version`, `original_split` | Provenance |
| `file_sha256`, `decoded_pixel_sha256` | Identification and exact-duplicate screening |
| `class_label`, `mri_plane` | Verified labeling context (class IDs 0–3 from §1.2) |
| `image_width`, `image_height`, `image_integrity_status` | Input integrity |
| `mask_candidate_path`, `mask_file_sanity_status`, `cross_task_mask_linkage_status` | Mask validity |
| `source_patient_id`, `patient_identity_status` | Provenance/grouping if known |
| `duplicate_group_id`, `duplicate_candidates_needing_review` | Identity graph |
| `final_split`, `final_split_approved`, `audit_review_status`, `review_notes` | Eligibility and leakage protections |

`cross_task_mask_linkage_status` starts as `UNVERIFIED_SAME_SCAN`; only `VERIFIED_SAME_SCAN` links (with a sanity status of `VERIFIED_VALID` or `AUTO_SANITY_PASS`) become `mask_supervision_eligible=true` in the manifest. Only a verified annotation for the **same image** may supervise its attention map; classification examples without such a mask contribute the classification term but not the mask term.

### 6.3 Sample admission rule

Admit an image to a training cohort only if its source, class/label trustworthiness and final identity group are documented. Admit a mask term only when the image–mask pair is verified, valid, aligned, nonempty where appropriate and assigned to training. Keep segmentation-task auxiliary labeled samples available to **every** compared model's classification cohort if you include them as labeled training examples. No mask supervision or segmentation-task images from locked evaluation identity groups are permitted in training.

## 7. Duplicate and patient-leakage detection

Run these checks before constructing final splits; the prior audit starter package is a starting aid, **not** a guarantee of completeness.

1. **Exact bytes:** SHA-256 of the original file.
2. **Exact decoded content:** hash normalized decoded pixels to detect differing file encodings.
3. **Near duplicates:** perceptual hash candidates; set thresholds from a reviewed candidate sample, not an unsupported universal cutoff.
4. **Geometric transforms:** compare candidate flips, 90° rotations, resizing and moderate crop/translation effects. Do not automatically declare every anatomically similar MRI identical.
5. **Metadata/patient links:** recover subject identities from trustworthy original-source records when possible, even for visually different slices.
6. **Human review:** inspect borderline pairs and contradictory-label groups. Record reviewer, decision and evidence.
7. **Identity graph:** make edges for confirmed duplicate and verified same-patient relationships; connected components become indivisible split groups.

### 7.1 Leakage report template

| Indicator | Actual count/value | Status |
|---|---|---|
| Classification images inventoried | `PENDING` | NOT RUN |
| Segmentation images inventoried | `PENDING` | NOT RUN |
| Valid image–mask pairs | `PENDING` | NOT RUN |
| Cross-task verified identities | `PENDING` | NOT RUN |
| Exact duplicate pairs/clusters | `PENDING` | NOT RUN |
| Near-duplicate candidates reviewed | `PENDING` | NOT RUN |
| Confirmed transform-related clusters | `PENDING` | NOT RUN |
| Conflicting-label clusters quarantined | `PENDING` | NOT RUN |
| Patient-linked groups recovered | `PENDING` | NOT RUN |
| Confirmed groups crossing publisher split | `PENDING` | NOT RUN |
| Confirmed groups crossing final split | Must equal **0** | NOT RUN |
| Unresolved possible patient overlap | `PENDING` | NOT RUN |

An audit passing the image-identity checks supports **duplicate-group disjointness**, not universal **patient-level independence** where patient identifiers are missing. This must be disclosed in the paper even if automated checks find no overlaps.

## 8. Frozen partition protocol and manifests

**Primary internal target:** approximately **4:1:1** train/validation/locked test by *classification-image counts* (about 66.7%, 16.7%, 16.7%). Allocate **whole identity groups**, so final counts are not forced to exact percentages. Initial split seed: `20261105`. Where possible, stratify by class and monitor imaging plane and source. Record any failure to achieve usable class balance.

Generate the real manifest `data/splits/brisc_grouped_v1.csv` with `generate_04_data_splits.py` from the approved ledger. Its 22 columns are fixed by the generator:

```csv
sample_id,relative_path,dataset,dataset_version,class_label,mri_plane,original_split,final_split,leakage_group_id,duplicate_group_id,source_patient_id,patient_identity_status,file_sha256,decoded_pixel_sha256,verified_mask_path,mask_supervision_eligible,cross_task_mask_linkage_status,split_seed,split_version,audit_review_status,reviewer,review_date
# REAL DATA ROWS ARE ADDED ONLY AFTER RUNNING THE AUDIT
```

The generator also writes `brisc_grouped_v1.csv.sha256` and `brisc_grouped_v1.summary.json`. Additionally save the exclusion ledger, duplicate-cluster decisions and class × plane × source summaries. Use a validation partition only for tuning, early stopping and calibration. The test partition is available to the identity audit but **not** to iterative performance-based model selection.

### 8.1 Acceptance assertions

```python
# Illustrative assertions on data/splits/brisc_grouped_v1.csv (actual column names).
# generate_04_data_splits.py and manage_experiments.py preflight enforce the same rules.
df = pd.read_csv("data/splits/brisc_grouped_v1.csv", dtype=str, keep_default_na=False)
assert set(df["final_split"]) <= {"train", "validation", "test"}
assert (df["audit_review_status"].str.upper() == "APPROVED").all()
for key in ["leakage_group_id", "duplicate_group_id", "source_patient_id",
            "file_sha256", "decoded_pixel_sha256"]:
    linked = df[df[key] != ""]
    assert linked.groupby(key)["final_split"].nunique().max() <= 1, key
assert not df["sample_id"].duplicated().any()
assert set(df["class_label"]) <= {"glioma", "meningioma", "pituitary", "no_tumor"}
```

These are necessary checks, not proof of complete independence; manual review and provenance documentation remain essential.

### 8.2 When cross-task masks cannot be linked

**Fallback A (preferred):** identify segmentation-task images with reliable class labels and valid masks, and add eligible, group-disjoint examples to the **training** classification cohort of **every** M1–M8 variant. Preserve a common labeled cohort.  
**Fallback B:** use segmentation-task images for auxiliary mask-only learning and separately document the supervision asymmetry; the classification training cohort and comparison must still be controlled.  
**Fallback C:** if usable annotated cases are insufficient, execute a documented protocol amendment, narrow the paper to classical/quantum classification without mask-based N1, and **do not claim the originally proposed N1 novelty**.

## 9. Deterministic input pipeline

### 9.1 Processing and shape contract

1. Read a raw JPEG and preserve the original unchanged.
2. Convert to single grayscale if needed, recording any unexpected channel layouts.
3. Resize to fit inside 224×224 **without distorting aspect ratio**; pad using a predefined constant/background policy.
4. For the pretrained CNN, repeat grayscale into three channels; normalize using the explicitly recorded ImageNet statistics (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) after mapping pixels to `[0,1]`.
5. For a **verified paired mask**, use the exact same geometry and padding, nearest-neighbor interpolation, binary thresholding, and post-transform integrity checks.
6. Resize supervision masks to the attention feature-map resolution with nearest-neighbour sampling. If a small positive lesion vanishes, skip that sample's mask term, log it, and report the count (`config.yaml` `skip_and_log_mask_if_empty_after_downsampling`).
7. The `Dataset.__getitem__` contract must return image, class label, stable file/group IDs, plane/source and optional mask with a boolean mask-eligibility flag.

**Do not copy TorchVision's default center-crop inference recipe silently:** it may remove peripheral lesions. We deliberately use aspect-preserving letterbox input, and apply that same documented pipeline across all three backbones. TorchVision's official weight APIs remain the source of exact pretrained-weight identifiers [5].

### 9.2 Training augmentation versus N1 perturbation

**Standard augmentation:** modest, label-preserving rotations (±5°), translation up to 3%, brightness/contrast jitter up to ±0.10 and Gaussian noise σ ≤ 0.01 on `[0,1]`; use training only. Horizontal/vertical flips and crops are disabled (enabling them would be a protocol amendment). Apply geometric transformations identically to image and mask. Validate plausibility using image/mask overlay review.

**N1 protected perturbation:** only on **eligible mask-verified training tumor images**, on the `[0,1]` image before ImageNet normalization. Create a softly dilated protection region around the annotated lesion (starting radius ~12 px at 224×224) and apply the perturbation \(\mathcal P\) (mild intensity/contrast change plus small Gaussian noise) outside that region. Do **not** claim that every non-lesion pixel is unimportant: edema, mass effect and other relevant tissue can lie outside the annotated mask. Audit transform validity and record accepted/rejected perturbations. Maskless images and no-tumor images still train under ordinary cross-entropy; they do not receive fabricated tumor masks.

### 9.3 Sample-level record at training time

```text
image: float32 [3,224,224]
label: integer 0..3 OR missing for auxiliary mask-only stream
mask: float32 [1,224,224] OR zero-filled placeholder with mask_valid=false
mask_valid: bool (not inferred from mask sum alone)
class_valid: bool
pair_perturbation_valid: bool
sample_id: str
leakage_group_id: str
final_split: train/validation/test
plane: ax/co/sa/unknown
source: original source collection, if recoverable
```

A placeholder tensor is used only for batch collation; **mask_valid=false ensures it never becomes a training target**.

## 10. CNN backbone implementation

The model must expose the **last convolutional spatial feature map** rather than the final pretrained classification logits. Expected example feature-channel counts for standard TorchVision variants (confirm at runtime):

| Backbone | Pretrained-weight identifier (pin explicitly) | Expected final channels | Example spatial output at 224×224 |
|---|---|---:|---|
| ResNet-50 | `ResNet50_Weights.IMAGENET1K_V2` | 2048 | approximately 7×7 |
| EfficientNet-B0 | `EfficientNet_B0_Weights.IMAGENET1K_V1` | 1280 | approximately 7×7 |
| MobileNetV2 | `MobileNet_V2_Weights.IMAGENET1K_V2` | 1280 | approximately 7×7 |

These tensor dimensions are expected architecture properties, not experimental performance measurements; verify with forward-pass tests in the installed package versions. Do not use the mutable `DEFAULT` weights alias for reproducible publication unless the resolved concrete version is recorded.

For a feature map \(F\in\mathbb{R}^{B\times C\times H\times W}\), apply a trainable `Conv2d(C,1,1)` attention-logit head \(U\), followed by \(A=\sigma(U)\). Compute global pooling \(G\), normalized attention-weighted pooling \(T\), and mean attention mass \(\rho\); concatenate \(z=[G,T,\rho]\in\mathbb{R}^{2C+1}\). The **global feature path** is retained even when a tumor-focused attention loss is active, preserving context needed for the dataset's non-tumorous class.

Every reportable run starts with a 5-epoch frozen-backbone warm-up (Stage A) and then unfreezes the same terminal backbone blocks in classical and quantum comparisons (Stage B), within the 50-epoch maximum (`config.yaml` `frozen_backbone_warmup_epochs_initial`). Document frozen BatchNorm behavior explicitly.

## 11. Four-angle bottleneck, VQC and matched classical head

Project pooled features through the **same topology** to four bounded rotation angles:

\[
a(x)=\pi\tanh(W_bz+b_b)\in[-\pi,\pi]^4.
\]

### 11.1 Initial quantum circuit

- Four wires in state \(|0000\rangle\).
- One `RY` angle-encoding layer of the four input features.
- Two entangling layers, each with three learnable Euler-angle rotations per wire, and a defined four-CNOT ring.
- Total trainable circuit rotation angles: \(2\times4\times3=24\), excluding bottleneck and final classifier.
- Four measured \(\langle Z_j\rangle\) expectations, producing a bounded four-vector \(h_q\).
- Final linear \(4\rightarrow4\) logits head; use cross-entropy on logits.
- Simulator `default.qubit`, `shots=None` initially. Finite-shot tests and real hardware experiments are separate, optional studies.

Use the exact circuit gate ordering recorded in Document 04, and verify the implemented `StronglyEntanglingLayers` decomposition matches that declaration; otherwise publish the actual circuit sequence instead of mismatched mathematics. PennyLane's `TorchLayer` expects a QNode with an `inputs` argument and `weight_shapes` for its trainable parameters [4]. In this circuit the four final-layer \(R_Z\) angles cannot affect the Pauli-Z readout and receive zero gradient (Document 04 §8.1).

### 11.2 Quantum integration pseudocode (tested only after implementation)

```python
# Illustrative construction, NOT evidence the TFBI-HQML code has been executed.
import pennylane as qml
import torch

n_qubits, n_layers = 4, 2
dev = qml.device("default.qubit", wires=n_qubits)  # analytic mode: no shots set

@qml.qnode(dev, interface="torch", diff_method="best")
def circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
    # ranges=[1, 1] gives the nearest-neighbour CNOT ring in both layers; the
    # template default would use range 2 in layer 2 (0->2, 1->3, 2->0, 3->1).
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits), ranges=[1, 1])
    return [qml.expval(qml.PauliZ(j)) for j in range(n_qubits)]

weight_shapes = {"weights": (n_layers, n_qubits, 3)}
quantum_head = qml.qnn.TorchLayer(circuit, weight_shapes)
# Follow with a separate torch.nn.Linear(4, 4) in the full classifier.
# Compare circuit drawing/decomposition with the intended 4-CNOT ring.
```

**Important:** This code is a starting sketch; installed PennyLane version, entangler behavior, gradient backend, device placement and batching must all pass tests. It should not be presented as a completed implementation.

### 11.3 Classical heads

**Matched classical 24-parameter four-dimensional transform:**

\[
h_c(a)=\tanh(Wa+b+d\odot a),\quad W\in\mathbb{R}^{4\times4},\; b,d\in\mathbb{R}^4.
\]

This has 16+4+4 = **24 trainable representation parameters**, matching the VQC's 24 rotation angles, and also receives its own four-logit linear output layer. Matching counts is useful but **does not guarantee matched expressivity or compute**. Add a stronger nonlinear `4→16→4` classical MLP as a secondary reference. Both classical and quantum models receive the identical feature bottleneck, CNN architecture, loss eligibility and tuning budget for the same comparison.

## 12. N1 loss implementation — operational specification

Let \(C_B\) be labeled examples, \(M_B\) examples with verified masks that stay nonempty on the attention grid, and \(S_B\) labeled, mask-verified examples with approved protected perturbations at input resolution. Empty eligibility sets contribute a differentiable zero scalar on the correct device, never a division by zero.

### 12.1 Classification CE

\[
\mathcal L_{\mathrm{cls}}=
\frac{1}{|C_B|}\sum_{i\in C_B}\mathrm{CE}(\ell(x_i),y_i)
+\gamma\frac{1}{|S_B|}\sum_{i\in S_B}\mathrm{CE}(\ell(\tilde x_i),y_i),
\]

with a term omitted when its eligible set is empty; initial \(\gamma=0.5\) for consistency-enabled variants. Add an **augmentation-CE-only control** to separate augmentation benefits from explicit consistency regularization.

### 12.2 Attention supervision

\[
\mathcal L_{\mathrm{mask}}=
\operatorname{mean}_{i\in M_B}\big[
\mathrm{BCEWithLogits}(U_i,\bar m_i)
+1-\frac{2\sum A_i\bar m_i+\varepsilon}{\sum A_i+\sum\bar m_i+\varepsilon}
\big].
\]

Resize masks carefully, apply the loss to valid tumor images only, and skip missing or unverifiable masks. The primary protocol **does not** apply an assumed empty-mask penalty to the `no_tumor` class.

### 12.3 Background-consistency term

With \(\bar p=(p(x)+p(\tilde x))/2\):

\[
\mathcal L_{\mathrm{bg}}=
\operatorname{mean}_{i\in S_B}\left[
D_{\mathrm{JS}}\big(p(x_i),p(\tilde x_i)\big)
+\eta\frac{\|h(x_i)-h(\tilde x_i)\|_2^2}{4}
\right],
\]

where \(h\) is the four-dimensional measured quantum vector **or** four-dimensional learned classical vector. Use stabilized log probabilities in JS divergence; check gradient finiteness.

### 12.4 Combined objective and initial parameter values

\[
\boxed{\mathcal L_{\mathrm{N1}}=
\mathcal L_{\mathrm{cls}}+\lambda_m\mathcal L_{\mathrm{mask}}+\lambda_b\mathcal L_{\mathrm{bg}}.}
\]

| Parameter | Starting value | Status |
|---|---:|---|
| \(\lambda_m\) | 0.5 | Validation tuning allowed |
| \(\lambda_b\) | 0.2 | Validation tuning allowed |
| \(\eta\) | 0.1 | Key mechanism ablation includes 0 |
| \(\gamma\) | 0.5 | Same across consistency variants |
| Validation grid | \(\lambda_m\in\{0.1,0.5,1.0\}\), \(\lambda_b\in\{0,0.1,0.2\}\), \(\eta\in\{0,0.1\}\) | Validation data only (`config.yaml`) |
| Protected margin | ~12 px at 224×224 | Must pass review/sensitivity test |
| Dice smoothing | \(10^{-6}\) | Numerical safeguard |

Log unweighted and weighted scalar values, valid-sample counts, and relevant gradient norms for every loss. These starting weights are **not validated optimal values**.

### 12.5 Important implementation correctness tests

- Mask BCE/Dice requires a verified aligned mask that survives downsampling. The protected-view branch checks the separate input-resolution mask and perturbation eligibility.
- A maskless image contributes ordinary CE only.
- No-tumor images are not assigned false empty-tumor annotations.
- `M5/M6` still require verified masks for **protected perturbations**, although their mask-supervision *loss* is off.
- Paired original and perturbed images use the same class label and a logged, controlled random transform.
- The classical and quantum consistency heads use the same four-dimensional representation scale and penalty formula.
- All losses finite on mixed batches and on batches with no eligible mask or paired perturbation records.


## 13. Training implementation: controlled two-stage schedule

### 13.1 Fixed starting hyperparameters

These settings are **starting values**, not claimed optima. Changes must be based only on the training/validation cohorts and recorded in a run configuration. Freeze the selected configuration before inspecting the final test results.

| Setting | Starting protocol | Mandatory recording |
|---|---|---|
| Image input | 224×224 with aspect-ratio preservation | Resampling, interpolation, padding |
| CNN weights | Documented ImageNet-pretrained TorchVision weights | Exact weights enum and version |
| Optimizer | AdamW | Betas, epsilon, weight decay |
| Head LR | 1e-3 initial candidate | Actual selected LR / schedule |
| Fine-tuned backbone LR | 1e-5 initial candidate | Unfrozen layers and per-group LR |
| Weight decay | 1e-4 | Parameter exclusions |
| Effective batch | 16 = microbatch 4 × gradient accumulation 4 | Physical batch, accumulation steps |
| Max epochs | 50 per planned training run, including the warm-up | Actual epochs and stopping event |
| Frozen warm-up (Stage A) | First 5 epochs with the CNN frozen | Unfrozen blocks after warm-up |
| Scheduler | ReduceLROnPlateau | Scheduler settings and LR history |
| Early stopping | 7 epochs, validation macro-F1 | Selection metric and best epoch |
| Seeds | 17, 29, 53 | Seed per run |
| Precision | Stable float32 for quantum circuit initially | Dtype/device and AMP policy |
| VQC backend | PennyLane `default.qubit`, analytic expectations initially | Version, device, shots |

**Stage A, frozen-encoder warm-up (epochs 1–5 of every run).** Freeze the selected CNN encoder and train only the attention/projection/classification heads; confirm finite gradients, checkpoint restoration, label mapping, and metric calculations. Separate short smoke tests (synthetic data or `--no-pretrained`) go to a separate directory and do **not** count as comparative results.

**Stage B, controlled fine-tuning (remaining epochs).** Unfreeze the same top encoder blocks under each matched classical/quantum comparison, with a low LR. Preserve the same batch assignment, training sample IDs, augmentation policy, and selection criteria wherever practical. If compute prevents full end-to-end VQC fine-tuning, predeclare a frozen-feature experiment and describe its narrower scope; do not compare frozen quantum features against fully fine-tuned classical networks as if matched.

### 13.2 Training loop pseudocode

```python
for run in pre_registered_runs:
    seed_everything(run.seed)
    model = build_model(run.backbone, run.head, run.loss_flags)
    optimizer, scheduler = configure_optimization(model, run)
    best_val_macro_f1, best_epoch = float('-inf'), None

    for epoch in range(run.max_epochs):                    # 50, including warm-up
        model.train()
        configure_backbone_stage(model, optimizer, run, epoch)
        # Preserve frozen blocks' normalization state after model.train().
        train_loader = train_loader_for_frozen_manifest(run)
        for window in accumulation_windows(train_loader, run.accumulation_steps):
            optimizer.zero_grad(set_to_none=True)
            for batch in window:
                loss = training_step(batch, model, **run.loss_settings)  # Doc. 04 §14
                assert torch.isfinite(loss)
                (loss / len(window)).backward()
            if run.gradient_clip_norm is not None:
                clip_grad_norm_(model.parameters(), max_norm=run.gradient_clip_norm)
            optimizer.step()

        val = evaluate_deterministically(model, val_loader)
        scheduler.step(val.macro_f1)                        # ReduceLROnPlateau(mode="max")
        log_epoch_metrics(run, epoch, val)                  # -> history.json
        if val.macro_f1 > best_val_macro_f1:
            best_val_macro_f1, best_epoch = val.macro_f1, epoch
            save_checkpoint(model, optimizer, run, epoch)   # -> best.pt
        if epoch - best_epoch >= run.patience:              # 7
            break

    verify_checkpoint_and_export_validation_predictions(run)

# Evaluate the locked test data only after all training choices are frozen.
```

The example averages microbatch losses within each accumulation window, including the final partial window. This can differ from computing a single eligible-sample mean over all 16 images when eligibility varies. Declare the actual reduction and final-batch policy and use them in every matched run. Ensure newly unfrozen parameters enter an optimizer group with the recorded backbone LR. The clipping setting is optional and must be recorded if used. Use deterministic validation transforms and evaluation mode.

### 13.3 Training interruption and resumption

Checkpoints must record model weights, optimizer/scheduler states, epoch, RNG states where recoverable, run configuration, dataset manifest hashes and package versions. Restarts should not mix different split versions. Track device out-of-memory events, cancelled runs, and failed seeds rather than silently excluding them.

## 14. Eight-model factorial ablation plan

For each of **ResNet-50, EfficientNet-B0 and MobileNetV2**, run the eight planned conditions with the same data eligibility and training policy. The model naming convention must be immutable.

| Variant | Head | Mask BCE/Dice | Background + representation consistency | Purpose |
|---|---|---|---|---|
| M1 | Classical | Off | Off | No-regularizer control |
| M2 | Quantum | Off | Off | Quantum-only control |
| M3 | Classical | On | Off | Mask contribution |
| M4 | Quantum | On | Off | Quantum + mask |
| M5 | Classical | Off | On | Consistency contribution |
| M6 | Quantum | Off | On | Quantum + consistency |
| M7 | Classical | On | On | **Primary matched classical control** |
| M8 | Quantum | On | On | **Proposed full N1** |

**Interpretation safeguard:** "Mask BCE/Dice off" does not permit supplying ground-truth masks at test time. The eligible protected perturbation pairs for M5/M6 are generated from training-time annotations but mask *supervision loss* remains disabled. Record this use of mask information explicitly so an apparent gain is not wrongly described as mask-free learning.

**Primary inferential comparison:** ResNet-50 M8 – ResNet-50 M7 held-out macro-F1. **Key mechanistic comparisons** (project-wide list, `master.md` §8.2): M8–M4 (background objective), M8–M6 (mask objective), M4–M3 and M2–M1 (quantum head under simpler objectives), and the consistency objective against the augmentation-CE-only control (\(\lambda_b=0,\gamma=0.5\)). M7–M3 and M8–M2 are exploratory. Where feasible, compare a standard GAP linear-head baseline outside this eight-way design.

**Planned full-run count:** 3 backbones × 8 variants × 3 training seeds = **72 core training runs**, before pilot runs, circuit sweeps and tuning. The final count must reflect runs actually completed. **Compute reduction plan:** follow `master.md` §11: a 5-epoch ResNet-50 M1 pilot, then a paired ResNet-50 M7/M8 run (seed 17); next scale to the 72-run protocol if resources permit. If curtailed, amend the study aims and report the deviation transparently.

## 15. Quantum-specific ablation and control fairness

Use an explicit factor table rather than an uncontrolled search for the highest test score.

| Quantum factor | Planned candidates | Selection rule |
|---|---|---|
| Number of qubits | Primary: 4; optional sensitivity: 6 | Validation-only selection |
| Variational depth | Primary: 2; sensitivity: 1 and 3 | Training/validation only |
| Entanglement | Fixed documented CNOT pattern; optional ring versus chain | State every gate and order |
| Measurements | Pauli-Z expectation per qubit | Same output convention each run |
| Simulation | Analytic expectation (`shots=None`); optional finite-shot sensitivity | Label simulation versus hardware explicitly |
| Representation loss | `eta=0` and selected positive eta | Isolate representation consistency |

A fair classical comparator should receive **the same projected four-dimensional angle/pre-head input** and produce a **four-dimensional representation** consumed by the same final classifier design, with comparable training budget and representation-consistency loss. Report trainable parameter counts including projection and output layers. Parameter equality is not always possible across circuit and MLP; match as closely as possible and explain differences. Also compare the same frozen/fine-tuned feature-extraction setting.

Record quantum gate count, circuit depth, number of measurements, gradient evaluation method, simulator backend, execution precision, runtime, and whether gradients were computed via backpropagation or parameter shifts. Never infer physical quantum computational speedup from classical simulator timings.

## 16. Evaluation and frozen-test procedure

### 16.1 Before opening the locked test set

Confirm all of the following in a signed or versioned experiment record:

- [ ] Data audit complete and all unresolved overlap risks noted.
- [ ] Train/validation/test sample manifests committed and checksummed.
- [ ] Label mapping, transform versions, masks, and source mappings frozen.
- [ ] Model variants, primary comparison, training seeds and metric definitions frozen.
- [ ] Selection criteria and calibration/abstention tuning rules frozen.
- [ ] Failed pilots and excluded images documented with reasons.
- [ ] Clinical-information rules frozen independently of test outcomes.

### 16.2 Primary and secondary metrics

Use `sklearn.metrics` on **per-sample** predicted class and probability vectors. Report *macro*-averaging explicitly for four-class metrics. Never call a 4×4 confusion matrix "binary TP/TN" without defining a one-versus-rest class.

- **Primary:** macro-F1 on an untouched audited internal test cohort, with ResNet-50 M8–M7 paired effect and uncertainty.
- **Required:** accuracy, balanced accuracy, macro precision, macro recall, class-wise precision/recall/F1/specificity, support, 4×4 confusion matrix.
- **Additional discrimination:** one-versus-rest macro ROC-AUC only where the needed class support exists; state how probabilities and aggregation are defined.
- **Calibration:** multiclass Brier score (raw sum, range 0–2), 15-bin expected calibration error, reliability plot; temperature scaling fit on validation only. These match the `results/` columns `brier`, `ece_15_bins` and `macro_roc_auc_ovr` (`METRICS_DICTIONARY.md`).
- **Selective prediction:** risk–coverage curves, accuracy and macro-F1 conditional on acceptance, and coverage at predeclared thresholds (selected on validation).
- **Representation and robustness:** clean versus lesion-preserving perturbation performance, prediction/representation drift and across-plane/source breakdowns.
- **Explainability:** tumor-mask overlap of attention/attribution maps on eligible masked test images, plus occlusion-based sanity checks and background-failure examples.
- **Resource costs:** parameter counts, peak memory, average and distribution of inference latency, model load time, CPU/GPU type and quantum simulation time.

### 16.3 Statistical uncertainty

For the primary M8–M7 difference, use a **paired bootstrap over patient groups if recoverable, otherwise duplicate groups**, and disclose unresolved subject clustering. Each bootstrap replicate must sample the **same groups for both models**. Use 2,000 replicates and seed 20261105 (`build_results.py compare --iterations 2000 --seed 20261105`; the tool default is 1000). The tool pairs same-seed runs, so compute the difference and its percentile 95% interval for each seed, then report the mean of the three differences; never treat seed predictions on the same sample as independent patients. Correct secondary familywise comparisons or label them exploratory; avoid equating p-value alone with practical relevance.

Where grouping is inadequate, supplement with an explicitly limited descriptive uncertainty analysis rather than claiming patient-level generalizability.

### 16.4 External data

Do not use BDNeuro-MRI for model selection. Before describing it as "external validation", examine the origin of every relevant image source, check known repeats across collections, compare label definitions, and rule out detectable overlap. If independence cannot be established, report **additional-dataset stress testing** rather than clinical external validation. Record scanner/domain and sequence differences when known.

## 17. Results templates — PENDING, not experimental findings

**Important:** All rows in this section are blank templates. There have been no measured model results entered into this document.

### Table R1 — Data audit

| Audit item | Count | Evidence path | Notes |
|---|---|---|---|
| Raw BRISC classification records | PENDING | PENDING | Check release/version |
| Raw BRISC segmentation image-mask pairs | PENDING | PENDING | Validate filenames and image identity |
| Unreadable or corrupted files | PENDING | PENDING | Record file list |
| Exact duplicate clusters | PENDING | PENDING | Hash criteria |
| Near-duplicate candidate clusters | PENDING | PENDING | Threshold and manual adjudication |
| Confirmed cross-class label conflicts | PENDING | PENDING | Document actions |
| Recovered patient groups | PENDING | PENDING | Source traceability |
| Eligible supervised masks matched to classification records | PENDING | PENDING | **Do not presume 4,793 overlap with the 6,000 classification images** |
| Final train/validation/test counts | PENDING | PENDING | List groups and class supports |

### Table R2 — Main model comparison (copy for each backbone)

| Backbone | Variant | Accuracy | Macro precision | Macro recall | Macro F1 | 95% CI | Inference ms/image |
|---|---|---|---|---|---|---|---|
| ResNet-50 | M1 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ResNet-50 | M2 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ResNet-50 | M3 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ResNet-50 | M4 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ResNet-50 | M5 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ResNet-50 | M6 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ResNet-50 | M7 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ResNet-50 | M8 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

Repeat R2 for EfficientNet-B0 and MobileNetV2, or export a combined 24-row table. Include seed-level results as supplemental data rather than reporting a cherry-picked best run.

### Table R3 — Primary inferential comparison

| Contrast | Dataset/split ID | Mean paired Δ macro-F1 | 95% confidence interval | Practical interpretation |
|---|---|---|---|---|
| ResNet-50 M8 − ResNet-50 M7 | PENDING | PENDING | PENDING | PENDING |

### Table R4 — Robustness and selective prediction

| Model | Clean macro-F1 | Perturbed macro-F1 | Change | AURC (risk/coverage) | ECE | Tumor region overlap |
|---|---|---|---|---|---|---|
| Classical N1 / M7 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Quantum N1 / M8 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

### Table R5 — Quantum ablation

| Qubits | Layers | Entanglement | Representation eta | Macro-F1 | Runtime | Notes |
|---|---|---|---|---|---|---|
| 4 | 2 | Predeclared default | 0.1 initial | PENDING | PENDING | Baseline VQC |
| 4 | 2 | Predeclared default | 0 | PENDING | PENDING | No representation alignment |
| 4 | 1 | Predeclared default | Validation selected | PENDING | PENDING | Shallower circuit |
| 4 | 3 | Predeclared default | Validation selected | PENDING | PENDING | Deeper circuit |
| 6 | 2 | Predeclared default | Validation selected | PENDING | PENDING | Optional compute permitting |

### Figure inventory

| Figure ID | Planned figure | Generation source |
|---|---|---|
| F1 | Full data and model architecture diagram | Final code + methods specification |
| F2 | Per-class dataset distributions, audit outcomes, split counts | Frozen audit manifest |
| F3 | Training/validation learning curves | Logged train metrics |
| F4 | Normalized confusion matrices, M7 and M8 | Locked test predictions |
| F5 | Classical vs quantum macro-F1 with CIs across backbones | Result tables and paired bootstrap |
| F6 | Calibration curves and risk–coverage plots | Held-out probabilities and validation thresholds |
| F7 | Lesion masks, attention/attribution maps and failure examples | Eligible image-mask examples |
| F8 | Robustness and circuit-cost tradeoffs | Perturbation and profiler logs |

**No figure should be generated from fabricated values.** Include image IDs and split provenance for illustrated MRI examples; check image licenses before publication.

## 18. Experimental traceability: run IDs, files and manifests

Run IDs are fixed by `experiments/experiment_plan.csv` and validated by `build_results.py`: `<backbone>_<variant>_seed<seed>`, e.g. `resnet50_M8_seed17` (backbones `resnet50`, `efficientnet_b0`, `mobilenet_v2`; variants `M1`–`M8`; seeds 17/29/53). The split and config hashes are stored inside `run_spec.json`, not in the ID. Each run directory holds:

```text
experiments/runs/<run_id>/
  run_spec.json                     # written by manage_experiments.py prepare (config + manifest SHA-256)
  best.pt                           # best-validation checkpoint (trainer)
  history.json                      # per-epoch history (trainer)
  best_validation_metrics.json      # trainer
  best_validation_predictions.csv   # trainer
  environment.txt, notes.md         # pip freeze, hardware, reviewer notes (add manually)
```

After human approval, `results/build_results.py import` copies verified predictions and derived outputs into `results/{metrics,predictions,confusion_matrices,figures}/<split>/`. Locked-test outputs from `tfbi_hqml.evaluate` go to `results/final_<model>/` only after the test gate opens.

**Required per-image prediction schema** (checked by `build_results.py`): `sample_id, group_id, y_true, y_pred, p_glioma, p_meningioma, p_pituitary, p_no_tumor`, where `group_id` equals the manifest `leakage_group_id`, `y_true`/`y_pred` are class IDs 0–3, probabilities sum to 1, and `y_pred` is their argmax. Extra columns such as `mask_valid`, `confidence`, `abstained` and `run_id` may be added.

Do not include patient names, raw identifiers or identifying clinical metadata in a public repository. If clinically sensitive source data exist, maintain a de-identified, access-controlled dataset manifest. Link all outputs to the exact software revision, and create a release tag for the final manuscript.

Use the [master guide](master.md#11-exact-execution-workflow-and-commands) for wrapper paths and the full import command. Run any shortened feasibility pilot outside the registry and reserve the listed run IDs for the configured study.

### Reproducibility commands for the assembled layout

```bash
# Audit and split (Supporting Components 03 and 04)
python brisc_audit_starter/audit_brisc.py --root data/raw/brisc2025 --out data/audit_output --phash-radius 6
python generate_03_dataset_audit.py --audit-dir data/audit_output --out data/manifests/03_dataset_audit.draft.csv --version RELEASE_ID
# Preserve the draft. Save approved rows to 03_dataset_audit.csv after review.
python generate_04_data_splits.py --audit data/manifests/03_dataset_audit.csv --out data/splits/brisc_grouped_v1.csv --split-version brisc_grouped_v1 --seed 20261105
# Tracking and training (Components 06 and 05)
python experiments/manage_experiments.py preflight --manifest data/splits/brisc_grouped_v1.csv --data-root data/raw/brisc2025 --verify-hashes
python experiments/manage_experiments.py prepare --run-id resnet50_M1_seed17 --config config.yaml --manifest data/splits/brisc_grouped_v1.csv --data-root data/raw/brisc2025 --verify-hashes
python -m tfbi_hqml.train --config config.yaml --manifest data/splits/brisc_grouped_v1.csv --data-root data/raw/brisc2025 --backbone resnet50 --variant M1 --seed 17 --verify-hashes --run-dir experiments/runs/resnet50_M1_seed17
python experiments/manage_experiments.py sync --run-id resnet50_M1_seed17 --config config.yaml --manifest data/splits/brisc_grouped_v1.csv
# Import the reviewed validation artifacts using master.md §11 Stage E, then compare the matching M7/M8 runs.
python results/build_results.py compare --quantum-run-id resnet50_M8_seed17 --classical-run-id resnet50_M7_seed17 --split validation --iterations 2000 --seed 20261105
```

The audit, split, tracker and results scripts exist in this workspace. The `tfbi_hqml.train`/`tfbi_hqml.evaluate` modules belong to Component 05, which is not present here; confirm their flags with `--help` once it is installed. None of these commands has been executed on BRISC. When implementing them, keep arguments explicit and fail loudly if a manifest or checksum is wrong.

## 19. Clinical-information module: implementation and evaluation

The four MRI labels are **not** treatment-eligibility labels. Implement a curated educational retrieval module (working name EGTTIS) with a structured table rather than a medication recommendation model. It should provide general information only and should not select a medicine, drug regimen or dosage for the uploaded MRI.

### Clinical knowledge-base record

The record uses the single project-wide schema from Document 01 §15.3:

```json
{
  "record_id": "GLI-001",
  "category": "glioma",
  "scope_or_subtype": "adult diffuse glioma",
  "clinical_claim": "General, source-grounded summary to be written after verification",
  "source_title": "EANO guidelines on the diagnosis and treatment of diffuse gliomas of adulthood",
  "publisher": "Nature Reviews Clinical Oncology",
  "source_url_or_doi": "https://doi.org/10.1038/s41571-020-00447-z",
  "publication_or_update_date": "VERIFY_ON_CURATION",
  "review_date": "PENDING",
  "supporting_location": "PENDING",
  "required_clinical_variables": ["pathology", "tumor grade", "molecular testing", "clinical assessment"],
  "source_stated_caveats": "PENDING",
  "restriction": "general_education_only",
  "requires_clinician": true,
  "reviewer_status": "PENDING"
}
```

This is an **illustrative schema**, not a completed clinical entry. For meningioma, use reputable specialist guidelines covering observation/surgery/radiotherapy [8], and for pituitary lesions start from the Pituitary Society incidentaloma consensus [11] plus suitable endocrine/neurosurgical guidance. Include a separate no-tumor policy that does not assert the brain is healthy. Clinical citations need exact supporting passages and review dates.

### Display rules

1. Do not show patient-specific medicine, drug dosage, treatment eligibility, or a treatment decision based on the MRI class.
2. If classification confidence is below the *validation-selected* threshold, display uncertainty and advise qualified clinical review without categorically assigning a tumor class.
3. For any confidently classified tumor class, display cited general clinical information, required follow-up/confirmatory assessment, and a statement that MRI image classification alone is insufficient to choose treatment.
4. A user request for medication should trigger an explicit limitation statement and offer relevant educational context, not a prescription.
5. Log the source ID/version and policy decision for every generated information display during evaluation.

### Clinical module evaluation plan

Predefine 80 cases (20 per class), including uncertain predictions, ambiguous prompts and missing information. The reviewers should assess factual support, citation traceability, unsupported recommendations, missing-clinical-data warnings and uncertainty handling. Separate programmatic checks from clinician assessment; if no clinical expert is involved, disclose that limitation.

| Clinical endpoint | Goal before deployment claims | Measured outcome |
|---|---|---|
| Cited clinical claims | Every substantive clinical claim has a verified source | PENDING |
| Unsupported individualized prescription | Target: 0 occurrences in test suite | PENDING |
| Correct missing-data warning | Predeclare evaluation threshold | PENDING |
| Correct uncertainty abstention | Predeclare evaluation threshold | PENDING |
| Expert evaluation | Recommended, if qualified reviewer available | PENDING |

**A zero-event result in a small test set would not prove clinical safety**; this module remains an educational research prototype.

## 20. Quality assurance and test plan

### Unit tests

**Existing in this workspace (synthetic data only):** `experiments/tests/test_experiment_tracker.py` (8 tests) and `TFBI_HQML_Results_07/tests/test_results_pipeline.py` (8 tests). Component 05 reports a `tests/test_pipeline.py` that is not present here. The test names below are the **planned** model-level suite; they do not exist yet unless Component 05 already provides equivalents.

- `test_label_mapping`: labels, probabilities and report ordering match the single canonical map.
- `test_resize_image_and_mask`: all geometry transforms keep masks aligned; masks remain discrete.
- `test_mask_missing`: classification loss works for examples without masks; mask loss contribution is zero by eligibility, not by fake empty annotation.
- `test_no_tumor`: no-tumor images do not receive fabricated tumor masks.
- `test_attention_shapes`: spatial attention shape aligns with CNN feature map and output dimensions.
- `test_vqc_shapes_and_gradients`: four-angle input; four measured outputs; finite parameter and input gradients.
- `test_classical_comparator`: same bottleneck and four-dimensional representation contract.
- `test_bg_perturb`: protected lesion region is preserved and perturbation is logged.
- `test_split_disjointness`: exact/verified near-duplicate clusters and known subjects never cross splits.
- `test_metrics`: compare against small known-label probability matrices with hand-verified expected macro scores.

### Integration tests

- One minibatch through the complete classical pipeline and the complete simulated VQC pipeline.
- A mini training job over a tiny synthetic or controlled fixture dataset; verify checkpoint and resume.
- Roundtrip export/reload and identical logits within declared numerical tolerance.
- Intentional corrupt image, invalid mask and manifest checksum mismatch must fail or quarantine with traceable logs.
- Run the clinical information policy against cases that ask explicitly for medication.

### Data governance

Review dataset license and consent terms, avoid publishing identifiable scans without authorization, cite dataset creators, and keep raw images outside the public code repository when redistribution is not permitted.

## 21. Common failure modes and how to handle them

| Failure | What to do | What not to do |
|---|---|---|
| Segmentation image cannot be confidently matched to classification record | Keep as separate provenance group; consider separate mask-supervision pretraining with isolation controls | Join by class and approximate filename alone |
| Duplicate groups reduce available sample size | Freeze justified group split; report reduced counts | Put a duplicate across train/test to restore target proportions |
| Potential same-patient overlap without IDs | State grouping limit, seek source IDs and external dataset | Claim patient-independent validation |
| VQC simulator too slow | Run predeclared smaller pilot/frozen-feature variant and narrow conclusions | Replace quantum test with arbitrary post-hoc best subset |
| Quantum head performs worse | Report negative result and computational cost | Hide the comparator or claim quantum advantage |
| Mask-guided attention hurts no-tumor recall | Inspect class-wise errors, ablate mask weights on validation | Overwrite no-tumor labels or tune on test |
| Background modifications distort diagnosis | Reject perturbation, tighten protected region and intensity policy | Keep invalid perturbations to improve a headline metric |
| Source clinical guideline updated | Record version/date and re-review statements | Present old generalized advice as personalized care |
| Insufficient compute for 72 runs | Reduce scope with explicit protocol amendment | Pretend the full ablation was completed |

## 22. Manuscript-ready reporting checklist (to complete, not to claim)

- [ ] Dataset version and source attribution; license and acquisition details.
- [ ] Original and final sample counts by class and partition.
- [ ] Mask-matching verification and cohort/overlap description.
- [ ] All exclusion reasons and data-leakage audit evidence.
- [ ] Primary hypothesis, model contrasts and analysis plan defined before test opening.
- [ ] Architecture figure and exact CNN/VQC implementation details.
- [ ] Loss definitions, eligibility rules and validated perturbation examples.
- [ ] Compute environment, optimizer, seeds, stopping and tuning procedure.
- [ ] All 24 configurations or transparent account of deviations.
- [ ] Macro-F1, class metrics, 4×4 confusion matrices, paired uncertainty.
- [ ] Ablation and explanation/robustness analyses with failure cases.
- [ ] Quantum-versus-classical time, parameter and circuit-resource comparison.
- [ ] Clinical knowledge-base citations and evaluation limitations.
- [ ] Code, pseudocode, frozen manifests and reproducibility statement.
- [ ] CLAIM 2024 and selected IEEE venue's reporting/AI-disclosure rules checked.

## 23. Final go/no-go decision gates

| Gate | Proceed only when |
|---|---|
The labels below are the §3 gates (G0–G7), summarized as go/no-go decisions.

| Gate (§3) | Proceed only when |
|---|---|
| G0 — Data accepted | Corruption, masks, duplicate groups and provenance audit reviewed; partitions frozen |
| G1 — Classical baselines accepted | ResNet-50 baseline reproducible, metrics/plots/exports verified |
| G2–G3 — N1 losses accepted | Attention, mask and perturbation objectives pass tests; no test-set tuning |
| G4 — Quantum implementation accepted | VQC gradients, numerical stability, output and classical fairness checks pass |
| G5–G6 — Study accepted | Predeclared comparison and uncertainty analysis completed with test set protected |
| G7 — Manuscript-ready | All claimed results trace to artifacts; sources and clinical limits reviewed |

**At the time of preparing this document, none of G0–G7 has been demonstrated on the actual BRISC data.**

## 24. Reference and source-traceability notes

Use numbered citations in the IEEE manuscript; verify bibliographic metadata against the original publications before submitting. The following are key source starting points for this *implementation* manual rather than a substitute for the 31-entry reviewed literature matrix in Document 02.

1. BRISC dataset article, *Scientific Data* (2026), DOI: [10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y). Dataset counts, task separation and metadata limitations.
2. BDNeuro-MRI, version 9, Mendeley Data: [zwr4ntf94j/9](https://data.mendeley.com/datasets/zwr4ntf94j/9). Candidate independent-source test; verify release metadata and overlaps.
3. *Does the Quantum Layer Help? A Leakage-Aware Benchmark of Hybrid Quantum–Classical Models for Brain Tumor MRI Classification*, *Diagnostics* (2026), [DOI: 10.3390/diagnostics16213485](https://doi.org/10.3390/diagnostics16213485). Comparator and leakage-aware design context.
4. PennyLane documentation, [TorchLayer](https://docs.pennylane.ai/en/stable/code/api/pennylane.qnn.TorchLayer.html) and [default.qubit](https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.default_qubit.DefaultQubit.html). Verify installed-version behavior before implementation.
5. PyTorch / TorchVision official docs: [PyTorch](https://pytorch.org/docs/stable/index.html), [TorchVision models](https://pytorch.org/vision/stable/models.html). Record architecture and weights enums.
6. Scikit-learn classification metrics: [classification_report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html), [confusion_matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html).
7. European Association of Neuro-Oncology diffuse glioma guideline: [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7904519/). Clinical information context, not patient-specific drug-selection data.
8. EANO meningioma guideline: [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8563316/). General information context.
9. CLAIM 2024 medical-imaging reporting guidance: [RSNA CLAIM](https://pubs.rsna.org/page/ai/claim). Check the checklist associated with the final venue.
10. IEEE conference manuscript guidance: [IEEE Author Center](https://conferences.ieeeauthorcenter.ieee.org/). Verify current target-conference format, reporting, and disclosure requirements.
11. M. Fleseriu *et al.*, Pituitary incidentaloma consensus, *Nature Reviews Endocrinology*, 2025, DOI: [10.1038/s41574-025-01134-8](https://doi.org/10.1038/s41574-025-01134-8). Educational context for the pituitary class; scope limited to incidental sellar lesions.

BibTeX keys for entries 1–11 are listed in `08_REFERENCES_README.md`. The CNN backbones (§10) are cited in Documents 04 and 06 (`He2016ResNet`, `Tan2019EfficientNet`, `Sandler2018MobileNetV2`); temperature scaling (§16.2) is `Guo2017Calibration`.

---

## Document control / sign-off

| Item | Value |
|---|---|
| Document | `05_Implementation_and_Experimental_Results.md` |
| Version | 1.0 — **protocol and results templates only** |
| Research design | Defined, pending empirical validation |
| BRISC audit | NOT RUN |
| CNN/VQC model training | NOT RUN |
| Statistical analysis | NOT RUN |
| Clinical review | NOT RUN |
| Final results | PENDING |
| Next operational action | Execute dataset audit, then implement ResNet-50 classical baseline |

**Publication-integrity reminder:** In Document 06, write the Results, Abstract findings and Conclusion only from actual measurements. A rigorous negative result is valuable; an invented positive result is research misconduct.
