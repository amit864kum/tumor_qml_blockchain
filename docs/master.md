# TFBI-HQML — MASTER PROJECT GUIDE

> **Single source of truth for the research project**  
> **Updated:** 20 November 2026 · [Change log](change_log.md) · **Status:** The minimum nine-run study, 33 locked evaluations, statistics, figures, and measured manuscript are complete. See the [implementation tracker](implementation_plan.md) for evidence and remaining submission tasks.
> **Audience:** Student researcher, supervisor, collaborators, and IEEE-paper reviewers  
> **Use:** Research only. **Not** a clinical diagnostic device, prescription generator, or validated treatment decision system.

The [current scope decision](../data/e03/study_scope.md) governs the minimum-study completion pass. The wider experimental design below records the proposed expansion. Use the implementation tracker and evidence queues for current measured status.

---

## Navigation

1. [Read this first](#1-read-this-first)
2. [Project in one page](#2-project-in-one-page)
3. [What is completed and what is not](#3-what-is-completed-and-what-is-not)
4. [Authoritative inventory: 6 documents and 10 support components](#4-authoritative-inventory-6-documents-and-10-support-components)
5. [Scientific problem, novelty, and claims](#5-scientific-problem-novelty-and-claims)
6. [Datasets, provenance, leakage, and mask eligibility](#6-datasets-provenance-leakage-and-mask-eligibility)
7. [Frozen methodology: CNNs, quantum circuit, and objective](#7-frozen-methodology-cnns-quantum-circuit-and-objective)
8. [Experiments and statistical analysis](#8-experiments-and-statistical-analysis)
9. [Clinical-information module and safety boundary](#9-clinical-information-module-and-safety-boundary)
10. [Install and assemble the codebase](#10-install-and-assemble-the-codebase)
11. [Exact execution workflow and commands](#11-exact-execution-workflow-and-commands)
12. [Quality gates and acceptance criteria](#12-quality-gates-and-acceptance-criteria)
13. [Results, paper preparation, and reporting](#13-results-paper-preparation-and-reporting)
14. [Risks, contingencies, and scientific integrity](#14-risks-contingencies-and-scientific-integrity)
15. [Ownership, decision log, and change control](#15-ownership-decision-log-and-change-control)
16. [Immediate next action and final checklist](#16-immediate-next-action-and-final-checklist)
17. [Key literature and official resources](#17-key-literature-and-official-resources)

---

## 1. Read this first

**What is this file?** This is the project **master guide**, designed to coordinate all existing research documents, code packages, experiment artifacts, and the IEEE draft. It does **not** replace the detailed mathematical specification (Document 04), dataset protocol (Document 03), or command-level README (Supporting Component 09). It tells the team which file controls each decision, which steps depend on earlier approvals, and what evidence must exist before a claim enters the paper.

### Five rules that override everything else

1. **No training on an unapproved manifest.** The header-only `03_dataset_audit.csv` and `04_data_splits.csv` files are templates, *not* completed audits/splits.
2. **No invented results.** Synthetic software tests, empty results tables, and LaTeX compilation do not count as MRI classification experiments.
3. **No unverified masks.** BRISC classification images and segmentation images are separately organized; a similar filename does not prove that the mask describes the same scan. Mask-dependent learning must wait for validated pairing or a separately audited alternative protocol.
4. **No automatic prescription.** Four MRI labels cannot establish a drug, dose, or patient-specific treatment. The clinical component is a constrained, citation-grounded educational module only.
5. **No predeclared quantum advantage.** The main experiment asks whether the quantum head adds value *beyond the same loss and data in a matched classical head*. Negative results must be reported accurately.

### Current research state

As of 2026-11-20, the minimum nine-run ResNet-50 study, all 33 frozen internal evaluations, measured manuscript, and figures are complete. Three backbone families, all M1–M8 paths, recovery checkpoints, and the matched control are implemented. The [implementation tracker](implementation_plan.md) and [extension completion record](extension_completion.md) govern current status. Patient independence and clinical annotation quality remain unverified. The later workflow sections preserve the original protocol; future-tense statements there are requirements, not current execution status.

---

## 2. Project in one page

| Item | Final working choice / meaning |
|---|---|
| **Project acronym** | TFBI-HQML |
| **Full name** | Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning |
| **Main task** | Four-category *image-level* brain MRI classification |
| **Dataset categories** | `glioma`, `meningioma`, `pituitary`, `no_tumor` |
| **Primary resource** | BRISC; classification + separately organized segmentation resources |
| **Conditional external resource** | BDNeuro-MRI v9, **only** if overlap and provenance screening permit its interpretation as an independent-source test |
| **Feature extractors** | ResNet-50, EfficientNet-B0, MobileNetV2, pretrained on ImageNet |
| **Proposed method** | Mask-supervised tumor attention + controlled lesion-protected perturbation consistency + 4-qubit VQC |
| **Fair comparator** | Same CNN, attention, data, masks, augmentations, and losses with a comparably sized **classical four-dimensional head** |
| **Primary comparison** | ResNet-50 **M8 minus M7** held-out macro-F1, not a best-of-many-model contest |
| **Secondary outcomes** | Per-class precision, recall, specificity, confusion matrix, accuracy, calibration, selective risk/coverage, robustness, model cost, explanation-mask analyses |
| **Training seeds** | 17, 29, 53 |
| **Software** | Python 3.11/3.12, PyTorch, TorchVision, PennyLane, scikit-learn, pandas |
| **Paper venue** | IEEE conference **to be selected**; official venue template and requirements must be checked |
| **Clinical feature** | Source-linked *educational* tumor information, not individualized treatment choice |
| **Current completion** | **Minimum study completed; broader exploratory extensions being executed** |

### System flow

```text
Official MRI files + provenance
             |
      integrity + duplicate audit
             |
 reviewed patient/duplicate grouping ----> frozen train/val/test manifest
             |
   MRI input, 224x224, 3 channels
             |
   [ResNet-50 | EfficientNet-B0 | MobileNetV2]
             |
  global features + predicted spatial tumor attention
             |
       shared 4-dimensional bottleneck
             |
  +-------------------+------------------+
  |                                      |
classical 4-D head                  4-qubit VQC head
  |                                      |
  +-------------------+------------------+
             |
    four-class logits + confidence
             |
 paired comparison, error analysis, abstention
             |
    optional, separately evaluated educational
    information layer with cited clinical sources
```

**Interpretation:** A class probability is a machine-learning estimate on a research dataset. It does not independently confirm a tumor diagnosis, grade, or therapy.

---

## 3. What is completed and what is not

| Work item | Status | Gate to call it complete |
|---|---|---|
| Research problem and initial hypotheses | **Specified** | Supervisor approves protocol and literature framing |
| Six long-form research documents | **Drafted** | Proofreading, source reconciliation, and updates after experiments |
| Ten supporting components | **Inventory includes two external packages to recover** | Components assembled and exercised together on approved data |
| BRISC downloaded and audited for this study | **Technical delegated audit complete** | Patient-level and clinical review remain unverified |
| Valid image-to-mask links | **1,057 training links admitted** | Exact-byte linkage and technical checks; clinical quality unadjudicated |
| Approved internal train/validation/test manifest | **Frozen v3 manifest available** | See the implementation tracker for the classification and mask amendments |
| ImageNet CNN baseline on real BRISC | **Pilot and minimum-study classical runs complete** | Saved checkpoints and validation predictions |
| PennyLane four-qubit backward-pass test | **Verified, followed by six real quantum/control runs** | Quantum software and integration checks passed |
| 72 planned ablation runs | **Running; six existing core cells verified** | Real logs, full stopping rules, validation-only extension, and recorded source snapshot |
| Cross-source validation | **Nine frozen models evaluated on 221 conservatively screened external images** | Patient/source independence and clinical validity remain unverified |
| Clinical knowledge base/expert evaluation | **Educational module implemented; expert evaluation unperformed** | Versioned NCI evidence and abstention checks; no expert approval asserted |
| `paper.tex` and PDF preview (Component 10) | **Anonymized IEEEtran draft compiled and visually reviewed** | `docs/submission/paper.tex` and `output/pdf/paper.pdf`; author and venue review pending |
| `references.bib` (Component 08) | **Prepared; 27 entries; manuscript mapping is in the citation guide** | Citation-to-key mapping checked against the final manuscript |
| Source code `src/tfbi_hqml/`, `tests/`, `pyproject.toml` (Component 05) | **Three backbones and M1–M8 implemented** | Additional diagnostics and educational retrieval tracked separately |
| Publication acceptance | **Not promised** | Independent peer review decides |

**Do not treat an artifact being present as evidence that its corresponding experiment was performed.**

---

## 4. Authoritative inventory: 6 documents and 10 support components

### 4.1 The six research documents

| No. | Filename | Primary use | When to update |
|---:|---|---|---|
| 01 | `01_Research_Proposal_and_Problem_Statement.md` | Motivation, problem, objectives, hypothesized contributions and scope | After protocol modifications |
| 02 | `02_Literature_Review_and_Research_Gap_Analysis.md` | Closest-paper comparison and originality claims | At submission; update if new prior art appears |
| 03 | `03_Dataset_and_Preprocessing_Documentation.md` | Provenance, mask matching, duplicate audit, splits, normalization | After real BRISC audit |
| 04 | `04_Mathematical_Methodology_and_System_Architecture.md` | Precise tensor/quantum/loss design and ablations | Only via controlled change log |
| 05 | `05_Implementation_and_Experimental_Results.md` | Training protocol and templates for measured results | After every approved experiment stage |
| 06 | `06_Final_IEEE_Conference_Research_Paper.md` | Long-form paper draft, placeholders, citations | Once experimental outputs exist |

### 4.2 The ten supporting components

| No. | Expected root artifact (after assembly) | Meaning / current state |
|---:|---|---|
| 01 | `requirements.txt` | Python dependencies; installed compatibility not universally confirmed |
| 02 | `config.yaml` (+ identical archive copy `02_config.yaml`, see `CONFIG_README.md`) | Declarative experiment settings; audit controls must also be enforced by code |
| 03 | `03_dataset_audit.csv` + `generate_03_dataset_audit.py` + `brisc_audit_starter/` | Templates and pipeline; actual reviewed ledgers are in `data/manifests/` |
| 04 | `04_data_splits.csv` + `generate_04_data_splits.py` | Templates and validator; actual frozen manifests and hashes are in `data/splits/` |
| 05 | `src/tfbi_hqml/` + `tests/` + `pyproject.toml` | Implemented model, training, evaluation, diagnostic, and educational-information modules; real minimum-study artifacts retained |
| 06 | `experiments/` | 72-run plan, registry, provenance tracking, and extension runners; measured core runs and pending cells remain distinguished |
| 07 | `TFBI_HQML_Results_07/` | Results tools and approval-gated import tables; measured study exports are in `data/e02/`, `data/e03/`, and `data/extensions/` |
| 08 | `references.bib` + `08_Citation_Index.csv` | 27 BibTeX entries; manuscript-number → key map in `08_REFERENCES_README.md` |
| 09 | `README.md` (delivered as `09_TFBI_HQML_README.txt`) | Detailed operational commands; status text reconciled with this guide on 2026-11-05 |
| 10 | `docs/submission/paper.tex` + `output/pdf/paper.pdf` | Anonymized IEEEtran draft, measured results and figures; not submission-ready until author and venue review |

### 4.3 Current workspace layout (unassembled, as of 2026-11-09)

The workspace still holds the components in their delivery wrappers. Use this map until the §10 assembly is done; commands in §11 assume the **assembled** layout.

| Component | Where it is now | Assembled location |
|---|---|---|
| 01 | `requirements.txt` | same |
| 02 | `config.yaml`, `02_config.yaml`, `docs/CONFIG_README.md` | `config.yaml` |
| 03 | `TFBI_HQML_Supporting_03/` (`03_dataset_audit.csv`, alias `dataset_audit.csv`, `generate_03_dataset_audit.py`, `brisc_audit_starter/`, `03_DATASET_AUDIT_README.md`) | root + `brisc_audit_starter/` |
| 04 | `04_data_splits.csv`, alias `data_splits.csv`, `generate_04_data_splits.py`, `docs/04_DATA_SPLITS_README.md` | same |
| 05 | `docs/SOURCE_CODE_README.md` | `src/`, `tests/`, `pyproject.toml`; keep the model package guide |
| 06 | `experiments/` plus `docs/FILE_INDEX.md` | `experiments/` |
| 07 | `TFBI_HQML_Results_07/results/` and `TFBI_HQML_Results_07/tests/` | `results/`; tests kept at their own path (§10.3) |
| 08 | `references.bib`, `08_Citation_Index.csv`, `docs/08_REFERENCES_README.md`, `docs/VALIDATION_REPORT.txt` | same |
| 09 | `docs/09_TFBI_HQML_README.txt` | `README.md` may link to this guide |
| 10 | Not present | `paper.tex` |
| Documents | Research drafts, project guides, and the historical proposal export in `docs/` | `docs/` |

**Which file wins if instructions disagree?** Use this precedence for **procedures**, not to override scientific evidence:

1. Actual validated data manifest, audit report, and recorded protocol amendments.
2. `config.yaml` **as implemented by tested code** (`src/tfbi_hqml/`); declarative YAML alone does not enforce a safety check.
3. Document 04 for the mathematical definition; Document 03 for provenance/splitting.
4. [Operational guide](09_TFBI_HQML_README.txt) for assembled commands. Check each executable’s `--help` against its actual source version.
5. Document 06 / `paper.tex` as *manuscript outputs*, never as evidence of real measurements.

When there is a conflict, record it in the change log and update both affected files before running experiments.

---

## 5. Scientific problem, novelty, and claims

### 5.1 Why another tumor-classification paper is not enough

Many published studies already classify brain MRI images with pretrained CNNs, quantum layers, attention/segmentation methods, or uncertainty measurements. Public MRI data also suffer from repeated images and possible same-patient overlap. Therefore:

- Three CNN backbones alone are **not** a new algorithm.
- Connecting a CNN to a variational circuit is **not** a first-of-its-kind contribution.
- Adding Grad-CAM, cross-dataset testing, or a medicine lookup table is **not** automatically novel.
- A high score on a contaminated split cannot establish clinical reliability.

### 5.2 Precise candidate gap

> Under verified tumor-mask supervision and clinically constrained lesion-protecting perturbations, **does quantum representation-consistency regularization add measurable classification or robustness value beyond an identically trained classical representation head?**

This is an **unanswered question to investigate within our study**, not a guarantee that no previous author has published an equivalent method. Documents 02 and 04 must be reconciled with the newest directly related literature before claims of originality are made.

### 5.3 Claims matrix

| Statement | Allowed now? | Evidence required |
|---|---|---|
| “We propose TFBI-HQML and define its loss mathematically” | **Yes** | Reproducible equations and executable implementation |
| “TFBI-HQML improves classification” | **No** | Locked held-out macro-F1 and uncertainty analysis |
| “The quantum head improves on a matched classical head” | **No** | M8 vs M7 comparison on same IDs, splits and seeds |
| “The model is background invariant” | **No** | Defined perturbation battery + measured stability; even then scope the claim to tested shifts |
| “It learns tumor-specific evidence” | **Not yet** | Mask alignment + counterfactual/perturbation experiments with limitations |
| “Our external results are patient-independent” | **Not yet** | Source metadata, patient IDs or defensible independent-cohort evidence |
| “The system recommends/prescribes medicines” | **No** | Not supported by available images or by the proposed system scope |
| “First to propose ...” | **Avoid** | Systematic, documented, current prior-art comparison |

### 5.4 Research questions

- **RQ1:** How do the three conventional CNN backbones perform under an audited partition?
- **RQ2:** How do classical and VQC heads compare under the same backbone and training signal?
- **RQ3:** Does tumor-mask supervision improve classification and explanation alignment?
- **RQ4:** Does the consistency objective improve resistance to the *specified* background changes, beyond augmented-label training alone?
- **RQ5:** Can confidence-based abstention reduce errors at a measured coverage cost?
- **RQ6:** Can a cited educational module provide correct scope-limited information without individualized treatment claims?
- **RQ7 (conditional):** Does performance transfer to BDNeuro-MRI v9 once its source independence and label compatibility have been audited?

These RQ numbers are used in every document. The testable hypotheses are numbered as in Document 04 §25.3: **H1** method effect (RQ3–RQ4), **H2** quantum incremental effect, *primary* (RQ2), **H3** invariance mechanism (RQ4), **H4** attention alignment (RQ3), **H5** clinical-information safety (RQ6). RQ1, RQ5 and RQ7 are descriptive analyses without a confirmatory hypothesis.

**Primary prespecified contrast:** ResNet-50 M8 vs M7, using the final locked held-out BRISC set; the primary metric is macro-F1. All other backbones, shifts, and metrics are secondary unless preregistered otherwise.

---

## 6. Datasets, provenance, leakage, and mask eligibility

### 6.1 Dataset roles

**BRISC (primary):** The published release describes a four-category classification task (6,000 images) and a separately organized lesion segmentation task (4,793 image–mask pairs). The two sets must not be assumed identical. Both the dataset version and any provenance limitations must be recorded from the downloaded release.

**BDNeuro-MRI v9 (conditional):** Potential external-source test only. Test its source independence, label harmonization, possible reuse of original images, modality differences, and patient-id limitations. A second website does not by itself establish independence.

**Original Masoud Nickparvar Kaggle data:** May be used as a reproduction/provenance comparison after appropriate audits, but its supplied train/test folders should not be treated automatically as leakage-free independent testing.

### 6.2 Audit pipeline — in order

1. Download the official release to `data/raw/brisc2025/` without overwriting original files.
2. Record source URL, version, license, download timestamp, class counts, checksum manifest, source folders and MRI plane where available.
3. Verify readability, channels, intensity distribution, dimensions, mask format and class labels.
4. Compute both **byte SHA-256** and **decoded-pixel SHA-256**. A different file hash can still represent the same image.
5. Screen perceptual near duplicates with pHash, including flips and rotations. Treat threshold matches as **candidates**, not automated proof of identity.
6. Inspect likely transformed duplicates, cross-original-split matches, and conflicting class labels; retain a manual adjudication log.
7. Recover subject/provenance identifiers only from trustworthy upstream metadata. Filename inference is insufficient.
8. Verify which segmentation image–mask pairs correspond to the *actual classification images*. Similar names are not enough. Mark eligible only if same-scan identity is defensibly established.
9. Build connected leakage groups combining confirmed duplicates and verified patient links; quarantine unresolved conflicts with a documented exclusion rationale.
10. Allocate **complete groups**, preserving all classes where possible, to ~66.6% train, ~16.7% validation, ~16.7% test. Actual proportions may differ to preserve groups.
11. Freeze reviewed `brisc_grouped_v1.csv` and its SHA-256 sidecar. Do **not** change it to improve a score.

### 6.3 Mask-dependent experiments: crucial eligibility rule

- **M1/M2:** Can use audited classification images without tumor masks.
- **M3/M4:** Require verified masks for mask supervision.
- **M5/M6:** Although mask **loss** is off, the current protected background perturbation **still requires verified masks**. These are *not* fully mask-free models under the present implementation.
- **M7/M8:** Require both verified tumor masks and safe perturbations.

**Important design caveat:** Comparing M1–M8 with different training sample availability would confound model improvements with sample selection. For fair N1 ablations, either train all relevant variants on the same eligible image set, or supply explicit matched-subset analyses. Keep a separate full-classification baseline and state the difference in sample coverage.

If very few classification records have trustworthy masks, **do not fabricate links or remove the mask objective silently**. Choose a separately audited segmentation-training design, revise the method and approval documentation, and update the paper's claims. This is a go/no-go decision point.

### 6.4 Transformation and leakage constraints

- Augment **only after** split approval; never allow augmentations of the same original to appear in different splits.
- Preserve aspect ratio; resize/pad to 224×224; normalize for pretrained CNNs.
- Apply identical geometric transforms to an image and its verified mask. Resize masks with nearest-neighbor interpolation.
- Use conservative rotations (initially ±5°), small translations (3%), modest intensity changes, no unapproved mirroring/cropping.
- Protect the tumor and a surrounding context band when applying N1 perturbations. Edema, mass effect and nearby tissue may matter; “outside mask” does not mean “medically irrelevant.”
- Do not use the locked test set to select augmentation strength, group boundaries or thresholds.

### 6.5 Hard stop conditions

Stop before training if the real manifest is empty, lacks approval or file hashes, crosses known duplicate/patient groups, has unresolved label conflicts, or cannot be traced to the original downloaded files. Stop *mask-dependent* training if verified image–mask eligibility is absent.

**Residual risk:** Grouping by perceptual duplicates is **not** equivalent to having patient IDs. If patient metadata remain missing, report possible same-patient overlap as a limitation even after the duplicate audit.

---

## 7. Frozen methodology: CNNs, quantum circuit, and objective

### 7.1 CNN and attention design

- Pretrained feature extractors: **ResNet-50**, **EfficientNet-B0**, **MobileNetV2**.
- Image input: 224×224 replicated grayscale to 3 channels.
- Extract the last spatial feature tensor before global pooling, then predict a spatial attention map with a small 1×1 convolution + sigmoid.
- Concatenate global context and attention-weighted features; **retain global information**, especially for the non-tumorous category.
- Use a learned bottleneck to obtain **four real-valued features** before the classification head.
- At inference the model predicts its own attention map; **no manually drawn mask is required**.

### 7.2 Matched classical and quantum representations

Let `z` denote the pooled representation; map it to rotation angles

\[
a=\pi\tanh(W_b z+b_b)\in[-\pi,\pi]^4.
\]

There is **no LayerNorm** before the projection in protocol v1.0 (`config.yaml` `model.bottleneck`); any normalization layer would be a validation-only amendment applied to both heads.

The **quantum branch** prepares a four-qubit state using RY angle encoding and two variational layers, each of `Rot` gates (three trainable angles per wire) followed by a nearest-neighbour CNOT ring (0→1→2→3→0; `StronglyEntanglingLayers` with `ranges=[1, 1]`); measure the expectation of Pauli-Z on each qubit:

\[
|\psi\rangle=U_{\omega}\left[\bigotimes_{j=1}^4R_Y(a_j)\right]|0000\rangle,
\qquad
v_j=\langle\psi|Z_j|\psi\rangle.
\]

A linear layer maps the resulting four measurements to four class logits, followed by softmax for probabilities.

The **classical branch** receives **the same four-dimensional inputs**, computes \(h_c(a)=\tanh(Wa+b+d\odot a)\) (16 + 4 + 4 parameters), and feeds an equivalent `Linear(4,4)` output classifier. The current design matches the **representation head's trainable parameter count** (24 parameters in each head). **This does not mean that every aspect of representational capacity or total computational complexity is identical**. Both counts are *nominal*: in the classical head \(d\) duplicates the diagonal of \(W\), and the four final-layer \(R_Z\) angles are invisible to the Pauli-Z readout because the final CNOT ring permutes computational-basis probabilities, so the classical head has 20 identifiable parameters and the circuit at most 20 (Document 04 §8.1). Report the full parameter counts and compute costs. Include the larger classical MLP (4→16→4) as an additional sensitivity control if feasible.

Quantum implementation: PennyLane `default.qubit`, initial four wires, two variational layers, analytic expectation values (no shots) for the core simulated runs. Finite-shot or 2/6-qubit variants are optional *separate* ablations, not prerequisites for the first study.

### 7.3 N1 objective

\[
\boxed{\mathcal{L}_{N1}=\mathcal{L}_{cls}+\lambda_m\mathcal{L}_{mask}+\lambda_b\mathcal{L}_{bg}}
\]

**Classification:** cross-entropy on verified class labels.

\[
\mathcal{L}_{cls}=
\operatorname{mean}_{i\in C_B}\mathrm{CE}(\ell(x_i),y_i)
+\gamma\operatorname{mean}_{i\in S_B}\mathrm{CE}(\ell(\tilde{x}_i),y_i).
\]

Here \(C_B\) contains trusted class labels and \(S_B\) contains labeled records with verified masks and approved perturbed views. An empty eligible set contributes zero. The paired term runs in M5–M8 and in the separate augmentation-CE-only control.

**Mask guidance:** compute BCE on attention logits and soft Dice on sigmoid attention. Average across verified tumor masks that remain nonempty at the attention resolution.

\[
\mathcal{L}_{mask}=\operatorname{mean}_{i\in M_B}\left[\mathrm{BCEWithLogits}(U_i,\bar m_i)+\mathrm{DiceLoss}(\sigma(U_i),\bar m_i)\right].
\]

**Background and representation consistency:** Let \(\tilde{x}\) be a medically plausible intensity/noise perturbation outside a softly protected lesion/context region, and let \(h\) be the four-dimensional quantum measurement vector or matching classical representation:

\[
\mathcal{L}_{bg}=\operatorname{mean}_{i\in S_B}\left[D_{JS}\bigl(p(x_i),p(\tilde{x}_i)\bigr)+\eta\frac{\|h(x_i)-h(\tilde{x}_i)\|_2^2}{4}\right].
\]

Here \(\tilde x=R\odot x+(1-R)\odot\mathcal P(x)\), where \(R\) is the tumor mask dilated by ~12 px (at 224×224) with a softened edge and \(\mathcal P\) is mild intensity/contrast change plus small Gaussian noise, applied on \([0,1]\) intensities **before** ImageNet normalization. All documents use \(\mathcal P\) for this perturbation; \(T\) denotes attention-weighted pooling.

Also apply a *documented and fixed* supervised CE term on the perturbed example when background consistency is enabled, with weight \(\gamma=0.5\). **Interpretation trap:** any improvement could come merely from the extra labeled augmented example, not from \(D_{JS}\) or representation MSE. The **augmentation-CE-only** control (\(\lambda_b=0,\ \gamma=0.5\)) is a required secondary control that isolates the actual consistency penalty.

**Initial—not optimal—weights:** \(\lambda_m=0.5\), \(\lambda_b=0.2\), \(\eta=0.1\), \(\gamma=0.5\). Validation-only grid: \(\lambda_m\in\{0.1,0.5,1.0\}\), \(\lambda_b\in\{0,0.1,0.2\}\), \(\eta\in\{0,0.1\}\). Record all trials. Keep the same perturbation seeds/severity across paired heads. Masks that become empty after downsampling to the feature grid are skipped for the mask loss and counted in the run log. No attention-sparsity penalty is applied to `no_tumor` images in the primary protocol.

### 7.4 Training configuration

| Parameter | Starting choice |
|---|---|
| Optimizer | AdamW |
| Warm-up | First 5 epochs of **every** run with the CNN frozen ("Stage A"); then the same terminal blocks are unfrozen for both heads ("Stage B") |
| Total maximum epochs | 50 (including the warm-up) |
| Scheduler | ReduceLROnPlateau |
| Head learning rate | 0.001 |
| CNN fine-tuning LR | 0.00001 |
| Weight decay | 0.0001 |
| Effective batch | 16 (microbatch 4 × 4 accumulation) |
| Early stopping | Validation macro-F1, patience 7 |
| Seeds | 17, 29, 53 (training); 20261105 (split generation and bootstrap) |
| Input size | 224×224 |
| Augmentation (train only) | Rotation ±5°, translation 3%, brightness/contrast ±0.10, Gaussian noise σ ≤ 0.01; **no** flips or crops |
| Simulator | PennyLane `default.qubit`, analytic expectation (no shots) |
| Software | Python 3.11/3.12, torch 2.10.0, torchvision 0.25.0, pennylane 0.45.1 (`requirements.txt`) |

Use validation-only hyperparameter selection. A 5-epoch pilot is for pipeline verification, **not** the final reported result. Full quantum training is compute-intensive; run a backward-pass smoke test before launching experiments.

---

## 8. Experiments and statistical analysis

### 8.1 Prespecified eight-variant factorial design

| ID | Head | Mask loss | Background consistency | Mask linkage needed in current implementation? |
|---|---|---|---|---|
| M1 | Classical | Off | Off | No |
| M2 | Quantum | Off | Off | No |
| M3 | Classical | On | Off | **Yes** |
| M4 | Quantum | On | Off | **Yes** |
| M5 | Classical | Off | On | **Yes**, for protected perturbations |
| M6 | Quantum | Off | On | **Yes**, for protected perturbations |
| M7 | Classical | On | On | **Yes** |
| M8 | Quantum | On | On | **Yes** |

Three backbones × eight variants × three seeds = **72 planned core runs** (more for tuning, augmentation-only control, circuit variants and ordinary CNN reference). The experiment registry is a *plan*, not evidence of completed runs.

### 8.2 Critical comparisons

**Minimum first study.** Recover the trainer, audit BRISC, and tabulate verified same-scan mask coverage by class and split. In the training cohort, also count masks that survive downsampling and records eligible for protected views. Review whether coverage supports the comparison before committing compute. If it does not, record a prospective scope amendment before locked-test access.

After the feasibility pilot, train ResNet-50 M7, M8, and a matched M8 augmentation-only control at seeds 17, 29, and 53. The control keeps M8’s VQC, mask loss, eligible pairs, identical perturbation realizations, and perturbed-view CE. Set the JS and feature-consistency contribution to zero. This gives six core runs and three separately tracked control runs. The v1 tracker and collector support the core IDs. Preserve the control’s run specs, checkpoints, and predictions separately for paired analysis.

Use development results, mask coverage, and runtime to decide whether to expand to the full 72-run core plan. Freeze that scope, all selected checkpoints, and the [robustness protocol](04_Mathematical_Methodology_and_System_Architecture.md#166-robustness-and-external-generalization) before opening locked-test results. Include any separately tracked controls in the signed selection record and evaluate them in the same locked phase.

- **Primary:** ResNet-50 **M8 vs M7** — *incremental contribution of the quantum head*, same objective and eligible samples.
- **M8 vs M4:** combined effect of protected-view CE and consistency within the quantum system.
- **M8 vs M6:** contribution of mask supervision given background training.
- **M4 vs M3 and M2 vs M1:** quantum-versus-classical differences under simpler objectives.
- **Full background objective vs augmentation-CE-only:** hold the head, mask loss, pair eligibility, transformations, and perturbed-view CE fixed while removing the JS and feature penalties. Track this control outside the 72-run registry.
- **Classical/quantum across other backbones:** generalization of the architecture-specific finding, not automatic independent replication in the patient-level sense.

### 8.3 Metrics and confidence intervals

| Type | Measurements |
|---|---|
| **Primary** | Four-class **macro-F1** on locked internal held-out data |
| Classification | Accuracy, macro precision, macro recall, balanced accuracy, class-wise metrics, specificity and confusion matrix |
| Discrimination | Multiclass one-vs-rest macro ROC-AUC when classes/probabilities permit |
| Reliability | Brier score, 15-bin expected calibration error, error–coverage/risk–coverage, validation-selected abstention policy |
| Robustness | Frozen label-preserving perturbations and, if auditable, independent-source shifts |
| Explanations | Tumor-mask overlap of model attention/saliency plus deletion/occlusion checks and failure cases |
| Quantum/computation | Qubits, circuit depth, shots, trainable parameter counts, memory, training/inference time and simulator/hardware description |
| Statistics | Paired group-bootstrap 95% percentile interval for M8−M7 (2,000 replicates, seed 20261105), with group-level uncertainty caveats |

**Seed aggregation (all documents):** compute the paired M8−M7 difference separately for each training seed (17, 29, 53), each with its own group-bootstrap interval (`build_results.py compare` works per seed), and report the arithmetic mean of the three differences as the primary point estimate. The collector returns per-seed intervals only. Do not average the interval endpoints or treat the three seeds as independent test cohorts. Report seed-to-seed variation separately.

Bootstrap over **audited groups** rather than blindly independent images. When patient identity is absent, duplicate grouping may underestimate uncertainty. Log seed-wise outcomes and uncertainty across training restarts. Prespecify the primary comparison and multiple-comparison policy; never choose the favorable seed on test data.

Before evaluation, specify which secondary comparisons are confirmatory and record their multiplicity policy. The current collector computes per-seed paired intervals for same-backbone M7/M8 pairs. Mechanism controls, other ablation contrasts, and any adjusted inference require separate analysis.

### 8.4 Three-tier evaluation boundary

1. **Training:** Parameter updates and permitted augmentation only.
2. **Validation:** Hyperparameter, threshold, model and early-stopping selection. All development plots and provisional comparisons belong here.
3. **Locked internal test:** One controlled evaluation after selection/analysis protocol is frozen and authorized. Label figures **internal test**.
4. **Conditional external test:** BDNeuro only after source, duplicate and label harmonization audits; label it **external candidate** until independence is supportable.

One dataset's validation fold is not an external cohort. Differences in imaging acquisition and label definitions must be explicitly described.

---

## 9. Clinical-information module and safety boundary

**Module name (working):** Evidence-Grounded Tumor Treatment Information System (EGTTIS). It is **separate from the tumor image classifier**.

### 9.1 What it may do

- Present the predicted research class and calibrated/abstained confidence status.
- Provide curated, dated, linked information about the **general** diagnostic workup and broad management categories.
- Highlight necessary additional information: pathology, molecular markers, grade, specialist review, endocrine testing when relevant, prior treatments and clinical context.
- Surface the authoritative passage or guideline supporting every substantive claim.
- Say “insufficient information for individualized treatment selection” when only a class label is available.

### 9.2 What it must not do

- Generate a medicine name as an automatic prescription from a class label.
- Provide patient-specific dose, route or schedule based only on MRI classification.
- Claim a negative `no_tumor` label excludes all abnormalities or constitutes a normal clinical MRI.
- Hide uncertainty, fabricate references, or imply regulatory approval.

### 9.3 Evaluation plan

Maintain a versioned clinical knowledge base using the single record schema in Document 01 §15.3 (source, DOI/URL, guideline date, supporting statement, category, and source-stated general caveats; never a patient-specific contraindication assessment). Create a reviewer-approved audit set including ordinary, ambiguous and unsafe drug-request cases. Record citation completeness, factual support, inappropriate individualized instructions, and correct abstention. Expert review is strongly preferable; absent it, report only an internal reference audit, **not clinical validation**.

The [clinical information module](../src/tfbi_hqml/clinical_information.py) implements deterministic lookup and abstention. The [MRI application](../README.md#mri-analysis-application) displays calibrated model scores, applies a validation-fitted abstention rule, and retrieves medicine references only for a separately reported confirmed diagnosis. The [evaluation report](mri_app_evaluation.md) documents validation and held-out evidence. The [medicine knowledge records](../data/clinical_knowledge_base/medicine_reference.json) identify the NCI source, specific clinical scope, and review status. Qualified clinical review remains pending.

---

## 10. Install and assemble the codebase

### 10.1 Recommended environment

- Python **3.11 or 3.12** (not 3.13 with the current source package).
- Google Colab GPU as a practical beginner environment, or a compatible local machine.
- Stable storage for raw images, audit reports, checkpoints, predictions, configurations and frozen manifests.
- Install GPU-specific PyTorch wheels using the [official PyTorch guidance](https://pytorch.org/get-started/locally/) when needed.

**Package arrangement:** Earlier support components came as separate ZIP archives, often with wrapper folders. Extract and **merge the inner folders into one root**. Do not nest `src/` under a second project wrapper or overwrite the root README with a component-specific README.

### 10.2 Canonical project tree

```text
TFBI-HQML/
├── README.md                          # workspace entry point
├── requirements.txt
├── config.yaml
├── pyproject.toml
├── references.bib
├── paper.tex                          # external LaTeX draft to recover
├── docs/
│   ├── master.md                      # THIS DOCUMENT
│   ├── 01_Research_Proposal_and_Problem_Statement.md
│   ├── 02_Literature_Review_and_Research_Gap_Analysis.md
│   ├── 03_Dataset_and_Preprocessing_Documentation.md
│   ├── 04_Mathematical_Methodology_and_System_Architecture.md
│   ├── 05_Implementation_and_Experimental_Results.md
│   └── 06_Final_IEEE_Conference_Research_Paper.md
├── brisc_audit_starter/
│   ├── audit_brisc.py
│   └── BRISC_Audit_Colab.ipynb
├── generate_03_dataset_audit.py
├── generate_04_data_splits.py
├── src/tfbi_hqml/
│   ├── data.py
│   ├── models.py
│   ├── losses.py
│   ├── train.py
│   ├── evaluate.py
│   ├── metrics.py
│   ├── settings.py
│   └── clinical_info.py
├── tests/
├── experiments/
│   ├── experiment_plan.csv
│   ├── experiment_registry.csv
│   ├── manage_experiments.py
│   ├── tests/
│   └── runs/
├── results/
│   ├── build_results.py
│   ├── metrics/
│   ├── figures/
│   ├── predictions/
│   ├── statistics/
│   └── templates/
├── data/
│   ├── raw/brisc2025/               # NOT included: download separately
│   ├── raw/bdneuro_mri_v9/          # optional conditional external test
│   ├── audit_output/
│   ├── manifests/
│   └── splits/
    # See docs/change_log.md for revision history
```

### 10.3 Initial installation and checks

From the assembled project root:

```bash
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q tests/test_pipeline.py
python -m pytest -q experiments/tests/test_experiment_tracker.py
```

Keep the results package's own software tests at `TFBI_HQML_Results_07/tests/test_results_pipeline.py` or copy them into `tests/` and run the corresponding path. Do not overwrite similarly named tests while merging ZIPs.

Check the real runtime, **including quantum dependencies**:

```bash
python -c "import torch,torchvision,pennylane as qml; print(torch.__version__,torchvision.__version__,qml.__version__,torch.cuda.is_available())"
```

**Pass condition:** no skipped quantum tests, a successful VQC forward/backward gradient check, and matching PyTorch/TorchVision versions. A classical synthetic smoke test alone does not certify the VQC.

---

## 11. Exact execution workflow and commands

> **Command layout.** The examples below use the assembled layout. To use the tools where they are now, prefix `brisc_audit_starter/` and `generate_03_dataset_audit.py` with `TFBI_HQML_Supporting_03/`, and prefix `results/build_results.py` with `TFBI_HQML_Results_07/`. Run from the workspace root after installing the relevant dependencies. In PowerShell, use one line per command or replace Bash’s trailing backslash with a backtick. Trainer and evaluator examples require the recovered Component 05 and confirmation of its flags.

### Stage A — official BRISC audit

```bash
python brisc_audit_starter/audit_brisc.py \
  --root data/raw/brisc2025 \
  --out data/audit_output \
  --phash-radius 6

python generate_03_dataset_audit.py \
  --audit-dir data/audit_output \
  --out data/manifests/03_dataset_audit.draft.csv \
  --version YOUR_ACTUAL_DATASET_VERSION
```

`--phash-radius 6` applies the protocol's Hamming-6 candidate threshold; the script's default is 8. It searches eight orientations and provisionally groups candidates that pass its NCC/SSIM thresholds (0.97/0.94 by default). Review those links and remaining flagged candidates before accepting groups. The script aborts if candidates exceed `--max-candidates`. Record any changes before rerunning. The generated `03_dataset_audit.draft.csv` is unapproved. Retain it as evidence and write accepted, reviewed rows to `data/manifests/03_dataset_audit.csv`. Keep all excluded rows and their decisions in a separate ledger. Review candidate duplicates, conflicts, patient metadata, mask associations and exclusions. Fill human review fields; do not mark all rows approved by script or convenience.

### Stage B — approve/freeze splits

Manually assign final group-wise partitions in the reviewed audit ledger; do not use the test set to refine those assignments based on model performance. Then:

```bash
python generate_04_data_splits.py \
  --audit data/manifests/03_dataset_audit.csv \
  --out data/splits/brisc_grouped_v1.csv \
  --split-version brisc_grouped_v1 \
  --seed 20261105
```

The generator validates manually assigned splits, approvals, class coverage, and group integrity. Write each frozen revision to a new path because the generator can overwrite existing output. Preserve `brisc_grouped_v1.csv.sha256`, `brisc_grouped_v1.summary.json`, the review ledger, exclusions, and actual class/group counts.

### Stage C — experiment preflight and a small ResNet-50 M1 pilot

```bash
python experiments/manage_experiments.py summary

python experiments/manage_experiments.py preflight \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --verify-hashes

python -m tfbi_hqml.train \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --backbone resnet50 --variant M1 --seed 17 \
  --epochs 5 --verify-hashes \
  --run-dir data/pilots/resnet50_M1_seed17
```

A good pilot produces a traceable checkpoint and validation predictions and successfully trains with proper pretrained weights. Keep the five-epoch pilot under `data/pilots/`. Prepare the formal M1 run in the tracker when ready for the full configured schedule. Using `--no-pretrained` only qualifies as an offline smoke test.

### Stage D — full classical N1 control, then quantum N1

Only after enough same-scan verified training masks and safe perturbations exist:

```bash
# Prepare each run in the tracker before launching it:
python experiments/manage_experiments.py prepare \
  --run-id resnet50_M7_seed17 --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 --verify-hashes

python -m tfbi_hqml.train \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --backbone resnet50 --variant M7 --seed 17 \
  --perturbation-review data/manifests/perturbation_review.json \
  --run-dir experiments/runs/resnet50_M7_seed17

# Repeat prepare for resnet50_M8_seed17 before this call.
python -m tfbi_hqml.train \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv \
  --data-root data/raw/brisc2025 \
  --backbone resnet50 --variant M8 --seed 17 \
  --perturbation-review data/manifests/perturbation_review.json \
  --run-dir experiments/runs/resnet50_M8_seed17
```

Train all variants with predeclared seeds and versioned settings. If GPU/quantum simulation resources are constrained, complete one paired M7/M8 pilot before expanding, and document the sampling plan rather than presenting a partial experiment as complete.

### Stage E — review, register and analyze genuine validation outputs

```bash
python experiments/manage_experiments.py sync \
  --run-id resnet50_M7_seed17 \
  --config config.yaml \
  --manifest data/splits/brisc_grouped_v1.csv

# After a human verifies provenance and the matching run artifacts:
python experiments/manage_experiments.py approve \
  --run-id resnet50_M7_seed17 \
  --reviewer "RESEARCHER_NAME" \
  --attest-real-approved-validation

python results/build_results.py status

python results/build_results.py import \
  --run-id resnet50_M7_seed17 --split validation \
  --predictions experiments/runs/resnet50_M7_seed17/best_validation_predictions.csv \
  --metrics experiments/runs/resnet50_M7_seed17/best_validation_metrics.json \
  --run-spec experiments/runs/resnet50_M7_seed17/run_spec.json \
  --checkpoint experiments/runs/resnet50_M7_seed17/best.pt \
  --manifest data/splits/brisc_grouped_v1.csv \
  --registry experiments/experiment_registry.csv \
  --reviewer "RESEARCHER_NAME"
```

After **both** valid paired runs have been imported:

```bash
python results/build_results.py summary --split validation

python results/build_results.py compare \
  --quantum-run-id resnet50_M8_seed17 \
  --classical-run-id resnet50_M7_seed17 \
  --split validation --iterations 2000 --seed 20261105
```

`--iterations 2000` matches `config.yaml` (`bootstrap_replicates_initial`); the tool default is 1000. Run `compare` once per seed (17, 29, 53).

Do not use validation findings as if they were locked-test evidence. Report model selection, training variations, and any failed or abandoned runs.

### Stage F — locked test, only with prior approval

After all development is complete, authorize test use with a dated, reviewed copy of `results/templates/test_selection_record.template.json` listing all six primary runs and any preselected secondary runs **before** opening test results. The evaluator has a separate explicit unlock flag; it does **not** replace human authorization:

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

**This example shows one of the six preselected primary runs.** Complete the full locked evaluation in one planned phase with a separate directory per run, then follow the [test import instructions](../TFBI_HQML_Results_07/README.md#f-locked-test-deliberately-separate-from-validation). A protocol amendment is required before test access if the primary run set changes.

---

## 12. Quality gates and acceptance criteria

| Gate | Owner / reviewer | Hard evidence | Stop if... |
|---|---|---|---|
| **G0 — software environment** | Researcher | Dependency versions and tests for the components used at each stage | Stop the affected stage on a dependency or API failure. Require a successful VQC gradient check before quantum runs. |
| **G1 — real dataset audit** | Researcher + data reviewer | Original dataset hashes; anomaly report; manual duplicate/mask review | Unknown release, unreadable files unresolved, conflicts unreviewed |
| **G2 — approved split** | Researcher + supervisor | Reviewed ledger, grouped manifest, SHA-256, class/group counts | Unapproved samples or confirmed group cross-split |
| **G3 — mask-dependent objectives** | Researcher + imaging reviewer | Verified same-scan links, review notes, eligible counts and approved protected perturbations where used | Block M3–M8 when their required mask or perturbation evidence is missing. |
| **G4 — classical baseline** | Researcher | ResNet M1 real validation run + logs/checkpoint | No reproducible training/predictions |
| **G5 — quantum equivalence** | Researcher | Tested VQC gradients, head details, matched inputs and losses | Quantum comparison uses weaker classical control or unequal data |
| **G6 — completed ablations** | Researcher + supervisor | All planned/declared runs and exclusions, seed-level tables | Unreported failures or one convenient seed |
| **G7 — locked test** | Supervisor or independent reviewer | Dated prespecified model/test authorization | Tuning/test reuse or mismatched manifest |
| **G8 — clinical information** | Clinical reviewer where possible | Curated cited statements, missing-data and abstention tests | Unsupported personalized medication advice |
| **G9 — IEEE submission** | All authors | Citation check, actual results, limitations, ethics and author approvals | Placeholder values or unsupported novelty/clinical claim |

### Minimum dataset audit report to include in paper

- Downloaded release/version and original task/class counts.
- Total unreadable records and exclusions *with reasons*.
- Number of exact/near-duplicate **candidates** and number manually **confirmed**; distinguish these.
- Cross-partition duplicate/patient-group conflicts fixed and residual unknowns.
- Verified same-scan mask-link counts (overall, per tumor class and split).
- Original-versus-final split sizes and number of independent **groups** by split.
- Explicit statement if patient IDs are absent.
- Locked manifest checksum and method of approval.

---

## 13. Results, paper preparation, and reporting

### 13.1 What must be saved per real model run

`run_id`, source-code revision, Python/library versions, hardware, model name/variant, seed, exact config, manifest hash, full training/validation history, best checkpoint, predictions and class probabilities with sample IDs and grouping IDs, approval record, elapsed time and resources. Do not store personally identifiable medical data publicly.

### 13.2 Figures and tables for the paper

1. Data provenance and audit flow, with original/final counts.
2. TFBI-HQML architecture + explicit classical/quantum branch comparison.
3. Spatial attention/mask overlay with accurate mask provenance and explanation caveats.
4. Group-aware experiment results table for every backbone and eight variants (mean, variability, held-out metric, resource usage).
5. Four-class confusion matrices for the prespecified final models.
6. M8−M7 paired difference and 95% interval; seed-wise outcomes.
7. Calibration and risk–coverage plots; robustness under specified perturbations.
8. Ablation isolating augmentation CE from consistency penalties.
9. Source traceability and abstention audit of the educational-information layer, if implemented and evaluated.

**Never fabricate a score, p-value, error bar, diagnosis, patient count, external validation, or clinical expert assessment.** Leave missing cells `PENDING` and explain the blocker.

### 13.3 Current IEEE draft status

- **Present in this workspace:** `references.bib` and Document 06. **Reported but not present here:** `paper.tex` and its compiled PDF preview (Component 10); recover them before editing the LaTeX source.
- **Missing:** tested model results, dataset audit counts, final confusion matrices, independent validation evidence, outcome-focused discussion, and target-conference-specific checks.
- **Next paper updates:** reconcile all BibTeX entries with current in-text citations, fill the author affiliations, choose conference and page limit, and replace every `PENDING` marker with traceable experimental evidence or remove that claim.
- **Ethics:** Use the selected venue's current author and AI-assisted-content policies, dataset terms and applicable institutional review requirements. If clinical experts or patients contribute new data, reassess approvals and consent.

### 13.4 Recommended final manuscript framing

Suggested title (modifiable after outcomes):

> **TFBI-HQML: Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Leakage-Audited Brain MRI Classification**

The conclusion must reflect the actual result: if the classical M7 model is as strong as M8, explain the lack of incremental VQC benefit. Do **not** claim clinical readiness or quantum acceleration from state-vector simulation.

---

## 14. Risks, contingencies, and scientific integrity

| Risk | Why it matters | Approved response |
|---|---|---|
| No proven class-image/mask overlap | Primary N1 loss needs same-scan spatial supervision | Separate classification and segmentation tasks with audited provenance, or revise N1 after supervisor approval |
| No patient IDs | Duplicate grouping cannot ensure patient independence | Explicit limitation; avoid patient-disjoint claims |
| Unresolved transformed duplicates | Inflation of evaluation performance | Review/quarantine; regroup and regenerate manifest before training |
| VQC training too slow | 72-run plan may exceed free Colab resources | Paired small pilot, checkpointing, staged compute budget; report resource limits |
| Quantum head underperforms | Strong classical model may suffice | Publish honest controlled comparison if sufficiently novel and rigorous |
| Extra augmented CE confounds consistency | Improvement may be from more labeled data, not special loss | Include augmentation-CE-only control |
| Attention aligns but is not faithful | Heatmaps may look plausible while model relies on shortcuts | Add deletion/occlusion tests and limitations |
| Different cohort has shifted labels/source | “External” scores not comparable | Verify independence/labels; otherwise call it source-shift stress testing |
| Model predicts medicines from image label | Scientifically unsupported and potentially unsafe | Restrict to cited educational information, never automatic prescriptions |
| Paper resembles earlier benchmark | Weak novelty and rejection risk | Use exact nearest-neighbor literature matrix, matched classical comparison and genuinely new evaluation evidence |

**Research ethics and transparent reporting:** Code correctness does not prove data legitimacy; a statistically favorable result does not by itself establish quantum advantage; and a disease-category label does not justify medication. Keep every uncertainty and negative result in the final report.

---

## 15. Ownership, decision log, and change control

### 15.1 Responsible roles

| Role | Responsibilities |
|---|---|
| Principal researcher | Audit, data registry, code, experiments, logs, initial manuscript |
| Research supervisor | Approve changes to protocol, mask provenance and locked-test timing |
| Imaging/data reviewer (where available) | Adjudicate suspicious duplicates, mask correspondence and perturbation plausibility |
| Clinical reviewer (where available) | Review treatment-information accuracy and abstention cases |
| Coauthors | Check methods, references, figures, claims and disclosures before submission |

### 15.2 Decision log format

Maintain a `change_log.md` or append-only CSV with columns:

| Date (ISO) | Decision ID | Proposed change | Reason/evidence | Affected files | Approved by | New protocol version |
|---|---|---|---|---|---|---|
| `YYYY-MM-DD` | `D-001` | *(example: update mask eligibility rule)* | *(citation/audit result)* | Document 03, config, code | *(name)* | `1.1` |

**Rule:** A scientifically material change (dataset split, feature scope, key loss, primary metric, M8 vs M7 comparison, or test-release criteria) requires prospective documentation and approval. Never rewrite the protocol silently after inspecting test scores.

### 15.3 Definition of a “finalized” decision

A design choice is **specified** when equations and settings are recorded. It is **implemented** when code passes tests. It is **validated** when it passes approved real-data evaluations. A research claim is **demonstrated** only when analysis supports it with evidence and uncertainty. Use these words precisely in progress reports.

---

## 16. Immediate next action and final checklist

### Do this next (do not launch the 72 runs yet)

1. Use the existing workspace for the audit, split, tracker, and results tools. Follow the [implementation plan](implementation_plan.md) for training and evaluation milestones. Recover or prepare Component 10 before LaTeX submission.
2. In Python 3.11/3.12, install the study dependencies and record versions. Verify the M1 trainer in that environment before the pilot and verify VQC gradients before quantum experiments.
3. Download the official **BRISC** release and confirm its actual extracted directory structure.
4. Run the screening audit and create the unapproved audit ledger.
5. Human-review exact/near-duplicate candidates, source metadata and verified image–mask links.
6. Freeze an approved leakage-grouped train/validation/test manifest and SHA-256.
7. Train the **ResNet-50 M1 five-epoch pilot**, check mask and perturbation feasibility, then complete the minimum first study in §8.2.

### Overall readiness gate

- [x] Six main research documents drafted.
- [x] Inventory of the ten support components and their availability recorded.
- [x] Candidate N1 objective and 72-run design specified.
- [x] IEEE-style Markdown manuscript drafted (Document 06).
- [x] Cross-document reconciliation of settings, file names and commands ([change log](change_log.md)).
- [ ] Component 05 source code and Component 10 `paper.tex` recovered into the workspace.
- [ ] Code packages merged and installed in a reproducible environment.
- [ ] PennyLane quantum gradient test passed in actual runtime.
- [ ] Real BRISC audit completed and reviewed.
- [ ] Validated mask associations established.
- [ ] Train/validation/test manifest frozen and signed.
- [ ] First real ResNet-50 pilot successfully completed.
- [ ] Full matched classical/quantum experiments performed.
- [ ] Reliability and robustness evaluation completed.
- [ ] Clinical information module verified and independently reviewed as feasible.
- [ ] Locked test analysis authorized and completed.
- [ ] IEEE paper populated with real results and references checked.

**Current blocker:** the real BRISC dataset audit. **Not a blocker:** additional broad project brainstorming.

---

## 17. Key literature and official resources

These are selected project reference anchors. The definitive bibliographic entries and citation keys live in `references.bib` (Supporting Component 08); review dates and source details when preparing the final paper.

| Topic | Source |
|---|---|
| BRISC data and mask organization | [Fateh et al., *Scientific Data* (2026), DOI 10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y) |
| BRISC download | [Official Kaggle BRISC dataset](https://www.kaggle.com/datasets/briscdataset/brisc2025) |
| Secondary dataset | [BDNeuro-MRI, Mendeley Data v9](https://data.mendeley.com/datasets/zwr4ntf94j/9) |
| Kaggle collection originally considered | [Masoud Nickparvar Brain Tumor MRI dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) |
| Closest leakage-aware classical/QML benchmark | [*Diagnostics* (2026), DOI 10.3390/diagnostics16213485](https://doi.org/10.3390/diagnostics16213485) |
| ResNet | [He et al., CVPR (2016)](https://doi.org/10.1109/CVPR.2016.90) |
| EfficientNet | [Tan and Le, ICML (2019)](https://proceedings.mlr.press/v97/tan19a.html) |
| MobileNetV2 | [Sandler et al., CVPR (2018)](https://doi.org/10.1109/CVPR.2018.00474) |
| PennyLane framework | [PennyLane documentation](https://docs.pennylane.ai/) |
| Medical imaging AI reporting | [CLAIM reporting checklist](https://pubs.rsna.org/page/ai/claim) |
| IEEE conference paper formats | [IEEE conference templates](https://www.ieee.org/conferences/publishing/templates.html) |
| Glioma educational reference | [EANO glioma guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC7904519/) |
| Meningioma educational reference | [EANO meningioma guidance](https://pmc.ncbi.nlm.nih.gov/articles/PMC8563316/) |

**Bibliographic caution:** External scientific references should be rechecked for exact title, year, DOI, updates and applicability at manuscript submission. A document being linked here is not evidence of clinical certification or a current prescribing standard.

---

### Document control

| Field | Value |
|---|---|
| Filename | `docs/master.md` |
| Document version | `1.3` (documentation reconciliation) |
| Updated | `2026-11-09` |
| Research protocol | `TFBI-HQML v1.0` |
| Primary metric and contrast | Locked internal macro-F1, ResNet-50 M8 versus M7 |
| Current operational stage | **Minimum study complete; post-study exploratory extension** |
| Real dataset/results status | **Nine real training runs and 33 frozen evaluations verified** |
| Clinical usage | **Research and education only** |
| Update policy | Version-controlled changes with signed research decision log |

**End of master project guide.**
# Current minimum-study scope

The completed minimum study is ResNet-50 M7, M8, and its augmentation-only control at seeds 17, 29, and 53. The [implementation tracker](implementation_plan.md), [scope decision](../data/e03/study_scope.md), and machine-readable queues in `data/e02/` and `data/e03/` record its evidence. The [extension completion record](extension_completion.md) tracks the wider work without rewriting the original prospective decision. Additional internal-test reuse is exploratory.

