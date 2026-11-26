# 01 — Research Proposal and Problem Statement

**Project:** TFBI-HQML — Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Brain Tumor MRI Classification  
**Document type:** Research proposal / project charter (Document 1 of 6)  
**Version:** 1.1 (pre-implementation; reconciled with `master.md` and `config.yaml` on 2026-11-05)  
**Prepared:** 5 November 2026  
**Target:** Peer-reviewed IEEE conference (specific conference not yet selected)  
**Research status:** Design specified; dataset audit, code, experiments, and results **not yet completed**  
**Provisional research title:** *TFBI-HQML: Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Leakage-Audited Brain MRI Classification* (same as `master.md` §13.4 and Document 06)

> **Research-integrity notice.** This document is a proposal, **not** a completed paper. All algorithms, parameters, experiments, contributions, milestones, and outcomes described as *proposed* must be implemented and tested. No model performance, quantum advantage, clinical benefit, or originality priority is claimed as demonstrated. The clinical-information component is educational research software and must not prescribe drugs or make individualized treatment decisions.

---

## Document-control information

| Field | Value |
|---|---|
| Working project acronym | TFBI-HQML |
| Full name | Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning |
| Primary imaging task | Four-class **image-level** classification of brain MR images |
| Classes | Glioma; meningioma; pituitary tumor; non-tumorous |
| Main proposed technical contribution | Mask-guided attention with controlled background and learned-representation consistency; test the incremental contribution of a variational quantum classifier against matched classical heads |
| Training-data candidate | BRISC, after provenance, image–mask association, and leakage audit |
| Candidate external dataset | BDNeuro-MRI, conditional on verifying independence, label compatibility, and overlap |
| Main primary metric | Macro-averaged F1 score on held-out, leakage-audited data |
| Research objective | Measure **whether**, not assume that, the proposed method improves robustness and generalization |
| Clinical component | Source-traceable, limited clinical education linked to class labels; no patient-specific medication prescription |
| Planned development stack | Python, PyTorch/TorchVision, PennyLane, scikit-learn, Colab or a capable GPU machine |
| Author(s) | **[Insert student/researcher names]** |
| Institution / department | **[Insert institution and department]** |
| Advisor / clinical collaborator | **[To be assigned; do not invent affiliations or supervision]** |
| Venue and submission deadline | **[To be chosen and verified]** |

### How to use this file

This document fixes the **research question, justification, scope, proposed novelty, requirements, and decision gates**. It intentionally describes essential methods and evaluation criteria while reserving exhaustive equations/implementation details for Document 4 and actual outcomes for Document 5. Do not edit descriptions to claim completion until evidence exists. Maintain a dated change log when the data audit or pilot experiments justify a deviation.

**Companion documents (all drafted)**

1. `01_Research_Proposal_and_Problem_Statement.md` — **this file**.
2. `02_Literature_Review_and_Research_Gap_Analysis.md` — scoping review of prior work and novelty matrix.
3. `03_Dataset_and_Preprocessing_Documentation.md` — dataset manifests, audit procedure, masks, exclusions, and frozen splits.
4. `04_Mathematical_Methodology_and_System_Architecture.md` — detailed computational graph, equations, training, and ablation specification.
5. `05_Implementation_and_Experimental_Results.md` — runnable setup, experiment logs, actual figures, statistics, and findings.
6. `06_Final_IEEE_Conference_Research_Paper.md` — conference-specific manuscript built only from verified findings.

The ten supporting components (requirements, `config.yaml`, audit and split tooling, source code, experiment tracker, results processor, bibliography, operational README and `paper.tex`) are listed in `master.md` §4, which also defines which file wins when instructions disagree.

---

## Executive summary

Brain magnetic resonance imaging (MRI) is widely used in the investigation of intracranial lesions. Deep convolutional neural networks (CNNs) can learn patterns from MRI images, and hybrid quantum–classical neural networks have been proposed as an alternative classification architecture. Yet impressive accuracy claims on small, composite public datasets can be unreliable when repeated slices, transformed copies, correlated images, or images from the same patient appear in both training and test partitions. Moreover, a quantum circuit does not necessarily improve the model compared with an appropriately matched classical classifier [3].

This proposal investigates a framework termed **TFBI-HQML**. For each of three standard pretrained CNN feature extractors—**EfficientNet-B0**, **ResNet-50**, and **MobileNetV2**—the study will compare classical classification heads with a small differentiable **variational quantum circuit (VQC)**. The proposed method adds (i) supervised spatial attention where valid tumor masks are available; (ii) limited, anatomically cautious perturbations of regions outside a protected tumor neighborhood; and (iii) agreement losses on predictions and internal representations. The central experiment tests whether these training mechanisms improve classification and robustness and whether any benefit is attributable to the quantum head rather than to stronger classical supervision.

The initial training-data candidate is **BRISC**, a publicly published MRI collection with **6,000 classification images** and a **separate segmentation task containing 4,793 image–mask pairs** [1]. These sets must be inventoried and cross-linked—**not assumed to consist of exactly the same images**. **BDNeuro-MRI version 9**, comprising **5,941 images**, is a candidate additional evaluation source, subject to independent provenance and overlap checks [2]. A held-out test set must be kept isolated from training and hyperparameter tuning. Evaluation will report macro-F1, accuracy, precision, recall, confusion matrices, calibration, selective prediction, robustness, and resource costs; statistical analyses will account for available patient or duplicate groups.

A secondary evidence-grounded clinical-information module will show appropriately qualified, sourced material associated with each class. It **will not** infer individualized drug eligibility or dose from MRI images, because tumor grade, histology, molecular characteristics, endocrine findings, clinical history, and other data are missing. The final paper will report positive, null, and negative findings faithfully; all claims remain conditional until implementation and testing.

---

## 1. Introduction and background

### 1.1 Why study brain tumor MRI classification?

MRI supports the investigation of suspected intracranial neoplasms by providing images of anatomy and lesion-associated tissue changes. Medical interpretation typically considers multiple sequences, full volumetric imaging, clinical history, and—when needed—pathological and molecular evidence. The proposed project is a **public-image machine-learning benchmark**, not a replacement for radiologist interpretation or a system for definitive diagnosis.

The classification task has four dataset-specific labels:

- **Glioma:** an image assigned to the dataset's glioma category. This label does **not** specify tumor grade, molecular subtype, or treatment regimen.
- **Meningioma:** an image assigned to the meningioma category; clinical management is not fixed by the image-level label.
- **Pituitary tumor:** an image assigned to the pituitary category; subtype and hormone activity require clinical assessment.
- **Non-tumorous (`no_tumor`):** an image without the dataset-defined target tumor category. This does **not** certify that the brain is normal or that all pathology has been excluded.

### 1.2 Why compare CNN architectures?

CNNs provide computationally practical visual feature extractors. Comparing **EfficientNet-B0, ResNet-50, and MobileNetV2** allows the research team to investigate the effects of architecture size and design while keeping the task, input preparation, data groups, and classifier-head evaluation consistent. These architectures are **not themselves novel**; they are controlled feature-extractor choices.

### 1.3 Why investigate quantum machine learning?

A hybrid quantum–classical model compresses CNN-derived image features into a small set of numerical values, encodes them as quantum rotations, processes the quantum state with parameterized gates, and converts measured observables into class logits. The proposed quantum computation will initially run on a **simulator**, not physical quantum hardware. Theoretical Hilbert-space size alone does not prove a practical advantage, so this project must compare the VQC to strong classical controls.

A particularly relevant 2026 leakage-aware benchmark found that its tested VQC heads added computational cost without improving accuracy over matched classical alternatives under patient-aware evaluation. That paper also found extensive contamination in a popular four-class Kaggle MRI test split [3]. **Its findings are a reason to conduct better experiments, not a reason to assume our proposed circuit will win.**

### 1.4 Why include tumor-region supervision?

Image classifiers may exploit non-lesion factors such as image dimensions, acquisition differences, text overlays, borders, or other accidental cues. A tumor mask can supervise a spatial attention head so that relevant lesion regions are represented more explicitly. However, tissue surrounding a tumor can carry diagnostic information (e.g., edema or mass effect), and regions outside a supplied mask must **not** be assumed clinically irrelevant. Accordingly, the proposal uses protected, dilated regions and mild perturbations rather than aggressive removal of all non-tumor pixels.

### 1.5 Why include an educational clinical-information layer?

A classification label alone is not an adequate basis for medical treatment. Glioma classification and treatment can depend on histopathology, molecular biomarkers, and grade [6]. Meningioma management can involve observation, surgery, or radiotherapy depending on clinical factors [7]. Pituitary lesions often need endocrine and other specialist assessments [8]. Consequently, this project will provide **traceable, general information and limitations**, not drug prescriptions.

---

## 2. Problem statement

### 2.1 Core scientific problem

Existing brain tumor MRI classification literature often reports results from related or composite public datasets, yet these scores may not accurately quantify generalization if subjects or duplicated/transformed images cross split boundaries. At the same time, hybrid QML architectures have been reported with high accuracy but do not consistently demonstrate incremental value compared with appropriate classical heads [3, 4].

**Formal problem statement:**

> It is not yet established, for the proposed audited BRISC/BDNeuro-MRI evaluation setting, whether **joint tumor-mask-guided attention and controlled non-lesion consistency training** improves four-class brain MRI classification robustness and whether a **variational quantum classifier** adds measurable benefit over an **equivalently supervised, capacity-controlled classical classifier**. Furthermore, image-level predictions cannot responsibly be translated into individualized medication recommendations without additional clinical evidence.

The project therefore addresses **three separable problems**:

1. **Representation problem:** How can a CNN be trained to emphasize annotated lesion regions without discarding useful surrounding information?
2. **Attribution problem:** If a complete hybrid model improves, does the gain come from mask supervision, consistency regularization, the quantum head, or an interaction among them?
3. **Communication problem:** How can predicted image classes be accompanied by uncertainty and trustworthy background information without being misrepresented as diagnosis or treatment advice?

### 2.2 Technical challenges

- **Data-source overlap and leakage:** Related datasets may share images or patients; hashes alone cannot establish patient independence.
- **Partial supervision:** Classification and segmentation images/masks may not be one-to-one.
- **Source shift:** Intensities, cropping conventions, labeling practices, and imaging planes may differ across public sources.
- **Class ambiguity:** Four image labels are much coarser than real clinical diagnosis.
- **Confounding:** Stronger attention or regularization can improve a model even when the quantum component contributes nothing.
- **Quantum-simulator cost:** Differentiable quantum circuits may substantially increase training time.
- **Reliability:** Classification confidence can be poorly calibrated; high accuracy does not prove safe deployment.
- **Clinical information boundaries:** Public image datasets do not contain treatment-response labels or clinical eligibility variables.

### 2.3 What this project does not attempt to prove

This study **will not claim** that it detects every possible brain disease, diagnoses patients, segments every tumor in clinical practice, prescribes appropriate medicines, has quantum computational speedup, or is approved for medical use. It evaluates a clearly labeled benchmark and a limited educational presentation module.

---

## 3. Motivation and significance

**Scientific significance.** Establishes a protocol for separating the gains from lesion supervision and consistency regularization from any additional effect of a quantum classifier. Tests domain sensitivity and uncertainty rather than relying solely on a single accuracy figure.

**Methodological significance.** Incorporates source/provenance auditing, deduplication, mask-association checks, matched classical controls, predefined comparisons, and uncertainty estimates.

**Engineering significance.** Produces a modular reference implementation in which the same CNN and attention feature path can feed a matched classical head or a four-qubit VQC head.

**Educational significance.** Demonstrates how machine-learning outputs can be explained with sourced clinical context, uncertainty, and explicit missing-data warnings.

**Publication significance.** A conference submission may be competitive if the proposed method is demonstrably differentiated from the nearest prior work and the results withstand fair comparison. **No publication or acceptance is guaranteed.**

---

## 4. Research aim and objectives

### 4.1 Primary aim

Design, implement, and critically evaluate TFBI-HQML for leakage-audited **four-class** brain MRI image classification, with special attention to the incremental value of quantum classification relative to equally supervised classical controls.

### 4.2 Specific objectives

**O1 — Data quality and provenance.** Obtain BRISC, document the release and licensing, audit exact and transformed duplicates, verify image–mask associations, and produce frozen leakage-aware partitions.

**O2 — Baselines.** Train reproducible classical EfficientNet-B0, ResNet-50, and MobileNetV2 reference models and matched classification heads.

**O3 — Mask-guided attention.** Train an attention component supervised by valid tumor masks without requiring manual masks during inference.

**O4 — Controlled consistency.** Test whether modest, label-preserving non-lesion perturbations and representation agreement improve robustness.

**O5 — Hybrid quantum evaluation.** Implement a four-qubit VQC and compare it fairly with a similar-width classical feature-transforming head under the same training protocol.

**O6 — Factorial ablation.** Separate contributions from quantum head, mask supervision, and background-consistency loss.

**O7 — Reliability and external evaluation.** Report macro-F1 and companion metrics, calibration, abstention, perturbation robustness, and—if valid—performance on a genuinely independent dataset source.

**O8 — Clinical information.** Develop and audit a sourced, limited, non-prescriptive clinical-information module with abstention and missing-information safeguards.

**O9 — Reproducibility and publication.** Release the permitted code/manifests, maintain exact experiment logs, and prepare a manuscript consistent with IEEE and CLAIM reporting principles [9, 10].

### 4.3 Out-of-scope objectives

- Predicting patient-specific responses to anticancer drugs from MRI labels.
- Recommending medication names or dosing as treatment instructions.
- Estimating tumor grade, mutation status, prognosis, or survival without suitable labels.
- Prospective clinical validation or deployment in a hospital.
- Making claims of physical-quantum speedup from a state-vector simulation.

---

## 5. Research questions and hypotheses

The RQ numbering below is the project-wide numbering defined in `master.md` §5.4.

| ID | Research question | Planned evidence |
|---|---|---|
| **RQ1** | How do the three CNN backbones perform on audited four-class MRI data? | Macro-F1, per-class metrics, confusion matrices, grouped confidence intervals |
| **RQ2 (primary)** | When identical mask and consistency training are used, does a four-qubit VQC head differ from a matched classical head? | **M8 vs M7 on ResNet-50**, paired test-set macro-F1 difference; supporting M4 vs M3, M2 vs M1 and other backbones |
| **RQ3** | Does tumor-mask supervision improve classification and attention–mask alignment? | M8 vs M6, M3 vs M1, held-out mask-overlap and occlusion checks |
| **RQ4** | Does the consistency objective improve resistance to the specified background changes beyond augmentation-CE alone? | M8 vs a matched augmentation-CE-only control. Use M8 vs M4 to describe the combined protected-view training effect. |
| **RQ5** | Can confidence-based abstention reduce errors at a measured coverage cost? | Reliability plots, Brier score, 15-bin ECE, risk–coverage curves, inference/train time |
| **RQ6** | Can predictions be accompanied by appropriately sourced, non-prescriptive clinical information? | Source-support audit, missing-variable handling, unsafe-output rate |
| **RQ7 (conditional)** | Does performance transfer to another source without test-set overlap? | Conditional BDNeuro-MRI evaluation and source-aware error analysis |

**Primary statistical comparison:**

\[
\Delta_{F1}=F1_{\mathrm{macro}}(\mathrm{ResNet50+M8})-F1_{\mathrm{macro}}(\mathrm{ResNet50+M7}).
\]

A **positive** \(\Delta_{F1}\) is **not presupposed**. We will estimate it and report its confidence interval, not infer novelty from the direction of one run.

**Predefined working hypotheses** (same numbering as Documents 02 §9.6 and 04 §25.3)

- **H1 (method):** Full tumor-focused background-consistency training changes held-out macro-F1 or robustness compared with the corresponding unregularized variants (RQ3–RQ4).
- **H2 (quantum incremental effect, primary, two-sided):** ResNet-50 M8 and M7 differ in locked-test macro-F1; the direction is empirical (RQ2).
- **H3 (invariance mechanism):** Prediction and representation drift under approved non-lesion perturbations decreases without a meaningful loss of classification performance (RQ4).
- **H4 (attention):** Mask-supervised attention aligns better with verified held-out tumor masks; alignment alone is not evidence of causal explanation (RQ3).
- **H5 (clinical information):** A rule-constrained knowledge module delivers source-traceable background information without individualized prescriptions; this needs an explicit evaluation, ideally with qualified clinical review (RQ6).

Abstention (RQ5) is analysed descriptively: higher confidence thresholds may reduce selective error but lower coverage, and both must be measured.

**Exploratory questions** (secondary only): whether the effect depends on backbone, imaging plane, mask availability, circuit depth, or source. These comparisons will not replace the predefined primary endpoint after results are seen.

---

## 6. Existing research and proposed research gap

### 6.1 Closest verified publications

| Source | Established findings/relevance | Implication for our claim |
|---|---|---|
| **Duong et al., Diagnostics (2026)** [3] | Audited the popular four-class Kaggle collection and compared VQCs with matched controls, including patient-aware splits and shortcut evaluations. Reported that its tested VQCs did not improve over matched classical heads. | We **cannot** call three backbones plus VQC or leakage auditing a new contribution by itself. |
| **Quantum Kernel-Driven Hybrid Neural Network, IEEE Access (2026)** [4] | Used CNN-derived features with a quantum classifier for brain tumor MRI and reported strong accuracy on a composite four-class dataset. | Quantum-enhanced four-way tumor classification already exists; different splits cannot be compared naively. |
| **DARE-FUSE, npj Digital Medicine (2026)** [5] | Developed evidence-guided joint segmentation/classification with domain alignment and uncertainty-aware mechanisms. | Lesion guidance, uncertainty, and domain robustness are not inherently new. |
| **BRISC, Scientific Data (2026)** [1] | Published classification and segmentation data for brain tumor research. | We must credit the dataset and audit the actual data before claiming leakage-free evaluation. |
| **CLAIM 2024 Update** [10] | Reporting guidance for transparent medical-imaging AI experiments. | Study design, data splits, preprocessing, and limitations should be fully documented. |

This is a **focused starting literature check**, not the systematic review needed for a definitive first-of-its-kind statement. Document 2 records the search themes, inclusion/exclusion logic and a 31-source contribution matrix; archived query strings and date-range logs are still required before submission (Document 02 §12). The proposal **must not claim** that no prior study has used the exact loss combination until that review is completed.

### 6.2 Research-gap statement (defensible, provisional)

> Prior work establishes both hybrid quantum-classical MRI classifiers and lesion-aware methods. What remains to be demonstrated in our proposed evaluation setting is whether a **shared mask-supervised attention and label-preserving background-consistency objective**, together with a **quantum measurement-representation consistency term**, provides incremental robustness or classification benefit relative to an **equivalently supervised and capacity-controlled classical alternative**, under audited splits and cross-source stress testing.

**Classification:** candidate methodological and empirical gap; **not** a confirmed priority claim.

### 6.3 Proposed novelty (N1)

**Working novelty name:** *Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning (TFBI-HQML)*.

**Proposed contribution package:**

1. **N1 — Main method:** Combine mask-supervised spatial attention, controlled background perturbation consistency, and low-dimensional representation consistency; implement this with a quantum head and compare it against an analogous classical head.
2. **N2 — Attribution-oriented ablation:** Cross the three binary experimental factors (quantum vs classical head; mask loss on/off; background-consistency loss on/off) across all three CNNs.
3. **N3 — Reliability analysis:** Evaluate leakage-aware internal performance, external/source sensitivity where valid, calibration, abstention, and explanation-region alignment.
4. **N4 — Secondary knowledge module:** Sourced, limited tumor-related clinical education, gated by uncertainty and clinical-information boundaries.

**Strongest test of quantum-specific value:** M8 vs M7 under identical data, attention, perturbation, optimization, and feature widths. If M8 is not superior, the study may still support conclusions about mask/consistency learning—but it must **not** claim a quantum-specific performance advantage.

---

## 7. Scope, assumptions, and intended use

### 7.1 Intended users and use

- **Primary users:** academic investigators, students, and research reviewers.
- **Intended use:** reproducible experimental comparison of image-level classifier designs and controlled demonstration of educational information retrieval.
- **Not intended:** patient triage without oversight, clinical diagnostic decision-making, drug prescribing, emergency assessment, or treatment planning.

### 7.2 Units and labels

The unit of prediction is a **2-D MRI image/slice** as presented by the dataset. This is **not automatically a patient-level prediction**. Where multiple slices belong to one person, they are correlated and must be grouped for splitting and inference-level interpretation.

### 7.3 Key assumptions that must be verified

- BRISC can be downloaded in its documented form and its usage license permits the proposed research and sharing of **code/manifests**, with any image-redistribution restrictions respected.
- Tumor masks can be reliably associated with images; the segmentation set is **not assumed** to match every classification image.
- The four labels across BRISC and BDNeuro-MRI can be mapped consistently without silently changing the meaning of `no_tumor`.
- Non-lesion perturbations can be designed to avoid altering the clinical target of the image.
- A GPU environment is available, or the quantum experiments will be reduced to an explicitly described feasibility pilot.
- A qualified clinical reviewer can be consulted if claims about the clinical-information module are to extend beyond author-conducted reference checks.

### 7.4 Study boundaries

A full real-world tumor-diagnosis model would need more than individual 2D images: imaging sequences, patient-level clinical factors, histology, molecular reports, imaging protocols, longitudinal outcomes, and appropriate regulatory/ethical review. None of these are fully provided by the chosen four-class benchmark.

---

## 8. Dataset strategy and integrity gates

### 8.1 Primary dataset: BRISC

**Official paper:** *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*, *Scientific Data* (2026), DOI: [10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y) [1].  
**Original access route:** [BRISC Kaggle dataset](https://www.kaggle.com/datasets/briscdataset/brisc2025).

The publication describes:

- A **classification** task with **6,000** images (5,000 supplied training and 1,000 supplied testing).
- A **segmentation** task containing **4,793 MRI image–mask pairs**.
- Four categories: glioma, meningioma, pituitary, non-tumorous.
- Publicly assembled, contrast-enhanced T1-weighted 2-D images across multiple orientations.

**Non-negotiable caution:** The 4,793 segmentation images are a **separately organized task**. Before using a mask to supervise a classification image, prove the image–mask relationship by metadata, original identifiers, or validated matching. A duplicate or related image in the segmentation set must be placed in the **same data group** as its corresponding classification image (or excluded from training) to prevent hidden leakage.

### 8.2 Secondary dataset: BDNeuro-MRI

**Mendeley Data:** *BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification*, version 9 (12 October 2026), DOI: [10.17632/zwr4ntf94j.9](https://doi.org/10.17632/zwr4ntf94j.9) [2].

The dataset page reports **5,941** preprocessed images in the same four broad categories and states that exact and near-duplicates were removed from its supplied partitions. These are **publisher/author dataset claims**: we will independently audit overlap with BRISC before treating it as an external test source. Patient identifiers and other metadata may remain insufficient to verify patient-level independence.

**External-test rule:** BDNeuro-MRI is **conditional**. If cross-source contamination or incompatible class definitions are found, revise the external evaluation plan transparently instead of forcing an external-validity claim.

### 8.3 Initial data audit and exclusion protocol

Create a one-row-per-image audit ledger and, after review, a split manifest. Their exact schemas are fixed by the tooling:

- **Audit ledger** `03_dataset_audit.csv` (34 columns, produced by `generate_03_dataset_audit.py`): provenance (`relative_path`, `dataset`, `dataset_version`, `original_split`, `class_label`, `mri_plane`), integrity and checksums (`image_width`, `image_height`, `file_sha256`, `decoded_pixel_sha256`, `image_integrity_status`), mask checks (`mask_candidate_path`, `cross_task_mask_linkage_status`, …), duplicate grouping (`duplicate_group_id`, …), patient provenance (`source_patient_id`, `patient_identity_status`) and human review (`final_split`, `final_split_approved`, `audit_review_status`, `reviewer`, `review_date`, `review_notes`).
- **Split manifest** `data/splits/brisc_grouped_v1.csv` (22 columns, produced by `generate_04_data_splits.py`; see `04_DATA_SPLITS_README.md`), including `sample_id`, `leakage_group_id`, `verified_mask_path` and `mask_supervision_eligible`.

**Audit checks:**

1. Verify archive structure, readable files, manifest counts, checksums (where provided), and file extensions.
2. Calculate exact file hashes and decoded-pixel hashes.
3. Detect near duplicates through perceptual hash candidate search (Hamming distance ≤ 6 over the 8 rotations/reflections) and image similarity; every candidate needs human review.
4. Inspect ambiguous links manually; flag conflicting labels and suspicious source artifacts.
5. Recover patient identifiers where legally and technically possible from original public source metadata.
6. Merge identical/related images into connected groups **before** partitioning. Use stronger subject grouping whenever possible.
7. Check image–mask alignment, orientation, matching image content, empty masks, and annotation anomalies.
8. Document accepted duplicates, confirmed conflicts, and quarantined cases with a decision log.
9. Independently audit any proposed external set against **all** internal images and related collections.

**Important limitation:** Deduplication does not establish unique-patient separation. If identifiers are unavailable, say **duplicate-grouped** rather than **patient-independent**. An automated near-duplicate detector cannot prove the absence of all leakage.

### 8.4 Final partition strategy

- Target a **group-stratified** internal split of approximately **two-thirds training, one-sixth validation, one-sixth held-out test** (4:1:1, target only; achieved group counts may differ).
- Record a single deterministic split-generation seed: **20261105**.
- Keep a confirmed patient and/or duplicate group entirely within one partition.
- Apply augmentation **after** splitting and training-only.
- Keep segmentation images/masks aligned with the containing group's partition; do **not** supervise training with masks derived from the held-out test group's images.
- Use validation data for hyperparameter choices and confidence thresholds.
- Lock the test manifest before comparing final models; run the final test only after model selection.
- If group-stratified allocation is infeasible because of large groups or class imbalance, document revised proportions and retain the group-separation requirement.

**Deliverable for Document 3:** an immutable split file `data/splits/brisc_grouped_v1.csv` with its `.sha256` and `.summary.json` companions, dataset manifest, audit report, hash configuration, reviewed duplicate-pair log, mask-association evidence, and exclusion summary.

---

## 9. Proposed system and architectural overview

### 9.1 High-level flow

```text
Public source datasets
    |
    v
Provenance audit + image/mask integrity + duplicate/patient groups
    |
    v
Frozen training / validation / held-out test partitions
    |
    v
Preprocessing + optional mask-aware, training-only perturbations
    |
    +------------------+------------------+
    |                  |                  |
EfficientNet-B0     ResNet-50         MobileNetV2
    |                  |                  |
    +---- independently trained CNN feature extractors ----+
                           |
            Spatial attention + global features
                           |
                 Four-value bottleneck
                           |
                 +---------+---------+
                 |                   |
           Classical head     Four-qubit VQC
                 |                   |
                 +----- four-class logits -----+
                           |
        Macro-F1, calibration, robustness, source analysis
                           |
        Confidence/abstention and evidence-linked education
                           |
                     Research report
```

The three CNNs are **alternative backbones** in the primary experiments, **not** an ensemble of all three. An ensemble may be investigated later only if preregistered as an explicitly secondary experiment.

### 9.2 CNN feature extraction

For an MRI \(x_i\), use a pretrained CNN \(f_{\theta}\) to obtain a spatial feature map:

\[
F_i=f_{\theta}(x_i)\in\mathbb{R}^{C\times H\times W}.
\]

A learnable spatial attention function \(g_\phi\) (a single \(1\times1\) convolution, `Conv2d(C, 1, 1)`, giving logits \(U_i=g_\phi(F_i)\)) produces:

\[
A_i=\sigma\bigl(g_\phi(F_i)\bigr)\in[0,1]^{H\times W}.
\]

**Implementation refinement:** Preserve a global feature pathway as well as attention-weighted features, so no-tumor images and medically relevant context are not discarded. The pooled vector is \(z_i=[G_i;T_i;\rho_i]\) (global average, normalized attention-weighted average and attention mass), projected without LayerNorm; Document 4 §5–§6 gives the exact equations.

### 9.3 Quantum head (initial configuration)

- Four qubits, **two variational layers**.
- Four learned input angles via \(a=\pi\tanh(W_b z+b_b)\).
- \(R_Y\) angle encoding; each layer applies a `Rot` gate (three trainable angles) on every wire followed by a nearest-neighbour CNOT ring, giving \(2\times4\times3=24\) trainable circuit parameters.
- Four Pauli-\(Z\) expectation values: \(v_j=\langle Z_j\rangle\).
- Final `Linear(4, 4)` layer producing four class logits; softmax only for probabilities.
- PennyLane `default.qubit` simulator with analytic expectations (no shots); finite-shot sensitivity tests are a separate optional experiment.

For the initial circuit, the state is conceptualized as:

\[
|\psi(x)\rangle = U_{\omega}\left(\bigotimes_{j=1}^{4}R_Y(a_j)\right)|0000\rangle,
\qquad
p(y\mid x)=\mathrm{softmax}(W_c v+b_c).
\]

**Quantum fairness rule:** The four-value classical comparator must receive the **same projected features**, produce a comparable four-value representation, and be tuned with comparable effort. The primary comparator is the 24-parameter map \(h_c(a)=\tanh(Wa+b+d\odot a)\) followed by the same `Linear(4, 4)` output layer; a larger 4→16→4 MLP is a secondary sensitivity control, and a standard global-pooling linear CNN head is reported as an ordinary reference. Record trainable parameters so conclusions are not based on an artificially weak comparator.

### 9.4 Clinical-information output

The classifier's output may be displayed together with: predicted dataset category, probability or calibrated confidence, uncertainty/abstention status, sources of general information, and clinical information that the model cannot infer. The system must distinguish **“model-assigned image label”** from **“confirmed disease.”**

---

## 10. Mathematical training objective (N1)

### 10.1 Data notation

Let

\[
\mathcal D=\{(x_i,y_i,m_i,r_i,g_i)\}_{i=1}^N,
\]

where \(x_i\) is an MRI image, \(y_i\) its image-level class, \(m_i\) an aligned mask **if valid**, \(r_i\in\{0,1\}\) indicates availability of a valid tumor mask, and \(g_i\) is the known patient or duplicate group used for splitting. Missing masks must never automatically be interpreted as empty masks.

### 10.2 Proposed combined objective

\[
\boxed{\mathcal L_{\mathrm{N1}}=\mathcal L_{\mathrm{cls}}+\lambda_m\mathcal L_{\mathrm{mask}}+\lambda_b\mathcal L_{\mathrm{bg}}}
\]

**Classification term:**

\[
\mathcal L_{\mathrm{cls}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_{i,y_i}.
\]

For samples with valid, label-preserving transformed counterparts, add supervised classification on the transformed view with weight \(\gamma=0.5\), applied equivalently across compared heads (Document 4 §9.2). The required augmentation-CE-only control (\(\lambda_b=0,\gamma=0.5\)) separates this term from the consistency penalty.

**Mask/attention term (valid tumor masks only):**

\[
\mathcal L_{\mathrm{mask}}=\frac{1}{|S_m|}\sum_{i\in S_m}
\left[\operatorname{BCEWithLogits}(U_i,m_i^{\downarrow})+\operatorname{DiceLoss}(A_i,m_i^{\downarrow})\right],
\]

where \(S_m=\{i:r_i=1\}\), \(U_i\) are the attention logits (\(A_i=\sigma(U_i)\)), and \(m_i^{\downarrow}\) is the validated mask resampled (nearest neighbour) to attention-map resolution. If \(|S_m|=0\) in a minibatch, set the mask loss to zero for that minibatch and report the handling; masks that vanish after downsampling are skipped and counted. **No** empty-activation or attention-sparsity penalty is applied to no-tumor images in the primary protocol (`config.yaml`: `non_tumor_attention_suppression_enabled: false`); such a penalty could only be a separately reported secondary ablation.

**Non-lesion perturbation:**

\[
\widetilde x_i=R_i\odot x_i+(1-R_i)\odot \mathcal P_i(x_i),
\]

where \(R_i\) is a **softly dilated, lesion-protecting region** (starting dilation radius ~12 px at 224×224), \(\mathcal P_i\) a mild, clinically reviewed intensity/contrast and Gaussian-noise perturbation applied before ImageNet normalization, and \(\odot\) elementwise multiplication. **A dilation margin is a starting engineering setting, not proof that all tissue beyond the margin is clinically irrelevant.**

**Prediction and feature consistency:**

\[
\mathcal L_{\mathrm{bg}} =
\frac{1}{|S_b|}\sum_{i\in S_b}
\left[\operatorname{JS}\bigl(p(x_i),p(\widetilde x_i)\bigr)
+\eta\,\frac{\|h(x_i)-h(\widetilde x_i)\|_2^2}{4}\right].
\]

- \(\operatorname{JS}\): Jensen–Shannon divergence between class-probability vectors.
- \(h\): the four measured features for the VQC head; an **equivalent four-dimensional learned representation** for the classical head.
- \(S_b\): training samples with a valid safe perturbation; each head uses the same eligible images and transforms.
- \(\eta\): feature-consistency weighting factor.

Both representations are bounded by construction (\(h_q\in[-1,1]^4\) as Pauli-Z expectations, \(h_c\in(-1,1)^4\) through tanh), so the same unnormalized penalty applies to both heads. Any rescaling must be applied to both and fixed **before** final testing; otherwise the consistency penalty could unfairly dominate one model. Ensure transformations preserve the original class and do not exploit ground-truth masks during inference.

### 10.3 Starting weights and tuning

| Hyperparameter | Starting value | Qualification |
|---|---:|---|
| \(\lambda_m\) | 0.5 | Validation-tuned, not optimized yet |
| \(\lambda_b\) | 0.2 | Validation-tuned, not optimized yet |
| \(\eta\) | 0.1 | Validation-tuned, not optimized yet |
| \(\gamma\) | 0.5 | Fixed across consistency-enabled variants |
| Validation grid | \(\lambda_m\in\{0.1,0.5,1.0\}\), \(\lambda_b\in\{0,0.1,0.2\}\), \(\eta\in\{0,0.1\}\) | Validation data only (`config.yaml`) |
| Protected margin | ~12 px at 224 × 224 | Sensitivity-tested; not proof of clinical irrelevance beyond it |
| Qubits | 4 | Initial fixed configuration |
| Variational depth | 2 | Additional depths only in ablations |
| Image input | 224 × 224 | Aspect ratio preserved by padding/resizing |

**Claim boundary:** The combined loss is our **proposed implementation**; neither mathematical originality nor performance superiority has been established. Document 2 must investigate prior lesion-guided and consistency-learning methods to delimit any algorithmic difference.

---

## 11. Preprocessing plan

**Deterministic processing (all splits):**

1. Decode original image, log pixel type/shape and orientation where known.
2. Convert a single grayscale intensity channel into three identical channels for ImageNet-pretrained backbones.
3. Resize while preserving aspect ratio and pad to **224 × 224**; log interpolation and padding conventions.
4. For paired masks, use nearest-neighbor interpolation and the **same geometric transform** applied to the image.
5. Apply the selected input normalization consistently across all models; initial choice is ImageNet channel mean/std after mapping intensities to \([0,1]\).
6. Record any changes justified by validation-only experiments (e.g., MRI-specific intensity scaling).

**Training-only augmentation (initial proposal):** rotation up to ±5°, translation up to 3%, brightness/contrast jitter up to ±0.10, and small Gaussian noise (standard deviation up to 0.01 in \([0,1]\) intensity). No random flips and no random crops are used; enabling either would be a recorded protocol amendment. Geometric changes must also transform masks. Preserve an unaugmented validation/test pipeline.

**Mask-based consistency treatment:** only images with verified appropriate masks will be used for the primary protected-region perturbation. For no-tumor images or images missing valid masks, use ordinary label-preserving augmentation or omit the mask-dependent term rather than fabricating annotation data.

**Quality-control gate:** Inspect a sample grid of image–mask overlays and perturbation pairs by class and imaging plane. If a perturbation erases diagnostic context, reduce its strength or drop it; log the reason.

---

## 12. Training setup and implementation decisions

| Item | Initial implementation setting |
|---|---|
| Language | Python |
| Main deep-learning framework | PyTorch + TorchVision |
| Quantum framework | PennyLane |
| Environment | Google Colab GPU if suitable; otherwise a capable workstation |
| Optimizer | AdamW |
| Maximum training epochs | 50 |
| Effective batch size | 16 (microbatch 4 × gradient accumulation 4) |
| Frozen warm-up | First 5 epochs of every run with the CNN frozen |
| Learning-rate scheduler | ReduceLROnPlateau |
| Software versions | Python 3.11/3.12; torch 2.10.0, torchvision 0.25.0, pennylane 0.45.1 (`requirements.txt`) |
| Head learning rate | \(10^{-3}\) initial |
| CNN fine-tuning learning rate | \(10^{-5}\) initial |
| Weight decay | \(10^{-4}\) initial |
| Early stopping | 7 epochs without validation improvement (macro-F1 selection) |
| Training seeds | 17, 29, 53 |
| Split-generation seed | 20261105 |
| Model selection | Validation macro-F1, never final-test metrics |
| Experiment tracking | Saved config, deterministic IDs, epoch logs, checkpoints, per-image predictions |

**Training stages within every run:** (A) a 5-epoch warm-up with the CNN encoder frozen, training the attention, bottleneck and head modules; (B) unfreeze a **predefined identical upper portion** of each backbone for comparable fine-tuning between head types. The factorial ablation is then run, and finally the frozen held-out evaluation. Separate frozen-only smoke tests are engineering checks, not reportable runs.

**Practical compute constraint:** A VQC can be expensive to optimize, especially through convolutional backbones and repeated seed runs. Before the full study, run a reproducible ResNet-50 pilot checking feature shapes, mask alignment, gradient flow, class distributions, runtime, and loss behavior. Record any resource-driven change to the protocol. Do not silently reduce seeds or ablations after inspecting test results.

---

## 13. Factorial ablation and model comparisons

Three factors are tested: **classical vs quantum head**; **mask loss off/on**; **background/representation consistency off/on**.

| ID | Head | Mask supervision | Consistency | Interpretation |
|---|---|---|---|---|
| M1 | Classical | No | No | Architecture-matched classical reference |
| M2 | VQC | No | No | Conventional hybrid reference |
| M3 | Classical | Yes | No | Isolated mask contribution (classical) |
| M4 | VQC | Yes | No | Isolated mask contribution (hybrid) |
| M5 | Classical | No | Yes | Isolated consistency contribution (classical) |
| M6 | VQC | No | Yes | Isolated consistency contribution (hybrid) |
| M7 | Classical | Yes | Yes | **Main matched classical comparator** |
| **M8** | **VQC** | **Yes** | **Yes** | **Full proposed TFBI-HQML** |

**Minimum comparisons required for central claim:**

The comparison set is the project-wide list in `master.md` §8.2:

- **M8 vs M7 (primary):** incremental value/cost of VQC under identical N1 training.
- **M8 vs M4:** contribution of the consistency objective to the hybrid model.
- **M8 vs M6:** contribution of valid mask supervision to the hybrid model.
- **M4 vs M3 and M2 vs M1:** quantum-versus-classical differences under simpler objectives.
- **Consistency objective vs augmentation-CE-only control:** isolates the consistency penalty from the extra supervised perturbed images.
- **Conventional global-pooling CNN:** additional standard reference outside the strict factorial grid.

Other contrasts (for example M7 vs M1 or M4 vs M2) are exploratory and labelled as such.

**Full design size:** \(3\) backbones × \(8\) variants × \(3\) seeds = **72 core runs**, excluding development, parameter sweeps, circuit ablations, and conventional baselines. **The final schedule depends on available compute**; the ResNet-50 M8 vs M7 comparison is prioritized before the full matrix.

**Additional secondary ablations (resource permitting):** four vs six qubits; one vs two vs three circuit layers; no entanglement vs ring CNOT; only prediction consistency vs only representation consistency vs both; different protection margins and perturbation strengths; percent of masked examples used. Keep the final-test set locked while selecting these settings.

---

## 14. Evaluation and statistical plan

### 14.1 Primary endpoint

- **Macro-averaged F1** on the prespecified, leakage-audited held-out BRISC test partition.
- Prespecified main comparison: **ResNet-50 M8 vs ResNet-50 M7**.
- Report the **absolute difference** for each training seed and their mean, each seed's **95% paired group-bootstrap interval** (2,000 replicates over audited leakage groups), training-seed variability, and whether a practically meaningful effect is supported.
- Do **not** infer equality from a nonsignificant difference. If equivalence is of interest, define its acceptable margin and analysis separately before testing.

### 14.2 Required classification metrics

- Accuracy.
- Per-class and macro precision.
- Per-class and macro recall/sensitivity.
- Per-class and macro F1.
- Balanced accuracy.
- Four-by-four confusion matrix.
- Class-specific specificity where meaningful.
- Macro one-vs-rest ROC-AUC whenever every class is present in the evaluated split (reported as undefined otherwise).

### 14.3 Reliability, explanation, and resource metrics

- **Calibration:** reliability diagram, multiclass Brier score (raw sum, range 0–2), and 15-bin expected calibration error; temperature scaling, if used, is fitted on validation data only.
- **Selective prediction:** calibration or confidence threshold chosen on validation data, risk–coverage curve, performance at reported coverage points, and abstention rate.
- **Region evidence:** attention-mask alignment, e.g., soft Dice/overlap where annotations are valid, plus perturbation/occlusion sensitivity. Attention/Grad-CAM alignment is **not** proof of causal explanation or clinical trustworthiness.
- **Robustness:** change in macro-F1/calibration under validated nuisance perturbations; where possible, independent-source error analysis.
- **Cost:** parameters, model footprint, training time, inference latency, GPU utilization/memory (when observable), quantum circuit width/depth and shot setting.
- **Fairness/heterogeneity:** class-wise, source-wise, and imaging-plane breakdowns where metadata support them; do not infer unsupported demographic performance.

### 14.4 Statistical safeguards

- Use paired comparisons on the **same test cases**.
- Resample **patient groups** if reliable IDs exist; otherwise resample duplicate groups and clearly state that unknown patient correlations can remain.
- Report confidence intervals for primary effects; do not rely on highest single-run accuracy.
- Correct or clearly label secondary multiple comparisons.
- Retain all seeds and failures; document run exclusions.
- Do not switch the primary endpoint or test partition after viewing results.

### 14.5 External evaluation decision gate

BDNeuro-MRI may be used as an *external-source* evaluation only if: (a) verified no confirmed source overlap with internal data; (b) class labels align sufficiently; (c) no test-time tuning; and (d) acquisition/source differences are disclosed. If patient independence cannot be established, report this limitation explicitly. External performance is not necessarily a proof of clinical generalization.

---

## 15. Evidence-grounded clinical-information component

### 15.1 Precise objective

Build a **non-prescriptive educational information module** (working name: Evidence-Grounded Tumor Treatment Information System, EGTTIS) linked to the four classifier labels. Its research objective is **traceability and safe handling of incomplete information**, not predicting which medicine an individual should take.

**The output may include:**

- Predicted **dataset class**, with uncertainty/abstention status.
- Brief plain-language category description.
- Clinically relevant information that cannot be inferred from the image alone.
- General diagnostic or management pathways stated with source context.
- Versioned clinical references and when they were reviewed.
- Explicit prompt to seek a qualified medical professional for actual diagnosis and treatment.

**The output must not include:**

- Automatically assigned medicine/drug as patient-specific treatment.
- Personalized dose, duration, contraindication assessment, or treatment sequence.
- Statements that the image prediction confirms pathology, mutation status, grade, or endocrine function.
- “No tumor = healthy brain” guarantees.

### 15.2 Authoritative starting sources

| Dataset class | Candidate evidence source | Missing information that can change management |
|---|---|---|
| Glioma | EANO diffuse glioma guidance [6] | Histology, grade, IDH/MGMT and other molecular features, age, functional status, prior treatment |
| Meningioma | EANO meningioma guidance [7] | Growth, size, location, symptoms, grade, surgical suitability, prior treatment |
| Pituitary | Pituitary Society incidentaloma consensus [8] plus subtype-specific sources as appropriate | Endocrine and visual testing, lesion size/functionality, symptoms, confirmed subtype |
| Non-tumorous | Dataset label definition and carefully selected clinical educational references | Differential diagnosis, imaging sequence/coverage, clinical indication, expert interpretation |

**Clinical-source caveat:** Some references address particular subtypes (e.g., adult diffuse glioma or pituitary incidentaloma), not every lesion in the dataset's broad label. The module must label scope and avoid asserting that guidance covers all cases.

### 15.3 Knowledge-record format

This is the **single project-wide record schema** (Documents 02, 05 and 06 and `master.md` §9.3 refer to it). Each information unit will contain: `record_id`, `category`, `scope_or_subtype`, `clinical_claim`, `source_title`, `publisher`, `source_url_or_doi`, `publication_or_update_date`, `review_date`, `supporting_location`, `required_clinical_variables`, `source_stated_caveats`, `restriction`, `requires_clinician`, and `reviewer_status`. `source_stated_caveats` may quote general eligibility or contraindication statements made by the guideline itself; it never holds a patient-specific assessment.

Use deterministic curated retrieval/rules at first, not unrestricted generative drug advice. Calibrate the model's prediction threshold on validation data. For uncertain predictions or out-of-scope inputs, show an uncertainty warning and avoid category-specific treatment claims.

### 15.4 Proposed evaluation

- Create a predefined evaluation set with representatives of all four classes, uncertain predictions, contradictory/insufficient clinical facts, and unsupported prescription requests. A possible starting design is **80 scenarios (20 per class)**, but freeze this plan before reporting results.
- Record **citation completeness** for every substantive medical statement.
- Record **source support**, **scope correctness**, **appropriate abstention**, and **unsupported personalized-prescription rate**.
- Seek **qualified clinical review** if asserting medically reliable educational performance. Without such review, report only a limited author-performed reference audit.
- Safety target: **no individualized medicine prescriptions**; treat this as a goal to be evaluated, not an achieved result.

---

## 16. Expected deliverables, not expected numerical results

| Deliverable | Verifiable contents | Completion evidence |
|---|---|---|
| D1. Literature matrix | Close papers, designs, datasets, limitations, citations | Search log and comparison table |
| D2. Dataset audit | File manifest, mask pairs, duplicate links, suspect labels, provenance | Reproducible report and reviewed cases |
| D3. Frozen partitions | Train/validation/test grouping rules and CSV IDs | Checksums and signed-off split revision |
| D4. Classical baselines | Weights, configs, logs, predictions | Successful independent reruns |
| D5. TFBI modules | Attention, perturbation, losses, unit tests | Feature/mask alignment and gradient tests |
| D6. VQC + controls | Same-feature quantum and classical heads, circuit specs | Forward/backward test, parameter accounting |
| D7. Ablations | M1–M8 comparisons on three backbones | Repeated runs and metric tables |
| D8. Reliability evaluation | Calibration, abstention, robustness, mask-alignment summaries | Saved plots and per-case data |
| D9. Clinical information audit | Curated record set, source-support log, safety checks | Traceable reference and review records |
| D10. Manuscript | IEEE-style paper, figures, limitations, reproducibility details | Submission-ready source and PDF |

**No numeric accuracy, F1, expected improvement, efficiency gain, quantum advantage, or manuscript acceptance rate is promised.** Possible valuable outcomes include: (a) masks/consistency improve both classical and quantum models similarly; (b) VQC adds no measurable benefit; (c) some settings improve robustness but reduce speed; or (d) no statistically persuasive gains under leakage-aware testing. The final paper should faithfully describe whichever outcome occurs.

---

## 17. Implementation sequence and go/no-go gates

### Phase 0 — Audit and freeze protocol

- Obtain and archive the BRISC release with source and license information.
- Verify classification/segmentation directory organization.
- Create image and mask manifests; inspect sample overlays.
- Detect confirmed duplicates, transformed duplicates, and possible patient groups.
- Freeze split IDs and primary comparison; write the experiment specification.

**GO only if:** manifest checks pass, unresolved critical label/mask errors are quarantined, and no confirmed duplicate/patient group spans the frozen partitions.

### Phase 1 — Classical pilot

- Train conventional ResNet-50 with standard global-pooling classification head.
- Train the architecture-matched classical head.
- Check preprocessing, class alignment, training convergence, and metric calculation.

**GO only if:** inference shapes, loss decrease, per-class predictions, and model checkpoints are reproducible; no test data have been used for tuning.

### Phase 2 — Tumor attention and consistency

- Build supervised attention and verify mask alignment.
- Add protected non-lesion perturbations and audit label preservation.
- Run development pilots of the ResNet-50 classical variants M3 and M7 to check the mask and consistency terms (not reportable runs).

**GO only if:** losses are numerically stable; paired transformations preserve mask alignment; training does not depend on a supplied ground-truth mask at inference.

### Phase 3 — Quantum pilot

- Implement differentiable four-qubit, two-layer VQC.
- Check gradients, expectation-value ranges, parameter counts, reproducibility, and compute cost.
- Compare ResNet-50 M8 vs M7 in development without viewing the final test outcome.

**GO only if:** classical controls use equivalent features, quantum gradient tests pass, and resource cost is manageable or transparently reduced.

### Phase 4 — Full model and ablation study

- Expand to EfficientNet-B0 and MobileNetV2.
- Repeat seed-controlled M1–M8 runs and controlled circuit/perturbation ablations within feasible resources.
- Finalize validation-based model selection and confidence threshold.
- Conduct **one locked internal test evaluation**, followed by qualified external testing.

### Phase 5 — Clinical-information demonstration

- Curate guideline statements and scope labels.
- Implement uncertainty handling and category-limited educational retrieval.
- Perform source/safety audits and obtain expert review if available.

### Phase 6 — Write, verify, submit

- Confirm chosen IEEE conference scope, publisher, indexing, page limit, template, review policy, ethics/AI disclosure requirements, and deadlines from its official site.
- Finish literature matrix; cite all claims; provide reproducible tables, negative results and limitations.
- Apply the **CLAIM 2024** checklist where applicable [10] and IEEE author guidance [9].

---

## 18. Risks, mitigations, and failure contingencies

| Risk | Impact | Mitigation / fallback |
|---|---|---|
| Classification vs segmentation sets do not align one-to-one | Incorrect masks, artificial supervision, leakage | Validate association; use mask-labeled training-only auxiliary subset or redesign supervision transparently |
| Unknown patient identifiers | Patient leakage remains possible | Deduplicate and group known clusters; recover source IDs where feasible; disclose unresolved risk |
| BDNeuro-MRI overlaps with BRISC | Invalid external-test independence | Exclude overlapping groups and/or select a different verifiably independent evaluation source |
| Mask protection erases contextual information | Spurious invariance or missed tumor cues | Mild perturbations, protected margins, visual audit, ablate margin size |
| No masks for no-tumor class | Incorrect empty-mask assumptions | Missing-mask indicator; no empty-mask target and no attention-sparsity penalty in the primary protocol |
| Classifier exploits nonclinical artifacts | Inflated apparent performance | Source/plane breakdowns, artifact checks, stress tests |
| Quantum training too expensive | Incomplete proposed study | Pilot first, efficient frozen-feature trials, transparent compute budget and reduced **predeclared** matrix |
| Quantum offers no gain | Weak positive novelty claim | Report null/negative result; focus on valid methodological conclusions; avoid unsupported superiority claim |
| Insufficient literature originality | Reviewer objection | Search and distinguish exact loss and comparator protocols before submission; revise claim accordingly |
| Unverified medical content | Harmful or misleading information | Curated sources, scope constraints, citation checks, abstention, clinician review where possible |
| Cloud runtime changes | Reproducibility failure | Version lock, environment manifests, checkpoints and deterministic seeds |
| Single 2-D slice is inadequate for diagnosis | Overstated clinical claims | Restrict study to image-level research task; no diagnostic/therapy claims |

---

## 19. Ethical, legal, and reproducibility considerations

**Ethics:** We plan retrospective computational analysis of publicly released, apparently de-identified image data. We must verify data licensing and institutional requirements before research use. Public availability **does not automatically** imply every ethics obligation is waived; do not claim Institutional Review Board approval or waiver unless established for the actual study.

**Privacy:** Do not publish private identifiers or rediscover/release sensitive patient data. Only inspect provenance as permitted by original data terms. Publish hashes/split identifiers in accordance with source licensing and disclosure restrictions.

**Clinical safety:** System outputs are research demonstrations. The clinical-information feature may describe general management considerations from recognized guidelines, with scope limitations; no prescriptive drug advice, no guaranteed negative-screen result, and no clinical deployment.

**Reproducibility:** Publish source code, environment dependencies, preprocessing settings, fixed data IDs/hashes where permitted, seed lists, model configuration, experiment records, and per-case predictions when permitted. Record compute hardware and durations. Archive a stable release where feasible.

**Transparency:** Distinguish proposed from demonstrated contributions; include failed experiments and negative findings. For any final manuscript, verify the current IEEE conference's author and generative-AI disclosure requirements. The AI-generated research prose and code should be reviewed, corrected, and validated by the named authors. Do not fabricate affiliations, funding, clinician approvals, or citations.

---

## 20. Publication and success criteria

### 20.1 Minimum scientific acceptance criteria (internal)

We will consider the computational study ready to be drafted for submission only when:

- [ ] A current, documented related-work search supports a precise distinction of the proposed contribution.
- [ ] BRISC data, classifications, and image–mask associations have been audited.
- [ ] Confirmed patient/duplicate groups do not cross final internal partitions.
- [ ] Source/label integrity and any exclusions are documented.
- [ ] A matched classical baseline and the quantum version have been trained reproducibly.
- [ ] Predefined M8 vs M7 comparison is evaluated without test-set tuning.
- [ ] Metrics, variability, group-aware confidence intervals, and computational costs are reported.
- [ ] Results are discussed even if quantum or mask/consistency gains are absent.
- [ ] Clinical-information sources and abstention rules are audited; no automated prescriptions are claimed.
- [ ] The limitations distinguish image-level and patient-level claims.
- [ ] IEEE venue requirements and CLAIM reporting expectations are addressed.

### 20.2 What success means

**Scientific success** is a reproducible answer to the predefined questions—not achieving an arbitrary high accuracy or proving that quantum is superior. Strong evidence of a real gain, strong evidence of no gain, and an informative diagnosis of why apparent gains disappear under better controls can all make valid research findings. Whether the work is **sufficiently original for a particular conference** depends on related work, execution quality, and reviewer assessment.

### 20.3 Tentative conference title and paper framing

**Provisional title** (project-wide, `master.md` §13.4):

*TFBI-HQML: Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Leakage-Audited Brain MRI Classification*

If the quantum model does not improve on classical controls, the final title should emphasize the **comparative evaluation**, not promise superiority. The evidence-grounded clinical-information demonstration may be included as a brief secondary section or separate system contribution depending on the chosen conference's page limit.

---

## 21. Project folder and document plan

The single canonical project tree is defined in `master.md` §10.2 (documents under `docs/`, source code under `src/tfbi_hqml/`, tracker under `experiments/runs/<run_id>/`, results under `results/`, raw data under `data/raw/brisc2025/`, approved split at `data/splits/brisc_grouped_v1.csv`). `master.md` §4.3 maps the current, not yet assembled, workspace onto it. A `CITATION.cff` file may be added when the code is released publicly. Earlier draft trees in individual documents are superseded by that definition.

**Next action:** Documents 2–6 are drafted. Run the actual BRISC data audit (`master.md` §11, Stages A–B) before any model training. The design protocol can be considered stable, but any evidence-driven revision must be dated and recorded.

---

## 22. Clarifications that must be resolved by actual evidence

These are **not reasons to delay building the first baseline**, but they are mandatory before claiming final results:

1. **Dataset legal terms and exact downloaded version:** verify from release files and repository record.
2. **Image–mask correspondence:** find true matches; do not infer from the counts alone.
3. **Subject-level grouping:** recover IDs when available, otherwise disclose uncertainty.
4. **External-source independence:** inspect BDNeuro-MRI vs all BRISC and source collections.
5. **Clinically acceptable perturbations:** validate through targeted review; revise if damaging.
6. **Quantum-specific novelty:** complete Document 2 search; identify exact prior mathematical similarities.
7. **Compute feasibility:** benchmark one epoch and a small quantum subset before committing to all 72 full runs.
8. **Clinical review:** obtain appropriate expertise before asserting clinical validity of information output.
9. **Publication venue:** choose and verify the current IEEE conference from its official conference site.

---

## 23. Glossary for first-time researchers

| Term | Meaning in this project |
|---|---|
| **MRI** | Magnetic resonance imaging; here, two-dimensional research images, not a full clinical assessment |
| **CNN** | Convolutional neural network, a learned visual feature extractor |
| **Backbone** | The EfficientNet, ResNet, or MobileNet component that extracts features |
| **Attention** | A learned spatial weighting map applied to features; not proof of an explanation |
| **Segmentation mask** | An annotation identifying image pixels within a labeled tumor region |
| **QML** | Quantum machine learning: classical training with quantum-state transformations or representations |
| **VQC** | Variational quantum circuit; parameterized gates optimized using a classical algorithm |
| **Qubit** | Quantum information unit; four simulated qubits are the initial configuration |
| **Ablation** | Systematically remove or add components to identify their contribution |
| **Data leakage** | Information from test cases unintentionally influences training/model selection |
| **Duplicate-group split** | Keeps recognized repeated/related images together in a partition |
| **Patient-level split** | Keeps all images from each patient in one partition; stronger than image-level split |
| **Macro-F1** | Equal-weight mean of the class-specific F1 scores |
| **Calibration** | Agreement between model confidence and observed correctness |
| **Abstention** | System chooses not to provide a class prediction when its uncertainty rule triggers |
| **External testing** | Testing on a source not used in model construction or tuning, after checking independence |
| **Clinical decision support** | Information intended to assist clinicians; not equivalent to autonomous prescribing |
| **Novelty claim** | A demonstrable and properly contextualized contribution beyond known work |

---

## 24. References and verified primary links

**Reference status:** The list below supports this first proposal; it is **not** the 31-source scoping review of Document 02. The BibTeX key for each numbered entry is listed in `08_REFERENCES_README.md`. Verify final bibliographic fields/format when Document 2 and the IEEE manuscript are prepared. Dates and source versions were checked on 5 November 2026.

1. A. Fateh *et al.*, “BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification,” *Scientific Data*, vol. 13, article 361, 5 Feb. 2026. DOI: [10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y). [Dataset access](https://www.kaggle.com/datasets/briscdataset/brisc2025).
2. M. I. K. Hira *et al.*, “BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification,” Mendeley Data, version 9, 12 Oct. 2026. DOI: [10.17632/zwr4ntf94j.9](https://doi.org/10.17632/zwr4ntf94j.9).
3. T.-L. Duong *et al.*, “Does the Quantum Layer Help? A Leakage-Aware Benchmark of Hybrid Quantum–Classical Models for Brain Tumor MRI Classification,” *Diagnostics*, vol. 16, no. 21, article 3485, 24 Oct. 2026. DOI: [10.3390/diagnostics16213485](https://doi.org/10.3390/diagnostics16213485).
4. A. K. Srivastava *et al.*, “Quantum Kernel-Driven Hybrid Neural Network for Brain Tumor Classification,” *IEEE Access*, vol. 14, pp. 47340–47354, published 24 Mar. 2026. DOI: [10.1109/ACCESS.2026.3677204](https://doi.org/10.1109/ACCESS.2026.3677204).
5. Y. Liu *et al.*, “DARE-FUSE: domain aligned evidence guided learning for joint brain tumor MRI segmentation and classification,” *npj Digital Medicine*, vol. 9, article 178, published 2 Feb. 2026. [Article](https://www.nature.com/articles/s41746-026-02365-3).
6. M. Weller *et al.*, “EANO guidelines on the diagnosis and treatment of diffuse gliomas of adulthood,” *Nature Reviews Clinical Oncology*, vol. 18, pp. 170–186, 2021. DOI: [10.1038/s41571-020-00447-z](https://doi.org/10.1038/s41571-020-00447-z). [Open text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7904519/).
7. R. Goldbrunner *et al.*, “EANO guideline on the diagnosis and management of meningiomas,” *Neuro-Oncology*, vol. 23, no. 11, pp. 1821–1834, 2021. DOI: [10.1093/neuonc/noab150](https://doi.org/10.1093/neuonc/noab150). [Open text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8563316/).
8. M. Fleseriu *et al.*, “Pituitary incidentaloma: a Pituitary Society international consensus guideline statement,” *Nature Reviews Endocrinology*, vol. 21, pp. 638–655, published 24 Jun. 2025. [Article](https://www.nature.com/articles/s41574-025-01134-8). **Applicability caveat:** incidentaloma consensus is not a universal treatment protocol for every pituitary tumor.
9. IEEE Author Center for Conferences, “[Structure Your Paper](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/structure-your-paper/).” Consult the selected conference's current call and template.
10. A. S. Tejani *et al.*, “Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update,” *Radiology: Artificial Intelligence*, vol. 6, no. 4, e240300, 2024. DOI: [10.1148/ryai.240300](https://doi.org/10.1148/ryai.240300). [Checklist information](https://pubs.rsna.org/page/ai/claim).

---

## 25. Approval checklist / change log

### Proposal sign-off

- [x] Scientific aim, clinical scope, and four-class label semantics defined.
- [x] Baseline backbones, VQC configuration, and matched-control principle specified.
- [x] Proposed N1 loss and 8-condition ablation identified.
- [x] Internal primary comparison and metric predeclared.
- [x] Dataset-audit and external-source gates documented.
- [x] Educational clinical-information boundaries defined.
- [ ] BRISC images and mask pairs inspected and audit passed.
- [ ] Full prior-work novelty matrix completed.
- [ ] Target conference selected and eligibility/page limits verified.
- [ ] Pilot runtime, gradients, and model shapes verified.
- [ ] Actual findings reported (requires implementation).

### Change log

| Version | Date | Description |
|---|---|---|
| 1.0 | 2026-11-05 | Initial comprehensive proposal compiled from agreed research design, updated against verified publications and dataset descriptions; all results still pending. |
| 1.1 | 2026-11-05 | Reconciled with `master.md`/`config.yaml`: project-wide RQ1–RQ7 and H1–H5 numbering; companion filenames; Rot/CNOT-ring circuit and 24-parameter classical head; BCE-with-logits; removed the no-tumor attention penalty; γ = 0.5, validation grid and 12 px margin; augmentation without flips/crops; batch 4 × 4, 5-epoch warm-up, ReduceLROnPlateau; comparison list; per-seed paired bootstrap (2,000 replicates); 15-bin ECE; unified knowledge-record schema; manifest schemas; folder tree replaced by `master.md` §10.2. No results added. |

---

**End of Document 1.**
