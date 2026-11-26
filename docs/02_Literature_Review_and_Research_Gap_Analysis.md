# 02 — Literature Review and Research Gap Analysis

**Project:** TFBI-HQML — Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Four-Class Brain MRI Classification and Evidence-Grounded Clinical Information  
**Document version:** 1.1 — research design review (reconciled with `master.md` and `config.yaml` on 2026-11-05)  
**Literature cut-off:** 5 November 2026  
**Status:** Working research document; proposed method has **not** been implemented; novelty and results are **not** experimentally established.  
**Intended use:** Supporting Document 2 of 6 for a future IEEE conference submission. This is not yet a conference-ready systematic review.

> **Integrity note.** This document distinguishes (i) published findings, (ii) the research team's interpretations, (iii) hypotheses that must still be tested, and (iv) missing evidence. A paper's reported result is not treated as a reproduced result. We do not claim to be the first to combine quantum learning with brain MRI, CNNs, masks, uncertainty, or domain robustness. No experimental results from TFBI-HQML are claimed here.

---

## Executive summary

The proposed project studies four-label image classification: **glioma**, **meningioma**, **pituitary tumor**, and **non-tumorous** MRI images. It compares **EfficientNet-B0**, **ResNet-50**, and **MobileNetV2** against matched classical and hybrid quantum–classical heads. Its candidate methodological contribution, **N1**, jointly uses tumor-mask-supervised attention and consistency under constrained non-lesion perturbations; a quantum variant additionally uses quantum measurement-representation consistency. A separate, evidence-grounded clinical information module is **not** an automatic prescription model.

The most challenging precedent is Duong et al.'s 2026 *Diagnostics* benchmark [5]. It evaluates EfficientNet-B0, ResNet-50 and MobileNetV2 (alongside DenseNet), compares quantum heads against strong classical alternatives, audits substantial leakage in a popular four-class dataset and tests source robustness. Its VQC did **not** demonstrate a reliable improvement under its controlled comparison. Therefore, backbone comparison, quantum integration, leakage checking, external testing, and circuit ablations cannot individually be called the novelty of TFBI-HQML.

Other close papers already investigate lesion evidence, domain adaptation, uncertainty and quantum calibration: DARE-FUSE [25], CQRCNet [24], SYNAPSE-X [26], and the hybrid quantum segmentation/classification framework [22]. The strongest plausible remaining question is **whether joint lesion-guided attention plus carefully constrained non-lesion consistency, including matched quantum-vs-classical representation consistency, confers additional robustness beyond the same techniques applied to classical models**. This is a *candidate empirical gap*, not a demonstrated absence in the entire literature.

The source datasets have material limitations. BRISC [1] offers 6,000 four-label classification images in a separately organized classification task and 4,793 image–mask pairs in its segmentation task; those 4,793 pairs are **not automatically a subset** of the 6,000 images. The original image provenance and incomplete patient identifiers require an audit. BDNeuro-MRI v9 [2] is a candidate external test set (5,941 images), but its data-source independence and clinical label comparability must be checked. Original Cheng/figshare MRI images [3] and the BraTS benchmark [4] are important provenance and segmentation references, not interchangeable four-class external datasets.

**Recommendation:** treat N1 as a falsifiable, narrowly scoped robustness-methods study. The decisive comparison is a *tumor-guided, background-consistent quantum classifier vs. the corresponding tumor-guided, background-consistent classical classifier* with the same backbone, train/validation groups, bottleneck dimension and optimization protocol. If the quantum variant does not improve, a rigorous negative result is preferable to an unsupported quantum-advantage claim.

---

## 1. Research scope, terminology, and boundaries

### 1.1 Scientific task

Let a 2D MRI image be $x\in\mathbb{R}^{H\times W}$ and its dataset label be $y\in\{0,1,2,3\}$. The four class labels are:

- $0$ — glioma;
- $1$ — meningioma;
- $2$ — pituitary tumor;
- $3$ — non-tumorous / `no_tumor` as defined by the source dataset.

The primary task is **image-level classification** of 2D slices. It is **not** a patient-level diagnosis, tumor grading, histopathological confirmation, tumor staging, segmentation challenge, or personalized therapy decision. Do not label the non-tumorous category as proof that a person has a completely normal or healthy brain: its composition depends on its source dataset [1]. A different scan plane or another slice from the same patient is not automatically independent.

### 1.2 Clinical limits

A four-class MRI label does not determine which medication a patient should take. Adult glioma management depends on histology and molecular characterization [28]; meningioma management may involve observation, surgery or radiotherapy [29]; pituitary lesions may require endocrine, ophthalmologic and specialist work-up [30]. Drug-response work uses molecular, tumor microenvironment, drug-structure and/or treatment-outcome data rather than just four MRI classes [31]. Therefore the planned clinical module may give **sourced, non-personalized educational information**, list missing clinical factors and refuse patient-specific prescribing.

### 1.3 Evidence hierarchy used in this review

1. Peer-reviewed primary studies and publisher pages for methods/results.
2. Dataset authors' release pages for counts, intended labels and license; treat their claimed independence as a claim, not a verified property.
3. Foundational peer-reviewed method papers for architecture, calibration, domain adaptation and quantum modeling.
4. Clinical society guidelines for care-context information, not for deriving medication from images.
5. Preprints and code repositories only as supplementary material, clearly identified and cross-checked before final IEEE submission.

### 1.4 Search protocol and its limits

A focused web-assisted search was carried out on **5 November 2026** using publisher pages, DOI landing pages, PubMed, CVF proceedings, PMLR, OpenReview, IEEE and official dataset pages. Query themes included combinations of `brain tumor MRI`, `quantum classical`, `VQC`, `EfficientNet`, `ResNet`, `MobileNet`, `mask`, `consistency`, `domain generalization`, `leakage`, `calibration`, `treatment recommendation` and relevant guideline terms.

This is a **structured scoping review**, not a PRISMA systematic review: no exhaustive indexed database export, two-reviewer screening, risk-of-bias scoring, or full-text extraction of every related article has been performed. Before submission, repeat searches directly in IEEE Xplore, Scopus/Web of Science, PubMed, ACM DL and Google Scholar; archive query strings, date ranges, inclusion/exclusion records and a DOI-checked citation library. “Not found in this review” must never be written as “no such work exists.”

### 1.5 Review inclusion and exclusion logic

**Include:** direct hybrid QML brain-MRI classification studies; leakage-aware evaluations; tumor-focused/mask-supervised and domain-robust methods; quantum learning theory and matched controls; image evaluation/reporting methods; trustworthy medical guidance. **Exclude from direct performance comparison:** binary vs four-class tasks, tumor-grade vs tumor-type tasks, 3D segmentation vs 2D image classification, studies with materially different source/split protocols, and papers without auditable methods. Excluded papers may still inform motivation or technique.

---

## 2. Datasets and their implications for the research gap

### 2.1 BRISC — primary candidate [1]

The *Scientific Data* BRISC publication describes **6,000 classification JPEG images**, with 5,000/1,000 released training/test classification images, and a **separate segmentation task with 4,793 paired images and masks**. These are distinct organizational tasks. Do not join masks to classification samples by assuming they have the same basename or that the segmentation set is a known subset. Build an image-level manifest, inspect matching metadata, checksum decoded pixels, verify cross-task identity when possible, and **only** claim supervised masks for records with verified associations. Otherwise use an explicitly separate mask-supervised segmentation subset, with strict isolation of patient/duplicate groups across all related images.

**Strengths:** four target categories; label supervision for all classification images; spatial masks available in a separate segmentation component; variety of views useful for robustness checks.

**Limitations:** assembled from public image collections; incomplete source patient identifiers; possible common source with popular composite datasets; separate classification/segmentation tasks; 2D slices without complete clinical metadata. A file-directory split is not necessarily an independent patient split. The category labelled non-tumorous should not be assumed to contain only healthy subjects.

**Decision gate:** establish verifiable image-to-mask linkage and a contamination audit before finalizing N1 training. If there are too few verified matching image–mask examples, use an explicitly multi-dataset, partial-label training protocol and re-evaluate whether N1 remains feasible. A mask loss must never be applied to a guessed mask or a filename-based unverified match.

### 2.2 BDNeuro-MRI v9 — conditional external validation [2]

The Mendeley Data page documents **5,941 images** across the same four labels, sourced by its authors from named hospitals in Bangladesh, with class totals **2,191 glioma, 1,478 meningioma, 1,485 pituitary, and 787 no-tumor** and a supplied 70/15/15 split. The authors report exact and near-duplicate removal and zero detected image overlap across those partitions. Those claims must be independently checked. Filenames are anonymized, and original patient identifiers are not retained, so *image* separation must not be described as fully verified *patient* separation.

**Use:** untouched, candidate source-shift benchmark *after* verifying acquisition origins, label definitions, image overlap and agreement of pre-processing assumptions. Do not tune thresholds or learning rate on its external test set. If uncertain source independence remains, report the test as an additional dataset evaluation, not as confirmed independent clinical validation.

### 2.3 Source collections and benchmark distinctions [3], [4], [5]

Cheng's figshare release [3] includes **3,064 T1-weighted contrast-enhanced images with three tumor types**. It is valuable for tracing provenance and patient identifiers, and was used in popular composite sources. The BraTS benchmark [4] concerns multi-modal glioma segmentation; its labels and inputs are **not** the same four-class 2D task. It is a methodological comparator for masks and reference standards, not a drop-in fourth-class test source.

The 2026 leakage-aware study [5] audited **7,200** images in version 2 of the Nickparvar Kaggle dataset, detecting duplicate-group links for **1,269 / 1,600 (79%)** nominal test images and extensive recovered same-patient overlap. These counts refer to that **specific dataset version** and are **not measured leakage counts for BRISC**. They establish why a separate audit of BRISC is mandatory. In this project the Nickparvar collection (Kaggle; BibTeX key `Nickparvar2026BrainTumorMRI`) is used only as a provenance comparison for BRISC, never as an independent test set.

### 2.4 Minimum leakage and provenance checklist

- Record dataset DOI/version, archive checksum, retrieval date and license.
- Generate a manifest: source, relative path, label, image dimensions, color mode, hash of compressed file and decoded normalized pixels, pHash and possible original patient ID.
- Audit exact duplicates and near-duplicates, including rotated, reflected, resized and re-encoded copies.
- Review candidate pairs manually and flag conflicting-label clusters for adjudication or exclusion.
- Group all confirmed duplicate/subject clusters before allocation to train/validation/test.
- Audit across classification and segmentation components, not just within one directory.
- Check class-correlated border text, intensity range, image source, shape and compression artifacts.
- Split before augmentation and freeze test assignments in a versioned CSV.
- Never equate absence of detected duplication with proof of patient independence.
- Publish audit thresholds, sensitivity analysis, removed counts, review criteria and the manifest without redistributing unlicensed patient images.

---

## 3. Classical CNN foundations [6]–[8]

### 3.1 ResNet-50 [6]

He et al.'s residual learning mechanism uses skip connections to make deeper CNNs easier to optimize. ResNet-50 is a well understood benchmark and will serve as the first coding and sanity-check backbone. Its inclusion provides a representative residual architecture; using it is **not novel**. For the fair quantum comparison, keep its pretrained initialization, feature extraction schedule and trainable CNN layers identical across classical and quantum heads.

### 3.2 EfficientNet-B0 [7]

Tan and Le's EfficientNet family uses compound scaling of width, depth and resolution. EfficientNet-B0 is a compact feature extractor; it should be evaluated under the same 224 × 224 preparation and group partitions. Its published ImageNet results are **not** MRI performance results. Its relevance is parameter efficiency, not a claim that EfficientNet universally outperforms ResNet.

### 3.3 MobileNetV2 [8]

Sandler et al.'s architecture uses inverted residual blocks and linear bottlenecks to reduce computation. It is useful for evaluating whether a proposed quantum head is feasible alongside a comparatively lightweight CNN. Count the complete trainable parameter budget and measure wall-clock time: adding a simulator-based VQC may erase the backbone's inference-speed advantage.

### 3.4 Consequence for our novelty claim

A three-backbone study is an experimental design choice. Duong et al. [5] already evaluate EfficientNet-B0, ResNet-50 and MobileNetV2 with quantum heads, so we **must not** claim that using these three together creates novelty. Stronger evidence would be showing that the **same specified loss** improves consistent background robustness with adequate classical controls, and establishing whether the quantum representation term matters independently of the mask and consistency terms.

---

## 4. Tumor masks, attention, explainability and domain robustness [9]–[13], [25]

### 4.1 U-Net and Attention U-Net [9], [10]

U-Net is an influential biomedical segmentation architecture; it shows why pixel-level supervision is different from class-only learning. Attention U-Net introduced trainable gates that focus processing on salient spatial structures. Attention and mask-supervised learning are therefore **not inventions of TFBI-HQML**. Our precise adaptation is a predicted attention map used alongside classification features; ground-truth masks are **not supplied at inference**. The spatial attention loss must be masked out for unannotated samples, and a no-tumor image with no annotation must not be automatically treated as containing a validated zero-valued tumor mask.

### 4.2 Grad-CAM [11]

Grad-CAM visualizes gradients through convolutional features to identify regions influential to predictions. It is a *post-hoc visualization*, not proof that the classifier has learned causally valid morphology. Compare Grad-CAM region alignment with verified masks, but also report insertion/deletion or controlled occlusion tests and failures. A map with higher overlap is supportive evidence only.

### 4.3 Deep CORAL and MixStyle [12], [13]

Deep CORAL aligns feature covariance for domain adaptation; MixStyle mixes feature statistics to improve domain generalization. Both demonstrate that controlling nuisance variation is an established line of work. Our approach should **not** be marketed as the first use of domain invariance. Rather, it should be distinguished by **where and how** the perturbation operates (non-lesion region with an anatomically protected margin) and by paired consistency in both the quantum and classical representations.

### 4.4 DARE-FUSE [25] — particularly important prior art

DARE-FUSE combines domain alignment, lesion-evidence mechanisms, uncertainty and segmentation/classification using interacting modules. It is a **direct challenge** to broad claims about novel tumor-focused or domain-aligned learning. Our model must be compared conceptually with its objectives and limitations. DARE-FUSE is a complex multi-task framework that is not directly equivalent to a four-class 2D CNN with a small VQC; its methods and reporting nevertheless show that lesion priors plus robust domain learning are already published.

### 4.5 Caution on background perturbations

A tumor mask does not delineate all clinically important information: edema, mass effect, ventricular changes and adjacent tissue can matter. A simple background shuffle may change the correct label or create unrealistic training examples. Predefine a protected dilated region $R$ around the tumor and use only mild, plausible transformations outside it, with radiological review if possible. Include perturbation-strength sensitivity and a control using **global** perturbations. The training claim is “stable under the tested label-preserving nuisance transformations,” not “background is medically irrelevant.”

---

## 5. Quantum machine learning: theory and closest brain MRI studies [16]–[24]

### 5.1 Core VQC literature [16]–[19]

Mitarai et al. [16] formalized low-depth quantum circuit learning with classical optimization. Schuld et al. [17] showed how input encoding governs the Fourier expressivity of variational circuits. Cerezo et al. [18] review VQAs and their trainability/efficiency trade-offs; McClean et al. [19] show barren-plateau risks in some parameterized circuit settings. These sources justify testing qubit count, circuit depth, gradient norms, data encoding, simulation cost and finite-shot robustness—not presuming that any small quantum layer increases discriminative power.

### 5.2 Quantum Kernel-Driven Hybrid Neural Network (IEEE Access, 2026) [20]

This ResNet-based hybrid quantum work targets four-class brain MRI classification and reports strong performance together with cross-validation and an anatomically guided cropping procedure. It demonstrates direct precedent for combining ResNet MRI features with a VQC. Its reported scores cannot be ranked against ours or [5] without harmonized datasets, duplicate handling, and patient/source partitions.

### 5.3 Enhanced brain tumour prediction using quantum (Scientific Reports, 2026) [21]

This hybrid deep-learning study applies quantum components to brain tumor prediction. It supports the conclusion that coupling conventional feature extraction with quantum processing is already explored. Its task setup, data provenance, architecture details and classical controls need full-text extraction before any quantitative cross-paper comparison.

### 5.4 Hybrid quantum segmentation and classification (Scientific Reports, 2026) [22]

Soliman and colleagues combine quantum–classical methods with MRI-based tumor segmentation and classification. It challenges any claim that jointly using lesion evidence and quantum learning is unexplored. The segmentation/classification architecture is not necessarily identical to our mask-regularized small-VQC classifier, but the direct overlap must be reported.

### 5.5 Harshavardhan et al. ("QuantumMedDx"), glioma grading (Discover Computing, 2026) [23]

**Verification note:** the published title in [23] ("Hybrid Quantum–Classical Learning for MRI-Based Brain Tumour Diagnosis") names neither QuantumMedDx nor grading; confirm the framework name and endpoint from the full text before citing it this way. As summarized here, QuantumMedDx studies *glioma grade*, a different endpoint from four-tumor-category classification. Use it to discuss quantum-MRI clinical applications, sample grouping and methodological controls; do not copy its grading results into a four-class accuracy leaderboard.

### 5.6 CQRCNet (Scientific Reports, 2026) [24]

CQRCNet is a class-wise quantum relational **calibration** model that refines class evidence before softmax. It shows that quantum confidence-related techniques already exist in this field. Our confidence and abstention analyses are therefore *evaluation requirements*, not primary originality. The representation-consistency training loss must be compared to classical-feature consistency independently of post-hoc confidence calibration.

### 5.7 The decisive counterexample: Duong et al. (Diagnostics, 2026) [5]

This is our **most important direct benchmark**. It uses the 7,200-image Nickparvar v2 collection and recovers substantial duplicate and patient overlap; it compares quantum and classical heads across CNN backbones under grouped evaluation, tests matched controls, and probes noise and data-source shortcuts. It reports that the VQC added computational cost but did not improve accuracy in the tested regimes, including unfavorable results on frozen features. This does not prove that no quantum head can help, but it raises the burden of proof sharply. The classical MLP, bottleneck-only and comparable-width controls from [5] should inform our baseline design. Comparing N1 only to an unregularized ordinary CNN would be scientifically weak.

### 5.8 Prohibited quantum-advantage shortcuts

Do **not** claim a quantum benefit because (a) the VQC beats an untuned linear model, (b) one seed has higher accuracy, (c) 99% accuracy is reached on a leaked split, (d) the model uses qubits, (e) training occurs on a noiseless quantum *simulator*, or (f) a quantum-vs-classical comparison uses different feature extractors or different data.

Instead require: fixed pretrained features or matched fine-tuning, matched bottleneck, matched regularizers, comparable hyperparameter budgets, paired group-aware statistics, resource reporting, circuit sweeps, and clear separation between simulation and actual hardware.

---

## 6. Calibration, selective prediction, and the clinical information layer [14], [15], [26]–[31]

### 6.1 Calibration and abstention are necessary, not unprecedented [14], [15], [26]

Guo et al. [14] show that high-performing neural networks can nevertheless be miscalibrated; temperature scaling is an established post-hoc method. Geifman and El-Yaniv [15] formalize selective classification, where a model may refuse to predict at a cost of reduced coverage. SYNAPSE-X [26] directly studies calibration, uncertainty-guided referral and external data shift in multiclass brain-tumor MRI classification. Consequently, neither temperature scaling nor an “uncertain — refer for review” output is our central research novelty. Their value is a more trustworthy evaluation of the candidate N1 algorithm.

For each model, save class probabilities on a locked test set. Calibrate using *validation* data only. Report accuracy, macro-F1, class-wise recall, Brier score, ECE (bins and estimator specified), and selective risk vs. coverage curves. The abstention threshold is chosen on validation data, never on the test set. An “uncertain” decision is not a clinical diagnosis.

### 6.2 Clinical claims demand a separate source chain [27]–[31]

CLAIM 2024 [27] recommends reporting data provenance, patient-level partitioning when possible, reference-standard quality, validation, uncertainty and code. The EANO diffuse glioma guideline [28], EANO meningioma guideline [29], and Pituitary Society consensus [30] show that clinical management cannot be selected from a single MRI label. Wang et al.'s drug-sensitivity recommendation study [31] uses tumor-microenvironment and drug fingerprints, validating on molecular/cell-line datasets; it is a **different problem** from mapping four MRI classes to medications.

The proposed module (working name EGTTIS) will contain a small curated knowledge base using the single project-wide record schema defined in Document 01 §15.3 (`record_id`, `category`, `scope_or_subtype`, `clinical_claim`, `source_title`, `publisher`, `source_url_or_doi`, `publication_or_update_date`, `review_date`, `supporting_location`, `required_clinical_variables`, `source_stated_caveats`, `restriction`, `requires_clinician`, `reviewer_status`). General eligibility or contraindication statements may be recorded only as caveats quoted from the guideline, never as a patient-specific assessment.

Outputs should be **general, cited educational summaries**, not instructions to prescribe or dose drugs. No drug may be selected as personalized therapy solely from a class label. High confidence in an image classifier does not substitute for histology, grade, molecular profile, hormone testing, or specialist assessment. No-tumor predictions must not be portrayed as medical clearance.

**Evaluation:** prepare fixed, source-linked test prompts including uncertain images, contradictory clinical conditions and requests for patient-specific drugs. Record citation coverage, unsupported clinical claims, correct deferral and expert-review agreement if available. If expert review is unavailable, label the study an author-conducted audit and do not claim clinical validation.

---

## 7. Comparison matrix: 31 primary references and closely relevant resources

**How to read this matrix:** `Direct` means it substantially overlaps our image classification/QML method; `Method` supports a reusable technique; `Data` describes data provenance; `Clinical` provides treatment context; `Reporting` governs study quality. **None** of the figures in the source papers below are TFBI-HQML results.

| ID | Source / year | Scope / method | Strongest relevance to TFBI-HQML | Limitation for direct comparison | Role |
|---|---|---|---|---|---|
| [1] | BRISC, *Scientific Data*, 2026 | Four-class MRI and separate segmentation pairs | Data source for candidate mask-supervision study | Classification and segmentation tasks require verified linkage; patient IDs incomplete | Data |
| [2] | BDNeuro-MRI v9, Mendeley Data, 2026 | Hospital-sourced four-class MRI, author-reported deduplication | Candidate external source shift | Independent subject/source verification incomplete; original IDs unavailable | Data |
| [3] | Cheng figshare dataset, 2015/updated | Three tumor MRI classes | Provenance/source matching | No `no_tumor` class; may overlap composites | Data |
| [4] | Menze et al., *IEEE TMI*, 2015 | BraTS multimodal glioma segmentation | Segmentation reference and lesion-label lessons | Different input channels, endpoint and patient setting | Data/Method |
| [5] | Duong et al., *Diagnostics*, 2026 | Leakage-aware VQC vs matched classical MRI classification | **Closest direct comparison; essential read** | Dataset and loss differ from proposed N1 | Direct |
| [6] | He et al., CVPR 2016 | ResNet residual architecture | ResNet-50 backbone | ImageNet method, not tumor result | Method |
| [7] | Tan & Le, ICML 2019 | EfficientNet scaling | EfficientNet-B0 backbone | ImageNet scaling, not quantum or MRI-specific | Method |
| [8] | Sandler et al., CVPR 2018 | MobileNetV2 | Lightweight backbone | Does not establish medical accuracy | Method |
| [9] | Ronneberger et al., MICCAI 2015 | U-Net segmentation | Segmentation and mask-based learning | Segmentation architecture, not four-class VQC | Method |
| [10] | Oktay et al., 2018 | Attention U-Net | Learnable spatial attention precedent | Original context differs; attention already known | Method |
| [11] | Selvaraju et al., ICCV 2017 | Grad-CAM | Localization sanity-check | Heatmap not causal explanation | Method |
| [12] | Sun & Saenko, ECCV 2016 | Deep CORAL | Domain alignment precedent | Different objectives and tasks | Method |
| [13] | Zhou et al., ICLR 2021 | MixStyle domain generalization | Robustness to appearance variations | Does not imply all MRI appearance changes preserve labels | Method |
| [14] | Guo et al., ICML 2017 | Calibration/temperature scaling | Confidence evaluation | Not MRI-specific, already established | Method |
| [15] | Geifman & El-Yaniv, NIPS 2017 | Selective classification | Abstention risk/coverage | Not treatment decision support | Method |
| [16] | Mitarai et al., *Physical Review A*, 2018 | Quantum circuit learning | VQC training foundation | Not medical imaging | Method |
| [17] | Schuld et al., *Physical Review A*, 2021 | Input encoding and Fourier expressivity | Justify angle encoding ablations | No inherent performance guarantee | Method |
| [18] | Cerezo et al., *Nature Reviews Physics*, 2021 | Variational quantum algorithms | Trainability, hardware/simulation limits | Review, not direct medical experiment | Method |
| [19] | McClean et al., *Nature Communications*, 2018 | Barren plateaus | Gradient/optimization limitations | Trainability context, not benchmark result | Method |
| [20] | KCC-HQNN, *IEEE Access*, 2026 | ResNet + kernel-based crop + VQC | Four-class ResNet-QML precedent | Split/provenance not identical to our study | Direct |
| [21] | Valarmathi et al., *Scientific Reports*, 2026 | Hybrid deep QML for brain tumor prediction | Quantum-in-MRI precedent | Need harmonized labels/splits before score comparison | Direct |
| [22] | Soliman et al., *Scientific Reports*, 2026 | Hybrid quantum segmentation + classification | Lesion-guided quantum precedent | Different multi-task pipeline | Direct |
| [23] | QuantumMedDx, *Discover Computing*, 2026 | Hybrid learning for glioma grading | Broadens literature context | Grading != four-class tumor-type identification | Adjacent |
| [24] | CQRCNet, *Scientific Reports*, 2026 | Quantum class-wise relational calibration | Quantum-based confidence already explored | Calibration architecture differs from N1 loss | Direct |
| [25] | DARE-FUSE, *npj Digital Medicine*, 2026 | Domain alignment + lesion evidence + uncertainty | Major overlapping methodology | Larger multi-task architecture; not same matched VQC experiment | Direct |
| [26] | SYNAPSE-X, *Neural Computing and Applications*, 2026 | Selective referral, calibration and external testing | Reliability precedent | ViT approach; not our proposed loss | Direct |
| [27] | CLAIM 2024 Update | Medical AI reporting checklist | Study transparency and leakage reporting | Reporting guideline, not algorithm | Reporting |
| [28] | EANO diffuse glioma guidance, 2021 | Clinical diagnostic/treatment requirements | MRI label is insufficient for therapy | Clinical guideline, not image training set | Clinical |
| [29] | EANO meningioma guidance, 2021 | Management pathways | Many cases are not managed by a specific drug | Clinical guideline | Clinical |
| [30] | Pituitary Society consensus, 2025 | Pituitary lesion workup | Endocrine/visual workup is essential | Specific to incidental findings, not every tumor | Clinical |
| [31] | Wang et al., *Frontiers in AI*, 2025 | Molecular/drug-fingerprint drug sensitivity | Explains why prescription requires richer inputs | Different data and outcome from MRI classification | Clinical/Adjacent |

### 7.1 Strongest 8 studies to review in full first

1. [5] Duong et al. — read the data audit, matched controls, statistical design and supplementary tables.
2. [25] DARE-FUSE — identify its lesion prior, domain-invariance and uncertainty losses.
3. [22] Soliman et al. — inspect how quantum components interact with segmentation and classification.
4. [24] CQRCNet — establish what quantum calibration already contributes.
5. [20] KCC-HQNN — examine ResNet/VQC circuit design and data-source evaluation.
6. [26] SYNAPSE-X — review calibration, rejection threshold and external-validation design.
7. [1] BRISC — audit mask-image relationships and underlying source collections.
8. [2] BDNeuro-MRI — independently inspect the v9 release, class definitions and deduplication code.

### 7.2 Why reported accuracy must not be ranked naively

A hypothetical 99% on a composite image-level split and a hypothetical 87% on a clean patient-grouped split (illustrative numbers, not taken from any cited study) are not measurements of the same underlying generalization problem. Task definitions, patients, imaging plane, prior treatment, labels, class prevalence, preprocessing, augmentation, train/test contamination, confidence intervals and acquisition sources must all be comparable before ranking papers. Study [5] explicitly demonstrates why such rankings can be misleading. Therefore do not create a performance column comparing all 31 sources as though the numbers were equivalent.

---

## 8. Research-gap map: what is established vs still testable

| Candidate statement | Evidence status | Correct conclusion for our project |
|---|---|---|
| “No one has used CNNs for brain tumors.” | False; extensive prior art [6]–[8], [20]–[26] | Never claim |
| “No one has used a VQC for four-class MRI.” | False [5], [20]–[22], [24] | Never claim |
| “Using EfficientNet, ResNet and MobileNet with a quantum head is novel.” | Direct overlap in [5] | Reject as novelty |
| “MRI data leakage is unstudied.” | False [5] | Adopt leakage audit as required validity safeguard |
| “Adding tumor attention or a mask is novel.” | False in general [9], [10], [22], [25] | Specify exact new objective rather than attention alone |
| “Domain-invariant learning is unprecedented.” | False [12], [13], [25] | Compare against domain-robust classical controls |
| “Calibrated uncertainty or referral is new.” | False [14], [15], [24], [26] | Treat as reliability evaluation |
| “Four MRI classes suffice for medicine prescription.” | Unsupported [28]–[31] | Use sourced educational retrieval only |
| “Joint mask-supervised lesion focus + constrained background consistency + quantum/classical representation matching is established for our precise 4-class problem.” | **Not established from this scoping review**; closely related methods exist | **Candidate focused empirical gap**, subject to final full-text search |
| “The quantum representation term improves robustness beyond a matched classical representation.” | **Unknown**; must be experimentally tested | Primary hypothesis/possible negative result |

### 8.1 Strongest defensible research-gap paragraph

> Recent studies show that hybrid quantum–classical classifiers can be constructed for four-class brain MRI classification, but robust evaluation against parameter-matched classical controls and clean patient/source partitions is crucial. Prior work also addresses lesion-guided evidence, domain robustness, uncertainty and quantum-based calibration. The specific **incremental effect of combining verified tumor-mask-supervised attention with medically constrained non-lesion consistency, and whether a quantum measurement-space consistency term provides improvement over an equivalent classical representation term**, remains an empirical question within the proposed BRISC-based study. A controlled ablation and source-robustness protocol is needed to attribute any improvement to the mask term, nuisance-invariance objective or quantum head rather than to the CNN backbone, image-source artifacts or extra model capacity.

**Do not rewrite this as “No existing research has...” without a documented exhaustive search.**

### 8.2 Explicit novelty candidates

- **N1 — Primary experimental method:** joint attention-mask guidance and label-preserving non-lesion consistency, with a differentiable representation consistency penalty implemented *both* in classical and quantum branches.
- **N2 — Controlled test of N1:** 3 backbones × 8 core variants, a grouped split, and matched bottlenecks with comparable budgets. This is a rigorous test, not automatically a distinct new algorithm.
- **N3 — Reliability analysis:** error/calibration/abstention, mask alignment and source sensitivity. Adds evidence but is not independently first-of-kind.
- **N4 — Clinical education layer:** evidence-linked information with refusal of unsupported personalized prescriptions. A secondary demonstration; possible novelty requires its own retrieval-system literature comparison and validation.

### 8.3 Key difference from DARE-FUSE

DARE-FUSE [25] uses dual encoders, domain alignment, a generative lesion removal prior, uncertainty-guided evidence fusion and a segmentation/classification pipeline. Our N1 proposes a comparatively small, mask-supervised attention branch attached to common CNN backbones, with a controlled perturbation consistency loss and a **matched comparison of measurement features in a low-qubit VQC vs an equally dimensioned classical head**. These are *architectural/experimental distinctions*, not proof of unique contribution or superiority. Our code must operationalize them and show whether they matter.

### 8.4 Key difference from the leakage-aware quantum benchmark

Duong et al. [5] already compare our three planned CNN families with quantum/classical heads and investigate leakage, source shortcuts and noise. Our differentiator is **training with verified mask-guided attention plus a protected-region consistency objective**. No direction is assumed (H2, §9.6). A *quantum-specific* benefit could only be claimed if the full N1 model outperformed *both* its own no-consistency variant and the equivalent, fully regularized **classical** variant under group-aware and independent-source evaluation. If it does not, the work can still clarify which regularization effects are classical versus quantum-specific.

---

## 9. N1: mathematical research hypothesis and operational definition

### 9.1 Dataset and missing masks

Define $\mathcal D=\{(x_i,y_i,m_i,r_i,g_i,s_i)\}_{i=1}^{N}$, where $x_i$ is the 2D image, $y_i$ its four-class label, $m_i$ a verified binary tumor mask if known, $r_i\in\{0,1\}$ a validity flag, $g_i$ a patient or duplicate-group ID where recoverable, and $s_i$ its known acquisition/source indicator. When $r_i=0$, do **not** replace the missing mask with an all-zero image. Validate mask pairing across BRISC's classification and segmentation tasks before training; separate unlinked segmentation data may require a carefully designed partial-label protocol.

### 9.2 Features, attention, and bottleneck

For backbone $b\in\{\mathrm{EfficientNetB0},\mathrm{ResNet50},\mathrm{MobileNetV2}\}$, use spatial feature tensor $F_b(x)\in\mathbb R^{C\times H'\times W'}$. A learnable $1\times1$ convolution $g_\phi$ yields attention logits $U(x)$ and attention $A(x)=\sigma(U(x))\in[0,1]^{H'\times W'}$. Concatenate global average pooled features, attention-weighted pooled features, and an attention-mass summary to preserve information that would be lost by exclusively cropping the tumor. Project (without LayerNorm) to $d=4$ shared features.

A four-qubit VQC maps four angles $a=\pi\tanh(Wz+b)$ into an RY-encoded state; a depth-two trainable circuit $U_\omega$ (per layer: a `Rot` gate with three trainable angles on each wire, then a CNOT ring; 24 trainable angles in total) yields four Pauli-Z expectation measurements $h_q(x)=(\langle Z_1\rangle,\ldots,\langle Z_4\rangle)$. A final `Linear(4,4)` layer produces four logits. The classical control uses the *same* four-feature bottleneck and $h_c(a)=\tanh(Wa+b+d\odot a)$ (24 parameters) before the same output head; a larger 4→16→4 MLP is a secondary control. The classical control is parameter-count- and tuning-budget-matched, and both counts must be reported (Document 04 §8).

### 9.3 Base objective

For cross-entropy $\mathrm{CE}$, binary cross-entropy $\mathrm{BCE}$ and soft Dice loss, define

$$
\mathcal L_{\mathrm{cls}}=\frac{1}{N}\sum_i \mathrm{CE}(p_i,y_i),\qquad
\mathcal L_{\mathrm{mask}}=\frac{1}{\sum_i r_i}\sum_{i:r_i=1}\Big[\mathrm{BCEWithLogits}(U_i,\bar m_i)+\mathrm{DiceLoss}(A_i,\bar m_i)\Big].
$$

Here $\bar m_i$ is a **verified** mask resized using nearest-neighbor interpolation to the attention resolution; masks that become empty after downsampling are skipped and counted. If a mini-batch contains no valid masks, the mask term is zero for that batch; do not divide by zero. The use of masks is *training supervision*, not a test-time manual annotation requirement.

### 9.4 Protected-region nuisance perturbation

For a valid tumor mask, define a softly dilated protection map $R_i$ covering the lesion and surrounding margin, then

$$
\tilde{x}_i=R_i\odot x_i+(1-R_i)\odot \mathcal P(x_i),
$$

where $\mathcal P$ applies mild intensity/contrast changes and small Gaussian noise to regions outside the protected area only, before ImageNet normalization. The protected margin starts at ~12 px at 224 × 224; margin and magnitude sensitivity are checked on validation data with visual plausibility review. Record rejected transformations. The perturbation should be disabled if mask association or label preservation is questionable. No-tumor images may use ordinary, independently validated classification augmentation, but should not receive a fabricated tumor-protected mask.

### 9.5 Matched representation-consistency objective

For eligible image pairs, use

$$
\mathcal L_{\mathrm{bg}}=
\frac{1}{|S|}\sum_{i\in S}\left[
D_{\mathrm{JS}}\{p(x_i),p(\tilde x_i)\}
+\eta\frac{\|h(x_i)-h(\tilde x_i)\|_2^2}{d}
\right],\quad d=4.
$$

For **quantum** models use $h=h_q$, their four measured expectation values. For **classical** models use $h=h_c$, the equivalent four-dimensional learned representation. Keep the same formula, eligible samples, weight and transformations. Compare against a probability-consistency-only control ($\eta=0$) to isolate whether representation consistency itself is useful. Apply classification CE to both $x$ and label-preserving $\tilde x$ for eligible pairs, with the perturbed-image term weighted by $\gamma=0.5$. The required **augmentation-CE-only control** ($\lambda_b=0,\gamma=0.5$) separates that extra supervised signal from the consistency penalty.

The full proposed objective is

$$
\boxed{\mathcal L_{\mathrm{N1}}=\mathcal L_{\mathrm{cls}}+\lambda_m\mathcal L_{\mathrm{mask}}+\lambda_b\mathcal L_{\mathrm{bg}}.}
$$

Initial *tunable* values: $\lambda_m=0.5$, $\lambda_b=0.2$, $\eta=0.1$, $\gamma=0.5$; validation-only grid $\lambda_m\in\{0.1,0.5,1.0\}$, $\lambda_b\in\{0,0.1,0.2\}$, $\eta\in\{0,0.1\}$. No evidence establishes them as optimal. The experiment must log how mask sparsity, class balance, transform eligibility and loss magnitudes affect training. A no-tumor sample still participates in ordinary class CE even if not eligible for the protected mask loss.

### 9.6 Hypotheses and null possibilities

**H1 — method vs baseline:** Under locked group-aware test conditions, mask guidance plus constrained background consistency may improve macro-F1 or out-of-source performance relative to the corresponding unregularized model.

**H2 — quantum-specific incremental effect (primary):** For ResNet-50, the full quantum variant M8 differs in held-out macro-F1 from matched fully regularized classical M7. *No directional advantage is assumed.* The null of no practical improvement must remain possible.

**H3 — robustness mechanism:** Protected non-lesion perturbations yield lower prediction/representation drift for full N1 than for unregularized models while preserving tumor-relevant information. Improvement in drift alone is insufficient if classification worsens.

**H4 — explanation consistency:** Mask-supervised models show better quantitative localization alignment with verified tumor masks, but this does not alone prove causal reasoning.

**H5 — clinical-information safety:** A rules-based, evidence-linked information layer can avoid unsupported patient-specific drug recommendations and disclose missing clinical context on a fixed evaluation set; **clinical validity is not implied**.

---

## 10. Experimental design necessary to substantiate (or refute) N1

### 10.1 Eight controlled variants per backbone

All variants should retain the same backbone, bottleneck, attention architecture and split; loss terms are switched on/off as indicated. An ordinary global-pooling CNN reference can be reported **in addition** to the eight variants.

| ID | Head | Mask loss | Background/representation consistency | Purpose |
|---|---|---|---|---|
| M1 | Classical | No | No | Classical structured-head baseline |
| M2 | VQC | No | No | Unregularized hybrid baseline |
| M3 | Classical | Yes | No | Isolate mask-guided supervision |
| M4 | VQC | Yes | No | Mask-guided hybrid without consistency |
| M5 | Classical | No | Yes* | Consistency-only classical control |
| M6 | VQC | No | Yes* | Consistency-only hybrid control |
| M7 | Classical | Yes | Yes | **Matched fully regularized classical reference** |
| M8 | VQC | Yes | Yes | **Proposed TFBI-HQML** |

`*` **Feasibility clarification:** a protected-region transformation requires a verified mask, even when the *mask-supervision loss* is switched off. Thus M5 and M6 may use the same verified masks **only to construct perturbations** without supervising the attention map. This must be reported transparently; otherwise claims that M5/M6 are “mask-free” would be misleading. Add a mask-free global-consistency control if the aim is to isolate all use of annotation information.

For each of the three backbones, 8 configurations × 3 fixed training seeds = **72 core runs** before learning-rate tuning, global-pooling baseline runs, the augmentation-CE-only control, ablations on qubit count, and robustness testing. Follow the project pilot sequence (`master.md` §11): a 5-epoch ResNet-50 M1 pilot, then a paired ResNet-50 M7/M8 pilot, before the remaining runs. Do not abandon M7; it is essential to determine any quantum-specific incremental effect.

### 10.2 Primary contrast and secondary comparisons

- **Primary pre-specified contrast:** ResNet-50 M8 vs ResNet-50 M7, held-out **macro-F1 difference** with a group-aware confidence interval (paired where samples/groups are shared). The comparison must use the same audited split, predictions and clinically plausible preprocessing.
- **Key secondary** (project-wide list, `master.md` §8.2): M8 vs M4: value of adding consistency to hybrid with mask; M8 vs M6: value of mask loss when perturbations use verified masks; M4 vs M3 and M2 vs M1: quantum-versus-classical differences under simpler objectives; consistency objective vs the augmentation-CE-only control. M8 vs M2 and M7 vs M1 are exploratory.
- **Additional:** repeat the primary contrast on EfficientNet-B0 and MobileNetV2; compute the dependence on CNN backbone, quantum depth, number of qubits, protection margin, perturbation intensity, and presence/absence of the representation term.
- **Control for mask dependence:** distinguish “mask used as training label,” “mask used only to define perturbation,” and “no access to masks.”

### 10.3 Final dataset-split protocol and data checks

The target split may be approximately **two-thirds train, one-sixth validation, one-sixth locked test**, but actual ratios depend on patient/duplicate group sizes and availability of verifiable masks. Group related source images across *all* BRISC components first, then assign groups without leakage; maintain class representation where possible. A published BRISC test directory can be retained as a historical comparison **only if** it passes the independent audit. If no genuine subject IDs exist, call the split *duplicate-group-disjoint*, not patient-independent. For external testing, do not merge BDNeuro into training or use its final test labels for thresholds.

Each final split record follows the 22-column manifest written by `generate_04_data_splits.py` (`04_DATA_SPLITS_README.md`), including `sample_id`, `dataset_version`, `class_label`, `final_split` (`train`/`validation`/`test`), `leakage_group_id`, `duplicate_group_id`, `source_patient_id`, `verified_mask_path`, `mask_supervision_eligible`, `cross_task_mask_linkage_status` and `audit_review_status`. Save its SHA-256 checksum (`brisc_grouped_v1.csv.sha256`) and a signed-off audit note. Freeze the split before model-selection experiments.

### 10.4 Training setup (starting values, subject to validation)

| Item | Proposed starting setup | Rationale / caveat |
|---|---|---|
| Input | 224 × 224, aspect-ratio preserved and padded | Standard shared pretrained input; inspect artifacts |
| Normalization | ImageNet mean/std following 3-channel conversion | Compatible with pretrained weights; no test-fitted statistics |
| Models | EfficientNet-B0, ResNet-50, MobileNetV2 | Same image input and matching training conditions |
| Optimizer | AdamW | Common stable training baseline |
| Learning rate | 1e-3 head; 1e-5 unfrozen CNN blocks | Starting values, not fixed optimal values |
| Weight decay | 1e-4 | Same in matched pairs |
| Scheduler | ReduceLROnPlateau | Same in matched pairs |
| Epochs | up to 50, including a 5-epoch frozen-CNN warm-up | Early stopping based on validation macro-F1 |
| Effective batch | 16 (microbatch 4 × accumulation 4) | Accumulation suits memory-limited VQCs |
| Patience | 7 epochs | Re-evaluate if unstable |
| Seeds | 17, 29, 53 (training); 20261105 (split, bootstrap) | Explicit repeated-run assessment |
| VQC | 4 qubits, RY encoding, 2 layers of `Rot` + CNOT ring, Pauli-Z readout, 24 trainable angles | Small simulator-friendly baseline |
| Simulation | PennyLane `default.qubit`, analytic expectation values (no shots) | Separate finite-shot/noise sensitivity later |
| Mask weight $\lambda_m$ | 0.5 | Validation grid {0.1, 0.5, 1.0} |
| Consistency weight $\lambda_b$ | 0.2 | Validation grid {0, 0.1, 0.2} |
| Feature weight $\eta$ | 0.1 | Validation grid {0, 0.1} |
| Perturbed-image CE weight $\gamma$ | 0.5 | Fixed across consistency variants |
| Software | Python 3.11/3.12; torch 2.10.0, torchvision 0.25.0, pennylane 0.45.1 | Pinned in `requirements.txt` |
| Images without masks | classification-only training | No fabricated pseudo ground truth |
| External test | BDNeuro v9, if verified | Untouched until model selection is finished |

### 10.5 Metrics and statistics

**Primary:** grouped held-out **macro-F1**, with a 95% confidence interval for M8−M7. **Secondary:** accuracy; balanced accuracy; macro precision and recall; per-class precision/recall/specificity/F1; confusion matrix; macro one-vs-rest AUROC with predefined aggregation; multiclass Brier score (range 0–2); 15-bin ECE; selective risk-coverage; tumor-mask/attention overlap where verified; robustness under source shift and controlled perturbations; parameter count, train and inference time, quantum gradient and circuit resources.

The M8−M7 interval is a paired group-bootstrap percentile interval with 2,000 replicates, computed per training seed; the mean of the three per-seed differences is the point estimate (`master.md` §8.3). For image datasets with multiple correlated slices, perform resampling over recovered patients or duplicate groups wherever possible. If only image-level independence is known, describe the confidence intervals as potentially optimistic. Pre-specify the main comparison and avoid selecting the best of many seeds on test data. For multiple secondary tests, use a documented correction or treat them as exploratory; report practical differences with confidence intervals rather than only $p$ values.

### 10.6 Falsification and failure criteria

The following findings would **not** support quantum-specific added value:

- M8 improves against M2 but not M7: mask/consistency could explain the gain.
- M8 improves under synthetic perturbations but collapses on audited external-source data: possible augmentation overfitting.
- A small single-run gain disappears across seeds or group-aware confidence intervals.
- Higher explanation overlap accompanies worse macro-F1 or new confident errors.
- Quantum head matches classical performance but uses far more compute; report lack of efficiency gain.
- Audits reveal cross-task image duplication crossing train/test: invalidates the original test protocol; rerun with corrected splits.
- “No tumor” class is identified mainly from source artifacts; address shortcut learning and label construction explicitly.

Negative findings are publishable if the experimental comparison is informative and the paper is candid. No outcome is guaranteed to be accepted by a particular conference.

### 10.7 Evidence-backed outputs required for final manuscript

- Dataset manifest, exclusion ledger, mask-pair audit and duplicate cluster summary.
- A methods flowchart with **actual**, not assumed, numbers per split.
- Architecture diagram showing classical vs VQC heads and exact training-only mask pathway.
- Loss ablation table for the three backbones and the three fixed seeds.
- Confusion matrices for locked test data, calibration plots, risk-coverage curves.
- Table of 95% CIs for M8−M7 and key secondary contrasts.
- Computational-cost table with hardware/software and quantum shot settings.
- Examples of validated background perturbations and explanation failures.
- Documented provenance and source-independence checks for BDNeuro.
- Clinical-information citations, refusal-rate/supported-claim audit and source review date.

---

## 11. Reviewer-focused threat-to-validity analysis

| Threat | How it could invalidate conclusions | Required mitigation / disclosure |
|---|---|---|
| Duplicate images | Inflated test performance | Audit exact/transformed duplicates; grouped splits |
| Same patient across partitions | Correlated slices masquerade as independence | Recover IDs where possible; disclose unverified patient independence |
| Cross-task mask leakage | Segmentation copy appears in test classification set | Joint audit of both BRISC components |
| Source shortcuts | Model learns borders, scan protocol, compression | Source stratification, shortcut probes, independent-source testing |
| Wrong image–mask correspondence | Incorrect attention loss and unjustified conclusions | Pixel/metadata matching, manual review, `mask_valid` field |
| Non-lesion perturbation changes biology | Invalid label-invariance assumption | Protected tumor+margin, mild transforms, review/sensitivity |
| VQC is unfairly compared | Extra bottleneck/parameters/training cause apparent gains | Matched classical heads, same compute/tuning protocol |
| Dataset-size effects | Small classes or group count lead to wide CI | Per-class results, group-aware intervals |
| Calibration leakage | Threshold tuned on test data | Validation-only calibration/abstention |
| Clinical overclaim | Image prediction mistaken for prescription | General evidence only, explicit missing factors, no dosages |
| Simulator vs hardware | Inference resources misrepresented | Describe simulator, qubits, layers, shots, wall time |
| Publication selection | Post-hoc reporting of best seed | Publish all seeds and pre-specified contrasts |

### 11.1 Ethics and responsible reporting

Use approved publicly released data under its license; report any required institutional review or exemption based on actual institutional policies, not assumed waiver language. Avoid publishing patient-identifiable scans or filenames. Avoid calling source datasets clinical validation cohorts without confirmed independence and ground truth. Indicate that real-world clinical deployment requires examination-level input, adjudicated diagnostic labels and independent multi-center evaluation beyond this project.

---

## 12. Citation-verification and search work still required before IEEE submission

The list below identifies **verification tasks**, not missing experiments that can be skipped.

1. Re-query IEEE Xplore, Scopus/Web of Science, PubMed, ACM DL and Google Scholar with a reproducible search log (exact queries, time range and filtering).
2. Read **full text** of [5], [20]–[26], not only abstract and search snippets. Record losses, trained heads, data partitions and reported uncertainty in a spreadsheet.
3. Screen 2025–2026 studies on `mask-supervised attention consistency`, `lesion-preserving augmentation`, `quantum representation invariance`, `background causal intervention`, `medical imaging shortcut`, `domain-invariant MRI` and `quantum classical matched control` to test whether the exact N1 objective is anticipated.
4. Use cross-reference and forward citation chasing from [5] and [25] to locate closest alternatives. Note any stronger match and revise the novelty statement.
5. Cross-check exact DOI, author list, venue, publication date and citation format from publisher pages; apply the exact target conference's IEEE template.
6. Distinguish BRISC dataset records and BDNeuro data releases from peer-reviewed algorithm papers. Cite releases by their dataset DOIs.
7. Prepare the final literature comparison sheet: title, task, labels, source dataset/version, source of masks, actual model design, losses, classical controls, patient group level, external test, metrics/CI, code link, overlap and distinction.
8. If final search finds nearly identical methodology, either narrow N1 to a genuinely testable empirical question or strengthen the method before implementation; do not claim priority solely because the title differs.

### 12.1 Recommended search strings to log verbatim

```text
("brain tumor" OR "brain tumour") AND MRI AND ("quantum" OR "variational quantum") AND (CNN OR EfficientNet OR ResNet OR MobileNet)
("brain tumor" OR "brain tumour") AND ("mask supervised" OR "lesion guided") AND ("consistency" OR "invariance")
("medical imaging" OR MRI) AND ("background consistency" OR "domain generalization" OR "shortcut learning")
("quantum" AND "representation consistency") AND (medical OR image OR classification)
("brain tumor" AND MRI) AND ("data leakage" OR "patient overlap" OR "duplicate")
("brain tumor" AND MRI) AND (calibration OR abstention OR "selective classification")
("cancer drug recommendation" OR "oncology clinical decision support") AND (genomics OR biomarkers OR guideline)
```

**Scope statement for reviewers:** This document is a 31-source scoping bibliography with a strong direct-paper core. It is **not** a claim that every journal/conference article on this topic worldwide has been located or read completely.

---

## 13. Suggested related-work narrative for the future IEEE paper

A compact related-work section can be organized into four paragraphs:

**Paragraph 1 — CNN and dataset provenance.** Introduce pretrained CNN baselines [6]–[8] and four-class public MRI resources [1]–[3]. Explain contamination risk using the leakage-aware study [5], and state that split hygiene is an evaluation prerequisite rather than a novelty claim.

**Paragraph 2 — Quantum CNN hybrids.** Cover VQC theory [16]–[19], brain MRI VQC applications [20]–[24], and the negative matched-control benchmark [5]. Explain that the contribution cannot be attributed to the VQC without a matched classical head.

**Paragraph 3 — Lesion and robust representation learning.** Cover segmentation/attention [9], [10], interpretability [11], domain robustness [12], [13], and the more directly competing DARE-FUSE [25]. State the difference in loss design and the proposed controlled non-lesion perturbation approach, without claiming the lesion idea is new.

**Paragraph 4 — Trustworthiness and clinical constraints.** Cover calibration/abstention [14], [15], [24], [26], reporting [27] and clinical guidance [28]–[31]. Explain why the evidence retrieval module is descriptive, traceable and non-prescriptive.

**Closing gap sentence:** “We therefore investigate the incremental effect of jointly training mask-supervised attention and constrained non-lesion representation consistency in matched quantum and classical classifier heads, using audited splits and source-shift evaluation.” This is a *question* until demonstrated, not a proof of novelty.

---

## 14. Final recommendations, decisions, and outstanding gates

### 14.1 Decisions now suitable to freeze as a research specification

- The proposed name **TFBI-HQML**, the gap statement in Section 8.1 and the hypotheses in Section 9.6.
- Image-level four-class task, not a clinical diagnostic or drug-prescribing model.
- EfficientNet-B0, ResNet-50, MobileNetV2; small four-qubit VQC and matched four-dimensional classical head.
- Three-term objective with class, verified mask and protected-background consistency, plus matched classical representation consistency.
- Eight ablation variants and pre-specified M8-vs-M7 primary contrast.
- Macro-F1 primary, with per-class metrics, calibration, robustness, uncertainty and compute costs.
- BRISC candidate training + verified masks; BDNeuro v9 *conditional* source-shift evaluation.
- Evidence-grounded **non-prescriptive** clinical information component.

### 14.2 Gates that cannot honestly be marked complete yet

- [ ] Download and independently audit BRISC classification and segmentation records.
- [ ] Verify enough image–mask pairs can be linked appropriately to implement N1.
- [ ] Before manuscript submission, refresh the documented literature search and map manuscript citations to the [citation guide](08_REFERENCES_README.md).

- [ ] Freeze duplicate/subject-group-disjoint splits and document exclusions.
- [ ] Check BDNeuro source independence, cross-dataset overlap and label compatibility.
- [ ] Complete full-text novelty comparison (especially [5], [22], [24]–[26]).
- [ ] Implement and unit-test data pipeline, CNNs, mask attention and VQC gradients.
- [ ] Run the classical full-method M7, then M8, under identical conditions.
- [ ] Obtain **actual** results, confidence intervals and negative-result interpretation.
- [ ] Audit clinical reference quality, retention of versions and safe information outputs.
- [ ] Select the IEEE conference and adapt citation/page requirements accordingly.

**Final conclusion.** The proposed idea is *plausible and scientifically testable*, but its components largely build on substantial published work. The highest-value study is a careful **mechanism and robustness comparison** that can attribute improvement (if any) to tumor-mask supervision, label-preserving consistency and the quantum layer separately. Do not write “first,” “state of the art,” “quantum advantage,” “leakage-free clinical accuracy” or “accurate medicine prescription” unless later evidence directly justifies each claim.

---

## 15. Numbered reference list (31 source records)

Reference numbers are fixed throughout this Markdown document. Every entry now has a BibTeX key in `references.bib`; the number-to-key map is in `08_REFERENCES_README.md`. Entries transcribed into the bibliography from this list on 2026-11-05 ([3], [4], [9], [10], [12], [16]–[19], [23], [24], [26], [31]) still need the DOI/author re-check in §12 before submission. Some entries are **dataset releases**, **reporting guidelines** or **clinical guidelines** rather than peer-reviewed algorithm research papers; do not describe all 31 as experimental conference/journal studies. Dates and titles are based on publisher/source records available by 5 November 2026. Export final BibTeX/IEEE style using a reference manager before submission.

[1] A. Fateh *et al.*, **BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification.** *Scientific Data*, vol. 13, art. 361, 2026. DOI: [10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y). Dataset description and two separate task structures.

[2] M. I. K. Hira *et al.*, **BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification.** Mendeley Data, version 9, 12 October 2026. Dataset DOI: [10.17632/zwr4ntf94j.9](https://doi.org/10.17632/zwr4ntf94j.9). Dataset release; associated manuscript is identified by dataset authors as SSRN.

[3] J. Cheng, **brain tumor dataset**. figshare dataset (original collection 2015; later versions). DOI: [10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427). Contains 3,064 contrast-enhanced T1 MRI images covering three tumor types.

[4] B. H. Menze *et al.*, **The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)**, *IEEE Transactions on Medical Imaging*, 34(10), 1993–2024, 2015. DOI: [10.1109/TMI.2014.2377694](https://doi.org/10.1109/TMI.2014.2377694).

[5] T.-L. Duong *et al.*, **Does the Quantum Layer Help? A Leakage-Aware Benchmark of Hybrid Quantum–Classical Models for Brain Tumor MRI Classification**, *Diagnostics*, 16(21), 3485, 24 October 2026. DOI: [10.3390/diagnostics16213485](https://doi.org/10.3390/diagnostics16213485).

[6] K. He, X. Zhang, S. Ren, and J. Sun, **Deep Residual Learning for Image Recognition**, *IEEE/CVF CVPR*, 2016. DOI: [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).

[7] M. Tan and Q. Le, **EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks**, *ICML*, PMLR 97:6105–6114, 2019. Official publication: [PMLR](https://proceedings.mlr.press/v97/tan19a.html).

[8] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, **MobileNetV2: Inverted Residuals and Linear Bottlenecks**, *IEEE/CVF CVPR*, 2018. DOI: [10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474).

[9] O. Ronneberger, P. Fischer, and T. Brox, **U-Net: Convolutional Networks for Biomedical Image Segmentation**, *MICCAI*, 2015. DOI: [10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28).

[10] O. Oktay *et al.*, **Attention U-Net: Learning Where to Look for the Pancreas**, 2018. Public manuscript: [arXiv:1804.03999](https://arxiv.org/abs/1804.03999). Confirm the final venue version for the conference bibliography.

[11] R. R. Selvaraju *et al.*, **Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization**, *ICCV*, 2017. DOI: [10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74).

[12] B. Sun and K. Saenko, **Deep CORAL: Correlation Alignment for Deep Domain Adaptation**, *ECCV*, 2016. DOI: [10.1007/978-3-319-49409-8_35](https://doi.org/10.1007/978-3-319-49409-8_35).

[13] K. Zhou, Y. Yang, Y. Qiao, and T. Xiang, **Domain Generalization with MixStyle**, *ICLR*, 2021. Official [OpenReview](https://openreview.net/forum?id=6xHJ37MVxxp).

[14] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, **On Calibration of Modern Neural Networks**, *ICML*, PMLR 70, 2017. [PMLR publication](https://proceedings.mlr.press/v70/guo17a.html).

[15] Y. Geifman and R. El-Yaniv, **Selective Classification for Deep Neural Networks**, *Advances in Neural Information Processing Systems*, 2017. [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).

[16] K. Mitarai, M. Negoro, M. Kitagawa, and K. Fujii, **Quantum Circuit Learning**, *Physical Review A*, 98, 032309, 2018. DOI: [10.1103/PhysRevA.98.032309](https://doi.org/10.1103/PhysRevA.98.032309).

[17] M. Schuld, R. Sweke, and J. J. Meyer, **Effect of Data Encoding on the Expressive Power of Variational Quantum-Machine-Learning Models**, *Physical Review A*, 103, 032430, 2021. DOI: [10.1103/PhysRevA.103.032430](https://doi.org/10.1103/PhysRevA.103.032430).

[18] M. Cerezo *et al.*, **Variational Quantum Algorithms**, *Nature Reviews Physics*, 3, 625–644, 2021. DOI: [10.1038/s42254-021-00348-9](https://doi.org/10.1038/s42254-021-00348-9).

[19] J. R. McClean *et al.*, **Barren Plateaus in Quantum Neural Network Training Landscapes**, *Nature Communications*, 9, 4812, 2018. DOI: [10.1038/s41467-018-07090-4](https://doi.org/10.1038/s41467-018-07090-4).

[20] A. K. Srivastava *et al.*, **Quantum Kernel-Driven Hybrid Neural Network for Brain Tumor Classification**, *IEEE Access*, 14, 47340–47354, 2026. DOI: [10.1109/ACCESS.2026.3677204](https://doi.org/10.1109/ACCESS.2026.3677204).

[21] K. Valarmathi, N. Aniruddhan, S. Adithya Vardhan, and D. Vishaal, **Enhanced Brain Tumour Prediction Using Quantum: A Hybrid Deep Learning Approach**, *Scientific Reports*, published 25 June 2026. DOI: [10.1038/s41598-026-51263-x](https://doi.org/10.1038/s41598-026-51263-x).

[22] N. F. Soliman *et al.*, **A Hybrid Quantum-Classical Framework for MRI-Based Deep Brain Tumor Segmentation and Classification**, *Scientific Reports*, published 3 July 2026. DOI: [10.1038/s41598-026-58823-1](https://doi.org/10.1038/s41598-026-58823-1).

[23] A. Harshavardhan *et al.*, **Hybrid Quantum–Classical Learning for MRI-Based Brain Tumour Diagnosis**, *Discover Computing*, 29, article 269, 2026. DOI: [10.1007/s10791-026-10165-2](https://doi.org/10.1007/s10791-026-10165-2).

[24] J.-R. Sheu *et al.*, **A Class-Wise Quantum Relational Calibration Network for Brain Tumor Diagnosis**, *Scientific Reports*, 16, article 24012, 4 August 2026. DOI: [10.1038/s41598-026-61891-y](https://doi.org/10.1038/s41598-026-61891-y).

[25] Y. Liu *et al.*, **DARE-FUSE: Domain Aligned Evidence Guided Learning for Joint Brain Tumor MRI Segmentation and Classification**, *npj Digital Medicine*, 9, article 178, 2 February 2026. DOI: [10.1038/s41746-026-02365-3](https://doi.org/10.1038/s41746-026-02365-3).

[26] S. Tabatabaee and M. T. Khasawneh, **SYNAPSE-X: A Calibration-Aware Vision Transformer Framework for Selective Referral in Multi-Class Brain Tumor MRI Classification**, *Neural Computing and Applications*, 38, article 813, 17 October 2026. DOI: [10.1007/s00521-026-12608-9](https://doi.org/10.1007/s00521-026-12608-9).

[27] A. S. Tejani *et al.*, **Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update**, *Radiology: Artificial Intelligence*, 6(4), e240300, 2024. DOI: [10.1148/ryai.240300](https://doi.org/10.1148/ryai.240300).

[28] M. Weller *et al.*, **EANO Guidelines on the Diagnosis and Treatment of Diffuse Gliomas of Adulthood**, *Nature Reviews Clinical Oncology*, 18, 170–186, 2021. DOI: [10.1038/s41571-020-00447-z](https://doi.org/10.1038/s41571-020-00447-z). See publisher updates/corrections before clinical reuse.

[29] R. Goldbrunner *et al.*, **EANO Guideline on the Diagnosis and Management of Meningiomas**, *Neuro-Oncology*, 23(11), 1821–1834, 2021. DOI: [10.1093/neuonc/noab150](https://doi.org/10.1093/neuonc/noab150).

[30] M. Fleseriu *et al.*, **Pituitary Incidentaloma: A Pituitary Society International Consensus Guideline Statement**, *Nature Reviews Endocrinology*, 21, 638–655, 2025. DOI: [10.1038/s41574-025-01134-8](https://doi.org/10.1038/s41574-025-01134-8). Scope specifically includes incidental sellar findings; do not apply indiscriminately to all pituitary tumors.

[31] Y. Wang *et al.*, **Developing and Validating a Drug Recommendation System Based on Tumor Microenvironment and Drug Fingerprint**, *Frontiers in Artificial Intelligence*, volume 7 (2024 article volume), article 1444127, published 8 January 2025. DOI: [10.3389/frai.2024.1444127](https://doi.org/10.3389/frai.2024.1444127).

---

## 16. Research-document handoff to the remaining files

This document is the literature and gap justification. **Document 3** should hold the executable dataset manifest specification, exact preprocessing rules, actual BRISC audit outputs, and frozen split assignments; do not place invented audit counts in it. **Document 4** should hold the finalized architecture, tensor dimensions, loss equations, classical-matching rationale, VQC circuits and unit tests. **Document 5** will hold actual training logs, experiments, performance and failure analysis. **Document 6** will convert the verified story into the target IEEE conference format and contain real, measured results only.

**End of Document 2.**
