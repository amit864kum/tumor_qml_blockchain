# 06 — Final IEEE Conference Research Paper (Manuscript Draft)

> **Project:** TFBI-HQML — Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning  
> **Document version:** 1.1 — 5 November 2026  
> **Stage:** COMPLETE *DRAFT STRUCTURE AND PROPOSED METHODS*; **NOT READY FOR IEEE SUBMISSION**.  
> **Evidence status:** The BRISC audit, final split construction, implementation, model training, external testing, statistical comparisons, and clinical-information review have **not yet been executed**. Every `[TO REPORT ...]` item below must be completed with an authentic, traceable result.  
> **Relationship to other project files:** Reconciled on 2026-11-05 with `master.md`, `config.yaml` and Documents 01 (proposal), 02 (literature), 03 (data), 04 (mathematics), and 05 (implementation and experimental templates); see `change_log.md`. `paper.tex` (Component 10) is not present in this workspace; port these changes into it when it is recovered.  
> **Formatting:** This file is a Markdown drafting master. Convert it to the **specific conference's official IEEE two-column Word or LaTeX template** after selecting the venue. The final permitted length, anonymization policy, figure requirements, disclosures, and author declarations depend on that conference.  
> **Scientific boundary:** The system is an experimental *image classifier and educational clinical-information retriever*, **not** a validated diagnostic or medicine-prescribing system.

---

# TFBI-HQML: Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Leakage-Audited Brain MRI Classification

**[First Author], [Second Author], [Faculty Supervisor]**  
[Department, Institution, City, Country]  
[Verified institutional email addresses; ORCID if required]  
[Corresponding author; funding and conflict-of-interest information as required by venue]

## Abstract — replace completion fields before submission

*Brain tumor classification from magnetic resonance imaging (MRI) has been investigated using convolutional neural networks (CNNs) and hybrid quantum–classical models. However, patient and image overlap, sensitivity to acquisition-dependent background cues, and insufficiently matched classical controls may affect the interpretation of reported results. This study [PROPOSES / EVALUATES—select after implementation] Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning (TFBI-HQML), a training framework that combines mask-supervised spatial attention, lesion-preserving perturbations, and representation-consistency regularization. EfficientNet-B0, ResNet-50, and MobileNetV2 are compared using a four-qubit variational quantum circuit and a parameter-matched classical head. BRISC is used for model development subject to a joint classification/segmentation audit; BDNeuro-MRI is considered for source-disjoint testing only after provenance and overlap verification. The primary outcome is macro-F1 on a locked leakage-audited test set, with calibration, selective prediction, perturbation robustness, explanation alignment, and computational cost evaluated as secondary outcomes. A separate evidence-grounded clinical-information layer supplies source-linked educational material without selecting patient-specific medication. The audited development cohort comprised [TO REPORT] eligible images and [TO REPORT] verified mask-linked training examples. On the locked internal test set, the primary TFBI-HQML configuration achieved macro-F1 of [TO REPORT] versus [TO REPORT] for the matched classical control (paired difference [TO REPORT], 95% CI [TO REPORT]). [INSERT A FACTUAL, QUALIFIED ONE-SENTENCE ACCOUNT OF EXTERNAL TESTING AND COST, OR STATE THAT EXTERNAL TESTING WAS NOT FEASIBLE.] These findings [STATE ONLY THE INFERENCES SUPPORTED BY DATA].*

**Index Terms—** Brain tumor MRI, convolutional neural network, quantum machine learning, variational quantum classifier, dataset leakage, mask-supervised attention, representation consistency, robustness, calibration.

> **Abstract finalization gate:** Do not submit a version containing bracketed markers, claims of improvement without results, or a statement of clinical benefit without a relevant study. The abstract must be rewritten as an empirical summary once the data have been analyzed. It must comply with the selected conference's word limit.

---

## I. INTRODUCTION

Classifying brain tumors from MR images is an important medical-imaging research task. In supervised-learning benchmarks, the model is often asked to distinguish glioma, meningioma, pituitary tumor, and a non-tumorous category using two-dimensional image slices. Such labels are useful for method development, but image-based class assignment is not equivalent to definitive clinical diagnosis. Tumor pathology, imaging protocol, molecular subtype, patient history, and specialist evaluation may be necessary to establish a diagnosis or select a treatment [1], [18]–[20].

Convolutional neural networks have become standard image-feature extractors, and publicly available pretrained backbones make it possible to compare different architectural families under controlled conditions. ResNet uses residual connections to facilitate deep learning [7]; EfficientNet combines network scaling dimensions to improve the relationship between model capacity and computational demand [8]; and MobileNetV2 uses inverted residuals and linear bottlenecks for efficient inference [9]. The corresponding architectures provide a useful spectrum of capacity and efficiency, but comparing them alone is not a new contribution.

Hybrid quantum–classical networks have also been studied for medical image classification. A typical architecture compresses CNN features into a small vector, embeds those features into a quantum circuit, measures quantum observables, and applies a classical prediction layer [6], [10]. A recent four-class brain MRI study has reported strong hybrid results [6], while another careful evaluation found that quantum layers did not outperform matched classical controls on audited patient-grouped and duplicate-grouped splits [4]. This discrepancy makes it important to ask what, if anything, the quantum representation contributes under a reproducible protocol.

An equally important problem is data provenance. Popular brain tumor collections may contain duplicates, transformed copies of the same slice, or multiple slices from the same patient in different partitions. In an audit of a widely used Kaggle dataset, Duong *et al.* reported substantial duplicate and patient overlap and a marked reduction in apparent performance under stricter testing [4]. BRISC, our primary dataset candidate, derives from related public collections and contains separate classification and segmentation tasks; its 4,793 image–mask pairs cannot be assumed to correspond one-to-one to the 6,000 classification images [1]. Our methods therefore begin with a **joint cross-task audit** rather than relying on folder names as evidence of independence.

The proposed study tests a specific mechanistic hypothesis: *when a model is encouraged to emphasize labeled tumor regions and remain stable under small changes outside a protected lesion neighborhood, does a variational quantum head provide incremental performance or robustness beyond an equivalently regularized classical head?* We term this framework **Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning (TFBI-HQML)**. The word “background-invariant” describes the **training objective**, not a demonstrated mathematical guarantee of invariance. No claim of quantum advantage is made a priori.

The planned study has four aims: (1) audit the image corpus and establish reproducible evaluation partitions; (2) compare three CNN backbones with quantum and parameter-matched classical representations; (3) measure the effects of mask supervision and controlled background consistency through factorial ablations; and (4) assess uncertainty and a strictly educational, source-linked clinical-information interface. The primary experimental claim will be determined from the observed difference between the fully regularized quantum and classical models, **not** from the largest accuracy among all trials.

### A. Explicit Contributions to Be Tested

1. **Proposed training formulation:** Joint tumor-mask attention supervision and lesion-preserving probability/representation consistency for a small differentiable quantum head, with an exactly analogous classical consistency loss.
2. **Controlled comparison:** EfficientNet-B0, ResNet-50, and MobileNetV2 across the same eight-variant (2 × 2 × 2 factorial) ablation structure, matched training data, and compatible hyperparameter budgets.
3. **Integrity and reliability protocol:** Joint cross-task image/mask audits, leakage-aware splitting, reproducible evaluation, calibration, selective risk, attention-mask alignment, and runtime measurement.
4. **Separate clinical-information demonstrator:** Versioned, source-linked tumor-category explanations with abstention and missing-clinical-information warnings; **no patient-specific drug selection**.

**Novelty warning:** Items 2–4 are important evaluation or system features but are not independently new. Item 1 is a *candidate distinct formulation*; it must be differentiated from previous lesion-guided, domain-generalization, and QML work and justified by ablation results before the manuscript presents it as a demonstrated advance.

## II. RELATED WORK

### A. Classical MRI Classification and CNN Features

The residual-learning formulation of He *et al.* [7], the efficient scaling strategy of Tan and Le [8], and the lightweight MobileNetV2 design of Sandler *et al.* [9] motivate the three backbones selected for this experiment. For fairness, each feature extractor will receive the same 224 × 224 input procedure and the same supervised training cohort. Model-specific differences in parameter count and computation will be reported rather than treated as nuisance information.

### B. Hybrid Quantum–Classical Learning

Quantum feature maps and variational classifiers provide the conceptual basis for measuring a low-dimensional state-dependent feature vector after quantum encoding [10]. A published IEEE Access study applied a kernel-guided crop and hybrid network to brain tumor classification [6]. Soliman *et al.* also investigated a hybrid quantum–classical segmentation/classification framework, although it targets a different dataset and model family [11]. Results from such studies are not directly comparable to our planned evaluation because the data, split units, classification tasks, circuit designs, and training protocols differ.

Most importantly, Duong *et al.* [4] audited duplicate and patient overlap and compared variational quantum classifiers with matched classical and functional-surrogate heads across several training regimes. Their negative results establish that a quantum layer cannot be assumed beneficial. The present study is not presented as the first CNN–VQC comparison. Its narrower question concerns **mask-supervised attention coupled with non-lesion perturbation and representation consistency**, tested on both quantum and classical representations.

### C. Region Supervision, Shortcuts, and Domain Variation

Spatial supervision and domain-robust learning have substantial prior art. DARE-FUSE investigates joint brain tumor segmentation/classification with domain alignment and evidence-guided learning [5]. MixStyle uses feature-statistic mixing for domain generalization [12]. These papers mean that neither mask guidance, background perturbations, nor domain robustness is novel independently. We must also avoid equating activation overlap with a faithful explanation. The proposed study contributes only to the extent that the **specific controlled objective and its independently measured effect** differ from established approaches.

### D. Confidence, Selective Prediction, and Clinical Context

Neural-network probabilities are not necessarily calibrated [13]. Selective classification studies the relationship between model coverage and error risk when a system may abstain [14]. Our experiments will report calibration and risk–coverage curves as safety-oriented *analyses*, not as new algorithms. Likewise, existing tumor guidelines show why a four-class MRI label is insufficient to choose a medicine: management of diffuse glioma requires pathological and molecular characterization [18]; meningioma treatment ranges from observation to surgery and radiotherapy according to context [19]; and pituitary lesions require endocrine, imaging, and visual assessment [20]. The downstream information module therefore retrieves evidence-supported educational text rather than producing prescriptions.

### E. Research-Gap Synthesis

The currently testable evidence gap is whether **representation consistency of four measured quantum observables**, trained jointly with weak tumor-mask supervision and lesion-protected perturbations, improves held-out performance and robustness compared with the **same loss applied to a four-dimensional classical representation**. This statement deliberately does not claim that the precise combination is absent from every prior publication. The completed Document 02 literature matrix must be revisited before conference submission, especially for papers published after this version was drafted.

## III. MATERIALS AND DATA GOVERNANCE

### A. Study Design and Target Classes

The study is a retrospective, public-image machine-learning methods investigation. The prediction target is one of four dataset labels: *glioma*, *meningioma*, *pituitary tumor*, or *non-tumorous*. The unit of input is a two-dimensional MRI image, and the unit of statistical independence is the **highest reliably recoverable patient/duplicate group**. A “non-tumorous” image is not necessarily a completely healthy brain; it is merely negative for the dataset's three indexed tumor classes [1].

### B. Primary Data: BRISC

BRISC contains 6,000 classification images (5,000 publisher-assigned training and 1,000 testing) and a separate segmentation task containing 4,793 image/mask pairs [1]. It includes axial, sagittal, and coronal contrast-enhanced T1-weighted images (as described by the release; to be verified during the audit) collected from existing public sources, including the Nickparvar Kaggle collection [2], which is therefore used only as a provenance reference. The data manifest provides class, task, split, imaging plane, dimensions, checksums, and segmentation mask linkage within the segmentation task [1]. The provenance and reference standard require audit because source-level patient identifiers may be incomplete.

**Mandatory distinction:** A segmentation pair is valid **within the segmentation task** when its linked image and mask correspond. It is *not* automatically a mask for a classification image. Classification-to-segmentation image matches must be verified using raw-source identifiers or exact/near-image matching and visual checks. The actual verified cross-task intersection is `[TO REPORT]`.

### C. Conditional External Data: BDNeuro-MRI

BDNeuro-MRI version 9 is documented by its distributor as a 5,941-image four-class collection from Bangladeshi hospitals with an image-level deduplication workflow [3]. We will use it **only if** the data are accessible under a compatible license, the label semantics and modality are sufficiently compatible, and a cross-source overlap audit does not reveal contaminated evaluation units. The distributor's reported no-duplicate partitions are not equivalent to proven **patient-level** independence [3]. If provenance or comparability is insufficient, report external validation as **not completed**, rather than calling a source a clean external test without verification.

### D. Joint Audit and Partition Assignment

Every original image and mask will be inventoried before model development. The audit workflow is:

1. Record source files, data-version identifiers, SHA-256 bytes and decoded-pixel hashes, dimensions, tumor label, plane, task, existing split, and linkage information.
2. Flag exact duplicates and transformed/near-duplicate candidates using 64-bit perceptual hashes (Hamming distance ≤ 6 over the eight rotations/reflections), normalized cross-correlation and SSIM confirmation, and visual review. Log thresholds and reviewer decisions.
3. Merge confirmed duplicate relationships and recoverable patient matches into disjoint connected components. Resolve or quarantine conflicting-label components.
4. Verify segmentation image–mask geometry and image-level linkage; do not manufacture masks for missing annotations.
5. Allocate **entire identity groups** to train, validation, or locked test. Target an approximate 4:1:1 ratio (0.666/0.167/0.167, split seed 20261105) without splitting groups to satisfy exact counts. Preserve a split manifest and hash.
6. Freeze the test list before tuning. Use its labels only for the final evaluation and permitted data-integrity auditing; never for model selection or post hoc threshold choice.
7. Audit BDNeuro-MRI independently and against the BRISC collection before any claim of external testing.

The split method will be called **patient-grouped** only where sufficient subject IDs are recovered; otherwise, describe it as **duplicate-grouped** and disclose residual same-patient overlap risk. All subsequent ablations must use identical eligible training records, data partitions, and labels within a given backbone comparison. The results section must report exclusions, masked examples, group counts, and unresolved data-integrity risks, following the CLAIM 2024 checklist [15].

### E. Preprocessing and Augmentation

Images are decoded to a single grayscale channel, padded to preserve aspect ratio, resized to 224 × 224, copied across three channels, scaled to [0,1], then standardized using the pretrained models' fixed ImageNet mean and standard deviation. Masks are geometrically transformed in the same way as images, using nearest-neighbor interpolation. Images are resized with bilinear interpolation; masks are binarized at 0.5. Training augmentations are rotations up to 5°, translations up to 3%, brightness/contrast jitter up to ±0.10, and Gaussian noise with σ ≤ 0.01 on the [0,1] scale; random cropping and flipping are disabled. Only approved training records receive stochastic augmentation. Validation and test preprocessing is deterministic. Augmentation parameters are finalized through development validation, not the locked test set.

## IV. PROPOSED TFBI-HQML METHOD

### A. Data and Eligibility Notation

Let the audited record set be

\[
\mathcal D=\{(x_i,y_i,m_i,r_i,c_i,g_i)\}_{i=1}^N,
\]

where \(x_i\in\mathbb R^{3\times224\times224}\) is a model input; \(y_i\in\{0,1,2,3\}\) is the verified class label when available; \(m_i\) is a binary tumor mask only when actually verified; \(r_i\in\{0,1\}\) is the mask-validity indicator; \(c_i\in\{0,1\}\) denotes trusted class labels; and \(g_i\) is the recovered patient/duplicate group ID. This notation supports classification images with no masks and segmentation records with masks but uncertain classification labels. An absent mask must not be interpreted as a zero mask.

For each CNN backbone \(b\in\{\text{EfficientNet-B0},\text{ResNet-50},\text{MobileNetV2}\}\), let its final convolutional feature map be

\[
F_b(x)=f_{\theta,b}(x)\in\mathbb R^{C_b\times H_b\times W_b}.
\]

In the standard 224 × 224 TorchVision architecture, the intended final spatial feature dimensions are approximately \(7\times7\) with channels \(C_b=1280, 2048, 1280\), respectively. Tensor shapes must be asserted against the installed implementation before training.

### B. Tumor-Focused Attention and Complementary Pooling

A lightweight 1 × 1 convolution produces attention logits and probabilities:

\[
U(x)=g_\phi(F_b(x)),\qquad A(x)=\sigma(U(x)). \tag{1}
\]

For feature map position \((u,v)\), form global and attention-weighted representations:

\[
G(x)=\frac{1}{HW}\sum_{u,v}F_b(x)_{:,u,v}, \tag{2}
\]

\[
T(x)=\frac{\sum_{u,v}A_{u,v}(x)F_b(x)_{:,u,v}}
{\sum_{u,v}A_{u,v}(x)+\epsilon},\quad
\rho(x)=\frac{1}{HW}\sum_{u,v}A_{u,v}(x). \tag{3}
\]

The combined feature vector is \(z(x)=[G(x);T(x);\rho(x)]\in\mathbb R^{2C_b+1}\). Retaining global features avoids requiring the coarse attention map to capture every diagnostically relevant structure, including for non-tumorous examples. This attention map is **not** a clinically validated tumor segmentation.

### C. Shared Bottleneck and Four-Qubit Quantum Head

The CNN-attention vector is projected to four bounded angles:

\[
a(x)=\pi\tanh\bigl(W_pz(x)+b_p\bigr)
\in[-\pi,\pi]^4. \tag{4}
\]

The input state \(|0000\rangle\) is angle encoded with \(E(a)=\bigotimes_{j=0}^{3}R_Y(a_j)\). A two-layer trainable circuit applies per-qubit \(R_ZR_YR_Z\) rotations and a nearest-neighbour four-CNOT ring (\(0\to1\to2\to3\to0\)) per layer:

\[
|\psi(x)\rangle=U_{\omega}E(a(x))|0000\rangle. \tag{5}
\]

The intended ansatz has \(2\times4\times3=24\) trainable rotation parameters and eight CNOTs in total. Its exact chronological gate order must be specified in the implementation and verified against the circuit diagram; do not casually equate any template with a differently ordered mathematical circuit.

The measured representation and four-class logits are

\[
h_q(x)=\left[\langle Z_0\rangle,\langle Z_1\rangle,
\langle Z_2\rangle,\langle Z_3\rangle\right]^\top,\quad
\ell_q(x)=W_oh_q(x)+b_o. \tag{6}
\]

Class probabilities are \(p_q(x)=\operatorname{softmax}(\ell_q(x))\); training uses logits directly for numerically stable cross-entropy. The implementation will use PennyLane [21] `default.qubit`, four qubits, and analytic expectation values (no shots), coupled to PyTorch through `TorchLayer` and implemented with `StronglyEntanglingLayers` using `ranges=[1,1]` [17]. It is a **simulated quantum method**, not a demonstration of quantum hardware advantage.

### D. Parameter-Matched Classical Control

The key control receives exactly the same input angles \(a\) and uses

\[
h_c(a)=\tanh(Wa+b+d\odot a), \tag{7}
\]

where \(W\in\mathbb R^{4\times4}\), \(b,d\in\mathbb R^4\). This core has 16 + 4 + 4 = **24 learnable parameters** and produces four bounded features, matching the VQC's trainable-rotation count and representation width. Both 24-parameter counts are nominal: \(d\) duplicates the diagonal of \(W\), and the four final-layer \(R_Z\) rotations affect only phases before a basis-state permutation and a diagonal \(Z\) readout, so the classical map has 20 identifiable parameters and the circuit at most 20. It is not claimed to be *function-class equivalent* to the circuit, so a deeper 4→16→4 classical MLP and, resources permitting, an expressive classical surrogate should also be reported. The same four-logit output layer follows either representation. All shared CNN, attention, projection, data, and training decisions are held equivalent within the paired comparison.

### E. Mask-Supervised Attention Loss

For the subset \(\mathcal M\) of training examples with a verified tumor mask, resize the binary mask to the attention-map spatial resolution. Define

\[
\mathcal L_{\mathrm{mask}}=\frac{1}{|\mathcal M|}\sum_{i\in\mathcal M}
\left[\operatorname{BCEWithLogits}(U_i,\bar m_i)
+1-\frac{2\langle A_i,\bar m_i\rangle+\epsilon}
{\|A_i\|_1+\|\bar m_i\|_1+\epsilon}\right]. \tag{8}
\]

Here the BCE component is averaged over pixels. Skip and count masks that become empty during nearest-neighbor downsampling. An area-preserving alternative requires a prospective protocol amendment. When \(\mathcal M\) is empty for a batch, its loss contribution is zero rather than a division by zero. No-tumor samples are not automatically given empty masks, and a no-tumor attention-sparsity penalty is excluded from the main objective.

### F. Protected-Region Perturbation and Consistency Loss

For a training image with a verified tumor mask, construct a smooth protection map \(R(x)\in[0,1]^{224\times224}\) by dilating the lesion and gently tapering its boundary. Its initial nominal margin is 12 pixels at 224 × 224 resolution. Let \(\mathcal P(x)\) be a small, label-preserving intensity/contrast and Gaussian-noise perturbation (distinct from the pooled feature \(T(x)\) in (3)). Before ImageNet normalization, define

\[
\tilde x=R(x)\odot x+[1-R(x)]\odot \mathcal P(x). \tag{9}
\]

This intentionally changes only *some* non-lesion appearance; it does **not** guarantee preservation of all clinical information outside the mask. Reject questionable perturbations based on a development-set visual and quality protocol, and report their exclusions. Maskless or no-tumor samples do not receive fabricated lesion-protected copies.

For valid paired examples \(\mathcal S\), let \(p=p(x)\), \(\tilde p=p(\tilde x)\), and let \(h=h_q\) for the quantum model or \(h=h_c\) for the matched classical model. Then

\[
\mathcal L_{\mathrm{bg}}=\frac{1}{|\mathcal S|}
\sum_{i\in\mathcal S}
\left[D_{\mathrm{JS}}\bigl(p_i,\tilde p_i\bigr)+
\eta\frac{\|h(x_i)-h(\tilde x_i)\|_2^2}{4}\right], \tag{10}
\]

where \(D_{\mathrm{JS}}\) is Jensen–Shannon divergence. The same equation, transform realizations, and representation size are used for both heads. Consistency on quantum measurements **alone** would not justify a quantum-specific contribution.

### G. Classification Loss and Combined Objective

Let \(\mathcal C\) denote training records with a verified class. Define original-image categorical cross-entropy and, for consistency-enabled variants, cross-entropy on the perturbed labeled image:

\[
\mathcal L_{\mathrm{cls}}=
\frac{1}{|\mathcal C|}\sum_{i\in\mathcal C}
\operatorname{CE}(\ell(x_i),y_i)
+\gamma\frac{1}{|\mathcal S|}\sum_{i\in\mathcal S}
\operatorname{CE}(\ell(\tilde x_i),y_i),\quad \gamma=0.5. \tag{11}
\]

The second term is active when protected views are enabled and eligible pairs exist. The augmentation-CE-only control retains this term when the consistency penalty is disabled. This creates a potential augmentation-CE benefit separate from consistency regularization; a supplemental **augmentation-CE-only control** (\(\lambda_b=0,\ \gamma=0.5\)) will isolate it.

The complete proposed objective (N1) is

\[
\boxed{\mathcal L_{\mathrm{N1}}=
\mathcal L_{\mathrm{cls}}+
\lambda_m\mathcal L_{\mathrm{mask}}+
\lambda_b\mathcal L_{\mathrm{bg}}.} \tag{12}
\]

Start with \(\lambda_m=0.5\), \(\lambda_b=0.2\), \(\eta=0.1\), and \(\gamma=0.5\); these are **unvalidated initial choices**, with a small predeclared validation search over \(\lambda_m\in\{0.1,0.5,1.0\}\), \(\lambda_b\in\{0,0.1,0.2\}\) and \(\eta\in\{0,0.1\}\). Use no test-set feedback to select them.

### H. Inference and Information Retrieval

At inference, the trained model receives only a preprocessed MRI image; neither the ground-truth tumor mask nor a clinician-provided tumor label is supplied. It produces probabilities and an internally predicted attention map. A validation-chosen calibration/abstention rule may suppress a confident-looking class output when risk is elevated. Downstream clinical information is retrieved from a separately curated source ledger and is not used as a training label. The system does **not** infer treatment eligibility, pharmacological sensitivity, drug dosage, or survival from these image labels.

## V. EXPERIMENTAL PROTOCOL

### A. Model Families and Factorial Ablation

The eight variants share backbone, attention architecture, input cohort, bottleneck, and output width. Only the representation head and relevant loss terms differ.

| Variant | Representation | Mask loss | Background consistency | Role |
|:--|:--|:--:|:--:|:--|
| M1 | Matched classical | No | No | Structured classical reference |
| M2 | Four-qubit VQC | No | No | Standard hybrid reference |
| M3 | Matched classical | Yes | No | Mask guidance effect, classical |
| M4 | Four-qubit VQC | Yes | No | Mask guidance effect, quantum |
| M5 | Matched classical | No | Yes | Consistency effect, classical |
| M6 | Four-qubit VQC | No | Yes | Consistency effect, quantum |
| M7 | Matched classical | Yes | Yes | **Fully regularized classical control** |
| M8 | Four-qubit VQC | Yes | Yes | **Proposed TFBI-HQML** |

With three backbones and three training seeds, this defines 24 principal configurations and 72 runs before additional baselines, circuit sensitivity tests, and hyperparameter trials. The first study will follow a five-epoch feasibility pilot with matched ResNet-50 M7, M8, and M8 augmentation-only runs for each of the three seeds. Expansion to the full core matrix will be decided on development evidence before locked-test access. The broader plan also includes a conventional global-pooling CNN reference. The stronger classical MLP is a sensitivity control if resources permit.

### B. Training and Optimization

The initial training protocol is: AdamW optimizer; image size 224 × 224; effective batch size 16 (micro-batch 4 with four accumulation steps); maximum 50 epochs, of which the first five train with the backbone frozen before the same terminal blocks are unfrozen for both heads; ReduceLROnPlateau scheduling; early-stopping patience 7 based on validation macro-F1; head learning rate \(10^{-3}\); fine-tuned backbone learning rate \(10^{-5}\); weight decay \(10^{-4}\); and seeds 17, 29, and 53. The software environment is Python 3.11/3.12 with PyTorch 2.10.0, TorchVision 0.25.0 and PennyLane 0.45.1. Short frozen-only smoke tests are not reportable runs; do not report a frozen classical head against an unfrozen quantum head as a fair pair. Document the backbone stage(s) unfrozen, BatchNorm handling, pretrained weight versions, optimizer settings, dtype, PennyLane simulator and differentiation backend, training time, and final selected hyperparameters.

Hyperparameters may be changed **only** through the predefined development/validation process and documented as protocol amendments. The final locked test data are evaluated after model, calibration temperature, and abstention thresholds are fixed.

### C. Primary and Secondary Outcomes

**Primary outcome:** macro-F1 on the locked audited BRISC test set, with the **predeclared primary contrast** defined as

\[
\Delta_{\mathrm{primary}}=
F_{1,\mathrm{macro}}(\mathrm{ResNet50{+}M8})
-F_{1,\mathrm{macro}}(\mathrm{ResNet50{+}M7}). \tag{13}
\]

EfficientNet-B0 and MobileNetV2 comparisons are secondary replications. The primary model contrast does not establish a general advantage across all quantum algorithms or hardware.

**Secondary measures:** accuracy, balanced accuracy, macro precision, macro recall, class-specific sensitivity and specificity, confusion matrices, one-versus-rest ROC-AUC where label quality and sample numbers allow, calibration (multiclass Brier score on its 0–2 scale and 15-bin expected calibration error), error–coverage trade-offs, matched perturbation robustness, attention-mask alignment, parameter count, training time, per-image latency, memory usage, circuit depth and quantum simulator settings.

### D. Statistical Analysis

The primary contrast will be evaluated on the same locked test records for both models. For each training seed, report the paired difference and a two-sided 95% percentile interval from 2,000 bootstrap replicates resampled by audited leakage group; the primary point estimate is the mean of the three per-seed differences. The per-seed intervals should be shown separately. If recoverable patient IDs are missing, disclose that the group bootstrap may still underestimate variance due to undetected multi-slice patient relationships. Report repeated-seed variation separately from test-set sampling uncertainty and do not pool correlated samples as independent observations. Predefine family-wise or false-discovery adjustments for secondary multi-backbone comparisons. Document missing and ineligible cases rather than silently removing difficult predictions.

### E. Robustness, Attention, and Reliability Evaluation

Robustness analyses will hold protected tumor content as stable as feasible while varying mild non-lesion intensity/noise. Compare classification changes for quantum and classical paired predictions. Evaluate attention-map overlap with **verified held-out masks only**, using Dice/IoU or saliency concentration as descriptive measures; also conduct perturbation/fidelity checks. Attention overlap alone is not evidence of causal explanation quality. Calibrate probabilities on validation data (for example, temperature scaling [13]), then choose confidence thresholds on validation data and report selective accuracy, macro-F1 where defined, coverage, and risk–coverage curves on test data. Report uncertainty for low-coverage class-specific estimates.

### F. External Testing Gate

Only after frozen internal testing and source verification may the BDNeuro-MRI dataset be used for external testing. Map classes without using external labels to tune the model. Report all source differences, modality incompatibilities, image-processing restrictions, missing metadata, and whether the external dataset was actually source-disjoint. If the audit cannot establish sufficient independence, describe the result as a **second-public-collection stress test**, not clinical generalization.

### G. Clinical-Information Module Evaluation

The system's educational module (working name EGTTIS) uses source records from relevant oncology and endocrine guidance [18]–[20]. Each record follows the project schema: document title, publisher, URL/DOI, version/publication date, supporting location, review date, tumor category and scope, required clinical variables, source-stated caveats, and display restrictions. A proposed evaluation set contains 80 cases (20 per class) spanning correct, incorrect, uncertain, and incomplete-clinical-information scenarios. The planned criteria include source traceability, unsupported clinical statement rate, appropriate abstention, and absence of individualized medication prescriptions. This is a **proposed audit**, not a clinical efficacy test. Clinical specialist review, if obtained, must be reported with reviewer details and protocol; otherwise, the manuscript must call it an author-conducted reference audit.

## VI. RESULTS — **NOT YET AVAILABLE**

> **Integrity notice:** The following tables are placeholders. The BRISC archive has not yet been audited and no real model has been trained for this project within this document-production step. **Do not invent accuracy, F1, run times, p-values, confidence intervals, representative images, or patient-level counts.** Remove this notice and populate the results only after verifiable experiments.

### A. Data Integrity and Cohort Construction

**Table I. Actual auditing and split figures — to complete from the frozen manifest**

| Quantity | Result | Evidence file |
|:--|:--|:--|
| BRISC classification images inventoried | [TO REPORT] | `data/audit_output/inventory.csv` |
| Segmentation images and masks inventoried | [TO REPORT] | `data/audit_output/mask_issues.csv`, `inventory.csv` |
| Verified cross-task same-image links | [TO REPORT] | `data/manifests/cross_task_links_verified.csv` |
| Exact duplicate groups | [TO REPORT] | `data/audit_output/inventory_with_groups.csv` |
| Transformed/near-duplicate groups | [TO REPORT] | `data/audit_output/duplicate_candidates.csv`, `data/manifests/duplicate_review_decisions.csv` |
| Conflicting-label groups quarantined | [TO REPORT] | `data/audit_output/label_conflict_groups.json`, `data/manifests/exclusions.csv` |
| Distinct recovered patient IDs (if any) | [TO REPORT / UNKNOWN] | `source_patient_id` in `data/manifests/03_dataset_audit.csv` |
| Train/validation/test classification images | [TO REPORT] | `data/splits/brisc_grouped_v1.csv`, `.summary.json` |
| Mask-eligible training examples, by class | [TO REPORT] | `mask_supervision_eligible` in `brisc_grouped_v1.csv` |
| Undetected same-patient risk | [EXPLAIN] | `data/audit_output/audit_report.json` |

### B. Main Internal Classification Results

**Table II. Model performance on audited locked BRISC test set — one row per trained backbone/variant**

| Backbone | Variant | Accuracy | Macro precision | Macro recall | Macro-F1 (primary) | Runtime |
|:--|:--|--:|--:|--:|--:|:--|
| ResNet-50 | M7 full classical | — | — | — | — | — |
| ResNet-50 | M8 TFBI-HQML | — | — | — | — | — |
| ResNet-50 | M8 augmentation-only control | — | — | — | — | — |

*Report only configurations evaluated in the frozen study. If the scope expands to the full core matrix, report the additional rows in supplemental material as needed. Report means and SDs across seeds here. Paired uncertainty belongs in Table III and the robustness table below.*

### C. Predeclared Quantum-versus-Classical Comparison

**Table III. Primary inferential contrast**

| Comparison | Locked-test difference: per seed (17/29/53) and mean | 95% paired CI per seed | P-value if prespecified | Scientific interpretation |
|:--|:--|:--|:--|:--|
| ResNet-50 M8 − M7, macro-F1 | [TO REPORT] | [TO REPORT] | [TO REPORT or N/A] | [EVIDENCE-BASED INTERPRETATION] |

### D. Secondary Robustness Contrast

The candidate contribution is a controlled test of whether lesion-protected prediction and representation consistency improves robustness beyond training on the same perturbed views with cross-entropy alone. Compare M8 with a matched augmentation-only M8 control across seeds 17, 29, and 53. Both arms retain the VQC, mask supervision, protected views, and perturbed-view CE. Only the consistency terms differ. Freeze the mask-free stress settings after development review and apply identical locked-test inputs to both arms. See [Document 04 §16.6](04_Mathematical_Methodology_and_System_Architecture.md#166-robustness-and-external-generalization).

**Secondary robustness results.** Add one row per frozen stress setting and seed.

| Stress setting | Seed | M8 clean / stressed macro-F1 | Control clean / stressed macro-F1 | Control drop minus M8 drop | 95% paired CI |
|:--|:--|:--|:--|:--|:--|
| [TO REPORT] | [17 / 29 / 53] | [TO REPORT] | [TO REPORT] | [TO REPORT] | [TO REPORT] |

### E. Additional Outcome Tables and Figures

**Table IV** should report each model's calibration and Brier score, selective risk at predefined coverage values, and per-class recall. **Table V** should report original/perturbed prediction agreement, mask overlap, latency, memory, total trainable parameters, number of circuit rotations, CNOT count, and simulation settings. **Table VI**, only if justified by provenance, should report external-source macro-F1 and class-level outcomes. **Table VII** should report the clinical-information source audit and any safety incidents.

**Figures to generate from real data:**

1. Study flow and audit exclusions (counts populated from dataset manifest).
2. TFBI-HQML system diagram showing attention, shared bottleneck, classical/VQC alternatives and eligibility-gated losses.
3. Clean-split four-class confusion matrices for M7/M8 with identical class order.
4. Per-backbone macro-F1 with uncertainty intervals and paired differences.
5. Calibration reliability plots and risk–coverage curves.
6. Mask-overlaid attention examples selected by a predefined reproducible rule, showing correct and incorrect classifications.
7. Runtime/accuracy trade-off and circuit ablation plot.
8. Conditional external-source comparison, if provenance supports it.

**After-results writing prompt:** State the audited cohort size, the primary paired difference and its uncertainty, findings about mask/consistency ablations, and computational costs **before** discussing any exploratory best score. Negative or mixed findings should be reported without reframing them as “quantum superiority.”

## VII. DISCUSSION — COMPLETION FRAMEWORK

### A. Interpretation of the Primary Contrast

[TO WRITE AFTER TEST: Discuss whether TFBI-HQML M8 improves, matches, or underperforms the equivalently regularized classical M7 on audited BRISC macro-F1. Give a paired confidence interval and practical effect size. Do not infer quantum advantage from statistical significance in one simulated architecture.]

### B. Mechanism and Ablation Interpretation

[TO WRITE AFTER TEST: Interpret M8 versus M7 as the incremental head effect and M8 versus the augmentation-only control as the joint consistency effect. Discuss the clean and stressed scores together. Lead with the result supported by the evidence, including a small or negative quantum effect if observed. Attribute separate effects to mask guidance, JS, or representation consistency only when corresponding ablations were run.]

### C. Relationship to Prior Work

[TO WRITE AFTER TEST: Compare with the findings of Duong *et al.* [4], the 2026 IEEE Access study [6], and the DARE-FUSE approach [5]. Discuss differences in datasets, patient grouping, image-level labels, architecture, masks, training, and quantum simulation rather than ranking published accuracies without controlling these differences.]

### D. Confidence and Clinical-Information Implications

[TO WRITE AFTER TEST: Discuss calibration and selective prediction findings, including correct and incorrect high-confidence cases. State that the educational module is not a validated clinical decision-support or prescribing system. If audit targets are unmet, specify the failures.] 

### E. Limitations

Irrespective of results, the final manuscript should address: source-provenance uncertainty; incomplete patient identifiers; possible residual leakage; label and mask errors; the use of two-dimensional JPEG rather than full multiparametric MRI; potential confounding by imaging plane, text, preprocessing and center; weak or incomplete mask supervision; the possibility that outside-mask changes alter relevant diagnostic context; limited class taxonomy; absence of pathology, grading, genetic markers and treatment-response labels; model-selection noise; simulation cost and small qubit counts; lack of hardware and prospective clinical testing; and possible shifts between BRISC and BDNeuro-MRI. State explicitly which limitations are verified and which remain unresolved.

## VIII. CONCLUSION — **REPLACE AFTER EXPERIMENTS**

[TO WRITE AFTER TEST: In 3–5 sentences, report the actual quantitative finding for the predeclared M8 versus M7 comparison; summarize whether mask/background regularization improved robustness across backbones; specify simulation and data-audit limitations; and distinguish educational retrieval from medication prescribing. If quantum gains are absent, state so. **Do not promise clinical readiness, novel medical treatment, or faster quantum execution.**]

## ACKNOWLEDGMENT

[Add actual supervisor, collaborator, institutional, computing, clinical reviewer, and funding acknowledgments only where appropriate and with permission. Do not invent grants or reviewer participation.]

## FUNDING / CONFLICT OF INTEREST / DATA AND CODE AVAILABILITY

- **Funding:** [ACTUAL FUNDING DETAILS OR “No external funding was received,” if truthful].
- **Competing interests:** [ACTUAL DECLARATION].
- **Ethical/data-use statement:** [VERIFY BRISC/BDNeuro source licenses, public-release ethics claims, institutional rules and selected conference requirements; no new patient recruitment is planned].
- **Code and reproducibility:** [Repository URL and immutable commit/DOI, to be created]. List configurations, run logs, split manifest hashes, data audit decisions, and code required to reproduce the results; respect source redistribution restrictions.
- **Use of generative AI:** [DISCLOSE AS REQUIRED BY THE SPECIFIC CONFERENCE AND CURRENT IEEE POLICIES; review every substantive generated passage, equation, reference and figure independently].

---

## REFERENCES — Numbered IEEE-Style Working Bibliography

> Reference numbering is fixed **for this draft**, not guaranteed final after conference edits. DOIs and links below are primary publisher, institutional, official repository or guideline records checked during drafting. Before submission, verify author lists, volume/pages, article identifiers, corrections, and any newly superseding clinical guidance. Cite only references actually discussed in the final paper.

[1] A. Fateh *et al.*, “BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification,” *Scientific Data*, vol. 13, art. 361, 2026, doi: [10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y).

[2] M. Nickparvar, “Brain Tumor MRI Dataset,” Kaggle, version 2, 2026. [Online]. Available: [https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). [Version/download date to confirm in final study.]

[3] M. I. K. Hira *et al.*, “BDNeuro-MRI: A Bangladeshi Clinical Brain Tumor MRI Dataset for Four-Class Deep Learning Classification,” Mendeley Data, ver. 9, 2026, doi: [10.17632/zwr4ntf94j.9](https://doi.org/10.17632/zwr4ntf94j.9).

[4] T.-L. Duong *et al.*, “Does the Quantum Layer Help? A Leakage-Aware Benchmark of Hybrid Quantum–Classical Models for Brain Tumor MRI Classification,” *Diagnostics*, vol. 16, no. 21, art. 3485, 2026, doi: [10.3390/diagnostics16213485](https://doi.org/10.3390/diagnostics16213485).

[5] Y. Liu *et al.*, “DARE-FUSE: Domain aligned evidence guided learning for joint brain tumor MRI segmentation and classification,” *npj Digital Medicine*, vol. 9, art. 178, 2026, doi: [10.1038/s41746-026-02365-3](https://doi.org/10.1038/s41746-026-02365-3).

[6] A. K. Srivastava, S. Hussain, S. Sharma, A. Verma, and N. Sharma, “Quantum Kernel-Driven Hybrid Neural Network for Brain Tumor Classification,” *IEEE Access*, vol. 14, pp. 47340–47354, 2026, doi: [10.1109/ACCESS.2026.3677204](https://doi.org/10.1109/ACCESS.2026.3677204). [Author list taken from `references.bib`; confirm against IEEE Xplore before final submission.]

[7] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778, doi: [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).

[8] M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” in *Proc. Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 97, 2019, pp. 6105–6114. [Online]. Available: [https://proceedings.mlr.press/v97/tan19a.html](https://proceedings.mlr.press/v97/tan19a.html).

[9] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.*, 2018, pp. 4510–4520, doi: [10.1109/CVPR.2018.00474](https://doi.org/10.1109/CVPR.2018.00474).

[10] M. Schuld and N. Killoran, “Quantum Machine Learning in Feature Hilbert Spaces,” *Physical Review Letters*, vol. 122, art. 040504, 2019, doi: [10.1103/PhysRevLett.122.040504](https://doi.org/10.1103/PhysRevLett.122.040504).

[11] N. F. Soliman *et al.*, “A hybrid quantum-classical framework for MRI-based deep brain tumor segmentation and classification,” *Scientific Reports*, 2026, doi: [10.1038/s41598-026-58823-1](https://doi.org/10.1038/s41598-026-58823-1).

[12] K. Zhou, Y. Yang, Y. Qiao, and T. Xiang, “Domain Generalization with MixStyle,” in *Proc. International Conference on Learning Representations (ICLR)*, 2021. [Online]. Available: [https://openreview.net/forum?id=6xHJ37MVxxp](https://openreview.net/forum?id=6xHJ37MVxxp).

[13] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” in *Proc. Int. Conf. Mach. Learn.*, PMLR, vol. 70, 2017, pp. 1321–1330. [Online]. Available: [https://proceedings.mlr.press/v70/guo17a.html](https://proceedings.mlr.press/v70/guo17a.html).

[14] Y. Geifman and R. El-Yaniv, “Selective Classification for Deep Neural Networks,” in *Advances in Neural Information Processing Systems*, 2017. [Online]. Available: [https://arxiv.org/abs/1705.08500](https://arxiv.org/abs/1705.08500).

[15] A. S. Tejani *et al.*, “Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update,” *Radiology: Artificial Intelligence*, vol. 6, no. 4, e240300, 2024, doi: [10.1148/ryai.240300](https://doi.org/10.1148/ryai.240300).

[16] IEEE Author Center, “Authoring Tools and Templates—Conferences.” [Online]. Available: [https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/). [Accessed: 5 Nov. 2026.]

[17] PennyLane, “StronglyEntanglingLayers and TorchLayer,” software documentation. [Online]. Available: [https://docs.pennylane.ai/en/stable/code/api/pennylane.StronglyEntanglingLayers.html](https://docs.pennylane.ai/en/stable/code/api/pennylane.StronglyEntanglingLayers.html); [https://docs.pennylane.ai/en/stable/code/api/pennylane.qnn.TorchLayer.html](https://docs.pennylane.ai/en/stable/code/api/pennylane.qnn.TorchLayer.html). [Record installed package versions in study.]

[18] M. Weller *et al.*, “EANO guidelines on the diagnosis and treatment of diffuse gliomas of adulthood,” *Nature Reviews Clinical Oncology*, vol. 18, pp. 170–186, 2021, doi: [10.1038/s41571-020-00447-z](https://doi.org/10.1038/s41571-020-00447-z).

[19] R. Goldbrunner *et al.*, “EANO guideline on the diagnosis and management of meningiomas,” *Neuro-Oncology*, vol. 23, no. 11, pp. 1821–1834, 2021, doi: [10.1093/neuonc/noab150](https://doi.org/10.1093/neuonc/noab150).

[20] M. Fleseriu *et al.*, “Pituitary incidentaloma: a Pituitary Society international consensus guideline statement,” *Nature Reviews Endocrinology*, vol. 21, pp. 638–655, 2025, doi: [10.1038/s41574-025-01134-8](https://doi.org/10.1038/s41574-025-01134-8). [Verify full author list and whether newer guidance supersedes this document for the exact intended clinical-information use.]

[21] V. Bergholm *et al.*, “PennyLane: Automatic Differentiation of Hybrid Quantum-Classical Computations,” arXiv:1811.04968, 2018. [Online]. Available: [https://arxiv.org/abs/1811.04968](https://arxiv.org/abs/1811.04968). [The duplicate TorchLayer documentation entry previously numbered [21] is merged into [17].]

BibTeX keys for [1]–[21] are listed in `08_REFERENCES_README.md`.

---

# APPENDIX A — REQUIRED MANUSCRIPT COMPLETION RECORD (NOT PART OF THE SUBMITTED IEEE PAPER)

The following instructions are for the project team. Move them to a supplementary repository before submitting the camera-ready manuscript.

## A1. Fields that require actual measured evidence

- [ ] Exact download source, dataset version, license, and SHA-256 archive/manifests.
- [ ] True image and image–mask linkage counts; source composition; missing/corrupt files.
- [ ] Duplicate detection thresholds, audited pairs/groups, reviewer decisions, and unresolved conflicts.
- [ ] Group-clean train/validation/test split manifest, checksum, and locked test access log.
- [ ] Any recovered patient-level identifiers or explicit statement that they are unavailable.
- [ ] Classification-label distribution and mask-eligible cohort by split and class.
- [ ] Full implementation commit, dependency lockfile, pretrained weight names, hardware and runtime.
- [ ] Unit tests: image/mask geometry, quantum circuit graph and gradients, empty-eligible-batch losses.
- [ ] All M1–M8 three-backbone model runs with seed-level logs; report incomplete runs.
- [ ] Primary M8 − M7 paired ResNet-50 macro-F1 estimate and confidence interval.
- [ ] Secondary performance, calibration, coverage, explanation, robustness and compute figures.
- [ ] Actual external-dataset audit and external-result decision gate.
- [ ] Clinical-information evidence ledger; accurate guideline currency; clinical audit outcome.
- [ ] Full related-work update including exact novelty claim review and complete bibliography.
- [ ] Replace abstract, discussion and conclusion placeholders with measured findings.
- [ ] Apply venue-specific IEEE format, page limit, reference style, review anonymization and required disclosures.

## A2. Minimum interpretation guardrails

**If M8 > M7:** Report the difference, precision of estimate, and compute cost. A small isolated benefit from a noiseless simulator does **not** prove a general quantum computational advantage. Compare stronger classical controls and external data if available.

**If M8 ≈ M7:** Describe practical equivalence cautiously. Formal equivalence claims require predefined margins, adequate power, and appropriate analysis; a nonsignificant difference alone is not proof of equivalence.

**If M8 < M7:** Report the negative quantum result honestly. The study may still provide an important controlled assessment of mask/consistency regularization and shortcut sensitivity, subject to genuinely differentiated methodology.

**If mask coverage is insufficient:** Do not claim evaluation of a fully mask-supervised method. Execute the declared contingency from Documents 03–05, relabel the study scope, and disclose the loss eligibility limitations.

**If cross-source independence fails:** Remove clinical generalization language. A second-source dataset that overlaps the development set is not external validation.

**If clinical-module evaluation fails:** Exclude it from claims of reliability and present it only as a constrained prototype, or remove it from the paper if the conference page limit or evidence does not justify inclusion.

## A3. Proposed final paper figure and table ordering

Same numbering as Section VI.D; if the page limit forces cuts, move items to supplemental material without renumbering the rest.

1. **Figure 1:** Study flow and dataset-audit exclusions with real counts.
2. **Figure 2:** System and loss-eligibility diagram.
3. **Table I:** Audited cohort, partitions and mask coverage.
4. **Table II:** Main three-backbone classical-versus-quantum results.
5. **Table III:** Paired primary contrast and confidence interval.
6. **Figure 3:** Confusion matrices for M7/M8.
7. **Figure 4:** Per-backbone macro-F1 and paired differences.
8. **Table IV:** Calibration, Brier score, selective risk and per-class recall; **Figure 5:** reliability and risk–coverage curves.
9. **Table V:** Robustness, mask overlap and compute; **Figures 6–7:** attention examples and runtime/circuit ablation.
10. **Table VI and Figure 8:** External-source results, only if independently justified.
11. **Table VII (or supplemental):** Clinical-information source audit; full factorial ablations go to supplemental material.

## A4. Reproducibility artifact map

| Manuscript claim | Required verifiable artifact |
|:--|:--|
| Exact eligible cohort | Immutable `data/audit_output/inventory.csv`, `data/manifests/03_dataset_audit.csv`, `data/manifests/exclusions.csv` |
| No confirmed group crossover | `data/splits/brisc_grouped_v1.csv` + `.sha256` + `.summary.json`, `manage_experiments.py preflight` output |
| Comparable models | Full run configurations, seed reports, checkpoint hashes, training scripts |
| Four-qubit 24-parameter ansatz | Circuit drawing/decomposition, self-tests, parameter count |
| Full N1 objective | Source code, unit tests and loss-term trace logs |
| Primary performance difference | Row-level test predictions, group IDs, analysis script, CI output |
| Robustness and attention | Original/perturbed IDs, transform parameters, mask-overlap metric implementation |
| Clinical-information provenance | Clinical source ledger, retrieval/version dates, information audit results |
| Submission disclosures | Author approval, rights check, venue policies and declaration records |

## A5. Manuscript-to-IEEE workflow

1. Select the exact IEEE-affiliated conference; verify that its call for papers includes medical imaging, deep learning, or quantum ML.
2. Obtain its official Word/LaTeX template; do not assume that generic IEEE rules override venue-specific requirements [16].
3. Condense Methods and Results to the permitted space; move technical appendices, long tables and the full audit to supplemental material if allowed.
4. Recheck every DOI and citation numbering. Remove unused references, redundant software documentation entries and editorial notes.
5. Have the supervisor and a qualified collaborator review equations, reproducibility records, contribution claims, ethical boundaries and authorship.
6. Confirm claims exactly match results, without fabricated numbers, unjustified clinical implications or unverified “first” language.
7. Submit only after the complete evidence package has been executed, verified and approved.

## A6. Document control

| Field | Status |
|:--|:--|
| Manuscript framework | Prepared |
| Introduction and related work | Drafted; update prior to submission |
| N1 mathematical methodology | Specified; implementation validation pending |
| BRISC data audit | Not executed |
| Final study partitions | Not generated |
| Models trained | No |
| Results and figures | Not available |
| Confirmed methodological novelty | Not established |
| Clinical information evaluation | Not executed |
| Target IEEE conference | Not selected |
| Ready for submission | **NO** |

**End of Document 06 (draft master).**
