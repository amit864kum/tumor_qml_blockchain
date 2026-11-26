# 04 — Mathematical Methodology and System Architecture

**Project:** TFBI-HQML — Tumor-Focused Background-Invariant Hybrid Quantum–Classical Learning for Four-Class Brain MRI Classification and Evidence-Grounded Clinical Information  
**Document:** 04 of 06  
**Version:** 1.1 — pre-implementation research protocol  
**Prepared:** 5 November 2026  
**Status:** **Architecture, mathematics, controls and experimental plan specified. No BRISC audit, implementation, training or results are claimed.**  
**Related documents:** `01_Research_Proposal_and_Problem_Statement.md`, `02_Literature_Review_and_Research_Gap_Analysis.md`, `03_Dataset_and_Preprocessing_Documentation.md`, `master.md` (precedence rules, project-level gates G0–G9), `config.yaml` (authoritative protocol values), `experiments/` and `TFBI_HQML_Results_07/` (tracker and results tooling)  
**Reconciliation:** aligned with `master.md` and `config.yaml` on 2026-11-05 (`change_log.md`); no result is added.  
**Audience:** Project implementer, academic supervisor, independent reproducer, and IEEE conference reviewers.

> **Scientific integrity notice:** This document specifies a **proposed** method. The name TFBI-HQML is a working name, not a claim of a verified invention, quantum advantage, clinical diagnosis, patient-specific treatment recommendation or publication acceptance. All starting hyperparameters below require a development-validation procedure. Every factual dataset number is a published source claim, not a count measured by this project. Any result table marked `PENDING` must remain blank until experiment outputs exist.

---

## Executive decision summary

**The model to implement** uses one of three ImageNet-pretrained CNN backbones—**EfficientNet-B0, ResNet-50, and MobileNetV2**—as a spatial feature extractor. A **trainable attention map** is supervised by correctly paired tumor masks *where available during training*. Global and attention-weighted features are concatenated to preserve contextual information, then compressed to **four input angles**. A four-qubit, two-layer **variational quantum circuit (VQC)** produces four Pauli-Z expectation values for the four-class output head. The matched counterpart substitutes an explicitly parameter-count-matched classical four-dimensional map. Both versions are trained under the **same classification, attention-mask and protected-region background-consistency objectives** and audited sample partitions.

**The strongest proposed N1 experiment** is the head-to-head contrast between **ResNet-50 + full TFBI loss + quantum head (M8)** and **ResNet-50 + the same full TFBI loss + classical head (M7)**. This tests the incremental role of the quantum head *after* accounting for tumor masks, background consistency, preprocessing, data sources and feature dimension. Repeat on both other CNN backbones. A quantum benefit is not assumed; negative or null results must be reported.

**Hard data prerequisite:** BRISC's **6,000 classification images** and **4,793 paired segmentation image/mask records** belong to separately organized tasks [1], distributed through the official Kaggle release [9]. Never assume that the 4,793 masks directly annotate 4,793 classification files. Audit the two tasks jointly; establish legitimate cross-task links; prevent classification-test scans, source patients or related image groups from being encountered during segmentation-guided training. No manually provided tumor mask is allowed at inference.

**Study endpoints:** locked, group-aware **macro-F1** (primary), accuracy, macro and class-wise precision and recall, confusion matrices, specificity, calibrated confidence, abstention risk, robustness, attention-mask alignment, compute and circuit cost. A future source-disjoint BDNeuro-MRI evaluation is **conditional** on a separate overlap and label-compatible-source audit.

### Fixed or provisional?

| Decision | Status | Rule for changing |
|---|---|---|
| Three CNN backbones | Fixed design | Change only with a recorded protocol amendment |
| Attention + global information retained | Fixed design | Shape/implementation adjustments documented |
| Four-class label mapping | Fixed design | Compatible with frozen Document 03 mapping |
| Four-qubit, two-entangling-layer VQC | Fixed **primary** quantum model | Qubit/depth changes are separate ablations |
| Four-dimensional classical matched head | Mandatory control | Cannot omit from an N1 quantum claim |
| Three-term N1 loss | Fixed mathematical family | Weights may be tuned on development-validation only |
| Initial learning rates, epochs, weights | Provisional implementation defaults | Tune on development-validation; log selected values |
| Source-independence and image/mask counts | Not established in this project | Must measure from actual downloaded data |
| Novelty and superiority | Unproven | Require literature audit and experiments |

---

## 1. Scientific problem and intended use

### 1.1 Primary prediction task

Given a **single 2D contrast-enhanced T1-weighted MRI image**, assign one of four labels under the chosen public dataset's labeling conventions:

\[
\mathcal Y = \{0:\texttt{glioma},\;1:\texttt{meningioma},\;2:\texttt{pituitary},\;3:\texttt{no\_tumor}\}.
\]

The exact integer mapping must match the canonical `class_id` in Document 03 and the data-loader implementation; this mapping is our proposed internal convention, not a claim about source directory ordering. A 2D image classification output is **not** a diagnosis, patient-level tumor assessment, WHO tumor grade, molecular profile, segmentation result, or treatment indication. In particular, `no_tumor` is the dataset's non-tumorous category, not proof of a clinically normal scan.

### 1.2 Scientific question

Does adding **tumor-region attention supervision** and **consistency under medically plausible non-lesion perturbations** yield more reliable classifications than ordinary CNN or CNN–VQC heads? In the **same** fully regularized training setting, does the quantum circuit offer a measurable incremental benefit over a matched classical head?

### 1.3 Explicit non-goals

- No autonomous medicine prescription, dose, or personalized drug selection from MRI labels.
- No declaration of clinical readiness, prospective clinical validation, or generalization to all MRI modalities.
- No claim of quantum speedup or quantum hardware advantage based on a simulator.
- No fabricated patient identities, cross-task image–mask linkage, mask coverage, statistical significance, test metrics, or model superiority.
- No manual ground-truth tumor mask at inference; the attention is computed from the MRI itself.

---

## 2. Data model, eligibility and notation

### 2.1 Partial supervision dataset

Use a **jointly audited** collection of classification and segmentation task records. For image record \(i\), define

\[
\mathcal D=\{(x_i,y_i,m_i,r_i,c_i,g_i,s_i,v_i)\}_{i=1}^{N}.
\]

| Symbol | Definition | Comments |
|---|---|---|
| \(x_i\) | image tensor | After decoding and deterministic preprocessing, shape \(3\times224\times224\). In §9.4 the perturbation acts on the \([0,1]\) tensor *before* ImageNet normalization; normalization is then applied separately to \(x_i\) and \(\tilde x_i\) |
| \(y_i\) | class ID, 0–3, if verified | May be **unknown** for an auxiliary segmentation record |
| \(m_i\) | binary tumor-mask tensor, if verified | Never synthesized from missing values; full-res \(1\times224\times224\) |
| \(r_i\in\{0,1\}\) | verified mask present | A verified empty negative-case mask is **not** inferred from absent annotation |
| \(c_i\in\{0,1\}\) | trusted classification label present | Controls classification-CE eligibility |
| \(g_i\) | final patient/duplicate-group identifier | Group components across both dataset tasks |
| \(s_i\) | source/acquisition-domain identifier | Only if actually recoverable |
| \(v_i\) | acquisition-plane label if known | Axial, sagittal, coronal, or missing |

A sample missing either mask or class label may still contribute to the **eligible** losses. Missing metadata must not silently be replaced by fabricated labels. The classification training cohort must be comparable across classical and quantum variants.

### 2.2 Partition rules inherited from Document 03

1. Jointly inventory *both* classification and segmentation images, then exact/near/transformed duplicate clusters and recoverable patient relationships.
2. Assign the complete identity group to exactly one of `train`, `validation`, `test` (the only `final_split` values accepted by `generate_04_data_splits.py`), or leave it out of the manifest as excluded/quarantined.
3. Target approximately **4:1:1** by classification-image counts, but never split a verified group to force exact percentages.
4. Training may use segmentation-task image/mask pairs **only after** verifying segmentation-task pairing, class-label trustworthiness, and group disjointness from final evaluation images.
5. Keep the same final split manifest, included training image set, reference labels and augmentation policy for all eight ablations and all three backbones.
6. Freeze test IDs, manifest checksum and exclusion ledger before hyperparameter searches. Use test images **only** for audit/identity grouping and the final independent model evaluation.
7. Cross-source BDNeuro-MRI [10] is a *conditional* additional test; never tune on its evaluation labels or reuse it as augmented training material.

### 2.3 Published-source facts versus measured facts

BRISC is reported to include **6,000** classification images and **4,793** paired segmentation examples [1]. Classification masks and segmentation masks **do not automatically form a one-to-one intersection**. The actual number of group-clean, class-trusted, mask-valid training images is presently **PENDING** and determines what fraction of the full objective can actually be trained. If the mask-eligible cohort is too small or class-skewed, execute the contingency plan in Section 18 instead of disguising the limitation.

---

## 3. End-to-end system blocks and separation of training/inference

```text
                                    TRAINING ONLY
                 audited image x  ──────────────────────────────┐
                         │                                     │
                         v                                     v
             pretrained CNN backbone                   verified tumor mask m
             (EffNet / ResNet / MobileNet)               if paired and eligible
                         │                                     │
                         v                                     v
             spatial feature map F                         resize mask to F
                         │                                     │
                ┌────────┴────────┐                            │
                v                 v                            │
          global average      attention logits U <─────────────┤ mask BCE + Dice
             pooling               │                            │
                │                  v                            │
                │            attention A = sigmoid(U)          │
                │                  │                            │
                └─────────┬────────┘                            │
                          v                                     │
            concatenate global + attention features + mass    │
                          │                                     │
                          v                                     │
                 shared 4-angle bottleneck                     │
                          │                                     │
            ┌─────────────┴────────────┐                        │
            v                          v                        │
       CLASSICAL h_c              QUANTUM h_q                  │
        4-dim map             4-qubit VQC + <Z>                │
            └─────────────┬────────────┘                        │
                          v                                     │
                      four logits                               │
                          │                                     │
                CE + consistency losses <─ paired perturbed x~ ┘
                          │
                          v
            test-time classifier (ONLY MRI x; no supplied mask)
                          │
                 prediction + uncertainty
                          │
              educational source-linked information
             (never patient-specific drug prescription)
```

The clinical-information module is **downstream and logically separate** from classification training. Its job is to display source-linked general information and missing-clinical-variable warnings; it does not provide a second learned medicine-prediction label from the MRI dataset.

---

## 4. Standardized image input and feature-extractor conventions

### 4.1 Preprocessing common to all models

For an original gray image \(I\), decode without changing pixel identity for audit purposes. For model input, scale intensities to \([0,1]\), resize with bilinear interpolation so the longer side fits 224 while preserving aspect ratio, zero-pad to \(224\times224\) (the order used in Document 03 §12.1 and `config.yaml`), repeat grayscale into three channels, and apply fixed ImageNet mean/std. Masks follow the same geometry with nearest-neighbour interpolation and are binarized at 0.5:

\[
\mu=(0.485,0.456,0.406),\quad \sigma=(0.229,0.224,0.225).
\]

These fixed constants come from the ImageNet pretrained model conventions [6]. They are not fit using validation/test images. Any alternate MRI-specific normalization must be selected *only* through training/validation and represented as a new controlled experiment. BRISC's original JPEG compressed intensities and unknown acquisition metadata mean the work must not claim physical MRI intensity harmonization.

Training-only mild augmentation is inherited from Document 03 and `config.yaml`: ±5° rotation, ≤3% translation, brightness/contrast ±0.10 and Gaussian noise σ ≤ 0.01 on \([0,1]\), with vertical/horizontal flips and random crops **off** (enabling them would be a protocol amendment). Apply the same geometric transformation to the mask with nearest-neighbor interpolation. Avoid transforms that change the correct label.

### 4.2 CNN output tensors

At input \(B\times3\times224\times224\), use the **last convolutional spatial feature tensor before global pooling/classification**:

| Backbone | TorchVision model | Illustrative last spatial tensor | Channel count \(C_b\) |
|---|---|---|---:|
| EfficientNet-B0 | `torchvision.models.efficientnet_b0` | \(B\times1280\times7\times7\) | 1,280 |
| ResNet-50 | `torchvision.models.resnet50` | \(B\times2048\times7\times7\) | 2,048 |
| MobileNetV2 | `torchvision.models.mobilenet_v2` | \(B\times1280\times7\times7\) | 1,280 |

Shapes describe a standard 224-pixel TorchVision implementation and **must be asserted in unit tests** using the installed version; they are not safe assumptions across arbitrary custom implementations. Use one explicit pretrained weight enum per backbone, not the ambiguous `DEFAULT` after versions change. Retain the same image preprocessing for the three backbones for experimental comparability, and log any deviation from backbone-specific recommended preprocessing [6].

Write the backbone feature extraction as

\[
F_b(x)=f_{\theta,b}(x)\in\mathbb R^{C_b\times H_b\times W_b},
\quad (H_b,W_b)\approx(7,7).
\]

**Why a spatial map?** Tumor-mask supervision requires a spatial activation, which cannot be recovered directly from a globally pooled 1D vector. A global vector remains necessary to avoid losing tissue/context evidence outside the proposed attention region, especially for the non-tumorous class.

### 4.3 Frozen-then-fine-tuned stages

Both stages occur **inside every reportable run** (`config.yaml` `frozen_backbone_warmup_epochs_initial: 5`, `maximum_total_epochs: 50`). Short frozen-only smoke tests used to check the pipeline are separate engineering runs and are never reported.

- **Stage A (first 5 epochs, warm-up):** freeze the encoder’s parameters and keep its BatchNorm running statistics fixed. Train the attention head, bottleneck, representation head, and final logits. Confirm stable losses and gradients.
- **Stage B (remaining epochs, up to 50 in total):** unfreeze exactly the same defined terminal backbone stage(s) for classical and quantum variants. Use a smaller backbone learning rate; maintain the same optimizer budget, augmentation, split, and stopping logic.
- **Batch normalization:** explicitly choose whether frozen backbone BatchNorm statistics remain in evaluation mode during Stage A and how they are handled during Stage B; record and hold the choice constant within pairs.
- When reporting results, report the best-validation checkpoint of the full run; never compare a frozen-only classical run with a fine-tuned quantum run (or the reverse).

---

## 5. Trainable tumor-focused attention mechanism

Let \(F_i=F_b(x_i)\). Add a trainable per-position \(1\times1\) convolution \(g_\phi\) producing logits

\[
U_i=g_\phi(F_i)\in\mathbb R^{H_b\times W_b},\qquad
A_i=\sigma(U_i)\in(0,1)^{H_b\times W_b}.
\]

The simplest head is `Conv2d(C_b, 1, kernel_size=1)`, giving \(C_b+1\) parameters. Avoid attaching a large, separately tuned segmentation decoder to one model and not to another; identical attention-architecture capacity is required across M1–M8 for a meaningful ablation.

### 5.1 Two complementary pooled representations

Global average pooling:

\[
G_i=\frac{1}{H_bW_b}\sum_{u=1}^{H_b}\sum_{v=1}^{W_b}F_i[:,u,v]\in\mathbb R^{C_b}.
\]

Normalized attention-weighted pooling:

\[
T_i=\frac{\sum_{u,v}A_i[u,v]F_i[:,u,v]}
{\sum_{u,v}A_i[u,v]+\varepsilon}\in\mathbb R^{C_b}.
\]

Attention mass:

\[
\rho_i=\frac{1}{H_bW_b}\sum_{u,v}A_i[u,v]\in[0,1].
\]

Concatenate the features:

\[
z_i=\operatorname{concat}(G_i,T_i,\rho_i)
\in\mathbb R^{2C_b+1}.
\]

Keeping \(G_i\) avoids a design that uses only the attended feature. The global path preserves contextual information and a meaningful route for the no-tumor class. The attention-weighted pooling denominator is bounded by \(\varepsilon=10^{-6}\) to avoid NaNs when attention is nearly zero.

### 5.2 Why attention is not segmentation

The coarse predicted activation \(A_i\) is an **attention map**, not a pixel-accurate clinical tumor segmentation. Low-resolution mask supervision can encourage rough lesion alignment, but attention cannot be equated with interpretability or clinical causality. Explanatory results require separate held-out mask-overlap and perturbation/fidelity checks. At inference the model predicts \(A_i\) internally and requires **no hand-drawn mask**.

---

## 6. Common four-angle bottleneck

Use one shared architecture within each matched quantum/classical pair:

\[
s_i=W_pz_i+b_p\in\mathbb R^4,
\]

\[
\boxed{a_i=\pi\tanh(s_i)\in[-\pi,\pi]^4.}
\]

This matches `config.yaml` (`model.bottleneck`: \(\pi\tanh\), no normalization layer) and `master.md` §7.2; the projection symbols \(W_p,b_p\) avoid a clash with the backbone index \(b\) and the classical bias \(b\) in §8. A LayerNorm before the projection is **not** part of protocol v1.0; adding one would be a validation-only amendment applied to both heads. The projection parameters are trained in **both** model families; the projection does not expose four manually selected biomarkers and does not require PCA fitted on the full dataset. The four features are **learned** from the CNN and attention context.

For \(C_b=2048\), \(z_i\) has length 4,097; EfficientNet-B0 and MobileNetV2 yield 2,561. The linear projection therefore has \(4(2C_b+1)+4\) trainable parameters (16,392 for ResNet-50; 10,248 for the other two); report actual counts from code. If computational tests show the bottleneck dominates model dynamics, evaluate a validation-chosen alternative and document it, without changing only one branch.

The quantum and classical heads receive the **same angle vector \(a_i\)**, same images, same splits and same original/perturbed pairing. This prevents differing feature-extraction pipelines from being misattributed to the VQC.

---

## 7. Four-qubit variational quantum classifier (VQC)

### 7.1 Initial state and encoding

Let \(n_q=4\), \(L=2\), and initially prepare

\[
|\psi_0\rangle=|0000\rangle.
\]

Use rotation-angle encoding:

\[
E(a_i)=\bigotimes_{j=0}^{3}R_Y(a_{ij}),
\quad R_Y(\alpha)=e^{-i\alpha Y/2}.
\]

The input-dependent state is \(E(a_i)|\psi_0\rangle\). This is exactly **one** feature-encoding layer; data re-uploading is not included in the main configuration.

### 7.2 Trainable entangling ansatz

For each layer \(\ell\in\{1,2\}\), apply independently trainable single-qubit rotations

\[
V_\ell(\omega_\ell)=
\bigotimes_{j=0}^{3} R_Z(\omega_{\ell j3})
R_Y(\omega_{\ell j2})R_Z(\omega_{\ell j1})
\]

followed by a fixed CNOT ring connecting the qubits cyclically:

\[
C=\operatorname{CNOT}_{0\to1}\;
\operatorname{CNOT}_{1\to2}\;
\operatorname{CNOT}_{2\to3}\;
\operatorname{CNOT}_{3\to0},
\]

read in **circuit (left-to-right) order**: \(\operatorname{CNOT}_{0\to1}\) is applied first and \(\operatorname{CNOT}_{3\to0}\) last, as in `StronglyEntanglingLayers` with `ranges=[1,1]`. As an operator product the same ring is \(\operatorname{CNOT}_{3\to0}\operatorname{CNOT}_{2\to3}\operatorname{CNOT}_{1\to2}\operatorname{CNOT}_{0\to1}\). The gate application order must be explicitly defined and unit-tested in the implementation. The complete ansatz is

\[
U_\omega=(CV_2)(CV_1),\qquad
|\psi_i\rangle=U_\omega E(a_i)|0000\rangle.
\]

There are **\(2\times4\times3=24\) trainable circuit rotation parameters** in this chosen configuration. Each layer contains four CNOT gates, eight total before hardware decomposition. The native PennyLane `StronglyEntanglingLayers(weights, wires, ranges=[1,1])` template is a concise implementation of a related two-layer CNOT-ring ansatz; use exactly one verified circuit definition and log the gate order and decomposition [3]. Do not interchange formulas and code if their gate ordering differs.

### 7.3 Quantum measurement representation

Measure Pauli-Z expectation values:

\[
h_q(x_i)=
\begin{bmatrix}
\langle\psi_i|Z_0|\psi_i\rangle &
\langle\psi_i|Z_1|\psi_i\rangle &
\langle\psi_i|Z_2|\psi_i\rangle &
\langle\psi_i|Z_3|\psi_i\rangle
\end{bmatrix}^{\!T}
\in[-1,1]^4.
\]

Use an independent linear four-logit head

\[
\ell_q(x_i)=W_c h_q(x_i)+b_c\in\mathbb R^4,\qquad
p_q(x_i)=\operatorname{softmax}(\ell_q(x_i)).
\]

For numerical stability in training, **pass logits directly to `torch.nn.functional.cross_entropy`**. Do not apply softmax twice; compute probabilities only for calibration, Jensen–Shannon divergence and reporting.

### 7.4 Simulation implementation choices

- Start with PennyLane `default.qubit`, four wires, `shots=None` (analytic expectation values). This is a **simulator**, not a quantum processor.
- Integrate a differentiable QNode using `qml.qnn.TorchLayer`, or a precisely equivalent custom PyTorch wrapper [4]. The QNode must declare `inputs` and weight arguments as documented.
- Set a deterministic differentiation backend compatible with the installed PennyLane and PyTorch versions; document any switch between backpropagation, adjoint or parameter-shift.
- Document torch dtype, PennyLane dtype and input/output casting. Quantum simulation may internally use double precision; ensure the final classifier and loss work with the intended dtype.
- Run one-batch gradient checks on the angle projection, circuit weights, attention weights and output head before any full training.
- Serialize **state dictionaries**, config, weight enum, and code revision rather than relying on pickling a constructed device/QNode [4].
- Finite-shot and hardware-noise testing are **secondary** experiments. No hardware speedup claim is made.

### 7.5 Why four qubits?

Four qubits match the four compressed input angles and yield four measured features, making the pilot computationally more manageable than an 8–12-qubit circuit. **Four classes do not mathematically require four qubits.** The qubit count is a chosen engineering trade-off, not a theoretical optimum. Secondary experiments can test 2, 4 and 6 qubits and 1, 2 and 4 variational layers (`config.yaml` `targeted_circuit_ablation`), with corresponding documented projection/head adjustments, only if compute resources permit.

---

## 8. Fair classical control: same inputs and 24-parameter representation map

The primary control must be stronger and more carefully matched than a CNN with a single linear layer.

For the same input \(a\in\mathbb R^4\), define

\[
\boxed{h_c(a)=\tanh\left(Wa+b+d\odot a\right)\in[-1,1]^4.}
\]

Here \(W\in\mathbb R^{4\times4}\) (16 parameters), \(b\in\mathbb R^4\) (4 parameters), and \(d\in\mathbb R^4\) (4 diagonal residual-scale parameters). Thus the proposed core classical representation map has **24 trainable parameters**, matching the VQC's 24 circuit rotations (both are nominal counts; see §8.1). Both use the same four-dimensional input, four-dimensional representation and identical 4→4 output head (20 parameters). This is **parameter-count matching**, not function-class equivalence or a fairness guarantee by itself.

Also evaluate a **stronger classical MLP** (e.g., 4→16→4 with a nonlinearity) as a secondary reference and report its larger parameter count and tuning budget. The recent QML benchmark [2] (code: [11]) shows that classical functional surrogates and well-matched controls can outperform VQCs even when the circuit looks more sophisticated; a single weak classical comparator is not enough.

| Comparison level | Quantum | Classical |
|---|---|---|
| Image backbone | Same weights architecture | Same weights architecture |
| Attention + pooling + 4-angle map | Identical topology | Identical topology |
| Core 4→4 representation | Four-qubit two-layer VQC, 24 angles | `tanh(Wa+b+d⊙a)`, 24 parameters |
| Output classifier | `Linear(4,4)` | `Linear(4,4)` |
| Mask and background losses | Same eligibility and weights | Same eligibility and weights |
| Training budget | Same data, seed protocol, tuning budget | Same data, seed protocol, tuning budget |
| Compute comparison | Actual simulation cost | Actual classical cost |

For strict experiment hygiene, pair **identical backbone initial weights and seed streams** across M7 and M8; head weights differ by architecture. Use explicit parameter counting rather than claiming their full end-to-end parameter totals are identical.

### 8.1 Identifiable versus nominal parameter counts

Both heads have 24 nominal representation parameters. Their identifiable counts have different guarantees.

- **Classical:** \(\tanh(Wa+b+d\odot a)=\tanh\bigl((W+\operatorname{diag}(d))a+b\bigr)\), so \(d\) duplicates the diagonal of \(W\). The map has 20 identifiable parameters.
- **Quantum:** in layer 2 each `Rot` gate is \(R_Z(\omega_{2j3})R_Y(\omega_{2j2})R_Z(\omega_{2j1})\). The final \(R_Z(\omega_{2j3})\) changes only computational-basis phases. The final CNOT ring permutes basis states, so those phases cannot affect the basis probabilities used by \(\langle Z_j\rangle\). Equivalently, \(C^\dagger Z_j C\) is diagonal and commutes with the final phase rotations. The four \(\omega_{2j3}\) angles therefore receive zero gradient, leaving at most 20 identifiable circuit parameters (further, data-dependent redundancies are not excluded).

The matching therefore holds at 24 = 24 nominal parameters and at 20 versus at most 20 identifiable ones. Report both counts. The gradient and parameter tests in §21 should check that the four final-layer \(R_Z\) gradients are zero; this is expected behaviour, not a bug. Removing the redundant parameters from either head would be a protocol amendment.

---

## 9. N1 loss — fully specified and implementation-safe

### 9.1 Eligible sets in a mini-batch

For a mini-batch \(B\):

\[
C_B=\{i\in B:c_i=1\},\quad
M_B=\{i\in B:r_i=1,\ \bar m_i\ne 0\},\quad
S_B=\{i\in C_B:r_i=1,\ \text{perturbation-approved}\}.
\]

- \(C_B\) contributes supervised classification cross-entropy.
- \(M_B\) contributes attention-mask supervision when the verified mask remains nonempty on the attention grid.
- \(S_B\) contributes a valid original/perturbed *labeled* pair for background consistency.
- A batch with zero eligible examples for a particular term contributes a **zero scalar on the correct device** for that term; never divide by zero.
- If a segmentation sample has a verified mask but no reliable four-class label, it may contribute to \(\mathcal L_{mask}\) only, subject to the leakage and data-exposure safeguards in Section 15.

### 9.2 Loss 1 — classification and consistency-branch CE

For logits \(\ell_i\), use

\[
\mathrm{CE}(\ell_i,y_i)=-\log\frac{e^{\ell_{i,y_i}}}{\sum_{k=0}^{3}e^{\ell_{i,k}}}.
\]

Define the primary supervised term as

\[
\mathcal L_{\mathrm{CE,orig}}=
\frac{1}{|C_B|}\sum_{i\in C_B}\mathrm{CE}(\ell(x_i),y_i),
\]

when \(C_B\neq\varnothing\). When protected perturbations are active, include a separate perturbed-image CE with initial weight \(\gamma=0.5\):

\[
\mathcal L_{\mathrm{CE,pert}}=
\frac{1}{|S_B|}\sum_{i\in S_B}\mathrm{CE}(\ell(\tilde x_i),y_i),
\]

\[
\boxed{\mathcal L_{\mathrm{cls}}=
\mathcal L_{\mathrm{CE,orig}}+\gamma\mathbb 1_{|S_B|>0}
\mathcal L_{\mathrm{CE,pert}}.}
\]

The perturbed CE is used **in the same way** for every consistency-enabled quantum or classical variant. Its contribution to improvement must not be confused with that of the JS/representation-consistency loss: include a **paired augmentation-CE-only control** (\(\lambda_b=0,\gamma=0.5\)). It is a required secondary control (`config.yaml` `include_augmentation_ce_only_secondary_control: true`), run outside the 72 core runs. Standard training augmentations apply equally to all model variants, whether or not background consistency is enabled.

### 9.3 Loss 2 — tumor-mask supervision

For each eligible tumor training image, resize the verified binary reference mask to \((H_b,W_b)\) using nearest-neighbor interpolation and denote it \(\bar m_i\). Train using **BCE with logits** (for numerical stability) plus soft Dice:

\[
\mathrm{BCE}_i = \frac{1}{H_bW_b}\sum_{u,v}
\mathrm{BCEWithLogits}(U_i[u,v],\bar m_i[u,v]),
\]

\[
\mathrm{DiceLoss}_i=
1-\frac{2\sum_{u,v}A_i[u,v]\bar m_i[u,v]+\epsilon}
{\sum_{u,v}A_i[u,v]+\sum_{u,v}\bar m_i[u,v]+\epsilon},
\]

\[
\boxed{\mathcal L_{\mathrm{mask}}=
\frac{1}{|M_B|}\sum_{i\in M_B}
\left[\mathrm{BCE}_i+\mathrm{DiceLoss}_i\right].}
\]

An initial \(\epsilon=10^{-6}\) is adequate for finite-valued nonempty-mask examples; test numerical stability. If a mask becomes empty after spatial downsampling, do **not** supervise an empty target: skip that sample's mask term, log it, and report the count (`config.yaml` `skip_and_log_mask_if_empty_after_downsampling: true`). An area-preserving or higher-resolution alternative would be a later protocol amendment. For partial supervision, missing masks have \(r_i=0\), never target zeros.

No-tumor images have no assumed tumor-mask target, and an attention-sparsity penalty for them is **disabled** in the primary experiment. If considered later, evaluate separately because the non-tumorous label can still include other abnormalities and because context is diagnostic.

### 9.4 Protected-region perturbation \(\tilde x\)

Given a valid original-resolution binary tumor mask \(m_i\), create a protection map \(R_i\in[0,1]^{224\times224}\) by dilating the tumor region and smoothing only its boundary. Begin with approximately **12 pixels** of protection radius at 224×224, then inspect and sensitivity-test it rather than declaring it optimal. Define

\[
\boxed{\tilde x_i=R_i\odot x_i+(1-R_i)\odot \mathcal P(x_i).}
\]

The calculation must occur on \([0,1]\) intensity tensors **before ImageNet normalization**; then apply the same normalization separately to original and perturbed inputs. \(\mathcal P\) is a **small photometric/noise perturbation**, not a spatial rearrangement that could distort lesion location. Protected tissue includes the lesion and its nearby context as far as the annotated geometry supports it. Tumor-adjacent edema, mass effect, and other contextual regions may extend further than the mask; therefore, **do not claim the perturbation preserves all medical evidence**.

Recommended initial \(\mathcal P\) families (to be confirmed by sample review): mild contrast/intensity scaling and small additive Gaussian noise, optionally a nonspatial bias field only after evaluation. Reject examples that produce clipping, implausible tissue appearance, changed scanner labels/artifacts being interpreted as anatomy, or a questionable class label. If eligibility is doubtful, exclude that image from \(S_B\), skipping both perturbed-view CE and background consistency, record why, and keep standard CE if its label is trustworthy.

All classical and quantum models must receive **identically generated \(\tilde x_i\) for a paired batch**, not independently sampled perturbations that bias the comparison. Record perturbation family, random seed, protected margin and accepted/rejected sample count.

Keep the protection map at one throughout the protected core and taper outside it. An empty mask on the attention grid excludes only mask supervision. A valid input-resolution mask can still support an approved perturbed view. Freeze perturbation strength, the taper rule, and the matched randomization scheme before reportable runs.

### 9.5 Loss 3 — prediction and representation consistency

Let \(p_i=p(x_i)\), \(\tilde p_i=p(\tilde x_i)\) and their mean \(\bar p_i=(p_i+\tilde p_i)/2\). Define Jensen–Shannon divergence

\[
D_{\mathrm{JS}}(p_i,\tilde p_i)=
\frac12 D_{\mathrm{KL}}(p_i\Vert\bar p_i)+
\frac12 D_{\mathrm{KL}}(\tilde p_i\Vert\bar p_i).
\]

Use clipped probabilities/log-softmax in implementation to avoid \(\log0\); the metric is symmetric, bounded by \(\log2\) in natural logarithms, and differentiable for softmax probabilities.

With \(d=4\) and a bounded representation \(h(x)\in[-1,1]^4\), define

\[
\boxed{\mathcal L_{\mathrm{bg}}=
\frac{1}{|S_B|}\sum_{i\in S_B}\left[
D_{\mathrm{JS}}\!\big(p_i,\tilde p_i\big)
+\eta\frac{\|h(x_i)-h(\tilde x_i)\|_2^2}{4}
\right].}
\]

For the **quantum** model \(h=h_q\) (four measured Pauli-Z expectations); for the **classical** model \(h=h_c\) (four tanh-bounded learned values). Same equation, mask-based eligibility, representations' dimension, initial \(\eta\), transform and prediction outputs. This is the critical controlled comparison. A lower consistency loss in the quantum model does not establish clinical usefulness without external classification performance.

### 9.6 Full objective and starting values

\[
\boxed{\mathcal L_{\mathrm{N1}}=
\mathcal L_{\mathrm{cls}}+
\lambda_m\mathcal L_{\mathrm{mask}}+
\lambda_b\mathcal L_{\mathrm{bg}}.}
\]

| Hyperparameter | Initial value | Validation candidates / note |
|---|---:|---|
| \(\lambda_m\) | 0.5 | 0.1, 0.5, 1.0 (`config.yaml`); mask coverage influences effective strength |
| \(\lambda_b\) | 0.2 | 0, 0.1, 0.2 (`config.yaml`) |
| \(\eta\) | 0.1 | 0, 0.1 (`config.yaml`); \(\eta=0\) is key representation ablation |
| \(\gamma\) | 0.5 | fixed across consistency variants; isolate CE effect separately |
| Spatial protection radius | ~12 px | sensitivity e.g. 8, 12, 20 px if feasible |
| Image dimensions | 224×224 | common across backbones; preserve aspect ratio |
| Dice smoothing | \(10^{-6}\) | verify no degenerate empty masks |

These are **hypothesized starting settings, not validated optima**. Tune on development-validation using a constrained search; the held-out test partition must never select these weights. Log term magnitudes: a loss with small numeric value may nevertheless have large gradients, so check both scalar contributions and gradient norms during the pilot.

### 9.7 Mask-availability and sample eligibility truth table

| Training sample | CE original | Mask BCE+Dice | Paired CE and consistency | Notes |
|---|---|---|---|---|
| Classified image with verified same-image tumor mask | Yes | Yes | Yes if perturbation approved | Ideal N1 record |
| Classified image with no verified mask | Yes | No | No | Never manufacture a mask |
| Segmentation image with valid mask + trusted class and training-group membership | Yes | Yes | Yes if approved | Include consistently in *all* model variants' class cohort |
| Segmentation image with valid mask but untrusted/missing class | No | Yes if eligible | No in the primary labeled-pair objective | Auxiliary mask-only usage needs exposure control |
| `no_tumor` classification image lacking annotation | Yes | No | No | No empty-mask assumption |
| Validation / locked test image | Metrics only | Never used for training | Never used for training | May use verified masks **only for held-out explanation assessment** |
| Quarantined / suspected leak group | No | No | No | Excluded until resolved |

---

## 10. Gradient flow and training stability

The total loss backpropagates through the 4-logit head, representation map, shared projection, attention and CNN features. Mask loss directly supervises the attention head; consistency gradients act on both original and perturbed inputs. For the quantum branch, gradients pass through differentiable expectation measurements, not through literal stochastic measurement counts during analytic simulator training.

### 10.1 Potential failure modes to detect

1. **Attention collapse:** \(A\approx0\) everywhere or \(A\approx1\) everywhere. Record average attention mass, mask loss, and attention visuals; normalized attention pooling alone can hide collapse.
2. **Feature collapse:** \(h(x)\approx\) constant for every image; record per-dimension variance across validation samples; classification loss should resist this, but test it.
3. **Excessive invariance:** model ignores useful peritumoral context; compare external macro-F1 and failures, not just lower JS divergence.
4. **Class imbalance across mask-eligible data:** mask loss may be driven mostly by one tumor type. Log eligible class/plane/source counts; optionally use a predefined balanced sampler in all variants.
5. **Poor or false image–mask links:** stop immediately; a misaligned mask can train the model to focus on the wrong location.
6. **Vanishing/exploding quantum gradients:** inspect circuit parameter gradients, vary initialization in pilot, and record failures rather than discarding bad seeds without reporting.
7. **Ill-conditioned loss weighting:** monitor \(\nabla_\phi\mathcal L_k\) and total model loss; adjust using development-validation only.
8. **CUDA/CPU mismatch:** quantum simulation may run on CPU despite CUDA CNN; monitor device transfers and actual cost.
9. **Dtype mismatch:** ensure TorchLayer expectation outputs and classical linear weights have compatible dtype.
10. **Determinism leakage:** global random seeds are insufficient alone; record data-loader worker seeds, library versions and computational nondeterminism.

### 10.2 Safe numerical practices

Use logits for cross-entropy and BCE; clamp probabilities in JS terms; add a denominator epsilon to attention pooling; avoid division by an empty eligible set; sanitize only documented corrupt records, not arbitrary large-loss examples. Save gradients and intermediate tensor-shape checks in pilot logs.

---

## 11. Final eight-variant ablation matrix

The structural encoder **remains identical** across variants of a chosen CNN backbone. Switching losses off must **not silently change** the backbone, input distribution, four-angle projection, attention implementation or batch-sampling policy.

| ID | Four-dimensional head | Mask-supervision term | Protected consistency term | Scientific role |
|---|---|---|---|---|
| **M1** | Matched classical | Off | Off | Structured classical baseline |
| **M2** | VQC | Off | Off | Standard hybrid baseline |
| **M3** | Matched classical | On | Off | Classical effect of mask guidance |
| **M4** | VQC | On | Off | Quantum mask-guided baseline |
| **M5** | Matched classical | Off | On | Classical consistency-only control |
| **M6** | VQC | Off | On | Quantum consistency-only control |
| **M7** | Matched classical | On | On | **Fully regularized classical N1 control** |
| **M8** | VQC | On | On | **Proposed TFBI-HQML** |

**Important interpretation:** M5 and M6 still need verified masks **to define lesion-protected perturbations**, despite having the mask-supervision term off. They are not mask-free methods. To isolate the value of having any mask information, run a separate global image-augmentation consistency baseline that never reads masks, without substituting that baseline into the core M5/M6 definitions.

### 11.1 Necessary contrasts

| Pair | Question answered |
|---|---|
| M8 − M7 (**primary**) | Does the VQC add value after identical mask and consistency regularization? |
| M8 − M4 | What is the joint effect of protected-view CE and the consistency penalties in the mask-guided hybrid? |
| M8 − M6 | Does mask supervision help a consistency-regularized hybrid? |
| M8 − M2 | How does full N1 compare with an unregularized hybrid? **Not** quantum-specific |
| M7 − M1 | Do mask and consistency objectives improve an otherwise classical model? |
| M4 − M3 | Quantum/classical comparison under mask supervision only |
| M6 − M5 | Quantum/classical comparison under consistency only |
| M2 − M1 | Quantum/classical comparison without regularization |

### 11.2 Minimum mechanism ablations beyond M1–M8

1. **No representation consistency:** \(\eta=0\), preserving JS + classification + mask losses.
2. **Representation consistency but no probability JS:** a controlled mechanism ablation, if compute allows.
3. **Paired augmentation CE only:** \(\gamma=0.5,\lambda_b=0\), to distinguish supervised augmentation from explicit consistency.
4. **No attention-weighted feature:** retain global-only feature and same head; isolates learned pooling contribution.
5. **Mask-scrambled or shifted-mask negative control:** carefully bounded diagnostic to test whether correct spatial supervision matters; keep out of clinical test results and do not train with incorrect masks as if valid.
6. **Background perturbation intensity and protected margin** sensitivity.
7. **Qubit count/depth** (secondary, compute-dependent): wires {2, 4, 6} and variational layers {1, 2, 4}, recording parameter counts and simulation cost.
8. **Stronger classical MLP** and optionally classical functional-surrogate control.

Any such extra control is secondary to completing paired M7 and M8 on ResNet-50.

---

## 12. Experimental scale and phased feasibility

### 12.1 Study size

Three CNN backbones × eight ablation variants × three random training seeds = **72 core training runs** (not counting debugging, development tuning, global-pooling references, ablations or external evaluation). The number 72 is a planned experiment count, **not** a completed-run count. Running every full hybrid fine-tuning experiment may be prohibitively slow on free Colab; feasibility must be measured rather than assumed.

### 12.2 Phased implementation and stop/go gates

These Gates 0–7 are the implementation milestones of this document. The project-level quality gates are G0–G9 in `master.md` §12 (for example, Gate 0 here corresponds to master G1–G3, Gate 4 to master G0 and G5, and Gate 5 to master G6).

**Gate 0 — Data integrity:** Audit completed; final dataset manifest hashed; no confirmed image identity group crosses partitions; mask image pairing verified; source/patient limitations stated. Do **not** start reportable model training before Gate 0.

**Gate 1 — Torch/CNN baseline:** One ResNet-50 global-average reference trains and reproduces basic forward/backprop and confusion-matrix evaluation on a small development subset. Inspect overfitting on a small training batch as a pipeline sanity check; this is *not* a reported performance claim.

**Gate 2 — Attention supervision:** Classical M3 trains with verified masks; image/mask transforms align; attention is neither constant zero nor constant one; no mask is needed for ordinary inference.

**Gate 3 — Protected perturbations:** Visual and quantitative review confirms that transforms preserve lesion and a sufficiently conservative region; eligibility and rejection counts recorded. Quantum and classical models receive the same perturbation IDs.

**Gate 4 — Quantum head:** QNode returns shape `B×4`, gradients are finite/nonzero for representative batches, checkpoint round-trip works, and runtime is measured. Compare M1 and M2 on a pilot, not as final statistical evidence.

**Gate 5 — Primary contrast:** Train M7/M8 on ResNet-50 under the same locked data protocol, tune using development only, and complete three predeclared seeds. Freeze checkpoints for one-time locked test evaluation.

**Gate 6 — Replication:** Complete the eight variants × three backbones × three seeds if feasible; add circuit/robustness/calibration ablations and truly source-independent evaluation only after provenance checks.

**Gate 7 — Reporting:** Export all results to Document 05; draft the final IEEE manuscript only from reproducible experiment tables.

If compute resources are insufficient, report a scientifically narrower study (e.g., primary ResNet-50 + one replication backbone) **rather than inventing unrun results** or presenting a partial 72-run plan as completed.

---

## 13. Initial optimization and model-selection specification

| Item | Proposed setting | Status and constraints |
|---|---|---|
| Optimizer | AdamW | Initial default; state exact library version |
| Head/attention/bottleneck LR | \(10^{-3}\) | Validation-adjustable |
| Unfrozen CNN LR | \(10^{-5}\) | Same unfreeze policy in matched pairs |
| Weight decay | \(10^{-4}\) | Record param groups and exceptions |
| Maximum epochs | 50 per run, including the warm-up | Avoid changing budget per head without documentation |
| Frozen-CNN warm-up (Stage A) | First 5 epochs of every run | Same in matched pairs (§4.3) |
| Learning-rate scheduler | ReduceLROnPlateau | Same in matched pairs |
| Early-stopping patience | 7 epochs | Monitor development **macro-F1** |
| Effective batch size | 16 = microbatch 4 × gradient accumulation 4 | Report both |
| Split seed | 20261105 | Split generation and bootstrap seed |
| Software | Python 3.11/3.12; torch 2.10.0, torchvision 0.25.0, pennylane 0.45.1 | Pinned in `requirements.txt` |
| Train seeds | 17, 29, 53 | Predeclare all three and report them |
| Input resolution | 224×224 | Same original/perturbed image geometry |
| Main VQC | Four qubits, two entangling layers | 24 trainable circuit rotations |
| Quantum inference during training | Analytic expectation, `shots=None` | Finite-shot evaluation is secondary |
| Model selection | Best development macro-F1, predefined tie-breaking | Never test-set tuning |
| Main comparison | ResNet50 M8−M7 | 95% group-aware paired CI on locked test |

**Suggested LR search** (development only): \(\{3\times10^{-4},10^{-3}\}\) for head parameters and \(\{10^{-5},3\times10^{-5}\}\) for CNN fine-tuning, with the same number of candidate evaluations for matched head families. Use the identical validation protocol for all candidates and log every run, not only the winner.

Use class weighting only if justified by actual audited class counts. If weighting is used, specify computation from **training** labels and apply the same weights to all variants. Do not apply class weights derived from test prevalence.

### 13.1 Early-stopping and best-checkpoint rules

- Calculate macro-F1 on **development-validation**, not on a moving or augmented training sample.
- Keep the earlier checkpoint on equal validation macro-F1, as in the strict-improvement rule in Document 05. Verify that the recovered trainer applies the declared rule.
- Record epoch, validation metric, checkpoint SHA-256 and random seed.
- For models with partial supervision, mask-annotation availability cannot determine the test set; the classifier is evaluated on **all eligible locked classification-test images**.
- If a training run fails, log its failure and correction transparently. Do not silently drop low-performing seeds.

---

## 14. Pseudocode: data flow, loss and training

### 14.1 Forward pass

```python
# PSEUDOCODE: specifies tensor semantics, not a tested drop-in source module.
def forward_model(x, backbone, attention, projector, rep_head, out_head):
    # x: [B, 3, 224, 224]
    F = backbone.forward_features(x)       # [B, C, H, W]
    logits_attn = attention(F)             # [B, 1, H, W]
    A = sigmoid(logits_attn)
    global_pool = F.mean(dim=(-2, -1))     # [B, C]
    weighted = (F * A).sum((-2, -1)) / (A.sum((-2, -1)) + 1e-6)
    mass = A.mean(dim=(-2, -1))            # [B, 1]
    z = cat([global_pool, weighted, mass], dim=1)  # [B, 2*C+1]
    angles = pi * tanh(projector(z))       # [B, 4]; no LayerNorm in protocol v1.0
    h = rep_head(angles)                   # [B, 4] classical or quantum
    logits = out_head(h)                   # [B, 4]
    return logits, logits_attn, A, h
```

**Implementation note:** `backbone.forward_features` is a conceptual adapter, not necessarily a native TorchVision method. Create tested wrappers for EfficientNet-B0, ResNet-50 and MobileNetV2 that stop before their average-pooling/classifier blocks.

### 14.2 Training step with eligibility masks

```python
# PSEUDOCODE, not claimed tested executable code.
def training_step(batch, model, *, use_mask_loss, use_perturbed_views,
                  lamb_mask, lamb_bg, eta, gamma):
    x, labels = batch.images, batch.labels
    valid_cls = batch.class_label_is_verified
    valid_mask = batch.tumor_mask_is_verified
    # mask/perturbed sample identity must already be approved by audit
    valid_pair = valid_cls & valid_mask & batch.perturbation_is_approved

    logits, mask_logits, A, h = model(x)
    ce_orig = safe_mean_ce(logits[valid_cls], labels[valid_cls])
    loss_mask = zero_on_device(x.device)
    if use_mask_loss and any(valid_mask):
        target = resize_verified_masks(batch.masks[valid_mask], mask_logits.shape[-2:])
        nonempty = target.flatten(1).any(dim=1)
        if any(nonempty):
            eligible_logits = mask_logits[valid_mask][nonempty]
            loss_mask = bce_with_logits(eligible_logits, target[nonempty])
            loss_mask += soft_dice_loss(sigmoid(eligible_logits), target[nonempty])
        log_vanished_masks((~nonempty).sum())

    loss_pair_ce = zero_on_device(x.device)
    loss_consistency = zero_on_device(x.device)
    if use_perturbed_views and any(valid_pair):
        x_tilde = create_approved_protected_perturbations(batch, valid_pair)
        logits_tilde, _, _, h_tilde = model(x_tilde)
        logits_orig = logits[valid_pair]
        h_orig = h[valid_pair]
        loss_pair_ce = safe_mean_ce(logits_tilde, labels[valid_pair])
        if lamb_bg > 0:
            loss_consistency = mean_js_divergence(logits_orig, logits_tilde)
            loss_consistency += eta * ((h_orig - h_tilde) ** 2).mean()

    loss_cls = ce_orig + gamma * loss_pair_ce
    return loss_cls + lamb_mask * loss_mask + lamb_bg * loss_consistency
```

For M1–M4 set `use_perturbed_views=False` to skip the paired forward pass. The branch flag is separate from \(\gamma=0\) and \(\lambda_b=0\); the augmentation-CE-only control enables the branch with \(\lambda_b=0,\gamma=0.5\). A full implementation must add the relevant guards for zero eligible samples, correct indexing of masks and class IDs, and deterministic perturbation IDs. If eligible mask samples are missing for an entire cohort, **do not label its training as a test of the mask-guided N1 objective**.

### 14.3 End-to-end training algorithm

```text
Input: approved training manifest, development-validation manifest,
       architecture b ∈ {EfficientNet-B0, ResNet-50, MobileNetV2},
       head t ∈ {classical, VQC}, loss variant M1..M8, seed.

0. Validate manifests, partitions, file checksums, masks and exclusions.
1. Initialize pretrained backbone and shared attention/projection blocks.
2. Construct classical matched head OR defined four-qubit VQC.
3. Initialize optimizer, stage, schedules, seed, logger and checkpoint path.
4. For each epoch:
   a. Draw classification and verified mask-eligible training samples
      using predeclared balancing/auxiliary-sampling policy.
   b. Apply identical joint geometric transforms to paired image and mask.
   c. Forward original MRI through CNN → attention → projection → head.
   d. Compute classification and eligible mask loss.
   e. If protected views are enabled, create them for eligible labeled
      examples with verified masks and approved perturbations.
   f. Compute paired CE. Add JS and feature penalties if enabled.
   g. Accumulate gradients as specified in Document 05 and step the
      optimizer at each window boundary, including the final window.
   h. Evaluate held-out development-validation macro-F1, calibration traces,
      loss stability, and attention checks; do not use locked test labels.
   i. Save best validation checkpoint and stop by predefined patience.
5. Persist model, config, random state, split SHA-256 and full logs.
6. Repeat predetermined seeds; report all, including failures.
7. After model selection and all tuning, run locked test once per final
   predetermined model/seed configuration; export per-image probabilities.
```

---

## 15. Avoiding unfair auxiliary-mask data exposure

This issue requires special emphasis because BRISC's segmentation task is separately organized.

### 15.1 Best case: verified links exist

If a tumor classification image links to the **same actual image** in the segmentation task and a correct mask, use a single sample record with a verified mask. A cross-task duplicate must be assigned the same group/split and must **not** be counted as two independent classification observations. This is the preferred clean design.

### 15.2 Alternative: segmentation examples are distinct images

If segmentation images have trustworthy tumor-class labels and belong to audited **training** groups, they may be added to the classification training cohort. **Every M1–M8 variant** must then receive the same additional labeled training images, whether its mask loss is enabled or not, to prevent a data-volume confound. If the segmentation examples have only masks and no trustworthy class labels, a partial-label auxiliary mask-only stream is possible but must be:

- available to all methods for which a separate mask objective is claimed;
- tracked by group and source; and
- accompanied by an explicit limitation that models with mask supervision received an additional form of supervision that other models did not (which is the phenomenon being studied).

Run a subset analysis restricted to **shared image cohorts** if auxiliary data composition threatens comparability. Do not claim all models saw the same image information unless the sampling manifests prove it.

Both auxiliary segmentation designs require a prospective cohort amendment, separate loader and manifest validation, and recorded checks for cross-task leakage and unequal data exposure. The current approved classification manifest has no unlabeled target state. Do not encode an unknown class as `no_tumor`.

### 15.3 Failure and fallback

If verified image/mask pairs with reliable labels are insufficient to train the specified N1 model, **do not invent links or fake masks**. First attempt author metadata/manifest provenance recovery. If unsuccessful, redesign the training cohort using the segmentation-task images with valid class labels, or narrow the paper to classical/quantum classification without mask-supervised N1 and document the changed hypothesis. A protocol amendment is mandatory; one cannot silently keep the original novelty claim.

---

## 16. Evaluation metrics — formal definitions and outputs

### 16.1 Multiclass confusion matrix

For four classes, define

\[
C_{ij}=\#\{n:\ y_n=i,\ \hat y_n=j\},\quad i,j\in\{0,1,2,3\}.
\]

**Rows are true labels; columns are predicted labels.** Save raw counts and row-normalized percentages. For class \(k\), one-vs-rest \(TP_k=C_{kk}\), \(FN_k=\sum_jC_{kj}-C_{kk}\), \(FP_k=\sum_iC_{ik}-C_{kk}\), and \(TN_k=N-TP_k-FN_k-FP_k\).

### 16.2 Primary and secondary classification measures

\[
\mathrm{Accuracy}=\frac{\sum_{k=0}^{3} C_{kk}}{N},\qquad
P_k=\frac{TP_k}{TP_k+FP_k},\qquad
R_k=\frac{TP_k}{TP_k+FN_k}.
\]

\[
F1_k=\frac{2P_kR_k}{P_k+R_k},\quad
\boxed{\mathrm{MacroF1}=\frac14\sum_{k=0}^{3}F1_k}.
\]

Report macro precision \(\frac14\sum_kP_k\), macro recall \(\frac14\sum_kR_k\), class-wise results and per-class specificity \(TN_k/(TN_k+FP_k)\). Predefine zero-denominator behavior (e.g., `zero_division=0`) and report absent classes rather than hiding undefined metrics. Balanced accuracy is equivalent to macro recall under standard one-vs-rest multiclass definitions.

**Primary outcome:** group-aware locked internal-test macro-F1 difference \(\Delta=\mathrm{MacroF1}_{M8}-\mathrm{MacroF1}_{M7}\) for **ResNet-50**, not the best score across all configurations.

### 16.3 Discrimination and calibration

- **Macro one-vs-rest AUROC** for four labels using stored class probabilities; record how ties or missing classes are handled.
- **Multiclass Brier score:** \(\frac1N\sum_i\sum_{k=0}^3(p_{ik}-\mathbb1[y_i=k])^2\). The project reports this raw (unnormalized) sum, whose range is \([0,2]\) for four classes (`build_results.py`, `METRICS_DICTIONARY.md`).
- **Expected calibration error (ECE):** bin confidence into a predefined number of bins (initially 15 equal-width); average the absolute accuracy-confidence gap weighted by bin occupancy. ECE is a diagnostic estimate with known limitations, not a clinical-certification score.
- **Reliability diagrams:** confidence versus observed accuracy, and class-specific calibration where counts permit.
- If temperature scaling is used, fit its single temperature on **development-validation** only; apply unchanged to internal/external testing.

### 16.4 Selective classification / abstention

Define a confidence \(c_i=\max_k p_{ik}\) and validation-chosen threshold \(\tau\). The model outputs a class label only when \(c_i\ge\tau\); otherwise it outputs an **uncertain prediction** flag. Coverage is the fraction of accepted cases. Selective risk is the misclassification rate among accepted cases. Plot risk vs coverage using predeclared thresholds. We must avoid selecting \(\tau\) to optimize locked test error.

### 16.5 Tumor-region attention evaluation

When held-out correctly aligned masks exist, evaluate mask/attention alignment with a predefined thresholding or ranking procedure, e.g., attention-map AUROC, Dice/IoU of thresholded attention, and pixel coverage relative to the mask. A model may highlight the right area without the highlighted area causing the prediction; include an occlusion/deletion sensitivity assessment and show failure cases. If **no verified held-out masks** exist, do **not** invent explanation-ground-truth results.

### 16.6 Robustness and external generalization

Keep clean locked-test ResNet-50 M8 versus M7 macro-F1 as the primary contrast. The secondary robustness analysis compares M8 with its matched augmentation-only control from [the minimum first study](master.md#82-critical-comparisons).

On development data, review candidate **mask-free photometric stressors** at 224 × 224 before ImageNet normalization. Start with contrast factors 0.95 and 1.05 about the mean of the unpadded image, and separate additive Gaussian noise levels with standard deviations 0.005 and 0.01 on the [0,1] intensity scale. Keep geometry and padding fixed. Apply the same grayscale noise field to each repeated RGB channel. Clip to [0,1] and record clipping rates. Treat these levels as candidates until review. If no setting passes, report that robustness could not be evaluated under the proposed protocol.

Inspect original and perturbed development images side by side. Use verified development mask overlays where available to check that the lesion remains visible and its geometry is unchanged. Review contrast, lesion boundaries, surrounding context, and artifacts. Reject a candidate setting if review finds compromised lesion visibility or questionable label preservation. Freeze the accepted stressors, levels, review criteria, and deterministic seed derived from sample ID and stress setting before test access. Use the same transformed test inputs for every arm, with no test masks passed to the model or used to construct the stressors.

For each prespecified setting and seed, evaluate clean and stressed predictions on the same locked test IDs. Define the macro-F1 drop as \(F_{1,\mathrm{clean}}-F_{1,\mathrm{stress}}\). Report both scores, the drop in each arm, and \(\mathrm{drop}_{\mathrm{control}}-\mathrm{drop}_{\mathrm{M8}}\). Positive values favor M8 on robustness. For each seed and setting, resample the same audited leakage groups across both arms and both input conditions to obtain a paired 95% percentile interval, using the bootstrap settings in §17.1. Report all frozen settings and disclose when intervals are descriptive. The current collector’s clean M7/M8 comparison is separate from this analysis.

Report per-plane and per-source results where metadata supports them. External BDNeuro-MRI evaluation remains conditional on provenance and overlap checks.

### 16.7 Compute and quantum resource reporting

Record trainable model parameters, fixed/pretrained total parameters, training wall-clock time, CPU/GPU type, peak memory, per-image and batch inference latency, simulator backend and precision, number of qubits, gate counts/depth, number of circuit evaluations, gradient method, and shot settings. Time the entire pipeline and the classifier head separately. Avoid extrapolating state-vector simulator timings to hypothetical quantum hardware advantages.

---

## 17. Statistical analysis and primary inference

### 17.1 Pre-specified primary comparison

Compare **M8 versus M7 on ResNet-50** under the same locked test examples and audited group assignments. Compute \(\Delta\) on the 0–1 macro-F1 scale and multiply the estimate and interval endpoints by 100 if reporting percentage points. Report each seed’s 95% confidence interval using a **paired cluster bootstrap over verified patient/identity groups**, where recoverable. For each bootstrap replicate, draw groups with replacement, include their full corresponding images, and recompute the difference on the paired predictions. Predeclared settings: 2,000 replicates (`config.yaml`; pass `--iterations 2000` to `build_results.py compare`, whose default is 1000), percentile interval, seed 20261105.

If only near-duplicate groups are known, bootstrap these **as identity clusters** but disclose possible unrecognized same-patient correlation. Do not state that clustering proves patient independence. Compute the paired difference separately for each seed (17, 29, 53), report all three with their intervals, and use their mean as the point estimate (project-wide rule, `master.md` §8.3). Report seed variability separately from test-sampling uncertainty. The results collector produces an interval per seed only. Do not choose a single test-optimal seed.

### 17.2 Multiple comparisons

The ResNet-50 M8−M7 contrast is primary. Other backbone contrasts, ablations, qubit scans and source/plane subgroup analyses are secondary; treat exploratory comparisons as exploratory or apply a declared correction (such as Holm) for families of confirmatory tests. An observed tiny point estimate alone is not sufficient evidence of practical importance.

### 17.3 What constitutes support?

- Evidence of quantum-specific benefit requires M8 to **meaningfully** outperform M7 under the same audited data and supervision, with uncertainty and computational cost disclosed.
- Evidence for the **training method** without quantum benefit is possible if M7/M8 improve against less regularized counterparts but M8 ≈ M7.
- Evidence of robustness must include maintained performance on challenging inputs; lower JS or higher mask overlap alone does not prove improvement.
- Strong source dependence or negative external results are central findings, not reasons to omit the external results.
- A negative conclusion should identify which controls ruled out simpler explanations, rather than reframe a null result as quantum advantage.

---

## 18. Pre-registered failure conditions and protocol amendments

| Risk | Detection | Required response |
|---|---|---|
| Classification–segmentation task mismatch | No verified image/mask linkage | Use justified auxiliary training protocol or revise N1 scope; no fake links |
| Same-patient or duplicate leakage | Identity edges across partitions | Rebuild split before reportable training; re-run affected experiments |
| Source-confounded classes | Large source/class correlations | Report stratified results, source-controlled experiments and limitations |
| Mask eligibility dominated by one class | Coverage counts by class/plane | Validation-balanced auxiliary sampling, report actual eligibility |
| Perturbations change disease-relevant cues | Reviewers reject sample montages | Reduce intensity/enlarge protected margin or omit term |
| Quantum gradients unstable | Pilot gradients near zero/NaN | Adjust initialization or optimizer using development only; report failures |
| Colab cannot finish 72 runs | Measured runtime exceeds resources | Narrow registered study, retain M7/M8 comparison, disclose |
| VQC equals/worse than matched classical | Primary contrast non-positive | Report negative quantum finding, do not invent novelty benefit |
| External-source overlap unresolved | Audit inconclusive | Describe external data as an additional benchmark, not independent validation |
| Clinical sources inadequate for individualized drug choice | Missing grade/biomarkers/history | Present educational information and abstention, not prescriptions |

Every amendment should record date, old/new specification, justification, dataset version, approval and whether the locked test had already been examined. Changes following test exposure should be labeled **post hoc**.

---

## 19. Supporting clinical information interface (separate from model training)

Our project includes educational information retrieval (working name EGTTIS, Evidence-Grounded Tumor Treatment Information System; knowledge-record schema in Document 01 §15.3), but this is **not part of N1's training loss and not a medicine recommendation model**.

### 19.1 Deterministic output contract

Input: predicted class, calibrated confidence, abstention flag, applicable source version, optional user-supplied *nonclinical* interface context. Output: (1) predicted class or explicit uncertainty; (2) general tumor-type description; (3) evidence-linked management categories; (4) missing data needed for clinical decision-making; (5) source URLs, update dates and caveats; and (6) advice that a qualified clinician must evaluate clinical decisions.

### 19.2 Information provenance

- Glioma: EANO diffuse glioma guidelines [7]; explain that pathological and molecular findings determine many treatments.
- Meningioma: EANO meningioma guidelines [8]; explain observation, surgery and radiation as context-dependent management categories.
- Pituitary: Pituitary Society incidentaloma consensus [12] as a starting source, plus subtype-specific endocrine/neurosurgical guidance with source validation and publication/version dates at implementation; hormonal and visual evaluation can matter. The consensus covers incidental sellar lesions, not every pituitary tumor.
- Non-tumorous: image-model negative label is **not** a medical clearance statement.

If a general guideline names a drug, the module may include it as **background information with a verifiable context**, never as a patient-specific treatment, dose, or instruction. Source-stale or unsupported entries must be suppressed; test whether the module appropriately says that the MRI label is insufficient to recommend treatment.

### 19.3 Interface and information-module assessment

Create a fixed author-reviewed case bank (initial target: 80 varied scenarios, including uncertain predictions, requests for medicine names, missing pathology, conflicting evidence and no-tumor outputs). Predefine citation correctness, unsupported-claim count, missing-information disclosure, confidence handling and clinician reviewer scoring if a qualified reviewer is available. This is an evaluation **plan**; no result or validation claim has been achieved.

---

## 20. Implementation module interfaces and repository layout

The repository layout is the canonical tree in `master.md` §10.2: `config.yaml` (all protocol values), `requirements.txt` plus a saved `pip freeze` per run, `data/splits/brisc_grouped_v1.csv`, `src/tfbi_hqml/`, `tests/`, `experiments/runs/<run_id>/` and `results/`. Component 05 packages the logical components below into `src/tfbi_hqml/{settings,data,models,losses,metrics,train,evaluate,clinical_info}.py` (root `README.md`); that package is not present in this workspace (`master.md` §4.3).

### 20.1 Recommended module contract (logical components)

| Component | Input | Output | Must pass test |
|---|---|---|---|
| `AuditedMRIDataset` | frozen split CSV, image IDs | image, label flag, mask flag, group/source | No cross-partition group overlap |
| `backbones.py` | \(B\times3\times224\times224\) | \(B\times C\times7\times7\) | Shape and gradients in stage B |
| `attention.py` | \(B\times C\times H\times W\) | spatial logits and probability | Finite outputs, mask resize alignment |
| `bottleneck.py` | pooled features \(B\times(2C+1)\) | \(B\times4\) angles | Bounded \([-\pi,\pi]\) |
| `classical_head.py` | \(B\times4\) angles | \(B\times4\) bounded representation | Exactly 24 core trainable parameters |
| `quantum_head.py` | \(B\times4\) angles | \(B\times4\) expectations | Correct unitary/measurement gradient |
| `tfbi_classifier.py` | MRI tensor | logits, mask logits, representation | No inference-time mask input |
| `losses.py` | outputs + eligible references | differentiable scalar loss | Empty eligible sets handled safely |
| `perturbations.py` | original, verified mask, seed | protected perturbed original | Lesion unchanged within protected region |
| `evaluation` | held-out image IDs/probabilities | metrics, CIs and plots | Fixed label mapping, no test tuning |
| `clinical_information` | prediction + policy context | referenced educational information | No unsupported personalized prescription |

---

## 21. Unit tests and integration tests required before full training

1. **Shape test:** each backbone produces a last spatial map and outputs four logits for batch sizes 1, 2 and the selected microbatch.
2. **Gradient test:** classifier head, projection, attention head and selected backbone parameters receive finite gradients when enabled.
3. **Quantum expectation bounds:** each component of \(h_q\) lies in \([-1,1]\) within tolerance and expected batch output shape is \(B\times4\).
4. **Parameter and gradient checks:** verify 24 nominal representation parameters per head. Check that the four final-layer VQC phase gradients are zero to numerical tolerance and that a nondegenerate input/loss gives finite, nonzero gradients for some active rotations.
5. **Checkpoint round-trip:** saving/loading a state dictionary reproduces deterministic inference logits up to documented floating-point tolerance.
6. **Mask geometry:** image/mask joint rotation/resize preserves correspondence on a synthetic marked lesion and several audited real examples.
7. **Missing-mask guard:** setting `mask_available=False` gives zero mask/background loss contribution without fabricating a zero target.
8. **Mask downsampling:** a valid mask that becomes empty on the feature grid is skipped for the mask loss and counted in the run log; it is never supervised as an empty target.
9. **Protected perturbation:** mask-protected pixels differ from original by at most numeric tolerance prior to normalization; changed pixels lie outside the protection region.
10. **Loss finite values:** zero-eligible, single-sample and mixed-eligibility batches never cause NaNs or divide-by-zero.
11. **No test-time masks:** inference API receives only the MRI and optional model settings, no segmentation label input.
12. **Partition invariants:** duplicate identity, verified patient and image/mask cross-task correspondence never cross train/val/test.
13. **Metric sanity:** confusion matrix on a known synthetic example matches manually computed macro-F1, macro recall, precision and accuracy.
14. **Gradient/optimization overfit test:** a small training subset can be fit without validation/test exposure; flags pipeline defects, not publication results.
15. **Perturbation identity:** paired models receive identical image IDs and deterministic transform seeds.
16. **No source display leakage:** annotation text/path-derived labels are not passed as image features; no target leakage from filenames or data loaders.
17. **Manifest checksum:** all main runs log the hash of `data/splits/brisc_grouped_v1.csv` (matching its `.sha256` file) and the data-release checksum.
18. **Clinical-information rule tests:** uncertain prediction or incomplete clinical information triggers limited, sourced information—not treatment selection.

---

## 22. Reproducibility and experiment logging

Every run must save a structured record with at least:

```yaml
run_id: PENDING
project: TFBI-HQML
protocol_version: '04-v1.0'
dataset_release: BRISC_2025_to_be_verified
split_manifest_sha256: PENDING
backbone: resnet50
head: classical_or_vqc
ablation_id: M1_to_M8
random_seed: 17
pretrained_weight_enum: PENDING
input_resolution: [224, 224]
mask_loss_weight: 0.5
background_loss_weight: 0.2
representation_loss_weight: 0.1
perturbed_ce_weight: 0.5
quantum_qubits: 4
quantum_layers: 2
quantum_shots: null
optimizer: AdamW
batch_effective: 16
microbatch: 4
gradient_accumulation_steps: 4
warmup_frozen_epochs: 5
scheduler: ReduceLROnPlateau
weight_decay: 0.0001
split_seed: 20261105
learning_rate_head: 0.001
learning_rate_backbone: 0.00001
best_dev_macro_f1: PENDING
locked_test_macro_f1: PENDING
cuda_device: PENDING
package_versions: PENDING
code_commit: PENDING
run_failure_or_exclusion_reason: null
```

Use a run-index CSV/SQLite table if desired, but preserve each run's YAML/JSON configuration and logs. Record **which stage** generated the metric. Export test per-image class probabilities with opaque sample IDs and group identifiers; do not publicly redistribute raw medical images or identifiable information without permission.

---

## 23. Figures required for the eventual IEEE manuscript

| Figure | Necessary contents | Status |
|---|---|---|
| Fig. 1 — End-to-end architecture | Dataset image → CNN → attention/global feature pooling → projection → matched classical/VQC heads → predictions | Planned |
| Fig. 2 — Four-qubit circuit | RY angle encoding, two specified rotation/CNOT blocks, four Z-expectations, trainable parameters | Planned |
| Fig. 3 — Lesion-protected perturbation | Original MRI, correctly paired mask, protection region, photometric perturbation outside protection | Await actual verified samples |
| Fig. 4 — Data audit and group splits | Original source records, masks, exclusions, dedup groups, final split counts | Await actual audit |
| Fig. 5 — Performance | Macro-F1, accuracy, per-class precision/recall, paired CIs across variants | Await training |
| Fig. 6 — Confusion matrices | Locked test M7 versus M8, same class ordering and IDs | Await training |
| Fig. 7 — Reliability | Calibration/reliability diagram and risk–coverage curves | Await prediction files |
| Fig. 8 — Mask localization | Attention map, expert mask, overlay, quantified alignment and failures | Await verified held-out mask links |
| Fig. 9 — Compute | Training and inference cost, simulation settings, parameter totals | Await training |
| Fig. 10 — Clinical information | Mock example from frozen source inventory, with educational disclaimer | Design-only until rule audit |

A conference page limit may force figures into supplementary material. The full reproducibility archive should nonetheless retain all underlying tables and source data identifiers.

---

## 24. Results and reporting templates — **DO NOT FILL WITH ESTIMATES**

### 24.1 Primary result placeholder

| Backbone | M7 classical macro-F1 | M8 quantum macro-F1 | Δ=M8−M7 | 95% CI | Test split hash |
|---|---|---|---|---|---|
| ResNet-50 (**primary**) | PENDING | PENDING | PENDING | PENDING | PENDING |
| EfficientNet-B0 | PENDING | PENDING | PENDING | PENDING | PENDING |
| MobileNetV2 | PENDING | PENDING | PENDING | PENDING | PENDING |

### 24.2 Eight-variant results placeholder

Each cell is mean ± SD over seeds 17, 29, 53 for that backbone.

| Variant | EfficientNet-B0 macro-F1 (mean ± SD) | ResNet-50 macro-F1 (mean ± SD) | MobileNetV2 macro-F1 (mean ± SD) |
|---|---|---|---|
| M1 | PENDING | PENDING | PENDING |
| M2 | PENDING | PENDING | PENDING |
| M3 | PENDING | PENDING | PENDING |
| M4 | PENDING | PENDING | PENDING |
| M5 | PENDING | PENDING | PENDING |
| M6 | PENDING | PENDING | PENDING |
| M7 | PENDING | PENDING | PENDING |
| M8 | PENDING | PENDING | PENDING |

### 24.3 Reporting transparency checklist

- [ ] No invented accuracies, confidence intervals or timing results.
- [ ] Every reported model tied to a frozen split manifest and software snapshot.
- [ ] Patient identity limitations and source overlap reported.
- [ ] All three training seeds included or explicitly accounted for.
- [ ] M8 compared directly to M7; no substituting weak baseline M1 for the main quantum claim.
- [ ] Additional perturbation-CE and \(\eta=0\) controls clearly labeled.
- [ ] All model variants report macro-F1, accuracy, macro precision/recall and confusion matrices.
- [ ] Calibration, abstention and source shift not overinterpreted as clinical validation.
- [ ] Clinical module evaluated independently and described as educational retrieval.

---

## 25. Research gap, defensible novelty and falsifiable claims

### 25.1 What is already known

Deep CNNs for four-class brain tumor MRI classification, CNN–VQC hybrid architectures, dataset-leakage audits, tumor-region/segmentation guidance, augmentation consistency, and calibration are each established research themes. A recent 2026 leakage-aware benchmark found no consistent benefit from VQC heads compared with appropriately controlled classical alternatives and highlighted severe leakage in a related Kaggle collection [2]. We must not present using a VQC plus three CNNs as a first-of-its-kind achievement.

### 25.2 The proposed, narrow N1 scientific contribution

> **Candidate methodological contribution (not yet demonstrated):** A single training objective combining **verified mask-supervised spatial attention**, **lesion-protected image perturbation consistency**, and **matched bounded four-dimensional representation consistency**, evaluated *symmetrically* with a four-qubit VQC and an explicitly parameter-matched classical alternative across three CNN backbones under audited dataset groups.

The possible originality lies in the **precise loss construction, controlled representation-level head comparison and observed evidence**, not in inventing attention, Dice, RY encoding or JS divergence independently. A complete research-gap claim requires a systematic search and component-by-component comparison against the closest segmentation/domain-robustness/quantum-regularization papers in Document 02.

### 25.3 Claims to test—not assert

- **H1 (method):** full tumor-focused background-consistency training improves held-out tumor-class macro-F1 or robustness compared with corresponding unregularized methods.
- **H2 (quantum incremental effect, primary):** ResNet50 M8 differs in locked-test macro-F1 from fully regularized M7; benefit is *not presumed*.
- **H3 (invariance mechanism):** representation and probability drift under approved nuisance perturbations decrease without a meaningful loss in independent classification performance.
- **H4 (attention):** supervised attention better aligns with verified held-out tumor masks; alignment is not automatically evidence of model causality.
- **H5 (clinical information):** source-constrained educational retrieval avoids unsupported patient-specific prescribing in a predeclared reference audit; clinical safety/validity remains unproven.

A negative quantum result does **not** invalidate the scientific merit of an appropriately controlled study. It does, however, invalidate a claimed *quantum performance advantage*.

---

## 26. Threats to validity and how reviewers are likely to challenge the methods

| Reviewer concern | Our response / experiment |
|---|---|
| Masks are a separate BRISC task; how linked to class images? | Preserve manifest link evidence and cross-task identity audit; no assumed one-to-one match |
| Did the model see the same patient in training/test? | Recover source patient IDs when possible; report remaining unknowns; never claim full patient independence from hashes alone |
| Did M7 and M8 receive identical training supervision? | Identical split/eligible mask and perturbation sample lists, optimizer budget and feature dimension |
| Is the quantum head merely weaker than a simple classical map? | 24-parameter matched head plus stronger MLP; report all |
| Is the gain from extra augmented-image CE rather than consistency? | Augmentation-CE-only control (\(\lambda_b=0,\gamma=0.5\)), plus \(\eta=0\) representation ablation |
| Do perturbations preserve lesion biology and meaningful context? | Protected-region review, sensitivity analyses, and honest limitation that mask boundary is incomplete |
| Does attention actually explain decisions? | Ground-truth mask alignment plus deletion/occlusion; avoid causal claims based solely on heatmaps |
| Are predictions patient-level? | Explicitly image-level; no aggregation into patient claims without patient IDs and protocol |
| Are external data really independent? | Source-provenance and cross-collection duplicate audit before using external-validation terminology |
| Why call the method quantum if only simulated? | Explicit VQC gates and measured expectations, labeled simulator-based QML; no hardware speedup claims |
| Were hyperparameters tuned against test data? | Split checksum, log of validation searches and frozen test invocation |
| Can an MRI class label determine medicine? | No; separate evidence-grounded educational module with limitations and source audit |
| How reproducible are results? | Locked versions, configs, seeds, per-image predictions, split IDs, full logs, code revision |

Follow the **CLAIM 2024 Update** [5] when reporting study design, data curation, labels, preprocessing, split granularity, statistical uncertainty, and intended use. If code cannot be publicly released, state that limitation.

---

## 27. Exact handoff to Document 05 and implementation

### Before the first reportable training run

- [ ] Obtain and inspect the actual BRISC release, manifest and checksums.
- [ ] Audit classification-to-segmentation task image relationships; verify mask geometry.
- [ ] Complete image/patient grouping, exclusions, group-disjoint split and file SHA-256.
- [ ] Record all mask-eligible counts by class/plane/source and the verified auxiliary cohort.
- [ ] Freeze `data/splits/brisc_grouped_v1.csv` (+ `.sha256`, `.summary.json`) and annotate unknown patient-independence limitations.
- [ ] Test preprocessing, input shape, class IDs, transforms and mask augmentation.
- [ ] Freeze architecture/model-choice and primary contrast in this specification.

### During implementation

- [ ] Run ResNet50 classical global-pooling sanity baseline.
- [ ] Implement attention and 4-angle bottleneck, including 24-parameter classical head.
- [ ] Implement and test four-qubit PennyLane `TorchLayer` with a confirmed circuit diagram.
- [ ] Verify masked/partial-label loss eligibility and background perturbation consistency.
- [ ] Train the ResNet50 M1/M2/M7/M8 pilot, record resource costs and bugs.
- [ ] Train primary M7/M8 across predeclared seeds, then broaden to all eight variants.
- [ ] Apply no-mask test-time model API and one-time locked test evaluation.
- [ ] Export prediction files, model checkpoints, logs, confusion matrices and intervals.

### After implementation

Document 05 will replace all `PENDING` experiment placeholders with measured outputs, detail exact environment/hardware/runtime, and record protocol deviations. Document 06 will use only documented results and verified claims in the IEEE conference manuscript. Until then, this file is a **proposed methodology**, not a completed study.

---

## 28. Numbered research and implementation references

**These records are for methods support, not evidence that this proposal has already obtained any experimental results.** Recheck final bibliographic formatting and conference style before manuscript submission.

[1] A. Fateh *et al.*, “BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification,” *Scientific Data*, vol. 13, article 361, 2026. DOI: [10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y). Official description of the separate 6,000-image classification and 4,793-pair segmentation tasks and manifest linkage fields.

[2] T.-L. Duong *et al.*, “Does the Quantum Layer Help? A Leakage-Aware Benchmark of Hybrid Quantum–Classical Models for Brain Tumor MRI Classification,” *Diagnostics*, vol. 16, no. 21, article 3485, 2026. DOI: [10.3390/diagnostics16213485](https://doi.org/10.3390/diagnostics16213485). Critical benchmark demonstrating the need for matched classical heads and leakage-aware grouping; it audits a **related Kaggle dataset**, not this project's unprocessed BRISC release.

[3] PennyLane, “`qml.StronglyEntanglingLayers` — Documentation.” [Official API reference](https://docs.pennylane.ai/en/stable/code/api/pennylane.StronglyEntanglingLayers.html). Shapes, rotation parameters, entanglement ranges and CNOT template details.

[4] PennyLane, “`qml.qnn.TorchLayer` — Documentation,” and “`qml.AngleEmbedding` — Documentation.” [TorchLayer](https://docs.pennylane.ai/en/stable/code/api/pennylane.qnn.TorchLayer.html); [AngleEmbedding](https://docs.pennylane.ai/en/stable/code/api/pennylane.AngleEmbedding.html). QNode signatures, input argument, weight-shape semantics, and angle-encoding conventions.

[5] “Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update,” *Radiology: Artificial Intelligence*, vol. 6, no. 4, e240300, 2024. DOI: [10.1148/ryai.240300](https://doi.org/10.1148/ryai.240300). Medical-imaging AI reporting protocol.

[6] TorchVision, “Models and pre-trained weights,” [official documentation](https://docs.pytorch.org/vision/main/models). Weight enums, pretrained transformation conventions and versioning.

[7] EANO, “EANO guidelines on the diagnosis and treatment of diffuse gliomas of adulthood,” *Nature Reviews Clinical Oncology* (authoritative clinical guideline). [Open-access text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7904519/). Used for **educational information only**, not drug prescribing from MRI labels.

[8] EANO, “EANO guideline on the diagnosis and management of meningiomas,” *Neuro-Oncology* (authoritative guideline). [Open-access text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8563316/). Used for educational information only.

[9] BRISC, [official Kaggle distribution](https://www.kaggle.com/datasets/briscdataset/brisc2025). Download/release must be recorded and audited before model training.

[10] BDNeuro-MRI, [Mendeley Data version 9](https://data.mendeley.com/datasets/zwr4ntf94j/9). Candidate independent-source evaluation only after overlap and label-compatibility audit; patient independence not presumed.

[11] T.-L. Duong and collaborators, [published reproducibility repository](https://github.com/linhduongtuan/brain-tumor-qml). Useful methodological comparison and source-provenance precedent; code compatibility, licenses and audit assumptions must be verified before reuse.

[12] M. Fleseriu *et al.*, “Pituitary incidentaloma: a Pituitary Society international consensus guideline statement,” *Nature Reviews Endocrinology*, vol. 21, pp. 638–655, 2025. DOI: [10.1038/s41574-025-01134-8](https://doi.org/10.1038/s41574-025-01134-8). Educational context only; scope limited to incidental sellar lesions.

BibTeX keys for [1]–[12] are listed in `08_REFERENCES_README.md`.

---

## 29. Version control and sign-off record

| Field | Value |
|---|---|
| Document name | `04_Mathematical_Methodology_and_System_Architecture.md` |
| Working version | 1.1 (2026-11-05 reconciliation: no LayerNorm; preprocessing order; validation grids; skip-and-log for vanished masks; warm-up/scheduler/microbatch; per-seed bootstrap; identifiable-parameter note §8.1; CNOT order; layout pointer; references [12]) |
| Date | 2026-11-05 |
| Project objective | Four-class image classification with audited classical/quantum comparison |
| Primary scientific contrast | ResNet50 M8−M7 locked-test macro-F1 |
| Core experimental count | 3 backbones × 8 variants × 3 seeds = 72 **planned** |
| Clinical system | Separate source-grounded educational information module |
| Source data acquired in this document | No |
| Model code run as part of this document | No |
| Experimental results available | No |
| Novelty exhaustively established | No; systematic literature verification remains necessary |
| Approval signatures | PENDING: student / supervisor / dataset-audit sign-off |

### Final conclusion

The TFBI-HQML **mathematical architecture is specified at protocol level, with all starting values taken from `config.yaml`; implementation and testing are pending** (the Component 05 code is not present in this workspace). It retains the intended three CNNs, a four-qubit quantum circuit, mask-guided attention, and the composite N1 loss while adding the controls required for defensible IEEE-level evaluation. The **next non-negotiable action** is not another architecture redesign: it is the actual **BRISC cross-task/duplicate-group audit**, followed by a working **ResNet-50 classical pilot**, then the matched M7/M8 experiment. Publication claims must be determined by reproducible results and completed novelty verification.
