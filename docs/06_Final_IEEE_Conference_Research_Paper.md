# Matched Classical and Simulated Quantum Heads for Tumor-Focused Brain MRI Classification

## Abstract

We evaluated the minimum TFBI-HQML study using one ResNet-50 backbone, a matched classical head (M7), a four-qubit simulated quantum head (M8), and an M8 augmentation-only control. Three training seeds were retained for every arm. The amended BRISC cohort contained 1803 training, 381 validation, and 383 locked-test images. Training used 1,057 technically approved same-scan mask links, with patient independence unverified. All nine validation checkpoints were frozen before test access. The mean paired internal-test macro-F1 difference, M8 minus M7, was -0.0888, with sample SD 0.0716 across three seeds. Four prespecified mask-free photometric stressors were applied to M8 and its control. The results describe this public-image cohort and analytic simulator. They do not establish clinical validity.

## 1. Study question and scope

The primary question was whether a four-qubit representation improved macro-F1 over a parameter-matched classical representation under the same attention, mask, protected-view, and optimization procedures. The secondary comparison removed both consistency terms from M8 while retaining mask loss and perturbed-view cross-entropy.

Before test access, the study scope was fixed to the protocol's minimum first study. Expansion to 72 runs was deferred given CPU runtime, repeated interruptions, unverified patient identities, and negative M8-minus-M7 validation differences at all three seeds.

The original wider proposal remains documented in the proposal and methodology files. This report covers the completed minimum study. Individual mask, prediction-consistency, and feature-consistency effects cannot be isolated by these three arms.

## 2. Data and development decisions

The local audit acquired the official BRISC release [1] and screened classification and segmentation records jointly. A conservative classification cohort was frozen first. After the M1 pilot missed all 14 pituitary validation cases, a recorded training-only amendment added 260 pituitary representatives from publisher-training groups. Validation and test membership were preserved. The five-epoch M1 rerun improved validation macro-F1 from 0.6121 to 0.8160. This development decision preceded the nine-run study.

The final v3 manifest admitted 1,057 technically approved tumor masks for training, comprising 588 glioma, 151 meningioma, and 318 pituitary records. Five disputed meningioma annotations were withheld. At base geometry, 630 masks survived the 7 by 7 attention grid. Per-epoch supervision availability was logged. The manifest contains 741 no-tumor training images. Technical delegated review did not establish clinical mask accuracy or patient-level identity.

| Partition | Images |
|---|---|
| train | 1803 |
| validation | 381 |
| test | 383 |

| Internal-test reference class | Images |
|---|---|
| glioma | 143 |
| meningioma | 36 |
| no_tumor | 188 |
| pituitary | 16 |

![Study cohort and mask coverage](../data/e03/figures/study_cohort.png)

## 3. Implemented methods

Images were converted to grayscale, resized with preserved aspect ratio and zero padding to 224 by 224, repeated across RGB channels, and normalized with ImageNet statistics. Training included rotations up to 5 degrees, translations up to 3%, brightness or contrast changes up to 10%, and Gaussian noise up to standard deviation 0.01. Masks followed image geometry with nearest-neighbor interpolation.

ResNet-50 [2] used TorchVision IMAGENET1K_V2 pretrained weights. Its 2048-channel feature map fed a learned 1 by 1 spatial attention gate. Global average features, normalized attention-weighted features, and mean attention were concatenated into 4097 dimensions, projected to four angles with pi times tanh, and classified into four dataset labels. M7 used a 24-parameter nonlinear representation. M8 used four RY-encoded qubits, two layers of Rot gates with a CNOT ring, and four Pauli-Z expectations. Both representations fed a four-output linear classifier.

PennyLane [3] simulated analytic expectations with default.qubit and backpropagation. All real study runs used CPU execution. The circuit contains 24 trainable rotation parameters and eight CNOT gates. The final phase rotations can have zero gradients under the measurement pattern, as checked during implementation.

The classification objective used original-image cross-entropy plus perturbed-view cross-entropy weighted by 0.5 for eligible records. Mask supervision combined binary cross-entropy and soft Dice with weight 0.5. M7 and M8 added JS prediction divergence plus feature MSE weighted internally by 0.1, with overall consistency weight 0.2. Protected views preserved the mask dilated by 12 pixels and tapered the outer boundary. Missing or vanished masks were gated by the logged eligibility rules.

AdamW used head learning rate 0.001, terminal-backbone learning rate 0.00001, and weight decay 0.0001. Microbatches of four accumulated over four steps. The first five epochs froze the encoder. Subsequent epochs trained its terminal stage. Maximum duration was 50 epochs with patience seven on validation macro-F1. Seeds were 17, 29, and 53. Recovery retained optimizer, scheduler, history, and random-generator states. CPU memory failures motivated zero data-loader workers for later runs. A regression check confirmed sample order, augmentation, and RNG equivalence for two versus zero workers.

## 4. Frozen evaluation and analysis

All nine selected checkpoints, the configuration, manifest, and stress review were bound by hashes before locked-test access. The record identifies automated technical review delegated by the user and records that human review was not performed. No seed or arm was removed based on its score.
Probabilities were used without post-hoc temperature scaling. Brier score and 15-bin ECE describe these raw probabilities. Risk–coverage curves sort by maximum probability. A deployment abstention threshold was not fitted.

The primary endpoint was clean macro-F1 for M8 minus M7 at each seed. Paired 95% percentile intervals used 2,000 resamples of the recorded leakage groups with seed 20261105. The mean and sample SD of the three paired seed differences were reported. Group bootstrap intervals are conditional on the audited grouping and do not establish patient independence.

Four stressors were frozen after inspecting eight training images and available mask contours. Contrast factors were 0.95 and 1.05, and noise standard deviations were 0.005 and 0.01 on the [0,1] grayscale scale. Transformations preserved geometry and padding, used the same noise field across RGB channels, and clipped to [0,1]. Sample IDs and stress IDs deterministically seeded the noise. Test masks were not loaded. Clipping fractions are reported per export. The training sample clipped 16.7% of content pixels for contrast 1.05, including dark background.

Secondary robustness compared the control's clean-to-stressed drop minus M8's drop using paired resampling across all four conditions. Positive values favor M8. The twelve individual intervals are descriptive and unadjusted for multiplicity.
This prospective scope amendment departs from the configuration's suggested multiplicity adjustment. Secondary interval exclusions of zero are exploratory.

## 5. Results

### 5.1 Development validation

| Seed | M7 macro-F1 | M8 macro-F1 | Control macro-F1 |
|---|---|---|---|
| 17 | 0.9095 | 0.7634 | 0.8550 |
| 29 | 0.9062 | 0.8701 | 0.8681 |
| 53 | 0.9157 | 0.8937 | 0.9067 |

### 5.2 Locked internal test

| Run | Best epoch | Macro-F1 | Accuracy | Brier | ECE |
|---|---|---|---|---|---|
| resnet50_M7_seed17 | 9 | 0.8600 | 0.9347 | 0.1043 | 0.0919 |
| resnet50_M8_seed17 | 9 | 0.7097 | 0.8851 | 0.1725 | 0.1291 |
| resnet50_M8_aug_ce_only_seed17 | 24 | 0.8221 | 0.9191 | 0.1188 | 0.0566 |
| resnet50_M7_seed29 | 17 | 0.9055 | 0.9452 | 0.0911 | 0.0526 |
| resnet50_M8_seed29 | 10 | 0.8954 | 0.9373 | 0.1546 | 0.1781 |
| resnet50_M8_aug_ce_only_seed29 | 11 | 0.8733 | 0.9138 | 0.1759 | 0.1652 |
| resnet50_M7_seed53 | 17 | 0.9002 | 0.9399 | 0.0913 | 0.0607 |
| resnet50_M8_seed53 | 20 | 0.7944 | 0.9086 | 0.1439 | 0.0428 |
| resnet50_M8_aug_ce_only_seed53 | 20 | 0.8102 | 0.9060 | 0.1388 | 0.0503 |

| Seed | M8 minus M7 | Paired 95% interval |
|---|---|---|
| 17 | -0.1503 | [-0.2275, -0.0653] |
| 29 | -0.0102 | [-0.0788, +0.0605] |
| 53 | -0.1058 | [-0.1867, -0.0222] |

The mean paired difference was -0.0888, with sample SD 0.0716.

![Internal-test macro-F1](../data/e03/figures/test_macro_f1_by_arm.png)

| Run | Glioma recall | Meningioma recall | Pituitary recall | No-tumor recall |
|---|---|---|---|---|
| resnet50_M7_seed17 | 0.9650 | 0.6389 | 0.8750 | 0.9734 |
| resnet50_M8_seed17 | 0.9510 | 0.1111 | 0.9375 | 0.9787 |
| resnet50_M8_aug_ce_only_seed17 | 0.9441 | 0.5000 | 0.9375 | 0.9787 |
| resnet50_M7_seed29 | 0.9301 | 0.7500 | 0.9375 | 0.9947 |
| resnet50_M8_seed29 | 0.9510 | 0.6389 | 0.9375 | 0.9840 |
| resnet50_M8_aug_ce_only_seed29 | 0.8671 | 0.6944 | 1.0000 | 0.9840 |
| resnet50_M7_seed53 | 0.9441 | 0.7222 | 0.9375 | 0.9787 |
| resnet50_M8_seed53 | 0.9231 | 0.5000 | 1.0000 | 0.9681 |
| resnet50_M8_aug_ce_only_seed53 | 0.9021 | 0.5833 | 1.0000 | 0.9628 |

Confusion matrices, reliability diagrams, and risk–coverage curves for all nine clean test runs are in [the figure directory](../data/e03/figures/).

### 5.3 Photometric robustness

| Seed | Stress | M8 clean | M8 stressed | Control clean | Control stressed | Difference in drops | Paired 95% interval |
|---|---|---|---|---|---|---|---|
| 17 | contrast-0.95 | 0.7097 | 0.7143 | 0.8221 | 0.7701 | +0.0567 | [-0.0035, +0.1395] |
| 17 | contrast-1.05 | 0.7097 | 0.7244 | 0.8221 | 0.8465 | -0.0096 | [-0.0604, +0.0400] |
| 17 | noise-0.005 | 0.7097 | 0.7650 | 0.8221 | 0.7985 | +0.0789 | [-0.0432, +0.1845] |
| 17 | noise-0.01 | 0.7097 | 0.6956 | 0.8221 | 0.7407 | +0.0673 | [-0.0572, +0.1816] |
| 29 | contrast-0.95 | 0.8954 | 0.9049 | 0.8733 | 0.8725 | +0.0103 | [-0.0068, +0.0340] |
| 29 | contrast-1.05 | 0.8954 | 0.8581 | 0.8733 | 0.8760 | -0.0401 | [-0.0886, +0.0000] |
| 29 | noise-0.005 | 0.8954 | 0.8635 | 0.8733 | 0.8810 | -0.0396 | [-0.0984, +0.0140] |
| 29 | noise-0.01 | 0.8954 | 0.8239 | 0.8733 | 0.8751 | -0.0734 | [-0.1434, -0.0114] |
| 53 | contrast-0.95 | 0.7944 | 0.7826 | 0.8102 | 0.8025 | -0.0042 | [-0.0498, +0.0461] |
| 53 | contrast-1.05 | 0.7944 | 0.7787 | 0.8102 | 0.8008 | -0.0064 | [-0.0500, +0.0437] |
| 53 | noise-0.005 | 0.7944 | 0.8147 | 0.8102 | 0.7913 | +0.0392 | [-0.0205, +0.1041] |
| 53 | noise-0.01 | 0.7944 | 0.8144 | 0.8102 | 0.8482 | -0.0181 | [-0.0829, +0.0499] |

![Robustness comparison](../data/e03/figures/robustness_comparison.png)

### 5.4 Computational cost

The nine accepted training histories record 48.33 total hours. This sum includes accepted epoch history and timing retained by recovery checkpoints. It excludes lost partial epochs and the archived first M7 attempt, so it understates overall machine use. The host used an Intel Core i5-1135G7 CPU, four cores and eight logical processors. PyTorch 2.10.0 CPU, TorchVision 0.25.0 CPU, and PennyLane 0.45.1 were used.

| Arm | Total model parameters | Mean clean evaluation seconds |
|---|---|---|
| M7 classical | 23526517 | 47.56 |
| M8 quantum | 23526517 | 45.24 |
| M8 augmentation-only | 23526517 | 57.85 |

Evaluation wall time includes image loading, preprocessing, hash checks, and metric calculation in the timed validation loop. Checkpoint loading and model initialization precede that timer. It is a CPU workflow measurement. Hardware quantum execution and quantum speedup were not measured. Peak process memory was not captured reliably.

## 6. Interpretation and limitations

The primary mean difference is negative for M8 relative to M7 on this locked cohort. Its magnitude and per-seed intervals should guide interpretation. The three-seed variation and shared test cohort limit inference. Secondary robustness intervals describe the selected stress battery, and consistent advantages across conditions should not be assumed from an isolated positive interval.

Patient identifiers were unavailable for establishing independence. Recorded image groups can miss multiple slices from one patient. The four-class dataset labels and JPEG images do not establish tumor grade, pathology, molecular subtype, or clinical diagnosis. Pituitary and meningioma held-out samples are comparatively small. Publisher-linked masks and the sampled stress review have automated technical approval without clinical expert adjudication.

The test study covers one backbone, three arms, three seeds, and one internal collection. Other backbones, factorial ablations, an independent external cohort, held-out attention-mask quality, and a clinical-information retrieval module were not evaluated. The prospective scope decision was recorded before test access. The wider proposal remains future work.

## 7. Conclusion

The completed nine-run minimum study measured an average M8-minus-M7 internal-test macro-F1 difference of -0.0888. The paired seed results and four-condition robustness battery provide evidence for this specific simulated-head comparison. Unverified patient independence, limited held-out class counts, and a single backbone constrain generalization.

## Reproducibility and submission status

The [test-selection record](../data/manifests/test_selection_record.json), [evaluation report](../data/e03/test_comparison.json), [scope decision](../data/e03/study_scope.md), and per-run exports identify all data and checkpoint hashes. Reproduce reports with `python data/e02/build_study_report.py`. The code and results are research artifacts.

This measured manuscript requires the authors' scientific review, confirmed authorship and affiliations, funding and conflict declarations, institutional requirements where applicable, conference selection, and conversion to that conference's template before submission. Those declarations cannot be inferred from experiment files. Code and drafting used AI assistance and require the venue's applicable disclosure.

## References

[1] A. Fateh et al., “BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification,” Scientific Data, vol. 13, art. 361, 2026. [Dataset publication](https://doi.org/10.1038/s41597-026-06753-y).

[2] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” CVPR, 2016, pp. 770–778. [Author manuscript](https://arxiv.org/abs/1512.03385).

[3] V. Bergholm et al., “PennyLane: Automatic differentiation of hybrid quantum-classical computations,” arXiv:1811.04968. [Author manuscript](https://arxiv.org/abs/1811.04968).
