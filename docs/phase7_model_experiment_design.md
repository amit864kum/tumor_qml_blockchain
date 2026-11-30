# Phase 7 fixed-feature development experiment

## Question and scope

Do the four-coordinate representation and the map applied to it limit discrimination among glioma, meningioma and pituitary tumor on shared, head-independent features? The observations will be exploratory BRISC slice development results. The validation split has been used for earlier model selection. BRISC's recorded image-group separation does not establish patient independence. This experiment uses no clinical data from MR-RATE, historical test inputs, external images or replay cases. [Independent gap audit](comprehensive_independent_research_gap_audit.md) · [Data feasibility](phase5_real_dataset_feasibility.md) · [Previous readout ablation](mri_generalization_development_followup.md)

## Historical implementation reviewed

- The frozen source uses TorchVision ResNet-50 initialized with `IMAGENET1K_V2`. The 2,048-channel 7 × 7 feature map is pooled into 4,097 features by concatenating global mean pooling, sigmoid 1 × 1 attention-weighted means and mean attention. A learned affine projection produces four coordinates, followed by `π × tanh`.
- M8 applies four RY angle encodings, two strongly entangling layers with 24 learned rotations and ring-distance-one CNOTs, and four Pauli-Z expectations followed by a linear four-logit readout. PennyLane's analytic CPU `default.qubit` uses Torch backpropagation with no shot noise. M7 uses a learned affine map, added diagonal and `tanh` followed by the same readout shape. Its diagonal is algebraically redundant with the affine matrix.
- Historical training freezes the backbone during warmup and then unfreezes the final ResNet stage. It uses AdamW, cross-entropy and applicable auxiliary losses, scheduling and checkpoint selection by validation macro F1. The earlier Phase 7 precursor only refitted final readouts on already learned representations. In that analysis the M8 class-weighted refit reduced validation macro F1 from 89.34% to 88.13%. The unweighted refit reached 89.87% with fewer pituitary true positives and more accepted errors. The strongest earlier matched classical unweighted refit was 91.66% on that same development subset.

[Frozen architecture](../output/mri_final_working/src/tfbi_hqml/models.py) · [Training](../output/mri_final_working/src/tfbi_hqml/train.py) · [Dataset and transform](../output/mri_final_working/src/tfbi_hqml/data.py) · [Previous results](mri_generalization_development_followup.md#measured-development-results)

## Controlled pilot

Use the same filtered portions of the frozen split as the earlier readout experiment, comprising **1,683 train** and **362 validation** slices. The established byte/pixel-hash and recorded-group exclusions are applied from the frozen manifests and the existing exclusion ledger. The experiment neither opens historical test images nor uses their labels or predictions for fitting, scoring or model selection. It reads the frozen manifests and screening ledger for partition and exclusion checks. No masks or augmentation are used. Each image receives the frozen deterministic grayscale, 224-pixel letterbox and normalization transform.

Extract and save a single 2,048-dimensional global-average feature vector per slice from the **unmodified ImageNet-only** ResNet-50. Both the original MRI-fitted trunks and their learned pooling are excluded, preventing either MRI arm from choosing the shared feature space. Fit a 16-component PCA and scale its retained coordinates to unit training sample standard deviation using training features only. Apply that fixed transform to validation. This is head-neutral with respect to the MRI experiment. It still imposes ImageNet, pooling and PCA inductive biases and may discard MRI-specific information. It cannot evaluate whether the original learned attention or end-to-end optimization would amplify a head's performance.

| Arm | Head after the shared 16 features | Trainable parameters |
|---|---|---:|
| Q4 | Learned 16 → 4 angle projection, original four-qubit representation, linear 4 → 4 classifier | 112 |
| C4 | Same angle projection and readout, M7-style 4 → 4 affine/diagonal plus tanh | 112 nominal, 108 after absorbing the diagonal |
| MLP4 | Same angle projection, 4 → 12 tanh MLP and 12 → 4 linear classifier | 180 |
| MLP8 | Direct 16 → 8 tanh, then 8 → 4 linear classifier | 172 |
| Fourier4 | Same angle projection, four sine and four cosine features, linear 8 → 4 classifier | 104 |

Q4 and C4 start each seed with identical projection and readout weights. The quantum rotations use the same initialization rule as the frozen architecture. Its four terminal Z rotations commute with the measured Z observables after the CNOT ring, so the 24 circuit parameters include four prediction-inactive directions. Other linear layers use PyTorch defaults. Comparing MLP4 with MLP8 probes removal of the learned four-dimensional restriction at similar parameter counts. Depth and activation placement still differ. Fourier4 supplies separable sine and cosine terms as a lower-parameter control for periodic angle encoding. It does not reproduce the circuit's multivariate interactions. [Frozen gradient check](../output/mri_final_working/tests/test_quantum.py)

Use the same seeds **17, 29 and 53**, independent per arm, with **220 full-batch Adam updates** at **0.02**, unweighted cross-entropy, float32 inputs and four Torch CPU threads. Save the final step in every fit. There is no validation feedback during fitting, early stopping, tuning grid, best-seed selection or policy calibration. Use mean validation macro F1 as the primary descriptive comparison, and inspect meningioma recall/precision, pituitary precision/recall, class confusion and no-tumor false-positive counts before drawing any conclusion. Summarize variation across the three seeds and report paired repairs/regressions on identical slices. The protocol uses top ranks rather than a transferred acceptance rule.

**Pre-run resource estimate.** Fifteen head fits and one feature extraction pass. The earlier CPU run spent about 5½ minutes per backbone. Estimate 5–8 minutes for this encoder pass and 1–5 minutes for feature preparation, fitting and scoring, approximately 6–13 minutes wall time under similar local conditions. Use about 0.6–2 GiB peak process memory and under 100 MiB new disk, including a roughly 16 MiB raw embedding cache. The existing 98 MiB TorchVision cache file is read in place. The runner stops at 60 minutes of elapsed or process CPU time, checked during extraction and fitting. There is no ResNet fine-tuning or network fetch.

## Reproduction

Run with the study Python and the explicitly resolved frozen source. Provide the locally cached TorchVision weight file. The experiment checks that file, source selection, and frozen manifest and ledger digests before use. Use an unused output directory for each run.

```powershell
$env:PYTHONPATH = (Resolve-Path 'output/mri_final_working/src').Path
python -m experiments.dataset_audit.phase7_fixed_features output/phase7_fixed_features_v1/run1 --weights "$env:USERPROFILE\.cache\torch\hub\checkpoints\resnet50-11ad3fa6.pth"
```

To reuse the local cache, add `--feature-cache` with its path and choose a new output directory. The loader verifies the configuration and sample identities before fitting, and records the cache SHA-256. To verify and summarize a completed run, use the same environment.

```powershell
python -m experiments.dataset_audit.phase7_analyze_features output/phase7_fixed_features_v1/run2
```
