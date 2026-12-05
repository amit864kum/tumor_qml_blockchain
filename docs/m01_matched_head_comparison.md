# M01 — Matched heads at 224 × 224

**M01 complete.** The classical C4 head achieved higher validation accuracy and macro F1 in all three paired seeds. The four-qubit Q4 head reduced total no-tumor false positives across repeated runs while increasing no-tumor-to-pituitary errors. The comparison supports a classical comparator for the next development experiment. [Full results and confusion matrices](../output/m01_matched_heads_20261203/results.json)

## Design

The two heads shared the frozen MRI-trained ResNet-50 encoder and attention gate from seed 53. The inputs came from the existing 224 × 224 BRISC feature cache. Both heads received the same 16 features from the archived PCA transform fitted using only training data. The cache matched the R03 development membership of 1,683 training and 362 validation slices. Both heads used the same initial projection and classifier weights within each seed. They used 112 nominal trainable parameters, 220 full-batch Adam updates at 0.02, and unweighted cross-entropy. Each fit was scored at the final update.

Q4 maps four learned angles through the analytic PennyLane CPU simulator and feeds four Pauli-Z expectations to the classifier. C4 uses an affine map, diagonal term and `tanh` with the same projection and linear classifier shapes. This is a controlled head comparison conditional on features learned by the frozen hybrid model. It cannot distinguish what would happen if the two backbones were jointly trained with their respective heads. [Recorded protocol](../output/m01_matched_heads_20261203/protocol.json) · [Head implementation](../experiments/dataset_audit/phase7_fixed_features.py) · [Shared feature provenance](../output/spatial_pooling_exploratory_20261201/README.md)

## Validation results

| Seed | C4 accuracy | Q4 accuracy | C4 macro F1 | Q4 macro F1 |
|---|---:|---:|---:|---:|
| 17 | 92.82% | 90.88% | 84.22% | 77.13% |
| 29 | 91.71% | 88.95% | 81.74% | 69.15% |
| 53 | 90.06% | 89.78% | 77.21% | 74.23% |
| **Mean ± sample SD** | **91.53 ± 1.39%** | **89.87 ± 0.97%** | **81.06 ± 3.55%** | **73.50 ± 4.04%** |

Q4 averaged 7.55 percentage points lower macro F1 than C4. Mean meningioma recall was **45.16%** for C4 and **24.73%** for Q4. Mean pituitary precision was **71.83%** versus **58.55%**, and recall was **97.44%** versus **89.74%**. Standard deviations describe variation across initializations on the same slices.

| Validation error | C4 seeds 17 / 29 / 53 | Q4 seeds 17 / 29 / 53 |
|---|---:|---:|
| Meningioma → glioma | 4 / 6 / 9 | 7 / 14 / 6 |
| Meningioma → pituitary | 4 / 2 / 2 | 2 / 2 / 4 |
| No tumor → pituitary | 1 / 2 / 1 | 3 / 3 / 4 |
| No tumor → any tumor | 8 / 7 / 8 | 5 / 6 / 7 |

Each seed counts the same 31 meningioma, 13 pituitary and 180 no-tumor validation slices. Q4 corrected 8 C4 errors per seed and introduced 15, 18 and 9 new errors, respectively. Individual head fits took 0.23–0.30 seconds for C4 and 7.44–8.38 seconds for Q4. The six fits and scoring used 25.1 seconds elapsed after imports and reused existing features. These are head-only timings. [Per-seed train and validation metrics](../output/m01_matched_heads_20261203/results.json)

## Verification and next step

Recounted all 12 train and validation prediction tables and verified all six new head digests. Both new seed-53 fits reproduced the earlier archived validation logits exactly. Five existing shared-head tests passed. The frozen release passed its pinned checksums. [New head artifacts and predictions](../output/m01_matched_heads_20261203/) · [Prior ImageNet feature comparison](phase7_classical_quantum_comparison.md)

These results come from previously used BRISC development slices with unverified patient independence. Phase 7 found a near tie on shared ImageNet-only features, so M01's larger difference applies to this MRI-trained feature pipeline. Both M01 heads fell below the earlier original M7 and M8 on this validation subset. The stronger original heads and the frozen release provide reference results for M02. Use one class-focused 224 × 224 intervention targeting meningioma confusion, with pituitary and no-tumor safeguards fixed before fitting. [Original M7/M8 benchmarks](mri_generalization_development_followup.md#measured-development-results) · [Status tracker](mri_accuracy_improvement_roadmap.md)

## Reproduce on the study CPU environment

```powershell
$env:PYTHONPATH = (Resolve-Path 'output/mri_final_working/src').Path
python -B -u -m experiments.dataset_audit.run_m01_matched_heads output/m01_matched_heads_recheck
```

[Runner](../experiments/dataset_audit/run_m01_matched_heads.py)
