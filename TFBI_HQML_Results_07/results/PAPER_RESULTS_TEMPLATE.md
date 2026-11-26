# Manuscript Results Section — Completion Template

**DO NOT SUBMIT AS FINISHED RESULTS UNTIL ALL FIELDS ARE POPULATED FROM REAL EXPERIMENTS.**

## 1. Dataset integrity

- BRISC release and source/checksum: **[TO BE VERIFIED]**
- Audit images: **[PENDING]**; valid verified mask pairs: **[PENDING]**
- Exact duplicates / near duplicates / label conflicts: **[PENDING]**
- Known duplicate-group crossing among final partitions: **[MUST BE ZERO]**
- Patient-level independence: **[UNKNOWN unless source IDs obtained]**
- Train / validation / test images and groups: **[PENDING]**
- BDNeuro-MRI source-independent status: **[NOT VERIFIED]**

## 2. Primary classification table

| Backbone | Head/variant | Mean ± SD validation macro-F1 (3 seeds) | Locked test macro-F1 | Accuracy | Balanced accuracy | Macro precision | Macro recall | Brier (0–2) | ECE (15 bins) |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | Classical M7 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ResNet-50 | Quantum M8 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| EfficientNet-B0 | Classical M7 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| EfficientNet-B0 | Quantum M8 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| MobileNetV2 | Classical M7 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| MobileNetV2 | Quantum M8 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

Confidence intervals are computed only for the paired M8 − M7 difference (§4), not for each row. Per-class values come from `metrics/classwise.csv`.

Note: Locked test scores must come from preselected models; never choose the best of all test-evaluated seeds or use test performance for early stopping. The primary contrast calls for all three preselected pairs. Report deviations, and summarize locked-test metrics across seeds only when the table labels specify the aggregation.

## 3. Ablation matrix

Provide all eight variants M1–M8 separately for each backbone (72 planned core runs; state how many were completed). Report the augmentation-CE-only control (λ_b = 0, γ = 0.5) distinctly; it is an additional secondary run, not one of the 72.

## 4. Primary paired comparison

- ResNet-50 M8 − M7 macro-F1 per seed (17 / 29 / 53) and arithmetic mean of the three differences, with units: **[PENDING]**
- 95% paired group-bootstrap interval per seed (2,000 replicates, seed 20261105): **[PENDING]**
- Resampling unit and number of distinct groups: **[PENDING]**
- Trainable parameters of each head (nominal 24; identifiable 20 classical, at most 20 quantum — Document 04 §8.1) and of the full model: **[PENDING]**
- Dataset/patient-group limitations: **[PENDING]**

## 5. Figures to generate from actual measured predictions

- True-vs-predicted confusion matrix.
- Calibration/reliability diagram.
- Risk–coverage curve for selective classification.
- Ablation plot showing models and seeds (after real runs).
- Paired comparison with uncertainty interval.
- Dataset-group audit flow diagram using verified counts.

## 6. Additional experimental evidence needed

- Computational time and GPU/CPU environment: **[PENDING]**
- External provenance-verified performance: **[PENDING or NOT AVAILABLE]**
- Mask alignment and perturbation robustness: **[PENDING]**
- Educational information-module evidence audit: **[PENDING]**

## 7. Conclusion restrictions

Do not claim superior quantum classification, reproducible clinical generalization, medical diagnosis, or treatment recommendation capability unless independent measurements and the appropriate clinical evidence support those statements.
