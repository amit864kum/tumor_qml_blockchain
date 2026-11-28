# MRI application evaluation

The [frozen research version](mri_research_version.md) records exact artifacts and commands. The [generalization review](mri_generalization_review.md) adds the matched-seed comparison, BDNeuro screening details, and the historical calibration and abstention audit. The [independent-evaluation protocol](independent_mri_evaluation.md) defines the next patient-level test.

## Pipeline and model selection

The BRISC classifier maps glioma, meningioma, pituitary, and no tumor to class IDs 0–3. The loader and application share preprocessing. They decode to grayscale, resize and letterbox to 224 × 224, repeat the grayscale channel three times, and apply the same normalization. The application verifies the checkpoint identity against the frozen selection record and BRISC manifest before use.

The former application checkpoint, ResNet-50 M8 seed 17, ranked pituitary at 51.7% and glioma at 36.5% on BDNeuro’s `glioma_train_00001.jpg`. The image is byte-identical to a BRISC training slice labeled glioma. The filename, training label, and selected class order were checked. The screenshot reproduced the model’s scores and triggered abstention. The image was not used to choose the replacement checkpoint.

The application now uses **M8 seed 53**, the highest validation macro-F1 among the three seeds of the same hybrid M8 architecture. Across 381 validation slices its accuracy was **94.75%** and macro-F1 was **89.37%**. The previous seed 17 achieved 91.34% accuracy and 76.34% macro-F1. Temperature fitting and threshold selection also use only this validation partition. Temperature scaling preserves the ordering of the class scores. After the policy was fixed, the app ranked glioma first on `glioma_train_00001.jpg` and displayed a calibrated score of **98.6%**. That file also belongs to the BRISC training cohort, so this reproduction supplies a case check.

## Historical held-out results

The frozen BRISC manifest contains **1,803 training, 381 validation, and 383 test slices**. The manifest reader rejects cross-partition matches using exact file and decoded-pixel hashes, duplicate and leakage group identifiers, and patient identifiers when available. All 2,567 records lack patient IDs. Distinct images from the same patient may therefore cross partitions. The reported results apply to images, and patient independence remains unverified.

The table uses the original clean-test prediction exports for the same frozen 383 slices. Checkpoint selection for the application used validation macro-F1. The original test results were already known when this application update began. These are historical comparisons, and a fresh independent test of the updated application remains open.

| Checkpoint | Correct / total | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Previous hybrid M8 seed 17 | 339 / 383 | 88.51% | 74.77% | 74.46% | 70.97% |
| Selected hybrid M8 seed 53 | 348 / 383 | 90.86% | 79.84% | 84.78% | 79.44% |
| Matched classical M7 seed 53 | 360 / 383 | 93.99% | 90.78% | 89.56% | 90.02% |

### Selected hybrid and matched classical class metrics

| Test class | Support | Hybrid precision | Hybrid recall | Hybrid F1 | Classical precision | Classical recall | Classical F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Glioma | 143 | 94.29% | 92.31% | 93.29% | 97.12% | 94.41% | 95.74% |
| Meningioma | 36 | 78.26% | 50.00% | 61.02% | 83.87% | 72.22% | 77.61% |
| Pituitary tumor | 16 | 50.00% | 100.00% | 66.67% | 88.24% | 93.75% | 90.91% |
| No tumor | 188 | 96.81% | 96.81% | 96.81% | 93.88% | 97.87% | 95.83% |

### Hybrid confusion matrix

Rows are true dataset labels. Columns are predicted labels.

| True class | Glioma | Meningioma | Pituitary | No tumor |
|---|---:|---:|---:|---:|
| Glioma | 132 | 4 | 1 | 6 |
| Meningioma | 8 | 18 | 10 | 0 |
| Pituitary tumor | 0 | 0 | 16 | 0 |
| No tumor | 0 | 1 | 5 | 182 |

### Matched classical confusion matrix

| True class | Glioma | Meningioma | Pituitary | No tumor |
|---|---:|---:|---:|---:|
| Glioma | 135 | 1 | 2 | 5 |
| Meningioma | 4 | 26 | 0 | 6 |
| Pituitary tumor | 0 | 0 | 15 | 1 |
| No tumor | 0 | 4 | 0 | 184 |

On the previously evaluated **221 screened BDNeuro test slices**, seed 53 achieved **66.97%** accuracy, seed 17 achieved **70.14%**, and matched classical M7 seed 53 achieved **71.04%**. These historical cross-source results show that the BRISC improvement did not carry over to this BDNeuro cohort. Patient independence and label equivalence remain unverified. [Screened external evaluation](poststudy_results.md#external-publisher-test-images)

## Uncertainty policy

Temperature scaling on clean validation logits yielded **0.6371**. Validation log loss decreased from 0.1858 to 0.1539. The validation sweep chose a **68.86% calibrated top-score threshold**. It sought maximum coverage subject to a one-sided Wilson upper error bound of 5%, with at least 50% coverage and 20 accepted slices. The search and model selection reuse the validation set, so this bound describes the fitted rule and supplies no clinical error guarantee.

The fitted rule withheld **21 of 381 validation predictions (5.5%)**. It classified 349 of the 360 accepted validation slices correctly. Retrospectively applying the frozen rule to the original 383 historical test predictions withheld **22 (5.7%)** and classified **334 of the 361 accepted slices correctly (92.52%)**. There were **27 errors among accepted cases**. The all-slice historical test accuracy remains **90.86%**. The archived test scores were used here to describe the fixed rule after fitting. Reliable calibration on new patients has not been demonstrated.

The interface shows **Uncertain—specialist review required** when the fitted rule withholds a classification. It displays per-slice model scores and the historical test accuracy in separate fields. The policy record binds the threshold to the checkpoint hash, configuration, manifest, and validation membership.

Reproduce the fit from the repository root in the study environment:

```powershell
python -m tfbi_hqml.evaluate --config config.yaml --manifest data/splits/brisc_grouped_v3_e02_masks.csv --data-root data/raw/brisc2025/brisc2025 --checkpoint experiments/runs/resnet50_M8_seed53/best.pt --out-dir data/app_validation/reproduced_logits --split validation --export-logits
python -m tfbi_hqml.calibration fit --predictions data/app_validation/reproduced_logits/predictions.csv --evaluation data/app_validation/reproduced_logits/evaluation.json --manifest data/splits/brisc_grouped_v3_e02_masks.csv --out-dir data/app_validation/reproduced_policy --max-error 0.05
```

## Quantum component and remaining evidence

ResNet-50 extracts spatial features. An attention-weighted pooling stage and a linear projection produce four angles. The hybrid block encodes them with Y rotations into a four-qubit variational circuit with two trainable entangling layers. Its four Pauli-Z expectation values feed the four-class linear classifier. The PennyLane `default.qubit` backend simulates the circuit analytically on a classical CPU. M7 substitutes a matched classical representation and uses the same data splits. Across three seeds, historical BRISC test accuracy averaged **91.04% for M8** and **93.99% for M7**, with mean hybrid-minus-classical macro F1 of **−8.88 percentage points**. The comparison does not demonstrate a quantum accuracy advantage.

The hybrid’s held-out accuracy falls short of 99%. Meningioma recall and pituitary precision are the clearest opportunities in this comparison. Additional development would need more examples from underrepresented classes, verified patient grouping, and a fresh patient-disjoint test cohort. A test cohort from another source would also help assess generalization across scanners and acquisition conditions. [CLAIM 2024 reporting guidance](https://pubs.rsna.org/doi/10.1148/ryai.240300)

The medicine panel provides educational references for an independently supplied clinician-confirmed diagnosis. It has no image-to-prescription or dosing path. [NCI CNS tumor information](https://www.cancer.gov/types/brain/hp/adult-brain-treatment-pdq) · [NCI pituitary tumor information](https://www.cancer.gov/types/pituitary/hp/pituitary-treatment-pdq)
