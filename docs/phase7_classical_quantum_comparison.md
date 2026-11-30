# Phase 7 classical and quantum head comparison

All **15 fits completed** on the same filtered BRISC development data, with **1,683 training** and **362 validation** slices. The ResNet-50 weights were frozen at ImageNet pretraining. Only the heads were fitted. The train-only PCA retained **57.89%** of raw embedding variance in 16 coordinates. All results use top-ranked classes. No candidate uncertainty threshold was fitted or applied. [Design](phase7_model_experiment_design.md) · [Run configuration](../output/phase7_fixed_features_v1/run2/config.json)

## Development performance

Values are percentages, expressed as mean ± sample SD over seeds 17, 29 and 53. The same validation slices recur across seeds. SD describes initialization variation.

| Arm | Train accuracy | Validation accuracy | Validation balanced accuracy | Validation macro F1 | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| Q4 | 91.40 ± 0.42 | 88.40 ± 1.27 | 73.98 ± 3.07 | 73.56 ± 3.64 | 112 |
| C4 | 93.82 ± 0.30 | 88.77 ± 0.80 | 73.22 ± 3.35 | 73.65 ± 2.68 | 112 |
| MLP4 | 93.98 ± 0.42 | 89.23 ± 0.96 | 77.18 ± 3.09 | 77.54 ± 4.14 | 180 |
| **MLP8** | **94.69 ± 0.56** | **89.78 ± 1.68** | **77.76 ± 4.20** | **77.62 ± 3.27** | 172 |
| Fourier4 | 92.59 ± 0.17 | 89.13 ± 0.42 | 75.19 ± 1.62 | 75.88 ± 1.95 | 104 |

| Arm | Glioma P / R | Meningioma P / R | Pituitary P / R | No-tumor P / R | No-tumor slices ranked as tumor, seeds 17 / 29 / 53 |
|---|---:|---:|---:|---:|---:|
| Q4 | 91.61 / 92.27 | 59.52 / 24.73 | 68.19 / 82.05 | 89.56 / 96.85 | 7 / 4 / 6 |
| C4 | 92.32 / 92.75 | 62.77 / 34.41 | 59.72 / 69.23 | 90.78 / 96.48 | 7 / 5 / 7 |
| MLP4 | 92.11 / 93.00 | 62.84 / **40.86** | **70.83** / 79.49 | 91.32 / 95.37 | 9 / 8 / 8 |
| MLP8 | 92.77 / 93.00 | **67.18** / 36.56 | 70.30 / **84.62** | 91.43 / 96.85 | 9 / 3 / 5 |
| Fourier4 | 92.53 / 92.75 | 65.51 / 34.41 | 69.99 / 76.92 | 90.34 / 96.67 | 6 / 5 / 7 |

P and R are mean class precision and recall in percent. Each validation run contains 138 glioma, 31 meningioma, 13 pituitary and 180 no-tumor slices. One pituitary outcome changes recall by 7.69 percentage points. Each confusion matrix in the artifact uses reference rows and predicted columns ordered glioma, meningioma, pituitary, no tumor. The outputs include train and validation supports, precision, recall, F1, matrices, all per-slice top ranks and logits, and stored heads. [All fits and confusion matrices](../output/phase7_fixed_features_v1/run2/results.json) · [Per-seed and paired analysis](../output/phase7_fixed_features_v1/run2/analysis.json)

## Paired observations

- **Quantum versus nominally matched classical.** Q4 exceeded C4 macro F1 at seeds 29 and 53 and fell below it at seed 17. The means differed by about 0.09 points in C4's favor. Q4 had higher mean pituitary precision and recall and two fewer total no-tumor false positives over the three repeats. Meningioma recall fell from 34.41% to 24.73%. Q4 fixed 10/9/9 C4 errors and introduced 17/7/8 new errors on the same slices in seed order. The mixed seed and class results provide no consistent overall quantum advantage.
- **Wider classical representation.** MLP8 gave the highest mean macro F1, about 0.09 points above MLP4, and exceeded it in two seeds. It fixed 12/11/14 MLP4 errors and introduced 13/8/10. Pituitary recall rose from 79.49% to 84.62%, with precision dipping from 70.83% to 70.30%. No-tumor false positives decreased from 25 to 17 across the repeated evaluations. Meningioma recall fell from 40.86% to 36.56%. The difference does not isolate dimensionality from the change in depth and map.
- **Alternative periodic map.** Fourier4 reached 75.88% mean macro F1 with 104 parameters. It exceeded both of the nominally matched heads and remained below both MLPs. This simple classical control achieved higher means on balanced accuracy and meningioma recall than Q4.
- **Comparison with the existing MRI-trained pipeline.** The previous original M8 and M7 reached 89.34% and 91.20% macro F1 on these same filtered development slices. Their supervised feature pipelines differ. The new heads had lower validation macro F1 and meningioma recall on the shared neutral features. These results provide no evidence of improvement over the installed model. [Previous measured development results](mri_generalization_development_followup.md#measured-development-results)

## CPU and artifact verification

| Arm | Mean fit wall seconds | Mean process CPU seconds per fit | Mean warm 362-slice head scoring time, milliseconds |
|---|---:|---:|---:|
| Q4 | 18.711 | 49.479 | 31.451 |
| C4 | 0.751 | 1.849 | 1.884 |
| MLP4 | 0.767 | 1.776 | 0.466 |
| MLP8 | 0.419 | 1.281 | 1.714 |
| Fourier4 | 0.495 | 1.526 | 0.322 |

Scoring times are the mean of per-seed medians from seven warmed evaluations on cached features. They exclude image preparation and ResNet inference. Q4 fitting took about 25 times C4's wall time at the same update count. This is an analytic simulator measurement on the local CPU, with no quantum hardware timing.

The initial feature build took approximately **252 seconds elapsed** from configuration creation to completion of the 16.45 MiB cache, based on file timestamps. The runner first failed before any head update because the extracted label tensors were created under inference mode. The corrected runner uses gradient-compatible extraction and verified the saved cache's configuration, membership, labels and values for the completed run. Its 15 fits, scoring and artifact writes took **65.69 seconds elapsed** and **171.41 seconds of process CPU time**. Extraction CPU time and peak memory were not captured during the initial cache build. The artifact audit reloaded 15 heads and reproduced all **30** development prediction tables, with **zero** observed logit difference at the stored float32 precision. [Runner](../experiments/dataset_audit/phase7_fixed_features.py) · [Artifact verification](../output/phase7_fixed_features_v1/run2/analysis.json)
