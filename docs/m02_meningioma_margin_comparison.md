# M02 — Meningioma margin intervention at 224 × 224

**M02 complete. The margin candidate did not advance.** Mean validation macro F1 rose by 1.00 percentage point, the number of correct meningioma predictions rose from 42 to 43 across repeated seeds, and no-tumor slices ranked as tumor increased from 23 to 28 across those repeats. The candidate missed three of the prespecified progression checks. [Full results and confusion matrices](../output/m02_meningioma_margin_20261203/results.json)

## Design and safeguards

M01's classical C4 model confused 19 meningioma predictions with glioma and eight with pituitary across its three seeds. M02 kept the frozen whole-slice features at 224 × 224, the training-only PCA, the 1,683 training and 362 validation slices, and the same C4 head and seed-specific initialization. Each arm used 220 full-batch Adam updates and a learning rate of 0.02. [Matched M01 results](m01_matched_head_comparison.md)

The control used mean cross-entropy over the complete training split. The intervention added `0.10 × mean(relu(1.0 + strongest rival logit − meningioma logit))` over the 130 training meningiomas. Every training meningioma counts in that denominator, including rows whose gap already exceeds 1.0. The experiment used one fixed margin and coefficient and evaluated top-ranked classes from the final fits.

Before fitting, the protocol required a **2-point or larger mean macro F1 gain**, gains in at least two of three seeds, at least **two additional correct meningiomas per seed on average**, preserved mean pituitary precision and recall, and no increase in no-tumor calls as any tumor or as pituitary. The notebook and release uncertainty settings were outside the comparison. [Recorded protocol](../output/m02_meningioma_margin_20261203/protocol.json)

## Development validation results

| Measure | C4 control | C4 with margin |
|---|---:|---:|
| Mean accuracy ± sample SD | **91.53 ± 1.39%** | 90.98 ± 0.42% |
| Mean macro F1 ± sample SD | 81.06 ± 3.55% | **82.05 ± 0.76%** |
| Mean meningioma recall | 45.16% | 46.24% |
| Mean meningioma precision | 60.25% | 55.28% |
| Mean pituitary recall | 97.44% | 100.00% |
| Mean pituitary precision | 71.83% | 79.87% |

| Seed | Control / margin macro F1 | Correct meningiomas out of 31 | No-tumor slices ranked as tumor out of 180 | No tumor ranked as pituitary |
|---|---:|---:|---:|---:|
| 17 | 84.22% / 81.22% | 19 / 14 | 8 / 9 | 1 / 1 |
| 29 | 81.74% / 82.70% | 15 / 17 | 7 / 13 | 2 / 2 |
| 53 | 77.21% / 82.23% | 8 / 12 | 8 / 6 | 1 / 0 |

The intervention improved pituitary precision and recall and reduced no-tumor-to-pituitary errors from 4 to 3 in the repeated seed totals. Meningioma-to-pituitary errors fell from 8 to 5, while meningioma-to-glioma errors remained at 19. The lower overall accuracy, higher no-tumor false-positive count and smaller meningioma gain limited its usefulness. Counts across seeds refer to repeated measurements of the same slices. The standard deviations reflect seed variability. [Per-seed predictions and checkpoints](../output/m02_meningioma_margin_20261203/)

## Verification and next step

All six fits completed. The three controls exactly reproduced M01's training and validation logits. The two objective arithmetic tests passed, and the metric audit reconstructed all 12 prediction tables and verified the six experimental head hashes. The deployed release matched its pinned checksums. [Runner](../experiments/dataset_audit/run_m02_meningioma_margin.py) · [Objective tests](../experiments/tests/test_m02_meningioma_margin.py)

The experiment used a previously evaluated slice validation set with unverified patient independence and provides no independent accuracy estimate. D01 reviewed public sources for four-class data with verified patient and study identifiers, diagnosis provenance and suitable no-tumor controls. V01 is deferred until a qualifying public cohort is verified. [D01 public-data review](d01_patient_linked_data_handoff.md) · [Status tracker](mri_accuracy_improvement_roadmap.md)

## Reproduce on the study CPU environment

```powershell
$env:PYTHONPATH = (Resolve-Path 'output/mri_final_working/src').Path
python -B -u -m experiments.dataset_audit.run_m02_meningioma_margin output/m02_meningioma_margin_recheck
```
