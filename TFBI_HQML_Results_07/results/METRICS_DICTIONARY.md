# Metrics Dictionary and Analysis Rules

**Status:** analysis definitions only. No BRISC measurements have been collected.

| Metric | Definition | Interpretation and constraints |
|---|---|---|
| `accuracy` | Correct predictions / N | May hide class-level failures. |
| `macro_precision` | Mean over four one-vs-rest class precisions | Each class contributes equally. Undefined precision assigned 0 (documented convention). |
| `macro_recall` | Mean over four one-vs-rest class recalls | Sensitive to missed tumors, but not a clinical sensitivity validation. |
| `macro_f1` | Mean of four class-specific F1 scores | Primary classification metric; compare held-out M8 vs M7. |
| `balanced_accuracy` | Mean class recall (present classes) | For complete four-class sets equals macro recall. |
| `macro_roc_auc_ovr` | Mean one-vs-rest ROC-AUC | Null if the necessary reference classes are absent. |
| `brier` | Mean over images of Σ_k (p_k − 1[y=k])² | Four-class unnormalized Brier is 0..2. |
| `ece_15_bins` | Σ bins (bin frequency × absolute difference between accuracy and confidence) | Sensitive to binning; descriptive only. |
| `specificity` | TN/(TN+FP), one-vs-rest per class | Recalculate from full confusion matrix. |
| `risk–coverage` | Error rate for each prefix sorted by decreasing maximum probability. Confidence ties retain CSV order. | Descriptive curve. Fit and evaluate any fixed acceptance policy separately. |
| `delta_macro_f1` | Macro-F1(quantum M8) − Macro-F1(classical M7) | Positive does not by itself establish quantum advantage. |

**Class order:** glioma (0), meningioma (1), pituitary (2), no_tumor (3). Confusion matrices use rows=true labels and columns=predictions. Equal maximum probabilities resolve to the first class in this order.

**Uncertainty:** percentile 95% paired bootstrap confidence intervals (`compare --iterations 2000 --seed 20261105`, matching `config.yaml`; the tool default is 1000 and its minimum is 200) use known leakage groups (`group_id` = manifest `leakage_group_id`) as resampling units, rather than pretending every slice is independent. Grouping by detected duplicates is not equivalent to grouping by subject when patient IDs are missing. The bootstrap may underestimate uncertainty in that case. Seeds describe training stochasticity; they do not create new independent patients.

**Main statistical comparison:** ResNet-50 M8 vs M7 with the same frozen data, same seed, identical sample IDs, labels, and group definitions. Report each prespecified seed with its interval and take the arithmetic mean of the three differences as the primary point estimate. The collector stores paired intervals per seed, and the output differences are on the 0–1 macro-F1 scale. Multiply the difference and both endpoints by 100 to report percentage points. For many secondary comparisons, prespecify the multiplicity policy and avoid cherry-picking.

**Where each metric is stored:** `accuracy` to `macro_roc_auc_ovr` are columns of `metrics/individual_runs.csv`; per-class `precision`, `recall`, `f1`, `specificity` and `support` are in `metrics/classwise.csv`; risk–coverage is a figure (`figures/<split>/<run_id>_risk_coverage.png`), not a column; `delta_macro_f1`, `ci95_lower`, `ci95_upper`, `bootstrap_repetitions`, `bootstrap_seed`, `inference_unit` and `patient_independence_verified` are in `statistics/paired_comparisons.csv`. Group summaries (`*_group_summary.csv`) report seed means and standard deviations with status `COMPLETE_THREE_SEEDS` or `INCOMPLETE_DO_NOT_CLAIM_FINAL`.

**Not collected by this tool:** fitted calibration temperatures, validation-selected abstention operating points, Grad-CAM lesion-mask overlap, model size, runtime on measured hardware, quantum gate counts, inference latency, out-of-distribution robustness, independent BDNeuro testing, drug-information accuracy, or expert clinical adjudication. These require separate experimental outputs.
