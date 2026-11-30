# Frozen BRISC model analysis and improvement plan

The clearest weakness is the hybrid's low meningioma recall and tendency to overcall pituitary tumor. Across the 383 historical BRISC slices, the classical seed-53 model had higher accuracy, balanced accuracy and macro F1. The hybrid recalled more pituitary slices. The 40-image replay reproduced the hybrid's archived behavior, including its errors. Both analyses use an already evaluated historical cohort. They provide no independent patient-level estimate. [Analyzed metrics](../output/brisc_seed53_random_replay/retrospective_comparison.json) · [Exact paired files and scores](../output/brisc_seed53_random_replay/matched_classical_hybrid_40.csv)

## Frozen model results

| Historical slice cohort | Arm | Correct | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---:|---:|---:|---:|
| All 383 | M8 hybrid | 348/383 | 90.86% | 84.78% | 79.44% |
| All 383 | M7 classical | 360/383 | 93.99% | 89.56% | 90.02% |
| Same balanced 40 | M8 hybrid | 29/40 | 72.50% | 72.50% | 70.00% |
| Same balanced 40 | M7 classical | 32/40 | 80.00% | 80.00% | 79.71% |

M7's 40 predictions came from checksum-verified archived scores joined to the exact replay sample IDs. The replay ran M8 through the app. Of the 40, both models were right on 27, M7 alone on five, M8 alone on two and neither on six. Across 383, the corresponding counts were 341, 19, seven and 16. At equal class support, balanced accuracy equals overall accuracy. All metrics here treat a correctly ranked withheld slice as a correct top rank.

### Class-wise precision and recall

| Reference class | Full support | Full M8 precision / recall | Full M7 precision / recall | Sample M8 precision / recall | Sample M7 precision / recall |
|---|---:|---:|---:|---:|---:|
| Glioma | 143 | 94.29% / 92.31% | 97.12% / 94.41% | 70.00% / 70.00% | 80.00% / 80.00% |
| Meningioma | 36 | 78.26% / 50.00% | 83.87% / 72.22% | 60.00% / 30.00% | 85.71% / 60.00% |
| Pituitary tumor | 16 | 50.00% / 100.00% | 88.24% / 93.75% | 66.67% / 100.00% | 90.00% / 90.00% |
| No tumor | 188 | 96.81% / 96.81% | 93.88% / 97.87% | 90.00% / 90.00% | 69.23% / 90.00% |

Counts below are top ranks before abstention, in predicted order **glioma, meningioma, pituitary tumor, no tumor**.

| Reference | Full M8 | Full M7 | Sample M8 | Sample M7 |
|---|---|---|---|---|
| Glioma | 132, 4, 1, 6 | 135, 1, 2, 5 | 7, 2, 0, 1 | 8, 0, 1, 1 |
| Meningioma | 8, 18, 10, 0 | 4, 26, 0, 6 | 3, 3, 4, 0 | 2, 6, 0, 2 |
| Pituitary tumor | 0, 0, 16, 0 | 0, 0, 15, 1 | 0, 0, 10, 0 | 0, 0, 9, 1 |
| No tumor | 0, 1, 5, 182 | 0, 4, 0, 184 | 0, 0, 1, 9 | 0, 1, 0, 9 |

The hybrid misranked **18/36** historical meningiomas, assigning ten to pituitary and eight to glioma. In the replay it misranked **7/10**, assigning four to pituitary and three to glioma. Full-cohort pituitary recall was **16/16** with only **16 of 32** pituitary calls correct. Among no-tumor slices, M8 made six false tumor calls and M7 four. M7 traded away one pituitary true positive and assigned six meningiomas to no tumor. On screened BDNeuro the hybrid ranked glioma for ten and pituitary for 14 of 100 no-tumor slices. The classical counts were four and zero. These patterns show why pituitary recall, pituitary precision and tumor false-positive counts must be considered together. [External comparison](../output/mri_public_dataset_audit/bdneuro-development-screen.json)

### Why overall accuracy differed

The full test included 143 glioma (37.34%), 36 meningioma (9.40%), 16 pituitary (4.18%) and 188 no-tumor slices (49.09%). The replay assigned each class 25% weight. Applying that mix to the known full-cohort recalls gives an expected **84.78%** for a balanced 40-image draw, about **6.08 percentage points** below 90.86%. The observed draw was a further **12.28 points** lower, with glioma and meningioma recalls both below their full-cohort values. Pituitary was also oversampled and performed strongly.

The exact sampling distribution convolves four hypergeometric distributions, each drawing ten slices without replacement from its fixed historical class pool. The hybrid expectation is **33.91/40**, with a standard deviation of **4.20 accuracy points**. The equal-tail 95% draw range is **31–37 correct (77.50–92.50%)**. A draw of **29 or fewer** has probability **0.57%** under this fixed-population design. That identifies an unusually low realization; the interval describes repeat sampling of these archived slices and supplies no independent-patient interval. [Selection record](../output/brisc_seed53_random_replay/selection.json)

### Abstention and software consistency

| Cohort / arm | Coverage | Accepted accuracy | Accepted errors | Withheld correct top ranks | Withheld wrong top ranks |
|---|---:|---:|---:|---:|---:|
| 383 / M8 | 361/383 (94.26%) | 334/361 (92.52%) | 27 | 14 | 8 |
| 383 / M7 | 375/383 (97.91%) | 359/375 (95.73%) | 16 | 1 | 7 |
| 40 / M8 | 35/40 (87.50%) | 26/35 (74.29%) | 9 | 3 | 2 |
| 40 / M7 | 38/40 (95.00%) | 32/38 (84.21%) | 6 | 0 | 2 |

These retrospective M7 counts apply the frozen M8 temperature and threshold as a shared diagnostic rule. They do not establish M7 calibration or a deployment threshold. Both models would need a fair comparison at comparable coverage with separately developed policies for an app selection. All 40 live M8 files matched the archived top rank and abstention decision, with maximum score difference **3.39 × 10⁻⁷**. There is no confirmed inference defect in this replay. The evidence does not verify the clinical correctness of every reference label or cover all app behavior. [Live replay evidence](../output/brisc_seed53_random_replay/README.md)

### Quantum comparison

The two arms share the ResNet-50 design, attention and pooling approach and training objective. They fit separate weights. Both compress the pooled representation to four inputs. The hybrid uses four qubits and two entangling layers on an analytic CPU simulator. The circuit returns four Pauli-Z expectations for the linear classifier. The classical representation substitutes a nonlinear map of the same nominal parameter count. Parameter counts alone do not match representational capacity. Across three seeds, BRISC accuracy averaged **93.99% classical vs 91.04% hybrid**. The archived paired mean hybrid-minus-classical macro F1 gap was **−8.88 points**, with seed-53 gap **−10.58 points** and its leakage-group bootstrap interval **−18.67 to −2.22**. The seed-29 interval includes zero. The hybrid's higher pituitary recall comes with lower precision and is not evidence of a general quantum advantage. This comparison does not isolate why the learned representations differ. [Architecture](../output/mri_final_working/src/tfbi_hqml/models.py) · [Archived paired analysis](../output/mri_final_working/data/e03/test_comparison.json)

## Evidence and justified next experiments

BRISC development has sparse meningioma representation in some planes and only 14 pituitary validation slices before filtering. Archived results show a training-to-test gap and changed errors across cohorts. BRISC and BDNeuro differ in export dimensions, encoding and pixel-intensity summaries. The original app and archived evaluator use matching input tensors. These findings establish different input and class distributions. Limited scanner, patient, plane and reference metadata prevent identifying the cause of external performance decline. Neither the training errors nor the duplicate findings establish incorrect labels. Class imbalance, representation bottlenecks, source shortcuts and label noise remain possible contributors. [Detailed diagnosis](mri_generalization_development_followup.md) · [Duplicate adjudication](bdneuro_duplicate_adjudication_and_training_decision.md)

| Change to test | Expected benefit and rationale | Relative cost and trade-off to monitor |
|---|---|---|
| **Patient-linked data and evaluation first** | Obtain adjudicated meningioma and glioma across planes, pituitary mimics and clinical no-tumor controls with comparable acquisition. Allows reliable error attribution and class-specific evaluation. | Highest acquisition and review effort. Broader case mix may lower apparent performance while measuring a more useful target. Keep a locked patient-disjoint cohort and use patient-level uncertainty estimates. [Patient-level leakage evidence](https://pubmed.ncbi.nlm.nih.gov/34799630/) |
| **One controlled intensity-preprocessing or augmentation ablation** | Once sequence and site metadata are available, test one development-fitted intensity transform or one acquisition-plausible augmentation. Preserve geometry and compare to unchanged preprocessing. Native MRI intensity scales vary. Export differences alone do not establish that harmonization helps this task. | Low to moderate engineering cost, with additional training for both arms. May suppress useful contrast, reducing glioma or pituitary recall, or alter healthy false positives. Avoid increasing intensity perturbations merely to chase this replay. [MR intensity scale method](https://pubmed.ncbi.nlm.nih.gov/10571928/) |
| **Resolution or feature extraction, one at a time** | Test whether a finer input grid preserves small structures, then evaluate a separate multiscale pooling ablation if needed. Use higher-native-resolution source images. Upsampling an already low-resolution export adds no acquired detail. | A move from 224 to 320 gives about **2.04×** as many input pixels, with approximate growth in convolutional work and activation memory. Texture shortcuts or worse no-tumor and pituitary discrimination are possible. Compare matched heads and record actual runtime. |
| **Four-coordinate bottleneck and hybrid design** | Compare a wider classical representation against the current one before changing qubit count. If richer features help on development data, test a separately budgeted hybrid redesign and a matched classical control. | Classical readout changes can be cheap with cached features. Wider circuits can increase analytic simulation and optimization costs. Monitor whether a gain for meningioma costs pituitary recall or increases no-tumor false positives. The historical results give no basis for making a larger circuit the first change. |
| **Loss and training procedure** | Audit class- and plane-balanced recruitment and reference labels ahead of changing the loss. Only test a new class-aware objective if a distinct mechanism and validation endpoint are specified. | Likely moderate retraining cost. Weighting can move class boundaries and increase false positive or accepted errors. The existing inverse-square-root readout weighting is a completed negative experiment. Preserve it as a control and avoid repeating it without new evidence. |

Changes belong in isolated experiment code after the data are qualified. Keep the current preprocessing, model and policy fixed for deployment. On audited development patients, preregister macro F1 as the primary comparison and balanced accuracy, meningioma recall, pituitary recall and precision, no-tumor false positives and accepted errors at comparable coverage as safeguards. Use the same folds, seeds, data and tuning budget for M7 and M8. Fit each score policy on designated calibration development data. Freeze the full pipeline before one evaluation on a new patient-disjoint cohort, with prespecified acceptable trade-offs and patient-level intervals. [Independent evaluation protocol](../output/mri_final_working/docs/independent_mri_evaluation.md)

## Training and replacement decision

A small CPU-only slice-level ablation is technically feasible and was already demonstrated. The existing BRISC validation was reused for previous model choices and policy fitting, patient and acquisition identifiers remain missing, and no fresh data support a protocol-specific ablation or external claim. There was no specific new hypothesis worth another fit on this reused slice split in this task. **No new candidate was trained and no new development metrics were measured.** The previously completed filtered development comparison reported **94.75% accuracy / 89.34% macro F1** for the original hybrid, **95.03% / 89.87%** for its unweighted refit, **94.48% / 88.13%** for its weighted refit and **95.58% / 91.66%** for the matched unweighted classical refit. The unweighted hybrid reduced no-tumor-to-pituitary errors from three to one, missed one additional pituitary slice and raised accepted errors from nine to 12. [Prior experiment](mri_generalization_development_followup.md)

The classical model is preferable on the measured historical aggregate predictive metrics. Replacing the installed hybrid would require fresh patient-disjoint evidence that the candidate improves the prespecified aggregate and class-level outcomes with an acceptable coverage–error trade-off. The frozen checkpoint, application, educational module, historical results and manuscript were preserved.
