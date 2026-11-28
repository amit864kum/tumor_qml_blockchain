# Tumor Detection and Medicine Recommendation Using Quantum Machine Learning

## Generalization and class-level review

The six matched ResNet-50 checkpoints, original split, held-out predictions, and app policy were preserved in the [research freeze](mri_research_version.md). The bounded experiment varied decision rules on development data. The audit used existing historical BRISC and BDNeuro predictions for diagnosis and reporting. The [independent-evaluation protocol](independent_mri_evaluation.md) defines the next test and its data requirements.

The app’s **98.6% validation-scaled glioma score** for `glioma_train_00001.jpg` came from an image whose exact bytes were in BRISC training. It demonstrates how the current app handles that upload. **99% accuracy remains unproven.**

### Weak classes

| BRISC partition | Glioma | Meningioma | Pituitary | No tumor | Total |
|---|---:|---:|---:|---:|---:|
| Training | 588 | 156 | 318 | 741 | 1,803 |
| Validation | 156 | 31 | 14 | 180 | 381 |
| Historical test | 143 | 36 | 16 | 188 | 383 |

M8 seed 53 classified **18 of 36 meningiomas** correctly on the historical BRISC test. It called **8 glioma** and **10 pituitary**. Of the **32 pituitary predictions**, **16 were correct** and **16 were false positives**: 10 meningiomas, five no-tumor slices, and one glioma. Pituitary recall was 16/16. In the same historical test, matched M7 classified 26/36 meningiomas and had 15 correct pituitary results out of 17 pituitary predictions. [Full class metrics and confusion matrices](mri_app_evaluation.md)

The BRISC and BDNeuro folder labels use the same four-class order in the code. All six archived validation prediction exports matched the manifest’s slice IDs, labels, leakage groups, and recorded scores. The audit found 16 repeated exact-file groups containing 33 images, and 82 repeated decoded-pixel groups containing 170 images. Neither group type had any mixed labels or crossed split boundaries. These checks establish file-level integrity. They leave unresolved the clinical validity of source labels and the possibility of shared patients, since all 2,567 BRISC rows lack patient IDs.

Meningioma was the least represented training class. The validation set included only two coronal meningiomas among 31 total, and only 14 total pituitary slices. Class and plane scarcity may contribute to the errors, but the available sample counts do not establish a cause. M8 seed 53’s validation errors were also different from its historical test errors. It identified 25/31 meningiomas and assigned none of that class to pituitary on validation.

### Bounded development comparison

Five stratified folds grouped by existing leakage IDs used the same partitioning for each seed and model. Within each fitting fold, a 25-option grid of additive log-score offsets compared increasing the meningioma score and reducing the pituitary score by 0 to 1 in steps of 0.25. The selection rule ranked macro F1, then accuracy, then the smaller total adjustment. Each fold was scored using offsets fitted on its other four folds. Temperature and abstention fits were evaluated separately with the same folds. These are exploratory out-of-fold comparisons on a validation set already used for checkpoint selection.

| Checkpoint | Accuracy, original → adjusted | Macro F1, original → adjusted | Meningioma recall, original → adjusted | Pituitary precision, original → adjusted |
|---|---:|---:|---:|---:|
| M7 seed 17 | 95.80% → 95.80% | 90.95% → 90.95% | 77.42% → 77.42% | 92.31% → 92.31% |
| M7 seed 29 | 95.01% → 95.01% | 90.62% → 90.62% | 64.52% → 64.52% | 100.00% → 100.00% |
| M7 seed 53 | 95.54% → 95.28% | 91.57% → 91.14% | 80.65% → 80.65% | 100.00% → 100.00% |
| M8 seed 17 | 91.34% → 91.08% | 76.34% → 81.22% | 35.48% → 54.84% | 57.89% → 84.62% |
| M8 seed 29 | 93.44% → 92.65% | 87.01% → 86.01% | 58.06% → 67.74% | 76.47% → 80.00% |
| M8 seed 53 | 94.75% → 93.96% | 89.37% → 87.43% | 80.65% → 80.65% | 80.00% → 78.57% |

The tested offsets improved both target metrics for hybrid seeds 17 and 29. For the app checkpoint they reduced accuracy by **0.79 percentage points** and macro F1 by **1.93 points**, with no meningioma recall gain. The paired development accuracy interval was **−1.83 to 0.00 points**. These findings support retaining the current classifier and using better-represented, patient-linked development data for the next training candidate.

A second bounded comparison averaged the three seed probabilities with equal weights for each model family. On validation, the hybrid ensemble reached **96.33% accuracy** and **91.52% macro F1**. Its pituitary precision improved from **80.00% to 85.71%**, while meningioma recall declined from **80.65% to 74.19%**. The paired accuracy interval versus the selected hybrid was **−0.26 to +3.42 points**. The matched classical ensemble reached **96.59% accuracy** and **92.44% macro F1**, with **70.97%** meningioma recall and **100%** pituitary precision. The hybrid ensemble is a candidate for further development. The class trade-off, uncertainty interval, and lack of a fresh test prevent a supported deployment decision.

## BDNeuro transportability

The frozen screen compared 5,941 BDNeuro images with all 6,000 BRISC classification images. It quarantined exact byte or decoded grayscale-pixel matches, within-BDNeuro exact duplicates and label conflicts, and perceptual candidates within Hamming distance six of a BRISC fingerprint. BRISC fingerprints covered four rotations and their mirrored versions. The evaluation retained eligible images from the prespecified publisher test split.

| Publisher test class | Before screening | Retained | Excluded |
|---|---:|---:|---:|
| Glioma | 328 | 73 | 255 |
| Meningioma | 221 | 21 | 200 |
| Pituitary | 222 | 27 | 195 |
| No tumor | 118 | 100 | 18 |
| Total | 889 | 221 | 668 |

Of the 668 exclusions, **397** had exact overlap plus a perceptual flag and **271** had a perceptual flag alone. The exclusion CSV records each filename and reason. A perceptual flag indicates a possible match. Patient identity is unavailable in the screened records. [BDNeuro release](https://data.mendeley.com/datasets/zwr4ntf94j/9)

On the **same 221 images**, hybrid seed 17 was correct on **155** and seed 53 on **148**. Seed 53 gained 29 correct results and lost 36. Net changes were **glioma −6, meningioma +7, pituitary +3, no tumor −11**. Its no-tumor-to-pituitary errors rose from **5 to 14**. The change from **70.14% to 66.97%** was **−3.17 percentage points**, with a paired image-bootstrap 95% interval of **−10.41 to +4.07 points**. The interval uses the 2.5th and 97.5th percentiles of 2,000 resamples of 221 images drawn with replacement, keeping the two predictions paired on each image. Patient IDs are unavailable, so the interval does not account for correlation among slices from the same patient. Both models used the same screened class distribution.

Input preparation differences are visible in the source files. Of 381 BRISC validation JPEGs, 240 were 512 × 512 and 168 used grayscale encoding. Of 221 retained BDNeuro JPEGs, 145 were 224 × 224 and only eight used grayscale encoding. The archived external transform and shared app/BRISC transform produced identical tensors for all 221 retained images. The code now uses the shared function directly. Both releases describe contrast-enhanced T1 imaging, but site mix, scanner settings, scan-plane composition, export preprocessing, and clinical label equivalence cannot be matched from the available BDNeuro files. Those are hypotheses for transfer failures, alongside ordinary seed variation. [BRISC descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC12982668/) · [BDNeuro release](https://data.mendeley.com/datasets/zwr4ntf94j/9)

## Quantum and classical comparison

M8 feeds four CNN-derived angles into a two-layer four-qubit circuit. The four Pauli-Z expectation values feed the class head. Inference uses PennyLane’s analytic `default.qubit` simulator on a classical CPU. M7 substitutes a matched classical representation. Both use the same split memberships, evaluation protocol, seed list, and development offset-search budget.

| Model | Seed | BRISC validation accuracy / macro F1 | Historical BRISC test accuracy / macro F1 | Screened BDNeuro accuracy / macro F1 |
|---|---:|---:|---:|---:|
| Classical M7 | 17 | 95.80% / 90.95% | 93.47% / 86.00% | 75.57% / 70.33% |
| Classical M7 | 29 | 95.01% / 90.62% | 94.52% / 90.55% | 78.28% / 72.20% |
| Classical M7 | 53 | 95.54% / 91.57% | 93.99% / 90.02% | 71.04% / 65.56% |
| Hybrid M8 | 17 | 91.34% / 76.34% | 88.51% / 70.97% | 70.14% / 60.11% |
| Hybrid M8 | 29 | 93.44% / 87.01% | 93.73% / 89.54% | 73.30% / 66.54% |
| Hybrid M8 | 53 | 94.75% / 89.37% | 90.86% / 79.44% | 66.97% / 62.20% |

Historical BRISC accuracy averaged **93.99% ± 0.52 points** for M7 and **91.04% ± 2.62 points** for M8. Macro F1 averaged **88.86% ± 2.49 points** and **79.98% ± 9.30 points**, respectively. These are sample standard deviations across three seeds. The BRISC leakage-group bootstrap 95% accuracy interval for app M8 seed 53 was **87.01–94.20%**, and **90.82–96.59%** for matched M7 seed 53. The paired app-minus-classical accuracy interval was **−6.25 to 0.00 points**. The app’s 2.35-point historical gain over hybrid seed 17 had a paired interval of **−1.02 to +5.77 points**. Bootstrap intervals account for known leakage groups where present and do not represent patient-level uncertainty.

## Calibration and abstention

The app policy retains its validation-fitted temperature **0.6371** and calibrated top-score cutoff **68.86%**. The cutoff was selected on clean BRISC validation using a nominal 5% one-sided upper error criterion, with at least 50% coverage and 20 accepted slices. That criterion is part of development search. The five-fold held-aside validation comparison for M8 seed 53 improved log loss from **0.1858 to 0.1586** and 10-bin expected calibration error from **0.0574 to 0.0148**. Historical-test calibration was assessed separately using only archived scores and the fixed policy.

| Historical cohort | Scores | Log loss | Multiclass Brier | Top-label ECE, 10 equal-width bins |
|---|---|---:|---:|---:|
| BRISC, 383 | Raw | 0.3059 | 0.1439 | 0.0359 |
| BRISC, 383 | Validation-scaled | 0.3407 | 0.1472 | 0.0405 |
| BDNeuro, 221 | Raw | 0.9638 | 0.4757 | 0.1570 |
| BDNeuro, 221 | Validation-scaled | 1.2996 | 0.5239 | 0.2331 |

The observed calibration benefit did not transfer. The BRISC log-loss increase had a paired leakage-group bootstrap 95% interval of **−0.0174 to +0.1042**. The fixed rule did help filter errors retrospectively. All-slice BRISC accuracy was **348/383 (90.86%)**. Accepted-only accuracy was **334/361 (92.52%)** at **94.26% coverage**. Of the 22 abstentions, **14 were originally correct and eight were wrong**. The app still accepted **27 errors**.

| True class | Originally correct abstentions | Originally wrong abstentions | Errors among accepted cases |
|---|---:|---:|---:|
| Glioma | 2 | 3 | 8 |
| Meningioma | 8 | 4 | 14 |
| Pituitary | 0 | 0 | 0 |
| No tumor | 4 | 1 | 5 |
| Total | 14 | 8 | 27 |

The app labels itself a research prototype and describes the outputs as validation-scaled scores. Reliability on new patients remains unverified. The displayed per-slice scores and historical test accuracy have separate labels. The medicine panel continues to require an independently supplied clinician-confirmed diagnosis and provides educational references. [NCI CNS tumor information](https://www.cancer.gov/types/brain/hp/adult-brain-treatment-pdq) · [NCI pituitary tumor information](https://www.cancer.gov/types/pituitary/hp/pituitary-treatment-pdq)

## Fresh test data and freeze protocol

**No fresh four-class, verified patient-disjoint test set was established.** Candidate collections for assembling a cohort include patient-indexed preoperative glioma MRI in UCSF-PDGM, the 96-patient TCIA meningioma collection, and the 136-patient pituitary neuroendocrine tumor dataset. These are single-class collections. Their processing and acquisition differ and each would require access and provenance checks. Combining one class per source would confound class and source. The Cheng collection is part of BRISC’s upstream data lineage and is unsuitable as a fresh test without patient-level source linkage. [UCSF-PDGM](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) · [TCIA meningioma collection](https://www.cancerimagingarchive.net/collection/meningioma-seg-class/) · [Pituitary dataset descriptor](https://www.nature.com/articles/s41597-024-04218-8) · [BRISC source lineage](https://pmc.ncbi.nlm.nih.gov/articles/PMC12982668/)

1. Obtain de-identified, approved MRI data for all four classes, including clinician-reviewed no-tumor controls acquired under comparable protocols. Request stable scoped patient and study IDs, site and acquisition period, sequence and contrast status, scan plane or volume orientation, scanner metadata where available, reference diagnosis and how it was established, and image hashes. Keep a custodian-controlled linkage across repeat visits and shared source datasets. Resolve overlaps against development patients. If that linkage cannot be recovered for the current training data, rebuild development on patient-indexed data and reserve an independently recruited cohort at a separate site or time with audited eligibility.
2. Select the next candidate using patient-grouped development performance, including accuracy, macro F1, meningioma recall, and pituitary precision. Compare classical and hybrid versions with the same augmentation, reweighting search, seeds, and tuning budget. Use a separate development calibration partition if available. Set the target population and precision objectives before choosing the test cohort size.
3. Before test access, record code and environment versions, checkpoint and policy hashes, the patient and site separation audit, reference-label rules, the volume-to-slice and patient aggregation rules, and metrics with patient-level resampling intervals. Freeze the test manifest and release authorization separately from development. Evaluate the selected pipeline once on the locked cohort. Use any later changes only with a new final cohort.

## Run and inspect

```powershell
python experiments/audit_mri_generalization.py --out-dir output/mri_generalization_reproduction
```

Add `--archived-only` to reproduce the score and screening analyses without raw images. The machine-readable report contains the fold groups, checkpoint and evidence hashes, all six confusion matrices for each partition, reliability bins, and bootstrap intervals. Two CSVs identify the historical abstentions and the excluded BDNeuro publisher-test images. This model evaluation is separate from the project’s software tests.
