# Tumor Detection and Medicine Recommendation Using Quantum Machine Learning

Research project combining a four-class hybrid quantum-classical brain MRI classifier and an evidence-based medicine-options demo.

## Run the tumor detection and medicine demo

Use the pinned Python 3.12 study environment. The detector uses the frozen seed-53 ResNet-50 model with a simulated four-qubit circuit. The education panel requires a clinician-confirmed diagnosis. The separate rule engine uses bundled fictional cases to show treatment options for specialist discussion. [Windows setup](docs/final_project_release_guide.md)

```powershell
python -B 'D:/Tumor_quantam_machine_learning/research_release/demo_v1/launch.py' --port 8511
```

Open the MRI page to use the bundled fictional-case demo or the new **Tumor catalog and treatment reference**. Run the updated catalog from this checkout. The portable demo ZIP contains the earlier verified demonstration. [MRI page](http://127.0.0.1:8511/) · [Demo guide](docs/final_project_demo_guide.md) · [Archived demo ZIP](output/Tumor_Detection_Medicine_Demo_v1.zip)

### Tumor catalog and treatment reference

The frozen QML checkpoint supports four slice labels: glioma, meningioma, pituitary and no tumor. The separate catalog imports 65 treatment scenarios, 3 supportive-care rows, 69 source records and 19 paper summaries from `data/medical_reference/`. Use `--reference-dir` to select a different directory. The catalog makes validated records searchable by diagnosis, population, clinical setting, medicine role and evidence status.

Context matching uses independently confirmed fictional diagnoses and structured inputs for the selected scenario. Add explicit rules in `clinical_rules.json` to enable matches. Unconfigured, ambiguous and research-only scenarios stay available for educational browsing or specialist review as appropriate. The interface makes no prescribing decisions. If model loading fails, the reference remains accessible and the MRI screen reports **Prediction unavailable**. [Import, rules and verification instructions](docs/tumor_reference.md)

## Frozen research baseline

The installed hybrid achieved **90.86% historical BRISC test accuracy** on 383 slices. Across three seeds, the hybrid averaged **91.04%**, compared with **93.99%** for the matched classical model. The results do not demonstrate an accuracy advantage from the quantum component. The **98.6%** glioma score came from a training image. **99% accuracy and generalization to unseen patients remain unverified.**

The historical selective policy accepted **361** predictions and abstained on **22**. Accepted-case accuracy was **92.52%**, with **27 errors remaining**. The displayed per-image values are validation-scaled model scores. Reliable calibration on new patients has not been demonstrated.

Use the [frozen research version](docs/mri_research_version.md) for exact dependencies, checkpoint details, and reproduction commands. The [evaluation report](docs/mri_app_evaluation.md) and [generalization review](docs/mri_generalization_review.md) distinguish validation, historical test outcomes, and experimental candidates. The [independent-evaluation protocol](docs/independent_mri_evaluation.md) specifies candidate data sources, acquisition fields, and the test freeze. [Software test log](reproducibility/software_tests.txt)

The minimum nine-run ResNet-50 study is complete. All nine development runs and all 33 locked clean/stressed test evaluations passed verification. The workspace includes the BRISC audit, frozen splits, classical and quantum training, recovery checkpoints, evaluation, statistics, and graph generation.

Read the [measured manuscript](docs/06_Final_IEEE_Conference_Research_Paper.md), [validation comparison](data/e02/validation_comparison.json), and [locked-test comparison](data/e03/test_comparison.json). Download the [test figures](data/e03/study_figures.zip) or [validation figures](data/e02/validation_figures.zip). The original proposed manuscript is preserved in `docs/archive/`.

The [scope decision](data/e03/study_scope.md) defines the completion study. Approvals identify automated technical review delegated by the user. Patient independence and clinical mask quality remain unverified. The project implements a research classification workflow.

The trainer and evaluator now support ResNet-50, EfficientNet-B0, MobileNetV2, all M1–M8 variants, and the augmentation-only control. See the [extension implementation](docs/extension_implementation.md) for commands and verification.

The pooling/MLP baselines, configurable circuit training, validation-only temperature scaling, and abstention tools are implemented. See the [final verification results](docs/final_project_test_results.md) for the current test suites and the [supplementary code guide](docs/supplementary_code.md) for the exploratory training tools.

The broader extension is tracked in the [completion record](docs/extension_completion.md). All 22 post-study jobs are verified, including nine attention evaluations, three circuit analyses, an overlap audit, and nine external evaluations on 221 screened images. Read the [post-study report](docs/poststudy_results.md) and download its [30 figures](data/extensions/extension_figures.zip). The expanded grid is deferred with 55 of 72 runs verified. Phase 8 recommends stopping further training on the current development data. The educational module uses versioned NCI evidence and requires a clinician-confirmation attestation. Author review, declarations, venue selection, patient independence, and clinical adjudication remain unresolved. [Phase 8 decision](docs/phase8_pooling_experiment_go_no_go.md)

Project-wide documents are in [docs/](docs/). Component instructions and templates remain beside their tools. Run the documented commands from the workspace root.

| Start here | Purpose |
|---|---|
| [Master guide](docs/master.md) | Project status, precedence, and end-to-end workflow |
| [Implementation plan](docs/implementation_plan.md) | Milestones, dependencies, and completion checks |
| [Operational guide](docs/09_TFBI_HQML_README.txt) | Detailed commands for the assembled project |
| [BRISC audit](TFBI_HQML_Supporting_03/03_DATASET_AUDIT_README.md) and [split approval](docs/04_DATA_SPLITS_README.md) | Screen the dataset, review evidence, and freeze partitions |
| [Experiment tracker](experiments/README.md) and [results collector](TFBI_HQML_Results_07/README.md) | Track formal runs and import reviewed results |
| [Model package guide](docs/SOURCE_CODE_README.md) | Implemented training and evaluation interfaces |
| [Citation guide](docs/08_REFERENCES_README.md) | Bibliography and manuscript mapping |

From this workspace root, inspect the plan and current results status after installing the relevant dependencies from `requirements.txt`.

```powershell
python experiments/manage_experiments.py summary
python TFBI_HQML_Results_07/results/build_results.py status
```

Run the software test suite from the repository root in the study environment with `python -m pytest -q`. To keep temporary test files on the project drive in PowerShell, use:

```powershell
$testScratch = Join-Path (Get-Location).Path 'tmp/test-scratch'
New-Item -ItemType Directory -Path $testScratch -Force | Out-Null
$env:TEMP = $testScratch
$env:TMP = $testScratch
$env:MPLCONFIGDIR = Join-Path $testScratch 'matplotlib'
python -m pytest -q
```

The existing study uses `data/splits/brisc_grouped_v3_e02_masks.csv` and the extracted release under `data/raw/brisc2025/brisc2025/`. Access the separate educational module with `python -m tfbi_hqml.clinical_information --label glioma`. Current execution state is in `data/extensions/poststudy_status.json`, `queue_status.json`, and `remaining_work_status.json`.

## Supplementary research on single-slice tumor area

The application uses a separate tumor segmentation checkpoint at `data/slice_segmentation/tumor_segmenter.pt`. Reproduce it with `python experiments/train_slice_segmentation.py`. The script trains on audited BRISC training pairs and reports Dice, IoU, and area errors on the audited positive validation slices. The frozen internal test split remains locked. The tumor overlay is experimental.

The percentage divides tumor pixels by brain pixels within the same 2D slice. BRISC does not include the reviewed brain outlines needed to validate the intensity-based extractor. Generate a packet with the source slices and blank worksheets with `python experiments/validate_brain_outline.py --prepare-review data/slice_segmentation/review_packet`. A qualified reviewer can save same-size binary brain masks and fill in the worksheet. Run `python experiments/validate_brain_outline.py --references <reviewed_csv>` to generate the per-plane Dice and area error report. The report binds each mask to its hash and the frozen validation slice.

After reviewing the report, a qualified reviewer can record `status` (`APPROVED_FOR_RESEARCH_USE`), `reviewer`, `qualification`, and the report’s `report_sha256` in `data/slice_segmentation/brain_approval.json`. The application checks the hashes, coverage of all three planes, and per-image outline consistency. Distribute the segmentation checkpoint and any approved review artifacts separately because Git ignores generated data. Whole-brain tumor volume requires a full 3D scan.
