# TFBI-HQML

Research project on four-class brain MRI classification using tumor-focused attention, background consistency, and matched classical and simulated quantum heads.

The minimum nine-run ResNet-50 study is complete. All nine development runs and all 33 locked clean/stressed test evaluations passed verification. The workspace includes the BRISC audit, frozen splits, classical and quantum training, recovery checkpoints, evaluation, statistics, and graph generation.

Read the [measured manuscript](docs/06_Final_IEEE_Conference_Research_Paper.md), [validation comparison](data/e02/validation_comparison.json), and [locked-test comparison](data/e03/test_comparison.json). Download the [test figures](data/e03/study_figures.zip) or [validation figures](data/e02/validation_figures.zip). The original proposed manuscript is preserved in `docs/archive/`.

The [scope decision](data/e03/study_scope.md) defines the completion study. Approvals identify automated technical review delegated by the user. Patient independence and clinical mask quality remain unverified. The project implements a research classification workflow.

The trainer and evaluator now support ResNet-50, EfficientNet-B0, MobileNetV2, all M1–M8 variants, and the augmentation-only control. See the [extension implementation](docs/extension_implementation.md) for commands and verification.

The previously missing pooling/MLP baselines, configurable circuit training, validation-only temperature scaling, and abstention tools are implemented. **All 99 software tests passed**, including five synthetic recovery/evaluation/calibration flows. An existing checkpoint reproduced all 381 validation predictions exactly, and validation-only calibration was exercised separately. See the [supplementary code guide](docs/supplementary_code.md). The real-data supplementary experiment suite has not been launched.

The broader extension is tracked in the [completion record](docs/extension_completion.md). All 22 post-study jobs are verified: nine attention evaluations, three circuit analyses, an overlap audit, and nine external evaluations on 221 screened images. Read the [post-study report](docs/poststudy_results.md) and download its [30 figures](data/extensions/extension_figures.zip). The expanded 72-cell training queue is running. Use `python experiments/project_status.py` to check verified counts and live queue ownership; a saved RUNNING flag alone cannot establish that a process is active. The educational information module is implemented with versioned NCI evidence and abstention. Author review, declarations, venue selection, patient independence, and clinical adjudication remain unresolved.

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

The existing study uses `data/splits/brisc_grouped_v3_e02_masks.csv` and the extracted release under `data/raw/brisc2025/brisc2025/`. Access the separate educational module with `python -m tfbi_hqml.clinical_information --label glioma`. Current execution state is in `data/extensions/poststudy_status.json`, `queue_status.json`, and `remaining_work_status.json`.
