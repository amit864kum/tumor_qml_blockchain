# Project code review and training readiness

**1 December 2026**

The six reported meningioma predictions reproduce on the verified seed-53 app. The current trainer can reproduce a development-only run, and its result requires evaluation on new patient-linked data before drawing conclusions about generalization.

## Review coverage

The audit read **521 source and configuration files** with **85,464 physical lines** and **189 distinct file contents**. This included 184 Git-tracked or unignored source and configuration files and 337 additional local copies, historical working trees, scripts, configurations, and fixtures. Python files were tokenized, compiled in memory, and indexed by syntax tree. PowerShell, JavaScript, inline scripts, notebooks, YAML, TOML, JSON, and HTML received their corresponding parser checks. Shell and notebook magic lines were outside the Python syntax check. The line inventory lists the check and digest for each file.

The behavioral review traced dataset splits and masks, model and loss code, training and recovery, calibration, checkpoint and source selection, upload handling, treatment gates, and the locked evaluation boundaries. The broad scan and targeted source review provide different levels of coverage. A manual semantic sign-off for every archived line was outside the behavioral review. The audit excludes dependency caches, raw imaging data, binary weights, generated metrics, and prose documents from source syntax checks.

All 184 tracked or unignored files passed. Of the 337 additional files, 325 passed and 12 produced expected parser failures. The 12 are disposable copies of the plain-text `synthetic completion test fixture` deliberately named `train.py` by completion-gate tests. [Source inventory](../output/code_audit_20261201/source_inventory.csv) · [Additional files](../output/code_audit_20261201/additional_source_inventory.csv) · [Training fixture](../tests/test_completion_gate.py)

## Findings

| Area | Evidence | Next action |
|---|---|---|
| Classification errors | The app and frozen evaluator exactly reproduced all six screenshots. Five incorrect class rankings were accepted, and one was withheld. Only `meningioma_test_00208.jpg` is in the screened BDNeuro cohort. Seed 53 ranked 11 of 21 screened meningiomas correctly. | Keep these as diagnostic examples. Prioritize verified meningioma representation and report meningioma recall, pituitary precision, false tumor predictions on no-tumor images, and errors among accepted results in a future comparison. |
| Development versus independent evaluation | The manifest protects recorded hashes and groups across splits. It has zero populated patient identifiers across 2,567 BRISC rows. The two six-epoch pilots produced byte-identical validation predictions for both variants. | Obtain authorized, patient-linked MRI studies across the four classes and reserve patients for a locked test set before a new study. |
| Training-mask integrity | Image SHA-256 is enforced with `--verify-hashes`. Mask loading checks path, dimensions, and foreground. A synthetic probe changed a same-dimension mask and observed a different mask tensor under the same manifest and image hash. | Bind mask SHA-256 digests to the manifest or a versioned review ledger and check them before future protected-loss training. The probe establishes a reproducibility gap. The existing scans and masks were untouched during the audit. |
| Training and restart | The previously repaired M7/M8 startup gate now applies the same protected-loss eligibility decision in validation and training. The corrected mode normalizes terms over eligible images. It requires a fresh output directory and disallows recovery. Both six-epoch pilots completed. | Use a fresh output path for a reproduction. Extending an interrupted experiment with this correction would require a separate, tested recovery implementation. |
| App and score handling | The verified release pins code, checkpoint, and policy hashes. The input guard compares the prepared tensor against the frozen transform. Positive temperature scaling preserves the class order, and the cutoff changes acceptance. The legacy `tfbi-mri` entry point resolves to a different root module. | Use the versioned Phase 10 launcher for the demo. Keep temperature and cutoff bound to the frozen baseline. |
| Treatment and review | The demo treatment endpoint accepts a bundled fictional case ID and separate confirmation. The active MRI path returns model scores and its own decision. The patient-evaluation infrastructure explicitly operates on synthetic fixtures. | Use the documented fictional-case scope in the demo and obtain independent authorization and clinical evidence before extending it to real cases. |

[Dataset and mask loader](../src/tfbi_hqml/data.py) · [Training code](../src/tfbi_hqml/train.py) · [Synthetic mask probe](../output/code_audit_20261201/mask_repro_probe.json) · [Evaluation protocol](patient_level_evaluation_protocol.md) · [Screened results](clinical_validation_readiness_audit.md)

## Verification

| Suite | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Project root, experiment tools, and selected audit tools | 135 | 0 | 0 |
| Versioned releases and staging | 166 | 0 | 0 |
| Frozen working source | 128 | 0 | 0 |
| **Total test executions** | **429** | **0** | **0** |

The frozen integrity run verified 10 reference digests, nine authorized checkpoint digests and 14 shared source digests. It reconstructed 12 historical evaluations, including the **90.86%** BRISC and **66.97%** screened BDNeuro seed-53 results. Separately, 148 of 149 entries matched the old working-tree snapshot. The single difference was the existing tuple-gate fix in the root trainer. The frozen trainer is a separate file and passed the frozen integrity checks. [Root JUnit](../output/code_audit_20261201/root-tests.xml) · [Release JUnit](../output/code_audit_20261201/release-tests.xml) · [Frozen JUnit](../output/code_audit_20261201/frozen-tests.xml) · [Integrity](../output/code_audit_20261201/integrity.json) · [Working-tree comparison](../output/code_audit_20261201/prior-working-tree.json)

## Reproduce the M8 development pilot

Paste the following three lines in VS Code PowerShell. The command uses the verified local BRISC files and writes a fresh run under `experiments/future_runs`.

```powershell
Set-Location 'D:/Tumor_quantam_machine_learning'
$env:PYTHONPATH = (Resolve-Path './src').Path
& 'C:/Users/amitk/AppData/Local/Packages/OpenAI.Codex_2p2nqsd0c76g0/LocalCache/Local/TFBI-HQML/study-py312/Scripts/python.exe' -B -u -m tfbi_hqml.train --config 'config.yaml' --manifest 'data/splits/brisc_grouped_v3_e02_masks.csv' --data-root 'data/raw/brisc2025/brisc2025' --perturbation-review 'data/manifests/perturbation_review.json' --run-dir (Join-Path 'experiments/future_runs' ('M8_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))) --backbone resnet50 --variant M8 --seed 53 --epochs 6 --experimental-window-loss --verify-hashes --dataloader-workers 0
```

This starts a fresh pilot from ImageNet initialization. The completed pilot reached **88.45% accuracy**, **73.66% macro F1**, and **8/31 meningiomas correctly ranked** on 381 BRISC validation slices. The frozen hybrid achieved **94.75%**, **89.37%**, and **25/31** respectively on the same slices. The schedules differed. This comparison leaves the effect of the loss correction on generalization unresolved. For a new accuracy study, first obtain and verify a suitable development manifest and locked test cohort. [Pilot metrics](../experiments/future_runs/20261201_134226/M8/best_validation_metrics.json) · [Frozen validation metrics](../output/mri_final_working/experiments/runs/resnet50_M8_seed53/best_validation_metrics.json)
