# Phase 4 integrity and regression report

**Build `patient-eval-v1`** · November 29, 2026 · Python 3.12.3 on Windows. No model training, real-patient ingestion or clinical evaluation occurred.

| Final suite or check | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Phase 4 synthetic Python tests | 54 | 0 | 0 | [Test log](../output/phase4_patient_evaluation/new_suite_final.log) |
| Root Python suite | 123 | 0 | 0 | [Root log](../output/phase4_patient_evaluation/root_suite.log) |
| Frozen working-source Python suite | 144 | 0 | 0 | [Frozen log](../output/phase4_patient_evaluation/frozen_suite.log) |
| Phase 3 input and workflow Python suite | 32 | 0 | 0 | [Input guard log](../output/phase4_patient_evaluation/phase3_suite.log) |
| Live original and Phase 3 browser workflow and medicine scenarios | 4 | 0 | 0 | [Original workflow](../output/phase4_patient_evaluation/frozen-workflow.json) · [Original education](../output/phase4_patient_evaluation/frozen-medicine.json) · [Phase 3 workflow](../output/phase4_patient_evaluation/staging-workflow.json) · [Phase 3 education](../output/phase4_patient_evaluation/staging-medicine.json) |
| Live Phase 3 blank PNG API regression | 1 | 0 | 0 | [Rejection payload](../output/phase4_patient_evaluation/phase3_blank.json) |

Python suite totals overlap across application versions. The browser check used only generated images. It repeated eight-panel confirmation, single/batch parity, mixed-item errors, all five educational records, eight denied API cases, gate reset and zero MRI-triggered medicine lookups. The live Phase 3 black PNG returned HTTP 422 with `constant_image` and no scores. The Phase 4 code defines no endpoints or medication functions. [Phase 3 guard implementation](phase3_input_validation_implementation.md)

## Phase 4 software verification

- Adverse synthetic manifests failed on duplicate enrollment, cross-partition linked aliases, duplicated studies, conflicting partitions/parent IDs, missing identity, ambiguous linkage, mismatched evidence, exact duplicate images, unsupported versions, unsafe paths and unexpected metadata or file bytes. Separate tests blocked provisional, dataset-only, disputed or missing eligible references and invalid negative controls. [Manifest and review tests](../research_staging/patient_eval_v1/tests/test_manifest_and_review.py)
- Lock tests verified approval binding, rejection of an absent lock before test inputs are opened, byte changes after locking, program-source changes, write-once seal, and a fresh version and authorization for amendments. Training/calibration exports were tested with an instrumented file reader that would fail on any attempt to read locked test files. [Lock and paired metric tests](../research_staging/patient_eval_v1/tests/test_lock_and_metrics.py)
- Statistical tests checked confusion counts, specificity, sensitivity, Brier, ECE, abstention and coverage denominators against hand-calculated examples. A separate check with 200 slices from just two synthetic patient clusters suppressed intervals. Another compared clustered CIs with an independent hand-built whole-patient sampling calculation. The paired runner enforced scope, identical eligible keys, matching input digests and complete explicit output rows. [Reproducible synthetic results](phase4_synthetic_validation_results.md)

## Frozen artifact integrity

**154 existing file digests** matched their pre-Phase-4 inventory, including both verified entry points, Phase 3 code, educational content, prior manuscript DOCX/PDF files and historical prediction and metric artifacts. The integrity utility also verified the original release archive, nine frozen working file digests, all nine study checkpoint records, 14 shared source/content digests and 12 historical cohort reconstructions. [Integrity output](../output/phase4_patient_evaluation/integrity.json)

| Frozen item | Verified value |
|---|---|
| Installed seed-53 checkpoint SHA-256 | `bfea1f7403329abec07b9961d7aa7723cf4b5b56a9178e5d348d6dbee67645ce` |
| Uncertainty-policy SHA-256 | `b898bb2ae151343d50a7e398e569232dc9f687b979b03bbdec8fe56dfeac6116` |
| Threshold | `0.6886108776539789` |
| Historical BRISC, seed-53 M8 | 348/383 (90.86%), 27 errors among 361 accepted |
| Screened BDNeuro, seed-53 M8 | 148/221 (66.97%), 56 errors among 200 accepted |

Historical outcomes were reconstructed from checksum-verified saved rows. No historical test images were opened or used to fit or select anything. [Reproduction command and evidence scope](phase3_regression_and_integrity_report.md#reproduction)

## Final verdict

| Question | Finding |
|---|---|
| Represent patient and study identities? | **Yes.** The schema can capture custodian-provided canonical linkage. Only synthetic identities were exercised. |
| Detect invalid overlap? | **Yes.** It detects conflicting declared identities and parents, partition crossing and exact duplicate file hashes. |
| Reject unverified linkage? | **Yes.** Missing, unknown, ambiguous and contradictory declarations stop the validator. |
| Preserve locked membership? | **Yes, within the technical rehearsal.** The canonical lock binds cohort and artifacts and rejects drift. Authenticated storage and approvals are separate gates. |
| Calculate patient-grouped metrics? | **Yes.** Slice metrics use patient-clustered intervals. Patient diagnostic accuracy remains unmeasured. |
| Compare both arms on the same patients? | **Yes.** Arms are joined on exact eligible inputs and resampled on the same synthetic patient clusters. |
| Record review decisions without inventing them? | **Yes.** Records supplied by reviewers can be represented with version history. All demo decisions are expressly synthetic. |
| All synthetic tests passed? | **Yes.** 54 Phase 4 tests passed. |
| Frozen model and historical results preserved? | **Yes.** Checkpoint, policy, preserved file hashes and historical counts matched. |
| Real patient-level clinical validation completed? | **No.** |
| Ready for clinical deployment? | **No.** |
| Missing evidence and approvals? | Custodian-verified patient and exam linkage, representative four-class cases and appropriately negative controls, independently adjudicated clinical references, approved protocol and permissions, and a governed locked evaluation environment. [Phase 5 blockers](phase5_remaining_clinical_validation_blockers.md) |
