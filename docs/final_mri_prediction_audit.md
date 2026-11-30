# Final MRI prediction and demonstration audit

**November 30, 2026 · Ready for the research demonstration.** No inference or workflow defect was reproduced in the final build. The frozen evaluator and the final HTTP application agreed on every score and abstention decision across the seven checksum-verified BDNeuro v9 publisher-test files. The four wrong top ranks are model errors against the dataset labels. [Exact-byte replay and full scores](../output/final_mri_prediction_audit/replay.json)

## Retrospective diagnostic examples

| File | Dataset label | Model top rank and score | Decision | Screened BDNeuro cohort |
|---|---|---|---|---|
| `pituitary_test_00207.jpg` | Pituitary | No tumor, 58.1% | Wrong rank, withheld | Excluded, suspected similarity |
| `pituitary_test_00032.jpg` | Pituitary | Pituitary, 93.1% | Correct, accepted | Included |
| `pituitary_test_00216.jpg` | Pituitary | Pituitary, 99.6% | Correct, accepted | Excluded, suspected similarity |
| `meningioma_test_00209.jpg` | Meningioma | Glioma, 61.2% | Wrong rank, withheld | Excluded, suspected similarity |
| `meningioma_test_00022.jpg` | Meningioma | Pituitary, 94.2% | Wrong, accepted | Excluded, exact BRISC source overlap |
| `meningioma_test_00037.jpg` | Meningioma | Glioma, 89.6% | Wrong, accepted | Excluded, exact BRISC source overlap |
| `no_tumor_test_00118.jpg` | No tumor | No tumor, 70.6% | Correct, accepted | Included |

The **68.9%** cutoff withheld two wrong ranks and accepted two others. The seven user-selected cases illustrate failure modes. They do not establish independent performance or patient separation. The historical screen retained **221** slices. Each of its nine seed/arm prediction archives contains exactly those 221 unique IDs, including the two eligible examples above and zero excluded images. Both eligible examples matched their archived rankings and decisions. Their largest score difference was below `1e-7` on a 0–1 scale. The **90.9%** displayed in the app refers to the separate 383-slice historical BRISC evaluation. [Screening ledger](../output/mri_final_working/data/extensions/external_audit/audit.csv) · [Frozen integrity and historical counts](../output/final_mri_prediction_audit/integrity.json)

## What to show the examiner

1. Open `mri-final-research-v1`. Show **Research Use Only — Not for Clinical Diagnosis** and the verified seed-53 checkpoint and policy. Present `pituitary_test_00032.jpg` as a correct example, `meningioma_test_00022.jpg` as an accepted error, and `meningioma_test_00209.jpg` as an abstention. Use the table if the original research files are unavailable. The displayed percentages are validation-scaled model scores. The interface explicitly calls for specialist review and says reliability on new patients is unverified.
2. Upload the release’s `synthetic-blank.png`. The active Phase 3 guard rejects it before the classifier runs. The API returns HTTP **422** with `constant_image`. The UI shows no class or score. Browser regressions also checked single, batch and montage workflows and per-item isolation. [Guard browser evidence](../output/final_mri_prediction_audit/browser/release-browser.json) · [Workflow evidence](../output/final_mri_prediction_audit/browser/workflow.json)
3. Show that the education panel stays separate when images are classified or withheld. Browser checks observed zero automatic education requests from image workflows. The lookup needs the user to attest to a separately clinician-confirmed diagnosis, and rejects requests for dosing or prescriptions. [Education browser evidence](../output/final_mri_prediction_audit/browser/medicine.json) · [Windows launch guide](final_project_release_guide.md)

## Verification and reproducibility

| Completed checks | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Focused Python regressions | 90 | 0 | 0 |
| Portable Chrome workflows | 3 | 0 | 0 |
| Frozen provenance and metric reconstruction | 1 | 0 | 0 |

The initial Python attempt had 80 passes and 10 fixture setup errors because the scratch directory’s parent was missing. The clean rerun used an existing evidence directory and passed all 90 tests. The integrity check matched 149 prior files and reconstructed 12 historical evaluations. The model, threshold, application and historical results were preserved. [Clean Python run](../output/final_mri_prediction_audit/regression-rerun.xml) · [Initial setup evidence](../output/final_mri_prediction_audit/regression.xml)

To repeat the seven-case check from the project root using the pinned study Python and locally available BDNeuro v9 files, choose a new output filename.

```powershell
& $studyPython -B -m experiments.dataset_audit.verify_bdneuro_demo_replay --output "$repo/output/final_mri_replay_recheck.json"
```
