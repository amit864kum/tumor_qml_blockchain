# Final submission verification

**November 30, 2026 · Windows CPU · `mri-final-research-v1`**

The checks used the installed pinned Python 3.12.3 environment. The browser runner launched the portable application and used Chrome with Playwright. A fresh package-index download and dependency installation were outside this run. [Pinned runtime](../output/mri_final_working/reproducibility/runtime-win-cpu.txt) · [Reproduction commands](final_project_test_results.md)

| Suite or check | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Project-root Python tests | 107 | 0 | 0 | [JUnit](../output/final_submission_verification/root.xml) |
| Project-root tracker and reporting tests | 16 | 0 | 0 | [JUnit](../output/final_submission_verification/root-support.xml) |
| Verified working-source Python tests | 128 | 0 | 0 | [JUnit](../output/final_submission_verification/working.xml) |
| Verified working-source tracker and reporting tests | 16 | 0 | 0 | [JUnit](../output/final_submission_verification/working-support.xml) |
| Focused input guard, release, source resolution, calibration and integration regressions | 90 | 0 | 0 | [JUnit](../output/final_submission_verification/regression.xml) |
| Patient/study infrastructure, metadata and dataset-audit tests | 74 | 0 | 0 | [JUnit](../output/final_submission_verification/study-infra.xml) |
| Chrome release, image workflows and education | 3 | 0 | 0 | [Release](../output/final_submission_verification/browser/release-browser.json) · [Workflows](../output/final_submission_verification/browser/workflow.json) · [Education](../output/final_submission_verification/browser/medicine.json) |
| Frozen integrity and metric reconstruction | 1 | 0 | 0 | [Results](../output/final_submission_verification/integrity.json) |
| Exact screened BDNeuro membership across nine historical archives | 1 | 0 | 0 | [Screen manifest](../output/mri_final_working/data/extensions/external_audit/external_test.csv) · [Audit evidence](../output/final_mri_prediction_audit/replay.json) |

Python suites share some tests. The configured root and working-source suites account for 123 and 144 passing tests respectively, each including its 16 tracker and reporting tests.

## Release behavior observed

- Startup identified the active `mri-final-research-v1` launcher, `mri-input-staging-v1` guard and verified working-module paths. `/status` showed seed 53 and true frozen-match flags for both checkpoint and policy. Checkpoint SHA-256 was `bfea1f7403329abec07b9961d7aa7723cf4b5b56a9178e5d348d6dbee67645ce`. Policy SHA-256 was `b898bb2ae151343d50a7e398e569232dc9f687b979b03bbdec8fe56dfeac6116`.
- A blank upload returned HTTP 422 and no scores. A mixed batch returned 200, 422 and 200 for its three items. The mixed montage scored its two valid panels and rejected the unusable panel before prediction. The separate eight-panel test verified the reviewed crops and individual-file score parity. The maximum observed difference for matched inputs was zero at a tolerance of `2e-6`.
- The test showed an accepted result and an abstention at the existing cutoff. The browser showed the research-use notice and reported separate model scores. The education tests exercised five curated records, rejected eight invalid API scenarios and verified confirmation reset. Image workflows made zero automatic treatment-information requests.
- Integrity verification matched 149 prior files, nine authorized checkpoint digests, the frozen archive, and 12 reconstructed historical evaluations. It preserved both Phase 2 manuscript files byte-for-byte. Each screened BDNeuro archive contained exactly the 221 eligible IDs and labels, with zero exclusions scored. The seven-image replay remains a separate diagnostic record.

No current release defect was reproduced. These checks establish observed software behavior and artifact integrity. The historical classification errors, accepted errors and unresolved patient independence remain documented. [Completion and performance](final_submission_handoff.md)
