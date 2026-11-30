# Phase 3 regression and integrity report

**Build `mri-input-staging-v1`** · November 29, 2026 · Windows CPU study environment with PyTorch 2.10.0+cpu, Pillow 12.3.0 and Chrome 158.0.8127.38.

## Final test passes

| Suite or check | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Complete root Python suite | 123 | 0 | 0 | [Root log](../output/phase3_mri_input/root_suite.log) |
| Complete verified working-source Python suite | 144 | 0 | 0 | [Frozen source log](../output/phase3_mri_input/frozen_suite.log) |
| Staging input and workflow Python suite | 32 | 0 | 0 | [Staging log](../output/phase3_mri_input/staging_suite.log) |
| Staging Chrome rejection, mixed batch, mixed montage and route guard | 1 | 0 | 0 | [New browser regression](../output/phase3_mri_input/staging_browser.json) |
| Existing eight-panel workflow and education checks against staging | 2 | 0 | 0 | [Workflow](../output/phase3_mri_input/staging-legacy-workflow.json) · [Education](../output/phase3_mri_input/staging-medicine.json) |
| Existing eight-panel workflow and education checks against the original launcher | 2 | 0 | 0 | [Workflow](../output/phase3_mri_input/frozen-legacy-workflow.json) · [Education](../output/phase3_mri_input/frozen-medicine.json) |

These suites exercise overlapping software behavior. During development, one new Python fixture used thin panels outside the existing grid detector’s recognizable shape, and an initial new Chrome test attempted to read a no-store response after Chrome released it. The fixture now tests a recognizable grid, and Chrome checks capture the live response before forwarding it. Irregular or skinny panel layouts remain a documented limitation. The existing Python and browser tests were run as written. [Staging test sources](../research_staging/mri_input_v1/tests)

## Live workflow checks

- Single upload of the black PNG returned HTTP 422, `INPUT_REJECTED`, and `constant_image`. Its response and card had no scores, ranked class, accepted prediction or outline. Mock-forward tests independently verify that rejected or review-required input cannot execute the classifier. [Staging browser](../output/phase3_mri_input/staging_browser.json) · [Unit tests](../research_staging/mri_input_v1/tests/test_input_quality.py)
- A browser batch submitted three items and displayed two predictions and one isolated blank-image error in order. A manually reviewed mixed montage returned two scoring candidates, and the blank crop was rejected at extraction without a PNG or subsequent `/predict` request. The remaining two crops matched their extracted-byte hashes in the displayed cards. The existing workflow test also processed eight valid manually reviewed panels and checked parity with individual requests. A direct call to an alternate `/predict-batch` path returned 404. [Staging browser](../output/phase3_mri_input/staging_browser.json) · [Eight-panel checks](../output/phase3_mri_input/staging-legacy-workflow.json)
- None of those image actions requested education. A separate browser test checked the five attested lookup entries, eight denied API cases, confirmation reset, and exact classifier parity for a development fixture in both builds. [Staging education evidence](../output/phase3_mri_input/staging-medicine.json) · [Original education evidence](../output/phase3_mri_input/frozen-medicine.json)

## Source and frozen artifact integrity

| Item | Verified result |
|---|---|
| Staging launch | `mri-input-staging-v1` loaded `research_staging/mri_input_v1/server.py` and the verified frozen source. Verify-only also worked from `tmp` with the legacy root source on `PYTHONPATH`. [Status](../output/phase3_mri_input/staging_browser.json) |
| Canonical launch | `mri-research-2026-11-28` loaded `output/mri_final_working/src/tfbi_hqml/mri_app.py` during the live recheck. [Status evidence](../output/phase3_mri_input/frozen-legacy-workflow.json) |
| Seed-53 checkpoint SHA-256 | `bfea1f7403329abec07b9961d7aa7723cf4b5b56a9178e5d348d6dbee67645ce` |
| Frozen policy SHA-256 | `b898bb2ae151343d50a7e398e569232dc9f687b979b03bbdec8fe56dfeac6116` |
| Temperature and cutoff | `0.6371225080051024` and `0.6886108776539789` |
| Preserved assets | 146 before/after file digests matched, including existing manuscript DOCX/PDFs, old launcher and application source, and historical predictions, evaluation metadata and metric files. Checks also matched the original archive, nine frozen working paths, all nine authorized study checkpoints and 14 staging-pinned shared source/content digests. [Machine-readable integrity](../output/phase3_mri_input/integrity.json) · [Freeze inventory](../output/mri_final_working/reproducibility/final_freeze_integrity.json) |
| Model and input parity | Exact tensor, scores, rank and decision parity for 37 manifest-verified development inputs. Maximum score difference 0.0. [Parity evidence](../output/phase3_mri_input/input_audit.json) |

Historical accuracy and confusion matrices were reconstructed from 12 archived M7/M8 prediction artifacts with verified digests. The installed hybrid remained **348/383 (90.86%)** on historical BRISC and **148/221 (66.97%)** on screened BDNeuro. Frozen accepted-case counts remained **334 correct and 27 wrong out of 361 accepted** on BRISC and **144 correct and 56 wrong out of 200 accepted** on BDNeuro. The historical study was neither rescored on new images nor changed. [Historical reconstruction](../output/phase3_mri_input/integrity.json) · [Clinical readiness context](clinical_validation_readiness_audit.md)

## Reproduction

Use the pinned study environment and ports available on localhost. The audit runner prepares a blank PNG, mixed montage, and a frozen development prediction comparator. Node with Playwright and a local Chrome installation is required for the browser runs. The original browser workflow uses the previously supplied eight-panel `F3.large.jpg` as a regression fixture. The image was used for browser behavior, with no threshold or model tuning. Set `PLAYWRIGHT_MODULE` and `CHROME_EXECUTABLE` if your Playwright or browser is outside normal discovery paths.

```powershell
$repo = 'D:/Tumor_quantam_machine_learning'
Set-Location $repo
$studyPython = (Get-Command python).Source
$env:PYTHONPATH = "$repo/src"
& $studyPython -B -m pytest -q -ra -p no:cacheprovider --basetemp "$repo/tmp/phase3_mri_input/root_repro"
& $studyPython -B experiments/audit_mri_input_staging_v1.py --out-dir output/phase3_mri_input_recheck
& research_staging/mri_input_v1/tests/run_browser_checks.ps1 -StudyPython $studyPython -MontagePath "$env:USERPROFILE/Downloads/F3.large.jpg" -EvidenceDir output/phase3_mri_input_recheck
& $studyPython -B experiments/verify_mri_input_staging_integrity.py --output output/phase3_mri_input_recheck/integrity.json
Set-Location "$repo/output/mri_final_working"
$env:PYTHONPATH = "$repo/output/mri_final_working/src"
& $studyPython -B -m pytest -q -ra -p no:cacheprovider --basetemp "$repo/tmp/phase3_mri_input/frozen_repro"
```

The integrity runner always verifies the frozen reference and reconstructs historical counts. An optional `--prior-snapshot` argument compares an additional pre-change hash inventory. Run the [staging unit tests](phase3_input_validation_test_results.md#reproduce-the-audit-and-staging-tests) from the project root in a fresh Python process. The [browser runner](../research_staging/mri_input_v1/tests/run_browser_checks.ps1) starts and stops dedicated loopback instances.

## Final answers

| # | Question | Result |
|---|---|---|
| 1 | Is the black PNG rejected? | **Yes.** Staging returns `constant_image`. |
| 2 | Does the model run on rejected input? | **No.** Unit tests assert zero calls to the mock classifier. |
| 3 | Can rejected input produce a diagnosis or score? | **No.** Rejection returns a structured error with no model result. |
| 4 | Does it apply to single, batch and montage? | **Yes.** Browser tests exercised all three, including rejected and valid items in the same workflow. |
| 5 | Were eligible development MRIs rejected? | **0 of 2,184** manifest-listed development images were rejected or sent to review. |
| 6 | Did predictions change on passing images? | **No change observed.** All 37 tested development examples had exact tensor and score parity. |
| 7 | Did disease-classification accuracy improve? | **No improvement demonstrated.** The change filters inputs before prediction. The classifier and cutoff are unchanged. |
| 8 | Is it clinically validated? | **No.** Clinical reference labels and patient independence remain unverified for the existing study. |
| 9 | Is it ready for clinical deployment? | **No.** This is a separate local research build. |
| 10 | What remains open? | MRI modality/anatomy, acquisition and OOD validation, dependable blur and clipping checks, identifiable-data protection, clinical study intake, managed staging access, worker limits/monitoring, patient-level evidence and institutional approvals. |
| 11 | What comes next? | Build patient/study manifest and locked evaluation tooling on synthetic data. [Phase 4 plan](phase4_research_staging_implementation_plan.md) |
