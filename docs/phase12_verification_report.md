# Phase 12 verification report

**November 30, 2026 · Existing Phase 11 candidate · Pinned Windows CPU environment**

| Fresh check | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Applicable release and software regressions across Phase 3, Phase 10, Phase 11 and launch integrity | 99 | 0 | 0 | [Combined JUnit](../output/phase12_verification/regression.xml) |
| Phase 4 synthetic patient manifest, adjudication, locking and evaluation tests | 54 | 0 | 0 | [Combined JUnit](../output/phase12_verification/regression.xml) |
| Chrome workflows on the unchanged Phase 11 source | 5 | 0 | 0 | [Guard](../output/phase12_verification/browser/release-browser.json) · [Image workflow](../output/phase12_verification/browser/workflow.json) · [Education](../output/phase12_verification/browser/medicine.json) · [Phase 10](../output/phase12_verification/browser/treatment-browser.json) · [Phase 11](../output/phase12_verification/browser/review-browser.json) |
| Phase 4 end-to-end synthetic custody rehearsal | 11 CLI steps | 0 | 0 | [Steps and scope](../output/phase12_verification/archive-and-phase4.json) · [Aggregate fixture results](../output/phase12_verification/phase4-synthetic/results.json) |
| Frozen integrity and historical reconstruction | Pass | 0 | 0 | [Integrity and cohort metrics](../output/phase12_verification/integrity.json) |
| Phase 9, Phase 10 and Phase 11 ZIP digests | 3 | 0 | 0 | [ZIP hash checks](../output/phase12_verification/archive-and-phase4.json) |

The two Python rows are disjoint subsets of the same **153-test** run. Broader Phase 11 root and working-source suites remain archived at 123 and 144 passes. This phase repeated the directly applicable regression and clinical-evaluation infrastructure suites. [Archived Phase 11 suites](phase11_review_verification.md)

## What the checks establish

- The active model was `resnet50_M8_seed53`, with the original Phase 3 guard and cutoff `0.6886108776539789`. Live synthetic inputs showed invalid-image rejection before scoring, abstention, batch isolation, eight reviewed montage panels and per-slice parity. The separate attested education lookup and Phase 10 options still behave independently from MRI classification.
- The Phase 10 and 11 checks covered missing MGMT, conflicting evidence and other withheld cases, option changes for different fictional profiles, role separation, amendments, stale evidence and invalid audit data. Chrome recorded a review, rejection, an amendment to a new evidence revision, a fresh review and simulated supervisor approval. The audit reopened successfully. MRI generated no treatment or review requests, and the attempted prescription route returned HTTP 404.
- The Phase 4 run traversed fixture creation, manifest validation, development/calibration export, custody adjudication reports, a proposal, fixture-only authorization, lock, programmed predictions and patient-clustered slice metrics. Its authorization is `synthetic_fixture`. Outputs are software fixtures rather than clinical observations.
- Integrity matched 149 prior files and reconstructed 12 historical evaluations from existing predictions. The preserved observations include **90.86%** BRISC accuracy, **66.97%** screened BDNeuro accuracy, **50%** historical meningioma recall, and **56/200** accepted screened BDNeuro errors. The historical three-seed classical and hybrid means remain **93.99%** and **91.04%**. No accuracy or clinical claim was added.
- The same 337-member Phase 11 ZIP previously passed a fresh extraction and all five browser workflows. Phase 12 rechecked its complete archive digest against that verified release. Use `Tumor_Detection_Phase11_Review_Staging.zip` with the Phase 12 documents. No application, checkpoint, policy or manuscript changes justified a new ZIP. [Original extracted-package check](../output/phase11_university_readiness/readiness-verification.json) · [Use this ZIP](../output/Tumor_Detection_Phase11_Review_Staging.zip)

## Repeat in the source checkout

Use the installed pinned Windows interpreter, Chrome and Playwright 1.62.1 as described in the existing guide. Use a fresh output directory. The full Phase 4 fixture sequence is maintained in its implementation record.

~~~powershell
$qa = 'output/phase12_recheck'
New-Item -ItemType Directory -Path $qa
$env:PYTHONPATH = (Resolve-Path .\src).Path
& $studyPython -B -m pytest research_release/review_v1/tests research_release/treatment_v1/tests research_release/final_v1/tests research_staging/mri_input_v1/tests tests/test_research_app_entrypoint.py research_staging/patient_eval_v1/tests -q -ra -p no:cacheprovider --basetemp "$qa/test-temp" --junitxml "$qa/regression.xml"
& $studyPython -B -u research_release/review_v1/verify_browser.py "$qa/browser"
& $studyPython -B experiments/verify_mri_input_staging_integrity.py --prior-snapshot output/phase9_final_research_verification/prior-files.json --output "$qa/integrity.json"
~~~

[Windows browser preparation](phase11_review_verification.md#repeat-in-the-source-checkout) · [Phase 4 fixture commands](phase4_patient_evaluation_implementation.md#run-the-synthetic-rehearsal)
