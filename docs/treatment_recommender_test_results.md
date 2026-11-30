# Phase 10 treatment recommender verification

**Candidate** `mri-phase10-treatment-v1` · **November 30, 2026** · Windows and pinned CPU Python 3.12.3 · Chrome with Playwright 1.62.1

| Suite | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Configured project-root suite | 123 | 0 | 0 | [JUnit](../output/phase10_treatment_verification/root.xml) |
| Configured frozen working-source suite | 144 | 0 | 0 | [JUnit](../output/phase10_treatment_verification/working.xml) |
| Release, input validation, source selection and Phase 10 regression | 78 | 0 | 0 | [JUnit](../output/phase10_treatment_verification/regression.xml) |
| Patient/study, metadata and dataset-audit infrastructure | 74 | 0 | 0 | [JUnit](../output/phase10_treatment_verification/study-infra.xml) |
| Chrome guard, single/batch/montage, existing education and new fictional-case workflows | 4 | 0 | 0 | [Guard](../output/phase10_treatment_verification/browser/release-browser.json) · [Inputs](../output/phase10_treatment_verification/browser/workflow.json) · [Education](../output/phase10_treatment_verification/browser/medicine.json) · [Treatment](../output/phase10_treatment_verification/browser/treatment-browser.json) |
| Frozen integrity and archived metric reconstruction | 1 | 0 | 0 | [Integrity](../output/phase10_treatment_verification/integrity.json) |

The regression suite includes **42 new Phase 10 tests**. Its named cases specify the expected state and rule for all 20 bundled profiles. It also checks same-ID branching after a structured fact change, expired and missing sources, untrusted source URLs and rule metadata, pending versus rejected review, and rejection of real provenance. The HTTP tests cover the confirmation boundary, MRI labels and scores, injected profile facts, dose and prescription requests, duplicate fields, cross-origin requests, content type and request bounds. [Expected states and test code](../research_release/treatment_v1/tests/test_treatment.py)

Chrome exercised 11 fictional profiles across all five states. Selection changes reset the confirmation and clear prior results. Each successful option displayed sources and pending qualified review. An MRI upload triggered zero automatic educational or treatment lookups. Identical synthetic slices retained frozen scores and decisions in the single, batch and reviewed montage workflows. A blank input was rejected before scoring. [Example option](../output/phase10_treatment_verification/browser/gbm-reference.png) · [Example withheld result](../output/phase10_treatment_verification/browser/prl-pregnancy-unknown.png)

The seed-53 checkpoint SHA-256 was `bfea1f7403329abec07b9961d7aa7723cf4b5b56a9178e5d348d6dbee67645ce`. The policy SHA-256 was `b898bb2ae151343d50a7e398e569232dc9f687b979b03bbdec8fe56dfeac6116`, with cutoff `0.6886108776539789`. Integrity verification matched 149 prior files and 12 historical evaluations. The earlier submission ZIP was separately checked against its recorded digest when building the candidate bundle.

## Repeat the checks

Set `$studyPython` to the interpreter in the pinned Windows guide. From the source checkout run the following with a new evidence directory. The unit suite and browser runner also work from the candidate bundle. The full original research integrity reconstruction needs the original source checkout and checkpoint archive.

~~~powershell
$qa = 'output/phase10_recheck'
New-Item -ItemType Directory -Path $qa
& $studyPython -B -m pytest research_release/treatment_v1/tests research_release/final_v1/tests research_staging/mri_input_v1/tests -q -ra -p no:cacheprovider --basetemp "$qa/pytest-temp"
$env:CHROME_EXECUTABLE = 'C:/Program Files/Google/Chrome/Application/chrome.exe'
& $studyPython -B research_release/treatment_v1/verify_browser.py "$qa/browser"
~~~

Set `PLAYWRIGHT_MODULE` to a local Playwright 1.62.1 installation as in the [browser setup instructions](final_project_test_results.md). Browser cases use the runtime date for the evidence recheck. The deterministic Python cases use the recorded evidence date. No personal clinical data were used by the recommender or its tests. These checks establish software behavior. Qualified validation of the clinical rules remains pending.
