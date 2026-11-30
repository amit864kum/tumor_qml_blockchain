# Phase 11 verification

**Build** `mri-phase11-review-v1` · **November 30, 2026** · Windows CPU Python 3.12.3, Chrome and Playwright 1.62.1

| Check | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Configured project-root suite | 123 | 0 | 0 | [JUnit](../output/phase11_review_verification/root.xml) |
| Configured frozen working-source suite | 144 | 0 | 0 | [JUnit](../output/phase11_review_verification/working.xml) |
| Targeted release and safety regression suite, including 21 Phase 11 tests | 99 | 0 | 0 | [JUnit](../output/phase11_review_verification/final-regression.xml) |
| Chrome across the complete inherited and new routes | 5 | 0 | 0 | [Guard](../output/phase11_review_verification/browser-final/release-browser.json) · [Image workflows](../output/phase11_review_verification/browser-final/workflow.json) · [Education](../output/phase11_review_verification/browser-final/medicine.json) · [Phase 10](../output/phase11_review_verification/browser-final/treatment-browser.json) · [Phase 11](../output/phase11_review_verification/browser-final/review-browser.json) |
| Audit persistence and frozen provenance | 2 | 0 | 0 | [Fictional SQLite](../output/phase11_review_verification/browser-final/fictional-test-audit.sqlite3) · [Frozen integrity](../output/phase11_review_verification/integrity.json) |

Suite counts overlap. The first Chrome attempt passed the guard and image workflows, then timed out while waiting for an inherited education lookup response. Its two later scenarios did not run. The next run passed all five workflows without an application change. The final pass also verified an explicit active-template label after an amendment.

The Phase 11 browser checked observer denial, independent confirmation, missing MGMT and withheld options, review recording and rejection, coordinator amendment, second review and supervisor approval. The verified journal contains the expected five actions with coded reasons, versions, UTC timestamps and chained SHA-256 digests. The browser recorded no automatic treatment or review requests from MRI classification. A simulated prescription request received HTTP 404. The journal remained readable and verifiable after reopening SQLite. [Withheld example](../output/phase11_review_verification/browser-final/fictional-withheld.png) · [Approved simulation](../output/phase11_review_verification/browser-final/fictional-approved.png)

The Phase 11 Python tests cover conditional outcomes for different fictional diagnoses and profiles, missing confirmation, missing findings, contraindication flags, conflicting findings, unsupported diagnoses, expired evidence, stale approval, session expiry, local-origin enforcement, role separation, corrupted audit data and attempts to introduce MRI-score or prescription fields. The audited backend retained seed 53 and the fixed threshold `0.6886108776539789`. Frozen integrity matched 149 prior files and reconstructed 12 historical evaluations. The previous Phase 9 and Phase 10 archives were checked byte-for-byte during packaging. No real patient input or new clinical evaluation was used.

## Repeat in the source checkout

Use the existing pinned interpreter and a fresh local output path. For browser checks, set `PLAYWRIGHT_MODULE` to a Playwright 1.62.1 installation and `CHROME_EXECUTABLE` to a local Chrome executable as in the [previous test guide](final_project_test_results.md).

~~~powershell
$qa = 'output/phase11_recheck'
New-Item -ItemType Directory -Path $qa
& $studyPython -B -m pytest research_release/review_v1/tests research_release/treatment_v1/tests research_release/final_v1/tests research_staging/mri_input_v1/tests tests/test_research_app_entrypoint.py -q -ra -p no:cacheprovider --basetemp "$qa/pytest-temp"
& $studyPython -B research_release/review_v1/verify_browser.py "$qa/browser"
~~~

The browser test uses the current evidence date and should withhold Phase 10 applicable rules after the documented recheck deadline. Unit tests exercise the recorded date and simulated expiry independently. The source-level integrity replay requires the original research directory and model archive. [Deployment decisions](phase11_clinical_deployment_readiness.md)
