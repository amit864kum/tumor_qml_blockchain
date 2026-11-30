# Final university demonstration checklist

**Use** `Tumor_Detection_Phase11_Review_Staging.zip`. This is the version with all three workflows. The bundle includes synthetic MRI fixtures, fictional cases, locked runtime dependencies, archived tests and an example audit.

## Before the demonstration

- [ ] Extract the verified ZIP to a short local Windows path. Use the pinned 64-bit CPU environment with Python 3.12.3. The verification used an installed environment. Complete any first installation before the session. [Pinned setup](final_project_release_guide.md)
- [ ] Rehearse with a fresh audit filename. From the extracted root, set `$studyPython` to the pinned interpreter and run the commands below. Use the fictional role codes printed by that local terminal.
- [ ] Check `/status` for `review_build=mri-phase11-review-v1`, `run_id=resnet50_M8_seed53`, both frozen-match flags, `input_guard=1` and threshold `0.6886108776539789`. [Runtime status](http://127.0.0.1:8512/status)
- [ ] Use the bundled fixtures and fictional catalog. Bring the verified screenshots and audit evidence as a fallback. Source recheck dates govern the options workflow. [Rule evidence and recheck](treatment_recommendation_rules_and_evidence.md)

~~~powershell
& $studyPython -B .\research_release\review_v1\launch.py --verify-only
& $studyPython -B .\research_release\review_v1\launch.py --audit-db .\output\phase11_state\university-demo.sqlite3
~~~

Choose another unused audit filename for a repeat rehearsal to begin with empty history. Open the app at [127.0.0.1:8512](http://127.0.0.1:8512/).

## Live walkthrough

| Step | Expected evidence |
|---|---|
| 1. Introduce the build | Show the research-only notice and the seed-53 status. State that examples are synthetic or fictional and the outputs cannot support care. |
| 2. Exercise MRI inference | Upload `synthetic-a.jpg` and `synthetic-b.jpg` individually or in a batch. Show separate scores and the withheld outcome. Upload `synthetic-blank.png` and show rejection before any score. If demonstrating montage, review the eight synthetic panel boxes and show per-panel results. |
| 3. Show the education and Phase 10 boundaries | Open the NCI panel using its separate diagnosis attestation. Open the Phase 10 recommender and compare the reference glioblastoma case with the MGMT-pending case. Show why the first matches a conditional option and why the second withholds it. Show a cited source and the pending qualified-review status. |
| 4. Record a withheld Phase 11 review | As the fictional reviewer, select **Glioblastoma · MGMT pending**, confirm independence from MRI and assess. Record the insufficient-information result, then reject using a coded reason. There should be no treatment option. |
| 5. Amend and rereview | As coordinator, apply the bundled reference evidence to the same case. Show the active evidence template, revision 2, and earlier audit. As reviewer, record a fresh assessment with the source-linked conditional option. |
| 6. Approve review completion | Sign in as the separate fictional supervisor. Approve completion of the review and show the five recorded actions and their timestamps. Explain that the simulated approval applies to the review workflow and that qualified clinical rule review remains pending. |
| 7. Close with the results and limits | State **90.86%** historical BRISC and **66.97%** screened BDNeuro accuracy, **56/200** accepted BDNeuro errors, and the stronger matched classical mean. Separate the successful software checks from clinical accuracy and medicine safety. |

[Phase 11 workflow guide](phase11_fictional_clinician_review.md) · [Test report and screenshots](phase11_review_verification.md) · [University report outline](phase11_university_report_outline.md)
