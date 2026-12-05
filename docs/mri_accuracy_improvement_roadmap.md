# MRI classification accuracy improvement roadmap

**Target:** 98–99% four-class accuracy on a locked, patient-disjoint evaluation cohort. Treat this as a research target until measured. The four classes are glioma, meningioma, pituitary tumor and no tumor. Keep the frozen seed-53 release as the comparison baseline.

## Status tracker

| Phase | ID | Step | Status |
|---|---|---|---|
| 0 | B01 | Record the baseline, class errors and prior experiments | Complete |
| 1 | R01 | Audit native image resolution and finalize the 224 vs. 384 pilot protocol | Complete |
| 1 | R02 | Add experimental image sizing and verify preprocessing and resource use | Complete |
| 1 | R03 | Run the paired classical development pilot and apply its decision criteria | Complete — 384 did not advance |
| 2 | M01 | Compare matched classical and hybrid models at 224 × 224 | Complete — classical head led across all three seeds |
| 2 | M02 | Test one class-focused intervention for meningioma | Complete — margin candidate did not advance |
| 3 | D01 | Verify public patient-linked data for all four classes | **Metadata review complete — qualifying public cohort unverified** |
| 3 | V01 | Freeze the candidate and evaluate once on the locked patient-disjoint cohort | Readiness verified — scoring deferred pending a qualifying public cohort |
| 4 | E01 | Evaluate multi-slice aggregation as a separate exam-level study | Deferred until eligible public linked MRI series are verified |
| 5 | L01 | Decide whether to release a new research candidate | Deferred with V01 |

**Current action:** Use the verified research handoff for the report or demonstration. **V01** is the next planned experimental step, pending an eligible public cohort. [Completed work and verified results](mri_public_research_handoff.md)

## Phase 0 — Baseline evidence

| Cohort or comparison | Recorded result |
|---|---|
| Frozen BRISC training replay | 96.78% (1,745/1,803) |
| Frozen BRISC historical test | 90.86% (348/383), with 50% meningioma recall (18/36) |
| Screened BDNeuro historical evaluation | 66.97% (148/221), with 56 errors among 200 accepted predictions |
| Three-seed historical BRISC comparison | Classical 93.99% mean accuracy, hybrid 91.04% |
| Fixed ensemble on reused BRISC development validation | 97.51% (353/362), with 25/31 meningiomas correct versus 28/31 for the prior sagittal specialist |

The raw-folder replay is a diagnostic audit against publisher labels. Its counts include repeated exports. Patient independence remains unverified. Two unresolved sagittal meningioma slices were ranked as glioma by all six existing checkpoints. Their BRISC filenames contain `train`, but the frozen project manifest assigns them to validation. Use the aggregate evidence to define the pilot and keep these individual cases for retrospective analysis. [Full local replay](../output/full_mri_dataset_replay_20261202/README.md) · [Class confusion audit](mri_generalization_development_followup.md) · [Matched comparison](../README.md) · [Sagittal and ensemble audit](../output/fixed_sagittal_ensemble_20261202/README.md)

## Phase 1 — Controlled resolution pilot

- **R01.** Verified 2,184 development file hashes and reproduced the screened membership of 1,683 training and 362 validation slices. Only 11 of 31 validation meningiomas have a source long axis of at least 384 pixels. Both arms will use the full cohort, with results by source size reported descriptively. The protocol records the manifest digest, seed, fit budget, metrics and stopping rules. [Finalized pilot protocol](mri_resolution_pilot_protocol.md)
- **R02.** Verified exact 224 × 224 preprocessing parity across all 2,045 development slices and checked opt-in 384 × 384 geometry, normalization and split order. The paired CPU run is estimated at 2 h 12 min. The host had 1.06 GiB available after the synthetic benchmark, below the 2.42 GiB memory gate. [Preflight evidence and reproduction](mri_resolution_pilot_preflight.md)
- **R03.** The paired Colab run scored 93.92% accuracy and 82.24% macro F1 at 224 × 224 versus 90.88% accuracy and 62.54% macro F1 at 384 × 384 on 362 BRISC development slices. The 384 arm missed the macro F1, meningioma recall and pituitary precision criteria. Retain 224 for M01. [Verified aggregate results](mri_resolution_pilot_r03_status.md) · [Fixed settings and progression criteria](mri_resolution_pilot_protocol.md#progression-and-stopping-criteria)

## Phase 2 — Compare models and address class errors

- **M01.** Completed six matched head fits at 224 × 224 across seeds 17, 29 and 53. With the same frozen MRI encoder, the classical head averaged 91.53% accuracy and 81.06% macro F1. The four-qubit head averaged 89.87% and 73.50%, respectively. Both new heads were evaluated on the existing BRISC development subset. [M01 results and class-error counts](m01_matched_head_comparison.md)
- **M02.** Tested one meningioma-specific margin term on the shared 224 × 224 features across three matched C4 seeds. Mean validation macro F1 rose from 81.06% to 82.05%, with one additional correct meningioma and five additional no-tumor false-positive calls across the repeated seeds. The candidate missed the prespecified progression criteria. [M02 results and safeguards](m02_meningioma_margin_comparison.md)

## Phases 3–5 — Independent evaluation and release decision

- **D01.** Scope is public datasets only. The follow-up verified that the upstream Nickparvar v2 strict audit subset contains zero no-tumor images and that the additional TCIA lead covers glioma only. The reviewed sources do not establish a qualifying four-class patient-disjoint cohort. Report the verified slice-level benchmarks and development experiments. [D01 findings and public-data criteria](d01_patient_linked_data_handoff.md)
- **V01.** Verified both frozen comparators, the released preprocessing and M8 slice policy, and 54 synthetic tests of the lock and scoring software. A qualifying public cohort and a real test lock are still required for independent scoring. [V01 readiness and remaining requirements](v01_public_evaluation_readiness.md)
- **E01.** Once linked MRI series exist, prespecify one multi-slice aggregation rule and compare it with a single-slice method on the same exams. Report slice and exam results with their respective denominators. Keep this study separate from interpretation of unrelated uploads or montage panels.
- **L01.** Keep seed 53 in the research release until a candidate meets the prespecified independent evaluation criteria. Record the decision and trade-offs even if the new candidate falls short.
