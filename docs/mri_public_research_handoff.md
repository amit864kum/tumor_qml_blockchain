# MRI research handoff for the public-data study

**3 December 2026. Baseline verification and the planned development comparisons are complete.** D01's public metadata review is complete. V01 is the next experimental step and is deferred until a qualifying public four-class patient-disjoint cohort is verified. Use the evidence below for the current research report or demonstration. [Status tracker](mri_accuracy_improvement_roadmap.md) · [Public-data review](d01_patient_linked_data_handoff.md)

## Completed steps and decisions

| Step | Status | Evidence or decision |
|---|---|---|
| B01 | Complete | Verified the frozen historical baseline and archived class errors. |
| R01 and R02 | Complete | Fixed the development membership and verified 224 and 384 preprocessing. |
| R03 | Complete | On 362 development slices in Colab, 224 achieved 93.92% accuracy and 82.24% macro F1. At 384 the figures were 90.88% and 62.54%. Retained 224 for development. [R03 report](mri_resolution_pilot_r03_status.md) |
| M01 | Complete | On shared frozen features, the classical and four-qubit heads averaged 81.06% and 73.50% macro F1 across three seeds, respectively. [M01 report](m01_matched_head_comparison.md) |
| M02 | Complete | The meningioma margin term raised mean macro F1 to 82.05%. False tumor rankings on no-tumor slices rose from 23 to 28 across the repeated seeds. The candidate missed the progression criteria. [M02 report](m02_meningioma_margin_comparison.md) |
| D01 public metadata | Complete | Public sources were screened for four-class labels, patient linkage, comparable inputs and source overlap. An eligible cohort remains unverified. [D01 report](d01_patient_linked_data_handoff.md) |
| V01 | Readiness verified, scoring deferred | The existing comparators and synthetic locking tests passed verification. Real scoring requires an eligible locked public four-class cohort and an evaluation pipeline for that cohort. [V01 readiness](v01_public_evaluation_readiness.md) |
| E01 and L01 | Deferred | Exam-level evaluation requires suitable linked public MRI series. A new release decision follows independent evaluation. |

R03 was verified from the supplied aggregate Colab report. The per-slice Colab scores and checkpoints are outside the local evidence. M01 and M02 reuse the same development validation slices across seeds. Their metrics describe exploratory comparisons.

## Historical results suitable for the research report

| Frozen evaluation | Verified outcome |
|---|---|
| Seed-53 historical BRISC | **90.86%** accuracy (348/383). Meningioma recall was 18/36. There were 27 errors among 361 accepted predictions. |
| Seed-53 screened BDNeuro | **66.97%** accuracy (148/221). There were 56 errors among 200 accepted predictions. |
| Matched BRISC historical three-seed means | **93.99% classical** and **91.04% hybrid** accuracy. |

The historical numbers were reconstructed from archived prediction files and the frozen score policy. The reported comparisons provide no observed quantum accuracy advantage. Independent patient-level reliability, clinical validation and the 98–99% accuracy target remain unverified. [Metric and source verification](../output/mri_public_research_handoff_20261203/evidence_receipt.json)

## Current submission route

Use the frozen research app, author-review manuscript and verified slice-level results. Label R03, M01 and M02 as development experiments if cited. Follow the existing author, venue and academic submission checklist. [Research submission handoff](final_submission_handoff.md)
