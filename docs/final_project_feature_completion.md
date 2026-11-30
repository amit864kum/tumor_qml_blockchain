# Final project feature completion

**Scope** · The local BTech research prototype and the recorded nine-run minimum study. The original proposal lists a broader experiment grid. The recorded minimum-study decision deferred that grid, and Phase 8 closed further training on the current data. No separate university sign-off on the scope was supplied for this audit. [Proposal](01_Research_Proposal_and_Problem_Statement.md) · [Minimum-study decision](../output/mri_final_working/data/e03/study_scope.md) · [Phase 8 decision](phase8_pooling_experiment_go_no_go.md)

| Capability | Scope | Status | Implementation and evidence |
|---|---|---|---|
| 1. Single MRI image upload and classification | Core | **COMPLETE** | One JPEG or PNG through the upload form and guarded `/predict`. Prediction cards bind the input digest. |
| 2. Four-class ranking | Core | **COMPLETE** | Glioma, meningioma, pituitary tumor and no-tumor dataset class. Historical mistakes remain. |
| 3. Hybrid integration | Core | **COMPLETE** | ResNet-50, learned attention and four-qubit PennyLane analytic simulation in the loaded M8 model. |
| 4. Classical versus quantum | Core minimum study | **COMPLETE** | Matched M7/M8 three-seed historical comparison and separate control. Classical mean accuracy was higher. The wider grid is an extension. |
| 5. Scores and abstention | Core | **COMPLETE** | Validation-scaled scores and frozen cutoff. The app marks withheld calls explicitly. |
| 6. Invalid-image rejection | Final release | **COMPLETE** within raster gate | Phase 3 rejects corrupt, blank and clearly unusable inputs and requests review for specified ambiguous formats. Modality, scanner quality and OOD detection remain unvalidated. |
| 7. Batch processing | Demo enhancement | **COMPLETE** | Up to 12 files with separate results and isolated per-item errors. |
| 8. Montage processing | Demo enhancement | **COMPLETE** | Proposes recognizable grids, supports manual review at source resolution and checks each crop. Unknown grid geometry can require manual boxes. |
| 9. Educational treatment information | Core | **COMPLETE** | Five curated NCI records with a separate clinician-confirmation attestation. Unsupported requests abstain. |
| 10. Tumor segmentation and visualization | Optional enhancement | **EXPERIMENTAL** | Separate tumor segmenter and possible outline. The core mask-guided attention objective is implemented. |
| 11. Quantitative tumor area | Outside recorded minimum | **NOT REQUIRED BY APPROVED SCOPE** | Withheld. Independent tumor and brain-outline evidence is missing. |
| 12. Reproducibility | Core | **COMPLETE** | Versioned launcher, pinned Windows runtime, file allowlist, frozen identities, historical reconstruction and regression evidence. |
| 13. Evaluation infrastructure | Core at image-study level | **COMPLETE** | Historical metrics reproducible. Phase 4 manifest and locking tooling is implemented for synthetic rehearsal. |
| 13a. Real patient-level evaluation | Future study | **BLOCKED BY EXTERNAL EVIDENCE** | Requires approvals, suitable patient-linked cohorts, adjudication and a separate real-data adapter. |
| 14. UI and error handling | Demo release | **COMPLETE** | Input review, per-file status, explicit uncertainty, source-linked education, and research-use notice. |
| 15. Deployment and launch | Local research only | **COMPLETE** | Versioned Windows launch on loopback and verified source selection. |

The current queue status still records **55 of 72** extended ablation runs verified. It remains outside the minimum-study release and was left stopped. The label `COMPLETE` refers to the feature and scope in each row. It gives no assurance of clinical accuracy. [Implementation audit](final_project_implementation_audit.md) · [Test results](final_project_test_results.md) · [Remaining work](final_project_remaining_tasks.md)
