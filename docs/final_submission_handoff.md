# Final submission handoff

**November 30, 2026 · Tumor Detection and Medicine Recommendation Using Quantum Machine Learning**

The local research application and the recorded nine-run minimum study are complete for demonstration. The original proposal's full experiment grid is incomplete. The reduced study scope was documented before historical test scoring under delegated technical review. University or supervisor approval of the reduction was unavailable for verification. [Original proposal](01_Research_Proposal_and_Problem_Statement.md) · [Recorded scope](../output/mri_final_working/data/e03/study_scope.md)

## Supervisor sign-off for the current demonstration

**Prepared 4 December 2026. Decision pending.** The current demo combines four-class MRI slice classification with an evidence-linked treatment reference. It uses the frozen seed-53 hybrid and the recorded abstention policy. The reference browser imports 65 treatment scenarios and the matching form uses a separate clinician-confirmed fictional diagnosis. Four scenarios have provisional matching rules. Software checks passed, and clinical validation remains outstanding. [Launch and walkthrough](final_project_demo_guide.md) · [Catalog and rule coverage](tumor_reference.md) · [114 regression tests](../output/medical_reference_import_20261203/regression-final.xml) · [4 December replay](../output/meningioma_00201_check_20261204/verification.json)

| Decision for the supervisor | Evidence for the decision |
|---|---|
| Does the recorded nine-run minimum satisfy the experimental requirement? | The wider proposal has 55 of 72 runs verified. The report distinguishes historical BRISC and screened BDNeuro results from independent patient evaluation. [Recorded scope](../output/mri_final_working/data/e03/study_scope.md) · [Experiment inventory](../output/mri_final_working/reproducibility/root_training_status.json) |
| Does the educational reference and fictional-case matching satisfy the medicine requirement? | The catalog shows citations, checks separately supplied fictional context, withholds matches when required information is missing and leaves clinical interpretation to a clinician. [Treatment verification](../output/medical_reference_import_20261203/browser.json) |
| What title or subtitle should appear on the university report? | Proposed subtitle is *Four-Class Brain MRI Slice Classification and Educational Treatment Reference*. |

**Supervisor record**

- Decision on the nine-run scope and medicine requirement: ____________________
- Approved title or subtitle: ____________________
- Any remaining requirement and its rubric reference: ____________________
- Supervisor name, decision date and signature or approval reference: ____________________

## Original objectives and acceptance evidence

| Proposal item | Status | Evidence and remaining scope |
|---|---|---|
| O1 · D2–D3 · Data provenance and leakage-aware partitions | **COMPLETE** at image-group level | The BRISC audit and frozen split record duplicate screening, mask association, exclusions and checksums. The split has 1,803 training, 381 validation and 383 test rows, with zero crossings by recorded group or exact hash. Source patient IDs are absent. Independent clinical label and mask review is outstanding. |
| O2 · D4 · Classical baselines | **COMPLETE** for backbone references | M1 development records exist for ResNet-50, EfficientNet-B0 and MobileNetV2. The primary matched M7/M8 comparison uses ResNet-50 across three seeds. Full repeated coverage across backbones belongs to O6. |
| O3 · D5 · Mask-guided attention | **COMPLETE** | The learned attention gate uses eligible masks during training and accepts images alone at inference. Automated mask linkage and alignment checks support the research objective. |
| O4 · D5 · Perturbation and representation consistency | **COMPLETE** for the controlled question | The minimum study compared M8 and its augmentation-only control across three seeds and four perturbation conditions. It established no consistent robustness benefit. |
| O5 · D6 · Four-qubit hybrid and matched classical control | **COMPLETE** | M8 uses the trained simulated circuit during prediction. M7 provides a four-coordinate classical control under the same study protocol. Nine validation-selected fit instances entered locked evaluation across the primary arms and augmentation-only control. |
| O6 · D7 · Full factorial ablation | **PARTIALLY IMPLEMENTED** | The audit records **55/72** verified runs, leaving **17** unfinished. The recorded minimum defers broader matched-head contrasts and isolated mask and consistency effects. If the university retains the full D7 requirement, seek a written decision on the reduced scope first. If the grid remains mandatory and a new run is authorized, use the existing resume and verification pipeline for the 17 incomplete cells. [Run inventory](../output/mri_final_working/reproducibility/root_training_status.json) |
| O7 · D8 · Reliability and external evaluation | **COMPLETE** at retrospective slice level | Per-class metrics, uncertainty, stress tests, calibration, abstention and screened BDNeuro performance are recorded. Training, calibration and model selection excluded the screened BDNeuro cohort. Independent patient-level evaluation remains a separate blocked requirement below. |
| O8 · D9 · Sourced non-prescriptive clinical information | **COMPLETE** for the proposal's educational software scope | Five curated National Cancer Institute records, explicit diagnosis attestation, separate lookup and abstention for unsupported requests. Verification covers the implemented cases. The proposal's illustrative 80-scenario design, qualified clinical review and outcome assessment were not completed. |
| O9 · D1 and D10 · Reproducibility, literature review and manuscript | **PARTIALLY IMPLEMENTED** for publication | Release, exact runtime lock, research records, literature review and checked author-review DOCX/PDF are available. Venue selection, institutional and author declarations, approvals and venue-specific preparation remain open. |

[Technical gap audit](comprehensive_independent_research_gap_audit.md) · [Scope and primary endpoints](../output/mri_final_working/data/e03/study_scope.md) · [Phase 2 scientific review](../output/publication/Phase2_Publication_Readiness.md)

| Demonstration or clinical capability | Status | Acceptance evidence |
|---|---|---|
| Four-class classification | **COMPLETE** | The frozen hybrid ranks glioma, meningioma, pituitary tumor and the no-tumor dataset class for an individual slice. |
| Individual, batch and reviewed montage uploads | **COMPLETE** | One JPEG/PNG per slice, up to 12 files or reviewed panels. Equivalent extracted slices reproduce individual results. The app reports each file or panel separately. |
| Invalid-image rejection | **COMPLETE** for the raster guard | The Phase 3 guard rejects unreadable and clearly unusable uploads and requests review for recognizable ambiguous layouts. It cannot authenticate MRI modality, sequence, anatomy or diagnostic suitability. |
| Uncertainty and abstention | **COMPLETE** as an implemented score rule | Scores are validation-temperature-scaled. Below 68.86%, the app displays “Uncertain—specialist review required.” Accepted historical errors demonstrate the limits of the rule. |
| Educational treatment information | **COMPLETE** | User attestation of a clinician-confirmed diagnosis is required. MRI uploads trigger zero automatic lookups in the browser test. |
| Actual personalized medicine selection | **NOT IMPLEMENTED** | The deployed lookup returns only an educational overview or abstention, with `clinical_recommendation_provided: false`. The approved proposal O8 and §15 explicitly require non-prescriptive education. [Implementation](../output/mri_final_working/src/tfbi_hqml/clinical_information.py) |
| Two-dimensional segmentation and preview | **EXPERIMENTAL** | The separate segmenter achieved mean Dice 0.392 and IoU 0.278 on 199 positive validation slices. [Validation record](../output/mri_final_working/data/slice_segmentation/validation.json) |
| Numeric tumor-to-brain area | **NOT REQUIRED** by the recorded minimum | The app withholds the number. A validated tumor mask and reviewed brain outline would be needed to support the numerator and denominator. Full 3D volume is outside the study. [App area gate](../output/mri_final_working/src/tfbi_hqml/mri_app.py) |
| Patient-level reliability, clinical deployment and treatment recommendations | **BLOCKED BY CLINICAL EVIDENCE** | A permissioned, representative patient-linked cohort, verified overlap controls, adjudicated labels and relevant expert and institutional approvals are missing. Phase 4 tooling was rehearsed with synthetic patient groups. |

## As-built architecture

1. The Windows launcher verifies assets against the release manifest, resolves the Phase 3 guard and frozen application by explicit source path, and loads the digest-verified seed-53 checkpoint and score policy. The service binds to localhost and exposes its actual source paths and identity at `/status`.
2. The guard screens a single raster or each separately reviewed montage crop before classification. The frozen transform converts it to grayscale, bilinearly resizes with preserved aspect ratio, centers it on a black 224 × 224 canvas, repeats the grayscale channel three times and applies ImageNet normalization.
3. ResNet-50 produces a 2,048 × 7 × 7 feature map. Global mean pooling, sigmoid attention-weighted pooling and mean attention yield 4,097 values. A learned projection and bounded activation produce four angles. The CPU PennyLane `default.qubit` simulator applies Y-rotation encoding and two trainable entangling layers, returning four Pauli-Z expectations. The linear output maps them to logits in this order: glioma, meningioma, pituitary, no tumor. M7 replaces the simulated circuit with a matched four-coordinate classical transformation.
4. The app applies softmax to logits divided by the frozen temperature `0.6371225080051024`. A maximum scaled score below `0.6886108776539789` leads to abstention. Slice model scores, the study-wide accuracy and the clinician-attested NCI reference lookup are separate outputs. The educational path receives no prediction as a treatment input.

[Release launcher](../research_release/final_v1/launch.py) · [Model source](../output/mri_final_working/src/tfbi_hqml/models.py) · [Preprocessing](../output/mri_final_working/src/tfbi_hqml/data.py) · [Freeze record](../output/mri_final_working/reproducibility/mri_research_freeze.json)

## Established performance and known errors

| Measure | Frozen result |
|---|---:|
| Seed-53 historical BRISC accuracy | **90.86%**, 348/383 slices |
| Seed-53 historical BRISC meningioma recall | **50.00%**, 18/36 |
| Seed-53 historical BRISC pituitary precision | **50.00%**, 16/32 predicted pituitary |
| Seed-53 historical BRISC accepted accuracy | **92.52%**, 334/361, with **27 accepted errors** and 22 abstentions |
| Seed-53 screened external BDNeuro accuracy | **66.97%**, 148/221 slices retained from 889 publisher-test slices |
| Seed-53 screened external BDNeuro accepted accuracy | **72.00%**, 144/200, with **56 accepted errors** and 21 abstentions |
| Mean historical BRISC accuracy, three seeds | **93.99% classical**, **91.04% hybrid** |

On BRISC, the model ranked 10 meningiomas as pituitary and eight as glioma. Five no-tumor slices ranked pituitary. On screened BDNeuro, 14 no-tumor slices ranked pituitary and four pituitary slices ranked no-tumor. The classical comparison was stronger on the historical BRISC data, so this study demonstrates no quantum accuracy advantage. A 99% score on one slice describes that slice's prediction. Independent patient reliability remains unverified. [Counts and matrices](../output/independent_research_audit_20261129/verified_metrics.json)

Seven retrospectively selected BDNeuro examples reproduced the frozen evaluator in the live application. Three were correct and accepted, two errors were withheld, and two errors were accepted. Five examples were excluded from the screened cohort and entered none of its nine prediction archives. The other two were eligible. The replay verifies inference behavior and illustrates failure modes. [Case report](final_mri_prediction_audit.md) · [Replay evidence](../output/final_mri_prediction_audit/replay.json)

## Medicine decision and title

1. **Personalized medicine:** No. The deployed module selects a reference based on a separately reported clinician-confirmed diagnosis.
2. **Evidence-based education:** Yes. It presents versioned NCI references and general treatment information after attestation.
3. **Academic scope:** It meets the recorded O8 and §15 implementation requirement. The university owns acceptance of that scope.
4. **Title:** “Medicine Recommendation” overstates the implemented function when left unqualified. Ask the supervisor to approve an explanatory subtitle or use *Brain MRI Slice Classification with Hybrid Quantum–Classical Learning and Educational Treatment Information* where title changes are permitted.
5. **Mandatory medicine gap:** None found in the original written non-prescriptive scope. If a separate signed rubric requires more, obtain the rubric and an academic scope decision. Individual drug selection from MRI outputs remains unsupported.

## Demonstration and submission checklist

1. **Run the current demo.** Use the pinned Python environment and launch from the project checkout with the four CSVs in `data/medical_reference/`. Verify `mri-core-demo-v1`, `resnet50_M8_seed53` and both frozen-match flags at `/status`. Show the MRI upload, an abstention and the separate treatment catalog. The archived portable ZIP predates the CSV catalog. [Launch](../README.md#run-the-tumor-detection-and-medicine-demo) · [Demo guide](final_project_demo_guide.md) · [Treatment reference](tumor_reference.md)
2. **Record the supervisor's scope decision.** Use the sign-off section above to capture the university's decision on the experimental scope, medicine requirement and title. Record the rubric reference for any additional deliverable.
3. **Complete university records.** Add candidate, supervisor and institutional details, any required signatures or declarations, and the institution's actual ethics and dataset-use determination. Review permissions for any sharing of code, weights, derived records, citations and figures. Submit the approved ZIP and manuscript through the university's method.
4. **Prepare the conference version separately.** Confirm venue, article type and any prior submission. Supply author order, affiliations, contributions, correspondence, funding, conflicts, AI-assistance statement if required, and accurate ethics/data/code-availability statements. Apply the selected venue's template, check the final PDF and obtain all-author approval.
5. **Limit claims to the evidence.** Keep patient-independent clinical evaluation, clinical decision support, quantitative area and further training outside the current demonstration. These require appropriate new data, review and authorization. [Research gates](phase5_remaining_clinical_validation_blockers.md) · [Future experiment decision](phase8_pooling_experiment_go_no_go.md)

**Final verdict:** The latest research build is ready for local demonstration. The manuscript is ready for author review and venue-specific preparation. The full original experimental plan is incomplete. No additional software feature is necessary for the documented demonstration scope. Scope sign-off, authorship, institutional and permissions decisions remain personal submission tasks.

[Author-review DOCX](../output/publication/Tumor_Detection_Research_Manuscript_Phase2_Author_Review.docx) · [Checked author-review PDF](../output/pdf/Tumor_Detection_Research_Manuscript_Phase2_Author_Review.pdf) · [Publication blockers](../output/publication/Phase2_Publication_Readiness.md)
