# Phase 11 university readiness and requirement matrix

**Reviewed:** November 30, 2026 · **Candidate:** `mri-phase11-review-v1`

**Verdict:** The frozen candidate is functionally ready for a local university demonstration. No mandatory software gap was established for the recorded demonstration scope. University acceptance remains open for the fictional-case medicine scope and, if the wider proposal remains mandatory, the reduced experiment scope.

The comparison uses the original written proposal and the later Phase 10 and Phase 11 requirements. The original O8 and §15 specify sourced, non-prescriptive treatment education. The later request adds conditional treatment options and fictional clinician review. The signed university rubric or a supervisor acceptance record for that revised medicine scope was unavailable in the reviewed records. [Original proposal](01_Research_Proposal_and_Problem_Statement.md) · [Phase 10 requirement verdict](mandatory_medicine_requirement_completion.md) · [Phase 11 implementation](phase11_fictional_clinician_review.md)

## Original objectives and deliverables

| Requirement | Completion | Verified scope and evidence |
|---|---|---|
| O1 / D2–D3. Dataset audit and frozen split | **Complete for recorded image groups** | BRISC provenance, mask association and exact/near-duplicate screening underpin the frozen split of 1,803 train, 381 validation and 383 test slices. No recorded exact hash or image group crosses splits. Patient independence remains unverified. |
| O2 / D4. Classical baselines | **Complete for recorded comparisons** | EfficientNet-B0, ResNet-50 and MobileNetV2 reference runs exist. ResNet-50 M7 is the matched primary classical comparator. Repetition across the full factorial matrix belongs to O6. |
| O3 / D5. Mask-guided attention | **Complete for the study** | The model used eligible masks in training. Inference on an individual slice requires no supplied mask. Clinical segmentation and tumor area are outside this result. |
| O4 / D5. Controlled consistency | **Complete for the recorded comparison** | The full model and augmentation-only control were compared across three seeds and four stress conditions. There was no established consistent robustness benefit. |
| O5 / D6. Quantum and classical comparison | **Complete for the recorded comparison** | Four-qubit simulated head and matched classical head were evaluated. The classical mean was higher. |
| O6 / D7. Full factorial ablation | **Partial** | 55 of 72 verified, with 17 incomplete. The recorded nine-run minimum is complete. If the full original grid is mandatory, a supervisor scope decision is required. |
| O7 / D8. Reliability and external evaluation | **Complete for retrospective slice-level scope** | Historical per-class metrics, calibration, abstention, stress tests and screened BDNeuro analysis exist. Independent patient-level reliability and treatment outcomes were not established. |
| O8 / D9. Sourced, non-prescriptive information | **Functionally complete** | The original education module has a separate clinician-diagnosis attestation. The experimental Phase 10 and 11 features do not change its scope. The illustrative 80-scenario plan is not a verified medical evaluation. |
| O9 / D1, D10. Literature, reproducibility and manuscript | **Complete for project evidence and author review** | The packaged runtime, evaluated results, source and checked author-review manuscript are available. Conference formatting and acceptance are separate from this university review. |

[Original technical evidence crosswalk](final_submission_handoff.md#original-objectives-and-acceptance-evidence) · [Nine-run decision](../output/mri_final_working/data/e03/study_scope.md) · [Grid record](../output/mri_final_working/reproducibility/root_training_status.json) · [Frozen metrics](../output/independent_research_audit_20261129/verified_metrics.json)

## Demonstrable software and clinical boundaries

| Requirement | Functional status | Acceptance boundary |
|---|---|---|
| Frozen four-class MRI inference | **Complete** | Phase 11 loads seed 53 with an active Phase 3 raster guard and frozen abstention threshold. Single, batch and reviewed montage paths preserve per-slice behavior. Scores are model outputs and historical accuracy is measured separately. |
| Education panel | **Complete** | Existing five-entry NCI lookup remains clinician-attested and independent of MRI predictions. |
| Profile-aware fictional medicine options | **Complete for the requested fictional demonstration** | Phase 10 evaluates 20 authored fictional profiles against six versioned rules. It can show a supported medicine or non-drug option, or withhold the result for missing or conflicting evidence, safety flags or expiry. References and review status are visible. **Supervisor acceptance of this scope is pending.** |
| Fictional clinician review | **Complete for local staging** | Observer, coordinator, reviewer and supervisor roles have distinct permissions. Review, rejection, amendment, rereview and approval produce a versioned case history. A new evidence revision requires a new review. |
| No real patient or prescribing workflow | **Required boundary verified** | The review input accepts bundled case IDs and coded actions. MRI inference initiates no treatment or review request. A prescription route returned 404. Approval records fictional review completion only. |
| Clinical validity and real-patient use | **Not established and outside university demonstration scope** | All six treatment rules are pending qualified review. No independent patient-level MRI validation, clinical approval or real-patient prescribing exists. They are prerequisites for later clinical work. |

[Phase 10 rules and references](treatment_recommendation_rules_and_evidence.md) · [Phase 11 workflow and audit](phase11_fictional_clinician_review.md) · [Clinical deployment gates](phase11_clinical_deployment_readiness.md)

## Package and demonstration verification

| Package area | Result |
|---|---|
| Archive and runtime | The unchanged Phase 11 ZIP matched its published SHA-256. Its 337 members include the inventory and 336 files with matching individual digests. Extracted startup independently resolved the packaged Phase 11 source, seed-53 checkpoint, Phase 3 guard and threshold `0.6886108776539789`. |
| Evidence and operations | Verified the packaged start guide, pinned Windows CPU dependency lock, research-only pages, rule registry and review queue, fictional audit example, runnable checks, test records, historical metrics and author-review manuscript. No raw MRI data were packaged. |
| Fresh demonstration | **5 Chrome workflows passed**, with zero failures or skips, on the extracted archive. They covered blank rejection and score parity, single/batch/montage behavior, the education gate, the Phase 10 branch behavior, and the Phase 11 role handoff and durable audit. MRI classification made zero treatment or review requests. |
| Archived software checks | The packaged test reports confirm **123** root passes, **144** working-source passes and **99** targeted passes, including **21** Phase 11 tests. Zero failures and skips in these archived Python runs. The suites overlap. |

These checks used the installed pinned Windows environment and bundled or generated synthetic fixtures only. The package contains launch and dependency-install instructions. This review verified a fresh extraction and startup in the existing pinned environment. [Package evidence](../output/phase11_university_readiness/readiness-verification.json) · [Fresh browser audit](../output/phase11_university_readiness/browser/review-browser.json) · [Verified ZIP](../output/Tumor_Detection_Phase11_Review_Staging.zip)

## Genuine outstanding submission decisions

1. **Medicine scope:** Obtain written supervisor acceptance that independently confirmed, bundled fictional profiles with cited options and simulated review satisfy the medicine-recommendation requirement. Use the university's exact rubric wording if available. If that scope is declined, request the specific requirement and its acceptance criteria before changing the project.
2. **Experiment scope:** If the assessor applies the full original O6/D7 requirement, obtain written acceptance of the recorded nine-run minimum and explicitly report the 55/72 extended grid. The remaining 17 runs are a scope gap only if the wider grid is held mandatory.

The remaining document work is to assemble the university-formatted report from the supplied outline and insert any institution-required declarations or sign-offs. Qualified clinical validation, a conference venue, and additional model training are not required for the recorded software demonstration. Use the verified Phase 11 ZIP unchanged and submit the outline, checklist and matrix as the accompanying handoff.
