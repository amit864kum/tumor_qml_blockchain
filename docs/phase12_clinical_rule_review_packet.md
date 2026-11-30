# Phase 12 clinical rule review packet

**Packet version 1.0 · November 30, 2026.** This is the review copy of the six implemented rules, each version `1.0.0`. Canonical registry SHA-256 is `081d73e7159eee626f2063c9304d589a77d40e31a4d77b8ac77be2b5a95f12f9`. All six remain `PENDING_QUALIFIED_REVIEW`. The cited versions are those pinned in Phase 10. Their recorded recheck date is May 29, 2027. Clinical reviewers must confirm continued applicability, jurisdiction and current label versions. [Pinned rule registry](../research_release/treatment_v1/rules.json) · [Review queue](../research_release/treatment_v1/clinical_review_queue.csv)

### Common gates and instructions

The six cards describe encoded fictional scenarios. Option labels identify material for specialist review. Reviewers should compare the implementation with the complete referenced sections and applicable Indian product information and local practice. The descriptions are summaries rather than copied guidelines. For every rule, confirm specific entered findings, actual contraindication handling, boundary cases, missing and conflicting data states, reference provenance and traceable option explanations.

The program requires independent confirmation of the bundled history and simulated confirmation of diagnosis and subtype. Missing required facts yield insufficient information. Conflicts, scope or safety flags, and invalid or expired supporting evidence withhold options and require review. Unknown, rejected or stale clinical governance records must never enable clinical use. The no-tumor path contains no medicine rule. Phase 11 approval only completes a simulated review. [Engine gates](../research_release/treatment_v1/engine.py#L80) · [Simulated approval](../research_release/review_v1/workflow.py#L205)

## GBM-TMZ-01 · Radiotherapy with temozolomide

**Proposed reviewer:** Neuro-oncology and oncology pharmacy · **Version:** 1.0.0 · **Status:** Pending qualified review

- **Confirmed findings and option criteria:** Confirmed adult, newly diagnosed glioblastoma, IDH-wild-type and CNS WHO grade 4, with integrated pathology after biopsy or resection. MGMT must be documented for this demonstration, and either reported status can enter. The record also requires absence of prior radiotherapy and documented combined-treatment suitability for discussion.
- **Exclusions and missing information:** Grade 1–3 or mutant IDH conflict. Recurrence, out-of-scope diagnostic basis, absent surgery, prior radiotherapy, or a flag for fitness, pregnancy/lactation, medications, hypersensitivity, renal/hepatic assessment or marrow review stops the pathway. Unknown required facts, including MGMT or blood count review, withhold the option.
- **Safety assumptions and specialist questions:** The drug label informs a safety review of hypersensitivity, blood counts, hepatic and reproductive risk. The software uses fictional review summaries and no lab thresholds or individualized eligibility. Confirm the integrated diagnostic standard, how MGMT informs the intended scope, the limits in older or less-fit adults, and which product-specific safety checks require separate documentation.
- **Evidence versions:** [ASCO–SNO 2025, recommendations 2.2–2.4](https://doi.org/10.1200/JCO-25-00250) · [NCI CNS PDQ, 2025-03-28](https://www.cancer.gov/types/brain/hp/adult-brain-treatment-pdq) · [DailyMed temozolomide label, 2026-02](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=046a9011-3911-4d3f-a15f-fbb56d5aad56)
- **Fictional cases to exercise:** `gbm-reference, gbm-unmethylated, gbm-missing-mgmt, gbm-allergy, gbm-conflict`.

**Reviewer decision:** ☐ Approve for the named evaluation scope ☐ Revise ☐ Reject  
**Reviewer name, credentials, specialty, institution and conflict disclosure:** ____________________  
**Approved scope or rationale, required changes and source versions reviewed:** ____________________  
**Signature or verified institutional record reference and date:** ____________________

## PIT-CAB-01 · Cabergoline

**Proposed reviewer:** Endocrinology and clinical pharmacy · **Version:** 1.0.0 · **Status:** Pending qualified review

- **Confirmed findings and option criteria:** Confirmed newly diagnosed adult prolactinoma. An endocrine workup identifies prolactin secretion and a specialist-interpreted supporting prolactin result, with secondary causes assessed and excluded. No compressive concern or flagged pregnancy/lactation, medication, allergy, organ or cardiovascular/fibrosis screen.
- **Exclusions and missing information:** Nonfunctioning status or a non-supportive prolactin result conflicts. Pediatric, recurrent, compressive and unresolved secondary-cause scenarios require review. A flagged safety screen withholds the option. Unknown prolactin or reproductive/safety screen returns insufficient information.
- **Safety assumptions and specialist questions:** Specialists should verify laboratory interpretation, explanatory medications and other sources of raised prolactin, relevant cardiac valve, fibrosis, blood pressure, ergot hypersensitivity and reproductive context. Is the expected baseline documentation sufficient for this intended use? Which presentations must follow a different pathway? The demo makes no lab-value or reproductive-risk calculation.
- **Evidence versions:** [NCI pituitary PDQ, 2024-12-17](https://www.cancer.gov/types/pituitary/hp/pituitary-treatment-pdq) · [Pituitary Society consensus 2023 and corrigendum](https://pubmed.ncbi.nlm.nih.gov/37670148/) · [DailyMed cabergoline label, 2026-06](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=e497366b-a124-4d7f-bd45-a883c392d4bb)
- **Fictional cases to exercise:** `prl-reference, prl-lab-pending, prl-pregnancy-unknown, prl-pregnancy-flag, prl-valve-flag`.

**Reviewer decision:** ☐ Approve for the named evaluation scope ☐ Revise ☐ Reject  
**Reviewer name, credentials, specialty, institution and conflict disclosure:** ____________________  
**Approved scope or rationale, required changes and source versions reviewed:** ____________________  
**Signature or verified institutional record reference and date:** ____________________

## PIT-NF-01 · Specialist pituitary assessment

**Proposed reviewer:** Endocrinology and pituitary neurosurgery · **Version:** 1.0.0 · **Status:** Pending qualified review

- **Confirmed findings and option criteria:** Confirmed nonfunctioning pituitary adenoma based on endocrine workup and documented nonfunctioning status. The output is a no-supported-tumor-directed-medication explanation in the demo. The rule requires no molecular result or numeric laboratory cutoff.
- **Exclusions and missing information:** A different diagnostic basis requires review. Prolactin-secreting status conflicts. An unknown endocrine basis or secretion status withholds the result. The current rule does not require age, vision, lesion size or local-treatment facts.
- **Safety assumptions and specialist questions:** Review whether assessment of compression, vision, serial growth, hormone deficiencies, age and urgent findings must be mandatory for any proposed clinical use. Confirm that withholding a tumor-directed drug preserves distinction from replacement therapy and selected specialist treatments. The prototype does not evaluate specialist treatment eligibility.
- **Evidence versions:** [NCI pituitary PDQ, 2024-12-17, nonfunctioning section](https://www.cancer.gov/types/pituitary/hp/pituitary-treatment-pdq)
- **Fictional cases to exercise:** `pituitary-nonfunctioning and comparison to prl-reference`.

**Reviewer decision:** ☐ Approve for the named evaluation scope ☐ Revise ☐ Reject  
**Reviewer name, credentials, specialty, institution and conflict disclosure:** ____________________  
**Approved scope or rationale, required changes and source versions reviewed:** ____________________  
**Signature or verified institutional record reference and date:** ____________________

## MEN-OBS-01 · Observation

**Proposed reviewer:** Neuro-oncology or neurosurgery · **Version:** 1.0.0 · **Status:** Pending qualified review

- **Confirmed findings and option criteria:** Confirmed newly diagnosed adult CNS WHO grade 1 meningioma with integrated pathology, no tumor-related symptoms and no documented growth. Grade, setting, symptoms and growth must be known. No molecular or laboratory criterion is coded.
- **Exclusions and missing information:** Pediatric, recurrent or non-integrated diagnostic cases are outside this pathway. Grades 2–4 conflict. Unknown symptoms or growth prevent matching. A symptomatic or growing case never receives this branch.
- **Safety assumptions and specialist questions:** Review how stability and tumor-attributed symptoms should be established, and whether location, size, edema, growth interval or pathology confidence change the appropriate option. Non-surgical imaging-diagnosed cases are outside this deliberately narrow fixture.
- **Evidence versions:** [EANO management guideline, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8563316/) · [EANO molecular testing guideline, 2025 issue](https://doi.org/10.1093/neuonc/noae253)
- **Fictional cases to exercise:** `men-stable and men-growing`.

**Reviewer decision:** ☐ Approve for the named evaluation scope ☐ Revise ☐ Reject  
**Reviewer name, credentials, specialty, institution and conflict disclosure:** ____________________  
**Approved scope or rationale, required changes and source versions reviewed:** ____________________  
**Signature or verified institutional record reference and date:** ____________________

## MEN-SURG-01 · Surgical evaluation

**Proposed reviewer:** Neurosurgery · **Version:** 1.0.0 · **Status:** Pending qualified review

- **Confirmed findings and option criteria:** The confirmed adult grade 1 baseline above, with a specialist local review supporting discussion of surgery and either attributed symptoms or documented growth. Laboratory and molecular results are not required by this branch.
- **Exclusions and missing information:** The grade 1 pathway excludes pediatric, recurrent and non-integrated cases. A grade conflict or missing essential facts prevents the option. For a growing or symptomatic case, a missing local assessment withholds the result. A local review indicating unsuitability does not match.
- **Safety assumptions and specialist questions:** Confirm thresholds and provenance for symptoms and growth, referral messaging, location and surgical risk considerations, availability of tissue, and when other local options should be represented. The rule describes specialist evaluation and leaves procedure selection outside the demo.
- **Evidence versions:** [EANO management guideline, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8563316/) · [EANO molecular testing guideline, 2025 issue](https://doi.org/10.1093/neuonc/noae253)
- **Fictional cases to exercise:** `men-growing and men-growing-no-review`.

**Reviewer decision:** ☐ Approve for the named evaluation scope ☐ Revise ☐ Reject  
**Reviewer name, credentials, specialty, institution and conflict disclosure:** ____________________  
**Approved scope or rationale, required changes and source versions reviewed:** ____________________  
**Signature or verified institutional record reference and date:** ____________________

## MEN-RT-01 · Fractionated radiotherapy

**Proposed reviewer:** Radiation oncology · **Version:** 1.0.0 · **Status:** Pending qualified review

- **Confirmed findings and option criteria:** Confirmed adult CNS WHO grade 2 recurrent meningioma using the integrated pathology basis, with prior biopsy or resection recorded in the shared surgery field and no prior radiotherapy. No molecular or laboratory result is coded as mandatory.
- **Exclusions and missing information:** Newly diagnosed setting or another grade is conflicting. Pediatric, no surgery, prior radiotherapy, or out-of-scope diagnostic basis stops matching. Unknown grade, recurrence, surgery or radiotherapy history withholds the option.
- **Safety assumptions and specialist questions:** Confirm how recurrence, treatment intent, prior radiation, residual disease and documentation of actual resection should be defined. The shared field groups biopsy and resection. Assess whether it needs splitting before clinical use. Determine whether location, volume and at-risk structures require additional evidence. No radiation plan or schedule is generated.
- **Evidence versions:** [EANO management guideline, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8563316/) · [EANO molecular testing guideline, 2025 issue](https://doi.org/10.1093/neuonc/noae253)
- **Fictional cases to exercise:** `men-recurrent and men-stable`.

**Reviewer decision:** ☐ Approve for the named evaluation scope ☐ Revise ☐ Reject  
**Reviewer name, credentials, specialty, institution and conflict disclosure:** ____________________  
**Approved scope or rationale, required changes and source versions reviewed:** ____________________  
**Signature or verified institutional record reference and date:** ____________________

## Handling signed records

Store each completed record in the institutional review repository with its packet, rule and source versions and registry digest. Verify the signer's specialty, credentials and affiliation through the institution. Record a second qualified reviewer where indicated, resolve disagreement, and track changes with a new immutable revision and repeat verification. Keep the original signed record and change history. A review decision may clear a rule for the specified evaluation scope. Clinical authorization and validation remain separate.

There is no signed-review ingestion requirement yet. Store the manual review record separately from the immutable academic registry. Consider an import mechanism only after a verified institutional signature format, role policy and version-binding acceptance tests exist. [Implementation decision](phase12_remaining_implementation.md)
