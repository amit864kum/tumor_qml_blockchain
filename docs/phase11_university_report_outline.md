# University project report outline

**Project:** Tumor Detection and Medicine Recommendation Using Quantum Machine Learning  
**Demonstration build:** `mri-phase11-review-v1` · **Review:** November 30, 2026

Use the university's report template and approved title. If a subtitle is allowed, describe the scope as *Four-class MRI slice classification and fictional-case treatment-options review*. The outline is for the university report. The frozen research manuscript is an accompanying artifact.

| Section | What to include |
|---|---|
| Front matter and abstract | Candidate and institution details, declarations required by the university, and the scope in one paragraph. State that the clinical-profile demonstration uses bundled fictional cases and simulated reviewers. Identify the two historical datasets and the stronger matched classical result. |
| 1. Problem and requirements | Define the four dataset classes, MRI slice input and intended research user. Distinguish the original educational-information objective from the later requested profile-aware treatment-options demonstration. Include the requirement matrix and record the supervisor's scope decision when supplied. |
| 2. Data and evaluation protocol | Describe BRISC version, screened BDNeuro, eligible samples, class counts, audited duplicates, exclusions and image-group splits. The external screen retained 221 of 889 publisher-test slices. Document absent verified patient identifiers and unverified patient independence. Identify the nine-run minimum study and the broader 55/72 run status. |
| 3. MRI classifier and comparison | Diagram guarded upload → deterministic 224-pixel preprocessing → ResNet-50 and mask-supervised attention → four-feature projection → four-qubit PennyLane CPU simulator → four class scores and abstention. Describe the matched classical head, calibration on validation data, and fixed seed-53 policy. Describe one result per slice or reviewed panel. |
| 4. Treatment information and review | Document three distinct components. The NCI panel provides separately attested education. Phase 10 applies six cited deterministic rules to 20 bundled profiles. Phase 11 records independently confirmed assessment, rejection or amendment, rereview and separate simulated approval. Show the two-stage decision boundary and the SQLite audit. |
| 5. Results and verification | Present the existing per-class results and confusion matrices. Report classifier performance separately from software and browser verification. Include both withheld and accepted classification errors. Use the fictional missing-MGMT case and its corrected evidence revision to show traceable withholding and review completion. |
| 6. Limitations and responsible use | Explain external performance decline, class-specific errors and the limits of the raster guard, uncertainty scores and optional segmentation. State that qualified review of all six rules, patient-level validation and clinical approvals remain outstanding. Identify the simulated role and local audit limitations. |
| 7. Conclusion and reproducibility | State the demonstrated scope and strongest supported conclusion. Link the frozen package, lockfile, launch command, evidence and approved disclosure wording. Keep independent validation and qualified clinical review in future work. |

## Numbers and figures to carry forward

- **BRISC historical test:** Seed-53 hybrid 348/383 correct (**90.86%**). Meningioma recall 18/36 (**50.00%**). The fixed policy accepted 361, including **27 errors**, and withheld 22.
- **Matched historical BRISC comparison:** Three-seed mean accuracy **93.99% classical** and **91.04% hybrid**. Report the original paired macro F1 comparison alongside these descriptive accuracies. The study shows no quantum accuracy advantage.
- **Screened BDNeuro:** Seed-53 hybrid 148/221 correct (**66.97%**). The fixed policy accepted 200, including **56 errors**, and withheld 21. These are retrospective slice-level results. [Frozen class counts and matrices](../output/independent_research_audit_20261129/verified_metrics.json) · [Matched evaluation](../output/mri_final_working/data/e03/test_comparison.json)
- **Figures:** Use a pipeline diagram that separates MRI inference from the two treatment workflows, the frozen BRISC and screened BDNeuro confusion matrices, and the fictional withheld and amended review screenshots. A simulated approval belongs in the software demonstration section. [Withheld example](../output/phase11_review_verification/browser-final/fictional-withheld.png) · [Completed simulation](../output/phase11_review_verification/browser-final/fictional-approved.png)

Suggested scope statement for the abstract:

> The project compares classical and hybrid quantum–classical classification of individual MRI slices. A separate rule-based module presents source-linked treatment options for bundled fictional profiles, with simulated review and an audit history. The historical MRI results are slice-level, and the treatment workflow has undergone software testing only.

[Requirement matrix](phase11_university_requirement_matrix.md) · [Demonstration checklist](phase11_university_demo_checklist.md) · [Phase 11 verification](phase11_review_verification.md) · [Frozen author-review manuscript](../output/publication/Tumor_Detection_Research_Manuscript_Phase2_Author_Review.docx)
