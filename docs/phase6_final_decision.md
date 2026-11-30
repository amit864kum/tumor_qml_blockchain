# Phase 6 final decision and handoff

**November 29, 2026 · A now.** Continue institutional and custodian permission requests. Ask for aggregate, disclosure-reviewed patient and study counts first. The proposed four-class study remains blocked. Neither access to restricted MR-RATE files nor suitable real patients have been verified.

| Option | Decision and precise prerequisites |
|---|---|
| **A. Continue permission requests** | **Proceed.** The user fills in and sends the supervisor draft. A designated requester seeks the custodian's aggregate counts and access conditions through a verified official channel. Request no restricted records at this stage. |
| **B. Run an authorized metadata pilot** | **Conditional.** Requires written sponsor authorization and applicable ethics determination, confirmed metadata rights and accepted terms, an approved workspace and research purpose, the user's explicit authorization, and minimum file-bound exports from the custodian. Begin with developmental label and series extracts and a separate partition index. Report study/series joins, counts and exclusions. |
| **C. Run a small image feasibility pilot** | **Defer.** Requires a favorable metadata and label review, evidence of comparable acquisitions, defensible candidate controls or a formally narrowed question, qualified clinical reviewers, and separate written permission for selected image transfer, storage and review. A slice study needs a prespecified visibility and selection method. Keep any pilot apart from a future confirmatory test. |
| **D. Remain blocked** | **Fallback if access is denied or the necessary cohort cannot be verified.** Preserve the historical evidence. Consider a different institutionally authorized source of matched clinically referred controls, or document a narrower nonclinical feasibility question before any new data transfer. |
| **E. Parallel development-only feature-head experiment** | **Defer.** Would require separate authorization, legally usable development data, predefined grouping and metrics, matched classical and quantum head settings and compute, and study data kept apart from the historical and future test cohorts. Any result would be exploratory. Phase 6 included no fitting or model selection. |

## Answers

| Question | Verified answer |
|---|---|
| 1. Which permissions are verified? | Public MR-RATE documentation is accessible. No project-specific restricted-data permission is verified. |
| 2. Which need user action? | Initiate sponsor and institutional review, designate an authorized requester, follow the custodian's access process, have the approved account holder accept terms personally, and obtain workspace and use-scope approval. Seek a qualified clinical collaborator through the sponsor. |
| 3. Is MR-RATE metadata access authorized? | Authorization is unverified. No restricted file is authorized for this run. |
| 4. What was analyzed? | Synthetic CSV fixtures only. The public dataset documentation and existing project evidence were reviewed. |
| 5. How many eligible unique patients were verified? | **Glioma 0, meningioma 0, pituitary adenoma 0, no tumor 0.** These are counts verified by this project. Actual class counts are unknown. |
| 6. Is there a verified no-tumor cohort? | No. Clinically confirmed negative exams with comparable acquisition remain to be established. |
| 7. Is suitable clinical ground truth available? | No verified clinical reference set was obtained. Public documentation describes provisional study-level report flags. |
| 8. Is image acquisition justified? | No. The metadata, clinical-reference and approval gates must be met first. |
| 9. What should the user do now? | Fill in and send the supervisor draft to request a written scope decision and referral for ethics, privacy and security review. Ask who should communicate with the custodian. |
| 10. What is Codex's next task? | Once permission is confirmed and approved files are available in the authorized workspace, verify the release and file digests, run the auditor on the minimized extracts and report class availability, partition crossings, acquisition gaps and exclusions for the sponsor's decision on option C. If the custodian first supplies only aggregate counts, reconcile them against the eligibility table without processing patient rows. |

## Verification and deliverables

- **101 tests passed, 0 failed, 0 skipped** across the Phase 6 synthetic suite (15), Phase 4 infrastructure suite (54), and Phase 3 input suite (32). The Phase 6 suite includes synthetic exercises of the authorization gate and file binding. No real MR-RATE data entered either mode. [Regression evidence](../output/phase6_mrrate_metadata/regression.xml) · [Synthetic tests](../research_staging/mrrate_metadata_v1/tests/test_audit.py)
- The integrity check matched **111 pre-Phase-6 source and evidence file digests**, including the application, Phase 3/4 tooling, and prior documentation. It also verified the frozen release and selection checksums and reproduced **12 archived BRISC/BDNeuro evaluations**. Seed 53 remained at **348/383 BRISC** and **148/221 screened BDNeuro**, with **56 errors among 200 accepted** BDNeuro predictions. This check reconstructed saved predictions. It did not run model inference. [Integrity results](../output/phase6_mrrate_metadata/integrity.json)
- The two communications are drafts. No messages were sent, access terms accepted, restricted files acquired, scans downloaded, models trained, or clinical workflows deployed. [Checklist](phase6_approval_and_access_checklist.md) · [Supervisor draft](phase6_supervisor_request_draft.md) · [Custodian draft](phase6_mrrate_custodian_request_draft.md) · [Feasibility report and command](phase6_metadata_cohort_feasibility.md)
