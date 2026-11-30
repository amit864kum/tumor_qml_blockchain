# Phase 11 fictional clinician review

**Build** `mri-phase11-review-v1` · **Case, authorization and audit schemas** v1 · **November 30, 2026**

This loopback staging build links to a separate review workspace from the MRI homepage. It reuses the Phase 10 catalog and its six unchanged rules. The existing MRI classifier, guard, score policy, batch and montage paths, educational references and Phase 10 options page retain their prior behavior. The review workspace accepts only bundled case identifiers and coded actions. The MRI prediction response has no control path into diagnosis confirmation, option eligibility, or fictional review decisions. [Release launcher](../research_release/review_v1/launch.py) · [Inherited rule registry](../research_release/treatment_v1/rules.json)

## Case, roles and decisions

A case snapshot records a stable fictional case ID, schema version, profile revision, selected template, diagnosis, subtype, simulated confirmation and provenance. Its coded facts include relevant molecular, endocrine and laboratory interpretations, treatment history, medications and interaction review, allergies, organ review and contraindication flags. These are authored scenario facts. The workspace has no free-text or record upload. An amendment selects one permitted evidence template for the **same** fictional diagnosis and subtype. It increments the profile revision and clears the active assessment and approval. The interface identifies the active template alongside the original scenario. The earlier decisions remain in the history. [Versioned profile and role configuration](../research_release/review_v1/workflow.json)

| Fictional role | Authorized actions |
|---|---|
| Observer | Read bundled cases and recorded history. |
| Case coordinator | Record a permitted fictional evidence amendment. |
| Clinical reviewer | Independently confirm the fictional evidence, preview options or alerts, record the assessment review, or reject the record with a coded reason. |
| Review supervisor | Approve completion of a matching, current review by a different actor, or reject an open record. |

The reviewer must check independent confirmation before preview. The preview shows the Phase 10 option explanations, source links, limitations, missing items and safety or conflict flags. Recording a review requires the matching assessment digest. Approval checks the current profile, record step, independent reviewer, assessment digest and evidence date again. Missing diagnosis confirmation, unsupported subtype, inconsistent findings, serious unresolved flags and expired evidence yield withheld results. These can be recorded or rejected, with approval disabled. Qualified clinical rule review remains pending after simulated approval. Approval never selects an option, authorizes care, executes an order, or generates a prescription. [State transitions](../research_release/review_v1/workflow.py)

Each accepted action appends a timestamped SQLite event. Records include the actor and role, coded reason, previous and current profile digests, case step, assessment fingerprint, rule versions and previous-event digest. Optimistic step checks detect stale writes. The SQLite transaction protects simultaneous writes, and the event chain detects certain local corruption when read. This unsigned local chain provides no independent proof of authorship and cannot establish completeness if a privileged operator truncates or rewrites the store. A production audit would need independent retention and integrity controls.

Per-start random console codes are bound to fixed fictional roles. A short-lived local session token is stored in an HttpOnly, SameSite cookie, and writes check the exact loopback origin. Login rotates that actor's token. Sign-out or restart invalidates the session. The codes demonstrate role enforcement only. They provide no proof of registration or clinical identity. The records contain fictional actor IDs. No real patient record, real clinician identity, dispensing, signing, prescription export or transmission workflow is present.

## Run and demonstrate

Use the pinned Windows CPU environment and set `$studyPython` to its interpreter. From the project folder or the extracted candidate root, use the commands below. [Environment setup](final_project_release_guide.md)

~~~powershell
& $studyPython -B .\research_release\review_v1\launch.py --verify-only
& $studyPython -B .\research_release\review_v1\launch.py
~~~

Open the [fictional workspace](http://127.0.0.1:8512/review-workspace). Use the startup terminal's fictional codes. The default audit file is `output/phase11_state/reviews-v1.sqlite3`. For a new rehearsal, pass `--audit-db` with a fresh local filename. Keep the browser and local server on the same machine.

1. As reviewer, open **Glioblastoma · MGMT pending**, confirm independence and assess. Show the missing MGMT finding and the absence of treatment options. Record and reject the review.
2. As coordinator, open the same case and apply the bundled reference profile amendment. Show that revision 2 begins with its own unreviewed evidence and preserves the earlier history.
3. As reviewer, assess and record the new revision. Show the conditional reference option, sources and pending clinical review. Switch to supervisor to approve **fictional review completion**.
4. Open the history as observer. Show the sequence of review, rejection, amendment, rereview and separate simulated approval. Demonstrate MRI classification independently.

[Verification report](phase11_review_verification.md) · [Deployment decisions](phase11_clinical_deployment_readiness.md)
